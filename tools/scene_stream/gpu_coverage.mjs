// Shared by the native WebGPU pass and the Three.js TSL adapter. Retain
// both f32 operations and their order, including conversion of clip depth.
export const coverageProjection=`fn project(p:vec3<f32>,model:mat4x4<f32>,vp:mat4x4<f32>)->vec4<f32>{
  let c=vp*(model*vec4<f32>(p,1.0));
  return vec4<f32>(c.xy,(c.z+c.w)*0.5,c.w);
}`;

const matrixBytes=16*Float32Array.BYTES_PER_ELEMENT;

// Position-only opaque coverage with indexed triangles and column-major
// model transforms. firstInstance selects the same model as gpuDraws().
// Call bind(pass,j) before plan.draw(pass,j). The caller owns pass creation,
// submissions and the indirect command buffer.
export async function createGPUCoverage(device,{pos,idx,indexFormat,models},
                                        {capacity=1,modelMode='auto',instanceIds=null,depthOnly=false,reversedZ=false}={}){
  const limits=device.limits;
  if(!(pos instanceof Float32Array)||!pos.length||pos.length%3||
     !(models instanceof Float32Array)||!models.length||models.length%16||
     !(indexFormat==='uint16'?idx instanceof Uint16Array:
       indexFormat==='uint32'&&idx instanceof Uint32Array)||!idx.length||idx.length%3)
    throw TypeError('Expected xyz positions, triangle indices and mat4 transforms');
  if(!['auto','storage','uniform'].includes(modelMode))throw RangeError('Unknown model mode');
  if(modelMode==='auto')modelMode=models.byteLength<=limits.maxUniformBufferBindingSize?'uniform':'storage';
  const uniform=modelMode==='uniform',dynamic=capacity>1;
  const align=limits.minUniformBufferOffsetAlignment;
  const viewStride=dynamic?Math.ceil(matrixBytes/align)*align:matrixBytes;
  const viewBytes=(capacity-1)*viewStride+matrixBytes;
  const indexBytes=Math.ceil(idx.byteLength/4)*4;
  if(!Number.isSafeInteger(capacity)||capacity<1||!Number.isSafeInteger(viewBytes)||
     viewBytes-matrixBytes>0xffffffff||Math.max(viewBytes,indexBytes,pos.byteLength,models.byteLength)>limits.maxBufferSize||
     models.byteLength>(uniform?limits.maxUniformBufferBindingSize:limits.maxStorageBufferBindingSize))
    throw RangeError('Coverage buffers exceed device limits');

  const entries=[
    {binding:0,visibility:GPUShaderStage.VERTEX,buffer:{
      type:uniform?'uniform':'read-only-storage',minBindingSize:models.byteLength}},
    {binding:1,visibility:GPUShaderStage.VERTEX,buffer:{
      type:'uniform',hasDynamicOffset:dynamic,minBindingSize:matrixBytes}}
  ];
  if(instanceIds)entries.push({binding:2,visibility:GPUShaderStage.VERTEX,buffer:{type:'read-only-storage'}});
  const bindingLayout=device.createBindGroupLayout({entries});
  const modelDecl=uniform
    ?'var<uniform> models:array<mat4x4f,'+models.length/16+'>;'
    :'var<storage,read> models:array<mat4x4f>;';
  const module=device.createShaderModule({label:'Flint coverage'+(depthOnly?' depth-only':''),code:coverageProjection+`
    @group(0) @binding(0) ${modelDecl}
    @group(0) @binding(1) var<uniform> vp:mat4x4f;
    ${instanceIds?'@group(0) @binding(2) var<storage,read> ids:array<u32>;':''}
    @vertex fn vs(@location(0) p:vec3f,@builtin(instance_index) id:u32)->@builtin(position) vec4f{
      return project(p,models[${instanceIds?"ids[id]":"id"}],vp);
    }
    ${depthOnly?'':'@fragment fn fs()->@location(0) vec4f{return vec4f(1);}'}
  `});
  const pipelineDesc={
    label:'Flint coverage '+modelMode+(depthOnly?' depth-only':''),
    layout:device.createPipelineLayout({bindGroupLayouts:[bindingLayout]}),
    vertex:{module,entryPoint:'vs',buffers:[
      {arrayStride:12,attributes:[{shaderLocation:0,offset:0,format:'float32x3'}]}]},
    depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:reversedZ?'greater-equal':'less-equal'}
  };
  if(depthOnly){
    pipelineDesc.primitive={topology:'triangle-list',cullMode:'back'};
  }else{
    pipelineDesc.fragment={module,entryPoint:'fs',targets:[{format:'rgba8unorm'}]};
  }
  const pipeline=await device.createRenderPipelineAsync(pipelineDesc);

  const buffers=[];
  let ready=0,closed=false;
  function destroy(){
    if(closed)return;
    closed=true;
    for(const b of buffers)b.destroy();
  }
  // Mapped initialization supports odd uint16 triangle counts. Only the
  // allocation is rounded up to four bytes, leaving indirect ranges intact.
  function immutable(data,usage,size=data.byteLength){
    const b=device.createBuffer({usage,size,mappedAtCreation:true});
    buffers.push(b);
    new data.constructor(b.getMappedRange()).set(data);
    b.unmap();
    return b;
  }
  try{
    const B=GPUBufferUsage;
    const vb=immutable(pos,B.VERTEX),ib=immutable(idx,B.INDEX,indexBytes);
    const mb=immutable(models,uniform?B.UNIFORM:B.STORAGE);
    const vp=device.createBuffer({size:viewBytes,usage:B.UNIFORM|B.COPY_DST});
    buffers.push(vp);
    const bindings=[{binding:0,resource:{buffer:mb}},{binding:1,resource:{buffer:vp,size:matrixBytes}}];
    if(instanceIds)bindings.push({binding:2,resource:{buffer:instanceIds}});
    const group=device.createBindGroup({layout:bindingLayout,entries:bindings});
    const offsets=dynamic?Uint32Array.from({length:capacity},(_,i)=>i*viewStride):null;
    const padded=viewStride===matrixBytes?null:new Float32Array(viewBytes/4);

    // Queue writes take effect before the next submission. Upload the entire
    // batch once before encoding multiple views into one command buffer.
    function setViews(matrices){
      if(closed)throw Error('Coverage pass disposed');
      if(!(matrices instanceof Float32Array)||!matrices.length||
         matrices.length%16||matrices.length/16>capacity)throw RangeError('Invalid view batch');
      const count=matrices.length/16;
      if(count===1||!padded)device.queue.writeBuffer(vp,0,matrices);
      else{
        const stride=viewStride/4;
        for(let i=0;i<count;i++){
          for(let k=0;k<16;k++)padded[i*stride+k]=matrices[16*i+k];
        }
        device.queue.writeBuffer(vp,0,padded,0,(count-1)*stride+16);
      }
      ready=count;
    }
    function setView(matrix){
      if(matrix?.length!==16)throw RangeError('Expected a single view matrix');
      setViews(matrix);
    }
    function bind(pass,viewIndex=0){
      if(closed||!Number.isInteger(viewIndex)||viewIndex<0||viewIndex>=ready)
        throw RangeError('Unavailable coverage view');
      pass.setPipeline(pipeline);
      if(dynamic)pass.setBindGroup(0,group,offsets,viewIndex,1);
      else pass.setBindGroup(0,group);
      pass.setVertexBuffer(0,vb);pass.setIndexBuffer(ib,indexFormat);
    }
    // Cache immutable bindings and command offsets, never uniform contents.
    // A different plan, dynamic matrix offset or indirect range needs its own bundle.
    const bundles=new WeakMap();
    function draw(pass,plan,view=0,reuse=true){
      if(closed||!Number.isInteger(view)||view<0||view>=ready)throw RangeError('Unavailable coverage view');
      if((plan.instanceIds??null)!==instanceIds)throw Error('Mismatched instance ID storage');
      plan.checkView(view);
      if(!reuse||!device.createRenderBundleEncoder||!pass.executeBundles){
        bind(pass,view);plan.draw(pass,view);return;
      }
      let saved=bundles.get(plan);
      if(!saved){saved=[];bundles.set(plan,saved);}
      if(!saved[view]){
        const enc=device.createRenderBundleEncoder({colorFormats:depthOnly?[]:['rgba8unorm'],depthStencilFormat:'depth32float'});
        bind(enc,view);plan.draw(enc,view);
        saved[view]=[enc.finish()];
      }
      pass.executeBundles(saved[view]);
    }
    return {setView,setViews,bind,draw,destroy,modelMode,viewStride,depthOnly};
  }catch(error){destroy();throw error;}
}
