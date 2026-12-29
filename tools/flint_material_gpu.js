// Flint draw-stream backend for offline-compiled material pairs. Uses only a
// GPUCanvasContext. The command names let the fallback share scene preparation.
class FlintMaterialGPU {
  static async open(canvas,encoded,options){
    if(options.get('flintBackend')==='webgl2'||options.has('webgl2'))return null;
    let device;
    try{
      const adapter=await navigator.gpu?.requestAdapter({powerPreference:'high-performance'});
      if(!adapter||adapter.info?.isFallbackAdapter)throw Error('No hardware WebGPU adapter');
      const requiredFeatures=adapter.features.has('timestamp-query')&&options.has('profileGpu')?['timestamp-query']:[];
      device=await adapter.requestDevice({requiredFeatures});
      const stream=new Blob([Uint8Array.from(atob(encoded),c=>c.charCodeAt(0))]).stream().pipeThrough(new DecompressionStream('gzip'));
      const gpu=new FlintMaterialGPU(canvas,device,options);
      const shaders=await new Response(stream).json();
      await Promise.all(Object.entries(shaders).map(([name,data])=>
        !data.when||options.get(data.when[0])===data.when[1]?gpu.compile(name,data):null));
      gpu.context=canvas.getContext('webgpu');
      gpu.format=navigator.gpu.getPreferredCanvasFormat();
      gpu.context.configure({device,format:gpu.format,alphaMode:'opaque',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.COPY_SRC});
      let failed=false;
      const recover=reason=>{
        if(failed)return;
        failed=true;gpu.lost=true;
        console.error('WebGPU failure',reason);
        if(options.has('strictGpu'))return;
        const url=new URL(location.href);
        url.searchParams.set('flintBackend','webgl2');
        url.searchParams.set('gpuRecovery','1');
        location.replace(url);
      };
      device.onuncapturederror=e=>recover(e.error.message);
      device.lost.then(info=>{if(info.reason!=='destroyed')recover(info.message)});
      return gpu;
    }catch(e){
      device?.destroy();
      canvas.dataset.webgpuFallbackReason=e.message;
      if(options.has('strictGpu'))throw e;
      console.warn('WebGPU unavailable',e.message);
      return null;
    }
  }
  constructor(canvas,device,options){
    this.canvas=canvas;this.device=device;this.options=options;
    // Local stream tokens, independent of WebGL availability.
    let next=64;
    for(const key of 'DEPTH_TEST SCISSOR_TEST POLYGON_OFFSET_FILL BLEND LESS LEQUAL EQUAL COLOR DEPTH_ATTACHMENT COLOR_ATTACHMENT0 FRAMEBUFFER DRAW_FRAMEBUFFER READ_FRAMEBUFFER FRAMEBUFFER_COMPLETE ARRAY_BUFFER ELEMENT_ARRAY_BUFFER STATIC_DRAW STREAM_DRAW DYNAMIC_DRAW TRIANGLES TRIANGLE_STRIP POINTS TEXTURE_2D TEXTURE_CUBE_MAP TEXTURE_2D_ARRAY TEXTURE_3D TEXTURE_COMPARE_MODE TEXTURE_COMPARE_FUNC COMPARE_REF_TO_TEXTURE TEXTURE_MIN_FILTER TEXTURE_MAG_FILTER TEXTURE_WRAP_S TEXTURE_WRAP_T TEXTURE_WRAP_R NEAREST LINEAR LINEAR_MIPMAP_LINEAR CLAMP_TO_EDGE REPEAT R8 RGBA8 RGBA16F RGBA16UI RGBA32F DEPTH_COMPONENT24 MAX_TEXTURE_SIZE MAX_3D_TEXTURE_SIZE FLOAT UNSIGNED_INT UNSIGNED_BYTE RED RGBA RGBA_INTEGER UNSIGNED_SHORT NONE SRC_ALPHA ONE_MINUS_SRC_ALPHA ZERO ONE'.split(' '))this[key]=next++;
    this.COLOR_BUFFER_BIT=1;this.DEPTH_BUFFER_BIT=2;this.TEXTURE0=256;this.TEXTURE_CUBE_MAP_POSITIVE_X=512;
    this.formats=new Map([[this.R8,'r8unorm'],[this.RGBA8,'rgba8unorm'],[this.RGBA16F,'rgba16float'],[this.RGBA16UI,'rgba16uint'],[this.RGBA32F,'rgba32float'],[this.DEPTH_COMPONENT24,'depth24plus']]);
    this.programs={};this.pipelines=new Map();this.caps=new Set();this.samplers=new Map();
    this.units=Array.from({length:16},()=>new Map());this.unit=0;this.serial=0;
    this.writes=true;this.depthWrite=true;this.compare=this.LESS;
    this.defaultVAO=this.vao=this.createVertexArray();
    this.uniformLayout=device.createBindGroupLayout({entries:[{binding:0,visibility:3,buffer:{type:'uniform',hasDynamicOffset:true,minBindingSize:768}}]});
    this.frameData=new Float32Array(192*1024);
    this.inflight=0;this.admitted=false;this.slot=0;
    this.limit=options.get('queue')==='2'?2:3;
    this.slots=Array.from({length:this.limit},()=>{
      const buffer=device.createBuffer({size:this.frameData.byteLength,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});
      const group=device.createBindGroup({layout:this.uniformLayout,entries:[{binding:0,resource:{buffer,size:768}}]});
      return {buffer,group};
    });
    this.copyGroups=new WeakMap();this.pendingVariants=new Set();
    this.materialId=-1;this.boundVertices=[];this.dynamicOffset=new Uint32Array(1);
    this.copyBundles=options.has('bundles')?new WeakMap():null;
    this.padding=device.createBuffer({size:48,usage:GPUBufferUsage.VERTEX});
    this.linear=device.createSampler({magFilter:'linear',minFilter:'linear'});
    this.nearest=device.createSampler();
    this.epoch=1;this.used=0;this.disposal=[];this.stats={frames:0,submitted:0,backpressure:0,peakInflight:0,copyBinds:0,copyHits:0,
      specializedDraws:0,variants:0,variantFailures:0,recovered:0,expired:0};
  }
  async compile(name,p){
    const d=this.device;
    for(const key of ['vs','fs']){
      const m=d.createShaderModule({label:name+' '+key,code:p[key]});
      const errors=(await m.getCompilationInfo()).messages.filter(x=>x.type==='error');
      if(errors.length)throw Error(name+' '+key+' '+errors.map(x=>x.lineNum+': '+x.message).slice(0,6).join('\n'));
      p[key]=m;
    }
    const entries=[];
    p.variantCache=new Map();
    for(const [j,t] of p.textures.entries()){
      const visibility=t.vertex?3:2;
      const dim=t.type.includes('3D')?'3d':t.type.includes('Array')?'2d-array':t.type.includes('Cube')?'cube':'2d';
      t.target={'3d':this.TEXTURE_3D,'2d-array':this.TEXTURE_2D_ARRAY,cube:this.TEXTURE_CUBE_MAP,'2d':this.TEXTURE_2D}[dim];
      const cmp=t.type.endsWith('Shadow');
      const type=t.sampleType||(cmp?'depth':t.type.startsWith('u')?'uint':'float');
      if(t.storage){entries.push({binding:2*j,visibility:2,buffer:{type:'read-only-storage'}});continue}
      if(t.loadOnly){entries.push({binding:2*j,visibility:2,texture:{sampleType:type,viewDimension:dim}});continue}
      entries.push({binding:2*j,visibility,texture:{sampleType:type,viewDimension:dim}},
        {binding:2*j+1,visibility,sampler:{type:cmp?'comparison':type==='float'?'filtering':'non-filtering'}});
    }
    p.textureLayout=d.createBindGroupLayout({entries});
    p.layout=d.createPipelineLayout({bindGroupLayouts:[this.uniformLayout,p.textureLayout]});
    p.values=new Float32Array(192);p.bindings={};p.groups=new Map();p.name=name;
    this.programs[name]=p;
  }
  // Interactive hosts call before integrating input. Batch/offline hosts
  // already choose their own drain boundaries and may omit this call.
  beginFrame(){
    if(this.lost)return false;
    if(this.admitted)throw Error('Frame already open');
    if(this.inflight>=this.limit){this.stats.backpressure++;return false}
    this.admitted=true;
    return true;
  }
  // Reuse the existing completion notification. Never wait for it or
  // integrate a stale pose. A newer animation tick supersedes the request.
  onFrameAvailable(deadline,callback){
    if(this.lost||this.inflight<this.limit||this.admitted)return false;
    this.retry={deadline,callback};return true;
  }
  cancelRetry(){
    if(this.retry){this.retry=null;this.stats.expired++}
  }
  releaseFrame(ok){
    this.inflight--;
    const retry=this.retry;
    if(!retry)return;
    this.retry=null;
    if(!ok||this.lost||performance.now()>retry.deadline){this.stats.expired++;return}
    this.stats.recovered++;
    retry.callback();
  }
  // A dynamic shader is always legal while an exact variant compiles.
  // Cache numeric flag masks per render state. Never build WGSL in a draw.
  specialize(p,base){
    const spec=p.variants;
    if(!spec||this.options.get('specialize')==='off')return base.pipe;
    const id=spec.material?this.materialId:-1;
    let mask=0;
    for(let i=0;i<spec.slots.length;i++)if(p.values[4*spec.slots[i]]>.5)mask|=1<<i;
    const key=(id+1)*65536+mask,cache=base.variants;
    const found=cache.get(key);
    if(found){this.stats.specializedDraws++;return found}
    if(found===null||cache.size>=64)return base.pipe;
    const constants={};
    for(let i=0;i<spec.slots.length;i++)constants['flintFlag'+i]=(mask>>i)&1;
    if(id>=0)constants.flintMaterial=id;
    cache.set(key,null);
    const desc=base.desc;
    const job=this.device.createRenderPipelineAsync({...desc,fragment:{...desc.fragment,constants}})
      .then(pipe=>{cache.set(key,pipe);this.stats.variants++},error=>{
        this.stats.variantFailures++;console.warn('Using dynamic shader',p.name,error.message);
      }).finally(()=>this.pendingVariants.delete(job));
    this.pendingVariants.add(job);
    return base.pipe;
  }
  async warmVariants(){await Promise.all(this.pendingVariants)}
  // Timestamp writes live on the GPU timeline. Resolve asynchronously so a
  // slow readback never stalls or reorders the next frame.
  startTimer(){
    const d=this.device;
    if(!d.features.has('timestamp-query'))return;
    if(!this.timers){
      this.stats.timestamps=[];
      this.timers=Array.from({length:12},()=>({
        querySet:d.createQuerySet({type:'timestamp',count:2}),
        resolve:d.createBuffer({size:16,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC}),
        read:d.createBuffer({size:16,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST})
      }));
    }
    this.timer=this.timers.find(t=>!t.pending);
    if(this.timer)this.commands().beginComputePass({timestampWrites:{querySet:this.timer.querySet,beginningOfPassWriteIndex:0}}).end();
  }
  stopTimer(){
    this.endPass();
    const t=this.timer;
    if(!t)return;
    const e=this.commands();
    e.beginComputePass({timestampWrites:{querySet:t.querySet,endOfPassWriteIndex:1}}).end();
    e.resolveQuerySet(t.querySet,0,2,t.resolve,0);
    e.copyBufferToBuffer(t.resolve,0,t.read,0,16);
    t.pending=true;
  }
  recordTimer(){
    const t=this.timer,frame=this.stats.frames;
    if(!t)return;
    this.timer=null;
    t.done=t.read.mapAsync(GPUMapMode.READ).then(()=>{
      const [a,b]=new BigUint64Array(t.read.getMappedRange());
      t.read.unmap();
      if(b>a){
        const rows=this.stats.timestamps;
        rows.push({frame,ms:Number(b-a)/1e6});
        if(rows.length>4096)rows.splice(0,2048);
      }
    }).finally(()=>{t.pending=false});
  }
  async drain(){await this.device.queue.onSubmittedWorkDone();await Promise.all((this.timers||[]).map(t=>t.done))}
  get drawingBufferWidth(){return this.canvas.width}
  get drawingBufferHeight(){return this.canvas.height}
  isContextLost(){return !!this.lost}
  getError(){return this.lost?1:0}
  // QA only. Copy from the current frame before yielding, then map asynchronously.
  async readPixels(x,y,w,h,format,type,dest){
    if(format!==this.RGBA||type!==this.UNSIGNED_BYTE||dest.byteLength<w*h*4)throw Error('Expected RGBA8 readback');
    const d=this.device,stride=Math.ceil(w*4/256)*256,encoder=d.createCommandEncoder();
    const buffer=d.createBuffer({size:stride*h,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
    encoder.copyTextureToBuffer({texture:this.context.getCurrentTexture(),origin:[x,this.canvas.height-y-h,0]},
      {buffer,bytesPerRow:stride},[w,h,1]);
    d.queue.submit([encoder.finish()]);
    try{
      await buffer.mapAsync(GPUMapMode.READ);
      const raw=new Uint8Array(buffer.getMappedRange());
      for(let j=0;j<h;j++)dest.set(raw.subarray(j*stride,j*stride+w*4),(h-j-1)*w*4);
      if(this.format==='bgra8unorm')for(let i=0;i<w*h*4;i+=4){
        const r=dest[i+2];dest[i+2]=dest[i];dest[i]=r;
      }
    }finally{buffer.destroy()}
  }
  getExtension(key){
    if(key==='EXT_color_buffer_float')return {};
    if(key==='EXT_texture_filter_anisotropic')return {TEXTURE_MAX_ANISOTROPY_EXT:16,MAX_TEXTURE_MAX_ANISOTROPY_EXT:17};
    return null;
  }
  getParameter(k){return k===17?16:k===this.MAX_3D_TEXTURE_SIZE?this.device.limits.maxTextureDimension3D:this.device.limits.maxTextureDimension2D}
  createVertexArray(){return {attributes:[]}}
  bindVertexArray(v){this.vao=v||this.defaultVAO}
  deleteVertexArray(){}
  enableVertexAttribArray(){}
  createBuffer(){return {}}
  bindBuffer(k,b){if(k===this.ELEMENT_ARRAY_BUFFER)this.vao.indices=b;else this.buffer=b}
  bufferData(k,data){
    const b=k===this.ELEMENT_ARRAY_BUFFER?this.vao.indices:this.buffer;
    if(b.handle)this.disposal.push(b.handle);
    b.handle=this.device.createBuffer({size:Math.max(4,data.byteLength??data),usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.VERTEX|GPUBufferUsage.INDEX|GPUBufferUsage.STORAGE});
    if(data.byteLength)this.device.queue.writeBuffer(b.handle,0,data);
  }
  bufferSubData(k,offset,source,start=0,len=source.length-start){
    if(this.buffer.epoch===this.epoch)this.submit();
    this.device.queue.writeBuffer(this.buffer.handle,offset,source,start,len);
  }
  vertexAttribPointer(shaderLocation,size,type,normalized,stride,offset){
    const attrs=this.vao.attributes;
    let slot=attrs.find(a=>a.buffer===this.buffer);
    if(!slot){slot={arrayStride:stride||size*4,buffer:this.buffer,attributes:[],stepMode:'vertex'};attrs.push(slot)}
    slot.attributes.push({shaderLocation,offset,format:'float32x'+size});
  }
  vertexAttribDivisor(){this.vao.attributes.at(-1).stepMode='instance'}
  useProgram(p){this.program=p}
  getUniformLocation(p,name){return name}
  uniform1f(n,x){this.uniform(n,[x])}
  uniform1i(n,x){this.uniform(n,[+x])}
  uniform2f(n,x,y){this.uniform(n,[x,y])}
  uniform3fv(n,v){this.uniform(n,v)}
  uniform4iv(n,v){this.uniform(n,v)}
  uniform(n,v){
    const p=this.program,i=p.slots[n];
    if(i===undefined){p.bindings[n]=v[0];p.currentGroup=null;return}
    p.values.set(v,4*i);p.epoch=0;
  }
  activeTexture(unit){this.unit=unit-this.TEXTURE0}
  createTexture(){return {id:++this.serial,params:{}}}
  bindTexture(target,t){this.units[this.unit].set(target,t)}
  texParameteri(k,key,val){this.units[this.unit].get(k).params[key]=val}
  texParameterf(...args){this.texParameteri(...args)}
  texStorage2D(k,m,fmt,w,h){this.texStorage3D(k,m,fmt,w,h,k===this.TEXTURE_CUBE_MAP?6:1)}
  texStorage3D(k,m,fmt,w,h,z){
    const t=this.units[this.unit].get(k),format=this.formats.get(fmt),volume=k===this.TEXTURE_3D;
    const usage=GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST|((volume&&m===1)?0:GPUTextureUsage.RENDER_ATTACHMENT);
    const handle=this.device.createTexture({size:[w,h,z],mipLevelCount:m,format,dimension:volume?'3d':'2d',usage});
    Object.assign(t,{handle,format,w,h,z,m,volume,view:handle.createView(k===this.TEXTURE_CUBE_MAP?{dimension:'cube'}:{})});
  }
  texImage2D(k,m,fmt,format,type,im){
    const w=im.naturalWidth,h=im.naturalHeight;
    this.texStorage2D(k,1+Math.floor(Math.log2(Math.max(w,h))),this.RGBA8,w,h);
    this.texSubImage2D(k,m,0,0,w,h,format,type,im);
  }
  texSubImage2D(k,m,x,y,w,h,fmt,type,data){this.texSubImage3D(k,m,x,y,0,w,h,1,fmt,type,data)}
  texSubImage3D(k,m,x,y,z,w,h,l,fmt,type,data){
    const t=this.units[this.unit].get(k),dest={texture:t.handle,origin:[x,y,z],mipLevel:m};
    // Snapshot a reused atlas canvas before the next draw overwrites it.
    if(data instanceof HTMLCanvasElement)data=data.getContext('2d').getImageData(0,0,w,h).data;
    if(ArrayBuffer.isView(data)){
      const bytesPerRow=data.byteLength/(l*h);
      this.device.queue.writeTexture(dest,data,{bytesPerRow,rowsPerImage:h},[w,h,l]);
    }else this.device.queue.copyExternalImageToTexture({source:data},dest,[w,h,l]);
  }
  deleteTexture(t){if(t?.handle){this.disposal.push(t.handle);for(const p of Object.values(this.programs)){p.groups.clear();p.currentGroup=null}}}
  sampler(t){
    if(t.sampler)return t.sampler;
    const p=t.params,wrap=k=>p[k]===this.CLAMP_TO_EDGE?'clamp-to-edge':'repeat';
    const desc={addressModeU:wrap(this.TEXTURE_WRAP_S),addressModeV:wrap(this.TEXTURE_WRAP_T),addressModeW:wrap(this.TEXTURE_WRAP_R),
      minFilter:p[this.TEXTURE_MIN_FILTER]===this.NEAREST?'nearest':'linear',magFilter:p[this.TEXTURE_MAG_FILTER]===this.NEAREST?'nearest':'linear',
      mipmapFilter:p[this.TEXTURE_MIN_FILTER]===this.LINEAR_MIPMAP_LINEAR?'linear':'nearest',maxAnisotropy:p[16]||1};
    if(p[this.TEXTURE_COMPARE_MODE])desc.compare='less-equal';
    const key=JSON.stringify(desc);
    if(!this.samplers.has(key))this.samplers.set(key,this.device.createSampler(desc));
    return t.sampler=this.samplers.get(key);
  }
  textures(p){
    if(p.currentGroup)return p.currentGroup;
    const items=p.textures.map(t=>t.loadOnly?this.winners:this.units[p.bindings[t.name]||0].get(t.target));
    const key=items.map(t=>t.id).join('/');
    if(!p.groups.has(key)){
      const entries=items.flatMap((t,j)=>{
        const info=p.textures[j],binding=2*j;
        if(info.storage)return [{binding,resource:{buffer:t.storage}}];
        if(info.loadOnly)return [{binding,resource:t.view}];
        return [{binding,resource:t.view},{binding:binding+1,resource:this.sampler(t)}];
      });
      p.groups.set(key,this.device.createBindGroup({layout:p.textureLayout,entries}));
    }
    return p.currentGroup=p.groups.get(key);
  }
  commands(){return this.encoder??=this.device.createCommandEncoder()}
  endPass(){if(this.pass){this.pass.end();this.pass=null}}
  submit(){
    if(!this.encoder)return;
    this.endPass();
    if(this.used)this.device.queue.writeBuffer(this.slots[this.slot].buffer,0,this.frameData,0,this.used);
    this.device.queue.submit([this.encoder.finish()]);
    this.epoch++;this.used=0;this.encoder=null;this.stats.submitted++;
    for(const res of this.disposal)res.destroy();
    this.disposal.length=0;
  }
  // All intermediate images use scene coordinates. Only presentation flips Y.
  copyPass(source,target,format,flip=false,volume=false,depth=1,linear=true){
    const d=this.device,key=['copy',format,flip,volume].join('/');
    let pipe=this.pipelines.get(key);
    if(!pipe){
      const module=d.createShaderModule({code:`
        struct V { @builtin(position) p:vec4f, @location(0) uv:vec3f }
        @vertex fn v(@builtin(vertex_index) i:u32,@builtin(instance_index) z:u32)->V{
          let uv=vec2f(f32(i&2u),f32((i<<1u)&2u));
          return V(vec4f(uv*vec2f(2,-2)+vec2f(-1,1),0,1),vec3f(uv.x,`+(flip?'1.-uv.y':'uv.y')+`,f32(z)+0.5));
        }
        @group(0) @binding(0) var tex: texture_`+(volume?'3d':'2d')+`<f32>;
        @group(0) @binding(1) var samp:sampler;
        @fragment fn f(input:V)->@location(0) vec4f{
          return textureSampleLevel(tex,samp,`+(volume?'vec3f(input.uv.xy,input.uv.z/f32(max(1u,textureDimensions(tex).z/2u)))':'input.uv.xy')+`,0.);
        }`});
      pipe=d.createRenderPipeline({layout:'auto',vertex:{module,entryPoint:'v'},fragment:{module,entryPoint:'f',targets:[{format}]}});
      this.pipelines.set(key,pipe);
    }
    let groups=this.copyGroups.get(source);
    if(!groups){groups=new Map();this.copyGroups.set(source,groups)}
    const groupKey=key+(linear?'/linear':'/nearest');
    let group=groups.get(groupKey);
    if(!group){
      group=d.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[{binding:0,resource:source},{binding:1,resource:linear?this.linear:this.nearest}]});
      groups.set(groupKey,group);this.stats.copyBinds++;
    }else this.stats.copyHits++;
    for(let z=0;z<depth;z++){
      const color={view:target,loadOp:'clear',storeOp:'store'};
      if(volume)color.depthSlice=z;
      const pass=this.commands().beginRenderPass({colorAttachments:[color]});
      if(this.copyBundles&&!volume&&depth===1){
        // The group's cache key already includes pipeline, format and filter.
        // The attachment is supplied at execution, so resize releases old bundles.
        let bundles=this.copyBundles.get(group);
        if(!bundles){
          const enc=d.createRenderBundleEncoder({colorFormats:[format]});
          enc.setPipeline(pipe);enc.setBindGroup(0,group);enc.draw(3);
          bundles=[enc.finish()];this.copyBundles.set(group,bundles);
        }
        pass.executeBundles(bundles);
      }else{pass.setPipeline(pipe);pass.setBindGroup(0,group);pass.draw(3,1,0,z)}
      pass.end();
    }
  }
  generateMipmap(k){
    this.endPass();
    const t=this.units[this.unit].get(k);
    if(!t.mips){
      t.mips=[];
      for(let layer=0;layer<(t.volume?1:t.z);layer++){
        let src;
        for(let j=0;j<t.m;j++){
          const dst=t.handle.createView({baseMipLevel:j,mipLevelCount:1,dimension:t.volume?'3d':'2d',baseArrayLayer:layer,arrayLayerCount:1});
          if(j)t.mips.push([src,dst,t.format,false,t.volume,t.volume?Math.max(1,t.z>>j):1]);
          src=dst;
        }
      }
    }
    for(const args of t.mips)this.copyPass(...args);
  }
  storageTable(texture,values){
    texture.storage=this.device.createBuffer({size:values.byteLength,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
    this.device.queue.writeBuffer(texture.storage,0,values);
  }
  beginVisibility(target){
    this.endPass();
    if(!target.winners){
      const handle=this.device.createTexture({size:[target.w,target.h],format:'r32uint',usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING});
      target.winners={id:++this.serial,handle,view:handle.createView()};
    }
    this.winners=target.winners;
    this.output={color:target.winners.view,format:'r32uint',depth:target.F.depth};
    this.clear(this.COLOR_BUFFER_BIT|(this.options.has('foldDepth')?this.DEPTH_BUFFER_BIT:0));
    this.stats.visibilityFrames=(this.stats.visibilityFrames||0)+1;
  }
  createFramebuffer(){return {}}
  checkFramebufferStatus(){return this.FRAMEBUFFER_COMPLETE}
  deleteFramebuffer(){}
  drawBuffers(){}
  readBuffer(){}
  bindFramebuffer(k,f){
    this.endPass();
    if(k!==this.DRAW_FRAMEBUFFER)this.read=f;
    if(k!==this.READ_FRAMEBUFFER)this.output=f;
  }
  framebufferTexture2D(k,attachment,target,t,level){
    this.endPass();
    const layer=target===this.TEXTURE_2D?0:target-this.TEXTURE_CUBE_MAP_POSITIVE_X;
    const view=t.handle.createView({dimension:'2d',baseArrayLayer:layer,arrayLayerCount:1,mipLevelCount:1,baseMipLevel:level});
    if(attachment===this.DEPTH_ATTACHMENT)this.output.depth=view;
    else Object.assign(this.output,{color:view,texture:t,format:t.format});
  }
  enable(k){this.caps.add(k)}
  disable(k){this.caps.delete(k)}
  scissor(...args){this.clip=args}
  viewport(...args){this.rect=args}
  depthMask(v){this.depthWrite=v}
  colorMask(enabled){this.writes=enabled}
  depthFunc(mode){this.compare=mode}
  polygonOffset(slope,bias){this.bias=bias;this.slope=slope}
  blendFuncSeparate(src,dst,sa,da){
    if(src!==this.SRC_ALPHA||dst!==this.ONE_MINUS_SRC_ALPHA||sa!==this.ZERO||da!==this.ONE)throw Error('Unsupported blend mode');
  }
  clearBufferfv(){this.clear(this.COLOR_BUFFER_BIT)}
  clear(mask){
    this.endPass();
    if(this.caps.has(this.SCISSOR_TEST)&&!this.output.color&&mask===this.DEPTH_BUFFER_BIT){
      // A light atlas tile must retain the other three shadow maps.
      const pass=this.beginPass();
      if(!this.resetDepth){
        const module=this.device.createShaderModule({code:'@vertex fn v(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{return vec4f(vec2f(f32(i&2u),f32((i<<1u)&2u))*2.-1.,1.,1.);}'});
        this.resetDepth=this.device.createRenderPipeline({layout:'auto',vertex:{module},depthStencil:{format:'depth24plus',depthWriteEnabled:true,depthCompare:'always'}});
      }
      pass.setPipeline(this.resetDepth);pass.setScissorRect(...this.clip);pass.draw(3);
    }else this.beginPass(mask);
  }
  beginPass(mask=0){
    if(this.pass)return this.pass;
    const f=this.output||{format:this.format,color:this.context.getCurrentTexture().createView()};
    const desc={colorAttachments:f.color?[{view:f.color,loadOp:mask&1||!this.output?'clear':'load',storeOp:'store'}]:[]};
    if(f.depth)desc.depthStencilAttachment={view:f.depth,depthLoadOp:mask&2?'clear':'load',depthClearValue:1,depthStoreOp:'store'};
    this.boundPipe=this.boundRect=this.boundClip=this.boundTextures=this.boundIndices=null;
    this.boundOffset=-1;this.boundVertices.length=0;
    return this.pass=this.commands().beginRenderPass(desc);
  }
  drawArrays(mode,start,n){
    if(mode===this.POINTS){
      this.uniform('viewportSize',this.rect.slice(2));
      this.draw(this.TRIANGLE_STRIP,4,n,0,false);
    }else this.draw(mode,n,1,start,false);
  }
  drawArraysInstanced(mode,start,n,count){this.draw(mode,n,count,start,false)}
  drawElements(mode,n,type,offset){this.draw(mode,n,1,offset/4,true)}
  drawElementsInstanced(mode,n,type,offset,count){this.draw(mode,n,count,offset/4,true)}
  drawInstanceRanges(n,start,ranges){
    if(!ranges[0])return;
    this.draw(this.TRIANGLES,n,0,start,true,null,ranges);
  }
  draw(mode,n,count,start,indexed,indirect=null,ranges=null){
    const p=this.program,f=this.output,format=f?f.format:this.format;
    const depth=!!f?.depth,test=depth&&this.caps.has(this.DEPTH_TEST);
    const blend=this.caps.has(this.BLEND),bias=this.caps.has(this.POLYGON_OFFSET_FILL)?this.bias:0;
    // Most instance draws share all pipeline state with their predecessor.
    const vertex=this.vao.instanceGroup?p.instanceVariant:p;
    let base=vertex.lastState,key;
    if(!base||base.format!==format||base.depth!==depth||base.test!==test||base.write!==this.depthWrite||
       base.compare!==this.compare||base.writes!==this.writes||base.blend!==blend||base.bias!==bias||base.mode!==mode){
      key=[p.name,!!this.vao.instanceGroup,format,depth,test,this.depthWrite,this.compare,this.writes,blend,bias,mode].join('/');
      base=vertex.variantCache.get(key);
    }
    let attrs=this.vao.attributes;
    if(!attrs.length&&p.dummy)attrs=p.dummy;
    if(!base){
      const targets=format?[{format,writeMask:this.writes?15:0}]:[];
      if(blend)targets[0].blend={color:{srcFactor:'src-alpha',dstFactor:'one-minus-src-alpha'},alpha:{srcFactor:'zero',dstFactor:'one'}};
      const desc={label:key,layout:vertex.layout,vertex:{module:vertex.vs,buffers:attrs},fragment:{module:p.fs,targets},
        primitive:{topology:mode===this.TRIANGLE_STRIP?'triangle-strip':'triangle-list'}};
      if(depth)desc.depthStencil={format:'depth24plus',depthWriteEnabled:test&&this.depthWrite,depthCompare:!test?'always':this.compare===this.LESS?'less':this.compare===this.EQUAL?'equal':'less-equal',depthBias:bias};
      const pipe=this.device.createRenderPipeline(desc);this.pipelines.set(key,pipe);
      base={desc,pipe,variants:new Map(),format,depth,test,write:this.depthWrite,compare:this.compare,
        writes:this.writes,blend,bias,mode};vertex.variantCache.set(key,base);
      if(attrs.length&&!p.dummy)p.dummy=attrs.map(a=>({...a,buffer:{handle:this.padding}}));
    }
    vertex.lastState=base;
    const pipe=this.specialize(p,base);
    if(p.epoch!==this.epoch){
      if(this.used+192>this.frameData.length)this.submit();
      this.frameData.set(p.values,this.used);p.offset=this.used*4;this.used+=192;p.epoch=this.epoch;
    }
    const pass=this.beginPass();
    if(this.vao.instanceGroup)pass.setBindGroup(2,this.vao.instanceGroup);
    const clip=this.caps.has(this.SCISSOR_TEST)?this.clip:this.rect;
    if(this.boundRect!==this.rect){pass.setViewport(...this.rect,0,1);this.boundRect=this.rect}
    if(this.boundClip!==clip){pass.setScissorRect(...clip);this.boundClip=clip}
    if(this.boundPipe!==pipe){pass.setPipeline(pipe);this.boundPipe=pipe}
    if(this.boundOffset!==p.offset){
      this.dynamicOffset[0]=p.offset;
      pass.setBindGroup(0,this.slots[this.slot].group,this.dynamicOffset,0,1);this.boundOffset=p.offset;
    }
    const textures=this.textures(p);
    if(this.boundTextures!==textures){pass.setBindGroup(1,textures);this.boundTextures=textures}
    for(let i=0;i<attrs.length;i++){
      const b=attrs[i].buffer;
      if(this.boundVertices[i]!==b.handle){pass.setVertexBuffer(i,b.handle);this.boundVertices[i]=b.handle}
      b.epoch=this.epoch;
    }
    if(indirect){
      pass.setIndexBuffer(indirect.visible,'uint32');this.boundIndices=indirect.visible;pass.drawIndexedIndirect(indirect.args,0);
    }else if(indexed){
      const indices=this.vao.indices.handle;
      if(indices!==this.boundIndices){pass.setIndexBuffer(indices,'uint32');this.boundIndices=indices}
      if(this.vao.indirectArgs)pass.drawIndexedIndirect(this.vao.indirectArgs,0);
      else if(ranges){
        for(let i=1;i<=ranges[0]*2;i+=2)pass.drawIndexed(n,ranges[i+1]-ranges[i],start,0,ranges[i]);
      }else pass.drawIndexed(n,count,start);
    }else pass.draw(n,count,start);
  }
  blitFramebuffer(...args){
    this.endPass();
    this.copyPass(this.read.color,this.context.getCurrentTexture().createView(),this.format,true,false,1,args.at(-1)===this.LINEAR);
  }
  finish(){
    this.stopTimer();this.submit();this.stats.frames++;this.recordTimer();
    if(this.admitted){
      this.admitted=false;this.inflight++;
      this.stats.peakInflight=Math.max(this.stats.peakInflight,this.inflight);
      this.slot=(this.slot+1)%this.limit;
      this.device.queue.onSubmittedWorkDone().then(()=>this.releaseFrame(true),()=>this.releaseFrame(false));
    }
  }
}
