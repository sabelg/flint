// Consecutive ranges keep the original index order. Generate these once at
// upload for large static indexed meshes without authored cluster metadata.
// Skip poor partitions, where the cost of indirect commands dominates.
function flintBuildMeshlets(mesh, groupTriangles=256) {
  const {positions:p,indices:idx}=mesh.source;
  if(mesh.mutable||!idx||idx.length<groupTriangles*12||idx.length>16777215||
     idx.length%3||!Number.isInteger(groupTriangles)||groupTriangles<1)return null;
  const stride=groupTriangles*3,n=Math.ceil(idx.length/stride);
  if(n>512)return null;
  const data=new Float32Array(n*8);
  let area=0, ax=Infinity,ay=Infinity,az=Infinity,bx=-Infinity,by=-Infinity,bz=-Infinity;
  for(let i=0;i<n;i++){
    let x0=Infinity,y0=Infinity,z0=Infinity,x1=-Infinity,y1=-Infinity,z1=-Infinity;
    const start=i*stride,end=Math.min(idx.length,start+stride);
    for(let j=start;j<end;j++){
      const k=idx[j]*3,x=p[k],y=p[k+1],z=p[k+2];
      x0=Math.min(x0,x);y0=Math.min(y0,y);z0=Math.min(z0,z);
      x1=Math.max(x1,x);y1=Math.max(y1,y);z1=Math.max(z1,z);
    }
    ax=Math.min(ax,x0);ay=Math.min(ay,y0);az=Math.min(az,z0);
    bx=Math.max(bx,x1);by=Math.max(by,y1);bz=Math.max(bz,z1);
    const x=x1-x0,y=y1-y0,z=z1-z0;
    area+=x*y+x*z+y*z;
    data.set([x0,y0,z0,start,x1,y1,z1,end-start],8*i);
  }
  const x=bx-ax,y=by-ay,z=bz-az;
  return area<n*.6*(x*y+x*z+y*z)?data:null;
}

// Automatic clusters are useful on large, partially clipped meshes. Probe
// their local bounds before paying for an indirect command per cluster.
// Manual ranges remain under the author's control.
function flintSelectMeshlets(items, geometry, planes, candidates, budget=64) {
  const selected=[];
  for(let i=0;i<items.length;i++){
    const item=items[i],draw=item.draw,gpu=item.gpuMesh;
    item.clusterStart=undefined;
    if(item.isInstancedBatch||(draw.customShaderId??-1)>=0||!gpu.indexCount)continue;
    if(!gpu.automaticMeshlets){
      if(gpu.meshlets?.length)selected.push(item);
      continue;
    }
    if(!planes||!candidates?.has(draw)||items[i-1]?.gpuMesh===gpu||items[i+1]?.gpuMesh===gpu||
       gpu.indexCount<12288||budget<4)continue;
    if(gpu.meshlets===undefined){
      // Cap the command count even for million-triangle geometry.
      const group=Math.max(1024,Math.ceil(gpu.indexCount/48));
      gpu.meshlets=flintBuildMeshlets(geometry[draw.id],group);
    }
    const boxes=gpu.meshlets;
    if(!boxes||boxes.length/8>budget)continue;
    const m=draw.matrix,n=boxes.length/8;
    let rejected=0;
    for(let j=0;j<boxes.length;j+=8){
      const x=(boxes[j]+boxes[j+4])/2,y=(boxes[j+1]+boxes[j+5])/2,z=(boxes[j+2]+boxes[j+6])/2;
      const ex=(boxes[j+4]-boxes[j])/2,ey=(boxes[j+5]-boxes[j+1])/2,ez=(boxes[j+6]-boxes[j+2])/2;
      for(const p of planes){
        const u=p[0],v=p[1],w=p[2];
        const a=u*m[0]+v*m[1]+w*m[2],b=u*m[4]+v*m[5]+w*m[6],c=u*m[8]+v*m[9]+w*m[10];
        const d=u*m[12]+v*m[13]+w*m[14]+p[3];
        if(a*x+b*y+c*z+d+Math.abs(a)*ex+Math.abs(b)*ey+Math.abs(c)*ez<-.0001){rejected++;break;}
      }
      // Four samples are enough to decide whether to dispatch. The GPU
      // always tests all boxes and remains the authority for visibility.
      if(j>=24)break;
    }
    if(rejected<2)continue;
    budget-=n;selected.push(item);
  }
  return selected;
}

// Conservative clip-space bounds for authored and generated index ranges.
function createFlintMeshletPass(device,frame,transforms) {
  let hierarchy, pipeline, bounds, commands, group, capacity=0, lastCount=0;
  let staging, integers, boundCount=0;
  const cached=[],slots=[];
  function prepare(encoder,items,transfers=null) {
    lastCount=0;
    if (!device.features?.has("indirect-first-instance")) return null;
    let count=0;
    for (const item of items) {
      item.clusterStart=undefined;
      const n=((item.occlusionBox||item.gpuMesh.meshlets)?.length || 0)/8;
      if(!Number.isInteger(n))return null;
      if (n) {item.clusterStart=count;count+=n;}
    }
    if (!count || count*48>device.limits.maxStorageBufferBindingSize ||
        Math.ceil(count/64)>device.limits.maxComputeWorkgroupsPerDimension) return null;
    if(!pipeline) pipeline=device.createComputePipeline({
      layout:"auto",compute:{entryPoint:"main",module:device.createShaderModule({code:`
struct Transform { model:mat4x4f, normal0:vec4f, normal1:vec4f, normal2:vec4f }
struct Cluster { lo:vec4f, hi:vec4f, draw:vec4u }
struct Args { count:u32, instances:u32, first:u32, base:i32, slot:u32 }
@group(0) @binding(0) var<uniform> vp:mat4x4f;
@group(0) @binding(1) var<storage,read> transform:array<Transform>;
@group(0) @binding(2) var<storage,read> clusters:array<Cluster>;
@group(0) @binding(3) var<storage,read_write> args:array<Args>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3u) {
  let i=gid.x;
  if(i>=arrayLength(&clusters)) {return;}
  let c=clusters[i]; let m=vp*transform[c.draw.x].model;
  // The support radius in the plane normal direction gives the exact
  // maximum over all eight corners, even with shear or mirrored scales.
  let t=transpose(m);
  let center=(c.hi.xyz+c.lo.xyz)*0.5;
  let extent=(c.hi.xyz-c.lo.xyz)*0.5;
  let planes=array<vec4f,6>(t[3]+t[0],t[3]-t[0],t[3]+t[1],t[3]-t[1],t[2],t[3]-t[2]);
  var visible=1u;
  for(var j=0u;j<6u;j++){
    let plane=planes[j];
    let r=dot(abs(plane.xyz),extent);
    let margin=1e-5*(1.+dot(abs(plane.xyz),abs(center))+abs(plane.w)+r);
    if(dot(plane.xyz,center)+plane.w+r < -margin){visible=0u;break;}
  }
  args[i]=Args(u32(c.hi.w),visible,u32(c.lo.w),0,c.draw.x);
}`})}});
    if(count>capacity) {
      if(transfers)transfers.retire(bounds,commands);
      else{bounds?.destroy();commands?.destroy();}
      capacity=count;
      bounds=device.createBuffer({size:count*48,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
      commands=device.createBuffer({size:count*20,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_SRC});
      staging=new Float32Array(count*12);integers=new Uint32Array(staging.buffer);
      cached.length=slots.length=boundCount=0;
    }
    if(count!==boundCount){
      // arrayLength must reflect the live count after a larger frame.
      group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
        {binding:0,resource:{buffer:frame}},{binding:1,resource:{buffer:transforms}},
        {binding:2,resource:{buffer:bounds,size:count*48}},
        {binding:3,resource:{buffer:commands,size:count*20}}]});
      boundCount=count;
    }
    let dirty=count,end=0;
    for(const item of items)if(item.clusterStart!==undefined){
      const boxes=item.occlusionBox||item.gpuMesh.meshlets,start=item.clusterStart;
      // Uploaded meshlet arrays are immutable. A new mesh or slot forces an
      // upload even if it occupies the same number of records.
      if(cached[start]===boxes&&slots[start]===item.slot&&start+boxes.length/8<=cached.length)continue;
      const next=start+boxes.length/8;
      dirty=Math.min(dirty,start);end=Math.max(end,next);
      for(let i=start;i<next;i++){
        const offset=i*12;
        for(let k=0;k<8;k++)staging[offset+k]=boxes[(i-start)*8+k];
        integers[offset+8]=item.slot;
        cached[i]=undefined;
      }
      cached[start]=boxes;slots[start]=item.slot;
    }
    cached.length=slots.length=count;
    if(end>dirty){
      if(transfers)transfers.write(bounds,dirty*48,integers,dirty*12,(end-dirty)*12);
      else device.queue.writeBuffer(bounds,dirty*48,staging,dirty*12,(end-dirty)*12);
    }
    const pass=encoder.beginComputePass({label:"meshletVisibility"});
    pass.setPipeline(pipeline);pass.setBindGroup(0,group);pass.dispatchWorkgroups(Math.ceil(count/64));pass.end();
    lastCount=count;
    return {commands,count};
  }
  async function visibility() {
    const count=lastCount;
    if (!count) return {visible:0,total:0};
    const buffer=device.createBuffer({size:count*20,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
    try {
      const encoder=device.createCommandEncoder();
      encoder.copyBufferToBuffer(commands,0,buffer,0,count*20);
      device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      const args=new Uint32Array(buffer.getMappedRange());
      let visible=0;
      for (let i=0;i<count;i++) visible+=args[i*5+1];
      return {visible,total:count};
    } finally { buffer.destroy(); }
  }
  function occlude(encoder,depth,w,h){
    if(!lastCount||device.limits.maxStorageBuffersPerShaderStage<5)return false;
    hierarchy??=createFlintDepthHierarchy(device,frame,transforms);
    return hierarchy.encode(encoder,depth,w,h,bounds,commands,lastCount);
  }
  function resetRanges(){cached.length=slots.length=0;}
  return {prepare,visibility,occlude,resetRanges,destroy(){hierarchy?.destroy();bounds?.destroy();commands?.destroy();cached.length=slots.length=0;}};
}

// Only immutable indexed triangles with ordinary, affine transforms qualify.
// A range can cover one entire object or one of its authored meshlets.
function flintOcclusionRanges(items,eligible,force){
  const selected=new Set(eligible);
  for(const item of items){
    const m=item.gpuMesh;
    if((item.draw.customShaderId??-1)>=0||selected.has(item)||item.isInstancedBatch||m.staging||!m.indexCount||
       m.indexCount>16777215||(!force&&m.indexCount<768))continue;
    if(!m.occlusionBox){
      const p=m.source.positions;
      let a=Infinity,b=Infinity,c=Infinity,d=-Infinity,e=-Infinity,f=-Infinity;
      for(let k=0;k<p.length;k+=3){
        a=Math.min(a,p[k]);b=Math.min(b,p[k+1]);c=Math.min(c,p[k+2]);
        d=Math.max(d,p[k]);e=Math.max(e,p[k+1]);f=Math.max(f,p[k+2]);
      }
      if(!Number.isFinite(a+b+c+d+e+f))continue;
      m.occlusionBox=new Float32Array([a,b,c,0,d,e,f,m.indexCount]);
    }
    item.occlusionBox=m.occlusionBox;
    eligible.push(item);
  }
  return items.some(it=>selected.has(it)||it.occlusionBox);
}

// Normal Z, clear = 1. Each cell stores the furthest occupied sample,
// including the clear value. Round dimensions up at both reductions. A
// rectangle may be rejected only when every overlapped cell is in front.
function createFlintDepthHierarchy(device,frame,transforms){
  const module=device.createShaderModule({label:"flint-depth-hierarchy",code:`
struct Model { model:mat4x4f, a:vec4f, b:vec4f, c:vec4f }
struct Box { lo:vec4f, hi:vec4f, draw:vec4u }
struct Args { count:u32, instances:u32, first:u32, base:i32, slot:u32 }
@group(0) @binding(0) var depth:texture_depth_2d;
@group(0) @binding(1) var<storage,read_write> fine:array<f32>;
@group(0) @binding(2) var<storage,read_write> coarse:array<f32>;
@group(0) @binding(3) var<uniform> vp:mat4x4f;
@group(0) @binding(4) var<storage,read> models:array<Model>;
@group(0) @binding(5) var<storage,read> boxes:array<Box>;
@group(0) @binding(6) var<storage,read_write> args:array<Args>;
var<workgroup> furthest:atomic<u32>;
@compute @workgroup_size(8,8) fn tiles(@builtin(global_invocation_id) p:vec3u,
    @builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let size=textureDimensions(depth);
  if(all(p.xy<size)){atomicMax(&furthest,bitcast<u32>(textureLoad(depth,vec2i(p.xy),0)));}
  workgroupBarrier();
  if(lane==0u){fine[g.y*((size.x+7u)/8u)+g.x]=bitcast<f32>(atomicLoad(&furthest));}
}
@compute @workgroup_size(8,8) fn blocks(@builtin(global_invocation_id) p:vec3u,
    @builtin(workgroup_id) g:vec3u,@builtin(local_invocation_index) lane:u32){
  let size=(textureDimensions(depth)+7u)/8u;
  if(all(p.xy<size)){atomicMax(&furthest,bitcast<u32>(fine[p.y*size.x+p.x]));}
  workgroupBarrier();
  if(lane==0u){coarse[g.y*((size.x+7u)/8u)+g.x]=bitcast<f32>(atomicLoad(&furthest));}
}
@compute @workgroup_size(64) fn reject(@builtin(global_invocation_id) gid:vec3u){
  let i=gid.x;
  if(i>=arrayLength(&boxes)||args[i].instances==0u){return;}
  let box=boxes[i];let model=models[box.draw.x].model;
  let size=textureDimensions(depth);
  var lo=vec2f(1.);var hi=vec2f(-1.);var nearest=1.;
  for(var j=0u;j<8u;j++){
    let local=select(box.lo.xyz,box.hi.xyz,(vec3u(j)&vec3u(1,2,4))!=vec3u(0));
    let w=(model*vec4f(local,1.)).xyz;
    let q=vp*vec4f(w,1.);
    // Near-plane crossings and numerically ill-conditioned projections
    // stay visible. Project all corners to include rotation and shear.
    if(!(q.w>1e-4 && q.z>0. && q.w>1e-5*max(1.,dot(abs(w),vec3f(1.))))){return;}
    let ndc=q.xyz/q.w;
    lo=min(lo,ndc.xy);hi=max(hi,ndc.xy);nearest=min(nearest,ndc.z);
  }
  if(any(lo>hi)||nearest<=0.0001){return;}
  let first=vec2u(max(vec2f(0.),(vec2f(lo.x,-hi.y)*.5+.5)*vec2f(size)-2.));
  let last=vec2u(min(vec2f(size-1u),(vec2f(hi.x,-lo.y)*.5+.5)*vec2f(size)+2.));
  let span=select(8u,64u,any(last-first>vec2u(56)));
  let a=first/span;let b=last/span;
  if(any(a>b)||(b.x-a.x+1u)*(b.y-a.y+1u)>256u){return;}
  let stride=(size.x+span-1u)/span;
  for(var y=a.y;y<=b.y;y++){
    for(var x=a.x;x<=b.x;x++){
      let k=y*stride+x;var z=1.;
      if(span==8u){z=fine[k];}else{z=coarse[k];}
      if(!(z<nearest-0.0001)){return;}
    }
  }
  args[i].instances=0u;
}`});
  const pipelines=["tiles","blocks","reject"].map(entryPoint=>
    device.createComputePipeline({layout:"auto",compute:{module,entryPoint}}));
  let fine,coarse,lastDepth,lastBounds,lastCommands,lastCount,groups;
  function destroy(){
    fine?.destroy();coarse?.destroy();
    fine=coarse=lastDepth=lastBounds=lastCommands=groups=null;
  }
  function encode(encoder,depth,w,h,bounds,commands,count){
    const x=Math.ceil(w/8),y=Math.ceil(h/8),u=Math.ceil(x/8),v=Math.ceil(y/8);
    if(!count||x*y*4>device.limits.maxStorageBufferBindingSize)return false;
    if(depth!==lastDepth){
      destroy();
      fine=device.createBuffer({size:x*y*4,usage:GPUBufferUsage.STORAGE});
      coarse=device.createBuffer({size:u*v*4,usage:GPUBufferUsage.STORAGE});
      lastDepth=depth;
    }
    if(bounds!==lastBounds||commands!==lastCommands||count!==lastCount){
      const all=[depth,{buffer:fine},{buffer:coarse},{buffer:frame},{buffer:transforms},
        {buffer:bounds,size:count*48},{buffer:commands,size:count*20}];
      groups=pipelines.map((pipeline,i)=>device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
        entries:all.slice(0,[2,3,7][i]).map((resource,binding)=>({binding,resource}))}));
      lastBounds=bounds;lastCommands=commands;lastCount=count;
    }
    const pass=encoder.beginComputePass({label:"hierarchicalZ"});
    for(let i=0;i<3;i++){
      pass.setPipeline(pipelines[i]);pass.setBindGroup(0,groups[i]);
      pass.dispatchWorkgroups(i===0?x:i===1?u:Math.ceil(count/64),i===0?y:i===1?v:1);
    }
    pass.end();
    return true;
  }
  return {encode,destroy};
}
