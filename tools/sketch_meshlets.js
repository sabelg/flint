// Conservative clip-space bounds for Mojo's consecutive, <=64-triangle clusters.
function createFlintMeshletPass(device,frame,transforms) {
  let pipeline, bounds, commands, group, capacity=0, lastCount=0;
  function prepare(encoder,items) {
    lastCount=0;
    if (!device.features?.has("indirect-first-instance")) return null;
    let count=0;
    for (const item of items) {
      const n=(item.gpuMesh.meshlets?.length || 0)/8;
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
  var outside=63u;
  for(var j=0u;j<8u;j++) {
    let p=m*vec4f(select(c.lo.xyz,c.hi.xyz,(vec3u(j)&vec3u(1,2,4))!=vec3u(0)),1);
    var mask=select(0u,1u,p.x < -p.w) | select(0u,2u,p.x > p.w);
    mask |= select(0u,4u,p.y < -p.w) | select(0u,8u,p.y > p.w);
    mask |= select(0u,16u,p.z < -p.w) | select(0u,32u,p.z > p.w);
    outside &= mask;
  }
  args[i]=Args(u32(c.hi.w),select(0u,1u,outside==0u),u32(c.lo.w),0,c.draw.x);
}`})}});
    if(count>capacity) {
      bounds?.destroy();commands?.destroy();capacity=count;
      bounds=device.createBuffer({size:count*48,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
      commands=device.createBuffer({size:count*20,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.INDIRECT|GPUBufferUsage.COPY_SRC});
      group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:
        [frame,transforms,bounds,commands].map((buffer,binding)=>({binding,resource:{buffer}}))});
    }
    const data=new Float32Array(count*12), integers=new Uint32Array(data.buffer);
    for (const item of items) if(item.clusterStart!==undefined) {
      const boxes=item.gpuMesh.meshlets;
      for(let i=0;i<boxes.length/8;i++) {
        const offset=(item.clusterStart+i)*12;
        data.set(boxes.subarray(i*8,i*8+8),offset); integers[offset+8]=item.slot;
      }
    }
    device.queue.writeBuffer(bounds,0,data);
    const pass=encoder.beginComputePass();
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
  return {prepare,visibility,destroy(){bounds?.destroy();commands?.destroy();}};
}
