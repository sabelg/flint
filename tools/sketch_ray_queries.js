// One workgroup per world-space ray. Each lane tests a stripe of the mesh.
// Project onto the same ray basis as the CPU picker, including for flattened meshes.
const flintRayKernel = `
@group(0) @binding(0) var<storage,read> p: array<f32>;
@group(0) @binding(1) var<storage,read> indices: array<u32>;
@group(0) @binding(2) var<storage,read> rows: array<vec4f>;
@group(0) @binding(3) var<storage,read_write> distances: array<f32>;
var<workgroup> hits: array<f32,64>;
fn project(i:u32, r:u32) -> vec3f {
  let vertex = vec4f(p[i*3], p[i*3+1], p[i*3+2], 1);
  return vec3f(dot(vertex, rows[r]), dot(vertex, rows[r+1]), dot(vertex, rows[r+2]));
}
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let r = group.x*3;
  var best = 3.402823e38;
  for (var i=lane*3; i+2<arrayLength(&indices); i+=192) {
    let a=project(indices[i],r); let b=project(indices[i+1],r); let c=project(indices[i+2],r);
    let w=vec3f(b.x*c.y-b.y*c.x,c.x*a.y-c.y*a.x,a.x*b.y-a.y*b.x);
    let area=w.x+w.y+w.z;
    if (area!=0 && (all(w>=vec3f(0)) || all(w<=vec3f(0)))) {
      let t=dot(w,vec3f(a.z,b.z,c.z))/area;
      if(t>=0) { best=min(t,best); }
    }
  }
  hits[lane]=best;
  workgroupBarrier();
  for(var step=32u; step>0u; step/=2u) {
    if(lane<step) {hits[lane]=min(hits[lane],hits[lane+step]);}
    workgroupBarrier();
  }
  if(lane==0) { distances[group.x]=select(hits[0],-1.0,hits[0]>=3.402823e38); }
}`;

function createFlintRayQueries(geometry) {
  let deviceState, previousQuery = Promise.resolve();
  async function initialize() {
    const adapter = await navigator.gpu?.requestAdapter();
    if (!adapter) return null;
    const device = await adapter.requestDevice();
    const state = {device, cached: null};
    const release = event => { if (!event.persisted) device.destroy(); };
    window.addEventListener("pagehide", release);
    device.lost.then(() => {
      state.lost = true;
      deviceState = null;
      window.removeEventListener("pagehide", release);
    });
    try {
      state.pipeline = await device.createComputePipelineAsync({
        layout:"auto", compute:{module:device.createShaderModule({code:flintRayKernel}), entryPoint:"main"}
      });
    } catch (error) { device.destroy(); throw error; }
    return state;
  }
  function rowsFor(matrix, rays) {
    const rows = new Float32Array(12*rays.length);
    rays.forEach(([ox,oy,oz,dx,dy,dz], i) => {
      const len = Math.hypot(dx,dy,dz);
      dx/=len; dy/=len; dz/=len;
      const across = Math.abs(dz)<0.9 ? [dy,-dx,0] : [-dz,0,dx];
      const [a,b,c] = across;
      const axes = [across, [dy*c-dz*b, dz*a-dx*c, dx*b-dy*a], [dx,dy,dz]];
      axes.forEach(([x,y,z], axis) => {
        let offset = i*12+axis*4;
        for(let j=0;j<16;j+=4) rows[offset++]=x*matrix[j]+y*matrix[j+1]+z*matrix[j+2];
        rows[offset-1] -= x*ox+y*oy+z*oz;
      });
    });
    return rows;
  }
  async function compute(mesh, matrix, rays) {
    const state = await (deviceState ??= initialize().catch(error => { deviceState=null; throw error; }));
    if (!state || state.lost) throw Error("WebGPU unavailable");
    const {device} = state;
    device.pushErrorScope("out-of-memory");
    device.pushErrorScope("validation");
    try {
      return await submit(state,mesh,matrix,rays);
    } finally {
      const invalid = await device.popErrorScope();
      const exhausted = await device.popErrorScope();
      if (invalid || exhausted) {
        state.cached?.positions.destroy();
        state.cached?.indices.destroy();
        state.cached=null;
        throw Error((invalid || exhausted).message);
      }
    }
  }
  async function submit(state, mesh, matrix, rays) {
    const {device,pipeline} = state;
    function upload(data) {
      if (data.byteLength > device.limits.maxStorageBufferBindingSize) throw Error("Mesh exceeds WebGPU storage limits");
      const buffer = device.createBuffer({size:data.byteLength, usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_DST});
      device.queue.writeBuffer(buffer,0,data);
      return buffer;
    }
    let cache = state.cached;
    if (!cache || cache.mesh!==mesh || cache.position!==mesh.positionRevision || cache.topology!==mesh.topologyRevision) {
      cache?.positions.destroy();
      cache?.indices.destroy();
      state.cached=null;
      const positions=upload(mesh.source.positions);
      try {
        const indices=upload(mesh.source.indices?.length ? mesh.source.indices : Uint32Array.from({length:mesh.vertices},(_,i)=>i));
        cache=state.cached={mesh, positions, indices, position:mesh.positionRevision, topology:mesh.topologyRevision};
      } catch(error) { positions.destroy(); throw error; }
    }
    const temp=[];
    try {
      const inputs=upload(rowsFor(matrix,rays)); temp.push(inputs);
      const size=4*rays.length;
      const result=device.createBuffer({size,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}); temp.push(result);
      const read=device.createBuffer({size,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST}); temp.push(read);
      const buffers=[cache.positions,cache.indices,inputs,result];
      const group=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),
        entries:buffers.map((buffer,binding)=>({binding,resource:{buffer}}))});
      const encoder=device.createCommandEncoder();
      const pass=encoder.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0,group); pass.dispatchWorkgroups(rays.length); pass.end();
      encoder.copyBufferToBuffer(result,0,read,0,size);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      return new Float32Array(read.getMappedRange().slice(0));
    } finally { for(const buffer of temp) buffer.destroy(); }
  }
  return async function query(draw, rays, {backend="cpu"}={}) {
    if (!["cpu","webgpu"].includes(backend)) throw Error("Unknown ray backend");
    if (!Array.isArray(rays) || rays.length>65535 || !rays.every(ray=>ray?.length===6 &&
        Array.from(ray).every(Number.isFinite) && Math.hypot(ray[3],ray[4],ray[5])>0)) throw TypeError("Expected up to 65535 nonzero world-space rays");
    const mesh=geometry[draw.id];
    let fallback;
    if(backend==="webgpu" && rays.length && mesh.vertices>=3) {
      const run=previousQuery.then(()=>compute(mesh,draw.matrix,rays));
      previousQuery=run.catch(()=>{});
      try { return {backend, distances:await run}; } catch(error) { fallback=String(error.message); }
    }
    const picker=createFlintPicker(geometry,[draw],()=>draw);
    return {backend:"cpu", fallback, distances: Float32Array.from(rays,ray=>picker.intersect(...ray,()=>draw)?.values[3] ?? -1)};
  };
}
