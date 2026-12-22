// Included in the world worker and its reusable terrain workers.
let terrainModule, terrainABI, terrainScript, terrainStandby;
let terrainCalls, terrainMinPages;
let terrainQueue = Promise.resolve();
let useReplacement = false;

function layoutBytes(module) {
  const sections = WebAssembly.Module.customSections(module, "flint.pcg.layout");
  return sections.length === 1 ? new Uint8Array(sections[0]) : null;
}

function sameBytes(a,b) {
  return a === b || (!!a && !!b && a.length === b.length && a.every((v,i)=>v===b[i]));
}

function checkCompiledLayout(ex, memory, probe, expected) {
  const address = ex[probe]();
  const actual = new Uint8Array(memory.buffer,address,expected.length);
  if (!sameBytes(actual,expected)) throw Error("Compiled terrain field layout differs");
}

const lanes = [];
let generation = 0, activeGeneration = 0, scratch;
async function runTerrainJob(script, message, lane = 0) {
  let slot = lanes[lane];
  if (!slot) {
    // A file:// viewer and each nested worker have distinct opaque origins.
    const url = URL.createObjectURL(script);
    try { slot = {worker:new Worker(url),tail:Promise.resolve()}; }
    finally { URL.revokeObjectURL(url); }
    lanes[lane] = slot;
  }
  const request = slot.tail.then(() => new Promise((resolve,reject) => {
    const worker = slot.worker;
    function discard(reason) {
      worker.terminate();
      if (lanes[lane] === slot) lanes[lane] = null;
      reject(Error(reason));
    }
    worker.onerror = event => discard(event.message);
    worker.onmessageerror = () => discard("Terrain worker message failed");
    worker.onmessage = ({data}) => {
      if (data.type === "error") {
        slot.generation = undefined;
        reject(Error(data.error));
      } else {
        slot.generation = message.generation;
        resolve(data);
      }
    };
    if (message.range && slot.generation === message.generation) {
      const {type,range,res,recipe,generation} = message;
      worker.postMessage({type,range,res,recipe,generation});
    } else {
      worker.postMessage(message);
    }
  }));
  slot.tail = request.catch(()=>{});
  return request;
}

async function prepareTerrain(msg) {
  const isRow = !!msg.range;
  if (!scratch || scratch.generation !== msg.generation) {
    const isShared = Boolean(msg.shared);
    const memory = new WebAssembly.Memory({
      initial: msg.minPages,
      maximum: isShared ? Math.max(msg.minPages || 1, 4096) : Math.max(msg.minPages || 1, 256),
      shared: isShared,
    });
    if (!WebAssembly.Module.imports(msg.module).some(i=>i.kind==="memory" && i.module==="env" && i.name==="memory"))
      throw Error("Candidate must import env.memory");
    const ex = (await WebAssembly.instantiate(msg.module,{env:{..._mathEnv,memory}})).exports;
    // The resident module supplies the typed imports. The engine checks actual guest signatures.
    new WebAssembly.Instance(msg.calls,{guest:ex});
    checkCompiledLayout(ex,memory,"flint_pcg_layout_ptr",msg.layout);
    if (ex.flint_pcg_world_size() !== msg.size || ex.flint_pcg_params_size() !== msg.recipe.length)
      throw Error("Incompatible terrain storage");
    const ptr = Math.ceil(Number(ex.__heap_base.value)/64)*64;
    if (!isRow) _ensureWasmMemCapacity(memory,ptr+msg.size);
    scratch = {memory,ex,ptr,generation:msg.generation};
  }
  const {memory,ex,ptr} = scratch;
  if (isRow) {
    const [first,end] = msg.range;
    const count = (end-first)*msg.res;
    const output = Math.ceil((ptr+msg.recipe.length)/16)*16;
    _ensureWasmMemCapacity(memory,output+count*4);
    new Uint8Array(memory.buffer,ptr,msg.recipe.length).set(msg.recipe);
    if (ex.flint_pcg_rows_into(ptr,first,end,output,count)!==count) throw Error("Invalid terrain row range");
    const rows = new Float32Array(memory.buffer,output,count).slice();
    self.postMessage({rows,linearBytes:memory.buffer.byteLength},[rows.buffer]);
    return;
  }
  ex.flint_pcg_init(ptr,0);
  const recipe = new Uint8Array(memory.buffer,ex.flint_pcg_params_ptr(ptr),msg.recipe.length);
  recipe.set(msg.recipe);
  for (const [id,value] of Object.entries(msg.params || {})) {
    if (ex.flint_pcg_set_param(ptr,+id,value)!==0) throw Error("Invalid terrain parameter "+id);
  }
  const start = performance.now();
  const res = ex.flint_pcg_grid_res(ptr);
  const neededLanes = msg.workers === 1 ? 0 : msg.workers;
  while (lanes.length > neededLanes) lanes.pop()?.worker.terminate();
  let linearBytes = memory.buffer.byteLength;
  if (msg.workers === 1) {
    ex.flint_pcg_cook(ptr);
  } else {
    const jobs = [];
    const finalRecipe = recipe.slice();
    for (let i=0; i<msg.workers; i++) {
      const range = [Math.floor(res*i/msg.workers), Math.floor(res*(i+1)/msg.workers)];
      jobs.push(runTerrainJob(msg.script,{...msg,range,recipe:finalRecipe,res},i));
    }
    const parts = await Promise.all(jobs);
    const heights = new Float32Array(memory.buffer, ex.flint_pcg_rows(ptr, 0, 0), res*res);
    let offset = 0;
    for (const part of parts) { heights.set(part.rows, offset); offset += part.rows.length; linearBytes += part.linearBytes; }
    ex.flint_pcg_finish_rows(ptr);
  }
  // Preserve collision state and the active render ranges. The same transferred
  // arrays go on to the renderer after being installed in the physics arena.
  const cooked = performance.now();
  const vertices = ex.flint_pcg_vertex_ptr(ptr);
  const indices = ex.flint_pcg_index_ptr(ptr);
  const instances = ex.flint_pcg_instance_ptr(ptr);
  const header = new Uint8Array(memory.buffer,ptr,vertices-ptr).slice();
  const verts = new Float32Array(memory.buffer,vertices,ex.flint_pcg_vertex_count(ptr)*12).slice();
  const idxs = new Uint32Array(memory.buffer,indices,ex.flint_pcg_index_count(ptr)).slice();
  const insts = new Float32Array(memory.buffer,instances,ex.flint_pcg_instance_count(ptr)*12).slice();
  const rowCopyBytes = msg.workers>1 ? res*res*4*2 : 0;
  self.postMessage({header,verts,idxs,insts,linearBytes,rowCopyBytes, cookMs:cooked-start, packMs:performance.now()-cooked},
                   [header.buffer,verts.buffer,idxs.buffer,insts.buffer]);
}

async function stageTerrain(msg) {
  if (!sharedMemoryBound || !terrainStandby || !terrainABI) throw Error("Terrain reload requires a versioned unified export");
  const module = msg.bytes ? await WebAssembly.compile(msg.bytes) : terrainModule;
  if (!sameBytes(layoutBytes(module),terrainABI)) throw Error("Incompatible terrain layout");
  const workers = msg.workers ?? 1;
  if (![1,2,4].includes(workers)) throw Error("Choose one, two or four terrain workers");
  const size = pcgEx.flint_pcg_world_size();
  const recipe = new Uint8Array(sharedWasmMem.buffer, pcgEx.flint_pcg_params_ptr(pcgPtr), pcgEx.flint_pcg_params_size()).slice();
  const nextGeneration = msg.bytes ? ++generation : activeGeneration;
  const dispatched = performance.now();
  const result = await runTerrainJob(terrainScript, {type:"prepareTerrain", module, size,
    workers, calls:terrainCalls, minPages:terrainMinPages, shared: Boolean(typeof FLINT_WASM_MANIFEST !== "undefined" && FLINT_WASM_MANIFEST.atomics), layout:terrainABI, generation:nextGeneration, params:msg.params, recipe, script:terrainScript});
  const received = performance.now();
  const {header,verts,idxs,insts} = result;
  const target = terrainStandby;
  const vertexPtr = pcgEx.flint_pcg_vertex_ptr(target), indexPtr = pcgEx.flint_pcg_index_ptr(target);
  const instancePtr = pcgEx.flint_pcg_instance_ptr(target);
  if (header.length!==vertexPtr-target || verts.byteLength>indexPtr-vertexPtr ||
      idxs.byteLength>instancePtr-indexPtr || insts.byteLength>target+size-instancePtr)
    throw Error("Invalid staged terrain ranges");
  const buf = sharedWasmMem.buffer;
  new Uint8Array(buf,target,header.length).set(header);
  new Float32Array(buf,vertexPtr,verts.length).set(verts);
  new Uint32Array(buf,indexPtr,idxs.length).set(idxs);
  new Float32Array(buf,instancePtr,insts.length).set(insts);
  if (worldEx.flint_world_attach_pcg(worldPtr, terrainStandby) !== 0) throw Error("Terrain attachment failed");
  [pcgPtr, terrainStandby] = [terrainStandby, pcgPtr];
  terrainModule = module;
  useReplacement = true;
  activeGeneration = nextGeneration;
  return {verts,idxs,insts,linearBytes:sharedWasmMem.buffer.byteLength+result.linearBytes,
          phases:{cookMs:result.cookMs,packMs:result.packMs,coordinatorRoundTripMs:received-dispatched,
                  attachMs:performance.now()-received},
          copyBytes:2*(header.length+verts.byteLength+idxs.byteLength+insts.byteLength)+result.rowCopyBytes};
}
