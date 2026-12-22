// Live terrain and streamed building geometry share the viewer's draw and picking paths.
function createFlintTerrain(host, pcgSource, meshes, changed) {
  let terrainDraw, eye = [0,0,0];
  const sessions = new Set(), features = new Map();
  async function cook(params={}, options={}) {
    const start = performance.now();
    const result = await host.cookPcg(params,options);
    const received = performance.now();
    const count = result.vertexCount, data = result.vertices;
    const positions = new Float32Array(count*3), normals = new Float32Array(count*3);
    const colors = new Uint8Array(count*4);
    for (let i=0;i<count;i++) {
      for (let a=0;a<3;a++) {
        positions[3*i+a]=data[12*i+a];
        normals[3*i+a]=data[12*i+3+a];
        colors[4*i+a]=Math.round(255*Math.max(0,Math.min(1,data[12*i+8+a])));
      }
      colors[4*i+3]=255;
    }
    const source={positions,normals,colors,indices:result.indices,meshlets:result.meshlets};
    if (terrainDraw) meshes.refineMesh(terrainDraw.handle,source);
    else terrainDraw=meshes.importMesh(source);
    changed();
    return {...result, handle:terrainDraw.handle, phases:{...result.phases,
      workerReplyMs:received-start, meshInstallMs:performance.now()-received}};
  }
  async function reload(source,params={},options={}) {
    let bytes=source;
    if (typeof source==="string" || source instanceof URL) {
      const response=await fetch(source,{cache:"no-store"});
      if (!response.ok) throw Error("Terrain module HTTP "+response.status);
      bytes=await response.arrayBuffer();
    }
    return cook(params,{...options,bytes});
  }
  function watch(url,{intervalMs=1000,params={},workers=1,onError=console.warn}={}) {
    if (!Number.isFinite(intervalMs) || intervalMs < 100) throw Error("Invalid reload interval");
    let stopped=false,timer,last;
    async function poll() {
      try {
        const response=await fetch(url,{cache:"no-store"});
        if (!response.ok) throw Error("Terrain module HTTP "+response.status);
        const bytes=await response.arrayBuffer();
        const tag=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes))).join(",");
        if (!stopped && tag!==last) { await reload(bytes,params,{workers}); last=tag; }
      } catch(error) { if (!stopped) onError(error); }
      if (!stopped) timer=setTimeout(poll,intervalMs);
    }
    poll();
    return () => {stopped=true;clearTimeout(timer);};
  }
  function streamTileset(url,{origin=[0,0,0],concurrency=2,idProperty="id"}={}) {
    if (!Number.isInteger(concurrency) || concurrency<1 || concurrency>4 || origin.length!==3 ||
        !origin.every(Number.isFinite)) throw Error("Invalid tileset options");
    const script=URL.createObjectURL(new Blob([globalThis.FLINT_WASM_WORKER_SOURCE],{type:"application/javascript"}));
    const worker=new Worker(script), handles=[];
    let resolve,reject,closed=false,finished=false;
    const done=new Promise((ok,fail)=>{resolve=ok;reject=fail;});
    function finish(error) {
      if (finished) return;
      finished=true; worker.terminate(); URL.revokeObjectURL(script); sessions.delete(worker);
      if (error) reject(error); else resolve(handles.slice());
    }
    function close() {
      if (closed) return;
      closed=true;
      finish(new DOMException("Tileset closed","AbortError"));
      for(const handle of handles) {features.delete(handle);meshes.remove(handle);}
      changed();
    }
    worker.onerror=e=>finish(Error(e.message));
    worker.onmessage=({data})=>{
      try {
        if (data.type==="error") throw Error(data.error);
        if (data.type==="tilesDone") {finish();return;}
        if (data.type!=="tile" || closed) return;
        for (const part of data.parts) {
          const draw=meshes.importMesh(part);
          draw.matrix=part.matrix;
          handles.push(draw.handle);
          features.set(draw.handle,{ids:part.ids,table:part.table,idProperty,url:data.url});
        }
        changed();
      } catch(error) {finish(error);}
    };
    sessions.add(worker);
    worker.postMessage({type:"streamTiles",url:new URL(url,location.href).href,
      bytes:pcgSource(),eye,origin,concurrency});
    return {done,close};
  }
  return {cook,reload,watch,streamTileset,
    setEye(position) {
      if (!sessions.size || position.every((v,i)=>Math.abs(v-eye[i])<0.01)) {if(!sessions.size) eye=position;return;}
      eye=position;
      for (const worker of sessions) worker.postMessage({type:"tileEye",eye});
    },
    feature(handle,triangle) {
      const record=features.get(handle);
      if (!record) return null;
      const batch=record.ids[triangle];
      const properties=Object.fromEntries(Object.entries(record.table).filter(([,v])=>Array.isArray(v)).map(([k,v])=>[k,v[batch]]));
      return {id:properties[record.idProperty]??batch,batch,properties,tile:record.url};
    }
  };
}
