// Dedicated 3D Tiles worker. The UI and physics worker never wait for tile I/O.
let tileEye = [0, 0, 0];
const yToZ = [1,0,0,0, 0,0,1,0, 0,-1,0,0, 0,0,0,1];
const zToY = [1,0,0,0, 0,0,-1,0, 0,1,0,0, 0,0,0,1];

async function tileResource(url, decode) {
  let file, bytes;
  try {
    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle("flint-tiles-v1", {create:true});
    const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(url));
    const key = Array.from(new Uint8Array(digest), v=>v.toString(16).padStart(2,"0")).join("");
    file = await dir.getFileHandle(key, {create:true});
  } catch {}
  try {
    const response = await fetch(url);
    if (!response.ok) throw Error("HTTP " + response.status);
    bytes = await response.arrayBuffer();
  } catch (error) {
    const cached = file && await file.getFile();
    if (!cached?.size) throw error;
    return decode(await cached.arrayBuffer());
  }
  const result = decode(bytes);
  if (file) {
    try {
      const writer = await file.createWritable();
      await writer.write(bytes);
      await writer.close();
    } catch {}
  }
  return result;
}

function tileContents(tileset, url, origin) {
  if (!tileset.root || !origin.every(Number.isFinite)) throw Error("Invalid tileset or local origin");
  const queue = [];
  function visit(tile, parent, depth, inherited) {
    if (depth > 128) throw Error("Tileset nesting exceeds limit");
    const local = tile.transform || flintModelMatrix();
    if (local.length !== 16 || !local.every(Number.isFinite)) throw Error("Invalid tile transform");
    const matrix = flintModelProduct(parent,local,new Float64Array(16)), children = tile.children || [];
    const refine = (tile.refine || inherited).toUpperCase();
    const uri = tile.content?.uri || tile.content?.url;
    if (uri && (!children.length || refine === "ADD")) {
      const center = tile.boundingVolume?.sphere || tile.boundingVolume?.box || [0,0,0];
      const xyz = [0,1,2].map(i=>matrix[i]*center[0]+matrix[4+i]*center[1]+matrix[8+i]*center[2]+matrix[12+i]);
      queue.push({url:new URL(uri,url).href, matrix, center:xyz});
    }
    for (const child of children) visit(child,matrix,depth+1,refine);
  }
  visit(tileset.root, flintModelProduct(zToY,flintModelMatrix(origin.map(x=>-x)),new Float64Array(16)),0,"REPLACE");
  return queue;
}

function tileDecoder(ex, memory) {
  const base = (Number(ex.__heap_base.value)+63)&~63;
  function unpack(bytes, offset, stride, a, width, out) {
    const len = out.byteLength, input = bytes.byteLength - offset;
    if (!Number.isSafeInteger(offset) || offset<0 || input<1 || !Number.isSafeInteger(stride) ||
        stride<1 || stride>252 || input+len>128*1024*1024) throw Error("Invalid tile accessor");
    const dst = (base+input+3)&~3;
    _ensureWasmMemCapacity(memory,dst+len);
    new Uint8Array(memory.buffer,base,input).set(bytes.subarray(offset));
    if (ex.flint_decode_accessor(base,input,stride,a.count,width,a.componentType,+!!a.normalized,dst)!==a.count)
      throw Error("Mojo rejected tile accessor");
    out.set(new out.constructor(memory.buffer,dst,out.length));
  }
  return (buffer,tile) => {
    const v = new DataView(buffer);
    if (buffer.byteLength<28 || v.getUint32(0,true)!==0x6d643362 || v.getUint32(4,true)!==1 ||
        v.getUint32(8,true)!==buffer.byteLength) throw Error("Expected b3dm v1");
    const json = (p,n)=>n ? JSON.parse(new TextDecoder().decode(new Uint8Array(buffer,p,n)).trimEnd()) : {};
    const ft=v.getUint32(12,true), fb=v.getUint32(16,true), bt=v.getUint32(20,true), bb=v.getUint32(24,true);
    if (28+ft+fb+bt+bb>=buffer.byteLength) throw Error("Incomplete b3dm");
    const feature=json(28,ft), table=json(28+ft+fb,bt), rtc=feature.RTC_CENTER || [0,0,0];
    if (!Number.isSafeInteger(feature.BATCH_LENGTH) || feature.BATCH_LENGTH < 0 ||
        !Array.isArray(rtc) || rtc.length !== 3 || !rtc.every(Number.isFinite))
      throw Error("Invalid b3dm feature table or unsupported binary RTC_CENTER");
    const glb=parseFlintGLB(buffer.slice(28+ft+fb+bt+bb),unpack);
    const graph=flintModelGraph(glb), world=graph.pose(null,0).world, parts=[];
    const matrix=flintModelProduct(flintModelProduct(tile.matrix,flintModelMatrix(rtc)),yToZ);
    for (const n of graph.order) {
      const mesh=glb.doc.meshes?.[glb.doc.nodes[n].mesh];
      for (const prim of mesh?.primitives || []) {
        if ((prim.mode??4)!==4) throw Error("Only indexed or unindexed triangles are supported");
        const positions=glb.data(prim.attributes.POSITION,"VEC3"), nv=positions.length/3;
        const indices=prim.indices==null ? Uint32Array.from({length:nv},(_,i)=>i) : Uint32Array.from(glb.data(prim.indices,"SCALAR"));
        const attr=prim.attributes._BATCHID ?? prim.attributes.BATCHID;
        if (attr==null && feature.BATCH_LENGTH>1) throw Error("Missing building batch IDs");
        const batch=attr==null ? null : glb.data(attr,"SCALAR");
        const meshlets=geometryBounds(ex,memory,base,positions,3,indices);
        const ids=new Uint32Array(indices.length/3);
        for (let t=0;t<ids.length;t++) {
          const id=batch?.[indices[3*t]] ?? 0;
          if (!Number.isInteger(id) || id<0 || id>=Math.max(1,feature.BATCH_LENGTH) ||
              (batch && (batch[indices[3*t+1]]!==id || batch[indices[3*t+2]]!==id))) throw Error("Invalid triangle batch ID");
          ids[t]=id;
        }
        parts.push({positions,indices,meshlets,ids,table,matrix:flintModelProduct(matrix,world[n])});
      }
    }
    return parts;
  };
}

function geometryBounds(ex,mem,base,positions,stride,indices) {
  const p=base, i=p+positions.byteLength, dest=i+indices.byteLength;
  const count=Math.ceil(indices.length/192);
  _ensureWasmMemCapacity(mem,dest+count*32);
  new Float32Array(mem.buffer,p,positions.length).set(positions);
  new Uint32Array(mem.buffer,i,indices.length).set(indices);
  if (ex.flint_meshlet_bounds(p,stride,positions.length/stride,i,indices.length,dest)!==count)
    throw Error("Invalid indexed mesh");
  return new Float32Array(mem.buffer,dest,count*8).slice();
}

async function streamTiles(msg) {
  const memory=new WebAssembly.Memory({initial:32, maximum:4096});
  const loaded=await WebAssembly.instantiate(msg.bytes,{env:{..._mathEnv,memory}});
  const instance=loaded.instance || loaded;
  const decode=tileDecoder(instance.exports,memory);
  tileEye=msg.eye;
  const queue=await tileResource(msg.url,bytes=>tileContents(JSON.parse(new TextDecoder().decode(bytes)),msg.url,msg.origin));
  async function consume() {
    while(queue.length) {
      const dist=t=>Math.hypot(...t.center.map((v,i)=>v-tileEye[i]));
      queue.sort((a,b)=>dist(a)-dist(b));
      const tile=queue.shift();
      const parts=await tileResource(tile.url,bytes=>decode(bytes,tile));
      const transfers=new Set();
      for (const p of parts) for (const k of ["positions","indices","meshlets","ids"]) transfers.add(p[k].buffer);
      self.postMessage({type:"tile",url:tile.url,parts},Array.from(transfers));
    }
  }
  await Promise.all(Array.from({length:Math.min(4,msg.concurrency)},consume));
  self.postMessage({type:"tilesDone"});
}
