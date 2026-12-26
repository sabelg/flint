import {validateScene,orderedColumns} from './format.mjs';

// Offline or browser-side encoder for a rigid Stage3D display list. Positions
// are quantized relative to each mesh, including flat and offset geometry.
function meshLevels(s, {grid, minTriangles}) {
  const p=s.positions, n=p.length/3;
  if (!Number.isInteger(n)||!n) throw Error('Invalid position count');
  const ids=s.indices?.length?s.indices:Uint32Array.from({length:n},(_,i)=>i);
  if(ids.length%3 || ids.some(i=>!Number.isInteger(i)||i<0||i>=n))throw Error('Invalid triangle index');
  for(const [a,width] of [[s.uvs,2],[s.normals,3],[s.colors,4]]){
    if(a?.length&&(a.length!==width*n||!a.every(Number.isFinite)))throw Error('Bad vertex attribute');
  }
  const lo=[Infinity,Infinity,Infinity],hi=lo.map(x=>-x);
  for(let i=0;i<p.length;i++) {
    if(!Number.isFinite(p[i]))throw Error('Nonfinite vertex');
    const k=i%3; lo[k]=Math.min(lo[k],p[i]);hi[k]=Math.max(hi[k],p[i]);
  }
  const span=hi.map((v,k)=>v-lo[k]);
  const uv=s.uvs, uvMax=[1,1];
  if(uv)for(let i=0;i<uv.length;i++)uvMax[i&1]=Math.max(uvMax[i&1],Math.abs(uv[i]));
  function build(indices,vertices) {
    const count=vertices?vertices.length:n;
    const pos=new Uint16Array(count*3),normal=new Int8Array(count*3);
    const color=new Uint8Array(count*4),uvs=new Int16Array(count*2);
    for(let i=0;i<count;i++){
      const j=vertices?vertices[i]:i;
      for(let k=0;k<3;k++){
        pos[3*i+k]=Math.round((p[3*j+k]-lo[k])*65535/(span[k]||1));
        normal[3*i+k]=Math.round(Math.max(-1,Math.min(1,s.normals?.[3*j+k]??Number(k===1)))*127);
      }
      for(let k=0;k<4;k++)color[4*i+k]=s.colors?.[4*j+k]??255;
      for(let k=0;k<2;k++)uvs[i*2+k]=Math.round((uv?.[2*j+k]||0)/uvMax[k]*32767);
    }
    const Index=count<=65535?Uint16Array:Uint32Array;
    return {pos,normal,color,uvs,index:new Index(indices)};
  }
  const fine=build(ids,null);
  const out={lo,span,uvMax,error:0,base:fine};
  if(ids.length<3*minTriangles||!grid||s.mutable)return out;
  // Collapse vertices to an existing representative. Keep opposing faces and
  // UV seams separate, and measure the actual largest displacement.
  const cell=Math.max(...span)/grid;
  if(!(cell>0))return out;
  // Preserve authored seams even when coincident vertices share a grid
  // cell. Continuous UV charts may simplify, split charts may not weld.
  const first=new Map(),seams=new Set();
  if(uv?.length)for(let i=0;i<n;i++){
    const k=p[3*i]+','+p[3*i+1]+','+p[3*i+2],other=first.get(k);
    if(other===undefined)first.set(k,i);
    else if(uv[2*i]!==uv[2*other]||uv[2*i+1]!==uv[2*other+1]){
      seams.add(i);seams.add(other);
    }
  }
  const map=new Map(),remap=new Uint32Array(n),vertices=[],indices=[];
  let maxSq=0;
  for(let i=0;i<n;i++){
    const q=3*i;
    let key=0;
    for(let k=0;k<3;k++)key=key*(grid+1)+Math.round((p[q+k]-lo[k])/cell);
    for(let k=0;k<3;k++)key=key*3+1+Math.round(normalized(fine.normal[q+k]));
    if(s.colors?.length)key+='@'+(fine.color[4*i]+256*fine.color[4*i+1]+65536*fine.color[4*i+2]+16777216*fine.color[4*i+3]);
    if(seams.has(i))key+='!'+i;
    if(uv?.length)key+=':'+Math.floor(uv[2*i]*12)+':'+Math.floor(uv[2*i+1]*12);
    if(!map.has(key)){map.set(key,vertices.length);vertices.push(i);}
    const j=3*vertices[remap[i]=map.get(key)];
    maxSq=Math.max(maxSq,(p[q]-p[j])**2+(p[q+1]-p[j+1])**2+(p[q+2]-p[j+2])**2);
  }
  for(let i=0;i<ids.length;i+=3){
    const a=remap[ids[i]],b=remap[ids[i+1]],c=remap[ids[i+2]];
    if(a!==b&&b!==c&&c!==a)indices.push(a,b,c);
  }
  if(indices.length>=3 && indices.length<ids.length*.8 && vertices.length<n*.85){
    out.base=build(indices,vertices);out.fine=fine;out.error=Math.sqrt(maxSq);
  }
  return out;
}
function normalized(v){return v/127;}

// Reversible predictive filter before deflate. Keep channels together on the
// GPU, split byte planes on the wire to expose coherent high bits to deflate.
export function filterColumns(columns) {
  let size=0;
  const layout={};
  for(const [key,col] of Object.entries(columns)){
    layout[key]=[col.constructor.name,col.length];size+=col.byteLength;
  }
  const raw=new Uint8Array(size);
  let p=0;
  for(const k of orderedColumns(columns)){
    const a=columns[k];
    const width=a.BYTES_PER_ELEMENT, stride=k==='index'?1:k==='uvs'?2:k==='color'||k==='rgba'?4:3;
    for(let byte=0;byte<width;byte++)
      for(let i=0;i<a.length;i++)
        raw[p++]=((a[i]-(i>=stride?a[i-stride]:0))>>>(byte*8))&255;
  }
  return {raw,layout};
}

export async function encodeScene(scene,save,{grid=24,minTriangles=128,textureSize=256,bundleBytes=1048576}={}) {
  if(!Number.isInteger(grid)||grid<0||grid>1024||!Number.isInteger(textureSize)||textureSize<1||textureSize>4096)throw Error('Bad packing options');
  const {meshes,images={},draws,...view}=scene;
  if(!draws?.length)throw Error('Empty snapshot');
  for(const k of ['eye','right','up','forward','sun']){
    if(view[k]?.length!==3||!view[k].every(Number.isFinite))throw Error('Bad view '+k);
    view[k]=Array.from(view[k]);
  }
  const result={version:bundleBytes?2:1,view,meshes:[],draws:[],layers:[],textureSize};
  const meshIds=new Map(),imageIds=new Map();
  if(!Number.isSafeInteger(bundleBytes)||bundleBytes<0||bundleBytes>536870912)throw Error('Bad bundle size');
  // Keep base, texture and optional detail requests independent. At most one
  // pending packet per kind, so packaging never buffers a whole world.
  const packets=new Map();
  async function flush(kind){
    const batch=packets.get(kind);
    if(!batch)return;
    const bytes=new Uint8Array(batch.length);
    for(const {raw,desc} of batch.pages)bytes.set(raw,desc.offset);
    const url=await save(bytes,kind);
    for(const {desc} of batch.pages){desc.url=url;desc.bundleBytes=batch.length;}
    packets.delete(kind);
  }
  async function page(a,kind){
    const {raw,layout}=filterColumns(a);
    const limit=kind==='detail'?Math.min(262144,bundleBytes):bundleBytes;
    if(raw.length>=limit)return {layout,url:await save(raw,kind),bytes:raw.length};
    if((packets.get(kind)?.length||0)+raw.length>limit)await flush(kind);
    if(!packets.has(kind))packets.set(kind,{pages:[],length:0});
    const batch=packets.get(kind),desc={layout,bytes:raw.length,offset:batch.length};
    batch.pages.push({raw,desc});batch.length+=raw.length;
    return desc;
  }
  for(const d of draws){
    if(!d.matrix||d.matrix.length!==16||!d.matrix.every(Number.isFinite))throw Error('Expected a finite affine transform');
    const id=d.id,tex=d.tex??d.maps?.[0]??0;
    if(tex&&!images[tex])throw Error('Missing albedo '+tex);
    if(!meshes[id]?.positions)throw Error('Missing mesh '+id);
    const uvSet=(d.uvMask&1)&&meshes[id].uvs1?.length?1:0;
    const key=id+'/'+uvSet;
    if(!meshIds.has(key)){
      const src=meshes[id];
      const {base,fine,...info}=meshLevels(uvSet?{...src,uvs:src.uvs1}:src,{grid,minTriangles});
      info.base=await page(base,'base');
      if(fine)info.fine=await page(fine,'detail');
      meshIds.set(key,result.meshes.push(info)-1);
    }
    if(tex && images[tex] && !imageIds.has(tex)){
      const {w,h,rgba}=images[tex],size=textureSize;
      if(!w||!h||rgba.length!==w*h*4)throw Error('Bad texture');
      const a=new Uint8Array(size*size*4);
      for(let y=0;y<size;y++)for(let x=0;x<size;x++){
        const offset=(Math.floor((y+.5)*h/size)*w+Math.floor((x+.5)*w/size))*4;
        for(let k=0;k<4;k++)a[(y*size+x)*4+k]=rgba[offset+k];
      }
      imageIds.set(tex,result.layers.push(await page({rgba:a},'albedo')));
    }
    result.draws.push({mesh:meshIds.get(key),layer:imageIds.get(tex)||0,matrix:Array.from(d.matrix),
      color:Array.from(d.color||[1,1,1]),emission:Array.from(d.emission||[0,0,0]),uvScale:Array.from(d.uvScale||[1,1])});
  }
  for(const kind of packets.keys())await flush(kind);
  return validateScene(result);
}

// Return an ordinary static directory in memory, without a server or a
// platform-specific compressor. File names can be shared across snapshots.
export async function publishSnapshot(snapshot, options={}) {
  const files=new Map();
  const manifest=await encodeScene(snapshot,async raw=>{
    const stream=new Blob([raw]).stream().pipeThrough(new CompressionStream('deflate'));
    const page=await new Response(stream).arrayBuffer();
    const hash=new Uint8Array(await crypto.subtle.digest('SHA-256',page));
    const name=Array.from(hash,x=>x.toString(16).padStart(2,'0')).join('')+'.deflate';
    files.set(name,new Blob([page],{type:'application/octet-stream'}));
    return name;
  },options);
  files.set('scene.json',new Blob([JSON.stringify(manifest)],{type:'application/json'}));
  return files;
}
