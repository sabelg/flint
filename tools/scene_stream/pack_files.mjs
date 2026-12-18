import {encodeScene} from './pack.mjs';
import {readFileSync,writeFileSync,mkdirSync,readdirSync,existsSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {join} from 'node:path';
import {deflateSync} from 'node:zlib';
const [input,output,...selection]=process.argv.slice(2);
mkdirSync(output,{recursive:true});
const stats={},gallery=process.env.FLINT_GALLERY_PREVIEW_DIR;
for(const file of readdirSync(input).filter(x=>x.endsWith('.scene')&&(!selection.length||selection.includes(x)))){
  const bytes=readFileSync(join(input,file)),n=bytes.readUInt32LE(),s=JSON.parse(bytes.subarray(4,4+n));
  function unpack(desc){
    if(!desc)return null;
    const [start,count,type]=desc,Class={Uint32Array,Uint8Array,Float32Array,Uint8ClampedArray}[type];
    return new Class(Uint8Array.from(bytes.subarray(4+n+start,4+n+start+Class.BYTES_PER_ELEMENT*count)).buffer);
  }
  for(const m of Object.values(s.meshes))for(const k of Object.keys(m))m[k]=unpack(m[k]);
  for(const t of Object.values(s.images))t.rgba=unpack(t.data);
  if(s.draws.some(d=>d.instances))throw Error('Expand instance matrices before capture');
  const unique=new Set(),t={original:deflateSync(bytes,{level:9}).length,base:0,detail:0,albedo:0,raw:s.bytes};
  t.originalMeshBytes=0;
  const used=new Set();
  for(const d of s.draws){
    const m=s.meshes[d.id],second=(d.uvMask&1)&&m.uvs1?.length;
    const key=d.id+'/'+Number(Boolean(second));
    if(used.has(key))continue;
    used.add(key);
    const columns=[m.positions,m.normals,m.colors,second?m.uvs1:m.uvs,m.indices].filter(Boolean);
    t.originalMeshBytes+=deflateSync(Buffer.concat(columns.map(a=>Buffer.from(a.buffer,a.byteOffset,a.byteLength))),{level:9}).length;
  }
  delete s.bytes;
  const out=await encodeScene(s,(raw,kind)=>{
    const packed=deflateSync(raw,{level:9}),id=createHash('sha256').update(packed).digest('hex')+'.deflate';
    if(!unique.has(id))t[kind]+=packed.length;
    unique.add(id);
    if(!existsSync(join(output,id)))writeFileSync(join(output,id),packed);
    return id;
  },{grid:Number(process.env.LOD_GRID??24),bundleBytes:Number(process.env.BUNDLE_BYTES??1048576)});
  const data=Buffer.from(JSON.stringify(out));
  const compressed=deflateSync(data,{level:9});
  t.compressedManifest=compressed.length;
  writeFileSync(join(output,file+'.json.deflate'),compressed);
  t.manifest=data.length;t.baseMeshBytes=t.base;t.fullMeshBytes=t.base+t.detail;
  t.base+=data.length;t.lods=out.meshes.filter(m=>m.fine).length;
  stats[file]=t;
  if(!gallery)writeFileSync(join(output,file+'.json'),data);
  console.log(file,t.lods,t.original,t.base+t.albedo,t.detail);
}
if(gallery)writeFileSync(join(output,'index.json'),JSON.stringify(Object.keys(stats).map(k=>k.slice(0,-6))));
else writeFileSync(join(output,'sizes.json'),JSON.stringify(stats,null,2));
