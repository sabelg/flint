// Generate the matched compressed fixture using a build-time encoder.
// Usage: node pack.mjs /path/to/meshoptimizer /path/to/output.glb
import {createRequire} from 'node:module';
import {readFileSync,writeFileSync} from 'node:fs';
import {resolve} from 'node:path';
const require=createRequire(import.meta.url),{MeshoptEncoder}=require(resolve(process.argv[2]));
await MeshoptEncoder.ready;
const file=readFileSync(new URL('../../../examples/sketches/maroon_glade/crossing/belfry.glb',import.meta.url));
const length=file.readUInt32LE(12),doc=JSON.parse(file.subarray(20,20+length)),bin=file.subarray(28+length);
const originalSize=doc.buffers[0].byteLength, chunks=[];
let size=0;
for(const [i,v] of doc.bufferViews.entries()){
  const [a]=doc.accessors.filter(a=>a.bufferView===i);
  const stride=v.byteLength/a.count,mode=v.target===34963?'INDICES':'ATTRIBUTES';
  const raw=bin.subarray(v.byteOffset,v.byteOffset+v.byteLength);
  const data=MeshoptEncoder.encodeGltfBuffer(raw,a.count,stride,mode);
  v.extensions={EXT_meshopt_compression:{buffer:0,byteOffset:size,byteLength:data.length,byteStride:stride,count:a.count,mode}};
  v.buffer=1;chunks.push([size,data]);size=(size+data.length+3)&~3;
}
doc.extensionsUsed=[...new Set([...(doc.extensionsUsed||[]),'EXT_meshopt_compression'])];
doc.extensionsRequired=[...new Set([...(doc.extensionsRequired||[]),'EXT_meshopt_compression'])];
doc.buffers=[{byteLength:size},{byteLength:originalSize,extensions:{EXT_meshopt_compression:{fallback:true}}}];
const json=Buffer.from(JSON.stringify(doc)),len=(json.length+3)&~3,out=Buffer.alloc(28+len+size);
out.write('glTF');out.writeUInt32LE(2,4);out.writeUInt32LE(out.length,8);out.writeUInt32LE(len,12);out.write('JSON',16);
out.fill(32,20,20+len);out.set(json,20);out.writeUInt32LE(size,20+len);out.writeUInt32LE(0x004e4942,24+len);
for(const [offset,data] of chunks)out.set(data,28+len+offset);
writeFileSync(process.argv[3],out);console.log(file.length,'bytes to',out.length);
