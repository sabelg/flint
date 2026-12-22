// Pure CPU. Optionally pass the packed gallery directory to check every
// index and both LODs, then replay all six camera paths through the planner.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync,readdirSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {inflateSync} from 'node:zlib';
import {performance} from 'node:perf_hooks';
import {gpuCoverageGeometry} from '../tools/scene_stream/gpu_geometry.mjs';
import {layout} from '../tools/scene_stream/renderer.mjs';
import {createPlanner,decodePage,weldPage} from '../tools/scene_stream/scene.mjs';
import {cameraPath} from '../tools/gallery_bench/cameras.mjs';

const desc=p=>({layout:{pos:['Uint16Array',p.pos.length],index:[p.index.constructor.name,p.index.length]}});
function verify(scene,g,data){
  assert.equal(data.idx.length,g.indices);
  assert.equal(data.stats.verticesBefore,g.vertices);
  assert.equal(data.stats.verticesAfter,data.pos.length/3);
  assert.equal(data.stats.indexCount,g.indices);
  assert.equal(data.indexFormat,data.idx instanceof Uint16Array?'uint16':'uint32');
  const bits=new Uint32Array(data.pos.buffer,data.pos.byteOffset,data.pos.length);
  g.pages.forEach(({first,count},id)=>{
    const page=scene.pages[id];
    const original=Float32Array.from(page.pos,x=>x/65535);
    const reference=new Uint32Array(original.buffer);
    for(let j=0;j<count;j++){
      const a=3*page.index[j],b=3*data.idx[first+j];
      if(b>=bits.length||reference[a]!==bits[b]||reference[a+1]!==bits[b+1]||reference[a+2]!==bits[b+2])
        assert.fail('Different position bits in page '+id+' at index '+j);
    }
  });
}

// Equal positions on opposite sides of a material or UV seam are equivalent
// only in this position-only shader. Distinct 48-bit keys must stay distinct.
const first={pos:new Uint16Array([65535,65535,65535, 65535,65535,65534, 0,65535,65535,
  65535,65535,65535, 1,1,1]),uvs:new Int16Array([1,2,3,4,5,6,7,8,9,10]),
  index:new Uint16Array([0,1,2,3,2,0])};
const next={pos:new Uint16Array([0,65535,65535, 0,0,0]),index:new Uint32Array([0,1,0])};
const tiny={meshes:[{base:desc(first)},{base:desc(next)}],pages:[first,,next]};
const original=structuredClone(first);
const data=gpuCoverageGeometry(tiny);
verify(tiny,layout(tiny),data);
assert.equal(data.stats.verticesAfter,4);
assert.equal(data.idx.byteLength,18); // pad GPU upload separately
assert.deepEqual([...data.idx],[0,1,2,0,2,0,2,3,2]);
assert.deepEqual(first,original);
const wide=gpuCoverageGeometry(tiny,layout(tiny),{narrow:false});
assert.equal(wide.indexFormat,'uint32');
assert.deepEqual([...wide.idx],[...data.idx]);
assert.throws(()=>gpuCoverageGeometry({...tiny,pages:[first]}),/resident/);
assert.throws(()=>gpuCoverageGeometry({...tiny,pages:[first,,{...next,index:new Uint16Array([0,1,2])}]}),/outside page/);

for(const n of [65535,65536]){
  const pos=new Uint16Array(n*3);
  for(let i=0;i<n;i++)pos[3*i]=i;
  const page={pos,index:Uint32Array.from({length:3*Math.ceil(n/3)},(_,i)=>i%n)};
  const scene={meshes:[{base:desc(page)}],pages:[page]};
  const result=gpuCoverageGeometry(scene);
  assert.equal(result.indexFormat,n===65535?'uint16':'uint32');
  verify(scene,layout(scene),result);
}
console.log('PASS coverage geometry, 48-bit keys, seams, degenerate triangles, odd lengths and index boundaries');

function misses(indices,n){
  // FIFO-32 is a locality proxy, separate from real GPU timestamps.
  const last=new Uint32Array(n);
  let count=0;
  for(let i=0;i<indices.length;i++){
    const v=indices[i];
    if(!last[v]||count-last[v]>=32)last[v]=++count;
  }
  return count;
}
function gallery(dir){
  const paths=JSON.parse(execFileSync('python3',[fileURLToPath(new URL('../tools/gallery_bench/paths.py',import.meta.url))]));
  const total={scenes:0,frames:0,pages:0,indices:0,verticesBefore:0,verticesAfter:0,
    narrowScenes:0,bytesBefore:0,bytesAfter:0,prepareMs:0,drawnIndices:0,narrowDrawnIndices:0,
    estimatedMissesBefore:0,estimatedMissesAfter:0};
  for(const file of readdirSync(dir).filter(k=>k.endsWith('.scene.json')).sort()){
    const scene=JSON.parse(readFileSync(join(dir,file))),cache=new Map();
    scene.pages=scene.meshes.flatMap(m=>[m.base,m.fine]).map(desc=>{
      if(!desc)return;
      const {url,offset=0,bytes}=desc;
      if(!cache.has(url))cache.set(url,inflateSync(readFileSync(join(dir,url))));
      return decodePage(cache.get(url).subarray(offset,offset+bytes),desc);
    });
    const g=layout(scene),begin=performance.now();
    const data=gpuCoverageGeometry(scene,g);
    total.prepareMs+=performance.now()-begin;
    verify(scene,g,data);
    total.scenes++;
    total.indices+=g.indices;
    total.verticesBefore+=g.vertices;
    total.verticesAfter+=data.stats.verticesAfter;
    total.bytesBefore+=12*g.vertices+4*g.indices;
    total.bytesAfter+=data.pos.byteLength+data.idx.byteLength;
    if(data.indexFormat==='uint16')total.narrowScenes++;
    const hits=new Float64Array(g.pages.length),plan=createPlanner(scene);
    for(const [path,offsets] of Object.entries(paths)){
      for(const eye of cameraPath(scene,path,offsets)){
        const frame=plan(eye,450,eye.camera);
        for(const id of frame.levels)if(id>=0)hits[id]++;
        total.frames++;
      }
    }
    g.pages.forEach(({first,count,vertices},id)=>{
      total.pages++;
      total.drawnIndices+=count*hits[id];
      if(data.indexFormat==='uint16')total.narrowDrawnIndices+=hits[id]*count;
      if(!hits[id])return;
      total.estimatedMissesBefore+=hits[id]*misses(weldPage(scene.pages[id]).index,vertices);
      total.estimatedMissesAfter+=hits[id]*misses(data.idx.subarray(first,first+count),data.stats.verticesAfter);
    });
  }
  assert(total.scenes&&total.pages);
  console.log('PASS bit-identical coverage stream',total);
}
if(process.argv[2])gallery(process.argv[2]);
