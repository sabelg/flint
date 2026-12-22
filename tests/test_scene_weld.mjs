// CPU-only. Pass a packed gallery directory to validate every decoded page
// and estimate post-transform cache misses on the standard camera paths.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync,readdirSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {inflateSync} from 'node:zlib';
import {performance} from 'node:perf_hooks';
import {cameraPath} from '../tools/gallery_bench/cameras.mjs';
import {createPlanner,decodePage,weldPage} from '../tools/scene_stream/scene.mjs';

const columns={pos:3,normal:3,color:4,uvs:2};
function mesh(n,index){
  return {pos:new Uint16Array(3*n),normal:new Int8Array(3*n),color:new Uint8Array(4*n),
          uvs:new Int16Array(2*n),index};
}
function verify(page,welded){
  assert.equal(welded.index.constructor,page.index.constructor);
  assert.equal(welded.index.length,page.index.length);
  for(const [key,stride] of Object.entries(columns)){
    const src=page[key];
    assert.equal(welded[key],src);
    for(let i=0;i<page.index.length;i++){
      const a=page.index[i],b=welded.index[i];
      if(a===b)continue;
      for(let k=0;k<stride;k++)assert.equal(src[stride*a+k],src[stride*b+k],key+' at index '+i);
    }
  }
  assert.equal(weldPage(page),welded);
  assert.equal(weldPage(welded),welded);
}

for(const Index of [Uint16Array,Uint32Array]){
  const high=Index===Uint16Array?65534:65537;
  // The first referenced vertex is the representative, even above 16 bits.
  const indices=[high,0,1,1,0,high,1,1,1];
  const page=mesh(high+1,new Index(indices));
  page.pos[3]=42;
  const welded=weldPage(page);
  assert.notEqual(welded,page);
  assert.deepEqual(Array.from(page.index),indices);
  assert.deepEqual(Array.from(welded.index),[high,high,1,1,high,high,1,1,1]);
  verify(page,welded);
}
// Coincident positions can have different normals, tint (including alpha)
// or UVs. Check each lane independently before overflowing the probe budget.
for(const [key,stride] of Object.entries(columns)){
  for(let k=0;k<stride;k++){
    const page=mesh(3,new Uint16Array([0,1,2]));
    page[key][stride+k]=key==='uvs'?-32768:1;
    page[key][2*stride+k]=key==='normal'?-127:2;
    assert.equal(weldPage(page),page);
  }
}
const collision=mesh(30,Uint16Array.from({length:30},(_,i)=>i));
for(let i=0;i<29;i++)collision.uvs[2*i]=i;
const survived=weldPage(collision);
assert.equal(survived.index[29],0);
for(let i=0;i<29;i++)assert.equal(survived.index[i],i);
verify(collision,survived);
console.log('PASS immutable indices, 16/32-bit IDs, seams, collisions and degenerate triangles');

function misses(indices,n){
  // A FIFO model is a proxy. Actual GPU post-transform reuse is device-specific.
  const last=new Uint32Array(n);
  let count=0;
  for(const id of indices){
    if(!last[id]||count-last[id]>=32)last[id]=++count;
  }
  return count;
}
function gallery(dir){
  const paths=JSON.parse(execFileSync('python3',[fileURLToPath(new URL('../tools/gallery_bench/paths.py',import.meta.url))]));
  const stats={scenes:0,frames:0,pages:0,welded:0,copiedBytes:0,prepareMs:0,triangles:0,before:0,after:0};
  for(const file of readdirSync(dir).filter(s=>s.endsWith('.scene.json')).sort()){
    const scene=JSON.parse(readFileSync(join(dir,file))),cache=new Map();
    scene.pages=scene.meshes.flatMap(m=>[m.base,m.fine]);
    const plan=createPlanner(scene),hits=new Float64Array(scene.pages.length);
    for(const [path,offsets] of Object.entries(paths)){
      for(const eye of cameraPath(scene,path,offsets)){
        const f=plan(eye,450,eye.camera);
        for(const id of f.levels)if(id>=0)hits[id]++;
        stats.frames++;
      }
    }
    for(const [id,descriptor] of scene.pages.entries()){
      if(!descriptor)continue;
      const {url,offset=0,bytes}=descriptor;
      if(!cache.has(url))cache.set(url,inflateSync(readFileSync(join(dir,url))));
      const page=decodePage(cache.get(url).subarray(offset,offset+bytes),descriptor);
      const original=page.index.slice();
      const start=performance.now();
      const welded=weldPage(page);
      stats.prepareMs+=performance.now()-start;
      assert.deepEqual(page.index,original);
      verify(page,welded);
      stats.pages++;
      if(page!==welded){stats.welded++;stats.copiedBytes+=welded.index.byteLength;}
      stats.triangles+=hits[id]*page.index.length/3;
      stats.before+=hits[id]*misses(page.index,page.pos.length/3);
      stats.after+=hits[id]*misses(welded.index,page.pos.length/3);
    }
    stats.scenes++;
  }
  assert(stats.scenes&&stats.pages);
  console.log('PASS exact ordered vertex stream, FIFO-32 estimate',stats);
}
if(process.argv[2])gallery(process.argv[2]);
