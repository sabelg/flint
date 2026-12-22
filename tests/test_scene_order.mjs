// Optional full-corpus regression. Pass the packed scene directory.
// Verify each swap with all eight transformed mesh corners, independently of
// the planner's half-axis projection, for both supported depth precisions.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync} from 'node:fs';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import {cameraPath} from '../tools/gallery_bench/cameras.mjs';
import {createPlanner} from '../tools/scene_stream/scene.mjs';
import {selectionChanged} from '../tools/scene_stream/renderer.mjs';

const paths=JSON.parse(execFileSync('python3',[fileURLToPath(new URL('../tools/gallery_bench/paths.py',import.meta.url))]));
const catalog=JSON.parse(readFileSync(new URL('../tools/gallery_bench/artworks.json',import.meta.url)));
const packed=process.argv[2];
if(!packed)throw Error('Supply the packed scene directory');
function corners(draw,scene){
  const {lo,span}=scene.meshes[draw.mesh],m=draw.matrix;
  return Array.from({length:8},(_,mask)=>{
    const point=m.slice(12,15);
    for(let axis=0;axis<3;axis++){
      const x=lo[axis]+(mask&(1<<axis)?span[axis]:0);
      for(let k=0;k<3;k++)point[k]+=m[4*axis+k]*x;
    }
    return point;
  });
}
let frames=0,swaps=0,reused=0;
for(const name of Object.keys(catalog)){
  const scene=JSON.parse(readFileSync(join(packed,name.replaceAll('/','_')+'.scene.json')));
  scene.pages=scene.meshes.flatMap(m=>[m.base,m.fine]);
  const boxes=scene.draws.map(d=>corners(d,scene)),n=boxes.length;
  const source=createPlanner(scene,{frontToBack:false,cachePlans:false});
  const near=new Float64Array(n),far=new Float64Array(n);
  for(const depthBits of [16,24]){
    const plan=createPlanner(scene,{frontToBack:true,depthBits});
    const changed=selectionChanged(n);
    let last;
    for(const [path,offsets] of Object.entries(paths)){
      for(const eye of cameraPath(scene,path,offsets)){
        frames++;
        const f=plan(eye,450,eye.camera),ref=source(eye,450,eye.camera);
        assert.equal(f.visible,ref.visible);
        assert.equal(f.triangles,ref.triangles);
        assert.deepEqual(f.levels,ref.levels);
        const order=Array.from(f.order.subarray(0,f.visible));
        assert.deepEqual(order.toSorted((a,b)=>a-b),Array.from(ref.order.subarray(0,ref.visible)));
        const key=order.map(j=>j+'/'+f.levels[j]).join(',');
        assert.equal(changed(f,0),key!==last);
        if(key===last)reused++;
        last=key;
        const {forward,halfHeight,far:limit}=eye.camera;
        for(const i of order){
          near[i]=Infinity;far[i]=-Infinity;
          for(const p of boxes[i]){
            const z=forward[0]*(p[0]-eye[0])+forward[1]*(p[1]-eye[1])+forward[2]*(p[2]-eye[2]);
            const depth=halfHeight>0?z/limit:limit/(limit-.01)*(1-.01/Math.max(.01,z));
            near[i]=Math.min(near[i],depth);far[i]=Math.max(far[i],depth);
          }
        }
        // Undo the permutation with insertion sort. Each inversion must
        // have a strictly positive gap even in quantized window depth.
        for(let i=1;i<order.length;i++){
          const j=order[i];
          let k=i;
          while(k>0&&order[k-1]>j){
            assert(far[order[k-1]]+1/(2**depthBits-1)<near[j],name+' '+path+' unsafe swap');
            swaps++;order[k]=order[k-1];k--;
          }
          order[k]=j;
        }
      }
    }
  }
}
assert.equal(frames,48*6*128*2);
assert(swaps>0&&reused>0);
console.log('PASS opaque order and command selection', {frames,swaps,reused});
