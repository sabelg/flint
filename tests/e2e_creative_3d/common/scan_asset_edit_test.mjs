// Exercise optional camera elevations with a solid plate pierced by a vertical bore.
// Each silhouette is ray sampled so top/bottom images carry additional evidence.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {reconstruct,inspectOutlines} from '../../../examples/art_gallery/scan/reconstruct.mjs';
import {makeTake} from '../../../examples/art_gallery/scan/rig.mjs';
import {patchTake,adjustTake} from '../../../examples/art_gallery/scan/take-edit.mjs';
import {maroonRig} from '../../../examples/art_gallery/scan/maroon-take.mjs';
import {armFrames} from './scanner_figure_fixture.mjs';

function photograph(yaw,pitch){
  const w=90,h=90,mask=new Uint8Array(w*h),a=yaw*Math.PI/180,e=pitch*Math.PI/180;
  const right=[Math.cos(a),0,-Math.sin(a)],front=[Math.sin(a)*Math.cos(e),Math.sin(e),Math.cos(a)*Math.cos(e)];
  const up=[-Math.sin(a)*Math.sin(e),Math.cos(e),-Math.cos(a)*Math.sin(e)];
  for(let i=0;i<w*h;i++){
    const u=(i%w-w/2)/30,v=(h/2-Math.floor(i/w))/30;
    for(let t=-1.7;t<1.7;t+=.025){
      const [x,y,z]=right.map((r,k)=>u*r+v*up[k]+t*front[k]);
      if(Math.abs(y)<=.3&&Math.hypot(x,z)<1&&Math.hypot(x,z)>.55){mask[i]=1;break}
    }
  }
  return {mask,w,h,yaw,pitch};
}
const level=Array.from({length:8},(_,i)=>photograph(i*45,0));
const tilted=[...level,...[45,-45].flatMap(p=>[0,90,180,270].map(a=>photograph(a,p)))];
assert.deepEqual(inspectOutlines(tilted),[]);
const base=reconstruct(level,.3,55),bored=reconstruct(tilted,.3,55);
assert.ok(bored.position.every(Number.isFinite)&&bored.uv.every(v=>v>=0&&v<=1));
const centerCap=mesh=>mesh.position.filter((_,i)=>i%3===0&&Math.hypot(mesh.position[i],mesh.position[i+2])<.07).length;
assert.ok(centerCap(base)>0&&centerCap(bored)<centerCap(base), 'Additional tilted masks carve the hole in the end cap');
assert.ok(bored.coverage.some(v=>v>.8)&&base.coverage.some(v=>v<.15));
const original=makeTake(armFrames()), replacement=makeTake(armFrames().reverse().map((f,i)=>({...f,time:i/12})));
const repaired=patchTake(original,replacement,.18,.73);
assert.deepEqual(repaired.frames.filter(f=>f.time<=.18||f.time>=.73),original.frames.filter(f=>f.time<=.18||f.time>=.73));
assert.notDeepEqual(repaired.frames[5].rotations,original.frames[5].rotations);
const longTake={...original,frames:Array.from({length:121},(_,i)=>({
  ...original.frames[i%original.frames.length],time:i/12,
}))};
const twoSeconds=patchTake(longTake,replacement,4,6);
assert.equal(twoSeconds.frames.length,121);
for(let i=0;i<121;i++){
  if(i<=48||i>=72)assert.deepEqual(twoSeconds.frames[i],longTake.frames[i]);
}
assert.notDeepEqual(twoSeconds.frames[60].rotations,longTake.frames[60].rotations);
const buffer=readFileSync(new URL('../../../examples/art_gallery/deepsong-assets/Base.glb',import.meta.url));
const rig=maroonRig(buffer.buffer.slice(buffer.byteOffset,buffer.byteOffset+buffer.byteLength));
const take=adjustTake(original,10,false),encoded=rig.exportTake(take,true);
const doc=JSON.parse(new TextDecoder().decode(encoded.subarray(20,20+new DataView(encoded.buffer).getUint32(12,true))));
assert.equal(doc.animations[0].name,'Acting');
assert.ok(doc.meshes.length>0&&doc.skins.length===1&&doc.animations[0].channels.length>=15);
const pose=rig.pose(take.frames[5],true).points;
assert.ok(pose.flat().every(Number.isFinite));
assert.ok(rig.pose(take.frames.at(-1),true).points[6][1]-rig.pose(take.frames[0],true).points[6][1]>.1,'Maroon raises his left wrist during the wave');
assert.ok(Math.abs(Math.min(pose[10][1],pose[18][1]))<.00001);
console.log('Tilted masks carve extra detail; coverage, acting patch, grounded Maroon pose and skinned GLB export pass.');
