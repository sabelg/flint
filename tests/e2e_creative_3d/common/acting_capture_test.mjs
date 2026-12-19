import assert from 'node:assert/strict';
import {joints,makeTake,posed,rotate,solveFrame} from '../../../examples/art_gallery/scan/rig.mjs';
import {actingGLB,readScan} from '../../../examples/art_gallery/scan/acting-asset.mjs';

import {actor,armFrames} from './scanner_figure_fixture.mjs';

const frames=armFrames();
const take=makeTake([...frames,{...frames[0],time:3}, {...frames[1],time:3.1}]);
// Keep the ears and torso fixed and pitch the face 30 degrees around the
// interaural axis. The exported head must nod independently of the neck.
function nod(angle) {
  const marks=actor(0),cos=Math.cos(angle),sin=Math.sin(angle);
  for(const [i,x,y] of [[2,.033,.021],[5,-.033,.021],[9,.025,-.045],[10,-.025,-.045]]){
    const z=.065;
    marks[i]={x,y:-(.91+y*cos-z*sin),z:-(y*sin+z*cos),visibility:1};
  }
  return marks;
}
const upright=nod(0),down=nod(Math.PI/6);
const nodFrames=[upright,down,down,down].map((m,i)=>({...solveFrame(m,m,1),time:i*.25}));
const head=joints.findIndex(j=>j[0]==='Head');
const forward=rotate(nodFrames[1].rotations[head],[0,0,1]);
assert.ok(Math.abs(forward[1]+.5)<1e-6 && Math.abs(forward[2]-Math.cos(Math.PI/6))<1e-6);
assert.deepEqual(nodFrames[0].rotations[2],nodFrames[1].rotations[2]);
const hiddenFace=nod(0);
hiddenFace[9].visibility=.1;
const missingFace={...solveFrame(hiddenFace,hiddenFace,1),time:1};
assert.equal(missingFace.rotations[head],null);
const nodTake=makeTake([...nodFrames,missingFace]);
assert.deepEqual(nodTake.frames.at(-1).rotations[head],nodTake.frames.at(-2).rotations[head]);

// A partially occluded arm still has a visible wrist and index tip. Their
// direction cannot be solved relative to an elbow whose pose is being held.
const hiddenElbow=actor(.1);
hiddenElbow[13].visibility=.1;
const occluded=solveFrame(hiddenElbow,hiddenElbow,1);
for(const name of ['LeftShoulder','LeftElbow','LeftWrist']){
  assert.equal(occluded.rotations[joints.findIndex(j=>j[0]===name)],null);
}
assert.ok(occluded.rotations[joints.findIndex(j=>j[0]==='RightWrist')]);
assert.equal(take.dropped,2);
assert.throws(()=>makeTake(frames.slice(0,2)));
assert.equal(solveFrame([],[],1),null);
assert.ok(posed(take.frames.at(-1))[6][1]-posed(take.frames[0])[6][1]>.1);
for(const f of take.frames)for(const q of f.rotations)assert.ok(Math.abs(Math.hypot(...q)-1)<1e-6);
take.poseModel='full';
const binary=actingGLB(take),view=new DataView(binary.buffer);
assert.equal(view.getUint32(8,true),binary.length);
const doc=JSON.parse(new TextDecoder().decode(binary.subarray(20,20+view.getUint32(12,true))));
assert.equal(doc.skins[0].joints.length,joints.length);
assert.equal(doc.animations[0].name,'Acting');
assert.equal(doc.animations[0].extras.poseModel,'MediaPipe Pose Landmarker full');
assert.ok(doc.animations[0].channels.some(c=>c.target.path==='translation'));
assert.equal(doc.accessors[doc.animations[0].samplers[0].input].count,12);
assert.throws(()=>readScan(binary.buffer),/static human GLB/);
console.log('Acting capture preserves limb motion, timing, unit rotations, skin and named clip.');
