// A standing figure with separated legs. Each silhouette is independently
// framed so the test also exercises registration across eight camera views.
import assert from 'node:assert/strict';
import {foreground, inspectOutlines, reconstruct} from '../../../examples/art_gallery/scan/reconstruct.mjs';

import {framePlan} from '../../../examples/art_gallery/scan/orbit-video.mjs';

import {makeView} from './scanner_figure_fixture.mjs';

const views = Array.from({length:8}, (_,i)=>makeView(i));
const {w:width, h:height}=views[0];
assert.deepEqual(inspectOutlines(views),[]);
const damaged=views.map(v=>({...v,mask:v.mask.slice()}));
for(let row=132;row<height;row++)damaged[0].mask.fill(0,row*width,row*width+60);
const issues=inspectOutlines(damaged);
assert.deepEqual(issues.map(i=>i.view),[0]);
assert.ok(issues[0].patches.length>=7);
damaged[0].mask.set(views[0].mask);
assert.deepEqual(inspectOutlines(damaged),[]);
const mesh = reconstruct(damaged, 1.72, 54);
assert.ok(mesh.indices.length > 3000 && mesh.indices.every(i=>i < mesh.position.length / 3));
assert.ok(mesh.position.every(Number.isFinite));
assert.ok(mesh.uv.every(v=>v >= 0 && v <= 1));
const y = mesh.position.filter((_,i)=>i%3 === 1);
assert.ok(Math.abs(Math.max(...y) - 1.72) < 1e-6 && Math.min(...y) === 0);
const ankles = mesh.position.filter((_,i)=>i%3 === 0 && mesh.position[i+1] > .17 && mesh.position[i+1] < .24);
assert.ok(ankles.length > 0 && ankles.some(x=>x < 0) && ankles.some(x=>x > 0));
assert.ok(ankles.every(x=>Math.abs(x) > .04), 'Ankles must remain separated');
const rgba = new Uint8ClampedArray(width*height*4);
for (const [i, inside] of views[0].mask.entries()) {
  rgba.set(inside ? [70, 85, 105, 255] : [225, 227, 220, 255], i*4);
}
assert.deepEqual(foreground(rgba, width, height), views[0].mask);
const blank = {...views[0], mask: new Uint8Array(width*height)};
assert.throws(()=>reconstruct([blank,...views.slice(1)], 1.72), /outline is too small/);
console.log('Eight-view figure reconstructed at 1.72 m with distinct legs and texture coordinates.');

const orbit = Array.from({length:16}, (_,i)=>makeView(i,16));
assert.deepEqual(inspectOutlines(orbit),[]);
const dense = reconstruct(orbit, 1.72, 54);
const tiles = new Set();
for (let i=0;i<dense.uv.length;i+=2) tiles.add(Math.floor(4*dense.uv[i])+4*Math.floor(4*dense.uv[i+1]));
assert.equal(tiles.size,16,'All sixteen camera views contribute to the atlas');
assert.ok(dense.uv.every(v=>v>=0 && v<=1));
const checkpoints = [1,2,4,5,8];
const forwards = framePlan(checkpoints);
assert.deepEqual([0,4,8,12,15].map(i=>forwards[i].time),[1,2,4,5,7.25]);
assert.deepEqual(framePlan(checkpoints,true).map(f=>f.slot),[0,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1]);
assert.throws(()=>framePlan([0,2,1,3,4]));
console.log('Sixteen-angle reconstruction, atlas coverage, variable turn timing and reverse walk passed.');

const {cameraYaw,stabilizeOrbitFrame}=await import('../../../examples/art_gallery/scan/orbit-motion.mjs');
const {skinPlayback}=await import('../../../examples/art_gallery/scan/skin-playback.mjs');
const {joints,makeTake}=await import('../../../examples/art_gallery/scan/rig.mjs');
const gesture=[Math.sin(.2),0,0,Math.cos(.2)];
for(const direction of [1,-1]){
  const samples=[];
  for(let i=0;i<5;i++){
    const yaw=direction*i*Math.PI/2;
    assert.equal(cameraYaw(checkpoints[i],checkpoints,direction<0),yaw);
    const rotations=joints.map(()=>[0,0,0,1]);
    rotations[0]=[0,-Math.sin(yaw/2),0,Math.cos(yaw/2)];
    rotations[3]=gesture;
    samples.push(stabilizeOrbitFrame({rotations,center:[i,i,0],torso:.3,time:i/8},yaw));
  }
  const take=makeTake(samples),matrices=skinPlayback(take,1.72)(.25);
  assert.deepEqual(take.frames.at(-1).root,[0,0,0]);
  assert.ok(Math.abs(take.frames.at(-1).rotations[0][3]-1)<1e-6);
  assert.deepEqual(Array.from(matrices.slice(0,16)),[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  assert.ok(Math.abs(matrices[3*16+6]-Math.sin(.4))<1e-6);
}
console.log('Left and right camera orbits cancel at the root and preserve local gestures in playback.');

const {assessFrame,framingChange,reportText}=await import('../../../examples/art_gallery/scan/video-guide.mjs');
const body=Array.from({length:33},()=>({x:.5,y:.5,visibility:1}));
body[0].y=.15;body[27].y=.85;body[28].y=.85;
body[11].y=body[12].y=.33;body[23].y=body[24].y=.56;
assert.equal(assessFrame(110,body,'loaded'),'ready');
assert.equal(assessFrame(20,body,'loaded'),'dark');
assert.equal(assessFrame(247,body,'loaded'),'bright');
assert.equal(assessFrame(120,null,'offline'),'offline');
assert.equal(assessFrame(120,null,'loaded'),'missing');
const {current}=framingChange(body,0,null);
assert.equal(framingChange(body,600,current).drift,false);
body[23].x=body[24].x=.75;
assert.equal(framingChange(body,600,current).drift,true);
body[16].x=.985;
assert.equal(assessFrame(110,body,'loaded'),'edge');
body[16].x=.5;body[28].visibility=.2;
assert.equal(assessFrame(110,body,'loaded'),'joints');
assert.match(reportText([{code:'dark'},{code:'ready'}]),/1 of 2 sampled frames/);
assert.match(reportText([{code:'dark',tracker:'offline'},{code:'offline',tracker:'offline'}]),/unavailable/);
console.log('Video guidance distinguishes exposure, framing, sudden drift and unavailable tracking.');
