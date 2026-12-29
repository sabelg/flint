// Exercise the actual exported Mojo module with the renderer's named draw API.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
const html=readFileSync(process.argv[2] || 'build/art-gallery/three-rivers.html','utf8');
const encoded=html.match(/id="flint-wasm"[^>]*>([^<]+)/)[1];
const names=[],positions=new Map(),rotations=new Map(),clips=new Map(),phases=new Map();let memory;
const {instance}=await WebAssembly.instantiate(Buffer.from(encoded,'base64'),{env:{
  fminf:Math.min,fmaxf:Math.max,flint_set_sun_shadow:()=>1,
  flint_find_draw(ptr,len,i){names.push(new TextDecoder().decode(new Uint8Array(memory.buffer,ptr,len))+' '+i);return names.length-1},
  flint_crossfade_clip(id,ptr,len){clips.set(names[id],new TextDecoder().decode(new Uint8Array(memory.buffer,ptr,len)));return 1},
  flint_set_clip_rate(){return 1},
  flint_seek_clip(id,t){phases.set(names[id],t);return 1},
  flint_set_position(id,x,y,z){positions.set(names[id],[x,y,z])},
  flint_set_scale(){},flint_set_rotation(id,x,y,z){rotations.set(names[id],[x,y,z])}
}});
memory=instance.exports.memory;
const {flint_control:c,flint_read:r,flint_frame:f}=instance.exports;
function advance(seconds){for(let i=0;i<Math.ceil(seconds*32);i++)f(1/32,i/32)}
c(0,0);assert.equal(r(2),9);
c(4,1);assert.equal(r(12),1);assert.equal(r(2),3);
c(4,1);assert.equal(r(2),3);
c(4,3);assert.equal(r(11),0);
c(9,0);assert.equal(r(2),7);c(9,1);assert.equal(r(3),3);
advance(2);c(9,1);assert.equal(r(3),6);
c(3,1);c(4,2);assert.equal(r(13),2);
c(5,0);assert.equal(r(4),6);c(5,0);assert.equal(r(16),1);
c(5,0);assert.equal(r(4),6);
advance(13);c(5,0);assert.equal(r(4),10);
c(5,1);c(5,2);assert.ok(r(5)>1&&r(6)>0);
c(6,0);c(6,0);assert.equal(r(7),0);
c(6,0);advance(1.5);c(6,0);assert.equal(r(7),2);
c(7,0);advance(2);c(7,0);assert.equal(r(8),2);
c(7,0);assert.equal(r(26),0);
for(let i=0;i<3;i++){c(8,i);assert.ok(r(19)>0);c(8,i);advance(4.1)}
assert.equal(r(9),9);c(10,0);assert.equal(r(10),3);c(11,0);assert.equal(r(10),0);
for(let i=0;i<5;i++){advance(2);c(9,i%2)}
c(4,3);assert.equal(r(11),1);assert.equal(positions.get('Town wall 0')[1],0);
for(let i=0;i<3;i++){
 c(1,i);assert.equal(positions.get('Village '+i)[1],0);
 assert.equal(positions.get('Cottage '+(i*4))[1],0);
 assert.equal(positions.get('Granary '+(i*4+1))[1],0);
}
const snapshot=Array.from({length:20},(_,i)=>r(i+1));
c(0,2);assert.equal(r(2),9);assert.equal(r(13),0);assert.equal(positions.get('Valley 2')[1],0);
c(0,0);snapshot.forEach((v,i)=>c(101+i,v));c(121,0);assert.deepEqual(Array.from({length:20},(_,i)=>r(i+1)),snapshot);
console.log('Passed settlement construction, all three crops and recipes, fishing, hunting, cooldowns, trade, styles, valleys and save restoration.');

// Check visible tools and hand motion using the same draw handles as the browser.
function active(name){return positions.get(name)?.[1]>-100}
function moves(name){
  advance(.08);
  assert.ok(active(name),name+' should be visible');
  const before=[...positions.get(name),...rotations.get(name)];
  advance(.20);
  assert.notDeepEqual([...positions.get(name),...rotations.get(name)],before,name+' must move');
}
c(0,0);c(2,5);c(8,0);
moves('Wooden spoon 0');assert.equal(clips.get('Villager 0'),'Stir');assert.ok(phases.get('Villager 0')>0&&active('Villager 0'));
const simmer=Array.from({length:20},(_,i)=>r(i+1));
c(0,0);simmer.forEach((v,i)=>c(101+i,v));c(121,0);moves('Wooden spoon 0');
c(2,1);c(4,1);moves('Work mallet 0');assert.ok(active('Wooden spoon 0'));
advance(4);assert.ok(!active('Wooden spoon 0'));assert.ok(!active('Work mallet 0'));
assert.equal(r(9),2);assert.ok(active('Villager 0'));
c(2,2);c(5,0);moves('Garden hoe 0');assert.equal(clips.get('Villager 2'),'Gather');c(5,0);moves('Scattered seeds 0');assert.equal(clips.get('Villager 2'),'Sow');
c(2,3);c(6,0);moves('Fishing rod 0');assert.ok(active('Fishing line 0'));
advance(1.3);c(6,0);assert.equal(r(7),2);moves('Fishing rod 0');
c(2,4);c(7,0);moves('Villager 1');assert.equal(clips.get('Villager 1'),'Track');
advance(2);c(7,0);assert.equal(r(8),2);
c(2,6);c(9,0);moves('Carried timber 0');advance(2);c(9,1);moves('Work mallet 0');
c(10,0);moves('Supply crate 0');
c(0,1);advance(.04);assert.ok(['Walk','Idle'].includes(clips.get('Villager 1')));
console.log('Passed stirring and restoring a meal, overlapping jobs, tools, hand motion and station cleanup.');

// A slow frame must still give the player several rendered frames to react.
for(const [command,phase,reward] of [[6,41,7],[7,42,8]]){
  c(0,0);c(command,0);f(3,3);assert.equal(r(phase),1);
  while(r(phase)===1)f(.5,4);
  for(let i=0;i<5;i++)f(.7,5+i);
  assert.equal(r(phase),2);c(command,0);assert.equal(r(reward),2);assert.equal(r(phase),0);
}
