// Two model instances sharing one bind pose must keep separate playback clocks.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {deflateSync} from 'node:zlib';
import vm from 'node:vm';
const source = await readFile(new URL('../../../tools/sketch_clips.js',import.meta.url),'utf8');
const create = vm.runInThisContext(source+'\ncreateFlintClips');
const chunks=[];
function u32(v){const b=Buffer.alloc(4);b.writeUInt32LE(v);chunks.push(b)}
function f32(v){const b=Buffer.alloc(4);b.writeFloatLE(v);chunks.push(b)}
function label(s){const b=Buffer.from(s);u32(b.length);chunks.push(b)}
u32(1);u32(2);
for(const owner of [190,200]){
  u32(1);u32(owner);u32(1);u32(1);
  [0,1,0,0,1,0].forEach(f32);[0,0,0,0].forEach(u32);[1,0,0,0].forEach(f32);
  u32(5);
  for(const name of ['walk','jump']){
    label(name);f32(1);u32(2);
    for(const shift of [0,name==='walk'?4:8])[1,0,0,0,1,0,0,0,1,shift,0,0].forEach(f32);
  }
  // 180 degrees about X, with a twofold Y scale, an XY shear and a translation.
  label('turn');f32(1);u32(1);
  [1,0,0, .5,-2,0, 0,0,-1, 6,0,0].forEach(f32);
  for(const angle of [160,-160]){
    label(String(angle));f32(1);u32(1);
    const c=Math.cos(angle*Math.PI/180),s=Math.sin(angle*Math.PI/180);
    [c,s,0, -s,c,0, 0,0,-1, 0,0,0].forEach(f32);
  }
}
const meshes=[];
const data={textContent:deflateSync(Buffer.concat(chunks)).toString('base64')};
const player=await create(data,[{owner:190,handle:0},{owner:200,handle:1}],{
  skinTarget(draw){return meshes[draw]={positions:new Float32Array(3),normals:new Float32Array(3),commit(){}}}
});
assert.equal(player.play(0,'missing',0,true),false);
assert.equal(player.play(0,'walk',0,true),true);
player.advance(.25);
assert.equal(meshes[0].positions[0],1);
assert.equal(player.play(1,'jump',0,false),true);
player.advance(.25);
assert.equal(meshes[0].positions[0],2);assert.equal(meshes[1].positions[0],2);
assert.equal(player.play(0,'jump',.5,false),true);
player.advance(.125);assert.equal(meshes[0].positions[0],2.125);
player.advance(1);assert.equal(meshes[0].positions[0],8);assert.equal(meshes[1].positions[0],8);
assert.deepEqual([...meshes[0].normals],[0,1,0]);
assert.equal(player.play(1,'walk',0,true),true);
player.advance(1.5);assert.equal(meshes[1].positions[0],2);
console.log('PASS independent skin clips, interpolation, transition and end pose');

// Opposed rotations must retain their stretch and shear through the transition.
player.play(0,'walk',0,false);player.advance(0);
player.play(0,'turn',1,false);player.advance(.5);
const close=(a,b)=>assert.ok(Math.abs(a-b)<1e-5,`expected ${b}, got ${a}`);
const midway=[...meshes[0].positions];
close(midway[0],4.25);close(midway[1],0);close(Math.abs(midway[2]),1.5);
close(Math.hypot(...meshes[0].normals),Math.hypot(.25,1.5));
// A third clip can interrupt the visible pose without changing it on that frame.
player.play(0,'jump',.5,false);player.advance(0);
meshes[0].positions.forEach((value,i)=>close(value,midway[i]));
player.advance(.5);assert.deepEqual([...meshes[0].positions],[4,1,0]);
player.play(0,'160',0,false);player.advance(0);
player.play(0,'-160',1,false);player.advance(.5);
close(meshes[0].positions[0],0);close(meshes[0].positions[1],-1);
console.log('PASS half-turn crossfade, stretch, shear, shortest rotation and interrupted pose continuity');

// A restored task can reposition a finished clip, then drive it from its saved clock.
player.play(0,'jump',0,false);
player.advance(1);
assert.equal(player.setRate(0,0),true);
assert.equal(player.seek(0,.375),true);
player.advance(.25);
assert.equal(meshes[0].positions[0],3);
assert.equal(player.seek(0,NaN),false);
assert.equal(player.seek(0,-1),false);
player.advance(.25);
assert.equal(meshes[0].positions[0],3);
console.log('PASS seeking a paused skin clip after completion');
