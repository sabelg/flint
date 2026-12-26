// Exercise the exported guest without a graphics driver. Use its selected clip
// and rate to measure the Blender rig's planted ankles against actual root travel.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const root=new URL('../../../',import.meta.url);
const html=fs.readFileSync(process.argv[2],'utf8');
const binary=Buffer.from(html.match(/id="flint-wasm"[^>]*>([^<]+)/)[1],'base64');
const mod=new WebAssembly.Module(binary);
const glb=fs.readFileSync(new URL('examples/sketches/maroon_glade/crossing/maroon-contacts.glb',root));
const parse=vm.runInThisContext(fs.readFileSync(new URL('tools/sketch_glb.js',root),'utf8')+'\nparseFlintGLB');
const asset=parse(glb.buffer.slice(glb.byteOffset,glb.byteOffset+glb.byteLength));
const graph=vm.runInThisContext('flintModelGraph')(asset);
const feet=['Foot.L','Foot.R'].map(n=>asset.doc.nodes.findIndex(node=>node.name===n));
function game(){
  let inst,clip='',phase=0,rate=1,t=0;
  const env={fminf:Math.min,fmaxf:Math.max,flint_find_draw:(_p,_n,i)=>i===0?0:-1,
    flint_key_down:()=>0,flint_set_scale:()=>{},flint_set_vertex:()=>1,
    flint_set_position:()=>{},flint_set_rotation:()=>{},flint_set_sun_shadow:()=>1,
    flint_set_clip_rate:(_i,r)=>{rate=r;return 1},
    flint_crossfade_clip:(_i,p,n)=>{clip=new TextDecoder().decode(new Uint8Array(inst.exports.memory.buffer,p,n));phase=0;return 1}};
  inst=new WebAssembly.Instance(mod,{env});
  const {flint_frame,flint_read:read,flint_control:input}=inst.exports;
  const frame=(dt=1/60)=>{flint_frame(dt,t+=dt);phase+=dt*rate};
  frame();
  const prop=(slot,words)=>words.forEach((v,i)=>input(1000+slot*16+i,v));
  return {frame,read,input,prop,animation:()=>({clip,phase,rate})};
}

function collision(reverse,mass){
  const g=game();
  const sphere=(x,speed,m)=>[x,.25,1,.25,.25,.25,speed,0,0,m,.16,0,-1,0,1,0];
  g.prop(reverse?6:0,sphere(4,4,2));g.prop(reverse?0:6,sphere(6,0,mass));
  for(let i=0;i<32;i++)g.frame();
  const slot=reverse?0:6;
  return [g.read(1000+slot*16),g.read(1000+slot*16+6)];
}
const light=collision(false,2),reversed=collision(true,2),heavy=collision(false,6);
assert(light[0]>6.1 && light[1]>1 && heavy[1]>0 && heavy[1]<light[1]);
assert(Math.abs(reversed[1]-light[1])<.001 && Math.abs(reversed[0]-light[0])<.001);
console.log('Struck 2 kg and 6 kg balls moved at',light[1].toFixed(3),heavy[1].toFixed(3),'m/s, invariant to active/placed roles.');

function stride(stick,carried){
  const g=game(),anchors=[null,null];
  let maxDrift=0,contacts=0;
  // Start clear of obstacles; use normal movement input and carry state.
  g.input(2000,-10);g.input(2002,-2);
  if(carried)g.input(1011,1);
  g.input(1,stick);
  for(let i=0;i<112;i++){
    g.frame();
    const {clip,phase,rate}=g.animation();
    assert(clip.startsWith(carried?'Maroon_Carry_Walk_':'Maroon_Planted_Walk'),clip);
    assert(Math.abs(rate-stick)<.0001);
    const take=graph.clips.find(c=>c.name===clip),fraction=phase/take.duration%1;
    const pose=graph.pose(take,fraction*take.duration);
    for(const [j,foot] of feet.entries()){
      const u=(fraction+.5*j)%1;
      if(i<10||u<.06||u>.30){anchors[j]=null;continue}
      const ankle=pose.world[foot];
      // Walking north faces the rig's local negative Z toward world positive Z.
      const point=[g.read(0)-.68*ankle[12],g.read(2)-.68*ankle[14]];
      if(anchors[j]){maxDrift=Math.max(maxDrift,Math.hypot(point[0]-anchors[j][0],point[1]-anchors[j][1]));contacts++}
      else anchors[j]=point;
    }
  }
  assert(contacts>20 && maxDrift<.03,`contacts=${contacts}, ankle drift=${maxDrift}`);
  console.log(stick,carried?'carry walk':'walk','maximum mid-stance drift',maxDrift.toFixed(4),'m');
}
for(const speed of [.5,1])for(const carry of [false,true])stride(speed,carry);
