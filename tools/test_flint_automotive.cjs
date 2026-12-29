const assert=require('node:assert/strict');require('./flint_automotive.js');
const q=[],calls=[];const model={clips:['door','boot'],setClipProgress:(...args)=>calls.push(args),partForHandle:id=>({names:id===1?['node-door']:['other']})};const cfg={articulation:{left:{clip:'door',start:0,end:1},trunk:{clip:'boot',start:0,end:2}},interactiveNodes:{left:'node-door',trunk:'node-boot'}};const rig=FlintAutomotive.createRig(model,cfg,{requestFrame:fn=>q.push(fn)});assert.equal(rig.actionForHandle(1),'left');assert.equal(rig.actionForHandle(2),null);assert.throws(()=>rig.setOpen('hood',true));rig.setOpen('left',true);let t=100;while(q.length&&t<10000){q.shift()(t);t+=16}assert.equal(rig.state.left,1);assert.ok(calls.some(x=>x[0]==='door'&&x[1]>0));rig.setOpen('left',false);while(q.length&&t<20000){q.shift()(t);t+=16}assert.equal(rig.state.left,0);assert.throws(()=>FlintAutomotive.createRig(model,{articulation:{x:{clip:'missing',start:0,end:1}},interactiveNodes:{x:'x'}}));console.log('Flint Automotive: capability validation, picking, independent reversible clip sampling OK');
const pivotCalls=[],pivotQueue=[];const pivotModel={partForHandle:()=>({names:['BodyDoorLColor1']}),setNodeAxisAngle:(...args)=>pivotCalls.push(args)};const pivotRig=FlintAutomotive.createRig(pivotModel,{articulation:{door:{node:'BodyDoorLColor1',axis:[0,0,1],closed:0,open:1.1}},interactiveNodes:{door:'BodyDoorLColor1'}},{requestFrame:fn=>pivotQueue.push(fn)});assert.equal(pivotRig.actionForHandle(5),'door');pivotRig.setOpen('door',true);let pt=100;while(pivotQueue.length&&pt<10000){pivotQueue.shift()(pt);pt+=16}assert.equal(pivotRig.state.door,1);assert.ok(pivotCalls.some(x=>x[0]==='BodyDoorLColor1'&&x[2]>1));pivotRig.setOpen('door',false);while(pivotQueue.length&&pt<20000){pivotQueue.shift()(pt);pt+=16}assert.equal(pivotRig.state.door,0);assert.throws(()=>FlintAutomotive.createRig(pivotModel,{articulation:{x:{node:'x',axis:[0,0,0],closed:0,open:1}},interactiveNodes:{x:'x'}}));console.log('Flint Automotive: validated reversible pivot articulation OK');

const listeners = new Map(), selected = [], stationCalls = [];
const canvas = {
  getBoundingClientRect: () => ({left:5, top:10, width:100, height:100}),
  addEventListener: (name, fn) => listeners.set(name, fn),
  removeEventListener: name => listeners.delete(name)
};
const detach = FlintAutomotive.bindPicking(canvas, {
  pickAt: (x,y) => [x,y], onSelect: hit => selected.push(hit)
});
function pointer(name,x) {
  listeners.get(name)({pointerId:1, isPrimary:true, button:0, clientX:x, clientY:60});
}
pointer('pointerdown',30); pointer('pointermove',60); pointer('pointerup',30);
pointer('pointerdown',30); pointer('pointerup',30);
assert.deepEqual(selected,[[.25,.5]]);
detach();
assert.equal(listeners.size,0);
const camera = {
  setView: (...args) => stationCalls.push(args),
  setLookFrom: (...args) => stationCalls.push(args),
  setExposure: value => stationCalls.push(value)
};
const station={eye:[2,2,4],target:[1,2,3],zoom:1.5};
FlintAutomotive.showStation(camera,station,{distanceScale:2,limits:{maxDistance:30}});
FlintAutomotive.showStation(camera,station,{interior:true,exposure:2.4});
assert.deepEqual(stationCalls, [[[3,2,5],station.target,{maxDistance:30}],2.4,[station.eye,station.target,{zoom:1.5}]]);
console.log('Flint Automotive: pointer selection, drag cancellation and camera stations OK');
