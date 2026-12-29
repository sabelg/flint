// Run with the actual compiled engine ABI, e.g. node tests/js/test_frame_delivery.cjs build/aspen/walk.wasm
const assert=require('node:assert/strict'),fs=require('node:fs');
const {FlintVisibilityAhead,FlintInstanceStream,FlintTransientStream,FlintTemporalResolve,FlintFrameClock,flintReflectionLimit}=require('../../tools/frame_delivery.js');
const mod=new WebAssembly.Module(fs.readFileSync(process.argv[2]));
const runtime=new WebAssembly.Instance(mod,{env:{sinf:Math.sin,cosf:Math.cos,fmaxf:Math.max,fminf:Math.min}}).exports;
// Worker construction can be blocked by a host's content security policy.
const previousWorker=globalThis.Worker;
try{
  globalThis.Worker=class {constructor(){throw Error('Workers unavailable')}};
  const unavailable=new FlintVisibilityAhead(mod,new Float32Array(5),new Uint8Array(1));
  assert.equal(unavailable.select([0,0,0],[0,0,1],.6),false);
  assert.equal(unavailable.stats.disabled,true);
}finally{
  if(previousWorker===undefined)delete globalThis.Worker;
  else globalThis.Worker=previousWorker;
}
assert.equal(runtime.flint_view_ranges.length,11);
assert.equal(runtime.flint_motion_ranges.length,15);
const size=900,stride=6,src=Float32Array.from({length:size*stride},(_,i)=>i+.5);
const batch={src,far:{}};
const stream=new FlintInstanceStream(runtime,runtime.__heap_base.value+32,[batch],stride,2);
const gl={
 createBuffer(){return {}},
 bindBuffer(_,b){this.buffer=b},
 bufferData(_,n){this.buffer.data=new Float32Array(n/4)},
 bufferSubData(_,offset,src,start,count){this.buffer.data.set(src.subarray(start,start+count),offset/4)}
};
for(const b of [batch,batch.far])b.buffer={data:new Float32Array(src.length)};
const ids=Array.from({length:size},(_,i)=>i*stride);
function draw(b,offsets,bound=0,expected=offsets){
  b.indices.set(offsets);
  stream.pack(b,offsets.length,bound);stream.upload(gl,b);
  assert.equal(b.count,expected.length);
  for(let j=0;j<b.count;j++)for(let k=0;k<stride;k++){
    const id=expected[j];
    assert.equal(b.buffer.data[j*stride+k],batch.src[(id<0?~id:id)+k]);
  }
}
stream.begin([0,2,0],0,.01);
draw(batch,ids);
const initial=stream.stats.changedBytes;
draw(batch,[]);draw(batch,ids.slice(0,40));draw(batch,ids);
assert.equal(stream.stats.changedBytes,initial);
const firstSparse=stream.stats.changedBytes,firstWrite=stream.stats.writes;
const edits=ids.map((id,i)=>i%120===7?0:id);
draw(batch,edits);
assert.ok(batch.ranges[0]>4);
assert.equal(stream.stats.writes-firstWrite,4);
assert.ok(stream.stats.changedBytes-firstSparse<initial*.65);
draw(batch.far,ids.slice().reverse());draw(batch,ids);
// Change a streamed record that is outside the active prefix in both draws.
draw(batch,ids.slice(0,3));draw(batch.far,ids.slice().reverse().slice(0,3));
const dirty=ids[105],beforeStream=stream.stats.changedBytes;
batch.src[dirty+3]=99;stream.invalidateOffsets(batch,[dirty]);
draw(batch,ids);draw(batch.far,ids.slice().reverse());
assert.equal(stream.stats.changedBytes-beforeStream,2*stride*4);
batch.src[5]=12;
stream.invalidate(batch);draw(batch,ids);draw(batch.far,ids.slice().reverse());
assert.throws(()=>draw(batch,[1]),/Invalid instance/);
assert.throws(()=>draw(batch,[src.length]),/Invalid instance/);
// A low opaque fence hides the direct ray but the reflected ray passes beneath it.
batch.src.set([0,2,8,.1,.1,.1]);
stream.invalidate(batch);
stream.offer(2,4,0,2,5,.5,1);
draw(batch,[0],1,[0]);
stream.begin([0,2,0],0,.01);
stream.offer(2,6,0,2,5,2,1);
draw(batch,[0],1,[]);draw(batch,[~0],1,[0]);
const lamp=new FlintTransientStream(gl,stride);
lamp.upload(gl,batch.src,new Int32Array([6,0]),2);
assert.deepEqual(lamp.buffer.data.slice(0,6),batch.src.slice(6,12));
draw(batch,[0]);assert.equal(batch.ranges[0],0);
const history=new FlintTemporalResolve();
let replayed=0;
for(const samples of [0,0,0,1,2,3,0,1])assert.equal(history.begin(samples,true,()=>replayed++),samples===0);
assert.equal(replayed,2);
history.begin(0,true,()=>{});history.reset();history.begin(1,false,()=>assert.fail('stale replay'));
assert.equal(flintReflectionLimit(100,100,.65),.65);
assert.ok(flintReflectionLimit(48,100,.65)===0);
for(const hz of [30,60,90,120,144,180,240]){
  const clock=new FlintFrameClock();let count=0;
  for(let j=1;j<=hz*5;j++)if(clock.due(j*1000/hz)&&j>hz*2)count++;
  assert.ok(Math.abs(count-3*(hz%60===0?60:hz))<=1,'clock '+hz+' '+count);
  assert.ok(clock.due(30000));assert.equal(clock.divisor,1);
}
console.log('PASS Mojo Wasm ABI, sparse edits, shrink/regrow, lamps, both sightlines, history and 30–240 Hz pacing');

// Independent clip sets work on retained records without rearranging them.
const view=new FlintInstanceStream(runtime,stream.end,[{src:new Float32Array(0)}],6);
const records={src:new Float32Array(8*6)};
const clipped=new FlintInstanceStream(runtime,view.end,[records],6);
for(let i=0;i<8;i++)records.dst.set([i%2?0:10,0,3,1,1,1],6*i);
records.count=8;
clipped.setView([0,0,0],[1,0,0],[0,1,0],[0,0,1],1,1);
assert.equal(clipped.viewRanges(records,.5,0,0,2),6);
assert.deepEqual([...records.ranges.slice(0,5)],[2,1,2,3,8]);
assert.equal(clipped.viewRanges(records,.5,0,0),4);
clipped.setView([0,0,0],[1,0,0],[0,1,0],[0,0,1],1,1,1,[0,1,0,-.51]);
assert.equal(clipped.viewRanges(records,.5,0),0);
assert.equal(clipped.viewRanges(records,.5,.02),4);
clipped.setView([0,0,0],[1,0,0],[0,1,0],[0,0,1],1,1,-.5);
assert.equal(clipped.viewRanges(records,.5,0),0);
assert.throws(()=>clipped.viewRanges(records,.1,0,0,0),/Invalid secondary/);
console.log('PASS independent reflection clipping, motion margins and capped draw ranges');

// Reuse only padded clip results, including after a receiver change.
const setMirror=(x,plane=0)=>clipped.setView([x,0,0],[1,0,0],[0,1,0],[0,0,1],1,1,1,[0,1,0,-plane]);
setMirror(0);assert.equal(clipped.retainedView(records,.5,0,0,8),4);
setMirror(.04);assert.equal(clipped.retainedView(records,.5,0,0,8),4);
assert.equal(clipped.stats.viewHits,1);
setMirror(2,1.1);clipped.retainedView(records,.5,0,0,8);
setMirror(2,0);assert.equal(clipped.retainedView(records,.5,0,0,8),4);
assert.equal(clipped.stats.viewTests,3);
clipped.pack(records,0);assert.equal(clipped.retainedView(records,.5,0,0,8),0);
assert.equal(clipped.stats.viewTests,4);

// Compare moving, cropped views to a fresh exact test. A cache hit may
// submit additional draws. It must contain every independently visible ID.
const setSize=160;
const testBatch={src:new Float32Array(setSize*stride)};
const cached=new FlintInstanceStream(runtime,clipped.end,[testBatch],stride);
const referenceBatch={src:new Float32Array(testBatch.src.length)};
const fresh=new FlintInstanceStream(runtime,cached.end,[referenceBatch],stride);
for(const b of [testBatch,referenceBatch]){
  b.count=setSize;
  for(let i=0;i<setSize;i++)b.dst.set([Math.sin(i)*16,Math.cos(i)*7,(i%30)-5,1,.5,.3],i*stride);
}
const inside=(a,i)=>{
  for(let k=0;k<a[0];k++)if(a[1+2*k]<=i&&i<a[2+2*k])return true;
  return false;
};
for(let i=0;i<480;i++){
  const x=.04*i,t=i*.014,hw=i%180<90?.65:1.1;
  const args=[[x,1,-.1],[Math.cos(t),0,-Math.sin(t)],[0,1,0],
    [Math.sin(t),0,Math.cos(t)],hw,.55,.5+.03*Math.cos(t),[0,1,0,i%100<50?0:-1],.002*(i%2)];
  for(const view of [cached,fresh])view.setView(...args);
  cached.retainedView(testBatch,.75,.2,0,setSize);
  fresh.viewRanges(referenceBatch,.75,.2,0,setSize);
  for(let k=0;k<setSize;k++)if(inside(referenceBatch.ranges,k))assert.ok(inside(testBatch.ranges,k));
}
assert.ok(cached.stats.viewHits>100&&cached.stats.viewTests>100);

// Check run saturation and that no target inside sampled motion envelopes
// is skipped, including objects admitted by the reflected vertical term.
const recordsAddress=fresh.end,n=320,bytes=n*21;
if(recordsAddress+bytes>runtime.memory.buffer.byteLength)runtime.memory.grow(1);
const frozen=new Float32Array(runtime.memory.buffer,recordsAddress,n*5);
const jump=new Uint8Array(runtime.memory.buffer,recordsAddress+frozen.byteLength,n);
const reject=()=>runtime.flint_visibility_ahead(recordsAddress,jump.byteOffset,n,0,0,0,0,0,1,.7,.65,.14,1.34);
for(let i=0;i<n;i++)frozen.set([0,0,-50,0,-1],5*i);
assert.equal(reject(),n);assert.equal(jump[0],255);assert.equal(jump.at(-1),1);
for(let i=0;i<n;i++)frozen.set([Math.sin(i)*10,(i%9)-4,Math.cos(i)*8,(i%7)*.2,i%3?-1:i%11],5*i);
assert.ok(reject()>0);
for(let k=-7;k<=7;k++){
  const pitch=.019*k,offset=.09*k;
  for(let i=0;i<n;i++){
    const [x,y,z,r,far]=frozen.subarray(i*5,i*5+5),d=Math.hypot(x-offset,y,z);
    const visible=(far<0||d<=far)&&z*Math.cos(pitch)+Math.abs(y*Math.sin(pitch))+r>=d*.7-1.34;
    if(visible)assert.equal(jump[i],0);
    if(jump[i]>1)assert.equal(jump[i+1],jump[i]-1);
  }
}
console.log('PASS sparse uploads, conservative reflection reuse and speculative visibility');
