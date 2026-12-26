// Offline regression. No browser, shader compiler or GPU required.
const assert=require('node:assert/strict');
const fs=require('node:fs'),vm=require('node:vm');
const {FlintReceiverRect,FlintInstanceStream,flintReflectionLimit}=require('../../tools/frame_delivery.js');
const rect=new FlintReceiverRect();
const eye=[0,0,0],right=[1,0,0],up=[0,1,0],front=[0,0,1];
const start=()=>rect.begin(1183,665,eye,right,up,front,1,1,.001,-.002,.04);
assert.equal(start().finish(0,0,1),null);
start().include(0,0,-1,1,1,.25);
assert.equal(rect.finish(0,0,1),null);
start().include(0,0,1,1,1,1);
rect.include(0,0,1,NaN,0,0);
assert.equal(rect.finish(0,0,1),null);
start().include(0,0,0,.1,.1,.12);
const edges=r=>[r.x0,r.y0,r.x1,r.y1];
assert.deepEqual(edges(rect.finish(0,0,1)),[0,0,1183,665]);
start().include(2,-1,4,.15,.25,.1);
const clipped=rect.finish(0,0,.251);
assert.ok(clipped.x0>700&&clipped.x1<1000&&clipped.y0>150&&clipped.y1<310);
// All four off-center boundaries must reject points on the wrong side.
const stream=Object.create(FlintInstanceStream.prototype);
stream.viewPlanes=new Float32Array(24);stream.origin=new Float32Array(3);
stream.setView(eye,right,up,front,1,1,flintReflectionLimit(clipped.y1,665,1),[0,0,1,-.01],0,clipped);
function inside(x,y,z){
  const a=stream.viewPlanes;
  for(let i=0;i<stream.planeCount*4;i+=4)if(a[i]*x+a[i+1]*y+a[i+2]*z+a[i+3]<0)return false;
  return true;
}
assert.equal(stream.planeCount,6);
assert.ok(inside(2,-1,4));
for(const [x,y] of [[0,-1],[3,-1],[2,-2],[2,0]])assert.ok(!inside(x,y,4));
assert.ok(!inside(.002,-.001,.004));

// Reconstruct the exact bilinear tap envelope from a sample at mip level L
// back through the normalized-coordinate downsampling chain. Include odd
// and even dimensions, both levels of trilinear filtering and edge clamping.
function taps(uv,level,n){
  const size=i=>Math.max(1,Math.floor(n/2**i));
  let lo=uv,hi=uv;
  for(let i=level;i>=0;i--){
    const w=size(i);
    lo=Math.max(0,Math.min(w-1,Math.floor(lo*w-.5)));
    hi=Math.max(0,Math.min(w-1,Math.ceil(hi*w-.5)));
    if(i){lo=(lo+.5)/w;hi=(hi+.5)/w}
  }
  return [lo,hi];
}
let checked=0;
for(const [w,h] of [[1182,665],[441,205],[205,442],[921,519]]){
  for(let i=0;i<420;i++){
    const t=i*.037,pitch=Math.sin(t)*.4;
    const f=[Math.sin(t)*Math.cos(pitch),Math.sin(pitch),Math.cos(t)*Math.cos(pitch)];
    const r=[Math.cos(t),0,-Math.sin(t)];
    const u=[-Math.sin(t)*Math.sin(pitch),Math.cos(pitch),-Math.cos(t)*Math.sin(pitch)];
    const src=[Math.cos(i)*3,Math.sin(i*.68)*1.5,Math.sin(i)*5];
    const extent=[.8,.25,.32],jitter=[.5/w,.5/h];
    rect.begin(w,h,eye,r,u,f,.9,.71,...jitter,.04);
    rect.include(...src,...extent);
    const box=rect.finish(.02,.059,4.665);
    for(let k=0;k<16;k++){
      const p=src.map((v,j)=>v+extent[j]*Math.sin(i+j*2.9+k*1.15));
      const dot=a=>a[0]*p[0]+a[1]*p[1]+a[2]*p[2];
      const z=dot(f);
      if(z<.046)continue;
      const sign=k%2?1:-1;
      const x=.5+.5*(dot(r)/(.9*z)+jitter[0]*sign);
      const y=.5+.5*(dot(u)/(.71*z)-jitter[1]*sign);
      if(x<0||y<0||x>1||y>1)continue;
      assert.ok(box);
      for(const lod of [0,1,2,3,4,5]){
        const [x0,x1]=taps(x+sign*.019,lod,w);
        const [y0,y1]=taps(y-sign*.05708,lod,h);
        assert.ok(x0>=box.x0&&x1<box.x1&&y0>=box.y0&&y1<box.y1);
        checked++;
      }
    }
  }
}
assert.ok(checked>10000);

// Use the actual example's receiver rules so new stream implementations,
// wall mirrors and water keep their fallbacks without requiring a GPU.
const src=fs.readFileSync(require.resolve('../../examples/aspen_square/render.js'),'utf8');
const draw={vao:{},geometry:{bound:.87},dst:new Float32Array(15),count:1};
draw.dst.set([1,0,4,.1,1,.7]);draw.dst[12]=21;
const resolve=vm.runInNewContext(src.slice(src.indexOf('function receiverBounds('),
  src.indexOf('function reflectionRows('))+'\nreceiverBounds',{receiverRect:rect,pos:eye,draws:[draw],batches:[]});
const bounds=wall=>resolve({w:1183,h:665},665,front,right,up,1,1,0,wall,1,0,0);
assert.ok(bounds(true).x0>650);
draw.dst[12]=6;assert.ok(bounds(false).x0>0);
draw.dst[12]=13;assert.equal(bounds(false),null);
draw.dst[12]=21;draw.vao.instanceGroup={};assert.ok(bounds(true).x0>650);
draw.dst=null;assert.equal(bounds(true),null);
console.log('PASS receiver projection, signed side planes and '+checked+' trilinear footprints');
