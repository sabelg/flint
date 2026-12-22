// Keep a single speculative job in flight. A transfer recycles the output
// without shared memory, cross-origin isolation or a wait on the render path.
function flintVisibilityWorker(){
  let wasm,base,offset,length;
  self.onmessage=({data})=>{
    if(data.module){
      wasm=new WebAssembly.Instance(data.module,{env:{
        sinf:Math.sin,cosf:Math.cos,fmaxf:Math.max,fminf:Math.min
      }}).exports;
      length=data.records.length/5;
      base=wasm.__heap_base.value;offset=base+data.records.byteLength;
      const bytes=offset+length-wasm.memory.buffer.byteLength;
      if(bytes>0)wasm.memory.grow(Math.ceil(bytes/65536));
      new Float32Array(wasm.memory.buffer,base,data.records.length).set(data.records);
      return;
    }
    const {pose,buffer,travel,turn,slack}=data;
    const rejected=wasm.flint_visibility_ahead(base,offset,length,...pose,travel,turn,slack);
    if(rejected<0)throw Error('Invalid visibility envelope');
    buffer.set(new Uint8Array(wasm.memory.buffer,offset,length));
    self.postMessage({pose,buffer,rejected},[buffer.buffer]);
  };
}

class FlintVisibilityAhead {
  constructor(module,records,target,{travel=.65,turn=.14,slack=0}={}){
    if(records.length!==target.length*5||!(travel>0&&turn>0&&slack>=0))throw Error('Invalid visibility records');
    this.stats={requests:0,completed:0,hits:0,misses:0,rejected:0,disabled:false};
    this.travel=travel;this.turn=turn;this.slack=slack;
    this.buffer=new Uint8Array(target.length);
    let url;
    try{
      url=URL.createObjectURL(new Blob(['('+flintVisibilityWorker.toString()+')()'],{type:'text/javascript'}));
      const worker=this.worker=new Worker(url);
      worker.onerror=e=>{e.preventDefault();this.close()};
      worker.onmessageerror=()=>this.close();
      worker.onmessage=({data})=>{
        if(!this.worker)return;
        target.set(data.buffer);
        this.buffer=data.buffer;this.cover=data.pose;
        this.stats.completed++;this.stats.rejected+=data.rejected;
      };
      worker.postMessage({module,records},[records.buffer]);
    }catch{this.close()}
    finally{if(url)URL.revokeObjectURL(url)}
  }
  close(){
    this.worker?.terminate();this.worker=null;this.cover=null;this.stats.disabled=true;
  }
  // The source bounds must remain immutable. Drop the worker if they change.
  select(eye,front,cone){
    const {cover:c,travel,turn,worker}=this;
    const same=c&&c[6]===cone;
    const displacement=same?Math.hypot(c[0]-eye[0],c[1]-eye[1],c[2]-eye[2]):Infinity;
    const rotation=same?Math.hypot(c[3]-front[0],c[4]-front[1],c[5]-front[2]):Infinity;
    const hit=displacement<=travel&&rotation<=turn;
    if(hit)this.stats.hits++;else this.stats.misses++;
    if(worker&&this.buffer&&(displacement>travel*.48||rotation>turn*.48)){
      const buffer=this.buffer;this.buffer=null;
      try{
        worker.postMessage({pose:[...eye,...front,cone],travel,turn,slack:this.slack,buffer},[buffer.buffer]);
        this.stats.requests++;
      }catch{this.close();return false}
    }
    return hit;
  }
}

// Browser-side storage for flint.render.frame_delivery. The native compactor
// keeps a retained copy per draw. Update the source through batch.src after setup.
class FlintInstanceStream {
  constructor(runtime,firstByte,batches,stride=15,maxBlockers=6){
    this.runtime=runtime;this.stride=stride;this.maxBlockers=maxBlockers;
    if(stride<1||stride%1||maxBlockers<0||maxBlockers%1)throw Error('Invalid instance layout');
    let end=Math.ceil(firstByte/4);
    const control=end;end+=8+maxBlockers*6;
    const reserve=(size)=>{const offset=end;end+=size;return offset*4};
    const planes=reserve(24);
    const layouts=batches.map(b=>{
      const n=b.src.length/stride;
      if(!Number.isInteger(n))throw Error('Incomplete instance');
      const slot=()=>[reserve(n*stride),reserve(n),reserve(n),reserve(2*n+1)];
      return [b,n,reserve(b.src.length),slot(),b.far?slot():null];
    });
    const memory=runtime.memory;
    if(end*4>memory.buffer.byteLength)memory.grow(Math.ceil((end*4-memory.buffer.byteLength)/65536));
    this.end=end*4;
    this.origin=new Float32Array(3);
    this.viewPlanes=new Float32Array(memory.buffer,planes,24);
    this.data=new Float32Array(memory.buffer,control*4,8+maxBlockers*6);
    this.scores=new Float32Array(maxBlockers);this.blockers=0;
    for(const [b,n,addr,near,far] of layouts){
      const src=new Float32Array(memory.buffer,addr,n*stride);src.set(b.src);b.src=src;
      for(const [slot,d] of [[near,b],[far,b.far]])if(slot){
        d.source=src;d.dst=new Float32Array(memory.buffer,slot[0],n*stride);
        d.indices=new Int32Array(memory.buffer,slot[1],n);
        d.previous=new Int32Array(memory.buffer,slot[2],n).fill(-1);
        d.ranges=new Int32Array(memory.buffer,slot[3],2*n+1);
      }
    }
    this.stats={updates:0,submittedBytes:0,changedBytes:0,writes:0,occluded:0,
      validated:0,viewHits:0,viewTests:0,invalidated:0};
  }
  // Bound an independent camera, optionally cropped to a receiver and
  // clipped to a world half-space. Jitter is a slope in projection space.
  setView(eye,right,up,front,hw,hh,top=hh,clip=null,jitter=0,rect=null){
    this.origin.set(eye);
    let offset=0;
    const append=(a,b,c,d)=>{
      const len=Math.hypot(a,b,c);
      if(!(len>0&&Number.isFinite(len+d)))throw Error('Invalid view plane');
      const p=this.viewPlanes;
      p[offset++]=a/len;p[offset++]=b/len;p[offset++]=c/len;p[offset++]=d/len;
    };
    const face=(axis,sign,slope)=>{
      const x=front[0]*slope+sign*axis[0],y=front[1]*slope+sign*axis[1],z=front[2]*slope+sign*axis[2];
      append(x,y,z,-x*eye[0]-y*eye[1]-z*eye[2]);
    };
    face(front,1,0);
    // Clip in the original projection. Lower bounds use the opposite
    // normal, so their signed slope decreases as the lower edge advances.
    const left=rect?flintReflectionLimit(rect.w-rect.x0,rect.w,hw):hw;
    const rightLimit=rect?flintReflectionLimit(rect.x1,rect.w,hw):hw;
    const bottom=rect?flintReflectionLimit(rect.h-rect.y0,rect.h,hh):hh;
    face(right,1,left+jitter);face(right,-1,rightLimit+jitter);
    face(up,1,bottom+jitter);face(up,-1,top+jitter);
    if(clip)append(...clip);
    this.planeCount=offset/4;
  }
  // Scratch ranges may be reused once the primary uploads have completed.
  viewRanges(batch,bound,padding,gap=0,maxRuns=8,turn=0){
    if(!this.planeCount)throw Error('Missing view planes');
    if(batch.viewCache)batch.viewCache.valid=false;
    const kernel=turn?this.runtime.flint_motion_ranges:this.runtime.flint_view_ranges;
    const n=kernel(batch.dst.byteOffset,batch.ranges.byteOffset,
      this.viewPlanes.byteOffset,this.planeCount,batch.count,batch.indices.length,
      this.stride,bound,padding,gap,maxRuns,this.origin[0],this.origin[1],this.origin[2],turn);
    if(n<0)throw Error('Invalid secondary view');
    return n;
  }
  // A sphere rejected by a padded plane stays rejected while the new
  // signed distance increases by at most that pad. At the old origin,
  // check translation and rotation separately, including crop, clip and jitter.
  retainedView(batch,bound,padding,gap,maxRuns,extra=.11,turn=.034){
    if(!(turn>=0&&extra>=0))throw Error('Invalid reuse bounds');
    if(!this.runtime.flint_motion_ranges)return this.viewRanges(batch,bound,padding,gap,maxRuns);
    const p=this.viewPlanes,planes=this.planeCount;
    const cache=batch.viewCache??={planes:new Float32Array(24),origin:new Float32Array(3)};
    if(cache.valid&&cache.count===batch.count&&cache.bound===bound&&cache.padding===padding&&
       cache.gap===gap&&cache.maxRuns===maxRuns&&cache.n===planes){
      let safe=true;
      for(let i=0;i<4*planes;i+=4){
        const a=cache.planes,o=cache.origin;
        const x=p[i]-a[i],y=p[i+1]-a[i+1],z=p[i+2]-a[i+2];
        const drift=x*o[0]+y*o[1]+z*o[2]+p[i+3]-a[i+3];
        const epsilon=1e-5*(1+Math.abs(o[0])+Math.abs(o[1])+Math.abs(o[2])+Math.abs(a[i+3]));
        if(!(Math.max(Math.abs(x),Math.abs(y),Math.abs(z))+1e-5<=cache.turn&&
             drift+epsilon<=cache.extra)){safe=false;break}
      }
      if(safe){this.stats.viewHits++;return cache.visible}
    }
    this.stats.viewTests++;
    const visible=this.viewRanges(batch,bound,padding+extra,gap,maxRuns,turn);
    cache.turn=turn;cache.origin.set(this.origin);
    cache.planes.set(p);cache.valid=true;cache.count=batch.count;cache.n=planes;
    cache.visible=visible;cache.bound=bound;cache.padding=padding;cache.extra=extra;
    cache.gap=gap;cache.maxRuns=maxRuns;
    return visible;
  }
  // Include the inactive tail. A slot outside today's draw can be reused
  // without another write after the next camera change.
  invalidateOffsets(batch,offsets){
    const dirty=batch.dirty??=new Uint8Array(batch.previous.length);
    for(const j of offsets){
      if(j<0||j%this.stride||j/this.stride>=dirty.length)throw Error('Invalid source offset');
      dirty[j/this.stride]=1;
    }
    batch.instanceRecords?.invalidate(offsets);
    for(const draw of [batch,batch.far])if(draw){
      const ids=draw.previous;
      for(let i=0;i<ids.length;i++)if(ids[i]>=0&&dirty[ids[i]/this.stride]){
        ids[i]=-1;this.stats.invalidated++;
      }
    }
    for(const j of offsets)dirty[j/this.stride]=0;
  }
  invalidate(batch){
    batch.instanceRecords?.invalidate();
    batch.previous.fill(-1);if(batch.far)batch.far.previous.fill(-1);
  }
  begin(eye,floor,drift){
    this.blockers=0;
    const d=this.data;
    d[0]=eye[0];d[1]=eye[1];d[2]=eye[2];d[3]=floor;d[4]=drift;
    this.stats.updates++;
  }
  // Only call for solid axis-aligned boxes that survive the normal drawing
  // filters. A missing blocker merely leaves more work for the GPU.
  offer(axis,plane,u,v,hu,hv,score){
    if(!(score>0&&hu>0&&hv>0)||!this.maxBlockers)return;
    let i=this.blockers;
    if(i===this.maxBlockers){
      i=0;
      for(let j=1;j<this.maxBlockers;j++)if(this.scores[j]<this.scores[i])i=j;
      if(score<=this.scores[i])return;
    }else this.blockers++;
    this.scores[i]=score;
    const k=8+i*6,d=this.data;
    d[k]=axis;d[k+1]=plane;d[k+2]=u;d[k+3]=v;d[k+4]=hu;d[k+5]=hv;
  }
  pack(batch,count,bound=0){
    if(batch.viewCache)batch.viewCache.valid=false;
    const n=this.runtime.flint_pack_instances(batch.source.byteOffset,batch.dst.byteOffset,
      batch.indices.byteOffset,batch.previous.byteOffset,batch.ranges.byteOffset,
      this.data.byteOffset,bound>0?this.blockers:0,count,batch.indices.length,this.stride,bound,16);
    if(n<0)throw Error('Invalid instance stream');
    batch.count=n;
    this.stats.occluded+=count-n;
    this.stats.submittedBytes+=n*this.stride*4;
  }
  upload(gl,batch){
    // The Mojo packer already stores source offsets in draw order. Keep
    // batch.dst current for reflection culling even when only IDs are sent.
    const records=batch.instanceRecords;
    if(records)records.flush(gl);
    const spans=batch.ranges,n=spans[0],stride=records?1:this.stride;
    if(!n)return;
    gl.bindBuffer(gl.ARRAY_BUFFER,batch.buffer);
    // Keep the three largest clean islands. This minimizes transferred
    // bytes under a four-write budget without sorting or allocating per draw.
    let a=0,b=0,c=0,sa=0,sb=0,sc=0;
    for(let i=1;i<n;i++){
      const size=spans[2*i+1]-spans[2*i];
      if(size>sa){c=b;sc=sb;b=a;sb=sa;a=i;sa=size}
      else if(size>sb){c=b;sc=sb;b=i;sb=size}
      else if(size>sc){c=i;sc=size}
    }
    let first=0;
    for(let i=1;i<=n;i++){
      if(i!==n&&i!==a&&i!==b&&i!==c)continue;
      const offset=spans[1+2*first]*stride,end=spans[2*i]*stride;
      first=i;
      gl.bufferSubData(gl.ARRAY_BUFFER,offset*4,records?batch.previous:batch.dst,offset,end-offset);
      if(records)this.stats.idBytes+=(end-offset)*4;
      this.stats.changedBytes+=(end-offset)*4;this.stats.writes++;
    }
  }
}

// Short-lived secondary views (for example, a lamp atlas) must not evict
// the visible camera's retained set. Grow only to the local working set.
class FlintTransientStream {
  constructor(gl,stride=15){
    this.stride=stride;this.buffer=gl.createBuffer();this.capacity=0;
    this.data=new Float32Array(0);this.uploaded=0;
  }
  upload(gl,src,indices,count){
    const stride=this.stride;
    gl.bindBuffer(gl.ARRAY_BUFFER,this.buffer);
    if(count>this.capacity){
      this.capacity=2**Math.ceil(Math.log2(count));
      this.data=new Float32Array(stride*this.capacity);
      gl.bufferData(gl.ARRAY_BUFFER,this.data.byteLength,gl.STREAM_DRAW);
    }
    for(let i=0;i<count;i++){
      const start=indices[i];
      for(let j=0;j<stride;j++)this.data[i*stride+j]=src[start+j];
    }
    gl.bufferSubData(gl.ARRAY_BUFFER,0,this.data,0,count*stride);
    this.uploaded+=count*stride*4;
  }
}

// A fresh frame consumes no history. Defer the history write until the
// first repeated pose, while its original HDR and depth inputs still exist.
class FlintTemporalResolve {
  constructor(){this.pending=false;this.direct=0;this.replays=0}
  reset(){this.pending=false}
  begin(samples,canPresent,replay){
    if(this.pending&&samples===1){replay();this.replays++}
    this.pending=canPresent&&samples===0;
    if(this.pending)this.direct++;
    return this.pending;
  }
}

// NDC bounds of the contributing receiver, expanded for the texture filter.
// A clip plane rejects a sphere only when even its nearest edge is outside.
function flintReflectionLimit(rows,height,halfLens){
  return (2*Math.min(height,rows+2)/height-1)*halfLens;
}

// Project world boxes in the source view. The result is expressed in
// texels of the full reflection image, with no change to its projection.
// The source and reflection must use the same normalized screen coordinates.
class FlintReceiverRect {
  begin(w,h,eye,right,up,front,hw,hh,jitterX=0,jitterY=0,near=.01){
    this.w=w;this.h=h;this.eye=eye;this.right=right;this.up=up;this.front=front;
    this.hw=hw;this.hh=hh;this.near=near;
    this.jx=Math.abs(jitterX);this.jy=Math.abs(jitterY);
    this.x0=this.y0=Infinity;this.x1=this.y1=-Infinity;
    this.invalid=!(hw>0&&hh>0&&w>0&&h>0&&near>0);
    return this;
  }
  include(x,y,z,rx,ry,rz){
    if(!(rx>=0&&ry>=0&&rz>=0&&Number.isFinite(x+y+z+rx+ry+rz))){
      this.invalid=true;return;
    }
    const e=this.eye,f=this.front,a=this.right,b=this.up;
    x-=e[0];y-=e[1];z-=e[2];
    const d=f[0]*x+f[1]*y+f[2]*z;
    const depth=Math.abs(f[0])*rx+Math.abs(f[1])*ry+Math.abs(f[2])*rz;
    const far=d+depth;
    if(far<this.near)return;
    // Interval division also covers edges crossing the near plane.
    const near=Math.max(d-depth,this.near);
    const u=a[0]*x+a[1]*y+a[2]*z,v=b[0]*x+b[1]*y+b[2]*z;
    const r=Math.abs(a[0])*rx+Math.abs(a[1])*ry+Math.abs(a[2])*rz;
    const s=Math.abs(b[0])*rx+Math.abs(b[1])*ry+Math.abs(b[2])*rz;
    const x0=(u-r)/(u<r?near:far)/this.hw-this.jx;
    const x1=(u+r)/(u>-r?near:far)/this.hw+this.jx;
    const y0=(v-s)/(v<s?near:far)/this.hh-this.jy;
    const y1=(v+s)/(v>-s?near:far)/this.hh+this.jy;
    if(!Number.isFinite(x0+x1+y0+y1)){this.invalid=true;return}
    if(x1< -1||y1< -1||x0>1||y0>1)return;
    this.x0=Math.min(this.x0,x0);this.x1=Math.max(this.x1,x1);
    this.y0=Math.min(this.y0,y0);this.y1=Math.max(this.y1,y1);
  }
  // Each bilinear downsample extends support by at most one source
  // texel. Include the final sample too, rounding odd mip sizes down.
  footprint(size,level){
    let pad=0;
    for(let j=0;j<=level;j++)pad+=size/Math.max(1,Math.floor(size/2**j));
    return Math.ceil(pad)+3;
  }
  finish(deltaU,deltaV,maxLod,rows=this.h){
    if(this.invalid||this.x0===Infinity||!(deltaU>=0&&deltaV>=0&&
        Number.isFinite(maxLod)&&maxLod>=0&&maxLod<=32))return null;
    const w=this.w,h=this.h,level=Math.ceil(maxLod);
    const px=this.footprint(w,level)+w*deltaU,py=this.footprint(h,level)+h*deltaV;
    this.x0=Math.max(0,Math.floor((1+this.x0)*.5*w-px));
    this.y0=Math.max(0,Math.floor((1+this.y0)*.5*h-py));
    this.x1=Math.min(w,Math.ceil((1+this.x1)*.5*w+px));
    this.y1=Math.min(rows,Math.ceil((1+this.y1)*.5*h+py));
    return this.x1>this.x0&&this.y1>this.y0?this:null;
  }
}

// Preserve a 60 Hz cadence on integer multiples of 60 Hz. Other displays
// follow requestAnimationFrame directly. Never downshift 60 or 30 Hz panels.
class FlintFrameClock {
  constructor(hz=60){this.goal=1000/hz;this.reset()}
  reset(){this.last=0;this.next=0;this.samples=[];this.divisor=1;this.hz=0}
  due(t){
    const dt=t-this.last;this.last=t;
    if(dt>150){this.reset();this.last=t;return true}
    if(dt>2&&dt<80){
      this.samples.push(dt);
      if(this.samples.length===48){
        const a=this.samples.sort((x,y)=>x-y),step=(a[23]+a[24])/2;
        this.hz=1000/step;
        const k=Math.round(this.goal/step);
        const divisor=k>=2&&Math.abs(k*step-this.goal)<.42?k:1;
        if(divisor!==this.divisor)this.next=0;
        this.divisor=divisor;this.samples.length=0;
      }
    }
    if(this.divisor===1)return true;
    if(this.next&&t<this.next-this.goal*.17)return false;
    this.next=(!this.next||t-this.next>this.goal*.55?t:this.next)+this.goal;
    return true;
  }
}
if(typeof module!=='undefined'&&module.exports)module.exports={FlintVisibilityAhead,FlintInstanceStream,FlintTransientStream,FlintTemporalResolve,flintReflectionLimit,FlintReceiverRect,FlintFrameClock};
