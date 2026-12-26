// Optional WebGL host transport for flint.render.room_pages. Shell geometry is always usable.
class FlintRoomStream {
  constructor(catalog,cells,change,{capacity=10,parallel=3,horizon=.85,radius=3.1}={}){
    this.catalog=catalog;
    this.cells=cells.filter(c=>catalog[c.id]);
    this.change=change;
    this.capacity=capacity;
    this.parallel=parallel;
    this.radius=radius;
    this.horizon=horizon;
    this.loaded=new Map();
    this.requests=new Map();
    this.wanted=new Set();
    this.retry=new Map();
    this.stats={loads:0,evictions:0,bytes:0,failures:0,peak:0,peakBytes:0};
  }
  async load(cell,signal){
    const m=this.catalog[cell.id],response=await fetch(m.url,{signal});
    if(!response.ok)throw Error('room download '+response.status);
    const data=await response.arrayBuffer();
    if(data.byteLength!==m.bytes)throw Error('room size');
    if(globalThis.crypto?.subtle){
      const sum=await crypto.subtle.digest('SHA-256',data);
      if(Array.from(new Uint8Array(sum),v=>v.toString(16).padStart(2,'0')).join('')!==m.sha256)
        throw Error('room checksum');
    }
    const stream=new Blob([data]).stream().pipeThrough(new DecompressionStream('gzip'));
    const raw=await new Response(stream).arrayBuffer();
    if(raw.byteLength!==m.raw||raw.byteLength<16||raw.byteLength%4)throw Error('room length');
    const u=new Uint32Array(raw);
    if(u[0]!==0x4D524C46||u[1]!==2||u[2]!==cell.id||u[3]>65536)throw Error('room format');
    const rows=new Map();
    let k=4;
    for(let j=0;j<u[3];j++){
      const id=u[k++],n=u[k++]*6;
      if(!n||k+n>u.length||rows.has(id))throw Error('invalid room batch');
      rows.set(id,new Float32Array(raw,k*4,n));k+=n;
    }
    if(k!==u.length)throw Error('trailing room data');
    return rows;
  }
  update(eye,dir,velocity=[0,0,0]){
    const f=this.horizon;
    const x=eye[0]+velocity[0]*f+dir[0]*1.65,z=eye[2]+velocity[2]*f+dir[2]*1.65;
    const ranked=[];
    for(const c of this.cells){
      const dy=Math.max(0,Math.abs(eye[1]-c.y-1.5)-1.5);
      if(dy>1.2)continue;
      const distance=(px,pz)=>Math.hypot(Math.max(0,Math.abs(px-c.x)-c.w*.5),
        Math.max(0,Math.abs(pz-c.z-c.d*.5)-Math.abs(c.d)*.5),dy*2);
      const d=Math.min(distance(eye[0],eye[2]),distance(x,z)+.32);
      if(d<this.radius)ranked.push([d,c]);
    }
    ranked.sort((a,b)=>a[0]-b[0]||a[1].id-b[1].id);
    const order=ranked.slice(0,this.capacity).map(r=>r[1]);
    this.wanted=new Set(order.map(c=>c.id));
    for(const [id,job] of this.requests)if(!this.wanted.has(id))job.abort();
    for(const c of order){
      const item=this.loaded.get(c.id);
      if(item){this.loaded.delete(c.id);this.loaded.set(c.id,item)}
    }
    this.pump();
  }
  pump(){
    for(const id of this.wanted){
      if(this.requests.size>=this.parallel)return;
      if(this.loaded.has(id)||this.requests.has(id)||(this.retry.get(id)||0)>performance.now())continue;
      const c=this.cells.find(q=>q.id===id),job=new AbortController();
      this.requests.set(id,job);
      job.done=this.load(c,job.signal).then(rows=>{
        if(job.signal.aborted||!this.wanted.has(id))return;
        if(this.loaded.size>=this.capacity){
          const old=Array.from(this.loaded.keys()).find(k=>!this.wanted.has(k));
          if(old===undefined)throw Error('room cache pinned');
          this.change(this.loaded.get(old).cell,null);
          this.loaded.delete(old);this.stats.evictions++;
        }
        this.change(c,rows);
        this.loaded.set(id,{cell:c,rows});
        this.stats.bytes+=this.catalog[id].bytes;this.stats.loads++;
        this.stats.peak=Math.max(this.loaded.size,this.stats.peak);
        this.stats.peakBytes=Math.max(this.stats.peakBytes,Array.from(this.loaded.keys()).reduce((s,n)=>s+this.catalog[n].raw,0));
      }).catch(e=>{
        if(job.signal.aborted)return;
        this.stats.failures++;this.retry.set(id,performance.now()+2000);
        console.warn('Detail unavailable for room',id,e);
      }).finally(()=>{this.requests.delete(id);this.pump()});
    }
  }
  async ready(){
    while(this.requests.size)await Promise.all([...this.requests.values()].map(j=>j.done));
    return [...this.wanted].every(id=>this.loaded.has(id));
  }
}
if(typeof module!=='undefined'&&module.exports)module.exports=FlintRoomStream;


// Invert the offline byte shuffle in bounded scratch space. Reassembling in
// instance order before GPU upload preserves blending and coplanar draw order.
function restoreInstanceSpans(bytes,spans){
  let last=0;
  for(const [start,n,stride] of spans){
    const length=n*stride;
    if(n<1||stride<1||stride>256||start<last||start+length>bytes.length)
      throw Error('invalid instance span');
    const block=bytes.slice(start,start+length);
    for(let i=0;i<stride;i++)for(let k=i,j=i*n;k<length;k+=stride)bytes[start+k]=block[j++];
    last=start+length;
  }
}
