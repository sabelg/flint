'use strict';
// Small always-resident survey layer plus bounded GPU residency for detail.
// All pages share the local projected metre frame and the terrain interpolant.
function fieldTiles(dev,data,coarse){
 const [tag,count,base,extra]=new Uint32Array(data,0,4), bytes=extra*12;
 if(tag!==0x31444641||base!==256||extra!==1280||data.byteLength!==16+count*(8+base*12))
   throw Error('Invalid field index');
 const buffer=n=>dev.createBuffer({size:n,usage:GPUBufferUsage.VERTEX|GPUBufferUsage.COPY_DST});
 const cache=Array.from({length:coarse?6:10},()=>({owner:null,buf:buffer(bytes)}));
 const resident=buffer(base*12*count),tiles=[];
 for(let i=0;i<count;i++){
   const offset=16+i*(8+base*12),[x,z]=new Float32Array(data,offset,2);
   dev.queue.writeBuffer(resident,i*base*12,data,offset+8,base*12);
   tiles.push({i,x,z,loading:false,slot:null,retry:0,d:Infinity});
 }
 const stats={requests:0,full:0,pages:0,errors:0,coarse:0,fine:0,bytes:0};
 let full,active=0,probe=true;
 async function load(t){
   t.loading=true;active++;
   try{
     const start=bytes*t.i,end=start+bytes;
     let page;
     if(!full){
       stats.requests++;
       const r=typeof embedded!=='undefined'?await fetch(embedded['detail.bin']):
         await fetch('detail.bin',{headers:{Range:'bytes='+start+'-'+(end-1)}});
       const payload=await r.arrayBuffer();
       stats.bytes+=payload.byteLength;
       if(r.status===200&&payload.byteLength===bytes*count){full=payload;stats.full++}
       else if(r.status===206&&payload.byteLength===bytes&&
         r.headers.get('Content-Range')==='bytes '+start+'-'+(end-1)+'/'+(bytes*count))page=payload;
       else throw Error('Invalid detail page');
       probe=false;
     }
     if(!page)page=full.slice(start,end);
     if(t.d>120)return;
     const slot=cache.find(s=>s.owner===null)||cache.reduce((a,b)=>a.owner.d>b.owner.d?a:b);
     if(slot.owner&&slot.owner.d<=t.d)return;
     if(slot.owner)slot.owner.slot=null;
     dev.queue.writeBuffer(slot.buf,0,page);
     t.slot=slot;slot.owner=t;stats.pages++;
   }catch(e){
     // Failure leaves the low resolution tier and terrain intact.
     stats.errors++;t.retry=performance.now()+15000;
   }finally{t.loading=false;active--}
 }
 function draw(pass,pipe,x,z,seen){
   const now=performance.now();
   for(const t of tiles)t.d=Math.hypot(t.x-x,t.z-z);
   tiles.sort((a,b)=>a.d-b.d);
   const threshold=coarse?90:114;
   for(const t of tiles.slice(0,cache.length)){
     if(t.d>threshold||active>=(probe?1:2))break;
     if(!t.slot&&!t.loading&&now>=t.retry)load(t);
   }
   stats.coarse=stats.fine=0;pass.setPipeline(pipe[0]);
   pass.setVertexBuffer(0,resident);
   for(const t of tiles){
     if(t.d>172||!seen(t.x,t.z,66))continue;
     pass.draw(6,base,0,t.i*base);stats.coarse++;
   }
   pass.setPipeline(pipe[1]);
   for(const t of tiles){
     if(!t.slot||t.d>threshold||!seen(t.x,t.z,66))continue;
     pass.setVertexBuffer(0,t.slot.buf);
     pass.draw(6,extra);stats.fine++;
   }
 }
 Object.defineProperty(stats,"pending",{get:()=>active});
 return {draw,stats};
}
