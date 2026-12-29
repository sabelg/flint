'use strict';
// One synchronous render callback owns each frame's queue.submit. No fence is
// awaited on the render path. A pending tick contains a timestamp, never input
// or an encoded frame. When a slot opens, sample the current camera and keys.
class FlintWebGPUFramePacer {
 constructor(queue,render,{limit=2,now=()=>performance.now(),history=0,maxRetryMs=12,
                          onError=e=>{throw e},active=()=>true}={}){
   if(!Number.isInteger(limit)||limit<1||limit>8||!Number.isInteger(history)||history<0||
      !Number.isFinite(maxRetryMs)||maxRetryMs<0)throw RangeError('Invalid frame pacing limits');
   this.limit=limit;this.now=now;this.render=render;this.queue=queue;this.onError=onError;
   this.active=active;this.maxRetryMs=maxRetryMs;this.depth=0;this.pending=null;this.closed=false;
   this.history=Array(history);this.cursor=0;this.last=null;this.previous=null;
   this.stats={ticks:0,submitted:0,deferred:0,recovered:0,expired:0,peak:0,completed:0,failed:0};
 }
 reset(){
   if(this.pending!==null)this.expire();
   this.last=this.previous=null;
 }
 close(){this.closed=true;this.reset()}
 expire(){
   if(this.pending.row)this.pending.row.state='expired';
   this.stats.expired++;this.pending=null;
 }
 offer(stamp){
   if(this.closed||!this.active()){this.reset();return false}
   if(this.pending!==null)this.expire();
   const serial=++this.stats.ticks;
   let row=null;
   if(this.history.length){
     row={serial,stamp,interval:this.previous==null?null:stamp-this.previous,
       delay:this.now()-stamp,depth:this.depth,state:'ready'};
     this.previous=stamp;
     this.history[this.cursor++%this.history.length]=row;
   }
   if(this.depth>=this.limit){
     this.stats.deferred++;
     if(row)row.state='deferred';
     this.pending={stamp,row};return false;
   }
   return this.submit(stamp,row,false);
 }
 submit(stamp,row,retry){
   const dt=this.last==null?0:Math.max(0,(stamp-this.last)/1000);
   const start=row?this.now():0;
   try{
     // render samples input *after* admission. It must submit synchronously.
     this.render(stamp,dt,row);
     this.last=stamp;
     const completion=this.queue.onSubmittedWorkDone();
     this.depth++;this.stats.peak=Math.max(this.stats.peak,this.depth);
     this.stats.submitted++;if(retry)this.stats.recovered++;
     if(row){
       row.state=retry?'recovered':'submitted';row.submitted=this.now();
       row.wait=start-stamp-row.delay;row.cpu=row.submitted-start;
     }
     completion.then(()=>{
       this.depth--;this.stats.completed++;
       if(row)row.queueMs=this.now()-row.submitted;
       if(this.closed||this.pending===null)return;
       const next=this.pending;
       if(!this.active()||this.now()-next.stamp>=this.maxRetryMs){this.expire();return}
       this.pending=null;this.submit(next.stamp,next.row,true);
     },e=>{this.depth--;this.fail(e,row)});
     return true;
   }catch(e){this.fail(e,row);return false}
 }
 fail(e,row){
   if(row)row.state='failed';
   this.stats.failed++;
   if(!this.closed){this.close();this.onError(e)}
 }
 samples(){
   if(!this.history.length)return [];
   const k=this.cursor%this.history.length;
   return this.history.slice(k).concat(this.history.slice(0,k)).filter(Boolean).map(x=>({...x}));
 }
}
if(typeof module!=='undefined'&&module.exports)module.exports={FlintWebGPUFramePacer};
