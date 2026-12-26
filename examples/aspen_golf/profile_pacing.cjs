// Headed Chrome. Each route records the production animation callback, including
// movement through submit. Optional, separate runs capture Viz feedback or GPU
// timestamps. No engine edits or per-frame GPU waits in the pacing run.
const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib');
const assert=require('node:assert/strict');
const {URL:base='https://flint-aspen-golf.netlify.app/',OUT='build/golf/pacing',TAG='live',
       LAYOUTS='pc,portrait,landscape',IDS='0-0,0-9,0-5,4-1,1-7,0-23'}=process.env;
const paired=process.env.PAIRED==='1',cross=process.env.CROSSOVER==='1';
const feedback=cross||process.env.FEEDBACK==='1';
const warm=Number(process.env.WARM||0);
const doubleBuffer=process.env.DOUBLE_BUFFER==='1';
const lite=process.env.LITE==='1',platform=process.env.OZONE||'default';
assert(['default','wayland','x11'].includes(platform));
const N=Number(process.env.FRAMES||180),trace=process.env.TRACE==='1',gpu=process.env.GPU==='1',
  control=process.env.CLEAR==='1',onscreen=process.env.ONSCREEN==='1',turns=Number(process.env.ROUNDS||1);
assert(!cross||(!paired&&!control&&!gpu&&trace&&!lite));
assert(!feedback||trace&&!lite);
assert(!(control&&gpu));assert(N>=30&&N<=2048);
const sizes={pc:[1280,720,2,false],desktop:[1280,760,1,false],portrait:[390,844,2,true],landscape:[844,390,2,true]};
const pct=(v,q)=>v.slice().sort((a,b)=>a-b)[Math.ceil(q*v.length)-1];
const stats=v=>({mean:v.reduce((a,b)=>a+b,0)/v.length,p95:pct(v,.95),p99:pct(v,.99),max:Math.max(...v),over25:v.filter(n=>n>25).length});
async function traceEnd(session,name){
 const finished=new Promise(resolve=>session.once('Tracing.tracingComplete',resolve));
 await session.send('Tracing.end');
 const {stream,dataLossOccurred}=await finished;
 assert(!dataLossOccurred,'Trace buffer overflowed');
 const chunks=[];
 for(;;){
   const {data,eof,base64Encoded}=await session.send('IO.read',{handle:stream,size:1048576});
   chunks.push(Buffer.from(data,base64Encoded?'base64':'utf8'));if(eof)break;
 }
 await session.send('IO.close',{handle:stream});
 const buf=Buffer.concat(chunks);
 fs.writeFileSync(path.join(OUT,name+'.json.gz'),zlib.gzipSync(buf,{level:1}));
 const ev=JSON.parse(buf).traceEvents;
 const mark=k=>ev.find(e=>e.name===k).ts,lo=mark('flint-start'),hi=mark('flint-end');
 const tracks=new Map();
 for(const e of ev){
   if(e.name!=='Display::FrameDisplayed'||!['I','i'].includes(e.ph)||e.ts<lo||e.ts>hi)continue;
   const key=e.pid+'/'+e.tid;
   if(!tracks.has(key))tracks.set(key,[]);
   tracks.get(key).push((e.ts-lo)/1000);
 }
 const track=[...tracks.values()].sort((a,b)=>b.length-a.length)[0];
 if(!track||track.length<3)throw Error('No Chrome Viz presentation track');
 return [...new Set(track)].sort((a,b)=>a-b);
}
async function capture({id,n,gpu,control,mobile,merge,paired,variant}){
 const a=aspen,r=a.renderer,v=a.areas.get(id),raf=()=>new Promise(requestAnimationFrame);
 if(!v||a.runtime!=='wasm')throw Error('Mojo scene unavailable');
 if(paired||variant)a.setOptimized(merge);
 // Bypass only the completion promise and admission check for the free arm.
 // Keep the exact same Wasm compactor, input sample, draw and clock.
 const pacer=a.delivery,offer=pacer.offer,render=pacer.render;
 if(variant==='free')pacer.offer=function(stamp){
   const elapsed=this.last===null?0:Math.max(0,(stamp-this.last)/1000);
   this.render(stamp,elapsed,null);this.last=stamp;return true;
 };
 a.jump(v);
 if(a.flying)throw Error('Choose walking starts');
 // Let shadows, shader compilation, texture uploads and field pages settle.
 for(let j=0;j<240;j++){
   await raf();if(j>=16&&!r.detail.pending)break;
 }
 if(r.detail.errors||r.detail.pending)throw Error('Field layer unavailable');
 const stage=document.querySelector('#stage'),size=[stage.width,stage.height],original=r.draw;
 if(control){
   const context=stage.getContext('webgpu'),device=r.device;
   r.draw=sample=>{
     if(sample)sample();
     const encoder=device.createCommandEncoder();
     const pass=encoder.beginRenderPass({colorAttachments:[{view:context.getCurrentTexture().createView(),
       loadOp:'clear',storeOp:'store',clearValue:[.10+.001*(a.frames%40),.25,.2,1]}]});
     pass.end();device.queue.submit([encoder.finish()]);
   };
 }
 const pos=a.loc.slice(),frames=[],pages=r.detail.pages;
 const previous=await raf();
 const counters={...a.delivery.stats};
 const start=performance.mark('flint-start').startTime;
 // Resolve a timestamp pair for every actual submission, including a retry
 // between callbacks. A deferred tick must not shift the query indices.
 let notify;
 if(gpu){
   r.beginCapture(n);
   pacer.render=function(stamp,elapsed,row){
     const begin=performance.now();
     render.call(this,stamp,elapsed,row);
     notify({stamp,begin,end:performance.now()});
   };
 }
 let last=previous,old=r.mirrors.passes,prevPos=a.loc.slice(),distance=0;
 for(let i=0;i<n;i++){
   const look=i>=n/2,u=(i*2/n)%1;
   if(mobile)a.stick[1]=look?0:1;
   else if(look)a.keys.delete('KeyW');else a.keys.add('KeyW');
   a.look(v[5]+(look?1.48:.62)*Math.sin(u*Math.PI*2),v[6]+.17*Math.sin(u*Math.PI*4));
   const before=a.frames;
   const submitted=gpu?await new Promise(resolve=>{notify=resolve}):null;
   const t=gpu?submitted.stamp:await raf(),{stamp,begin,end}=submitted||window.golfSample;
   if(gpu&&a.frames!==before+1)throw Error('GPU sample count mismatch');
   if(stamp!==t||document.hidden||stage.width!==size[0]||stage.height!==size[1])throw Error('Frame alignment lost');
   const [x,y,z]=a.loc,near=(p,s)=>Math.round(p[0]/s)+':'+Math.round(p[2]/s);
   const row={focused:document.hasFocus(),submitted:a.frames-before,depth:a.delivery.depth,t:t-start,dt:t-last,cpu:end-begin,lag:begin-t,complete:end-t,look,
      mirrors:r.mirrors.passes-old,area:r.mirrors.lastArea,sun:near(prevPos,16)!==near(a.loc,16),
      fine:near(prevPos,3)!==near(a.loc,3),pages:r.detail.pages-pages};
   frames.push(row);old=r.mirrors.passes;last=t;
   distance+=Math.hypot(x-prevPos[0],z-prevPos[2]);prevPos=[x,y,z];
 }
 performance.mark('flint-end');
 pacer.offer=offer;pacer.render=render;
 // Copy the existing query pairs on their single, post-route readback.
 // Skipped passes leave stale values, so only use pairs known to have run.
 let gpuTimes=null,raw=null;
 if(gpu){
   const originalRange=GPUBuffer.prototype.getMappedRange;
   GPUBuffer.prototype.getMappedRange=function(...args){
     const range=originalRange.apply(this,args);
     if(range.byteLength===256*n)raw=new BigUint64Array(range.slice(0));
     return range;
   };
   try{gpuTimes=await r.endCapture()}finally{GPUBuffer.prototype.getMappedRange=originalRange}
 }
 a.keys.clear();a.stick.fill(0);r.draw=original;
 if(gpu){
   if(!gpuTimes||gpuTimes.length!==n)throw Error('Missing timestamp samples');
   if(!raw)throw Error('Query buffer missing');
   for(let i=0;i<n;i++){
     const f=frames[i],pair=k=>Number(raw[32*i+k+1]-raw[32*i+k])/1e6;
     f.gpu=gpuTimes[i];f.main=pair(2);f.grade=pair(4);
     f.glowAndGap=Number(raw[32*i+4]-raw[32*i+3])/1e6;
     f.reflection=(f.mirrors?pair(0):0)+(f.mirrors>1?pair(6):0);
     f.shadow=(f.sun?pair(8):0)+(f.fine?pair(10):0);
   }
 }
 if(!distance||r.detail.errors)throw Error('No movement or detail streaming failure');
 const queue=Object.fromEntries(Object.keys(counters).map(k=>[k,a.delivery.stats[k]-counters[k]]));
 queue.peak=a.delivery.stats.peak;
 return {id,queue,name:document.getElementById('title').textContent,adapter:r.adapter,size,frames,distance,start:pos};
}
module.exports={traceEnd,sizes};
if(require.main===module)(async()=>{
 fs.mkdirSync(OUT,{recursive:true});
 // Headed runs need real Wayland feedback. With the normal automation
 // flags Chrome can acknowledge a suspended swap without committing it.
 const backgroundFlags=['--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding'];
 const args=[...(onscreen?[]:backgroundFlags),
    ...(onscreen?['--window-position=0,0','--start-fullscreen']:['--window-position=-2600,-1800'])];
 if(doubleBuffer)args.push('--double-buffer-compositing');
 if(platform!=='default')args.push('--ozone-platform='+platform);
 const b=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',headless:false,args,ignoreDefaultArgs:onscreen?backgroundFlags:[]});
 const report={base,chrome:b.version(),platform,lite,paired,cross,feedback,warm,doubleBuffer,trace,gpu,control,onscreen,N,turns,paths:[],errors:[]};
 const write=()=>fs.writeFileSync(path.join(OUT,TAG+'.json'),JSON.stringify(report));
 try{
  for(const layout of LAYOUTS.split(',')){
   const [width,height,deviceScaleFactor,mobile]=sizes[layout];
   const p=await b.newPage({viewport:{width,height},deviceScaleFactor,hasTouch:mobile,isMobile:mobile});
   p.on('pageerror',e=>report.errors.push(e.message));p.on('console',m=>{if(m.type()==='error')report.errors.push(m.text().slice(0,260))});
   await p.addInitScript(()=>{
     const native=requestAnimationFrame.bind(window);
     const wrapped=new WeakMap();
     window.requestAnimationFrame=fn=>{
       if(fn.name!=='frame')return native(fn);
       if(!wrapped.has(fn))wrapped.set(fn,stamp=>{
         const begin=performance.now();fn(stamp);window.golfSample={stamp,begin,end:performance.now()};
       });
       return native(wrapped.get(fn));
     };
   });
   const url=new URL(base);url.searchParams.set('runtime','wasm');
   if(paired||cross)url.searchParams.set('compare','1');
   if(gpu)url.searchParams.set('profile','1');
   await p.goto(url.href,{waitUntil:'domcontentloaded'});await p.waitForFunction(()=>window.aspen?.frames>6&&window.golfSample||!document.querySelector('#status').innerText.includes('Preparing'));
   if(!await p.evaluate(()=>!!window.aspen))throw Error(await p.locator('#status').textContent());
   if(feedback)await p.bringToFront();
   if(process.env.FULL_WINDOW==='1'){
     const window=await p.context().newCDPSession(p);
     const {windowId,bounds}=await window.send('Browser.getWindowForTarget');
     if(bounds.windowState!=='fullscreen')
       await window.send('Browser.setWindowBounds',{windowId,bounds:{windowState:'fullscreen'}});
     report.windows??={};report.windows[layout]=await window.send('Browser.getWindowForTarget');
     await window.detach();
   }
   if(warm>0)await p.evaluate(async n=>{
     for(let i=0;i<n;i++)await new Promise(requestAnimationFrame);
   },warm);
   const cdp=trace?await b.newBrowserCDPSession():null;
   for(let round=0;round<turns;round++){
    const ids=IDS.split(',');
    for(const id of round%2?ids.reverse():ids){
    const order=(ids.indexOf(id)+round)%2?[true,false]:[false,true];
    // Counterbalance both position and order in groups of three routes.
    const arms=['live','reference','free'];
    const offset=IDS.split(',').indexOf(id)%3;
    const sequence=arms.slice(offset).concat(arms.slice(0,offset));
    if(round%2)sequence.reverse();
    for(const arm of cross?sequence:paired?order:[false]){
     const variant=cross?arm:null,merge=cross?arm!=='reference':arm;
     const tag=[TAG,layout,round,id].join('_')+(cross?'_'+arm:paired?(merge?'_merge':'_base'):'');
     if(trace)await cdp.send('Tracing.start',{categories:feedback?'wayland,graphics.pipeline,disabled-by-default-devtools.timeline.frame,disabled-by-default-display.framedisplayed,blink.user_timing':lite?'disabled-by-default-display.framedisplayed,blink.user_timing':'viz,benchmark,graphics.pipeline,gpu,blink.user_timing,disabled-by-default-frame_viewer',transferMode:'ReturnAsStream'});
     const result=await p.evaluate(capture,{id,n:N,gpu,control,mobile,merge,paired,variant});
     result.merge=merge;result.variant=variant;
     result.layout=layout;result.round=round;result.tag=tag;
     if(feedback)await p.evaluate(async()=>{for(let j=0;j<10;j++)await new Promise(requestAnimationFrame)});
     if(trace)result.present=await traceEnd(cdp,tag);
     const t=result.present,dt=t?t.slice(1).map((x,i)=>x-t[i]):result.frames.map(f=>f.dt);
     const s=stats(dt),cpu=stats(result.frames.map(f=>f.cpu));
     console.log(tag,result.size,'Hz',(1000/s.mean).toFixed(2),'over25',s.over25,'/',dt.length,'p95',s.p95.toFixed(2),'CPU95',cpu.p95.toFixed(2),gpu?'GPU95 '+stats(result.frames.map(f=>f.gpu)).p95.toFixed(2):'');
     report.paths.push(result);write();assert.deepEqual(report.errors,[]);
    }
    }
   }
   if(cdp)await cdp.detach();await p.close();
  }
 }finally{write();await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
