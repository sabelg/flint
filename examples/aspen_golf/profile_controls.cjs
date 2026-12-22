// Browser-delivered mouse/key and two-touch paths. Layout emulation still
// uses the host GPU, Chrome, window manager and input stack.
'use strict';
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const {traceEnd,sizes}=require('./profile_pacing.cjs');
const {OUT='build/golf/pacing',TAG='input',URL:base='https://flint-aspen-golf.netlify.app/',
       LAYOUTS='pc,portrait,landscape',IDS='0-0,0-9'}=process.env;
const pairedScreen=process.env.PAIRED_SCREEN==='1';
const rawProbe=process.env.RAW_PROBE==='1';
const pairedTouch=process.env.PAIRED_TOUCH==='1', streamed=pairedScreen||rawProbe||pairedTouch||process.env.STREAM==='1';
const doubleBuffer=process.env.DOUBLE_BUFFER==='1', duration=Number(process.env.MOTION_MS||2200);
async function exercise(page,session,mobile,w,h){
 const pad=await page.locator('#pad').boundingBox();
 const touch=(type,touchPoints)=>session.send('Input.dispatchTouchEvent',{type,touchPoints});
 const center={x:Math.round(w*.64),y:Math.round(h*.54),id:2};
 const controls=mobile?{x:pad.x+pad.width/2,y:pad.y+pad.height*.09,id:1}:null;
 for(const walk of [true,false]){
   if(mobile)await touch('touchStart',walk?[controls,center]:[center]);
   else{
     await page.mouse.move(center.x,center.y);
     await page.mouse.down();if(walk)await page.keyboard.down('w');
   }
   if(!walk)await page.evaluate(()=>performance.mark('flint-turn').startTime);
   const start=performance.now(),pending=[];
   for(let i=0;performance.now()-start<duration;i++){
     const phase=(performance.now()-start)*Math.PI*2/duration;
     const point={id:2,x:center.x+Math.round(Math.min(w*.24,195)*Math.sin(phase)),
        y:center.y+Math.round(33*Math.sin(2*phase))};
     if(mobile){
       const stick=walk?{...controls,x:controls.x+6*Math.sin(phase)}:null;
       const sent=touch('touchMove',walk?[stick,point]:[point]);
       if(streamed)pending.push(sent);else await sent;
     }else await page.mouse.move(point.x,point.y);
     const delay=start+(i+1)*1000/60-performance.now();
     if(delay>0)await new Promise(resolve=>setTimeout(resolve,delay));
     else i=Math.max(i,Math.floor((performance.now()-start)*.06)-1);
   }
   await Promise.all(pending);
   if(mobile)await touch('touchEnd',[]);
   else{await page.mouse.up();if(walk)await page.keyboard.up('w')}
 }
}
async function run(){
 fs.mkdirSync(OUT,{recursive:true});
 const b=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',headless:false,
   ignoreDefaultArgs:['--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding'],
   args:[...(pairedScreen?[]:['--start-fullscreen']),'--window-position=0,0',...(doubleBuffer?['--double-buffer-compositing']:[])]});
 const report={base,chrome:b.version(),trace:true,feedback:true,control:false,doubleBuffer,streamed,pairedTouch,rawProbe,pairedScreen,onscreen:true,paths:[],errors:[]};
 const save=()=>fs.writeFileSync(path.join(OUT,TAG+'.json'),JSON.stringify(report));
 try{
   const trace=await b.newBrowserCDPSession();
   for(const layout of LAYOUTS.split(',')){
     const [width,height,deviceScaleFactor,mobile]=sizes[layout];
     const page=await b.newPage({viewport:{width,height},deviceScaleFactor,hasTouch:mobile,isMobile:mobile});
     page.on('pageerror',e=>report.errors.push(e.message));
     const session=await page.context().newCDPSession(page);
     if(pairedTouch){
       assert(mobile);
       await page.addInitScript(()=>{
         const native=EventTarget.prototype.addEventListener;
         const legacy=[];
         EventTarget.prototype.addEventListener=function(type,fn,opts){
           if((this.id==='stage'||this.id==='pad')&&type.startsWith('touch'))legacy.push([this,type,fn,opts]);
           native.call(this,type,fn,opts);
         };
         window.useLegacy=enabled=>{
           EventTarget.prototype.addEventListener=native;
           if(legacy.length!==8)throw Error('Unexpected legacy handler count '+legacy.length);
           for(const [el,t,fn,opts] of legacy){
             el.removeEventListener(t,fn,opts);
             if(enabled)el.addEventListener(t,fn,opts);
           }
         };
       });
     }
     if(process.env.FULL_WINDOW==='1'){
       const {windowId,bounds}=await session.send('Browser.getWindowForTarget');
       if(bounds.windowState!=='fullscreen')
         await session.send('Browser.setWindowBounds',{windowId,bounds:{windowState:'fullscreen'}});
       report.windows??={};report.windows[layout]=await session.send('Browser.getWindowForTarget');
     }
     await page.goto(base);
     await page.waitForFunction(()=>window.aspen?.frames>45);
     const paired=pairedScreen||pairedTouch;
     assert(!(pairedScreen&&pairedTouch));
     for(let round=0;round<(paired?2:1);round++){
     const ids=IDS.split(',');
     for(const id of round?ids.reverse():ids){
     const order=pairedScreen?['window','fullscreen']:['standard','pointer'];
     if(IDS.split(',').indexOf(id)%2!==round)order.reverse();
     for(const variant of paired?order:[null]){
       const tag=[TAG,layout,id].join('_')+(paired?'_'+round+'_'+variant:'');
       let bounds=null;
       if(pairedScreen){
         await page.evaluate(async full=>{
           if(full&&!document.fullscreenElement)await document.documentElement.requestFullscreen();
           if(!full&&document.fullscreenElement)await document.exitFullscreen();
           if(!!document.fullscreenElement!==full)throw Error('Fullscreen transition rejected');
         },variant==='fullscreen');
         await page.waitForTimeout(1400);
         bounds=(await session.send('Browser.getWindowForTarget')).bounds;
       }
       if(pairedTouch)await page.evaluate(value=>window.useLegacy(value),variant==='standard');
       await page.evaluate(async id=>{
         const a=aspen;if(a.runtime!=='wasm')throw Error('Mojo required');
         a.jump(a.areas.get(id));
         for(let i=0;i<200;i++){
           await new Promise(requestAnimationFrame);
           if(i>=30&&!a.renderer.detail.pending)break;
         }
         if(a.renderer.detail.pending||a.renderer.detail.errors)throw Error('Field layer not ready');
         // Use the built-in timing ring. The regular HUD remains unchanged.
         a.delivery.history=Array(2048);a.delivery.cursor=0;
       },id);
       await trace.send('Tracing.start',{categories:'wayland,graphics.pipeline,disabled-by-default-devtools.timeline.frame,disabled-by-default-display.framedisplayed,blink.user_timing',transferMode:'ReturnAsStream'});
       await page.evaluate(probe=>{
         const a=aspen;
         const m=window.motion={seen:0,ages:[],dispatch:[],afterDispatch:[],distance:0,travel:0,last:a.loc.slice(),yaw:a.yaw,stamp:null,
             counters:{...a.delivery.stats},start:performance.mark('flint-start').startTime};
         m.pointer=e=>{if(e.target.id==='stage'){m.seen++;m.stamp=m.moveTime=e.timeStamp;m.arrived=performance.now();m.dispatch.push(m.arrived-m.stamp)}};
         window.addEventListener('pointermove',m.pointer,true);
         // Observe both event streams without changing the production camera.
         // Compare available event timestamps at the same admitted render.
         m.pairs=[];
         if(probe){
           if(!('onpointerrawupdate' in window))throw Error('Raw input unavailable');
           m.raw=e=>{if(e.target.id==='stage')m.rawTime=e.timeStamp};
           m.reset=()=>{m.moveTime=m.rawTime=null};
           m.render=a.delivery.render;
           a.delivery.render=function(...args){
             const now=performance.now();
             if(m.moveTime!=null&&m.rawTime!=null)m.pairs.push([now-m.moveTime,now-m.rawTime]);
             return m.render.apply(this,args);
           };
           window.addEventListener('pointerrawupdate',m.raw,true);
           window.addEventListener('pointerup',m.reset,true);
           window.addEventListener('pointercancel',m.reset,true);
         }
         m.sample=()=>{
           if(m.stamp!=null){m.ages.push(performance.now()-m.stamp);m.afterDispatch.push(performance.now()-m.arrived);m.stamp=null}
           m.distance+=Math.hypot(a.loc[0]-m.last[0],a.loc[2]-m.last[2]);
           m.travel+=Math.abs(a.yaw-m.yaw);m.yaw=a.yaw;m.last=a.loc.slice();
           m.frame=requestAnimationFrame(m.sample);
         };
         m.sample();
       },rawProbe);
       await exercise(page,session,mobile,width,height);
       const result=await page.evaluate(async()=>{
         const a=aspen,d=a.delivery,m=motion,end=performance.mark('flint-end').startTime;
         cancelAnimationFrame(m.frame);window.removeEventListener('pointermove',m.pointer,true);
         if(m.render){
           d.render=m.render;
           window.removeEventListener('pointerrawupdate',m.raw,true);
           window.removeEventListener('pointerup',m.reset,true);
           window.removeEventListener('pointercancel',m.reset,true);
         }
         const mid=performance.getEntriesByName('flint-turn').at(-1).startTime;
         const queue=Object.fromEntries(Object.keys(m.counters).map(k=>[k,d.stats[k]-m.counters[k]]));
         for(let j=0;j<10;j++)await new Promise(requestAnimationFrame);
         const ticks=d.samples().filter(x=>x.stamp>=m.start&&x.stamp<end);
         const frames=ticks.map(x=>({...x,t:x.stamp-m.start,dt:x.interval,lag:x.delay,look:x.stamp>=mid,
             complete:x.submitted==null?null:x.submitted-x.stamp}));
         const canvas=document.querySelector('#stage');
         return {size:[canvas.width,canvas.height],pairs:m.pairs,distance:m.distance,yawTravel:m.travel,events:m.seen,ages:m.ages,dispatch:m.dispatch,afterDispatch:m.afterDispatch,
            turnAt:mid-m.start,queue,frames,adapter:a.renderer.adapter,visible:!document.hidden};
       });
       result.present=await traceEnd(trace,tag);
       Object.assign(result,{tag,id,layout,round,variant,bounds});
       report.paths.push(result);save();
       assert(result.distance>.1&&result.events>10&&result.yawTravel>.7&&result.visible);
       assert.deepEqual(report.errors,[]);
       console.log(tag,'m',result.distance.toFixed(1),'rad',result.yawTravel.toFixed(1),'events',result.events,
                   'callbacks',result.frames.length,'expired',result.queue.expired);
     }
     }
     }
     await page.close();
   }
 }finally{save();await b.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
