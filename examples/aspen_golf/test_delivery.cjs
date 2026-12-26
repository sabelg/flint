// Exercise the production scheduler in a real WebGPU browser. Delay only the
// notification after genuine queue completion, never the recorded GPU work.
const {chromium}=require('playwright'),assert=require('node:assert/strict'),fs=require('node:fs');
(async()=>{
 const b=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--disable-backgrounding-occluded-windows']});
 try{
  for(const mobile of [false,true]){
   const p=await b.newPage({viewport:mobile?{width:390,height:844}:{width:1280,height:760},isMobile:mobile,hasTouch:mobile,deviceScaleFactor:mobile?2:1});
   const errors=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
   const url=new URL(process.env.URL||'http://127.0.0.1:8737/');
   url.searchParams.set('diagnostics','1');url.searchParams.set('runtime','wasm');url.searchParams.set('view','0-9');
   await p.goto(url.href);await p.waitForFunction(()=>window.aspen?.frames>8);
   const before=await p.evaluate(async()=>{
     const a=aspen,q=a.renderer.device.queue,original=q.onSubmittedWorkDone.bind(q);
     window.release=[];
     q.onSubmittedWorkDone=()=>{const work=original();return new Promise((resolve,reject)=>window.release.push(()=>work.then(resolve,reject)))};
     return [a.yaw,a.loc.slice()];
   });
   await p.waitForFunction(()=>aspen.delivery.depth===2&&aspen.delivery.pending);
   const previous=await p.evaluate(()=>aspen.frames);
   if(mobile){
     const c=await p.context().newCDPSession(p),touch=(type,touchPoints)=>c.send('Input.dispatchTouchEvent',{type,touchPoints});
     await touch('touchStart',[{x:175,y:350,id:1}]);await touch('touchMove',[{x:253,y:350,id:1}]);await touch('touchEnd',[]);
   }else{
     await p.mouse.move(320,245);await p.mouse.down();await p.mouse.move(412,245,{steps:5});await p.mouse.up();
   }
   assert.equal(await p.evaluate(()=>aspen.frames),previous);
   const state=await p.evaluate(()=>{
     const a=aspen;
     delete a.renderer.device.queue.onSubmittedWorkDone;
     const held=window.release.length;
     for(const release of window.release)release();
     return held;
   });
   assert.equal(state,2);
   await p.waitForFunction(prev=>aspen.frames>prev+4,previous);
   assert(Math.abs((await p.evaluate(()=>aspen.yaw))-before[0])>.1);
   const saving=p.waitForEvent('download');
   if(mobile)await p.tap('#save-pacing');else await p.click('#save-pacing');
   const report=JSON.parse(fs.readFileSync(await (await saving).path(),'utf8'));
   assert.equal(report.limit,2);assert.equal(report.stats.peak,2);assert(report.stats.deferred>0);
   assert(report.samples.some(row=>row.inputAge>=0));
   assert(report.samples.some(row=>row.source>row.draws&&row.draws>0));
   assert(report.samples.some(row=>row.queueMs>=0));
   assert.equal(report.stats.failed,0);assert.deepEqual(errors,[]);
   console.log('PASS',mobile?'touch':'desktop',report.stats);
   await p.close();
  }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
