// Real animation callbacks with the regular render loop, without readbacks
// or GPU queries. Cadence is not a measurement of display scanout latency.
const {chromium}=require('playwright'),path=require('path'),fs=require('fs'),assert=require('node:assert/strict');
const {pathToFileURL}=require('url');
const out=path.resolve(process.argv[2]),base=process.argv[3]||pathToFileURL(path.join(out,'AspenSquare.html')).href;
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
   args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const result=[],errors=[];
 try{
 for(const mobile of [false,true]){
   const p=await b.newPage({viewport:mobile?{width:390,height:844}:{width:1714,height:964},deviceScaleFactor:mobile?3:1,isMobile:mobile,hasTouch:mobile});
   p.on('pageerror',e=>errors.push(e.message));
   await p.goto(base+'?fixed&day');
   await p.waitForFunction(()=>window.hotel,null,{timeout:60000});
   for(const [id,modes] of [[0,['fixed','fast']],[3,['fast','fixed']],[215,['fixed','fast']],[2,['fast','fixed']]]){
     for(const mode of modes){
       const row=await p.evaluate(async({id,mode})=>{
         const h=hotel,control=document.getElementById('motionQuality');
         control.value=mode;control.dispatchEvent(new Event('change'));
         if(id>=100)h.visit(id);else h.go(id);
         const next=()=>new Promise(r=>requestAnimationFrame(r));
         const key=(key,type)=>window.dispatchEvent(new KeyboardEvent(type,{key}));
         for(let i=0;i<8;i++)await next();
         const start=h.pos.slice(),yaw=h.yaw;
         key('w','keydown');key('ArrowRight','keydown');
         const intervals=[];
         let t=0,correct=true;
         for(let i=-16;i<=90;i++){
           if(i===25){key('ArrowRight','keyup');key('ArrowLeft','keydown')}
           if(i===75){key('ArrowLeft','keyup');key('ArrowRight','keydown')}
           const now=await next();
           if(i>0)intervals.push(now-t);
           const r=h.rendering;
           if(i>=0&&(mode==='fixed'?(r.width!==h.gl.drawingBufferWidth||r.height!==h.gl.drawingBufferHeight||r.reused):!r.moving))correct=false;
           t=now;
         }
         key('ArrowRight','keyup');key('w','keyup');
         const g=h.gl;
         return {id,mode,correct,intervals,dim:[g.drawingBufferWidth,g.drawingBufferHeight],
           distance:Math.hypot(...start.map((v,i)=>v-h.pos[i])),turn:Math.abs(h.yaw-yaw),gl:g.getError()};
       },{id,mode});
       assert.equal(row.gl,0);assert.ok(row.correct&&row.turn>.01);
       result.push({mobile,...row});
       console.log(mobile?'touch':'desktop',id,mode,(90000/row.intervals.reduce((a,b)=>a+b)).toFixed(1),'callbacks/s');
     }
   }
   await p.close();
 }
 assert.deepEqual(errors,[]);
 const summary=[];
 for(const mobile of [false,true])for(const mode of ['fixed','fast']){
   const rows=result.filter(r=>r.mode===mode&&r.mobile===mobile);
   const intervals=rows.flatMap(r=>r.intervals).sort((a,b)=>a-b);
   const n=intervals.length;
   summary.push({mobile,mode,output:rows[0].dim,frames:n,callbacksPerSecond:1000*n/intervals.reduce((a,b)=>a+b),
     medianMs:intervals[n/2],p95Ms:intervals[Math.ceil(.95*n)-1],over25ms:intervals.filter(ms=>ms>25).length});
 }
 console.log(summary);
 fs.writeFileSync(path.join(out,'cadence.json'),JSON.stringify({summary,result,errors},null,2));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
