/* Compare two reflection policies with identical views, buffers and detail. */
const {chromium}=require('playwright'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
(async()=>{
 const mobile=!!process.env.TOUCH;
 const browser=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--disable-backgrounding-occluded-windows']});
 try{
 const page=await browser.newPage({viewport:mobile?{width:390,height:844}:{width:1280,height:760},deviceScaleFactor:mobile?2:1,isMobile:mobile,hasTouch:mobile});
 const errors=[];page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text())});
 await page.goto((process.env.URL||'http://127.0.0.1:8737/')+'?clean&manual&profile');
 await page.waitForFunction(()=>window.aspen||!document.getElementById('status').innerText.includes('Preparing'));
 if(!await page.evaluate(()=>!!window.aspen))throw Error(await page.locator('#status').textContent());
 const result=await page.evaluate(async()=>{
   const a=aspen,r=a.renderer,m=r.mirrors,stage=document.querySelector('#stage');
   const copy=document.createElement('canvas'),g=copy.getContext('2d',{willReadFrequently:true});
   const stats={adapter:r.adapter,timestamps:!!r.measure,tested:0,near:0,skipped:0,homes:0,skippedHomes:0,area:0,failed:[],peak:0,pairs:0};
   function image(){
     a.draw();
     if(copy.width!==stage.width||copy.height!==stage.height){copy.width=stage.width;copy.height=stage.height}
     g.drawImage(stage,0,0);
     return g.getImageData(0,0,copy.width,copy.height).data;
   }
   for(const [id,v] of a.areas){
     stats.tested++;
     a.jump(v);
     let near=Infinity;
     for(let i=0;i<a.scene.water.length;i+=4){
       near=Math.min(near,Math.hypot(a.loc[0]-a.scene.water[i],a.loc[2]-a.scene.water[i+1])-.6*a.scene.water[i+3]);
     }
     if(near>=95)continue;
     stats.near++;if(v[0]===4)stats.homes++;
     // Contaminate the cache with a different view before testing a skipped pass.
     m.mode='always';a.jump(a.areas.get('0-0'));a.draw();
     a.jump(v);m.mode='auto';const test=image();
     if(!m.required){stats.skipped++;if(v[0]===4)stats.skippedHomes++}
     else stats.area+=m.lastArea;
     m.mode='always';const ref=image();stats.pairs++;
     let count=0,peak=0;
     for(let j=0;j<ref.length;j+=4){
       const d=Math.max(Math.abs(ref[j]-test[j]),Math.abs(ref[j+1]-test[j+1]),Math.abs(ref[j+2]-test[j+2]));
       if(d>1)count++;
       peak=Math.max(peak,d);
     }
     stats.peak=Math.max(stats.peak,peak);
     if(count>0)stats.failed.push({id,count,peak});
     if(stats.pairs%8===0)await new Promise(requestAnimationFrame);
   }
   stats.size=[stage.width,stage.height];stats.savedFraction=1-stats.area/stats.near;
   if(!r.measure)return stats;
   const records=[];
   for(const id of ['0-0','0-13','1-7','0-4','0-5','0-6','0-15','0-30','0-31','0-32','0-34','4-1','4-4','4-55','4-100','7-1','10-15','10-18']){
     const v=a.areas.get(id);
     a.jump(v);
     for(let i=0;i<5;i++){a.draw();await r.device.queue.onSubmittedWorkDone()}
     const rows=[];
     let dist=Infinity;
     for(let j=0;j<a.scene.water.length;j+=4)dist=Math.min(dist,Math.hypot(a.loc[0]-a.scene.water[j],a.loc[2]-a.scene.water[j+1])-.6*a.scene.water[j+3]);
     // Restrict the timed comparison to cameras currently drawing every frame.
     if(dist>93)continue;
     for(let i=0;i<24;i++){
       const h=v[5]+.33*Math.sin(i*.28);
       a.look(h,v[6]+.042*Math.cos(i*.34));
       if(!a.flying)a.step(.039*Math.sin(h),-.039*Math.cos(h));
       for(const mode of (i%2?['auto','always']:['always','auto'])){
         m.mode=mode;
         const t=performance.now(),metrics=await r.measure();
         rows.push({mode,iteration:i,...metrics,hostWait:performance.now()-t});
       }
     }
     records.push({id,rows});
   }
   const percentile=(values,q)=>values.sort((a,b)=>a-b)[Math.ceil(q*values.length)-1];
   const all=records.flatMap(item=>item.rows);
   stats.gpu=['always','auto'].map(mode=>{
     const subset=all.filter(x=>x.mode===mode),q=(key,p=.5)=>percentile(subset.map(x=>x[key]),p);
     return {mode,count:subset.length,meanMirror:subset.reduce((s,x)=>s+x.mirror,0)/subset.length,medianMirror:q('mirror'),medianRender:q('render'),p95Render:q('render',.95),meanRender:subset.reduce((s,x)=>s+x.render,0)/subset.length};
   });
   stats.detail=r.detail;stats.records=records;
   return stats;
 });
 const out=path.resolve(__dirname,'../../build/golf/refit');fs.mkdirSync(out,{recursive:true});
 fs.writeFileSync(out+'/'+(mobile?'touch':'desktop')+'-profile.json',JSON.stringify(result,null,2));
 const {records,...summary}=result;console.log(JSON.stringify(summary));
 assert.deepEqual(errors,[]);assert.deepEqual(result.failed,[]);assert(result.near>0&&result.savedFraction>0);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
