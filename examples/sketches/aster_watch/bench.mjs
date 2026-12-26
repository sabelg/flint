// Run from a directory with playwright-core installed. No source changes or remote assets.
import {createRequire} from 'node:module';
import {createServer} from 'node:http';
import {readFileSync,statSync,writeFileSync} from 'node:fs';
import {resolve,extname,sep} from 'node:path';
const {chromium}=createRequire(resolve('package.json'))('playwright-core');
const [kind,path,output,width='1280',height='720',runs='3']=process.argv.slice(2);
const root=resolve(path), single=statSync(root).isFile();
const server=createServer((req,res)=>{
  try{
    const rel=new URL(req.url,'http://localhost').pathname;
    if(rel==='/favicon.ico'){res.writeHead(204);res.end();return}
    const file=single?root:resolve(root,'.'+(rel==='/'?'/index.html':rel));
    if(single&&rel!=='/'||!single&&!file.startsWith(root+sep))throw Error();
    const data=readFileSync(file);
    res.writeHead(200,{'Content-Type':{'.js':'text/javascript','.html':'text/html','.css':'text/css','.wasm':'application/wasm'}[extname(file)]||'application/octet-stream','Cache-Control':'no-store'});res.end(data);
  }catch{res.writeHead(404);res.end()}
});
await new Promise(r=>server.listen(0,'127.0.0.1',r));
const args=['--enable-gpu','--use-angle=gl','--ignore-gpu-blocklist','--disable-dev-shm-usage','--enable-precise-memory-info'];
const results={kind,viewport:[+width,+height],args,runs:[]};
try{
for(let round=0;round<+runs;round++){
 const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',headless:true,args});
 try{
 results.chrome=browser.version();
 const page=await browser.newPage({viewport:{width:+width,height:+height},deviceScaleFactor:1});
 const errors=[];page.on('pageerror',e=>{errors.push(e.message);console.error(e.message.slice(0,300))});
 page.on('console',msg=>{if(msg.type()==='error')console.error(msg.text().slice(0,180))});
 await page.addInitScript(()=>{
   const a=window.audit={stamps:[],calls:[],long:[],first:0,probing:true};
   const gl=WebGL2RenderingContext.prototype,orig={}; let draws=0,tri=0;
   new PerformanceObserver(list=>a.long.push(...list.getEntries().map(e=>[e.startTime,e.duration]))).observe({type:'longtask',buffered:true});
   a.probe=enable=>{
     for(const method of ['drawArrays','drawElements','drawArraysInstanced','drawElementsInstanced']){
       orig[method]??=gl[method];
       gl[method]=!enable?orig[method]:function(...xs){
         draws++;
         const n=xs[method.includes('Arrays')?2:1],inst=method.endsWith('Instanced')?xs.at(-1):1;
         if(xs[0]===4) tri+=Math.floor(n/3)*inst;
         else if(xs[0]===5||xs[0]===6)tri+=Math.max(0,n-2)*inst;
         return orig[method].apply(this,xs);
       };
     }
     a.probing=enable;
   };
   a.probe(true);
   function tick(){
     const now=performance.now();
     if(draws){
       if(!a.first){
         a.first=now;
         const c=document.querySelector('canvas'),g=c.getContext('webgl2');
         a.renderer=g.getParameter(g.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL);
         a.probe(false);
       }
       a.calls.push([draws,tri]);draws=tri=0;
     }
     a.stamps.push(now);requestAnimationFrame(tick);
   }
   requestAnimationFrame(tick);
 });
 await page.goto('http://127.0.0.1:'+server.address().port+'/',{waitUntil:'commit',timeout:120000});
 await page.waitForFunction(()=>window.audit?.first>0,null,{timeout:150000});
 if(process.env.END_FRAME)await page.evaluate(()=>{window.auditEndFrame=true});
 const run=await page.evaluate(()=>({first:audit.first,renderer:audit.renderer,bytes:performance.getEntriesByType('navigation')[0].encodedBodySize+performance.getEntriesByType('resource').reduce((n,r)=>n+r.encodedBodySize,0)}));
 console.log('first',round,run);
 // Isolate shader waits from the frame-rate test. Reproduce the same mode order.
 if (kind==='waits'){
   for(const mode of ['Tour','Fly']){
     await page.evaluate(m=>document.getElementById(m).click(),mode);
     if(mode==='Fly')await page.keyboard.down('w');
     await page.waitForTimeout(8650);await page.keyboard.up('w');
   }
   await page.evaluate(()=>{
     const gl=WebGL2RenderingContext.prototype;
     audit.slow=[];
     for(const k of ['getProgramInfoLog','linkProgram','compileShader','getUniformLocation','getProgramParameter','drawElements','drawArrays']){
       const fn=gl[k];
       gl[k]=function(...xs){
         const start=performance.now(),v=fn.apply(this,xs),dt=performance.now()-start;
         if(dt>10)audit.slow.push([k,start,dt]);
         return v;
       };
     }
     document.getElementById('Walk').click();
   });
   await page.keyboard.down('w');await page.waitForTimeout(14000);
   const data=await page.evaluate(()=>({slow:audit.slow,long:audit.long}));
   writeFileSync(output,JSON.stringify(data));
   break;
 }
 run.samples=[];run.errors=errors;
 for(const mode of ['Tour','Fly','Walk']){
   await page.evaluate(mode=>document.getElementById(mode).click(),mode);
   if(mode!=='Tour')await page.keyboard.down('w');
   await page.waitForTimeout(1800);
   const raw=await page.evaluate(async()=>{
     const wait=ms=>new Promise(r=>setTimeout(r,ms));
     const start=performance.now();audit.stamps=[];await wait(6000);
     // A timer can fire before a delayed rAF. For the follow-up, collect the
     // first callback after the deadline to include an otherwise censored tail.
     if(window.auditEndFrame)await new Promise(requestAnimationFrame);
     const times=audit.stamps.slice(),end=performance.now();
     audit.calls=[];audit.probe(true);await wait(850);audit.probe(false);
     const c=document.querySelector('canvas');
     return {times,start,end,calls:audit.calls,canvas:[c.width,c.height],heap:performance.memory.usedJSHeapSize,
       long:audit.long.filter(([s])=>s>=start&&s<end),label:document.querySelector('#place')?.textContent};
   });
   if(mode!=='Tour')await page.keyboard.up('w');
   const ts=raw.times,deltas=ts.slice(1).map((v,i)=>v-ts[i]).sort((a,b)=>a-b);
   const pct=(arr,q)=>arr[Math.max(0,Math.ceil(arr.length*q)-1)];
   if(deltas.length<2||!raw.calls.length)throw Error('no rendered frames in '+mode);
   const sample={mode,fps:1000*deltas.length/(ts.at(-1)-ts[0]),p50:pct(deltas,.5),p95:pct(deltas,.95),p99:pct(deltas,.99),over33:deltas.filter(t=>t>33.34).length/deltas.length,
     draws:pct(raw.calls.map(a=>a[0]).sort((a,b)=>a-b),.5),triangles:pct(raw.calls.map(a=>a[1]).sort((a,b)=>a-b),.5),...raw};
   console.log(mode,sample.fps.toFixed(1),sample.p95.toFixed(1),sample.draws,sample.triangles,sample.canvas,raw.label);
   run.samples.push(sample);
   if(!round)await page.screenshot({path:output+'-'+mode+'.png',timeout:90000});
 }
 run.startupTasks=await page.evaluate(()=>audit.long.filter(([s])=>s<audit.first));
 results.runs.push(run);writeFileSync(output,JSON.stringify(results));
 }finally{await browser.close()}
}
}finally{server.close()}
