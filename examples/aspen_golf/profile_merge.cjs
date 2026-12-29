// A/B the actual Mojo compactor with identical ordered input and GPU state.
// The manual benchmark has its own explicit queue and never uses live rAF.
const {chromium}=require('playwright'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const out=process.env.OUT||'build/golf/pacing';
async function run(){
 fs.mkdirSync(out,{recursive:true});
 const b=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
    args:['--window-position=-2600,-1800','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 try{
 const report=[];
 for(const [layout,width,height,touch] of [['pc',1280,720,false],['portrait',390,844,true],['landscape',844,390,true]]){
   const p=await b.newPage({viewport:{width,height},deviceScaleFactor:2,isMobile:touch,hasTouch:touch});
   const errors=[];p.on('pageerror',e=>errors.push(e.message));p.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,250))});
   const url=new URL(process.env.URL||'https://flint-aspen-golf.netlify.app/');url.searchParams.set('benchmark','1');url.searchParams.set('compare','1');
   await p.goto(url.href);await p.waitForSelector('#start-benchmark');
   const s=await p.evaluate(async()=>{
     const a=aspen,r=a.renderer,c=document.querySelector('#stage'),target=document.createElement('canvas');
     if(!r.measure||a.runtime!=='wasm')throw Error('WebGPU timestamps and Wasm are required');
     target.width=c.width;target.height=c.height;
     const ctx=target.getContext('2d',{willReadFrequently:true});
     const done=()=>r.device.queue.onSubmittedWorkDone();
     const results={adapter:r.adapter,size:[c.width,c.height],pairs:0,changed:0,peak:0,runs:[]};
     const n=96;
     function reset(v,merge){
       a.setOptimized(merge);a.selectRuntime('wasm');a.jump(v);
     }
     function step(v,i){
       const u=i*2/n;
       a.stick[1]=u<1?1:0;
       a.look(v[5]+(u<1?.62:1.48)*Math.sin(u*Math.PI*2),v[6]+.17*Math.sin(u*Math.PI*4));
       a.tick(1/60);
     }
     // Count draws and compare bytes in a separate run outside the timers.
     function image(v,i,merge){
       reset(v,merge);
       const proto=GPURenderPassEncoder.prototype,original=proto.drawIndexed;
       let draws=0,triangles=0;
       proto.drawIndexed=function(count,instances=1,...rest){
         draws++;triangles+=count*instances/3;return original.call(this,count,instances,...rest);
       };
       try{step(v,i)}finally{proto.drawIndexed=original}
       ctx.drawImage(c,0,0);return {draws,triangles,data:ctx.getImageData(0,0,c.width,c.height).data};
     }
     for(const [k,id] of ['0-0','0-9','0-5','4-1','1-7','0-23'].entries()){
       const v=a.areas.get(id);
       for(const merge of [false,true]){
         reset(v,merge);
         for(let i=0;i<12;i++)step(v,i);
         await done();
       }
       for(let j=0;j<160;j++){
         a.draw();await done();await new Promise(requestAnimationFrame);
         if(j>3&&!r.detail.pending)break;
       }
       if(r.detail.errors||r.detail.pending)throw Error('Field cache unavailable');
       let calls=[0,0],triangles=0;
       for(const i of [0,9,30,61,77,89]){
         const x=image(v,i,false),y=image(v,i,true);
         if(x.triangles!==y.triangles)throw Error('Changed triangle count');
         calls[0]+=x.draws;calls[1]+=y.draws;triangles+=x.triangles;
         for(let j=0;j<x.data.length;j++){
           const diff=Math.abs(x.data[j]-y.data[j]);if(diff){results.changed++;results.peak=Math.max(diff,results.peak)}
         }
         results.pairs++;
       }
       for(let rep=0;rep<2;rep++)for(const merge of (k+rep)%2?[true,false]:[false,true]){
         reset(v,merge);a.draw();await done();
         const cpu=[],poses=[];r.beginCapture(n);
         const t=performance.now();
         for(let i=0;i<n;i++){
           const prev=performance.now();step(v,i);cpu.push(performance.now()-prev);
           poses.push(...a.loc,a.yaw,a.pitch,r.detail.fine,r.mirrors.planes.length);
           if(i%6===5)await done();
         }
         const elapsed=(performance.now()-t)/n;
         const gpu=await r.endCapture();
         if(!gpu||gpu.some(g=>!Number.isFinite(g)))throw Error('Missing GPU times');
         if(results.runs.at(-1)?.id===id&&poses.some((x,i)=>x!==results.runs.at(-1).poses[i]))throw Error('Input or detail drift');
         results.runs.push({id,merge,rep,calls,triangles,cpu,gpu,elapsed,poses});
       }
     }
     for(const row of results.runs)delete row.poses;
     return results;
   });
   assert.deepEqual(errors,[]);
   const mean=v=>v.reduce((a,b)=>a+b,0)/v.length;
   console.log(layout,s.pairs,s.changed,s.peak,[false,true].map(merge=>{
     const rows=s.runs.filter(x=>x.merge===merge);
     return {merge,cpu:mean(rows.flatMap(x=>x.cpu)),gpu:mean(rows.flatMap(x=>x.gpu)),elapsed:mean(rows.map(x=>x.elapsed)),indexedDraws:mean(rows.map(x=>x.calls[+merge]))/6};
   }));
   report.push({layout,...s});fs.writeFileSync(path.join(out,'merge.json'),JSON.stringify(report));
   assert.equal(s.changed,0,'Image changed');await p.close();
 }
 }finally{await b.close()}
}
if(require.main===module)run().catch(e=>{console.error(e);process.exitCode=1});
