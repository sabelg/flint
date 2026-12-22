// On-device, paired comparison. Both paths share one canvas, scene, WebGPU
// device, shader set, residency policy and deterministic input sequence.
(()=>{
 'use strict';
 const a=window.aspen,r=a.renderer,canvas=document.getElementById('stage');
 const routes=[['0-0','18th pond'],['0-9','Truscott Place'],['0-5','Red Mountain Grill'],
               ['4-1','Truscott home'],['1-7','7th tee'],['0-23','West galleries']];
 const frames=60,rounds=2,dt=1/60;
 const tick=()=>new Promise(requestAnimationFrame);
 const done=()=>r.device.queue.onSubmittedWorkDone();
 const mean=x=>x.reduce((s,v)=>s+v,0)/x.length;
 const p95=x=>x.slice().sort((a,b)=>a-b)[Math.ceil(.95*x.length)-1];
 const panel=document.createElement('div');
 panel.id='golf-bench';
 panel.innerHTML=`<style>
 #golf-bench{position:fixed;z-index:3;bottom:max(18px,env(safe-area-inset-bottom));left:50%;transform:translateX(-50%);width:min(450px,calc(100% - 28px));padding:24px;color:#f8f6ee;background:#112e29f5;border:1px solid #ffffff30;border-radius:18px;box-shadow:0 10px 50px #061d203d;max-height:90dvh;overflow:auto;touch-action:pan-y}
 #golf-bench small{color:#dfc795}#golf-bench h2{font-size:34px;margin-top:10px}
 #golf-bench p{font-size:14px;color:#dce7dc;margin:12px 0 18px}#golf-bench button{background:#f7f2e6;color:#193931;width:100%;font-weight:600}
 #golf-bench a{color:inherit;text-decoration:underline;text-underline-offset:4px}
 #golf-bench table{width:100%;font-variant-numeric:tabular-nums;border-collapse:collapse;margin:14px 0;font-size:14px}
 #golf-bench td,#golf-bench th{text-align:right;padding:6px 0;border-bottom:1px solid #ffffff21}
 #golf-bench th:first-child,#golf-bench td:first-child{text-align:left}
 #golf-bench.running{padding:13px 18px;pointer-events:none}#golf-bench progress{width:100%;height:6px;accent-color:#e4c58a}
 </style><div id="bench-content" aria-live="polite"></div>`;
 document.body.appendChild(panel);
 const ui=panel.lastElementChild;
 const base=location.pathname;
 const launch='<small>Flint v37 &nbsp; / &nbsp; WebGPU</small><h2>Walking test</h2>'+
   '<p>Compare JavaScript and Mojo WebAssembly on six routes through Aspen Golf Club and Truscott Place. Each route includes walking and turning in place.</p>'+
   '<p>Keep this tab open and your device in the same orientation for about two minutes. Results stay on your device.</p>'+
   '<button id="start-benchmark">Start comparison</button>';
 function reset(mode,v){
   a.selectRuntime(mode);
   a.jump(v);
   if(a.flying||a.runtime!==mode)throw Error('Incorrect camera or runtime');
 }
 function input(v,i,action){
   const u=i/frames;
   a.look(v[5]+(action==='walk'?.62:1.48)*Math.sin(u*Math.PI*2),v[6]+.17*Math.sin(u*Math.PI*3));
   // The touch pad and keyboard converge on these same local movement axes.
   a.stick[1]=action==='walk'?1:0;
 }
 async function prime(v){
   for(const mode of ['js','wasm']){
     reset(mode,v);
     for(let i=0;i<8;i++){input(v,i,'walk');a.tick(dt)}
     await done();
   }
   // A distant phone may take several round trips to fill a tile cache.
   // Give the network time to settle before starting the measured replay.
   const deadline=performance.now()+20000;
   for(let i=0;performance.now()<deadline;i++){
     const before=r.detail.pages;a.draw();await done();await tick();
     if(i>=3&&before===r.detail.pages&&!r.detail.pending)break;
   }
   if(r.detail.pending||r.detail.errors)throw Error('Terrain pages did not finish loading. Reload and try again.');
 }
 function summarize(runs){
   return ['js','wasm'].map(mode=>{
     const matches=runs.filter(b=>b.mode===mode);
     const cpu=matches.flatMap(b=>b.cpu),gpu=matches.flatMap(b=>b.gpu||[]);
     const intervals=matches.flatMap(b=>b.intervals),serial=matches.flatMap(b=>b.serial);
     return {mode,frames:cpu.length,cpu:mean(cpu),cpuP95:p95(cpu),gpu:gpu.length?mean(gpu):null,
       gpuP95:gpu.length?p95(gpu):null,fps:1000/mean(intervals),frameP95:p95(intervals),
       serial:mean(serial),serialP95:p95(serial)};
   });
 }
 function present(report){
   const [js,wasm]=report.summary;
   const rows=[['CPU work','cpu'],['CPU p95','cpuP95'],['GPU time','gpu'],['GPU p95','gpuP95'],
               ['Frame p95','frameP95'],['FPS','fps'],['Queue test¹','serial']];
   const unit=(value,k)=>value==null?'—':value.toFixed(k==='fps'?1:2)+(k==='fps'?'':' ms');
   ui.innerHTML='<small>Flint v37 &nbsp; / &nbsp; '+report.buffer.join(' × ')+'</small><h2>Walking results</h2>'+
     '<table><tr><th>Per frame</th><th>JavaScript</th><th>Mojo Wasm</th></tr>'+
     rows.map(([label,k])=>'<tr><td>'+label+'</td><td>'+unit(js[k],k)+'</td><td>'+unit(wasm[k],k)+'</td></tr>').join('')+'</table>'+
     '<p>¹ Separate test from movement through GPU queue completion. FPS follows the display refresh rate.'+
     (!report.timestamps?' This browser does not expose GPU timestamps.':'')+'</p>'+
     '<button id="save-benchmark">Save data</button><p style="text-align:center;margin-bottom:0"><a id="tour">Explore the course</a></p>';
   ui.querySelector('#tour').href=base;
   ui.querySelector('#save-benchmark').onclick=()=>{
     const url=URL.createObjectURL(new Blob([JSON.stringify(report)],{type:'application/json'}));
     const link=document.createElement('a');link.href=url;link.download='aspen-walking.json';
     document.body.appendChild(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),30000);
   };
 }
 async function run(){
   const fixed=[innerWidth,innerHeight,devicePixelRatio];
   let interrupted=false;
   const check=()=>{
     if(document.hidden||innerWidth!==fixed[0]||innerHeight!==fixed[1]||devicePixelRatio!==fixed[2])interrupted=true;
   };
   document.addEventListener('visibilitychange',check);window.addEventListener('resize',check);
   let lock;
   try{
     try{lock=await navigator.wakeLock?.request('screen')}catch{}
     panel.className='running';
     ui.innerHTML='<small></small><div></div><progress></progress>';
     const runs=[],steps=routes.length*2*rounds*2;
     const report={version:1,userAgent:navigator.userAgent,adapter:r.adapter,viewport:fixed,
       touch:matchMedia('(pointer:coarse)').matches,timestamps:!!r.measure,dt,frames,rounds,runs};
     const progress=ui.querySelector('progress');progress.max=steps;
     for(let at=0;at<routes.length;at++){
       const [id,name]=routes[at],v=a.areas.get(id);
       ui.querySelector('small').textContent=name;
       ui.querySelector('div').textContent='Preparing both versions…';
       await prime(v);
       for(const action of ['walk','look'])for(let round=0;round<rounds;round++){
         const order=(round+at+(action==='look'))%2?['wasm','js']:['js','wasm'];
         let reference;
         for(const mode of order){
           check();if(interrupted)throw Error('Screen size or active tab changed. Please rerun the test.');
           ui.querySelector('div').textContent=(action==='walk'?'Walking':'Looking around')+' · '+
             (mode==='js'?'JavaScript':'Mojo Wasm')+' · '+(runs.length+1)+' / '+steps;
           progress.value=runs.length;
           reset(mode,v);a.draw();await done();
           const cpu=[],intervals=[],poses=[],serial=[],detail=[],planes=[];
           let previous=await tick();
           r.beginCapture(frames);
           for(let i=0;i<frames;i++){
             const t=performance.now();input(v,i,action);a.tick(dt);cpu.push(performance.now()-t);
             poses.push(...a.loc,a.yaw,a.pitch);detail.push(r.detail.coarse,r.detail.fine);
             planes.push(r.mirrors.planes.map(p=>p.id).join(','));
             const now=await tick();intervals.push(now-previous);previous=now;
           }
           const gpu=await r.endCapture();
           if(reference){
             if(poses.some((v,i)=>Math.abs(v-reference.poses[i])>1e-8)||
                planes.some((v,i)=>v!==reference.planes[i])||detail.some((v,i)=>v!==reference.detail[i]))
               throw Error('Paired frames diverged at '+name+'. Results discarded.');
           }else reference={poses,planes,detail};
           // This independent pass measures actual queue completion without
           // the rAF cap. Never interpret reciprocal GPU time as observed FPS.
           reset(mode,v);a.draw();await done();
           for(let i=0;i<12;i++){
             const t=performance.now();input(v,i*5,action);a.tick(dt);await done();serial.push(performance.now()-t);
           }
           runs.push({id,name,action,mode,round,cpu,gpu,intervals,serial,
             distance:Math.hypot(poses.at(-5)-v[2],poses.at(-3)-v[4])});
         }
       }
     }
     if(interrupted||r.detail.errors)throw Error('Interrupted comparison. Reload and try again.');
     report.buffer=[canvas.width,canvas.height];report.summary=summarize(runs);
     report.byMotion={walk:summarize(runs.filter(b=>b.action==='walk')),look:summarize(runs.filter(b=>b.action==='look'))};
     window.golfResults=report;present(report);
   }finally{
     document.removeEventListener('visibilitychange',check);window.removeEventListener('resize',check);
     if(lock)await lock.release().catch(()=>{});
     panel.className='';
   }
 }
 ui.innerHTML=launch;
 a.draw();
 ui.querySelector('button').onclick=e=>{
   e.currentTarget.disabled=true;
   run().catch(error=>{
     window.golfFailure=String(error);ui.textContent=error.message;
     const retry=document.createElement('button');retry.textContent='Reload';retry.onclick=()=>location.reload();ui.append(retry);
   });
 };
})();
