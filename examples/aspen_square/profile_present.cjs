// Usage: node profile_present.cjs OUTPUT URL desktop,touch 0,3,215,2
// TRACE=1 for Chromium feedback. PROFILE_GPU=0 for a run without query/readback overhead.
// REPEATS=2 reverses the route order on the second walk. Optional CONTROLS=1
// measures CPU time from the actual animation tick through final submit.
const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path'),zlib=require('node:zlib');
const [out,base,layouts='desktop,touch',ids='0,3,215,2']=process.argv.slice(2);
const trace=process.env.TRACE==='1',visible=process.env.ON_SCREEN==='1';
const gpuTimers=process.env.PROFILE_GPU!=='0',controls=process.env.CONTROLS==='1',repeats=Number(process.env.REPEATS||1);
const canvasOnly=process.env.CANVAS_ONLY==='1',scheduler=process.env.SCHED_SAMPLE==='1';
if(scheduler&&!trace)throw Error('Scheduler sampling requires TRACE=1 for clock alignment');
const audit=process.env.FRAME_AUDIT==='1';
if(audit&&!controls)throw Error('FRAME_AUDIT requires CONTROLS=1');
const args=['--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding'];
if(process.env.FLINT_VULKAN==='1')args.push('--ozone-platform=x11','--enable-unsafe-webgpu','--enable-features=Vulkan','--use-gl=angle','--use-angle=vulkan','--ignore-gpu-blocklist');
if(visible)args.push('--window-position=0,0','--start-fullscreen');
else args.push('--window-position=-2600,-1800');
const quantile=(a,p)=>a.length?a.slice().sort((a,b)=>a-b)[Math.ceil(a.length*p)-1]:null;
// On Linux, schedstat is available without changing perf or kernel tracing
// permissions. Deltas are sampled estimates, not per-scheduling-event times.
async function sampleScheduler(cdp){
  const {processInfo}=await cdp.send('SystemInfo.getProcessInfo');
  const tasks=[],samples=[];
  for(const {id,type} of processInfo){
    if(type!=='GPU'&&type!=='renderer'&&type!=='browser')continue;
    const root='/proc/'+id+'/task';
    try{
      for(const tid of fs.readdirSync(root)){
        const name=fs.readFileSync(root+'/'+tid+'/comm','utf8').trim();
        if(tid!=id&&!/Compositor|Viz|GpuMain/.test(name))continue;
        tasks.push({id,tid:+tid,name,type,file:root+'/'+tid+'/schedstat'});
      }
    }catch{}
  }
  if(!tasks.some(t=>t.type==='GPU'))throw Error('GPU process schedstat unavailable');
  const poll=()=>samples.push([Number(process.hrtime.bigint()/1000n),...tasks.map(t=>{
    try{return fs.readFileSync(t.file,'utf8').trim().split(/\s+/).map(Number)}catch{return null}
  })]);
  poll();const timer=setInterval(poll,5);timer.unref();
  return ()=>{clearInterval(timer);poll();return {tasks,samples}};
}
async function endTrace(cdp,file){
  const finished=new Promise(resolve=>cdp.once('Tracing.tracingComplete',resolve));
  await cdp.send('Tracing.end');
  const {stream,dataLossOccurred}=await finished;
  if(dataLossOccurred)throw Error('Incomplete CDP trace');
  let json='';
  for(;;){
    const {data,eof,base64Encoded}=await cdp.send('IO.read',{handle:stream,size:1048576});
    json+=base64Encoded?Buffer.from(data,'base64').toString():data;
    if(eof)break;
  }
  await cdp.send('IO.close',{handle:stream});
  fs.writeFileSync(file,zlib.gzipSync(json));
}
(async()=>{
  fs.mkdirSync(out,{recursive:true});
  const browser=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args});
  const report={base,chrome:browser.version(),args,visible,trace,gpuTimers,controls,repeats,canvasOnly,scheduler,paths:[],errors:[]};
  try{
    for(const mode of layouts.split(',')){
      const [width,height,deviceScaleFactor,mobile]=({desktop:[960,540,2,false],large:[1280,720,2,false],touch:[390,844,3,true],landscape:[844,390,3,true]})[mode];
      const page=await browser.newPage({viewport:{width,height},deviceScaleFactor,hasTouch:mobile,isMobile:mobile});
      page.on('pageerror',e=>report.errors.push(e.message));
      page.on('console',m=>{if(m.type()==='error')report.errors.push(m.text().slice(0,500))});
      const url=new URL(base);
      for(const k of ['fixed','day','strictGpu'])url.searchParams.set(k,'');
      if(gpuTimers)url.searchParams.set('profileGpu','');
      else url.searchParams.delete('profileGpu');
      if(canvasOnly)await page.route(url.href,async route=>{
        const response=await route.fetch(),html=await response.text();
        const hook='  render(reduced?5:clock);';
        if(html.split(hook).length!==2)throw Error('No presentation control hook');
        // Retain input, navigation, rAF, canvas dimensions and queue limits.
        // A changing clear still requires a newly presented GPU surface.
        const body=html.replace(hook,`  gpu.startTimer();gpu.endPass();
  const view=gpu.context.getCurrentTexture().createView();
  gpu.commands().beginRenderPass({colorAttachments:[{view,loadOp:'clear',storeOp:'store',
    clearValue:[.08+(frameCount%60)/1400,.14,.2,1]}]}).end();gpu.finish();`);
        await route.fulfill({response,body});
      });
      await page.goto(url.href);
      await page.waitForFunction(()=>!!window.hotel||!document.querySelector('#failure').hidden,null,{timeout:60000});
      const cdp=trace?await browser.newBrowserCDPSession():null;
      if(controls)await page.evaluate(audit=>{
        const h=window.hotel,g=h.gl,clock=h.delivery.clock,u=h.delivery.uploads;
        const due=clock.due.bind(clock),finish=g.finish.bind(g);
        let stamp,start,bytes,lamps,submits,created,writes,tick;
        if(audit){
          // Record the host's existing completion promise. No new GPU fence.
          const q=g.device.queue,done=q.onSubmittedWorkDone.bind(q);
          window.auditTicks=[];
          q.onSubmittedWorkDone=()=>{
            const current=tick,job=done();
            if(current&&!current.end)job.then(()=>current.done=performance.now(),()=>current.error=true);
            return job;
          };
          const admit=g.beginFrame.bind(g);
          g.beginFrame=()=>{
            const ok=admit();
            if(tick){
              if(tick.accepted===false&&ok){tick.retry=true;tick.resume=performance.now()}
              tick.accepted=ok;
            }
            return ok;
          };
        }
        clock.due=t=>{
          stamp=t;start=performance.now();bytes=u.changedBytes;lamps=h.delivery.lampBytes;
          submits=g.stats.submitted;created=g.pipelines.size;writes=u.writes;
          const dueNow=due(t);
          if(audit){
            tick={stamp:t,start,depth:g.inflight,due:dueNow};
            window.auditTicks.push(tick);
          }
          return dueNow;
        };
        g.finish=()=>{
          finish();
          const end=performance.now();
          if(audit&&tick){tick.frame=g.stats.frames;tick.end=end}
          window.lastFrame={frame:g.stats.frames,startLag:start-stamp,js:end-start,bytes:u.changedBytes-bytes,
            writes:u.writes-writes,lamps:h.delivery.lampBytes-lamps,submits:g.stats.submitted-submits,
            newPipelines:g.pipelines.size-created,triangles:h.triangles};
        };
      },audit);
      for(let round=0;round<repeats;round++){
      const sequence=ids.split(',').map(Number);
      for(const id of round%2?sequence.reverse():sequence){
        const data=await page.evaluate(async id=>{
          const h=window.hotel;
          if(!h||h.backend!=='webgpu')throw Error(document.querySelector('#failure').textContent||'Hardware WebGPU unavailable');
          if(id>=100)h.visit(id);else h.go(id);
          if(!await h.detailReady())throw Error('Missing detail');
          for(let j=0;j<14;j++)await new Promise(f=>requestAnimationFrame(f));
          return {backend:h.backend,dimensions:[h.gl.drawingBufferWidth,h.gl.drawingBufferHeight],preset:h.compact?'smooth':'high'};
        },id);
        if(trace)await cdp.send('Tracing.start',{categories:'viz,benchmark,cc,graphics.pipeline,gpu,blink.user_timing,disabled-by-default-frame_viewer'+(audit?',devtools.timeline,v8,disabled-by-default-v8.gc':''),transferMode:'ReturnAsStream'});
        const stopSampling=scheduler?await sampleScheduler(cdp):null;
        const sample=await page.evaluate(async duration=>{
          const h=hotel,raf=()=>new Promise(f=>requestAnimationFrame(f));
          const key=(key,on)=>dispatchEvent(new KeyboardEvent(on?'keydown':'keyup',{key}));
          const first=h.pos.slice(),times=[],ids=[],yaw=[],cpu=[];
          const counters=()=>({workerHits:h.delivery.visibilityAhead?.hits||0,
            workerMisses:h.delivery.visibilityAhead?.misses||0,workerJobs:h.delivery.visibilityAhead?.completed||0,
            verifiedIds:h.delivery.uploads.validated||0,viewHits:h.delivery.uploads.viewHits||0,
            viewTests:h.delivery.uploads.viewTests||0,recovered:h.gpuStats.recovered||0,expired:h.gpuStats.expired||0,
            backpressure:h.gpuStats.backpressure||0,variants:h.gpuStats.variants||0,
            specialized:h.gpuStats.specializedDraws||0,bindHits:h.gpuStats.copyHits||0,
            bindCreates:h.gpuStats.copyBinds||0,submitted:h.delivery.reflections.submitted||0,
            receiverSaved:h.delivery.reflections.receiverSaved||0,receiverTight:h.delivery.reflections.receiverTight||0,
            occlusionCandidates:h.gpuStats.occlusionCandidates||0,rejected:h.delivery.reflections.rejected||0});
          const start=await raf();
          const before=counters();
          const mark=performance.mark('flint-start').startTime;
          if(window.auditTicks)window.auditTicks.length=0;
          key('w',true);key('ArrowRight',true);
          let t=start,phase=0,previous=h.gpuStats.frames;
          while(t-start<duration){
            t=await raf();
            if((t-start)/duration>.26&&!phase){key('ArrowRight',false);key('ArrowLeft',true);phase++}
            if((t-start)/duration>.73&&phase===1){key('ArrowLeft',false);key('ArrowRight',true);phase++}
            if(previous!==h.gpuStats.frames){previous=h.gpuStats.frames;times.push(h.delivery.time);ids.push(h.gpuStats.frames);yaw.push(h.yaw);
              if(window.lastFrame)cpu.push(window.lastFrame)}
            const r=h.rendering;
            if(document.hidden||h.gl.isContextLost()||r.reused||r.moving||r.mode!=='fixed'||r.width!==h.gl.drawingBufferWidth||r.height!==h.gl.drawingBufferHeight)throw Error('Rendering changed');
          }
          performance.mark('flint-end');
          const delta=counters();
          for(const k in delta)delta[k]-=before[k];
          const ticks=window.auditTicks?.map(t=>({...t}));
          for(const k of ['w','ArrowLeft','ArrowRight'])key(k,false);
          await h.gl.drain();
          const timestamps=new Map((h.gpuStats.timestamps||[]).map(({frame,ms})=>[frame,ms]));
          // Completion times can arrive in drain(), but counters and tick
          // admissions belong exclusively to the marked interval.
          if(ticks)for(let i=0;i<ticks.length;i++)ticks[i].done=window.auditTicks[i]?.done;
          if(h.gpuStats.variantFailures)throw Error('GPU shader variant failure');
          // A deferred admission may finish between rAF samples and be
          // superseded by the next frame. Keep its tick for queue diagnostics,
          // but never count two submissions as two observed refreshes.
          if(ticks){
            const observed=new Set(ids),accepted=new Set();
            delta.unobservedRetries=0;
            for(const t of ticks)if(t.accepted){
              if(!t.frame||accepted.has(t.frame))throw Error('Misaligned frame admission');
              accepted.add(t.frame);
              if(!observed.has(t.frame)){
                if(!t.retry)throw Error('Missing synchronous frame');
                delta.unobservedRetries++;
              }
            }
            if(ids.some(frame=>!accepted.has(frame)))throw Error('Missing admission record');
          }
          return {times,ids,cpu,delta,mark,ticks,peakInflight:h.gpuStats.peakInflight,gpu:ids.map(i=>timestamps.get(i)??null),
            displacement:Math.hypot(...h.pos.map((v,i)=>v-first[i])),yawSpan:Math.max(...yaw)-Math.min(...yaw)};
        },Number(process.env.DURATION||3300));
        if(stopSampling)fs.writeFileSync(path.join(out,mode+'-'+id+(round?'-r'+round:'')+'.sched.json.gz'),zlib.gzipSync(JSON.stringify(stopSampling())));
        if(trace)await endTrace(cdp,path.join(out,mode+'-'+id+(round?'-r'+round:'')+'.json.gz'));
        if(sample.displacement<.02||sample.yawSpan<.1)throw Error('No camera motion');
        const gaps=sample.times.slice(1).map((t,i)=>t-sample.times[i]);
        const gpu=sample.gpu.filter(Number.isFinite);
        if(controls&&(sample.cpu.length!==sample.ids.length||sample.cpu.some((r,i)=>r.frame!==sample.ids[i])))throw Error('CPU samples lost alignment');
        if(gpuTimers&&!gpu.length)throw Error('No GPU timestamps');
        const result={mode,id,round,...data,frames:gaps.length,renderedHz:1000*gaps.length/(sample.times.at(-1)-sample.times[0]),
          p95:quantile(gaps,.95),p99:quantile(gaps,.99),max:quantile(gaps,1),
          over50:gaps.filter(g=>g>50).length,over100:gaps.filter(g=>g>100).length,late:gaps.filter(g=>g>25).length,gpuSamples:gpu.length,
          gpu50:quantile(gpu,.5),gpu95:quantile(gpu,.95),cpu95:quantile(sample.cpu.map(r=>r.js),.95),
          startLag95:quantile(sample.cpu.map(r=>r.startLag),.95)};
        report.paths.push({...result,sample});console.log(JSON.stringify(result));
        fs.writeFileSync(path.join(out,'metrics.json'),JSON.stringify(report,null,2));
      }
      }
      await cdp?.detach();await page.close();
    }
    if(report.errors.length)throw Error(JSON.stringify(report.errors));
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
