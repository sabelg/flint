// Run a fixed-quality walking/turning trace without touching the renderer or display mode.
// Usage: node profile_motion.cjs OUTPUT URL physical|virtual [repeats] [desktop,touch,landscape,large] [id,...]
const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const [dest,base,display,reps='1',list='desktop,touch',targets='0,3,215,2']=process.argv.slice(2);
// Optional diagnostics are disabled in ordinary cadence runs. The GPU pass holds all
// queries until after a path. CPU slowdown is a sensitivity test on the host only.
const timers=process.env.PROFILE_GPU==='1',throttle=Number(process.env.PROFILE_CPU||1);
const virtual=display==='virtual',ids=targets.split(',').map(Number);
assert.ok(['physical','virtual'].includes(display)&&base&&dest);
const profiles={desktop2x:[960,540,2,false],large2x:[1280,720,2,false],desktop:[1714,964,1,false],touch:[390,844,3,true],landscape:[844,390,3,true],large:[2560,1440,1,false],highTouch:[390,844,3,true]};
fs.mkdirSync(dest,{recursive:true});
const pct=(a,p)=>a.slice().sort((a,b)=>a-b)[Math.ceil(p*a.length)-1];
function stats(rows){
 const gaps=rows.map(r=>r.gap),costs=rows.map(r=>r.cost),startLag=rows.map(r=>r.startLag);
 return {n:rows.length,rate:gaps.length*1e3/gaps.reduce((a,b)=>a+b,0),median:pct(gaps,.5),p95:pct(gaps,.95),p99:pct(gaps,.99),max:Math.max(...gaps),
  gt25:gaps.filter(v=>v>25).length,gt50:gaps.filter(v=>v>50).length,js50:pct(costs,.5),js95:pct(costs,.95),js99:pct(costs,.99),startLag95:pct(startLag,.95)};
}
const args=['--enable-gpu','--ignore-gpu-blocklist','--use-gl=angle','--use-angle=gl','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding','--window-position=0,0'];
if(!virtual)args.push('--start-fullscreen');
(async()=>{
 const b=await chromium.launch({headless:virtual,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args});
 const errors=[],result={display,base,timers,throttle,chrome:b.version(),args,profiles:[],errors};
 try{
 for(const mode of list.split(',')){
  const [width,height,deviceScaleFactor,mobile]=profiles[mode];
  const p=await b.newPage({viewport:{width,height},deviceScaleFactor,isMobile:mobile,hasTouch:mobile});
  if(throttle>1){
   const cdp=await p.context().newCDPSession(p);
   await cdp.send('Emulation.setCPUThrottlingRate',{rate:throttle});
  }
  p.on('pageerror',e=>errors.push(e.message));
  p.on('response',r=>{if(r.status()>=400)errors.push(r.status()+' '+r.url())});
  const control=await p.evaluate(async()=>{
   const c=document.createElement('canvas');c.width=480;c.height=270;document.body.append(c);
   const g=c.getContext('webgl2'),t=[];
   for(let i=0;i<76;i++){g.clearColor(.16+i*.001,.21,.23,1);g.clear(g.COLOR_BUFFER_BIT);t.push(await new Promise(f=>requestAnimationFrame(f)))}
   return {rate:60000/(t[75]-t[15]),renderer:g.getParameter(g.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL)};
  });
  // Time the application's real tick and record actual RAF timestamps. No frame reads. Optional GPU queries are resolved after each path.
  await p.addInitScript(timers=>{
   const raf=window.requestAnimationFrame.bind(window);window.samples=[];window.measure=false;
   window.requestAnimationFrame=function(fn){
    if(fn.name!=='tick')return raf(fn);
    return raf(function(t){
     const g=timers&&window.measure?window.hotel.gl:null,q=g?g.createQuery():null;
     if(q)g.beginQuery(window.timerExt.TIME_ELAPSED_EXT,q);
     const start=performance.now();fn(t);
     const end=performance.now(),h=window.hotel;
     if(q){g.endQuery(window.timerExt.TIME_ELAPSED_EXT);if(!h.delivery||h.delivery.time===t)window.gpuQueries.push(q);else g.deleteQuery(q)}
     if(window.measure&&h&&(!h.delivery||h.delivery.time===t)){
      const r=h.rendering;
      window.samples.push({t,cost:end-start,startLag:start-t,position:h.pos.slice(),yaw:h.yaw,
       ok:!document.hidden&&!r.reused&&!r.moving&&r.mode==='fixed'&&r.width===h.gl.drawingBufferWidth&&r.height===h.gl.drawingBufferHeight,
       loads:h.roomStream?.stats.loads||0,triangles:h.triangles});
     }
    });
   };
  },timers);
  await p.goto(base+'?fixed&day'+(mode==='highTouch'?'&high':''),{waitUntil:'domcontentloaded'});
  await p.waitForFunction(()=>window.hotel,null,{timeout:90000});
  const meta=await p.evaluate(()=>{
   const h=hotel,g=h.gl;
   return {output:[g.drawingBufferWidth,g.drawingBufferHeight],preset:h.compact?'Smooth':'High',
    renderer:g.getParameter(g.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL),visible:document.visibilityState,screen:[screen.width,screen.height,devicePixelRatio]};
  });
  assert.equal(meta.renderer,control.renderer);assert.ok(!meta.renderer.includes('SwiftShader'));
  const item={mode,control,meta,paths:[]};result.profiles.push(item);
  console.log(display,mode,meta.output,meta.preset,'blank RAF',control.rate.toFixed(2),meta.renderer);
  for(let q=0;q<Number(reps);q++)for(const id of q%2?ids.slice().reverse():ids){
   const pathResult=await p.evaluate(async ({id,timers})=>{
    const h=hotel,raf=()=>new Promise(f=>requestAnimationFrame(f)),key=(key,on)=>dispatchEvent(new KeyboardEvent(on?'keydown':'keyup',{key}));
    if(id>=100)h.visit(id);else h.go(id);
    if(!await h.detailReady())throw Error('room unavailable');
    for(let i=0;i<12;i++)await raf();
    const first=h.pos.slice();
    const counters=()=>h.delivery?{...h.delivery.uploads,...h.delivery.reflections,frames:h.delivery.frames,
     direct:h.delivery.resolve.direct,replays:h.delivery.resolve.replays,lampBytes:h.delivery.lampBytes}:{};
    const before=counters();
    if(timers){
      window.timerExt=h.gl.getExtension('EXT_disjoint_timer_query_webgl2');
      if(!window.timerExt)throw Error('GPU queries unavailable');
      h.gl.getParameter(window.timerExt.GPU_DISJOINT_EXT);window.gpuQueries=[];
    }
    samples.length=0;window.measure=true;
    key('w',true);key('ArrowRight',true);
    let start=await raf(),phase=0;
    for(;;){
     const elapsed=(await raf())-start;
     if(elapsed>=850&&phase===0){key('ArrowRight',false);key('ArrowLeft',true);phase++}
     if(elapsed>=2400&&phase===1){key('ArrowLeft',false);key('ArrowRight',true);phase++}
     if(elapsed>=3300)break;
    }
    key('w',false);key('ArrowRight',false);key('ArrowLeft',false);window.measure=false;
    if(timers){
     const g=h.gl,qs=window.gpuQueries;
     if(qs.length!==samples.length)throw Error('incomplete query batch');
     for(let i=0;i<120&&!g.getQueryParameter(qs.at(-1),g.QUERY_RESULT_AVAILABLE);i++)await raf();
     if(g.getParameter(window.timerExt.GPU_DISJOINT_EXT)||!g.getQueryParameter(qs.at(-1),g.QUERY_RESULT_AVAILABLE))throw Error('invalid timer batch');
     qs.forEach((q,i)=>{samples[i].gpu=g.getQueryParameter(q,g.QUERY_RESULT)/1e6;g.deleteQuery(q)});
    }
    const series=samples.slice(1).map((s,i)=>({...s,gap:s.t-samples[i].t}));
    if(!series.length||series.some(s=>!s.ok)||h.gl.getError()||h.gl.isContextLost())throw Error('invalid motion or quality');
    const delivery=Object.fromEntries(Object.entries(counters()).map(([k,v])=>[k,v-before[k]]));
    return {id,series,delivery,loads:h.roomStream?.stats,displacement:Math.hypot(...h.pos.map((a,i)=>a-first[i])),yawRange:Math.max(...samples.map(s=>s.yaw))-Math.min(...samples.map(s=>s.yaw))};
   },{id,timers});
   pathResult.repeat=q;pathResult.stats=stats(pathResult.series);item.paths.push(pathResult);
   assert.ok(pathResult.yawRange>.15&&pathResult.displacement>.03);assert.ok(!pathResult.loads?.failures);
   const s=pathResult.stats;
   console.log(id,q,s.n,s.rate.toFixed(2),'raf95',s.p95.toFixed(2),'js95',s.js95.toFixed(2),'over25',s.gt25);
   item.summary=stats(item.paths.flatMap(r=>r.series));
   fs.writeFileSync(path.join(dest,display+'-'+list.replaceAll(',','-')+'.json'),JSON.stringify(result,null,1));
  }
  if(timers){
   const times=item.paths.flatMap(r=>r.series.map(s=>s.gpu));assert.ok(times.every(t=>t>0&&Number.isFinite(t)));
   item.summary.gpu50=pct(times,.5);item.summary.gpu95=pct(times,.95);item.summary.gpu99=pct(times,.99);
   fs.writeFileSync(path.join(dest,display+'-'+list.replaceAll(',','-')+'.json'),JSON.stringify(result,null,1));
  }
  console.log(mode,item.summary);await p.close();
 }
 assert.deepEqual(errors,[]);
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
