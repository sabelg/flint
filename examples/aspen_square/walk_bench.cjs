// Compare two portable Aspen builds on the same moving camera paths. The
// completion read is once per batch. GPU queries are collected off the path.
const {chromium}=require('playwright'),path=require('path'),fs=require('fs');
const {pathToFileURL}=require('url');
const before=path.resolve(process.argv[2]),out=path.resolve(process.argv[3]);
const stream=process.env.ASPEN_STREAM_URL;
const full=!!stream||process.argv.includes('--full');
const variants=stream?['previous','full']:full?['previous','full','performance']:['previous','adaptive','performance'],rows=[];
const pct=(xs,p)=>xs.slice().sort((a,b)=>a-b)[Math.ceil(p*xs.length)-1];
async function sample({id,n,trial}){
  const h=window.hotel,g=h.gl,ext=g.getExtension('EXT_disjoint_timer_query_webgl2');
  if(!ext)throw Error('GPU timer extension unavailable');
  const q=Array.from({length:n},()=>g.createQuery()),pixel=new Uint8Array(4);
  const wait=()=>g.readPixels(1,1,1,1,g.RGBA,g.UNSIGNED_BYTE,pixel);
  const suite=id>=100;
  const [from,at]=suite?h.arrivals[h.rooms.findIndex(([,r])=>r[0]===id)]:h.shots[id];
  if(suite)h.visit(id);else h.go(id);
  const startReady=performance.now();
  if(h.detailReady&&!(await h.detailReady()))throw Error('incomplete room '+id);
  const waitMs=performance.now()-startReady;
  for(let j=0;j<5;j++)h.render(4);
  const frame=t=>{
    if(suite){
      h.navigate(1/60,1,.45*Math.sin(t*6.28),1.09);
      h.look(h.pos,[at[0]-.59*t,at[1]+.147*t,at[2]+.328*t]);
    }else h.look([from[0]+.22*t,from[1],from[2]-.19*t],[at[0]-.61*t,at[1],at[2]]);
    h.render(4+t);
  };
  wait();g.getParameter(ext.GPU_DISJOINT_EXT);
  let moving=0,reused=0;
  const start=performance.now();
  for(let j=0;j<n;j++){
    g.beginQuery(ext.TIME_ELAPSED_EXT,q[j]);frame((j+1)/n);g.endQuery(ext.TIME_ELAPSED_EXT);
    if(h.rendering?.moving)moving++;
    if(h.rendering?.reused)reused++;
  }
  wait();
  const elapsed=(performance.now()-start)/n;
  for(let k=0;k<100&&!g.getQueryParameter(q[n-1],g.QUERY_RESULT_AVAILABLE);k++)await new Promise(r=>setTimeout(r,5));
  if(!g.getQueryParameter(q[n-1],g.QUERY_RESULT_AVAILABLE)||g.getParameter(ext.GPU_DISJOINT_EXT))throw Error('invalid timer');
  const gpu=q.map(t=>{const ms=g.getQueryParameter(t,g.QUERY_RESULT)/1e6;g.deleteQuery(t);return ms});
  if(g.getError()||gpu.some(t=>t<=0))throw Error('invalid GL sample');
  if(trial==='full'||trial==='previous'&&h.rendering?.mode==='fixed'){
    if(h.rendering.mode!=='fixed'||moving||reused||h.rendering.width!==g.drawingBufferWidth||
       h.rendering.height!==g.drawingBufferHeight)throw Error('loss of full detail '+id);
  }else if(trial!=='previous'&&(moving!==n||h.rendering.lean!==(trial==='performance')))throw Error('wrong motion path '+id+' '+moving);
  return {id,trial,elapsed,waitMs,gaussians:h.gaussians||0,cache:h.roomStream?.stats,gpu,gpuMean:gpu.reduce((a,b)=>a+b)/n,moving,reused,triangles:h.triangles,
    output:[g.drawingBufferWidth,g.drawingBufferHeight],internal:h.rendering?[h.rendering.width,h.rendering.height]:null,
    pose:[...h.pos,h.yaw]};
}
(async()=>{
  const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
    args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding','--disable-background-timer-throttling']});
  const stats=[],errors=[];
  try{
    for(const mobile of [false,true]){
      const mode=mobile?'touch emulation':'desktop',pages=[];
      for(const trial of variants){
        const p=await b.newPage({viewport:mobile?{width:565,height:1223}:{width:1920,height:1080},isMobile:mobile,hasTouch:mobile});
        pages.push(p);
        if(!stream||trial==="previous")await p.context().setOffline(true);
        p.on('pageerror',e=>errors.push(String(e).slice(0,160)));
        const url=stream&&trial==='full'?stream:pathToFileURL(path.join(trial==='previous'||full&&trial==='performance'?before:out,'AspenSquare.html')).href;
        await p.goto(url+'?flintBackend=webgl2&capture&day'+(trial==='performance'?'&fast':full?'&fixed':trial==='adaptive'?'&auto':''));
        await p.waitForFunction(()=>window.hotel,null,{timeout:45000});
        for(const id of [0,215,3])await p.evaluate(sample,{id,n:16,trial});
      }
      const ids=await pages[0].evaluate(()=>[...hotel.shots.keys(),...hotel.rooms.map(([,r])=>r[0])]);
      if(ids.length!==128||new Set(ids).size!==128)throw Error('Incomplete tour');
      for(const [i,id] of ids.entries()){
        let pose;
        for(let k=0;k<variants.length;k++){
          const idx=(i+k)%variants.length;
          const row=await pages[idx].evaluate(sample,{id,n:24,trial:variants[idx]});
          const current=JSON.stringify([row.pose,row.output]);
          if(pose&&pose!==current)throw Error('different camera or output '+id);
          pose=current;
          rows.push({mode,...row});
        }
        if((i+1)%8===0)console.log(mode,i+1,'/ 128');
      }
      for(const p of pages)await p.close();
      for(const trial of variants){
        const a=rows.filter(r=>r.trial===trial&&r.mode===mode);
        const baseline=rows.filter(r=>r.trial==='previous'&&r.mode===mode);
        const stat={mode,trial,cases:a.length,output:a[0].output,internal:a[0].internal||a[0].output,
          medianMs:pct(a.map(r=>r.elapsed),.5),p95CaseMs:pct(a.map(r=>r.elapsed),.95),
          medianGpuMs:pct(a.map(r=>r.gpuMean),.5),p95GpuFrameMs:pct(a.flatMap(r=>r.gpu),.95),
          p95WaitMs:pct(a.map(r=>r.waitMs),.95),cache:a.at(-1).cache,
          medianTriangles:pct(a.map(r=>r.triangles),.5),
          faster:a.filter((r,i)=>r.elapsed<baseline[i].elapsed).length};
        stats.push(stat);console.log(stat);
      }
      if(errors.length)throw Error(errors.join('\n'));
      fs.writeFileSync(path.join(out,stream?'stream-comparison.json':full?'full-comparison.json':'walking-comparison.json'),JSON.stringify({chrome:b.version(),stats,rows,errors},null,2));
    }
  }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
