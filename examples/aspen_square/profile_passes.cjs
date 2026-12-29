// Insert measurement hooks into the packaged v37 renderer in memory. No shipping code is changed.
// Run separately from profile_motion to avoid contaminating frame pacing with GPU timer queries.
// Usage: node profile_passes.cjs OUTPUT SITE_FOLDER [modes] [ids] [frames]
const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const [out,site,modes='desktop,touch,landscape,large',targets='0,3,215,2',frames='200']=process.argv.slice(2);
const sizes={desktop:[1920,1080,false],touch:[568,1229,true],landscape:[1229,568,true],large:[2462,1385,false],highTouch:[780,1688,true]};
const ids=targets.split(',').map(Number);
fs.mkdirSync(out,{recursive:true});
const source=fs.readFileSync(path.join(site,'index.html'),'utf8');
let html=source;
function inject(before,after){
 if(html.split(before).length!==2)throw Error('Render hook changed: '+before);
 html=html.replace(before,()=>after);
}
inject('  updateLampMaps();updateRange();',`  window.probe('lamps');updateLampMaps();updateRange();window.probe('visibility');`);
inject('    const mirror=dest===mirrorTarget;',`    const mirror=dest===mirrorTarget;
    window.probe(mirror?'reflectedRange':'mainRange');`);
inject('    drawRange(setCamera,low||mirror||inMotion);',`    drawRange(setCamera,low||mirror||inMotion);
    window.probe(mirror?'reflectedDepth':'mainDepth');`);
inject("    use(stage);i('skipClip',!spatial);setCamera();",`    window.probe(mirror?'reflectedShading':'mainShading');
    use(stage);i('skipClip',!spatial);setCamera();`);
inject('      // Keep translucent glass',`      window.probe('glassAndEffects');
      // Keep translucent glass`);
inject('    gl.bindFramebuffer(fb,null);gl.bindTexture(tex2,dest.color);',`    window.probe(mirror?'reflectedMips':'mainMips');
    gl.bindFramebuffer(fb,null);gl.bindTexture(tex2,dest.color);`);
inject('  output=1-output;',`  window.probe('post');output=1-output;`);
inject('  gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,null);',`  window.probe('copy');gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER,null);`);
inject('window.hotel={',`window.advanceForTrace=(index)=>{
  turn=(index%198<51||index%198>=144?1:-1)*1.73/60;
  navigate(1/60,1,0,2.47);locationInfo();render(5+index/60);
};
window.hotel={`);
if(source.includes('    packed.upload(gl,b);')){
 inject('    packed.upload(gl,b);',`    const beforeBytes=packed.stats.changedBytes;packed.upload(gl,b);
    if(window.record)window.record.upload+=packed.stats.changedBytes-beforeBytes;`);
 inject('if(count)b.lamp.stream.upload(gl,src,indices,count);',`if(count)b.lamp.stream.upload(gl,src,indices,count);
    if(window.record)window.record.upload+=count*60;`);
}else inject('    gl.bufferSubData(gl.ARRAY_BUFFER,0,b.dst,0,b.count*15);',`    if(window.record)window.record.upload+=b.count*60;
    gl.bufferSubData(gl.ARRAY_BUFFER,0,b.dst,0,b.count*15);`);
inject('    if(a.ids.includes(id))continue;',`    if(a.ids.includes(id))continue;
    if(window.record)window.record.lamps++;`);
const pct=(a,q)=>a.slice().sort((x,y)=>x-y)[Math.ceil(a.length*q)-1];
function summary(rows){
 const a=rows.map(r=>r.gpuMs),cost=rows.map(r=>r.cpuMs);
 const parts=Object.fromEntries([...new Set(rows.flatMap(r=>Object.keys(r.gpu)))].map(name=>[name,rows.reduce((s,r)=>s+(r.gpu[name]||0),0)/rows.length]));
 return {n:a.length,mean:a.reduce((s,v)=>s+v,0)/a.length,p50:pct(a,.5),p95:pct(a,.95),p99:pct(a,.99),max:Math.max(...a),
  overBudget:a.filter(x=>x>1000/60).length,cpu50:pct(cost,.5),cpu95:pct(cost,.95),cpu99:pct(cost,.99),parts};
}
async function trace({id,n,split}){
 const h=window.hotel,g=h.gl,ext=g.getExtension('EXT_disjoint_timer_query_webgl2');
 if(!ext)throw Error('timer queries unavailable');
 if(id>=100)h.visit(id);else h.go(id);
 if(!await h.detailReady())throw Error('missing room page');
 for(let i=0;i<8;i++)h.render(4);
 const pause=()=>new Promise(r=>setTimeout(r,0));
 const done=async query=>{
  g.flush();
  for(let i=0;i<1500&&!g.getQueryParameter(query,g.QUERY_RESULT_AVAILABLE);i++)await pause();
  if(!g.getQueryParameter(query,g.QUERY_RESULT_AVAILABLE))throw Error('missing GPU time');
 };
 const warm=g.createQuery();
 g.beginQuery(ext.TIME_ELAPSED_EXT,warm);h.render(5);g.endQuery(ext.TIME_ELAPSED_EXT);
 await done(warm);g.deleteQuery(warm);g.getParameter(ext.GPU_DISJOINT_EXT);
 const samples=[],pool=[],batch=6;
 for(let j=0;j<batch*(split?14:1);j++)pool.push(g.createQuery());
 let current=null,mark=0,last='',queries=[],k=0;
 const boundary=(name)=>{
  const now=performance.now();
  if(last){g.endQuery(ext.TIME_ELAPSED_EXT);current.cpu[last]=now-mark}
  if(name){
   const q=pool[k++];g.beginQuery(ext.TIME_ELAPSED_EXT,q);queries.push([q,current,name]);
  }
  last=name;mark=performance.now();
 };
 window.probe=split?boundary:()=>{};
 for(let i=0;i<n;i++){
  current={index:i,cpu:{},gpu:{},upload:0,lamps:0};window.record=current;
  const t=performance.now();boundary(split?'input':'frame');
  window.advanceForTrace(i);
  boundary('');current.cpuMs=performance.now()-t;
  current.triangles=h.triangles;current.eye=h.pos.slice();current.yaw=h.yaw;
  current.details=h.roomStream.stats.loads;current.gaussians=h.gaussians;
  const r=h.rendering;
  if(r.moving||r.reused||r.width!==g.drawingBufferWidth||r.height!==g.drawingBufferHeight)throw Error('detail changed');
  samples.push(current);
  if(i%batch===batch-1||i===n-1){
    await done(queries.at(-1)[0]);
    if(g.getParameter(ext.GPU_DISJOINT_EXT)||g.getError()||g.isContextLost())throw Error('disjoint or WebGL error');
    for(const [q,r,name] of queries){
      const t=g.getQueryParameter(q,g.QUERY_RESULT)/1e6;
      if(!Number.isFinite(t)||t<0)throw Error('invalid sample');
      r.gpu[name]=t;r.gpuMs=(r.gpuMs||0)+t;
    }
    queries=[];k=0;
  }
 }
 window.probe=()=>{};window.record=null;
 for(const q of pool)g.deleteQuery(q);
 if(h.roomStream.stats.failures)throw Error('broken streaming');
 return samples;
}
(async()=>{
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--enable-gpu','--ignore-gpu-blocklist','--use-gl=angle','--use-angle=gl']});
 const result={chrome:browser.version(),series:[],errors:[]};
 try{
 for(const profile of modes.split(',')){
  const [width,height,mobile]=sizes[profile];
  const p=await browser.newPage({viewport:{width,height},isMobile:mobile,hasTouch:mobile});
  p.on('pageerror',e=>result.errors.push(e.message));
  await p.addInitScript(()=>{window.probe=()=>{}});
  // Serve only files from this exact publication. The local secure context also checks room hashes.
  await p.route('**/*',r=>{
   const url=new URL(r.request().url()),key=url.pathname.slice(1);
   if(url.origin!=='http://localhost')return r.abort();
   if(!key)return r.fulfill({contentType:'text/html',body:html});
   if(!/^[a-z0-9-]+\.[a-f0-9]+\.(bin|webp|png)$/.test(key))return r.abort();
   return r.fulfill({path:path.join(site,key)});
  });
  await p.goto('http://localhost/?capture&fixed&day'+(profile==='highTouch'?'&high':''));
  await p.waitForFunction(()=>window.hotel,null,{timeout:60000});
  const meta=await p.evaluate(()=>{const g=hotel.gl;return {gpu:g.getParameter(g.getExtension('WEBGL_debug_renderer_info').UNMASKED_RENDERER_WEBGL),output:[g.drawingBufferWidth,g.drawingBufferHeight],low:hotel.compact}});
  assert.ok(!meta.gpu.includes('SwiftShader'));assert.deepEqual(meta.output,[width,height]);
  const item={profile,meta,paths:[]};result.series.push(item);
  for(const [j,id] of ids.entries()){
   const row={id};
   for(const split of j%2?[true,false]:[false,true]){
    const samples=await p.evaluate(trace,{id,n:Number(frames),split});
    row[split?'split':'whole']={samples,stats:summary(samples)};
   }
   assert.deepEqual(row.split.samples.map(s=>[...s.eye,s.yaw]),row.whole.samples.map(s=>[...s.eye,s.yaw]));
   item.paths.push(row);
   console.log(profile,id,'whole GPU p95',row.whole.stats.p95.toFixed(2),'CPU p95',row.whole.stats.cpu95.toFixed(2));
  }
  for(const key of ['whole','split'])item[key]=summary(item.paths.flatMap(r=>r[key].samples));
  console.log(profile,'whole',item.whole,'sections',item.split.parts);
  fs.writeFileSync(path.join(out,'passes-'+modes.replaceAll(',','-')+'.json'),JSON.stringify(result));
  await p.close();
 }
 assert.deepEqual(result.errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
