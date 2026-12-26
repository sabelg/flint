// Measure the shipped WebGPU passes on a repeatable 60 Hz camera path.
// Run separately from presentation tests. No new render passes or per-frame waits.
// Usage: node profile_gpu_stages.cjs OUTPUT PUBLISHED_SITE [layouts] [views] [repeats]
const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const [out,site,layouts='large,desktop,touch,landscape',routes='0,3,215,2',repeat='1']=process.argv.slice(2);
const sizes={large:[2462,1385,false],desktop:[1920,1080,false],touch:[568,1229,true],landscape:[1229,568,true]};
const n=Number(process.env.FRAMES||198);
const original=fs.readFileSync(path.join(site,'index.html'),'utf8');
let html=original;
function inject(before,after){
  assert.equal(html.split(before).length,2,'Hook changed '+before);
  html=html.replace(before,()=>after);
}
inject('window.hotel={',`window.stepCamera=index=>{
  turn=(index<51||index>=144?1:-1)*1.73/60;
  navigate(1/60,1,0,2.47);locationInfo();render(5+index/60);
};
window.hotel={`);
inject('  updateLampMaps();updateRange();',`  window.phase('lamps');updateLampMaps();updateRange();window.phase('prepare');`);
inject('    const mirror=dest===mirrorTarget;',`    const mirror=dest===mirrorTarget;
    window.phase(mirror?'reflectionRange':'range');`);
// drawRange ends with a depth clear, starting the next render pass.
const clearHook=html.includes('if(!deferDepth)gl.clear(gl.DEPTH_BUFFER_BIT);')?'if(!deferDepth)':'';
inject('gl.depthFunc(gl.LESS);'+clearHook+'gl.clear(gl.DEPTH_BUFFER_BIT);',`gl.depthFunc(gl.LESS);window.phase(window.section==='reflectionRange'?'reflection':'opaque');`+clearHook+'gl.clear(gl.DEPTH_BUFFER_BIT);');
inject('      gpu.beginVisibility(dest);',`      window.phase('coverage');gpu.beginVisibility(dest);`);
inject('      gl.bindFramebuffer(fb,dest.F);',`      window.phase('opaque');gl.bindFramebuffer(fb,dest.F);`);
inject('    gl.bindFramebuffer(fb,null);gl.bindTexture(tex2,dest.color);',`    window.phase(mirror?'reflectionMips':'mips');
    gl.bindFramebuffer(fb,null);gl.bindTexture(tex2,dest.color);`);
inject('  output=1-output;',`  window.phase('post');output=1-output;`);
inject('  if(direct){gpu?.finish();return}',`  window.phase('submission');if(direct){gpu?.finish();return}`);
inject('  submit(){','  submit(){if(window.rec)window.rec.submissions++;');
const drawHeader=html.includes('indirect=null,ranges=null)')?'  draw(mode,n,count,start,indexed,indirect=null,ranges=null){':'  draw(mode,n,count,start,indexed,indirect=null){';
inject(drawHeader,drawHeader+'if(window.rec)window.rec.draws++;');
if(process.env.PROBE_PATCH)html=require(path.resolve(process.env.PROBE_PATCH))(html);
async function install(n){
  const g=hotel.gl,d=g.device;
  if(hotel.backend!=='webgpu'||!d.features.has('timestamp-query'))throw Error('Hardware WebGPU timestamps required');
  const slots=128,bytes=slots*8;
  const querySet=d.createQuerySet({type:'timestamp',count:slots});
  const resolve=d.createBuffer({size:bytes,usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC});
  const read=d.createBuffer({size:bytes*n,usage:GPUBufferUsage.MAP_READ|GPUBufferUsage.COPY_DST});
  for(const method of ['beginRenderPass','beginComputePass']){
    const raw=GPUCommandEncoder.prototype[method];
    GPUCommandEncoder.prototype[method]=function(desc={}){
      const r=window.rec;
      if(!r)return raw.call(this,desc);
      const index=r.labels.length*2;
      if(index>=slots||desc.timestampWrites)throw Error('Query overflow');
      r.labels.push(window.section);
      return raw.call(this,{...desc,timestampWrites:{querySet,beginningOfPassWriteIndex:index,endOfPassWriteIndex:index+1}});
    };
  }
  // Read the complete route at the end. Never map a buffer used by a live frame.
  g.startTimer=g.recordTimer=()=>{};
  g.stopTimer=function(){
    this.endPass();
    const r=window.rec;
    if(!r)return;
    const encoder=this.commands(),count=r.labels.length*2;
    encoder.resolveQuerySet(querySet,0,count,resolve,0);
    encoder.copyBufferToBuffer(resolve,0,read,r.i*bytes,count*8);
  };
  let mark;
  window.phase=name=>{
    const r=window.rec,now=performance.now();
    if(r&&window.section)r.cpu[window.section]=(r.cpu[window.section]||0)+now-mark;
    window.section=name;mark=now;
  };
  window.collect=async id=>{
    const h=hotel;
    if(id>=100)h.visit(id);else h.go(id);
    if(!await h.detailReady())throw Error('Room details unavailable');
    for(let j=0;j<10;j++)h.render(4);
    await g.warmVariants?.();
    await g.drain();
    const samples=[];
    for(let i=0;i<n;i++){
      window.section=null;
      const r=window.rec={i,labels:[],cpu:{},gpu:{},submissions:0,draws:0};
      const u=h.delivery.uploads,before=u.changedBytes,lamp=h.delivery.lampBytes,pipes=g.pipelines.size;
      const checks=u.validated||0,hits=h.delivery.visibilityAhead?.hits||0,views=u.viewHits||0;
      const start=performance.now();
      window.phase('movement');window.stepCamera(i);window.phase(null);
      r.js=performance.now()-start;window.rec=null;
      r.checked=(u.validated||0)-checks;r.ahead=(h.delivery.visibilityAhead?.hits||0)-hits;
      r.viewHits=(u.viewHits||0)-views;
      r.traffic=u.changedBytes-before;r.lamps=h.delivery.lampBytes-lamp;r.created=g.pipelines.size-pipes;
      r.receiverSaved=h.delivery.reflections.receiverSaved||0;
      r.occlusionCandidates=g.stats.occlusionCandidates||0;
      r.instanceMode=u.instanceMode||'packed';
      r.triangles=h.triangles;r.yaw=h.yaw;r.pos=h.pos.slice();
      const settings=h.rendering;
      if(settings.moving||settings.reused||settings.mode!=='fixed'||settings.width!==g.canvas.width||settings.height!==g.canvas.height)throw Error('Quality changed');
      samples.push(r);
      if(i%6===5)await g.device.queue.onSubmittedWorkDone();
    }
    await read.mapAsync(GPUMapMode.READ);
    const q=new BigUint64Array(read.getMappedRange());
    for(const r of samples){
      const start=r.i*slots,end=start+r.labels.length*2-1;
      if(!r.labels.length||!q[start]||q[end]<=q[start])throw Error('Incomplete GPU samples');
      r.span=Number(q[end]-q[start])/1e6;
      r.labels.forEach((label,j)=>{
        const a=q[start+j*2],b=q[start+j*2+1];
        if(!a||b<a)throw Error('Invalid GPU pass');
        r.gpu[label]=(r.gpu[label]||0)+Number(b-a)/1e6;
      });
      r.gpu.gaps=r.span-Object.values(r.gpu).reduce((a,b)=>a+b,0);
      delete r.labels;
    }
    read.unmap();
    if(g.lost||h.roomStream?.stats.failures)throw Error('Renderer or streaming failure');
    return samples;
  };
  const adapter=await navigator.gpu.requestAdapter({powerPreference:'high-performance'});
  if(!adapter||adapter.info.isFallbackAdapter)throw Error('Software adapter');
  return {vendor:adapter.info.vendor,dims:[g.canvas.width,g.canvas.height],compact:hotel.compact,atlas:hotel.materialSize};
}
(async()=>{
  fs.mkdirSync(out,{recursive:true});
  const browser=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
    args:['--window-position=-2800,-1800','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows']});
  try{
    const results={browser:browser.version(),source:require('crypto').createHash('sha256').update(original).digest('hex'),
      patch:process.env.PROBE_PATCH||null,options:process.env.OPTIONS||'',paths:[],errors:[]};
    for(const layout of layouts.split(',')){
      const [width,height,mobile]=sizes[layout];
      const p=await browser.newPage({viewport:{width,height},isMobile:mobile,hasTouch:mobile});
      p.on('pageerror',e=>results.errors.push(e.message));
      p.on('console',m=>{if(m.type()==='error')results.errors.push(m.text().slice(0,400))});
      await p.addInitScript(()=>{window.phase=()=>{}});
      await p.route('**/*',r=>{
        const url=new URL(r.request().url()),name=url.pathname.slice(1);
        if(url.origin!=='http://localhost')return r.abort();
        if(!name)return r.fulfill({contentType:'text/html',body:html,headers:process.env.ISOLATED==='1'?
          {'Cross-Origin-Opener-Policy':'same-origin','Cross-Origin-Embedder-Policy':'require-corp'}:{}});
        if(!/^[a-z0-9-]+\.[a-f0-9]+\.(bin|webp|png)$/.test(name))return r.abort();
        return r.fulfill({path:path.join(site,name)});
      });
      await p.goto('http://localhost/?capture&fixed&day&strictGpu&profileGpu&'+(process.env.OPTIONS||''));
      await p.waitForFunction(()=>window.hotel||!document.querySelector('#failure').hidden,null,{timeout:60000});
      assert.deepEqual(results.errors,[]);
      if(!await p.evaluate(()=>!!window.hotel))throw Error(await p.locator('#failure').textContent());
      if(process.env.ISOLATED==='1')assert.ok(await p.evaluate(()=>crossOriginIsolated));
      const meta=await p.evaluate(install,n);
      assert.deepEqual(meta.dims,[width,height]);
      for(let round=0;round<Number(repeat);round++){
        const ids=routes.split(',').map(Number);
        for(const id of round%2?ids.reverse():ids){
          const samples=await p.evaluate(id=>window.collect(id),id);
          assert.deepEqual(results.errors,[]);
          const p95=k=>samples.map(r=>r[k]).sort((a,b)=>a-b)[Math.ceil(.95*samples.length)-1].toFixed(2);
          console.log(layout,round,id,'GPU p95',p95('span'),'CPU p95',p95('js'),'over budget',samples.filter(r=>r.span>1000/60).length);
          results.paths.push({layout,meta,id,round,samples});
          fs.writeFileSync(path.join(out,'stages.json'),JSON.stringify(results));
        }
      }
      await p.close();
    }
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
