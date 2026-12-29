// Exercise the exported four-route walk on desktop and both touch layouts.
// The portrait run covers all nine rounds by default. SOAK=0 runs a smoke test.
const {chromium}=require('playwright'),assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const out=path.resolve(process.argv[2]),base=process.argv[3];
(async()=>{
 const browser=await chromium.launch({headless:process.env.HEADLESS==='1'||!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
   args:['--window-position=-2600,-1800','--enable-gpu',...(process.env.EXPECT_BACKEND==='webgpu'?[]:['--use-gl=angle','--use-angle=gl']),'--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const errors=[];
 try{
  for(const [profile,width,height,mobile] of [['desktop',1714,964,false],['touch',390,844,true],['landscape',844,390,true]]){
   const p=await browser.newPage({viewport:{width,height},deviceScaleFactor:mobile?3:1,isMobile:mobile,hasTouch:mobile});
   p.on('pageerror',e=>errors.push(e.message));
   await p.goto(new URL('walking-test.html',base).href);
   const soak=process.env.SOAK!=='0'&&profile==='touch';
   if(soak)await p.locator('#soak').check();
   await p.locator('#run').click({timeout:60000});
   await p.waitForFunction(()=>document.querySelector('#run').textContent==='Run again',null,{timeout:soak?270000:90000});
   const message=await p.locator('#status').textContent();
   assert.equal(await p.locator('#result tr').count(),5,message);
   assert.ok(await p.locator('main').evaluate(el=>el.scrollWidth<=el.clientWidth+1),'results overflow');
   const download=p.waitForEvent('download');
   await p.locator('#save').click();
   const dest=path.join(out,'device-'+profile+'.json');
   await (await download).saveAs(dest);
   const result=JSON.parse(fs.readFileSync(dest));
   if(process.env.EXPECT_BACKEND)assert.equal(result.backend,process.env.EXPECT_BACKEND);
   assert.equal(result.rows.length,soak?36:4);
   assert.equal(result.summary.length,4);
   assert.equal(result.repeats,soak?9:1);
   assert.ok(result.workerEnabled&&result.rows.some(r=>r.workerHits>0));
   assert.ok(result.rows.every(r=>r.intervals.length===90&&r.p95>0&&Number.isFinite(r.p99)&&r.renderedFPS>0&&r.over25ms===r.intervals.filter(t=>t>25).length));
   assert.equal(result.quality,'fixed');assert.equal(result.stream.failures,0);
   console.log('PASS',profile,message,result.summary.map(r=>[r.name,r.p95,r.firstFPS,r.lastFPS]));
   await p.close();
  }
  assert.deepEqual(errors,[]);
 } finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
