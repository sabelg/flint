// Headed Chromium, one device layout at a time. TOUCH changes viewport,
// pointer and rendering policy only. It does not emulate phone hardware.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path');
const dir=path.resolve(__dirname,'../../build/golf/runtime');
fs.mkdirSync(dir,{recursive:true});
(async()=>{
 const browser=await chromium.launch({headless:false,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
   args:['--window-position=-2600,-1800','--disable-backgrounding-occluded-windows']});
 try{
   const url=new URL(process.env.URL||'http://127.0.0.1:8737/');url.searchParams.set('benchmark','1');
   for(const touch of process.env.TOUCH?[true]:process.env.DESKTOP?[false]:[false,true]){
     const layout=touch?'touch':'desktop',tag=(process.env.TAG||'')+layout;
     const page=await browser.newPage({viewport:touch?{width:390,height:844}:{width:1280,height:760},deviceScaleFactor:touch?2:1,isMobile:touch,hasTouch:touch});
     const errors=[];
     page.on('pageerror',e=>{errors.push(e.message);console.log(e.message)});
     page.on('console',m=>{if(m.type()==='error'){errors.push(m.text());console.log(m.text().slice(0,300))}});
     await page.goto(url.href);
     await page.waitForSelector('#start-benchmark');
     await page.screenshot({path:path.join(dir,tag+'-start.png')});
     if(touch)await page.tap('#start-benchmark');else await page.click('#start-benchmark');
     await page.waitForFunction(()=>window.golfResults||window.golfFailure,null,{timeout:300000});
     const failure=await page.evaluate(()=>window.golfFailure);assert.ok(!failure,failure);
     const report=await page.evaluate(()=>window.golfResults);
     console.log(layout,report.adapter,report.buffer,report.summary,report.byMotion);
     assert.equal(report.runs.length,48);assert.equal(report.touch,touch);
     for(const row of report.runs){
       for(const k of ['cpu','intervals',...(report.timestamps?['gpu']:[])]){
         assert.equal(row[k].length,report.frames);
         assert(row[k].every(x=>Number.isFinite(x)&&x>=0));
       }
       assert(row.action==='walk'?row.distance>.1:row.distance===0);
     }
     const saving=page.waitForEvent('download');
     await page.click('#save-benchmark');
     const file=path.join(dir,tag+'-bench.json');
     await (await saving).saveAs(file);
     assert.deepEqual(JSON.parse(fs.readFileSync(file)),report);
     await page.screenshot({path:path.join(dir,tag+'-result.png')});
     assert.deepEqual(errors,[]);await page.close();
   }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
