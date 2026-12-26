const {chromium}=require('playwright'),assert=require('node:assert/strict'),fs=require('fs'),path=require('path');
const out=path.resolve(process.argv[2]);
const origin=process.argv[3]||require('node:url').pathToFileURL(path.join(out,'AspenSquare.html')).href;
(async()=>{
 const browser=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-renderer-backgrounding','--disable-backgrounding-occluded-windows']});
 const checks=[],errors=[];
 try{
  for(const mobile of [false,true]){
   const page=await browser.newPage({viewport:mobile?{width:390,height:844}:{width:1440,height:900},deviceScaleFactor:mobile?2:1,isMobile:mobile,hasTouch:mobile});
   page.on('pageerror',e=>errors.push(e.message));
   await page.goto(origin+'?room=404&deck=1&day');await page.waitForFunction(()=>window.hotel);
   if(process.env.EXPECT_BACKEND)assert.equal(await page.evaluate(()=>hotel.backend),process.env.EXPECT_BACKEND);
   const act=async (target)=>mobile?page.tap(target):page.click(target);
   for(const wide of mobile?[false,true]:[true]){
    if(mobile&&wide)await page.setViewportSize({width:844,height:390});
    await act('#helpBtn');
    for(const quality of ['high','low'])for(const season of ['Winter','Summer'])for(const time of ['Dusk','Bright']){
     await page.selectOption('#quality',quality);
     if(await page.textContent('#weatherToggle')!==season)await act('#weatherToggle');
     if(await page.textContent('#light')!==time)await act('#light');
     const r=await page.evaluate(async()=>{
       const h=hotel;h.snapshot(8);const g=h.gl;
       const v=new Uint8Array(96*96*4);
       await g.readPixels((g.drawingBufferWidth-96)>>1,(g.drawingBufferHeight-96)>>1,96,96,g.RGBA,g.UNSIGNED_BYTE,v);
       const a=v.filter((_,i)=>i%4===1);
       return [h.deckNumber,h.terrain.triangles,h.summer,g.getError(),Math.max(...a)-Math.min(...a),g.isContextLost()];
     });
     checks.push({mobile,wide,quality,season,time,r});
     assert.deepEqual(r.slice(0,4),[1,quality==='low'?98304:393216,season==='Summer',0]);assert.ok(!r[5]&&r[4]>5);
    }
    await page.evaluate(()=>document.querySelector('dialog[open]').close());
    await page.screenshot({path:path.join(out,'balcony-'+(mobile?wide?'landscape':'portrait':'desktop')+'.jpg'),quality:92});
   }
   await page.close();
  }
  assert.deepEqual(errors,[]);console.log('PASS',checks.length,'graphics, season, light and display combinations');
 }finally{
  fs.writeFileSync(path.join(out,'settings.json'),JSON.stringify({checks,errors},null,2));await browser.close();
 }
})().catch(e=>{console.error(e);process.exitCode=1});
