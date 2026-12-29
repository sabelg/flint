const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),assert=require('node:assert/strict');
const out=path.resolve(process.argv[2]),origin=process.argv[3];
(async()=>{
 const browser=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const errors=[];
 try{
  for(const mobile of [false,true]){
   const page=await browser.newPage({viewport:mobile?{width:390,height:844}:{width:1440,height:950},isMobile:mobile,hasTouch:mobile});
   page.on('pageerror',e=>errors.push(e.message));page.on('response',r=>{if(r.status()>=400)errors.push(r.url()+' '+r.status())});
   const action=selector=>mobile?page.tap(selector):page.click(selector);
   const prefix=mobile?'phone':'pc';
   await page.goto(origin+'suites/');
   assert.equal(await page.locator('#grid a').count(),100);
   assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));
   const report=await page.evaluate(async full=>{
    const links=[...document.querySelectorAll('figure')].map(f=>f.parentElement);
    const thumbs=links.map(l=>l.querySelector('img'));
    for(const im of thumbs.slice(0,full?100:6))im.loading='eager';
    await Promise.all(thumbs.slice(0,full?100:6).map(im=>im.decode()));
    return [new Set(links.map(l=>l.href)).size,new Set(thumbs.map(im=>im.src)).size,links.every(l=>new URL(l.href).searchParams.get('room')===l.dataset.room)];
   },!mobile);
   assert.deepEqual(report,[100,100,true]);
   await page.screenshot({path:path.join(out,prefix+'-gallery.jpg'),quality:94});
   await action('#sleepView');
   const bedrooms=await page.evaluate(async full=>{
    const links=[...document.querySelectorAll('#grid a')];
    const imgs=links.map(l=>l.querySelector('img'));
    await Promise.all(imgs.slice(0,full?100:6).map(im=>im.decode()));
    return [new Set(imgs.map(im=>im.src)).size,links.every(l=>new URL(l.href).searchParams.get('bed')==='1'&&l.querySelector('img').src.endsWith(l.querySelector('img').dataset.bed))];
   },!mobile);
   assert.deepEqual(bedrooms,[100,true]);
   await page.screenshot({path:path.join(out,prefix+'-bedrooms.jpg'),quality:94});
   for (const [control,mode,param] of [['deckView','balconies','deck'],['planView','plans','entry']]){
    await action('#'+control);
    const checked=await page.evaluate(async key=>{
      const links=[...document.querySelectorAll('#grid a')];
      const pics=links.map(a=>a.querySelector('img'));
      for(const img of pics)img.loading='eager';
      await Promise.all(pics.map(img=>img.decode()));
      return [new Set(pics.map(pic=>pic.src)).size,links.every(a=>new URL(a.href).searchParams.has(key)),document.documentElement.scrollWidth<=innerWidth+1];
    },param);
    assert.deepEqual(checked,[100,true,true]);
    assert.ok(page.url().endsWith('#'+mode));
    await page.screenshot({path:path.join(out,prefix+'-'+mode+'.jpg'),quality:94});
    await page.fill('#find','418');await action('#grid a:visible');
    await page.waitForFunction(()=>window.hotel,null,{timeout:55000});
    assert.equal(await page.locator('#place').textContent(),'Suite 418');
    assert.equal(await page.evaluate(()=>hotel.deckNumber),param==='deck'?1:0);
    if(param==='deck'){
     await action('#explore');await action('#decks button:last-child');
     assert.equal(await page.evaluate(()=>hotel.deckNumber),2);
    }
    await page.goto(origin+'suites/#'+mode);
    assert.equal(await page.locator('#'+control).getAttribute('aria-pressed'),'true');
   }
   await action('#mainView');
   for(const [name,count] of [['Cooper',69],['Durant',31],['',100]]){
    await page.selectOption('#building',name);assert.equal(await page.locator('#grid a:visible').count(),count);
   }
   await page.fill('#find','zzzzz');assert.equal(await page.locator('#empty').isVisible(),true);
   await page.fill('#find','Cedar Meadow');assert.equal(await page.locator('#grid a:visible').count(),1);
   await page.fill('#find','204');await action('#grid a:visible');
   await page.waitForFunction(()=>window.hotel,null,{timeout:50000});
   assert.equal(await page.locator('#place').textContent(),'Suite 204');
   assert.equal(await page.locator('#light').textContent(),'Bright');
   await action('#next');assert.equal(await page.locator('#place').textContent(),'Suite 205');
   await action('#prev');assert.equal(await page.locator('#place').textContent(),'Suite 204');
   await action('#helpBtn');await page.selectOption('#motionQuality','fixed');
   await page.selectOption('#quality',mobile?'high':'low');await action('#help [data-close]');
   await action('#explore');await action('#gallery');await page.waitForSelector('#grid');
   await page.fill('#find','110');await action('#sleepView');await action('#grid a:visible');
   await page.waitForFunction(()=>window.hotel,null,{timeout:50000});
   assert.equal(await page.evaluate(()=>hotel.bedNumber),1);
   assert.equal(await page.evaluate(()=>hotel.rendering.mode),'fixed');
   assert.equal(await page.evaluate(()=>hotel.compact),!mobile);
   await action('#explore');assert.equal(await page.locator('#bedrooms button').count(),4);
   await action('#bedrooms button:last-child');assert.equal(await page.evaluate(()=>hotel.bedNumber),4);
   assert.equal(await page.locator('#place').textContent(),'Suite 110');
   await page.close();
   console.log('Gallery passed',prefix,report);
  }
  assert.deepEqual(errors,[]);
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
