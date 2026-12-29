const {chromium}=require('playwright'),path=require('path'),assert=require('node:assert/strict');
const out=path.resolve(process.argv[2]),url=require('node:url').pathToFileURL(path.join(out,'AspenSquare-Explore.html')).href;
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 try{
  for(const mobile of [false,true]){
   const p=await b.newPage({viewport:mobile?{width:390,height:844}:{width:1380,height:904},isMobile:mobile,hasTouch:mobile});
   const errors=[];
   p.on('pageerror',e=>errors.push(e.message));
   p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url().slice(0,100))});
   await p.context().setOffline(true);
   await p.goto(url);
   await p.waitForFunction(()=>window.hotel,null,{timeout:60000});
   const action=loc=>mobile?loc.tap():loc.click();
   for(const [tab,room] of [['mainView',318],['sleepView',110],['deckView',404],['planView',215]]){
    await action(p.locator('#explore'));await action(p.locator('#browse'));
    const frame=p.frameLocator('#offlineDirectory');
    await action(frame.locator('#'+tab));
    const search=frame.locator('#find');await search.fill(String(room));
    const card=frame.locator('#grid a:visible');
    assert.equal(await card.count(),1);
    await card.locator('img').evaluate(im=>im.decode());
    await action(card);
    await p.waitForFunction(n=>!document.querySelector('#allRooms').open&&document.querySelector('#place').textContent==='Suite '+n,room);
    assert.deepEqual(await p.evaluate(()=>[hotel.bedNumber,hotel.deckNumber,hotel.gl.getError()]),[Number(tab==='sleepView'),Number(tab==='deckView'),0]);
   }
   await p.close();assert.deepEqual(errors,[]);console.log('PASS offline',mobile?'touch':'desktop');
  }
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
