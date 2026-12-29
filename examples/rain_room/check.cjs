const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url');
const out=path.resolve(process.argv[2]);
const url=pathToFileURL(path.join(out,'RainRoom.html')).href;
async function run(){
const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',headless:!process.env.DISPLAY,
  args:['--window-position=-2800,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
const errors=[];
try{
 for(let mobile of [false,true]){
 const page=await browser.newPage({viewport:mobile?{width:390,height:844}:{width:1440,height:900},deviceScaleFactor:mobile?2:1,hasTouch:mobile});
 await page.context().setOffline(true);
 page.on('pageerror',e=>errors.push(e.message));page.on('console',m=>{if(m.type()==='error')errors.push(m.text().slice(0,350))});
 page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
 page.setDefaultTimeout(14000);
 await page.goto(url);
 await page.waitForFunction(()=>window.rain&&rain.telemetry().frames>4);
 let view=()=>page.evaluate(()=>rain.telemetry());
 const first=await view();
 assert(first.wasm);assert.equal(first.room,0);
 let shot=async name=>page.screenshot({path:path.join(out,(mobile?'mobile':'desktop')+name+'.png')});
 await shot('');
 await page.click('#views');await shot('-selector');
 assert.equal(await page.locator('.choice').count(),9);
 await page.locator('.choice').nth(4).click();assert.equal((await view()).room,4);
 await page.click('#prev');assert.equal((await view()).room,3);
 await page.click('#next');assert.equal((await view()).room,4);
 await page.click('#lamps');assert.equal((await view()).lit,false);
 await page.click('#weather');assert.equal((await view()).storm,false);
 await page.click('#weather');await page.click('#lamps');
 await page.click('#sound');await page.waitForFunction(()=>document.querySelector('#sound').ariaPressed==='true');
 await page.click('#sound');
 await page.click('#views');await page.click('#hide');await page.click('#reveal');
 for(let i=0;i<9;i++){await page.evaluate(k=>rain.go(k),i);assert.equal((await view()).room,i)}
 await page.evaluate(()=>rain.go(0));
 if(mobile){
  const p=await page.locator('#pad').boundingBox(),cdp=await page.context().newCDPSession(page);
  const t=(type,...touchPoints)=>cdp.send('Input.dispatchTouchEvent',{type,touchPoints});
  const point={x:p.x+53,y:p.y+12,id:1};
  await t('touchStart',point);await t('touchStart',point,{x:266,y:244,id:2});await t('touchMove',point,{x:344,y:278,id:2});
  await page.waitForFunction(z=>rain.telemetry().pos[2]<z-.17,first.pos[2]);
  await t('touchEnd');assert.notEqual((await view()).yaw,first.yaw);
  assert((await page.evaluate(()=>document.documentElement.scrollWidth))<=390);
  await page.setViewportSize({width:844,height:390});await page.waitForTimeout(350);await shot('-landscape');
 }else{
  await page.mouse.move(634,490);await page.mouse.down();await page.mouse.move(495,521,{steps:4});await page.mouse.up();
  await page.waitForFunction(y=>rain.telemetry().yaw!==y,first.yaw);
  await page.mouse.wheel(0,-250);await page.waitForFunction(()=>rain.telemetry().zoom<.99);
  await page.keyboard.press('1');
  await page.keyboard.down('w');await page.waitForFunction(z=>rain.telemetry().pos[2]<z-.4,first.pos[2]);await page.keyboard.up('w');
  await page.keyboard.press('h');assert(await page.locator('#reveal').isVisible());await page.keyboard.press('h');
  await page.click('#views');
  const [photo]=await Promise.all([page.waitForEvent('download'),page.click('#photo')]);assert(fs.statSync(await photo.path()).size>80000);
  // Sweep through the apartment, including sustained diagonal pushes at collisions.
  const minimum=await page.evaluate(()=>{
    let gap=100;
    for(let k=0;k<9;k++){
      rain.go(k);
      for(let j=0;j<230;j++){
        state.set([...pos,yaw,pitch]);
        if(!motion.flint_walk(address,bounds.length,.065,1,j%2,2.56,.013,0))throw Error('collision');
        pos=Array.from(state.subarray(0,3));yaw=state[3];
        for(const [c,d] of bounds)gap=Math.min(gap,Math.hypot(Math.max(0,Math.abs(pos[0]-c[0])-d[0]/2),Math.max(0,Math.abs(pos[2]-c[2])-d[2]/2)));
      }
    }
    rain.go(0);return gap
  });
  assert(minimum>=.21199); console.log('Minimum obstacle distance',minimum);
 }
 let err=await page.evaluate(()=>rain.gl.getError());assert.equal(err,0);
 console.log(mobile?'touch':'desktop',await page.evaluate(()=>[rain.instances,rain.triangles,rain.telemetry().frames,document.querySelectorAll('.choice img').length]));
 await page.close();
 }
 assert.deepEqual(errors,[]);console.log('PASS offline camera, input, sound, lighting, rain, photo, navigation and WebGL checks');
}finally{await browser.close();if(errors.length)console.error(errors)}}
run().catch(e=>{console.error(e);process.exitCode=1});
