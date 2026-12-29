const {chromium}=require('playwright'),fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const out=path.resolve(process.argv[2]),root=process.argv[3];
async function check(browser,mobile){
  const url=root?new URL(mobile?'/':'/pc/',root).href:pathToFileURL(path.join(out,mobile?'RainRoom.html':'RainRoomPC.html')).href;
  const page=await browser.newPage({viewport:mobile?{width:390,height:844}:{width:1420,height:850},deviceScaleFactor:mobile?2:1,isMobile:mobile,hasTouch:mobile});
  page.setDefaultTimeout(9000);
  const errors=[];
  page.on('pageerror',e=>{console.log(e.message);errors.push(e.message)});
  const shot=async name=>page.screenshot({path:path.join(out,(mobile?'touch':'pc')+'-'+name+'.jpg'),quality:92});
  const wait=ms=>page.waitForTimeout(ms);
  const action=sel=>mobile?page.tap(sel):page.click(sel);
  const view=async n=>{await page.evaluate(k=>rain.go(k),n);await wait(410)};
  if(!root)await page.context().setOffline(true);
  await page.goto(url);await page.waitForFunction(()=>window.rain&&rain.telemetry().frames>3);
  assert(await page.evaluate(()=>!sound&&!enabled&&devices.length===11));
  // Project mesh centres through the camera independently, then send real pointer events.
  const tap=async (tag,id=0)=>{
    const point=await page.evaluate(([tag,id])=>{
      const item=devices.find(x=>x.tag===tag&&x.id===id),[x,y,z]=item.p.map((q,k)=>q-pos[k]);
      const a=Math.cos(yaw),b=Math.sin(yaw),c=Math.cos(pitch),d=Math.sin(pitch);
      const dx=a*x+b*z,dy=c*y-d*(b*x-a*z),depth=c*(b*x-a*z)+d*y;
      const [hw,hh]=fieldOfView();
      const u=innerWidth*.5*(1+dx/depth/hw),v=innerHeight*.5*(1-dy/depth/hh);
      const actual=pickDevice(u,v);
      return {u,v,tag:actual?.tag,id:actual?.id,element:document.elementFromPoint(u,v)?.id};
    },[tag,id]);
    console.log('pick',tag,id,JSON.stringify(point));
    assert.equal(point.tag,tag);assert.equal(point.id,id);assert.equal(point.element,'view');
    if(mobile)await page.touchscreen.tap(point.u,point.v);else await page.mouse.click(point.u,point.v);
  };
  await view(8);await tap(34);
  await page.waitForFunction(()=>sound?.ctx.state==='running'&&enabled&&ticking);
  const pose=()=>page.evaluate(()=>Array.from(gl.getUniform(stage,gl.getUniformLocation(stage,'handAngles'))));
  const first=await pose();
  await page.evaluate(()=>{
    window.meters=['rainBus','tickBus','stereo','master'].map(k=>{
      const a=sound.ctx.createAnalyser();a.fftSize=8192;sound[k].connect(a);return a
    });
    window.readLevels=()=>meters.map(a=>{const v=new Float32Array(a.fftSize);a.getFloatTimeDomainData(v);return Math.sqrt(v.reduce((q,x)=>q+x*x,0)/v.length)});
  });
  const level=()=>page.evaluate(()=>readLevels());
  await page.waitForFunction(()=>readLevels()[1]>.0004);
  const tickingLevels=await level();await wait(1100);
  assert.notEqual((await pose())[2],first[2]);
  assert(await page.evaluate(()=>{const t=handPose(new Date(2020,5,5,3,0,0));return Math.abs(t[0]+Math.PI/2)<.00001&&t[1]===0&&t[2]===0}));
  await shot('clock');await tap(34);await wait(600);
  assert((await level())[1]<.0002);assert(await page.evaluate(()=>!ticking));
  await view(6);await wait(370);const near=await page.evaluate(()=>[sound.washGain.gain.value,sound.panes[0].filter.frequency.value,readLevels()[0]]);
  await action('#mixOpen');await shot('rain');await action('#onlyRain');
  assert(await page.evaluate(()=>enabled&&storm&&!ticking&&!sound.deck.active));
  const rain=await level();assert(rain[0]>.0005&&rain[3]>.0005&&rain[2]<.0001);
  await view(4);await wait(450);const far=await page.evaluate(()=>[sound.washGain.gain.value,sound.panes[0].filter.frequency.value,readLevels()[0]]);
  console.log('Audio RMS clock, rain only, window and bedroom',tickingLevels,rain,near,far);
  assert(near[0]>far[0]&&near[1]>far[1]&&near[2]>far[2]);
  await action('#weather');await wait(1700);assert((await level())[0]<.00055);
  await view(7);await tap(33);await page.waitForFunction(()=>sound.deck.active&&readLevels()[2]>.002);
  const a=await page.evaluate(()=>sound.deck.angle());await wait(465);
  assert.notEqual(a,await page.evaluate(()=>sound.deck.angle()));await shot('turntable');
  console.log('Music levels',await level());
  await tap(32);await page.waitForFunction(()=>sound.deck.track===1);
  await tap(33);await wait(510);assert(await page.evaluate(()=>!sound.deck.active));
  const b=await page.evaluate(()=>sound.deck.angle());await wait(300);
  assert.equal(b,await page.evaluate(()=>sound.deck.angle()));assert((await level())[2]<.0005);
  await view(1);
  for(let id=0;id<6;id++){
    await tap(29,id);await page.waitForFunction(k=>sound.deck.active&&sound.deck.track===k&&readLevels()[2]>.001,id);
    await wait(190);
  }
  await shot('records');
  await tap(31,0);assert(await page.evaluate(()=>!sound.deck.active));await tap(31,1);
  assert(await page.evaluate(()=>sound.deck.active));
  await action('#mixOpen');await action('#onlyRain');await wait(700);
  assert(await page.evaluate(()=>storm&&!ticking&&!sound.deck.active&&readLevels()[0]>.001&&readLevels()[2]<.0001));
  await action('#sound');await wait(515);assert((await level())[3]<.0001);
  assert.equal(await page.evaluate(()=>rain.gl.getError()),0);
  assert.deepEqual(errors,[]);console.log('PASS',mobile?'phone':'PC',url);
  await page.close();
}
(async()=>{
  const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',headless:!process.env.DISPLAY,
    args:['--window-position=-2800,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding','--mute-audio']});
  try{for(const mobile of [false,true])await check(browser,mobile)}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
