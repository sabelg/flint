// Measure the two actual weather buses before they mix with the clock and stereo.
// A first difference emphasises high frequencies, distinguishing a muffled
// sound from one that has only been turned down.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url'),path=require('node:path'),sharp=require('sharp');
const out=path.resolve(process.argv[2]),host=process.argv[3];
const probe=`class Meter extends AudioWorkletProcessor{
  constructor(){
    super();this.start=Infinity;
    this.port.onmessage=e=>{
      this.start=Math.round(e.data*sampleRate);
      this.stats=[0,0].map(()=>({prev:0,rms:0,high:0}));
    };
  }
  process(inputs,outputs){
    if(currentFrame+outputs[0][0].length<=this.start)return true;
    const n=Math.round(.56*sampleRate);
    for(let i=0;i<outputs[0][0].length;i++){
      const sample=currentFrame+i-this.start;
      if(sample<0)continue;
      if(sample>=n){
        this.port.postMessage(this.stats.map(s=>[Math.sqrt(s.rms/n),Math.sqrt(s.high/s.rms)]));
        this.start=Infinity;break;
      }
      for(let k=0;k<2;k++){
        const s=this.stats[k],v=inputs[k][0]?.[i]||0;
        s.rms+=v*v;s.high+=(v-s.prev)**2;s.prev=v;
      }
    }
    return true;
  }
}
registerProcessor('weather-meter',Meter)`;
async function check(browser,mobile){
  const prefix=mobile?'touch':'pc',viewport=mobile?{width:390,height:844}:{width:1400,height:840};
  const url=host?new URL(mobile?'/':'/pc/',host).href:pathToFileURL(path.join(out,mobile?'RainRoom.html':'RainRoomPC.html')).href;
  const p=await browser.newPage({viewport,isMobile:mobile,hasTouch:mobile,deviceScaleFactor:mobile?2:1});
  p.setDefaultTimeout(14000);
  const errors=[];p.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
  const click=sel=>mobile?p.tap(sel):p.click(sel);
  const centre=()=>mobile?p.touchscreen.tap(195,422):p.mouse.click(700,420);
  const end=async k=>{
    await p.waitForFunction(k=>windowBay.amount===k&&windowBay.target===k,k);
    const dx=await p.evaluate(()=>gl.getUniform(stage,gl.getUniformLocation(stage,'sash'))[3]);
    assert(k?dx>.82&&dx<.87:dx===0);
    assert.equal(await p.textContent('#windowAction'),k?'Close window':'Open window');
  };
  const shot=async suffix=>{
    const image=await p.screenshot({path:path.join(out,prefix+'-window-'+suffix+'.jpg'),quality:94});
    return sharp(image).resize(270,180,{fit:'fill'}).greyscale().raw().toBuffer();
  };
  if(!host)await p.context().setOffline(true);
  const load=async()=>{await p.goto(url+'?view=6&rain-only');await p.waitForFunction(()=>window.rain&&frames>4)};
  await load();await end(0);
  assert(await p.evaluate(()=>!sound&&pickDevice(innerWidth/2,innerHeight/2)?.tag===35));
  const closed=await shot('closed');
  await centre();
  await p.waitForFunction(()=>enabled&&sound?.ctx.state==='running'&&windowBay.amount>0&&windowBay.amount<1);
  await end(1);const open=await shot('open');
  assert(closed.reduce((n,v,i)=>n+Number(Math.abs(v-open[i])>20),0)>closed.length*.045);
  await p.evaluate(async code=>{
    const ctx=sound.ctx;
    await ctx.audioWorklet.addModule('data:text/javascript;base64,'+btoa(code));
    const meter=new AudioWorkletNode(ctx,'weather-meter',{numberOfInputs:2});
    sound.rainBus.connect(meter,0,0);sound.thunder.bus.connect(meter,0,1);
    meter.connect(ctx.destination);
    window.measure=()=>{
      window.result=null;
      if(!stormEffect.active)setStorm(true);
      startDischarge(514.5,.44,127716);
      meter.port.onmessage=e=>{window.result=e.data};
      meter.port.postMessage(stormEffect.event.soundAt);
      return stormEffect.event.soundAt;
    };
  },probe);
  // Close while the first clap is in flight. Open again in the roll of
  // that same clap, with no second discharge or change of arrival time.
  const at=await p.evaluate(()=>measure());
  await centre();await end(0);
  await p.waitForFunction(()=>window.result!==null);
  const shutLevels=await p.evaluate(()=>result);
  if(mobile)await click('#windowSwitch');else await p.keyboard.press('o');
  await end(1);
  assert(await p.evaluate(t=>stormEffect.event.soundAt===t&&stormEffect.count===1,at));
  await p.evaluate(()=>{sound.thunder.cancel()});
  await p.waitForTimeout(180);
  await p.evaluate(()=>measure());
  await p.waitForFunction(()=>window.result!==null);
  const openLevels=await p.evaluate(()=>result);
  for(let k=0;k<2;k++){
    const db=20*Math.log10(openLevels[k][0]/shutLevels[k][0]),brightness=openLevels[k][1]/shutLevels[k][1];
    console.log(prefix,k?'thunder':'rain','closed/open RMS',shutLevels[k][0].toFixed(5),openLevels[k][0].toFixed(5),'gain dB',db.toFixed(2),'treble ratio',brightness.toFixed(2));
    assert(db>3&&brightness>1.16);
  }
  await click('#windowSwitch');await p.waitForFunction(()=>windowBay.amount>.12&&windowBay.amount<.8);
  await click('#windowSwitch');await end(1);
  await p.evaluate(()=>rain.go(4));
  await p.waitForFunction(()=>$('windowSwitch').hidden);
  await click('#mixOpen');await click('#mixWindow');await end(0);
  assert(await p.evaluate(()=>!ticking&&!sound.deck.active&&$('rainLevel').value==='78'&&$('thunderLevel').value==='49'));
  await click('#mixDone');await click('#sound');
  await p.evaluate(()=>rain.go(6));await click('#windowSwitch');await end(1);
  assert(await p.evaluate(()=>!enabled&&silentByChoice&&sound.master.gain.value<.001));
  await p.emulateMedia({reducedMotion:'reduce'});await load();
  await click('#windowSwitch');await p.waitForFunction(()=>windowBay.amount===1,null,{timeout:750});
  assert(await p.evaluate(()=>!stormEffect.active&&enabled&&!ticking));
  assert.equal(await p.evaluate(()=>gl.getError()),0);assert.deepEqual(errors,[]);
  console.log('PASS',prefix,'sliding panes, sound filters, in-flight thunder, reversal, mixer, mute, reduced motion');
  await p.close();
}
(async()=>{
  const b=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',headless:!process.env.DISPLAY,
    args:['--window-position=-2700,-1600','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding','--mute-audio']});
  try{for(const mobile of [false,true])await check(b,mobile)}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
