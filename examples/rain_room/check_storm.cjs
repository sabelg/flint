// Test the rendered images and the first non-silent sample in the thunder bus.
// The probe exists in the test only. It never reads a microphone or speaker.
const {chromium}=require('playwright'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url'),path=require('node:path'),fs=require('node:fs'),sharp=require('sharp');
const out=path.resolve(process.argv[2]),host=process.argv[3];
const probe=`class Onset extends AudioWorkletProcessor{
  process(inputs){
    if(this.done)return false;const block=inputs[0]?.[0];
    if(block)for(let i=0;i<block.length;i++){
      if(Math.abs(block[i])>.00005){
        this.done=true;this.port.postMessage((currentFrame+i)/sampleRate);
        return false;
      }
    }
    return true;
  }
}
registerProcessor('onset',Onset)`;
async function verify(b,mobile){
 const prefix=mobile?'touch':'pc';
 const url=host?new URL(mobile?'/':'/pc/',host).href:pathToFileURL(path.join(out,mobile?'RainRoom.html':'RainRoomPC.html')).href;
 const p=await b.newPage({viewport:mobile?{width:390,height:844}:{width:1392,height:812},isMobile:mobile,hasTouch:mobile,deviceScaleFactor:mobile?2:1});
 const errors=[];p.on('pageerror',e=>{errors.push(e.message);console.log(e.message)});
 p.setDefaultTimeout(12000);
 const click=sel=>mobile?p.tap(sel):p.click(sel);
 const open=async suffix=>{await p.goto(url+suffix);await p.waitForFunction(()=>window.rain&&frames>4)};
 if(!host)await p.context().setOffline(true);
 await open('?view=6');
 await click('#sound');
 await p.waitForFunction(()=>sound?.ctx.state==='running');
 await p.evaluate(async code=>{
   const ac=sound.ctx,url='data:text/javascript;base64,'+btoa(code);
   await ac.audioWorklet.addModule(url);
   const worklet=new AudioWorkletNode(ac,'onset');
   worklet.port.onmessage=e=>{window.onsetTime??=e.data};
   const silence=ac.createGain();silence.gain.value=0;
   sound.thunder.bus.connect(worklet);worklet.connect(silence).connect(ac.destination);
   window.probeNode=worklet;
   const a=ac.createAnalyser();a.fftSize=4096;sound.thunder.bus.connect(a);
   window.volume=()=>{const v=new Float32Array(a.fftSize);a.getFloatTimeDomainData(v);return Math.sqrt(v.reduce((sum,x)=>sum+x*x,0)/v.length)};
 },probe);
 await click('#mixOpen');
 await p.screenshot({path:path.join(out,prefix+'-storm-controls.jpg'),quality:91});
 if(mobile)await click('#strikeNow');else await p.keyboard.press('b');
 await p.waitForFunction(()=>stormEffect.count===1);
 const event=await p.evaluate(()=>stormEffect.event);
 assert(event.distance>=490&&event.distance<=2261&&event.soundAt>0);
 assert(Math.abs(event.delay-event.distance/343)<1e-7);
 assert(Math.abs(event.delay-(event.soundAt-event.audioStart))<.0001);
 await p.waitForFunction(()=>sound.ctx.currentTime>stormEffect.event.soundAt-.27);
 assert(await p.evaluate(()=>!window.onsetTime&&volume()<1e-6));
 await p.waitForFunction(()=>window.onsetTime>0);
 const onset=await p.evaluate(()=>onsetTime-stormEffect.event.audioStart);
 await p.waitForFunction(()=>volume()>.002);
 const rms=await p.evaluate(()=>volume());
 const delta=(onset-event.delay)*1000;
 console.log(prefix,'distance',event.distance.toFixed(1),'m, expected',event.delay.toFixed(4),'s, measured',onset.toFixed(4),'s, error',delta.toFixed(2),'ms, RMS',rms.toFixed(4));
 assert(Math.abs(delta)<20);
 await click('#mixOpen');await click('#onlyRain');
 await p.waitForFunction(()=>volume()<1e-6);
 assert(await p.evaluate(()=>storm&&!stormEffect.active&&!stormEffect.event&&!ticking&&!sound.deck.active));
 await click('#mixOpen');await click('#lightning');
 assert(await p.evaluate(()=>stormEffect.active));
 await p.waitForFunction(()=>stormEffect.count===2);
 await click('#weather');
 assert(await p.evaluate(()=>!storm&&!stormEffect.event&&!stormEffect.requested));
 await p.waitForTimeout(155);
 assert.equal(await p.evaluate(()=>volume()),0);
 await p.emulateMedia({reducedMotion:'reduce'});await open('?view=6');
 assert(await p.evaluate(()=>!stormEffect.active));
 await p.emulateMedia({reducedMotion:'no-preference'});await open('?view=6&rain-only');
 assert(await p.evaluate(()=>!stormEffect.active&&storm));
 await click('#sound');await click('#mixOpen');await click('#strikeNow');
 await p.waitForFunction(()=>stormEffect.count===1);
 await click('#mixOpen');await click('#onlyRain');
 assert(await p.evaluate(()=>stormEffect.event===null&&!stormEffect.active));
 // Force known poses with identical time and seed for paired image comparisons.
 await open('?view=0');
 for(const [label,index,bearing] of [['room',0,-.282],['window',6,.435],['sofa',2,-.28]]){
   const pair=await p.evaluate(([index,bearing])=>{
     rain.go(index);stormEffect.event=null;stormEffect.next=Infinity;
     render(5);const before=canvas.toDataURL('image/jpeg',.95);
     startDischarge(850,bearing,127716);render(5);
     return [before,canvas.toDataURL('image/jpeg',.95)];
   },[index,bearing]);
   const rgb=[];
   for(let i=0;i<2;i++){
     const data=Buffer.from(pair[i].split(',')[1],'base64');
     fs.writeFileSync(path.join(out,prefix+'-'+label+(i?'-flash':'-calm')+'.jpg'),data);
     const pixels=await sharp(data).resize(320,200,{fit:'fill'}).greyscale().raw().toBuffer();
     rgb.push(pixels.reduce((s,x)=>s+x,0)/pixels.length);
   }
   console.log(prefix,label,'mean luminance',rgb.map(x=>x.toFixed(1)).join(' -> '));
   assert(rgb[1]>rgb[0]+9);
 }
 assert.equal(await p.evaluate(()=>gl.getError()),0);assert.deepEqual(errors,[]);
 console.log('PASS',prefix,'delayed thunder, repeat strikes, controls, reduced motion, interior and exterior illumination');
 await p.close();
}
(async()=>{
 const b=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',headless:!process.env.DISPLAY,
  args:['--window-position=-2700,-1600','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding','--mute-audio']});
 try{for(const mobile of [false,true])await verify(b,mobile)}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
