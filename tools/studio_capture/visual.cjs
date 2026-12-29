// Render the original portable scenes. Only the pixel budget changes in the test copy.
const { chromium } = require('playwright');
const fs = require('node:fs'), path = require('node:path');
const { pathToFileURL } = require('node:url');
const { createHash } = require('node:crypto');
const [src, dest] = process.argv.slice(2);
fs.mkdirSync(dest, {recursive:true});
(async()=>{
 const browser=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
  args:['--enable-unsafe-webgpu','--enable-features=Vulkan','--window-position=-4400,-2500','--ozone-platform=x11','--disable-gpu-sandbox','--disable-backgrounding-occluded-windows','--ignore-gpu-blocklist','--disable-background-timer-throttling']});
 try {
 for(const scene of process.env.SCENE?[process.env.SCENE]:['villa','aspen']){
  const original=fs.readFileSync(path.join(src,scene+'.html'),'utf8');
  const sha256=createHash('sha256').update(original).digest('hex');
  const villa=scene==='villa';
  const html= villa ? original.replace('Math.sqrt(3600000 / (w*h))','1') :
    original.replace('low?698000:3410000','low?698000:8294400');
  if (html===original) throw Error('Check the scene pixel budget before capturing');
  const file=path.resolve(dest,scene+'-test.html');
  fs.writeFileSync(file,html);
  for (const width of [1920,3840]){
   const height=width*9/16;
   const page=await browser.newPage({viewport:{width,height},deviceScaleFactor:1});
   const errors=[];
   page.on('console',m=>{if(m.type()==='warning'||m.type()==='error')console.log(m.text().slice(0,250))});
   page.on('pageerror', e=>{errors.push(e.message);console.error(e.message)});
   await page.context().setOffline(true);
   await page.goto(pathToFileURL(file).href+'?capture&fixed&day');
   await page.waitForFunction(v=>v?window.__FLINT_VILLA__?.getTelemetry().frameCount>=12:!!window.hotel,villa,{timeout:60000});
   await page.addStyleTag({content:'body > :not(#stage):not(#view):not(:has(#view)), #stage > :not(canvas) {display:none!important}'});
   const info=await page.evaluate(async v=>{
    const canvas=document.querySelector(v?'#gpu-canvas':'#view');
    if(!v){hotel.go(0);hotel.snapshot(5)}
    await new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r)));
    return {adapter:(await navigator.gpu.requestAdapter())?.info.vendor,canvas:[canvas.width,canvas.height],backend:v?__FLINT_VILLA__.getTelemetry():hotel.backend,shots:v?'street':hotel.shots[0]};
   },villa);
   if(info.adapter!=='nvidia'||info.canvas[0]!==width||info.canvas[1]!==height||!String(info.backend.engine||info.backend).toLowerCase().includes('webgpu'))
     throw Error(JSON.stringify(info));
   const key=path.join(dest,scene+'-'+height);
   await page.screenshot({path:key+'.png'});
   const intervals=await page.evaluate(async v=>{
    const frame=()=>new Promise(r=>requestAnimationFrame(r)),times=[];
    if(v)__FLINT_VILLA__.goRoom(3,false);
    let t=await frame();
    for(let i=0;i<30;i++){
     if(!v){
      const [eye,target]=hotel.shots[0];
      hotel.look([eye[0]+i*.025,eye[1],eye[2]],target);
      hotel.render(5+i/60);
     }
     const n=await frame();times.push(n-t);t=n;
    }
    return times;
   },villa);
   await page.screenshot({path:key+'-moving.png'});
   const sample={scene,width,height,sha256,chrome:browser.version(),...info,intervals,errors,
     heap:await page.evaluate(()=>performance.memory?.usedJSHeapSize)};
   fs.writeFileSync(key+'.json',JSON.stringify(sample,null,2));
   console.log(scene,height,JSON.stringify(info),Math.round(intervals.reduce((a,b)=>a+b)/30));
   if(errors.length)throw Error(errors.join(', '));
   await page.close();
  }
 }
 } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
