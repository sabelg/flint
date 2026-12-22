// Optional browser integration check. The exported HTML itself is self-contained.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { readFile } from 'node:fs/promises';
const { chromium } = createRequire(import.meta.url)('playwright');
const files = process.argv.slice(2);
assert(files.length, 'Pass one or more exported HTML viewers');
const browser = await chromium.launch({
  executablePath:process.env.CHROME || undefined, headless:!process.env.DISPLAY,
  args:['--enable-unsafe-webgpu','--enable-features=Vulkan','--window-position=-1900,-1200',
        '--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']
});
try {
  for (const [index,file] of files.entries()) {
    const p=await browser.newPage({hasTouch:true,viewport:{width:1180,height:780},acceptDownloads:true});
    const errors=[];
    p.on('pageerror',error=>errors.push(error.message));
    p.on('console',msg=>{if(msg.type()==='error') errors.push(msg.text().slice(0,200));});
    const ready=async()=>{
      await p.waitForFunction(()=>['ready','error'].includes(document.body.dataset.state),null,{timeout:120000});
      assert.equal(await p.locator('#problem').textContent(),'');
      assert.equal(await p.locator('body').getAttribute('data-state'),'ready');
    };
    const generation=()=>p.locator('body').getAttribute('data-frame');
    const saved=async()=>{
      const [dl]=await Promise.all([p.waitForEvent('download'),p.click('#save')]);
      return readFile(await dl.path());
    };
    const external=[];
    p.on('request',request=>{if(/^https?:/.test(request.url()))external.push(request.url());});
    await p.goto(pathToFileURL(file).href);
    await ready();
    assert.equal(await p.locator('body').getAttribute('data-adapter'),'webgpu');
    const frame=await saved();
    assert(frame.length>100);
    const result=await p.evaluate(async()=>{
      const canvas=document.querySelector('canvas'),image=document.querySelector('#poster');
      const metadata={adapter:document.querySelector('#adapter').textContent, samples:document.querySelector('#samples').textContent};
      if(!image.src) return metadata;
      const capture=document.createElement('canvas');
      capture.width=canvas.width;capture.height=canvas.height;
      const ctx=capture.getContext('2d',{willReadFrequently:true});
      await image.decode();
      ctx.drawImage(image,0,0);
      const ref=ctx.getImageData(0,0,canvas.width,canvas.height).data;
      // Compare the downloaded PNG so a recycled canvas texture cannot fake a pass.
      window.measure=async bytes=>{
        const bitmap=await createImageBitmap(new Blob([bytes],{type:'image/png'}));
        ctx.drawImage(bitmap,0,0);
        const got=ctx.getImageData(0,0,canvas.width,canvas.height).data;
        window.expected=Uint8ClampedArray.from(got,(value,i)=>i%4===3?255:Math.abs(value-ref[i])*16);
        let sum=0,sq=0,lo=255,hi=0;
        for(let i=0;i<got.length;i++)if(i%4!==3){
          const d=got[i]-ref[i];sum+=Math.abs(d);sq+=d*d;
          lo=Math.min(lo,got[i]);hi=Math.max(hi,got[i]);
        }
        return {mae:sum/(got.length*.75),rmse:Math.sqrt(sq/(got.length*.75)),range:hi-lo};
      };
      return metadata;
    });
    if(await p.locator('#reference').isVisible()){
      Object.assign(result,await p.evaluate(data=>window.measure(data),new Uint8Array(frame)));
      assert(result.range>20 && result.mae<10,JSON.stringify(result));
      await p.click('#difference');
      const difference=await saved();
      const diffError=await p.evaluate(async bytes=>{
        const image=await createImageBitmap(new Blob([bytes],{type:'image/png'}));
        const canvas=document.createElement('canvas');canvas.width=image.width;canvas.height=image.height;
        const ctx=canvas.getContext('2d',{willReadFrequently:true});ctx.drawImage(image,0,0);
        const got=ctx.getImageData(0,0,image.width,image.height).data;
        let error=0;
        for(let i=0;i<got.length;i++)error=Math.max(error,Math.abs(got[i]-window.expected[i]));
        return error;
      },new Uint8Array(difference));
      assert(diffError<=1,'Incorrect 16× difference image, max error '+diffError);
      await p.click('#difference');
      assert((await saved()).equals(frame));
      await p.click('#reference');
      assert(await p.locator('#poster').isVisible());
      await p.click('#reference');
      assert(await p.locator('#poster').isHidden());
    }
    if(await p.locator('#tour').isVisible()){
      // Inspect an actual rendered handoff, including playback and reduced motion.
      await p.emulateMedia({reducedMotion:'reduce'});
      await p.click('#next');await ready();
      assert.equal(await p.locator('#stops').evaluate(el=>el.selectedIndex),1);
      const shot=await saved();
      assert(!shot.equals(frame),'Next stop did not move the camera');
      await p.click('#toggle');await ready();
      assert((await saved()).equals(shot),'Leaving the route changed the pose');
      await p.locator('canvas').press('ArrowRight');await ready();
      assert(!(await saved()).equals(shot),'Free orbit unavailable at stop');
      await p.click('#toggle');await ready();
      assert((await saved()).equals(shot),'Resuming did not restore the stop');
      await p.selectOption('#stops','2');await ready();
      assert.equal(await p.locator('#stops').evaluate(el=>el.selectedIndex),2);
      await p.locator('canvas').press('End');await ready();
      assert.equal(await p.locator('#play').textContent(),'Replay');
      assert(await p.locator('#next').isDisabled());
      await p.locator('canvas').press('Home');await ready();
      assert((await saved()).equals(frame),'Home did not restore the first frame');
      await p.locator('canvas').hover();
      await p.mouse.wheel(0,600);
      await p.waitForFunction(()=>document.querySelector('#position').valueAsNumber>0);
      await ready();
      await p.setViewportSize({width:390,height:844});
      await p.click('#reset');await ready();
      await p.locator('canvas').scrollIntoViewIfNeeded();
      const r=await p.locator('canvas').boundingBox();
      const cdp=await p.context().newCDPSession(p);
      const drag=async(type,y)=>cdp.send('Input.dispatchTouchEvent',{type,
        touchPoints:y?[{id:7,x:r.x+r.width*.45,y:r.y+r.height*y}]:[]});
      await drag('touchStart',.75);await drag('touchMove',.28);await drag('touchEnd');
      await ready();
      assert(Number(await p.locator('#position').inputValue())>1);
      assert.match(await p.locator('#current').textContent(),/ → /);
      assert.match(await p.locator('canvas').getAttribute('aria-label'),/Guided tour/);
      assert(!(await saved()).equals(frame));
      await p.click('#play');
      await p.waitForFunction(()=>document.querySelector('#play').textContent==='Pause');
      await p.click('#play');await ready();
      assert.equal(await p.locator('#play').textContent(),'Play');
      assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      if(process.env.PRISMA_TOUR_SCREENSHOT) await p.screenshot({path:process.env.PRISMA_TOUR_SCREENSHOT,fullPage:true});
      await p.click('#reset');await ready();
      result.tour='stops, free handoff, keyboard, wheel, touch, reduced motion, play, pause';
    }
    if(index===0 && !(await p.locator('#tour').isVisible())){
      const canvas=p.locator('canvas');
      let box=await canvas.boundingBox();
      await p.mouse.move(box.x+box.width*.5,box.y+box.height*.5);await p.mouse.down();
      await p.mouse.move(box.x+box.width*.7,box.y+box.height*.4,{steps:4});await p.mouse.up();
      await ready();
      assert(!(await saved()).equals(frame),'Desktop orbit did not change pixels');
      await p.click('#reset'); await ready(); assert((await saved()).equals(frame));
      await p.setViewportSize({width:390,height:844});
      assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
      box=await canvas.boundingBox();
      const session=await p.context().newCDPSession(p);
      const touch=async(type,coords)=>{
        const touchPoints=coords.map(([x,y],id)=>({id:id+1,x:box.x+box.width*x,y:box.y+box.height*y}));
        await session.send('Input.dispatchTouchEvent',{type,touchPoints});
      };
      const start=await generation();
      await touch('touchStart',[[.4,.5]]);
      await touch('touchMove',[[.58,.53]]);
      await touch('touchEnd',[]);
      await ready();
      assert.notEqual(await generation(),start);
      assert(!(await saved()).equals(frame),'Touch orbit did not change pixels');
      await touch('touchStart',[[.4,.5],[.6,.5]]);
      await touch('touchMove',[[.27,.55],[.73,.55]]);
      await touch('touchCancel',[]);
      await ready();
      assert(parseInt(await p.locator('#badge').innerText())>160,'Pinch did not zoom');
      await p.click('#reset');await ready();
      await touch('touchStart',[[.3,.45],[.7,.45]]);
      await touch('touchMove',[[.3,.6],[.7,.6]]);
      await touch('touchEnd',[]);await ready();
      assert(!(await saved()).equals(frame),'Two-finger pan did not change pixels');
      await p.click('#reset');await ready();assert((await saved()).equals(frame),'Reset must be reversible');
      if(process.env.PRISMA_SCREENSHOT) await p.screenshot({path:process.env.PRISMA_SCREENSHOT,fullPage:true});
      result.gestures='mouse, touch orbit, pan, pinch, cancel, reset';
    }
    if(await p.locator('#subjects').isVisible()){
      result.subjects=[await p.locator('h1').innerText()];
      for(let id=1;id<5;id++){
        const name=await p.locator('#subjects option').nth(id).textContent();
        await Promise.all([p.waitForEvent('load'),p.selectOption('#subjects',String(id))]);
        await ready();
        assert.equal(await p.locator('h1').innerText(),name);
        assert(!(await saved()).equals(frame));
        result.subjects.push(name);
      }
    }
    assert.deepEqual(errors,[]);
    assert.deepEqual(external,[],'Export must open with no network requests');
    if(index===0){
      const fallback=await browser.newPage();
      await fallback.addInitScript(()=>Object.defineProperty(navigator,'gpu',{value:undefined}));
      await fallback.goto(pathToFileURL(file).href);
      await fallback.waitForFunction(()=>document.body.dataset.state==='error');
      assert(await fallback.locator('#save').isDisabled());
      assert.equal(await fallback.locator('#poster').isVisible(),result.mae!==undefined);
      if(result.mae!==undefined) await fallback.locator('#poster').evaluate(el=>el.decode());
      await fallback.close();
      result.noAdapter='verified';
    }
    console.log(JSON.stringify({file,...result}));
    await p.close();
  }
}finally{await browser.close();}
