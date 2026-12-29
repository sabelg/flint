// Exercise actual framebuffer output for every directory destination on both input profiles.
const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('url');
const out=path.resolve(process.argv[2]||'../../build/aspen');
(async()=>{
 const browser=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const results=[],errors=[];
 const live=process.argv[3];
 try{
 for(const mobile of [false,true]){
   const p=await browser.newPage({viewport:mobile?{width:390,height:844}:{width:1120,height:700},isMobile:mobile,hasTouch:mobile});
   p.on('pageerror',e=>errors.push(e.message));
   if(!live){
     p.on('request',r=>{if(/^https?:/.test(r.url()))errors.push(r.url())});
     await p.context().setOffline(true);
   }else{
     p.on('response',r=>{if(r.status()>=400)errors.push([r.url(),r.status()])});
   }
   await p.goto((live||pathToFileURL(path.join(out,'AspenSquare.html')).href)+'?capture');
   await p.waitForFunction(()=>window.hotel);
   if(process.env.EXPECT_BACKEND)assert.equal(await p.evaluate(()=>hotel.backend),process.env.EXPECT_BACKEND);
   assert.equal(await p.evaluate(()=>hotel.compact),mobile);
   assert.equal(await p.evaluate(()=>hotel.materialSize), mobile?512:1024);
   const coverage=await p.evaluate(async()=>{
     const g=hotel.gl,frames=[],bad=[];
     async function probe(name){
       hotel.render(5);
       const x=Math.floor(g.drawingBufferWidth*.5),y=Math.floor(g.drawingBufferHeight*.5);
       const buf=new Uint8Array(4*48*48);
       await g.readPixels(x-24,y-24,48,48,g.RGBA,g.UNSIGNED_BYTE,buf);
       let peak=0,low=255;
       for(let i=0;i<buf.length;i+=4){const v=(buf[i]+buf[i+1]+buf[i+2])/3;peak=Math.max(peak,v);low=Math.min(low,v)}
       if(peak<4||peak-low<1||g.getError()!==0)bad.push(name);
       frames.push(name);
     }
     for(const expectedSummer of [true,false]){
       if(hotel.summer!==expectedSummer)bad.push('season');
       for(const [,[id]] of hotel.rooms){
         if(!hotel.visit(id)||!await hotel.detailReady())bad.push(id);
         await probe(id);
       }
       for(let i=0;i<hotel.shots.length;i++){
         hotel.go(i);if(!await hotel.detailReady())bad.push(i);await probe('dusk'+i);
         document.querySelector('#light').click();await probe('day'+i);document.querySelector('#light').click();
       }
       document.querySelector('#weatherToggle').click();
     }
     return {frames:frames.length,rooms:new Set(frames.filter(k=>typeof k==='number')).size,bad};
   });
   assert.deepEqual(coverage,{frames:312,rooms:100,bad:[]});
   results.push({mode:mobile?'touch emulation':'desktop',...coverage});
   console.log(results.at(-1));
   for(const lens of ['1.8','0','4']){
     assert.ok(await p.evaluate(v=>{
       const el=document.querySelector('#aperture');el.value=v;el.dispatchEvent(new Event('change'));
       hotel.go(4);hotel.snapshot(4);return hotel.gl.getError()===0;
     },lens));
   }
   for(const quality of ['high','low']){
     const valid=await p.evaluate(q=>{
       const el=document.querySelector('#quality');el.value=q;el.dispatchEvent(new Event('change'));
       hotel.go(2);hotel.render(5);
       return hotel.compact===(q==='low')&&hotel.gl.getError()===0;
     },quality);
     assert.ok(valid);
     await p.waitForFunction(v=>hotel.materialSize===v,quality==='low'?512:1024);
     assert.equal(await p.evaluate(()=>{hotel.render(5);return hotel.gl.getError()}),0);
   }
   if(mobile){
     await p.setViewportSize({width:844,height:390});
     await p.waitForFunction(()=>hotel.gl.drawingBufferWidth>hotel.gl.drawingBufferHeight);
   }
   for(const id of ['bath','kitchen','bright']){
     const img=await p.evaluate(id=>{
       hotel.visit(215);
       const [[x,y,z],[,d,w]]=hotel.rooms.find(r=>r[1][0]===215);
       const a=Math.sign(d);
       if(id==='bath')hotel.look([x+w/2-1.31,y+1.586,z+a*1.017],[x+w/2-.34,y+1.344,z+a*.941]);
       if(id==='kitchen')hotel.look([x-.17,y+1.621,z+a*1.22],[x-w/2+.61,y+1.27,z+a*1.71]);
       if(id==='bright'){hotel.go(2);document.querySelector('#light').click()}
       hotel.snapshot(5);return document.querySelector('#view').toDataURL('image/jpeg',.95).split(',')[1];
     },id);
     fs.writeFileSync(path.join(out,(mobile?'touch-':'')+id+'.jpg'),Buffer.from(img,'base64'));
   }
   await p.close();
 }
 assert.deepEqual(errors,[]);fs.writeFileSync(path.join(out,'detail.json'),JSON.stringify({results,errors},null,2));
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
