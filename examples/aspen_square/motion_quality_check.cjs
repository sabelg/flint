// Verify live WASM walking, mouse/touch look, budget recovery and saved stills.
const {chromium}=require('playwright'),path=require('path'),fs=require('fs'),assert=require('node:assert/strict');
const {pathToFileURL}=require('url');
const out=path.resolve(process.argv[2]||'../../build/aspen');
const origin=process.argv[3]||pathToFileURL(path.join(out,'AspenSquare.html')).href;
(async()=>{
 const b=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',
   args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
 const report=[],errors=[];
 try{
 for(const mobile of [false,true]){
   const p=await b.newPage({viewport:mobile?{width:390,height:844}:{width:1280,height:800},
     deviceScaleFactor:mobile?3:1,isMobile:mobile,hasTouch:mobile});
   p.on('pageerror',e=>errors.push(e.message));
   await p.goto(origin);
   await p.waitForFunction(()=>window.hotel,null,{timeout:50000});
   const state=()=>p.evaluate(()=>({...hotel.rendering,z:hotel.pos[2],yaw:hotel.yaw,gl:hotel.gl.getError()}));
   const rest=()=>p.waitForFunction(()=>!hotel.rendering.moving,null,{timeout:10000});
   assert.equal((await state()).mode,'fixed');
   await p.goto(origin+'?auto');
   await p.waitForFunction(()=>window.hotel,null,{timeout:50000});
   const start=await state();
   assert.equal(start.mode,'auto');
   const cdp=await p.context().newCDPSession(p);
   const touch=(type,x,y)=>cdp.send('Input.dispatchTouchEvent',{type,touchPoints:x?[{x,y}]:[]});
   if(mobile){
     const box=await p.locator('#pad').boundingBox();
     await touch('touchStart',box.x+box.width*.5,box.y+9);
   }else await p.keyboard.down('w');
   await p.waitForFunction(z=>hotel.rendering.moving&&hotel.pos[2]<z-.05,start.z,{timeout:10000});
   const walk=await state();
   if(mobile)await touch('touchEnd');else await p.keyboard.up('w');
   await rest();
   assert.ok(walk.width<start.width);
   const stopped=await state();
   assert.equal(stopped.width,start.width);
   if(mobile){
     await touch('touchStart',300,340);
     for(let x=300;x>205;x-=9)await touch('touchMove',x,340);
   }else{
     await p.mouse.move(820,420);await p.mouse.down();
     await p.mouse.move(740,450,{steps:11});
   }
   await p.waitForFunction(yaw=>hotel.rendering.moving&&Math.abs(hotel.yaw-yaw)>.02,stopped.yaw,{timeout:10000});
   const look=await state();
   if(mobile)await touch('touchEnd');else await p.mouse.up();
   await rest();
   const select=async mode=>{
     await p.locator('#helpBtn').click();
     await p.selectOption('#motionQuality',mode);
     await p.locator('#help [data-close]').click();
   };
   const turn=()=>p.evaluate(()=>{
     const h=hotel;
     h.go(3);h.render(5);
     h.look([-4.56,4.68,20],[-14.5,2.89,20.3]);h.render(5);
     const move=h.rendering;
     h.snapshot(5);
     return {move,still:h.rendering,error:h.gl.getError()};
   });
   await select('fast');const fast=await turn();
   assert.ok(fast.move.lean&&fast.move.moving&&fast.move.width<start.width);
   assert.equal(fast.still.width,start.width);
   await select('fixed');const fixed=await turn();
   assert.ok(!fixed.move.moving&&fixed.move.width===start.width);
   assert.ok([start,walk,look,stopped].every(r=>!r.gl)&&!fast.error&&!fixed.error);
   // Drive the application's animation callback with deterministic simulated
   // presentation intervals. Leave browser scheduling alone for the live test.
   await p.addInitScript(()=>{
     const raf=window.requestAnimationFrame.bind(window);
     window.requestAnimationFrame=f=>f.name==='tick'?(window.walkTick=f,1):raf(f);
   });
   await p.goto(origin+'?fast');
   await p.waitForFunction(()=>window.hotel&&window.walkTick,null,{timeout:50000});
   const pacing=await p.evaluate(()=>{
     const h=hotel,control=document.querySelector('#motionQuality');
     const forced=h.rendering.mode;
     control.value='auto';control.dispatchEvent(new Event('change'));
     window.dispatchEvent(new KeyboardEvent('keydown',{key:'ArrowRight'}));
     let t=100;
     const step=dt=>window.walkTick(t+=dt);
     for(let i=0;i<5;i++)step(16.67);
     const normal=h.rendering;
     for(let i=0;i<12;i++)step(33);
     const delayed=h.rendering;
     for(let i=0;i<155;i++)step(16.67);
     const smooth=h.rendering;
     return {forced,normal,delayed,smooth,error:h.gl.getError()};
   });
   assert.equal(pacing.forced,'fast');assert.equal(pacing.error,0);
   assert.ok(pacing.normal.moving&&!pacing.normal.lean&&pacing.delayed.lean&&pacing.delayed.width<pacing.normal.width);
   assert.equal(pacing.smooth.width,pacing.normal.width);
   report.push({mobile,start,walk,look,stopped,fast,fixed,pacing});
   console.log('PASS',mobile?'touch':'desktop','walk, drag, stop, photo, settings, delayed and smooth intervals');
   await p.close();
 }
 assert.deepEqual(errors,[]);
 fs.writeFileSync(path.join(out,'motion-quality.json'),JSON.stringify({report,errors},null,2));
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
