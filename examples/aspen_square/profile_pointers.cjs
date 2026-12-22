// Play keyboard + mouse gestures and two simultaneous touch inputs. Use ON_SCREEN=1 for physical display tests.
// The client driving CDP can back-pressure the event stream. Retain the actual trace duration.
const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),assert=require('node:assert/strict');
const out=path.resolve(process.argv[2]||'build/aspen-profile60');fs.mkdirSync(out,{recursive:true});
(async()=>{
 const physical=process.env.ON_SCREEN==='1';
 const args=physical?['--window-position=0,0','--start-fullscreen','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']:['--enable-gpu','--ignore-gpu-blocklist','--use-gl=angle','--use-angle=gl'];
 const b=await chromium.launch({headless:!physical,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args});
 const rows=[],errors=[];
 try{
 for(const mode of (process.env.POINTER_PROFILES||'desktop,touch').split(',')){
  const mobile=mode==='touch'||mode==='landscape';
  const viewport=({desktop:physical?{width:960,height:540}:{width:1714,height:964},
    large:{width:1280,height:720},touch:{width:390,height:844},landscape:{width:844,height:390}})[mode];
  assert.ok(viewport,'Unknown gesture profile');
  const p=await b.newPage({viewport,deviceScaleFactor:mobile?3:physical?2:1,isMobile:mobile,hasTouch:mobile});
  p.on('pageerror',e=>errors.push(e.message));
  await p.goto(new URL('?fixed&day',process.argv[3]||'https://flint-aspen-square.netlify.app/').href,{waitUntil:'domcontentloaded'});
  await p.waitForFunction(()=>window.hotel,null,{timeout:60000});
  const info=await p.evaluate(()=>({backend:hotel.backend,dimensions:[hotel.gl.drawingBufferWidth,hotel.gl.drawingBufferHeight]}));
  if(process.env.EXPECT_BACKEND)assert.equal(info.backend,process.env.EXPECT_BACKEND);
  const c=await p.context().newCDPSession(p);
  const box=mobile?await p.locator('#pad').boundingBox():null;
  const stick=mobile?{id:0,x:box.x+box.width/2,y:box.y+12}:null;
  const send=(type,points)=>c.send('Input.dispatchTouchEvent',{type,touchPoints:points});
  for(const id of [0,3,215,2]){
   await p.evaluate(async id=>{
    if(id>=100)hotel.visit(id);else hotel.go(id);if(!await hotel.detailReady())throw Error('missing room');
    for(let i=0;i<15;i++)await new Promise(r=>requestAnimationFrame(r));
    window.trace=[];window.traceOn=true;
    function save(t){const h=hotel,r=h.rendering;if(!h.delivery||h.delivery.time===t)trace.push({t,yaw:h.yaw,pos:h.pos.slice(),ok:r.mode==='fixed'&&!r.moving&&!r.reused&&r.width===h.gl.drawingBufferWidth&&r.height===h.gl.drawingBufferHeight});if(window.traceOn)requestAnimationFrame(save)}
    requestAnimationFrame(save);
   },id);
   const x=mode==='landscape'?566:mobile?258:physical?480:865, y=mode==='landscape'?185:mobile?383:physical?265:449, a=mobile?95:physical?152:230;
   if(mobile){await send('touchStart',[stick]);await send('touchStart',[stick,{x,y,id:1}])}
   else {await p.keyboard.down('w');await p.mouse.move(x,y);await p.mouse.down()}
   const start=performance.now();
   for(let i=1;i<=120;i++){
    const t=i/120,look={id:1,x:x+Math.sin(2*Math.PI*t)*a,y:y+Math.sin(4*Math.PI*t)*38};
    const wait=start+i*1000/60-performance.now();if(wait>0)await new Promise(r=>setTimeout(r,wait));
    if(mobile)await send('touchMove',[stick,look]);else await p.mouse.move(look.x,look.y);
   }
   if(mobile)await send('touchEnd',[]);else {await p.mouse.up();await p.keyboard.up('w')}
   const trace=await p.evaluate(()=>{window.traceOn=false;return window.trace});
   const d=trace.slice(1).map((r,i)=>r.t-trace[i].t).sort((a,b)=>a-b);
   const span=Math.hypot(...trace[0].pos.map((x,k)=>x-trace.at(-1).pos[k]));
   const yaw=Math.max(...trace.map(r=>r.yaw))-Math.min(...trace.map(r=>r.yaw));
   const row={...info,mode,mobile,id,n:d.length,p95:d[Math.ceil(.95*d.length)-1],gt25:d.filter(x=>x>25).length,rate:1000*d.length/d.reduce((s,x)=>s+x,0),span,yaw};
   console.log(mode,id,d.length,row.rate.toFixed(2),row.p95.toFixed(2),row.gt25,span.toFixed(2),yaw.toFixed(2));
   assert.ok(span>.02&&yaw>.25&&trace.every(t=>t.ok));
   rows.push({...row,trace});
   fs.writeFileSync(path.join(out,'pointers.json'),JSON.stringify({rows,errors}));
  }
  await p.close();
 }
 assert.deepEqual(errors,[]);
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
