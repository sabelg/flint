const {chromium}=require('playwright'),fs=require('fs'),path=require('path'),assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const out=path.resolve(process.argv[2]||'../../build/aspen');
const origin=process.argv[3]||pathToFileURL(path.join(out,'AspenSquare.html')).href;
(async()=>{
const browser=await chromium.launch({headless:!process.env.DISPLAY,executablePath:process.env.CHROME||'/usr/bin/google-chrome',args:['--window-position=-2600,-1800','--ignore-gpu-blocklist','--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
const errors=[];
const roomsToCheck=[[16,'Alpine bedroom'],[17,'Studio kitchen'],[18,'Reading nook'],[19,'Hearthside']];
try{
async function open(mobile=false,suffix='?capture'){
 const p=await browser.newPage({viewport:mobile?{width:390,height:844}:{width:1360,height:820},isMobile:mobile,hasTouch:mobile});
 p.on('console',m=>{if(['warning','error'].includes(m.type()))errors.push(m.text().slice(0,230))});p.on('pageerror',e=>errors.push(String(e)));
 await p.goto(origin+suffix);await p.waitForFunction(()=>window.hotel,{},{timeout:50000});
 if(process.env.EXPECT_BACKEND)assert.equal(await p.evaluate(()=>hotel.backend),process.env.EXPECT_BACKEND);
 return p;
}
const p=await open();
const report=await p.evaluate(()=>{
 const h=hotel,issues=[],counts={},stairs=[],seed=[];
 const step=.12,W=810,H=730,index=(x,z)=>Math.round((x+48)/step)+W*Math.round((z+43)/step);
 const all=[];let decks=0;
 for(let f=-1;f<=3;f++){
   const field=new Uint8Array(W*H),queue=new Int32Array(W*H);
   // Rasterize the same round swept player against the full authored collision set.
   for(const [[x,y,z],[w,,d]] of h.bounds)if(Math.abs(y-f*3.2)<.1){
     for(let i=Math.max(0,Math.floor((x+48-w/2-.22)/step));i<=Math.min(W-1,Math.ceil((x+48+w/2+.22)/step));i++)
     for(let j=Math.max(0,Math.floor((z+43-d/2-.22)/step));j<=Math.min(H-1,Math.ceil((z+43+d/2+.22)/step));j++){
       const dx=Math.max(0,Math.abs(i*step-48-x)-w/2),dz=Math.max(0,Math.abs(j*step-43-z)-d/2);
       if(dx*dx+dz*dz<.212**2)field[i+W*j]=1;
     }
   }
   for(let j=0;j<H;j++)for(let i=0;i<W;i++){
     const x=i*step-48,z=j*step-43;
     if(Math.abs(x)>45.6||z>41.8||z<-38.6||(f>0&&z>0&&z<8))field[i+j*W]=1;
     for(const c of h.cores)if(x>1.27&&x<3.01&&(z-c.z)*c.a>.02&&(z-c.z)*c.a<5.19)field[i+j*W]=1;
   }
   for(const [ci,c] of h.cores.entries()){
     if(f>c.top)continue;
     let start=0,end=0,k=index(-2,c.z-c.a*1.31);
     if(field[k]===1)issues.push('blocked lift '+c.name+' '+f);
     let rank=field[k]||ci+2;queue[end++]=k;field[k]=rank;
     while(start<end){
       let q=queue[start++];
       for(const next of [q-W,q+W,q-1,q+1])if(field[next]===0){field[next]=rank;queue[end++]=next}
     }
     seed.push([c.name,f,rank,end]);
     const tests=[];
     if(f<c.top)tests.push([2.14,c.z-c.a*.59,'up']);
     if(f>-1)tests.push([2.14,c.z+c.a*5.85,'down']);
     for(const [x,z,name] of tests)if(field[index(x,z)]!==rank)issues.push([c.name,f,name,'stairs unreachable']);
     if(f===0&&rank!==2)issues.push('unconnected lobbies');
     if(f>0&&end>80000)issues.push(['open edge',c.name,f,end]);
     for(const b of h.batches){
       for(let t=0;t<b.src.length;t+=15){
         const [x,y,z,w,height,d]=b.src.subarray(t,t+6);
         if(Math.floor((y+.02)/3.2)!==f||(z<0)!==(ci===1)||f<0)continue;
         const eq=(a,b)=>Math.abs(a-b)<.001;
         const bath=eq(w,1.96)&&eq(d,2.65),bed=eq(w,2.13)&&eq(d,1.88),kitchen=eq(w,.72)&&eq(d,2.91);
         if(!bath&&!bed&&!kitchen)continue;
         const what=bath?'bathroom':bed?'bed':'kitchen';
         counts[what]=(counts[what]||0)+1;
         const test=(u,v)=>field[index(u,v)]===rank;
         const ok=bath?test(x,z):bed?[test(x-1.42,z),test(x+1.42,z),test(x,z-1.36),test(x,z+1.36)].some(Boolean):test(x+.86,z);
         if(!ok)issues.push([what,x.toFixed(2),z.toFixed(2),f]);
       }
     }
     for(const [[x,y,z],[n,d,w]] of h.rooms){
       if(Math.round(y/3.2)!==f||(n<200)!==(ci===1))continue;
       const a=Math.sign(d);
       for(const [u,v,name] of [[x,z+a*1.136,'entry'],[x,z-a*.772,'threshold']]){
         if(field[index(u,v)]!==rank)issues.push([n,name,'no path',u,v]);
       }
       for(const u of w>9?[x-w*.25,x+w*.25]:[x]){
         decks++;if(field[index(u,z+d+a*.81)]!==rank)issues.push([n,'deck',u,z+d+a*.81]);
       }
       all.push(n);h.visit(n);
       if(!h.clear(h.pos[0],h.pos[2],f))issues.push([n,'obstructed camera']);
       if(!h.visit(n,true)||Math.abs(h.pos[2]-z-a*1.136)>.01)issues.push([n,'entry mode']);
       h.look([x,y+1.6,z-a*.72],[x,y+1.6,z+a*3]);
       for(let k=0;k<19;k++)h.navigate(.04,1,0,2.57);
       if((h.pos[2]-z)*a<.62)issues.push([n,'WASM door crossing',h.pos]);
     }
     for(let i=0;i<h.shots.length;i++){
       const [x,y,z]=h.shots[i][0];if(Math.round((y-1.6)/3.2)!==f||(z<0)!==(ci===1))continue;
       if(!h.clear(x,z,f)||field[index(x,z)]!==rank)issues.push(['camera',i,x,z,field[index(x,z)]]);
     }
   }
 }
 for(const c of h.cores)for(let f=-1;f<c.top;f++)for(const a of [-1,1]){
    const start=a===1?f:f+1,goal=a===1?f+1:f;
    const z=c.z+c.a*(a===1?-.671:5.814);
    h.look([2.14,start*3.2+1.6,z],[2.14,start*3.2+1.6,z+c.a*a]);
    for(let j=0;j<68;j++)h.navigate(.04,1,0,2.47);
    stairs.push([c.name,start,goal,h.level,h.pos[2].toFixed(2)]);
    if(h.level!==goal||h.ramp)issues.push(['stair crossing',stairs.at(-1)]);
 }
 const countsByType={};for(const o of document.querySelectorAll('#room option')){let name=o.dataset.kind;countsByType[name]=(countsByType[name]||0)+1}
 const dbg=h.gl.getExtension('WEBGL_debug_renderer_info');
 return {counts,decks,unique:new Set(all).size,suites:all.length,countsByType,views:h.shots.length,stairs,seed,issues,backend:h.backend,gl:h.gl.getError(),gpu:dbg?h.gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL):''};
});
console.log(JSON.stringify(report).slice(0,2400));
fs.writeFileSync(path.join(out,'access.json'),JSON.stringify(report,null,2));
await p.close();
for(const mobile of [false,true]){
 const page=await open(mobile,'');
 const action=selector=>mobile?page.tap(selector):page.click(selector);
 await page.screenshot({path:path.join(out,mobile?'mobile.png':'desktop.png')});
 async function views(){
  await action('#next'); assert.equal(await page.locator('#place').textContent(),'Fireside lobby');
  await action('#prev'); assert.equal(await page.locator('#place').textContent(),'Cooper entrance');
 }
 await views();
 for(const [idx,label] of [...roomsToCheck,[20,"Market windows"],[21,"Spa garden"],[22,"Cooper portico"],[23,"Durant row"],[24,"Check-in desk"],[25,"Espresso bar"],[26,"Café gallery"],[27,"Boardroom"]]){
  await action('#explore');
  await action('#destinations button:nth-child('+(idx+1)+')');
  assert.equal(await page.locator('#place').textContent(),label);
  await page.waitForTimeout(440);
  await page.screenshot({path:path.join(out,(mobile?'phone-':'pc-')+idx+'.jpg'),quality:93});
 }
 await page.evaluate(()=>hotel.go(0));
 if(mobile){
  await page.setViewportSize({width:844,height:390});await views();
  await page.screenshot({path:path.join(out,'landscape.png')});
  await page.setViewportSize({width:390,height:844});
 }
 await action('#explore');await page.selectOption('#room','418');await action('#visit');
 assert.equal(await page.locator('#place').textContent(),'Suite 418');
 await action('#next');assert.equal(await page.locator('#place').textContent(),'Suite 419');
 await action('#prev');assert.equal(await page.locator('#place').textContent(),'Suite 418');
 assert.equal(await page.locator('#level').textContent(),'Glacier Lake');
 for(const n of [124,126,308,318,323]){
  await action('#explore');await page.selectOption('#room',String(n));await action('#visit');
  assert.equal(await page.locator('#place').textContent(),'Suite '+n);
  await page.waitForTimeout(340);
  await page.screenshot({path:path.join(out,(mobile?'phone-':'pc-')+'suite-'+n+'.jpg'),quality:94});
 }
 await page.evaluate(()=>hotel.visit(418));
 await action('#explore');await action('#seePlan');await action('#plans [data-level="1"]');
 await page.screenshot({path:path.join(out,mobile?'mobile-plan.png':'plan.png')});
 await action('#chart [aria-label="215"]');
 assert.equal(await page.locator('#place').textContent(),'Suite 215');
 await page.evaluate(()=>hotel.go(12));
 await page.waitForSelector('#context',{state:'visible'});await action('#context');await action('#levels button:first-child');
 assert.equal(await page.evaluate(()=>hotel.level),3);
 await page.evaluate(()=>hotel.go(0));const before=await page.evaluate(()=>hotel.pos);
 if(!mobile){
   await page.keyboard.down('w');await page.waitForTimeout(620);await page.keyboard.up('w');
 }else{
   const box=await page.locator('#pad').boundingBox();
   const cdp=await page.context().newCDPSession(page);
   await cdp.send('Input.dispatchTouchEvent',{type:'touchStart',touchPoints:[{x:box.x+box.width*.5,y:box.y+9}]});
   await page.waitForTimeout(650);
   await cdp.send('Input.dispatchTouchEvent',{type:'touchEnd',touchPoints:[]});
 }
 assert.ok(await page.evaluate(z=>hotel.pos[2]<z-.02,before[2]),'movement failed');
 await action('#helpBtn');await action('#ambient');await action('#weatherToggle');await action('#light');
 assert.equal(await page.evaluate(()=>hotel.summer),false);
 await action('#snowfall');await action('#snowfall');
 await page.selectOption('#aperture','1.8');
 await action('#weatherToggle');assert.equal(await page.evaluate(()=>hotel.summer),true);
 assert.equal(await page.evaluate(()=>document.querySelector('#help').scrollWidth<=document.querySelector('#help').clientWidth+1),true);
 assert.equal(await page.locator('#ambient').textContent(),'Sound on');await action('#ambient');
 await action('#help [data-close]');await action('#explore');
 await page.screenshot({path:path.join(out,mobile?'mobile-directory.png':'directory.png')});await page.close();
}
for(const mobile of [false,true]){
 for(const n of [110,204,308,318]){
  const p=await open(mobile,'?room='+n+'&day');
  assert.equal(await p.locator('#place').textContent(),'Suite '+n);
  assert.equal(await p.locator('#level').textContent(),await p.evaluate(n=>hotel.suiteName(n),n));
  await p.waitForTimeout(420);
  assert.equal(await p.evaluate(()=>hotel.gl.getError()),0);
  await p.screenshot({path:path.join(out,(mobile?'phone-':'pc-')+'room-'+n+'.jpg'),quality:94});
  await p.close();
 }
 for(const [idx,label] of [...roomsToCheck,[20,'Market windows'],[21,'Spa garden']]){
  const bright=idx!==19&&idx!==20;
  const p=await open(mobile,'?view='+idx+(bright?'&day':''));
  assert.equal(await p.locator('#place').textContent(),label);
  assert.equal(await p.locator('#light').textContent(),bright?'Bright':'Dusk');
  assert.equal(await p.evaluate(()=>hotel.compact),mobile);
  await p.waitForTimeout(450);
  assert.equal(await p.evaluate(()=>hotel.gl.getError()),0);
  await p.screenshot({path:path.join(out,(mobile?'phone-':'pc-')+'direct-'+idx+'.jpg'),quality:94});
  await p.close();
  console.log('Verified direct link',mobile?'touch':'desktop',label);
 }
}
console.log('browser errors',errors);assert.deepEqual(errors,[]);assert.equal(report.views,28);assert.equal(report.unique,100);assert.equal(report.suites,100);assert.equal(report.decks,105);assert.deepEqual(report.counts,{bathroom:133,kitchen:100,bed:129});assert.equal(report.gl,0);assert.deepEqual(report.issues,[]);console.log('PASS desktop, mobile, stairs, elevators, suite thresholds, balcony routes and saved views');
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
