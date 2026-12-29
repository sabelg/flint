// Browser smoke test. Observe the same public mount callbacks that ship in the single-file sketch.
import {createRequire} from 'node:module';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';
import assert from 'node:assert/strict';
const {chromium}=createRequire(resolve('package.json'))('playwright-core');
const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',
 headless:true,args:['--enable-gpu','--use-angle=gl','--ignore-gpu-blocklist','--disable-dev-shm-usage']});
try {
 const page=await browser.newPage({viewport:{width:1920,height:1080}});
 const errors=[];
 page.on('pageerror',e=>errors.push(e.message));
 page.on('requestfailed',r=>errors.push(r.url().slice(0,80)));
 await page.addInitScript(()=>{
   let presentation;
   Object.defineProperty(window,'flintPresentation',{get:()=>presentation,set:p=>{
     const mount=p.mount;
     p.mount=opts=>{
       window.getState=()=>[0,1,2,3,4,5].map(i=>opts.read(i));
       return mount({...opts,setView:(eye,aim,limits)=>{
         window.pose=[eye.slice(),aim.slice()];opts.setView(eye,aim,limits);
       }});
     };
     presentation=p;
   }});
 });
 const state=()=>page.evaluate(()=>getState());
 const pose=()=>page.evaluate(()=>window.pose);
 const wait=ms=>page.waitForTimeout(ms);
 const capture=name=>page.screenshot({path:name+'.png'});
 const pick=async i=>{await page.click('#jump');await page.locator('#stops button').nth(i).click();await wait(150)};
 const press=async(key,ms)=>{await page.keyboard.down(key);await wait(ms);await page.keyboard.up(key)};
 await page.goto(pathToFileURL(resolve(process.argv[2])).href);
 await page.waitForFunction(()=>window.pose?.length===2);
 const first=await pose(),handles=(await state()).slice(0,3);
 assert.equal(new Set(handles).size,3);assert.ok(handles.every(i=>i>=0));
 await wait(600);assert.notDeepEqual(await pose(),first);
 await capture('Aster-Watch');
 if(process.argv.includes('--full-tour')){
   const itinerary=[];
   for(const label of ['Glasswater','Lantern Bridge','Sun Court','Meridian Hall','The Crown','Fir Islands','Glasswater']){
     await page.waitForFunction(name=>document.getElementById('place').textContent===name,label,{timeout:16000});
     await wait(1100);
     const [eye,aim]=await pose();
     assert.ok([...eye,...aim].every(Number.isFinite));
     itinerary.push([label,eye,aim]);
     if(itinerary.length<=6)await capture('Tour-'+itinerary.length);
   }
   console.log('Full tour',JSON.stringify(itinerary));
 }
 await page.click('#pause');await wait(150);
 const paused=await state(),still=await pose();await wait(200);
 assert.equal(paused[4],1);assert.deepEqual(await pose(),still);assert.deepEqual(await state(),paused);
 await page.keyboard.press('Space');await wait(150);assert.ok((await state())[5]>paused[5]);
 await page.click('#Fly');
 const start=await pose();await press('e',400);assert.ok((await pose())[0][1]>start[0][1]+1);
 await page.mouse.move(600,300);await page.mouse.down();await page.mouse.move(820,380,{steps:3});await page.mouse.up();await wait(150);
 assert.ok(Math.abs((await pose())[1][0]-start[1][0])>.2);
 await page.click('#Walk');await wait(200);await capture('Bridge');
 await press('a',950);const x=(await pose())[0][0];assert.ok(x>2.05&&x<2.36);
 await page.click('#Walk');await press('w',500);assert.ok((await pose())[0][2]<50);
 for(const i of [0,1,2,4,5,3]){
   const title=(await page.locator('#stops button').nth(i).innerText()).slice(2).trim();
   await pick(i);
   assert.equal(await page.innerText('#place'),title);
 }
 await capture('Meridian');
 await page.click('#lamps');await wait(300);assert.equal((await state())[3],0);
 await capture('Azure');
 await page.keyboard.press('l');assert.equal((await state())[3],1);
 await press('w',1300);const z=(await pose())[0][2];assert.ok(z>=-3&&z< -2.65);
 assert.deepEqual(errors,[]);
 console.log('PASS. Moving tour, pause and resume, flight, pointer look, walking, bridge rail, all destinations, lighting and orrery collision.', {handles,x,z});
}finally{await browser.close()}
