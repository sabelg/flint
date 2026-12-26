const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url');
const out=path.resolve(process.argv[2]);
const url=process.argv[3]||pathToFileURL(path.join(out,'RainRoomPC.html')).href;
async function run(){
  const browser=await chromium.launch({executablePath:process.env.CHROME||'/usr/bin/google-chrome',
    headless:!process.env.DISPLAY,args:['--window-position=-2800,-1800','--ignore-gpu-blocklist',
    '--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']});
  const errors=[];
  try{
    const page=await browser.newPage({viewport:{width:1536,height:864}});
    page.setDefaultTimeout(10000);
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',m=>{if(m.type()==='error'&&!m.text().includes('favicon'))console.log('Console:',m.text().slice(0,140))});
    const start=async()=>{
      await page.waitForFunction(()=>window.rain&&rain.telemetry().frames>4);
      if(url.includes('.netlify.app'))await page.waitForSelector('#nl-badge-frame');
    };
    await page.goto(url);await start();
    const state=()=>page.evaluate(()=>rain.telemetry());
    const size=()=>page.evaluate(()=>[view.width,view.height,ref.w,shadows.length,quality,gl.getError()]);
    const shot=name=>page.screenshot({path:path.join(out,'pc-'+name+'.jpg'),quality:92});
    const press=k=>page.keyboard.press(k);
    const first=await state();assert(first.wasm);assert.equal(first.room,0);
    await shot('listening');console.log('Loaded',await size());
    await press('g');await shot('display');
    assert(await page.isVisible('#pcOptions'));
    await page.locator('#sensitivity').press('ArrowRight');
    assert.equal(await page.locator('#speedLabel').textContent(),'105%');
    await page.locator('#sensitivity').press('ArrowLeft');
    await page.getByRole('button',{name:'Performance',exact:true}).click();const perf=await size();
    await page.getByRole('button',{name:'Ultra',exact:true}).click();const ultra=await size();
    assert(ultra[0]>perf[0]&&ultra[2]>perf[2]&&ultra[3]===4&&ultra[5]===0);
    console.log('Performance',perf,'Ultra',ultra);
    await press('Escape');await page.setViewportSize({width:3840,height:2160});
    await page.waitForFunction(()=>view.width===3840&&view.height===2160);
    assert.equal((await size())[5],0);
    console.log('Ultra 4K',await size());
    await page.setViewportSize({width:1366,height:768});
    await page.reload();await start();assert.equal((await size())[4],2);
    await page.click('#display');await page.getByRole('button',{name:'Balanced',exact:true}).click();
    await page.click('#views');assert(!await page.isVisible('#pcOptions'));
    assert.equal(await page.locator('.choice').count(),9);
    await page.locator('.choice').nth(3).click();assert.equal((await state()).room,3);
    await press('1');await page.mouse.move(600,440);await page.mouse.down();await page.mouse.move(785,461,{steps:3});await page.mouse.up();
    await page.waitForFunction(y=>rain.telemetry().yaw!==y,first.yaw);
    await page.mouse.wheel(0,-250);await page.waitForFunction(()=>rain.telemetry().zoom<.99);
    await press('1');await page.keyboard.down('w');
    await page.waitForFunction(z=>rain.telemetry().pos[2]<z-.28,first.pos[2]);await page.keyboard.up('w');
    await press('1');await press('p');await page.waitForFunction(()=>document.pointerLockElement===view);
    await page.mouse.move(884,476,{steps:3});
    await page.waitForFunction(y=>rain.telemetry().yaw>y+.01,first.yaw);
    await press('p');await page.waitForFunction(()=>document.pointerLockElement===null);
    console.log('Walking, drag, wheel, sensitivity and mouse look passed');
    await press('f');await page.waitForFunction(()=>document.fullscreenElement);
    await press('f');await page.waitForFunction(()=>!document.fullscreenElement);
    await press('h');assert(await page.isVisible('#reveal'));await press('Escape');
    for(let n=0;n<9;n++){await press(String(n+1));assert.equal((await state()).room,n)}
    await press('1');await press('r');await press('l');assert(!(await state()).storm&&!(await state()).lit);
    await press('r');await press('l');
    await page.setViewportSize({width:1024,height:640});await page.click('#display');await shot('compact');
    await press('Escape');await page.click('#next');assert.equal((await state()).room,1);
    await page.click('#views');const [photo]=await Promise.all([page.waitForEvent('download'),page.click('#photo')]);
    assert(fs.statSync(await photo.path()).size>80000);
    assert.equal((await size())[5],0);assert.deepEqual(errors,[]);
    console.log('PASS PC presets, 4K, full screen, shortcuts, photo, WebGL and WASM');
  }finally{await browser.close();if(errors.length)console.error(errors)}
}
run().catch(e=>{console.error(e);process.exitCode=1});
