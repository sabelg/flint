// Read-only browser acceptance against a Ready flight via the forwarded socket.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const base = process.env.STUDIO || 'http://127.0.0.1:8766';
const [key, out] = process.argv.slice(2);
(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROME || '/usr/bin/google-chrome',
    args:['--enable-unsafe-swiftshader']});
  try {
    const page = await browser.newPage({viewport:{width:1440,height:900}});
    const errors=[];
    page.on('pageerror',e=>{errors.push(e.message);console.error(e.message)});
    page.on('response',r=>{if(r.status()>=400 && !r.url().includes('favicon'))errors.push(r.url())});
    if (process.env.CHECK_DESKTOP) {
      await page.goto(base);
      await page.getByText('Connected',{exact:true}).waitFor({timeout:30000});
      await page.selectOption('#flight',key);
      await page.getByText('Explore terrain and contours',{exact:false}).waitFor();
      await page.waitForTimeout(1400);
      await page.screenshot({path:out+'/desktop.png'});
      console.log('Studio connected, completed flight available');
    }
    await page.goto(base+'/review/'+key+'#contours');
    await page.locator('#mapTools').waitFor({timeout:15000});
    await page.selectOption('#mapMode','atlas');
    await page.selectOption('#mapInterval','1');
    await page.locator('#progress').waitFor({state:'hidden'});
    assert.ok(await page.locator('#tags span').count());
    assert.match(await page.locator('output').innerText(),/index contours/);
    await page.screenshot({path:out+'/contours.png'});
    await page.check('#poses');
    assert.match(await page.locator('#poseCount').innerText(),/estimated camera centers/);
    await page.screenshot({path:out+'/cameras.png'});
    await page.uncheck('#poses');
    for(const mode of ['height','points','slope','ortho']) {
      await page.selectOption('#mapMode',mode);
      await page.waitForTimeout(100);
    }
    await page.keyboard.down('Shift');
    for(const x of [712,732,750]) await page.mouse.click(x,450);
    await page.keyboard.up('Shift');
    await page.locator('#profile').waitFor({timeout:5000});
    assert.match(await page.locator('#range').innerText(), /missing samples/);
    await page.locator('#chart').hover();
    await page.waitForFunction(()=>document.getElementById('cursor').textContent.includes('m along'),null,{timeout:4000});
    const ready=page.waitForEvent('download',{timeout:5000});
    await page.click('#save');
    const csv=await ready;
    await csv.saveAs(out+'/profile.csv');
    await page.screenshot({path:out+'/profile.png'});
    await page.click('#clear');
    await page.click('#movement summary');
    await page.selectOption('#travel','walk');
    await page.click('#walk');
    const entered = await page.getAttribute('#walk','aria-pressed');
    console.log('Ground follow',entered,await page.locator('#status').textContent());
    assert.equal(entered,'true');
    await page.keyboard.down('w');
    await page.waitForTimeout(460);
    await page.keyboard.up('w');
    await page.screenshot({path:out+'/walk.png'});
    await page.keyboard.press('Escape');
    assert.equal(await page.getAttribute('#walk','aria-pressed'),'false');
    assert.deepEqual(errors,[]);
    console.log('Terrain layers and controls passed');
  } finally { await browser.close(); }
})().catch(e=>{console.error(e);process.exitCode=1});
