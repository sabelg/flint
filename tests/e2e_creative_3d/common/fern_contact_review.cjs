// Run against a freshly exported, locally served fern-exchange.html.
// NODE_PATH can point at an existing Playwright installation.
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const url = new URL(process.argv[2]);
url.searchParams.set('flint-contact','1');
url.searchParams.set('flint-contact-preset','junction-probe');

(async () => {
  const browser = await chromium.launch({executablePath:process.env.CHROME_BIN || undefined,
    args:['--use-angle=swiftshader','--enable-unsafe-swiftshader','--no-sandbox']});
  try {
    const page = await browser.newPage({viewport:{width:1024,height:768}});
    const errors = [];
    page.on('pageerror',e=>errors.push(e.message));
    await page.goto(url.href,{waitUntil:'domcontentloaded'});
    const panel = page.locator('#flint-contact-review');
    const report = panel.locator('[data-result]');
    await report.waitFor({timeout:120000});
    const check = () => panel.getByRole('button',{name:'Check contact',exact:true}).click();
    const frame = panel.locator('[name=frame]');
    for (const [id,first,samples] of [['junction-probe',16,17],['junction-middle',76,34],['junction-high',136,17]]) {
      await panel.locator('[name=preset]').selectOption(id);
      const baseline = await report.innerText();
      assert.match(baseline,/^Pass/);
      assert.ok(Number(/gap ([\d.]+)/.exec(baseline)[1]) < .03,baseline);
      assert.ok(baseline.includes('frame '+first+' · '+samples+' seated frames'),baseline);
      console.log(id,baseline);
    }
    await panel.locator('[name=preset]').selectOption('junction-probe');
    await panel.locator('[name=offset]').fill('5');
    await check();
    const shifted = await report.innerText();
    assert.match(shifted,/^Fail/);
    assert.ok(Math.abs(Number(/gap ([\d.]+)/.exec(shifted)[1])-5)<.03,shifted);
    console.log('Displaced socket',shifted);
    const pending = page.waitForEvent('download');
    await panel.locator('[name=save]').click();
    const download = await pending;
    const saved = await download.path();
    const data = JSON.parse(require('node:fs').readFileSync(saved,'utf8'));
    assert.equal(data.format,'flint-sketch-contact-v1');
    assert.equal(data.passed,false);
    assert.equal(data.samples.length,17);
    assert.equal(data.offset_mm,5);
    assert.equal(data.export_sha256.length,64);
    await page.reload({waitUntil:'domcontentloaded'});
    await report.waitFor({timeout:120000});
    assert.match(await report.innerText(),/^Pass/);
    await panel.locator('[name=load]').setInputFiles(saved);
    await page.waitForFunction(()=>document.querySelector('#flint-contact-review [data-result]').textContent.startsWith('Fail'));
    assert.equal(await panel.locator('[name=offset]').inputValue(),'5');
    if(process.env.CONTACT_EVIDENCE) await download.saveAs(process.env.CONTACT_EVIDENCE);
    await frame.fill('100');
    await panel.getByRole('button',{name:'Jump to worst frame'}).click();
    assert.equal(await frame.inputValue(),'16');
    await panel.locator('[name=intervals]').fill('240');
    await check();
    assert.match(await report.innerText(),/0–239/);
    assert.ok(await panel.locator('[name=jump]').isDisabled());
    await panel.locator('[name=offset]').fill('0');
    await panel.locator('[name=intervals]').fill('16-32');
    await check();
    assert.match(await report.innerText(),/^Pass/);
    await page.close();

    // A saved URL restores the middle socket and both seated intervals on touch.
    const phone = await browser.newPage({viewport:{width:393,height:852},isMobile:true,hasTouch:true,deviceScaleFactor:1});
    phone.on('pageerror',e=>errors.push(e.message));
    url.searchParams.set('flint-contact-preset','junction-middle');
    await phone.goto(url.href,{waitUntil:'domcontentloaded'});
    const mobile = phone.locator('#flint-contact-review');
    await mobile.locator('[data-result]').waitFor({timeout:120000});
    assert.equal(await mobile.locator('[name=frame]').inputValue(),'76');
    assert.match(await mobile.locator('[data-result]').innerText(),/34 seated frames/);
    await mobile.locator('[name=frame]').fill('12');
    await mobile.locator('[name=jump]').tap();
    assert.equal(await mobile.locator('[name=frame]').inputValue(),'76');
    if (process.env.CONTACT_SCREENSHOT) await phone.screenshot({path:process.env.CONTACT_SCREENSHOT});
    await mobile.getByText('Attachment points',{exact:true}).tap();
    await mobile.getByRole('button',{name:'Pick surface point A'}).tap();
    const point = await phone.evaluate(() => {
      const canvas = document.querySelector('canvas'), bounds = canvas.getBoundingClientRect();
      // Select a visible object near the tester, accounting for the phone aspect.
      for (const [u,v] of [[.50,.42],[.58,.47],[.68,.35],[.43,.38]]) {
        const hit = window.flintViewer.pickAt(u,v);
        if (hit) return {x:bounds.left+bounds.width*u, y:bounds.top+bounds.height*v, handle:hit.handle};
      }
    });
    assert.ok(point,'Expected a pickable piece of the Violet Junction workstation');
    await phone.touchscreen.tap(point.x,point.y);
    assert.equal(await mobile.locator('fieldset select').first().inputValue(),String(point.handle));
    assert.equal(await mobile.locator('[name=collapse]').getAttribute('aria-expanded'),'true');
    await phone.close();
    const walk = await browser.newPage({viewport:{width:768,height:512}});
    walk.on('pageerror',e=>errors.push(e.message));
    url.search = '';
    await walk.goto(url.href,{waitUntil:'domcontentloaded'});
    await walk.waitForFunction(()=>Boolean(window.flintViewer),null,{timeout:120000});
    assert.ok(await walk.locator('#exchange').isVisible());
    assert.equal(await walk.locator('#flint-contact-review').count(),0);
    await walk.close();
    assert.deepEqual(errors,[]);
    console.log('PASS contact checks, socket displacement, invalid frames, touch jump and saved preset');
  } finally { await browser.close(); }
})().catch(e=>{console.error(e); process.exitCode=1;});
