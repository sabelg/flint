// Optional browser check for a packaged URL or the portable HTML export.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

const { chromium } = createRequire(import.meta.url)('playwright');
const arg = process.argv[2];
if (!arg) throw new Error('Expected a URL or the path of a standalone villa HTML export');
const url = /^https?:|^file:/.test(arg) ? new URL(arg) : pathToFileURL(arg);
const browser = await chromium.launch({
  executablePath: process.env.CHROME || undefined,
  headless: !process.env.DISPLAY,
  args: ['--window-position=-1900,-1200', '--enable-unsafe-webgpu', '--enable-features=Vulkan',
    '--disable-backgrounding-occluded-windows', '--disable-renderer-backgrounding'],
});
try {
  const errors = [];
  const page = await browser.newPage({viewport: {width: 1136, height: 720}, hasTouch: true});
  page.on('pageerror', err => errors.push(err.message));
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text().slice(0,220)); });
  if (url.protocol === 'file:') {
    await page.context().setOffline(true);
    page.on('request', req => {
      if (/^https?:/.test(req.url())) errors.push('Unexpected network dependency ' + req.url());
    });
  }
  await page.goto(url.href, {waitUntil: 'load'});
  const view = () => page.evaluate(() => globalThis.__FLINT_VILLA__.getTelemetry());
  const tap = id => page.locator('#btn-'+id).tap();
  const idle = async () => {
    await page.waitForFunction(() => globalThis.__FLINT_VILLA__?.getTelemetry().frameCount >= 12);
    const start = (await view()).frameCount;
    await page.waitForTimeout(340);
    assert.equal((await view()).frameCount, start, 'stationary view kept submitting frames');
  };
  await idle();
  const initial = await view();
  assert(initial.wasmKb > 0);
  assert.equal(initial.room,'Street view');
  assert.match(initial.engine,/WebGPU/);
  assert(initial.alphaCutoutShadows);
  await tap('gallery');
  await page.waitForFunction(() => !document.body.classList.contains('capturing'));
  const tiles = await page.locator('#gallery-views canvas').evaluateAll(nodes =>
    nodes.map(canvas => canvas.toDataURL('image/jpeg',.5).length));
  assert.equal(tiles.length,9);
  assert(tiles.every(size => size > 5000) && new Set(tiles).size > 6, 'blank or repeated gallery views');
  assert.equal((await view()).room,initial.room);
  await page.locator('#gallery-views button').nth(2).tap();
  assert.equal((await view()).room,'Living Room');
  await tap('styles');
  await page.locator('.style-card').nth(1).tap();
  assert.equal((await view()).style,'Honey Oak');
  await page.keyboard.press('Escape');
  await tap('plan');
  for (const floor of [0, 1, 2, 3]) {
    await page.locator('#plan-floors button').nth(floor).tap();
    const pins = await page.locator('.plan-pin circle').evaluateAll(nodes =>
      nodes.map(n => n.getBoundingClientRect().toJSON()));
    assert.equal(pins.length, [2,5,3,2][floor]);
    for (const [index, pin] of pins.entries()) {
      assert(pin.width > 0);
      for (const other of pins.slice(index+1))
        assert(Math.hypot(pin.x-other.x,pin.y-other.y) > pin.width, 'overlapping plan markers');
    }
    assert.equal(await page.locator('#plan-player').getAttribute('opacity'), floor === 1 ? '1' : '0');
  }
  await page.locator('#plan-list button').first().tap();
  assert.equal((await view()).room,'Roof Pavilion');
  await tap('dusk');
  await page.waitForFunction(() => globalThis.__FLINT_VILLA__.getTelemetry().duskMix === 1);
  await page.setViewportSize({width:390,height:844});
  await page.locator('[data-floor="0"]').tap();
  await page.waitForFunction(() => document.querySelector('[data-floor="0"]').classList.contains('active'));
  await tap('walk-inside');
  await page.waitForFunction(() => document.querySelector('.loc-kicker').textContent.includes('WALKING'));
  await page.waitForFunction(() => document.querySelector('.loc-kicker').textContent.includes('FREE WALK'));
  assert.equal((await view()).room,'Living Room');
  const width = await page.evaluate(() => document.documentElement.scrollWidth);
  assert(width <= 390, 'mobile layout overflow');
  await page.waitForTimeout(340);
  await idle();
  assert.deepEqual(errors,[]);
  console.log('PASS', initial.engine, initial.totalTris, 'triangles, idle, gallery, styles, plan, dusk, touch and guided walk');
} finally {
  await browser.close();
}
