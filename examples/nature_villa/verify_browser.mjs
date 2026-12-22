// Optional browser check for a packaged URL or the portable HTML export.
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';

const { chromium } = createRequire(import.meta.url)('playwright');
const arg = process.argv[2];
if (!arg) throw new Error('Expected a URL or the path of a standalone villa HTML export');
const url = /^https?:|^file:/.test(arg) ? new URL(arg) : pathToFileURL(arg);
const latest = url.searchParams.get("presentation") === "latest";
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
  // Count actual queue calls, including any outside renderFrame's own stats.
  await page.addInitScript(() => {
    const counts = globalThis.queueCalls = {submit:0, onSubmittedWorkDone:0, mapAsync:0, copies:0};
    // One diagnostic read of both sides of the SAME presentation copy.
    // Reading back separate renders can conflate scene variation and copy errors.
    let staged = null, device = null;
    if (new URL(location.href).searchParams.get("presentation") === "latest") {
      const configure = GPUCanvasContext.prototype.configure;
      GPUCanvasContext.prototype.configure = function(config) {
        device = config.device;
        return configure.call(this, {...config,
          usage:(config.usage ?? GPUTextureUsage.RENDER_ATTACHMENT) | GPUTextureUsage.COPY_SRC});
      };
      const copy = GPUCommandEncoder.prototype.copyTextureToTexture;
      GPUCommandEncoder.prototype.copyTextureToTexture = function(src,dst,size) {
        copy.call(this,src,dst,size);
        if (this.label !== "Flint presentation" || ++counts.copies !== 1) return;
        const rowBytes = Math.ceil(src.texture.width/64)*256;
        staged = [src,dst].map(t => {
          const buffer=device.createBuffer({size:rowBytes*src.texture.height,
            usage:GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
          this.copyTextureToBuffer(t, {buffer,bytesPerRow:rowBytes}, size);
          return buffer;
        });
      };
    }
    for (const [obj, key] of [[GPUQueue.prototype, 'submit'], [GPUQueue.prototype, 'onSubmittedWorkDone'],
      [GPUBuffer.prototype, 'mapAsync']]) {
      const original = obj[key];
      obj[key] = function(...args) {
        counts[key]++;
        const result = original.apply(this, args);
        if (key === "submit" && staged) {
          const buffers = staged;
          staged = null;
          globalThis.copyMatches = Promise.all(buffers.map(b => b.mapAsync(GPUMapMode.READ))).then(() => {
            const [a,b]=buffers.map(buf => new Uint8Array(buf.getMappedRange()));
            const equal = a.some((v,i)=>i%4!==3 && v>16) && a.every((v,i)=>v===b[i]);
            for (const buf of buffers) { buf.unmap();buf.destroy(); }
            return equal;
          });
        }
        return result;
      };
    }
  });
  const counts = () => page.evaluate(() => ({
    ...globalThis.queueCalls, frames: globalThis.__FLINT_VILLA__.getTelemetry().frameCount,
  }));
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
  const before = await counts();
  if (latest) {
    assert(before.copies > 0, 'missing display copies');
    assert.equal(await page.evaluate(() => globalThis.copyMatches), true, 'presentation changed pixels');
  }
  await tap('gallery');
  await page.waitForFunction(() => !document.body.classList.contains('capturing'));
  const after = await counts();
  assert.equal(after.submit - before.submit - (after.copies - before.copies), after.frames - before.frames, 'gallery submission count mismatch');
  assert.equal(after.mapAsync - before.mapAsync, 9, 'expected one read per thumbnail');
  const galleryFences = latest ? after.frames-before.frames-9 : 0;
  assert.equal(after.onSubmittedWorkDone-before.onSubmittedWorkDone, galleryFences, 'unexpected gallery fence');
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
  const end = await counts();
  assert.equal(end.submit - after.submit - (end.copies - after.copies), end.frames - after.frames, 'interactive submission count mismatch');
  assert.equal(end.mapAsync, after.mapAsync, 'unexpected interactive readback');
  assert.equal(end.onSubmittedWorkDone - after.onSubmittedWorkDone, latest ? end.frames-after.frames : 0,
    'unexpected interactive queue fence');
  if (latest) {
    assert(end.copies>after.copies && end.copies<=end.frames);
    await page.waitForTimeout(150);
    assert.deepEqual(await counts(),end,'presentation submitted while idle');
    const stats = (await view()).presentation;
    assert.equal(stats.rendered, end.frames - 9, 'only the nine gallery shots bypass presentation');
    assert.equal(stats.lastIndex, stats.rendered - 1, 'final settled view was never presented');
    console.log('Presentation stats', JSON.stringify(stats));
    console.log('PASS exact presentation copy and idle shutdown',JSON.stringify(end));

    // Hold real completion notifications beyond the camera's settlement window.
    // Resize while stationary to exercise both retry and texture retirement.
    await page.evaluate(() => {
      const done = GPUQueue.prototype.onSubmittedWorkDone;
      const gate = new Promise(resolve => {
        globalThis.releaseQueue = () => {
          GPUQueue.prototype.onSubmittedWorkDone = done;
          resolve();
        };
      });
      GPUQueue.prototype.onSubmittedWorkDone = function() {
        return Promise.all([done.call(this), gate]).then(() => undefined);
      };
    });
    await page.setViewportSize({width: 412, height: 844});
    await page.waitForFunction(previous =>
      globalThis.__FLINT_VILLA__.getTelemetry().presentation.backpressure >= previous + 6,
      stats.backpressure, {timeout: 6000});
    const blocked = await counts();
    assert.equal(blocked.frames - end.frames, 3, 'a blocked view was counted as a render');
    assert.equal(blocked.submit - end.submit, 3, 'producer exceeded the pending limit');
    await page.evaluate(() => globalThis.releaseQueue());
    await page.waitForFunction(previous =>
      globalThis.__FLINT_VILLA__.getTelemetry().presentation.lastIndex >= previous,
      stats.rendered + 3, {timeout: 6000});
    await idle();
    const recovered = await view();
    assert.equal(recovered.presentation.lastIndex, recovered.presentation.rendered - 1);
    assert.equal(recovered.frameCount, recovered.presentation.rendered + 9);
    console.log('PASS full queue, settled view retry and presentation after resize');
  }
  assert.deepEqual(errors,[]);
  console.log('PASS', initial.engine, initial.totalTris, 'triangles, idle, gallery, styles, plan, dusk, touch and guided walk');
} finally {
  await browser.close();
}
