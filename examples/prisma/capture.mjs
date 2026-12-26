// Optional browser automation for the native CLI. The viewer is the same
// self-contained application used interactively. No Node rendering path.
import { createRequire } from 'node:module';
import { pathToFileURL } from 'node:url';
import { join } from 'node:path';
const { chromium } = createRequire(import.meta.url)('playwright');
const [dir, total, progressive] = process.argv.slice(2);
const last = Number(total);
const browser = await chromium.launch({
  executablePath: process.env.CHROME || undefined,
  headless: !process.env.DISPLAY && !process.env.WAYLAND_DISPLAY,
  args: ['--enable-features=Vulkan','--window-position=-1900,-1200',
         '--disable-backgrounding-occluded-windows','--disable-renderer-backgrounding']
});
try {
  const page = await browser.newPage({acceptDownloads:true});
  page.on('pageerror', error => console.error(error.message));
  const wanted = new Set([last]);
  if (progressive === '1') for (const n of [1,4,16,64]) if (n < last) wanted.add(n);
  await page.exposeFunction('onPrismaFrame', async count => {
    if (!wanted.has(count)) return;
    const [download] = await Promise.all([page.waitForEvent('download'),page.click('#save')]);
    await download.saveAs(join(dir, String(count)+'.png'));
    wanted.delete(count);
  });
  await page.goto(pathToFileURL(join(dir,'scene.html')).href);
  await page.waitForFunction(() => document.body.dataset.state === 'ready' ||
    document.body.dataset.state === 'error' || document.body.dataset.adapter === 'software',
    null, {timeout:600000});
  if (await page.locator('body').getAttribute('data-adapter') === 'software')
    throw Error('Hardware WebGPU required for offline capture');
  if (wanted.size) throw Error(await page.locator('#problem').textContent() || 'Missing sample checkpoint');
} finally {
  await browser.close();
}
