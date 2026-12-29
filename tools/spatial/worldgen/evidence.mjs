// Screenshots of the generated twin and of the Reality Scan viewer from the same camera positions.
//   node evidence.mjs <twin url> <scan url or -> <views.json> <out folder> [playwright-core path] [chrome path]
// views.json: [{"name": "...", "centre": [east, north, elevation], "direction": [de, dn, dz]}] in the site frame,
// the form in which the entity database stores the pose of each photograph. "above" instead of an elevation in
// "centre" places the camera that many metres above the ground: {"centre": [e, n], "above": 1.6, "look": [e, n], "look_above": 1.0}.
import { createRequire } from "node:module";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
const require = createRequire(import.meta.url);
const [twinUrl, scanUrl, viewsPath, out, pw = "playwright-core", chrome = "/usr/bin/google-chrome"] = process.argv.slice(2);
const { chromium } = require(pw);
const views = JSON.parse(readFileSync(viewsPath, "utf8"));
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ headless: true, executablePath: chrome, args: ["--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist", "--no-first-run"] });
const report = { views: [] };

const twin = await browser.newPage({ viewport: { width: 1600, height: 900 } });
await twin.goto(twinUrl);
await twin.waitForFunction("window.twinApi && twinApi.records.length > 0", null, { timeout: 60000 });
await twin.waitForTimeout(5000);
await twin.evaluate("twinApi.clean(true)");
for (const v of views) {
  // A photograph's lens is narrower than the page's camera: its view is rendered larger and cropped afterwards.
  await twin.setViewportSize(v.photo ? { width: 3200, height: 1800 } : { width: 1600, height: 900 });
  const pose = await twin.evaluate(`twinApi.pose(${JSON.stringify(v)})`);
  await twin.waitForTimeout(v.photo ? 3000 : 1500);
  await twin.screenshot({ path: `${out}/${v.name}-twin.png` });
  report.views.push({ name: v.name, ...pose, fps: await twin.evaluate("twinApi.fps()") });
}
await twin.close();

if (scanUrl && scanUrl !== "-") {
  const scan = await browser.newPage({ viewport: { width: 1600, height: 900 } });
  await scan.goto(scanUrl);
  await scan.waitForFunction("window.studio && studio.ready", null, { timeout: 120000 });
  await scan.waitForTimeout(6000);
  // The viewer's panels are folded away so its canvas fills the window like the twin's.
  await scan.addStyleTag({ content: "body>*:not(canvas):not(#view):not(main){} #left,#right,aside,header,.panel,.toolbar,#topbar,#status{display:none!important} canvas{position:fixed!important;inset:0!important;width:100vw!important;height:100vh!important;z-index:5}" });
  for (const v of report.views) {
    await scan.evaluate(({ eye, target }) => {
      const S = window.studio, c = S.camera;
      const size = S.renderer.domElement;
      S.renderer.setSize(window.innerWidth, window.innerHeight, false);
      c.aspect = window.innerWidth / window.innerHeight; c.fov = 62; c.updateProjectionMatrix();
      c.position.copy(S.world(eye[0], eye[1], eye[2]));
      S.controls.target.copy(S.world(target[0], target[1], target[2]));
      S.controls.update();
      void size;
    }, v);
    await scan.waitForTimeout(2500);
    await scan.screenshot({ path: `${out}/${v.name}-scan.png` });
  }
  await scan.close();
}
writeFileSync(`${out}/views.json`, JSON.stringify(report, null, 1));
await browser.close();
console.log(`${report.views.length} views written to ${out}`);
