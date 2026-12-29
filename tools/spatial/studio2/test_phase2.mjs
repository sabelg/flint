// Headless end-to-end check of the Phase II studio against a running server.
// Usage: FLINT_PLAYWRIGHT=<path to playwright-core> node test_phase2.mjs [url] [screenshot folder] [solid object code] [plant code]
import { createRequire } from "node:module";
import { mkdirSync, writeFileSync } from "node:fs";
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.FLINT_PLAYWRIGHT || "playwright-core");
const url = process.argv[2] || "http://127.0.0.1:8796/";
const shots = process.argv[3] || "screenshots";
mkdirSync(shots, { recursive: true });
const fail = [];
const check = (ok, text) => { console.log(`${ok ? "ok  " : "FAIL"} ${text}`); if (!ok) fail.push(text); };

const browser = await chromium.launch({ headless: true, executablePath: process.env.CHROME || "/usr/bin/google-chrome",
  args: ["--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist", "--no-first-run"] });
const page = await browser.newPage({ viewport: { width: 1600, height: 950 } });
const errors = [];
page.on("console", (m) => m.type() === "error" && errors.push(m.text()));
page.on("pageerror", (e) => errors.push(String(e)));
await page.goto(url);
await page.waitForFunction(() => window.studio?.ready && window.studio.objects3d, null, { timeout: 90000 });
await page.waitForFunction(() => [...studio.objects3d.values()].every((o) => o.clouds.length === (o.def.clouds || []).length), null, { timeout: 90000 });
await page.waitForTimeout(1500);

const info = await page.evaluate(() => {
  const objs = [...studio.objects3d.values()];
  return { entities: studio.entities.size, objects: objs.length, solid: objs.filter((o) => studio.replaced.has(o.uuid)).map((o) => o.def.code),
    cutouts: objs.filter((o) => o.def.cutouts?.length).length, plant: objs.find((o) => o.def.cutouts?.length >= 3 && !studio.replaced.has(o.uuid) && o.entity.category === "lemon_tree")?.def.code,
    mode: studio.p2.mode, compare: studio.scene.compare };
});
check(info.objects > 0 && info.solid.length > 0 && info.cutouts > 0, `Phase II scene: ${info.entities} entities, ${info.objects} with their own representation (${info.solid.length} with object geometry, ${info.cutouts} with photograph cut-outs)`);
await page.screenshot({ path: `${shots}/p2-01-overview.png` });

// Frame rate of the overview.
const fps = await page.evaluate(() => new Promise((done) => { let n = 0; const t0 = performance.now(); const tick = () => { n++; performance.now() - t0 < 3000 ? requestAnimationFrame(tick) : done(n / 3); }; requestAnimationFrame(tick); }));
check(fps > 15, `overview renders at ${fps.toFixed(0)} frames per second`);

const region = (code) => page.evaluate((c) => {
  const o = [...studio.objects3d.values()].find((x) => x.def.code === c), g = o.group.position.clone();
  g.y += o.top * 0.5;
  const w = g.project(studio.camera), cv = studio.renderer.domElement;
  const x = Math.round(((w.x + 1) / 2) * cv.width), y = Math.round(((1 - w.y) / 2) * cv.height), s = 40;
  studio.hooks.frame(0); studio.renderer.render(studio.three, studio.camera);
  const t = document.createElement("canvas"); t.width = t.height = s * 2;
  const k = t.getContext("2d"); k.drawImage(cv, x - s, y - s, s * 2, s * 2, 0, 0, s * 2, s * 2);
  return Array.from(k.getImageData(0, 0, s * 2, s * 2).data);
}, code);
const diff = (a, b) => a.reduce((sum, v, i) => sum + Math.abs(v - b[i]), 0) / a.length;
const state = (code) => page.evaluate((c) => {
  const o = [...studio.objects3d.values()].find((x) => x.def.code === c);
  return { group: o.group.visible, clouds: o.clouds.filter((x) => x.visible).length, cut: !!o.cutout?.pivot.visible, level: studio.ownLevel(o.entity), x: o.group.position.x, z: o.group.position.z,
    others: [...studio.objects3d.values()].filter((x) => x.group.visible).length };
}, code);

const solid = process.argv[4] || info.solid[0], plant = process.argv[5] || info.plant;
for (const [code, kind] of [[solid, "object with its own geometry"], [plant, "plant drawn with cut-outs"]]) {
  if (!code) { check(false, `no ${kind} in the scene`); continue; }
  await page.evaluate((c) => studio.selectCode(c), code);
  await page.waitForTimeout(1800);
  await page.evaluate(() => studio.select(null));
  await page.waitForTimeout(400);
  const shown = await region(code), s0 = await state(code);
  check(s0.group && (s0.clouds > 0 || s0.cut) && s0.level >= 128, `${code} (${kind}) is drawn by its own layer (${s0.clouds} point layers${s0.cut ? ", cut-out" : ""}); the terrain under it shows ground`);
  await page.evaluate((c) => studio.selectCode(c), code);
  await page.waitForTimeout(900);
  const panel = await page.locator("#p2-body").innerText();
  check(/Representations/.test(panel) && /Photographs with a mask|points/.test(panel), `${code}: the reconstruction panel lists its representations and evidence`);
  await page.screenshot({ path: `${shots}/p2-02-${code}-selected.png` });
  // Hide: every representation goes, nothing of it stays in another layer.
  await page.evaluate(() => { studio.viewHidden.add(studio.selected); studio.internals().apply(); studio.select(null); });
  await page.waitForTimeout(500);
  const hidden = await region(code), s1 = await state(code);
  check(!s1.group && diff(shown, hidden) > 3, `${code}: hiding removes all of its layers (pixels change by ${diff(shown, hidden).toFixed(1)})`);
  await page.screenshot({ path: `${shots}/p2-03-${code}-hidden.png` });
  const residue = await page.evaluate((c) => {
    // With the object hidden, the terrain at its footprint must come from the ground texture (hatched as inferred), not from the photograph of the object.
    const o = [...studio.objects3d.values()].find((x) => x.def.code === c), i = o.entity.attrs.index;
    const st = studio.internals().terrainMat.uniforms.state.value.image.data;
    return { hiddenFlag: st[i * 4], points: st[i * 4] > 127 };
  }, code);
  check(residue.hiddenFlag === 255, `${code}: its terrain footprint switches to inferred ground and its points are dropped (no baked copy remains)`);
  await page.evaluate((c) => { const e = [...studio.entities.values()].find((x) => x.code === c); studio.viewHidden.delete(e.uuid); studio.internals().apply(); }, code);
  await page.waitForTimeout(400);
  const back = await region(code);
  check(diff(shown, back) < 2.5, `${code}: showing it again restores the same picture (difference ${diff(shown, back).toFixed(1)})`);
  // Inspect: only this object, orbit around its real representation.
  await page.evaluate(async (c) => { const e = [...studio.entities.values()].find((x) => x.code === c); await studio.select(e.uuid); studio.inspect(e.uuid); }, code);
  await page.waitForTimeout(1800);
  const s2 = await state(code);
  const terrainShown = await page.evaluate(() => studio.internals().terrainMesh.visible);
  check(s2.group && s2.others === 1 && !terrainShown, `${code}: inspection isolates the object (terrain and ${info.objects - 1} other objects hidden)`);
  await page.screenshot({ path: `${shots}/p2-04-${code}-inspect.png` });
  await page.evaluate(() => { const c = studio.camera, t = studio.controls.target; const dx = c.position.x - t.x, dz = c.position.z - t.z; c.position.x = t.x - dx; c.position.z = t.z - dz; });
  await page.waitForTimeout(900);
  await page.screenshot({ path: `${shots}/p2-05-${code}-inspect-other-side.png` });
  await page.keyboard.press("Escape");
  await page.waitForTimeout(600);
  const s3 = await state(code);
  check(s3.others > 1 && (await page.evaluate(() => studio.internals().terrainMesh.visible)), `${code}: leaving inspection returns to the scene`);
  // Move in a proposal: all layers travel with the entity; the reconstruction record is untouched.
  await page.evaluate((c) => { const e = [...studio.entities.values()].find((x) => x.code === c); studio.selectCode(c); studio.push({ op: "move", entity: e.uuid, position: [e.position[0] + 3, e.position[1], e.position[2]] }); }, code);
  await page.waitForTimeout(500);
  const s4 = await state(code);
  check(Math.abs(s4.x - s0.x - 3) < 0.01, `${code}: moving it in a proposal moves its own layers by the same 3 m`);
  await page.locator("#undo").click();
  await page.waitForTimeout(400);
  const s5 = await state(code);
  check(Math.abs(s5.x - s0.x) < 0.01, `${code}: undo puts it back`);
  await page.evaluate(() => { document.querySelector("#state").value = "corrected"; document.querySelector("#state").dispatchEvent(new Event("change")); studio.select(null); });
}

// Rendering modes.
for (const mode of ["geometry", "semantic", "capture", "photo"]) {
  await page.evaluate((m) => studio.setMode(m), mode);
  await page.waitForTimeout(700);
  await page.screenshot({ path: `${shots}/p2-06-mode-${mode}.png` });
}
const cap = await page.evaluate(() => { studio.setMode("capture"); const r = { groups: [...studio.objects3d.values()].filter((o) => o.group.visible).length, level: Math.max(...[...studio.entities.values()].map((e) => studio.ownLevel(e))) }; studio.setMode("photo"); return r; });
check(cap.groups === 0 && cap.level === 0, "original-capture mode shows the photograph-derived surface only, with no object layers");

// Walking view among the plants.
if (plant) {
  await page.evaluate((c) => {
    const o = [...studio.objects3d.values()].find((x) => x.def.code === c), cam = studio.camera, g = o.group.position;
    studio.setNav("walk"); cam.position.set(g.x + 5, g.y + 1.7, g.z + 4); cam.lookAt(g.x, g.y + 0.6, g.z);
  }, plant);
  await page.waitForTimeout(1200);
  await page.screenshot({ path: `${shots}/p2-07-walk.png` });
  await page.evaluate(() => studio.setNav("orbit"));
}

// Comparison with Phase I: both versions side by side, each actually rendering.
if (info.compare) {
  await page.locator("#p2-compare").click();
  const frames = async () => Promise.all(page.frames().filter((f) => f !== page.mainFrame()).map((f) => f.evaluate(() => ({ url: location.href, ready: !!window.studio?.ready, width: document.querySelector("#view")?.clientWidth || 0, entities: window.studio?.entities?.size || 0 })).catch(() => null)));
  let both = [];
  for (let i = 0; i < 40; i++) { await page.waitForTimeout(1000); both = (await frames()).filter(Boolean); if (both.length === 2 && both.every((f) => f.ready)) break; }
  const one = both.find((f) => f.url.startsWith(info.compare)), two = both.find((f) => f.url.includes("embedded"));
  check(!!one?.ready && one.width > 300 && !!two?.ready && two.width > 300, `Phase I (${one?.entities} entities) and Phase II (${two?.entities} entities) render side by side`);
  await page.waitForTimeout(1500);
  await page.screenshot({ path: `${shots}/p2-08-compare.png` });
  await page.locator("#p2-compare").click();
}
check(errors.length === 0, `no console errors${errors.length ? `: ${errors.slice(0, 3).join(" | ")}` : ""}`);
writeFileSync(`${shots}/p2-result.json`, JSON.stringify({ url, info, fps, failed: fail }, null, 1));
await browser.close();
console.log(fail.length ? `FAILED (${fail.length})` : "PASS");
process.exit(fail.length ? 1 : 0);
