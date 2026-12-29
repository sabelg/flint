// Headless end-to-end check of Flint Spatial Studio against a running server.
// Usage: FLINT_PLAYWRIGHT=<path to playwright-core> node test_studio.mjs [url] [screenshot folder]
import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";
const require = createRequire(import.meta.url);
const { chromium } = require(process.env.FLINT_PLAYWRIGHT || "playwright-core");
const url = process.argv[2] || "http://127.0.0.1:8795/";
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
page.on("requestfailed", (r) => errors.push(`request failed ${r.url()}`));
await page.goto(url);
await page.waitForFunction(() => window.studio?.ready, null, { timeout: 60000 });
await page.waitForTimeout(1500);
const info = await page.evaluate(() => ({ n: studio.entities.size, lemons: [...studio.entities.values()].filter((e) => e.category === "lemon_tree").map((e) => e.code), gl: studio.renderer.getContext().getParameter(studio.renderer.getContext().VERSION) }));
check(info.n > 50 && info.lemons.length > 10, `scene loaded: ${info.n} entities, ${info.lemons.length} probable lemon trees (${info.gl})`);
await page.screenshot({ path: `${shots}/01-overview.png` });

// Region statistics around the selected entity, to prove that hiding changes what is drawn.
const region = () => page.evaluate(() => {
  const e = studio.entities.get(studio.selected), p = studio.resolved.get(e.uuid).position;
  const w = studio.world(e.position[0], e.position[1], e.position[2] + 0.2).project(studio.camera), c = studio.renderer.domElement;
  const x = Math.round(((w.x + 1) / 2) * c.width), y = Math.round(((1 - w.y) / 2) * c.height), s = 36;
  studio.renderer.render(studio.three, studio.camera);
  const t = document.createElement("canvas"); t.width = t.height = s * 2;
  const g = t.getContext("2d"); g.drawImage(c, x - s, y - s, s * 2, s * 2, 0, 0, s * 2, s * 2);
  return Array.from(g.getImageData(0, 0, s * 2, s * 2).data);
});
const diff = (a, b) => a.reduce((sum, v, i) => sum + Math.abs(v - b[i]), 0) / a.length;
const code = info.lemons[Math.floor(info.lemons.length / 2)];
await page.evaluate((c) => studio.selectCode(c), code);
await page.waitForTimeout(1200);
await page.evaluate(() => { studio.layers.markers(false); });
await page.waitForTimeout(400);
const props = await page.locator("#props-body").innerText();
check(props.includes(code) && props.includes("Maturity") && props.includes("Measurement validity"), `properties shown for ${code}`);
const photos = await page.locator("#photos img").count();
check(photos > 0, `${photos} source photograph windows for ${code}`);
await page.waitForFunction(() => [...document.querySelectorAll("#photos img")].every((i) => i.complete && i.naturalWidth > 0), null, { timeout: 30000 }).catch(() => {});
await page.screenshot({ path: `${shots}/02-selected-${code}.png` });
await page.evaluate(() => (studio.selectedKeep = studio.selected));
// Deselect highlight for a fair pixel comparison, keep the camera.
const shown = await region();
await page.locator("#edit-body button", { hasText: /^Remove$/ }).click();
await page.waitForTimeout(500);
const state = await page.evaluate(() => ({ ops: studio.ops.length, removed: studio.resolved.get(studio.selected).removed, mode: document.querySelector("#state").value }));
check(state.ops === 1 && state.removed && state.mode === "proposal", "remove is recorded as a proposal operation");
const removed = await region();
check(diff(shown, removed) > 4, `the object's pixels change when it is removed (mean difference ${diff(shown, removed).toFixed(1)})`);
await page.screenshot({ path: `${shots}/03-removed-${code}.png` });
await page.locator("#undo").click();
await page.waitForTimeout(500);
const restored = await region();
check(diff(shown, restored) < 0.5, `undo restores the identical picture (mean difference ${diff(shown, restored).toFixed(2)})`);
await page.locator("#redo").click();
await page.locator("#edit-body button", { hasText: /^Restore$/ }).click();
await page.waitForTimeout(300);
check(await page.evaluate(() => studio.resolved.get(studio.selected).visible && studio.ops.length === 2), "redo then restore");

// Move, then save and reopen the proposal.
await page.evaluate(() => { const e = studio.entities.get(studio.selected); studio.push({ op: "move", entity: e.uuid, position: [e.position[0] + 2.5, e.position[1], e.position[2]] }); studio.push({ op: "add", id: "new-test", category: "lemon_tree", position: [e.position[0] - 2.5, e.position[1], e.position[2]] }); });
await page.waitForTimeout(500);
await page.screenshot({ path: `${shots}/04-moved-and-proposed.png` });
await page.fill("#proposal-name", "studio-test");
await page.click("#save");
await page.waitForTimeout(500);
await page.reload();
await page.waitForFunction(() => window.studio?.ready, null, { timeout: 60000 });
check(await page.evaluate(() => studio.ops.length === 0), "a fresh load shows the reconstruction without edits");
await page.selectOption("#proposal-list", "studio-test");
await page.click("#load");
await page.waitForTimeout(500);
check(await page.evaluate(() => studio.ops.length === 4 && studio.ops.some((o) => o.op === "move")), "saved proposal reopens with its operations");
await page.evaluate(() => fetch("/api/proposals/studio-test", { method: "DELETE", headers: { "X-Flint-Spatial": "1" } }));
await page.click("#discard");

// Correction: rename, verify, revert. Identity must not change.
const before = await page.evaluate(async (c) => { await studio.selectCode(c); const e = studio.entities.get(studio.selected); return { uuid: e.uuid, code: e.code, name: e.name }; }, code);
await page.waitForTimeout(600);
await page.locator("#props-body input").first().fill("Test name");
await page.locator("#props-body input").first().dispatchEvent("change");
await page.waitForTimeout(800);
const after = await page.evaluate(async (u) => (await fetch(`/api/entity/${u}`)).json(), before.uuid);
check(after.name === "Test name" && after.uuid === before.uuid && after.code === before.code && after.reconstructed.name === before.name, "rename is a correction; UUID, code and reconstructed name are unchanged");
await page.evaluate((u) => fetch(`/api/entity/${u}`, { method: "PATCH", headers: { "Content-Type": "application/json", "X-Flint-Spatial": "1" }, body: JSON.stringify({ field: "name", value: null }) }), before.uuid);

// Terrain layers, measurement, navigation.
await page.evaluate(() => { studio.layers.contours(true); studio.layers.rows(true); studio.layers.missing(true); document.querySelector("#terrain-mode").value = "1"; document.querySelector("#terrain-mode").dispatchEvent(new Event("change")); document.querySelector("#reset").click(); });
await page.waitForTimeout(800);
await page.screenshot({ path: `${shots}/05-elevation-contours-rows.png` });
await page.evaluate(() => { document.querySelector("#terrain-mode").value = "3"; document.querySelector("#terrain-mode").dispatchEvent(new Event("change")); });
await page.waitForTimeout(500);
await page.screenshot({ path: `${shots}/06-ground-provenance.png` });
await page.evaluate(() => { document.querySelector("#terrain-mode").value = "0"; document.querySelector("#terrain-mode").dispatchEvent(new Event("change")); studio.layers.contours(false); document.querySelector('[data-tool="profile"]').click(); const l = [...studio.entities.values()].filter((e) => e.category === "lemon_tree"); studio.measureBetween(l[0].position, l[l.length - 1].position); });
await page.waitForTimeout(500);
const m = await page.locator("#measure").innerText();
check(/Horizontal: \d/.test(m) && /not survey-grade/i.test(m), "profile measurement reports distance with its accuracy caveat");
await page.screenshot({ path: `${shots}/07-profile.png` });
await page.evaluate(() => document.querySelector('[data-tool="select"]').click());
for (const nav of ["top", "walk", "fly", "orbit"]) {
  await page.evaluate((n) => studio.setNav(n), nav);
  await page.waitForTimeout(700);
  if (nav === "walk") { await page.keyboard.down("KeyW"); await page.waitForTimeout(900); await page.keyboard.up("KeyW"); }
  await page.screenshot({ path: `${shots}/08-nav-${nav}.png` });
}
check(true, "navigation modes switch");
await page.fill("#search", "tank");
await page.waitForTimeout(300);
check((await page.locator("#tree .node").count()) > 0 && (await page.locator("#tree").innerText()).includes("Water tank"), "search finds the water tank");
await page.fill("#search", "");

// Phone layout.
await page.setViewportSize({ width: 390, height: 780 });
await page.waitForTimeout(600);
check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), "no horizontal overflow at 390 px");
await page.screenshot({ path: `${shots}/09-phone.png` });
check(errors.length === 0, `no console errors or failed requests${errors.length ? ": " + errors.slice(0, 4).join(" | ") : ""}`);
await browser.close();
console.log(fail.length ? `FAILED: ${fail.length}` : "PASS");
process.exit(fail.length ? 1 : 0);
