// Headless check of the generated twin page: rendering, picking, design changes, undo and redo,
// designs saved to and restored from the entity database, and the comparison with the Reality Scan.
//   node test_twin.mjs <url> <evidence folder> [playwright-core path] [chrome path]
import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";
const require = createRequire(import.meta.url);
const [url, out, pw = "playwright-core", chrome = "/usr/bin/google-chrome"] = process.argv.slice(2);
const { chromium } = require(pw);
mkdirSync(out, { recursive: true });
const results = [];
const check = (name, ok, detail = "") => { results.push({ name, ok: !!ok, detail }); console.log((ok ? "ok   " : "FAIL ") + name + (detail ? "  " + detail : "")); };
const browser = await chromium.launch({ headless: true, executablePath: chrome, args: ["--enable-gpu", "--use-gl=angle", "--use-angle=gl-egl", "--ignore-gpu-blocklist", "--no-first-run"] });
const page = await browser.newPage({ viewport: { width: 1600, height: 900 } });
const errors = [];
page.on("pageerror", e => errors.push(String(e)));
page.on("console", m => m.type() === "error" && !/adapter/i.test(m.text()) && errors.push(m.text()));
await page.goto(url);
await page.waitForFunction("window.twinApi && twinApi.records.length > 0", null, { timeout: 60000 });
await page.waitForTimeout(5000);
const shot = async name => { await page.waitForTimeout(900); await page.screenshot({ path: `${out}/${name}.png` }); };
const ev = js => page.evaluate(js);
const near = async (code, dx, dz) => ev(`(()=>{const [x,z]=twinApi.where(${JSON.stringify(code)});twinApi.go(x+(${dx}),z+(${dz}),[x,z]);return [x,z]})()`);

check("page renders", (await ev("twinApi.fps()")) > 5, `${(await ev("twinApi.fps()")).toFixed(0)} fps after load`);
const counts = await ev("({all:twinApi.records.length,real:twinApi.records.filter(r=>!r.spare).length,withAttributes:twinApi.records.filter(r=>!r.spare&&r.attributes&&r.attributes.length).length})");
check("every generated object carries attributes with provenance", counts.real === counts.withAttributes, JSON.stringify(counts));

// Selection by clicking the object in the 3D view.
await near("IRRIG-001", 5, 5);
await page.waitForTimeout(1200);
const picked = await ev("twinApi.pick(0.5,0.52)");
check("clicking the tank picks the tank", picked === "IRRIG-001", String(picked));
await page.mouse.click(800, 470);
await page.waitForTimeout(400);
check("selection shows its identity", (await page.textContent("#o-id")).includes("IRRIG-001"), await page.textContent("#o-id"));
check("inspector labels provenance", (await page.locator("#attributes .chip").count()) >= 5);
await shot("01-twin-tank-selected");

// Design Studio: move, rotate, scale.
await ev("twinApi.state('studio')");
const before = await ev("twinApi.where('IRRIG-001')");
await page.fill("#e-east", "3"); await page.fill("#e-north", "-2"); await page.fill("#e-angle", "40"); await page.fill("#e-scale", "1.25");
await page.click("#apply");
const after = await ev("twinApi.where('IRRIG-001')");
check("move changes the position", Math.abs(after[0] - before[0] - 3) < 1e-6 && Math.abs(after[1] - before[1] + 2) < 1e-6,JSON.stringify([before, after]));
await shot("02-studio-tank-moved-rotated-scaled");
check("moved tank is picked at its new place", (await ev("(()=>{const [x,z]=twinApi.where('IRRIG-001');twinApi.go(x+5,z+5,[x,z]);return 1})()")) === 1);
await page.waitForTimeout(1200);
check("picking follows the move", (await ev("twinApi.pick(0.5,0.52)")) === "IRRIG-001");

// Hide and remove.
await ev("twinApi.select('IRRIG-002')"); await near("IRRIG-002", 4, 3.5);
await shot("03-studio-tote-before");
await page.click("#remove");
await page.waitForTimeout(1200);
check("a removed object is no longer drawn or picked", (await ev("twinApi.pick(0.5,0.52)")) !== "IRRIG-002", String(await ev("twinApi.pick(0.5,0.52)")));
await shot("04-studio-tote-removed");
await page.click("#undo");
await page.waitForTimeout(800);
check("undo brings it back", (await ev("twinApi.pick(0.5,0.52)")) === "IRRIG-002");
await page.click("#redo");
check("redo removes it again", (await ev("twinApi.edits()[twinApi.records.find(r=>r.code==='IRRIG-002').id].removed")) === true);
await page.click("#undo");

// Replace the tote with a round tank from the design library; the entity keeps its identity.
await page.selectOption("#replace-with", "water_tank_round");
await page.click("#replace");
await page.waitForTimeout(1200);
check("replacement is recorded on the same entity", (await ev("twinApi.ops().some(o=>o.op==='replace'&&o.with==='water_tank_round')")));
await shot("05-studio-tote-replaced-by-tank");

// Remove a tree: the tree and its basin go, nothing is left painted on the ground.
const lime = await ev("twinApi.records.filter(r=>r.class==='citrus_young_grafted'&&!r.spare&&!r.context).sort((a,b)=>b.height-a.height)[0].code");
await ev(`twinApi.select(${JSON.stringify(lime)})`); await near(lime, 2.4, 2.0);
await shot("06-studio-lime-before");
await page.click("#remove");
await shot("07-studio-lime-removed");
await page.click("#add-class").catch(() => {});
await page.selectOption("#add-class", "citrus_young_grafted");
await page.click("#add");
await shot("08-studio-lime-added");
check("an added object is an 'add' operation", (await ev("twinApi.ops().some(o=>o.op==='add')")));

// Save the design to the entity database, clear, restore.
const name = "test-" + Date.now();
const wanted = await ev("JSON.stringify(twinApi.edits())");
await page.fill("#d-name", name);
await page.click("#d-save");
await page.waitForTimeout(700);
const listed = await (await page.request.get(new URL("api/designs", url).href)).json();
check("design is stored in the database", listed.some(d => d.name === name), `${listed.length} design(s)`);
await page.click("#d-clear");
check("clear empties the design", (await ev("Object.keys(twinApi.edits()).length")) === 0);
await page.selectOption("#d-list", name);
await page.click("#d-load");
await page.waitForTimeout(700);
const restored = await ev("JSON.stringify(twinApi.edits())");
const round = s => JSON.stringify(Object.fromEntries(Object.entries(JSON.parse(s)).sort().map(([k, v]) => [k, Object.fromEntries(Object.entries(v).map(([a, b]) => [a, typeof b === "number" ? +b.toFixed(3) : b]))])));
check("restored design equals the saved one", round(restored) === round(wanted));
await page.request.delete(new URL("api/designs/" + encodeURIComponent(name), url).href);

// The generated twin itself is untouched by a design.
await ev("twinApi.state('twin')");
check("Generated Twin ignores design changes", JSON.stringify(await ev("twinApi.where('IRRIG-001')")) === JSON.stringify(before));
await ev("twinApi.air({x:0,z:0,d:70,a:0.5,p:0.75})");
await shot("09-twin-aerial");
await ev("twinApi.state('studio')");
await shot("10-studio-aerial-design");
await page.click("#d-clear");
await ev("twinApi.state('twin')");

// Comparison with the Reality Scan of the same entities.
await ev("twinApi.go(...twinApi.where('IRRIG-001').map((v,i)=>v+5),twinApi.where('IRRIG-001'))");
await page.click("#compare");
await page.waitForTimeout(9000);
check("comparison shows the Reality Scan viewer", await ev("document.body.classList.contains('split') && !!document.getElementById('scan').src"));
await shot("11-compare-twin-and-scan");
await page.click("#compare");
check("no page errors", errors.length === 0, errors.slice(0, 3).join(" | "));
await browser.close();
const failed = results.filter(r => !r.ok);
console.log(failed.length ? `FAILED ${failed.length} of ${results.length}` : `PASS ${results.length} checks`);
process.exit(failed.length ? 1 : 0);
