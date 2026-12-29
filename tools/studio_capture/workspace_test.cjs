// Run only against an isolated workspace. This creates immutable test versions.
const { chromium } = require("playwright");
const assert = require("node:assert/strict"),
  fs = require("node:fs"),
  path = require("node:path");
const folder = process.argv[2];
const base = "http://127.0.0.1:8765/";
const save = (name) => path.join(folder, name);
(async () => {
  const browser = await chromium.launch({
    headless: !process.env.DISPLAY,
    executablePath: process.env.CHROME || "/usr/bin/google-chrome",
    args: [
      "--ozone-platform=x11",
      "--ignore-gpu-blocklist",
      "--window-position=-4100,-2200",
      "--disable-backgrounding-occluded-windows",
      "--disable-background-timer-throttling",
    ],
  });
  try {
    for (const [width, height, dpr] of [
      [1440, 900, 1],
      [1440, 900, 2],
      [1280, 800, 1],
    ]) {
      const p = await browser.newPage({
        viewport: { width, height },
        deviceScaleFactor: dpr,
      });
      const errors = [];
      p.setDefaultTimeout(12000);
      p.on("pageerror", (e) => {
        errors.push(e.message);
        console.log("Page error", e.message);
      });
      const wait = (ms) => p.waitForTimeout(ms);
      const snap = async (name) => {
        await wait(260);
        await p.screenshot({ path: save(name + ".png") });
      };
      const size = () =>
        p
          .locator("#canvas")
          .evaluate((c) => [
            c.width,
            c.height,
            c.clientWidth,
            c.clientHeight,
            devicePixelRatio,
          ]);
      const ready = async () => {
        await p.waitForSelector("#loading", {
          state: "hidden",
          timeout: 30000,
        });
        await wait(380);
      };
      await p.goto(base);
      await ready();
      let [w, h, cw, ch, d] = await size();
      assert.equal(w, cw * d);
      assert.equal(h, ch * d);
      console.log("Canvas", width, height, ...(await size()));
      await snap("workspace-" + width + "-" + dpr);
      const box = await p.locator("#canvas").boundingBox(),
        cx = box.x + box.width * 0.5,
        cy = box.y + box.height * 0.5;
      await p.mouse.click(cx, cy);
      await wait(180);
      assert.equal((await p.locator("#properties input").count()) > 1, true);
      console.log(
        "Picked",
        await p.locator("#properties input").first().inputValue(),
      );
      await p.click("#focus");
      await wait(200);
      assert.ok((await size())[2] >= width - 2);
      await p.click("#focus");
      await p.setViewportSize({ width: width - 60, height: height - 35 });
      await wait(200);
      assert.equal((await size())[0], (await size())[2] * dpr);
      await p.setViewportSize({ width, height });
      if (width !== 1440 || dpr !== 1) {
        assert.deepEqual(errors, []);
        await p.close();
        continue;
      }
      for (const [name, dx, dy] of [
        ["left", 32, 0],
        ["right", -32, 0],
        ["bottom", 0, -36],
      ]) {
        const grip = p.locator("#" + name + "Grip"),
          b = await grip.boundingBox(),
          x = b.x + b.width / 2,
          y = b.y + Math.min(18, b.height / 2);
        await p.mouse.move(x, y);
        await p.mouse.down();
        await p.mouse.move(x + dx, y + dy, { steps: 6 });
        await p.mouse.up();
        const a = await grip.boundingBox();
        assert.ok(
          Math.abs(a.x - b.x) + Math.abs(a.y - b.y) > 16,
          name + " resize",
        );
        await p.click("#" + name);
        assert.equal(await grip.isVisible(), false);
        await p.click("#" + name);
      }
      const first = p.locator("#nodes button").first(),
        second = p.locator("#nodes button").nth(1);
      await first.click();
      await second.click({ modifiers: ["Shift"] });
      assert.equal(await p.locator("#nodes .active").count(), 2);
      await first.click();
      await p.click("#duplicate");
      const xinput = p.getByLabel("Position x", { exact: true });
      await xinput.fill("1.25");
      await xinput.press("Enter");
      await p.click("#undo");
      assert.notEqual(await xinput.inputValue(), "1.25");
      await p.click("#redo");
      assert.equal(await xinput.inputValue(), "1.25");
      await p.getByLabel("Rotation ° y", { exact: true }).fill("12");
      await p.getByLabel("Rotation ° y", { exact: true }).press("Enter");
      await p.getByLabel("Scale z", { exact: true }).fill("0.8");
      await p.getByLabel("Scale z", { exact: true }).press("Enter");
      await p.selectOption("#coords", "Local");
      await p.click("#snap");
      await p
        .locator("#properties input[type=range]")
        .first()
        .press("ArrowLeft");
      await p.click("#save");
      await p.waitForFunction(() =>
        document.getElementById("status").innerText.startsWith("Saved"),
      );
      const key = (await p.locator("#status").innerText()).split(" ")[1];
      const state = await (await p.request.get(base + "designs/" + key)).json();
      assert.ok(
        state.nodes.some((o) => o.copy && o.p[0] === 1.25 && o.s[2] === 0.8),
      );
      await p.reload();
      await ready();
      await p.click("[data-panel=saved]");
      await p.locator("#saved button").first().click();
      await ready();
      await p
        .locator("#nodes button")
        .filter({ hasText: "Brick copy" })
        .click();
      assert.equal(await xinput.inputValue(), "1.25");
      console.log(
        "Save, reload, multi-selection, transforms and history passed",
      );
      await snap("restored");
      for (const c of [
        "Top",
        "Front",
        "Side",
        "Isometric",
        "Orthographic",
        "Perspective",
      ]) {
        await p.selectOption("#camera", c);
        await wait(110);
      }
      await p.keyboard.press("Escape");
      await p.click("#fly");
      await p.keyboard.down("w");
      await wait(300);
      await p.keyboard.up("w");
      await p.keyboard.press("Escape");
      assert.equal(
        await p.locator("#fly").getAttribute("aria-pressed"),
        "false",
      );
      await p.mouse.click(cx, cy, { button: "right" });
      await p.locator("dialog[open]").waitFor();
      await p.click("#frameAll");
      await p.mouse.move(cx, cy);
      await p.mouse.wheel(0, -60);
      await p.mouse.down();
      await p.mouse.move(cx + 105, cy + 45, { steps: 10 });
      await p.mouse.up();
      await p.selectOption("#space", "Rendering");
      await p.selectOption("#resolution", "4K");
      const dl = p.waitForEvent("download");
      await p.click("#render");
      await (await dl).saveAs(save("render.png"));
      const png = fs.readFileSync(save("render.png"));
      assert.equal(png.readUInt32BE(16), 3840);
      assert.equal(png.readUInt32BE(20), 2160);
      await p.selectOption("#space", "Edit");
      await p.click("[data-asset=van]");
      await ready();
      const glb = p.waitForEvent("download");
      await p.click("#export");
      await (await glb).saveAs(save("export.glb"));
      assert.equal(
        fs.readFileSync(save("export.glb")).toString("ascii", 0, 4),
        "glTF",
      );
      await p.click("#capture");
      await snap("capture");
      assert.ok(await p.locator("#choose").isVisible());
      assert.deepEqual(errors, []);
      console.log(
        "Pan, camera changes, context, fly, PNG and GLB checks finished",
      );
      await p.close();
    }
  } finally {
    await browser.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
