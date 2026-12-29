// Run against a private, prepared Studio deployment. No capture data is committed.
// Supply the URL of a metric volume with an approved navigation manifest.
const { chromium } = require("playwright");
const assert = require("node:assert/strict");

async function verify(url) {
  const browser = await chromium.launch({
    executablePath: process.env.CHROME || undefined,
    headless: !process.env.DISPLAY,
    args: ["--ozone-platform=x11"],
  });
  try {
    const p = await browser.newPage({ viewport: { width: 1440, height: 900 } });
    const errors = [];
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("response", (r) => {
      if (r.status() >= 400) errors.push(r.status() + " " + r.url());
    });
    const ready = () =>
      p.waitForFunction(
        () =>
          document.body.dataset.travel === "Walk" &&
          document.getElementById("loading").hidden,
        null,
        { timeout: 180000 },
      );
    const state = () => p.locator("body").getAttribute("data-travel");
    await p.goto(url);
    await ready();
    assert.equal(await p.locator("#tools").isVisible(), false);
    assert.equal(await p.locator("#nodes button.active").count(), 0);
    assert.equal(await p.evaluate(() => document.pointerLockElement), null);
    assert.notEqual(
      await p.locator("#canvas").evaluate((c) => getComputedStyle(c).cursor),
      "none",
    );
    await p.keyboard.press("m");
    const label = () => p.locator("#radar").getAttribute("aria-label");
    const start = await label();
    await p.keyboard.down("w");
    await p.waitForFunction(
      (old) =>
        document.getElementById("radar").getAttribute("aria-label") !== old,
      start,
    );
    await p.keyboard.up("w");
    await p.keyboard.press("m");
    await p.keyboard.press("f");
    assert.equal(await state(), "Fly");
    await p.keyboard.press("f");
    assert.equal(await state(), "Walk");
    await p.keyboard.press("r");
    await p.selectOption("#displayMode", "Immersive");
    await p.waitForSelector("#generatedTag", { state: "visible" });
    await p.click("#moreKey");
    await p.uncheck("#generated");
    await p.waitForSelector("#generatedTag", { state: "hidden" });
    await p.check("#generated");
    await p.selectOption("#displayMode", "Survey");
    await p.frameLocator("#tourView").locator("#mapTools").waitFor();
    assert.equal(await p.locator("#generatedTag").isVisible(), false);
    await p.click("#closeTour");
    await p.selectOption("#flow", "Edit");
    assert.equal(await p.locator("#tools").isVisible(), true);
    await p.click("#enterWorld");
    await ready();
    await p.reload();
    await ready();
    assert.deepEqual(errors, []);
    console.log(
      "Walk, flight, generated content isolation, survey, editing and reload verified",
    );
  } finally {
    await browser.close();
  }
}
verify(process.argv[2]).catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
