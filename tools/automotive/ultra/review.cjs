// Browser regression and real interaction recording. No edits or server uploads.
const { chromium } = require("playwright"),
  assert = require("node:assert/strict");
const url = process.env.STUDIO_URL || "http://127.0.0.1:8766/?project=tacoma";
const out = process.env.REVIEW_DIR || ".";
const errors = [];
(async () => {
  const b = await chromium.launch({
    headless: false,
    executablePath: process.env.CHROME,
    args: [
      "--ozone-platform=x11",
      "--window-position=-4100,-2200",
      "--disable-backgrounding-occluded-windows",
      "--disable-background-timer-throttling",
    ],
  });
  try {
    const viewport = { width: 1440, height: 900 };
    const context = await b.newContext({
      viewport,
      recordVideo: { dir: out, size: viewport },
    });
    const p = await context.newPage(),
      v = p.video();
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("console", (m) => {
      if (m.type() === "error") errors.push(m.text().slice(0, 200));
    });
    p.on("response", (r) => {
      if (r.status() >= 400) errors.push(r.status() + " " + r.url());
    });
    const wait = (ms) => p.waitForTimeout(ms),
      snap = async (name) => {
        await wait(1010);
        await p.screenshot({ path: out + "/" + name + ".png" });
        console.log(name);
      };
    const show = async (name, file) => {
      await p.evaluate((n) => flintVehicle.view(n), name);
      await snap(file);
    };
    await p.goto(url);
    await p.waitForFunction(
      () => window.flintVehicle && document.querySelector("#loading").hidden,
    );
    await p.evaluate(() => flintVehicle.environmentReady);
    await snap("01-front-dealer");
    const metrics = await p.evaluate(() => flintVehicle.metrics());
    console.log(metrics);
    await p.mouse.click(865, 457);
    await wait(890);
    assert.equal(
      await p.evaluate(() => flintVehicle.state.selected),
      "Front left door",
    );
    assert.ok(
      await p.evaluate(
        () =>
          flintVehicle.parts.get("Front left door").rotation.y < -1 &&
          flintVehicle.parts.get("Rear left door").rotation.y === 0,
      ),
    );
    await p.click("#enter");
    await snap("02-driver");
    await p.mouse.move(623, 428);
    await p.mouse.down();
    await p.mouse.move(795, 398, { steps: 33 });
    await p.mouse.up();
    await p.keyboard.down("w");
    await wait(330);
    await p.keyboard.up("w");
    await p.click("#closeAll");
    for (const seat of [
      "Passenger",
      "Rear left",
      "Rear right",
      "Rear center",
      "Dashboard",
      "Console",
    ]) {
      await p.selectOption("#interior", seat);
      await snap("03-" + seat.replace(" ", "-"));
    }
    await p.keyboard.press("Escape");
    await wait(1030);
    assert.equal(
      await p.evaluate(
        () =>
          document.pointerLockElement === null &&
          flintVehicle.state.camera === "Exterior",
      ),
      true,
    );
    await p.mouse.move(766, 449);
    await p.mouse.down();
    await p.mouse.move(467, 502, { steps: 62 });
    await p.mouse.up();
    await p.mouse.wheel(0, -125);
    await wait(450);
    await show("Showroom", "00-hall");
    await p.selectOption("#navAuto", "Walk");
    await wait(910);
    await p.keyboard.down("w");
    await wait(700);
    await p.keyboard.up("w");
    await snap("00-walk");
    assert.equal(await p.evaluate(() => document.pointerLockElement), null);
    for (const name of ["Match", "Wheel", "Optics", "Bed"])
      await show(name, name);
    await show("Side", "04-profile");
    await p.evaluate(() => {
      for (const [n] of flintVehicle.parts)
        if (n.endsWith(" door")) flintVehicle.articulate(n, 1);
    });
    await show("Exterior", "05-open");
    assert.equal(
      await p.evaluate(
        () =>
          [...flintVehicle.parts].filter(
            ([n, p]) => n.endsWith(" door") && Math.abs(p.rotation.y) > 1,
          ).length,
      ),
      4,
    );
    await p.click("#closeAll");
    await wait(750);
    await show("Rear", "06-rear");
    await p.selectOption("#components", "Tailgate");
    await p.click("#operate");
    await snap("07-bed");
    await p.click("#closeAll");
    await wait(760);
    await p.click('[data-view="Engine"]');
    await snap("08-engine");
    await p.click("#closeAll");
    await wait(820);
    await p.click('[data-view="Underbody"]');
    await snap("09-underbody");
    await p.click("#lift");
    await wait(990);
    await p.click("#lift");
    await wait(950);
    await p.click('[data-view="Exterior"]');
    await wait(920);
    await p.click("#options");
    await p.click("#lamp");
    await p.click("#spin");
    await p.locator("#angle").press("End");
    await wait(950);
    await p.selectOption("#lightSet", "Cinematic");
    await p.click("#options");
    await snap("10-cinematic");
    await p.evaluate(() => flintVehicle.environment("Daylight"));
    await snap("11-daylight");
    await p.evaluate(() => flintVehicle.environment("Workshop"));
    await snap("12-workshop");
    await p.evaluate(() => flintVehicle.environment("White showroom"));
    await snap("13-white");
    await context.close();
    await v.saveAs(out + "/walkthrough.webm");
    await v.delete();
    console.log("recorded", errors);
    assert.deepEqual(errors, []);
  } finally {
    await b.close();
  }
})().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
