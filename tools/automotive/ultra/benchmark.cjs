const { chromium } = require("playwright"),
  assert = require("node:assert/strict"),
  { execFileSync } = require("child_process");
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
    const errors = [],
      cdp = await b.newBrowserCDPSession();
    const p = await b.newPage({ viewport: { width: 1440, height: 900 } });
    p.on("pageerror", (e) => errors.push(e.message));
    p.on("console", (m) => {
      if (m.type() === "error" || m.text().includes("Context Lost"))
        errors.push(m.text().slice(0, 85));
    });
    const memory = async () => {
      const pid = (
        await cdp.send("SystemInfo.getProcessInfo")
      ).processInfo.find((t) => t.type === "GPU")?.id;
      try {
        return [
          pid,
          execFileSync("nvidia-smi")
            .toString()
            .split("\n")
            .find((l) => l.includes(" " + pid + " "))
            ?.match(/(\d+)MiB/)?.[1],
        ];
      } catch (e) {
        if (e.code !== "ENOENT") throw e;
        return [pid, null];
      }
    };
    const before = await memory();
    console.log("before", before);
    await p.goto(
      "http://127.0.0.1:" + (process.env.PORT || 8766) + "/?project=tacoma",
    );
    await p.waitForFunction(
      () =>
        window.flintVehicle &&
        document.querySelector("#loading").hidden &&
        flintVehicle.metrics().triangles > 0,
    );
    console.log("first drawable", await p.evaluate(() => performance.now()));
    await p.evaluate(() => flintVehicle.environmentReady);
    const m = await p.evaluate(async () => {
      const gl = document.querySelector("#canvas").getContext("webgl2"),
        ext = gl.getExtension("WEBGL_debug_renderer_info");
      gl.finish();
      const a = flintVehicle,
        bytes = performance
          .getEntriesByType("resource")
          .filter(
            (r) =>
              r.name.includes("/automotive") || r.name.includes("dealer-v1"),
          )
          .reduce((s, r) => s + r.decodedBodySize, 0);
      let geometryBytes = 0;
      a.parts.forEach((g) =>
        g.children.forEach((o) => {
          if (o.geometry)
            geometryBytes += Object.values(o.geometry.attributes).reduce(
              (s, k) => s + k.array.byteLength,
              0,
            );
        }),
      );
      return {
        load: performance.now(),
        renderer: ext && gl.getParameter(ext.UNMASKED_RENDERER_WEBGL),
        bytes,
        geometryBytes,
        parts: a.parts.size,
        metrics: a.metrics(),
      };
    });
    console.log(m, await memory());
    for (const name of [
      "High",
      "Performance",
      "Preview",
      "Standard",
      "Ultra",
      "Cinematic",
    ]) {
      await p.evaluate((n) => flintVehicle.quality(n), name);
      await p.waitForTimeout(970);
      await p.mouse.move(731, 401);
      await p.mouse.down();
      await p.evaluate(() => {
        window.timings = [];
        window.bench = true;
        let last = 0;
        function tick() {
          const f = flintVehicle.metrics().frame;
          if (last !== f) {
            timings.push(performance.now());
            last = f;
          }
          if (window.bench) requestAnimationFrame(tick);
        }
        tick();
      });
      await p.mouse.move(364, 480, { steps: 85 });
      await p.mouse.up();
      await p.waitForTimeout(120);
      const ret = await p.evaluate(() => {
        window.bench = false;
        const intervals = timings
          .slice(1)
          .map((t, j) => t - timings[j])
          .sort((a, b) => a - b);
        const c = document.querySelector("#canvas");
        return {
          runs: timings.length,
          fps:
            Math.round(
              (10000 * intervals.length) / (timings.at(-1) - timings[0]),
            ) / 10,
          p95: intervals[Math.floor(0.95 * intervals.length)],
          res: [c.width, c.height],
          triangles: flintVehicle.metrics().triangles,
        };
      });
      console.log(name, ret, await memory());
    }
    console.log("errors", errors.slice(0, 4));
    assert.deepEqual(errors, []);
  } finally {
    await b.close();
  }
})();
