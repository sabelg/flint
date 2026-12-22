#!/usr/bin/env node
// Zero-Cheat Track B Fair-Fight GPU Benchmark Runner (Flint WebGPU vs Stock Three.js r187 WebGPU).
//
// Features:
// - Real NVIDIA GB10 hardware WebGPU + `timestamp-query` via Chrome 157 (hard-fails on SwiftShader
//   unless `--allow-swiftshader` is explicitly passed).
// - Interleaved, counter-balanced A/B/C trials (`flint`, `three-stock`, `flint-control`) to control
//   for thermal drift and measure exact GB10 repeat noise floor.
// - Visual similarity & non-black verification (pure-JS PNG decode -> mean luminance, ratio, RMSE, PSNR).
// - Configurable `--flint-root <dir>` and `--three-dir <dir>` so baseline vs candidate Flint builds
//   can be compared against Stock Three.js r187 in a single reproducible command.

import { execSync } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";
import zlib from "node:zlib";

import { BENCH_VIEWPORT, TIER_LIST, computeStats } from "./scenes_heavy.mjs";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DEFAULT_FLINT_ROOT = path.resolve(__dirname, "../..");
const DEFAULT_THREE_DIR =
  "/home/user/.gemini/antigravity/brain/161d210b-3f50-44d8-ae52-2269adabbc41/scratch/bench-deps/three-r187";
const DEFAULT_PW_NODE_MODULES =
  "/home/user/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules";
const DEFAULT_SCENES_DIR = "/home/user/flint-models/_scenes";

function loadPlaywright() {
  const req = createRequire(import.meta.url);
  try {
    return req("playwright");
  } catch {
    const fallback = path.join(DEFAULT_PW_NODE_MODULES, "playwright");
    if (fs.existsSync(fallback)) {
      return req(fallback);
    }
    throw new Error(
      `Playwright not found. Set NODE_PATH=${DEFAULT_PW_NODE_MODULES} or install playwright.`,
    );
  }
}

function parseArgs(argv) {
  const opts = {
    flintRoot: DEFAULT_FLINT_ROOT,
    threeDir: process.env.FLINT_THREE_DIR || DEFAULT_THREE_DIR,
    scenesDir: process.env.FLINT_SCENES_DIR || DEFAULT_SCENES_DIR,
    tiers: [...TIER_LIST],
    rounds: 2,
    warmup: 60,
    frames: 180,
    width: BENCH_VIEWPORT.width,
    height: BENCH_VIEWPORT.height,
    out: "",
    pngDir: "",
    chrome: "/usr/bin/google-chrome",
    allowSwiftshader: false,
    allowShadowCache: false,
    trackCGltfJson: "",
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = () => {
      if (i + 1 >= argv.length) throw new Error(`Missing value for ${arg}`);
      return argv[++i];
    };
    if (arg === "--flint-root") opts.flintRoot = path.resolve(next());
    else if (arg === "--three-dir") opts.threeDir = path.resolve(next());
    else if (arg === "--scenes-dir") opts.scenesDir = path.resolve(next());
    else if (arg === "--tiers") opts.tiers = next().split(",").map((s) => s.trim()).filter(Boolean);
    else if (arg === "--rounds") opts.rounds = Math.max(1, parseInt(next(), 10));
    else if (arg === "--warmup") opts.warmup = Math.max(1, parseInt(next(), 10));
    else if (arg === "--frames") opts.frames = Math.max(10, parseInt(next(), 10));
    else if (arg === "--width") opts.width = Math.max(64, parseInt(next(), 10));
    else if (arg === "--height") opts.height = Math.max(64, parseInt(next(), 10));
    else if (arg === "--out") opts.out = path.resolve(next());
    else if (arg === "--png-dir") opts.pngDir = path.resolve(next());
    else if (arg === "--chrome") opts.chrome = next();
    else if (arg === "--allow-swiftshader") opts.allowSwiftshader = true;
    else if (arg === "--allow-shadow-cache") opts.allowShadowCache = true;
    else if (arg === "--track-c-gltf-json") opts.trackCGltfJson = next();
    else if (arg === "-h" || arg === "--help") {
      console.log(`Usage: node tools/gpu_bench/run_fair_fight.mjs [options]
  --flint-root <dir>       Path to Flint repo containing tools/sketch_webgpu.js (default: current repo)
  --three-dir <dir>        Path to Stock Three.js r187 directory (default: $FLINT_THREE_DIR or local bench-deps)
  --tiers <csv>            Comma-separated tiers (default: ${TIER_LIST.join(",")})
  --rounds <n>             Interleaved A/B/C rounds per tier (default: 2)
  --warmup <n>             Warmup frames per trial (default: 60)
  --frames <n>             Measured frames per trial (default: 180)
  --width <px>             Viewport width (default: 1280)
  --height <px>            Viewport height (default: 720)
  --out <path.json>        Write full JSON report to path
  --png-dir <dir>          Optionally save captured PNG frames to directory
  --chrome <path>          Chrome executable path (default: /usr/bin/google-chrome)
  --allow-swiftshader      Allow SwiftShader fallback (default: false; hard-fails if not hardware GPU)
  --allow-shadow-cache     Allow Flint shadow caching (default: false for 100% shadow parity)
  --track-c-gltf-json <s>  Internal helper for Track C glTF/GLB Three.js run`);
      process.exit(0);
    } else {
      throw new Error(`Unknown option: ${arg}`);
    }
  }
  return opts;
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".gltf": "model/gltf+json",
  ".glb": "model/gltf-binary",
  ".bin": "application/octet-stream",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".ktx2": "image/ktx2",
  ".css": "text/css; charset=utf-8",
};

function startBenchServer({ flintRoot, threeDir, scenesDir }) {
  const flintToolsDir = path.join(flintRoot, "tools");
  const hasMeshlets = fs.existsSync(path.join(flintToolsDir, "sketch_meshlets.js"));
  const hasMegabuffer = fs.existsSync(path.join(flintToolsDir, "sketch_megabuffer.js"));
  const hasVisbuffer = fs.existsSync(path.join(flintToolsDir, "sketch_visbuffer.js"));

  const flintHtml = `<!doctype html>
<html><head><meta charset="utf-8"><title>Flint WebGPU Bench</title>
<style>html,body{margin:0;padding:0;background:#000;overflow:hidden}</style>
</head><body>
<canvas id="bench-canvas" width="1280" height="720"></canvas>
${hasMeshlets ? '<script src="/flint/sketch_meshlets.js"></script>' : ""}
${hasMegabuffer ? '<script src="/flint/sketch_megabuffer.js"></script>' : ""}
${hasVisbuffer ? '<script src="/flint/sketch_visbuffer.js"></script>' : ""}
<script src="/flint/sketch_webgpu.js"></script>
<script type="module">
import { runFlintTrial } from "/bench/flint_harness.mjs";
window.__runFlintTrial = runFlintTrial;
window.__harnessReady = true;
</script>
</body></html>`;

  const threeHtml = `<!doctype html>
<html><head><meta charset="utf-8"><title>Three.js r187 WebGPU Bench</title>
<style>html,body{margin:0;padding:0;background:#000;overflow:hidden}</style>
<script type="importmap">
{
  "imports": {
    "three": "/three/build/three.webgpu.js",
    "three/webgpu": "/three/build/three.webgpu.js",
    "three/tsl": "/three/build/three.tsl.js",
    "three/addons/": "/three/examples/jsm/"
  }
}
</script>
</head><body>
<canvas id="bench-canvas" width="1280" height="720"></canvas>
<script type="module">
import { runThreeStockTrial, runThreeGltfTrial } from "/bench/three_stock_harness.mjs";
window.__runThreeStockTrial = runThreeStockTrial;
window.__runThreeGltfTrial = runThreeGltfTrial;
window.__harnessReady = true;
</script>
</body></html>`;

  const server = http.createServer((req, res) => {
    const reqUrl = new URL(req.url || "/", "http://127.0.0.1");
    const pathname = decodeURIComponent(reqUrl.pathname);

    if (pathname === "/favicon.ico") {
      res.writeHead(204);
      res.end();
      return;
    }
    if (pathname === "/harness/flint.html") {
      res.writeHead(200, { "content-type": MIME[".html"] });
      res.end(flintHtml);
      return;
    }
    if (pathname === "/harness/three.html") {
      res.writeHead(200, { "content-type": MIME[".html"] });
      res.end(threeHtml);
      return;
    }

    let baseDir = null;
    let relPath = null;
    if (pathname.startsWith("/flint/")) {
      baseDir = flintToolsDir;
      relPath = pathname.slice("/flint/".length);
    } else if (pathname.startsWith("/three/")) {
      baseDir = threeDir;
      relPath = pathname.slice("/three/".length);
    } else if (pathname.startsWith("/bench/")) {
      baseDir = __dirname;
      relPath = pathname.slice("/bench/".length);
    } else if (pathname.startsWith("/scenes/")) {
      baseDir = scenesDir;
      relPath = pathname.slice("/scenes/".length);
    }

    if (!baseDir || !relPath) {
      res.writeHead(404);
      res.end("Not found");
      return;
    }
    const fullPath = path.resolve(baseDir, relPath);
    if (!fullPath.startsWith(path.resolve(baseDir))) {
      res.writeHead(403);
      res.end("Forbidden");
      return;
    }
    if (!fs.existsSync(fullPath) || fs.statSync(fullPath).isDirectory()) {
      res.writeHead(404);
      res.end("Not found");
      return;
    }
    const ext = path.extname(fullPath).toLowerCase();
    res.writeHead(200, { "content-type": MIME[ext] || "application/octet-stream" });
    fs.createReadStream(fullPath).pipe(res);
  });

  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port, baseUrl: `http://127.0.0.1:${addr.port}` });
    });
  });
}

// Pure-JS PNG decoder for visual similarity (RMSE / PSNR / luminance ratio) without native deps.
function decodePngRgba(buffer) {
  if (buffer.length < 33 || buffer.readUInt32BE(0) !== 0x89504e47) {
    throw new Error("Invalid PNG header");
  }
  let pos = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  const idatChunks = [];
  while (pos + 8 <= buffer.length) {
    const len = buffer.readUInt32BE(pos);
    const type = buffer.toString("ascii", pos + 4, pos + 8);
    const dataStart = pos + 8;
    const dataEnd = dataStart + len;
    if (type === "IHDR") {
      width = buffer.readUInt32BE(dataStart);
      height = buffer.readUInt32BE(dataStart + 4);
      bitDepth = buffer[dataStart + 8];
      colorType = buffer[dataStart + 9];
    } else if (type === "IDAT") {
      idatChunks.push(buffer.subarray(dataStart, dataEnd));
    } else if (type === "IEND") {
      break;
    }
    pos = dataEnd + 4;
  }
  if (bitDepth !== 8 || (colorType !== 6 && colorType !== 2)) {
    throw new Error(`Unsupported PNG format bitDepth=${bitDepth} colorType=${colorType}`);
  }
  const bpp = colorType === 6 ? 4 : 3;
  const stride = width * bpp;
  const raw = zlib.inflateSync(Buffer.concat(idatChunks));
  const out = new Uint8Array(width * height * 4);
  const prev = new Uint8Array(stride);
  const curr = new Uint8Array(stride);

  function paeth(a, b, c) {
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    if (pa <= pb && pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
  }

  let rOff = 0;
  for (let y = 0; y < height; y++) {
    const filter = raw[rOff++];
    for (let x = 0; x < stride; x++) {
      const byte = raw[rOff++];
      const a = x >= bpp ? curr[x - bpp] : 0;
      const b = prev[x];
      const c = x >= bpp ? prev[x - bpp] : 0;
      let val = byte;
      if (filter === 1) val = (byte + a) & 0xff;
      else if (filter === 2) val = (byte + b) & 0xff;
      else if (filter === 3) val = (byte + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) val = (byte + paeth(a, b, c)) & 0xff;
      curr[x] = val;
    }
    const rowOut = y * width * 4;
    if (bpp === 4) {
      out.set(curr, rowOut);
    } else {
      for (let x = 0; x < width; x++) {
        out[rowOut + x * 4 + 0] = curr[x * 3 + 0];
        out[rowOut + x * 4 + 1] = curr[x * 3 + 1];
        out[rowOut + x * 4 + 2] = curr[x * 3 + 2];
        out[rowOut + x * 4 + 3] = 255;
      }
    }
    prev.set(curr);
  }
  return { width, height, data: out };
}

function measurePngLuma(dataUrl) {
  if (!dataUrl || !dataUrl.includes(",")) return null;
  const img = decodePngRgba(Buffer.from(dataUrl.split(",")[1], "base64"));
  const n = img.width * img.height;
  let lumaSum = 0;
  let nonBlack = 0;
  let bright = 0;
  let sampled = 0;
  for (let i = 0; i < n; i += 4) {
    const o = i * 4;
    const y = (0.2126 * img.data[o] + 0.7152 * img.data[o + 1] + 0.0722 * img.data[o + 2]) / 255;
    lumaSum += y;
    if (y > 0.015) nonBlack++;
    if (y > 0.75) bright++;
    sampled++;
  }
  return {
    meanLuma: lumaSum / Math.max(1, sampled),
    nonBlackRatio: nonBlack / Math.max(1, sampled),
    brightRatio: bright / Math.max(1, sampled),
  };
}

function comparePngDataUrls(flintDataUrl, threeDataUrl) {
  if (!flintDataUrl || !threeDataUrl) return null;
  const b1 = Buffer.from(flintDataUrl.split(",")[1], "base64");
  const b2 = Buffer.from(threeDataUrl.split(",")[1], "base64");
  const img1 = decodePngRgba(b1);
  const img2 = decodePngRgba(b2);
  if (img1.width !== img2.width || img1.height !== img2.height) {
    return { error: `Dimension mismatch ${img1.width}x${img1.height} vs ${img2.width}x${img2.height}` };
  }
  const n = img1.width * img1.height;
  // Subsample stride=2 for fast deterministic comparison
  let sqErr = 0;
  let luma1 = 0;
  let luma2 = 0;
  let nonBlack1 = 0;
  let nonBlack2 = 0;
  let sampled = 0;
  for (let i = 0; i < n; i += 2) {
    const o = i * 4;
    const r1 = img1.data[o] / 255, g1 = img1.data[o + 1] / 255, bl1 = img1.data[o + 2] / 255;
    const r2 = img2.data[o] / 255, g2 = img2.data[o + 1] / 255, bl2 = img2.data[o + 2] / 255;
    const dr = r1 - r2, dg = g1 - g2, db = bl1 - bl2;
    sqErr += (dr * dr + dg * dg + db * db) / 3;
    const y1 = 0.2126 * r1 + 0.7152 * g1 + 0.0722 * bl1;
    const y2 = 0.2126 * r2 + 0.7152 * g2 + 0.0722 * bl2;
    luma1 += y1;
    luma2 += y2;
    if (y1 > 0.015) nonBlack1++;
    if (y2 > 0.015) nonBlack2++;
    sampled++;
  }
  const mse = sqErr / Math.max(1, sampled);
  const rmse = Math.sqrt(mse);
  const psnrDb = rmse > 1e-6 ? 20 * Math.log10(1 / rmse) : 99.0;
  const meanLumaFlint = luma1 / sampled;
  const meanLumaThree = luma2 / sampled;
  return {
    width: img1.width,
    height: img1.height,
    meanLumaFlint,
    meanLumaThree,
    luminanceRatio: meanLumaThree > 1e-5 ? meanLumaFlint / meanLumaThree : null,
    nonBlackFlint: nonBlack1 / sampled,
    nonBlackThree: nonBlack2 / sampled,
    rmse,
    psnrDb,
    bothNonBlank:
      nonBlack1 / sampled > 0.05 &&
      nonBlack2 / sampled > 0.05 &&
      meanLumaFlint > 0.01 &&
      meanLumaThree > 0.01,
  };
}

function probeSystemInfo(flintRoot, chromePath) {
  const safeExec = (cmd) => {
    try {
      return execSync(cmd, { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }).trim();
    } catch {
      return "";
    }
  };
  return {
    timestampUtc: new Date().toISOString(),
    flintRoot,
    flintGitCommit: safeExec(`git -C "${flintRoot}" rev-parse --short HEAD`),
    flintGitBranch: safeExec(`git -C "${flintRoot}" rev-parse --abbrev-ref HEAD`),
    gpuName: safeExec("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader"),
    chromeVersion: safeExec(`"${chromePath}" --version`),
    nodeVersion: process.version,
  };
}

async function launchHardwareChrome(chromium, chromePath, allowSwiftshader) {
  const env = { ...process.env };
  const nvidiaIcd = "/usr/share/vulkan/icd.d/nvidia_icd.json";
  if (!env.VK_ICD_FILENAMES && fs.existsSync(nvidiaIcd)) {
    env.VK_ICD_FILENAMES = nvidiaIcd;
  }
  const hasDisplay = Boolean(env.DISPLAY || env.WAYLAND_DISPLAY);
  const args = [
    ...(hasDisplay ? ["--ozone-platform=x11"] : ["--headless=new"]),
    "--enable-unsafe-webgpu",
    "--enable-features=Vulkan",
    "--use-gl=angle",
    "--use-angle=vulkan",
    "--disable-gpu-sandbox",
    "--ignore-gpu-blocklist",
    "--disable-gpu-vsync",
    "--no-sandbox",
    "--window-size=1320,820",
    "--window-position=2000,2000",
  ];
  return chromium.launch({
    executablePath: chromePath,
    headless: false,
    env,
    args: allowSwiftshader && !hasDisplay ? ["--headless=new", "--enable-unsafe-webgpu", "--use-vulkan=native", "--no-sandbox"] : args,
  });
}

async function runSingleBrowserTrial(browser, baseUrl, arm, trialConfig, allowSwiftshader) {
  const context = await browser.newContext({
    viewport: { width: trialConfig.width, height: trialConfig.height },
  });
  const page = await context.newPage();
  const consoleErrors = [];
  page.on("pageerror", (err) => consoleErrors.push(String(err)));
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text());
  });

  const isThree = arm === "three-stock" || arm === "three-gltf";
  const url = `${baseUrl}/harness/${isThree ? "three.html" : "flint.html"}`;
  await page.goto(url, { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => window.__harnessReady === true, null, { timeout: 30000 });

  let result;
  if (arm === "three-gltf") {
    result = await page.evaluate((cfg) => window.__runThreeGltfTrial(cfg), trialConfig);
  } else if (isThree) {
    result = await page.evaluate((cfg) => window.__runThreeStockTrial(cfg), trialConfig);
  } else {
    result = await page.evaluate((cfg) => window.__runFlintTrial(cfg), trialConfig);
  }

  await context.close();

  if (!allowSwiftshader) {
    const vendor = String(result.adapter?.vendor || "").toLowerCase();
    const arch = String(result.adapter?.architecture || "").toLowerCase();
    if (result.adapter?.isFallbackAdapter || vendor === "google" || arch.includes("swiftshader")) {
      throw new Error(
        `ZERO-CHEAT GUARD FAILED: Chrome fell back to software adapter (${JSON.stringify(result.adapter)}). Pass --allow-swiftshader only for debug.`,
      );
    }
  }
  result.consoleErrors = consoleErrors;
  return result;
}

function aggregateArmTrials(trials) {
  const gpuPassAll = [];
  const gpuSpanAll = [];
  const cpuAll = [];
  const wallAll = [];
  const passTotals = Object.create(null);

  for (const t of trials) {
    if (Number.isFinite(t.timings.gpuPassSumMs?.median)) gpuPassAll.push(t.timings.gpuPassSumMs.median);
    if (Number.isFinite(t.timings.gpuSpanMs?.median)) gpuSpanAll.push(t.timings.gpuSpanMs.median);
    if (Number.isFinite(t.timings.cpuSubmitMs?.median)) cpuAll.push(t.timings.cpuSubmitMs.median);
    if (Number.isFinite(t.timings.wallFrameMs?.median)) wallAll.push(t.timings.wallFrameMs.median);
    for (const [k, v] of Object.entries(t.timings.passMediansMs || {})) {
      if (!Number.isFinite(v)) continue;
      if (!passTotals[k]) passTotals[k] = [];
      passTotals[k].push(v);
    }
  }

  const passMediansMs = {};
  for (const [k, v] of Object.entries(passTotals)) {
    passMediansMs[k] = computeStats(v).median;
  }

  // Also preserve per-trial medians, p90, IQR averages across rounds
  const meanField = (getter) => {
    const vals = trials.map(getter).filter(Number.isFinite);
    return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
  };

  const first = trials[0];
  return {
    arm: first.arm,
    engine: first.engine,
    rounds: trials.length,
    totalGpuSamples: trials.reduce((acc, t) => acc + (t.timings.gpuSampleCount || 0), 0),
    gpuPassSumMs: {
      median: computeStats(gpuPassAll).median,
      p90: meanField((t) => t.timings.gpuPassSumMs?.p90),
      iqr: meanField((t) => t.timings.gpuPassSumMs?.iqr),
      roundMedians: gpuPassAll,
    },
    gpuSpanMs: {
      median: computeStats(gpuSpanAll).median,
      p90: meanField((t) => t.timings.gpuSpanMs?.p90),
      iqr: meanField((t) => t.timings.gpuSpanMs?.iqr),
      roundMedians: gpuSpanAll,
    },
    cpuSubmitMs: {
      median: computeStats(cpuAll).median,
      p90: meanField((t) => t.timings.cpuSubmitMs?.p90),
      iqr: meanField((t) => t.timings.cpuSubmitMs?.iqr),
      roundMedians: cpuAll,
    },
    wallFrameMs: {
      median: computeStats(wallAll).median,
      p90: meanField((t) => t.timings.wallFrameMs?.p90),
      roundMedians: wallAll,
    },
    passMediansMs,
    limits: first.limits,
    renderCounts: first.renderCounts,
    visualSummary: first.visual
      ? {
          meanLuma: first.visual.meanLuma,
          nonBlackRatio: first.visual.nonBlackRatio,
          brightRatio: first.visual.brightRatio,
        }
      : null,
    consoleErrorCount: trials.reduce((acc, t) => acc + (t.consoleErrors?.length || 0), 0),
  };
}

function fmt(v, digits = 3) {
  return Number.isFinite(v) ? v.toFixed(digits) : "n/a";
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!fs.existsSync(path.join(opts.flintRoot, "tools/sketch_webgpu.js"))) {
    throw new Error(`Flint WebGPU renderer not found at ${opts.flintRoot}/tools/sketch_webgpu.js`);
  }
  if (!fs.existsSync(path.join(opts.threeDir, "build/three.webgpu.js"))) {
    throw new Error(`Stock Three.js r187 not found at ${opts.threeDir}/build/three.webgpu.js`);
  }

  const { chromium } = loadPlaywright();
  const srv = await startBenchServer(opts);
  const browser = await launchHardwareChrome(chromium, opts.chrome, opts.allowSwiftshader);

  try {
    // Track C single glTF mode (invoked by native_vulkan_vs_three.py)
    if (opts.trackCGltfJson) {
      const cfg = JSON.parse(opts.trackCGltfJson);
      cfg.width = cfg.width || opts.width;
      cfg.height = cfg.height || opts.height;
      const res = await runSingleBrowserTrial(browser, srv.baseUrl, "three-gltf", cfg, opts.allowSwiftshader);
      if (res.visual?.pngDataUrl) {
        const measured = measurePngLuma(res.visual.pngDataUrl);
        if (measured) Object.assign(res.visual, measured);
        if (opts.pngDir) {
          fs.mkdirSync(opts.pngDir, { recursive: true });
          const pngBuf = Buffer.from(res.visual.pngDataUrl.split(",")[1], "base64");
          const pngPath = path.join(opts.pngDir, `three_${cfg.sceneName}.png`);
          fs.writeFileSync(pngPath, pngBuf);
          res.visual.pngPath = pngPath;
        }
      }
      delete res.visual?.pngDataUrl;
      if (
        !res.visual ||
        !Number.isFinite(res.visual.meanLuma) ||
        !Number.isFinite(res.visual.nonBlackRatio) ||
        res.visual.meanLuma <= 0.05 ||
        res.visual.nonBlackRatio <= 0.20
      ) {
        throw new Error(
          `TRACK C VISUAL AUDIT FAILED on Three.js (${cfg.sceneName}): meanLuma=${res.visual?.meanLuma}, nonBlackRatio=${res.visual?.nonBlackRatio}`,
        );
      }
      if (opts.out) {
        fs.writeFileSync(opts.out, JSON.stringify(res, null, 2));
      } else {
        console.log(JSON.stringify(res, null, 2));
      }
      return;
    }

    const system = probeSystemInfo(opts.flintRoot, opts.chrome);
    if (opts.pngDir) fs.mkdirSync(opts.pngDir, { recursive: true });

    console.log("===============================================================================");
    console.log(" Flint Engine v5 — Zero-Cheat Track B GPU Fair-Fight (Live NVIDIA GB10)");
    console.log("===============================================================================");
    console.log(` GPU:       ${system.gpuName || "unknown"}`);
    console.log(` Chrome:    ${system.chromeVersion}`);
    console.log(` Flint:     ${opts.flintRoot} (${system.flintGitBranch}@${system.flintGitCommit})`);
    console.log(` Three.js:  ${opts.threeDir}`);
    console.log(` Config:    ${opts.width}x${opts.height}, warmup=${opts.warmup}, frames=${opts.frames}, rounds=${opts.rounds}, shadowCache=${opts.allowShadowCache}`);
    console.log("-------------------------------------------------------------------------------");

    const tierResults = [];
    let adapterRecord = null;

    for (const tierId of opts.tiers) {
      const byArm = {
        flint: [],
        "three-stock": [],
        "flint-control": [],
      };
      let flintPngUrl = null;
      let threePngUrl = null;

      for (let r = 0; r < opts.rounds; r++) {
        // Counter-balanced interleaved order: A/B/C then B/C/A then C/A/B...
        const baseOrder = ["flint", "three-stock", "flint-control"];
        const order = baseOrder.map((_, idx) => baseOrder[(idx + r) % baseOrder.length]);

        for (const arm of order) {
          const trialCfg = {
            tierId,
            warmup: opts.warmup,
            frames: opts.frames,
            width: opts.width,
            height: opts.height,
            allowShadowCache: opts.allowShadowCache,
            armLabel: arm,
          };
          process.stdout.write(`  [${tierId}] round ${r + 1}/${opts.rounds} | ${arm.padEnd(13)} ... `);
          const res = await runSingleBrowserTrial(browser, srv.baseUrl, arm, trialCfg, opts.allowSwiftshader);
          if (!adapterRecord && res.adapter) adapterRecord = res.adapter;
          if (res.visual?.pngDataUrl) {
            const measured = measurePngLuma(res.visual.pngDataUrl);
            if (measured) Object.assign(res.visual, measured);
          }
          if (arm === "flint" && !flintPngUrl && res.visual?.pngDataUrl) {
            flintPngUrl = res.visual.pngDataUrl;
          }
          if (arm === "three-stock" && !threePngUrl && res.visual?.pngDataUrl) {
            threePngUrl = res.visual.pngDataUrl;
          }
          if (opts.pngDir && r === 0 && res.visual?.pngDataUrl && arm !== "flint-control") {
            const pngPath = path.join(opts.pngDir, `${tierId}_${arm}.png`);
            fs.writeFileSync(pngPath, Buffer.from(res.visual.pngDataUrl.split(",")[1], "base64"));
          }
          delete res.visual?.pngDataUrl;
          byArm[arm].push(res);

          const gpuMs = res.timings.gpuPassSumMs?.median;
          const cpuMs = res.timings.cpuSubmitMs?.median;
          const samples = res.timings.gpuSampleCount || 0;
          const capNote = res.limits?.lightsCapped ? ` [CAPPED ${res.limits.activeLights}/${res.limits.requestedLights} lights]` : "";
          console.log(
            `GPU=${fmt(gpuMs)} ms (${samples} ts) | CPU=${fmt(cpuMs)} ms | luma=${fmt(res.visual?.meanLuma, 3)}${capNote}`,
          );
        }
      }

      const aggFlint = aggregateArmTrials(byArm.flint);
      const aggThree = aggregateArmTrials(byArm["three-stock"]);
      const aggCtrl = aggregateArmTrials(byArm["flint-control"]);

      const flintMs = aggFlint.gpuPassSumMs.median;
      const threeMs = aggThree.gpuPassSumMs.median;
      const ctrlMs = aggCtrl.gpuPassSumMs.median;

      const noiseFloorPct =
        Number.isFinite(flintMs) && Number.isFinite(ctrlMs) && flintMs > 0
          ? (Math.abs(flintMs - ctrlMs) / flintMs) * 100.0
          : null;
      const speedup =
        Number.isFinite(flintMs) && Number.isFinite(threeMs) && flintMs > 0
          ? threeMs / flintMs
          : null;
      const deltaPct =
        Number.isFinite(flintMs) && Number.isFinite(threeMs) && threeMs > 0
          ? ((threeMs - flintMs) / threeMs) * 100.0
          : null;
      const significant =
        Number.isFinite(deltaPct) && Number.isFinite(noiseFloorPct)
          ? Math.abs(deltaPct) > Math.max(2.0 * noiseFloorPct, 2.5)
          : false;

      const visualParity = comparePngDataUrls(flintPngUrl, threePngUrl);
      if (visualParity && !visualParity.bothNonBlank) {
        throw new Error(
          `VISUAL PARITY FAILURE in ${tierId}: blank/black frame detected (${JSON.stringify(visualParity)})`,
        );
      }

      tierResults.push({
        tierId,
        sceneSummary: byArm.flint[0].sceneSummary,
        arms: {
          flint: aggFlint,
          "three-stock": aggThree,
          "flint-control": aggCtrl,
        },
        comparison: {
          flintGpuMs: flintMs,
          threeStockGpuMs: threeMs,
          flintControlGpuMs: ctrlMs,
          speedupThreeOverFlint: speedup,
          deltaPct,
          noiseFloorPct,
          significant,
          flintLightsCapped: Boolean(aggFlint.limits?.lightsCapped),
          flintActiveLights: aggFlint.limits?.activeLights ?? null,
          requestedLights: aggFlint.limits?.requestedLights ?? null,
        },
        visualParity,
      });
    }

    const report = {
      schemaVersion: 1,
      track: "B",
      system,
      adapter: adapterRecord,
      config: {
        width: opts.width,
        height: opts.height,
        warmup: opts.warmup,
        frames: opts.frames,
        rounds: opts.rounds,
        allowShadowCache: opts.allowShadowCache,
        tiers: opts.tiers,
      },
      tiers: tierResults,
    };

    console.log("\n===============================================================================");
    console.log(" Track B Scoreboard Summary (Hardware WebGPU timestamp-query, median pass sum)");
    console.log("===============================================================================");
    console.log(
      "Tier       | Tris    | Flint GPU | Three GPU | Ctrl Noise | Three/Flint | Flint CPU | Three CPU | Visual",
    );
    console.log(
      "-----------|---------|-----------|-----------|------------|-------------|-----------|-----------|-------",
    );
    for (const t of tierResults) {
      const c = t.comparison;
      const totalTris = t.sceneSummary.totalTriangles || 0;
      const trisK =
        totalTris >= 1000000
          ? `${(totalTris / 1000000).toFixed(2)}M`
          : `${Math.round(totalTris / 1000)}k`;
      const ratioStr = c.speedupThreeOverFlint ? `${c.speedupThreeOverFlint.toFixed(2)}x` : "n/a";
      const capTag = c.flintLightsCapped ? "*" : "";
      const visStr = t.visualParity
        ? `PSNR ${t.visualParity.psnrDb.toFixed(1)}dB`
        : "n/a";
      console.log(
        `${t.tierId.padEnd(10)} | ${trisK.padStart(7)} | ${(fmt(c.flintGpuMs) + "ms").padStart(9)} | ${(fmt(c.threeStockGpuMs) + "ms").padStart(9)} | ${(fmt(c.noiseFloorPct, 1) + "%").padStart(10)} | ${(ratioStr + capTag).padStart(11)} | ${(fmt(t.arms.flint.cpuSubmitMs.median) + "ms").padStart(9)} | ${(fmt(t.arms["three-stock"].cpuSubmitMs.median) + "ms").padStart(9)} | ${visStr}`,
      );
    }
    if (tierResults.some((t) => t.comparison.flintLightsCapped)) {
      console.log("  * Flint capped active lights at maxLights (see JSON limits.activeLights vs requestedLights).");
    }

    if (opts.out) {
      fs.mkdirSync(path.dirname(opts.out), { recursive: true });
      fs.writeFileSync(opts.out, JSON.stringify(report, null, 2));
      console.log(`\nSaved Track B JSON report: ${opts.out}`);
    }
  } finally {
    await browser.close();
    srv.server.close();
  }
}

main().catch((err) => {
  console.error("[run_fair_fight] ERROR:", err);
  process.exit(1);
});
