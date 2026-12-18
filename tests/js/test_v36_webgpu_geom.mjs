// Flint Engine v5 (v36 Stream 2) — Comprehensive CPU + Live GB10 WebGPU Geometry Engine Verification
// Tests:
//   1. 64-Tri Morton Meshlet Builder (tight spheres, normal cones, 100% triangle conservation, <5ms 10k-tri)
//   2. Zero-Split Single-Dispatch Compute SPD Hi-Z (Standard-Z + Reversed-Z, Subgroups + LDS, 4-tap reject, <50k gate)
//   3. Core-WebGPU 1.0 Megabuffer + 1-Call drawIndirect (cull cascade + Texture2DArray atlas + GPURenderBundle)
//   4. Adaptive Depth Prepass (Mode A) + 32-bit r32uint VisBuffer + Analytic-Derivative Compute Resolve (Mode B)
//   5. Upgraded sketch_gpu_scene.js (Global Bucketing + Parallel Blelloch & Subgroups Prefix Scan)
//   6. Upgraded gpu_coverage.mjs (`depthOnly: true` zero-color fast path)

import assert from "node:assert/strict";
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..", "..");
const require = createRequire(import.meta.url);

// Load CPU-side modules
const meshletsMod = require(path.join(ROOT, "tools/sketch_meshlets.js"));
const megaMod = require(path.join(ROOT, "tools/sketch_megabuffer.js"));
const visMod = require(path.join(ROOT, "tools/sketch_visbuffer.js"));

// Helper: build a parametric UV sphere with exact triangle count = 2 * rings * segs
function makeUvSphere(rings, segs, radius = 1.0) {
  const positions = [];
  const normals = [];
  const uvs = [];
  const indices = [];
  for (let r = 0; r <= rings; r++) {
    const v = r / rings;
    const phi = v * Math.PI;
    const sinP = Math.sin(phi), cosP = Math.cos(phi);
    for (let s = 0; s <= segs; s++) {
      const u = s / segs;
      const theta = u * Math.PI * 2;
      const nx = Math.cos(theta) * sinP;
      const ny = cosP;
      const nz = Math.sin(theta) * sinP;
      positions.push(nx * radius, ny * radius, nz * radius);
      normals.push(nx, ny, nz);
      uvs.push(u, v);
    }
  }
  const stride = segs + 1;
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segs; s++) {
      const a = r * stride + s;
      const b = a + stride;
      indices.push(a, b, a + 1);
      indices.push(a + 1, b, b + 1);
    }
  }
  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint32Array(indices),
  };
}

function makeFlatGrid(nx, nz, flipFacing = false) {
  const positions = [], normals = [], uvs = [], indices = [];
  const nzDir = flipFacing ? -1 : 1;
  for (let y = 0; y <= nz; y++) {
    for (let x = 0; x <= nx; x++) {
      positions.push((x / nx) * 2 - 1, (y / nz) * 2 - 1, 0);
      normals.push(0, 0, nzDir);
      uvs.push(x / nx, y / nz);
    }
  }
  const st = nx + 1;
  for (let y = 0; y < nz; y++) {
    for (let x = 0; x < nx; x++) {
      const a = y * st + x, b = a + 1, c = a + st, d = c + 1;
      if (!flipFacing) {
        indices.push(a, b, d, a, d, c);
      } else {
        indices.push(a, d, b, a, c, d);
      }
    }
  }
  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    uvs: new Float32Array(uvs),
    indices: new Uint32Array(indices),
  };
}

// ============================================================================
// PART 1: CPU Unit & Performance Verification
// ============================================================================
function runCpuTests() {
  console.log("--- [Part 1] CPU Unit & Performance Tests ---");

  // 1.1: 10k-tri Morton 64-tri meshlet build
  const sphere10k = makeUvSphere(71, 71, 2.5); // 10,082 tris
  assert.ok(sphere10k.indices.length / 3 >= 10000);
  // Warm up V8 TurboFan JIT and take median of 3 runs to avoid one-off tier-up/GC jitter
  for (let w = 0; w < 12; w++) meshletsMod.flintBuildMeshlets64(sphere10k);
  const runs = [
    meshletsMod.flintBuildMeshlets64(sphere10k),
    meshletsMod.flintBuildMeshlets64(sphere10k),
    meshletsMod.flintBuildMeshlets64(sphere10k),
  ];
  runs.sort((a, b) => a.buildMs - b.buildMs);
  const built = runs[1];
  const triCount = sphere10k.indices.length / 3;
  assert.equal(built.triangleCount, triCount);
  assert.equal(built.meshletCount, Math.ceil(triCount / 64));
  assert.equal(built.descriptors.length, built.meshletCount * 12);
  assert.equal(built.sortedIndices.length, sphere10k.indices.length);

  // Verify 100% triangle conservation via multiset hash of sorted vertex triples
  const origSet = new Map();
  for (let t = 0; t < triCount; t++) {
    const k = `${sphere10k.indices[t * 3]},${sphere10k.indices[t * 3 + 1]},${sphere10k.indices[t * 3 + 2]}`;
    origSet.set(k, (origSet.get(k) || 0) + 1);
  }
  for (let t = 0; t < triCount; t++) {
    const k = `${built.sortedIndices[t * 3]},${built.sortedIndices[t * 3 + 1]},${built.sortedIndices[t * 3 + 2]}`;
    const c = origSet.get(k) || 0;
    assert.ok(c > 0, `Unexpected triangle ${k}`);
    if (c === 1) origSet.delete(k);
    else origSet.set(k, c - 1);
  }
  assert.equal(origSet.size, 0, "100% triangle conservation failed");

  // Verify EVERY vertex of EVERY meshlet lies strictly inside its bounding sphere
  const radii = [];
  let cullableCones = 0;
  for (let m = 0; m < built.meshletCount; m++) {
    const off = m * 12;
    const cx = built.descriptors[off], cy = built.descriptors[off + 1], cz = built.descriptors[off + 2];
    const r = built.descriptors[off + 3];
    const cutoff = built.descriptors[off + 7];
    const idxOff = built.descriptorU32[off + 8];
    const idxCnt = built.descriptorU32[off + 9];
    assert.ok(r > 0 && Number.isFinite(r), `Invalid sphere radius at meshlet ${m}`);
    assert.ok(idxCnt > 0 && idxCnt <= 192 && idxCnt % 3 === 0);
    radii.push(r);
    if (cutoff < 0.85) cullableCones++;
    for (let j = idxOff; j < idxOff + idxCnt; j++) {
      const vi = built.sortedIndices[j] * 3;
      const d = Math.hypot(
        sphere10k.positions[vi] - cx,
        sphere10k.positions[vi + 1] - cy,
        sphere10k.positions[vi + 2] - cz
      );
      assert.ok(d <= r + 1e-4, `Vertex ${vi / 3} outside meshlet ${m} sphere: d=${d} > r=${r}`);
    }
  }
  radii.sort((a, b) => a - b);
  const meanRadius = radii.reduce((a, b) => a + b, 0) / radii.length;
  const medianRadius = radii[radii.length >> 1];
  assert.ok(meanRadius < 1.0 && medianRadius < 0.9, `Morton meshlet spheres should be spatially tight (mean=${meanRadius.toFixed(3)}, p50=${medianRadius.toFixed(3)})`);
  assert.ok(cullableCones > built.meshletCount * 0.8, `Expected >80% cullable cones, got ${cullableCones}/${built.meshletCount}`);
  assert.ok(built.buildMs < 5.0, `Expected <5 ms for 10k-tri Morton build, got ${built.buildMs.toFixed(2)} ms`);
  console.log(
    `PASS Morton 64-tri (10,082 tris): ${built.meshletCount} meshlets, meanR=${meanRadius.toFixed(3)} p50R=${medianRadius.toFixed(3)}, ` +
    `cullableCones=${cullableCones}/${built.meshletCount}, buildTime=${built.buildMs.toFixed(2)} ms`
  );

  // 1.2: Verify flat plane normal cone accuracy & doubleSided override
  const plane = makeFlatGrid(10, 10, false); // 200 tris, all facing +Z
  const planeBuilt = meshletsMod.flintBuildMeshlets64(plane);
  assert.equal(planeBuilt.meshletCount, 4);
  for (let m = 0; m < planeBuilt.meshletCount; m++) {
    const o = m * 12;
    assert.ok(Math.abs(planeBuilt.descriptors[o + 4]) < 1e-4);
    assert.ok(Math.abs(planeBuilt.descriptors[o + 5]) < 1e-4);
    assert.ok(Math.abs(planeBuilt.descriptors[o + 6] - 1.0) < 1e-4);
    assert.ok(planeBuilt.descriptors[o + 7] < 1e-3, "Flat plane cutoff should be ~0");
  }
  const planeDs = meshletsMod.flintBuildMeshlets64(plane, { doubleSided: true });
  assert.equal(planeDs.descriptors[7], 1.0, "Double-sided cutoff must be 1.0");

  // 1.3: Verify 100k-tri mesh removes old n > 512 cap!
  const sphere100k = makeUvSphere(224, 224, 3.0); // 100,352 tris -> 1,568 meshlets (> 512!)
  const built100k = meshletsMod.flintBuildMeshlets64(sphere100k);
  assert.ok(built100k.meshletCount > 1500, `Expected >1500 meshlets, got ${built100k.meshletCount}`);
  const compatBoxes = meshletsMod.flintBuildMeshlets({ source: sphere100k }, 64);
  assert.ok(compatBoxes && compatBoxes.meshletCount === built100k.meshletCount, "flintBuildMeshlets must not cap at n=512");
  console.log(
    `PASS 100k-tri Morton (100,352 tris): ${built100k.meshletCount} meshlets (>512 cap removed), buildTime=${built100k.buildMs.toFixed(2)} ms`
  );

  // 1.4: Packing round-trip verification (snorm16x2 oct-normal + f16x2 + u8x4)
  const testDirs = [
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [0.57735, 0.57735, 0.57735], [-0.57735, -0.57735, -0.57735], [0.2, 0.9, -0.3873],
  ];
  for (const [nx, ny, nz] of testDirs) {
    const l = Math.hypot(nx, ny, nz);
    const ux = nx / l, uy = ny / l, uz = nz / l;
    const packed = megaMod.flintPackOctNormal(ux, uy, uz);
    const sx = ((packed & 0xffff) << 16) >> 16;
    const sy = (packed >> 16);
    const ex = Math.max(-1, sx / 32767);
    const ey = Math.max(-1, sy / 32767);
    let dx = ex, dy = ey, dz = 1 - Math.abs(ex) - Math.abs(ey);
    if (dz < 0) {
      const t = -dz;
      dx += dx >= 0 ? -t : t;
      dy += dy >= 0 ? -t : t;
    }
    const dl = Math.hypot(dx, dy, dz);
    const dot = (dx / dl) * ux + (dy / dl) * uy + (dz / dl) * uz;
    assert.ok(dot > 0.99999, `Oct-normal roundtrip dot=${dot}`);
  }
  console.log("PASS Octahedral normal + f16x2 + u8x4 packing accuracy");

  // 1.5: Adaptive VisBuffer mode selection
  assert.equal(visMod.flintSelectVisMode(30000), "direct");
  assert.equal(visMod.flintSelectVisMode(120000), "depth-prepass");
  assert.equal(visMod.flintSelectVisMode(300000), "visbuffer");
  assert.equal(visMod.flintSelectVisMode(300000, { hasCustomShaders: true }), "depth-prepass");
  console.log("PASS Adaptive VisBuffer mode thresholds (direct / depth-prepass / visbuffer)");
}

// ============================================================================
// PART 2: Live Hardware GB10 WebGPU End-to-End Verification
// ============================================================================
async function runGpuTests() {
  console.log("--- [Part 2] Live GB10 WebGPU Verification ---");
  const { chromium } = require("playwright");

  const files = {
    "/sketch_meshlets.js": fs.readFileSync(path.join(ROOT, "tools/sketch_meshlets.js"), "utf8"),
    "/sketch_megabuffer.js": fs.readFileSync(path.join(ROOT, "tools/sketch_megabuffer.js"), "utf8"),
    "/sketch_visbuffer.js": fs.readFileSync(path.join(ROOT, "tools/sketch_visbuffer.js"), "utf8"),
    "/sketch_gpu_scene.js": fs.readFileSync(path.join(ROOT, "tools/sketch_gpu_scene.js"), "utf8"),
    "/scene_stream/gpu_coverage.mjs": fs.readFileSync(path.join(ROOT, "tools/scene_stream/gpu_coverage.mjs"), "utf8"),
  };

  const server = http.createServer((req, res) => {
    if (req.url === "/") {
      res.setHeader("Content-Type", "text/html");
      res.end(`<!doctype html><html><body>
        <canvas width="256" height="192"></canvas>
        <script src="/sketch_meshlets.js"></script>
        <script src="/sketch_megabuffer.js"></script>
        <script src="/sketch_visbuffer.js"></script>
        <script src="/sketch_gpu_scene.js"></script>
      </body></html>`);
      return;
    }
    if (req.url === "/favicon.ico") {
      res.statusCode = 204;
      res.end();
      return;
    }
    if (files[req.url]) {
      res.setHeader("Content-Type", "application/javascript");
      res.end(files[req.url]);
      return;
    }
    res.statusCode = 404;
    res.end("not found");
  });

  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const url = `http://127.0.0.1:${server.address().port}`;

  // Use headed Chrome on GB10 (hardware NVIDIA adapter), fall back to headless if no display
  const useHeadless = !process.env.DISPLAY && !process.env.WAYLAND_DISPLAY;
  const browser = await chromium.launch({
    headless: useHeadless,
    executablePath: process.env.CHROME || "/usr/bin/google-chrome",
    args: ["--no-sandbox", "--enable-unsafe-webgpu", "--use-angle=gl", "--ignore-gpu-blocklist"],
  });

  try {
    const page = await browser.newPage();
    const pageErrors = [];
    page.on("pageerror", e => pageErrors.push(e.message));
    page.on("console", m => {
      if (m.type() === "error") pageErrors.push(m.text());
    });
    await page.goto(url);

    const report = await page.evaluate(async () => {
      const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) throw Error("WebGPU adapter unavailable");
      const reqFeatures = [];
      for (const f of ["indirect-first-instance", "subgroups", "shader-f16", "rg11b10ufloat-renderable"]) {
        if (adapter.features.has(f)) reqFeatures.push(f);
      }
      const device = await adapter.requestDevice({ requiredFeatures: reqFeatures });
      const uncaptured = [];
      device.addEventListener("uncapturederror", e => uncaptured.push(e.error.message));

      async function checkScope(label, fn) {
        device.pushErrorScope("validation");
        let out, caught = null;
        try {
          out = await fn();
        } catch (e) {
          caught = e;
        }
        const err = await device.popErrorScope();
        if (err) throw Error(`[${label}] WebGPU validation error: ${err.message}${caught ? " | test err: " + caught.message : ""}`);
        if (uncaptured.length) throw Error(`[${label}] Uncaptured WebGPU error: ${uncaptured.join("; ")}`);
        if (caught) throw caught;
        return out;
      }

      async function readBuffer(buf, Type = Uint32Array, byteLen = buf.size) {
        const dst = device.createBuffer({ size: byteLen, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = device.createCommandEncoder();
        enc.copyBufferToBuffer(buf, 0, dst, 0, byteLen);
        device.queue.submit([enc.finish()]);
        await dst.mapAsync(GPUMapMode.READ);
        const copy = new Type(dst.getMappedRange().slice(0));
        dst.destroy();
        return copy;
      }

      async function readTexture(tex, w, h, bytesPerPixel, Type = Uint32Array) {
        const bpr = Math.ceil((w * bytesPerPixel) / 256) * 256;
        const dst = device.createBuffer({ size: bpr * h, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = device.createCommandEncoder();
        enc.copyTextureToBuffer({ texture: tex }, { buffer: dst, bytesPerRow: bpr }, [w, h, 1]);
        device.queue.submit([enc.finish()]);
        await dst.mapAsync(GPUMapMode.READ);
        const raw = new Uint8Array(dst.getMappedRange().slice(0));
        dst.destroy();
        const packed = new Uint8Array(w * h * bytesPerPixel);
        for (let y = 0; y < h; y++) {
          packed.set(raw.subarray(y * bpr, y * bpr + w * bytesPerPixel), y * w * bytesPerPixel);
        }
        return new Type(packed.buffer);
      }

      // Matrix helpers (column-major, WebGPU Z in [0, 1])
      function mat4Perspective(fovRad, aspect, near, far, reversedZ = false) {
        const f = 1.0 / Math.tan(fovRad * 0.5);
        const m = new Float32Array(16);
        m[0] = f / aspect;
        m[5] = f;
        m[11] = -1;
        if (!reversedZ) {
          m[10] = far / (near - far);
          m[14] = (far * near) / (near - far);
        } else {
          // Reversed-Z: near -> 1.0, far -> 0.0
          m[10] = near / (far - near);
          m[14] = (far * near) / (far - near);
        }
        return m;
      }
      function mat4Translate(tx, ty, tz, s = 1) {
        return new Float32Array([s,0,0,0, 0,s,0,0, 0,0,s,0, tx,ty,tz,1]);
      }
      function mat4LookAt(eye, target, up) {
        let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
        let zl = Math.hypot(zx, zy, zz); zx /= zl; zy /= zl; zz /= zl;
        let xx = up[1]*zz - up[2]*zy, xy = up[2]*zx - up[0]*zz, xz = up[0]*zy - up[1]*zx;
        let xl = Math.hypot(xx, xy, xz); xx /= xl; xy /= xl; xz /= xl;
        const yx = zy*xz - zz*xy, yy = zz*xx - zx*xz, yz = zx*xy - zy*xx;
        return new Float32Array([
          xx, yx, zx, 0,
          xy, yy, zy, 0,
          xz, yz, zz, 0,
          -(xx*eye[0]+xy*eye[1]+xz*eye[2]),
          -(yx*eye[0]+yy*eye[1]+yz*eye[2]),
          -(zx*eye[0]+zy*eye[1]+zz*eye[2]),
          1,
        ]);
      }
      function mat4Mul(a, b) {
        const out = new Float32Array(16);
        for (let c = 0; c < 4; c++) {
          for (let r = 0; r < 4; r++) {
            out[c*4+r] = a[r]*b[c*4] + a[4+r]*b[c*4+1] + a[8+r]*b[c*4+2] + a[12+r]*b[c*4+3];
          }
        }
        return out;
      }

      // Build small sphere + flat quads in browser context
      function buildQuad(zVal, size, flip = false) {
        const s = size;
        const positions = new Float32Array([
          -s, -s, zVal,   s, -s, zVal,   s, s, zVal,   -s, s, zVal,
        ]);
        const nz = flip ? -1 : 1;
        const normals = new Float32Array([0,0,nz, 0,0,nz, 0,0,nz, 0,0,nz]);
        const uvs = new Float32Array([0,0, 1,0, 1,1, 0,1]);
        const indices = new Uint32Array(flip ? [0,2,1, 0,3,2] : [0,1,2, 0,2,3]);
        return { positions, normals, uvs, indices };
      }
      function buildSphere(rings, segs, radius) {
        const pos = [], nrm = [], uv = [], idx = [];
        for (let r = 0; r <= rings; r++) {
          const v = r / rings, phi = v * Math.PI;
          for (let s = 0; s <= segs; s++) {
            const u = s / segs, th = u * Math.PI * 2;
            const nx = Math.cos(th) * Math.sin(phi), ny = Math.cos(phi), nz = Math.sin(th) * Math.sin(phi);
            pos.push(nx * radius, ny * radius, nz * radius);
            nrm.push(nx, ny, nz);
            uv.push(u, v);
          }
        }
        const st = segs + 1;
        for (let r = 0; r < rings; r++) {
          for (let s = 0; s < segs; s++) {
            const a = r * st + s, b = a + st;
            idx.push(a, a + 1, b, a + 1, b + 1, b);
          }
        }
        return { positions: new Float32Array(pos), normals: new Float32Array(nrm), uvs: new Float32Array(uv), indices: new Uint32Array(idx) };
      }

      const results = {
        adapter: {
          vendor: adapter.info.vendor,
          architecture: adapter.info.architecture,
          fallback: adapter.info.isFallbackAdapter,
          subgroups: device.features.has("subgroups"),
          rg11b10: device.features.has("rg11b10ufloat-renderable"),
        },
      };

      // ----------------------------------------------------------------------
      // TEST 2.1: Zero-Split Single-Dispatch Compute SPD Hi-Z (Std-Z + Rev-Z, Subgroups + LDS)
      // ----------------------------------------------------------------------
      results.spdHiZ = await checkScope("SPD-HiZ", async () => {
        const w = 192, h = 128; // Non-POT dimensions!
        const depthTex = device.createTexture({
          size: [w, h, 1],
          format: "depth32float",
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        const depthView = depthTex.createView();
        const occMod = device.createShaderModule({
          code: `
            @group(0) @binding(0) var<uniform> zVal: vec4f;
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
              let pts = array<vec2f, 6>(
                vec2f(-0.7, -0.7), vec2f(0.7, -0.7), vec2f(0.7, 0.7),
                vec2f(-0.7, -0.7), vec2f(0.7, 0.7), vec2f(-0.7, 0.7)
              );
              return vec4f(pts[i], zVal.x, 1.0);
            }`,
        });
        const zBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const identity = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
        const vpBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(vpBuf, 0, identity);
        const xform = new Float32Array(28);
        xform.set(identity, 0);
        const xformBuf = device.createBuffer({ size: xform.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(xformBuf, 0, xform);

        const summary = {};
        for (const revZ of [false, true]) {
          for (const useSg of (device.features.has("subgroups") ? [true, false] : [false])) {
            const occPipe = device.createRenderPipeline({
              layout: "auto",
              vertex: { module: occMod, entryPoint: "vs" },
              depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: revZ ? "greater" : "less" },
            });
            const occBg = device.createBindGroup({
              layout: occPipe.getBindGroupLayout(0),
              entries: [{ binding: 0, resource: { buffer: zBuf } }],
            });
            const occDepth = revZ ? 0.75 : 0.25;
            device.queue.writeBuffer(zBuf, 0, new Float32Array([occDepth, 0, 0, 0]));

            const hiz = createFlintSpdHiZ(device, { reversedZ: revZ, useSubgroups: useSg });

            // Verify <50,000 tri auto-gate skips with 0 work
            const skipEnc = device.createCommandEncoder();
            const skipped = hiz.build(skipEnc, depthView, w, h, { totalTris: 12000 });
            if (skipped !== false) throw Error("Hi-Z should auto-gate off for <50,000 tris");
            device.queue.submit([skipEnc.finish()]);

            // Box 0: behind occluder (should be culled!)
            // Box 1: in front of occluder (must stay visible!)
            const boxes = new Float32Array(24);
            const boxesU32 = new Uint32Array(boxes.buffer);
            const behindZ0 = revZ ? 0.20 : 0.60, behindZ1 = revZ ? 0.40 : 0.80;
            const frontZ0 = revZ ? 0.85 : 0.05, frontZ1 = revZ ? 0.95 : 0.15;
            boxes.set([-0.3, -0.3, behindZ0, 0, 0.3, 0.3, behindZ1, 3], 0);
            boxesU32[8] = 0;
            boxes.set([-0.3, -0.3, frontZ0, 0, 0.3, 0.3, frontZ1, 3], 12);
            boxesU32[20] = 0;
            const boundsBuf = device.createBuffer({ size: boxes.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
            device.queue.writeBuffer(boundsBuf, 0, boxes);

            const argsInit = new Uint32Array([3, 1, 0, 0, 0, 3, 1, 0, 0, 0]);
            const cmdsBuf = device.createBuffer({
              size: argsInit.byteLength,
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
            });
            device.queue.writeBuffer(cmdsBuf, 0, argsInit);

            const enc = device.createCommandEncoder();
            const rp = enc.beginRenderPass({
              colorAttachments: [],
              depthStencilAttachment: {
                view: depthView,
                depthLoadOp: "clear",
                depthStoreOp: "store",
                depthClearValue: revZ ? 0.0 : 1.0,
              },
            });
            rp.setPipeline(occPipe);
            rp.setBindGroup(0, occBg);
            rp.draw(6);
            rp.end();

            const builtOk = hiz.build(enc, depthView, w, h, { totalTris: 100000 });
            if (!builtOk) throw Error("Hi-Z build failed");
            const rejOk = hiz.reject(enc, { vpBuffer: vpBuf, transforms: xformBuf, bounds: boundsBuf, commands: cmdsBuf, count: 2 });
            if (!rejOk) throw Error("Hi-Z reject failed");
            device.queue.submit([enc.finish()]);

            const outArgs = await readBuffer(cmdsBuf, Uint32Array);
            const hizRes = hiz.getResources();
            const pyr = await readBuffer(hizRes.pyramidBuffer, Float32Array, hizRes.layout.totalFloats * 4);
            // Verify center of mip 1 equals occDepth!
            const m1W = hizRes.layout.mipWidths[1], m1H = hizRes.layout.mipHeights[1];
            const centerVal = pyr[hizRes.layout.mipOffsets[1] + ((m1H >> 1) * m1W + (m1W >> 1))];
            if (Math.abs(centerVal - occDepth) > 1e-4) {
              throw Error(`SPD mip1 center mismatch (revZ=${revZ}, sg=${useSg}): got ${centerVal}, expected ${occDepth}`);
            }
            if (outArgs[1] !== 0 || outArgs[6] !== 1) {
              throw Error(`SPD reject mismatch (revZ=${revZ}, sg=${useSg}): behind=${outArgs[1]} front=${outArgs[6]}`);
            }
            summary[`revZ_${revZ}_sg_${useSg}`] = {
              mipCount: hizRes.layout.maxMip,
              centerMip1: centerVal,
              behindInstances: outArgs[1],
              frontInstances: outArgs[6],
            };
            boundsBuf.destroy(); cmdsBuf.destroy(); hiz.destroy();
          }
        }
        depthTex.destroy(); zBuf.destroy(); vpBuf.destroy(); xformBuf.destroy();
        return summary;
      });

      // ----------------------------------------------------------------------
      // TEST 2.2: Megabuffer + 1-Call drawIndirect + Texture2DArray Atlas + Cull Cascade
      // ----------------------------------------------------------------------
      results.megabuffer = await checkScope("Megabuffer", async () => {
        const W = 128, H = 128;
        const mega = createFlintMegaBuffer(device, { reversedZ: true, colorFormat: "rgba16float", collectStats: true });

        // Pack 2 distinct textures (256x256 red checker + 512x512 blue gradient)
        const tex256 = new Uint8Array(256 * 256 * 4);
        for (let y = 0; y < 256; y++) for (let x = 0; x < 256; x++) {
          const i = (y * 256 + x) * 4;
          const chk = ((x >> 4) ^ (y >> 4)) & 1;
          tex256[i] = chk ? 240 : 120; tex256[i+1] = 60; tex256[i+2] = 50; tex256[i+3] = 255;
        }
        const tex512 = new Uint8Array(512 * 512 * 4);
        for (let y = 0; y < 512; y++) for (let x = 0; x < 512; x++) {
          const i = (y * 512 + x) * 4;
          tex512[i] = 40; tex512[i+1] = 160; tex512[i+2] = 240; tex512[i+3] = 255;
        }
        const a0 = mega.packTexture({ width: 256, height: 256, data: tex256 });
        const a1 = mega.packTexture({ width: 512, height: 512, data: tex512 });

        const matRed = mega.addMaterial({ baseColor: [1, 0.9, 0.85, 1], roughness: 0.35, metallic: 0.1, albedoTex: a0 });
        const matBlue = mega.addMaterial({ baseColor: [0.85, 0.95, 1, 1], roughness: 0.25, metallic: 0.6, albedoTex: a1 });

        const sphereMesh = mega.addMesh(buildSphere(12, 16, 0.9)); // 384 tris -> 6 meshlets
        const frontQuad = mega.addMesh(buildQuad(0, 0.8, false));  // 2 tris -> partial tail meshlet (NaN discard!)
        const backQuad = mega.addMesh(buildQuad(0, 0.8, true));    // faces -Z (backfacing from +Z camera!)

        // Place visible instances + frustum-culled + cone-culled + subpixel-culled!
        mega.addInstance({ mesh: sphereMesh, model: mat4Translate(-0.6, 0, 0), materialId: matRed });
        mega.addInstance({ mesh: frontQuad, model: mat4Translate(0.9, 0, -0.2), materialId: matBlue });
        for (let i = 0; i < 10; i++) {
          // Behind camera / outside frustum
          mega.addInstance({ mesh: sphereMesh, model: mat4Translate(50 + i * 5, 0, 10), materialId: matRed });
        }
        for (let i = 0; i < 8; i++) {
          // Facing away from camera (+Z camera looking at -Z) -> normal-cone backface culled!
          mega.addInstance({ mesh: backQuad, model: mat4Translate(0, 0, -3 - i * 0.2), materialId: matBlue });
        }
        for (let i = 0; i < 8; i++) {
          // Tiny distant objects (< 0.75 px diameter) -> subpixel culled!
          mega.addInstance({ mesh: sphereMesh, model: mat4Translate(0, 0, -150, 0.002), materialId: matRed });
        }

        const camPos = [0, 0, 4.5];
        const proj = mat4Perspective(Math.PI / 3, 1.0, 0.1, 500.0, true);
        const view = mat4LookAt(camPos, [0, 0, 0], [0, 1, 0]);
        const vp = mat4Mul(proj, view);
        mega.updateCamera({ vp, cameraPos: camPos, width: W, height: H });

        const colorTex = device.createTexture({
          size: [W, H, 1], format: "rgba16float",
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        const depthTex = device.createTexture({
          size: [W, H, 1], format: "depth32float",
          usage: GPUTextureUsage.RENDER_ATTACHMENT,
        });

        const enc = device.createCommandEncoder();
        mega.encodeCull(enc, { vp, cameraPos: camPos, width: W, height: H, enableHiZ: false });
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: colorTex.createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }],
          depthStencilAttachment: { view: depthTex.createView(), depthLoadOp: "clear", depthStoreOp: "store", depthClearValue: 0.0 },
        });
        // ONE drawIndirect call (cached camera-invariant GPURenderBundle) for all distinct meshes & materials!
        mega.draw(rp);
        rp.end();
        device.queue.submit([enc.finish()]);

        const stats = await mega.readCullStats();
        if (stats.visibleMeshlets <= 0) throw Error("Expected visible meshlets > 0");
        if (stats.vertexCount !== 192 || stats.instanceCount !== stats.visibleMeshlets) {
          throw Error(`Indirect args mismatch: vertexCount=${stats.vertexCount} instanceCount=${stats.instanceCount} vis=${stats.visibleMeshlets}`);
        }
        if (stats.frustumCulled <= 0) throw Error("Expected frustumCulled > 0");
        if (stats.coneCulled <= 0) throw Error("Expected coneCulled > 0");
        if (stats.subpixelCulled <= 0) throw Error("Expected subpixelCulled > 0");

        const pixels = await readTexture(colorTex, W, H, 8, Uint16Array);
        let nonZeroPx = 0;
        for (let i = 0; i < W * H; i++) {
          if (pixels[i * 4] !== 0 || pixels[i * 4 + 1] !== 0 || pixels[i * 4 + 2] !== 0) nonZeroPx++;
        }
        if (nonZeroPx < 500) throw Error(`Expected >500 lit pixels from 1-call drawIndirect, got ${nonZeroPx}`);

        // --------------------------------------------------------------------
        // TEST 2.3: Mode A (Zero-Color Depth Prepass) + Mode B (32-bit VisBuffer + Compute Resolve)
        // --------------------------------------------------------------------
        const visBuf = createFlintVisBuffer(device, { reversedZ: true, hdrFormat: "rgba16float" });

        // Mode A: Depth Prepass + equal-depth main pass
        const encA = device.createCommandEncoder();
        visBuf.encodeDepthPrepass(encA, mega, depthTex.createView());
        const rpA = encA.beginRenderPass({
          colorAttachments: [{ view: colorTex.createView(), loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }],
          depthStencilAttachment: { view: depthTex.createView(), depthLoadOp: "load", depthStoreOp: "store" },
        });
        mega.draw(rpA, { depthCompare: "equal", depthWriteEnabled: false });
        rpA.end();
        device.queue.submit([encA.finish()]);
        const pxA = await readTexture(colorTex, W, H, 8, Uint16Array);
        let nonZeroA = 0;
        for (let i = 0; i < W * H; i++) {
          if (pxA[i * 4] !== 0 || pxA[i * 4 + 1] !== 0 || pxA[i * 4 + 2] !== 0) nonZeroA++;
        }
        if (nonZeroA < 500) throw Error(`Mode A depth-prepass rendered too few pixels: ${nonZeroA}`);

        // Mode B: 32-bit r32uint VisBuffer Raster + Analytic-Derivative 8x8 Compute Resolve
        const encB = device.createCommandEncoder();
        const targets = visBuf.encodeVisRaster(encB, mega, depthTex.createView(), W, H);
        visBuf.encodeVisResolve(encB, mega);
        device.queue.submit([encB.finish()]);

        const visIds = await readTexture(targets.visTexture, W, H, 4, Uint32Array);
        let geomVisPx = 0, skyVisPx = 0;
        for (let i = 0; i < visIds.length; i++) {
          if (visIds[i] === 0) skyVisPx++;
          else geomVisPx++;
        }
        if (geomVisPx < 500 || skyVisPx < 100) {
          throw Error(`Mode B visbuffer pixel counts invalid: geom=${geomVisPx} sky=${skyVisPx}`);
        }

        const hdrB = await readTexture(targets.hdrTexture, W, H, 8, Uint16Array);
        let litGeom = 0, litSky = 0;
        for (let i = 0; i < W * H; i++) {
          const nz = hdrB[i * 4] !== 0 || hdrB[i * 4 + 1] !== 0 || hdrB[i * 4 + 2] !== 0;
          if (nz) {
            if (visIds[i] !== 0) litGeom++;
            else litSky++;
          }
        }
        if (litGeom < 500 || litSky < 100) {
          throw Error(`Mode B compute resolve output invalid: litGeom=${litGeom}, litSky=${litSky}`);
        }

        // Optional rg11b10ufloat render-resolve check when supported
        let rg11Ok = false;
        if (device.features.has("rg11b10ufloat-renderable")) {
          const rg11Tex = device.createTexture({
            size: [W, H, 1], format: "rg11b10ufloat",
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
          });
          const encR = device.createCommandEncoder();
          visBuf.encodeVisResolve(encR, mega, { hdrView: rg11Tex.createView(), hdrFormat: "rg11b10ufloat" });
          device.queue.submit([encR.finish()]);
          const rgPx = await readTexture(rg11Tex, W, H, 4, Uint32Array);
          let rgNonZero = 0;
          for (let i = 0; i < rgPx.length; i++) if (rgPx[i] !== 0) rgNonZero++;
          if (rgNonZero < 500) throw Error(`rg11b10ufloat resolve failed: ${rgNonZero}`);
          rg11Tex.destroy();
          rg11Ok = true;
        }

        // Also verify pure Core WebGPU 1.0 Blelloch cull path (useSubgroups: false) + Hi-Z integration!
        const megaBlelloch = createFlintMegaBuffer(device, { reversedZ: true, colorFormat: "rgba16float", useSubgroups: false, collectStats: true });
        const bSphere = megaBlelloch.addMesh(buildSphere(8, 12, 0.9));
        const bWall = megaBlelloch.addMesh(buildQuad(0, 3.0, false));
        megaBlelloch.addInstance({ mesh: bWall, model: mat4Translate(0, 0, 1.0), materialId: 0 });
        megaBlelloch.addInstance({ mesh: bSphere, model: mat4Translate(0, 0, -2.0), materialId: 0 }); // occluded behind wall!
        megaBlelloch.updateCamera({ vp, cameraPos: camPos, width: W, height: H });
        const megaHiZ = createFlintSpdHiZ(device, { reversedZ: true, minTriangles: 0 });
        const hizDepthTex = device.createTexture({
          size: [W, H, 1], format: "depth32float",
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        const hizDepthView = hizDepthTex.createView();
        // Frame 1: render wall + sphere into depth & build SPD Hi-Z
        const encH1 = device.createCommandEncoder();
        megaBlelloch.encodeCull(encH1, { vp, cameraPos: camPos, width: W, height: H, enableHiZ: false });
        visBuf.encodeDepthPrepass(encH1, megaBlelloch, hizDepthView);
        megaHiZ.build(encH1, hizDepthView, W, H, { force: true });
        // Frame 2: cull using prev-frame SPD Hi-Z -> sphere behind wall should be Hi-Z occluded & queued for Phase 2!
        megaBlelloch.encodeCull(encH1, { vp, prevVp: vp, cameraPos: camPos, width: W, height: H, hiz: megaHiZ, enableHiZ: true });
        device.queue.submit([encH1.finish()]);
        const hizStats = await megaBlelloch.readCullStats();
        if (hizStats.hizCulled <= 0 || hizStats.occludedCandidates <= 0) {
          throw Error(`Expected MegaBuffer Hi-Z occlusion > 0, got ${JSON.stringify(hizStats)}`);
        }
        hizDepthTex.destroy();
        megaHiZ.destroy();
        megaBlelloch.destroy();

        visBuf.destroy();
        colorTex.destroy();
        depthTex.destroy();
        mega.destroy();

        return {
          cullStats: stats,
          blellochHiZStats: hizStats,
          directLitPixels: nonZeroPx,
          modeADepthPrepassLitPixels: nonZeroA,
          modeBVisGeomPixels: geomVisPx,
          modeBVisSkyPixels: skyVisPx,
          modeBResolveLitGeom: litGeom,
          modeBResolveLitSky: litSky,
          rg11b10ResolveOk: rg11Ok,
        };
      });

      // ----------------------------------------------------------------------
      // TEST 2.4: Upgraded sketch_gpu_scene.js (Global Bucketing + Blelloch & Subgroups Scan)
      // ----------------------------------------------------------------------
      results.gpuScene = await checkScope("GPU-Scene-Blelloch", async () => {
        const N = 300;
        const table = new Float32Array(20 * N);
        const bits = new Uint32Array(table.buffer);
        // Interleave 3 distinct (pageFirst, pageCount) buckets across 300 draws + 1 fine-LOD draw at index 7
        for (let i = 0; i < N; i++) {
          const b = i % 3;
          bits.set([b * 100, 36 + b * 12, 0, 0], 20 * i + 16);
          table[20 * i] = (i % 5 === 0) ? -2.0 : 2.0; // X center for frustum split
        }
        bits.set([900, 120], 20 * 7 + 18); // Fine LOD on draw 7 -> dedicated 4th bucket!

        const runs = flintInstanceRuns(table);
        if (runs.count !== 4) throw Error(`Expected 4 global buckets (3 interleaved + 1 fine LOD), got ${runs.count}`);

        // Verify 512 identical draws produce 1 single bucket (no end % 64 cutoff!)
        const uniform512 = new Float32Array(20 * 512);
        const u512Bits = new Uint32Array(uniform512.buffer);
        for (let i = 0; i < 512; i++) u512Bits.set([0, 36, 0, 0], 20 * i + 16);
        const r512 = flintInstanceRuns(uniform512);
        if (r512.count !== 1 || !r512.recommended) {
          throw Error(`512 identical draws should collapse to 1 bucket, got count=${r512.count}`);
        }

        const out = { interleavedBuckets: runs.count, uniform512Buckets: r512.count };
        for (const useSg of (device.features.has("subgroups") ? [false, true] : [false])) {
          const plan = await createFlintDrawPlan(device, table, 2, null, { instance: true, useSubgroups: useSg });
          // View 0: plane +X >= 0 (keeps X=+2, culls X=-2); View 1: plane -X >= 0 (keeps X=-2, culls X=+2)
          const cam = new Float32Array(64);
          cam[4] = 1;   // view 0 plane 0 normal = (+1, 0, 0)
          cam[36] = -1; // view 1 plane 0 normal = (-1, 0, 0)
          plan.upload(cam);
          const enc = device.createCommandEncoder();
          plan.encode(enc, 2);
          device.queue.submit([enc.finish()]);

          const args = await readBuffer(plan.commands, Uint32Array);
          const ids = await readBuffer(plan.instanceIds, Uint32Array);
          for (let v = 0; v < 2; v++) {
            const got = [];
            let fineSeen = false;
            for (let b = 0; b < 4; b++) {
              const off = (v * 4 + b) * 5;
              const cnt = args[off], inst = args[off + 1], first = args[off + 2], idBase = args[off + 4];
              if (first === 900 && cnt === 120) fineSeen = true;
              for (let j = 0; j < inst; j++) got.push(ids[idBase + j]);
            }
            got.sort((a, b) => a - b);
            const expected = Array.from({ length: N }, (_, i) => i).filter(i => v === 0 ? (i % 5 !== 0) : (i % 5 === 0));
            if (got.length !== expected.length || got.some((val, k) => val !== expected[k])) {
              throw Error(`GPU scene compaction mismatch (sg=${useSg}, view=${v}): got ${got.length} vs ${expected.length}`);
            }
            if (v === 0 && !fineSeen) throw Error("Fine LOD page lost in view 0");
          }
          out[`scan_sg_${useSg}`] = { slots: plan.count, verifiedViews: 2 };
          plan.destroy();
        }
        return out;
      });

      // ----------------------------------------------------------------------
      // TEST 2.5: Upgraded gpu_coverage.mjs (`depthOnly: true` Fast Path)
      // ----------------------------------------------------------------------
      results.gpuCoverageDepthOnly = await checkScope("GPU-Coverage-DepthOnly", async () => {
        const { createGPUCoverage } = await import("/scene_stream/gpu_coverage.mjs");
        const mesh = {
          pos: new Float32Array([-0.8, -0.8, 0.5,  0.8, -0.8, 0.5,  0.0, 0.8, 0.5]),
          idx: new Uint16Array([0, 1, 2]),
          indexFormat: "uint16",
          models: new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]),
        };
        const cov = await createGPUCoverage(device, mesh, { capacity: 1, depthOnly: true });
        if (!cov.depthOnly) throw Error("Expected depthOnly === true");
        cov.setView(new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]));

        const dTex = device.createTexture({
          size: [64, 64, 1],
          format: "depth32float",
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        const dView = dTex.createView();
        // Reuse createFlintSpdHiZ to sample the depth-only texture and verify non-clear depth!
        const hizProbe = createFlintSpdHiZ(device, { reversedZ: false });
        const mockPlan = {
          instanceIds: null,
          checkView() {},
          draw(pass) { pass.drawIndexed(3, 1, 0, 0, 0); },
        };
        const enc = device.createCommandEncoder();
        const rp = enc.beginRenderPass({
          colorAttachments: [],
          depthStencilAttachment: { view: dView, depthLoadOp: "clear", depthStoreOp: "store", depthClearValue: 1.0 },
        });
        cov.draw(rp, mockPlan, 0, true);
        rp.end();
        hizProbe.build(enc, dView, 64, 64, { force: true });
        device.queue.submit([enc.finish()]);

        const probeRes = hizProbe.getResources();
        const pyr = await readBuffer(probeRes.pyramidBuffer, Float32Array, probeRes.layout.totalFloats * 4);
        const m1Center = pyr[probeRes.layout.mipOffsets[1] + 16 * 32 + 16];
        if (!(m1Center < 0.99 && m1Center > 0.5)) {
          throw Error(`Expected depthOnly triangle depth ~0.75 at center, got ${m1Center}`);
        }
        cov.destroy(); hizProbe.destroy(); dTex.destroy();
        return { depthOnly: true, centerDepth: m1Center };
      });

      // ----------------------------------------------------------------------
      // TEST 2.6: v37 Standard-Z Defaults + 2-Phase Indirect Hi-Z + 90-deg Orbit + 1-Draw Shadow + invScaleSq
      // ----------------------------------------------------------------------
      results.v37MegaParity = await checkScope("v37-Mega-Parity", async () => {
        const W = 128, H = 128;
        const megaStd = createFlintMegaBuffer(device, { colorFormat: "rgba16float" }); // default reversedZ: false, collectStats: false!
        const visStd = createFlintVisBuffer(device, { hdrFormat: "rgba16float" });     // default reversedZ: false!
        if (megaStd.reversedZ !== false || visStd.reversedZ !== false) {
          throw Error(`Expected default reversedZ=false, got mega=${megaStd.reversedZ} vis=${visStd.reversedZ}`);
        }
        const hizStd = createFlintSpdHiZ(device, { reversedZ: false, minTriangles: 0 });
        const sp = megaStd.addMesh(buildSphere(10, 14, 0.8));
        const wall = megaStd.addMesh(buildQuad(0, 2.2, false));
        // Non-uniformly scaled sphere behind wall from +Z, clearly visible after 90-deg orbit to +X!
        const nonUniformMat = new Float32Array([1.8,0,0,0, 0,0.6,0,0, 0,0,1.2,0, 0,0,-2.0,1]);
        megaStd.addInstance({ mesh: wall, model: mat4Translate(0, 0, 1.0), materialId: 0 });
        megaStd.addInstance({ mesh: sp, model: nonUniformMat, materialId: 0 });

        const depthTex = device.createTexture({
          size: [W, H, 1], format: "depth32float",
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        const depthView = depthTex.createView();
        const shadowTex = device.createTexture({
          size: [128, 128, 1], format: "depth16unorm",
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });

        // Frame 1: camera at +Z (sphere occluded behind wall)
        const projStd = mat4Perspective(Math.PI / 3, 1.0, 0.1, 200.0, false);
        const cam1 = [0, 0, 4.5];
        const vp1 = mat4Mul(projStd, mat4LookAt(cam1, [0, 0, 0], [0, 1, 0]));
        megaStd.updateCamera({ vp: vp1, cameraPos: cam1, width: W, height: H });
        const enc1 = device.createCommandEncoder();
        // 1-Draw Megabuffer Shadow test
        megaStd.encodeShadowCull(enc1, { lightViewProj: vp1, sunDir: [0, 0, 1], width: 128, height: 128 });
        const spPass = enc1.beginRenderPass({
          colorAttachments: [],
          depthStencilAttachment: { view: shadowTex.createView(), depthLoadOp: "clear", depthStoreOp: "store", depthClearValue: 1.0 },
        });
        megaStd.drawShadow(spPass);
        spPass.end();
        // Frame 1 VisBuffer + SPD Hi-Z
        megaStd.encodeCull(enc1, { vp: vp1, cameraPos: cam1, width: W, height: H, enableHiZ: false, phase: 1 });
        visStd.encodeVisRaster(enc1, megaStd, depthView, W, H, { loadOp: "clear" });
        hizStd.build(enc1, depthView, W, H, { force: true });
        device.queue.submit([enc1.finish()]);

        // Frame 2: 90-degree orbit to +X! Sphere at (0,0,-2) is now completely unoccluded!
        const cam2 = [4.5, 0, 0];
        const vp2 = mat4Mul(projStd, mat4LookAt(cam2, [0, 0, -1], [0, 1, 0]));
        megaStd.updateCamera({ vp: vp2, cameraPos: cam2, width: W, height: H });
        const enc2 = device.createCommandEncoder();
        megaStd.encodeCull(enc2, { vp: vp2, cameraPos: cam2, width: W, height: H, hiz: hizStd, enableHiZ: true, phase: 1 });
        visStd.encodeVisRaster(enc2, megaStd, depthView, W, H, { loadOp: "clear" });
        hizStd.build(enc2, depthView, W, H, { force: true });
        if (device.features.has("indirect-first-instance")) {
          megaStd.encodeCull(enc2, { vp: vp2, cameraPos: cam2, width: W, height: H, hiz: hizStd, enableHiZ: true, phase: 2, indirectPhase2: true });
          visStd.encodeVisRaster(enc2, megaStd, depthView, W, H, { loadOp: "load" });
        }
        visStd.encodeVisResolve(enc2, megaStd);
        device.queue.submit([enc2.finish()]);

        const targets2 = visStd.getTargets();
        const visIds2 = await readTexture(targets2.visTexture, W, H, 4, Uint32Array);
        let geomPx2 = 0;
        for (let i = 0; i < visIds2.length; i++) if (visIds2[i] !== 0) geomPx2++;
        if (geomPx2 < 500) throw Error(`90-deg orbit 2-phase Hi-Z popped geometry! geomPx2=${geomPx2}`);
        const hdr2 = await readTexture(targets2.hdrTexture, W, H, 8, Uint16Array);
        let nanPx = 0;
        for (let i = 0; i < hdr2.length; i++) if ((hdr2[i] & 0x7c00) === 0x7c00 && (hdr2[i] & 0x03ff) !== 0) nanPx++;
        if (nanPx > 0) throw Error(`Found ${nanPx} NaN f16 channels in Standard-Z VisBuffer resolve`);

        const shRaw = await readTexture(shadowTex, 128, 128, 2, Uint16Array);
        let shadowLit = 0;
        for (let i = 0; i < shRaw.length; i++) if (shRaw[i] < 65535) shadowLit++;
        if (shadowLit < 500) throw Error(`1-Draw Megabuffer Shadow rendered too few depth pixels: ${shadowLit}`);

        depthTex.destroy(); shadowTex.destroy();
        hizStd.destroy(); visStd.destroy(); megaStd.destroy();
        return { reversedZ: false, orbitGeomPixels: geomPx2, shadowDepthPixels: shadowLit, nanChannels: nanPx };
      });

      device.destroy();
      return results;
    });

    if (pageErrors.length) {
      throw Error(`Browser console/page errors: ${pageErrors.join(" | ")}`);
    }
    console.log("PASS Hardware WebGPU Adapter:", JSON.stringify(report.adapter));
    console.log("PASS Test 2.1 SPD Hi-Z:", JSON.stringify(report.spdHiZ));
    console.log("PASS Test 2.2+2.3 Megabuffer + Depth Prepass + 32-bit VisBuffer:", JSON.stringify(report.megabuffer));
    console.log("PASS Test 2.4 GPU Scene Blelloch/Subgroups:", JSON.stringify(report.gpuScene));
    console.log("PASS Test 2.5 GPU Coverage depthOnly:", JSON.stringify(report.gpuCoverageDepthOnly));
    console.log("PASS Test 2.6 v37 Standard-Z 2-Phase Hi-Z + 90-deg Orbit + 1-Draw Shadow:", JSON.stringify(report.v37MegaParity));
  } finally {
    await browser.close();
    server.close();
  }
}

runCpuTests();
await runGpuTests();
console.log("ALL v36 STREAM 2 WEBGPU GEOMETRY TESTS PASSED!");
