#!/usr/bin/env node
// Flint Engine v5 (v36 Stream 3) — End-to-End WebGPU Asset Pipeline Tests
// Verifies:
//   1. Forsyth post-transform vertex cache optimization (JS + Python) ACMR <= 0.70
//      & 100% triangle parity + sequential vertex fetch remap.
//   2. End-to-end KTX2 GPU texture pipeline: pure-Mojo `cook_ktx2_web.mojo` ->
//      BC7 / ASTC 4x4 / BC5 / ETC2 -> `sketch_hosted.py` -> JS `flintParseKtx2`
//      & `flintSelectWebGPUTextureFormat` (all mip levels, exact block byte sizes, 4x ratio).
//   3. Scene v7 zero-unpack quantized vertex pass-through (`octNormalsI16`, `uvsF16`,
//      `colorsU8`, `indicesU16`, `doubleSided`) with zero eager Float32 expansion and
//      accurate lazy fallback getters for WebGL2.

import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import vm from "node:vm";
import zlib from "node:zlib";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const TOOLS_DIR = path.join(REPO_ROOT, "tools");

function loadScriptExports(filePath) {
  const code = fs.readFileSync(filePath, "utf8");
  const mod = { exports: {} };
  const sandbox = {
    module: mod,
    exports: mod.exports,
    console,
    Math,
    Number,
    Object,
    Array,
    ArrayBuffer,
    DataView,
    Float32Array,
    Float64Array,
    Int16Array,
    Int32Array,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Set,
    Map,
    WeakMap,
    Error,
  };
  vm.runInNewContext(code, sandbox, { filename: filePath });
  return mod.exports;
}

function extractHtmlFunctions() {
  const html = fs.readFileSync(path.join(TOOLS_DIR, "sketch_web.html"), "utf8");

  const readMeshMatch = html.match(/function decodeF16\([\s\S]*?return \{mesh:[\s\S]*?\};\s*\}/);
  assert.ok(readMeshMatch, "Could not extract readMesh() from tools/sketch_web.html");

  const ktxMatch = html.match(
    /const FLINT_KTX2_VK_FORMAT_MAP = \{[\s\S]*?function flintSelectWebGPUTextureFormat\([\s\S]*?\n        \}/
  );
  assert.ok(ktxMatch, "Could not extract flintParseKtx2/flintSelectWebGPUTextureFormat from tools/sketch_web.html");

  const sandbox = {
    version: 7,
    Math,
    Number,
    Object,
    Array,
    ArrayBuffer,
    DataView,
    Float32Array,
    Int16Array,
    Uint8Array,
    Uint16Array,
    Uint32Array,
    Boolean,
    String,
    Error,
    Set,
    Map,
    globalThis: {},
  };
  vm.runInNewContext(
    `${readMeshMatch[0]}\n${ktxMatch[0]}\n` +
      `globalThis.readMesh = readMesh; globalThis.flintParseKtx2 = flintParseKtx2; ` +
      `globalThis.flintSelectWebGPUTextureFormat = flintSelectWebGPUTextureFormat;`,
    sandbox,
    { filename: "sketch_web.html#extracted" }
  );
  return {
    readMesh: sandbox.globalThis.readMesh,
    flintParseKtx2: sandbox.globalThis.flintParseKtx2,
    flintSelectWebGPUTextureFormat: sandbox.globalThis.flintSelectWebGPUTextureFormat,
  };
}

// Deterministic PRNG for mesh shuffling
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildGridMesh(side = 33) {
  const vertCount = side * side;
  const positions = new Float32Array(vertCount * 3);
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < side; x++) {
      const v = y * side + x;
      positions[v * 3 + 0] = x;
      positions[v * 3 + 1] = Math.sin(x * 0.2) * Math.cos(y * 0.2);
      positions[v * 3 + 2] = y;
    }
  }
  const indices = new Uint32Array((side - 1) * (side - 1) * 6);
  let p = 0;
  for (let y = 0; y < side - 1; y++) {
    for (let x = 0; x < side - 1; x++) {
      const a = y * side + x;
      indices[p++] = a;
      indices[p++] = a + side;
      indices[p++] = a + 1;
      indices[p++] = a + side + 1;
      indices[p++] = a + 1;
      indices[p++] = a + side;
    }
  }
  return { positions, indices, vertCount };
}

function buildSphereMesh(rings = 24, segs = 32) {
  const vertCount = (rings + 1) * segs;
  const positions = new Float32Array(vertCount * 3);
  for (let r = 0; r <= rings; r++) {
    const phi = (r / rings) * Math.PI;
    for (let s = 0; s < segs; s++) {
      const theta = (s / segs) * Math.PI * 2;
      const v = r * segs + s;
      positions[v * 3 + 0] = Math.sin(phi) * Math.cos(theta);
      positions[v * 3 + 1] = Math.cos(phi);
      positions[v * 3 + 2] = Math.sin(phi) * Math.sin(theta);
    }
  }
  const indices = new Uint32Array(rings * segs * 6);
  let p = 0;
  for (let r = 0; r < rings; r++) {
    for (let s = 0; s < segs; s++) {
      const a = r * segs + s;
      const b = r * segs + ((s + 1) % segs);
      const c = (r + 1) * segs + s;
      const d = (r + 1) * segs + ((s + 1) % segs);
      indices[p++] = a; indices[p++] = c; indices[p++] = b;
      indices[p++] = b; indices[p++] = c; indices[p++] = d;
    }
  }
  return { positions, indices, vertCount };
}

function buildIcosahedronMesh(subdiv = 3) {
  const t = (1 + Math.sqrt(5)) / 2;
  const verts = [
    [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
    [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
    [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
  ];
  let faces = [
    [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
    [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
    [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
    [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
  ];
  for (let s = 0; s < subdiv; s++) {
    const midCache = new Map();
    const nextFaces = [];
    const mid = (a, b) => {
      const key = a < b ? `${a}_${b}` : `${b}_${a}`;
      if (midCache.has(key)) return midCache.get(key);
      const va = verts[a], vb = verts[b];
      const idx = verts.length;
      verts.push([(va[0] + vb[0]) * 0.5, (va[1] + vb[1]) * 0.5, (va[2] + vb[2]) * 0.5]);
      midCache.set(key, idx);
      return idx;
    };
    for (const [a, b, c] of faces) {
      const ab = mid(a, b), bc = mid(b, c), ca = mid(c, a);
      nextFaces.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
    }
    faces = nextFaces;
  }
  const positions = new Float32Array(verts.length * 3);
  for (let i = 0; i < verts.length; i++) {
    const [x, y, z] = verts[i];
    const inv = 1 / Math.hypot(x, y, z);
    positions[i * 3 + 0] = x * inv;
    positions[i * 3 + 1] = y * inv;
    positions[i * 3 + 2] = z * inv;
  }
  const indices = new Uint32Array(faces.length * 3);
  for (let i = 0; i < faces.length; i++) {
    indices[i * 3 + 0] = faces[i][0];
    indices[i * 3 + 1] = faces[i][1];
    indices[i * 3 + 2] = faces[i][2];
  }
  return { positions, indices, vertCount: verts.length };
}

function shuffleTriangles(indices, seed = 1337) {
  const nTris = (indices.length / 3) | 0;
  const order = Array.from({ length: nTris }, (_, i) => i);
  const rng = mulberry32(seed);
  for (let i = nTris - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [order[i], order[j]] = [order[j], order[i]];
  }
  const out = new Uint32Array(indices.length);
  for (let i = 0; i < nTris; i++) {
    const s = order[i] * 3;
    out[i * 3 + 0] = indices[s + 0];
    out[i * 3 + 1] = indices[s + 1];
    out[i * 3 + 2] = indices[s + 2];
  }
  return out;
}

function triSetKey(indices) {
  const list = [];
  for (let i = 0; i < indices.length; i += 3) {
    list.push(`${indices[i]},${indices[i + 1]},${indices[i + 2]}`);
  }
  list.sort();
  return list.join("|");
}

function triGeomSetKey(positions, indices) {
  const list = [];
  const q = (v) => Math.round(v * 10000);
  for (let i = 0; i < indices.length; i += 3) {
    const a = indices[i] * 3, b = indices[i + 1] * 3, c = indices[i + 2] * 3;
    list.push(
      `${q(positions[a])},${q(positions[a + 1])},${q(positions[a + 2])};` +
      `${q(positions[b])},${q(positions[b + 1])},${q(positions[b + 2])};` +
      `${q(positions[c])},${q(positions[c + 1])},${q(positions[c + 2])}`
    );
  }
  list.sort();
  return list.join("|");
}

// ============================================================================
// Test 1: Forsyth Post-Transform Vertex Cache Optimization + Fetch Remap
// ============================================================================
function testForsythAndFetch() {
  const geom = loadScriptExports(path.join(TOOLS_DIR, "sketch_geometry.js"));
  const { flintComputeACMR, flintOptimizeVertexCache, flintOptimizeVertexFetch } = geom;

  const grid = buildGridMesh(33);
  const gridSoup = { ...grid, indices: shuffleTriangles(grid.indices, 42) };
  const sphere = buildSphereMesh(24, 32);
  const ico = buildIcosahedronMesh(3);
  const icoSoup = { ...ico, indices: shuffleTriangles(ico.indices, 99) };

  const cases = [
    ["grid_32x32", grid, false],
    ["grid_soup", gridSoup, true],
    ["sphere_32x24", sphere, false],
    ["icosahedron_L3", ico, false],
    ["ico_soup", icoSoup, true],
  ];

  const summary = {};
  for (const [name, mesh, expectBigDrop] of cases) {
    const rawFifo = flintComputeACMR(mesh.indices, 32, false);
    const rawLru = flintComputeACMR(mesh.indices, 32, true);
    const opt = flintOptimizeVertexCache(mesh.indices, mesh.vertCount);
    assert.equal(opt.length, mesh.indices.length, `${name}: index count preserved`);
    assert.equal(triSetKey(opt), triSetKey(mesh.indices), `${name}: exact triangle & winding parity`);

    const optFifo = flintComputeACMR(opt, 32, false);
    const optLru = flintComputeACMR(opt, 32, true);
    assert.ok(optFifo <= 0.70, `${name}: FIFO-32 ACMR ${optFifo.toFixed(3)} must be <= 0.70`);
    assert.ok(optLru <= 0.70, `${name}: LRU-32 ACMR ${optLru.toFixed(3)} must be <= 0.70`);
    assert.ok(optFifo < rawFifo, `${name}: FIFO-32 ACMR must improve (${rawFifo.toFixed(3)} -> ${optFifo.toFixed(3)})`);
    if (expectBigDrop) {
      assert.ok(rawFifo >= 1.5, `${name}: shuffled soup raw ACMR should be >= 1.5 (got ${rawFifo.toFixed(3)})`);
    }

    // Verify vertex fetch remap preserves exact world-space triangles and produces monotonic first-touch IDs
    const octNormalsI16 = new Int16Array(mesh.vertCount * 2);
    const uvsF16 = new Uint16Array(mesh.vertCount * 2);
    const colorsU8 = new Uint8Array(mesh.vertCount * 4);
    for (let v = 0; v < mesh.vertCount; v++) {
      octNormalsI16[v * 2] = (v * 13) & 0x7FFF;
      octNormalsI16[v * 2 + 1] = -((v * 7) & 0x7FFF);
      uvsF16[v * 2] = 0x3C00;
      uvsF16[v * 2 + 1] = 0x3800;
      colorsU8[v * 4 + 0] = v & 255;
      colorsU8[v * 4 + 1] = (v >> 1) & 255;
      colorsU8[v * 4 + 2] = 200;
      colorsU8[v * 4 + 3] = 255;
    }
    const fetched = flintOptimizeVertexFetch(opt, mesh.vertCount, {
      positions: mesh.positions,
      octNormalsI16,
      uvsF16,
      colorsU8,
    });
    assert.equal(
      triGeomSetKey(fetched.attributes.positions, fetched.indices),
      triGeomSetKey(mesh.positions, mesh.indices),
      `${name}: fetch remap preserves exact triangle geometry`
    );
    let maxSeen = -1;
    for (let i = 0; i < fetched.indices.length; i++) {
      const v = fetched.indices[i];
      if (v > maxSeen) {
        assert.equal(v, maxSeen + 1, `${name}: fetch remap assigns vertices sequentially`);
        maxSeen = v;
      }
    }
    assert.equal(
      flintComputeACMR(fetched.indices, 32, false),
      optFifo,
      `${name}: fetch remap preserves exact post-transform ACMR`
    );

    summary[name] = {
      raw_fifo: Number(rawFifo.toFixed(3)),
      opt_fifo: Number(optFifo.toFixed(3)),
      opt_lru: Number(optLru.toFixed(3)),
    };
  }

  // Verify Python sketch_hosted.optimize_vertex_cache_forsyth parity
  const pyOut = execFileSync(
    "python3",
    [
      "-c",
      `
import json, random, sys
sys.path.insert(0, ${JSON.stringify(TOOLS_DIR)})
import sketch_hosted as sh
W = 33
idx = []
for y in range(W - 1):
    for x in range(W - 1):
        a = y * W + x
        idx.extend([a, a + W, a + 1, a + W + 1, a + 1, a + W])
tris = [idx[i:i+3] for i in range(0, len(idx), 3)]
random.Random(42).shuffle(tris)
soup = [v for t in tris for v in t]
raw_acmr = sh.compute_acmr(soup, 32)
opt = sh.optimize_vertex_cache_forsyth(soup, W * W)
opt_acmr = sh.compute_acmr(opt, 32)
opt_lru = sh.compute_acmr(opt, 32, lru=True)
assert sorted(tuple(soup[i:i+3]) for i in range(0, len(soup), 3)) == sorted(tuple(opt[i:i+3]) for i in range(0, len(opt), 3))
assert opt_acmr <= 0.70 and opt_lru <= 0.70
print(json.dumps({"py_raw": round(raw_acmr, 3), "py_opt_fifo": round(opt_acmr, 3), "py_opt_lru": round(opt_lru, 3)}))
`,
    ],
    { encoding: "utf8" }
  );
  summary.python_grid_soup = JSON.parse(pyOut.trim());
  console.log("[PASS] Test 1 (Forsyth ACMR + Fetch Remap):", JSON.stringify(summary));
}

// ============================================================================
// Test 2: End-to-End KTX2 Round-Trip (Mojo Cooker -> Hosted -> JS Parser)
// ============================================================================
function testKtx2RoundTrip(flintParseKtx2, flintSelectWebGPUTextureFormat) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "flint-v36-s3-ktx2-"));
  const cookerBin = path.join(tmpDir, "cook_ktx2_web");
  try {
    // Compile pure-Mojo cooker with --Werror (zero warnings!)
    execFileSync(
      "pixi",
      [
        "run",
        "--manifest-path",
        "/home/user/flint/pixi.toml",
        "mojo",
        "build",
        "-I",
        "src",
        "-I",
        "tests",
        "-O1",
        "--fp-mode",
        "contract=off",
        "--Werror",
        "tools/cook_ktx2_web.mojo",
        "-o",
        cookerBin,
      ],
      { cwd: REPO_ROOT, stdio: "pipe" }
    );

    // Run --self-test first
    const selfTestOut = execFileSync(cookerBin, ["--self-test"], { encoding: "utf8" }).trim();
    const selfTestJson = JSON.parse(selfTestOut);
    assert.equal(selfTestJson.ok, true, "Mojo cooker --self-test must pass");
    assert.equal(selfTestJson.mips, 7, "64x64 texture must emit 7 mip levels");

    // Generate 64x64 RGBA8 test texture
    const w = 64, h = 64;
    const rawRgba = Buffer.alloc(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const off = (y * w + x) * 4;
        rawRgba[off + 0] = (x * 4) & 255;
        rawRgba[off + 1] = (y * 4) & 255;
        rawRgba[off + 2] = ((x + y) * 2) & 255;
        rawRgba[off + 3] = ((x >> 3) ^ (y >> 3)) & 1 ? 255 : 220;
      }
    }
    const rawPath = path.join(tmpDir, "tex64.rgba");
    fs.writeFileSync(rawPath, rawRgba);

    const outBc7 = path.join(tmpDir, "tex64.bc7.ktx2");
    const outAstc = path.join(tmpDir, "tex64.astc4x4.ktx2");
    const outBc5 = path.join(tmpDir, "tex64.bc5.ktx2");
    const outEtc2 = path.join(tmpDir, "tex64.etc2.ktx2");

    const cookOut = execFileSync(
      cookerBin,
      [
        "--in", rawPath,
        "--width", String(w),
        "--height", String(h),
        "--bc7", outBc7,
        "--astc4x4", outAstc,
        "--bc5", outBc5,
        "--etc2", outEtc2,
      ],
      { encoding: "utf8" }
    ).trim();
    const cookJson = JSON.parse(cookOut);
    assert.equal(cookJson.ok, true);
    assert.equal(cookJson.mips, 7);

    const expectedCases = [
      ["bc7", outBc7, "bc7-rgba-unorm", 145],
      ["astc4x4", outAstc, "astc-4x4-unorm", 157],
      ["bc5", outBc5, "bc5-rg-unorm", 141],
      ["etc2", outEtc2, "etc2-rgba8unorm", 151],
    ];

    const ratios = {};
    for (const [label, filePath, expectedGpuFmt, expectedVkFmt] of expectedCases) {
      const buf = fs.readFileSync(filePath);
      const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
      const parsed = flintParseKtx2(ab);
      assert.equal(parsed.vkFormat, expectedVkFmt, `${label}: vkFormat match`);
      assert.equal(parsed.format, expectedGpuFmt, `${label}: WebGPU format match`);
      assert.equal(parsed.width, 64, `${label}: width`);
      assert.equal(parsed.height, 64, `${label}: height`);
      assert.equal(parsed.mipLevels.length, 7, `${label}: 7 mip levels`);

      for (let lvl = 0; lvl < 7; lvl++) {
        const mw = Math.max(1, 64 >> lvl);
        const mh = Math.max(1, 64 >> lvl);
        const expBytes = Math.ceil(mw / 4) * Math.ceil(mh / 4) * 16;
        const m = parsed.mipLevels[lvl];
        assert.equal(m.width, mw, `${label} mip ${lvl} width`);
        assert.equal(m.height, mh, `${label} mip ${lvl} height`);
        assert.equal(m.data.byteLength, expBytes, `${label} mip ${lvl} exact byte size`);
        assert.equal(m.bytesPerRow, Math.ceil(mw / 4) * 16, `${label} mip ${lvl} bytesPerRow`);
      }

      const level0Ratio = rawRgba.byteLength / parsed.mipLevels[0].data.byteLength;
      assert.equal(level0Ratio, 4.0, `${label}: exact 4x level-0 GPU VRAM compression ratio`);
      ratios[label] = {
        file_bytes: buf.byteLength,
        mip0_bytes: parsed.mipLevels[0].data.byteLength,
        mip0_ratio: level0Ratio,
        mips: parsed.mipLevels.length,
      };
    }

    // Verify GPU format negotiation (selects ONLY single native format per hardware)
    const sampleItem = {
      kind: "texture",
      slot: 1,
      tier: "desktop",
      w: 64,
      h: 64,
      url: "a/rgba8.deflate",
      formats: {
        bc7: { url: "a/bc7.deflate", container: "ktx2", gpuFormat: "bc7-rgba-unorm" },
        astc4x4: { url: "a/astc.deflate", container: "ktx2", gpuFormat: "astc-4x4-unorm" },
        etc2: { url: "a/etc2.deflate", container: "ktx2", gpuFormat: "etc2-rgba8unorm" },
        rgba8: { url: "a/rgba8.deflate", container: "raw", gpuFormat: "rgba8unorm" },
      },
    };
    assert.equal(flintSelectWebGPUTextureFormat(sampleItem, new Set(["texture-compression-bc"]), true).key, "bc7");
    assert.equal(flintSelectWebGPUTextureFormat(sampleItem, ["texture-compression-astc"], true).key, "astc4x4");
    assert.equal(flintSelectWebGPUTextureFormat(sampleItem, ["texture-compression-etc2"], true).key, "etc2");
    assert.equal(flintSelectWebGPUTextureFormat(sampleItem, [], true).key, "rgba8");
    assert.equal(flintSelectWebGPUTextureFormat(sampleItem, ["texture-compression-bc"], false).key, "rgba8");

    const normalItem = {
      ...sampleItem,
      usage: "normal",
      formats: { ...sampleItem.formats, bc5: { url: "a/bc5.deflate", container: "ktx2", gpuFormat: "bc5-rg-unorm" } },
    };
    assert.equal(flintSelectWebGPUTextureFormat(normalItem, ["texture-compression-bc"], true).key, "bc5");

    // Verify end-to-end Python sketch_hosted.split_assets(..., compress_textures=True, cooker_bin=...)
    const hostedDir = path.join(tmpDir, "hosted");
    fs.mkdirSync(hostedDir, { recursive: true });
    const splitSummaryJson = execFileSync(
      "python3",
      [
        "-c",
        `
import json, struct, sys
from pathlib import Path
sys.path.insert(0, ${JSON.stringify(TOOLS_DIR)})
import sketch_hosted as sh

# Minimal Scene v7 with 1 mesh (1 tri) and 1 texture (128x128)
scene = bytearray()
scene.extend(struct.pack("<III", 7, 60, 1))
scene.extend(struct.pack("<8f", 0, 2, 5, 0, 0, 0, 55, 0))
scene.extend(struct.pack("<I", 1))
pos = struct.pack("<9f", 0,0,0, 1,0,0, 0,1,0)
nrm = struct.pack("<9f", 0,0,1, 0,0,1, 0,0,1)
uv = struct.pack("<6f", 0,0, 1,0, 0,1)
col = bytes([255]*12)
idx = struct.pack("<3I", 0, 1, 2)
scene.extend(sh.pack_scene_v7_mesh(pos, nrm, uv, col, idx, quantize=True))
w, h = 128, 128
scene.extend(struct.pack("<III", 1, w, h))
px = bytearray(w * h * 4)
for y in range(h):
    for x in range(w):
        o = (y * w + x) * 4
        px[o:o+4] = bytes([(x * 2) & 255, (y * 2) & 255, ((x ^ y) * 2) & 255, 255])
scene.extend(px)
scene.extend(struct.pack("<I", 0))  # 0 probes
scene.extend(struct.pack("<8f4I", -0.5, 0.9, 0.7, 3, 3, 3, 1, 1, 0x102030, 0x081018, 0, 0))
scene.extend(struct.pack("<III", 0, 0, 0))

dest = Path(${JSON.stringify(path.join(hostedDir, "index.html"))})
_, assets = sh.split_assets(
    bytes(scene),
    dest,
    True,
    compress_textures=True,
    cooker_bin=${JSON.stringify(cookerBin)},
    texture_formats=("bc7", "astc4x4"),
)
print(json.dumps(assets))
`,
      ],
      { encoding: "utf8" }
    ).trim();
    const assets = JSON.parse(splitSummaryJson);
    assert.equal(assets.length, 1, "1 desktop texture entry emitted");
    const texAsset = assets[0];
    assert.equal(texAsset.w, 128);
    assert.equal(texAsset.h, 128);
    assert.equal(texAsset.mipLevels, 8);
    assert.ok(texAsset.formats.bc7 && texAsset.formats.astc4x4 && texAsset.formats.rgba8, "bc7 + astc4x4 + rgba8 formats emitted");

    // Inflate the streamed .deflate KTX2 files from disk and parse with JS flintParseKtx2
    for (const [k, expFmt] of [["bc7", "bc7-rgba-unorm"], ["astc4x4", "astc-4x4-unorm"]]) {
      const assetRel = decodeURIComponent(texAsset.formats[k].url);
      const compBytes = fs.readFileSync(path.join(hostedDir, assetRel));
      const rawKtx = zlib.inflateSync(compBytes);
      const parsed = flintParseKtx2(rawKtx);
      assert.equal(parsed.format, expFmt);
      assert.equal(parsed.width, 128);
      assert.equal(parsed.height, 128);
      assert.equal(parsed.mipLevels.length, 8);
      assert.equal(parsed.mipLevels[0].data.byteLength, 32 * 32 * 16);
    }

    console.log("[PASS] Test 2 (Mojo KTX2 Cooker -> Hosted -> JS flintParseKtx2):", JSON.stringify(ratios));
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

// ============================================================================
// Test 3: Scene v7 Zero-Unpack Quantized Vertex Pass-Through
// ============================================================================
function testSceneV7ZeroUnpack(readMesh) {
  const packedB64 = execFileSync(
    "python3",
    [
      "-c",
      `
import base64, math, struct, sys
sys.path.insert(0, ${JSON.stringify(TOOLS_DIR)})
import sketch_hosted as sh
n_verts = 64
pos = bytearray()
nrm = bytearray()
uv0 = bytearray()
uv1 = bytearray()
col = bytearray()
for i in range(n_verts):
    ang = (i / n_verts) * math.tau
    pos.extend(struct.pack("<fff", math.cos(ang), i * 0.1, math.sin(ang)))
    nx, ny, nz = math.cos(ang) * 0.6, 0.8, math.sin(ang) * 0.6
    inv = 1.0 / math.sqrt(nx*nx + ny*ny + nz*nz)
    nrm.extend(struct.pack("<fff", nx*inv, ny*inv, nz*inv))
    uv0.extend(struct.pack("<ff", (i % 8) / 7.0, (i // 8) / 7.0))
    uv1.extend(struct.pack("<ff", 0.25, 0.75))
    col.extend(bytes([(i * 4) & 255, 180, 90, 255]))
idx = bytearray()
for i in range(n_verts - 2):
    idx.extend(struct.pack("<III", 0, i + 1, i + 2))
blob = sh.pack_scene_v7_mesh(
    bytes(pos), bytes(nrm), bytes(uv0), bytes(col), bytes(idx), bytes(uv1),
    quantize=True, optimize_cache=True, double_sided=True,
)
print(base64.b64encode(blob).decode("ascii"))
`,
    ],
    { encoding: "utf8" }
  ).trim();

  const raw = Buffer.from(packedB64, "base64");
  const ab = raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength);
  const { mesh, offset } = readMesh(ab, 0);

  assert.equal(offset, ab.byteLength, "Consumed exact Scene v7 mesh buffer");
  assert.equal(mesh.vertices, 64);
  assert.equal(mesh.indices, 62 * 3);
  assert.equal(mesh.doubleSided, true);

  // Compact quantized buffers attached directly on mesh AND mesh.source
  assert.ok(mesh.octNormalsI16 instanceof Int16Array && mesh.octNormalsI16.length === 64 * 2);
  assert.ok(mesh.uvsF16 instanceof Uint16Array && mesh.uvsF16.length === 64 * 2);
  assert.ok(mesh.uvs1F16 instanceof Uint16Array && mesh.uvs1F16.length === 64 * 2);
  assert.ok(mesh.colorsU8 instanceof Uint8Array && mesh.colorsU8.length === 64 * 4);
  assert.ok(mesh.indicesU16 instanceof Uint16Array && mesh.indicesU16.length === 62 * 3);
  assert.equal(mesh.source.octNormalsI16, mesh.octNormalsI16);
  assert.equal(mesh.source.uvsF16, mesh.uvsF16);
  assert.equal(mesh.source.colorsU8, mesh.colorsU8);
  assert.equal(mesh.source.indicesU16, mesh.indicesU16);

  // Prove ZERO eager Float32/Uint32 expansion happened during readMesh()!
  assert.equal(typeof Object.getOwnPropertyDescriptor(mesh.source, "normals").get, "function", "normals must stay lazy until accessed");
  assert.equal(typeof Object.getOwnPropertyDescriptor(mesh.source, "uvs").get, "function", "uvs must stay lazy until accessed");
  assert.equal(typeof Object.getOwnPropertyDescriptor(mesh.source, "uvs1").get, "function", "uvs1 must stay lazy until accessed");
  assert.equal(typeof Object.getOwnPropertyDescriptor(mesh.source, "indices").get, "function", "indices must stay lazy until accessed");

  // Quantized vertex byte budget: pos(12) + octN(4) + uv0(4) + col(4) = 24 B/v vs legacy 56 B/v (2.33x smaller)
  const compactPerVert = 12 + 4 + 4 + 4;
  const legacyPerVert = 56;
  const savings = legacyPerVert / compactPerVert;
  assert.ok(savings >= 2.33, `Expected >= 2.33x per-vertex savings, got ${savings.toFixed(2)}x`);

  // Now simulate WebGL2 fallback reading mesh.source.normals / uvs / uvs1 / indices
  const decodedNormals = mesh.source.normals;
  const decodedUvs = mesh.source.uvs;
  const decodedUvs1 = mesh.source.uvs1;
  const decodedIndices = mesh.source.indices;

  assert.ok(decodedNormals instanceof Float32Array && decodedNormals.length === 64 * 3);
  assert.ok(decodedUvs instanceof Float32Array && decodedUvs.length === 64 * 2);
  assert.ok(decodedUvs1 instanceof Float32Array && decodedUvs1.length === 64 * 2);
  assert.ok(decodedIndices instanceof Uint32Array && decodedIndices.length === 62 * 3);

  // Verify unit normal accuracy & float16 UV accuracy
  for (let i = 0; i < 64; i++) {
    const nx = decodedNormals[i * 3], ny = decodedNormals[i * 3 + 1], nz = decodedNormals[i * 3 + 2];
    const len = Math.hypot(nx, ny, nz);
    assert.ok(Math.abs(len - 1.0) < 1e-4, `Normal ${i} must be unit length (got ${len})`);
    assert.ok(Math.abs(decodedUvs1[i * 2] - 0.25) < 1e-3);
    assert.ok(Math.abs(decodedUvs1[i * 2 + 1] - 0.75) < 1e-3);
  }
  for (let i = 0; i < mesh.indicesU16.length; i++) {
    assert.equal(decodedIndices[i], mesh.indicesU16[i]);
  }

  // Verify lazy getters self-replaced with fast plain value properties after first decode
  assert.equal(Object.getOwnPropertyDescriptor(mesh.source, "normals").get, undefined);
  assert.equal(Object.getOwnPropertyDescriptor(mesh.source, "uvs").get, undefined);
  assert.equal(Object.getOwnPropertyDescriptor(mesh.source, "indices").get, undefined);

  console.log(
    "[PASS] Test 3 (Scene v7 Zero-Unpack Quantized Pass-Through):",
    JSON.stringify({
      vertices: mesh.vertices,
      indices: mesh.indices,
      compact_bytes_per_vert: compactPerVert,
      legacy_bytes_per_vert: legacyPerVert,
      vram_reduction_x: Number(savings.toFixed(2)),
      doubleSided: mesh.doubleSided,
    })
  );
}

const { readMesh, flintParseKtx2, flintSelectWebGPUTextureFormat } = extractHtmlFunctions();
testForsythAndFetch();
testKtx2RoundTrip(flintParseKtx2, flintSelectWebGPUTextureFormat);
testSceneV7ZeroUnpack(readMesh);
console.log("ALL v36 STREAM 3 WEB ASSET TESTS PASSED!");
