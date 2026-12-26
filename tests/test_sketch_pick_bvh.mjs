// Comprehensive unit tests & performance benchmark for tools/sketch_pick.js flat TypedArray BVH2.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const pickPath = path.join(repoRoot, "tools", "sketch_pick.js");

// 1. Verify BOTH CJS require AND classic browser-script Function evaluation work cleanly.
const require = createRequire(import.meta.url);
const cjsApi = require(pickPath);
const pickSource = fs.readFileSync(pickPath, "utf8");
const scriptApi = new Function(
  pickSource +
    "\nreturn { FLINT_BVH_MIN_TRIANGLES, flintMeshBounds, flintTriangleTree, createFlintPicker, buildMeshBvh, getMeshBvh, invalidateMeshBvh, pickMeshBvh, pickMesh };"
)();

for (const name of [
  "FLINT_BVH_MIN_TRIANGLES",
  "flintMeshBounds",
  "flintTriangleTree",
  "createFlintPicker",
  "buildMeshBvh",
  "getMeshBvh",
  "invalidateMeshBvh",
  "pickMeshBvh",
  "pickMesh",
]) {
  assert.ok(cjsApi[name] !== undefined, `Missing CJS export: ${name}`);
  assert.ok(scriptApi[name] !== undefined, `Missing script-scope symbol: ${name}`);
}

const {
  FLINT_BVH_MIN_TRIANGLES,
  createFlintPicker,
  buildMeshBvh,
  getMeshBvh,
  invalidateMeshBvh,
  pickMeshBvh,
  pickMesh,
} = cjsApi;

assert.equal(FLINT_BVH_MIN_TRIANGLES, 256);

// Deterministic PRNG matching docs/research/farm-picking.mjs.
function makeRng(seedInit = 42) {
  let seed = seedInit >>> 0;
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

// Build a 176 x 176 x 2 = 61,952-triangle terrain heightfield matching threejs-comparison.md.
function buildTerrainMesh(gridSize = 176) {
  const vertsPerSide = gridSize + 1;
  const vertCount = vertsPerSide * vertsPerSide;
  const triCount = gridSize * gridSize * 2;
  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const indices = new Uint32Array(triCount * 3);

  const minX = -131.0;
  const minZ = -163.0;
  const span = 350.0;
  const step = span / gridSize;

  let p = 0;
  let u = 0;
  for (let gz = 0; gz < vertsPerSide; gz++) {
    const z = minZ + gz * step;
    const vCoord = gz / gridSize;
    for (let gx = 0; gx < vertsPerSide; gx++) {
      const x = minX + gx * step;
      const uCoord = gx / gridSize;
      // Multi-octave hills, valley, and ridge for varied slopes & normals.
      const y =
        6.5 * Math.sin(x * 0.031) * Math.cos(z * 0.027) +
        2.4 * Math.sin((x + z) * 0.075) +
        0.85 * Math.cos(x * 0.19 - z * 0.13);
      positions[p++] = x;
      positions[p++] = y;
      positions[p++] = z;
      uvs[u++] = uCoord;
      uvs[u++] = vCoord;
    }
  }

  let idx = 0;
  for (let gz = 0; gz < gridSize; gz++) {
    for (let gx = 0; gx < gridSize; gx++) {
      const i00 = gz * vertsPerSide + gx;
      const i10 = i00 + 1;
      const i01 = i00 + vertsPerSide;
      const i11 = i01 + 1;
      // CCW winding when viewed from +Y (front face points +Y).
      indices[idx++] = i00;
      indices[idx++] = i01;
      indices[idx++] = i10;
      indices[idx++] = i10;
      indices[idx++] = i01;
      indices[idx++] = i11;
    }
  }
  return { positions, uvs, indices, vertCount, triCount, minX, minZ, span };
}

function assertHitEqual(a, b, label, tol = 1e-5) {
  if (a === null || b === null) {
    assert.equal(a, b, `${label}: hit/miss mismatch (bvh=${JSON.stringify(a)}, ref=${JSON.stringify(b)})`);
    return;
  }
  assert.equal(a.triIndex, b.triIndex, `${label}: triIndex mismatch (${a.triIndex} vs ${b.triIndex}, t=${a.t} vs ${b.t})`);
  assert.equal(a.frontFace, b.frontFace, `${label}: frontFace mismatch`);
  assert.ok(Math.abs(a.t - b.t) <= tol, `${label}: t mismatch (${a.t} vs ${b.t})`);
  assert.ok(Math.abs(a.u - b.u) <= tol, `${label}: u mismatch (${a.u} vs ${b.u})`);
  assert.ok(Math.abs(a.v - b.v) <= tol, `${label}: v mismatch (${a.v} vs ${b.v})`);
  for (let k = 0; k < 3; k++) {
    assert.ok(Math.abs(a.bary[k] - b.bary[k]) <= tol, `${label}: bary[${k}] mismatch`);
    assert.ok(Math.abs(a.point[k] - b.point[k]) <= tol, `${label}: point[${k}] mismatch`);
    assert.ok(Math.abs(a.normal[k] - b.normal[k]) <= tol, `${label}: normal[${k}] mismatch`);
  }
  if (a.uv || b.uv) {
    assert.ok(a.uv && b.uv, `${label}: uv presence mismatch`);
    assert.ok(Math.abs(a.uv[0] - b.uv[0]) <= tol, `${label}: uv[0] mismatch`);
    assert.ok(Math.abs(a.uv[1] - b.uv[1]) <= tol, `${label}: uv[1] mismatch`);
  }
}

function percentile(sorted, p) {
  return sorted[Math.max(0, Math.ceil(p * sorted.length) - 1)];
}

// ============================================================================
// 2. Build 61,952-triangle terrain & verify flat TypedArray BVH2 invariants
// ============================================================================
const terrain = buildTerrainMesh(176);
assert.equal(terrain.triCount, 61952);

// Linux exposes time a runnable thread spent waiting for a CPU. Use this only
// to decide whether to repeat an interrupted cold sample in a fresh Node process.
function runQueueWaitMs() {
  if (process.platform !== "linux") return null;
  try {
    const fields = fs.readFileSync("/proc/thread-self/schedstat", "utf8").trim().split(/\s+/);
    const ns = Number(fields[1]);
    return Number.isFinite(ns) ? ns / 1e6 : null;
  } catch {
    return null;
  }
}

const waitBefore = runQueueWaitMs();
// A hosted VM can stop executing without a Linux run-queue wait. Measure the
// building thread alone so background compiler threads cannot hide a pause.
const cpuBefore = process.threadCpuUsage?.();
const coldBuildStart = performance.now();
const bvh = buildMeshBvh(terrain.positions, terrain.indices);
const coldBuildMs = performance.now() - coldBuildStart;
const cpuDelta = cpuBefore && process.threadCpuUsage(cpuBefore);
const cpuMs = cpuDelta ? (cpuDelta.user + cpuDelta.system) / 1000 : null;
const waitAfter = runQueueWaitMs();
const waitMs = waitBefore === null || waitAfter === null ? null : waitAfter - waitBefore;
if (process.argv.includes("--cold-build-sample")) {
  console.log(JSON.stringify({ wallMs: coldBuildMs, waitMs, cpuMs }));
  process.exit(0);
}


assert.ok(bvh.bounds instanceof Float32Array, "bounds must be Float32Array");
assert.ok(bvh.meta instanceof Int32Array, "meta must be Int32Array");
assert.ok(bvh.triOrder instanceof Uint32Array, "triOrder must be Uint32Array");
assert.ok(bvh.triVerts instanceof Float32Array, "triVerts must be Float32Array");
assert.equal(bvh.bounds.length, bvh.nodeCount * 6);
assert.equal(bvh.meta.length, bvh.nodeCount * 2);
assert.equal(bvh.triOrder.length, terrain.triCount);
assert.equal(bvh.triVerts.length, terrain.triCount * 9);
assert.equal(bvh.triCount, terrain.triCount);
assert.ok(bvh.maxDepth <= 32, `maxDepth ${bvh.maxDepth} exceeded 32`);
assert.ok(bvh.leafCount > 0 && bvh.nodeCount > bvh.leafCount);

// Verify triOrder is a bijection of [0 .. triCount - 1] and leaves partition [0 .. triCount).
{
  const seen = new Uint8Array(terrain.triCount);
  let leafTriSum = 0;
  for (let n = 0; n < bvh.nodeCount; n++) {
    const a = bvh.meta[n * 2];
    const b = bvh.meta[n * 2 + 1];
    if (b < 0) {
      const count = -b;
      assert.ok(count > 0 && a >= 0 && a + count <= terrain.triCount);
      leafTriSum += count;
      for (let j = a; j < a + count; j++) {
        const tri = bvh.triOrder[j];
        assert.equal(seen[tri], 0, `Duplicate triangle ${tri} in triOrder`);
        seen[tri] = 1;
      }
    } else {
      assert.ok(a > n && a < bvh.nodeCount && b > n && b < bvh.nodeCount);
    }
  }
  assert.equal(leafTriSum, terrain.triCount);
}

// Measure warmed build time (median of 5 builds)
const buildTimes = [];
for (let i = 0; i < 5; i++) {
  const t0 = performance.now();
  const tmp = buildMeshBvh(terrain.positions, terrain.indices);
  buildTimes.push(performance.now() - t0);
  assert.equal(tmp.triCount, terrain.triCount);
}
buildTimes.sort((a, b) => a - b);
const medianBuildMs = percentile(buildTimes, 0.5);

// ============================================================================
// 3. 100% Parity Check: 256 seeded downward rays + 256 oblique/grazing/miss rays
// ============================================================================
const rng = makeRng(42);
const downRays = Array.from({ length: 256 }, () => [
  terrain.minX + rng() * terrain.span,
  100,
  terrain.minZ + rng() * terrain.span,
  0,
  -1,
  0,
]);

// Verify downward rays: doubleSided=true, doubleSided=false, packed & unpacked BVH, and createFlintPicker.
const unpackedBvh = buildMeshBvh(terrain.positions, terrain.indices, { packTriangles: false });
assert.equal(unpackedBvh.triVerts, null);

const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const flintMesh = {
  vertices: terrain.vertCount,
  source: { positions: terrain.positions, uvs: terrain.uvs, indices: terrain.indices },
  positionRevision: 0,
  topologyRevision: 0,
};
const draw = { id: 0, handle: 7, matrix: identity };
const resolve = (d) => d;
const picker = createFlintPicker([flintMesh], [draw], resolve);

for (let i = 0; i < downRays.length; i++) {
  const [ox, oy, oz, dx, dy, dz] = downRays[i];
  const refDouble = pickMesh(terrain.positions, terrain.indices, ox, oy, oz, dx, dy, dz, {
    bvh: false,
    doubleSided: true,
    uvs: terrain.uvs,
  });
  const bvhDouble = pickMeshBvh(bvh, ox, oy, oz, dx, dy, dz, {
    doubleSided: true,
    uvs: terrain.uvs,
  });
  const autoDouble = pickMesh(terrain.positions, terrain.indices, [ox, oy, oz], [dx, dy, dz], {
    doubleSided: true,
    uvs: terrain.uvs,
  });
  const unpackedDouble = pickMeshBvh(unpackedBvh, [ox, oy, oz], [dx, dy, dz], {
    doubleSided: true,
    uvs: terrain.uvs,
  });
  assert.ok(refDouble !== null, `Downward ray ${i} unexpectedly missed terrain`);
  assertHitEqual(bvhDouble, refDouble, `downRay[${i}] doubleSided packed`);
  assertHitEqual(autoDouble, refDouble, `downRay[${i}] doubleSided auto-cache`);
  assertHitEqual(unpackedDouble, refDouble, `downRay[${i}] doubleSided unpacked`);

  // Single-sided from above (+Y normal faces downward ray -> hits!)
  const refSingle = pickMesh(terrain.positions, terrain.indices, ox, oy, oz, dx, dy, dz, {
    bvh: false,
    doubleSided: false,
    uvs: terrain.uvs,
  });
  const bvhSingle = pickMeshBvh(bvh, ox, oy, oz, dx, dy, dz, {
    doubleSided: false,
    uvs: terrain.uvs,
  });
  assert.ok(refSingle !== null && refSingle.frontFace === true);
  assertHitEqual(bvhSingle, refSingle, `downRay[${i}] singleSided`);

  // createFlintPicker BVH vs brute-force parity
  const pickHit = picker.intersect(ox, oy, oz, dx, dy, dz, resolve);
  const pickRef = picker.intersect(ox, oy, oz, dx, dy, dz, resolve, { bvh: false });
  assert.ok(pickHit !== null && pickRef !== null);
  assert.equal(pickHit.ids[0], pickRef.ids[0]);
  assert.equal(pickHit.ids[1], pickRef.ids[1]);
  assert.ok(Math.abs(pickHit.values[3] - pickRef.values[3]) <= 1e-5);
  assert.ok(Math.abs(pickHit.values[3] - refDouble.t) <= 1e-5);
}

// Verify 256 diverse rays: oblique, grazing, upward (back-face culling!), parallel-to-axis, -0 dir, misses.
const diverseRays = [];
for (let i = 0; i < 256; i++) {
  if (i < 96) {
    // Oblique rays from above
    const ox = terrain.minX - 40 + rng() * (terrain.span + 80);
    const oz = terrain.minZ - 40 + rng() * (terrain.span + 80);
    const dx = (rng() - 0.5) * 1.8;
    const dy = -0.15 - rng() * 1.2;
    const dz = (rng() - 0.5) * 1.8;
    diverseRays.push([ox, 50 + rng() * 60, oz, dx, dy, dz]);
  } else if (i < 160) {
    // Upward rays from below terrain (hits when doubleSided=true, misses when doubleSided=false!)
    const ox = terrain.minX + rng() * terrain.span;
    const oz = terrain.minZ + rng() * terrain.span;
    diverseRays.push([ox, -50, oz, (rng() - 0.5) * 0.4, 1.0, (rng() - 0.5) * 0.4]);
  } else if (i < 200) {
    // Grazing horizontal / near-horizontal rays slicing through hills (tests near-parallel + multi-intersection)
    const ox = terrain.minX - 10;
    const oz = terrain.minZ + rng() * terrain.span;
    diverseRays.push([ox, -6 + rng() * 14, oz, 1, (rng() - 0.5) * 0.04, (rng() - 0.5) * 0.04]);
  } else if (i < 228) {
    // Purely axis-aligned + negative-zero rays & exact boundary rays
    const cases = [
      [terrain.minX, 80, terrain.minZ, -0, -1, -0],
      [terrain.minX + terrain.span, 80, terrain.minZ + terrain.span, 0, -1, -0],
      [terrain.minX - 5, 2.0, terrain.minZ + 100, 1, 0, -0],
      [terrain.minX + 100, 2.0, terrain.minZ - 5, -0, 0, 1],
    ];
    diverseRays.push(cases[i % cases.length]);
  } else {
    // Guaranteed misses (above, below pointing away, far outside X/Z)
    const ox = terrain.minX + rng() * terrain.span;
    const oz = terrain.minZ + rng() * terrain.span;
    if (i % 2 === 0) {
      diverseRays.push([ox, 100, oz, 0, 1, 0]);
    } else {
      diverseRays.push([terrain.minX - 500 - rng() * 100, 50, oz, 0, -1, 0]);
    }
  }
}

let upwardBackfaceCulled = 0;
let diverseHits = 0;
let diverseMisses = 0;
for (let i = 0; i < diverseRays.length; i++) {
  const [ox, oy, oz, dx, dy, dz] = diverseRays[i];
  for (const doubleSided of [true, false]) {
    const ref = pickMesh(terrain.positions, terrain.indices, ox, oy, oz, dx, dy, dz, {
      bvh: false,
      doubleSided,
      uvs: terrain.uvs,
    });
    const got = pickMeshBvh(bvh, ox, oy, oz, dx, dy, dz, {
      doubleSided,
      uvs: terrain.uvs,
    });
    assertHitEqual(got, ref, `diverseRay[${i}] doubleSided=${doubleSided}`);
    if (doubleSided) {
      if (got) diverseHits++;
      else diverseMisses++;
    } else if (i >= 96 && i < 160 && got === null) {
      upwardBackfaceCulled++;
    }
  }
}
assert.ok(diverseHits > 120, `Expected >120 diverse hits, got ${diverseHits}`);
assert.ok(diverseMisses >= 28, `Expected >=28 diverse misses, got ${diverseMisses}`);
assert.ok(upwardBackfaceCulled >= 50, `Expected upward back-face culling to reject rays from below, got ${upwardBackfaceCulled}`);

// ============================================================================
// 4. Edge Cases: tMin/tMax, non-indexed, small mesh (<256), empty/degenerate, coincident centroids
// ============================================================================
{
  // 4a. tMin / tMax clipping
  const [ox, oy, oz, dx, dy, dz] = downRays[0];
  const baseHit = pickMeshBvh(bvh, ox, oy, oz, dx, dy, dz);
  assert.ok(baseHit !== null);
  assert.equal(pickMeshBvh(bvh, ox, oy, oz, dx, dy, dz, { tMax: baseHit.t - 1.0 }), null);
  assert.equal(pickMeshBvh(bvh, ox, oy, oz, dx, dy, dz, { tMin: baseHit.t + 1.0 }), null);
  assert.equal(pickMeshBvh(bvh, ox, oy, oz, dx, dy, dz, { tMin: 50, tMax: 10 }), null);
  const clippedHit = pickMeshBvh(bvh, ox, oy, oz, dx, dy, dz, {
    tMin: baseHit.t - 0.5,
    tMax: baseHit.t + 0.5,
  });
  assertHitEqual(clippedHit, baseHit, "tMin/tMax window");

  // 4b. Non-indexed mesh (320 triangles >= 256)
  const niTris = 320;
  const niPos = new Float32Array(niTris * 9);
  const niUvs = new Float32Array(niTris * 6);
  for (let t = 0; t < niTris; t++) {
    const gx = t % 16;
    const gz = Math.floor(t / 16);
    const v = t * 9;
    niPos[v] = gx; niPos[v + 1] = Math.sin(gx * 0.5 + gz * 0.3); niPos[v + 2] = gz;
    niPos[v + 3] = gx; niPos[v + 4] = Math.sin(gx * 0.5 + (gz + 1) * 0.3); niPos[v + 5] = gz + 1;
    niPos[v + 6] = gx + 1; niPos[v + 7] = Math.sin((gx + 1) * 0.5 + gz * 0.3); niPos[v + 8] = gz;
    const u = t * 6;
    niUvs[u] = gx / 16; niUvs[u + 1] = gz / 20;
    niUvs[u + 2] = gx / 16; niUvs[u + 3] = (gz + 1) / 20;
    niUvs[u + 4] = (gx + 1) / 16; niUvs[u + 5] = gz / 20;
  }
  const niBvh = buildMeshBvh(niPos, null);
  assert.equal(niBvh.triCount, niTris);
  for (let i = 0; i < 64; i++) {
    const ox2 = rng() * 16;
    const oz2 = rng() * 20;
    const ref = pickMesh(niPos, null, ox2, 10, oz2, 0, -1, 0, { bvh: false, uvs: niUvs });
    const got = pickMesh(niPos, null, ox2, 10, oz2, 0, -1, 0, { bvh: true, uvs: niUvs });
    assertHitEqual(got, ref, `nonIndexed[${i}]`);
  }

  // 4c. Small mesh (< 256 triangles): lazy cache must NOT build by default, unless forced!
  const smallPos = new Float32Array([
    0, 0, 0,  0, 0, 1,  1, 0, 0,
    1, 0, 0,  0, 0, 1,  1, 0, 1,
  ]);
  assert.equal(getMeshBvh(smallPos, null), null, "Small mesh (<256 tris) must skip auto BVH build");
  const forcedSmall = getMeshBvh(smallPos, null, { bvh: true });
  assert.ok(forcedSmall !== null && forcedSmall.triCount === 2);
  const smallRef = pickMesh(smallPos, null, 0.25, 5, 0.25, 0, -1, 0, { bvh: false });
  const smallGot = pickMesh(smallPos, null, 0.25, 5, 0.25, 0, -1, 0, { bvh: true });
  assertHitEqual(smallGot, smallRef, "smallMesh forced BVH");
  assert.equal(smallRef.triIndex, 0);
  assert.equal(smallRef.t, 5);

  // An ordered strip with a partial last leaf exercises both levels of the heap.
  const stripCount = 2051;
  const strip = new Float32Array(stripCount * 9);
  for (let i = 0; i < stripCount; i++) {
    strip.set([i, 0, 0, i, 0, 1, i + 1, 0, 0], i * 9);
  }
  for (const packTriangles of [false, true]) {
    const tree = buildMeshBvh(strip, null, { packTriangles });
    assert.equal(tree.leafCount, Math.ceil(stripCount / 8));
    assert.equal(tree.maxDepth, Math.ceil(Math.log2(tree.leafCount)));
    for (let i = 0; i < stripCount; i++) {
      const hit = pickMeshBvh(tree, i + 0.25, 2, 0.25, 0, -1, 0);
      assert.equal(hit?.triIndex, i);
    }
  }

  // Interleaved source triangles have overlapping subtrees and need spatial partitioning.
  const interleaved = new Float32Array(strip.length);
  for (let i = 0; i < stripCount; i++) {
    const source = ((i * 1025) % stripCount) * 9;
    interleaved.set(strip.subarray(source, source + 9), i * 9);
  }
  const spatial = buildMeshBvh(interleaved, null);
  assert.ok(spatial.triOrder.some((tri, i) => tri !== i));
  for (let i = 0; i < stripCount; i += 127) {
    const x = interleaved[i * 9] + 0.25;
    assert.equal(pickMeshBvh(spatial, x, 2, 0.25, 0, -1, 0)?.triIndex, i);
  }

  // 4d. Empty / invalid / degenerate meshes & NaN / zero rays
  const emptyBvh = buildMeshBvh(new Float32Array(0), null);
  assert.equal(emptyBvh.nodeCount, 0);
  assert.equal(emptyBvh.triCount, 0);
  assert.equal(pickMeshBvh(emptyBvh, 0, 10, 0, 0, -1, 0), null);
  assert.equal(pickMesh(new Float32Array(0), null, 0, 10, 0, 0, -1, 0), null);
  assert.equal(pickMeshBvh(bvh, NaN, 10, 0, 0, -1, 0), null);
  assert.equal(pickMeshBvh(bvh, 0, 10, 0, 0, 0, 0), null);

  // 4e. Coincident-centroid stress test (1,000 stacked identical triangles -> no infinite recursion + tie-break!)
  const stackedCount = 1000;
  const stackedPos = new Float32Array(stackedCount * 9);
  for (let t = 0; t < stackedCount; t++) {
    const v = t * 9;
    stackedPos[v] = -1; stackedPos[v + 1] = 0; stackedPos[v + 2] = -1;
    stackedPos[v + 3] = -1; stackedPos[v + 4] = 0; stackedPos[v + 5] = 1;
    stackedPos[v + 6] = 1; stackedPos[v + 7] = 0; stackedPos[v + 8] = -1;
  }
  const stackedBvh = buildMeshBvh(stackedPos, null);
  assert.ok(stackedBvh.maxDepth <= 32, `Coincident centroid depth ${stackedBvh.maxDepth} exceeded 32`);
  const stackedRef = pickMesh(stackedPos, null, -0.2, 5, -0.2, 0, -1, 0, { bvh: false });
  const stackedGot = pickMeshBvh(stackedBvh, -0.2, 5, -0.2, 0, -1, 0);
  assertHitEqual(stackedGot, stackedRef, "coincident centroids");
  assert.equal(stackedGot.triIndex, 0, "Earliest triangle index must win exact tie");

  // 4f. Dynamic node buffer growth (maxLeafSize=1 forces ~2N nodes > initial estimate)
  const growMesh = buildTerrainMesh(16); // 512 triangles
  const leaf1Bvh = buildMeshBvh(growMesh.positions, growMesh.indices, { maxLeafSize: 1 });
  assert.equal(leaf1Bvh.triCount, 512);
  assert.equal(leaf1Bvh.leafCount, 512);
  assert.equal(leaf1Bvh.nodeCount, 1023);
  const gRef = pickMesh(growMesh.positions, growMesh.indices, 0, 100, 0, 0, -1, 0, { bvh: false });
  const gGot = pickMeshBvh(leaf1Bvh, 0, 100, 0, 0, -1, 0);
  assertHitEqual(gGot, gRef, "maxLeafSize=1 dynamic scratch growth");

  // 4g. Non-identity & singular (flattened) transform in createFlintPicker flat BVH2 path
  const sheared = [1.5, 0.2, 0, 0,  0, 0, 0, 0,  -0.3, 0, 1.2, 0,  10, -5, 20, 1];
  const gMeshObj = {
    vertices: growMesh.vertCount,
    source: { positions: growMesh.positions, uvs: growMesh.uvs, indices: growMesh.indices },
    positionRevision: 0,
    topologyRevision: 0,
  };
  const gDraw = { id: 0, handle: 9, matrix: sheared };
  const gPicker = createFlintPicker([gMeshObj], [gDraw], resolve);
  for (let i = 0; i < 16; i++) {
    const rx = -100 + i * 18;
    const rz = -100 + i * 16;
    const hBvh = gPicker.intersect(rx, 50, rz, 0, -1, 0, resolve);
    const hBrute = gPicker.intersect(rx, 50, rz, 0, -1, 0, resolve, { bvh: false });
    assert.deepEqual(hBvh, hBrute, `FlintPicker singular matrix ray ${i}`);
  }
}

// ============================================================================
// 5. Lazy WeakMap Caching & Mutation Invalidation Tests
// ============================================================================
{
  const mutMesh = buildTerrainMesh(20); // 800 triangles (>= 256)
  const bvh1 = getMeshBvh(mutMesh.positions, mutMesh.indices);
  const bvh2 = getMeshBvh(mutMesh.positions, mutMesh.indices);
  assert.strictEqual(bvh1, bvh2, "WeakMap must return same cached BVH instance");

  const hitBefore = pickMesh(mutMesh.positions, mutMesh.indices, 0, 100, 0, 0, -1, 0);
  assert.ok(hitBefore !== null);

  // 5a. Shift ALL vertices in place by +500 on X -> fingerprint detects mutation automatically!
  for (let i = 0; i < mutMesh.positions.length; i += 3) {
    mutMesh.positions[i] += 500;
  }
  const hitAfterAuto = pickMesh(mutMesh.positions, mutMesh.indices, 0, 100, 0, 0, -1, 0);
  assert.equal(hitAfterAuto, null, "Shifted mesh must miss at old origin via fingerprint invalidation");
  const hitShifted = pickMesh(mutMesh.positions, mutMesh.indices, 500, 100, 0, 0, -1, 0);
  assert.ok(hitShifted !== null && Math.abs(hitShifted.t - hitBefore.t) < 1e-4);

  // 5b. Mutate a single interior vertex (unsampled by O(1) fingerprint) + explicit invalidateMeshBvh!
  const bvhBeforeInv = getMeshBvh(mutMesh.positions, mutMesh.indices);
  const targetTri = hitShifted.triIndex;
  const ia = mutMesh.indices[targetTri * 3];
  const ib = mutMesh.indices[targetTri * 3 + 1];
  const ic = mutMesh.indices[targetTri * 3 + 2];
  mutMesh.positions[ia * 3 + 1] += 25.0;
  mutMesh.positions[ib * 3 + 1] += 25.0;
  mutMesh.positions[ic * 3 + 1] += 25.0;
  invalidateMeshBvh(mutMesh.positions);
  const bvhAfterInv = getMeshBvh(mutMesh.positions, mutMesh.indices);
  assert.notStrictEqual(bvhAfterInv, bvhBeforeInv, "invalidateMeshBvh must evict cached BVH");
  const hitRaised = pickMesh(mutMesh.positions, mutMesh.indices, 500, 100, 0, 0, -1, 0);
  assert.ok(hitRaised !== null && Math.abs(hitRaised.t - (hitShifted.t - 25.0)) < 1e-3);

  // 5c. Vertex buffer replacement (new Float32Array)
  const replacedPos = new Float32Array(mutMesh.positions);
  for (let i = 0; i < replacedPos.length; i += 3) replacedPos[i + 1] -= 40.0;
  const hitReplaced = pickMesh(replacedPos, mutMesh.indices, 500, 100, 0, 0, -1, 0);
  assert.ok(hitReplaced !== null && Math.abs(hitReplaced.t - (hitRaised.t + 40.0)) < 1e-3);
}

// ============================================================================
// 6. Performance Benchmark on 61,952-Triangle Terrain (768 warmed queries)
// ============================================================================
// Warm JIT on all code paths
for (let r = 0; r < 2; r++) {
  for (const [ox, oy, oz, dx, dy, dz] of downRays) {
    pickMeshBvh(bvh, ox, oy, oz, dx, dy, dz);
    pickMesh(terrain.positions, terrain.indices, ox, oy, oz, dx, dy, dz);
    picker.intersect(ox, oy, oz, dx, dy, dz, resolve);
  }
}
for (let i = 0; i < 16; i++) {
  const [ox, oy, oz, dx, dy, dz] = downRays[i];
  pickMesh(terrain.positions, terrain.indices, ox, oy, oz, dx, dy, dz, { bvh: false });
}

const bvhTimings = [];
const autoTimings = [];
const pickerTimings = [];
for (let round = 0; round < 3; round++) {
  for (let i = 0; i < downRays.length; i++) {
    const [ox, oy, oz, dx, dy, dz] = downRays[i];

    let t0 = performance.now();
    pickMeshBvh(bvh, ox, oy, oz, dx, dy, dz);
    bvhTimings.push(performance.now() - t0);

    t0 = performance.now();
    pickMesh(terrain.positions, terrain.indices, ox, oy, oz, dx, dy, dz);
    autoTimings.push(performance.now() - t0);

    t0 = performance.now();
    picker.intersect(ox, oy, oz, dx, dy, dz, resolve);
    pickerTimings.push(performance.now() - t0);
  }
}

// Sample brute-force per-ray time on 32 rays (for speedup comparison)
const bruteTimings = [];
for (let i = 0; i < 32; i++) {
  const [ox, oy, oz, dx, dy, dz] = downRays[i];
  const t0 = performance.now();
  pickMesh(terrain.positions, terrain.indices, ox, oy, oz, dx, dy, dz, { bvh: false });
  bruteTimings.push(performance.now() - t0);
}

bvhTimings.sort((a, b) => a - b);
autoTimings.sort((a, b) => a - b);
pickerTimings.sort((a, b) => a - b);
bruteTimings.sort((a, b) => a - b);

const bvhMedianMs = percentile(bvhTimings, 0.5);
const bvhP95Ms = percentile(bvhTimings, 0.95);
const autoMedianMs = percentile(autoTimings, 0.5);
const autoP95Ms = percentile(autoTimings, 0.95);
const pickerMedianMs = percentile(pickerTimings, 0.5);
const pickerP95Ms = percentile(pickerTimings, 0.95);
const bruteMedianMs = percentile(bruteTimings, 0.5);

// Also compare midpoint-only strategy build & query time for visibility
const midBuildStart = performance.now();
const midBvh = buildMeshBvh(terrain.positions, terrain.indices, { strategy: "midpoint" });
const midBuildMs = performance.now() - midBuildStart;
const midTimings = [];
for (let round = 0; round < 3; round++) {
  for (let i = 0; i < downRays.length; i++) {
    const [ox, oy, oz, dx, dy, dz] = downRays[i];
    const t0 = performance.now();
    pickMeshBvh(midBvh, ox, oy, oz, dx, dy, dz);
    midTimings.push(performance.now() - t0);
  }
}
midTimings.sort((a, b) => a - b);
const midMedianMs = percentile(midTimings, 0.5);
const midP95Ms = percentile(midTimings, 0.95);

console.log(
  `[BVH2 Benchmark] Node ${process.version} ${process.arch} | tris=${terrain.triCount} nodes=${bvh.nodeCount} leaves=${bvh.leafCount} depth=${bvh.maxDepth}`
);
console.log(
  `  Build (auto):     cold=${coldBuildMs.toFixed(2)} ms | warm median=${medianBuildMs.toFixed(2)} ms (midpoint=${midBuildMs.toFixed(2)} ms)`
);
console.log(
  `  pickMeshBvh:      median=${bvhMedianMs.toFixed(4)} ms | p95=${bvhP95Ms.toFixed(4)} ms (midpoint median=${midMedianMs.toFixed(4)} ms p95=${midP95Ms.toFixed(4)} ms)`
);
console.log(
  `  pickMesh (auto):  median=${autoMedianMs.toFixed(4)} ms | p95=${autoP95Ms.toFixed(4)} ms`
);
console.log(
  `  FlintPicker BVH:  median=${pickerMedianMs.toFixed(4)} ms | p95=${pickerP95Ms.toFixed(4)} ms`
);
console.log(
  `  Brute-force scan: median=${bruteMedianMs.toFixed(4)} ms | speedup=${(bruteMedianMs / Math.max(bvhMedianMs, 1e-6)).toFixed(1)}x`
);

const coldLimitMs = 100;
let sample = { wallMs: coldBuildMs, waitMs, cpuMs };
for (let retry = 0; retry < 2 && sample.wallMs >= coldLimitMs; retry++) {
  // Only retry a measured interruption. Success still requires a new cold
  // wall-clock sample below the original limit, never a CPU-adjusted time.
  const queued = sample.waitMs != null && sample.wallMs - sample.waitMs < coldLimitMs;
  const paused = sample.cpuMs != null && sample.cpuMs < coldLimitMs && sample.wallMs - sample.cpuMs >= 10;
  if (!queued && !paused) break;
  console.log("  Interrupted cold sample, repeating in a fresh process:", sample);
  sample = JSON.parse(execFileSync(process.execPath, [fileURLToPath(import.meta.url), "--cold-build-sample"], { encoding: "utf8" }));
  console.log(`  Fresh cold build: ${sample.wallMs.toFixed(2)} ms`);
}
assert.ok(sample.wallMs < coldLimitMs,
  `Cold BVH build took ${sample.wallMs.toFixed(2)} ms (limit ${coldLimitMs} ms, ` +
  `run queue ${sample.waitMs ?? "unknown"} ms, thread CPU ${sample.cpuMs ?? "unknown"} ms)`);
assert.ok(medianBuildMs < 100, `Warm BVH build took ${medianBuildMs.toFixed(2)} ms (limit 100 ms)`);
assert.ok(bvhMedianMs < 0.02, `BVH median query ${bvhMedianMs.toFixed(4)} ms exceeded 0.02 ms`);
assert.ok(autoMedianMs < 0.02, `Auto-cached pickMesh median query ${autoMedianMs.toFixed(4)} ms exceeded 0.02 ms`);
assert.ok(pickerMedianMs < 0.02, `FlintPicker BVH median query ${pickerMedianMs.toFixed(4)} ms exceeded 0.02 ms`);

console.log("PASS: test_sketch_pick_bvh (100% parity across 512 rays + edge cases + invalidation + perf targets)");
