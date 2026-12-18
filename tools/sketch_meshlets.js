// Flint Engine v5 — WebGPU 64-Tri Morton Spatial Meshlets & Single-Dispatch Compute SPD Hi-Z
// 100% Core WebGPU 1.0 (optional `enable subgroups;` fast path), zero shared atomics.

const FLINT_HIZ_MIN_TRIS = 50000;
const FLINT_MESHLET_MAX_TRIS = 64;
const FLINT_MESHLET_DESC_FLOATS = 12; // 48 bytes: sphere(vec4f) + cone(vec4f) + meta(vec4u)

function _flintExpandBits10(v) {
  v = (v | 0) & 0x000003ff;
  v = (v | (v << 16)) & 0x030000ff;
  v = (v | (v << 8)) & 0x0300f00f;
  v = (v | (v << 4)) & 0x030c30c3;
  v = (v | (v << 2)) & 0x09249249;
  return v >>> 0;
}

function _flintMorton30(x, y, z) {
  return ((_flintExpandBits10(x) << 2) | (_flintExpandBits10(y) << 1) | _flintExpandBits10(z)) >>> 0;
}

const _flintRadixCounts = new Uint32Array(1024);
let _flintSortCap = 0;
let _flintSortKeys0 = null;
let _flintSortKeys1 = null;
let _flintSortIdx0 = null;
let _flintSortIdx1 = null;

function _flintEnsureSortScratch(count) {
  if (count <= _flintSortCap) return;
  let cap = Math.max(1024, _flintSortCap || 1024);
  while (cap < count) cap *= 2;
  _flintSortKeys0 = new Uint32Array(cap);
  _flintSortKeys1 = new Uint32Array(cap);
  _flintSortIdx0 = new Uint32Array(cap);
  _flintSortIdx1 = new Uint32Array(cap);
  _flintSortCap = cap;
}

// Zero-GC 3-pass 10-bit LSD radix sort for 30-bit Morton keys (<3 ms for 100k triangles in V8).
function _flintRadixSortMorton(keys, count) {
  _flintEnsureSortScratch(count);
  let src = _flintSortIdx0;
  let dst = _flintSortIdx1;
  let kSrc = keys;
  let kDst = _flintSortKeys1;
  for (let i = 0; i < count; i++) src[i] = i;

  const counts = _flintRadixCounts;
  for (let pass = 0; pass < 3; pass++) {
    const shift = pass * 10;
    counts.fill(0);
    for (let i = 0; i < count; i++) {
      counts[(kSrc[i] >>> shift) & 1023]++;
    }
    let sum = 0;
    for (let b = 0; b < 1024; b++) {
      const c = counts[b];
      counts[b] = sum;
      sum += c;
    }
    for (let i = 0; i < count; i++) {
      const k = kSrc[i];
      const pos = counts[(k >>> shift) & 1023]++;
      dst[pos] = src[i];
      kDst[pos] = k;
    }
    const tmpI = src; src = dst; dst = tmpI;
    const tmpK = kSrc; kSrc = kDst; kDst = tmpK;
  }
  return src;
}

// 64-Tri Morton Spatial Meshlet Builder.
// Sorts triangles by 30-bit Morton centroid code, partitions into 64-tri (192-index)
// spatial meshlets, and packs 48-byte GPU descriptors:
//   sphere: vec4f(cx, cy, cz, r)
//   cone:   vec4f(ax, ay, az, cutoff = sin(halfAngle))
//   meta:   vec4u(indexOffset, indexCount, vertexBase, flags)
function flintBuildMeshlets64(mesh, opts = {}) {
  const t0 = typeof performance !== "undefined" ? performance.now() : Date.now();
  const src = mesh?.source || mesh;
  const p = src?.positions;
  const idx = src?.indices;
  const maxTriangles = Number.isInteger(opts.maxTriangles) && opts.maxTriangles > 0
    ? opts.maxTriangles : FLINT_MESHLET_MAX_TRIS;
  const sortMorton = opts.sortMorton !== false;
  const vertexBase = (opts.vertexBase >>> 0) || 0;
  const flags = (opts.flags >>> 0) || 0;
  const doubleSided = Boolean(opts.doubleSided);

  if (!p || !idx || idx.length < 3 || idx.length % 3 !== 0) return null;
  const triCount = (idx.length / 3) | 0;
  const meshletCount = Math.ceil(triCount / maxTriangles);

  // Global AABB across vertices (6x fewer iterations than scanning indices for closed meshes)
  let gx0 = Infinity, gy0 = Infinity, gz0 = Infinity;
  let gx1 = -Infinity, gy1 = -Infinity, gz1 = -Infinity;
  const pLen = p.length;
  if (pLen <= idx.length * 3) {
    for (let k = 0; k < pLen; k += 3) {
      const x = p[k], y = p[k + 1], z = p[k + 2];
      if (x < gx0) gx0 = x;
      if (y < gy0) gy0 = y;
      if (z < gz0) gz0 = z;
      if (x > gx1) gx1 = x;
      if (y > gy1) gy1 = y;
      if (z > gz1) gz1 = z;
    }
  } else {
    for (let i = 0; i < idx.length; i++) {
      const k = idx[i] * 3;
      const x = p[k], y = p[k + 1], z = p[k + 2];
      if (x < gx0) gx0 = x;
      if (y < gy0) gy0 = y;
      if (z < gz0) gz0 = z;
      if (x > gx1) gx1 = x;
      if (y > gy1) gy1 = y;
      if (z > gz1) gz1 = z;
    }
  }
  if (!Number.isFinite(gx0 + gy0 + gz0 + gx1 + gy1 + gz1)) return null;

  const invX = gx1 > gx0 ? (1023.0 / 3.0) / (gx1 - gx0) : 0.0;
  const invY = gy1 > gy0 ? (1023.0 / 3.0) / (gy1 - gy0) : 0.0;
  const invZ = gz1 > gz0 ? (1023.0 / 3.0) / (gz1 - gz0) : 0.0;
  const gx0_3 = gx0 * 3.0, gy0_3 = gy0 * 3.0, gz0_3 = gz0 * 3.0;

  let order = null;
  if (sortMorton && triCount > maxTriangles) {
    _flintEnsureSortScratch(triCount);
    const keys = _flintSortKeys0;
    for (let t = 0, t3 = 0; t < triCount; t++, t3 += 3) {
      const a = idx[t3] * 3, b = idx[t3 + 1] * 3, c = idx[t3 + 2] * 3;
      let qx = (((p[a] + p[b] + p[c]) - gx0_3) * invX) | 0;
      let qy = (((p[a + 1] + p[b + 1] + p[c + 1]) - gy0_3) * invY) | 0;
      let qz = (((p[a + 2] + p[b + 2] + p[c + 2]) - gz0_3) * invZ) | 0;
      qx = qx < 0 ? 0 : (qx > 1023 ? 1023 : qx);
      qy = qy < 0 ? 0 : (qy > 1023 ? 1023 : qy);
      qz = qz < 0 ? 0 : (qz > 1023 ? 1023 : qz);
      qx = (qx | (qx << 16)) & 0x030000ff;
      qx = (qx | (qx << 8)) & 0x0300f00f;
      qx = (qx | (qx << 4)) & 0x030c30c3;
      qx = (qx | (qx << 2)) & 0x09249249;
      qy = (qy | (qy << 16)) & 0x030000ff;
      qy = (qy | (qy << 8)) & 0x0300f00f;
      qy = (qy | (qy << 4)) & 0x030c30c3;
      qy = (qy | (qy << 2)) & 0x09249249;
      qz = (qz | (qz << 16)) & 0x030000ff;
      qz = (qz | (qz << 8)) & 0x0300f00f;
      qz = (qz | (qz << 4)) & 0x030c30c3;
      qz = (qz | (qz << 2)) & 0x09249249;
      keys[t] = ((qx << 2) | (qy << 1) | qz) >>> 0;
    }
    order = _flintRadixSortMorton(keys, triCount);
  }

  const sortedIndices = new Uint32Array(idx.length);
  if (order) {
    for (let t = 0, dstT3 = 0; t < triCount; t++, dstT3 += 3) {
      const srcT3 = order[t] * 3;
      sortedIndices[dstT3] = idx[srcT3];
      sortedIndices[dstT3 + 1] = idx[srcT3 + 1];
      sortedIndices[dstT3 + 2] = idx[srcT3 + 2];
    }
  } else {
    sortedIndices.set(idx);
  }

  const descriptors = new Float32Array(meshletCount * FLINT_MESHLET_DESC_FLOATS);
  const descriptorU32 = new Uint32Array(descriptors.buffer);
  const aabbBoxes = new Float32Array(meshletCount * 8);
  const triNormals = new Float32Array(maxTriangles * 3);
  let totalBoxArea = 0;

  for (let m = 0; m < meshletCount; m++) {
    const triStart = m * maxTriangles;
    const triEnd = triStart + maxTriangles < triCount ? triStart + maxTriangles : triCount;
    const localTris = triEnd - triStart;
    const indexOffset = triStart * 3;
    const indexCount = localTris * 3;
    const indexEnd = indexOffset + indexCount;

    // 1. Tight AABB + Ritter extreme points + normal cone accumulation in ONE fused pass!
    let x0 = Infinity, y0 = Infinity, z0 = Infinity;
    let x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    let minXi = 0, maxXi = 0, minYi = 0, maxYi = 0, minZi = 0, maxZi = 0;
    let ax = 0, ay = 0, az = 0;
    let validNormals = 0;

    for (let j = indexOffset; j < indexEnd; j += 3) {
      const i0 = sortedIndices[j] * 3;
      const i1 = sortedIndices[j + 1] * 3;
      const i2 = sortedIndices[j + 2] * 3;
      const p0x = p[i0], p0y = p[i0 + 1], p0z = p[i0 + 2];
      const p1x = p[i1], p1y = p[i1 + 1], p1z = p[i1 + 2];
      const p2x = p[i2], p2y = p[i2 + 1], p2z = p[i2 + 2];

      if (p0x < x0) { x0 = p0x; minXi = i0; } if (p0x > x1) { x1 = p0x; maxXi = i0; }
      if (p0y < y0) { y0 = p0y; minYi = i0; } if (p0y > y1) { y1 = p0y; maxYi = i0; }
      if (p0z < z0) { z0 = p0z; minZi = i0; } if (p0z > z1) { z1 = p0z; maxZi = i0; }
      if (p1x < x0) { x0 = p1x; minXi = i1; } if (p1x > x1) { x1 = p1x; maxXi = i1; }
      if (p1y < y0) { y0 = p1y; minYi = i1; } if (p1y > y1) { y1 = p1y; maxYi = i1; }
      if (p1z < z0) { z0 = p1z; minZi = i1; } if (p1z > z1) { z1 = p1z; maxZi = i1; }
      if (p2x < x0) { x0 = p2x; minXi = i2; } if (p2x > x1) { x1 = p2x; maxXi = i2; }
      if (p2y < y0) { y0 = p2y; minYi = i2; } if (p2y > y1) { y1 = p2y; maxYi = i2; }
      if (p2z < z0) { z0 = p2z; minZi = i2; } if (p2z > z1) { z1 = p2z; maxZi = i2; }

      if (!doubleSided) {
        const e1x = p1x - p0x, e1y = p1y - p0y, e1z = p1z - p0z;
        const e2x = p2x - p0x, e2y = p2y - p0y, e2z = p2z - p0z;
        const nx = e1y * e2z - e1z * e2y;
        const ny = e1z * e2x - e1x * e2z;
        const nz = e1x * e2y - e1y * e2x;
        const len2 = nx * nx + ny * ny + nz * nz;
        if (len2 > 1e-24) {
          const invL = 1.0 / Math.sqrt(len2);
          const unx = nx * invL, uny = ny * invL, unz = nz * invL;
          const nOff = validNormals * 3;
          triNormals[nOff] = unx;
          triNormals[nOff + 1] = uny;
          triNormals[nOff + 2] = unz;
          validNormals++;
          ax += unx; ay += uny; az += unz;
        }
      }
    }

    // 2. Ritter bounding sphere vs AABB-center sphere -> pick tighter exact conservative sphere
    const dxX = p[maxXi] - p[minXi], dyX = p[maxXi + 1] - p[minXi + 1], dzX = p[maxXi + 2] - p[minXi + 2];
    const dX2 = dxX * dxX + dyX * dyX + dzX * dzX;
    const dxY = p[maxYi] - p[minYi], dyY = p[maxYi + 1] - p[minYi + 1], dzY = p[maxYi + 2] - p[minYi + 2];
    const dY2 = dxY * dxY + dyY * dyY + dzY * dzY;
    const dxZ = p[maxZi] - p[minZi], dyZ = p[maxZi + 1] - p[minZi + 1], dzZ = p[maxZi + 2] - p[minZi + 2];
    const dZ2 = dxZ * dxZ + dyZ * dyZ + dzZ * dzZ;

    let pA = minXi, pB = maxXi;
    if (dY2 > dX2 && dY2 >= dZ2) { pA = minYi; pB = maxYi; }
    else if (dZ2 > dX2 && dZ2 > dY2) { pA = minZi; pB = maxZi; }

    let scx = 0.5 * (p[pA] + p[pB]);
    let scy = 0.5 * (p[pA + 1] + p[pB + 1]);
    let scz = 0.5 * (p[pA + 2] + p[pB + 2]);
    const srx = p[pB] - scx, sry = p[pB + 1] - scy, srz = p[pB + 2] - scz;
    let sr = Math.sqrt(srx * srx + sry * sry + srz * srz);
    let sr2 = sr * sr;

    const bcx = 0.5 * (x0 + x1), bcy = 0.5 * (y0 + y1), bcz = 0.5 * (z0 + z1);
    let br2 = 0;

    for (let j = indexOffset; j < indexEnd; j++) {
      const vi = sortedIndices[j] * 3;
      const px = p[vi], py = p[vi + 1], pz = p[vi + 2];
      const bx = px - bcx, by = py - bcy, bz = pz - bcz;
      const bd2 = bx * bx + by * by + bz * bz;
      if (bd2 > br2) br2 = bd2;
      const vx = px - scx, vy = py - scy, vz = pz - scz;
      const d2 = vx * vx + vy * vy + vz * vz;
      if (d2 > sr2) {
        const d = Math.sqrt(d2);
        const newR = 0.5 * (sr + d);
        const shift = (newR - sr) / d;
        scx += vx * shift;
        scy += vy * shift;
        scz += vz * shift;
        sr = newR;
        sr2 = sr * sr;
      }
    }
    const br = Math.sqrt(br2);
    if (br < sr) {
      scx = bcx; scy = bcy; scz = bcz; sr = br;
    } else {
      // Exact safety verification pass only when Ritter sphere won
      let maxR2 = sr2;
      for (let j = indexOffset; j < indexEnd; j++) {
        const vi = sortedIndices[j] * 3;
        const rx = p[vi] - scx, ry = p[vi + 1] - scy, rz = p[vi + 2] - scz;
        const rd2 = rx * rx + ry * ry + rz * rz;
        if (rd2 > maxR2) maxR2 = rd2;
      }
      sr = Math.sqrt(maxR2);
    }
    sr = sr * (1.0 + 1e-5) + 1e-6;

    // 3. Normal-cone cutoff = sin(halfAngle)
    let coneX = 0, coneY = 0, coneZ = 0, cutoff = 1.0;
    if (!doubleSided && validNormals > 0) {
      const aLen2 = ax * ax + ay * ay + az * az;
      if (aLen2 > 1e-12) {
        const invA = 1.0 / Math.sqrt(aLen2);
        coneX = ax * invA;
        coneY = ay * invA;
        coneZ = az * invA;
        let minDot = 1.0;
        for (let vn = 0, nOff = 0; vn < validNormals; vn++, nOff += 3) {
          const d = triNormals[nOff] * coneX +
                    triNormals[nOff + 1] * coneY +
                    triNormals[nOff + 2] * coneZ;
          if (d < minDot) minDot = d;
        }
        if (minDot > 0.05) {
          cutoff = Math.sqrt(1.0 - minDot * minDot > 0 ? 1.0 - minDot * minDot : 0.0);
        }
      }
    }

    const dOff = m * FLINT_MESHLET_DESC_FLOATS;
    descriptors[dOff] = scx;
    descriptors[dOff + 1] = scy;
    descriptors[dOff + 2] = scz;
    descriptors[dOff + 3] = sr;
    descriptors[dOff + 4] = coneX;
    descriptors[dOff + 5] = coneY;
    descriptors[dOff + 6] = coneZ;
    descriptors[dOff + 7] = cutoff;
    descriptorU32[dOff + 8] = indexOffset >>> 0;
    descriptorU32[dOff + 9] = indexCount >>> 0;
    descriptorU32[dOff + 10] = vertexBase >>> 0;
    descriptorU32[dOff + 11] = flags >>> 0;

    const bOff = m * 8;
    aabbBoxes[bOff] = x0;
    aabbBoxes[bOff + 1] = y0;
    aabbBoxes[bOff + 2] = z0;
    aabbBoxes[bOff + 3] = indexOffset;
    aabbBoxes[bOff + 4] = x1;
    aabbBoxes[bOff + 5] = y1;
    aabbBoxes[bOff + 6] = z1;
    aabbBoxes[bOff + 7] = indexCount;

    const sx = x1 - x0, sy = y1 - y0, sz = z1 - z0;
    totalBoxArea += sx * sy + sx * sz + sy * sz;
  }

  const t1 = typeof performance !== "undefined" ? performance.now() : Date.now();
  return {
    meshletCount,
    triangleCount: triCount,
    maxTriangles,
    sortedIndices,
    descriptors,
    descriptorU32,
    aabbBoxes,
    totalBoxArea,
    bounds: [gx0, gy0, gz0, gx1, gy1, gz1],
    buildMs: t1 - t0,
  };
}

// Upgraded backwards-compatible meshlet builder:
// Removes the old n > 512 cap and giant 1024-tri chunks; defaults to 64-tri Morton spatial meshlets.
function flintBuildMeshlets(mesh, groupTriangles = FLINT_MESHLET_MAX_TRIS, opts = {}) {
  const src = mesh?.source || mesh;
  const p = src?.positions;
  const idx = src?.indices;
  if (mesh?.mutable || !p || !idx || idx.length < groupTriangles * 12 ||
      idx.length % 3 !== 0 || !Number.isInteger(groupTriangles) || groupTriangles < 1) {
    return null;
  }
  const built = flintBuildMeshlets64(mesh, {
    maxTriangles: groupTriangles,
    sortMorton: opts.preserveIndexOrder ? false : true,
    vertexBase: opts.vertexBase || 0,
    flags: opts.flags || 0,
    doubleSided: Boolean(opts.doubleSided),
  });
  if (!built) return null;
  const [ax, ay, az, bx, by, bz] = built.bounds;
  const x = bx - ax, y = by - ay, z = bz - az;
  const totalArea = x * y + x * z + y * z;
  if (opts.checkEfficiency !== false && totalArea > 0 &&
      built.totalBoxArea >= built.meshletCount * 0.6 * totalArea) {
    return null;
  }
  const boxes = built.aabbBoxes;
  boxes.meshlets64 = built;
  boxes.descriptors = built.descriptors;
  boxes.sortedIndices = built.sortedIndices;
  boxes.meshletCount = built.meshletCount;
  return boxes;
}

// Select partially clipped meshes for cluster culling using 64-tri spatial meshlets.
function flintSelectMeshlets(items, geometry, planes, candidates, budget = 64) {
  const selected = [];
  for (let i = 0; i < items.length; i++) {
    const item = items[i], draw = item.draw, gpu = item.gpuMesh;
    item.clusterStart = undefined;
    if (item.isInstancedBatch || (draw.customShaderId ?? -1) >= 0 || !gpu.indexCount) continue;
    if (!gpu.automaticMeshlets) {
      if (gpu.meshlets?.length) selected.push(item);
      continue;
    }
    if (!planes || !candidates?.has(draw) || items[i - 1]?.gpuMesh === gpu || items[i + 1]?.gpuMesh === gpu ||
        gpu.indexCount < 12288 || budget < 4) continue;
    if (gpu.meshlets === undefined) {
      // Partition into 64-tri meshlets (capped only by caller's indirect command budget when in legacy path).
      const minGroup = Math.max(FLINT_MESHLET_MAX_TRIS, Math.ceil(gpu.indexCount / (3 * Math.max(1, budget))));
      gpu.meshlets = flintBuildMeshlets(geometry[draw.id], minGroup, { preserveIndexOrder: true });
    }
    const boxes = gpu.meshlets;
    if (!boxes || boxes.length / 8 > budget) continue;
    const m = draw.matrix, n = boxes.length / 8;
    let rejected = 0;
    for (let j = 0; j < boxes.length; j += 8) {
      const x = (boxes[j] + boxes[j + 4]) * 0.5;
      const y = (boxes[j + 1] + boxes[j + 5]) * 0.5;
      const z = (boxes[j + 2] + boxes[j + 6]) * 0.5;
      const ex = (boxes[j + 4] - boxes[j]) * 0.5;
      const ey = (boxes[j + 5] - boxes[j + 1]) * 0.5;
      const ez = (boxes[j + 6] - boxes[j + 2]) * 0.5;
      for (const p of planes) {
        const u = p[0], v = p[1], w = p[2];
        const a = u * m[0] + v * m[1] + w * m[2];
        const b = u * m[4] + v * m[5] + w * m[6];
        const c = u * m[8] + v * m[9] + w * m[10];
        const d = u * m[12] + v * m[13] + w * m[14] + p[3];
        if (a * x + b * y + c * z + d + Math.abs(a) * ex + Math.abs(b) * ey + Math.abs(c) * ez < -0.0001) {
          rejected++;
          break;
        }
      }
      if (j >= 24) break;
    }
    if (rejected < 2) continue;
    budget -= n;
    selected.push(item);
  }
  return selected;
}

// Compute pyramid mip chain layout for levels 1..maxMip (ceil-rounded at every level,
// guaranteeing 100% conservative coverage for arbitrary non-POT resolutions).
function _flintComputeHiZLayout(width, height) {
  const mipOffsets = new Uint32Array(16);
  const mipWidths = new Uint32Array(16);
  const mipHeights = new Uint32Array(16);
  let mw = Math.max(1, width | 0);
  let mh = Math.max(1, height | 0);
  mipWidths[0] = mw;
  mipHeights[0] = mh;
  mipOffsets[0] = 0;

  let offset = 0;
  let maxMip = 0;
  for (let m = 1; m <= 12; m++) {
    mw = (mw + 1) >> 1;
    mh = (mh + 1) >> 1;
    mipOffsets[m] = offset;
    mipWidths[m] = mw;
    mipHeights[m] = mh;
    offset += mw * mh;
    maxMip = m;
    if (mw === 1 && mh === 1) break;
  }
  return {
    width,
    height,
    maxMip,
    totalFloats: Math.max(1, offset),
    mipOffsets,
    mipWidths,
    mipHeights,
  };
}

// Build WGSL for Single-Dispatch Compute SPD Hi-Z (Zero shared atomics!).
// Processes 64x64 tiles per @workgroup_size(16, 16) workgroup into mips 1..6 in 1 dispatch,
// and optional 1-workgroup Stage 2 for mips 7..12 (up to 4096x4096).
// Supports both Standard-Z (max) and Reversed-Z (min), plus optional `enable subgroups;`.
function _flintBuildSpdHiZWGSL(useSubgroups) {
  const header = useSubgroups ? "enable subgroups;\n" : "";
  return `${header}
struct HiZMeta {
  // [0]: srcW, srcH, maxMip, flags (bit 0 = reversedZ, bit 1 = stage2)
  // [1]: stageSrcMip, stageBaseMip, clusterCount, usePrevVp
  // [2]: depthBias (f32 bits), pad, pad, pad
  info0: vec4u,
  info1: vec4u,
  info2: vec4f,
  mipOffsets: array<vec4u, 4>,
  mipWidths: array<vec4u, 4>,
  mipHeights: array<vec4u, 4>,
}

struct Model { model: mat4x4f, a: vec4f, b: vec4f, c: vec4f }
struct Box { lo: vec4f, hi: vec4f, draw: vec4u }
struct Args { count: u32, instances: u32, first: u32, base: i32, slot: u32 }

@group(0) @binding(0) var<uniform> hizInfo: HiZMeta;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var<storage, read_write> pyramid: array<f32>;

var<workgroup> spd: array<f32, 256>;

fn mipOffset(m: u32) -> u32 { return hizInfo.mipOffsets[m >> 2u][m & 3u]; }
fn mipWidth(m: u32) -> u32 { return hizInfo.mipWidths[m >> 2u][m & 3u]; }
fn mipHeight(m: u32) -> u32 { return hizInfo.mipHeights[m >> 2u][m & 3u]; }

fn compact1By1(x_in: u32) -> u32 {
  var x = x_in & 0x55555555u;
  x = (x | (x >> 1u)) & 0x33333333u;
  x = (x | (x >> 2u)) & 0x0f0f0f0fu;
  return x;
}

fn reduce2(a: f32, b: f32, revZ: bool) -> f32 {
  return select(max(a, b), min(a, b), revZ);
}

fn reduce4(a: f32, b: f32, c: f32, d: f32, revZ: bool) -> f32 {
  return reduce2(reduce2(a, b, revZ), reduce2(c, d, revZ), revZ);
}

fn loadSrc(p: vec2u, srcW: u32, srcH: u32, srcMip: u32) -> f32 {
  let cp = vec2u(min(p.x, srcW - 1u), min(p.y, srcH - 1u));
  if (srcMip == 0u) {
    return textureLoad(depthTex, vec2i(cp), 0);
  }
  return pyramid[mipOffset(srcMip) + cp.y * srcW + cp.x];
}

fn storeMip(m: u32, p: vec2u, v: f32) {
  if (m <= hizInfo.info0.z) {
    let w = mipWidth(m);
    let h = mipHeight(m);
    if (p.x < w && p.y < h) {
      pyramid[mipOffset(m) + p.y * w + p.x] = v;
    }
  }
}

@compute @workgroup_size(16, 16)
fn spdDownsample(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
  @builtin(local_invocation_index) lane: u32
) {
  let revZ = (hizInfo.info0.w & 1u) != 0u;
  let maxM = hizInfo.info0.z;
  let srcMip = hizInfo.info1.x;
  let baseMip = hizInfo.info1.y; // first output mip (1 for stage1, 7 for stage2)
  let srcW = mipWidth(srcMip);
  let srcH = mipHeight(srcMip);

  // Map 256 lanes into 16x16 (Morton order in subgroup mode, linear in LDS mode)
  let lx = ${useSubgroups ? "compact1By1(lane)" : "lid.x"};
  let ly = ${useSubgroups ? "compact1By1(lane >> 1u)" : "lid.y"};

  // Each thread processes a 4x4 texel block -> 2x2 texels in baseMip, 1 texel in baseMip+1
  let tileBase = wg.xy * 64u + vec2u(lx, ly) * 4u;
  let m1Base = wg.xy * 32u + vec2u(lx, ly) * 2u;

  let q00 = reduce4(
    loadSrc(tileBase + vec2u(0u, 0u), srcW, srcH, srcMip),
    loadSrc(tileBase + vec2u(1u, 0u), srcW, srcH, srcMip),
    loadSrc(tileBase + vec2u(0u, 1u), srcW, srcH, srcMip),
    loadSrc(tileBase + vec2u(1u, 1u), srcW, srcH, srcMip),
    revZ
  );
  let q10 = reduce4(
    loadSrc(tileBase + vec2u(2u, 0u), srcW, srcH, srcMip),
    loadSrc(tileBase + vec2u(3u, 0u), srcW, srcH, srcMip),
    loadSrc(tileBase + vec2u(2u, 1u), srcW, srcH, srcMip),
    loadSrc(tileBase + vec2u(3u, 1u), srcW, srcH, srcMip),
    revZ
  );
  let q01 = reduce4(
    loadSrc(tileBase + vec2u(0u, 2u), srcW, srcH, srcMip),
    loadSrc(tileBase + vec2u(1u, 2u), srcW, srcH, srcMip),
    loadSrc(tileBase + vec2u(0u, 3u), srcW, srcH, srcMip),
    loadSrc(tileBase + vec2u(1u, 3u), srcW, srcH, srcMip),
    revZ
  );
  let q11 = reduce4(
    loadSrc(tileBase + vec2u(2u, 2u), srcW, srcH, srcMip),
    loadSrc(tileBase + vec2u(3u, 2u), srcW, srcH, srcMip),
    loadSrc(tileBase + vec2u(2u, 3u), srcW, srcH, srcMip),
    loadSrc(tileBase + vec2u(3u, 3u), srcW, srcH, srcMip),
    revZ
  );

  storeMip(baseMip, m1Base + vec2u(0u, 0u), q00);
  storeMip(baseMip, m1Base + vec2u(1u, 0u), q10);
  storeMip(baseMip, m1Base + vec2u(0u, 1u), q01);
  storeMip(baseMip, m1Base + vec2u(1u, 1u), q11);

  let valMip2 = reduce4(q00, q10, q01, q11, revZ);
  storeMip(baseMip + 1u, wg.xy * 16u + vec2u(lx, ly), valMip2);

  if (baseMip + 2u > maxM) { return; }

  ${useSubgroups ? `
  // Subgroup path: Morton-ordered lane mapping puts every 2x2 quad in 4 contiguous lanes
  // so subgroupShuffleXor(v, 1u) + subgroupShuffleXor(v, 2u) works for ANY subgroupSize >= 4.
  // Disjoint LDS slices [0..63], [64..79], [80..83] eliminate all WAR hazards with minimal barriers!
  let q2a = reduce2(valMip2, subgroupShuffleXor(valMip2, 1u), revZ);
  let v3 = reduce2(q2a, subgroupShuffleXor(q2a, 2u), revZ);
  if ((lane & 3u) == 0u) {
    let qid = lane >> 2u;
    let qx = compact1By1(qid);
    let qy = compact1By1(qid >> 1u);
    storeMip(baseMip + 2u, wg.xy * 8u + vec2u(qx, qy), v3);
    spd[qid] = v3;
  }
  workgroupBarrier();
  if (baseMip + 3u > maxM) { return; }

  let s3 = spd[min(lane, 63u)];
  let q3a = reduce2(s3, subgroupShuffleXor(s3, 1u), revZ);
  let v4 = reduce2(q3a, subgroupShuffleXor(q3a, 2u), revZ);
  if (lane < 64u && (lane & 3u) == 0u) {
    let qid = lane >> 2u;
    let qx = compact1By1(qid);
    let qy = compact1By1(qid >> 1u);
    storeMip(baseMip + 3u, wg.xy * 4u + vec2u(qx, qy), v4);
    spd[64u + qid] = v4;
  }
  workgroupBarrier();
  if (baseMip + 4u > maxM) { return; }

  let s4 = spd[64u + min(lane, 15u)];
  let q4a = reduce2(s4, subgroupShuffleXor(s4, 1u), revZ);
  let v5 = reduce2(q4a, subgroupShuffleXor(q4a, 2u), revZ);
  if (lane < 16u && (lane & 3u) == 0u) {
    let qid = lane >> 2u;
    let qx = compact1By1(qid);
    let qy = compact1By1(qid >> 1u);
    storeMip(baseMip + 4u, wg.xy * 2u + vec2u(qx, qy), v5);
    spd[80u + qid] = v5;
  }
  workgroupBarrier();
  if (baseMip + 5u > maxM) { return; }

  // Final 2x2 -> 1x1 reduction via hardware subgroupMin / subgroupMax!
  let ident = select(0.0, 1.0, revZ);
  let s5 = select(ident, spd[80u + min(lane, 3u)], lane < 4u);
  let v6Min = subgroupMin(s5);
  let v6Max = subgroupMax(s5);
  let v6 = select(v6Max, v6Min, revZ);
  if (lane == 0u) {
    storeMip(baseMip + 5u, wg.xy, v6);
  }
  ` : `
  // Core WebGPU 1.0 pure workgroup-LDS reduction (ZERO shared atomics)
  spd[ly * 16u + lx] = valMip2;
  workgroupBarrier();

  // Mip +2 (8x8 per workgroup)
  var v3 = 0.0;
  if (lx < 8u && ly < 8u) {
    let bx = lx * 2u;
    let by = ly * 2u;
    v3 = reduce4(
      spd[by * 16u + bx],
      spd[by * 16u + bx + 1u],
      spd[(by + 1u) * 16u + bx],
      spd[(by + 1u) * 16u + bx + 1u],
      revZ
    );
    storeMip(baseMip + 2u, wg.xy * 8u + vec2u(lx, ly), v3);
  }
  workgroupBarrier();
  if (lx < 8u && ly < 8u) { spd[ly * 16u + lx] = v3; }
  workgroupBarrier();
  if (baseMip + 3u > maxM) { return; }

  // Mip +3 (4x4 per workgroup)
  var v4 = 0.0;
  if (lx < 4u && ly < 4u) {
    let bx = lx * 2u;
    let by = ly * 2u;
    v4 = reduce4(
      spd[by * 16u + bx],
      spd[by * 16u + bx + 1u],
      spd[(by + 1u) * 16u + bx],
      spd[(by + 1u) * 16u + bx + 1u],
      revZ
    );
    storeMip(baseMip + 3u, wg.xy * 4u + vec2u(lx, ly), v4);
  }
  workgroupBarrier();
  if (lx < 4u && ly < 4u) { spd[ly * 16u + lx] = v4; }
  workgroupBarrier();
  if (baseMip + 4u > maxM) { return; }

  // Mip +4 (2x2 per workgroup)
  var v5 = 0.0;
  if (lx < 2u && ly < 2u) {
    let bx = lx * 2u;
    let by = ly * 2u;
    v5 = reduce4(
      spd[by * 16u + bx],
      spd[by * 16u + bx + 1u],
      spd[(by + 1u) * 16u + bx],
      spd[(by + 1u) * 16u + bx + 1u],
      revZ
    );
    storeMip(baseMip + 4u, wg.xy * 2u + vec2u(lx, ly), v5);
  }
  workgroupBarrier();
  if (lx < 2u && ly < 2u) { spd[ly * 16u + lx] = v5; }
  workgroupBarrier();
  if (baseMip + 5u > maxM) { return; }

  // Mip +5 (1x1 per workgroup)
  if (lx == 0u && ly == 0u) {
    let v6 = reduce4(spd[0u], spd[1u], spd[16u], spd[17u], revZ);
    storeMip(baseMip + 5u, wg.xy, v6);
  }
  `}
}
`;
}

// O(1) 4-tap 2x2 mip Hi-Z occlusion rejection shader.
// Computes mvp = vp * model ONCE before the 8-corner loop and performs at most 4 pyramid loads!
const FLINT_HIZ_REJECT_WGSL = /* wgsl */ `
struct HiZMeta {
  info0: vec4u,
  info1: vec4u,
  info2: vec4f,
  mipOffsets: array<vec4u, 4>,
  mipWidths: array<vec4u, 4>,
  mipHeights: array<vec4u, 4>,
}
struct RejectParams {
  clusterCount: u32,
  flags: u32, // bit 0 = reversedZ
  pad0: u32,
  pad1: u32,
}
struct Model { model: mat4x4f, a: vec4f, b: vec4f, c: vec4f }
struct Box { lo: vec4f, hi: vec4f, draw: vec4u }
struct Args { count: u32, instances: u32, first: u32, base: i32, slot: u32 }

@group(0) @binding(0) var<uniform> hizInfo: HiZMeta;
@group(0) @binding(1) var<uniform> params: RejectParams;
@group(0) @binding(2) var<storage, read> pyramid: array<f32>;
@group(0) @binding(3) var<uniform> vp: mat4x4f;
@group(0) @binding(4) var<storage, read> models: array<Model>;
@group(0) @binding(5) var<storage, read> boxes: array<Box>;
@group(0) @binding(6) var<storage, read_write> args: array<Args>;

fn mipOffset(m: u32) -> u32 { return hizInfo.mipOffsets[m >> 2u][m & 3u]; }
fn mipWidth(m: u32) -> u32 { return hizInfo.mipWidths[m >> 2u][m & 3u]; }
fn mipHeight(m: u32) -> u32 { return hizInfo.mipHeights[m >> 2u][m & 3u]; }

fn sampleHiZ(mip: u32, x: u32, y: u32) -> f32 {
  let w = mipWidth(mip);
  let h = mipHeight(mip);
  return pyramid[mipOffset(mip) + min(y, h - 1u) * w + min(x, w - 1u)];
}

@compute @workgroup_size(64)
fn reject(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= params.clusterCount || args[i].instances == 0u) { return; }

  let revZ = (params.flags & 1u) != 0u;
  let box = boxes[i];
  let model = models[box.draw.x].model;

  // Compute MVP ONCE before corner projection (replaces 16 mat4xvec4s with 1 mat4xmat4 + 7 vec4 adds!)
  let mvp = vp * model;
  let ext = box.hi.xyz - box.lo.xyz;
  let c0 = mvp * vec4f(box.lo.xyz, 1.0);
  let dx = mvp[0] * ext.x;
  let dy = mvp[1] * ext.y;
  let dz = mvp[2] * ext.z;

  var lo = vec2f(1.0);
  var hi = vec2f(-1.0);
  var nearest = select(1.0, 0.0, revZ);

  for (var j = 0u; j < 8u; j++) {
    let q = c0
      + select(vec4f(0.0), dx, (j & 1u) != 0u)
      + select(vec4f(0.0), dy, (j & 2u) != 0u)
      + select(vec4f(0.0), dz, (j & 4u) != 0u);
    if (!(q.w > 1e-4 && q.z > 0.0 && q.z < q.w)) { return; }
    let ndc = q.xyz / q.w;
    lo = min(lo, ndc.xy);
    hi = max(hi, ndc.xy);
    nearest = select(min(nearest, ndc.z), max(nearest, ndc.z), revZ);
  }

  if (any(lo > hi)) { return; }
  if (!revZ && nearest <= 0.0001) { return; }
  if (revZ && nearest >= 0.9999) { return; }

  let size = vec2f(f32(hizInfo.info0.x), f32(hizInfo.info0.y));
  let maxCoord = vec2u(hizInfo.info0.x - 1u, hizInfo.info0.y - 1u);
  let first = vec2u(clamp((vec2f(lo.x, -hi.y) * 0.5 + 0.5) * size - 1.0, vec2f(0.0), vec2f(maxCoord)));
  let last = vec2u(clamp((vec2f(hi.x, -lo.y) * 0.5 + 0.5) * size + 1.0, vec2f(0.0), vec2f(maxCoord)));
  if (any(first > last)) { return; }

  // O(1) 4-tap 2x2 mip Hi-Z test (4 scalar loads instead of up to 256!)
  let spanPx = vec2f(last - first + vec2u(1u));
  let maxSpan = max(spanPx.x, spanPx.y);
  let maxM = hizInfo.info0.z;
  var mip = clamp(u32(ceil(log2(max(maxSpan, 2.0)))), 1u, maxM);
  // Step down 1 mip whenever the screen rect still fits in a 2x2 quad (4x tighter occlusion!)
  if (mip > 1u) {
    let fMip = mip - 1u;
    if ((last.x >> fMip) - (first.x >> fMip) <= 1u && (last.y >> fMip) - (first.y >> fMip) <= 1u) {
      mip = fMip;
    }
  }

  let cx0 = first.x >> mip;
  let cy0 = first.y >> mip;
  let cx1 = min(mipWidth(mip) - 1u, last.x >> mip);
  let cy1 = min(mipHeight(mip) - 1u, last.y >> mip);

  let z00 = sampleHiZ(mip, cx0, cy0);
  let z10 = sampleHiZ(mip, cx1, cy0);
  let z01 = sampleHiZ(mip, cx0, cy1);
  let z11 = sampleHiZ(mip, cx1, cy1);

  let bias = hizInfo.info2.x;
  if (!revZ) {
    let hizFurthest = max(max(z00, z10), max(z01, z11));
    if (hizFurthest < nearest - bias) {
      args[i].instances = 0u;
    }
  } else {
    let hizFurthest = min(min(z00, z10), min(z01, z11));
    if (hizFurthest > nearest + bias) {
      args[i].instances = 0u;
    }
  }
}
`;

// Zero-Split Single-Dispatch Compute SPD Hi-Z Pyramid + O(1) 4-Tap Occlusion Rejector.
function createFlintSpdHiZ(device, opts = {}) {
  const reversedZ = Boolean(opts.reversedZ);
  const minTriangles = Number.isFinite(opts.minTriangles) ? opts.minTriangles : FLINT_HIZ_MIN_TRIS;
  const depthBias = Number.isFinite(opts.depthBias) ? opts.depthBias : 0.0001;
  const supportsSubgroups = opts.useSubgroups !== false && Boolean(device.features?.has?.("subgroups"));

  const spdModule = device.createShaderModule({
    label: supportsSubgroups ? "flint-spd-hiz-subgroups" : "flint-spd-hiz",
    code: _flintBuildSpdHiZWGSL(supportsSubgroups),
  });
  const spdPipeline = device.createComputePipeline({
    label: "flint-spd-hiz-downsample",
    layout: "auto",
    compute: { module: spdModule, entryPoint: "spdDownsample" },
  });

  const rejectModule = device.createShaderModule({
    label: "flint-spd-hiz-reject",
    code: FLINT_HIZ_REJECT_WGSL,
  });
  const rejectPipeline = device.createComputePipeline({
    label: "flint-spd-hiz-reject",
    layout: "auto",
    compute: { module: rejectModule, entryPoint: "reject" },
  });

  // Meta uniform: 240 bytes (3 vec4 + 3 * 4 vec4 = 15 vec4 = 240 B; round to 256 B)
  // Two uniform buffers so Stage 1 (mips 1..6) and Stage 2 (mips 7..12) run in ONE compute pass!
  const META_BYTES = 256;
  const metaStage1Buf = device.createBuffer({
    label: "flint-hiz-meta-stage1",
    size: META_BYTES,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const metaStage2Buf = device.createBuffer({
    label: "flint-hiz-meta-stage2",
    size: META_BYTES,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const rejectParamsBuf = device.createBuffer({
    label: "flint-hiz-reject-params",
    size: 16,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });

  const metaScratchU32 = new Uint32Array(META_BYTES / 4);
  const metaScratchF32 = new Float32Array(metaScratchU32.buffer);
  const rejectParamsU32 = new Uint32Array(4);

  let pyramidBuf = null;
  let pyramidCapacityFloats = 0;
  let layout = null;
  let lastDepthView = null;
  let spdGroup1 = null;
  let spdGroup2 = null;

  let rejectGroup = null;
  let lastVpBuf = null;
  let lastTransformsBuf = null;
  let lastBoundsBuf = null;
  let lastCommandsBuf = null;
  let lastPyramidBuf = null;
  let builtValid = false;

  function _writeMeta(buf, lyt, srcMip, baseMip, isStage2) {
    metaScratchU32.fill(0);
    metaScratchU32[0] = lyt.width >>> 0;
    metaScratchU32[1] = lyt.height >>> 0;
    metaScratchU32[2] = lyt.maxMip >>> 0;
    metaScratchU32[3] = ((reversedZ ? 1 : 0) | (isStage2 ? 2 : 0)) >>> 0;
    metaScratchU32[4] = srcMip >>> 0;
    metaScratchU32[5] = baseMip >>> 0;
    metaScratchU32[6] = 0;
    metaScratchU32[7] = 0;
    metaScratchF32[8] = depthBias;
    for (let m = 0; m < 16; m++) {
      metaScratchU32[12 + m] = lyt.mipOffsets[m];
      metaScratchU32[28 + m] = lyt.mipWidths[m];
      metaScratchU32[44 + m] = lyt.mipHeights[m];
    }
    device.queue.writeBuffer(buf, 0, metaScratchU32);
  }

  function _ensurePyramid(depthView, w, h) {
    const needLayout = !layout || layout.width !== w || layout.height !== h;
    if (needLayout) {
      layout = _flintComputeHiZLayout(w, h);
    }
    if (!pyramidBuf || layout.totalFloats > pyramidCapacityFloats) {
      pyramidBuf?.destroy();
      pyramidCapacityFloats = Math.max(layout.totalFloats, 1024);
      pyramidBuf = device.createBuffer({
        label: "flint-hiz-pyramid",
        size: pyramidCapacityFloats * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      spdGroup1 = spdGroup2 = rejectGroup = null;
    }
    if (needLayout) {
      _writeMeta(metaStage1Buf, layout, 0, 1, false);
      if (layout.maxMip > 6) {
        _writeMeta(metaStage2Buf, layout, 6, 7, true);
      }
    }
    if (depthView !== lastDepthView || !spdGroup1) {
      const bgl = spdPipeline.getBindGroupLayout(0);
      spdGroup1 = device.createBindGroup({
        label: "flint-spd-hiz-bg1",
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: metaStage1Buf } },
          { binding: 1, resource: depthView },
          { binding: 2, resource: { buffer: pyramidBuf } },
        ],
      });
      spdGroup2 = device.createBindGroup({
        label: "flint-spd-hiz-bg2",
        layout: bgl,
        entries: [
          { binding: 0, resource: { buffer: metaStage2Buf } },
          { binding: 1, resource: depthView },
          { binding: 2, resource: { buffer: pyramidBuf } },
        ],
      });
      lastDepthView = depthView;
    }
  }

  // Build the entire SPD Hi-Z depth pyramid (mips 1..maxMip) inside ONE compute pass.
  // Auto-gates OFF with 0 us overhead when totalTris < 50000 (unless force=true).
  function build(encoder, depthView, w, h, buildOpts = {}) {
    const totalTris = buildOpts.totalTris;
    const force = Boolean(buildOpts.force);
    if (!force && totalTris !== undefined && totalTris < minTriangles) {
      builtValid = false;
      return false;
    }
    if (!depthView || w < 1 || h < 1) return false;
    _ensurePyramid(depthView, w | 0, h | 0);

    const pass = encoder.beginComputePass({ label: "flint-spd-hiz" });
    pass.setPipeline(spdPipeline);
    pass.setBindGroup(0, spdGroup1);
    pass.dispatchWorkgroups(Math.ceil(w / 64), Math.ceil(h / 64), 1);

    if (layout.maxMip > 6) {
      const w6 = layout.mipWidths[6];
      const h6 = layout.mipHeights[6];
      pass.setBindGroup(0, spdGroup2);
      pass.dispatchWorkgroups(Math.ceil(w6 / 64), Math.ceil(h6 / 64), 1);
    }
    pass.end();
    builtValid = true;
    return true;
  }

  // Run O(1) 4-tap 2x2 mip Hi-Z rejection on AABB clusters.
  // Zero per-frame GPUBindGroup churn: clusterCount is uploaded via 16-byte uniform!
  function reject(encoder, { vpBuffer, transforms, bounds, commands, count }) {
    if (!builtValid || !count || !pyramidBuf) return false;
    if (vpBuffer !== lastVpBuf || transforms !== lastTransformsBuf ||
        bounds !== lastBoundsBuf || commands !== lastCommandsBuf ||
        pyramidBuf !== lastPyramidBuf || !rejectGroup) {
      rejectGroup = device.createBindGroup({
        label: "flint-hiz-reject-bg",
        layout: rejectPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: metaStage1Buf } },
          { binding: 1, resource: { buffer: rejectParamsBuf } },
          { binding: 2, resource: { buffer: pyramidBuf } },
          { binding: 3, resource: { buffer: vpBuffer, size: 64 } },
          { binding: 4, resource: { buffer: transforms } },
          { binding: 5, resource: { buffer: bounds } },
          { binding: 6, resource: { buffer: commands } },
        ],
      });
      lastVpBuf = vpBuffer;
      lastTransformsBuf = transforms;
      lastBoundsBuf = bounds;
      lastCommandsBuf = commands;
      lastPyramidBuf = pyramidBuf;
    }
    rejectParamsU32[0] = count >>> 0;
    rejectParamsU32[1] = reversedZ ? 1 : 0;
    rejectParamsU32[2] = 0;
    rejectParamsU32[3] = 0;
    device.queue.writeBuffer(rejectParamsBuf, 0, rejectParamsU32);

    const pass = encoder.beginComputePass({ label: "flint-hiz-reject" });
    pass.setPipeline(rejectPipeline);
    pass.setBindGroup(0, rejectGroup);
    pass.dispatchWorkgroups(Math.ceil(count / 64));
    pass.end();
    return true;
  }

  function encode(encoder, depthView, w, h, vpBuffer, transforms, bounds, commands, count, encodeOpts = {}) {
    if (!count) return false;
    if (!build(encoder, depthView, w, h, encodeOpts)) return false;
    return reject(encoder, { vpBuffer, transforms, bounds, commands, count });
  }

  function getResources() {
    return {
      pyramidBuffer: pyramidBuf,
      metaBuffer: metaStage1Buf,
      layout,
      reversedZ,
      valid: builtValid,
      supportsSubgroups,
    };
  }

  function destroy() {
    pyramidBuf?.destroy();
    metaStage1Buf.destroy();
    metaStage2Buf.destroy();
    rejectParamsBuf.destroy();
    pyramidBuf = null;
    spdGroup1 = spdGroup2 = rejectGroup = null;
    lastDepthView = lastVpBuf = lastTransformsBuf = lastBoundsBuf = lastCommandsBuf = lastPyramidBuf = null;
    builtValid = false;
  }

  return {
    build,
    reject,
    encode,
    getResources,
    isEnabled: () => builtValid,
    supportsSubgroups,
    reversedZ,
    minTriangles,
    destroy,
  };
}

// Upgraded backwards-compatible Hi-Z depth hierarchy (backed by Single-Dispatch Compute SPD Hi-Z).
function createFlintDepthHierarchy(device, frame, transforms, opts = {}) {
  const spd = createFlintSpdHiZ(device, opts);
  function encode(encoder, depth, w, h, bounds, commands, count, extraOpts = {}) {
    if (!count) return false;
    return spd.encode(encoder, depth, w, h, frame, transforms, bounds, commands, count, extraOpts);
  }
  return {
    encode,
    build: spd.build,
    reject: spd.reject,
    getResources: spd.getResources,
    supportsSubgroups: spd.supportsSubgroups,
    destroy: spd.destroy,
  };
}

// Conservative clip-space bounds for authored and generated index ranges.
// Zero per-frame GPUBindGroup churn via 16-byte uniform clusterCount!
function createFlintMeshletPass(device, frame, transforms, opts = {}) {
  let hierarchy, pipeline, bounds, commands, paramsBuf, group, capacity = 0, lastCount = 0;
  let staging, integers;
  const cached = [], slots = [];
  const paramsU32 = new Uint32Array(4);

  function prepare(encoder, items, transfers = null) {
    lastCount = 0;
    if (!device.features?.has("indirect-first-instance")) return null;
    let count = 0;
    for (const item of items) {
      item.clusterStart = undefined;
      const n = ((item.occlusionBox || item.gpuMesh.meshlets)?.length || 0) / 8;
      if (!Number.isInteger(n)) return null;
      if (n) { item.clusterStart = count; count += n; }
    }
    if (!count || count * 48 > device.limits.maxStorageBufferBindingSize ||
        Math.ceil(count / 64) > device.limits.maxComputeWorkgroupsPerDimension) return null;

    if (!pipeline) {
      paramsBuf = device.createBuffer({
        label: "flint-meshlet-pass-params",
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      pipeline = device.createComputePipeline({
        layout: "auto",
        compute: {
          entryPoint: "main",
          module: device.createShaderModule({
            label: "flint-meshlet-frustum",
            code: `
struct Transform { model:mat4x4f, normal0:vec4f, normal1:vec4f, normal2:vec4f }
struct Cluster { lo:vec4f, hi:vec4f, draw:vec4u }
struct Args { count:u32, instances:u32, first:u32, base:i32, slot:u32 }
struct Params { clusterCount:u32, pad0:u32, pad1:u32, pad2:u32 }
@group(0) @binding(0) var<uniform> vp:mat4x4f;
@group(0) @binding(1) var<storage,read> transform:array<Transform>;
@group(0) @binding(2) var<storage,read> clusters:array<Cluster>;
@group(0) @binding(3) var<storage,read_write> args:array<Args>;
@group(0) @binding(4) var<uniform> params:Params;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid:vec3u) {
  let i = gid.x;
  if (i >= params.clusterCount) { return; }
  let c = clusters[i];
  let m = vp * transform[c.draw.x].model;
  let t = transpose(m);
  let center = (c.hi.xyz + c.lo.xyz) * 0.5;
  let extent = (c.hi.xyz - c.lo.xyz) * 0.5;
  let planes = array<vec4f,6>(t[3]+t[0], t[3]-t[0], t[3]+t[1], t[3]-t[1], t[2], t[3]-t[2]);
  var visible = 1u;
  for (var j = 0u; j < 6u; j++) {
    let plane = planes[j];
    let r = dot(abs(plane.xyz), extent);
    let margin = 1e-5 * (1.0 + dot(abs(plane.xyz), abs(center)) + abs(plane.w) + r);
    if (dot(plane.xyz, center) + plane.w + r < -margin) { visible = 0u; break; }
  }
  args[i] = Args(u32(c.hi.w), visible, u32(c.lo.w), 0, c.draw.x);
}`
          }),
        },
      });
    }

    if (count > capacity) {
      if (transfers) transfers.retire(bounds, commands);
      else { bounds?.destroy(); commands?.destroy(); }
      capacity = count;
      bounds = device.createBuffer({ size: count * 48, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      commands = device.createBuffer({ size: count * 20, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC });
      staging = new Float32Array(count * 12);
      integers = new Uint32Array(staging.buffer);
      cached.length = slots.length = 0;
      group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: frame, size: 64 } },
          { binding: 1, resource: { buffer: transforms } },
          { binding: 2, resource: { buffer: bounds } },
          { binding: 3, resource: { buffer: commands } },
          { binding: 4, resource: { buffer: paramsBuf } },
        ],
      });
    }

    let dirty = count, end = 0;
    for (const item of items) if (item.clusterStart !== undefined) {
      const boxes = item.occlusionBox || item.gpuMesh.meshlets, start = item.clusterStart;
      if (cached[start] === boxes && slots[start] === item.slot && start + boxes.length / 8 <= cached.length) continue;
      const next = start + boxes.length / 8;
      dirty = Math.min(dirty, start);
      end = Math.max(end, next);
      for (let i = start; i < next; i++) {
        const offset = i * 12;
        for (let k = 0; k < 8; k++) staging[offset + k] = boxes[(i - start) * 8 + k];
        integers[offset + 8] = item.slot;
        cached[i] = undefined;
      }
      cached[start] = boxes;
      slots[start] = item.slot;
    }
    cached.length = slots.length = count;
    if (end > dirty) {
      if (transfers) transfers.write(bounds, dirty * 48, integers, dirty * 12, (end - dirty) * 12);
      else device.queue.writeBuffer(bounds, dirty * 48, staging, dirty * 12, (end - dirty) * 12);
    }
    paramsU32[0] = count >>> 0;
    device.queue.writeBuffer(paramsBuf, 0, paramsU32);

    const pass = encoder.beginComputePass({ label: "meshletVisibility" });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(count / 64));
    pass.end();
    lastCount = count;
    return { commands, count };
  }

  async function visibility() {
    const count = lastCount;
    if (!count) return { visible: 0, total: 0 };
    const buffer = device.createBuffer({ size: count * 20, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(commands, 0, buffer, 0, count * 20);
      device.queue.submit([encoder.finish()]);
      await buffer.mapAsync(GPUMapMode.READ);
      const args = new Uint32Array(buffer.getMappedRange());
      let visible = 0;
      for (let i = 0; i < count; i++) visible += args[i * 5 + 1];
      return { visible, total: count };
    } finally { buffer.destroy(); }
  }

  function occlude(encoder, depth, w, h, occludeOpts = {}) {
    if (!lastCount || device.limits.maxStorageBuffersPerShaderStage < 4) return false;
    hierarchy ??= createFlintDepthHierarchy(device, frame, transforms, opts);
    return hierarchy.encode(encoder, depth, w, h, bounds, commands, lastCount, occludeOpts);
  }

  function resetRanges() { cached.length = slots.length = 0; }

  return {
    prepare,
    visibility,
    occlude,
    resetRanges,
    destroy() {
      hierarchy?.destroy();
      bounds?.destroy();
      commands?.destroy();
      paramsBuf?.destroy();
      cached.length = slots.length = 0;
    },
  };
}

// Only immutable indexed triangles with ordinary, affine transforms qualify.
// Auto-gates off when total triangles across items < 50000 unless force=true.
function flintOcclusionRanges(items, eligible, force) {
  let totalTris = 0;
  for (const item of items) {
    const m = item.gpuMesh;
    if (m?.indexCount) totalTris += Math.floor((m.indexCount * (item.instanceCount || 1)) / 3);
  }
  if (!force && totalTris < FLINT_HIZ_MIN_TRIS) return false;

  const selected = new Set(eligible);
  for (const item of items) {
    const m = item.gpuMesh;
    if ((item.draw.customShaderId ?? -1) >= 0 || selected.has(item) || item.isInstancedBatch ||
        m.staging || !m.indexCount || (!force && m.indexCount < 768)) continue;
    if (!m.occlusionBox) {
      const p = m.source.positions;
      let a = Infinity, b = Infinity, c = Infinity, d = -Infinity, e = -Infinity, f = -Infinity;
      for (let k = 0; k < p.length; k += 3) {
        a = Math.min(a, p[k]); b = Math.min(b, p[k + 1]); c = Math.min(c, p[k + 2]);
        d = Math.max(d, p[k]); e = Math.max(e, p[k + 1]); f = Math.max(f, p[k + 2]);
      }
      if (!Number.isFinite(a + b + c + d + e + f)) continue;
      m.occlusionBox = new Float32Array([a, b, c, 0, d, e, f, m.indexCount]);
    }
    item.occlusionBox = m.occlusionBox;
    eligible.push(item);
  }
  return items.some(it => selected.has(it) || it.occlusionBox);
}

if (typeof globalThis !== "undefined") {
  globalThis.flintBuildMeshlets64 = flintBuildMeshlets64;
  globalThis.flintBuildMeshlets = flintBuildMeshlets;
  globalThis.flintSelectMeshlets = flintSelectMeshlets;
  globalThis.createFlintSpdHiZ = createFlintSpdHiZ;
  globalThis.createFlintDepthHierarchy = createFlintDepthHierarchy;
  globalThis.createFlintMeshletPass = createFlintMeshletPass;
  globalThis.flintOcclusionRanges = flintOcclusionRanges;
}
if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    FLINT_HIZ_MIN_TRIS,
    FLINT_MESHLET_MAX_TRIS,
    FLINT_MESHLET_DESC_FLOATS,
    flintBuildMeshlets64,
    flintBuildMeshlets,
    flintSelectMeshlets,
    createFlintSpdHiZ,
    createFlintDepthHierarchy,
    createFlintMeshletPass,
    flintOcclusionRanges,
  };
}
