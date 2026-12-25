// Flat TypedArray BVH2 ray-picking accelerator + cached local-space bounds.
// Zero external dependencies; works in classic <script>, IIFE bundles, Node VM, and CJS/ESM.

const FLINT_BVH_MIN_TRIANGLES = 256;
const FLINT_BVH_DEFAULT_LEAF_SIZE = 8;
const FLINT_BVH_MAX_DEPTH = 60;
const FLINT_BVH_TRI_EPS = 1e-12;

// Reusable module-level zero-allocation traversal stacks (depth <= 60 < 64).
const _flintBvhStackNode = new Int32Array(64);
const _flintBvhStackDist = new Float32Array(64);
const _flintBvhStackNode2 = new Int32Array(64);

// Reusable module-level builder scratch buffers (zero allocations during SAH/stack).
const _flintBuildNode = new Int32Array(128);
const _flintBuildStart = new Int32Array(128);
const _flintBuildEnd = new Int32Array(128);
const _flintBuildDepth = new Int32Array(128);
const _flintBuildBox = new Float32Array(128 * 6);
const _flintChildBoxes = new Float32Array(12); // [lMinX..lMaxZ, rMinX..rMaxZ]

const _flintSahCount = new Int32Array(8);
const _flintSahBounds = new Float32Array(48);
const _flintSahLeftArea = new Float32Array(7);
const _flintSahLeftCount = new Int32Array(7);

// Reusable triangle-bounds scratch buffer for buildMeshBvh (avoids repeated 1.5 MB allocs).
let _flintTriBoundsScratch = new Float32Array(0);
let _flintNodeBoundsScratch = new Float32Array(0);
let _flintNodeMetaScratch = new Int32Array(0);

function _flintEnsureScratch(triCount, maxLeafSize) {
  const tbLen = triCount * 6;
  if (_flintTriBoundsScratch.length < tbLen) {
    _flintTriBoundsScratch = new Float32Array(tbLen);
  }
  const estNodes = Math.min(
    triCount * 2,
    Math.max(64, Math.ceil((triCount * 4) / Math.max(1, maxLeafSize)) + 256)
  );
  const nbLen = estNodes * 6;
  if (_flintNodeBoundsScratch.length < nbLen) {
    _flintNodeBoundsScratch = new Float32Array(nbLen);
  }
  const nmLen = estNodes * 2;
  if (_flintNodeMetaScratch.length < nmLen) {
    _flintNodeMetaScratch = new Int32Array(nmLen);
  }
}

function _flintGrowNodeScratch(neededNodes) {
  const curCap = _flintNodeMetaScratch.length >>> 1;
  if (neededNodes <= curCap) return;
  let newCap = curCap || 64;
  while (newCap < neededNodes) newCap <<= 1;
  const nextBounds = new Float32Array(newCap * 6);
  nextBounds.set(_flintNodeBoundsScratch);
  _flintNodeBoundsScratch = nextBounds;
  const nextMeta = new Int32Array(newCap * 2);
  nextMeta.set(_flintNodeMetaScratch);
  _flintNodeMetaScratch = nextMeta;
}

function _flintWritePaddedBounds(out, base, minX, minY, minZ, maxX, maxY, maxZ) {
  const ax = Math.abs(minX), bx = Math.abs(maxX);
  const ay = Math.abs(minY), by = Math.abs(maxY);
  const az = Math.abs(minZ), bz = Math.abs(maxZ);
  const ex = (ax > bx ? ax : bx) * 4e-7 + 1e-6;
  const ey = (ay > by ? ay : by) * 4e-7 + 1e-6;
  const ez = (az > bz ? az : bz) * 4e-7 + 1e-6;
  out[base] = minX - ex;
  out[base + 1] = minY - ey;
  out[base + 2] = minZ - ez;
  out[base + 3] = maxX + ex;
  out[base + 4] = maxY + ey;
  out[base + 5] = maxZ + ez;
}

function _flintComputeTriBoundsIndexed(positions, indices, triCount, triOrder, triBounds, rootOut) {
  let rMinX = Infinity, rMinY = Infinity, rMinZ = Infinity;
  let rMaxX = -Infinity, rMaxY = -Infinity, rMaxZ = -Infinity;
  for (let t = 0; t < triCount; t++) {
    triOrder[t] = t;
    const o = t * 3;
    const a = indices[o] * 3;
    const b = indices[o + 1] * 3;
    const c = indices[o + 2] * 3;
    const ax = positions[a], ay = positions[a + 1], az = positions[a + 2];
    const bx = positions[b], by = positions[b + 1], bz = positions[b + 2];
    const cx = positions[c], cy = positions[c + 1], cz = positions[c + 2];

    let minX = ax < bx ? ax : bx;
    if (cx < minX) minX = cx;
    let maxX = ax > bx ? ax : bx;
    if (cx > maxX) maxX = cx;

    let minY = ay < by ? ay : by;
    if (cy < minY) minY = cy;
    let maxY = ay > by ? ay : by;
    if (cy > maxY) maxY = cy;

    let minZ = az < bz ? az : bz;
    if (cz < minZ) minZ = cz;
    let maxZ = az > bz ? az : bz;
    if (cz > maxZ) maxZ = cz;

    if (!(minX <= maxX && minY <= maxY && minZ <= maxZ)) {
      minX = maxX = minY = maxY = minZ = maxZ = 0;
    }

    const k = t * 6;
    triBounds[k] = minX;
    triBounds[k + 1] = minY;
    triBounds[k + 2] = minZ;
    triBounds[k + 3] = maxX;
    triBounds[k + 4] = maxY;
    triBounds[k + 5] = maxZ;

    if (minX < rMinX) rMinX = minX;
    if (maxX > rMaxX) rMaxX = maxX;
    if (minY < rMinY) rMinY = minY;
    if (maxY > rMaxY) rMaxY = maxY;
    if (minZ < rMinZ) rMinZ = minZ;
    if (maxZ > rMaxZ) rMaxZ = maxZ;
  }
  rootOut[0] = rMinX; rootOut[1] = rMinY; rootOut[2] = rMinZ;
  rootOut[3] = rMaxX; rootOut[4] = rMaxY; rootOut[5] = rMaxZ;
}

function _flintComputeTriBoundsNonIndexed(positions, triCount, triOrder, triBounds, rootOut) {
  let rMinX = Infinity, rMinY = Infinity, rMinZ = Infinity;
  let rMaxX = -Infinity, rMaxY = -Infinity, rMaxZ = -Infinity;
  for (let t = 0; t < triCount; t++) {
    triOrder[t] = t;
    const a = t * 9;
    const ax = positions[a], ay = positions[a + 1], az = positions[a + 2];
    const bx = positions[a + 3], by = positions[a + 4], bz = positions[a + 5];
    const cx = positions[a + 6], cy = positions[a + 7], cz = positions[a + 8];

    let minX = ax < bx ? ax : bx;
    if (cx < minX) minX = cx;
    let maxX = ax > bx ? ax : bx;
    if (cx > maxX) maxX = cx;

    let minY = ay < by ? ay : by;
    if (cy < minY) minY = cy;
    let maxY = ay > by ? ay : by;
    if (cy > maxY) maxY = cy;

    let minZ = az < bz ? az : bz;
    if (cz < minZ) minZ = cz;
    let maxZ = az > bz ? az : bz;
    if (cz > maxZ) maxZ = cz;

    if (!(minX <= maxX && minY <= maxY && minZ <= maxZ)) {
      minX = maxX = minY = maxY = minZ = maxZ = 0;
    }

    const k = t * 6;
    triBounds[k] = minX;
    triBounds[k + 1] = minY;
    triBounds[k + 2] = minZ;
    triBounds[k + 3] = maxX;
    triBounds[k + 4] = maxY;
    triBounds[k + 5] = maxZ;

    if (minX < rMinX) rMinX = minX;
    if (maxX > rMaxX) rMaxX = maxX;
    if (minY < rMinY) rMinY = minY;
    if (maxY > rMaxY) rMaxY = maxY;
    if (minZ < rMinZ) rMinZ = minZ;
    if (maxZ > rMaxZ) rMaxZ = maxZ;
  }
  rootOut[0] = rMinX; rootOut[1] = rMinY; rootOut[2] = rMinZ;
  rootOut[3] = rMaxX; rootOut[4] = rMaxY; rootOut[5] = rMaxZ;
}

function _flintSahSplit2(triOrder, triBounds, start, end, axis, min2, ext2) {
  const invExt = 7.999999 / ext2;
  for (let b = 0; b < 8; b++) {
    _flintSahCount[b] = 0;
    const b6 = b * 6;
    _flintSahBounds[b6] = Infinity;
    _flintSahBounds[b6 + 1] = Infinity;
    _flintSahBounds[b6 + 2] = Infinity;
    _flintSahBounds[b6 + 3] = -Infinity;
    _flintSahBounds[b6 + 4] = -Infinity;
    _flintSahBounds[b6 + 5] = -Infinity;
  }
  for (let i = start; i < end; i++) {
    const k = triOrder[i] * 6;
    const c2 = triBounds[k + axis] + triBounds[k + axis + 3];
    let b = ((c2 - min2) * invExt) | 0;
    if (b < 0) b = 0;
    else if (b > 7) b = 7;
    _flintSahCount[b]++;
    const b6 = b * 6;
    if (triBounds[k] < _flintSahBounds[b6]) _flintSahBounds[b6] = triBounds[k];
    if (triBounds[k + 1] < _flintSahBounds[b6 + 1]) _flintSahBounds[b6 + 1] = triBounds[k + 1];
    if (triBounds[k + 2] < _flintSahBounds[b6 + 2]) _flintSahBounds[b6 + 2] = triBounds[k + 2];
    if (triBounds[k + 3] > _flintSahBounds[b6 + 3]) _flintSahBounds[b6 + 3] = triBounds[k + 3];
    if (triBounds[k + 4] > _flintSahBounds[b6 + 4]) _flintSahBounds[b6 + 4] = triBounds[k + 4];
    if (triBounds[k + 5] > _flintSahBounds[b6 + 5]) _flintSahBounds[b6 + 5] = triBounds[k + 5];
  }
  let sMinX = Infinity, sMinY = Infinity, sMinZ = Infinity;
  let sMaxX = -Infinity, sMaxY = -Infinity, sMaxZ = -Infinity;
  let sCount = 0;
  for (let b = 0; b < 7; b++) {
    const bc = _flintSahCount[b];
    sCount += bc;
    if (bc > 0) {
      const b6 = b * 6;
      if (_flintSahBounds[b6] < sMinX) sMinX = _flintSahBounds[b6];
      if (_flintSahBounds[b6 + 1] < sMinY) sMinY = _flintSahBounds[b6 + 1];
      if (_flintSahBounds[b6 + 2] < sMinZ) sMinZ = _flintSahBounds[b6 + 2];
      if (_flintSahBounds[b6 + 3] > sMaxX) sMaxX = _flintSahBounds[b6 + 3];
      if (_flintSahBounds[b6 + 4] > sMaxY) sMaxY = _flintSahBounds[b6 + 4];
      if (_flintSahBounds[b6 + 5] > sMaxZ) sMaxZ = _flintSahBounds[b6 + 5];
    }
    _flintSahLeftCount[b] = sCount;
    if (sCount > 0) {
      const dx = sMaxX - sMinX, dy = sMaxY - sMinY, dz = sMaxZ - sMinZ;
      _flintSahLeftArea[b] = dx * dy + dy * dz + dz * dx;
    } else {
      _flintSahLeftArea[b] = 0;
    }
  }
  sMinX = Infinity; sMinY = Infinity; sMinZ = Infinity;
  sMaxX = -Infinity; sMaxY = -Infinity; sMaxZ = -Infinity;
  sCount = 0;
  let bestCost = Infinity;
  let bestBin = 4;
  for (let b = 7; b >= 1; b--) {
    const bc = _flintSahCount[b];
    sCount += bc;
    if (bc > 0) {
      const b6 = b * 6;
      if (_flintSahBounds[b6] < sMinX) sMinX = _flintSahBounds[b6];
      if (_flintSahBounds[b6 + 1] < sMinY) sMinY = _flintSahBounds[b6 + 1];
      if (_flintSahBounds[b6 + 2] < sMinZ) sMinZ = _flintSahBounds[b6 + 2];
      if (_flintSahBounds[b6 + 3] > sMaxX) sMaxX = _flintSahBounds[b6 + 3];
      if (_flintSahBounds[b6 + 4] > sMaxY) sMaxY = _flintSahBounds[b6 + 4];
      if (_flintSahBounds[b6 + 5] > sMaxZ) sMaxZ = _flintSahBounds[b6 + 5];
    }
    const lc = _flintSahLeftCount[b - 1];
    if (lc > 0 && sCount > 0) {
      const dx = sMaxX - sMinX, dy = sMaxY - sMinY, dz = sMaxZ - sMinZ;
      const cost = _flintSahLeftArea[b - 1] * lc + (dx * dy + dy * dz + dz * dx) * sCount;
      if (cost < bestCost) {
        bestCost = cost;
        bestBin = b;
      }
    }
  }
  return min2 + (bestBin * ext2) * 0.125;
}

function _flintPartitionRange(triOrder, triBounds, start, end, axis, split2, outBoxes) {
  let pivot = start;
  let lMinX = Infinity, lMinY = Infinity, lMinZ = Infinity;
  let lMaxX = -Infinity, lMaxY = -Infinity, lMaxZ = -Infinity;
  let rMinX = Infinity, rMinY = Infinity, rMinZ = Infinity;
  let rMaxX = -Infinity, rMaxY = -Infinity, rMaxZ = -Infinity;

  for (let i = start; i < end; i++) {
    const id = triOrder[i];
    const k = id * 6;
    const bx0 = triBounds[k], by0 = triBounds[k + 1], bz0 = triBounds[k + 2];
    const bx1 = triBounds[k + 3], by1 = triBounds[k + 4], bz1 = triBounds[k + 5];
    const c2 = axis === 0 ? bx0 + bx1 : (axis === 1 ? by0 + by1 : bz0 + bz1);
    if (c2 < split2) {
      triOrder[i] = triOrder[pivot];
      triOrder[pivot++] = id;
      if (bx0 < lMinX) lMinX = bx0;
      if (bx1 > lMaxX) lMaxX = bx1;
      if (by0 < lMinY) lMinY = by0;
      if (by1 > lMaxY) lMaxY = by1;
      if (bz0 < lMinZ) lMinZ = bz0;
      if (bz1 > lMaxZ) lMaxZ = bz1;
    } else {
      if (bx0 < rMinX) rMinX = bx0;
      if (bx1 > rMaxX) rMaxX = bx1;
      if (by0 < rMinY) rMinY = by0;
      if (by1 > rMaxY) rMaxY = by1;
      if (bz0 < rMinZ) rMinZ = bz0;
      if (bz1 > rMaxZ) rMaxZ = bz1;
    }
  }

  outBoxes[0] = lMinX; outBoxes[1] = lMinY; outBoxes[2] = lMinZ;
  outBoxes[3] = lMaxX; outBoxes[4] = lMaxY; outBoxes[5] = lMaxZ;
  outBoxes[6] = rMinX; outBoxes[7] = rMinY; outBoxes[8] = rMinZ;
  outBoxes[9] = rMaxX; outBoxes[10] = rMaxY; outBoxes[11] = rMaxZ;
  return pivot;
}

function _flintComputeRangeBox(triOrder, triBounds, start, end, out, offset) {
  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = start; i < end; i++) {
    const k = triOrder[i] * 6;
    const bx0 = triBounds[k], by0 = triBounds[k + 1], bz0 = triBounds[k + 2];
    const bx1 = triBounds[k + 3], by1 = triBounds[k + 4], bz1 = triBounds[k + 5];
    if (bx0 < minX) minX = bx0; if (bx1 > maxX) maxX = bx1;
    if (by0 < minY) minY = by0; if (by1 > maxY) maxY = by1;
    if (bz0 < minZ) minZ = bz0; if (bz1 > maxZ) maxZ = bz1;
  }
  out[offset] = minX; out[offset + 1] = minY; out[offset + 2] = minZ;
  out[offset + 3] = maxX; out[offset + 4] = maxY; out[offset + 5] = maxZ;
}

function _flintPackTriVertsIndexed(positions, indices, triOrder, triCount, triVerts) {
  for (let j = 0; j < triCount; j++) {
    const o = triOrder[j] * 3;
    const a = indices[o] * 3;
    const b = indices[o + 1] * 3;
    const c = indices[o + 2] * 3;
    const v = j * 9;
    triVerts[v] = positions[a];
    triVerts[v + 1] = positions[a + 1];
    triVerts[v + 2] = positions[a + 2];
    triVerts[v + 3] = positions[b];
    triVerts[v + 4] = positions[b + 1];
    triVerts[v + 5] = positions[b + 2];
    triVerts[v + 6] = positions[c];
    triVerts[v + 7] = positions[c + 1];
    triVerts[v + 8] = positions[c + 2];
  }
}

function _flintPackTriVertsNonIndexed(positions, triOrder, triCount, triVerts) {
  for (let j = 0; j < triCount; j++) {
    const a = triOrder[j] * 9;
    const v = j * 9;
    triVerts[v] = positions[a];
    triVerts[v + 1] = positions[a + 1];
    triVerts[v + 2] = positions[a + 2];
    triVerts[v + 3] = positions[a + 3];
    triVerts[v + 4] = positions[a + 4];
    triVerts[v + 5] = positions[a + 5];
    triVerts[v + 6] = positions[a + 6];
    triVerts[v + 7] = positions[a + 7];
    triVerts[v + 8] = positions[a + 8];
  }
}

function _flintBvhFingerprint(positions, indices) {
  const plen = positions ? positions.length : 0;
  const ilen = indices ? indices.length : 0;
  let h = plen * 31 + ilen;
  if (plen >= 3) {
    const mid = ((plen / 6) | 0) * 3;
    const q1 = ((plen / 12) | 0) * 3;
    const q3 = (((plen * 3) / 12) | 0) * 3;
    h +=
      (positions[0] || 0) * 1.1 +
      (positions[1] || 0) * 1.3 +
      (positions[2] || 0) * 1.7 +
      (positions[mid] || 0) * 2.3 +
      (positions[mid + 1] || 0) * 2.9 +
      (positions[q1] || 0) * 3.1 +
      (positions[q3] || 0) * 3.7 +
      (positions[plen - 3] || 0) * 4.1 +
      (positions[plen - 2] || 0) * 4.3 +
      (positions[plen - 1] || 0) * 4.7;
  }
  if (ilen > 0) {
    h +=
      (indices[0] | 0) * 5.3 +
      (indices[ilen >>> 1] | 0) * 5.9 +
      (indices[ilen - 1] | 0) * 6.1;
  }
  return h;
}

function _flintIsIdentityMatrix(m) {
  return (
    m[0] === 1 && m[1] === 0 && m[2] === 0 && m[3] === 0 &&
    m[4] === 0 && m[5] === 1 && m[6] === 0 && m[7] === 0 &&
    m[8] === 0 && m[9] === 0 && m[10] === 1 && m[11] === 0 &&
    m[12] === 0 && m[13] === 0 && m[14] === 0 && m[15] === 1
  );
}

// Cached local-space bounds are shared by draw culling and picking.
const flintBoundsByMesh = new WeakMap();
function flintMeshBounds(mesh) {
  const cached = flintBoundsByMesh.get(mesh);
  if (cached && cached.positions === mesh.source.positions && cached.revision === mesh.positionRevision) return cached;
  const p = mesh.source.positions;
  let lo0 = Infinity, lo1 = Infinity, lo2 = Infinity;
  let hi0 = -Infinity, hi1 = -Infinity, hi2 = -Infinity;
  for (let i = 0, n = p.length; i < n; i += 3) {
    const x = p[i], y = p[i + 1], z = p[i + 2];
    if (x < lo0) lo0 = x;
    if (x > hi0) hi0 = x;
    if (y < lo1) lo1 = y;
    if (y > hi1) hi1 = y;
    if (z < lo2) lo2 = z;
    if (z > hi2) hi2 = z;
  }
  const box = {
    center: [(lo0 + hi0) * 0.5, (lo1 + hi1) * 0.5, (lo2 + hi2) * 0.5],
    extent: [(hi0 - lo0) * 0.5, (hi1 - lo1) * 0.5, (hi2 - lo2) * 0.5],
    revision: mesh.positionRevision,
    positions: p,
  };
  flintBoundsByMesh.set(mesh, box);
  return box;
}

/**
 * Builds a flat TypedArray BVH2 for a triangle mesh.
 *
 * Node layout:
 * - `bounds`: Float32Array(nodeCount * 6) -> [minX, minY, minZ, maxX, maxY, maxZ]
 * - `meta`:   Int32Array(nodeCount * 2)   -> [leftOrFirstTri, rightOrNegTriCount]
 *             Internal: meta[2*n + 1] >= 0 (left = meta[2*n], right = meta[2*n + 1])
 *             Leaf:     meta[2*n + 1] <  0 (firstTri = meta[2*n], count = -meta[2*n + 1])
 * - `triOrder`: Uint32Array(triCount) mapping reordered leaf slot -> original triangle index
 * - `triVerts`: Float32Array(triCount * 9) | null packed [ax,ay,az, bx,by,bz, cx,cy,cz] in triOrder
 */
// Spatially ordered meshes can keep neighboring triangles together for an entire
// leaf. Only use a group if its box is compact relative to its largest triangle.
function _flintCompactLeafBounds(bounds, triCount, groupSize) {
  if (triCount < 2048 || groupSize < 2 || groupSize > 8 || triCount % groupSize !== 0) return null;
  const grouped = new Float32Array(triCount / groupSize * 6);
  for (let group = 0; group < grouped.length / 6; group++) {
    let x0 = Infinity, y0 = Infinity, z0 = Infinity;
    let x1 = -Infinity, y1 = -Infinity, z1 = -Infinity, largest = 0;
    for (let j = 0; j < groupSize; j++) {
      const t = (group * groupSize + j) * 6;
      const ax = bounds[t], ay = bounds[t + 1], az = bounds[t + 2];
      const bx = bounds[t + 3], by = bounds[t + 4], bz = bounds[t + 5];
      x0 = Math.min(x0, ax); y0 = Math.min(y0, ay); z0 = Math.min(z0, az);
      x1 = Math.max(x1, bx); y1 = Math.max(y1, by); z1 = Math.max(z1, bz);
      largest = Math.max(largest, (bx - ax) + (by - ay) + (bz - az));
    }
    if ((x1 - x0) + (y1 - y0) + (z1 - z0) > 4 * largest) return null;
    const i = group * 6;
    grouped[i] = x0; grouped[i + 1] = y0; grouped[i + 2] = z0;
    grouped[i + 3] = x1; grouped[i + 4] = y1; grouped[i + 5] = z1;
  }
  return grouped;
}

function _flintOrderedLeaf(positions, indices, start, end, bounds, meta, node) {
  let x0 = Infinity, y0 = Infinity, z0 = Infinity;
  let x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let i = 3 * start; i < 3 * end; i++) {
    const v = (indices ? indices[i] : i) * 3;
    const x = positions[v], y = positions[v + 1], z = positions[v + 2];
    x0 = Math.min(x0, x); y0 = Math.min(y0, y); z0 = Math.min(z0, z);
    x1 = Math.max(x1, x); y1 = Math.max(y1, y); z1 = Math.max(z1, z);
  }
  if (!Number.isFinite(x0 + y0 + z0 + x1 + y1 + z1)) return false;
  meta[node * 2] = start;
  meta[node * 2 + 1] = start - end;
  _flintWritePaddedBounds(bounds, node * 6, x0, y0, z0, x1, y1, z1);
  return true;
}

// A balanced tree over contiguous triangles needs no sorting when the mesh is
// already spatially ordered. Reject it if neighboring subtrees overlap heavily.
function _flintOrderedTree(positions, indices, triCount, leafSize, depthLimit, packTriangles, fingerprint) {
  const leafCount = Math.ceil(triCount / leafSize);
  const maxDepth = Math.ceil(Math.log2(leafCount));
  if (maxDepth > depthLimit) return null;
  const nodeCount = 2 * leafCount - 1;
  const bounds = new Float32Array(nodeCount * 6);
  const meta = new Int32Array(nodeCount * 2);
  // The leftmost leaf in a complete binary heap lies on its deepest level.
  let node = 2 ** maxDepth - 1;
  for (let start = 0; start < triCount; start += leafSize) {
    const end = Math.min(start + leafSize, triCount);
    if (!_flintOrderedLeaf(positions, indices, start, end, bounds, meta, node)) return null;
    if (++node === nodeCount) node = leafCount - 1;
  }
  let overlapping = 0;
  for (let parent = leafCount - 2; parent >= 0; parent--) {
    const left = 2 * parent + 1, right = left + 1;
    meta[2 * parent] = left;
    meta[2 * parent + 1] = right;
    let separated = false;
    for (let axis = 0; axis < 3; axis++) {
      const a = left * 6 + axis, b = right * 6 + axis, p = parent * 6 + axis;
      const lo = Math.min(bounds[a], bounds[b]);
      const hi = Math.max(bounds[a + 3], bounds[b + 3]);
      bounds[p] = lo;
      bounds[p + 3] = hi;
      const overlap = Math.min(bounds[a + 3], bounds[b + 3]) - Math.max(bounds[a], bounds[b]);
      const narrower = Math.min(bounds[a + 3] - bounds[a], bounds[b + 3] - bounds[b]);
      if (overlap <= 0.2 * narrower) separated = true;
    }
    if (!separated && (++overlapping > leafCount / 4 || parent === 0)) return null;
  }
  const triOrder = new Uint32Array(triCount);
  for (let t = 0; t < triCount; t++) triOrder[t] = t;
  const triVerts = packTriangles ? new Float32Array(triCount * 9) : null;
  if (triVerts) {
    if (indices) _flintPackTriVertsIndexed(positions, indices, triOrder, triCount, triVerts);
    else _flintPackTriVertsNonIndexed(positions, triOrder, triCount, triVerts);
  }
  return {
    bounds, meta, triOrder, triVerts, nodeCount, triCount, maxDepth, leafCount,
    positions, indices, posLen: positions.length, idxLen: indices ? indices.length : 0,
    fingerprint,
  };
}

function buildMeshBvh(positions, indices, options) {
  const opts = options || {};
  const packTriangles = opts.packTriangles !== false;
  const rawLeaf = opts.maxLeafSize == null ? FLINT_BVH_DEFAULT_LEAF_SIZE : opts.maxLeafSize | 0;
  const maxLeafSize = rawLeaf < 1 ? 1 : (rawLeaf > 64 ? 64 : rawLeaf);
  const rawDepth = opts.maxDepth == null ? 32 : opts.maxDepth | 0;
  const maxDepthLimit = rawDepth < 1 ? 1 : (rawDepth > FLINT_BVH_MAX_DEPTH ? FLINT_BVH_MAX_DEPTH : rawDepth);
  const strategy = opts.strategy || "auto";
  const sahThreshold = strategy === "midpoint" ? 0x7fffffff : (strategy === "sah" ? maxLeafSize + 1 : 2048);

  const hasIndices = Boolean(indices && indices.length > 0);
  const posLen = positions ? positions.length : 0;
  const inferredTris = posLen >= 9
    ? Math.floor((hasIndices ? indices.length : Math.floor(posLen / 3)) / 3)
    : 0;
  const triCount = opts.triCount != null ? Math.min(inferredTris, opts.triCount | 0) : inferredTris;
  const idxRef = hasIndices ? indices : null;
  const fp = _flintBvhFingerprint(positions, idxRef);

  if (triCount <= 0) {
    return {
      bounds: new Float32Array(0),
      meta: new Int32Array(0),
      triOrder: new Uint32Array(0),
      triVerts: packTriangles ? new Float32Array(0) : null,
      nodeCount: 0,
      triCount: 0,
      maxDepth: 0,
      leafCount: 0,
      positions: positions || null,
      indices: idxRef,
      posLen,
      idxLen: idxRef ? idxRef.length : 0,
      fingerprint: fp,
    };
  }

  if (strategy === "auto" && triCount >= 2048) {
    const ordered = _flintOrderedTree(positions, idxRef, triCount, maxLeafSize, maxDepthLimit, packTriangles, fp);
    if (ordered) return ordered;
  }
  _flintEnsureScratch(triCount, maxLeafSize);
  const triBounds = _flintTriBoundsScratch;
  let outBounds = _flintNodeBoundsScratch;
  let outMeta = _flintNodeMetaScratch;
  let nodeCap = outMeta.length >>> 1;
  const triOrder = new Uint32Array(triCount);

  if (hasIndices) {
    _flintComputeTriBoundsIndexed(positions, indices, triCount, triOrder, triBounds, _flintBuildBox);
  } else {
    _flintComputeTriBoundsNonIndexed(positions, triCount, triOrder, triBounds, _flintBuildBox);
  }

  _flintWritePaddedBounds(
    outBounds, 0,
    _flintBuildBox[0], _flintBuildBox[1], _flintBuildBox[2],
    _flintBuildBox[3], _flintBuildBox[4], _flintBuildBox[5]
  );

  const grouped = strategy === "auto" ? _flintCompactLeafBounds(triBounds, triCount, maxLeafSize) : null;
  const buildBounds = grouped || triBounds;
  const groupSize = grouped ? maxLeafSize : 1;
  const itemCount = triCount / groupSize;

  let nodeCount = 1;
  let leafCount = 0;
  let maxDepth = 0;

  let bsp = 1;
  _flintBuildNode[0] = 0;
  _flintBuildStart[0] = 0;
  _flintBuildEnd[0] = itemCount;
  _flintBuildDepth[0] = 0;

  while (bsp > 0) {
    bsp--;
    const nodeIdx = _flintBuildNode[bsp];
    const start = _flintBuildStart[bsp];
    const end = _flintBuildEnd[bsp];
    const depth = _flintBuildDepth[bsp];
    const count = end - start;
    if (depth > maxDepth) maxDepth = depth;

    if (count * groupSize <= maxLeafSize || depth >= maxDepthLimit) {
      const m2 = nodeIdx << 1;
      outMeta[m2] = start * groupSize;
      outMeta[m2 + 1] = -count * groupSize;
      leafCount++;
      continue;
    }

    const b6 = bsp * 6;
    const minX = _flintBuildBox[b6], minY = _flintBuildBox[b6 + 1], minZ = _flintBuildBox[b6 + 2];
    const maxX = _flintBuildBox[b6 + 3], maxY = _flintBuildBox[b6 + 4], maxZ = _flintBuildBox[b6 + 5];
    const ex = maxX - minX, ey = maxY - minY, ez = maxZ - minZ;

    let axis = 0, extent = ex, aMin = minX, aMax = maxX;
    if (ey > extent) { axis = 1; extent = ey; aMin = minY; aMax = maxY; }
    if (ez > extent) { axis = 2; extent = ez; aMin = minZ; aMax = maxZ; }

    let pivot = start;
    if (extent > 0) {
      const split2 = count * groupSize >= sahThreshold
        ? _flintSahSplit2(triOrder, buildBounds, start, end, axis, aMin * 2, extent * 2)
        : (aMin + aMax);
      pivot = _flintPartitionRange(triOrder, buildBounds, start, end, axis, split2, _flintChildBoxes);
    }

    if (pivot === start || pivot === end) {
      pivot = (start + end) >>> 1;
      _flintComputeRangeBox(triOrder, buildBounds, start, pivot, _flintChildBoxes, 0);
      _flintComputeRangeBox(triOrder, buildBounds, pivot, end, _flintChildBoxes, 6);
    }

    if (nodeCount + 2 > nodeCap) {
      _flintGrowNodeScratch(nodeCount + 2);
      outBounds = _flintNodeBoundsScratch;
      outMeta = _flintNodeMetaScratch;
      nodeCap = outMeta.length >>> 1;
    }
    const leftIdx = nodeCount++;
    const rightIdx = nodeCount++;
    const m2 = nodeIdx << 1;
    outMeta[m2] = leftIdx;
    outMeta[m2 + 1] = rightIdx;

    _flintWritePaddedBounds(
      outBounds, leftIdx * 6,
      _flintChildBoxes[0], _flintChildBoxes[1], _flintChildBoxes[2],
      _flintChildBoxes[3], _flintChildBoxes[4], _flintChildBoxes[5]
    );
    _flintWritePaddedBounds(
      outBounds, rightIdx * 6,
      _flintChildBoxes[6], _flintChildBoxes[7], _flintChildBoxes[8],
      _flintChildBoxes[9], _flintChildBoxes[10], _flintChildBoxes[11]
    );

    const nextDepth = depth + 1;
    const rb = bsp * 6;
    _flintBuildNode[bsp] = rightIdx;
    _flintBuildStart[bsp] = pivot;
    _flintBuildEnd[bsp] = end;
    _flintBuildDepth[bsp] = nextDepth;
    _flintBuildBox[rb] = _flintChildBoxes[6];
    _flintBuildBox[rb + 1] = _flintChildBoxes[7];
    _flintBuildBox[rb + 2] = _flintChildBoxes[8];
    _flintBuildBox[rb + 3] = _flintChildBoxes[9];
    _flintBuildBox[rb + 4] = _flintChildBoxes[10];
    _flintBuildBox[rb + 5] = _flintChildBoxes[11];
    bsp++;

    const lb = bsp * 6;
    _flintBuildNode[bsp] = leftIdx;
    _flintBuildStart[bsp] = start;
    _flintBuildEnd[bsp] = pivot;
    _flintBuildDepth[bsp] = nextDepth;
    _flintBuildBox[lb] = _flintChildBoxes[0];
    _flintBuildBox[lb + 1] = _flintChildBoxes[1];
    _flintBuildBox[lb + 2] = _flintChildBoxes[2];
    _flintBuildBox[lb + 3] = _flintChildBoxes[3];
    _flintBuildBox[lb + 4] = _flintChildBoxes[4];
    _flintBuildBox[lb + 5] = _flintChildBoxes[5];
    bsp++;
  }

  const bounds = outBounds.slice(0, nodeCount * 6);
  const meta = outMeta.slice(0, nodeCount * 2);

  if (grouped) {
    // Expand in reverse so each group ID is read before its slot is overwritten.
    for (let i = itemCount - 1; i >= 0; i--) {
      const first = triOrder[i] * groupSize;
      for (let j = 0; j < groupSize; j++) triOrder[i * groupSize + j] = first + j;
    }
  }
  let triVerts = null;
  if (packTriangles) {
    triVerts = new Float32Array(triCount * 9);
    if (hasIndices) {
      _flintPackTriVertsIndexed(positions, indices, triOrder, triCount, triVerts);
    } else {
      _flintPackTriVertsNonIndexed(positions, triOrder, triCount, triVerts);
    }
  }

  return {
    bounds,
    meta,
    triOrder,
    triVerts,
    nodeCount,
    triCount,
    maxDepth,
    leafCount,
    positions,
    indices: idxRef,
    posLen,
    idxLen: idxRef ? idxRef.length : 0,
    fingerprint: fp,
  };
}

// WeakMap caches keyed on positions TypedArray / geometry object and mesh objects.
const _flintBvhCache = new WeakMap();
const flintTriangleTrees = new WeakMap();

function invalidateMeshBvh(key) {
  if (!key || (typeof key !== "object" && typeof key !== "function")) return;
  _flintBvhCache.delete(key);
  flintTriangleTrees.delete(key);
  flintBoundsByMesh.delete(key);
  if (key.source && key.source.positions && typeof key.source.positions === "object") {
    _flintBvhCache.delete(key.source.positions);
  }
}

function getMeshBvh(positions, indices, options) {
  if (!positions || positions.length < 9) return null;
  const opts = options || {};
  const hasIndices = Boolean(indices && indices.length > 0);
  const idxRef = hasIndices ? indices : null;
  const triCount = Math.floor((hasIndices ? indices.length : Math.floor(positions.length / 3)) / 3);
  const force = opts.bvh === true || opts.force === true;
  if (!force && triCount < FLINT_BVH_MIN_TRIANGLES) return null;

  const key = opts.cacheKey || positions;
  const canCache = key && typeof key === "object";
  const fp = _flintBvhFingerprint(positions, idxRef);
  if (canCache) {
    const cached = _flintBvhCache.get(key);
    if (
      cached &&
      cached.positions === positions &&
      cached.indices === idxRef &&
      cached.posLen === positions.length &&
      cached.idxLen === (idxRef ? idxRef.length : 0) &&
      cached.fingerprint === fp
    ) {
      return cached;
    }
  }
  const built = buildMeshBvh(positions, idxRef, opts);
  if (canCache) _flintBvhCache.set(key, built);
  return built;
}

function _flintFinalizeHit(ox, oy, oz, dx, dy, dz, t, triIndex, u, v, det, positions, indices, uvs) {
  const w = 1 - u - v;
  const indexed = Boolean(indices && indices.length > 0);
  const o = triIndex * 3;
  const ia = indexed ? indices[o] : o;
  const ib = indexed ? indices[o + 1] : o + 1;
  const ic = indexed ? indices[o + 2] : o + 2;

  let nx = 0, ny = 0, nz = 0;
  if (positions) {
    const a3 = ia * 3, b3 = ib * 3, c3 = ic * 3;
    const e1x = positions[b3] - positions[a3];
    const e1y = positions[b3 + 1] - positions[a3 + 1];
    const e1z = positions[b3 + 2] - positions[a3 + 2];
    const e2x = positions[c3] - positions[a3];
    const e2y = positions[c3 + 1] - positions[a3 + 1];
    const e2z = positions[c3 + 2] - positions[a3 + 2];
    nx = e1y * e2z - e1z * e2y;
    ny = e1z * e2x - e1x * e2z;
    nz = e1x * e2y - e1y * e2x;
    const nlen = Math.hypot(nx, ny, nz);
    if (nlen > 0) { nx /= nlen; ny /= nlen; nz /= nlen; }
  }

  let uv = null;
  if (uvs && uvs.length >= (Math.max(ia, ib, ic) + 1) * 2) {
    uv = [
      w * uvs[ia * 2] + u * uvs[ib * 2] + v * uvs[ic * 2],
      w * uvs[ia * 2 + 1] + u * uvs[ib * 2 + 1] + v * uvs[ic * 2 + 1],
    ];
  }

  return {
    t,
    triIndex,
    bary: [w, u, v],
    u,
    v,
    point: [ox + dx * t, oy + dy * t, oz + dz * t],
    normal: [nx, ny, nz],
    frontFace: det > 0,
    uv,
  };
}

/**
 * Intersects a ray against a prebuilt flat BVH2 using zero-allocation iterative
 * near-child-first slab traversal + exact Möller–Trumbore triangle intersection.
 *
 * Accepts either:
 *   pickMeshBvh(bvh, origin, direction, options?)
 *   pickMeshBvh(bvh, ox, oy, oz, dx, dy, dz, options?)
 */
function pickMeshBvh(bvh, a1, a2, a3, a4, a5, a6, a7) {
  if (!bvh || bvh.nodeCount <= 0 || bvh.triCount <= 0) return null;

  let ox, oy, oz, dx, dy, dz, opts;
  if (typeof a1 === "number") {
    ox = a1; oy = a2; oz = a3;
    dx = a4; dy = a5; dz = a6;
    opts = a7 || null;
  } else {
    if (!a1 || !a2) return null;
    ox = a1.x !== undefined ? a1.x : a1[0];
    oy = a1.y !== undefined ? a1.y : a1[1];
    oz = a1.z !== undefined ? a1.z : a1[2];
    dx = a2.x !== undefined ? a2.x : a2[0];
    dy = a2.y !== undefined ? a2.y : a2[1];
    dz = a2.z !== undefined ? a2.z : a2[2];
    opts = a3 || null;
  }

  if (
    !Number.isFinite(ox) || !Number.isFinite(oy) || !Number.isFinite(oz) ||
    !Number.isFinite(dx) || !Number.isFinite(dy) || !Number.isFinite(dz)
  ) return null;

  const normalize = !opts || opts.normalize !== false;
  if (normalize) {
    const lenSq = dx * dx + dy * dy + dz * dz;
    if (!(lenSq > 0)) return null;
    if (lenSq !== 1) {
      const invLen = 1 / Math.sqrt(lenSq);
      dx *= invLen;
      dy *= invLen;
      dz *= invLen;
    }
  } else if (dx === 0 && dy === 0 && dz === 0) {
    return null;
  }

  const tMin = opts && opts.tMin != null ? opts.tMin : 0;
  const tMax = opts && opts.tMax != null ? opts.tMax : Infinity;
  if (Number.isNaN(tMin) || Number.isNaN(tMax) || tMin > tMax) return null;

  const doubleSided = !opts || opts.doubleSided !== false;
  const uvs = opts ? opts.uvs : null;
  const positions = (opts && opts.positions) || bvh.positions;
  const indices = (opts && opts.indices !== undefined) ? opts.indices : bvh.indices;

  // Eliminate -0 so 1/0 is always +Infinity for NaN-safe IEEE-754 slab tests.
  if (dx === 0) dx = 0;
  if (dy === 0) dy = 0;
  if (dz === 0) dz = 0;
  const invDx = 1 / dx;
  const invDy = 1 / dy;
  const invDz = 1 / dz;
  const sx = invDx < 0 ? 3 : 0, fx = 3 - sx;
  const sy = invDy < 0 ? 4 : 1, fy = 5 - sy;
  const sz = invDz < 0 ? 5 : 2, fz = 7 - sz;

  const bounds = bvh.bounds;
  const meta = bvh.meta;
  const triOrder = bvh.triOrder;
  const triVerts = bvh.triVerts;
  const hasIndices = Boolean(indices && indices.length > 0);

  const tMinClamped = tMin > -1e308 ? tMin : -1e308;
  let bestT = tMax;
  let bestTri = -1;
  let bestU = 0;
  let bestV = 0;
  let bestDet = 0;

  // Test root AABB (node 0) before entering loop.
  {
    let rEnter = tMinClamped;
    let rExit = bestT < 1e308 ? bestT : 1e308;
    let ta = (bounds[sx] - ox) * invDx;
    let tb = (bounds[fx] - ox) * invDx;
    if (ta > rEnter) rEnter = ta;
    if (tb < rExit) rExit = tb;
    ta = (bounds[sy] - oy) * invDy;
    tb = (bounds[fy] - oy) * invDy;
    if (ta > rEnter) rEnter = ta;
    if (tb < rExit) rExit = tb;
    ta = (bounds[sz] - oz) * invDz;
    tb = (bounds[fz] - oz) * invDz;
    if (ta > rEnter) rEnter = ta;
    if (tb < rExit) rExit = tb;
    if (rEnter > rExit) return null;
  }

  let node = 0;
  let sp = 0;

  for (;;) {
    const m2 = node << 1;
    const firstOrLeft = meta[m2];
    const countOrRight = meta[m2 + 1];

    if (countOrRight < 0) {
      const end = firstOrLeft - countOrRight;
      if (triVerts) {
        for (let j = firstOrLeft; j < end; j++) {
          const v = j * 9;
          const ax = triVerts[v], ay = triVerts[v + 1], az = triVerts[v + 2];
          const e1x = triVerts[v + 3] - ax, e1y = triVerts[v + 4] - ay, e1z = triVerts[v + 5] - az;
          const e2x = triVerts[v + 6] - ax, e2y = triVerts[v + 7] - ay, e2z = triVerts[v + 8] - az;
          const px = dy * e2z - dz * e2y;
          const py = dz * e2x - dx * e2z;
          const pz = dx * e2y - dy * e2x;
          const det = e1x * px + e1y * py + e1z * pz;
          if (doubleSided) {
            if (det > -FLINT_BVH_TRI_EPS && det < FLINT_BVH_TRI_EPS) continue;
          } else {
            if (det <= FLINT_BVH_TRI_EPS) continue;
          }
          const invDet = 1 / det;
          const tx = ox - ax, ty = oy - ay, tz = oz - az;
          const u = (tx * px + ty * py + tz * pz) * invDet;
          if (u < 0 || u > 1) continue;
          const qx = ty * e1z - tz * e1y;
          const qy = tz * e1x - tx * e1z;
          const qz = tx * e1y - ty * e1x;
          const bv = (dx * qx + dy * qy + dz * qz) * invDet;
          if (bv < 0 || u + bv > 1) continue;
          const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
          if (t < tMin || t > bestT) continue;
          const triIndex = triOrder[j];
          if (t === bestT && bestTri >= 0 && triIndex >= bestTri) continue;
          bestT = t;
          bestTri = triIndex;
          bestU = u;
          bestV = bv;
          bestDet = det;
        }
      } else {
        for (let j = firstOrLeft; j < end; j++) {
          const triIndex = triOrder[j];
          const o = triIndex * 3;
          const a = (hasIndices ? indices[o] : o) * 3;
          const b = (hasIndices ? indices[o + 1] : o + 1) * 3;
          const c = (hasIndices ? indices[o + 2] : o + 2) * 3;
          const ax = positions[a], ay = positions[a + 1], az = positions[a + 2];
          const e1x = positions[b] - ax, e1y = positions[b + 1] - ay, e1z = positions[b + 2] - az;
          const e2x = positions[c] - ax, e2y = positions[c + 1] - ay, e2z = positions[c + 2] - az;
          const px = dy * e2z - dz * e2y;
          const py = dz * e2x - dx * e2z;
          const pz = dx * e2y - dy * e2x;
          const det = e1x * px + e1y * py + e1z * pz;
          if (doubleSided) {
            if (det > -FLINT_BVH_TRI_EPS && det < FLINT_BVH_TRI_EPS) continue;
          } else {
            if (det <= FLINT_BVH_TRI_EPS) continue;
          }
          const invDet = 1 / det;
          const tx = ox - ax, ty = oy - ay, tz = oz - az;
          const u = (tx * px + ty * py + tz * pz) * invDet;
          if (u < 0 || u > 1) continue;
          const qx = ty * e1z - tz * e1y;
          const qy = tz * e1x - tx * e1z;
          const qz = tx * e1y - ty * e1x;
          const bv = (dx * qx + dy * qy + dz * qz) * invDet;
          if (bv < 0 || u + bv > 1) continue;
          const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
          if (t < tMin || t > bestT) continue;
          if (t === bestT && bestTri >= 0 && triIndex >= bestTri) continue;
          bestT = t;
          bestTri = triIndex;
          bestU = u;
          bestV = bv;
          bestDet = det;
        }
      }

      node = -1;
      while (sp > 0) {
        sp--;
        if (_flintBvhStackDist[sp] < bestT) {
          node = _flintBvhStackNode[sp];
          break;
        }
      }
      if (node < 0) break;
      continue;
    }

    const left = firstOrLeft;
    const right = countOrRight;
    const maxT = bestT < 1e308 ? bestT : 1e308;

    const l6 = left * 6;
    let lEnter = tMinClamped;
    let lExit = maxT;
    let ta = (bounds[l6 + sx] - ox) * invDx;
    let tb = (bounds[l6 + fx] - ox) * invDx;
    if (ta > lEnter) lEnter = ta;
    if (tb < lExit) lExit = tb;
    ta = (bounds[l6 + sy] - oy) * invDy;
    tb = (bounds[l6 + fy] - oy) * invDy;
    if (ta > lEnter) lEnter = ta;
    if (tb < lExit) lExit = tb;
    ta = (bounds[l6 + sz] - oz) * invDz;
    tb = (bounds[l6 + fz] - oz) * invDz;
    if (ta > lEnter) lEnter = ta;
    if (tb < lExit) lExit = tb;
    const hitLeft = lEnter <= lExit;

    const r6 = right * 6;
    let rEnter = tMinClamped;
    let rExit = maxT;
    ta = (bounds[r6 + sx] - ox) * invDx;
    tb = (bounds[r6 + fx] - ox) * invDx;
    if (ta > rEnter) rEnter = ta;
    if (tb < rExit) rExit = tb;
    ta = (bounds[r6 + sy] - oy) * invDy;
    tb = (bounds[r6 + fy] - oy) * invDy;
    if (ta > rEnter) rEnter = ta;
    if (tb < rExit) rExit = tb;
    ta = (bounds[r6 + sz] - oz) * invDz;
    tb = (bounds[r6 + fz] - oz) * invDz;
    if (ta > rEnter) rEnter = ta;
    if (tb < rExit) rExit = tb;
    const hitRight = rEnter <= rExit;

    if (hitLeft && hitRight) {
      if (lEnter <= rEnter) {
        _flintBvhStackNode[sp] = right;
        _flintBvhStackDist[sp] = rEnter > 0 ? rEnter * 0.9999995 - 1e-6 : rEnter * 1.0000005 - 1e-6;
        sp++;
        node = left;
      } else {
        _flintBvhStackNode[sp] = left;
        _flintBvhStackDist[sp] = lEnter > 0 ? lEnter * 0.9999995 - 1e-6 : lEnter * 1.0000005 - 1e-6;
        sp++;
        node = right;
      }
    } else if (hitLeft) {
      node = left;
    } else if (hitRight) {
      node = right;
    } else {
      node = -1;
      while (sp > 0) {
        sp--;
        if (_flintBvhStackDist[sp] < bestT) {
          node = _flintBvhStackNode[sp];
          break;
        }
      }
      if (node < 0) break;
    }
  }

  if (bestTri < 0) return null;
  return _flintFinalizeHit(ox, oy, oz, dx, dy, dz, bestT, bestTri, bestU, bestV, bestDet, positions, indices, uvs);
}

/**
 * Picks the nearest triangle hit on a mesh, automatically using a lazily cached
 * flat TypedArray BVH2 for meshes with >= 256 triangles (or when `options.bvh === true`),
 * and falling back to a direct linear scan for small meshes or when `options.bvh === false`.
 *
 * Accepts either:
 *   pickMesh(positions, indices, origin, direction, options?)
 *   pickMesh(positions, indices, ox, oy, oz, dx, dy, dz, options?)
 */
function pickMesh(positions, indices, a1, a2, a3, a4, a5, a6, a7) {
  if (!positions || positions.length < 9) return null;

  let ox, oy, oz, dx, dy, dz, opts;
  if (typeof a1 === "number") {
    ox = a1; oy = a2; oz = a3;
    dx = a4; dy = a5; dz = a6;
    opts = a7 || null;
  } else {
    if (!a1 || !a2) return null;
    ox = a1.x !== undefined ? a1.x : a1[0];
    oy = a1.y !== undefined ? a1.y : a1[1];
    oz = a1.z !== undefined ? a1.z : a1[2];
    dx = a2.x !== undefined ? a2.x : a2[0];
    dy = a2.y !== undefined ? a2.y : a2[1];
    dz = a2.z !== undefined ? a2.z : a2[2];
    opts = a3 || null;
  }

  const hasIndices = Boolean(indices && indices.length > 0);
  const triCount = Math.floor((hasIndices ? indices.length : Math.floor(positions.length / 3)) / 3);
  if (triCount <= 0) return null;

  const useBvh = opts && opts.bvh !== undefined
    ? Boolean(opts.bvh)
    : triCount >= FLINT_BVH_MIN_TRIANGLES;

  if (useBvh) {
    const bvh = getMeshBvh(positions, indices, opts ? Object.assign({}, opts, { force: true }) : { force: true });
    if (bvh) return pickMeshBvh(bvh, ox, oy, oz, dx, dy, dz, opts);
  }

  if (
    !Number.isFinite(ox) || !Number.isFinite(oy) || !Number.isFinite(oz) ||
    !Number.isFinite(dx) || !Number.isFinite(dy) || !Number.isFinite(dz)
  ) return null;

  const normalize = !opts || opts.normalize !== false;
  if (normalize) {
    const lenSq = dx * dx + dy * dy + dz * dz;
    if (!(lenSq > 0)) return null;
    if (lenSq !== 1) {
      const invLen = 1 / Math.sqrt(lenSq);
      dx *= invLen;
      dy *= invLen;
      dz *= invLen;
    }
  } else if (dx === 0 && dy === 0 && dz === 0) {
    return null;
  }

  const tMin = opts && opts.tMin != null ? opts.tMin : 0;
  const tMax = opts && opts.tMax != null ? opts.tMax : Infinity;
  if (Number.isNaN(tMin) || Number.isNaN(tMax) || tMin > tMax) return null;

  const doubleSided = !opts || opts.doubleSided !== false;
  const uvs = opts ? opts.uvs : null;

  let bestT = tMax;
  let bestTri = -1;
  let bestU = 0;
  let bestV = 0;
  let bestDet = 0;

  if (hasIndices) {
    for (let t = 0; t < triCount; t++) {
      const o = t * 3;
      const a = indices[o] * 3;
      const b = indices[o + 1] * 3;
      const c = indices[o + 2] * 3;
      const ax = positions[a], ay = positions[a + 1], az = positions[a + 2];
      const e1x = positions[b] - ax, e1y = positions[b + 1] - ay, e1z = positions[b + 2] - az;
      const e2x = positions[c] - ax, e2y = positions[c + 1] - ay, e2z = positions[c + 2] - az;
      const px = dy * e2z - dz * e2y;
      const py = dz * e2x - dx * e2z;
      const pz = dx * e2y - dy * e2x;
      const det = e1x * px + e1y * py + e1z * pz;
      if (doubleSided) {
        if (det > -FLINT_BVH_TRI_EPS && det < FLINT_BVH_TRI_EPS) continue;
      } else {
        if (det <= FLINT_BVH_TRI_EPS) continue;
      }
      const invDet = 1 / det;
      const tx = ox - ax, ty = oy - ay, tz = oz - az;
      const u = (tx * px + ty * py + tz * pz) * invDet;
      if (u < 0 || u > 1) continue;
      const qx = ty * e1z - tz * e1y;
      const qy = tz * e1x - tx * e1z;
      const qz = tx * e1y - ty * e1x;
      const bv = (dx * qx + dy * qy + dz * qz) * invDet;
      if (bv < 0 || u + bv > 1) continue;
      const dist = (e2x * qx + e2y * qy + e2z * qz) * invDet;
      if (dist < tMin || dist > bestT) continue;
      if (dist === bestT && bestTri >= 0 && t >= bestTri) continue;
      bestT = dist;
      bestTri = t;
      bestU = u;
      bestV = bv;
      bestDet = det;
    }
  } else {
    for (let t = 0; t < triCount; t++) {
      const a = t * 9;
      const ax = positions[a], ay = positions[a + 1], az = positions[a + 2];
      const e1x = positions[a + 3] - ax, e1y = positions[a + 4] - ay, e1z = positions[a + 5] - az;
      const e2x = positions[a + 6] - ax, e2y = positions[a + 7] - ay, e2z = positions[a + 8] - az;
      const px = dy * e2z - dz * e2y;
      const py = dz * e2x - dx * e2z;
      const pz = dx * e2y - dy * e2x;
      const det = e1x * px + e1y * py + e1z * pz;
      if (doubleSided) {
        if (det > -FLINT_BVH_TRI_EPS && det < FLINT_BVH_TRI_EPS) continue;
      } else {
        if (det <= FLINT_BVH_TRI_EPS) continue;
      }
      const invDet = 1 / det;
      const tx = ox - ax, ty = oy - ay, tz = oz - az;
      const u = (tx * px + ty * py + tz * pz) * invDet;
      if (u < 0 || u > 1) continue;
      const qx = ty * e1z - tz * e1y;
      const qy = tz * e1x - tx * e1z;
      const qz = tx * e1y - ty * e1x;
      const bv = (dx * qx + dy * qy + dz * qz) * invDet;
      if (bv < 0 || u + bv > 1) continue;
      const dist = (e2x * qx + e2y * qy + e2z * qz) * invDet;
      if (dist < tMin || dist > bestT) continue;
      if (dist === bestT && bestTri >= 0 && t >= bestTri) continue;
      bestT = dist;
      bestTri = t;
      bestU = u;
      bestV = bv;
      bestDet = det;
    }
  }

  if (bestTri < 0) return null;
  return _flintFinalizeHit(ox, oy, oz, dx, dy, dz, bestT, bestTri, bestU, bestV, bestDet, positions, indices, uvs);
}

// Only static, densely tessellated shapes pay the first-pick build cost. A mesh
// shared by instance draws, camera picking and batch queries shares one flat BVH2.
function flintTriangleTree(mesh, triangleCount, forceBvh) {
  if (!forceBvh && (mesh.mutable || triangleCount < FLINT_BVH_MIN_TRIANGLES)) return null;
  if (triangleCount <= 0) return null;
  const cached = flintTriangleTrees.get(mesh);
  const { positions, indices } = mesh.source;
  const idxRef = indices && indices.length ? indices : null;
  if (
    cached &&
    cached.position === mesh.positionRevision &&
    cached.topology === mesh.topologyRevision &&
    cached.positions === positions &&
    cached.indices === idxRef &&
    cached.triCount === triangleCount
  ) {
    return cached;
  }
  const tree = buildMeshBvh(positions, idxRef, {
    triCount: triangleCount,
    maxLeafSize: FLINT_BVH_DEFAULT_LEAF_SIZE,
    maxDepth: 32,
    packTriangles: true,
  });
  tree.position = mesh.positionRevision;
  tree.topology = mesh.topologyRevision;
  flintTriangleTrees.set(mesh, tree);
  return tree;
}

// Geometry picking uses the renderer's current draw matrices and raw mesh data.
function createFlintPicker(geometry, draws, resolve) {
  let memory;

  // Express local positions in a basis perpendicular to and along the ray.
  // This also supports flattened meshes: a model matrix need not be invertible.
  function row(axis, matrix, ox, oy, oz) {
    const x = axis[0], y = axis[1], z = axis[2];
    return [
      x * matrix[0] + y * matrix[1] + z * matrix[2],
      x * matrix[4] + y * matrix[5] + z * matrix[6],
      x * matrix[8] + y * matrix[9] + z * matrix[10],
      x * (matrix[12] - ox) + y * (matrix[13] - oy) + z * (matrix[14] - oz),
    ];
  }
  function component(r, p, i) {
    return r[0] * p[i] + r[1] * p[i + 1] + r[2] * p[i + 2] + r[3];
  }
  function outside(r, box, min, max) {
    const center = component(r, box.center, 0);
    const radius = Math.abs(r[0]) * box.extent[0] + Math.abs(r[1]) * box.extent[1] +
      Math.abs(r[2]) * box.extent[2];
    // Round conservatively when the ray grazes a box edge.
    const pad = 8 * Number.EPSILON * (1 + Math.abs(center) + radius + Math.abs(r[3]));
    return center + radius + pad < min || center - radius - pad > max;
  }
  function outsideFlat(r, bounds, b6, min, max) {
    const cx = (bounds[b6] + bounds[b6 + 3]) * 0.5;
    const cy = (bounds[b6 + 1] + bounds[b6 + 4]) * 0.5;
    const cz = (bounds[b6 + 2] + bounds[b6 + 5]) * 0.5;
    const ex = (bounds[b6 + 3] - bounds[b6]) * 0.5;
    const ey = (bounds[b6 + 4] - bounds[b6 + 1]) * 0.5;
    const ez = (bounds[b6 + 5] - bounds[b6 + 2]) * 0.5;
    const center = r[0] * cx + r[1] * cy + r[2] * cz + r[3];
    const radius = Math.abs(r[0]) * ex + Math.abs(r[1]) * ey + Math.abs(r[2]) * ez;
    const pad = 8 * Number.EPSILON * (1 + Math.abs(center) + radius + Math.abs(r[3]));
    return center + radius + pad < min || center - radius - pad > max;
  }

  function pickRay(ox, oy, oz, dx, dy, dz, idsPtr, valuesPtr) {
    if (!memory || ![ox, oy, oz, dx, dy, dz].every(Number.isFinite)) return 0;
    const idsOffset = idsPtr >>> 0, valuesOffset = valuesPtr >>> 0;
    if (!idsOffset || !valuesOffset || idsOffset % 4 || valuesOffset % 4 ||
        idsOffset + 12 > memory.buffer.byteLength || valuesOffset + 24 > memory.buffer.byteLength) return 0;
    const hit = intersect(ox, oy, oz, dx, dy, dz, resolve);
    if (!hit) return 0;
    new Int32Array(memory.buffer, idsOffset, 3).set(hit.ids);
    new Float32Array(memory.buffer, valuesOffset, 6).set(hit.values);
    return 1;
  }

  function intersect(ox, oy, oz, dx, dy, dz, resolveDraw, options) {
    const length = Math.hypot(dx, dy, dz);
    if (!length) return 0;
    dx /= length; dy /= length; dz /= length;
    const forward = [dx, dy, dz];
    const across = Math.abs(dz) < 0.9 ? [dy, -dx, 0] : [-dz, 0, dx];
    const up = [dy * across[2] - dz * across[1], dz * across[0] - dx * across[2],
      dx * across[1] - dy * across[0]];
    const bvhOpt = options ? options.bvh : undefined;

    // Precompute IEEE-754 safe slab constants once per ray for identity-matrix fast path.
    const rdx = dx === 0 ? 0 : dx;
    const rdy = dy === 0 ? 0 : dy;
    const rdz = dz === 0 ? 0 : dz;
    const invDx = 1 / rdx, invDy = 1 / rdy, invDz = 1 / rdz;
    const sx = invDx < 0 ? 3 : 0, fx = 3 - sx;
    const sy = invDy < 0 ? 4 : 1, fy = 5 - sy;
    const sz = invDz < 0 ? 5 : 2, fz = 7 - sz;

    let best = Infinity, hitSlot = -1, hitDraw, hitTriangle, hasUV, hitU = 0, hitV = 0;
    for (let slot = 0; slot < draws.length; ++slot) {
      const authored = draws[slot], handle = authored.handle ?? slot;
      const mesh = geometry[authored.id];
      if (!mesh?.source?.positions.length) continue;
      const resolved = resolveDraw(authored, handle);
      if (!resolved) continue;
      const matrix = resolved.matrix;
      const box = flintMeshBounds(mesh);
      const x = row(across, matrix, ox, oy, oz), y = row(up, matrix, ox, oy, oz);
      if (outside(x, box, 0, 0) || outside(y, box, 0, 0)) continue;
      const z = row(forward, matrix, ox, oy, oz);
      if (outside(z, box, 0, best)) continue;
      const { positions: p, indices } = mesh.source;
      const uvs = (resolved.uvMask & 1) ? mesh.source.uvs1 : mesh.source.uvs;
      const indexed = Boolean(indices?.length);
      const count = indexed ? indices.length : mesh.vertices;
      const triangles = Math.floor(count / 3);
      const tree = bvhOpt === false ? null : flintTriangleTree(mesh, triangles, bvhOpt === true);

      if (!tree) {
        for (let triangle = 0; triangle < triangles; triangle++) {
          const i = triangle * 3;
          const a = indexed ? indices[i] : i;
          const b = indexed ? indices[i + 1] : i + 1;
          const c = indexed ? indices[i + 2] : i + 2;
          const ax = component(x, p, 3 * a), ay = component(y, p, 3 * a);
          const bx = component(x, p, 3 * b), by = component(y, p, 3 * b);
          const cx = component(x, p, 3 * c), cy = component(y, p, 3 * c);
          const wa = bx * cy - by * cx, wb = cx * ay - cy * ax, wc = ax * by - ay * bx;
          if ((wa < 0 || wb < 0 || wc < 0) && (wa > 0 || wb > 0 || wc > 0)) continue;
          const area = wa + wb + wc;
          if (!area) continue;
          const t = (wa * component(z, p, 3 * a) + wb * component(z, p, 3 * b) + wc * component(z, p, 3 * c)) / area;
          if (!(t >= 0) || t > best || !Number.isFinite(Math.fround(t))) continue;
          if (t === best && (hitSlot !== slot || triangle >= hitTriangle)) continue;
          best = t; hitSlot = slot; hitDraw = handle; hitTriangle = triangle;
          hasUV = uvs?.length === mesh.vertices * 2;
          hitU = hasUV ? (wa * uvs[2 * a] + wb * uvs[2 * b] + wc * uvs[2 * c]) / area : 0;
          hitV = hasUV ? (wa * uvs[2 * a + 1] + wb * uvs[2 * b + 1] + wc * uvs[2 * c + 1]) / area : 0;
        }
      } else if (_flintIsIdentityMatrix(matrix) && tree.triVerts) {
        // Fast path: identity model matrix -> zero-alloc iterative slab BVH2 + packed triVerts!
        const bounds = tree.bounds;
        const meta = tree.meta;
        const triOrder = tree.triOrder;
        const triVerts = tree.triVerts;
        let localHitTri = -1;
        let localU = 0, localV = 0;

        let node = 0;
        let sp = 0;
        for (;;) {
          const m2 = node << 1;
          const firstOrLeft = meta[m2];
          const countOrRight = meta[m2 + 1];
          if (countOrRight < 0) {
            const end = firstOrLeft - countOrRight;
            for (let j = firstOrLeft; j < end; j++) {
              const v = j * 9;
              const ax = triVerts[v], ay = triVerts[v + 1], az = triVerts[v + 2];
              const e1x = triVerts[v + 3] - ax, e1y = triVerts[v + 4] - ay, e1z = triVerts[v + 5] - az;
              const e2x = triVerts[v + 6] - ax, e2y = triVerts[v + 7] - ay, e2z = triVerts[v + 8] - az;
              const px = dy * e2z - dz * e2y;
              const py = dz * e2x - dx * e2z;
              const pz = dx * e2y - dy * e2x;
              const det = e1x * px + e1y * py + e1z * pz;
              if (det > -FLINT_BVH_TRI_EPS && det < FLINT_BVH_TRI_EPS) continue;
              const invDet = 1 / det;
              const tx = ox - ax, ty = oy - ay, tz = oz - az;
              const u = (tx * px + ty * py + tz * pz) * invDet;
              if (u < 0 || u > 1) continue;
              const qx = ty * e1z - tz * e1y;
              const qy = tz * e1x - tx * e1z;
              const qz = tx * e1y - ty * e1x;
              const bv = (dx * qx + dy * qy + dz * qz) * invDet;
              if (bv < 0 || u + bv > 1) continue;
              const t = (e2x * qx + e2y * qy + e2z * qz) * invDet;
              if (!(t >= 0) || t > best || !Number.isFinite(Math.fround(t))) continue;
              const triangle = triOrder[j];
              if (t === best && (hitSlot !== slot || triangle >= hitTriangle)) continue;
              best = t; hitSlot = slot; hitDraw = handle; hitTriangle = triangle;
              localHitTri = triangle;
              localU = u;
              localV = bv;
            }
            node = -1;
            while (sp > 0) {
              sp--;
              if (_flintBvhStackDist[sp] < best) {
                node = _flintBvhStackNode[sp];
                break;
              }
            }
            if (node < 0) break;
            continue;
          }

          const left = firstOrLeft;
          const right = countOrRight;
          const maxT = best < 1e308 ? best : 1e308;

          const l6 = left * 6;
          let lEnter = 0, lExit = maxT;
          let ta = (bounds[l6 + sx] - ox) * invDx;
          let tb = (bounds[l6 + fx] - ox) * invDx;
          if (ta > lEnter) lEnter = ta;
          if (tb < lExit) lExit = tb;
          ta = (bounds[l6 + sy] - oy) * invDy;
          tb = (bounds[l6 + fy] - oy) * invDy;
          if (ta > lEnter) lEnter = ta;
          if (tb < lExit) lExit = tb;
          ta = (bounds[l6 + sz] - oz) * invDz;
          tb = (bounds[l6 + fz] - oz) * invDz;
          if (ta > lEnter) lEnter = ta;
          if (tb < lExit) lExit = tb;
          const hitLeft = lEnter <= lExit;

          const r6 = right * 6;
          let rEnter = 0, rExit = maxT;
          ta = (bounds[r6 + sx] - ox) * invDx;
          tb = (bounds[r6 + fx] - ox) * invDx;
          if (ta > rEnter) rEnter = ta;
          if (tb < rExit) rExit = tb;
          ta = (bounds[r6 + sy] - oy) * invDy;
          tb = (bounds[r6 + fy] - oy) * invDy;
          if (ta > rEnter) rEnter = ta;
          if (tb < rExit) rExit = tb;
          ta = (bounds[r6 + sz] - oz) * invDz;
          tb = (bounds[r6 + fz] - oz) * invDz;
          if (ta > rEnter) rEnter = ta;
          if (tb < rExit) rExit = tb;
          const hitRight = rEnter <= rExit;

          if (hitLeft && hitRight) {
            if (lEnter <= rEnter) {
              _flintBvhStackNode[sp] = right;
              _flintBvhStackDist[sp] = rEnter > 0 ? rEnter * 0.9999995 - 1e-6 : -1e-6;
              sp++;
              node = left;
            } else {
              _flintBvhStackNode[sp] = left;
              _flintBvhStackDist[sp] = lEnter > 0 ? lEnter * 0.9999995 - 1e-6 : -1e-6;
              sp++;
              node = right;
            }
          } else if (hitLeft) {
            node = left;
          } else if (hitRight) {
            node = right;
          } else {
            node = -1;
            while (sp > 0) {
              sp--;
              if (_flintBvhStackDist[sp] < best) {
                node = _flintBvhStackNode[sp];
                break;
              }
            }
            if (node < 0) break;
          }
        }

        if (localHitTri >= 0) {
          const i = localHitTri * 3;
          const a = indexed ? indices[i] : i;
          const b = indexed ? indices[i + 1] : i + 1;
          const c = indexed ? indices[i + 2] : i + 2;
          hasUV = uvs?.length === mesh.vertices * 2;
          if (hasUV) {
            const ax = component(x, p, 3 * a), ay = component(y, p, 3 * a);
            const bx = component(x, p, 3 * b), by = component(y, p, 3 * b);
            const cx = component(x, p, 3 * c), cy = component(y, p, 3 * c);
            const wa = bx * cy - by * cx, wb = cx * ay - cy * ax, wc = ax * by - ay * bx;
            const area = wa + wb + wc;
            if (area) {
              hitU = (wa * uvs[2 * a] + wb * uvs[2 * b] + wc * uvs[2 * c]) / area;
              hitV = (wa * uvs[2 * a + 1] + wb * uvs[2 * b + 1] + wc * uvs[2 * c + 1]) / area;
            } else {
              const w = 1 - localU - localV;
              hitU = w * uvs[2 * a] + localU * uvs[2 * b] + localV * uvs[2 * c];
              hitV = w * uvs[2 * a + 1] + localU * uvs[2 * b + 1] + localV * uvs[2 * c + 1];
            }
          } else {
            hitU = 0;
            hitV = 0;
          }
        }
      } else {
        // General / singular transform path: zero-alloc iterative flat BVH2 with ray-basis bounds.
        const bounds = tree.bounds;
        const meta = tree.meta;
        const triOrder = tree.triOrder;
        let sp = 0;
        _flintBvhStackNode2[sp++] = 0;
        while (sp > 0) {
          const node = _flintBvhStackNode2[--sp];
          const n6 = node * 6;
          if (outsideFlat(x, bounds, n6, 0, 0) || outsideFlat(y, bounds, n6, 0, 0) || outsideFlat(z, bounds, n6, 0, best)) {
            continue;
          }
          const m2 = node << 1;
          const firstOrLeft = meta[m2];
          const countOrRight = meta[m2 + 1];
          if (countOrRight < 0) {
            const end = firstOrLeft - countOrRight;
            for (let j = firstOrLeft; j < end; j++) {
              const triangle = triOrder[j], i = triangle * 3;
              const a = indexed ? indices[i] : i;
              const b = indexed ? indices[i + 1] : i + 1;
              const c = indexed ? indices[i + 2] : i + 2;
              const ax = component(x, p, 3 * a), ay = component(y, p, 3 * a);
              const bx = component(x, p, 3 * b), by = component(y, p, 3 * b);
              const cx = component(x, p, 3 * c), cy = component(y, p, 3 * c);
              const wa = bx * cy - by * cx, wb = cx * ay - cy * ax, wc = ax * by - ay * bx;
              if ((wa < 0 || wb < 0 || wc < 0) && (wa > 0 || wb > 0 || wc > 0)) continue;
              const area = wa + wb + wc;
              if (!area) continue;
              const t = (wa * component(z, p, 3 * a) + wb * component(z, p, 3 * b) + wc * component(z, p, 3 * c)) / area;
              if (!(t >= 0) || t > best || !Number.isFinite(Math.fround(t))) continue;
              if (t === best && (hitSlot !== slot || triangle >= hitTriangle)) continue;
              best = t; hitSlot = slot; hitDraw = handle; hitTriangle = triangle;
              hasUV = uvs?.length === mesh.vertices * 2;
              hitU = hasUV ? (wa * uvs[2 * a] + wb * uvs[2 * b] + wc * uvs[2 * c]) / area : 0;
              hitV = hasUV ? (wa * uvs[2 * a + 1] + wb * uvs[2 * b + 1] + wc * uvs[2 * c + 1]) / area : 0;
            }
            continue;
          }
          const l6 = firstOrLeft * 6;
          const r6 = countOrRight * 6;
          const lz = z[0] * (bounds[l6] + bounds[l6 + 3]) + z[1] * (bounds[l6 + 1] + bounds[l6 + 4]) + z[2] * (bounds[l6 + 2] + bounds[l6 + 5]);
          const rz = z[0] * (bounds[r6] + bounds[r6 + 3]) + z[1] * (bounds[r6 + 1] + bounds[r6 + 4]) + z[2] * (bounds[r6 + 2] + bounds[r6 + 5]);
          if (lz <= rz) {
            _flintBvhStackNode2[sp++] = countOrRight;
            _flintBvhStackNode2[sp++] = firstOrLeft;
          } else {
            _flintBvhStackNode2[sp++] = firstOrLeft;
            _flintBvhStackNode2[sp++] = countOrRight;
          }
        }
      }
    }
    if (hitDraw === undefined) return null;
    return {ids: [hitDraw, hitTriangle, Number(hasUV)],
            values: [ox + best * dx, oy + best * dy, oz + best * dz, best, hitU, hitV]};
  }

  function parts() {
    return draws.map((draw, index) => {
      const box = flintMeshBounds(geometry[draw.id]), m = draw.matrix;
      const center = [0, 1, 2].map(row => m[12 + row] + box.center.reduce((sum, c, k) => sum + c * m[4 * k + row], 0));
      const extent = [0, 1, 2].map(row => box.extent.reduce((sum, r, k) => sum + r * Math.abs(m[4 * k + row]), 0));
      return {handle: draw.handle ?? index, names: draw.names || [], center, extent};
    });
  }
  return { parts, intersect, imports: { flint_pick_ray: pickRay }, setMemory(value) { memory = value; } };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    FLINT_BVH_MIN_TRIANGLES,
    flintMeshBounds,
    flintTriangleTree,
    createFlintPicker,
    buildMeshBvh,
    getMeshBvh,
    invalidateMeshBvh,
    pickMeshBvh,
    pickMesh,
  };
}
