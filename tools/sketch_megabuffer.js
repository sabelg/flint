// Flint Engine v5 — Core-WebGPU 1.0 Megabuffer + Single-Call `drawIndirect` Geometry Engine
// Renders 100s-10,000s of distinct meshes & materials in 1-3 drawIndirect calls (zero multi-draw-indirect needed).
// Packing: 12 B/v positions (f32x3), 16 B/v attributes (snorm16x2 oct-normal + f16x2 uv0 + u8x4 color + f16x2 uv1),
// 48 B/meshlet descriptors, 112 B/material Group 0 storage buffer, Texture2DArray 256/512/1024 atlas packer.

const FLINT_MEGA_POS_STRIDE = 12;       // 3 x f32
const FLINT_MEGA_ATTR_STRIDE = 16;      // 4 x u32: octNormal(snorm16x2), uv0(f16x2), color(u8x4), uv1(f16x2)
const FLINT_MEGA_MESHLET_STRIDE = 48;   // sphere(vec4f) + cone(vec4f) + meta(vec4u)
const FLINT_MEGA_INSTANCE_STRIDE = 160; // model(64) + prevModel(64) + meta(16) + bounds(16)
const FLINT_MEGA_MATERIAL_STRIDE = 112; // 7 x vec4 (zero 256B UBO alignment waste!)
const FLINT_MEGA_VERTS_PER_MESHLET = 192; // 64 triangles x 3 vertices
const FLINT_ATLAS_DIMS = [256, 512, 1024];

const _flintF32Scratch = new Float32Array(1);
const _flintU32Scratch = new Uint32Array(_flintF32Scratch.buffer);

function flintFloat32ToFloat16(val) {
  _flintF32Scratch[0] = val;
  const x = _flintU32Scratch[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >>> (1 - exp);
    return sign | ((mant + 0x00001000) >>> 13);
  }
  if (exp === 0xff - 127 + 15) {
    return mant ? (sign | 0x7e00) : (sign | 0x7c00);
  }
  if (exp > 30) return sign | 0x7c00;
  return sign | (exp << 10) | ((mant + 0x00001000) >>> 13);
}

function flintPackHalf2(x, y) {
  return ((flintFloat32ToFloat16(x) & 0xffff) | ((flintFloat32ToFloat16(y) & 0xffff) << 16)) >>> 0;
}

function flintPackOctNormal(nx, ny, nz) {
  const len = Math.hypot(nx, ny, nz);
  if (len > 1e-12) { nx /= len; ny /= len; nz /= len; }
  else { nx = 0; ny = 1; nz = 0; }
  const invL1 = 1.0 / (Math.abs(nx) + Math.abs(ny) + Math.abs(nz));
  let ox = nx * invL1;
  let oy = ny * invL1;
  if (nz < 0.0) {
    const tmpX = (1.0 - Math.abs(oy)) * (ox >= 0.0 ? 1.0 : -1.0);
    const tmpY = (1.0 - Math.abs(ox)) * (oy >= 0.0 ? 1.0 : -1.0);
    ox = tmpX;
    oy = tmpY;
  }
  const qx = Math.max(-32767, Math.min(32767, Math.round(ox * 32767.0))) & 0xffff;
  const qy = Math.max(-32767, Math.min(32767, Math.round(oy * 32767.0))) & 0xffff;
  return (qx | (qy << 16)) >>> 0;
}

function flintPackRgba8(r, g, b, a) {
  const cr = Math.max(0, Math.min(255, Math.round(r * 255))) & 0xff;
  const cg = Math.max(0, Math.min(255, Math.round(g * 255))) & 0xff;
  const cb = Math.max(0, Math.min(255, Math.round(b * 255))) & 0xff;
  const ca = Math.max(0, Math.min(255, Math.round(a * 255))) & 0xff;
  return (cr | (cg << 8) | (cb << 16) | (ca << 24)) >>> 0;
}

function _flintExtractFrustumPlanes(vp, out24) {
  // Column-major 4x4 VP matrix -> 6 normalized planes (left, right, bottom, top, near, far)
  // Row r of VP is [vp[r], vp[4+r], vp[8+r], vp[12+r]]
  const r0x = vp[0], r0y = vp[4], r0z = vp[8], r0w = vp[12];
  const r1x = vp[1], r1y = vp[5], r1z = vp[9], r1w = vp[13];
  const r2x = vp[2], r2y = vp[6], r2z = vp[10], r2w = vp[14];
  const r3x = vp[3], r3y = vp[7], r3z = vp[11], r3w = vp[15];
  const raw = [
    r3x + r0x, r3y + r0y, r3z + r0z, r3w + r0w, // left
    r3x - r0x, r3y - r0y, r3z - r0z, r3w - r0w, // right
    r3x + r1x, r3y + r1y, r3z + r1z, r3w + r1w, // bottom
    r3x - r1x, r3y - r1y, r3z - r1z, r3w - r1w, // top
    r2x,       r2y,       r2z,       r2w,       // near (WebGPU z >= 0)
    r3x - r2x, r3y - r2y, r3z - r2z, r3w - r2w, // far  (WebGPU z <= w)
  ];
  for (let p = 0; p < 6; p++) {
    const o = p * 4;
    const len = Math.hypot(raw[o], raw[o + 1], raw[o + 2]);
    const inv = len > 1e-12 ? 1.0 / len : 1.0;
    out24[o] = raw[o] * inv;
    out24[o + 1] = raw[o + 1] * inv;
    out24[o + 2] = raw[o + 2] * inv;
    out24[o + 3] = raw[o + 3] * inv;
  }
}

function _flintInvertMat4(m, out) {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (Math.abs(det) < 1e-12) {
    out.fill(0); out[0] = out[5] = out[10] = out[15] = 1;
    return out;
  }
  det = 1.0 / det;
  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

function _flintResampleRgba8(src, sw, sh, dw, dh) {
  if (sw === dw && sh === dh && src instanceof Uint8Array && src.byteLength === dw * dh * 4) {
    return src;
  }
  const dst = new Uint8Array(dw * dh * 4);
  for (let y = 0; y < dh; y++) {
    const sy = Math.min(sh - 1, Math.floor((y + 0.5) * sh / dh));
    for (let x = 0; x < dw; x++) {
      const sx = Math.min(sw - 1, Math.floor((x + 0.5) * sw / dw));
      const si = (sy * sw + sx) * 4;
      const di = (y * dw + x) * 4;
      dst[di] = src[si];
      dst[di + 1] = src[si + 1];
      dst[di + 2] = src[si + 2];
      dst[di + 3] = src[si + 3];
    }
  }
  return dst;
}

// Texture2DArray Atlas Packer for common dimensions (256, 512, 1024).
// Allows multi-textured distinct meshes to batch into ONE single drawIndirect call!
function createFlintTextureAtlasPacker(device, opts = {}) {
  const initialLayers = Math.max(2, opts.initialLayers | 0 || 4);
  const maxLayers = Math.min(device.limits?.maxTextureArrayLayers || 256, opts.maxLayers || 256);
  const sampler = device.createSampler({
    label: "flint-mega-atlas-sampler",
    magFilter: "linear",
    minFilter: "linear",
    mipmapFilter: "linear",
    addressModeU: "repeat",
    addressModeV: "repeat",
  });

  let version = 1;
  const buckets = FLINT_ATLAS_DIMS.map((dim, bi) => {
    const tex = device.createTexture({
      label: `flint-mega-atlas-${dim}`,
      size: [dim, dim, initialLayers],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
    });
    // Layer 0 = solid opaque white default fallback
    const white = new Uint8Array(dim * dim * 4);
    white.fill(255);
    device.queue.writeTexture(
      { texture: tex, origin: [0, 0, 0] },
      white,
      { bytesPerRow: dim * 4, rowsPerImage: dim },
      [dim, dim, 1]
    );
    return {
      bucketIndex: bi,
      dim,
      texture: tex,
      view: tex.createView({ dimension: "2d-array" }),
      capacity: initialLayers,
      used: 1, // layer 0 reserved for default white
    };
  });

  function _growBucket(b, neededLayers) {
    const newCap = Math.min(maxLayers, Math.max(neededLayers, b.capacity * 2));
    if (newCap < neededLayers) {
      throw RangeError(`Atlas bucket ${b.dim} exceeded maxTextureArrayLayers (${maxLayers})`);
    }
    const nextTex = device.createTexture({
      label: `flint-mega-atlas-${b.dim}`,
      size: [b.dim, b.dim, newCap],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.COPY_SRC,
    });
    const enc = device.createCommandEncoder({ label: `flint-atlas-grow-${b.dim}` });
    enc.copyTextureToTexture(
      { texture: b.texture, origin: [0, 0, 0] },
      { texture: nextTex, origin: [0, 0, 0] },
      [b.dim, b.dim, b.used]
    );
    device.queue.submit([enc.finish()]);
    b.texture.destroy();
    b.texture = nextTex;
    b.view = nextTex.createView({ dimension: "2d-array" });
    b.capacity = newCap;
    version++;
  }

  function packTexture({ width, height, data, bucket = -1 }) {
    const maxDim = Math.max(width | 0, height | 0);
    let bi = bucket;
    if (bi < 0 || bi > 2) {
      bi = maxDim <= 256 ? 0 : maxDim <= 512 ? 1 : 2;
    }
    const b = buckets[bi];
    if (b.used >= b.capacity) {
      _growBucket(b, b.used + 1);
    }
    const layer = b.used++;
    const pixels = _flintResampleRgba8(data, width, height, b.dim, b.dim);
    device.queue.writeTexture(
      { texture: b.texture, origin: [0, 0, layer] },
      pixels,
      { bytesPerRow: b.dim * 4, rowsPerImage: b.dim },
      [b.dim, b.dim, 1]
    );
    return { bucket: bi, layer, dim: b.dim };
  }

  return {
    packTexture,
    getViews: () => [buckets[0].view, buckets[1].view, buckets[2].view],
    getBucketInfo: () => buckets.map(b => ({ dim: b.dim, used: b.used, capacity: b.capacity })),
    sampler,
    get version() { return version; },
    destroy() {
      for (const b of buckets) b.texture.destroy();
    },
  };
}

// Unified GPU Meshlet Cull Compute Shader (64 threads/WG).
// Cascade: 6-dot frustum sphere -> normal-cone backface (persp + ortho shadow) -> subpixel <0.75px -> O(1) 4-tap Hi-Z
// -> subgroup/Blelloch compacted append (1 atomic per WG!) to visibleMeshlets[] + indirectArgs.instanceCount.
function _flintBuildMegaCullWGSL(useSubgroups) {
  const header = useSubgroups ? "enable subgroups;\n" : "";
  return `${header}
override COLLECT_STATS: bool = false;

struct CullUniforms {
  vp: mat4x4f,
  prevVp: mat4x4f,
  cameraPosFocal: vec4f, // xyz = cameraPos (or sunDir for ortho), w = focalPx
  prevCameraPos: vec4f,  // xyz = prevCameraPos, w = 0
  projScale: vec4f,      // (sx, sy, prevSx, prevSy) rotation-invariant focal scales!
  viewport: vec4f,       // (w, h, invW, invH)
  frustum: array<vec4f, 6>,
  info0: vec4u,          // (workItemCount, flags, hizMaxMip, hizW)
  info1: vec4u,          // (hizH, pad, pad, pad)
  hizMipOffsets: array<vec4u, 4>,
  hizMipWidths: array<vec4u, 4>,
  hizMipHeights: array<vec4u, 4>,
}

struct WorkItem {
  meshletId: u32,
  instanceId: u32,
}

struct MeshletDesc {
  sphere: vec4f, // (cx, cy, cz, r)
  cone: vec4f,   // (ax, ay, az, cutoff = sin(halfAngle))
  info: vec4u,   // (indexOffset, indexCount, vertexBase, flags)
}

struct DrawInstance {
  model: mat4x4f,
  prevModel: mat4x4f,
  info: vec4u,   // (meshletOffset, meshletCount, materialId, flags)
  bounds: vec4f, // (1/sx^2, 1/sy^2, 1/sz^2, maxScale)
}

struct DrawIndirectArgs {
  vertexCount: u32,
  instanceCount: atomic<u32>,
  firstVertex: u32,
  firstInstance: u32,
}

struct CullStats {
  visibleCount: atomic<u32>,
  occludedCount: atomic<u32>,
  frustumCulled: atomic<u32>,
  coneCulled: atomic<u32>,
  subpixelCulled: atomic<u32>,
  hizCulled: atomic<u32>,
  phase2DispatchX: u32, // offset 24 -> dispatchWorkgroupsIndirect(cullStatsBuf, 24)!
  phase2DispatchY: u32,
  phase2DispatchZ: u32,
  phase1VisCount: u32,
  pad0: u32,
  pad1: u32,
}

@group(0) @binding(0) var<uniform> u: CullUniforms;
@group(0) @binding(1) var<storage, read> workItems: array<WorkItem>;
@group(0) @binding(2) var<storage, read> meshlets: array<MeshletDesc>;
@group(0) @binding(3) var<storage, read> instances: array<DrawInstance>;
@group(0) @binding(4) var<storage, read> hizPyramid: array<f32>;
@group(0) @binding(5) var<storage, read_write> visibleMeshlets: array<WorkItem>;
@group(0) @binding(6) var<storage, read_write> occludedCandidates: array<WorkItem>;
@group(0) @binding(7) var<storage, read_write> indirectArgs: DrawIndirectArgs;
@group(0) @binding(8) var<storage, read_write> stats: CullStats;

var<workgroup> wgScan: array<u32, 64>;
var<workgroup> wgBaseVis: u32;
var<workgroup> wgBaseOcc: u32;
${useSubgroups ? "var<workgroup> wgSgTotals: array<u32, 16>;" : ""}

fn hizOffset(m: u32) -> u32 { return u.hizMipOffsets[m >> 2u][m & 3u]; }
fn hizWidth(m: u32) -> u32 { return u.hizMipWidths[m >> 2u][m & 3u]; }
fn hizHeight(m: u32) -> u32 { return u.hizMipHeights[m >> 2u][m & 3u]; }

fn sampleHiZ(mip: u32, x: u32, y: u32) -> f32 {
  let w = hizWidth(mip);
  let h = hizHeight(mip);
  return hizPyramid[hizOffset(mip) + min(y, h - 1u) * w + min(x, w - 1u)];
}

@compute @workgroup_size(1)
fn resetCull() {
  indirectArgs.vertexCount = 192u;
  atomicStore(&indirectArgs.instanceCount, 0u);
  indirectArgs.firstVertex = 0u;
  indirectArgs.firstInstance = 0u;
  atomicStore(&stats.visibleCount, 0u);
  atomicStore(&stats.occludedCount, 0u);
  atomicStore(&stats.frustumCulled, 0u);
  atomicStore(&stats.coneCulled, 0u);
  atomicStore(&stats.subpixelCulled, 0u);
  atomicStore(&stats.hizCulled, 0u);
  stats.phase2DispatchX = 0u;
  stats.phase2DispatchY = 1u;
  stats.phase2DispatchZ = 1u;
  stats.phase1VisCount = 0u;
}

@compute @workgroup_size(1)
fn preparePhase2() {
  let vis1 = atomicLoad(&indirectArgs.instanceCount);
  let occ = atomicLoad(&stats.occludedCount);
  stats.phase1VisCount = vis1;
  indirectArgs.vertexCount = 192u;
  atomicStore(&indirectArgs.instanceCount, 0u);
  indirectArgs.firstVertex = 0u;
  indirectArgs.firstInstance = vis1;
  stats.phase2DispatchX = (occ + 63u) >> 6u;
  stats.phase2DispatchY = 1u;
  stats.phase2DispatchZ = 1u;
}

// Parallel workgroup exclusive prefix scan (subgroups or Blelloch) returning (localOff, wgTotal)
fn wgExclusiveScan(val: u32, lane: u32${useSubgroups ? ", sgIdx: u32, sgSize: u32" : ""}) -> vec2u {
${useSubgroups ? `
  let sgOff = subgroupExclusiveAdd(val);
  let sgTot = subgroupAdd(val);
  let sgId = lane / sgSize;
  let numSg = (64u + sgSize - 1u) / sgSize;
  if (sgIdx == 0u) { wgSgTotals[sgId] = sgTot; }
  workgroupBarrier();
  var sgBase = 0u;
  var wgTot = 0u;
  for (var s = 0u; s < numSg; s++) {
    let t = wgSgTotals[s];
    if (s < sgId) { sgBase += t; }
    wgTot += t;
  }
  workgroupBarrier();
  return vec2u(sgBase + sgOff, wgTot);
` : `
  wgScan[lane] = val;
  workgroupBarrier();
  for (var stride = 1u; stride < 64u; stride <<= 1u) {
    let idx = (lane + 1u) * (stride << 1u) - 1u;
    if (idx < 64u) { wgScan[idx] += wgScan[idx - stride]; }
    workgroupBarrier();
  }
  let wgTot = wgScan[63u];
  workgroupBarrier();
  if (lane == 0u) { wgScan[63u] = 0u; }
  workgroupBarrier();
  for (var stride = 32u; stride >= 1u; stride >>= 1u) {
    let idx = (lane + 1u) * (stride << 1u) - 1u;
    if (idx < 64u) {
      let t = wgScan[idx - stride];
      wgScan[idx - stride] = wgScan[idx];
      wgScan[idx] += t;
    }
    workgroupBarrier();
  }
  let off = wgScan[lane];
  workgroupBarrier();
  return vec2u(off, wgTot);
`}
}

@compute @workgroup_size(64)
fn cullMeshlets(
  @builtin(global_invocation_id) gid: vec3u,
  @builtin(local_invocation_index) lane: u32
  ${useSubgroups ? ", @builtin(subgroup_invocation_id) sgIdx: u32, @builtin(subgroup_size) sgSize: u32" : ""}
) {
  let idx = gid.x;
  let flags = u.info0.y;
  let revZ = (flags & 1u) != 0u;
  let enableHiZ = (flags & 2u) != 0u;
  let enableCone = (flags & 4u) != 0u;
  let enableSubpx = (flags & 8u) != 0u;
  let isPhase2 = (flags & 16u) != 0u;
  let isOrtho = (flags & 32u) != 0u;
  let totalItems = select(u.info0.x, atomicLoad(&stats.occludedCount), isPhase2 && u.info0.x == 0u);

  var isVis = 0u;
  var isOcc = 0u;
  var item = WorkItem(0u, 0u);

  if (idx < totalItems) {
    if (isPhase2) {
      item = occludedCandidates[idx];
    } else {
      item = workItems[idx];
    }
    let m = meshlets[item.meshletId];
    let inst = instances[item.instanceId];

    // Transform local bounding sphere to world space (uses precomputed maxScale in bounds.w!)
    let worldCenter = (inst.model * vec4f(m.sphere.xyz, 1.0)).xyz;
    let worldRadius = m.sphere.w * inst.bounds.w;

    var alive = true;

    // 1. 6-dot Frustum Sphere Test
    for (var p = 0u; p < 6u; p++) {
      let pl = u.frustum[p];
      if (dot(pl.xyz, worldCenter) + pl.w < -worldRadius) {
        alive = false;
        if (COLLECT_STATS) { atomicAdd(&stats.frustumCulled, 1u); }
        break;
      }
    }

    // 2. Normal-Cone Backface Cull (3-mul invScaleSq normal transform — ZERO cofactor3x3!)
    let doubleSided = ((inst.info.w | m.info.w) & 1u) != 0u;
    if (alive && enableCone && !doubleSided && m.cone.w < 0.999) {
      let rawAxis = (inst.model * vec4f(m.cone.xyz * inst.bounds.xyz, 0.0)).xyz;
      let axisLenSq = dot(rawAxis, rawAxis);
      if (axisLenSq > 1e-12) {
        let worldAxis = rawAxis * inverseSqrt(axisLenSq);
        if (isOrtho) {
          // Orthographic shadow pass: light rays point along -sunDir (sunDir in cameraPosFocal.xyz)
          if (dot(-u.cameraPosFocal.xyz, worldAxis) >= m.cone.w) {
            alive = false;
            if (COLLECT_STATS) { atomicAdd(&stats.coneCulled, 1u); }
          }
        } else {
          let toCenter = worldCenter - u.cameraPosFocal.xyz;
          let dist = length(toCenter);
          if (dist > worldRadius && dot(toCenter, worldAxis) >= m.cone.w * dist + worldRadius) {
            alive = false;
            if (COLLECT_STATS) { atomicAdd(&stats.coneCulled, 1u); }
          }
        }
      }
    }

    // 3. Subpixel < 0.75 px Cull (perspective only)
    if (alive && enableSubpx && !isOrtho) {
      let clip = u.vp * vec4f(worldCenter, 1.0);
      if (clip.w > worldRadius * 1.1 + 1e-4) {
        let diamPx = (2.0 * worldRadius * u.cameraPosFocal.w) / clip.w;
        if (diamPx < 0.75) {
          alive = false;
          if (COLLECT_STATS) { atomicAdd(&stats.subpixelCulled, 1u); }
        }
      }
    }

    // 4. O(1) 4-Tap Prev-Frame (or Phase-2 Current-Frame) Hi-Z Occlusion Test
    // Uses rotation-invariant projScale (sx, sy) + matching prevCameraPos (zero popping on 90° orbit!)
    if (alive && enableHiZ && !isOrtho && u.info0.z > 0u) {
      var hizVp = u.prevVp;
      if (isPhase2) { hizVp = u.vp; }
      var hizModel = inst.prevModel;
      if (isPhase2) { hizModel = inst.model; }
      let hizCamPos = select(u.prevCameraPos.xyz, u.cameraPosFocal.xyz, isPhase2);
      let hizScale = select(u.projScale.zw, u.projScale.xy, isPhase2);
      let hizCenter = (hizModel * vec4f(m.sphere.xyz, 1.0)).xyz;
      let clipC = hizVp * vec4f(hizCenter, 1.0);
      if (clipC.w > worldRadius * 1.05 + 1e-4) {
        // Project conservative screen-space sphere bounds using rotation-invariant focal scales!
        let ndcC = clipC.xy / clipC.w;
        let invDepth = 1.0 / max(1e-4, clipC.w - worldRadius);
        let radNdcX = (worldRadius * hizScale.x) * invDepth;
        let radNdcY = (worldRadius * hizScale.y) * invDepth;
        let loNdc = ndcC - vec2f(radNdcX, radNdcY);
        let hiNdc = ndcC + vec2f(radNdcX, radNdcY);

        // Conservative nearest sphere depth along matching-frame view vector
        let viewDir = normalize(hizCenter - hizCamPos);
        let nearPt = hizCenter - viewDir * worldRadius;
        let nearClip = hizVp * vec4f(nearPt, 1.0);
        if (nearClip.w > 1e-4 && nearClip.z > 0.0 && nearClip.z < nearClip.w) {
          let nearZ = nearClip.z / nearClip.w;
          let hSize = vec2f(f32(u.info0.w), f32(u.info1.x));
          let hMax = vec2u(u.info0.w - 1u, u.info1.x - 1u);
          let first = vec2u(clamp((vec2f(loNdc.x, -hiNdc.y) * 0.5 + 0.5) * hSize - 1.0, vec2f(0.0), vec2f(hMax)));
          let last = vec2u(clamp((vec2f(hiNdc.x, -loNdc.y) * 0.5 + 0.5) * hSize + 1.0, vec2f(0.0), vec2f(hMax)));
          if (all(first <= last)) {
            let span = vec2f(last - first + vec2u(1u));
            var mip = clamp(u32(ceil(log2(max(max(span.x, span.y), 2.0)))), 1u, u.info0.z);
            if (mip > 1u) {
              let fMip = mip - 1u;
              if ((last.x >> fMip) - (first.x >> fMip) <= 1u && (last.y >> fMip) - (first.y >> fMip) <= 1u) {
                mip = fMip;
              }
            }
            let cx0 = first.x >> mip;
            let cy0 = first.y >> mip;
            let cx1 = min(hizWidth(mip) - 1u, last.x >> mip);
            let cy1 = min(hizHeight(mip) - 1u, last.y >> mip);
            let z00 = sampleHiZ(mip, cx0, cy0);
            let z10 = sampleHiZ(mip, cx1, cy0);
            let z01 = sampleHiZ(mip, cx0, cy1);
            let z11 = sampleHiZ(mip, cx1, cy1);
            var occluded = false;
            if (!revZ) {
              occluded = max(max(z00, z10), max(z01, z11)) < nearZ - 0.0002;
            } else {
              occluded = min(min(z00, z10), min(z01, z11)) > nearZ + 0.0002;
            }
            if (occluded) {
              alive = false;
              if (COLLECT_STATS) { atomicAdd(&stats.hizCulled, 1u); }
              if (!isPhase2) { isOcc = 1u; }
            }
          }
        }
      }
    }

    if (alive) { isVis = 1u; }
  }

  // Compacted workgroup append for visible meshlets (1 atomic per WG!)
  let visScan = wgExclusiveScan(isVis, lane${useSubgroups ? ", sgIdx, sgSize" : ""});
  if (lane == 0u && visScan.y > 0u) {
    let slotOff = atomicAdd(&indirectArgs.instanceCount, visScan.y);
    wgBaseVis = select(slotOff, stats.phase1VisCount + slotOff, isPhase2);
    if (COLLECT_STATS) { atomicAdd(&stats.visibleCount, visScan.y); }
  }
  workgroupBarrier();
  if (isVis != 0u) {
    visibleMeshlets[wgBaseVis + visScan.x] = item;
  }

  // Compacted workgroup append for Phase-2 disocclusion candidates (1 atomic per WG!)
  if (!isPhase2 && !isOrtho) {
    let occScan = wgExclusiveScan(isOcc, lane${useSubgroups ? ", sgIdx, sgSize" : ""});
    if (lane == 0u && occScan.y > 0u) {
      wgBaseOcc = atomicAdd(&stats.occludedCount, occScan.y);
    }
    workgroupBarrier();
    if (isOcc != 0u) {
      occludedCandidates[wgBaseOcc + occScan.x] = item;
    }
  }
}
`;
}

// Note: Cull shader uses 9 bindings (1 uniform + 8 storage buffers)!
// Core WebGPU 1.0 limit: maxStorageBuffersPerShaderStage >= 8 -> EXACTLY 8 storage buffers!

// 1-Draw Megabuffer Shadow Depth Vertex Shader (binary-compatible with FlintFrameUniforms!)
const FLINT_MEGA_SHADOW_WGSL = /* wgsl */ `
struct FlintFrameUniforms {
  view_proj: mat4x4f,
  light_view_proj: mat4x4f,
  eye_time: vec4f,
  sun_dir_strength: vec4f,
  sun_color_env: vec4f,
  sky_zenith: vec4f,
  sky_horizon: vec4f,
  viewport_fog: vec4f,
  water_clip: vec4f,
  ibl_sh: array<vec4f, 9>,
  ibl_params: vec4f,
  lookdev_toon: vec4f,
  lookdev_glass: vec4f,
}
struct MeshletDesc { sphere: vec4f, cone: vec4f, info: vec4u }
struct DrawInstance { model: mat4x4f, prevModel: mat4x4f, info: vec4u, bounds: vec4f }
struct VisibleMeshlet { meshletId: u32, instanceId: u32 }

@group(0) @binding(0) var<uniform> frame: FlintFrameUniforms;
@group(0) @binding(1) var<storage, read> posBuf: array<f32>;
@group(0) @binding(2) var<storage, read> indexBuf: array<u32>;
@group(0) @binding(3) var<storage, read> meshlets: array<MeshletDesc>;
@group(0) @binding(4) var<storage, read> instances: array<DrawInstance>;
@group(0) @binding(5) var<storage, read> visibleMeshlets: array<VisibleMeshlet>;

@vertex
fn vs_mega_shadow(@builtin(vertex_index) localVert: u32, @builtin(instance_index) visSlot: u32) -> @builtin(position) vec4f {
  let vis = visibleMeshlets[visSlot];
  let m = meshlets[vis.meshletId];
  if (localVert >= m.info.y) {
    let qnan = bitcast<f32>(0x7fc00000u | (localVert & 1u));
    return vec4f(qnan, qnan, qnan, qnan);
  }
  let inst = instances[vis.instanceId];
  let vIdx = indexBuf[m.info.x + localVert] + m.info.z;
  let p3 = vIdx * 3u;
  let localPos = vec3f(posBuf[p3], posBuf[p3 + 1u], posBuf[p3 + 2u]);
  let wp = (inst.model * vec4f(localPos, 1.0)).xyz;
  return frame.light_view_proj * vec4f(wp, 1.0);
}
`;

// Vertex-Pulling Render Shader (100% Core WebGPU 1.0 — 1 drawIndirect call for the entire scene!).
// Uses FlintFrameUniforms (448B) for 100% visual parity with sketch_webgpu.js!
function _flintBuildMegaRenderWGSL(useF16) {
  const f16Header = useF16
    ? "enable f16;\nalias half = f16;\nalias half2 = vec2<f16>;\nalias half3 = vec3<f16>;\nalias half4 = vec4<f16>;\n"
    : "alias half = f32;\nalias half2 = vec2<f32>;\nalias half3 = vec3<f32>;\nalias half4 = vec4<f32>;\n";
  return `${f16Header}
struct FlintFrameUniforms {
  view_proj: mat4x4f,
  light_view_proj: mat4x4f,
  eye_time: vec4f,
  sun_dir_strength: vec4f,
  sun_color_env: vec4f,
  sky_zenith: vec4f,
  sky_horizon: vec4f,
  viewport_fog: vec4f,
  water_clip: vec4f,
  ibl_sh: array<vec4f, 9>,
  ibl_params: vec4f,
  lookdev_toon: vec4f,
  lookdev_glass: vec4f,
}

struct Material {
  baseColor: vec4f,      // 0..15
  emissiveRough: vec4f,  // 16..31: rgb emissive, w = roughness
  metalParams: vec4f,    // 32..47: x = metallic, y = ao, z = normalScale, w = alphaCutoff
  uvTransform: vec4f,    // 48..63: (scaleU, scaleV, offU, offV)
  texLayers0: vec4u,     // 64..79: (albedo, normal, mr, emissive); 0xFFFFFFFF = none
  texBuckets0: vec4u,    // 80..95: (albedoBucket, normalBucket, mrBucket, emissiveBucket)
  extra: vec4f,          // 96..111: (ior, clearcoat, clearcoatRough, specFactor)
}

struct PackedAttr {
  octNormal: u32,
  uv0: u32,
  color: u32,
  uv1: u32,
}

struct MeshletDesc {
  sphere: vec4f,
  cone: vec4f,
  info: vec4u, // (indexOffset, indexCount, vertexBase, flags)
}

struct DrawInstance {
  model: mat4x4f,
  prevModel: mat4x4f,
  info: vec4u, // (meshletOffset, meshletCount, materialId, flags)
  bounds: vec4f, // (1/sx^2, 1/sy^2, 1/sz^2, maxScale)
}

struct VisibleMeshlet {
  meshletId: u32,
  instanceId: u32,
}

@group(0) @binding(0) var<uniform> frame: FlintFrameUniforms;
@group(0) @binding(1) var<storage, read> materials: array<Material>;
@group(0) @binding(2) var atlas256: texture_2d_array<f32>;
@group(0) @binding(3) var atlas512: texture_2d_array<f32>;
@group(0) @binding(4) var atlas1024: texture_2d_array<f32>;
@group(0) @binding(5) var atlasSampler: sampler;

@group(1) @binding(0) var<storage, read> posBuf: array<f32>;
@group(1) @binding(1) var<storage, read> attrBuf: array<PackedAttr>;
@group(1) @binding(2) var<storage, read> indexBuf: array<u32>;
@group(1) @binding(3) var<storage, read> meshlets: array<MeshletDesc>;
@group(1) @binding(4) var<storage, read> instances: array<DrawInstance>;
@group(1) @binding(5) var<storage, read> visibleMeshlets: array<VisibleMeshlet>;

struct VsOut {
  @builtin(position) position: vec4f,
  @location(0) worldPos: vec3f,
  @location(1) worldNormal: vec3f,
  @location(2) uv0: vec2f,
  @location(3) color: vec4f,
  @location(4) @interpolate(flat) materialId: u32,
}

fn decodeOctNormal(packed: u32) -> vec3f {
  let e = unpack2x16snorm(packed);
  var n = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}

@vertex
fn vs_pull(@builtin(vertex_index) localVert: u32, @builtin(instance_index) visSlot: u32) -> VsOut {
  var out: VsOut;
  let vis = visibleMeshlets[visSlot];
  let m = meshlets[vis.meshletId];

  // NaN clip discard for partial tail triangles (zero fragments rasterized!)
  if (localVert >= m.info.y) {
    let qnan = bitcast<f32>(0x7fc00000u | (localVert & 1u));
    out.position = vec4f(qnan, qnan, qnan, qnan);
    out.worldPos = vec3f(0.0);
    out.worldNormal = vec3f(0.0, 1.0, 0.0);
    out.uv0 = vec2f(0.0);
    out.color = vec4f(0.0);
    out.materialId = 0u;
    return out;
  }

  let inst = instances[vis.instanceId];
  let vIdx = indexBuf[m.info.x + localVert] + m.info.z;
  let p3 = vIdx * 3u;
  let localPos = vec3f(posBuf[p3], posBuf[p3 + 1u], posBuf[p3 + 2u]);
  let attr = attrBuf[vIdx];

  let worldPos4 = inst.model * vec4f(localPos, 1.0);
  out.position = frame.view_proj * vec4f(worldPos4.xyz, 1.0);
  out.worldPos = worldPos4.xyz;
  let localN = decodeOctNormal(attr.octNormal);
  out.worldNormal = normalize((inst.model * vec4f(localN * inst.bounds.xyz, 0.0)).xyz);
  out.uv0 = unpack2x16float(attr.uv0);
  out.color = unpack4x8unorm(attr.color);
  out.materialId = inst.info.z;
  return out;
}

fn sampleAtlasGrad(bucket: u32, layer: u32, uv: vec2f, ddxUv: vec2f, ddyUv: vec2f) -> half4 {
  if (layer == 0xffffffffu) { return half4(half(1.0)); }
  if (bucket == 0u) { return half4(textureSampleGrad(atlas256, atlasSampler, uv, i32(layer), ddxUv, ddyUv)); }
  if (bucket == 1u) { return half4(textureSampleGrad(atlas512, atlasSampler, uv, i32(layer), ddxUv, ddyUv)); }
  return half4(textureSampleGrad(atlas1024, atlasSampler, uv, i32(layer), ddxUv, ddyUv));
}

fn eval_sh9(d: half3) -> half3 {
  var irr = half3(frame.ibl_sh[0].rgb) * half(0.282095);
  irr += half3(frame.ibl_sh[1].rgb) * (half(0.488603) * d.y);
  irr += half3(frame.ibl_sh[2].rgb) * (half(0.488603) * d.z);
  irr += half3(frame.ibl_sh[3].rgb) * (half(0.488603) * d.x);
  irr += half3(frame.ibl_sh[4].rgb) * (half(1.092548) * d.x * d.y);
  irr += half3(frame.ibl_sh[5].rgb) * (half(1.092548) * d.y * d.z);
  irr += half3(frame.ibl_sh[6].rgb) * (half(0.315392) * (half(3.0) * d.z * d.z - half(1.0)));
  irr += half3(frame.ibl_sh[7].rgb) * (half(1.092548) * d.x * d.z);
  irr += half3(frame.ibl_sh[8].rgb) * (half(0.546274) * (d.x * d.x - d.y * d.y));
  return max(irr, half3(half(0.0)));
}

fn eval_pmrem_env(d: half3, roughness: half) -> half3 {
  let sky_t = clamp(d.y * half(0.5) + half(0.5), half(0.0001), half(1.0));
  var env_base = mix(half3(frame.sky_horizon.rgb), half3(frame.sky_zenith.rgb), pow(sky_t, mix(half(0.65), half(1.15), roughness)));
  if (frame.ibl_params.x > 0.5) {
    let sh_dir = eval_sh9(d);
    let sh_avg = max(half3(frame.ibl_sh[0].rgb) * half(0.282095), half3(half(0.0)));
    env_base = mix(sh_dir, sh_avg, clamp(roughness * roughness, half(0.0), half(1.0))) * half(frame.ibl_params.y);
  }
  let sun_d = max(dot(d, half3(frame.sun_dir_strength.xyz)), half(0.0));
  let sun_lobe = select(
    half(0.0),
    pow(max(sun_d, half(0.0001)), mix(half(128.0), half(4.0), roughness)) * (half(1.0) - roughness * half(0.85)) * half(0.45),
    sun_d > half(0.001),
  );
  return env_base + half3(frame.sun_color_env.rgb) * sun_lobe;
}

@fragment
fn fs_pull(in: VsOut) -> @location(0) vec4f {
  let mat = materials[in.materialId];
  let uv = in.uv0 * mat.uvTransform.xy + mat.uvTransform.zw;
  let ddxUv = dpdx(uv);
  let ddyUv = dpdy(uv);
  let texAlbedo = sampleAtlasGrad(mat.texBuckets0.x, mat.texLayers0.x, uv, ddxUv, ddyUv);
  let alpha = half(mat.baseColor.a * in.color.a) * texAlbedo.a;
  if (mat.metalParams.w > 0.0 && f32(alpha) < mat.metalParams.w) { discard; }

  let base_color = half3(mat.baseColor.rgb * in.color.rgb) * texAlbedo.rgb;
  let roughness = clamp(half(mat.emissiveRough.w), half(0.04), half(1.0));
  let metallic = clamp(half(mat.metalParams.x), half(0.0), half(1.0));
  let clearcoat = half(mat.extra.y);
  let clearcoat_rough = clamp(half(mat.extra.z), half(0.04), half(1.0));
  let spec_factor = clamp(half(mat.extra.w), half(0.0), half(2.0));

  let to_eye = frame.eye_time.xyz - in.worldPos;
  let eye_dist_sq = dot(to_eye, to_eye);
  let inv_eye_dist = inverseSqrt(max(eye_dist_sq, 1e-12));
  let V = half3(to_eye * inv_eye_dist);
  let N = half3(normalize(in.worldNormal));
  let L = half3(frame.sun_dir_strength.xyz);
  let H = normalize(L + V);

  let ndl = max(dot(N, L), half(0.0));
  let ndv = max(dot(N, V), half(0.001));
  let ndh = max(dot(N, H), half(0.0));
  let alphaR = roughness * roughness;
  let a2 = max(half(0.001), alphaR * alphaR);
  let denom = ndh * ndh * (a2 - half(1.0)) + half(1.0);
  let r_d = alphaR / max(denom, half(0.001));
  let D = (r_d * r_d) * half(0.3183099);
  let f0_base = mix(half3(half(0.04) * spec_factor), base_color, metallic);
  let omhv = half(1.0) - max(dot(H, V), half(0.0));
  let omhv2 = omhv * omhv;
  let F = f0_base + (half3(half(1.0)) - f0_base) * (omhv2 * omhv2 * omhv);
  let diff = base_color * (half(1.0) - metallic) * half(0.3183099);
  let spec = D * F * half(0.25);

  let sun_rgb = half3(frame.sun_color_env.rgb);
  var color = (diff + spec) * sun_rgb * (half(frame.sun_dir_strength.w) * ndl);
  if (clearcoat > half(0.01)) {
    let ca2 = max(half(0.001), clearcoat_rough * clearcoat_rough);
    let cd = ndh * ndh * (ca2 - half(1.0)) + half(1.0);
    let r_cd = clearcoat_rough / max(cd, half(0.001));
    color += half3(clearcoat * (r_cd * r_cd) * half(0.3183099 * 0.25) * ndl) * sun_rgb;
  }

  let hemi = mix(half3(frame.sky_horizon.rgb), half3(frame.sky_zenith.rgb), clamp(N.y * half(0.5) + half(0.5), half(0.0), half(1.0)));
  let sh_irr = select(hemi, eval_sh9(N) * half(frame.ibl_params.y), frame.ibl_params.x > 0.5);
  let R = reflect(-V, N);
  let env_refl = eval_pmrem_env(R, roughness);
  let omv = half(1.0) - ndv;
  let omv2 = omv * omv;
  let env_fresnel = f0_base + (max(half3(half(1.0) - roughness), f0_base) - f0_base) * (omv2 * omv2 * omv);
  let env_w = half(frame.sun_color_env.w) * half(mat.metalParams.y);
  color += base_color * (half(1.0) - metallic) * sh_irr * env_w + env_fresnel * env_refl * env_w + half3(mat.emissiveRough.rgb);

  if (frame.viewport_fog.z > 0.00001) {
    let fog_dist = eye_dist_sq * inv_eye_dist;
    let fog_t = half(1.0) - exp(-min(half(fog_dist * frame.viewport_fog.z), half(20.0)));
    let m_dot = max(dot(-V, L), half(0.0));
    let m2 = m_dot * m_dot;
    let mie = (m2 * m2 * m2) * half(0.25);
    let fog_col = half3(frame.sky_horizon.rgb) + sun_rgb * (mie * half(frame.sun_dir_strength.w * 0.2));
    color = mix(color, fog_col, clamp(fog_t, half(0.0), half(0.92)));
  }
  return vec4f(vec3f(max(color, half3(half(0.0)))), f32(alpha));
}
`;
}
const FLINT_MEGA_RENDER_WGSL = _flintBuildMegaRenderWGSL(false);

// Core-WebGPU 1.0 Megabuffer + Unified GPU Cull + Single-Call drawIndirect Manager.
function createFlintMegaBuffer(device, opts = {}) {
  const reversedZ = Boolean(opts.reversedZ);
  const colorFormat = opts.colorFormat || "rgba16float";
  const depthFormat = opts.depthFormat || "depth32float";
  const supportsSubgroups = opts.useSubgroups !== false && Boolean(device.features?.has?.("subgroups"));
  const supportsF16 = opts.f16 !== false && Boolean(device.features?.has?.("shader-f16"));
  const collectStats = Boolean(opts.collectStats);

  const atlas = createFlintTextureAtlasPacker(device, opts.atlas || {});

  // CPU backing arrays with power-of-2 growth for seamless GPU upload
  let vertCount = 0, vertCap = Math.max(1024, opts.initialVertices || 4096);
  let posCpu = new Float32Array(vertCap * 3);
  let attrCpu = new Uint32Array(vertCap * 4);

  let idxCount = 0, idxCap = Math.max(3072, opts.initialIndices || 16384);
  let idxCpu = new Uint32Array(idxCap);

  let meshletCount = 0, meshletCap = Math.max(64, opts.initialMeshlets || 512);
  let meshletCpuF32 = new Float32Array(meshletCap * 12);
  let meshletCpuU32 = new Uint32Array(meshletCpuF32.buffer);

  let instanceCount = 0, instanceCap = Math.max(64, opts.initialInstances || 256);
  let instanceCpuF32 = new Float32Array(instanceCap * 40);
  let instanceCpuU32 = new Uint32Array(instanceCpuF32.buffer);

  let workItemCount = 0, workItemCap = Math.max(256, opts.initialWorkItems || 1024);
  let workItemCpu = new Uint32Array(workItemCap * 2);

  let matCount = 1, matCap = Math.max(32, opts.initialMaterials || 128);
  let matCpuF32 = new Float32Array(matCap * 28);
  let matCpuU32 = new Uint32Array(matCpuF32.buffer);

  // Initialize default material 0
  function _writeMaterialSlot(slot, m = {}) {
    const o = slot * 28;
    const bc = m.baseColor || [0.85, 0.85, 0.85, 1.0];
    const em = m.emissive || [0, 0, 0];
    const uv = m.uvTransform || [1, 1, 0, 0];
    matCpuF32[o + 0] = bc[0] ?? 0.85;
    matCpuF32[o + 1] = bc[1] ?? 0.85;
    matCpuF32[o + 2] = bc[2] ?? 0.85;
    matCpuF32[o + 3] = bc[3] ?? 1.0;
    matCpuF32[o + 4] = em[0] ?? 0.0;
    matCpuF32[o + 5] = em[1] ?? 0.0;
    matCpuF32[o + 6] = em[2] ?? 0.0;
    matCpuF32[o + 7] = m.roughness ?? 0.5;
    matCpuF32[o + 8] = m.metallic ?? 0.0;
    matCpuF32[o + 9] = m.aoStrength ?? 1.0;
    matCpuF32[o + 10] = m.normalScale ?? 1.0;
    matCpuF32[o + 11] = m.alphaCutoff ?? 0.0;
    matCpuF32[o + 12] = uv[0] ?? 1.0;
    matCpuF32[o + 13] = uv[1] ?? 1.0;
    matCpuF32[o + 14] = uv[2] ?? 0.0;
    matCpuF32[o + 15] = uv[3] ?? 0.0;
    matCpuU32[o + 16] = (m.albedoTex?.layer ?? 0xffffffff) >>> 0;
    matCpuU32[o + 17] = (m.normalTex?.layer ?? 0xffffffff) >>> 0;
    matCpuU32[o + 18] = (m.mrTex?.layer ?? 0xffffffff) >>> 0;
    matCpuU32[o + 19] = (m.emissiveTex?.layer ?? 0xffffffff) >>> 0;
    matCpuU32[o + 20] = (m.albedoTex?.bucket ?? 0) >>> 0;
    matCpuU32[o + 21] = (m.normalTex?.bucket ?? 0) >>> 0;
    matCpuU32[o + 22] = (m.mrTex?.bucket ?? 0) >>> 0;
    matCpuU32[o + 23] = (m.emissiveTex?.bucket ?? 0) >>> 0;
    matCpuF32[o + 24] = m.ior ?? 1.5;
    matCpuF32[o + 25] = m.clearcoat ?? 0.0;
    matCpuF32[o + 26] = m.clearcoatRoughness ?? 0.1;
    matCpuF32[o + 27] = m.specularFactor ?? 1.0;
  }
  _writeMaterialSlot(0, {});

  // GPU Buffers
  const B = GPUBufferUsage;
  let posBuf = device.createBuffer({ label: "flint-mega-pos", size: vertCap * FLINT_MEGA_POS_STRIDE, usage: B.STORAGE | B.VERTEX | B.COPY_DST });
  let attrBuf = device.createBuffer({ label: "flint-mega-attr", size: vertCap * FLINT_MEGA_ATTR_STRIDE, usage: B.STORAGE | B.COPY_DST });
  let idxBuf = device.createBuffer({ label: "flint-mega-idx", size: idxCap * 4, usage: B.STORAGE | B.INDEX | B.COPY_DST });
  let meshletBuf = device.createBuffer({ label: "flint-mega-meshlets", size: meshletCap * FLINT_MEGA_MESHLET_STRIDE, usage: B.STORAGE | B.COPY_DST });
  let instanceBuf = device.createBuffer({ label: "flint-mega-instances", size: instanceCap * FLINT_MEGA_INSTANCE_STRIDE, usage: B.STORAGE | B.COPY_DST });
  let workItemBuf = device.createBuffer({ label: "flint-mega-workitems", size: workItemCap * 8, usage: B.STORAGE | B.COPY_DST });
  let visMeshletBuf = device.createBuffer({ label: "flint-mega-vis", size: workItemCap * 8, usage: B.STORAGE | B.COPY_SRC });
  let occCandidateBuf = device.createBuffer({ label: "flint-mega-occ", size: workItemCap * 8, usage: B.STORAGE | B.COPY_SRC });
  let matBuf = device.createBuffer({ label: "flint-mega-materials", size: matCap * FLINT_MEGA_MATERIAL_STRIDE, usage: B.STORAGE | B.COPY_DST });

  const indirectArgsBuf = device.createBuffer({
    label: "flint-mega-indirect-args",
    size: 16,
    usage: B.STORAGE | B.INDIRECT | B.COPY_DST | B.COPY_SRC,
  });
  const cullStatsBuf = device.createBuffer({
    label: "flint-mega-cull-stats",
    size: 48,
    usage: B.STORAGE | B.COPY_DST | B.COPY_SRC,
  });
  const phase2DispatchBuf = device.createBuffer({
    label: "flint-mega-p2-dispatch",
    size: 16,
    usage: B.INDIRECT | B.COPY_DST,
  });
  const cameraBuf = device.createBuffer({
    label: "flint-mega-camera",
    size: 448, // Binary-compatible with FlintFrameUniforms (108 floats = 432B <= 448B)
    usage: B.UNIFORM | B.COPY_DST,
  });
  // 2*64 + 4*16 + 6*16 + 2*16 + 12*16 = 512 bytes (128 u32s)
  // Separate uniform buffers for P1, P2, and Shadow so all 3 run hazard-free in ONE command encoder!
  const CULL_UNIFORM_BYTES = 512;
  const cullUniformBufP1 = device.createBuffer({
    label: "flint-mega-cull-uniform-p1",
    size: CULL_UNIFORM_BYTES,
    usage: B.UNIFORM | B.COPY_DST,
  });
  const cullUniformBufP2 = device.createBuffer({
    label: "flint-mega-cull-uniform-p2",
    size: CULL_UNIFORM_BYTES,
    usage: B.UNIFORM | B.COPY_DST,
  });
  const cullUniformBufShadow = device.createBuffer({
    label: "flint-mega-cull-uniform-shadow",
    size: CULL_UNIFORM_BYTES,
    usage: B.UNIFORM | B.COPY_DST,
  });
  const dummyHiZBuf = device.createBuffer({
    label: "flint-mega-dummy-hiz",
    size: 16,
    usage: B.STORAGE | B.COPY_DST,
  });

  // Pipelines
  const cullModule = device.createShaderModule({
    label: supportsSubgroups ? "flint-mega-cull-subgroups" : "flint-mega-cull",
    code: _flintBuildMegaCullWGSL(supportsSubgroups),
  });
  const cullBgl = device.createBindGroupLayout({
    label: "flint-mega-cull-bgl",
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
    ],
  });
  const cullLayout = device.createPipelineLayout({ bindGroupLayouts: [cullBgl] });
  const resetCullPipeline = device.createComputePipeline({
    label: "flint-mega-reset-cull",
    layout: cullLayout,
    compute: { module: cullModule, entryPoint: "resetCull" },
  });
  const preparePhase2Pipeline = device.createComputePipeline({
    label: "flint-mega-prepare-p2",
    layout: cullLayout,
    compute: { module: cullModule, entryPoint: "preparePhase2" },
  });
  const cullPipeline = device.createComputePipeline({
    label: "flint-mega-cull",
    layout: cullLayout,
    compute: {
      module: cullModule,
      entryPoint: "cullMeshlets",
      constants: { COLLECT_STATS: collectStats ? 1 : 0 },
    },
  });

  // 1-Draw Megabuffer Shadow Depth Pipeline (depth16unorm, back-face culled)
  const shadowBgl = device.createBindGroupLayout({
    label: "flint-mega-shadow-bgl",
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 5, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
    ],
  });
  const shadowModule = device.createShaderModule({
    label: "flint-mega-shadow",
    code: FLINT_MEGA_SHADOW_WGSL,
  });
  const shadowPipeline = device.createRenderPipeline({
    label: "flint-mega-shadow-pipeline",
    layout: device.createPipelineLayout({ bindGroupLayouts: [shadowBgl] }),
    vertex: { module: shadowModule, entryPoint: "vs_mega_shadow" },
    primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
    depthStencil: { format: "depth16unorm", depthWriteEnabled: true, depthCompare: "less" },
  });

  const renderModule = device.createShaderModule({
    label: supportsF16 ? "flint-mega-render-f16" : "flint-mega-render",
    code: _flintBuildMegaRenderWGSL(supportsF16),
  });
  const group0Bgl = device.createBindGroupLayout({
    label: "flint-mega-group0-bgl",
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: "2d-array" } },
      { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: "2d-array" } },
      { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: "2d-array" } },
      { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
    ],
  });
  const group1Bgl = device.createBindGroupLayout({
    label: "flint-mega-group1-bgl",
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 5, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
    ],
  });
  const renderPipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [group0Bgl, group1Bgl] });

  const renderPipelines = new Map();
  function _getRenderPipeline(cFmt, dFmt, depthCompare, depthWrite) {
    const key = `${cFmt}|${dFmt}|${depthCompare}|${depthWrite ? 1 : 0}`;
    let p = renderPipelines.get(key);
    if (!p) {
      p = device.createRenderPipeline({
        label: `flint-mega-pull-${key}`,
        layout: renderPipelineLayout,
        vertex: { module: renderModule, entryPoint: "vs_pull" },
        fragment: {
          module: renderModule,
          entryPoint: "fs_pull",
          targets: [{ format: cFmt }],
        },
        primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
        depthStencil: {
          format: dFmt,
          depthWriteEnabled: depthWrite,
          depthCompare,
        },
      });
      renderPipelines.set(key, p);
    }
    return p;
  }

  let geometryVersion = 1;
  let dirtyVerts = false, dirtyIdx = false, dirtyMeshlets = false;
  let dirtyInstances = false, dirtyWorkItems = false, dirtyMaterials = true;
  let totalTriangles = 0;

  const cullBgCache = new Map();
  let cachedShadowBg = null, cachedShadowFrameBuf = null, cachedShadowGeomVer = 0;
  let cachedGroup0 = null, cachedGroup0AtlasVer = 0, cachedGroup0GeomVer = 0;
  let cachedGroup1 = null, cachedGroup1GeomVer = 0;
  const cachedBundles = new Map(); // key -> { ver, atlasVer, bundle }

  function _invalidateBundles() {
    geometryVersion++;
    cullBgCache.clear();
    cachedShadowBg = null;
    cachedBundles.clear();
  }

  function _ensureVertCap(needed) {
    if (needed <= vertCap) return;
    let next = vertCap;
    while (next < needed) next *= 2;
    const nPos = new Float32Array(next * 3); nPos.set(posCpu); posCpu = nPos;
    const nAttr = new Uint32Array(next * 4); nAttr.set(attrCpu); attrCpu = nAttr;
    posBuf.destroy(); attrBuf.destroy();
    posBuf = device.createBuffer({ label: "flint-mega-pos", size: next * FLINT_MEGA_POS_STRIDE, usage: B.STORAGE | B.VERTEX | B.COPY_DST });
    attrBuf = device.createBuffer({ label: "flint-mega-attr", size: next * FLINT_MEGA_ATTR_STRIDE, usage: B.STORAGE | B.COPY_DST });
    vertCap = next;
    _invalidateBundles();
  }

  function _ensureIdxCap(needed) {
    if (needed <= idxCap) return;
    let next = idxCap;
    while (next < needed) next *= 2;
    const nIdx = new Uint32Array(next); nIdx.set(idxCpu); idxCpu = nIdx;
    idxBuf.destroy();
    idxBuf = device.createBuffer({ label: "flint-mega-idx", size: next * 4, usage: B.STORAGE | B.INDEX | B.COPY_DST });
    idxCap = next;
    _invalidateBundles();
  }

  function _ensureMeshletCap(needed) {
    if (needed <= meshletCap) return;
    let next = meshletCap;
    while (next < needed) next *= 2;
    const nF = new Float32Array(next * 12); nF.set(meshletCpuF32);
    meshletCpuF32 = nF; meshletCpuU32 = new Uint32Array(nF.buffer);
    meshletBuf.destroy();
    meshletBuf = device.createBuffer({ label: "flint-mega-meshlets", size: next * FLINT_MEGA_MESHLET_STRIDE, usage: B.STORAGE | B.COPY_DST });
    meshletCap = next;
    _invalidateBundles();
  }

  function _ensureInstanceCap(needed) {
    if (needed <= instanceCap) return;
    let next = instanceCap;
    while (next < needed) next *= 2;
    const nF = new Float32Array(next * 40); nF.set(instanceCpuF32);
    instanceCpuF32 = nF; instanceCpuU32 = new Uint32Array(nF.buffer);
    instanceBuf.destroy();
    instanceBuf = device.createBuffer({ label: "flint-mega-instances", size: next * FLINT_MEGA_INSTANCE_STRIDE, usage: B.STORAGE | B.COPY_DST });
    instanceCap = next;
    _invalidateBundles();
  }

  function _ensureWorkItemCap(needed) {
    if (needed <= workItemCap) return;
    let next = workItemCap;
    while (next < needed) next *= 2;
    const nW = new Uint32Array(next * 2); nW.set(workItemCpu); workItemCpu = nW;
    workItemBuf.destroy(); visMeshletBuf.destroy(); occCandidateBuf.destroy();
    workItemBuf = device.createBuffer({ label: "flint-mega-workitems", size: next * 8, usage: B.STORAGE | B.COPY_DST });
    visMeshletBuf = device.createBuffer({ label: "flint-mega-vis", size: next * 8, usage: B.STORAGE | B.COPY_SRC });
    occCandidateBuf = device.createBuffer({ label: "flint-mega-occ", size: next * 8, usage: B.STORAGE | B.COPY_SRC });
    workItemCap = next;
    _invalidateBundles();
  }

  function _ensureMaterialCap(needed) {
    if (needed <= matCap) return;
    let next = matCap;
    while (next < needed) next *= 2;
    const nF = new Float32Array(next * 28); nF.set(matCpuF32);
    matCpuF32 = nF; matCpuU32 = new Uint32Array(nF.buffer);
    matBuf.destroy();
    matBuf = device.createBuffer({ label: "flint-mega-materials", size: next * FLINT_MEGA_MATERIAL_STRIDE, usage: B.STORAGE | B.COPY_DST });
    matCap = next;
    _invalidateBundles();
  }

  // Add a mesh into the Megabuffer: runs 64-tri Morton spatial meshlet builder and packs 12 B/v + 16 B/v.
  function addMesh(mesh, meshOpts = {}) {
    const src = mesh?.source || mesh;
    const positions = src?.positions;
    const indices = src?.indices;
    if (!positions || !indices || positions.length % 3 !== 0 || indices.length % 3 !== 0) {
      throw RangeError("addMesh requires valid xyz positions and triangle indices");
    }
    const buildFn = typeof flintBuildMeshlets64 === "function" ? flintBuildMeshlets64 : null;
    if (!buildFn) throw Error("flintBuildMeshlets64 is required (load sketch_meshlets.js first)");

    const vCount = (positions.length / 3) | 0;
    const vBase = vertCount;
    const iBase = idxCount;
    const mBase = meshletCount;

    const built = buildFn(src, {
      maxTriangles: 64,
      sortMorton: meshOpts.sortMorton !== false,
      vertexBase: vBase,
      flags: meshOpts.doubleSided ? 1 : 0,
      doubleSided: Boolean(meshOpts.doubleSided),
    });
    if (!built) throw Error("Failed to build 64-tri Morton meshlets");

    _ensureVertCap(vBase + vCount);
    _ensureIdxCap(iBase + built.sortedIndices.length);
    _ensureMeshletCap(mBase + built.meshletCount);

    // Pack 12 B/v positions
    posCpu.set(positions, vBase * 3);

    // Pack 16 B/v attributes (snorm16x2 oct-normal + f16x2 uv0 + u8x4 color + f16x2 uv1)
    const normals = src.normals || null;
    const uvs = src.uvs || src.uv0 || null;
    const uv1s = src.uv1 || null;
    const colors = src.colors || null;
    for (let v = 0; v < vCount; v++) {
      const aOff = (vBase + v) * 4;
      const nx = normals ? normals[v * 3] : 0;
      const ny = normals ? normals[v * 3 + 1] : 1;
      const nz = normals ? normals[v * 3 + 2] : 0;
      attrCpu[aOff + 0] = flintPackOctNormal(nx, ny, nz);
      const u0 = uvs ? uvs[v * 2] : 0;
      const v0 = uvs ? uvs[v * 2 + 1] : 0;
      attrCpu[aOff + 1] = flintPackHalf2(u0, v0);
      if (colors) {
        const cStride = colors.length === vCount * 4 ? 4 : 3;
        const cr = colors[v * cStride];
        const cg = colors[v * cStride + 1];
        const cb = colors[v * cStride + 2];
        const ca = cStride === 4 ? colors[v * 4 + 3] : 1.0;
        attrCpu[aOff + 2] = flintPackRgba8(cr, cg, cb, ca);
      } else {
        attrCpu[aOff + 2] = 0xffffffff;
      }
      const u1 = uv1s ? uv1s[v * 2] : 0;
      const v1 = uv1s ? uv1s[v * 2 + 1] : 0;
      attrCpu[aOff + 3] = flintPackHalf2(u1, v1);
    }

    // Pack Morton-sorted indices
    idxCpu.set(built.sortedIndices, iBase);

    // Pack 48 B/meshlet descriptors (rebase indexOffset by iBase)
    for (let m = 0; m < built.meshletCount; m++) {
      const sOff = m * 12;
      const dOff = (mBase + m) * 12;
      for (let k = 0; k < 8; k++) meshletCpuF32[dOff + k] = built.descriptors[sOff + k];
      meshletCpuU32[dOff + 8] = (built.descriptorU32[sOff + 8] + iBase) >>> 0;
      meshletCpuU32[dOff + 9] = built.descriptorU32[sOff + 9];
      meshletCpuU32[dOff + 10] = vBase >>> 0;
      meshletCpuU32[dOff + 11] = built.descriptorU32[sOff + 11];
    }

    vertCount += vCount;
    idxCount += built.sortedIndices.length;
    meshletCount += built.meshletCount;
    dirtyVerts = dirtyIdx = dirtyMeshlets = true;

    return {
      vertexBase: vBase,
      vertexCount: vCount,
      indexBase: iBase,
      indexCount: built.sortedIndices.length,
      meshletOffset: mBase,
      meshletCount: built.meshletCount,
      triangleCount: built.triangleCount,
      bounds: built.bounds,
    };
  }

  function addMaterial(matDesc = {}) {
    const id = matCount++;
    _ensureMaterialCap(matCount);
    _writeMaterialSlot(id, matDesc);
    dirtyMaterials = true;
    return id;
  }

  function setMaterial(id, matDesc = {}) {
    if (id < 0 || id >= matCount) throw RangeError("Invalid material id");
    _writeMaterialSlot(id, matDesc);
    dirtyMaterials = true;
  }

  function addInstance({ mesh, model, prevModel = null, materialId = 0, flags = 0 }) {
    if (!mesh || !Number.isInteger(mesh.meshletOffset)) throw RangeError("Invalid mesh handle");
    const id = instanceCount++;
    _ensureInstanceCap(instanceCount);
    _ensureWorkItemCap(workItemCount + mesh.meshletCount);

    const o = id * 40;
    instanceCpuF32.set(model, o);
    instanceCpuF32.set(prevModel || model, o + 16);
    instanceCpuU32[o + 32] = mesh.meshletOffset >>> 0;
    instanceCpuU32[o + 33] = mesh.meshletCount >>> 0;
    instanceCpuU32[o + 34] = materialId >>> 0;
    instanceCpuU32[o + 35] = flags >>> 0;
    const sx2 = model[0] * model[0] + model[1] * model[1] + model[2] * model[2];
    const sy2 = model[4] * model[4] + model[5] * model[5] + model[6] * model[6];
    const sz2 = model[8] * model[8] + model[9] * model[9] + model[10] * model[10];
    instanceCpuF32[o + 36] = sx2 > 1e-12 ? 1.0 / sx2 : 1.0;
    instanceCpuF32[o + 37] = sy2 > 1e-12 ? 1.0 / sy2 : 1.0;
    instanceCpuF32[o + 38] = sz2 > 1e-12 ? 1.0 / sz2 : 1.0;
    instanceCpuF32[o + 39] = Math.sqrt(Math.max(sx2, sy2, sz2));

    for (let m = 0; m < mesh.meshletCount; m++) {
      const wOff = (workItemCount + m) * 2;
      workItemCpu[wOff] = (mesh.meshletOffset + m) >>> 0;
      workItemCpu[wOff + 1] = id >>> 0;
    }
    workItemCount += mesh.meshletCount;
    totalTriangles += mesh.triangleCount;
    dirtyInstances = dirtyWorkItems = true;
    return id;
  }

  function updateInstanceTransform(id, model) {
    if (id < 0 || id >= instanceCount) throw RangeError("Invalid instance id");
    const o = id * 40;
    // Shift current model -> prevModel for prev-frame Hi-Z reprojection!
    for (let k = 0; k < 16; k++) instanceCpuF32[o + 16 + k] = instanceCpuF32[o + k];
    instanceCpuF32.set(model, o);
    const sx2 = model[0] * model[0] + model[1] * model[1] + model[2] * model[2];
    const sy2 = model[4] * model[4] + model[5] * model[5] + model[6] * model[6];
    const sz2 = model[8] * model[8] + model[9] * model[9] + model[10] * model[10];
    instanceCpuF32[o + 36] = sx2 > 1e-12 ? 1.0 / sx2 : 1.0;
    instanceCpuF32[o + 37] = sy2 > 1e-12 ? 1.0 / sy2 : 1.0;
    instanceCpuF32[o + 38] = sz2 > 1e-12 ? 1.0 / sz2 : 1.0;
    instanceCpuF32[o + 39] = Math.sqrt(Math.max(sx2, sy2, sz2));
    dirtyInstances = true;
  }

  function flush() {
    if (dirtyVerts && vertCount > 0) {
      device.queue.writeBuffer(posBuf, 0, posCpu, 0, vertCount * 3);
      device.queue.writeBuffer(attrBuf, 0, attrCpu, 0, vertCount * 4);
      dirtyVerts = false;
    }
    if (dirtyIdx && idxCount > 0) {
      device.queue.writeBuffer(idxBuf, 0, idxCpu, 0, idxCount);
      dirtyIdx = false;
    }
    if (dirtyMeshlets && meshletCount > 0) {
      device.queue.writeBuffer(meshletBuf, 0, meshletCpuF32, 0, meshletCount * 12);
      dirtyMeshlets = false;
    }
    if (dirtyInstances && instanceCount > 0) {
      device.queue.writeBuffer(instanceBuf, 0, instanceCpuF32, 0, instanceCount * 40);
      dirtyInstances = false;
    }
    if (dirtyWorkItems && workItemCount > 0) {
      device.queue.writeBuffer(workItemBuf, 0, workItemCpu, 0, workItemCount * 2);
      dirtyWorkItems = false;
    }
    if (dirtyMaterials && matCount > 0) {
      device.queue.writeBuffer(matBuf, 0, matCpuF32, 0, matCount * 28);
      dirtyMaterials = false;
    }
  }

  const camScratch = new Float32Array(108); // FlintFrameUniforms layout (432B <= 448B)
  const cullScratchF32 = new Float32Array(128);
  const cullScratchU32 = new Uint32Array(cullScratchF32.buffer);
  const frustumScratch = new Float32Array(24);
  let hasCameraHistory = false;
  const currVpSaved = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  const prevVpSaved = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  const currCamPosSaved = new Float32Array([0, 0, 5]);
  const prevCamPosSaved = new Float32Array([0, 0, 5]);

  function updateCamera({
    vp,
    viewProj = null,
    prevVp = null,
    lightVp = null,
    lightViewProj = null,
    cameraPos = [0, 0, 5],
    prevCameraPos = null,
    width = 1280,
    height = 720,
    time = 0,
    sunDir = [0.5, 0.8, 0.4],
    sunColor = [1.0, 1.0, 1.0],
    sunIntensity = 2.8,
    envStrength = 0.85,
    skyZenith = [0.18, 0.42, 0.82],
    skyHorizon = [0.68, 0.78, 0.9],
    fogDensity = 0.0,
  }) {
    const activeVp = vp || viewProj;
    const activeLightVp = lightVp || lightViewProj || activeVp;
    if (prevVp) {
      prevVpSaved.set(prevVp);
    } else if (hasCameraHistory) {
      prevVpSaved.set(currVpSaved);
    } else if (activeVp) {
      prevVpSaved.set(activeVp);
    }
    if (prevCameraPos) {
      prevCamPosSaved[0] = prevCameraPos[0]; prevCamPosSaved[1] = prevCameraPos[1]; prevCamPosSaved[2] = prevCameraPos[2];
    } else if (hasCameraHistory) {
      prevCamPosSaved.set(currCamPosSaved);
    } else {
      prevCamPosSaved[0] = cameraPos[0]; prevCamPosSaved[1] = cameraPos[1]; prevCamPosSaved[2] = cameraPos[2];
    }
    if (activeVp) currVpSaved.set(activeVp);
    currCamPosSaved[0] = cameraPos[0]; currCamPosSaved[1] = cameraPos[1]; currCamPosSaved[2] = cameraPos[2];
    hasCameraHistory = true;

    const sLen = Math.hypot(sunDir[0], sunDir[1], sunDir[2]) || 1.0;
    camScratch.fill(0);
    if (activeVp) camScratch.set(activeVp, 0);
    if (activeLightVp) {
      camScratch.set(activeLightVp, 16);
    } else {
      camScratch[16] = 1; camScratch[21] = 1; camScratch[26] = 1; camScratch[31] = 1;
    }
    // eye_time
    camScratch[32] = cameraPos[0]; camScratch[33] = cameraPos[1]; camScratch[34] = cameraPos[2]; camScratch[35] = time;
    // sun_dir_strength
    camScratch[36] = sunDir[0] / sLen; camScratch[37] = sunDir[1] / sLen; camScratch[38] = sunDir[2] / sLen; camScratch[39] = sunIntensity;
    // sun_color_env
    camScratch[40] = sunColor[0]; camScratch[41] = sunColor[1]; camScratch[42] = sunColor[2]; camScratch[43] = envStrength;
    // sky_zenith + lightCount(0)
    camScratch[44] = skyZenith[0]; camScratch[45] = skyZenith[1]; camScratch[46] = skyZenith[2]; camScratch[47] = 0;
    // sky_horizon + exposure(1)
    camScratch[48] = skyHorizon[0]; camScratch[49] = skyHorizon[1]; camScratch[50] = skyHorizon[2]; camScratch[51] = 1.0;
    // viewport_fog
    camScratch[52] = 1 / width; camScratch[53] = 1 / height; camScratch[54] = fogDensity; camScratch[55] = 0.0;
    device.queue.writeBuffer(cameraBuf, 0, camScratch);
  }

  function _getCullBindGroup(uniformBuf, hizBuf) {
    const activeHiZ = hizBuf || dummyHiZBuf;
    const key = uniformBuf === cullUniformBufP1 ? 0 : (uniformBuf === cullUniformBufP2 ? 1 : 2);
    let cached = cullBgCache.get(key);
    if (!cached || cached.hiz !== activeHiZ || cached.ver !== geometryVersion) {
      const bg = device.createBindGroup({
        label: `flint-mega-cull-bg-${key}`,
        layout: cullBgl,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf } },
          { binding: 1, resource: { buffer: workItemBuf } },
          { binding: 2, resource: { buffer: meshletBuf } },
          { binding: 3, resource: { buffer: instanceBuf } },
          { binding: 4, resource: { buffer: activeHiZ } },
          { binding: 5, resource: { buffer: visMeshletBuf } },
          { binding: 6, resource: { buffer: occCandidateBuf } },
          { binding: 7, resource: { buffer: indirectArgsBuf } },
          { binding: 8, resource: { buffer: cullStatsBuf } },
        ],
      });
      cached = { bg, hiz: activeHiZ, ver: geometryVersion };
      cullBgCache.set(key, cached);
    }
    return cached.bg;
  }

  function _getShadowBindGroup(frameBuf) {
    const fb = frameBuf || cameraBuf;
    if (!cachedShadowBg || cachedShadowFrameBuf !== fb || cachedShadowGeomVer !== geometryVersion) {
      cachedShadowBg = device.createBindGroup({
        label: "flint-mega-shadow-bg",
        layout: shadowBgl,
        entries: [
          { binding: 0, resource: { buffer: fb } },
          { binding: 1, resource: { buffer: posBuf } },
          { binding: 2, resource: { buffer: idxBuf } },
          { binding: 3, resource: { buffer: meshletBuf } },
          { binding: 4, resource: { buffer: instanceBuf } },
          { binding: 5, resource: { buffer: visMeshletBuf } },
        ],
      });
      cachedShadowFrameBuf = fb;
      cachedShadowGeomVer = geometryVersion;
    }
    return cachedShadowBg;
  }

  function _getRenderBindGroups() {
    if (!cachedGroup0 || cachedGroup0AtlasVer !== atlas.version || cachedGroup0GeomVer !== geometryVersion) {
      const views = atlas.getViews();
      cachedGroup0 = device.createBindGroup({
        label: "flint-mega-group0",
        layout: group0Bgl,
        entries: [
          { binding: 0, resource: { buffer: cameraBuf } },
          { binding: 1, resource: { buffer: matBuf } },
          { binding: 2, resource: views[0] },
          { binding: 3, resource: views[1] },
          { binding: 4, resource: views[2] },
          { binding: 5, resource: atlas.sampler },
        ],
      });
      cachedGroup0AtlasVer = atlas.version;
      cachedGroup0GeomVer = geometryVersion;
    }
    if (!cachedGroup1 || cachedGroup1GeomVer !== geometryVersion) {
      cachedGroup1 = device.createBindGroup({
        label: "flint-mega-group1",
        layout: group1Bgl,
        entries: [
          { binding: 0, resource: { buffer: posBuf } },
          { binding: 1, resource: { buffer: attrBuf } },
          { binding: 2, resource: { buffer: idxBuf } },
          { binding: 3, resource: { buffer: meshletBuf } },
          { binding: 4, resource: { buffer: instanceBuf } },
          { binding: 5, resource: { buffer: visMeshletBuf } },
        ],
      });
      cachedGroup1GeomVer = geometryVersion;
    }
    return [cachedGroup0, cachedGroup1];
  }

  function _writeCullUniform(targetBuf, {
    vp, prevVp, cameraPos, prevCameraPos, width, height, hizRes, hizActive, flags, count,
  }) {
    const usePrevVp = prevVp || (hasCameraHistory ? prevVpSaved : vp);
    const usePrevCam = prevCameraPos || (hasCameraHistory ? prevCamPosSaved : cameraPos);
    const sx = Math.hypot(vp[0], vp[4], vp[8]);
    const sy = Math.hypot(vp[1], vp[5], vp[9]);
    const psx = Math.hypot(usePrevVp[0], usePrevVp[4], usePrevVp[8]);
    const psy = Math.hypot(usePrevVp[1], usePrevVp[5], usePrevVp[9]);
    const focalPx = 0.5 * Math.max(sx * width, sy * height);
    _flintExtractFrustumPlanes(vp, frustumScratch);

    cullScratchF32.fill(0);
    cullScratchF32.set(vp, 0);
    cullScratchF32.set(usePrevVp, 16);
    cullScratchF32[32] = cameraPos[0];
    cullScratchF32[33] = cameraPos[1];
    cullScratchF32[34] = cameraPos[2];
    cullScratchF32[35] = focalPx;
    cullScratchF32[36] = usePrevCam[0];
    cullScratchF32[37] = usePrevCam[1];
    cullScratchF32[38] = usePrevCam[2];
    cullScratchF32[39] = 0;
    cullScratchF32[40] = sx;
    cullScratchF32[41] = sy;
    cullScratchF32[42] = psx;
    cullScratchF32[43] = psy;
    cullScratchF32[44] = width;
    cullScratchF32[45] = height;
    cullScratchF32[46] = 1 / width;
    cullScratchF32[47] = 1 / height;
    cullScratchF32.set(frustumScratch, 48);
    cullScratchU32[72] = count >>> 0;
    cullScratchU32[73] = flags >>> 0;
    cullScratchU32[74] = hizActive ? (hizRes.layout.maxMip >>> 0) : 0;
    cullScratchU32[75] = hizActive ? (hizRes.layout.width >>> 0) : 1;
    cullScratchU32[76] = hizActive ? (hizRes.layout.height >>> 0) : 1;
    if (hizActive) {
      for (let m = 0; m < 16; m++) {
        cullScratchU32[80 + m] = hizRes.layout.mipOffsets[m];
        cullScratchU32[96 + m] = hizRes.layout.mipWidths[m];
        cullScratchU32[112 + m] = hizRes.layout.mipHeights[m];
      }
    }
    device.queue.writeBuffer(targetBuf, 0, cullScratchU32);
  }

  // Encode Unified GPU Meshlet Cull pass (reset + 64-thread/WG cull + compacted indirectArgs).
  function encodeCull(encoder, {
    vp,
    prevVp = null,
    cameraPos = [0, 0, 5],
    prevCameraPos = null,
    width = 1280,
    height = 720,
    hiz = null,
    enableConeCull = true,
    enableSubpixelCull = true,
    enableHiZ = true,
    phase = 1,
    overrideCount = 0,
    indirectPhase2 = false,
  }) {
    flush();
    const isP2 = phase === 2;
    const count = isP2 ? overrideCount : workItemCount;
    if (!isP2 && count <= 0) return false;
    if (isP2 && !indirectPhase2 && count <= 0) return false;

    const hizRes = hiz?.getResources?.() || null;
    const hizActive = Boolean(enableHiZ && hizRes?.valid && hizRes.pyramidBuffer && hizRes.layout);
    const flags =
      (reversedZ ? 1 : 0) |
      (hizActive ? 2 : 0) |
      (enableConeCull ? 4 : 0) |
      (enableSubpixelCull ? 8 : 0) |
      (isP2 ? 16 : 0);

    const targetBuf = isP2 ? cullUniformBufP2 : cullUniformBufP1;
    _writeCullUniform(targetBuf, {
      vp, prevVp, cameraPos, prevCameraPos, width, height, hizRes, hizActive, flags,
      count: isP2 && indirectPhase2 ? 0 : count,
    });

    const bg = _getCullBindGroup(targetBuf, hizActive ? hizRes.pyramidBuffer : null);
    if (isP2 && indirectPhase2) {
      const prepPass = encoder.beginComputePass({ label: "megaPrepP2" });
      prepPass.setPipeline(preparePhase2Pipeline);
      prepPass.setBindGroup(0, bg);
      prepPass.dispatchWorkgroups(1);
      prepPass.end();
      encoder.copyBufferToBuffer(cullStatsBuf, 24, phase2DispatchBuf, 0, 12);
      const pass = encoder.beginComputePass({ label: "megaCullP2" });
      pass.setPipeline(cullPipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroupsIndirect(phase2DispatchBuf, 0);
      pass.end();
      return true;
    }
    const pass = encoder.beginComputePass({ label: isP2 ? "megaCullP2" : "megaCullP1" });
    if (!isP2) {
      pass.setPipeline(resetCullPipeline);
      pass.setBindGroup(0, bg);
      pass.dispatchWorkgroups(1);
    }
    pass.setPipeline(cullPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(count / 64));
    pass.end();
    return true;
  }

  // 1-Draw Megabuffer Shadow Cull (6-plane ortho frustum + ortho normal-cone cull -> 1 drawIndirect)
  function encodeShadowCull(encoder, { lightViewProj, sunDir, width = 1024, height = 1024, enableConeCull = true }) {
    flush();
    if (workItemCount <= 0) return false;
    const flags = (enableConeCull ? 4 : 0) | 32; // bit 5 = isOrtho
    _writeCullUniform(cullUniformBufShadow, {
      vp: lightViewProj,
      prevVp: lightViewProj,
      cameraPos: sunDir,
      prevCameraPos: sunDir,
      width,
      height,
      hizRes: null,
      hizActive: false,
      flags,
      count: workItemCount,
    });
    const bg = _getCullBindGroup(cullUniformBufShadow, null);
    const pass = encoder.beginComputePass({ label: "shadowCull" });
    pass.setPipeline(resetCullPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(1);
    pass.setPipeline(cullPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(workItemCount / 64));
    pass.end();
    return true;
  }

  function drawShadow(shadowPass, frameBuf = null) {
    if (workItemCount <= 0) return;
    flush();
    shadowPass.setPipeline(shadowPipeline);
    shadowPass.setBindGroup(0, _getShadowBindGroup(frameBuf));
    shadowPass.drawIndirect(indirectArgsBuf, 0);
  }

  // Record 100% camera-invariant GPURenderBundle (or execute directly) -> 1 drawIndirect call!
  function draw(renderPass, drawOpts = {}) {
    if (workItemCount <= 0) return;
    flush();
    const cFmt = drawOpts.colorFormat || colorFormat;
    const dFmt = drawOpts.depthFormat || depthFormat;
    const depthCompare = drawOpts.depthCompare || (reversedZ ? "greater" : "less");
    const depthWrite = drawOpts.depthWriteEnabled !== undefined ? Boolean(drawOpts.depthWriteEnabled) : true;
    const useBundle = drawOpts.useBundle !== false &&
      typeof device.createRenderBundleEncoder === "function" &&
      typeof renderPass.executeBundles === "function";

    const pipeline = _getRenderPipeline(cFmt, dFmt, depthCompare, depthWrite);
    const [g0, g1] = _getRenderBindGroups();

    if (!useBundle) {
      renderPass.setPipeline(pipeline);
      renderPass.setBindGroup(0, g0);
      renderPass.setBindGroup(1, g1);
      renderPass.drawIndirect(indirectArgsBuf, 0);
      return;
    }

    const bKey = `${cFmt}|${dFmt}|${depthCompare}|${depthWrite ? 1 : 0}`;
    let entry = cachedBundles.get(bKey);
    if (!entry || entry.ver !== geometryVersion || entry.atlasVer !== atlas.version) {
      const enc = device.createRenderBundleEncoder({
        label: `flint-mega-bundle-${bKey}`,
        colorFormats: [cFmt],
        depthStencilFormat: dFmt,
      });
      enc.setPipeline(pipeline);
      enc.setBindGroup(0, g0);
      enc.setBindGroup(1, g1);
      enc.drawIndirect(indirectArgsBuf, 0);
      entry = { ver: geometryVersion, atlasVer: atlas.version, bundle: enc.finish() };
      cachedBundles.set(bKey, entry);
    }
    renderPass.executeBundles([entry.bundle]);
  }

  async function readCullStats() {
    const readArgs = device.createBuffer({ size: 16, usage: B.COPY_DST | B.MAP_READ });
    const readStats = device.createBuffer({ size: 48, usage: B.COPY_DST | B.MAP_READ });
    try {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(indirectArgsBuf, 0, readArgs, 0, 16);
      enc.copyBufferToBuffer(cullStatsBuf, 0, readStats, 0, 48);
      device.queue.submit([enc.finish()]);
      await Promise.all([readArgs.mapAsync(GPUMapMode.READ), readStats.mapAsync(GPUMapMode.READ)]);
      const a = new Uint32Array(readArgs.getMappedRange());
      const s = new Uint32Array(readStats.getMappedRange());
      return {
        vertexCount: a[0],
        instanceCount: a[1],
        firstInstance: a[3],
        visibleMeshlets: collectStats ? s[0] : (s[9] + a[1]),
        occludedCandidates: s[1],
        frustumCulled: s[2],
        coneCulled: s[3],
        subpixelCulled: s[4],
        hizCulled: s[5],
        phase1VisCount: s[9],
        totalWorkItems: workItemCount,
      };
    } finally {
      readArgs.destroy();
      readStats.destroy();
    }
  }

  function getGpuResources() {
    flush();
    return {
      posBuf,
      attrBuf,
      idxBuf,
      meshletBuf,
      instanceBuf,
      workItemBuf,
      visMeshletBuf,
      occCandidateBuf,
      matBuf,
      indirectArgsBuf,
      cullStatsBuf,
      cameraBuf,
      atlas,
      reversedZ,
      geometryVersion,
      atlasVersion: atlas.version,
      vertCount,
      idxCount,
      meshletCount,
      instanceCount,
      workItemCount,
      totalTriangles,
    };
  }

  function destroy() {
    posBuf.destroy();
    attrBuf.destroy();
    idxBuf.destroy();
    meshletBuf.destroy();
    instanceBuf.destroy();
    workItemBuf.destroy();
    visMeshletBuf.destroy();
    occCandidateBuf.destroy();
    matBuf.destroy();
    indirectArgsBuf.destroy();
    cullStatsBuf.destroy();
    phase2DispatchBuf.destroy();
    cameraBuf.destroy();
    cullUniformBufP1.destroy();
    cullUniformBufP2.destroy();
    cullUniformBufShadow.destroy();
    dummyHiZBuf.destroy();
    atlas.destroy();
    cullBgCache.clear();
    cachedBundles.clear();
  }

  return {
    addMesh,
    addMaterial,
    setMaterial,
    addInstance,
    updateInstanceTransform,
    packTexture: atlas.packTexture,
    flush,
    updateCamera,
    encodeCull,
    encodeShadowCull,
    drawShadow,
    draw,
    readCullStats,
    getGpuResources,
    atlas,
    get totalTriangles() { return totalTriangles; },
    get meshletCount() { return meshletCount; },
    get instanceCount() { return instanceCount; },
    get workItemCount() { return workItemCount; },
    get geometryVersion() { return geometryVersion; },
    supportsSubgroups,
    reversedZ,
    destroy,
  };
}

if (typeof globalThis !== "undefined") {
  globalThis.flintFloat32ToFloat16 = flintFloat32ToFloat16;
  globalThis.flintPackHalf2 = flintPackHalf2;
  globalThis.flintPackOctNormal = flintPackOctNormal;
  globalThis.flintPackRgba8 = flintPackRgba8;
  globalThis.createFlintTextureAtlasPacker = createFlintTextureAtlasPacker;
  globalThis.createFlintMegaBuffer = createFlintMegaBuffer;
}
if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    FLINT_MEGA_POS_STRIDE,
    FLINT_MEGA_ATTR_STRIDE,
    FLINT_MEGA_MESHLET_STRIDE,
    FLINT_MEGA_INSTANCE_STRIDE,
    FLINT_MEGA_MATERIAL_STRIDE,
    FLINT_MEGA_VERTS_PER_MESHLET,
    FLINT_ATLAS_DIMS,
    flintFloat32ToFloat16,
    flintPackHalf2,
    flintPackOctNormal,
    flintPackRgba8,
    createFlintTextureAtlasPacker,
    createFlintMegaBuffer,
  };
}
