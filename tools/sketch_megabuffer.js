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
// Cascade: 6-dot frustum sphere -> normal-cone backface -> subpixel <0.75px -> O(1) 4-tap prev-frame Hi-Z
// -> subgroup/Blelloch compacted append (1 atomic per WG!) to visibleMeshlets[] + indirectArgs.vertexCount.
function _flintBuildMegaCullWGSL(useSubgroups) {
  const header = useSubgroups ? "enable subgroups;\n" : "";
  return `${header}
struct CullUniforms {
  vp: mat4x4f,
  prevVp: mat4x4f,
  cameraPosFocal: vec4f, // xyz = cameraPos, w = focalPx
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
  bounds: vec4f, // (maxScale, lodBias, customId, 0)
}

struct DrawIndirectArgs {
  vertexCount: atomic<u32>,
  instanceCount: u32,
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
  phase2DispatchX: u32,
  phase2DispatchY: u32,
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

fn cofactor3x3(m: mat4x4f) -> mat3x3f {
  let c0 = m[0].xyz;
  let c1 = m[1].xyz;
  let c2 = m[2].xyz;
  return mat3x3f(cross(c1, c2), cross(c2, c0), cross(c0, c1));
}

@compute @workgroup_size(1)
fn resetCull() {
  atomicStore(&indirectArgs.vertexCount, 0u);
  indirectArgs.instanceCount = 1u;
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
  let totalItems = u.info0.x;
  let flags = u.info0.y;
  let revZ = (flags & 1u) != 0u;
  let enableHiZ = (flags & 2u) != 0u;
  let enableCone = (flags & 4u) != 0u;
  let enableSubpx = (flags & 8u) != 0u;
  let isPhase2 = (flags & 16u) != 0u;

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

    // Transform local bounding sphere to world space
    let worldCenter = (inst.model * vec4f(m.sphere.xyz, 1.0)).xyz;
    let sx = length(inst.model[0].xyz);
    let sy = length(inst.model[1].xyz);
    let sz = length(inst.model[2].xyz);
    let worldRadius = m.sphere.w * max(sx, max(sy, sz));

    var alive = true;

    // 1. 6-dot Frustum Sphere Test
    for (var p = 0u; p < 6u; p++) {
      let pl = u.frustum[p];
      if (dot(pl.xyz, worldCenter) + pl.w < -worldRadius) {
        alive = false;
        atomicAdd(&stats.frustumCulled, 1u);
        break;
      }
    }

    // 2. Normal-Cone Backface Cull
    let doubleSided = ((inst.info.w | m.info.w) & 1u) != 0u;
    if (alive && enableCone && !doubleSided && m.cone.w < 0.999) {
      let nMat = cofactor3x3(inst.model);
      let rawAxis = nMat * m.cone.xyz;
      let axisLen = length(rawAxis);
      if (axisLen > 1e-6) {
        let worldAxis = rawAxis / axisLen;
        let toCenter = worldCenter - u.cameraPosFocal.xyz;
        let dist = length(toCenter);
        if (dist > worldRadius && dot(toCenter, worldAxis) >= m.cone.w * dist + worldRadius) {
          alive = false;
          atomicAdd(&stats.coneCulled, 1u);
        }
      }
    }

    // 3. Subpixel < 0.75 px Cull
    if (alive && enableSubpx) {
      let clip = u.vp * vec4f(worldCenter, 1.0);
      if (clip.w > worldRadius * 1.1 + 1e-4) {
        let diamPx = (2.0 * worldRadius * u.cameraPosFocal.w) / clip.w;
        if (diamPx < 0.75) {
          alive = false;
          atomicAdd(&stats.subpixelCulled, 1u);
        }
      }
    }

    // 4. O(1) 4-Tap Prev-Frame (or Phase-2 Current-Frame) Hi-Z Occlusion Test
    if (alive && enableHiZ && u.info0.z > 0u) {
      var hizVp = u.prevVp;
      var hizModel = inst.prevModel;
      if (isPhase2) {
        hizVp = u.vp;
        hizModel = inst.model;
      }
      let hizCenter = (hizModel * vec4f(m.sphere.xyz, 1.0)).xyz;
      let clipC = hizVp * vec4f(hizCenter, 1.0);
      if (clipC.w > worldRadius * 1.05 + 1e-4) {
        // Project conservative screen-space sphere bounds
        let ndcC = clipC.xy / clipC.w;
        let radNdcX = (worldRadius * abs(hizVp[0][0])) / max(1e-4, clipC.w - worldRadius);
        let radNdcY = (worldRadius * abs(hizVp[1][1])) / max(1e-4, clipC.w - worldRadius);
        let loNdc = ndcC - vec2f(radNdcX, radNdcY);
        let hiNdc = ndcC + vec2f(radNdcX, radNdcY);

        // Conservative nearest sphere depth along view vector
        let viewDir = normalize(hizCenter - u.cameraPosFocal.xyz);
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
              atomicAdd(&stats.hizCulled, 1u);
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
    wgBaseVis = atomicAdd(&stats.visibleCount, visScan.y);
    atomicAdd(&indirectArgs.vertexCount, visScan.y * 192u);
  }
  workgroupBarrier();
  if (isVis != 0u) {
    visibleMeshlets[wgBaseVis + visScan.x] = item;
  }

  // Compacted workgroup append for Phase-2 disocclusion candidates (1 atomic per WG!)
  let occScan = wgExclusiveScan(isOcc, lane${useSubgroups ? ", sgIdx, sgSize" : ""});
  if (lane == 0u && occScan.y > 0u) {
    wgBaseOcc = atomicAdd(&stats.occludedCount, occScan.y);
  }
  workgroupBarrier();
  if (isOcc != 0u) {
    occludedCandidates[wgBaseOcc + occScan.x] = item;
  }
}
`;
}

// Note: Cull shader uses 9 bindings (1 uniform + 8 storage buffers)!
// Verify Core WebGPU 1.0 limit: maxStorageBuffersPerShaderStage guaranteed >= 8.
// Count storage bindings in cullMeshlets: bindings 1,2,3,4 (read) + 5,6,7,8 (read_write) = EXACTLY 8 storage buffers!

// Vertex-Pulling Render Shader (100% Core WebGPU 1.0 — 1 drawIndirect call for the entire scene!).
const FLINT_MEGA_RENDER_WGSL = /* wgsl */ `
struct CameraUniform {
  vp: mat4x4f,
  prevVp: mat4x4f,
  invVp: mat4x4f,
  cameraPosTime: vec4f,
  viewport: vec4f,
  sunDirIntensity: vec4f,
  skyZenith: vec4f,
  skyHorizon: vec4f,
}

struct Material {
  baseColor: vec4f,      // 0..15
  emissiveRough: vec4f,  // 16..31: rgb emissive, w = roughness
  metalParams: vec4f,    // 32..47: x = metallic, y = ao, z = normalScale, w = alphaCutoff
  uvTransform: vec4f,    // 48..63: (scaleU, scaleV, offU, offV)
  texLayers0: vec4u,     // 64..79: (albedo, normal, mr, emissive); 0xFFFFFFFF = none
  texBuckets0: vec4u,    // 80..95: (albedoBucket, normalBucket, mrBucket, emissiveBucket)
  extra: vec4f,          // 96..111: (ior, clearcoat, sheen, flags)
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
  bounds: vec4f,
}

struct VisibleMeshlet {
  meshletId: u32,
  instanceId: u32,
}

@group(0) @binding(0) var<uniform> cam: CameraUniform;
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

fn cofactor3x3(m: mat4x4f) -> mat3x3f {
  return mat3x3f(
    cross(m[1].xyz, m[2].xyz),
    cross(m[2].xyz, m[0].xyz),
    cross(m[0].xyz, m[1].xyz)
  );
}

@vertex
fn vs_pull(@builtin(vertex_index) vid: u32) -> VsOut {
  var out: VsOut;
  let visSlot = vid / 192u;
  let localVert = vid % 192u;
  let vis = visibleMeshlets[visSlot];
  let m = meshlets[vis.meshletId];

  // NaN clip discard for partial tail triangles (zero fragments rasterized!)
  if (localVert >= m.info.y) {
    let qnan = bitcast<f32>(0x7fc00000u | (vid & 1u));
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
  out.position = cam.vp * worldPos4;
  out.worldPos = worldPos4.xyz;
  let localN = decodeOctNormal(attr.octNormal);
  out.worldNormal = normalize(cofactor3x3(inst.model) * localN);
  out.uv0 = unpack2x16float(attr.uv0);
  out.color = unpack4x8unorm(attr.color);
  out.materialId = inst.info.z;
  return out;
}

fn sampleAtlasGrad(bucket: u32, layer: u32, uv: vec2f, ddxUv: vec2f, ddyUv: vec2f) -> vec4f {
  if (layer == 0xffffffffu) { return vec4f(1.0); }
  if (bucket == 0u) { return textureSampleGrad(atlas256, atlasSampler, uv, i32(layer), ddxUv, ddyUv); }
  if (bucket == 1u) { return textureSampleGrad(atlas512, atlasSampler, uv, i32(layer), ddxUv, ddyUv); }
  return textureSampleGrad(atlas1024, atlasSampler, uv, i32(layer), ddxUv, ddyUv);
}

@fragment
fn fs_pull(in: VsOut) -> @location(0) vec4f {
  let mat = materials[in.materialId];
  let uv = in.uv0 * mat.uvTransform.xy + mat.uvTransform.zw;
  let ddxUv = dpdx(uv);
  let ddyUv = dpdy(uv);
  let texAlbedo = sampleAtlasGrad(mat.texBuckets0.x, mat.texLayers0.x, uv, ddxUv, ddyUv);
  let alpha = mat.baseColor.a * in.color.a * texAlbedo.a;
  if (mat.metalParams.w > 0.0 && alpha < mat.metalParams.w) { discard; }

  let albedo = mat.baseColor.rgb * in.color.rgb * texAlbedo.rgb;
  let rough = clamp(mat.emissiveRough.w, 0.04, 1.0);
  let metal = clamp(mat.metalParams.x, 0.0, 1.0);

  let N = normalize(in.worldNormal);
  let V = normalize(cam.cameraPosTime.xyz - in.worldPos);
  let L = normalize(cam.sunDirIntensity.xyz);
  let H = normalize(V + L);

  let NdotL = max(dot(N, L), 0.0);
  let NdotV = max(dot(N, V), 1e-4);
  let NdotH = max(dot(N, H), 0.0);
  let VdotH = max(dot(V, H), 0.0);

  // Cook-Torrance GGX direct sun + hemisphere sky ambient
  let a = rough * rough;
  let a2 = a * a;
  let dDen = NdotH * NdotH * (a2 - 1.0) + 1.0;
  let D = a2 / max(3.14159265 * dDen * dDen, 1e-6);
  let k = (rough + 1.0) * (rough + 1.0) * 0.125;
  let G = (NdotV / (NdotV * (1.0 - k) + k)) * (NdotL / (NdotL * (1.0 - k) + k));
  let F0 = mix(vec3f(0.04), albedo, metal);
  let F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);

  let spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
  let kd = (1.0 - F) * (1.0 - metal);
  let direct = (kd * albedo * 0.31830989 + spec) * NdotL * cam.sunDirIntensity.w;

  let hemi = 0.5 + 0.5 * N.y;
  let skyCol = mix(cam.skyHorizon.rgb, cam.skyZenith.rgb, hemi);
  let ambient = albedo * (1.0 - metal * 0.5) * skyCol * 0.35 * mat.metalParams.y;
  let color = direct + ambient + mat.emissiveRough.rgb;
  return vec4f(color, alpha);
}
`;

// Core-WebGPU 1.0 Megabuffer + Unified GPU Cull + Single-Call drawIndirect Manager.
function createFlintMegaBuffer(device, opts = {}) {
  const reversedZ = Boolean(opts.reversedZ);
  const colorFormat = opts.colorFormat || "rgba16float";
  const depthFormat = opts.depthFormat || "depth32float";
  const supportsSubgroups = opts.useSubgroups !== false && Boolean(device.features?.has?.("subgroups"));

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
    matCpuF32[o + 26] = m.sheen ?? 0.0;
    matCpuU32[o + 27] = (m.flags ?? 0) >>> 0;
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
    size: 32,
    usage: B.STORAGE | B.COPY_DST | B.COPY_SRC,
  });
  const cameraBuf = device.createBuffer({
    label: "flint-mega-camera",
    size: 272, // 3*64 + 5*16 = 272 bytes -> round to 288
    usage: B.UNIFORM | B.COPY_DST,
  });
  const CULL_UNIFORM_BYTES = 464; // 2*64 + 2*16 + 6*16 + 2*16 + 12*16 = 480
  const cullUniformBuf = device.createBuffer({
    label: "flint-mega-cull-uniform",
    size: 480,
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
  const cullPipeline = device.createComputePipeline({
    label: "flint-mega-cull",
    layout: cullLayout,
    compute: { module: cullModule, entryPoint: "cullMeshlets" },
  });

  const renderModule = device.createShaderModule({
    label: "flint-mega-render",
    code: FLINT_MEGA_RENDER_WGSL,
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

  let cachedCullBg = null, cachedCullHiZBuf = null, cachedCullVer = 0;
  let cachedGroup0 = null, cachedGroup0AtlasVer = 0, cachedGroup0GeomVer = 0;
  let cachedGroup1 = null, cachedGroup1GeomVer = 0;
  const cachedBundles = new Map(); // key -> { ver, atlasVer, bundle }

  function _invalidateBundles() {
    geometryVersion++;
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
    const sx = Math.hypot(model[0], model[1], model[2]);
    const sy = Math.hypot(model[4], model[5], model[6]);
    const sz = Math.hypot(model[8], model[9], model[10]);
    instanceCpuF32[o + 36] = Math.max(sx, sy, sz);
    instanceCpuF32[o + 37] = 0;
    instanceCpuF32[o + 38] = id;
    instanceCpuF32[o + 39] = 0;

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
    const sx = Math.hypot(model[0], model[1], model[2]);
    const sy = Math.hypot(model[4], model[5], model[6]);
    const sz = Math.hypot(model[8], model[9], model[10]);
    instanceCpuF32[o + 36] = Math.max(sx, sy, sz);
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

  const camScratch = new Float32Array(68);
  const invVpScratch = new Float32Array(16);
  const cullScratchF32 = new Float32Array(120);
  const cullScratchU32 = new Uint32Array(cullScratchF32.buffer);
  const frustumScratch = new Float32Array(24);
  let lastVp = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);

  function updateCamera({
    vp,
    prevVp = null,
    cameraPos = [0, 0, 5],
    width = 1280,
    height = 720,
    time = 0,
    sunDir = [0.5, 0.8, 0.4],
    sunIntensity = 2.8,
    skyZenith = [0.18, 0.42, 0.82],
    skyHorizon = [0.68, 0.78, 0.9],
  }) {
    const usePrev = prevVp || lastVp;
    _flintInvertMat4(vp, invVpScratch);
    camScratch.set(vp, 0);
    camScratch.set(usePrev, 16);
    camScratch.set(invVpScratch, 32);
    camScratch[48] = cameraPos[0]; camScratch[49] = cameraPos[1]; camScratch[50] = cameraPos[2]; camScratch[51] = time;
    camScratch[52] = width; camScratch[53] = height; camScratch[54] = 1 / width; camScratch[55] = 1 / height;
    camScratch[56] = sunDir[0]; camScratch[57] = sunDir[1]; camScratch[58] = sunDir[2]; camScratch[59] = sunIntensity;
    camScratch[60] = skyZenith[0]; camScratch[61] = skyZenith[1]; camScratch[62] = skyZenith[2]; camScratch[63] = 1;
    camScratch[64] = skyHorizon[0]; camScratch[65] = skyHorizon[1]; camScratch[66] = skyHorizon[2]; camScratch[67] = 1;
    device.queue.writeBuffer(cameraBuf, 0, camScratch);
    lastVp.set(vp);
  }

  function _getCullBindGroup(hizBuf) {
    const activeHiZ = hizBuf || dummyHiZBuf;
    if (!cachedCullBg || cachedCullHiZBuf !== activeHiZ || cachedCullVer !== geometryVersion) {
      cachedCullBg = device.createBindGroup({
        label: "flint-mega-cull-bg",
        layout: cullBgl,
        entries: [
          { binding: 0, resource: { buffer: cullUniformBuf } },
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
      cachedCullHiZBuf = activeHiZ;
      cachedCullVer = geometryVersion;
    }
    return cachedCullBg;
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

  // Encode Unified GPU Meshlet Cull pass (reset + 64-thread/WG cull + compacted indirectArgs).
  function encodeCull(encoder, {
    vp,
    prevVp = null,
    cameraPos = [0, 0, 5],
    width = 1280,
    height = 720,
    hiz = null,
    enableConeCull = true,
    enableSubpixelCull = true,
    enableHiZ = true,
    phase = 1,
    overrideCount = 0,
  }) {
    flush();
    const count = phase === 2 ? overrideCount : workItemCount;
    if (count <= 0) return false;

    const hizRes = hiz?.getResources?.() || null;
    const hizActive = Boolean(enableHiZ && hizRes?.valid && hizRes.pyramidBuffer && hizRes.layout);
    const focalPx = 0.5 * Math.max(Math.abs(vp[0]) * width, Math.abs(vp[5]) * height);
    _flintExtractFrustumPlanes(vp, frustumScratch);

    cullScratchF32.fill(0);
    cullScratchF32.set(vp, 0);
    cullScratchF32.set(prevVp || vp, 16);
    cullScratchF32[32] = cameraPos[0];
    cullScratchF32[33] = cameraPos[1];
    cullScratchF32[34] = cameraPos[2];
    cullScratchF32[35] = focalPx;
    cullScratchF32[36] = width;
    cullScratchF32[37] = height;
    cullScratchF32[38] = 1 / width;
    cullScratchF32[39] = 1 / height;
    cullScratchF32.set(frustumScratch, 40);

    const flags =
      (reversedZ ? 1 : 0) |
      (hizActive ? 2 : 0) |
      (enableConeCull ? 4 : 0) |
      (enableSubpixelCull ? 8 : 0) |
      (phase === 2 ? 16 : 0);

    cullScratchU32[64] = count >>> 0;
    cullScratchU32[65] = flags >>> 0;
    cullScratchU32[66] = hizActive ? (hizRes.layout.maxMip >>> 0) : 0;
    cullScratchU32[67] = hizActive ? (hizRes.layout.width >>> 0) : 1;
    cullScratchU32[68] = hizActive ? (hizRes.layout.height >>> 0) : 1;

    if (hizActive) {
      for (let m = 0; m < 16; m++) {
        cullScratchU32[72 + m] = hizRes.layout.mipOffsets[m];
        cullScratchU32[88 + m] = hizRes.layout.mipWidths[m];
        cullScratchU32[104 + m] = hizRes.layout.mipHeights[m];
      }
    }
    device.queue.writeBuffer(cullUniformBuf, 0, cullScratchU32);

    const bg = _getCullBindGroup(hizActive ? hizRes.pyramidBuffer : null);
    const pass = encoder.beginComputePass({ label: phase === 2 ? "flint-mega-cull-p2" : "flint-mega-cull" });
    if (phase === 1) {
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
    const readStats = device.createBuffer({ size: 32, usage: B.COPY_DST | B.MAP_READ });
    try {
      const enc = device.createCommandEncoder();
      enc.copyBufferToBuffer(indirectArgsBuf, 0, readArgs, 0, 16);
      enc.copyBufferToBuffer(cullStatsBuf, 0, readStats, 0, 32);
      device.queue.submit([enc.finish()]);
      await Promise.all([readArgs.mapAsync(GPUMapMode.READ), readStats.mapAsync(GPUMapMode.READ)]);
      const a = new Uint32Array(readArgs.getMappedRange());
      const s = new Uint32Array(readStats.getMappedRange());
      return {
        vertexCount: a[0],
        instanceCount: a[1],
        visibleMeshlets: s[0],
        occludedCandidates: s[1],
        frustumCulled: s[2],
        coneCulled: s[3],
        subpixelCulled: s[4],
        hizCulled: s[5],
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
    cameraBuf.destroy();
    cullUniformBuf.destroy();
    dummyHiZBuf.destroy();
    atlas.destroy();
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
