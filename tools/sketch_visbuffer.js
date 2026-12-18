// Flint Engine v5 — Adaptive Zero-Color Depth Prepass + Compact 32-Bit `r32uint` Visibility Buffer
// Mode A (80k-250k tris / custom shaders): Position-only zero-color depth prepass -> 1.0x main fragment shading.
// Mode B (>250k tris): 32-bit `r32uint` VisBuffer raster (1 drawIndirect) + Single 8x8 Compute Resolve
//   with exact screen-space barycentrics, analytic perspective-correct ddx/ddy, and `textureSampleGrad`.

const FLINT_VIS_PREPASS_MIN_TRIS = 80000;
const FLINT_VIS_BUFFER_MIN_TRIS = 250000;

function flintSelectVisMode(totalTriangles, opts = {}) {
  if (opts.mode === "direct" || opts.mode === "depth-prepass" || opts.mode === "visbuffer") {
    return opts.mode;
  }
  const prepassMin = opts.prepassMinTris ?? FLINT_VIS_PREPASS_MIN_TRIS;
  const visMin = opts.visBufferMinTris ?? FLINT_VIS_BUFFER_MIN_TRIS;
  if (totalTriangles < prepassMin) return "direct";
  if (opts.hasCustomShaders || totalTriangles <= visMin) return "depth-prepass";
  return "visbuffer";
}

// Mode A: Position-Only Zero-Color Depth Prepass (12 B/v, NO fragment shader, 1 drawIndirect)
const FLINT_DEPTH_PREPASS_WGSL = /* wgsl */ `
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
struct MeshletDesc { sphere: vec4f, cone: vec4f, info: vec4u }
struct DrawInstance { model: mat4x4f, prevModel: mat4x4f, info: vec4u, bounds: vec4f }
struct VisibleMeshlet { meshletId: u32, instanceId: u32 }

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<storage, read> posBuf: array<f32>;
@group(0) @binding(2) var<storage, read> indexBuf: array<u32>;
@group(0) @binding(3) var<storage, read> meshlets: array<MeshletDesc>;
@group(0) @binding(4) var<storage, read> instances: array<DrawInstance>;
@group(0) @binding(5) var<storage, read> visibleMeshlets: array<VisibleMeshlet>;

@vertex
fn vs_depth_only(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
  let visSlot = vid / 192u;
  let localVert = vid % 192u;
  let vis = visibleMeshlets[visSlot];
  let m = meshlets[vis.meshletId];
  if (localVert >= m.info.y) {
    let qnan = bitcast<f32>(0x7fc00000u | (vid & 1u));
    return vec4f(qnan, qnan, qnan, qnan);
  }
  let inst = instances[vis.instanceId];
  let vIdx = indexBuf[m.info.x + localVert] + m.info.z;
  let p3 = vIdx * 3u;
  let localPos = vec3f(posBuf[p3], posBuf[p3 + 1u], posBuf[p3 + 2u]);
  return cam.vp * (inst.model * vec4f(localPos, 1.0));
}
`;

// Mode B Pass 1: Compact 32-bit `r32uint` VisBuffer Raster
// vis_id = ((visSlot + 1u) << 6u) | localTri (0u strictly reserved for sky!)
const FLINT_VISBUFFER_RASTER_WGSL = /* wgsl */ `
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
struct MeshletDesc { sphere: vec4f, cone: vec4f, info: vec4u }
struct DrawInstance { model: mat4x4f, prevModel: mat4x4f, info: vec4u, bounds: vec4f }
struct VisibleMeshlet { meshletId: u32, instanceId: u32 }

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var<storage, read> posBuf: array<f32>;
@group(0) @binding(2) var<storage, read> indexBuf: array<u32>;
@group(0) @binding(3) var<storage, read> meshlets: array<MeshletDesc>;
@group(0) @binding(4) var<storage, read> instances: array<DrawInstance>;
@group(0) @binding(5) var<storage, read> visibleMeshlets: array<VisibleMeshlet>;

struct VisVsOut {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(flat) visId: u32,
}

@vertex
fn vs_vis(@builtin(vertex_index) vid: u32) -> VisVsOut {
  var out: VisVsOut;
  let visSlot = vid / 192u;
  let localVert = vid % 192u;
  let vis = visibleMeshlets[visSlot];
  let m = meshlets[vis.meshletId];
  if (localVert >= m.info.y) {
    let qnan = bitcast<f32>(0x7fc00000u | (vid & 1u));
    out.position = vec4f(qnan, qnan, qnan, qnan);
    out.visId = 0u;
    return out;
  }
  let inst = instances[vis.instanceId];
  let vIdx = indexBuf[m.info.x + localVert] + m.info.z;
  let p3 = vIdx * 3u;
  let localPos = vec3f(posBuf[p3], posBuf[p3 + 1u], posBuf[p3 + 2u]);
  out.position = cam.vp * (inst.model * vec4f(localPos, 1.0));
  let localTri = localVert / 3u;
  out.visId = ((visSlot + 1u) << 6u) | (localTri & 63u);
  return out;
}

@fragment
fn fs_vis(@location(0) @interpolate(flat) visId: u32) -> @location(0) u32 {
  return visId;
}
`;

// Shared analytical-derivative VisBuffer shading body (used by both Compute Resolve & RG11B10 Fragment Resolve)
const FLINT_VISBUFFER_SHADE_CORE_WGSL = /* wgsl */ `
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
  baseColor: vec4f,
  emissiveRough: vec4f,
  metalParams: vec4f,
  uvTransform: vec4f,
  texLayers0: vec4u,
  texBuckets0: vec4u,
  extra: vec4f,
}
struct PackedAttr { octNormal: u32, uv0: u32, color: u32, uv1: u32 }
struct MeshletDesc { sphere: vec4f, cone: vec4f, info: vec4u }
struct DrawInstance { model: mat4x4f, prevModel: mat4x4f, info: vec4u, bounds: vec4f }
struct VisibleMeshlet { meshletId: u32, instanceId: u32 }

@group(0) @binding(0) var<uniform> cam: CameraUniform;
@group(0) @binding(1) var visTex: texture_2d<u32>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
@group(0) @binding(3) var atlas256: texture_2d_array<f32>;
@group(0) @binding(4) var atlas512: texture_2d_array<f32>;
@group(0) @binding(5) var atlas1024: texture_2d_array<f32>;
@group(0) @binding(6) var atlasSampler: sampler;

@group(1) @binding(0) var<storage, read> posBuf: array<f32>;
@group(1) @binding(1) var<storage, read> attrBuf: array<PackedAttr>;
@group(1) @binding(2) var<storage, read> indexBuf: array<u32>;
@group(1) @binding(3) var<storage, read> meshlets: array<MeshletDesc>;
@group(1) @binding(4) var<storage, read> instances: array<DrawInstance>;
@group(1) @binding(5) var<storage, read> visibleMeshlets: array<VisibleMeshlet>;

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

fn loadPos(idx: u32) -> vec3f {
  let p3 = idx * 3u;
  return vec3f(posBuf[p3], posBuf[p3 + 1u], posBuf[p3 + 2u]);
}

fn sampleAtlasGrad(bucket: u32, layer: u32, uv: vec2f, ddxUv: vec2f, ddyUv: vec2f) -> vec4f {
  if (layer == 0xffffffffu) { return vec4f(1.0); }
  if (bucket == 0u) { return textureSampleGrad(atlas256, atlasSampler, uv, i32(layer), ddxUv, ddyUv); }
  if (bucket == 1u) { return textureSampleGrad(atlas512, atlasSampler, uv, i32(layer), ddxUv, ddyUv); }
  return textureSampleGrad(atlas1024, atlasSampler, uv, i32(layer), ddxUv, ddyUv);
}

fn shadeSky(ndcP: vec2f) -> vec4f {
  let nearH = cam.invVp * vec4f(ndcP, 0.5, 1.0);
  let farH = cam.invVp * vec4f(ndcP, 0.1, 1.0);
  let dir = normalize(farH.xyz / max(abs(farH.w), 1e-6) - nearH.xyz / max(abs(nearH.w), 1e-6));
  let up = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
  var sky = mix(cam.skyHorizon.rgb, cam.skyZenith.rgb, pow(up, 0.65));
  let sunDir = normalize(cam.sunDirIntensity.xyz);
  let sunCos = max(dot(dir, sunDir), 0.0);
  sky += vec3f(1.0, 0.94, 0.82) * pow(sunCos, 96.0) * 1.5;
  return vec4f(sky, 1.0);
}

fn resolvePixel(pixel: vec2u, dims: vec2u) -> vec4f {
  let invW = 1.0 / f32(dims.x);
  let invH = 1.0 / f32(dims.y);
  let ndcP = vec2f(
    (f32(pixel.x) + 0.5) * invW * 2.0 - 1.0,
    1.0 - (f32(pixel.y) + 0.5) * invH * 2.0
  );

  let visId = textureLoad(visTex, vec2i(pixel), 0).r;
  if (visId == 0u) {
    return shadeSky(ndcP);
  }

  let visSlot = (visId >> 6u) - 1u;
  let localTri = visId & 63u;
  let vis = visibleMeshlets[visSlot];
  let m = meshlets[vis.meshletId];
  let inst = instances[vis.instanceId];
  let mat = materials[inst.info.z];

  let triBase = m.info.x + localTri * 3u;
  let i0 = indexBuf[triBase] + m.info.z;
  let i1 = indexBuf[triBase + 1u] + m.info.z;
  let i2 = indexBuf[triBase + 2u] + m.info.z;

  let p0 = loadPos(i0);
  let p1 = loadPos(i1);
  let p2 = loadPos(i2);

  let mvp = cam.vp * inst.model;
  let c0 = mvp * vec4f(p0, 1.0);
  let c1 = mvp * vec4f(p1, 1.0);
  let c2 = mvp * vec4f(p2, 1.0);

  let invW0 = 1.0 / max(abs(c0.w), 1e-6);
  let invW1 = 1.0 / max(abs(c1.w), 1e-6);
  let invW2 = 1.0 / max(abs(c2.w), 1e-6);

  let ndc0 = c0.xy * invW0;
  let ndc1 = c1.xy * invW1;
  let ndc2 = c2.xy * invW2;

  // Exact screen-space barycentrics + analytic partial derivatives ds/dx, ds/dy
  let e1 = ndc1 - ndc0;
  let e2 = ndc2 - ndc0;
  let det = e1.x * e2.y - e1.y * e2.x;
  let invDet = select(1.0 / det, 0.0, abs(det) < 1e-12);

  let dP = ndcP - ndc0;
  let s1 = (dP.x * e2.y - dP.y * e2.x) * invDet;
  let s2 = (e1.x * dP.y - e1.y * dP.x) * invDet;
  let s0 = 1.0 - s1 - s2;

  let dNdcX = 2.0 * invW;
  let dNdcY = -2.0 * invH;
  let ds1_dx = (dNdcX * e2.y) * invDet;
  let ds2_dx = (-e1.y * dNdcX) * invDet;
  let ds0_dx = -ds1_dx - ds2_dx;

  let ds1_dy = (-dNdcY * e2.x) * invDet;
  let ds2_dy = (e1.x * dNdcY) * invDet;
  let ds0_dy = -ds1_dy - ds2_dy;

  // Perspective-correct barycentrics & quotient-rule analytic attribute derivatives!
  let q = max(s0 * invW0 + s1 * invW1 + s2 * invW2, 1e-8);
  let invQ = 1.0 / q;
  let b0 = (s0 * invW0) * invQ;
  let b1 = (s1 * invW1) * invQ;
  let b2 = (s2 * invW2) * invQ;

  let dq_dx = ds0_dx * invW0 + ds1_dx * invW1 + ds2_dx * invW2;
  let dq_dy = ds0_dy * invW0 + ds1_dy * invW1 + ds2_dy * invW2;

  let a0 = attrBuf[i0];
  let a1 = attrBuf[i1];
  let a2 = attrBuf[i2];

  let uv0_v = unpack2x16float(a0.uv0);
  let uv1_v = unpack2x16float(a1.uv0);
  let uv2_v = unpack2x16float(a2.uv0);

  let uvInterp = uv0_v * b0 + uv1_v * b1 + uv2_v * b2;
  let dNumUv_dx = ds0_dx * invW0 * uv0_v + ds1_dx * invW1 * uv1_v + ds2_dx * invW2 * uv2_v;
  let dNumUv_dy = ds0_dy * invW0 * uv0_v + ds1_dy * invW1 * uv1_v + ds2_dy * invW2 * uv2_v;
  let ddxUv = (dNumUv_dx - uvInterp * dq_dx) * invQ * mat.uvTransform.xy;
  let ddyUv = (dNumUv_dy - uvInterp * dq_dy) * invQ * mat.uvTransform.xy;
  let uv = uvInterp * mat.uvTransform.xy + mat.uvTransform.zw;

  let texAlbedo = sampleAtlasGrad(mat.texBuckets0.x, mat.texLayers0.x, uv, ddxUv, ddyUv);

  let col0 = unpack4x8unorm(a0.color);
  let col1 = unpack4x8unorm(a1.color);
  let col2 = unpack4x8unorm(a2.color);
  let vColor = col0 * b0 + col1 * b1 + col2 * b2;

  let n0 = decodeOctNormal(a0.octNormal);
  let n1 = decodeOctNormal(a1.octNormal);
  let n2 = decodeOctNormal(a2.octNormal);
  let localN = normalize(n0 * b0 + n1 * b1 + n2 * b2);
  let N = normalize(cofactor3x3(inst.model) * localN);

  let localP = p0 * b0 + p1 * b1 + p2 * b2;
  let worldP = (inst.model * vec4f(localP, 1.0)).xyz;

  // Cook-Torrance GGX PBR strictly 1x per visible pixel (ZERO 2x2 quad helper pixel waste!)
  let albedo = mat.baseColor.rgb * vColor.rgb * texAlbedo.rgb;
  let rough = clamp(mat.emissiveRough.w, 0.04, 1.0);
  let metal = clamp(mat.metalParams.x, 0.0, 1.0);

  let V = normalize(cam.cameraPosTime.xyz - worldP);
  let L = normalize(cam.sunDirIntensity.xyz);
  let H = normalize(V + L);

  let NdotL = max(dot(N, L), 0.0);
  let NdotV = max(dot(N, V), 1e-4);
  let NdotH = max(dot(N, H), 0.0);
  let VdotH = max(dot(V, H), 0.0);

  let alphaR = rough * rough;
  let alphaR2 = alphaR * alphaR;
  let dDen = NdotH * NdotH * (alphaR2 - 1.0) + 1.0;
  let D = alphaR2 / max(3.14159265 * dDen * dDen, 1e-6);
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

  return vec4f(direct + ambient + mat.emissiveRough.rgb, 1.0);
}
`;

// Compute Resolve (8x8 WG -> rgba16float HDR storage texture)
const FLINT_VISBUFFER_COMPUTE_RESOLVE_WGSL = FLINT_VISBUFFER_SHADE_CORE_WGSL + /* wgsl */ `
@group(0) @binding(7) var hdrOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn resolveVis(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(visTex);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let color = resolvePixel(gid.xy, dims);
  textureStore(hdrOut, vec2i(gid.xy), color);
}
`;

// Optional Render-Pass Fullscreen Resolve for `rg11b10ufloat` HDR render targets
// (since WebGPU restricts texture_storage_2d to rgba16float while rg11b10ufloat is render-attachment only)
const FLINT_VISBUFFER_RENDER_RESOLVE_WGSL = FLINT_VISBUFFER_SHADE_CORE_WGSL + /* wgsl */ `
@vertex
fn vs_full(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4f {
  let pos = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  return vec4f(pos[vid], 0.0, 1.0);
}

@fragment
fn fs_resolve(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let dims = textureDimensions(visTex);
  let pixel = vec2u(min(u32(pos.x), dims.x - 1u), min(u32(pos.y), dims.y - 1u));
  return resolvePixel(pixel, dims);
}
`;

function createFlintVisBuffer(device, opts = {}) {
  const reversedZ = opts.reversedZ !== undefined ? Boolean(opts.reversedZ) : true;
  const depthFormat = opts.depthFormat || "depth32float";
  const hdrFormat = opts.hdrFormat || "rgba16float";
  const depthCompare = reversedZ ? "greater" : "less";

  // Shared bind group layout for position-only depth prepass & VisBuffer raster
  const geomPullBgl = device.createBindGroupLayout({
    label: "flint-vis-geom-bgl",
    entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      { binding: 5, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
    ],
  });
  const geomPullLayout = device.createPipelineLayout({ bindGroupLayouts: [geomPullBgl] });

  // Mode A: Zero-color position-only depth prepass pipeline (NO fragment shader!)
  const depthPrepassModule = device.createShaderModule({
    label: "flint-depth-prepass",
    code: FLINT_DEPTH_PREPASS_WGSL,
  });
  const depthPrepassPipeline = device.createRenderPipeline({
    label: "flint-depth-prepass-pipeline",
    layout: geomPullLayout,
    vertex: { module: depthPrepassModule, entryPoint: "vs_depth_only" },
    primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
    depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare },
  });

  // Mode B Pass 1: Compact 32-bit `r32uint` VisBuffer raster pipeline
  const visRasterModule = device.createShaderModule({
    label: "flint-visbuffer-raster",
    code: FLINT_VISBUFFER_RASTER_WGSL,
  });
  const visRasterPipeline = device.createRenderPipeline({
    label: "flint-visbuffer-raster-pipeline",
    layout: geomPullLayout,
    vertex: { module: visRasterModule, entryPoint: "vs_vis" },
    fragment: {
      module: visRasterModule,
      entryPoint: "fs_vis",
      targets: [{ format: "r32uint" }],
    },
    primitive: { topology: "triangle-list", cullMode: "back", frontFace: "ccw" },
    depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare },
  });

  // Mode B Pass 2: Compute Resolve (8x8 WG -> rgba16float HDR)
  const resolveG0ComputeBgl = device.createBindGroupLayout({
    label: "flint-vis-resolve-g0-compute-bgl",
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "uint" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE, texture: { viewDimension: "2d-array" } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE, texture: { viewDimension: "2d-array" } },
      { binding: 5, visibility: GPUShaderStage.COMPUTE, texture: { viewDimension: "2d-array" } },
      { binding: 6, visibility: GPUShaderStage.COMPUTE, sampler: { type: "filtering" } },
      { binding: 7, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba16float" } },
    ],
  });
  const resolveG1Bgl = device.createBindGroupLayout({
    label: "flint-vis-resolve-g1-bgl",
    entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 2, visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 4, visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      { binding: 5, visibility: GPUShaderStage.COMPUTE | GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
    ],
  });
  const computeResolveModule = device.createShaderModule({
    label: "flint-visbuffer-compute-resolve",
    code: FLINT_VISBUFFER_COMPUTE_RESOLVE_WGSL,
  });
  const computeResolvePipeline = device.createComputePipeline({
    label: "flint-visbuffer-compute-resolve-pipeline",
    layout: device.createPipelineLayout({ bindGroupLayouts: [resolveG0ComputeBgl, resolveG1Bgl] }),
    compute: { module: computeResolveModule, entryPoint: "resolveVis" },
  });

  // Optional `rg11b10ufloat` render-target resolve (lazy created when requested)
  let renderResolveBgl = null;
  const renderResolvePipelines = new Map();
  function _getRenderResolvePipeline(fmt) {
    let p = renderResolvePipelines.get(fmt);
    if (!p) {
      if (!renderResolveBgl) {
        renderResolveBgl = device.createBindGroupLayout({
          label: "flint-vis-resolve-g0-render-bgl",
          entries: [
            { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "uint" } },
            { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
            { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: "2d-array" } },
            { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: "2d-array" } },
            { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { viewDimension: "2d-array" } },
            { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
          ],
        });
      }
      const mod = device.createShaderModule({
        label: "flint-visbuffer-render-resolve",
        code: FLINT_VISBUFFER_RENDER_RESOLVE_WGSL,
      });
      p = device.createRenderPipeline({
        label: `flint-visbuffer-render-resolve-${fmt}`,
        layout: device.createPipelineLayout({ bindGroupLayouts: [renderResolveBgl, resolveG1Bgl] }),
        vertex: { module: mod, entryPoint: "vs_full" },
        fragment: { module: mod, entryPoint: "fs_resolve", targets: [{ format: fmt }] },
        primitive: { topology: "triangle-list" },
      });
      renderResolvePipelines.set(fmt, p);
    }
    return p;
  }

  // Managed VisBuffer + optional HDR target textures (resized on demand)
  let texW = 0, texH = 0;
  let visTexture = null, visView = null;
  let hdrTexture = null, hdrView = null;
  let texVersion = 0;

  function ensureTargets(width, height) {
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    if (texW === w && texH === h && visTexture && hdrTexture) {
      return { visTexture, visView, hdrTexture, hdrView, width: w, height: h };
    }
    visTexture?.destroy();
    hdrTexture?.destroy();
    visTexture = device.createTexture({
      label: "flint-visbuffer-r32uint",
      size: [w, h, 1],
      format: "r32uint",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC,
    });
    visView = visTexture.createView();
    const isRg11 = hdrFormat === "rg11b10ufloat";
    hdrTexture = device.createTexture({
      label: `flint-visbuffer-hdr-${hdrFormat}`,
      size: [w, h, 1],
      format: hdrFormat,
      usage: isRg11
        ? (GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC)
        : (GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC),
    });
    hdrView = hdrTexture.createView();
    texW = w;
    texH = h;
    texVersion++;
    return { visTexture, visView, hdrTexture, hdrView, width: w, height: h };
  }

  // Cached bind groups & camera-invariant render bundles per MegaBuffer instance
  const bgCache = new WeakMap();
  function _getMegaBindings(megaBuffer) {
    const res = megaBuffer.getGpuResources();
    let entry = bgCache.get(megaBuffer);
    if (!entry || entry.geomVer !== res.geometryVersion) {
      const geomBg = device.createBindGroup({
        label: "flint-vis-geom-bg",
        layout: geomPullBgl,
        entries: [
          { binding: 0, resource: { buffer: res.cameraBuf } },
          { binding: 1, resource: { buffer: res.posBuf } },
          { binding: 2, resource: { buffer: res.idxBuf } },
          { binding: 3, resource: { buffer: res.meshletBuf } },
          { binding: 4, resource: { buffer: res.instanceBuf } },
          { binding: 5, resource: { buffer: res.visMeshletBuf } },
        ],
      });
      const resolveG1 = device.createBindGroup({
        label: "flint-vis-resolve-g1",
        layout: resolveG1Bgl,
        entries: [
          { binding: 0, resource: { buffer: res.posBuf } },
          { binding: 1, resource: { buffer: res.attrBuf } },
          { binding: 2, resource: { buffer: res.idxBuf } },
          { binding: 3, resource: { buffer: res.meshletBuf } },
          { binding: 4, resource: { buffer: res.instanceBuf } },
          { binding: 5, resource: { buffer: res.visMeshletBuf } },
        ],
      });
      entry = {
        geomVer: res.geometryVersion,
        geomBg,
        resolveG1,
        depthBundle: null,
        visBundle: null,
      };
      bgCache.set(megaBuffer, entry);
    }
    return { res, entry };
  }

  let cachedComputeG0 = null, cachedComputeKey = "";
  let cachedRenderG0 = null, cachedRenderKey = "";

  // Mode A: Encode Zero-Color Position-Only Depth Prepass (1 drawIndirect)
  function encodeDepthPrepass(encoder, megaBuffer, depthView, passOpts = {}) {
    const { res, entry } = _getMegaBindings(megaBuffer);
    if (res.workItemCount <= 0) return false;
    const clearDepth = passOpts.clearDepth !== undefined ? passOpts.clearDepth : (reversedZ ? 0.0 : 1.0);
    const loadOp = passOpts.loadOp || "clear";
    const pass = encoder.beginRenderPass({
      label: "flint-depth-prepass",
      colorAttachments: [],
      depthStencilAttachment: {
        view: depthView,
        depthLoadOp: loadOp,
        depthStoreOp: "store",
        depthClearValue: clearDepth,
      },
    });
    const useBundle = passOpts.useBundle !== false &&
      typeof device.createRenderBundleEncoder === "function" &&
      typeof pass.executeBundles === "function";
    if (useBundle) {
      if (!entry.depthBundle) {
        const bEnc = device.createRenderBundleEncoder({
          label: "flint-depth-prepass-bundle",
          colorFormats: [],
          depthStencilFormat: depthFormat,
        });
        bEnc.setPipeline(depthPrepassPipeline);
        bEnc.setBindGroup(0, entry.geomBg);
        bEnc.drawIndirect(res.indirectArgsBuf, 0);
        entry.depthBundle = bEnc.finish();
      }
      pass.executeBundles([entry.depthBundle]);
    } else {
      pass.setPipeline(depthPrepassPipeline);
      pass.setBindGroup(0, entry.geomBg);
      pass.drawIndirect(res.indirectArgsBuf, 0);
    }
    pass.end();
    return true;
  }

  // Mode B Pass 1: Encode 32-bit `r32uint` VisBuffer Raster (1 drawIndirect)
  function encodeVisRaster(encoder, megaBuffer, depthView, width, height, passOpts = {}) {
    const { res, entry } = _getMegaBindings(megaBuffer);
    if (res.workItemCount <= 0) return null;
    const targets = ensureTargets(width, height);
    const clearDepth = passOpts.clearDepth !== undefined ? passOpts.clearDepth : (reversedZ ? 0.0 : 1.0);
    const loadOp = passOpts.loadOp || "clear";
    const pass = encoder.beginRenderPass({
      label: "flint-visbuffer-raster",
      colorAttachments: [{
        view: targets.visView,
        loadOp,
        storeOp: "store",
        clearValue: [0, 0, 0, 0],
      }],
      depthStencilAttachment: {
        view: depthView,
        depthLoadOp: loadOp,
        depthStoreOp: "store",
        depthClearValue: clearDepth,
      },
    });
    const useBundle = passOpts.useBundle !== false &&
      typeof device.createRenderBundleEncoder === "function" &&
      typeof pass.executeBundles === "function";
    if (useBundle) {
      if (!entry.visBundle) {
        const bEnc = device.createRenderBundleEncoder({
          label: "flint-visbuffer-raster-bundle",
          colorFormats: ["r32uint"],
          depthStencilFormat: depthFormat,
        });
        bEnc.setPipeline(visRasterPipeline);
        bEnc.setBindGroup(0, entry.geomBg);
        bEnc.drawIndirect(res.indirectArgsBuf, 0);
        entry.visBundle = bEnc.finish();
      }
      pass.executeBundles([entry.visBundle]);
    } else {
      pass.setPipeline(visRasterPipeline);
      pass.setBindGroup(0, entry.geomBg);
      pass.drawIndirect(res.indirectArgsBuf, 0);
    }
    pass.end();
    return targets;
  }

  // Mode B Pass 2: Single Compute Resolve (8x8 WG -> rgba16float HDR) or Render Resolve (rg11b10ufloat)
  function encodeVisResolve(encoder, megaBuffer, targetOpts = {}) {
    const { res, entry } = _getMegaBindings(megaBuffer);
    if (!visView || texW < 1 || texH < 1) return false;
    const outView = targetOpts.hdrView || hdrView;
    const outFmt = targetOpts.hdrFormat || hdrFormat;
    const views = res.atlas.getViews();

    if (outFmt === "rgba16float") {
      const key = `${res.geometryVersion}|${res.atlasVersion}|${texVersion}|${outView === hdrView ? 0 : 1}`;
      if (!cachedComputeG0 || cachedComputeKey !== key || outView !== hdrView) {
        cachedComputeG0 = device.createBindGroup({
          label: "flint-vis-resolve-compute-g0",
          layout: resolveG0ComputeBgl,
          entries: [
            { binding: 0, resource: { buffer: res.cameraBuf } },
            { binding: 1, resource: visView },
            { binding: 2, resource: { buffer: res.matBuf } },
            { binding: 3, resource: views[0] },
            { binding: 4, resource: views[1] },
            { binding: 5, resource: views[2] },
            { binding: 6, resource: res.atlas.sampler },
            { binding: 7, resource: outView },
          ],
        });
        cachedComputeKey = key;
      }
      const cPass = encoder.beginComputePass({ label: "flint-visbuffer-compute-resolve" });
      cPass.setPipeline(computeResolvePipeline);
      cPass.setBindGroup(0, cachedComputeG0);
      cPass.setBindGroup(1, entry.resolveG1);
      cPass.dispatchWorkgroups(Math.ceil(texW / 8), Math.ceil(texH / 8));
      cPass.end();
      return true;
    }

    // Fullscreen fragment resolve path for `rg11b10ufloat` HDR render target
    const rPipe = _getRenderResolvePipeline(outFmt);
    const key = `${res.geometryVersion}|${res.atlasVersion}|${texVersion}`;
    if (!cachedRenderG0 || cachedRenderKey !== key) {
      cachedRenderG0 = device.createBindGroup({
        label: "flint-vis-resolve-render-g0",
        layout: renderResolveBgl,
        entries: [
          { binding: 0, resource: { buffer: res.cameraBuf } },
          { binding: 1, resource: visView },
          { binding: 2, resource: { buffer: res.matBuf } },
          { binding: 3, resource: views[0] },
          { binding: 4, resource: views[1] },
          { binding: 5, resource: views[2] },
          { binding: 6, resource: res.atlas.sampler },
        ],
      });
      cachedRenderKey = key;
    }
    const rPass = encoder.beginRenderPass({
      label: "flint-visbuffer-render-resolve",
      colorAttachments: [{
        view: outView,
        loadOp: "clear",
        storeOp: "store",
        clearValue: [0, 0, 0, 1],
      }],
    });
    rPass.setPipeline(rPipe);
    rPass.setBindGroup(0, cachedRenderG0);
    rPass.setBindGroup(1, entry.resolveG1);
    rPass.draw(3);
    rPass.end();
    return true;
  }

  // Convenience adaptive driver: picks Direct / Mode A (Depth Prepass) / Mode B (32-bit VisBuffer)
  function encodeAdaptive(encoder, megaBuffer, {
    depthView,
    colorView = null,
    width,
    height,
    mode = null,
    hasCustomShaders = false,
  }) {
    const chosen = flintSelectVisMode(megaBuffer.totalTriangles, { mode, hasCustomShaders });
    if (chosen === "visbuffer") {
      const targets = encodeVisRaster(encoder, megaBuffer, depthView, width, height);
      if (targets) {
        encodeVisResolve(encoder, megaBuffer, { hdrView: colorView || targets.hdrView });
      }
      return { mode: "visbuffer", visTexture: targets?.visTexture || null, hdrTexture: targets?.hdrTexture || null };
    }
    if (chosen === "depth-prepass") {
      encodeDepthPrepass(encoder, megaBuffer, depthView);
      if (colorView) {
        const mainPass = encoder.beginRenderPass({
          label: "flint-depth-prepass-main-color",
          colorAttachments: [{ view: colorView, loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }],
          depthStencilAttachment: {
            view: depthView,
            depthLoadOp: "load",
            depthStoreOp: "store",
          },
        });
        megaBuffer.draw(mainPass, { depthCompare: "equal", depthWriteEnabled: false });
        mainPass.end();
      }
      return { mode: "depth-prepass", visTexture: null, hdrTexture: null };
    }
    if (colorView) {
      const directPass = encoder.beginRenderPass({
        label: "flint-direct-color",
        colorAttachments: [{ view: colorView, loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 1] }],
        depthStencilAttachment: {
          view: depthView,
          depthLoadOp: "clear",
          depthStoreOp: "store",
          depthClearValue: reversedZ ? 0.0 : 1.0,
        },
      });
      megaBuffer.draw(directPass, { depthCompare, depthWriteEnabled: true });
      directPass.end();
    }
    return { mode: "direct", visTexture: null, hdrTexture: null };
  }

  function destroy() {
    visTexture?.destroy();
    hdrTexture?.destroy();
    visTexture = visView = hdrTexture = hdrView = null;
    cachedComputeG0 = cachedRenderG0 = null;
  }

  return {
    selectMode: flintSelectVisMode,
    ensureTargets,
    encodeDepthPrepass,
    encodeVisRaster,
    encodeVisResolve,
    encodeAdaptive,
    getTargets: () => ({ visTexture, visView, hdrTexture, hdrView, width: texW, height: texH }),
    reversedZ,
    hdrFormat,
    depthFormat,
    destroy,
  };
}

if (typeof globalThis !== "undefined") {
  globalThis.flintSelectVisMode = flintSelectVisMode;
  globalThis.createFlintVisBuffer = createFlintVisBuffer;
}
if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    FLINT_VIS_PREPASS_MIN_TRIS,
    FLINT_VIS_BUFFER_MIN_TRIS,
    flintSelectVisMode,
    createFlintVisBuffer,
  };
}
