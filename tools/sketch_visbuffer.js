// Flint Engine v5 — Adaptive Zero-Color Depth Prepass + Compact 32-Bit `r32uint` Visibility Buffer
// Mode A (80k-250k tris / custom shaders): Position-only zero-color depth prepass -> 1.0x main fragment shading.
// Mode B (>250k tris): 32-bit `r32uint` VisBuffer raster (1 drawIndirect, Standard-Z or Reversed-Z) +
//   Single-Pass Analytic-Derivative Resolve (<=8 storage buffers = 100% Core WebGPU 1.0, f16 + subgroups)
//   with 100% visual parity to `sketch_webgpu.js` (4-tap PCF shadow, 128-bit subgroupOr lights, clearcoat,
//   PMREM/SH9 IBL, exponential Mie fog, exact procedural sky when visId == 0u).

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

const FLINT_VIS_FRAME_STRUCT_WGSL = /* wgsl */ `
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
`;

// Mode A: Position-Only Zero-Color Depth Prepass (12 B/v, NO fragment shader, 1 drawIndirect, zero vid/192!)
const FLINT_DEPTH_PREPASS_WGSL = /* wgsl */ `${FLINT_VIS_FRAME_STRUCT_WGSL}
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
fn vs_depth_only(@builtin(vertex_index) localVert: u32, @builtin(instance_index) visSlot: u32) -> @builtin(position) vec4f {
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
  return frame.view_proj * vec4f(wp, 1.0);
}
`;

// Mode B Pass 1: Compact 32-bit `r32uint` VisBuffer Raster
// vis_id = ((visSlot + 1u) << 6u) | localTri (0u strictly reserved for sky!)
const FLINT_VISBUFFER_RASTER_WGSL = /* wgsl */ `${FLINT_VIS_FRAME_STRUCT_WGSL}
struct MeshletDesc { sphere: vec4f, cone: vec4f, info: vec4u }
struct DrawInstance { model: mat4x4f, prevModel: mat4x4f, info: vec4u, bounds: vec4f }
struct VisibleMeshlet { meshletId: u32, instanceId: u32 }

@group(0) @binding(0) var<uniform> frame: FlintFrameUniforms;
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
fn vs_vis(@builtin(vertex_index) localVert: u32, @builtin(instance_index) visSlot: u32) -> VisVsOut {
  var out: VisVsOut;
  let vis = visibleMeshlets[visSlot];
  let m = meshlets[vis.meshletId];
  if (localVert >= m.info.y) {
    let qnan = bitcast<f32>(0x7fc00000u | (localVert & 1u));
    out.position = vec4f(qnan, qnan, qnan, qnan);
    out.visId = 0u;
    return out;
  }
  let inst = instances[vis.instanceId];
  let vIdx = indexBuf[m.info.x + localVert] + m.info.z;
  let p3 = vIdx * 3u;
  let localPos = vec3f(posBuf[p3], posBuf[p3 + 1u], posBuf[p3 + 2u]);
  let wp = (inst.model * vec4f(localPos, 1.0)).xyz;
  out.position = frame.view_proj * vec4f(wp, 1.0);
  let localTri = localVert / 3u;
  out.visId = ((visSlot + 1u) << 6u) | (localTri & 63u);
  return out;
}

@fragment
fn fs_vis(@location(0) @interpolate(flat) visId: u32) -> @location(0) u32 {
  return visId;
}
`;

// Build shared analytical-derivative VisBuffer shading core (EXACTLY 8 storage buffers = 100% Core WebGPU 1.0!)
// Storage buffers: materials (G0#2), cluster_masks (G0#8), posBuf/attrBuf/indexBuf/meshlets/instances/visibleMeshlets (G1#0..5).
// Uniform buffers: frame (G0#0), lights (G0#7, 8KB constant-cache), cluster_params (G0#9).
function _flintBuildVisResolveCoreWGSL(useF16, useSubgroups) {
  const enableHeader = `${useF16 ? "enable f16;\n" : ""}${useSubgroups ? "enable subgroups;\n" : ""}`;
  const halfAliases = useF16
    ? "alias half = f16;\nalias half2 = vec2<f16>;\nalias half3 = vec3<f16>;\nalias half4 = vec4<f16>;\n"
    : "alias half = f32;\nalias half2 = vec2<f32>;\nalias half3 = vec3<f32>;\nalias half4 = vec4<f32>;\n";
  return `${enableHeader}${halfAliases}
${FLINT_VIS_FRAME_STRUCT_WGSL}
struct FlintLight {
  pos_radius: vec4f,      // (pos.xyz, r_sq)
  color_intensity: vec4f, // (color.rgb * intensity, inv_r)
  dir_type: vec4f,        // (dir.xyz, is_spot)
  cone_shadow: vec4f,     // (inner_cos, outer_cos, cast_shadow, 0)
}
struct FlintClusterParams {
  grid: vec4u,            // (nx, ny, nz, light_count)
  proj_info: vec4f,       // (near, far, z_scale, z_bias)
  view: mat4x4f,          // world-to-view; view[0].w > 0.5 => ortho; view[3].w = inv_sfV
}
struct Material {
  baseColor: vec4f,
  emissiveRough: vec4f,
  metalParams: vec4f,
  uvTransform: vec4f,
  texLayers0: vec4u,
  texBuckets0: vec4u,
  extra: vec4f,           // (ior, clearcoat, clearcoatRough, specFactor)
}
struct PackedAttr { octNormal: u32, uv0: u32, color: u32, uv1: u32 }
struct MeshletDesc { sphere: vec4f, cone: vec4f, info: vec4u }
struct DrawInstance { model: mat4x4f, prevModel: mat4x4f, info: vec4u, bounds: vec4f }
struct VisibleMeshlet { meshletId: u32, instanceId: u32 }

@group(0) @binding(0) var<uniform> frame: FlintFrameUniforms;
@group(0) @binding(1) var visTex: texture_2d<u32>;
@group(0) @binding(2) var<storage, read> materials: array<Material>;
@group(0) @binding(3) var atlas256: texture_2d_array<f32>;
@group(0) @binding(4) var atlas512: texture_2d_array<f32>;
@group(0) @binding(5) var atlas1024: texture_2d_array<f32>;
@group(0) @binding(6) var atlasSampler: sampler;
@group(0) @binding(7) var<uniform> lights: array<FlintLight, 128>;
@group(0) @binding(8) var<storage, read> cluster_masks: array<vec4u>;
@group(0) @binding(9) var<uniform> cluster_params: FlintClusterParams;
@group(0) @binding(10) var shadow_map: texture_depth_2d;
@group(0) @binding(11) var shadow_sampler: sampler_comparison;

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

fn loadPos(idx: u32) -> vec3f {
  let p3 = idx * 3u;
  return vec3f(posBuf[p3], posBuf[p3 + 1u], posBuf[p3 + 2u]);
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

// Exact procedural sky parity with sketch_webgpu.js:fs_sky (zero invVp needed!)
fn shadeSky(pixelY: u32, invH: f32) -> vec4f {
  let h = clamp(half(1.0 - (f32(pixelY) + 0.5) * invH), half(0.0), half(1.0));
  let grad = pow(h, half(0.65));
  var col = mix(half3(frame.sky_horizon.rgb), half3(frame.sky_zenith.rgb), grad);
  let sun_h = clamp(half(frame.sun_dir_strength.y) * half(0.5) + half(0.5), half(0.0), half(1.0));
  let horizon_glow = exp(-abs(h - sun_h * half(0.45)) * half(6.0)) * half(0.18) * half(frame.sun_dir_strength.w);
  col += half3(frame.sun_color_env.rgb) * horizon_glow;
  return vec4f(vec3f(max(col, half3(half(0.0)))), 1.0);
}

fn resolvePixel(pixel: vec2u, dims: vec2u) -> vec4f {
  let invW = 1.0 / f32(dims.x);
  let invH = 1.0 / f32(dims.y);
  let visId = textureLoad(visTex, vec2i(pixel), 0).r;
  let hasGeom = visId != 0u;
  let total_lights = min(u32(frame.sky_zenith.w), 128u);

  let screenUv = vec2f((f32(pixel.x) + 0.5) * invW, (f32(pixel.y) + 0.5) * invH);
  let ndcP = vec2f(screenUv.x * 2.0 - 1.0, 1.0 - screenUv.y * 2.0);

  // Minimal live state across subgroup-uniform subgroupOr (cuts SM register pressure in half!)
  var worldP = vec3f(0.0);
  var b0 = 0.0;
  var b1 = 0.0;
  var b2 = 0.0;
  var i0 = 0u;
  var i1 = 0u;
  var i2 = 0u;
  var instId = 0u;
  var c0w = 1.0;
  var c1w = 1.0;
  var c2w = 1.0;
  var d0 = vec2f(0.0);
  var d1 = vec2f(0.0);
  var d2 = vec2f(0.0);
  var invSum = 0.0;
  var mask = vec4u(0u);

  if (hasGeom) {
    let visSlot = (visId >> 6u) - 1u;
    let localTri = visId & 63u;
    let vis = visibleMeshlets[visSlot];
    let m = meshlets[vis.meshletId];
    instId = vis.instanceId;
    let inst = instances[instId];

    let triBase = m.info.x + localTri * 3u;
    i0 = indexBuf[triBase] + m.info.z;
    i1 = indexBuf[triBase + 1u] + m.info.z;
    i2 = indexBuf[triBase + 2u] + m.info.z;

    let wp0 = (inst.model * vec4f(loadPos(i0), 1.0)).xyz;
    let wp1 = (inst.model * vec4f(loadPos(i1), 1.0)).xyz;
    let wp2 = (inst.model * vec4f(loadPos(i2), 1.0)).xyz;

    let c0 = frame.view_proj * vec4f(wp0, 1.0);
    let c1 = frame.view_proj * vec4f(wp1, 1.0);
    let c2 = frame.view_proj * vec4f(wp2, 1.0);
    c0w = c0.w; c1w = c1.w; c2w = c2.w;

    // Exact clip-space homogeneous perspective-correct barycentrics (ZERO mat4xmat4, ZERO 1/w, exact across near plane!)
    d0 = c0.xy - ndcP * c0.w;
    d1 = c1.xy - ndcP * c1.w;
    d2 = c2.xy - ndcP * c2.w;
    let w0 = d1.x * d2.y - d1.y * d2.x;
    let w1 = d2.x * d0.y - d2.y * d0.x;
    let w2 = d0.x * d1.y - d0.y * d1.x;
    let wSum = w0 + w1 + w2;
    invSum = select(1.0 / wSum, 0.0, abs(wSum) < 1e-12);
    b0 = w0 * invSum;
    b1 = w1 * invSum;
    b2 = w2 * invSum;
    worldP = wp0 * b0 + wp1 * b1 + wp2 * b2;

    if (total_lights > 0u) {
      let clipW = max(c0.w * b0 + c1.w * b1 + c2.w * b2, 1e-6);
      let nx = max(1u, cluster_params.grid.x);
      let ny = max(1u, cluster_params.grid.y);
      let nz = max(1u, cluster_params.grid.z);
      let cx = min(nx - 1u, u32(clamp(screenUv.x, 0.0, 0.9999) * f32(nx)));
      let cy = min(ny - 1u, u32(clamp(screenUv.y, 0.0, 0.9999) * f32(ny)));
      let is_ortho = cluster_params.view[0].w > 0.5;
      let frag_depth = select(
        clipW * cluster_params.view[3].w,
        cluster_params.view[0].z * worldP.x + cluster_params.view[1].z * worldP.y + cluster_params.view[2].z * worldP.z + cluster_params.view[3].z,
        is_ortho,
      );
      let near_p = max(0.01, cluster_params.proj_info.x);
      let cz_f = log2(max(frag_depth, near_p)) * cluster_params.proj_info.z + cluster_params.proj_info.w;
      let cz = clamp(u32(max(cz_f, 0.0)), 0u, nz - 1u);
      let cluster_id = cx + cy * nx + cz * nx * ny;
      mask = cluster_masks[cluster_id];
      if (cluster_params.grid.w == 0u) {
        mask = vec4u(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
      }
    }
  }

  // Strictly subgroup-uniform wave-OR across the 128-bit cluster light mask!
  if (total_lights > 0u) {
    ${useSubgroups ? `mask = vec4u(
      subgroupOr(mask.x),
      subgroupOr(mask.y),
      subgroupOr(mask.z),
      subgroupOr(mask.w),
    );` : ""}
  }

  if (!hasGeom) {
    return shadeSky(pixel.y, invH);
  }

  let inst = instances[instId];
  let mat = materials[inst.info.z];
  let a0 = attrBuf[i0];
  let a1 = attrBuf[i1];
  let a2 = attrBuf[i2];

  var texAlbedo = half4(half(1.0));
  if (mat.texLayers0.x != 0xffffffffu) {
    let dNdcX = 2.0 * invW;
    let dNdcY = -2.0 * invH;
    let dw0_dx = c2w * d1.y - c1w * d2.y;
    let dw1_dx = c0w * d2.y - c2w * d0.y;
    let dw2_dx = c1w * d0.y - c0w * d1.y;
    let dwS_dx = dw0_dx + dw1_dx + dw2_dx;
    let db0_dx = (dw0_dx - b0 * dwS_dx) * invSum * dNdcX;
    let db1_dx = (dw1_dx - b1 * dwS_dx) * invSum * dNdcX;
    let db2_dx = -db0_dx - db1_dx;

    let dw0_dy = c1w * d2.x - c2w * d1.x;
    let dw1_dy = c2w * d0.x - c0w * d2.x;
    let dw2_dy = c0w * d1.x - c1w * d0.x;
    let dwS_dy = dw0_dy + dw1_dy + dw2_dy;
    let db0_dy = (dw0_dy - b0 * dwS_dy) * invSum * dNdcY;
    let db1_dy = (dw1_dy - b1 * dwS_dy) * invSum * dNdcY;
    let db2_dy = -db0_dy - db1_dy;

    let uv0_v = unpack2x16float(a0.uv0);
    let uv1_v = unpack2x16float(a1.uv0);
    let uv2_v = unpack2x16float(a2.uv0);
    let uvInterp = uv0_v * b0 + uv1_v * b1 + uv2_v * b2;
    let ddxUv = (uv0_v * db0_dx + uv1_v * db1_dx + uv2_v * db2_dx) * mat.uvTransform.xy;
    let ddyUv = (uv0_v * db0_dy + uv1_v * db1_dy + uv2_v * db2_dy) * mat.uvTransform.xy;
    let uv = uvInterp * mat.uvTransform.xy + mat.uvTransform.zw;
    texAlbedo = sampleAtlasGrad(mat.texBuckets0.x, mat.texLayers0.x, uv, ddxUv, ddyUv);
  }

  let vColor = unpack4x8unorm(a0.color) * b0 + unpack4x8unorm(a1.color) * b1 + unpack4x8unorm(a2.color) * b2;
  let localN = normalize(decodeOctNormal(a0.octNormal) * b0 + decodeOctNormal(a1.octNormal) * b1 + decodeOctNormal(a2.octNormal) * b2);
  // 3-mul invScaleSq normal transform — ZERO cofactor3x3!
  let N_f32 = normalize((inst.model * vec4f(localN * inst.bounds.xyz, 0.0)).xyz);
  let N = half3(N_f32);

  // PBR strictly 1.00x per visible pixel (100% parity with sketch_webgpu.js!)
  let base_color = half3(mat.baseColor.rgb * vColor.rgb) * texAlbedo.rgb;
  let roughness = clamp(half(mat.emissiveRough.w), half(0.04), half(1.0));
  let metallic = clamp(half(mat.metalParams.x), half(0.0), half(1.0));
  let clearcoat = half(mat.extra.y);
  let clearcoat_rough = clamp(half(mat.extra.z), half(0.04), half(1.0));
  let spec_factor = clamp(half(mat.extra.w), half(0.0), half(2.0));
  let env_w = half(frame.sun_color_env.w) * half(mat.metalParams.y);
  let emissive = half3(mat.emissiveRough.rgb);

  let to_eye = frame.eye_time.xyz - worldP;
  let eye_dist_sq = dot(to_eye, to_eye);
  let inv_eye_dist = inverseSqrt(max(eye_dist_sq, 1e-12));
  let V = half3(to_eye * inv_eye_dist);
  let L = half3(frame.sun_dir_strength.xyz);
  let H = normalize(L + V);

  let ndl = max(dot(N, L), half(0.0));
  let ndv = max(dot(N, V), half(0.001));
  let ndh = max(dot(N, H), half(0.0));
  let alphaR = roughness * roughness;
  let alpha2 = max(half(0.001), alphaR * alphaR);
  let denom = ndh * ndh * (alpha2 - half(1.0)) + half(1.0);
  let r_d = alphaR / max(denom, half(0.001));
  let D = (r_d * r_d) * half(0.3183099);
  let f0_base = mix(half3(half(0.04) * spec_factor), base_color, metallic);
  let omhv = half(1.0) - max(dot(H, V), half(0.0));
  let omhv2 = omhv * omhv;
  let F = f0_base + (half3(half(1.0)) - f0_base) * (omhv2 * omhv2 * omhv);
  let diff = base_color * (half(1.0) - metallic) * half(0.3183099);
  let spec = D * F * half(0.25);

  // Directional sun 4-tap PCF shadow map (gated on front-facing pixels!)
  var sun_shadow = half(1.0);
  if (frame.viewport_fog.w > 0.5 && ndl > half(0.0)) {
    let sp = frame.light_view_proj * vec4f(worldP + N_f32 * 0.03, 1.0);
    let suv = vec2f(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5);
    let sz = sp.z - 0.0018;
    if (suv.x > 0.002 && suv.x < 0.998 && suv.y > 0.002 && suv.y < 0.998 && sz > 0.0 && sz < 1.0) {
      let texel = 1.0 / 1024.0;
      let sz_c = clamp(sz, 0.0, 1.0);
      let s0 = textureSampleCompareLevel(shadow_map, shadow_sampler, clamp(suv + vec2f(-texel, -texel), vec2f(0.0), vec2f(1.0)), sz_c);
      let s1 = textureSampleCompareLevel(shadow_map, shadow_sampler, clamp(suv + vec2f( texel, -texel), vec2f(0.0), vec2f(1.0)), sz_c);
      let s2 = textureSampleCompareLevel(shadow_map, shadow_sampler, clamp(suv + vec2f(-texel,  texel), vec2f(0.0), vec2f(1.0)), sz_c);
      let s3 = textureSampleCompareLevel(shadow_map, shadow_sampler, clamp(suv + vec2f( texel,  texel), vec2f(0.0), vec2f(1.0)), sz_c);
      sun_shadow = half((s0 + s1 + s2 + s3) * 0.25);
    }
  }

  let sun_rgb = half3(frame.sun_color_env.rgb);
  var color = (diff + spec) * sun_rgb * (half(frame.sun_dir_strength.w) * ndl * sun_shadow);

  // Clearcoat specular lobe
  if (clearcoat > half(0.01)) {
    let ca2 = max(half(0.001), clearcoat_rough * clearcoat_rough);
    let cd = ndh * ndh * (ca2 - half(1.0)) + half(1.0);
    let r_cd = clearcoat_rough / max(cd, half(0.001));
    color += half3(clearcoat * (r_cd * r_cd) * half(0.3183099 * 0.25) * ndl * sun_shadow) * sun_rgb;
  }

  // Forward+ 128-bit wave-uniform punctual light loop
  if (total_lights > 0u) {
    for (var wi = 0u; wi < 4u; wi = wi + 1u) {
      var bits = mask[wi];
      let base_idx = wi << 5u;
      while (bits != 0u) {
        let bit = countTrailingZeros(bits);
        bits = bits & (bits - 1u);
        let light_idx = base_idx + bit;
        if (light_idx >= total_lights) { break; }
        let pos_r2 = lights[light_idx].pos_radius;
        let to_l = pos_r2.xyz - worldP;
        let dist_sq = dot(to_l, to_l);
        if (dist_sq < pos_r2.w && dist_sq > 1e-6) {
          let ndl_raw = dot(N_f32, to_l);
          if (ndl_raw > 0.0) {
            let inv_dist = inverseSqrt(dist_sq);
            let l_ndl = half(ndl_raw * inv_dist);
            let ld = half3(to_l * inv_dist);
            let dir_type = lights[light_idx].dir_type;
            var spot_atten = half(1.0);
            if (dir_type.w > 0.5) {
              let cone_sh = lights[light_idx].cone_shadow;
              let s_cos = dot(-ld, half3(dir_type.xyz));
              spot_atten = smoothstep(half(cone_sh.y), half(cone_sh.x), s_cos);
              if (cone_sh.z > 0.5) {
                spot_atten = spot_atten * mix(half(1.0), sun_shadow, half(0.85));
              }
            }
            let col_invr = lights[light_idx].color_intensity;
            let fall = max(half(0.0), half(1.0) - half((dist_sq * inv_dist) * col_invr.w));
            let atten = spot_atten * (fall * fall) / (half(1.0) + half(dist_sq * 0.25));
            if (atten > half(0.0001)) {
              let lH = normalize(ld + V);
              let l_ndh = max(dot(N, lH), half(0.0));
              let l_denom = l_ndh * l_ndh * (alpha2 - half(1.0)) + half(1.0);
              let l_rd = alphaR / max(l_denom, half(0.001));
              let l_D = (l_rd * l_rd) * half(0.3183099);
              let l_om = half(1.0) - max(dot(lH, V), half(0.0));
              let l_om2 = l_om * l_om;
              let l_F = f0_base + (half3(half(1.0)) - f0_base) * (l_om2 * l_om2 * l_om);
              let l_spec = l_D * l_F * half(0.25);
              color += (diff + l_spec) * half3(col_invr.rgb) * (atten * l_ndl);
            }
          }
        }
      }
    }
  }

  // IBL SH9 irradiance + PMREM specular reflection + emissive
  let hemi_fallback = mix(half3(frame.sky_horizon.rgb), half3(frame.sky_zenith.rgb), clamp(N.y * half(0.5) + half(0.5), half(0.0), half(1.0)));
  let sh_irr = select(hemi_fallback, eval_sh9(N) * half(frame.ibl_params.y), frame.ibl_params.x > 0.5);
  let R = reflect(-V, N);
  let env_refl = eval_pmrem_env(R, roughness);
  let omv = half(1.0) - ndv;
  let omv2 = omv * omv;
  let env_fresnel = f0_base + (max(half3(half(1.0) - roughness), f0_base) - f0_base) * (omv2 * omv2 * omv);
  color += base_color * (half(1.0) - metallic) * sh_irr * env_w + env_fresnel * env_refl * env_w + emissive;

  // Exponential aerial distance fog with subtle Mie sun scatter
  if (frame.viewport_fog.z > 0.00001) {
    let fog_dist = eye_dist_sq * inv_eye_dist;
    let fog_t = half(1.0) - exp(-min(half(fog_dist * frame.viewport_fog.z), half(20.0)));
    let m_dot = max(dot(-V, L), half(0.0));
    let m2 = m_dot * m_dot;
    let mie = (m2 * m2 * m2) * half(0.25);
    let fog_col = half3(frame.sky_horizon.rgb) + sun_rgb * (mie * half(frame.sun_dir_strength.w * 0.2));
    color = mix(color, fog_col, clamp(fog_t, half(0.0), half(0.92)));
  }

  return vec4f(vec3f(max(color, half3(half(0.0)))), 1.0);
}
`;
}

function _flintBuildVisComputeResolveWGSL(useF16, useSubgroups) {
  return _flintBuildVisResolveCoreWGSL(useF16, useSubgroups) + /* wgsl */ `
@group(0) @binding(12) var hdrOut: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn resolveVis(@builtin(global_invocation_id) gid: vec3u) {
  let dims = textureDimensions(visTex);
  let pixel = min(gid.xy, dims - vec2u(1u));
  let color = resolvePixel(pixel, dims);
  if (gid.x < dims.x && gid.y < dims.y) {
    textureStore(hdrOut, vec2i(gid.xy), color);
  }
}
`;
}

function _flintBuildVisRenderResolveWGSL(useF16, useSubgroups) {
  return _flintBuildVisResolveCoreWGSL(useF16, useSubgroups) + /* wgsl */ `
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
}

const FLINT_VISBUFFER_COMPUTE_RESOLVE_WGSL = _flintBuildVisComputeResolveWGSL(false, false);
const FLINT_VISBUFFER_RENDER_RESOLVE_WGSL = _flintBuildVisRenderResolveWGSL(false, false);

function createFlintVisBuffer(device, opts = {}) {
  // Standard-Z (`reversedZ: false`) default parity with `sketch_webgpu.js`!
  const reversedZ = Boolean(opts.reversedZ);
  const depthFormat = opts.depthFormat || "depth32float";
  const hdrFormat = opts.hdrFormat || "rgba16float";
  const depthCompare = reversedZ ? "greater" : "less";
  const supportsF16 = opts.f16 !== false && Boolean(device.features?.has?.("shader-f16"));
  const supportsSubgroups = opts.useSubgroups !== false && Boolean(device.features?.has?.("subgroups"));

  // Standalone fallback dummy resources (when invoked without sketch_webgpu.js lighting/shadows)
  const dummyLightsBuf = device.createBuffer({
    label: "flint-vis-dummy-lights",
    size: 128 * 64,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const dummyClusterMasksBuf = device.createBuffer({
    label: "flint-vis-dummy-cluster-masks",
    size: 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
  });
  const dummyClusterParamsBuf = device.createBuffer({
    label: "flint-vis-dummy-cluster-params",
    size: 96,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  const dummyShadowTex = device.createTexture({
    label: "flint-vis-dummy-shadow",
    size: [1, 1, 1],
    format: "depth16unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const dummyShadowView = dummyShadowTex.createView();
  const dummyShadowSampler = device.createSampler({ magFilter: "linear", minFilter: "linear", compare: "less" });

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

  // Mode B Pass 2: Compute Resolve (8x8 WG -> rgba16float HDR, EXACTLY 8 storage buffers!)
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
      { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 8, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 9, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
      { binding: 10, visibility: GPUShaderStage.COMPUTE, texture: { sampleType: "depth" } },
      { binding: 11, visibility: GPUShaderStage.COMPUTE, sampler: { type: "comparison" } },
      { binding: 12, visibility: GPUShaderStage.COMPUTE, storageTexture: { access: "write-only", format: "rgba16float" } },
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
    code: _flintBuildVisComputeResolveWGSL(supportsF16, supportsSubgroups),
  });
  const computeResolvePipeline = device.createComputePipeline({
    label: "flint-visbuffer-compute-resolve-pipeline",
    layout: device.createPipelineLayout({ bindGroupLayouts: [resolveG0ComputeBgl, resolveG1Bgl] }),
    compute: { module: computeResolveModule, entryPoint: "resolveVis" },
  });

  // Fullscreen Render Resolve for `rg11b10ufloat` / `rgba16float` (with optional depth attachment for inline mainPass!)
  let renderResolveBgl = null;
  let renderResolveMod = null;
  const renderResolvePipelines = new Map();
  function _getRenderResolvePipeline(fmt, withDepthFormat = null) {
    const key = `${fmt}|${withDepthFormat || "none"}`;
    let p = renderResolvePipelines.get(key);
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
            { binding: 7, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
            { binding: 8, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
            { binding: 9, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
            { binding: 10, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth" } },
            { binding: 11, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "comparison" } },
          ],
        });
      }
      if (!renderResolveMod) {
        renderResolveMod = device.createShaderModule({
          label: "flint-visbuffer-render-resolve",
          code: _flintBuildVisRenderResolveWGSL(supportsF16, supportsSubgroups),
        });
      }
      const desc = {
        label: `flint-visbuffer-render-resolve-${key}`,
        layout: device.createPipelineLayout({ bindGroupLayouts: [renderResolveBgl, resolveG1Bgl] }),
        vertex: { module: renderResolveMod, entryPoint: "vs_full" },
        fragment: { module: renderResolveMod, entryPoint: "fs_resolve", targets: [{ format: fmt }] },
        primitive: { topology: "triangle-list" },
      };
      if (withDepthFormat) {
        desc.depthStencil = { format: withDepthFormat, depthWriteEnabled: false, depthCompare: "always" };
      }
      p = device.createRenderPipeline(desc);
      renderResolvePipelines.set(key, p);
    }
    return p;
  }

  // Managed VisBuffer + optional HDR target textures (resized on demand)
  let texW = 0, texH = 0;
  let visTexture = null, visView = null;
  let hdrTexture = null, hdrView = null;
  let texVersion = 0;

  function ensureTargets(width, height, allocateHdr = true) {
    const w = Math.max(1, width | 0);
    const h = Math.max(1, height | 0);
    if (texW === w && texH === h && visTexture && (!allocateHdr || hdrTexture)) {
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
    if (allocateHdr) {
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
    } else {
      hdrTexture = hdrView = null;
    }
    texW = w;
    texH = h;
    texVersion++;
    return { visTexture, visView, hdrTexture, hdrView, width: w, height: h };
  }

  // Cached bind groups & camera-invariant render bundles per MegaBuffer instance
  const bgCache = new WeakMap();
  function _getMegaBindings(megaBuffer, frameBufOverride = null) {
    const res = megaBuffer.getGpuResources();
    const activeFrameBuf = frameBufOverride || res.cameraBuf;
    let entry = bgCache.get(megaBuffer);
    if (!entry || entry.geomVer !== res.geometryVersion || entry.frameBuf !== activeFrameBuf) {
      const geomBg = device.createBindGroup({
        label: "flint-vis-geom-bg",
        layout: geomPullBgl,
        entries: [
          { binding: 0, resource: { buffer: activeFrameBuf } },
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
        frameBuf: activeFrameBuf,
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

  function _getRenderResolveG0(res, targetOpts) {
    const fBuf = targetOpts.frameBuffer || res.cameraBuf;
    const lBuf = targetOpts.lightBuffer || dummyLightsBuf;
    const cmBuf = targetOpts.clusterMasksBuffer || dummyClusterMasksBuf;
    const cpBuf = targetOpts.clusterParamsBuffer || dummyClusterParamsBuf;
    const shView = targetOpts.shadowView || dummyShadowView;
    const shSamp = targetOpts.shadowSampler || dummyShadowSampler;
    const key = `${res.geometryVersion}|${res.atlasVersion}|${texVersion}|${fBuf === res.cameraBuf ? 0 : 1}|${lBuf === dummyLightsBuf ? 0 : 1}`;
    if (
      !cachedRenderG0 ||
      cachedRenderKey !== key ||
      cachedRenderG0._fBuf !== fBuf ||
      cachedRenderG0._lBuf !== lBuf ||
      cachedRenderG0._cmBuf !== cmBuf ||
      cachedRenderG0._shView !== shView
    ) {
      const views = res.atlas.getViews();
      cachedRenderG0 = device.createBindGroup({
        label: "flint-vis-resolve-render-g0",
        layout: renderResolveBgl,
        entries: [
          { binding: 0, resource: { buffer: fBuf } },
          { binding: 1, resource: visView },
          { binding: 2, resource: { buffer: res.matBuf } },
          { binding: 3, resource: views[0] },
          { binding: 4, resource: views[1] },
          { binding: 5, resource: views[2] },
          { binding: 6, resource: res.atlas.sampler },
          { binding: 7, resource: { buffer: lBuf } },
          { binding: 8, resource: { buffer: cmBuf } },
          { binding: 9, resource: { buffer: cpBuf } },
          { binding: 10, resource: shView },
          { binding: 11, resource: shSamp },
        ],
      });
      cachedRenderG0._fBuf = fBuf;
      cachedRenderG0._lBuf = lBuf;
      cachedRenderG0._cmBuf = cmBuf;
      cachedRenderG0._shView = shView;
      cachedRenderKey = key;
    }
    return cachedRenderG0;
  }

  // Mode A: Encode Zero-Color Position-Only Depth Prepass (1 drawIndirect)
  function encodeDepthPrepass(encoder, megaBuffer, depthView, passOpts = {}) {
    const { res, entry } = _getMegaBindings(megaBuffer, passOpts.frameBuffer || null);
    if (res.workItemCount <= 0) return false;
    const clearDepth = passOpts.clearDepth !== undefined ? passOpts.clearDepth : (reversedZ ? 0.0 : 1.0);
    const loadOp = passOpts.loadOp || "clear";
    const pass = encoder.beginRenderPass({
      label: passOpts.label || "flint-depth-prepass",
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
    const { res, entry } = _getMegaBindings(megaBuffer, passOpts.frameBuffer || null);
    if (res.workItemCount <= 0) return null;
    const targets = ensureTargets(width, height, passOpts.allocateHdr !== false);
    const clearDepth = passOpts.clearDepth !== undefined ? passOpts.clearDepth : (reversedZ ? 0.0 : 1.0);
    const loadOp = passOpts.loadOp || "clear";
    const pass = encoder.beginRenderPass({
      label: passOpts.label || "visRaster",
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

  // Inline fullscreen VisBuffer Resolve inside an existing renderPass (zero extra pass split!)
  function drawVisResolve(renderPass, megaBuffer, targetOpts = {}) {
    const { res, entry } = _getMegaBindings(megaBuffer, targetOpts.frameBuffer || null);
    if (!visView || texW < 1 || texH < 1) return false;
    const outFmt = targetOpts.hdrFormat || hdrFormat;
    const withDepth = targetOpts.depthFormat || null;
    const rPipe = _getRenderResolvePipeline(outFmt, withDepth);
    const g0 = _getRenderResolveG0(res, targetOpts);
    renderPass.setPipeline(rPipe);
    renderPass.setBindGroup(0, g0);
    renderPass.setBindGroup(1, entry.resolveG1);
    renderPass.draw(3);
    return true;
  }

  // Mode B Pass 2: Single Compute Resolve (8x8 WG -> rgba16float HDR) or Render Resolve (rg11b10ufloat)
  function encodeVisResolve(encoder, megaBuffer, targetOpts = {}) {
    const { res, entry } = _getMegaBindings(megaBuffer, targetOpts.frameBuffer || null);
    if (!visView || texW < 1 || texH < 1) return false;
    const outView = targetOpts.hdrView || hdrView;
    const outFmt = targetOpts.hdrFormat || hdrFormat;
    const views = res.atlas.getViews();

    if (outFmt === "rgba16float" && targetOpts.forceRenderResolve !== true) {
      const fBuf = targetOpts.frameBuffer || res.cameraBuf;
      const lBuf = targetOpts.lightBuffer || dummyLightsBuf;
      const cmBuf = targetOpts.clusterMasksBuffer || dummyClusterMasksBuf;
      const cpBuf = targetOpts.clusterParamsBuffer || dummyClusterParamsBuf;
      const shView = targetOpts.shadowView || dummyShadowView;
      const shSamp = targetOpts.shadowSampler || dummyShadowSampler;
      const key = `${res.geometryVersion}|${res.atlasVersion}|${texVersion}|${outView === hdrView ? 0 : 1}`;
      if (
        !cachedComputeG0 ||
        cachedComputeKey !== key ||
        outView !== hdrView ||
        cachedComputeG0._fBuf !== fBuf ||
        cachedComputeG0._lBuf !== lBuf ||
        cachedComputeG0._cmBuf !== cmBuf ||
        cachedComputeG0._shView !== shView
      ) {
        cachedComputeG0 = device.createBindGroup({
          label: "flint-vis-resolve-compute-g0",
          layout: resolveG0ComputeBgl,
          entries: [
            { binding: 0, resource: { buffer: fBuf } },
            { binding: 1, resource: visView },
            { binding: 2, resource: { buffer: res.matBuf } },
            { binding: 3, resource: views[0] },
            { binding: 4, resource: views[1] },
            { binding: 5, resource: views[2] },
            { binding: 6, resource: res.atlas.sampler },
            { binding: 7, resource: { buffer: lBuf } },
            { binding: 8, resource: { buffer: cmBuf } },
            { binding: 9, resource: { buffer: cpBuf } },
            { binding: 10, resource: shView },
            { binding: 11, resource: shSamp },
            { binding: 12, resource: outView },
          ],
        });
        cachedComputeG0._fBuf = fBuf;
        cachedComputeG0._lBuf = lBuf;
        cachedComputeG0._cmBuf = cmBuf;
        cachedComputeG0._shView = shView;
        cachedComputeKey = key;
      }
      const cPass = encoder.beginComputePass({ label: targetOpts.label || "visResolve" });
      cPass.setPipeline(computeResolvePipeline);
      cPass.setBindGroup(0, cachedComputeG0);
      cPass.setBindGroup(1, entry.resolveG1);
      cPass.dispatchWorkgroups(Math.ceil(texW / 8), Math.ceil(texH / 8));
      cPass.end();
      return true;
    }

    // Fullscreen fragment resolve path for `rg11b10ufloat` HDR render target
    const rPipe = _getRenderResolvePipeline(outFmt, null);
    const g0 = _getRenderResolveG0(res, targetOpts);
    const rPass = encoder.beginRenderPass({
      label: targetOpts.label || "visResolve",
      colorAttachments: [{
        view: outView,
        loadOp: "clear",
        storeOp: "store",
        clearValue: [0, 0, 0, 1],
      }],
    });
    rPass.setPipeline(rPipe);
    rPass.setBindGroup(0, g0);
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
    dummyLightsBuf.destroy();
    dummyClusterMasksBuf.destroy();
    dummyClusterParamsBuf.destroy();
    dummyShadowTex.destroy();
    visTexture = visView = hdrTexture = hdrView = null;
    cachedComputeG0 = cachedRenderG0 = null;
  }

  return {
    selectMode: flintSelectVisMode,
    ensureTargets,
    encodeDepthPrepass,
    encodeVisRaster,
    encodeVisResolve,
    drawVisResolve,
    encodeAdaptive,
    getTargets: () => ({ visTexture, visView, hdrTexture, hdrView, width: texW, height: texH }),
    reversedZ,
    hdrFormat,
    supportsF16,
    supportsSubgroups,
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
    FLINT_DEPTH_PREPASS_WGSL,
    FLINT_VISBUFFER_RASTER_WGSL,
    FLINT_VISBUFFER_COMPUTE_RESOLVE_WGSL,
    FLINT_VISBUFFER_RENDER_RESOLVE_WGSL,
    flintSelectVisMode,
    createFlintVisBuffer,
  };
}
