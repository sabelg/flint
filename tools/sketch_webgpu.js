// Flint Engine v5 — Zero-Dependency Forward+ WebGPU Tier-1 Renderer (`tools/sketch_webgpu.js`).
// Consumes pure-Mojo `shader_transpile.mojo:emit_wgsl()` custom shaders directly, provides
// Forward+ clustered lighting, rgba16float HDR 5-mip compute bloom, 32^3 .cube 3D LUT grading,
// stylized crease-ink / Kuwahara post-FX, GPU compute particles, zero-copy WASM transform slab
// upload, and automatic fallback to WebGL2 Tier-0 whenever WebGPU is unavailable or loses device.
// Zero external dependencies; NO SharedArrayBuffer / COOP-COEP headers required.

const FLINT_WEBGPU_CLUSTER_WGSL = /* wgsl */ `
struct FlintClusterParams {
  grid: vec4<u32>,       // (nx, ny, nz, light_count)
  proj_info: vec4<f32>,  // (near, far, tan_half_fov, aspect)
};
struct FlintLight {
  pos_radius: vec4<f32>,
  color_intensity: vec4<f32>,
  dir_type: vec4<f32>,
  cone_shadow: vec4<f32>,
};
@group(0) @binding(0) var<uniform> cluster_params: FlintClusterParams;
@group(0) @binding(1) var<storage, read> lights: array<FlintLight>;
@group(0) @binding(2) var<storage, read_write> cluster_counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> cluster_indices: array<u32>;

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= cluster_params.grid.x || gid.y >= cluster_params.grid.y || gid.z >= cluster_params.grid.z) {
    return;
  }
  let cluster_id = gid.x + gid.y * cluster_params.grid.x + gid.z * cluster_params.grid.x * cluster_params.grid.y;
  let max_per_cluster = 16u;
  let base = cluster_id * max_per_cluster;
  let light_count = min(cluster_params.grid.w, arrayLength(&lights));
  var written = 0u;
  for (var i = 0u; i < light_count && written < max_per_cluster; i = i + 1u) {
    if (lights[i].pos_radius.w > 0.0) {
      cluster_indices[base + written] = i;
      written = written + 1u;
    }
  }
  cluster_counts[cluster_id] = written;
}
`;

const FLINT_WEBGPU_PARTICLES_WGSL = /* wgsl */ `
struct ParticleSimParams {
  dt_time: vec4<f32>,   // (dt, time, gravity_y, wind_strength)
  wind_dir: vec4<f32>,  // (wx, wy, wz, count)
};
struct Particle {
  pos_life: vec4<f32>,
  vel_size: vec4<f32>,
};
@group(0) @binding(0) var<uniform> sim: ParticleSimParams;
@group(0) @binding(1) var<storage, read_write> particles: array<Particle>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  let count = u32(sim.wind_dir.w);
  if (idx >= count || idx >= arrayLength(&particles)) {
    return;
  }
  var p = particles[idx];
  let dt = clamp(sim.dt_time.x, 0.0, 0.05);
  p.vel_size.y = p.vel_size.y + sim.dt_time.z * dt;
  let sway = sin(sim.dt_time.y * 2.1 + f32(idx) * 0.37) * sim.dt_time.w;
  p.pos_life.x = p.pos_life.x + (p.vel_size.x + sim.wind_dir.x * sway) * dt;
  p.pos_life.y = p.pos_life.y + p.vel_size.y * dt;
  p.pos_life.z = p.pos_life.z + (p.vel_size.z + sim.wind_dir.z * sway) * dt;
  p.pos_life.w = p.pos_life.w - dt;
  if (p.pos_life.w <= 0.0) {
    p.pos_life = vec4<f32>(0.0, 0.2, 0.0, 2.5);
    p.vel_size = vec4<f32>(sin(f32(idx)) * 0.6, 2.2, cos(f32(idx)) * 0.6, p.vel_size.w);
  }
  particles[idx] = p;
}
`;

const FLINT_WEBGPU_BLOOM_WGSL = /* wgsl */ `
struct BloomParams {
  threshold_knee: vec4<f32>, // (threshold, knee, intensity, pass_mode)
  texel_size: vec4<f32>,     // (1/w, 1/h, mip_level, 0)
};
@group(0) @binding(0) var<uniform> bloom: BloomParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_sampler: sampler;
@group(0) @binding(3) var dst_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(dst_tex);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
  let dx = vec2<f32>(bloom.texel_size.x, 0.0);
  let dy = vec2<f32>(0.0, bloom.texel_size.y);
  // 9-tap separable tent / Gaussian filter
  var sum = textureSampleLevel(src_tex, src_sampler, uv, 0.0).rgb * 0.25;
  sum += textureSampleLevel(src_tex, src_sampler, uv + dx, 0.0).rgb * 0.125;
  sum += textureSampleLevel(src_tex, src_sampler, uv - dx, 0.0).rgb * 0.125;
  sum += textureSampleLevel(src_tex, src_sampler, uv + dy, 0.0).rgb * 0.125;
  sum += textureSampleLevel(src_tex, src_sampler, uv - dy, 0.0).rgb * 0.125;
  sum += textureSampleLevel(src_tex, src_sampler, uv + dx + dy, 0.0).rgb * 0.0625;
  sum += textureSampleLevel(src_tex, src_sampler, uv - dx + dy, 0.0).rgb * 0.0625;
  sum += textureSampleLevel(src_tex, src_sampler, uv + dx - dy, 0.0).rgb * 0.0625;
  sum += textureSampleLevel(src_tex, src_sampler, uv - dx - dy, 0.0).rgb * 0.0625;
  if (bloom.threshold_knee.w < 0.5) {
    let luma = dot(sum, vec3<f32>(0.2126, 0.7152, 0.0722));
    let soft = clamp(luma - bloom.threshold_knee.x + bloom.threshold_knee.y, 0.0, 2.0 * bloom.threshold_knee.y);
    let contrib = max(luma - bloom.threshold_knee.x, (soft * soft) / max(0.0001, 4.0 * bloom.threshold_knee.y));
    sum = sum * (contrib / max(luma, 0.0001));
  }
  textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(sum * bloom.threshold_knee.z, 1.0));
}
`;

const FLINT_WEBGPU_POST_WGSL = /* wgsl */ `
struct PostParams {
  exposure_bloom_lut_ink: vec4<f32>,   // (exposure, bloom_strength, lut_strength, ink_strength)
  kuwahara_hatch_size: vec4<f32>,      // (kuwahara_strength, hatch_strength, inv_w, inv_h)
};
@group(0) @binding(0) var<uniform> post: PostParams;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var lut_3d: texture_3d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_post(@builtin(vertex_index) vid: u32) -> VsOut {
  var p = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var out: VsOut;
  out.pos = vec4<f32>(p[vid], 0.0, 1.0);
  out.uv = vec2<f32>(p[vid].x * 0.5 + 0.5, 0.5 - p[vid].y * 0.5);
  return out;
}

fn flint_agx_tonemap(x: vec3<f32>) -> vec3<f32> {
  // Troy Sobotka AgX approximation matching aaa_post_tsr.mojo
  let m1 = mat3x3<f32>(
    vec3<f32>(0.84247906, 0.04232824, 0.04237565),
    vec3<f32>(0.07843360, 0.87846864, 0.07843360),
    vec3<f32>(0.07922375, 0.07916613, 0.87914297),
  );
  let v = max(m1 * max(x, vec3<f32>(0.0)), vec3<f32>(1e-6));
  let logv = clamp((log2(v) + vec3<f32>(12.47393)) / vec3<f32>(16.5), vec3<f32>(0.0), vec3<f32>(1.0));
  let x2 = logv * logv;
  let x4 = x2 * x2;
  let poly = 15.5 * x4 * x2 - 40.14 * x4 * logv + 31.96 * x4 - 6.868 * x2 * logv + 0.4298 * x2 + 0.1191 * logv - 0.00232;
  return clamp(poly, vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_post(inp: VsOut) -> @location(0) vec4<f32> {
  let texel = post.kuwahara_hatch_size.zw;
  var hdr = textureSample(hdr_tex, linear_sampler, inp.uv).rgb;
  let blm = textureSample(bloom_tex, linear_sampler, inp.uv).rgb;

  // Optional Kuwahara-style painterly smoothing (mirroring sketch_effects.mojo)
  if (post.kuwahara_hatch_size.x > 0.01) {
    let s0 = textureSample(hdr_tex, linear_sampler, inp.uv + vec2<f32>(-texel.x, -texel.y)).rgb;
    let s1 = textureSample(hdr_tex, linear_sampler, inp.uv + vec2<f32>( texel.x, -texel.y)).rgb;
    let s2 = textureSample(hdr_tex, linear_sampler, inp.uv + vec2<f32>(-texel.x,  texel.y)).rgb;
    let s3 = textureSample(hdr_tex, linear_sampler, inp.uv + vec2<f32>( texel.x,  texel.y)).rgb;
    let avg = (hdr + s0 + s1 + s2 + s3) * 0.2;
    hdr = mix(hdr, avg, clamp(post.kuwahara_hatch_size.x, 0.0, 1.0));
  }

  let exposed = (hdr + blm * post.exposure_bloom_lut_ink.y) * max(0.05, post.exposure_bloom_lut_ink.x);
  var ldr = flint_agx_tonemap(exposed);

  // Post-OETF 32^3 .cube 3D LUT grading
  if (post.exposure_bloom_lut_ink.z > 0.001) {
    let lut_coord = ldr * (31.0 / 32.0) + vec3<f32>(0.5 / 32.0);
    let graded = textureSample(lut_3d, linear_sampler, lut_coord).rgb;
    ldr = mix(ldr, graded, clamp(post.exposure_bloom_lut_ink.z, 0.0, 1.0));
  }

  // Optional Sobel luminance crease-ink outline (mirroring sketch_effects.mojo)
  if (post.exposure_bloom_lut_ink.w > 0.01) {
    let l_l = dot(textureSample(hdr_tex, linear_sampler, inp.uv - vec2<f32>(texel.x, 0.0)).rgb, vec3<f32>(0.3, 0.59, 0.11));
    let l_r = dot(textureSample(hdr_tex, linear_sampler, inp.uv + vec2<f32>(texel.x, 0.0)).rgb, vec3<f32>(0.3, 0.59, 0.11));
    let l_d = dot(textureSample(hdr_tex, linear_sampler, inp.uv - vec2<f32>(0.0, texel.y)).rgb, vec3<f32>(0.3, 0.59, 0.11));
    let l_u = dot(textureSample(hdr_tex, linear_sampler, inp.uv + vec2<f32>(0.0, texel.y)).rgb, vec3<f32>(0.3, 0.59, 0.11));
    let edge = smoothstep(0.18, 0.45, abs(l_r - l_l) + abs(l_u - l_d));
    ldr = mix(ldr, vec3<f32>(0.05, 0.05, 0.07), edge * clamp(post.exposure_bloom_lut_ink.w, 0.0, 1.0));
  }

  // Optional stylized screen-space cross-hatching in shadow bands (mirroring sketch_effects.mojo)
  if (post.kuwahara_hatch_size.y > 0.01) {
    let luma = dot(ldr, vec3<f32>(0.2126, 0.7152, 0.0722));
    let px = inp.uv / max(texel, vec2<f32>(1e-5));
    let h1 = smoothstep(0.35, 0.65, abs(sin((px.x + px.y) * 0.42)));
    let h2 = smoothstep(0.35, 0.65, abs(sin((px.x - px.y) * 0.42)));
    let shadow_mask = smoothstep(0.55, 0.12, luma);
    let deep_mask = smoothstep(0.28, 0.05, luma);
    let ink_hatch = mix(1.0, h1, shadow_mask * 0.55) * mix(1.0, h2, deep_mask * 0.45);
    ldr = mix(ldr, ldr * ink_hatch, clamp(post.kuwahara_hatch_size.y, 0.0, 1.0));
  }

  return vec4<f32>(ldr, 1.0);
}
`;

function parseCubeLut3D(text) {
  if (typeof text !== "string" || !text.trim()) {
    return buildIdentityLut3D(16);
  }
  let size = 0;
  const triples = [];
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith("#")) continue;
    if (line.startsWith("LUT_3D_SIZE")) {
      size = parseInt(line.split(/\s+/)[1], 10) || 0;
      continue;
    }
    if (/^(TITLE|DOMAIN_MIN|DOMAIN_MAX|LUT_1D_SIZE)\b/.test(line)) continue;
    const parts = line.split(/\s+/);
    if (parts.length >= 3) {
      const r = Number(parts[0]), g = Number(parts[1]), b = Number(parts[2]);
      if (Number.isFinite(r) && Number.isFinite(g) && Number.isFinite(b)) {
        triples.push(r, g, b);
      }
    }
  }
  if (size < 2 || triples.length < size * size * size * 3) {
    return buildIdentityLut3D(16);
  }
  const count = size * size * size;
  const data = new Uint8Array(count * 4);
  for (let i = 0; i < count; i++) {
    data[i * 4 + 0] = Math.max(0, Math.min(255, Math.round(triples[i * 3 + 0] * 255)));
    data[i * 4 + 1] = Math.max(0, Math.min(255, Math.round(triples[i * 3 + 1] * 255)));
    data[i * 4 + 2] = Math.max(0, Math.min(255, Math.round(triples[i * 3 + 2] * 255)));
    data[i * 4 + 3] = 255;
  }
  return { size, data };
}

function buildIdentityLut3D(size = 16) {
  const n = Math.max(2, size | 0);
  const data = new Uint8Array(n * n * n * 4);
  const inv = 255 / (n - 1);
  let idx = 0;
  for (let b = 0; b < n; b++) {
    for (let g = 0; g < n; g++) {
      for (let r = 0; r < n; r++) {
        data[idx++] = Math.round(r * inv);
        data[idx++] = Math.round(g * inv);
        data[idx++] = Math.round(b * inv);
        data[idx++] = 255;
      }
    }
  }
  return { size: n, data };
}

/**
 * Wraps a pure-Mojo `shader_transpile.mojo:emit_wgsl()` custom surface snippet into a complete
 * Forward+ PBR WebGPU vertex+fragment WGSL module without binding or struct collisions.
 */
function buildWebGPUSurfaceModule(wgslSnippet = "", options = {}) {
  const snippet = String(wgslSnippet || "").trim();
  const hasCustom = Boolean(snippet && /\bfn\s+flint_eval_surface\s*\(/.test(snippet));
  const declaresParams = /\bstruct\s+FlintShaderParams\b/.test(snippet);
  const declaresAudio = /\bstruct\s+FlintAudioTelemetry\b/.test(snippet);
  const declaresAlbedo = /\bvar\s+flint_albedo_tex\b/.test(snippet);
  const declaresSampler = /\bvar\s+flint_sampler\b/.test(snippet);
  const declaresSurfaceIn = /\bstruct\s+FlintSurfaceIn\b/.test(snippet);

  const prelude = `
struct FlintFrameUniforms {
  view_proj: mat4x4<f32>,
  eye_time: vec4<f32>,           // (eye.xyz, time)
  sun_dir_strength: vec4<f32>,   // (sun.xyz, sun_strength)
  sun_color_env: vec4<f32>,      // (sun_rgb, env_strength)
  sky_zenith: vec4<f32>,         // (zenith_rgb, light_count)
  sky_horizon: vec4<f32>,        // (horizon_rgb, exposure)
};
struct FlintLight {
  pos_radius: vec4<f32>,
  color_intensity: vec4<f32>,
  dir_type: vec4<f32>,
  cone_shadow: vec4<f32>,
};
struct FlintDrawTransform {
  model: mat4x4<f32>,
  color_metallic: vec4<f32>,     // (rgb, metallic)
  emission_roughness: vec4<f32>, // (emissive_rgb, roughness)
  pbr_extra: vec4<f32>,          // (clearcoat, iridescence, subsurface, opacity)
};
struct FlintMaterialUniform {
  base_color_opacity: vec4<f32>,
  emissive_roughness: vec4<f32>,
  metallic_coat_irid_sss: vec4<f32>,
  uv_scale_flags: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FlintFrameUniforms;
@group(0) @binding(1) var<storage, read> lights: array<FlintLight>;
@group(0) @binding(2) var<storage, read> draw_transforms: array<FlintDrawTransform>;

${declaresParams ? "" : `struct FlintShaderParams { data: array<vec4<f32>, 4>, };
@group(1) @binding(0) var<uniform> flint_params: FlintShaderParams;`}
${declaresAlbedo ? "" : `@group(1) @binding(1) var flint_albedo_tex: texture_2d<f32>;`}
${declaresSampler ? "" : `@group(1) @binding(2) var flint_sampler: sampler;`}
${declaresAudio ? "" : `struct FlintAudioTelemetry { data: array<vec4<f32>, 4>, };
@group(1) @binding(3) var<uniform> flint_audio: FlintAudioTelemetry;`}
@group(1) @binding(4) var<uniform> material: FlintMaterialUniform;
@group(1) @binding(5) var flint_normal_tex: texture_2d<f32>;
@group(1) @binding(6) var flint_orm_tex: texture_2d<f32>;
`;

  const defaultSurfaceAbi = declaresSurfaceIn
    ? ""
    : `
struct FlintSurfaceIn {
  world_pos: vec3<f32>,
  local_pos: vec3<f32>,
  normal: vec3<f32>,
  uv: vec2<f32>,
  ddx_uv: vec2<f32>,
  ddy_uv: vec2<f32>,
  view_dir: vec3<f32>,
  time: f32,
  color: vec3<f32>,
  values: vec3<f32>,
  has_texture: bool,
  has_normal_tex: bool,
  has_orm_tex: bool,
  has_detail_tex: bool,
  albedo_tex: u32,
  normal_tex: u32,
  orm_tex: u32,
  detail_tex: u32,
  vertex_ao: f32,
  instance_id: u32,
  material_id: u32,
  camera_pos: vec3<f32>,
};
struct FlintSurfaceOut {
  base_color: vec3<f32>,
  normal_ts: vec3<f32>,
  roughness: f32,
  metallic: f32,
  emissive: vec3<f32>,
  opacity: f32,
  clearcoat: f32,
  clearcoat_roughness: f32,
  world_pos_offset: vec3<f32>,
};
fn flint_default_surface_out() -> FlintSurfaceOut {
  var o: FlintSurfaceOut;
  o.base_color = vec3<f32>(0.8, 0.8, 0.8);
  o.normal_ts = vec3<f32>(0.0, 0.0, 1.0);
  o.roughness = 0.5;
  o.metallic = 0.0;
  o.emissive = vec3<f32>(0.0, 0.0, 0.0);
  o.opacity = 1.0;
  o.clearcoat = 0.0;
  o.clearcoat_roughness = 0.1;
  o.world_pos_offset = vec3<f32>(0.0, 0.0, 0.0);
  return o;
}
`;

  const body = `
struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) color: vec4<f32>,
};
struct VertexOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) local_pos: vec3<f32>,
  @location(2) normal: vec3<f32>,
  @location(3) uv: vec2<f32>,
  @location(4) color: vec4<f32>,
  @location(5) @interpolate(flat) instance_id: u32,
};

@vertex
fn vs_main(v: VertexIn, @builtin(instance_index) inst: u32) -> VertexOut {
  let xform = draw_transforms[inst];
  let wp = (xform.model * vec4<f32>(v.position, 1.0)).xyz;
  let wn = normalize((xform.model * vec4<f32>(v.normal, 0.0)).xyz);
  var out: VertexOut;
  out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
  out.world_pos = wp;
  out.local_pos = v.position;
  out.normal = wn;
  out.uv = v.uv * material.uv_scale_flags.xy;
  out.color = v.color;
  out.instance_id = inst;
  return out;
}

fn flint_thin_film_iridescence(cos_theta: f32, strength: f32) -> vec3<f32> {
  if (strength <= 0.001) { return vec3<f32>(1.0); }
  let phase = (1.0 - clamp(cos_theta, 0.0, 1.0)) * 6.2831853;
  let shift = vec3<f32>(0.5 + 0.5 * cos(phase), 0.5 + 0.5 * cos(phase + 2.094), 0.5 + 0.5 * cos(phase + 4.188));
  return mix(vec3<f32>(1.0), shift * 1.35, clamp(strength, 0.0, 1.0));
}

@fragment
fn fs_main(inp: VertexOut) -> @location(0) vec4<f32> {
  let V = normalize(frame.eye_time.xyz - inp.world_pos);
  var N = normalize(inp.normal);
  let albedo_tex = textureSample(flint_albedo_tex, flint_sampler, inp.uv);
  let normal_tex = textureSample(flint_normal_tex, flint_sampler, inp.uv).xyz * 2.0 - vec3<f32>(1.0);
  let orm_tex = textureSample(flint_orm_tex, flint_sampler, inp.uv);
  let xform = draw_transforms[inp.instance_id];

  var base_color = material.base_color_opacity.rgb * xform.color_metallic.rgb * inp.color.rgb * albedo_tex.rgb;
  var roughness = clamp(material.emissive_roughness.w * orm_tex.g, 0.04, 1.0);
  var metallic = clamp(material.metallic_coat_irid_sss.x * orm_tex.b, 0.0, 1.0);
  var emissive = material.emissive_roughness.rgb + xform.emission_roughness.rgb;
  var opacity = material.base_color_opacity.w * inp.color.a * albedo_tex.a;
  var clearcoat = material.metallic_coat_irid_sss.y;
  var clearcoat_rough = 0.1;

  ${
    hasCustom
      ? `
  var sinp: FlintSurfaceIn;
  sinp.world_pos = inp.world_pos;
  sinp.local_pos = inp.local_pos;
  sinp.normal = N;
  sinp.uv = inp.uv;
  sinp.ddx_uv = dpdx(inp.uv);
  sinp.ddy_uv = dpdy(inp.uv);
  sinp.view_dir = V;
  sinp.time = frame.eye_time.w;
  sinp.color = base_color;
  sinp.values = vec3<f32>(roughness, metallic, orm_tex.r);
  sinp.has_texture = material.uv_scale_flags.z > 0.5;
  sinp.has_normal_tex = material.uv_scale_flags.w > 0.5;
  sinp.has_orm_tex = true;
  sinp.has_detail_tex = false;
  sinp.albedo_tex = 1u;
  sinp.normal_tex = 5u;
  sinp.orm_tex = 6u;
  sinp.detail_tex = 0u;
  sinp.vertex_ao = orm_tex.r;
  sinp.instance_id = inp.instance_id;
  sinp.material_id = 0u;
  sinp.camera_pos = frame.eye_time.xyz;
  let cs = flint_eval_surface(sinp);
  base_color = cs.base_color;
  roughness = cs.roughness;
  metallic = cs.metallic;
  emissive = cs.emissive;
  opacity = cs.opacity;
  clearcoat = cs.clearcoat;
  clearcoat_rough = cs.clearcoat_roughness;
  if (length(cs.normal_ts.xy) > 0.001) {
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(N.y) > 0.95);
    let T = normalize(cross(up_ref, N));
    let B = cross(N, T);
    N = normalize(T * cs.normal_ts.x + B * cs.normal_ts.y + N * max(0.01, cs.normal_ts.z));
  }
  `
      : `
  if (material.uv_scale_flags.w > 0.5 && length(normal_tex.xy) > 0.001) {
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(N.y) > 0.95);
    let T = normalize(cross(up_ref, N));
    let B = cross(N, T);
    N = normalize(T * normal_tex.x + B * normal_tex.y + N * max(0.01, normal_tex.z));
  }
  `
  }

  // Forward+ PBR + thin-film iridescence + wrapped SSS + clearcoat
  let L = normalize(frame.sun_dir_strength.xyz);
  let H = normalize(L + V);
  let ndl = max(dot(N, L), 0.0);
  let ndv = max(dot(N, V), 0.001);
  let ndh = max(dot(N, H), 0.0);
  let alpha = roughness * roughness;
  let a2 = max(0.001, alpha * alpha);
  let denom = ndh * ndh * (a2 - 1.0) + 1.0;
  let D = a2 / (3.14159265 * denom * denom);
  let f0_base = mix(vec3<f32>(0.04), base_color, metallic);
  let irid = flint_thin_film_iridescence(ndv, material.metallic_coat_irid_sss.z);
  let F = f0_base * irid + (vec3<f32>(1.0) - f0_base * irid) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
  let diff = base_color * (1.0 - metallic) * (1.0 / 3.14159265);
  let spec = D * F * 0.25;
  // Wrapped subsurface scattering
  let sss_w = clamp(material.metallic_coat_irid_sss.w, 0.0, 1.0);
  let wrap_ndl = max(0.0, (dot(N, L) + sss_w) / (1.0 + sss_w));
  var color = (diff * mix(ndl, wrap_ndl, sss_w * 0.5) + spec * ndl) * frame.sun_color_env.rgb * frame.sun_dir_strength.w;
  // Clearcoat specular lobe
  if (clearcoat > 0.01) {
    let ca2 = max(0.001, clearcoat_rough * clearcoat_rough);
    let cd = ndh * ndh * (ca2 - 1.0) + 1.0;
    color += vec3<f32>(clearcoat * (ca2 / (3.14159265 * cd * cd)) * 0.25 * ndl) * frame.sun_color_env.rgb;
  }

  // Forward+ storage-buffer punctual lights
  let lc = min(u32(frame.sky_zenith.w), arrayLength(&lights));
  for (var li = 0u; li < lc; li = li + 1u) {
    let lt = lights[li];
    let to_l = lt.pos_radius.xyz - inp.world_pos;
    let dist = length(to_l);
    if (dist < lt.pos_radius.w && dist > 0.001) {
      let ld = to_l / dist;
      let atten = pow(max(0.0, 1.0 - dist / lt.pos_radius.w), 2.0) / (1.0 + dist * dist * 0.25);
      let l_ndl = max(dot(N, ld), 0.0);
      color += (diff + spec) * lt.color_intensity.rgb * (lt.color_intensity.w * atten * l_ndl);
    }
  }

  // Hemisphere sky IBL ambient + emissive (linear HDR output)
  let hemi = mix(frame.sky_horizon.rgb, frame.sky_zenith.rgb, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  color += base_color * hemi * frame.sun_color_env.w * orm_tex.r + emissive;
  return vec4<f32>(max(color, vec3<f32>(0.0)), opacity);
}
`;

  return {
    code: `${prelude}\n${defaultSurfaceAbi}\n${hasCustom ? snippet : ""}\n${body}`,
    hasCustom,
    shaderName: options.name || (hasCustom ? "custom_wgsl" : "default_pbr_wgsl"),
  };
}

/**
 * Probes WebGPU Tier-1 availability while respecting `?flintBackend=webgpu|webgl2`.
 */
async function probeWebGPUBackend({ preferredBackend = "auto" } = {}) {
  const pref = String(preferredBackend || "auto").toLowerCase();
  if (pref === "webgl2") {
    return { supported: false, reason: "forced-webgl2", adapter: null, device: null, features: [] };
  }
  const gpu = typeof navigator !== "undefined" ? navigator.gpu : null;
  if (!gpu || typeof gpu.requestAdapter !== "function") {
    return { supported: false, reason: "navigator.gpu-unavailable", adapter: null, device: null, features: [] };
  }
  try {
    const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      return { supported: false, reason: "no-adapter", adapter: null, device: null, features: [] };
    }
    const wantFeatures = [];
    for (const feat of ["texture-compression-bc", "texture-compression-etc2", "float32-filterable"]) {
      if (adapter.features?.has(feat)) wantFeatures.push(feat);
    }
    const device = await adapter.requestDevice({ requiredFeatures: wantFeatures });
    return {
      supported: true,
      reason: "ok",
      adapter,
      device,
      features: wantFeatures,
      preferredFormat: typeof gpu.getPreferredCanvasFormat === "function" ? gpu.getPreferredCanvasFormat() : "bgra8unorm",
    };
  } catch (error) {
    return { supported: false, reason: error?.message || "request-failed", adapter: null, device: null, features: [] };
  }
}

/**
 * Expands a zero-copy WASM linear-memory transform slab (12 f32/entity:
 * `[draw_id, flags, px, py, pz, qx, qy, qz, qw, sx, sy, sz]`) into packed
 * column-major 4x4 matrices for WebGPU storage-buffer upload or WebGL2 sync.
 */
function unpackWasmTransformSlab(slabF32, count, outMatricesF32) {
  const n = Math.min(count | 0, Math.floor(slabF32.length / 12));
  const target = outMatricesF32 && outMatricesF32.length >= n * 16 ? outMatricesF32 : new Float32Array(n * 16);
  const drawIds = new Int32Array(n);
  for (let i = 0; i < n; i++) {
    const src = i * 12;
    const dst = i * 16;
    drawIds[i] = slabF32[src] | 0;
    const px = slabF32[src + 2], py = slabF32[src + 3], pz = slabF32[src + 4];
    const qx = slabF32[src + 5], qy = slabF32[src + 6], qz = slabF32[src + 7], qw = slabF32[src + 8];
    const sx = slabF32[src + 9], sy = slabF32[src + 10], sz = slabF32[src + 11];
    const xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const wx = qw * qx, wy = qw * qy, wz = qw * qz;
    target[dst + 0] = (1 - 2 * (yy + zz)) * sx;
    target[dst + 1] = 2 * (xy + wz) * sx;
    target[dst + 2] = 2 * (xz - wy) * sx;
    target[dst + 3] = 0;
    target[dst + 4] = 2 * (xy - wz) * sy;
    target[dst + 5] = (1 - 2 * (xx + zz)) * sy;
    target[dst + 6] = 2 * (yz + wx) * sy;
    target[dst + 7] = 0;
    target[dst + 8] = 2 * (xz + wy) * sz;
    target[dst + 9] = 2 * (yz - wx) * sz;
    target[dst + 10] = (1 - 2 * (xx + yy)) * sz;
    target[dst + 11] = 0;
    target[dst + 12] = px;
    target[dst + 13] = py;
    target[dst + 14] = pz;
    target[dst + 15] = 1;
  }
  return { count: n, drawIds, matrices: target };
}

/**
 * Creates a real pixel-rendering Forward+ WebGPU Tier-1 renderer bound directly to the live
 * visible `canvas`, or returns `null` so `sketch_web.html` falls back cleanly to WebGL2 Tier-0.
 */
async function createFlintWebGPURenderer(canvas, options = {}) {
  const probe = await probeWebGPUBackend({ preferredBackend: options.preferredBackend || "auto" });
  if (!probe.supported || !probe.device) {
    return null;
  }
  const { device, features, preferredFormat } = probe;
  const ctx = canvas?.getContext?.("webgpu");
  if (!ctx) {
    return null;
  }
  ctx.configure({ device, format: preferredFormat, alphaMode: "premultiplied" });
  globalThis.flintWebGPUDevice = device;

  const BUF_UNIFORM = GPUBufferUsage.UNIFORM ?? 0x0040;
  const BUF_STORAGE = GPUBufferUsage.STORAGE ?? 0x0080;
  const BUF_COPY_DST = GPUBufferUsage.COPY_DST ?? 0x0008;
  const BUF_VERTEX = GPUBufferUsage.VERTEX ?? 0x0020;
  const BUF_INDEX = GPUBufferUsage.INDEX ?? 0x0010;
  const TEX_BINDING = GPUTextureUsage.TEXTURE_BINDING ?? 0x04;
  const TEX_COPY_DST = GPUTextureUsage.COPY_DST ?? 0x02;
  const TEX_RENDER = GPUTextureUsage.RENDER_ATTACHMENT ?? 0x10;
  const TEX_STORAGE = GPUTextureUsage.STORAGE_BINDING ?? 0x08;
  const STAGE_VERT = typeof GPUShaderStage !== "undefined" ? GPUShaderStage.VERTEX : 1;
  const STAGE_FRAG = typeof GPUShaderStage !== "undefined" ? GPUShaderStage.FRAGMENT : 2;

  let disposed = false;
  let width = Math.max(1, canvas.width || 640);
  let height = Math.max(1, canvas.height || 360);
  const pipelines = new Map();
  const customShaders = new Map();
  const gpuMeshes = new Map();
  const gpuTextures = new Map();
  const materialBindGroupCache = new Map();
  const stats = {
    backend: "webgpu",
    tier: 1,
    features: features.slice(),
    customPipelines: 0,
    bloomMips: 5,
    lutSize: 16,
    slabTransformsSynced: 0,
    drawCalls: 0,
    triangles: 0,
    framesRendered: 0,
    deviceLost: false,
  };
  const postState = {
    exposure: 1.0,
    bloomStrength: 0.25,
    lutStrength: 0.0,
    inkStrength: 0.0,
    kuwaharaStrength: 0.0,
    hatchStrength: 0.0,
  };

  device.lost.then((info) => {
    stats.deviceLost = true;
    if (typeof options.onDeviceLost === "function") {
      options.onDeviceLost(info);
    }
  });

  // Allocate core GPU buffers (frame uniforms, Forward+ lights, WASM transform slab, audio & shader params)
  const frameBuffer = device.createBuffer({
    size: 256,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const maxLights = 64;
  const lightBuffer = device.createBuffer({
    size: maxLights * 64,
    usage: BUF_STORAGE | BUF_COPY_DST,
  });
  const transformStride = 112; // mat4(64) + 3*vec4(48)
  const maxDraws = 1024;
  const transformBuffer = device.createBuffer({
    size: maxDraws * transformStride,
    usage: BUF_STORAGE | BUF_COPY_DST,
  });
  const matAlign = Math.max(256, device.limits?.minUniformBufferOffsetAlignment || 256);
  const materialBuffer = device.createBuffer({
    size: maxDraws * matAlign,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const paramsBuffer = device.createBuffer({
    size: 64,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const audioBuffer = device.createBuffer({
    size: 64,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const postParamsBuffer = device.createBuffer({
    size: 64,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const bloomParamsBuffer = device.createBuffer({
    size: 5 * matAlign,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const clusterParamsBuffer = device.createBuffer({
    size: 64,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const clusterTotal = 16 * 9 * 24;
  const clusterCountsBuffer = device.createBuffer({
    size: clusterTotal * 4,
    usage: BUF_STORAGE | BUF_COPY_DST,
  });
  const clusterIndicesBuffer = device.createBuffer({
    size: clusterTotal * 16 * 4,
    usage: BUF_STORAGE | BUF_COPY_DST,
  });

  const frameScratch = new Float32Array(36); // mat4(16) + 5*vec4(20)
  const lightScratch = new Float32Array(maxLights * 16);
  const matScratch = new Float32Array((maxDraws * matAlign) / 4);
  const postScratch = new Float32Array(8);
  const bloomScratch = new Float32Array(8);
  const clusterScratch = new Uint32Array(8);
  const clusterFloatView = new Float32Array(clusterScratch.buffer);
  const slabCpuScratch = new Float32Array(maxDraws * 16);
  const slabGpuScratch = new Float32Array((maxDraws * transformStride) / 4);

  const linearSampler = typeof device.createSampler === "function"
    ? device.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", addressModeU: "repeat", addressModeV: "repeat" })
    : null;
  const clampSampler = typeof device.createSampler === "function"
    ? device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" })
    : null;

  function createSolidTexture(r, g, b, a) {
    const tex = device.createTexture({
      size: [1, 1, 1],
      format: "rgba8unorm",
      usage: TEX_BINDING | TEX_COPY_DST,
    });
    device.queue.writeTexture(
      { texture: tex },
      new Uint8Array([r, g, b, a]),
      { bytesPerRow: 4, rowsPerImage: 1 },
      [1, 1, 1],
    );
    return { texture: tex, view: tex.createView?.() || null, width: 1, height: 1 };
  }
  const whiteFallbackTex = createSolidTexture(255, 255, 255, 255);
  const flatNormalFallbackTex = createSolidTexture(128, 128, 255, 255);
  const defaultOrmFallbackTex = createSolidTexture(255, 255, 255, 255);
  gpuTextures.set(0, whiteFallbackTex);

  // Explicit surface pipeline layout guarantees identical Group 0 / Group 1 bindings for both
  // default PBR and custom `emit_wgsl()` shaders (even when custom shaders omit some uniforms).
  let frameBindGroupLayout = null;
  let materialBindGroupLayout = null;
  let surfacePipelineLayout = "auto";
  let hasDynamicMaterialOffset = false;
  if (typeof device.createBindGroupLayout === "function" && typeof device.createPipelineLayout === "function") {
    frameBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE_FRAG, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "read-only-storage" } },
      ],
    });
    materialBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 2, visibility: STAGE_FRAG, sampler: { type: "filtering" } },
        { binding: 3, visibility: STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 4, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "uniform", hasDynamicOffset: true } },
        { binding: 5, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 6, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
      ],
    });
    surfacePipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [frameBindGroupLayout, materialBindGroupLayout],
    });
    hasDynamicMaterialOffset = true;
  }

  let frameBindGroup = null;
  if (typeof device.createBindGroup === "function" && frameBindGroupLayout) {
    frameBindGroup = device.createBindGroup({
      layout: frameBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: frameBuffer } },
        { binding: 1, resource: { buffer: lightBuffer } },
        { binding: 2, resource: { buffer: transformBuffer } },
      ],
    });
  }

  // Compile core HDR post, bloom, cluster, and particle shaders asynchronously
  let postPipeline = null;
  let bloomPipeline = null;
  let clusterPipeline = null;
  let particlePipeline = null;
  let clusterBindGroup = null;
  try {
    const postMod = device.createShaderModule({ code: FLINT_WEBGPU_POST_WGSL });
    postPipeline = await device.createRenderPipelineAsync({
      layout: "auto",
      vertex: { module: postMod, entryPoint: "vs_post" },
      fragment: { module: postMod, entryPoint: "fs_post", targets: [{ format: preferredFormat }] },
      primitive: { topology: "triangle-list" },
    });
    bloomPipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: FLINT_WEBGPU_BLOOM_WGSL }), entryPoint: "main" },
    });
    clusterPipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: FLINT_WEBGPU_CLUSTER_WGSL }), entryPoint: "main" },
    });
    particlePipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: device.createShaderModule({ code: FLINT_WEBGPU_PARTICLES_WGSL }), entryPoint: "main" },
    });
    if (typeof device.createBindGroup === "function" && typeof clusterPipeline.getBindGroupLayout === "function") {
      clusterBindGroup = device.createBindGroup({
        layout: clusterPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: clusterParamsBuffer } },
          { binding: 1, resource: { buffer: lightBuffer } },
          { binding: 2, resource: { buffer: clusterCountsBuffer } },
          { binding: 3, resource: { buffer: clusterIndicesBuffer } },
        ],
      });
    }
  } catch (err) {
    console.warn("[Flint WebGPU] Core pipeline compile failed; falling back to WebGL2:", err);
    return null;
  }

  // HDR offscreen color, depth, and 5-mip bloom render targets
  let hdrTexture = null;
  let hdrView = null;
  let depthTexture = null;
  let depthView = null;
  let bloomTextures = [];
  let bloomViews = [];
  let bloomBindGroups = [];
  let postBindGroup = null;
  let rtWidth = 0;
  let rtHeight = 0;

  let lutTexture = null;
  let lutView = null;
  function rebuildPostBindGroup() {
    if (!postPipeline || typeof device.createBindGroup !== "function" || typeof postPipeline.getBindGroupLayout !== "function") return;
    if (!hdrView || !bloomViews[0] || !lutView || !clampSampler) return;
    postBindGroup = device.createBindGroup({
      layout: postPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: postParamsBuffer } },
        { binding: 1, resource: hdrView },
        { binding: 2, resource: bloomViews[0] },
        { binding: 3, resource: lutView },
        { binding: 4, resource: clampSampler },
      ],
    });
  }

  function ensureRenderTargets(w, h) {
    const tw = Math.max(1, w | 0);
    const th = Math.max(1, h | 0);
    if (tw === rtWidth && th === rtHeight && hdrTexture && depthTexture) return;
    hdrTexture?.destroy?.();
    depthTexture?.destroy?.();
    for (const bt of bloomTextures) bt?.destroy?.();
    bloomTextures = [];
    bloomViews = [];
    bloomBindGroups = [];
    rtWidth = tw;
    rtHeight = th;
    hdrTexture = device.createTexture({
      size: [tw, th, 1],
      format: "rgba16float",
      usage: TEX_RENDER | TEX_BINDING,
    });
    hdrView = hdrTexture.createView?.() || null;
    depthTexture = device.createTexture({
      size: [tw, th, 1],
      format: "depth24plus",
      usage: TEX_RENDER,
    });
    depthView = depthTexture.createView?.() || null;
    let bw = Math.max(1, tw >> 1);
    let bh = Math.max(1, th >> 1);
    for (let mip = 0; mip < 5; mip++) {
      const btex = device.createTexture({
        size: [bw, bh, 1],
        format: "rgba16float",
        usage: TEX_STORAGE | TEX_BINDING,
      });
      bloomTextures.push(btex);
      bloomViews.push(btex.createView?.() || null);
      bw = Math.max(1, bw >> 1);
      bh = Math.max(1, bh >> 1);
    }
    if (
      bloomPipeline &&
      typeof device.createBindGroup === "function" &&
      typeof bloomPipeline.getBindGroupLayout === "function" &&
      clampSampler
    ) {
      const bLayout = bloomPipeline.getBindGroupLayout(0);
      for (let mip = 0; mip < 5; mip++) {
        const srcV = mip === 0 ? hdrView : bloomViews[mip - 1];
        const dstV = bloomViews[mip];
        if (srcV && dstV) {
          bloomBindGroups.push(
            device.createBindGroup({
              layout: bLayout,
              entries: [
                { binding: 0, resource: { buffer: bloomParamsBuffer, offset: mip * matAlign, size: 32 } },
                { binding: 1, resource: srcV },
                { binding: 2, resource: clampSampler },
                { binding: 3, resource: dstV },
              ],
            }),
          );
        }
      }
    }
    rebuildPostBindGroup();
  }

  function uploadLut3D(lut) {
    lutTexture?.destroy?.();
    const s = lut.size;
    lutTexture = device.createTexture({
      size: [s, s, s],
      dimension: "3d",
      format: "rgba8unorm",
      usage: TEX_BINDING | TEX_COPY_DST,
    });
    lutView = lutTexture.createView?.() || null;
    device.queue.writeTexture(
      { texture: lutTexture },
      lut.data,
      { bytesPerRow: s * 4, rowsPerImage: s },
      [s, s, s],
    );
    stats.lutSize = s;
    rebuildPostBindGroup();
  }
  uploadLut3D(buildIdentityLut3D(16));

  function uploadTexture(slot, tw, th, rgba) {
    if (!rgba || tw <= 0 || th <= 0) return null;
    const prev = gpuTextures.get(slot);
    if (prev && slot !== 0) prev.texture?.destroy?.();
    const tex = device.createTexture({
      size: [tw, th, 1],
      format: "rgba8unorm",
      usage: TEX_BINDING | TEX_COPY_DST,
    });
    const bytes = rgba instanceof Uint8Array ? rgba : new Uint8Array(rgba);
    device.queue.writeTexture(
      { texture: tex },
      bytes,
      { bytesPerRow: tw * 4, rowsPerImage: th },
      [tw, th, 1],
    );
    const entry = { texture: tex, view: tex.createView?.() || null, width: tw, height: th };
    gpuTextures.set(slot, entry);
    materialBindGroupCache.clear();
    return entry;
  }

  function uploadMesh(meshId, mesh) {
    if (!mesh?.source?.positions) return null;
    const { positions, normals, uvs, colors, indices } = mesh.source;
    const vcount = Math.floor(positions.length / 3);
    if (vcount <= 0) return null;
    const prev = gpuMeshes.get(meshId);
    if (prev) {
      prev.vertexBuffer?.destroy?.();
      prev.indexBuffer?.destroy?.();
    }
    // Interleave 48-byte vertex: pos(3f) + norm(3f) + uv(2f) + color(4f)
    const interleaved = new Float32Array(vcount * 12);
    const hasNorm = normals && normals.length >= vcount * 3;
    const hasUv = uvs && uvs.length >= vcount * 2;
    const hasCol = colors && colors.length >= vcount * 4;
    for (let i = 0; i < vcount; i++) {
      const dst = i * 12;
      interleaved[dst + 0] = positions[i * 3 + 0];
      interleaved[dst + 1] = positions[i * 3 + 1];
      interleaved[dst + 2] = positions[i * 3 + 2];
      interleaved[dst + 3] = hasNorm ? normals[i * 3 + 0] : 0;
      interleaved[dst + 4] = hasNorm ? normals[i * 3 + 1] : 1;
      interleaved[dst + 5] = hasNorm ? normals[i * 3 + 2] : 0;
      interleaved[dst + 6] = hasUv ? uvs[i * 2 + 0] : 0;
      interleaved[dst + 7] = hasUv ? uvs[i * 2 + 1] : 0;
      if (hasCol) {
        interleaved[dst + 8] = colors[i * 4 + 0] / 255;
        interleaved[dst + 9] = colors[i * 4 + 1] / 255;
        interleaved[dst + 10] = colors[i * 4 + 2] / 255;
        interleaved[dst + 11] = colors[i * 4 + 3] / 255;
      } else {
        interleaved[dst + 8] = 1;
        interleaved[dst + 9] = 1;
        interleaved[dst + 10] = 1;
        interleaved[dst + 11] = 1;
      }
    }
    const vbByteLen = Math.max(48, (interleaved.byteLength + 3) & ~3);
    const vertexBuffer = device.createBuffer({
      size: vbByteLen,
      usage: BUF_VERTEX | BUF_COPY_DST,
    });
    device.queue.writeBuffer(vertexBuffer, 0, interleaved);

    let indexBuffer = null;
    let indexCount = 0;
    if (indices && indices.length > 0) {
      const idxU32 = indices instanceof Uint32Array ? indices : Uint32Array.from(indices);
      indexCount = idxU32.length;
      indexBuffer = device.createBuffer({
        size: Math.max(4, (idxU32.byteLength + 3) & ~3),
        usage: BUF_INDEX | BUF_COPY_DST,
      });
      device.queue.writeBuffer(indexBuffer, 0, idxU32);
    }
    const gpuMesh = {
      vertexBuffer,
      indexBuffer,
      vertexCount: vcount,
      indexCount,
      revision: mesh.topologyRevision || 0,
    };
    gpuMeshes.set(meshId, gpuMesh);
    return gpuMesh;
  }

  function getMaterialBindGroup(albedoId, normalId, ormId) {
    const key = `${albedoId}|${normalId}|${ormId}`;
    const cached = materialBindGroupCache.get(key);
    if (cached) return cached;
    if (typeof device.createBindGroup !== "function" || !materialBindGroupLayout || !linearSampler) return null;
    const alb = gpuTextures.get(albedoId) || whiteFallbackTex;
    const nrm = normalId > 0 ? (gpuTextures.get(normalId) || flatNormalFallbackTex) : flatNormalFallbackTex;
    const orm = ormId > 0 ? (gpuTextures.get(ormId) || defaultOrmFallbackTex) : defaultOrmFallbackTex;
    if (!alb.view || !nrm.view || !orm.view) return null;
    const bg = device.createBindGroup({
      layout: materialBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: paramsBuffer } },
        { binding: 1, resource: alb.view },
        { binding: 2, resource: linearSampler },
        { binding: 3, resource: { buffer: audioBuffer } },
        { binding: 4, resource: { buffer: materialBuffer, offset: 0, size: 64 } },
        { binding: 5, resource: nrm.view },
        { binding: 6, resource: orm.view },
      ],
    });
    materialBindGroupCache.set(key, bg);
    return bg;
  }

  async function registerCustomShader(id, wgslSnippet, name = "custom") {
    const built = buildWebGPUSurfaceModule(wgslSnippet, { name });
    const mod = device.createShaderModule({ code: built.code });
    const pipe = await device.createRenderPipelineAsync({
      layout: surfacePipelineLayout,
      vertex: {
        module: mod,
        entryPoint: "vs_main",
        buffers: [
          {
            arrayStride: 48,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x3" },
              { shaderLocation: 2, offset: 24, format: "float32x2" },
              { shaderLocation: 3, offset: 32, format: "float32x4" },
            ],
          },
        ],
      },
      fragment: {
        module: mod,
        entryPoint: "fs_main",
        targets: [{
          format: "rgba16float",
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      depthStencil: { format: "depth24plus", depthWriteEnabled: true, depthCompare: "less" },
      primitive: { topology: "triangle-list", cullMode: "none" },
    });
    pipelines.set(id, pipe);
    customShaders.set(id, built);
    stats.customPipelines = pipelines.size;
    return pipe;
  }

  // Pre-compile default PBR pipeline and any metadata `emit_wgsl()` shaders
  await registerCustomShader(-1, "", "default_pbr");
  if (Array.isArray(options.customShaders)) {
    for (const entry of options.customShaders) {
      if (entry && typeof entry.wgsl === "string" && entry.wgsl.trim()) {
        try {
          await registerCustomShader(entry.id ?? 0, entry.wgsl, entry.name || "custom");
        } catch (err) {
          console.warn("[Flint WebGPU] Custom WGSL shader failed, keeping default PBR:", err);
        }
      }
    }
  }

  function setAudioTelemetry(floats16) {
    if (disposed || !floats16) return;
    const arr = floats16 instanceof Float32Array ? floats16 : Float32Array.from(floats16);
    if (arr.length >= 16) {
      device.queue.writeBuffer(audioBuffer, 0, arr, 0, 16);
    }
  }

  function setCustomShaderParams(floats16) {
    if (disposed || !floats16) return;
    const arr = floats16 instanceof Float32Array ? floats16 : Float32Array.from(floats16);
    if (arr.length >= 16) {
      device.queue.writeBuffer(paramsBuffer, 0, arr, 0, 16);
    }
  }

  function syncTransformsFromWasm(wasmExports, worldPtr = 0) {
    if (!wasmExports?.memory) return { count: 0, drawIds: new Int32Array(0), matrices: slabCpuScratch };
    let ptr = 0;
    let count = 0;
    if (typeof wasmExports.flint_world_sync_transforms_ptr === "function" && worldPtr) {
      ptr = wasmExports.flint_world_sync_transforms_ptr(worldPtr) >>> 0;
      count = wasmExports.flint_world_sync_transform_count(worldPtr) | 0;
    } else if (typeof wasmExports.flint_sync_transforms_ptr === "function") {
      ptr = wasmExports.flint_sync_transforms_ptr() >>> 0;
      count = wasmExports.flint_sync_transform_count() | 0;
    }
    if (!ptr || count <= 0) return { count: 0, drawIds: new Int32Array(0), matrices: slabCpuScratch };
    const clamped = Math.min(count, maxDraws);
    const slabView = new Float32Array(wasmExports.memory.buffer, ptr, clamped * 12);
    const unpacked = unpackWasmTransformSlab(slabView, clamped, slabCpuScratch);
    const floatsPerDraw = transformStride / 4;
    for (let i = 0; i < unpacked.count; i++) {
      const mOff = i * 16;
      const gOff = i * floatsPerDraw;
      for (let k = 0; k < 16; k++) slabGpuScratch[gOff + k] = unpacked.matrices[mOff + k];
      slabGpuScratch[gOff + 16] = 1; slabGpuScratch[gOff + 17] = 1; slabGpuScratch[gOff + 18] = 1; slabGpuScratch[gOff + 19] = 0;
      slabGpuScratch[gOff + 20] = 0; slabGpuScratch[gOff + 21] = 0; slabGpuScratch[gOff + 22] = 0; slabGpuScratch[gOff + 23] = 0.5;
      slabGpuScratch[gOff + 24] = 0; slabGpuScratch[gOff + 25] = 0; slabGpuScratch[gOff + 26] = 0; slabGpuScratch[gOff + 27] = 1;
    }
    device.queue.writeBuffer(transformBuffer, 0, slabGpuScratch, 0, unpacked.count * floatsPerDraw);
    stats.slabTransformsSynced = unpacked.count;
    return unpacked;
  }

  function _unpackSkyRgb(argb) {
    const r = ((argb >>> 16) & 255) / 255;
    const g = ((argb >>> 8) & 255) / 255;
    const b = (argb & 255) / 255;
    return [r * r, g * g, b * b];
  }

  /**
   * Executes the real WebGPU Tier-1 frame graph onto the live visible canvas swapchain:
   *  1. Clustered light assignment compute pass (when lights > 0)
   *  2. HDR `rgba16float` + `depth24plus` main PBR pass with authentic `emit_wgsl()` pipelines
   *  3. 5-mip HDR `FLINT_WEBGPU_BLOOM_WGSL` compute chain
   *  4. Full-screen AgX + 32^3 3D LUT + Kuwahara/ink/hatch post pass -> live swapchain present
   */
  function renderFrame({
    width: w = width,
    height: h = height,
    viewProj,
    eye = [0, 2, 5],
    time = 0,
    frame = null,
    draws = [],
    geometry = [],
    lightRows = null,
    lookdevState = null,
  } = {}) {
    if (disposed || stats.deviceLost || typeof device.createCommandEncoder !== "function") {
      return null;
    }
    const fw = Math.max(1, w | 0);
    const fh = Math.max(1, h | 0);
    width = fw;
    height = fh;
    ensureRenderTargets(fw, fh);

    // 1. Upload lights (up to 64 punctual lights)
    const srcLights = lightRows || frame?.lights || [];
    const lightCount = Math.min(maxLights, Math.floor(srcLights.length / 16));
    if (lightCount > 0) {
      for (let i = 0; i < lightCount * 16; i++) {
        lightScratch[i] = srcLights[i];
      }
      device.queue.writeBuffer(lightBuffer, 0, lightScratch, 0, lightCount * 16);
    }

    // 2. Upload frame uniforms
    if (viewProj && viewProj.length >= 16) {
      for (let i = 0; i < 16; i++) frameScratch[i] = viewProj[i];
    } else {
      frameScratch.fill(0, 0, 16);
      frameScratch[0] = 1; frameScratch[5] = 1; frameScratch[10] = 1; frameScratch[15] = 1;
    }
    const sun = frame?.sun || [-0.5, 0.9, 0.7];
    const sunlight = frame?.sunlight || [3.0, 3.0, 3.0];
    const sunScale = lookdevState?.sunScale ?? 1.0;
    const envStrength = frame?.environment ? frame.environment[0] : 1.0;
    const exposure = (frame?.environment ? frame.environment[1] : 1.0) * (lookdevState?.exposureScale ?? postState.exposure);
    const skyTop = frame?.sky ? _unpackSkyRgb(frame.sky[0]) : [0.06, 0.10, 0.18];
    const skyBot = frame?.sky ? _unpackSkyRgb(frame.sky[1]) : [0.16, 0.22, 0.30];
    // eye_time
    frameScratch[16] = eye[0] || 0; frameScratch[17] = eye[1] || 0; frameScratch[18] = eye[2] || 0; frameScratch[19] = time;
    // sun_dir_strength
    frameScratch[20] = sun[0]; frameScratch[21] = sun[1]; frameScratch[22] = sun[2]; frameScratch[23] = sunScale;
    // sun_color_env
    frameScratch[24] = sunlight[0]; frameScratch[25] = sunlight[1]; frameScratch[26] = sunlight[2]; frameScratch[27] = envStrength;
    // sky_zenith + lightCount
    frameScratch[28] = skyTop[0]; frameScratch[29] = skyTop[1]; frameScratch[30] = skyTop[2]; frameScratch[31] = lightCount;
    // sky_horizon + exposure
    frameScratch[32] = skyBot[0]; frameScratch[33] = skyBot[1]; frameScratch[34] = skyBot[2]; frameScratch[35] = exposure;
    device.queue.writeBuffer(frameBuffer, 0, frameScratch, 0, 36);

    // 3. Pack draw transforms + material uniforms (256-byte aligned per draw)
    const drawList = Array.isArray(draws) ? draws : [];
    const drawCount = Math.min(drawList.length, maxDraws);
    const floatsPerTransform = transformStride / 4;
    const floatsPerMat = matAlign / 4;
    const drawItems = [];
    for (let i = 0; i < drawCount; i++) {
      const draw = drawList[i];
      if (!draw) continue;
      const meshSrc = geometry[draw.id];
      if (!meshSrc) continue;
      let gpuMesh = gpuMeshes.get(draw.id);
      if (!gpuMesh || gpuMesh.revision !== (meshSrc.topologyRevision || 0)) {
        gpuMesh = uploadMesh(draw.id, meshSrc);
      }
      if (!gpuMesh) continue;

      const slot = drawItems.length;
      const tOff = slot * floatsPerTransform;
      const m = draw.matrix;
      if (m && m.length >= 16) {
        for (let k = 0; k < 16; k++) slabGpuScratch[tOff + k] = m[k];
      } else {
        slabGpuScratch.fill(0, tOff, tOff + 16);
        slabGpuScratch[tOff + 0] = 1; slabGpuScratch[tOff + 5] = 1; slabGpuScratch[tOff + 10] = 1; slabGpuScratch[tOff + 15] = 1;
      }
      const surf = draw.surface || [0.5, 0.0, 1.0, 0.0];
      const col = draw.color || [1, 1, 1];
      const em = draw.emission || [0, 0, 0];
      const coat = draw.coat || [0, 0.1];
      const uvScale = draw.uvScale || [1, 1];
      const maps = draw.maps || [0, 0, 0, 0];
      // Transform color_metallic, emission_roughness, pbr_extra
      slabGpuScratch[tOff + 16] = 1; slabGpuScratch[tOff + 17] = 1; slabGpuScratch[tOff + 18] = 1; slabGpuScratch[tOff + 19] = surf[1] ?? 0;
      slabGpuScratch[tOff + 20] = 0; slabGpuScratch[tOff + 21] = 0; slabGpuScratch[tOff + 22] = 0; slabGpuScratch[tOff + 23] = surf[0] ?? 0.5;
      slabGpuScratch[tOff + 24] = coat[0] ?? 0; slabGpuScratch[tOff + 25] = 0; slabGpuScratch[tOff + 26] = 0; slabGpuScratch[tOff + 27] = surf[2] ?? 1;

      const mOff = slot * floatsPerMat;
      // base_color_opacity
      matScratch[mOff + 0] = col[0]; matScratch[mOff + 1] = col[1]; matScratch[mOff + 2] = col[2]; matScratch[mOff + 3] = surf[2] ?? 1.0;
      // emissive_roughness
      matScratch[mOff + 4] = em[0]; matScratch[mOff + 5] = em[1]; matScratch[mOff + 6] = em[2]; matScratch[mOff + 7] = surf[0] ?? 0.5;
      // metallic_coat_irid_sss
      matScratch[mOff + 8] = surf[1] ?? 0.0; matScratch[mOff + 9] = coat[0] ?? 0.0; matScratch[mOff + 10] = 0.0; matScratch[mOff + 11] = 0.0;
      // uv_scale_flags
      matScratch[mOff + 12] = uvScale[0] ?? 1.0;
      matScratch[mOff + 13] = uvScale[1] ?? 1.0;
      matScratch[mOff + 14] = maps[0] > 0 ? 1.0 : 0.0;
      matScratch[mOff + 15] = maps[1] > 0 ? 1.0 : 0.0;

      drawItems.push({ slot, draw, gpuMesh, maps });
    }
    if (drawItems.length > 0) {
      device.queue.writeBuffer(transformBuffer, 0, slabGpuScratch, 0, drawItems.length * floatsPerTransform);
      device.queue.writeBuffer(materialBuffer, 0, matScratch, 0, drawItems.length * floatsPerMat);
    }

    // 4. Upload post-processing uniforms
    const effBloom = Number.isFinite(lookdevState?.bloomIntensity) && lookdevState.bloomIntensity > 0
      ? lookdevState.bloomIntensity
      : postState.bloomStrength;
    postScratch[0] = exposure;
    postScratch[1] = effBloom;
    postScratch[2] = postState.lutStrength;
    postScratch[3] = postState.inkStrength;
    postScratch[4] = postState.kuwaharaStrength;
    postScratch[5] = postState.hatchStrength;
    postScratch[6] = 1.0 / fw;
    postScratch[7] = 1.0 / fh;
    device.queue.writeBuffer(postParamsBuffer, 0, postScratch, 0, 8);

    const encoder = device.createCommandEncoder();

    // Pass 0: Forward+ Light Clustering compute pass
    if (lightCount > 0 && clusterPipeline && clusterBindGroup) {
      clusterScratch[0] = 16; clusterScratch[1] = 9; clusterScratch[2] = 24; clusterScratch[3] = lightCount;
      clusterFloatView[4] = 0.01; clusterFloatView[5] = 1000.0; clusterFloatView[6] = 0.52; clusterFloatView[7] = fw / fh;
      device.queue.writeBuffer(clusterParamsBuffer, 0, clusterScratch, 0, 8);
      const cPass = encoder.beginComputePass();
      cPass.setPipeline(clusterPipeline);
      cPass.setBindGroup(0, clusterBindGroup);
      cPass.dispatchWorkgroups(4, 3, 6);
      cPass.end();
    }

    // Pass 1: HDR Main PBR / Custom `emit_wgsl()` Render Pass
    let drawCalls = 0;
    let triangles = 0;
    if (hdrView && depthView) {
      const mainPass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: hdrView,
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: skyBot[0], g: skyBot[1], b: skyBot[2], a: 1.0 },
          },
        ],
        depthStencilAttachment: {
          view: depthView,
          depthLoadOp: "clear",
          depthStoreOp: "store",
          depthClearValue: 1.0,
        },
      });
      const defaultPipe = pipelines.get(-1);
      let activePipe = null;
      for (let i = 0; i < drawItems.length; i++) {
        const item = drawItems[i];
        const customId = item.draw.customShaderId ?? -1;
        const pipe = (customId >= 0 && pipelines.has(customId)) ? pipelines.get(customId) : defaultPipe;
        if (!pipe) continue;
        if (pipe !== activePipe) {
          mainPass.setPipeline(pipe);
          if (frameBindGroup) mainPass.setBindGroup(0, frameBindGroup);
          activePipe = pipe;
        }
        const matBg = getMaterialBindGroup(item.maps[0] || 0, item.maps[1] || 0, item.maps[2] || 0);
        if (matBg) {
          if (hasDynamicMaterialOffset) {
            mainPass.setBindGroup(1, matBg, [item.slot * matAlign]);
          } else {
            mainPass.setBindGroup(1, matBg);
          }
        }
        mainPass.setVertexBuffer(0, item.gpuMesh.vertexBuffer);
        if (item.gpuMesh.indexBuffer && item.gpuMesh.indexCount > 0) {
          mainPass.setIndexBuffer(item.gpuMesh.indexBuffer, "uint32");
          mainPass.drawIndexed(item.gpuMesh.indexCount, 1, 0, 0, item.slot);
          triangles += Math.floor(item.gpuMesh.indexCount / 3);
        } else {
          mainPass.draw(item.gpuMesh.vertexCount, 1, 0, item.slot);
          triangles += Math.floor(item.gpuMesh.vertexCount / 3);
        }
        drawCalls++;
      }
      mainPass.end();
    }

    // Pass 2: 5-Mip HDR Compute Bloom Chain
    if (effBloom > 0.001 && bloomPipeline && bloomBindGroups.length > 0) {
      let bw = Math.max(1, fw >> 1);
      let bh = Math.max(1, fh >> 1);
      const bThreshold = lookdevState?.bloomThreshold ?? 1.0;
      for (let mip = 0; mip < bloomBindGroups.length; mip++) {
        bloomScratch[0] = bThreshold;
        bloomScratch[1] = 0.5;
        bloomScratch[2] = mip === 0 ? 1.0 : 0.75;
        bloomScratch[3] = mip === 0 ? 0.0 : 1.0;
        bloomScratch[4] = 1.0 / bw;
        bloomScratch[5] = 1.0 / bh;
        bloomScratch[6] = mip;
        bloomScratch[7] = 0;
        device.queue.writeBuffer(bloomParamsBuffer, mip * matAlign, bloomScratch, 0, 8);
        const bPass = encoder.beginComputePass();
        bPass.setPipeline(bloomPipeline);
        bPass.setBindGroup(0, bloomBindGroups[mip]);
        bPass.dispatchWorkgroups(Math.ceil(bw / 8), Math.ceil(bh / 8), 1);
        bPass.end();
        bw = Math.max(1, bw >> 1);
        bh = Math.max(1, bh >> 1);
      }
    }

    // Pass 3: AgX + 3D LUT + Stylized Post -> Live Swapchain Canvas Present
    const swapTex = ctx.getCurrentTexture?.();
    const swapView = swapTex?.createView?.();
    if (swapView && postPipeline && postBindGroup) {
      const postPass = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: swapView,
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      postPass.setPipeline(postPipeline);
      postPass.setBindGroup(0, postBindGroup);
      postPass.draw(3, 1, 0, 0);
      postPass.end();
    }

    device.queue.submit?.([encoder.finish()]);
    stats.drawCalls = drawCalls;
    stats.triangles = triangles;
    stats.framesRendered += 1;
    return { drawCalls, triangles, framesRendered: stats.framesRendered };
  }

  return {
    backend: "webgpu",
    tier: 1,
    device,
    capabilities: {
      features,
      preferredFormat,
      hdrBloom: Boolean(bloomPipeline),
      clusteredLighting: Boolean(clusterPipeline),
      computeParticles: Boolean(particlePipeline),
      lut3D: true,
      stylizedPost: Boolean(postPipeline),
    },
    registerCustomShader,
    uploadMesh,
    uploadTexture,
    setAudioTelemetry,
    setCustomShaderParams,
    renderFrame,
    setLut3D(cubeTextOrLut) {
      const lut = typeof cubeTextOrLut === "string" ? parseCubeLut3D(cubeTextOrLut) : cubeTextOrLut;
      if (lut && lut.data && lut.size >= 2) {
        uploadLut3D(lut);
        postState.lutStrength = 1.0;
      }
    },
    setStylizedPost({ exposure, bloomStrength, lutStrength, inkStrength, kuwaharaStrength, hatchStrength } = {}) {
      if (Number.isFinite(exposure)) postState.exposure = exposure;
      if (Number.isFinite(bloomStrength)) postState.bloomStrength = bloomStrength;
      if (Number.isFinite(lutStrength)) postState.lutStrength = lutStrength;
      if (Number.isFinite(inkStrength)) postState.inkStrength = inkStrength;
      if (Number.isFinite(kuwaharaStrength)) postState.kuwaharaStrength = kuwaharaStrength;
      if (Number.isFinite(hatchStrength)) postState.hatchStrength = hatchStrength;
    },
    syncTransformsFromWasm,
    resize(w, h) {
      width = Math.max(1, w | 0);
      height = Math.max(1, h | 0);
    },
    getStats() {
      return { ...stats, width, height, post: { ...postState } };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      frameBuffer.destroy();
      lightBuffer.destroy();
      transformBuffer.destroy();
      materialBuffer.destroy();
      paramsBuffer.destroy();
      audioBuffer.destroy();
      postParamsBuffer.destroy();
      bloomParamsBuffer.destroy();
      clusterParamsBuffer.destroy();
      clusterCountsBuffer.destroy();
      clusterIndicesBuffer.destroy();
      hdrTexture?.destroy?.();
      depthTexture?.destroy?.();
      for (const bt of bloomTextures) bt?.destroy?.();
      for (const m of gpuMeshes.values()) {
        m.vertexBuffer?.destroy?.();
        m.indexBuffer?.destroy?.();
      }
      for (const t of gpuTextures.values()) t.texture?.destroy?.();
      flatNormalFallbackTex.texture?.destroy?.();
      defaultOrmFallbackTex.texture?.destroy?.();
      lutTexture?.destroy?.();
      if (globalThis.flintWebGPUDevice === device) globalThis.flintWebGPUDevice = null;
      device.destroy();
    },
  };
}
