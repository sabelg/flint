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
  view: mat4x4<f32>,     // world-to-view (+X right, +Y up, +Z forward); view[0].w > 0.5 => ortho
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

fn sphere_intersects_aabb(center: vec3<f32>, radius: f32, aabb_min: vec3<f32>, aabb_max: vec3<f32>) -> bool {
  let closest = clamp(center, aabb_min, aabb_max);
  let delta = center - closest;
  return dot(delta, delta) <= radius * radius;
}

@compute @workgroup_size(4, 4, 4)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let nx = cluster_params.grid.x;
  let ny = cluster_params.grid.y;
  let nz = cluster_params.grid.z;
  if (gid.x >= nx || gid.y >= ny || gid.z >= nz) {
    return;
  }
  let cluster_id = gid.x + gid.y * nx + gid.z * nx * ny;
  let max_per_cluster = 16u;
  let base = cluster_id * max_per_cluster;
  let light_count = min(cluster_params.grid.w, arrayLength(&lights));

  // Build view-space AABB enclosing this frustum cluster (WebGPU top-left Y=0 -> NDC Y=+1)
  let near_p = max(0.01, cluster_params.proj_info.x);
  let far_p = max(near_p + 1.0, cluster_params.proj_info.y);
  let z_ratio = far_p / near_p;
  let z0 = near_p * pow(z_ratio, f32(gid.z) / f32(nz));
  let z1 = near_p * pow(z_ratio, f32(gid.z + 1u) / f32(nz));
  let ndc_x0 = (f32(gid.x) / f32(nx)) * 2.0 - 1.0;
  let ndc_x1 = (f32(gid.x + 1u) / f32(nx)) * 2.0 - 1.0;
  let ndc_y0 = 1.0 - (f32(gid.y + 1u) / f32(ny)) * 2.0;
  let ndc_y1 = 1.0 - (f32(gid.y) / f32(ny)) * 2.0;
  let half_h = max(0.001, cluster_params.proj_info.z);
  let half_w = half_h * max(0.001, cluster_params.proj_info.w);
  let is_ortho = cluster_params.view[0].w > 0.5;
  let s0 = select(z0, 1.0, is_ortho);
  let s1 = select(z1, 1.0, is_ortho);
  let near_min_xy = vec2<f32>(ndc_x0 * half_w, ndc_y0 * half_h) * s0;
  let near_max_xy = vec2<f32>(ndc_x1 * half_w, ndc_y1 * half_h) * s0;
  let far_min_xy = vec2<f32>(ndc_x0 * half_w, ndc_y0 * half_h) * s1;
  let far_max_xy = vec2<f32>(ndc_x1 * half_w, ndc_y1 * half_h) * s1;
  let aabb_min = vec3<f32>(min(near_min_xy, far_min_xy), z0);
  let aabb_max = vec3<f32>(max(near_max_xy, far_max_xy), z1);

  var written = 0u;
  for (var i = 0u; i < light_count && written < max_per_cluster; i = i + 1u) {
    let lt = lights[i];
    let radius = lt.pos_radius.w;
    if (radius <= 0.0) {
      continue;
    }
    let light_view = (cluster_params.view * vec4<f32>(lt.pos_radius.xyz, 1.0)).xyz;
    var sphere_center = light_view;
    var sphere_radius = radius;
    // Tighter conservative bounding sphere for forward-facing spot light cones
    if (lt.dir_type.w > 0.5) {
      let raw_dir = (cluster_params.view * vec4<f32>(lt.dir_type.xyz, 0.0)).xyz;
      let dir_len_sq = dot(raw_dir, raw_dir);
      let outer_cos = clamp(lt.cone_shadow.y, -1.0, 1.0);
      if (dir_len_sq > 1e-6 && outer_cos > 0.0) {
        let spot_dir = raw_dir * inverseSqrt(dir_len_sq);
        if (outer_cos > 0.70710678) {
          sphere_radius = radius / (2.0 * outer_cos);
          sphere_center = light_view + spot_dir * sphere_radius;
        } else {
          sphere_radius = radius * sqrt(max(0.0, 1.0 - outer_cos * outer_cos));
          sphere_center = light_view + spot_dir * (radius * outer_cos);
        }
      }
    }
    if (sphere_intersects_aabb(sphere_center, sphere_radius, aabb_min, aabb_max)) {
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

// Live HDR draw shaders consuming `sketch_webgpu_compute.js` GPU buffers (`foliageVisBuf`, `particleBuf`, `skinOutBuf`).
const FLINT_WEBGPU_FOLIAGE_DRAW_WGSL = /* wgsl */ `
struct FlintComputeFrame {
  view_proj: mat4x4<f32>,
  sun_view_proj: mat4x4<f32>,
  cam_pos_time: vec4<f32>,
  sun_dir_int: vec4<f32>,
  sun_col_exp: vec4<f32>,
};
struct FoliageVisibleInstance {
  pos_sway_x: vec4<f32>,
  scale_sway_z: vec4<f32>,
  yaw_bend_kind: vec4<f32>,
};
@group(0) @binding(0) var<uniform> frame: FlintComputeFrame;
@group(0) @binding(1) var<storage, read> visible_instances: array<FoliageVisibleInstance>;

struct FoliageVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) color: vec3<f32>,
  @location(1) fade: f32,
};

@vertex
fn vs_foliage(
  @location(0) local_pos: vec3<f32>,
  @builtin(instance_index) inst_idx: u32,
) -> FoliageVsOut {
  let inst = visible_instances[inst_idx];
  let cy = cos(inst.yaw_bend_kind.x);
  let sy = sin(inst.yaw_bend_kind.x);
  let h = clamp(local_pos.y, 0.0, 1.0);
  let bend = h * h;
  let scaled = local_pos * inst.scale_sway_z.xyz;
  let rx = scaled.x * cy - scaled.z * sy;
  let rz = scaled.x * sy + scaled.z * cy;
  let world = inst.pos_sway_x.xyz + vec3<f32>(
    rx + inst.pos_sway_x.w * bend,
    scaled.y * (1.0 - inst.yaw_bend_kind.y * 0.45 * bend),
    rz + inst.scale_sway_z.w * bend,
  );
  var out: FoliageVsOut;
  out.pos = frame.view_proj * vec4<f32>(world, 1.0);
  let base_col = mix(vec3<f32>(0.11, 0.24, 0.08), vec3<f32>(0.32, 0.56, 0.16), h);
  let n_dot_l = clamp(0.45 + 0.55 * max(frame.sun_dir_int.y, 0.1), 0.2, 1.0);
  out.color = base_col * frame.sun_col_exp.rgb * n_dot_l;
  out.fade = inst.yaw_bend_kind.w;
  return out;
}

@fragment
fn fs_foliage(v: FoliageVsOut) -> @location(0) vec4<f32> {
  if (v.fade <= 0.01) { discard; }
  return vec4<f32>(v.color, v.fade);
}
`;

const FLINT_WEBGPU_PARTICLES_DRAW_WGSL = /* wgsl */ `
struct FlintComputeFrame {
  view_proj: mat4x4<f32>,
  sun_view_proj: mat4x4<f32>,
  cam_pos_time: vec4<f32>,
  sun_dir_int: vec4<f32>,
  sun_col_exp: vec4<f32>,
};
struct GpuParticle64k {
  pos_life: vec4<f32>,
  vel_size: vec4<f32>,
  color_seed: vec4<f32>,
};
@group(0) @binding(0) var<uniform> frame: FlintComputeFrame;
@group(0) @binding(1) var<storage, read> particles: array<GpuParticle64k>;

struct ParticleVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) quad_uv: vec2<f32>,
  @location(1) color_alpha: vec4<f32>,
};

@vertex
fn vs_particles(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) inst_idx: u32,
) -> ParticleVsOut {
  let p = particles[inst_idx];
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
  );
  let c = corners[vid % 6u];
  let sz = max(0.02, p.vel_size.w);
  let to_cam = normalize(frame.cam_pos_time.xyz - p.pos_life.xyz + vec3<f32>(0.0, 0.0001, 0.0));
  let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), to_cam));
  let up = cross(to_cam, right);
  let world = p.pos_life.xyz + (right * c.x + up * c.y) * sz;
  var out: ParticleVsOut;
  out.pos = frame.view_proj * vec4<f32>(world, 1.0);
  out.quad_uv = c;
  let alpha = clamp(p.pos_life.w * 0.5, 0.0, 1.0);
  out.color_alpha = vec4<f32>(max(p.color_seed.rgb, vec3<f32>(0.25, 0.35, 0.55)), alpha);
  return out;
}

@fragment
fn fs_particles(v: ParticleVsOut) -> @location(0) vec4<f32> {
  let r2 = dot(v.quad_uv, v.quad_uv);
  if (r2 > 1.0 || v.color_alpha.a <= 0.005) { discard; }
  let glow = (1.0 - r2) * (1.0 - r2);
  return vec4<f32>(v.color_alpha.rgb * glow * 1.6, v.color_alpha.a * glow);
}
`;

const FLINT_WEBGPU_SKINNED_DRAW_WGSL = /* wgsl */ `
struct FlintComputeFrame {
  view_proj: mat4x4<f32>,
  sun_view_proj: mat4x4<f32>,
  cam_pos_time: vec4<f32>,
  sun_dir_int: vec4<f32>,
  sun_col_exp: vec4<f32>,
};
@group(0) @binding(0) var<uniform> frame: FlintComputeFrame;

struct SkinnedVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) normal: vec3<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) tint: vec3<f32>,
};

@vertex
fn vs_skinned(
  @location(0) pos_u: vec4<f32>,
  @location(1) normal_v: vec4<f32>,
  @builtin(instance_index) layer: u32,
) -> SkinnedVsOut {
  var out: SkinnedVsOut;
  out.pos = frame.view_proj * vec4<f32>(pos_u.xyz, 1.0);
  out.normal = normalize(normal_v.xyz);
  out.uv = vec2<f32>(pos_u.w, normal_v.w);
  out.tint = vec3f(.72,.74,.78);
  if(layer==1u){out.tint=mix(vec3f(.18,.32,.12),vec3f(.54,.45,.33),1.-abs(out.normal.y));}
  if(layer==2u){out.tint=vec3f(.06,.34,.48)+vec3f(.2)*sqrt(max(0.,1.-abs(out.normal.y)));}
  return out;
}

@fragment
fn fs_skinned(v: SkinnedVsOut) -> @location(0) vec4<f32> {
  let n = normalize(v.normal);
  let l = normalize(frame.sun_dir_int.xyz);
  let ndl = max(dot(n, l), 0.0);
  let lit = v.tint * (0.25 + 0.75 * ndl) * frame.sun_col_exp.rgb;
  return vec4<f32>(lit, 1.0);
}
`;

const FLINT_WEBGPU_BLOOM_WGSL = /* wgsl */ `
struct BloomParams {
  threshold_knee: vec4<f32>, // (threshold, knee, intensity, pass_mode: 0=bright+down, 1=down, 2=upsample+add)
  texel_size: vec4<f32>,     // (1/w, 1/h, mip_level, 0)
};
@group(0) @binding(0) var<uniform> bloom: BloomParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_sampler: sampler;
@group(0) @binding(3) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var base_mip_tex: texture_2d<f32>;

// The tent has a one-output-pixel halo on descent, two on exact
// 2x ascent. Sample the halo itself with the same clamp sampler, rather
// than clamping output indices (which changes edge pixels).
var<workgroup> tile: array<vec3<f32>, 144>;
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let dims = textureDimensions(dst_tex);
  let step = u32(bloom.texel_size.w);
  var sum: vec3<f32>;
  if (step != 0u) {
    let pitch = 8u + 2u * step;
    let origin = vec2<i32>(gid.xy - lid.xy) - vec2<i32>(i32(step));
    for (var i = lane; i < pitch * pitch; i += 64u) {
      let pixel = origin + vec2<i32>(i32(i % pitch), i32(i / pitch));
      let coord = (vec2<f32>(pixel) + vec2<f32>(0.5)) / vec2<f32>(dims);
      tile[i] = textureSampleLevel(src_tex, src_sampler, coord, 0.0).rgb;
    }
    // Even lanes in a partial edge group must reach this barrier.
    workgroupBarrier();
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let c = (lid.y + step) * pitch + lid.x + step;
    let r = step * pitch;
    sum = tile[c] * 0.25;
    sum += tile[c + step] * 0.125;
    sum += tile[c - step] * 0.125;
    sum += tile[c + r] * 0.125;
    sum += tile[c - r] * 0.125;
    sum += tile[c + step + r] * 0.0625;
    sum += tile[c - step + r] * 0.0625;
    sum += tile[c + step - r] * 0.0625;
    sum += tile[c - step - r] * 0.0625;
  } else {
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let dx = vec2<f32>(bloom.texel_size.x, 0.0);
    let dy = vec2<f32>(0.0, bloom.texel_size.y);
    // 9-tap separable tent / Gaussian filter
    sum = textureSampleLevel(src_tex, src_sampler, uv, 0.0).rgb * 0.25;
    sum += textureSampleLevel(src_tex, src_sampler, uv + dx, 0.0).rgb * 0.125;
    sum += textureSampleLevel(src_tex, src_sampler, uv - dx, 0.0).rgb * 0.125;
    sum += textureSampleLevel(src_tex, src_sampler, uv + dy, 0.0).rgb * 0.125;
    sum += textureSampleLevel(src_tex, src_sampler, uv - dy, 0.0).rgb * 0.125;
    sum += textureSampleLevel(src_tex, src_sampler, uv + dx + dy, 0.0).rgb * 0.0625;
    sum += textureSampleLevel(src_tex, src_sampler, uv - dx + dy, 0.0).rgb * 0.0625;
    sum += textureSampleLevel(src_tex, src_sampler, uv + dx - dy, 0.0).rgb * 0.0625;
    sum += textureSampleLevel(src_tex, src_sampler, uv - dx - dy, 0.0).rgb * 0.0625;
  }
  if (bloom.threshold_knee.w < 0.5) {
    let luma = dot(sum, vec3<f32>(0.2126, 0.7152, 0.0722));
    let soft = clamp(luma - bloom.threshold_knee.x + bloom.threshold_knee.y, 0.0, 2.0 * bloom.threshold_knee.y);
    let contrib = max(luma - bloom.threshold_knee.x, (soft * soft) / max(0.0001, 4.0 * bloom.threshold_knee.y));
    sum = sum * (contrib / max(luma, 0.0001));
  } else if (bloom.threshold_knee.w >= 1.5) {
    let base_col = textureLoad(base_mip_tex, vec2<i32>(gid.xy), 0).rgb;
    sum = base_col + sum * bloom.threshold_knee.z;
    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(sum, 1.0));
    return;
  }
  textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(sum * bloom.threshold_knee.z, 1.0));
}
`;

const FLINT_WEBGPU_SHADOW_WGSL = /* wgsl */ `
struct FlintFrameUniforms {
  view_proj: mat4x4<f32>,
  light_view_proj: mat4x4<f32>,
  eye_time: vec4<f32>,
  sun_dir_strength: vec4<f32>,
  sun_color_env: vec4<f32>,
  sky_zenith: vec4<f32>,
  sky_horizon: vec4<f32>,
  viewport_fog: vec4<f32>,
  water_clip: vec4<f32>,
};
struct FlintDrawTransform {
  model: mat4x4<f32>,
  color_metallic: vec4<f32>,
  emission_roughness: vec4<f32>,
  pbr_extra: vec4<f32>,
};
@group(0) @binding(0) var<uniform> frame: FlintFrameUniforms;
@group(0) @binding(2) var<storage, read> draw_transforms: array<FlintDrawTransform>;

@vertex
fn vs_shadow(@location(0) position: vec3<f32>, @builtin(instance_index) inst: u32) -> @builtin(position) vec4<f32> {
  let wp = draw_transforms[inst].model * vec4<f32>(position, 1.0);
  return frame.light_view_proj * wp;
}
`;

const FLINT_WEBGPU_SKY_WGSL = /* wgsl */ `
struct FlintFrameUniforms {
  view_proj: mat4x4<f32>,
  light_view_proj: mat4x4<f32>,
  eye_time: vec4<f32>,
  sun_dir_strength: vec4<f32>,
  sun_color_env: vec4<f32>,
  sky_zenith: vec4<f32>,
  sky_horizon: vec4<f32>,
  viewport_fog: vec4<f32>,
  water_clip: vec4<f32>,
};
@group(0) @binding(0) var<uniform> frame: FlintFrameUniforms;

struct SkyOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
  var p = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0)
  );
  let xy = p[vid];
  var o: SkyOut;
  o.pos = vec4<f32>(xy, 0.999999, 1.0);
  o.uv = xy * 0.5 + vec2<f32>(0.5);
  return o;
}

@fragment
fn fs_sky(inp: SkyOut) -> @location(0) vec4<f32> {
  let h = clamp(inp.uv.y, 0.0, 1.0);
  let grad = pow(h, 0.65);
  var col = mix(frame.sky_horizon.rgb, frame.sky_zenith.rgb, grad);
  let sun_h = clamp(frame.sun_dir_strength.y * 0.5 + 0.5, 0.0, 1.0);
  let horizon_glow = exp(-abs(h - sun_h * 0.45) * 6.0) * 0.18 * frame.sun_dir_strength.w;
  col += frame.sun_color_env.rgb * horizon_glow;
  return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
}
`;

const FLINT_WEBGPU_WATER_WGSL = /* wgsl */ `
struct FlintFrameUniforms {
  view_proj: mat4x4<f32>,
  light_view_proj: mat4x4<f32>,
  eye_time: vec4<f32>,
  sun_dir_strength: vec4<f32>,
  sun_color_env: vec4<f32>,
  sky_zenith: vec4<f32>,
  sky_horizon: vec4<f32>,
  viewport_fog: vec4<f32>,
  water_clip: vec4<f32>,
};
struct FlintDrawTransform {
  model: mat4x4<f32>,
  color_metallic: vec4<f32>,
  emission_roughness: vec4<f32>,
  pbr_extra: vec4<f32>,
};
struct FlintWaterUniforms {
  inv_view_proj: mat4x4<f32>,
  absorption_level: vec4<f32>,
  wave_foam_time: vec4<f32>,
  depth_dims: vec4<f32>,
};
@group(0) @binding(0) var<uniform> frame: FlintFrameUniforms;
@group(0) @binding(2) var<storage, read> draw_transforms: array<FlintDrawTransform>;
@group(1) @binding(0) var<uniform> water: FlintWaterUniforms;
@group(1) @binding(1) var water_refl_tex: texture_2d<f32>;
@group(1) @binding(2) var opaque_hdr_tex: texture_2d<f32>;
@group(1) @binding(3) var opaque_depth_tex: texture_depth_2d;
@group(1) @binding(4) var water_sampler: sampler;

struct WaterVsIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) color: vec4<f32>,
};
struct WaterVsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_water(v: WaterVsIn, @builtin(instance_index) inst: u32) -> WaterVsOut {
  let wp = (draw_transforms[inst].model * vec4<f32>(v.position, 1.0)).xyz;
  var o: WaterVsOut;
  o.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
  o.world_pos = wp;
  return o;
}

@fragment
fn fs_water(inp: WaterVsOut) -> @location(0) vec4<f32> {
  let screen_uv = clamp(inp.clip_pos.xy * frame.viewport_fog.xy, vec2<f32>(0.001), vec2<f32>(0.999));
  let max_xy = max(vec2<i32>(1, 1), vec2<i32>(i32(water.depth_dims.x), i32(water.depth_dims.y))) - vec2<i32>(1, 1);
  let pix = clamp(vec2<i32>(inp.clip_pos.xy), vec2<i32>(0, 0), max_xy);
  let raw_depth = textureLoad(opaque_depth_tex, pix, 0);
  let ndc = vec4<f32>(screen_uv.x * 2.0 - 1.0, 1.0 - screen_uv.y * 2.0, raw_depth, 1.0);
  let seabed_h = water.inv_view_proj * ndc;
  let seabed_world = seabed_h.xyz / max(abs(seabed_h.w), 1e-5);
  let water_depth = select(max(0.0, inp.world_pos.y - seabed_world.y), 12.0, raw_depth >= 0.9999);

  let ws = max(0.15, water.wave_foam_time.x);
  let wt = water.wave_foam_time.y;
  let foam_amp = water.wave_foam_time.z;
  let w1 = sin(inp.world_pos.x * ws * 2.1 + wt * 1.9) * cos(inp.world_pos.z * ws * 1.7 - wt * 1.4);
  let w2 = cos((inp.world_pos.x - inp.world_pos.z) * ws * 3.3 + wt * 2.6);
  let slope = vec2<f32>(
    cos(inp.world_pos.x * ws * 2.1 + wt * 1.9) * ws * 0.075 - sin((inp.world_pos.x - inp.world_pos.z) * ws * 3.3 + wt * 2.6) * ws * 0.045,
    -sin(inp.world_pos.z * ws * 1.7 - wt * 1.4) * ws * 0.065 + sin((inp.world_pos.x - inp.world_pos.z) * ws * 3.3 + wt * 2.6) * ws * 0.045
  );
  let N = normalize(vec3<f32>(slope.x, 1.0, slope.y));
  let V = normalize(frame.eye_time.xyz - inp.world_pos);
  let L = normalize(frame.sun_dir_strength.xyz);
  let R = reflect(-V, N);

  let absorp = max(vec3<f32>(0.02), water.absorption_level.rgb);
  let transmittance = exp(-absorp * water_depth);
  let refr_uv = clamp(screen_uv + N.xz * (0.025 * min(1.0, water_depth)), vec2<f32>(0.002), vec2<f32>(0.998));
  let refr = textureSampleLevel(opaque_hdr_tex, water_sampler, refr_uv, 0.0).rgb;
  let deep_col = mix(vec3<f32>(0.02, 0.09, 0.14), absorp * 0.18, 0.35);
  let underwater = refr * transmittance + (vec3<f32>(1.0) - transmittance) * deep_col;

  let refl_uv = clamp(screen_uv + N.xz * 0.045, vec2<f32>(0.002), vec2<f32>(0.998));
  var refl_col = textureSampleLevel(water_refl_tex, water_sampler, refl_uv, 0.0).rgb;
  if (water.wave_foam_time.w < 0.5) {
    refl_col = mix(frame.sky_horizon.rgb, frame.sky_zenith.rgb, clamp(R.y * 0.5 + 0.5, 0.0, 1.0));
  }
  // Screen-space reflection (SSR) raymarch in opaque depth buffer
  var ssr_hit = 0.0;
  var ssr_col = vec3<f32>(0.0);
  var ray_len = 0.35;
  for (var si = 0; si < 8; si = si + 1) {
    let march_p = inp.world_pos + R * ray_len;
    let clip_p = frame.view_proj * vec4<f32>(march_p, 1.0);
    if (clip_p.w > 0.01) {
      let ndc_p = clip_p.xyz / clip_p.w;
      let uv_p = vec2<f32>(ndc_p.x * 0.5 + 0.5, 0.5 - ndc_p.y * 0.5);
      if (uv_p.x > 0.01 && uv_p.x < 0.99 && uv_p.y > 0.01 && uv_p.y < 0.99 && ndc_p.z > 0.0 && ndc_p.z < 1.0) {
        let s_pix = clamp(vec2<i32>(uv_p * water.depth_dims.xy), vec2<i32>(0, 0), max_xy);
        let s_depth = textureLoad(opaque_depth_tex, s_pix, 0);
        if (s_depth < 0.9999 && ndc_p.z > s_depth && ndc_p.z < s_depth + 0.025) {
          ssr_col = textureSampleLevel(opaque_hdr_tex, water_sampler, uv_p, 0.0).rgb;
          ssr_hit = 0.78;
          break;
        }
      }
    }
    ray_len = ray_len * 1.45 + 0.25;
  }
  refl_col = mix(refl_col, ssr_col, ssr_hit);

  let ndv = clamp(dot(N, V), 0.0, 1.0);
  let fresnel = 0.02 + 0.98 * pow(1.0 - ndv, 5.0);
  let H = normalize(L + V);
  let spec = pow(max(dot(N, H), 0.0), 192.0) * 2.2 * frame.sun_color_env.rgb * frame.sun_dir_strength.w;
  var col = mix(underwater, refl_col + spec, fresnel);

  let crest = smoothstep(0.55, 0.95, 0.5 + 0.5 * (w1 * 0.6 + w2 * 0.4));
  let shore = smoothstep(0.45, 0.0, water_depth);
  let foam_mask = clamp((crest * 0.65 + shore * 0.85) * foam_amp, 0.0, 1.0);
  col = mix(col, vec3<f32>(0.92, 0.96, 0.99), foam_mask * 0.65);

  let fog_density = frame.viewport_fog.z;
  if (fog_density > 0.00001) {
    let fog_dist = length(frame.eye_time.xyz - inp.world_pos);
    let fog_t = 1.0 - exp(-fog_dist * fog_density);
    col = mix(col, frame.sky_horizon.rgb, clamp(fog_t, 0.0, 0.92));
  }
  return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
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

fn flint_agx_tonemap(hdr: vec3<f32>) -> vec3<f32> {
  // Exact AgX + outset + sRGB OETF parity matching WebGL2 displayAgX & aaa_post_tsr.mojo eval_agx_tonemap_cpu
  let luma = vec3<f32>(0.2126, 0.7152, 0.0722);
  let rgb0 = max(hdr, vec3<f32>(1e-6));
  let y = dot(rgb0, luma);
  let shadow = smoothstep(0.0, 0.035, y);
  let rgb = max(vec3<f32>(1e-6), mix(vec3<f32>(y), rgb0, 0.38 + 0.62 * shadow));
  let inset = vec3<f32>(
    dot(rgb, vec3<f32>(0.84247906, 0.07843360, 0.07922375)),
    dot(rgb, vec3<f32>(0.04232824, 0.87846864, 0.07916613)),
    dot(rgb, vec3<f32>(0.04237565, 0.07843360, 0.87914297)),
  );
  let x = clamp((log2(max(inset, vec3<f32>(1e-6))) + vec3<f32>(12.47393)) / vec3<f32>(18.0), vec3<f32>(0.0), vec3<f32>(1.0));
  let x2 = x * x;
  let x4 = x2 * x2;
  let sigmoid = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
  let c = pow(clamp(sigmoid, vec3<f32>(1e-6), vec3<f32>(1.0)), vec3<f32>(2.816));
  let toe = 1.0093 * c * (c + vec3<f32>(0.0012)) / (c + vec3<f32>(0.0105));
  let outset = vec3<f32>(
    dot(toe, vec3<f32>(1.1968790, -0.0980209, -0.0988581)),
    dot(toe, vec3<f32>(-0.0528969, 1.1519031, -0.0990062)),
    dot(toe, vec3<f32>(-0.0529716, -0.0980435, 1.1510151)),
  );
  let lin = clamp(mix(vec3<f32>(dot(outset, luma)), outset, 1.0 + 0.24 * shadow), vec3<f32>(0.0), vec3<f32>(1.0));
  let srgb_lo = lin * 12.92;
  let srgb_hi = 1.055 * pow(max(lin, vec3<f32>(1e-6)), vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
  return select(srgb_lo, srgb_hi, lin >= vec3<f32>(0.0031308));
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

const FLINT_WEBGPU_3DGS_WGSL = /* wgsl */ `
struct FlintSplatUniforms {
  view_proj: mat4x4<f32>,
  eye_tan: vec4<f32>,          // (eye.xyz, tanHalfFov)
  fwd_aspect: vec4<f32>,       // (fwd.xyz, aspect)
  rgt_halfH: vec4<f32>,        // (right.xyz, halfHeight)
  up_near: vec4<f32>,          // (up.xyz, nearZ)
  vp_wh_deg_stride: vec4<f32>, // (width, height, maxShDeg, vec4sPerSplat)
};

@group(0) @binding(0) var<uniform> u_splat: FlintSplatUniforms;
@group(0) @binding(1) var<storage, read> splat_data: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> splat_order: array<u32>;

struct SplatVertOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) delta_px: vec2<f32>,
  @location(1) conic: vec3<f32>,
  @location(2) rgb_lin: vec3<f32>,
  @location(3) opacity: f32,
};

fn flint_srgb_to_lin_v3(c: vec3<f32>) -> vec3<f32> {
  let cl = max(c, vec3<f32>(0.0));
  let lo = cl / 12.92;
  let hi = pow((cl + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
  return select(hi, lo, cl <= vec3<f32>(0.04045));
}

@vertex
fn vs_splat(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) iid: u32,
) -> SplatVertOut {
  var out: SplatVertOut;
  out.clip_pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
  out.delta_px = vec2<f32>(0.0);
  out.conic = vec3<f32>(0.0);
  out.rgb_lin = vec3<f32>(0.0);
  out.opacity = 0.0;

  let sid = splat_order[iid];
  let stride = u32(max(4.0, u_splat.vp_wh_deg_stride.w + 0.5));
  let base = sid * stride;

  let v0 = splat_data[base + 0u];
  let pos_w = v0.xyz;
  let op = v0.w;
  if (op <= 0.004) {
    return out;
  }

  let eye = u_splat.eye_tan.xyz;
  let tan_hy = max(1e-4, u_splat.eye_tan.w);
  let fwd = u_splat.fwd_aspect.xyz;
  let aspect = max(1e-4, u_splat.fwd_aspect.w);
  let rgt = u_splat.rgt_halfH.xyz;
  let half_h = u_splat.rgt_halfH.w;
  let up_v = u_splat.up_near.xyz;
  let near_z = max(0.01, u_splat.up_near.w);
  let vp_w = max(1.0, u_splat.vp_wh_deg_stride.x);
  let vp_h = max(1.0, u_splat.vp_wh_deg_stride.y);

  let rel = pos_w - eye;
  let vx = dot(rel, rgt);
  let vy = dot(rel, up_v);
  let vz = dot(rel, fwd);
  if (vz <= near_z) {
    return out;
  }

  let v1 = splat_data[base + 1u]; // s00, s01, s02, s11
  let v2 = splat_data[base + 2u]; // s12, s22, sh_deg, pad
  let s00 = v1.x; let s01 = v1.y; let s02 = v1.z; let s11 = v1.w;
  let s12 = v2.x; let s22 = v2.y;

  var j0 = vec3<f32>(0.0);
  var j1 = vec3<f32>(0.0);
  if (half_h > 0.0) {
    let f_ortho = 0.5 * vp_h / half_h;
    j0 = vec3<f32>(f_ortho, 0.0, 0.0);
    j1 = vec3<f32>(0.0, f_ortho, 0.0);
  } else {
    let tan_hx = tan_hy * aspect;
    let fx = 0.5 * vp_w / tan_hx;
    let fy = 0.5 * vp_h / tan_hy;
    let inv_z = 1.0 / vz;
    let uc = clamp(vx * inv_z, -1.3 * tan_hx, 1.3 * tan_hx);
    let vc = clamp(vy * inv_z, -1.3 * tan_hy, 1.3 * tan_hy);
    j0 = vec3<f32>(fx * inv_z, 0.0, -fx * uc * inv_z);
    j1 = vec3<f32>(0.0, fy * inv_z, -fy * vc * inv_z);
  }

  let t0 = rgt * j0.x + up_v * j0.y + fwd * j0.z;
  let t1 = rgt * j1.x + up_v * j1.y + fwd * j1.z;
  let sv0 = vec3<f32>(
    s00 * t0.x + s01 * t0.y + s02 * t0.z,
    s01 * t0.x + s11 * t0.y + s12 * t0.z,
    s02 * t0.x + s12 * t0.y + s22 * t0.z
  );
  let sv1 = vec3<f32>(
    s00 * t1.x + s01 * t1.y + s02 * t1.z,
    s01 * t1.x + s11 * t1.y + s12 * t1.z,
    s02 * t1.x + s12 * t1.y + s22 * t1.z
  );

  let cov00 = dot(t0, sv0) + 0.3;
  let cov01 = dot(t0, sv1);
  let cov11 = dot(t1, sv1) + 0.3;
  let det = cov00 * cov11 - cov01 * cov01;
  if (det <= 1e-6) {
    return out;
  }
  let inv_det = 1.0 / det;
  let conic = vec3<f32>(cov11 * inv_det, -cov01 * inv_det, cov00 * inv_det);

  let mid = 0.5 * (cov00 + cov11);
  let rad = sqrt(max(0.0, mid * mid - det));
  let l1 = mid + rad;
  let l2 = max(0.1, mid - rad);
  var e1 = vec2<f32>(1.0, 0.0);
  if (abs(cov01) > 1e-7) {
    if (cov00 >= cov11) {
      e1 = normalize(vec2<f32>(l1 - cov11, cov01));
    } else {
      e1 = normalize(vec2<f32>(cov01, l1 - cov00));
    }
  } else if (cov11 > cov00) {
    e1 = vec2<f32>(0.0, 1.0);
  }
  let e2 = vec2<f32>(-e1.y, e1.x);
  let max_r = max(vp_w, vp_h);
  let r1 = min(max_r, 3.0 * sqrt(l1));
  let r2 = min(max_r, 3.0 * sqrt(l2));

  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0)
  );
  let corner = corners[vid % 6u];
  let d_px = corner.x * r1 * e1 + corner.y * r2 * e2;
  let clip_c = u_splat.view_proj * vec4<f32>(pos_w, 1.0);
  if (clip_c.w <= 1e-6) {
    return out;
  }
  let ndc_c = clip_c.xyz / clip_c.w;
  let ndc_off = vec2<f32>(2.0 * d_px.x / vp_w, 2.0 * d_px.y / vp_h);

  // SH degree 0..3 evaluation
  let sh_dc = splat_data[base + 3u].xyz;
  var rgb = vec3<f32>(0.5) + 0.28209479 * sh_dc;
  let max_deg = min(i32(u_splat.vp_wh_deg_stride.z + 0.5), i32(v2.z + 0.5));
  if (max_deg >= 1 && stride >= 16u) {
    let dir = normalize(rel);
    let dx = dir.x; let dy = dir.y; let dz = dir.z;
    let c1 = 0.48860251;
    let r4 = splat_data[base + 4u];
    let r5 = splat_data[base + 5u];
    let r6 = splat_data[base + 6u];
    let s1 = vec3<f32>(r4.x, r4.y, r4.z);
    let s2 = vec3<f32>(r4.w, r5.x, r5.y);
    let s3 = vec3<f32>(r5.z, r5.w, r6.x);
    rgb = rgb - c1 * dy * s1 + c1 * dz * s2 - c1 * dx * s3;
    if (max_deg >= 2) {
      let xx = dx * dx; let yy = dy * dy; let zz = dz * dz;
      let xy = dx * dy; let yz = dy * dz; let xz = dx * dz;
      let r7 = splat_data[base + 7u];
      let r8 = splat_data[base + 8u];
      let r9 = splat_data[base + 9u];
      let s4 = vec3<f32>(r6.y, r6.z, r6.w);
      let s5 = vec3<f32>(r7.x, r7.y, r7.z);
      let s6 = vec3<f32>(r7.w, r8.x, r8.y);
      let s7 = vec3<f32>(r8.z, r8.w, r9.x);
      let s8 = vec3<f32>(r9.y, r9.z, r9.w);
      rgb += (1.09254843 * xy) * s4
           + (-1.09254843 * yz) * s5
           + (0.31539157 * (2.0 * zz - xx - yy)) * s6
           + (-1.09254843 * xz) * s7
           + (0.54627422 * (xx - yy)) * s8;
      if (max_deg >= 3) {
        let r10 = splat_data[base + 10u];
        let r11 = splat_data[base + 11u];
        let r12 = splat_data[base + 12u];
        let r13 = splat_data[base + 13u];
        let r14 = splat_data[base + 14u];
        let r15 = splat_data[base + 15u];
        let s9  = vec3<f32>(r10.x, r10.y, r10.z);
        let s10 = vec3<f32>(r10.w, r11.x, r11.y);
        let s11 = vec3<f32>(r11.z, r11.w, r12.x);
        let s12 = vec3<f32>(r12.y, r12.z, r12.w);
        let s13 = vec3<f32>(r13.x, r13.y, r13.z);
        let s14 = vec3<f32>(r13.w, r14.x, r14.y);
        let s15 = vec3<f32>(r14.z, r14.w, r15.x);
        rgb += (-0.59004359 * dy * (3.0 * xx - yy)) * s9
             + (2.89061144 * xy * dz) * s10
             + (-0.45704580 * dy * (4.0 * zz - xx - yy)) * s11
             + (0.37317633 * dz * (2.0 * zz - 3.0 * xx - 3.0 * yy)) * s12
             + (-0.45704580 * dx * (4.0 * zz - xx - yy)) * s13
             + (1.44530572 * dz * (xx - yy)) * s14
             + (-0.59004359 * dx * (xx - 3.0 * yy)) * s15;
      }
    }
  }

  out.clip_pos = vec4<f32>(ndc_c.xy + ndc_off, ndc_c.z, 1.0);
  out.delta_px = d_px;
  out.conic = conic;
  out.rgb_lin = flint_srgb_to_lin_v3(max(rgb, vec3<f32>(0.0)));
  out.opacity = op;
  return out;
}

@fragment
fn fs_splat(inp: SplatVertOut) -> @location(0) vec4<f32> {
  if (inp.opacity <= 0.004) {
    discard;
  }
  let dx = inp.delta_px.x;
  let dy = inp.delta_px.y;
  let power = -0.5 * (inp.conic.x * dx * dx + 2.0 * inp.conic.y * dx * dy + inp.conic.z * dy * dy);
  if (power > 0.0 || power < -4.5) {
    discard;
  }
  let alpha = min(0.99, inp.opacity * exp(power));
  if (alpha < (1.0 / 255.0)) {
    discard;
  }
  return vec4<f32>(inp.rgb_lin * alpha, alpha);
}
`;

/**
 * Generates a full 2D RGBA8 box-filtered mipmap pyramid down to 1x1 for WebGPU `mipLevelCount` parity.
 */
function generateMipmaps2D(width, height, rgba) {
  const w0 = Math.max(1, width | 0);
  const h0 = Math.max(1, height | 0);
  const src0 = rgba instanceof Uint8Array ? rgba : new Uint8Array(rgba);
  const levels = [{ width: w0, height: h0, data: src0 }];
  let curW = w0;
  let curH = h0;
  let cur = src0;
  while (curW > 1 || curH > 1) {
    const nextW = Math.max(1, curW >> 1);
    const nextH = Math.max(1, curH >> 1);
    const next = new Uint8Array(nextW * nextH * 4);
    for (let y = 0; y < nextH; y++) {
      const sy0 = Math.min(curH - 1, y * 2);
      const sy1 = Math.min(curH - 1, y * 2 + 1);
      for (let x = 0; x < nextW; x++) {
        const sx0 = Math.min(curW - 1, x * 2);
        const sx1 = Math.min(curW - 1, x * 2 + 1);
        const i00 = (sy0 * curW + sx0) * 4;
        const i10 = (sy0 * curW + sx1) * 4;
        const i01 = (sy1 * curW + sx0) * 4;
        const i11 = (sy1 * curW + sx1) * 4;
        const dst = (y * nextW + x) * 4;
        next[dst + 0] = (cur[i00 + 0] + cur[i10 + 0] + cur[i01 + 0] + cur[i11 + 0] + 2) >> 2;
        next[dst + 1] = (cur[i00 + 1] + cur[i10 + 1] + cur[i01 + 1] + cur[i11 + 1] + 2) >> 2;
        next[dst + 2] = (cur[i00 + 2] + cur[i10 + 2] + cur[i01 + 2] + cur[i11 + 2] + 2) >> 2;
        next[dst + 3] = (cur[i00 + 3] + cur[i10 + 3] + cur[i01 + 3] + cur[i11 + 3] + 2) >> 2;
      }
    }
    levels.push({ width: nextW, height: nextH, data: next });
    curW = nextW;
    curH = nextH;
    cur = next;
  }
  return { mipLevelCount: levels.length, levels };
}

/**
 * Sorts alpha-transparent draw items strictly back-to-front by squared distance to camera `eye`.
 */
function sortTransparentDraws(items, eye) {
  const cx = eye?.[0] ?? 0;
  const cy = eye?.[1] ?? 0;
  const cz = eye?.[2] ?? 0;
  return items.slice().sort((a, b) => {
    const ma = a.draw?.matrix;
    const mb = b.draw?.matrix;
    const ax = (ma && ma.length >= 15 ? ma[12] : 0) - cx;
    const ay = (ma && ma.length >= 15 ? ma[13] : 0) - cy;
    const az = (ma && ma.length >= 15 ? ma[14] : 0) - cz;
    const bx = (mb && mb.length >= 15 ? mb[12] : 0) - cx;
    const by = (mb && mb.length >= 15 ? mb[13] : 0) - cy;
    const bz = (mb && mb.length >= 15 ? mb[14] : 0) - cz;
    const da = ax * ax + ay * ay + az * az;
    const db = bx * bx + by * by + bz * bz;
    return db - da;
  });
}

/**
 * Wraps a pure-Mojo `shader_transpile.mojo:emit_wgsl()` custom surface snippet into a complete
 * Forward+ PBR WebGPU vertex+fragment WGSL module without binding or struct collisions.
 */
function buildWebGPUSurfaceModule(wgslSnippet = "", options = {}) {
  const snippet = String(wgslSnippet || "").trim();
  const hasCustom = Boolean(snippet && /\bfn\s+flint_eval_surface\s*\(/.test(snippet));
  const usesWpo = hasCustom && (
    options.usesWpo === true ||
    /\/\/\s*uses_wpo:\s*true\b/.test(snippet) ||
    (options.usesWpo !== false && !/\/\/\s*uses_wpo:\s*false\b/.test(snippet) && /\bworld_pos_offset\s*=/.test(snippet) && !/world_pos_offset\s*=\s*clamp\(\s*vec3<f32>\(\s*0\.0\s*,\s*0\.0\s*,\s*0\.0\s*\)/.test(snippet))
  ) && !/\b(?:dpdx|dpdy|fwidth|textureSample)\s*\(/.test(snippet);
  const declaresParams = /\bstruct\s+FlintShaderParams\b/.test(snippet);
  const declaresAudio = /\bstruct\s+FlintAudioTelemetry\b/.test(snippet);
  const declaresAlbedo = /\bvar\s+flint_albedo_tex\b/.test(snippet);
  const declaresNormal = /\bvar\s+flint_normal_tex\b/.test(snippet);
  const declaresOrm = /\bvar\s+flint_orm_tex\b/.test(snippet);
  const declaresDetail = /\bvar\s+flint_detail_tex\b/.test(snippet);
  const declaresSampler = /\bvar\s+flint_sampler\b/.test(snippet);
  const declaresSurfaceIn = /\bstruct\s+FlintSurfaceIn\b/.test(snippet);

  const prelude = `
struct FlintFrameUniforms {
  view_proj: mat4x4<f32>,
  light_view_proj: mat4x4<f32>,
  eye_time: vec4<f32>,           // (eye.xyz, time)
  sun_dir_strength: vec4<f32>,   // (sun.xyz, sun_strength)
  sun_color_env: vec4<f32>,      // (sun_rgb, env_strength)
  sky_zenith: vec4<f32>,         // (zenith_rgb, light_count)
  sky_horizon: vec4<f32>,        // (horizon_rgb, exposure)
  viewport_fog: vec4<f32>,       // (1/w, 1/h, fog_density, shadow_enabled)
  water_clip: vec4<f32>,         // (clip_enabled, water_level_y, 0, 0)
  ibl_sh: array<vec4<f32>, 9>,   // L2 spherical harmonics irradiance probe (SH0..SH8)
  ibl_params: vec4<f32>,         // (has_sh, sh_strength, pmrem_strength, 0)
  lookdev_toon: vec4<f32>,       // (toon_strength, toon_bands, toon_rim, 0)
  lookdev_glass: vec4<f32>,      // (glass_enabled, glass_ior, 0, 0)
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
struct FlintClusterParams {
  grid: vec4<u32>,               // (nx, ny, nz, light_count)
  proj_info: vec4<f32>,          // (near, far, tan_half_fov, aspect)
  view: mat4x4<f32>,             // world-to-view (+X right, +Y up, +Z forward)
};
struct FlintMaterialUniform {
  base_color_opacity: vec4<f32>,
  emissive_roughness: vec4<f32>,
  metallic_coat_irid_sss: vec4<f32>,
  uv_scale_flags: vec4<f32>,
  sheen_spec: vec4<f32>,         // (sheen_r, sheen_g, sheen_b, sheen_roughness)
  extra_factors: vec4<f32>,      // (specular_factor, occlusion_strength, uv_mask, emission_map_flag)
  coat_extra: vec4<f32>,         // (clearcoat_roughness, spot_shadow_strength, 0, 0)
};

@group(0) @binding(0) var<uniform> frame: FlintFrameUniforms;
@group(0) @binding(1) var<storage, read> lights: array<FlintLight>;
@group(0) @binding(2) var<storage, read> draw_transforms: array<FlintDrawTransform>;
@group(0) @binding(3) var<storage, read> cluster_counts: array<u32>;
@group(0) @binding(4) var<storage, read> cluster_indices: array<u32>;
@group(0) @binding(5) var<uniform> cluster_params: FlintClusterParams;
@group(0) @binding(6) var shadow_map: texture_depth_2d;
@group(0) @binding(7) var shadow_sampler: sampler_comparison;

${declaresParams ? "" : `struct FlintShaderParams { data: array<vec4<f32>, 4>, };
@group(1) @binding(0) var<uniform> flint_params: FlintShaderParams;`}
${declaresAlbedo ? "" : `@group(1) @binding(1) var flint_albedo_tex: texture_2d<f32>;`}
${declaresSampler ? "" : `@group(1) @binding(2) var flint_sampler: sampler;`}
${declaresAudio ? "" : `struct FlintAudioTelemetry { data: array<vec4<f32>, 4>, };
@group(1) @binding(3) var<uniform> flint_audio: FlintAudioTelemetry;`}
@group(1) @binding(4) var<uniform> material: FlintMaterialUniform;
${declaresNormal ? "" : `@group(1) @binding(5) var flint_normal_tex: texture_2d<f32>;`}
${declaresOrm ? "" : `@group(1) @binding(6) var flint_orm_tex: texture_2d<f32>;`}
${declaresDetail ? "" : `@group(1) @binding(7) var flint_detail_tex: texture_2d<f32>;`}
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

  // The reflection path clips below the water line. The main view never
  // clips, so its opaque variant can use hardware early depth rejection.
  const noMaps = options.unmapped && !hasCustom;
  // Default main-pass materials can specialize inactive lobes. Keep the
  // original equations for every active lobe and for all custom shaders.
  const simple = options.mainPass && options.fastShading && !hasCustom;
  const compareShadow = simple ? "textureSampleCompareLevel" : "textureSampleCompare";
  const body = `
struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) color: vec4<f32>,
  @location(4) uv1: vec2<f32>,
};
struct VertexOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) local_pos: vec3<f32>,
  @location(2) normal: vec3<f32>,
  @location(3) uv: vec2<f32>,
  @location(4) color: vec4<f32>,
  @location(5) @interpolate(flat) instance_id: u32,
  @location(6) uv1: vec2<f32>,
};

@vertex
fn vs_main(v: VertexIn, @builtin(instance_index) inst: u32) -> VertexOut {
  let xform = draw_transforms[inst];
  var wp = (xform.model * vec4<f32>(v.position, 1.0)).xyz;
  let wn = normalize((xform.model * vec4<f32>(v.normal, 0.0)).xyz);
  let v_uv = v.uv * material.uv_scale_flags.xy;
  let v_uv1 = v.uv1 * material.uv_scale_flags.xy;
  ${
    usesWpo
      ? `
  var vsinp: FlintSurfaceIn;
  vsinp.world_pos = wp;
  vsinp.local_pos = v.position;
  vsinp.normal = wn;
  vsinp.uv = v_uv;
  vsinp.ddx_uv = vec2<f32>(0.0, 0.0);
  vsinp.ddy_uv = vec2<f32>(0.0, 0.0);
  vsinp.view_dir = normalize(frame.eye_time.xyz - wp);
  vsinp.time = frame.eye_time.w;
  vsinp.color = material.base_color_opacity.rgb * xform.color_metallic.rgb * v.color.rgb;
  vsinp.values = vec3<f32>(material.emissive_roughness.w, material.metallic_coat_irid_sss.x, 1.0);
  vsinp.has_texture = material.uv_scale_flags.z > 0.5;
  vsinp.has_normal_tex = material.uv_scale_flags.w > 0.5;
  vsinp.has_orm_tex = (material.uv_scale_flags.z - floor(material.uv_scale_flags.z)) > 0.1;
  vsinp.has_detail_tex = (material.uv_scale_flags.w - floor(material.uv_scale_flags.w)) > 0.1;
  vsinp.albedo_tex = select(0xFFFFu, 1u, vsinp.has_texture);
  vsinp.normal_tex = select(0xFFFFu, 5u, vsinp.has_normal_tex);
  vsinp.orm_tex = select(0xFFFFu, 6u, vsinp.has_orm_tex);
  vsinp.detail_tex = select(0xFFFFu, 7u, vsinp.has_detail_tex);
  vsinp.vertex_ao = 1.0;
  vsinp.instance_id = inst;
  vsinp.material_id = 0u;
  vsinp.camera_pos = frame.eye_time.xyz;
  let vcs = flint_eval_surface(vsinp);
  wp = wp + vcs.world_pos_offset;
  `
      : ""
  }
  var out: VertexOut;
  out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
  out.world_pos = wp;
  out.local_pos = v.position;
  out.normal = wn;
  out.uv = v_uv;
  out.color = v.color;
  out.instance_id = inst;
  out.uv1 = v_uv1;
  return out;
}

fn flint_thin_film_iridescence(cos_theta: f32, strength: f32) -> vec3<f32> {
  if (strength <= 0.001) { return vec3<f32>(1.0); }
  let phase = (1.0 - clamp(cos_theta, 0.0, 1.0)) * 6.2831853;
  let shift = vec3<f32>(0.5 + 0.5 * cos(phase), 0.5 + 0.5 * cos(phase + 2.094), 0.5 + 0.5 * cos(phase + 4.188));
  return mix(vec3<f32>(1.0), shift * 1.35, clamp(strength, 0.0, 1.0));
}

fn flint_eval_sh9(d: vec3<f32>) -> vec3<f32> {
  // L2 9-band spherical harmonics irradiance evaluation matching WebGL2 probe SH9
  var irr = frame.ibl_sh[0].rgb * 0.282095;
  irr += frame.ibl_sh[1].rgb * (0.488603 * d.y);
  irr += frame.ibl_sh[2].rgb * (0.488603 * d.z);
  irr += frame.ibl_sh[3].rgb * (0.488603 * d.x);
  irr += frame.ibl_sh[4].rgb * (1.092548 * d.x * d.y);
  irr += frame.ibl_sh[5].rgb * (1.092548 * d.y * d.z);
  irr += frame.ibl_sh[6].rgb * (0.315392 * (3.0 * d.z * d.z - 1.0));
  irr += frame.ibl_sh[7].rgb * (1.092548 * d.x * d.z);
  irr += frame.ibl_sh[8].rgb * (0.546274 * (d.x * d.x - d.y * d.y));
  return max(irr, vec3<f32>(0.0));
}

fn flint_eval_pmrem_env(dir: vec3<f32>, roughness: f32) -> vec3<f32> {
  // Prefiltered multi-roughness environment cubemap / sky+SH9 specular lobe matching Tier-0 IBL
  let d = normalize(dir);
  let sky_t = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
  let sky_col = mix(frame.sky_horizon.rgb, frame.sky_zenith.rgb, pow(sky_t, mix(0.65, 1.15, roughness)));
  ${simple ? "var env_base = sky_col; if (frame.ibl_params.x > 0.5) {" : ""}
  let sh_dir = flint_eval_sh9(d);
  let sh_avg = max(frame.ibl_sh[0].rgb * 0.282095, vec3<f32>(0.0));
  let sh_spec = mix(sh_dir, sh_avg, clamp(roughness * roughness, 0.0, 1.0)) * frame.ibl_params.y;
  ${simple ? "env_base = sh_spec; }" : "let env_base = select(sky_col, sh_spec, frame.ibl_params.x > 0.5);"}
  let sun_d = max(dot(d, normalize(frame.sun_dir_strength.xyz)), 0.0);
  let sun_lobe = pow(sun_d, mix(128.0, 4.0, roughness)) * (1.0 - roughness * 0.85) * 0.45;
  return env_base + frame.sun_color_env.rgb * sun_lobe;
}

@fragment
fn fs_main(inp: VertexOut) -> @location(0) vec4<f32> {
  ${options.mainPass ? "" : `if (frame.water_clip.x > 0.5 && inp.world_pos.y < frame.water_clip.y) {
    discard;
  }`}
  let V = normalize(frame.eye_time.xyz - inp.world_pos);
  var N = normalize(inp.normal);
  ${noMaps ? `let albedo_tex = vec4<f32>(1.0);
  let normal_tex = vec3<f32>(0.0, 0.0, 1.0);
  let orm_tex = vec4<f32>(1.0);
  let detail_tex = vec4<f32>(1.0);` : `
  let uv_mask = u32(material.extra_factors.z + 0.5);
  let uv_albedo = select(inp.uv, inp.uv1, (uv_mask & 1u) != 0u);
  let uv_normal = select(inp.uv, inp.uv1, (uv_mask & 2u) != 0u);
  let uv_orm = select(inp.uv, inp.uv1, (uv_mask & 4u) != 0u);
  let uv_detail = select(inp.uv, inp.uv1, (uv_mask & 8u) != 0u);
  let albedo_tex = textureSample(flint_albedo_tex, flint_sampler, uv_albedo);
  let normal_tex = textureSample(flint_normal_tex, flint_sampler, uv_normal).xyz * 2.0 - vec3<f32>(1.0);
  let orm_tex = textureSample(flint_orm_tex, flint_sampler, uv_orm);
  let detail_tex = textureSample(flint_detail_tex, flint_sampler, uv_detail);`}
  let xform = draw_transforms[inp.instance_id];

  var base_color = material.base_color_opacity.rgb * xform.color_metallic.rgb * inp.color.rgb * albedo_tex.rgb;
  var roughness = clamp(material.emissive_roughness.w * orm_tex.g, 0.04, 1.0);
  var metallic = clamp(material.metallic_coat_irid_sss.x * orm_tex.b, 0.0, 1.0);
  var emissive = material.emissive_roughness.rgb + xform.emission_roughness.rgb;
  if (material.extra_factors.w > 0.5) {
    emissive = emissive * detail_tex.rgb;
  }
  let occlusion = mix(1.0, orm_tex.r, clamp(material.extra_factors.y, 0.0, 1.0));
  var opacity = material.base_color_opacity.w * inp.color.a * albedo_tex.a;
  var clearcoat = material.metallic_coat_irid_sss.y;
  var clearcoat_rough = clamp(material.coat_extra.x, 0.04, 1.0);
  let spec_factor = clamp(material.extra_factors.x, 0.0, 2.0);
  let sheen_col = material.sheen_spec.rgb;
  let sheen_rough = clamp(material.sheen_spec.w, 0.05, 1.0);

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
  sinp.has_orm_tex = (material.uv_scale_flags.z - floor(material.uv_scale_flags.z)) > 0.1;
  sinp.has_detail_tex = (material.uv_scale_flags.w - floor(material.uv_scale_flags.w)) > 0.1;
  sinp.albedo_tex = select(0xFFFFu, 1u, sinp.has_texture);
  sinp.normal_tex = select(0xFFFFu, 5u, sinp.has_normal_tex);
  sinp.orm_tex = select(0xFFFFu, 6u, sinp.has_orm_tex);
  sinp.detail_tex = select(0xFFFFu, 7u, sinp.has_detail_tex);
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
  let f0_base = mix(vec3<f32>(0.04 * spec_factor), base_color, metallic);
  let irid = ${simple ? "vec3<f32>(1.0)" : "flint_thin_film_iridescence(ndv, material.metallic_coat_irid_sss.z)"};
  let F = f0_base * irid + (vec3<f32>(1.0) - f0_base * irid) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
  let diff = base_color * (1.0 - metallic) * (1.0 / 3.14159265);
  let spec = D * F * 0.25;
  // Directional sun 4-tap PCF shadow map
  var sun_shadow = 1.0;
  if (frame.viewport_fog.w > 0.5) {
    let sp = frame.light_view_proj * vec4<f32>(inp.world_pos + N * 0.03, 1.0);
    let suv = vec2<f32>(sp.x / max(sp.w, 0.0001) * 0.5 + 0.5, 0.5 - (sp.y / max(sp.w, 0.0001)) * 0.5);
    let sz = sp.z / max(sp.w, 0.0001) - 0.0018;
    let in_bounds = suv.x > 0.002 && suv.x < 0.998 && suv.y > 0.002 && suv.y < 0.998 && sz > 0.0 && sz < 1.0;
    // A spot light can also read sun_shadow, even on sun-facing-away
    // fragments. Explicit LOD zero permits nonuniform control flow on this
    // single-level map. Do not change sample locations or filtering.
    ${simple ? "if (in_bounds && (ndl > 0.0 || frame.lookdev_toon.x > 0.01 || frame.sky_zenith.w > 0.0)) {" : ""}
      let texel = 1.0 / 1024.0;
      let s0 = ${compareShadow}(shadow_map, shadow_sampler, clamp(suv + vec2<f32>(-texel, -texel), vec2<f32>(0.0), vec2<f32>(1.0)), clamp(sz, 0.0, 1.0));
      let s1 = ${compareShadow}(shadow_map, shadow_sampler, clamp(suv + vec2<f32>( texel, -texel), vec2<f32>(0.0), vec2<f32>(1.0)), clamp(sz, 0.0, 1.0));
      let s2 = ${compareShadow}(shadow_map, shadow_sampler, clamp(suv + vec2<f32>(-texel,  texel), vec2<f32>(0.0), vec2<f32>(1.0)), clamp(sz, 0.0, 1.0));
      let s3 = ${compareShadow}(shadow_map, shadow_sampler, clamp(suv + vec2<f32>( texel,  texel), vec2<f32>(0.0), vec2<f32>(1.0)), clamp(sz, 0.0, 1.0));
    ${simple ? "" : "if (in_bounds) {"}
      sun_shadow = (s0 + s1 + s2 + s3) * 0.25;
    }
  }
  // Wrapped subsurface scattering + optional lookdevToon quantized cel ramp
  let sss_w = ${simple ? "0.0" : "clamp(material.metallic_coat_irid_sss.w, 0.0, 1.0)"};
  let wrap_ndl = max(0.0, (dot(N, L) + sss_w) / (1.0 + sss_w));
  var eff_ndl = mix(ndl, wrap_ndl, sss_w * 0.5);
  if (frame.lookdev_toon.x > 0.01) {
    let bands = max(2.0, frame.lookdev_toon.y);
    let q_ndl = floor(eff_ndl * bands + 0.35) / bands;
    eff_ndl = mix(eff_ndl, clamp(q_ndl, 0.08, 1.0), clamp(frame.lookdev_toon.x, 0.0, 1.0));
  }
  var color = (diff * eff_ndl + spec * ndl) * frame.sun_color_env.rgb * (frame.sun_dir_strength.w * sun_shadow);
  // Sheen (Charlie/velvet grazing cloth lobe)
  ${simple ? "if (false) {" : "if (dot(sheen_col, sheen_col) > 0.0001) {"}
    let inv_r = 1.0 / max(0.05, sheen_rough);
    let sin2h = max(0.0, 1.0 - ndh * ndh);
    let sheen_d = (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / 6.2831853;
    let sheen_v = 1.0 / (4.0 * (ndl + ndv - ndl * ndv + 0.001));
    color += sheen_col * (sheen_d * sheen_v * ndl * sun_shadow) * frame.sun_color_env.rgb;
  }
  // Clearcoat specular lobe
  if (clearcoat > 0.01) {
    let ca2 = max(0.001, clearcoat_rough * clearcoat_rough);
    let cd = ndh * ndh * (ca2 - 1.0) + 1.0;
    color += vec3<f32>(clearcoat * (ca2 / (3.14159265 * cd * cd)) * 0.25 * ndl * sun_shadow) * frame.sun_color_env.rgb;
  }

  // Forward+ clustered punctual lights with true per-light GGX specular + spot cone + spot shadow
  let total_lights = min(u32(frame.sky_zenith.w), arrayLength(&lights));
  if (total_lights > 0u) {
    let nx = max(1u, cluster_params.grid.x);
    let ny = max(1u, cluster_params.grid.y);
    let nz = max(1u, cluster_params.grid.z);
    let uv_scr = clamp(inp.clip_pos.xy * frame.viewport_fog.xy, vec2<f32>(0.0), vec2<f32>(0.9999));
    let cx = min(nx - 1u, u32(uv_scr.x * f32(nx)));
    let cy = min(ny - 1u, u32(uv_scr.y * f32(ny)));
    let clusters_active = cluster_params.grid.w > 0u;
    let frag_depth = select(
      length(frame.eye_time.xyz - inp.world_pos),
      (cluster_params.view * vec4<f32>(inp.world_pos, 1.0)).z,
      clusters_active
    );
    let near_p = max(0.01, cluster_params.proj_info.x);
    let far_p = max(near_p + 1.0, cluster_params.proj_info.y);
    let z_norm = clamp(log(max(frag_depth, near_p) / near_p) / log(far_p / near_p), 0.0, 0.9999);
    let cz = min(nz - 1u, u32(z_norm * f32(nz)));
    let cluster_id = cx + cy * nx + cz * nx * ny;
    let c_count = min(cluster_counts[cluster_id], 16u);
    let loop_n = select(total_lights, c_count, clusters_active);
    let c_base = cluster_id * 16u;
    for (var li = 0u; li < loop_n; li = li + 1u) {
      let light_idx = select(li, cluster_indices[c_base + li], clusters_active);
      if (light_idx >= total_lights) { continue; }
      let lt = lights[light_idx];
      let to_l = lt.pos_radius.xyz - inp.world_pos;
      let dist = length(to_l);
      if (dist < lt.pos_radius.w && dist > 0.001) {
        let ld = to_l / dist;
        var spot_atten = 1.0;
        if (lt.dir_type.w > 0.5) {
          let s_cos = dot(-ld, normalize(lt.dir_type.xyz));
          spot_atten = smoothstep(lt.cone_shadow.y, max(lt.cone_shadow.x, lt.cone_shadow.y + 0.001), s_cos);
          // Spot shadow cone soft self-occlusion matching Tier-0 spotShadow term
          if (lt.cone_shadow.z > 0.5) {
            let spot_sh = mix(1.0, sun_shadow, clamp(material.coat_extra.y, 0.0, 1.0));
            spot_atten = spot_atten * spot_sh;
          }
        }
        let atten = spot_atten * pow(max(0.0, 1.0 - dist / lt.pos_radius.w), 2.0) / (1.0 + dist * dist * 0.25);
        let l_ndl = max(dot(N, ld), 0.0);
        if (l_ndl > 0.0 && atten > 0.0001) {
          let lH = normalize(ld + V);
          let l_ndh = max(dot(N, lH), 0.0);
          let l_denom = l_ndh * l_ndh * (a2 - 1.0) + 1.0;
          let l_D = a2 / (3.14159265 * l_denom * l_denom);
          let l_F = f0_base * irid + (vec3<f32>(1.0) - f0_base * irid) * pow(1.0 - max(dot(lH, V), 0.0), 5.0);
          let l_spec = l_D * l_F * 0.25;
          color += (diff + l_spec) * lt.color_intensity.rgb * (lt.color_intensity.w * atten * l_ndl);
        }
      }
    }
  }

  // IBL SH9 probe irradiance + PMREM prefiltered cubemap specular IBL + occlusion
  let hemi_fallback = mix(frame.sky_horizon.rgb, frame.sky_zenith.rgb, clamp(N.y * 0.5 + 0.5, 0.0, 1.0));
  ${simple ? `var sh_irr = hemi_fallback;
  if (frame.ibl_params.x > 0.5) { sh_irr = flint_eval_sh9(N) * frame.ibl_params.y; }` :
    "let sh_irr = select(hemi_fallback, flint_eval_sh9(N) * frame.ibl_params.y, frame.ibl_params.x > 0.5);"}
  let R = reflect(-V, N);
  let env_refl = flint_eval_pmrem_env(R, roughness);
  let env_fresnel = f0_base + (max(vec3<f32>(1.0 - roughness), f0_base) - f0_base) * pow(1.0 - ndv, 5.0);
  color += base_color * (1.0 - metallic) * sh_irr * frame.sun_color_env.w * occlusion;
  color += env_fresnel * env_refl * frame.sun_color_env.w * occlusion;
  if (frame.lookdev_toon.x > 0.01 && frame.lookdev_toon.z > 0.001) {
    let rim = pow(1.0 - ndv, 3.0) * frame.lookdev_toon.z * frame.lookdev_toon.x;
    color += frame.sun_color_env.rgb * rim * 0.45;
  }
  if (frame.lookdev_glass.x > 0.5) {
    let ior = max(1.01, frame.lookdev_glass.y);
    let f0_g = pow((ior - 1.0) / (ior + 1.0), 2.0);
    let fres_g = f0_g + (1.0 - f0_g) * pow(1.0 - ndv, 5.0);
    let refr_dir = refract(-V, N, 1.0 / ior);
    let refr_col = flint_eval_pmrem_env(select(R, refr_dir, dot(refr_dir, refr_dir) > 0.01), roughness * 0.5);
    color = mix(refr_col * base_color, env_refl + color * 0.35, clamp(fres_g, 0.05, 0.98));
    opacity = max(opacity * 0.35, fres_g);
  }
  color += emissive;

  // Exponential aerial distance fog with subtle Mie sun scatter
  let fog_density = frame.viewport_fog.z;
  if (fog_density > 0.00001) {
    let fog_dist = length(frame.eye_time.xyz - inp.world_pos);
    let fog_t = 1.0 - exp(-fog_dist * fog_density);
    let mie = pow(max(dot(-V, L), 0.0), 6.0) * 0.25;
    let fog_col = frame.sky_horizon.rgb + frame.sun_color_env.rgb * (mie * frame.sun_dir_strength.w * 0.2);
    color = mix(color, fog_col, clamp(fog_t, 0.0, 0.92));
  }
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
async function probeWebGPUBackend({ preferredBackend = "auto", profile = false } = {}) {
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
    const wantFeatures = profile && adapter.features?.has("timestamp-query") ? ["timestamp-query"] : [];
    for (const feat of ["texture-compression-bc", "texture-compression-etc2", "float32-filterable", "indirect-first-instance"]) {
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
  const probe = await probeWebGPUBackend({ preferredBackend: options.preferredBackend || "auto", profile: options.profile });
  if (!probe.supported || !probe.device) {
    return null;
  }
  const { device, features, preferredFormat } = probe;
  if (typeof canvas?.getContext !== "function") {
    return null;
  }
  // Defer canvas.getContext("webgpu") until all pipelines compile so a failed WebGPU compile
  // never locks the <canvas> out of seamless WebGL2 fallback.
  let ctx = null;

  const _bufUsage = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage : {};
  const _texUsage = typeof GPUTextureUsage !== "undefined" ? GPUTextureUsage : {};
  const BUF_UNIFORM = _bufUsage.UNIFORM ?? 0x0040;
  const BUF_STORAGE = _bufUsage.STORAGE ?? 0x0080;
  const BUF_COPY_DST = _bufUsage.COPY_DST ?? 0x0008;
  const BUF_VERTEX = _bufUsage.VERTEX ?? 0x0020;
  const BUF_INDEX = _bufUsage.INDEX ?? 0x0010;
  const TEX_COPY_SRC = _texUsage.COPY_SRC ?? 0x01;
  const TEX_BINDING = _texUsage.TEXTURE_BINDING ?? 0x04;
  const TEX_COPY_DST = _texUsage.COPY_DST ?? 0x02;
  const TEX_RENDER = _texUsage.RENDER_ATTACHMENT ?? 0x10;
  const TEX_STORAGE = _texUsage.STORAGE_BINDING ?? 0x08;
  const STAGE_VERT = typeof GPUShaderStage !== "undefined" ? GPUShaderStage.VERTEX : 1;
  const STAGE_FRAG = typeof GPUShaderStage !== "undefined" ? GPUShaderStage.FRAGMENT : 2;

  let disposed = false;
  let width = Math.max(1, canvas.width || 640);
  let height = Math.max(1, canvas.height || 360);
  const pipelines = new Map();
  let earlyPipeline = null, plainPipeline = null, plainClipPipeline = null;
  let fastPlainPipeline = null, fastMappedPipeline = null;
  const customShaders = new Map();
  const gpuMeshes = new Map();
  const gpuTextures = new Map();
  const materialBindGroupCache = new Map();
  // Packed slots own their cached bindings, never a caller's draw object.
  // Changes to data in a buffer need a write, not a new command or binding.
  const drawRecords = [];
  let bindingEpoch = 0;
  const transparentPipelines = new Map();
  const iblProbeState = {
    enabled: false,
    strength: 1.0,
    sh: new Float32Array(36), // 9x vec4<f32> (rgb, 0)
  };
  let computeWorkload = {
    surface: null,
    foliage: null,
    particles: null,
    skinning: null,
  };
  const stats = {
    backend: "webgpu",
    tier: 1,
    features: features.slice(),
    customPipelines: 0,
    bloomMips: 5,
    lutSize: 16,
    slabTransformsSynced: 0,
    drawCalls: 0,
    instancedBatches: 0,
    instancedDraws: 0,
    transparentDraws: 0,
    computeDispatches: 0,
    computeDraws: 0,
    mipmappedTextures: 0,
    triangles: 0,
    framesRendered: 0,
    uploadRequests: 0, uploadRequestedBytes: 0, uploadBytes: 0, uploadSkips: 0, uploadPartial: 0,
    historyCopies: 0, bloomPasses: 0, bloomDispatches: 0,
    sortPasses: 0, sortDispatches: 0, fastDraws: 0,
    shadowCulled: 0, reflectionCulled: 0, reflectionSkips: 0,
    drawRecordHits: 0, drawRecordUpdates: 0, drawUploadSpans: 0,
    tiledBloomDispatches: 0, viewBatches: 0, batchedViews: 0,
    frameSubmissions: 0, stagedBytes: 0, meshletBytes: 0,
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

  // Allocate core GPU buffers (frame uniforms with L2 SH9 IBL + lookdev, Forward+ lights, WASM transform slab, audio & shader params)
  const frameBuffer = device.createBuffer({
    size: 448, // 2*mat4(32) + 7*vec4(28) + 9*vec4 SH9(36) + ibl_params(4) + lookdev_toon(4) + lookdev_glass(4) = 108 floats = 432B <= 448B
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const maxLights = 64;
  const lightBuffer = device.createBuffer({
    size: maxLights * 64,
    usage: BUF_STORAGE | BUF_COPY_DST,
  });
  const transformStride = 112; // mat4(64) + 3*vec4(48)
  const maxDraws = 1024;
  const maxTransforms = 8192;
  const transformBuffer = device.createBuffer({
    size: maxTransforms * transformStride,
    usage: BUF_STORAGE | BUF_COPY_DST,
  });
  const meshletPass = typeof createFlintMeshletPass === "function" ? createFlintMeshletPass(device,frameBuffer,transformBuffer) : null;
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
  const frameReflBuffer = device.createBuffer({
    size: 448,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const waterUniformBuffer = device.createBuffer({
    size: 128,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const fxUniformBuffer = device.createBuffer({
    size: 32,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const defaultFxParamsBuffer = device.createBuffer({
    size: 64,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const bloomParamsBuffer = device.createBuffer({
    size: 10 * matAlign,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const clusterParamsBuffer = device.createBuffer({
    size: 96,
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
  const splatUniformBuffer = device.createBuffer({
    size: 160, // mat4(16) + 5*vec4(20) = 36 floats = 144B <= 160B
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  let splatDataBuffer = device.createBuffer({
    size: 64,
    usage: BUF_STORAGE | BUF_COPY_DST,
  });
  let splatIndexBuffer = device.createBuffer({
    size: 64,
    usage: BUF_STORAGE | BUF_COPY_DST,
  });
  let splatDataByteCap = 64;
  let splatIndexByteCap = 64;
  let splatTotalCount = 0;
  let splatVisibleCount = 0;
  let splatVec4Stride = 4;
  let splatMaxShDeg = 0;
  let splatBindGroup = null;
  let splatBindGroupDirty = false;
  const splatUniformScratch = new Float32Array(36);

  const frameScratch = new Float32Array(108); // 2*mat4(32) + 7*vec4(28) + 9*vec4 SH9(36) + ibl_params(4) + lookdev_toon(4) + lookdev_glass(4) = 432B <= 448B
  const frameReflScratch = new Float32Array(108);
  const waterScratch = new Float32Array(28); // mat4(16) + 3*vec4(12) = 112B <= 128B waterUniformBuffer
  const fxScratch = new Float32Array(4);
  const lightScratch = new Float32Array(maxLights * 16);
  const matScratch = new Float32Array((maxDraws * matAlign) / 4);
  const postScratch = new Float32Array(8);
  const bloomScratch = new Float32Array(8);
  const clusterScratch = new Uint32Array(24);
  const clusterFloatView = new Float32Array(clusterScratch.buffer);
  const slabCpuScratch = new Float32Array(maxDraws * 16);
  const slabGpuScratch = new Float32Array((maxTransforms * transformStride) / 4);
  // Host-owned, non-overlapping 32-bit slots only. Never mirror GPU-written
  // storage. Both WASM and JS transforms use this same destination mirror.
  const uploadSlots = new Map();
  const wordViews = new WeakMap();
  // Multiple views share one command encoder. Queue writes to a live
  // destination would make every view see the final camera. Pack the words
  // in reusable COPY_SRC pages, then issue copies at their points of use.
  const stagingPages=[], retiring=[];
  let viewBatch=null, pageIndex=0;
  function stageWords(dst, offset, words, start, count) {
    let page=stagingPages[pageIndex];
    if(page && count>page.data.length-page.used)page=stagingPages[++pageIndex];
    if(!page || count>page.data.length){
      page?.buffer.destroy();
      const size=Math.max(65536,count*4);
      page=stagingPages[pageIndex]={
        data:new Uint32Array(size/4),used:0,
        buffer:device.createBuffer({size,usage:(_bufUsage.COPY_SRC??4)|BUF_COPY_DST}),
      };
    }
    // Preserve the bit pattern even when dirty tracking is disabled.
    const src=words instanceof Uint32Array?words:new Uint32Array(words.buffer,words.byteOffset,words.length);
    page.data.set(src.subarray(start,start+count),page.used);
    viewBatch.encoder.copyBufferToBuffer(page.buffer,page.used*4,dst,offset,count*4);
    page.used+=count;
    stats.stagedBytes+=count*4;
  }
  function writeWords(dst, offset, words, start, count){
    if(viewBatch)stageWords(dst,offset,words,start,count);
    else device.queue.writeBuffer(dst,offset,words,start,count);
  }
  const meshletTransfers={
    write(dst,offset,words,start,count){
      stats.meshletBytes+=count*4;
      writeWords(dst,offset,words,start,count);
    },
    retire(...buffers){
      for(const b of buffers)if(b){
        if(viewBatch)retiring.push(b);
        else b.destroy();
      }
    },
  };
  function endViews(submit) {
    if(!viewBatch)return;
    const batch=viewBatch;
    viewBatch=null;
    try{
      if(submit){
        for(let i=0;i<=pageIndex;i++){
          const page=stagingPages[i];
          if(page?.used)device.queue.writeBuffer(page.buffer,0,page.data,0,page.used);
        }
        device.queue.submit([batch.encoder.finish()]);
        stats.frameSubmissions++;
        stats.viewBatches++;
        stats.batchedViews+=batch.count;
      }
    }finally{
      for(let i=0;i<=pageIndex;i++)if(stagingPages[i])stagingPages[i].used=0;
      pageIndex=0;
      for(const b of retiring)b.destroy();
      retiring.length=0;
    }
  }
  function meshChanged(gpu,mesh){
    return !gpu || gpu.source!==mesh.source || Boolean(gpu.staging)!==Boolean(mesh.mutable) ||
      gpu.revision!==(mesh.topologyRevision||0) || gpu.uploadRevision!==(mesh.uploadRevision||0);
  }
  // Synchronous, ordered multi-view rendering for offscreen jobs, atlases
  // and replays. Specify an outputTexture per view to keep each result.
  // Omitted targets share the canvas. Only its last image will be presented.
  function renderViews(views, {batchSize=8}={}) {
    if(!Number.isInteger(batchSize)||batchSize<1||batchSize>64)throw new RangeError("batchSize must be 1..64");
    if(!Array.isArray(views))throw new TypeError("Expected an array of views");
    if(viewBatch)throw Error("Nested renderViews");
    const results=[];
    // External dispatchers can write to the queue outside this encoder.
    const external=computeWorkload.surface||computeWorkload.foliage||computeWorkload.particles||
      computeWorkload.skinning||(splatTotalCount>0&&hasGpuSplatSort()&&!computeEngine?.stagedSplatSort);
    const direct=external||options.batchViews===false||disposed||stats.deviceLost||!ctx;
    try{
      for(const view of views){
        const w=Math.max(1,(view.width??width)|0),h=Math.max(1,(view.height??height)|0);
        if(viewBatch && (w!==width||h!==height))endViews(true);
        // Replacing a mesh can retire buffers referenced by previous views.
        if(viewBatch){
          for(const draw of view.draws||[]){
            const mesh=draw&&view.geometry?.[draw.id],gpu=draw&&gpuMeshes.get(draw.id);
            if(mesh&&gpu&&meshChanged(gpu,mesh)){endViews(true);break;}
          }
        }
        if(!direct&&!viewBatch)viewBatch={encoder:device.createCommandEncoder(),count:0};
        results.push(renderFrame(view));
        if(viewBatch && ++viewBatch.count===batchSize)endViews(true);
      }
      endViews(true);
    }catch(error){
      endViews(false);
      // No later view may rely on a copy from a discarded command buffer.
      uploadSlots.clear();shadowValid=false;meshletPass?.resetRanges();
      drawRecords.length=0;historyInMain=false;
      throw error;
    }
    return results;
  }
  function uploadWords(buffer, byteOffset, data, count) {
    if (!count) return;
    stats.uploadRequests++;
    stats.uploadRequestedBytes += count * 4;
    if (options.dirtyUploads === false) {
      uploadSlots.delete(buffer);
      writeWords(buffer, byteOffset, data, 0, count);
      stats.uploadBytes += count * 4;
      return;
    }
    let slots = uploadSlots.get(buffer);
    if (!slots) uploadSlots.set(buffer, slots = new Map());
    let bits = wordViews.get(data);
    if (!bits) {
      bits = new Uint32Array(data.buffer, data.byteOffset, data.length);
      wordViews.set(data, bits);
    }
    let slot = slots.get(byteOffset);
    if (!slot) {
      slot = {words: new Uint32Array(bits.length), valid: 0};
      slots.set(byteOffset, slot);
    }
    // Compare bits (including signed zero and NaN payloads). A shorter
    // prefix leaves the tail resident and valid for a subsequent expansion.
    const words = slot.words;
    const known = Math.min(count, slot.valid);
    let first = 0, end = count;
    while (first < known && words[first] === bits[first]) first++;
    if (first === count) {
      stats.uploadSkips++;
      return;
    }
    if (known === count) {
      while (end > first + 1 && words[end - 1] === bits[end - 1]) end--;
    }
    // Keep large clean runs of persistent records resident. Bound the
    // number of spans so a camera cut cannot cause one write per record.
    const records=buffer===materialBuffer||buffer===transformBuffer;
    let begin=first, sent=0;
    if(records && options.persistentDraws!==false && end-first>1024 && known===count){
      let gap=0,spans=1;
      for(let k=first;k<end && spans<8;k++){
        if(bits[k]===words[k]){gap++;continue;}
        if(gap>=1024){
          const n=k-gap-begin;
          writeWords(buffer,byteOffset+begin*4,bits,begin,n);
          sent+=n;begin=k;spans++;stats.drawUploadSpans++;
        }
        gap=0;
      }
    }
    writeWords(buffer,byteOffset+begin*4,bits,begin,end-begin);
    if(records)stats.drawUploadSpans++;
    sent+=end-begin;
    words.set(bits.subarray(first, end), first);
    slot.valid = Math.max(slot.valid, count);
    stats.uploadBytes += sent * 4;
    if (sent < count) stats.uploadPartial++;
  }


  const linearSampler = typeof device.createSampler === "function"
    ? device.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", addressModeU: "repeat", addressModeV: "repeat" })
    : null;
  const clampSampler = typeof device.createSampler === "function"
    ? device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" })
    : null;
  const shadowSampler = typeof device.createSampler === "function"
    ? device.createSampler({ magFilter: "linear", minFilter: "linear", compare: "less" })
    : null;
  const shadowTexture = device.createTexture({
    size: [1024, 1024, 1],
    format: "depth32float",
    usage: TEX_RENDER | TEX_BINDING,
  });
  const shadowView = shadowTexture.createView?.() || null;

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
  let waterBindGroupLayout = null;
  let fxBindGroupLayout = null;
  let splatBindGroupLayout = null;
  let surfacePipelineLayout = "auto";
  let waterPipelineLayout = "auto";
  let fxPipelineLayout = "auto";
  let splatPipelineLayout = "auto";
  let hasDynamicMaterialOffset = false;
  if (typeof device.createBindGroupLayout === "function" && typeof device.createPipelineLayout === "function") {
    frameBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE_FRAG, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: STAGE_FRAG, buffer: { type: "read-only-storage" } },
        { binding: 4, visibility: STAGE_FRAG, buffer: { type: "read-only-storage" } },
        { binding: 5, visibility: STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 6, visibility: STAGE_FRAG, texture: { sampleType: "depth" } },
        { binding: 7, visibility: STAGE_FRAG, sampler: { type: "comparison" } },
      ],
    });
    materialBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE_VERT | STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 2, visibility: STAGE_VERT | STAGE_FRAG, sampler: { type: "filtering" } },
        { binding: 3, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 4, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "uniform", hasDynamicOffset: true } },
        { binding: 5, visibility: STAGE_VERT | STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 6, visibility: STAGE_VERT | STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 7, visibility: STAGE_VERT | STAGE_FRAG, texture: { sampleType: "float" } },
      ],
    });
    waterBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 2, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 3, visibility: STAGE_FRAG, texture: { sampleType: "depth" } },
        { binding: 4, visibility: STAGE_FRAG, sampler: { type: "filtering" } },
      ],
    });
    fxBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 2, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 3, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 4, visibility: STAGE_FRAG, sampler: { type: "filtering" } },
        { binding: 5, visibility: STAGE_FRAG, buffer: { type: "uniform" } },
      ],
    });
    surfacePipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [frameBindGroupLayout, materialBindGroupLayout],
    });
    waterPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [frameBindGroupLayout, waterBindGroupLayout],
    });
    fxPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [fxBindGroupLayout],
    });
    splatBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE_VERT, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE_VERT, buffer: { type: "read-only-storage" } },
        { binding: 2, visibility: STAGE_VERT, buffer: { type: "read-only-storage" } },
      ],
    });
    splatPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [splatBindGroupLayout],
    });
    hasDynamicMaterialOffset = true;
  }

  let frameBindGroup = null;
  let frameReflBindGroup = null;
  if (typeof device.createBindGroup === "function" && frameBindGroupLayout) {
    const fgEntries = [
      { binding: 0, resource: { buffer: frameBuffer } },
      { binding: 1, resource: { buffer: lightBuffer } },
      { binding: 2, resource: { buffer: transformBuffer } },
      { binding: 3, resource: { buffer: clusterCountsBuffer } },
      { binding: 4, resource: { buffer: clusterIndicesBuffer } },
      { binding: 5, resource: { buffer: clusterParamsBuffer } },
    ];
    if (shadowView) fgEntries.push({ binding: 6, resource: shadowView });
    if (shadowSampler) fgEntries.push({ binding: 7, resource: shadowSampler });
    frameBindGroup = device.createBindGroup({
      layout: frameBindGroupLayout,
      entries: fgEntries,
    });
    const reflEntries = [
      { binding: 0, resource: { buffer: frameReflBuffer } },
      ...fgEntries.slice(1),
    ];
    frameReflBindGroup = device.createBindGroup({
      layout: frameBindGroupLayout,
      entries: reflEntries,
    });
  }

  // Compile core HDR post, bloom, cluster, shadow, sky, water, and particle shaders asynchronously
  let postPipeline = null;
  let bloomPipeline = null;
  let clusterPipeline = null;
  let particlePipeline = null;
  async function _createValidatedShaderModule(descriptor, fallbackLabel = "flint-wgsl") {
    const label = (descriptor && descriptor.label) ? descriptor.label : fallbackLabel;
    const hasScope = typeof device.pushErrorScope === "function" && typeof device.popErrorScope === "function";
    if (hasScope) device.pushErrorScope("validation");
    const mod = device.createShaderModule({ ...descriptor, label });
    const scopeErr = hasScope ? await device.popErrorScope() : null;
    if (mod && typeof mod.getCompilationInfo === "function") {
      const info = await mod.getCompilationInfo();
      const msgs = Array.isArray(info && info.messages) ? info.messages : [];
      const errors = msgs.filter((m) => m && m.type === "error");
      if (errors.length > 0) {
        const formatted = errors
          .map((m) => `line ${m.lineNum ?? "?"}:${m.linePos ?? "?"}: ${m.message}`)
          .join("; ");
        const err = new Error(`[Flint WebGPU] WGSL compilation error in '${label}': ${formatted}`);
        console.error(err.message);
        throw err;
      }
    }
    if (scopeErr) {
      const err = new Error(`[Flint WebGPU] Shader module validation error in '${label}': ${scopeErr.message || scopeErr}`);
      console.error(err.message);
      throw err;
    }
    return mod;
  }

  let shadowPipeline = null;
  let shadowBindGroup = null;
  let skyPipeline = null;
  let waterPipeline = null;
  let splatPipeline = null;
  let foliageDrawPipeline = null;
  let particlesDrawPipeline = null;
  let skinnedDrawPipeline = null;
  let foliageBladeVbo = null;
  let foliageBladeIbo = null;
  let computeDrawBgEngine = null;
  let foliageDrawBg = null;
  let particlesDrawBg = null;
  let skinnedDrawBg = null;
  let clusterBindGroup = null;
  try {
    const postMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_POST_WGSL }, "flint-post");
    postPipeline = await device.createRenderPipelineAsync({
      layout: "auto",
      vertex: { module: postMod, entryPoint: "vs_post" },
      fragment: { module: postMod, entryPoint: "fs_post", targets: [{ format: preferredFormat }] },
      primitive: { topology: "triangle-list" },
    });
    if (frameBindGroupLayout && typeof device.createPipelineLayout === "function") {
      const frameOnlyLayout = device.createPipelineLayout({ bindGroupLayouts: [frameBindGroupLayout] });
      const shadowMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_SHADOW_WGSL }, "flint-shadow");
      const shadowLayout = device.createBindGroupLayout({entries:[
        {binding:0,visibility:STAGE_VERT,buffer:{type:"uniform"}},
        {binding:2,visibility:STAGE_VERT,buffer:{type:"read-only-storage"}},
      ]});
      shadowBindGroup = device.createBindGroup({layout:shadowLayout,entries:[
        {binding:0,resource:{buffer:frameBuffer}}, {binding:2,resource:{buffer:transformBuffer}},
      ]});
      shadowPipeline = await device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({bindGroupLayouts:[shadowLayout]}),
        vertex: {
          module: shadowMod,
          entryPoint: "vs_shadow",
          buffers: [{ arrayStride: 56, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }],
        },
        depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
        primitive: { topology: "triangle-list", cullMode: "none" },
      });
      const skyMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_SKY_WGSL }, "flint-sky");
      skyPipeline = await device.createRenderPipelineAsync({
        layout: frameOnlyLayout,
        vertex: { module: skyMod, entryPoint: "vs_sky" },
        fragment: { module: skyMod, entryPoint: "fs_sky", targets: [{ format: "rgba16float" }] },
        depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" },
        primitive: { topology: "triangle-list" },
      });
    }
    const waterMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_WATER_WGSL }, "flint-water");
    waterPipeline = await device.createRenderPipelineAsync({
      layout: waterPipelineLayout,
      vertex: {
        module: waterMod,
        entryPoint: "vs_water",
        buffers: [
          {
            arrayStride: 56,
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
        module: waterMod,
        entryPoint: "fs_water",
        targets: [{
          format: "rgba16float",
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" },
      primitive: { topology: "triangle-list", cullMode: "none" },
    });
    const bloomMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_BLOOM_WGSL }, "flint-bloom");
    bloomPipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: bloomMod, entryPoint: "main" },
    });
    const clusterMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_CLUSTER_WGSL }, "flint-cluster");
    clusterPipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: clusterMod, entryPoint: "main" },
    });
    const particleMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_PARTICLES_WGSL }, "flint-particles");
    particlePipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: particleMod, entryPoint: "main" },
    });
    const splatMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_3DGS_WGSL }, "flint-3dgs");
    splatPipeline = await device.createRenderPipelineAsync({
      layout: splatPipelineLayout,
      vertex: { module: splatMod, entryPoint: "vs_splat" },
      fragment: {
        module: splatMod,
        entryPoint: "fs_splat",
        targets: [{
          format: "rgba16float",
          blend: {
            color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "less" },
      primitive: { topology: "triangle-list", cullMode: "none" },
    });
    // Live render pipelines consuming `sketch_webgpu_compute.js` output buffers
    try {
      const foliageDrawMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_FOLIAGE_DRAW_WGSL }, "flint-foliage-draw");
      foliageDrawPipeline = await device.createRenderPipelineAsync({
        layout: "auto",
        vertex: {
          module: foliageDrawMod,
          entryPoint: "vs_foliage",
          buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }],
        },
        fragment: { module: foliageDrawMod, entryPoint: "fs_foliage", targets: [{ format: "rgba16float" }] },
        depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
        primitive: { topology: "triangle-list", cullMode: "none" },
      });
      const bladeVerts = new Float32Array([
        -0.06, 0.0, 0.0,   0.06, 0.0, 0.0,
        -0.04, 0.4, 0.02,  0.04, 0.4, 0.02,
        -0.02, 0.78, 0.05, 0.02, 0.78, 0.05,
         0.0,  1.0,  0.08,
      ]);
      const bladeIdx = new Uint32Array([0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4, 4, 5, 6]);
      foliageBladeVbo = device.createBuffer({ size: bladeVerts.byteLength, usage: BUF_VERTEX | BUF_COPY_DST });
      device.queue.writeBuffer(foliageBladeVbo, 0, bladeVerts);
      foliageBladeIbo = device.createBuffer({ size: bladeIdx.byteLength, usage: BUF_INDEX | BUF_COPY_DST });
      device.queue.writeBuffer(foliageBladeIbo, 0, bladeIdx);

      const partDrawMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_PARTICLES_DRAW_WGSL }, "flint-particles-draw");
      particlesDrawPipeline = await device.createRenderPipelineAsync({
        layout: "auto",
        vertex: { module: partDrawMod, entryPoint: "vs_particles" },
        fragment: {
          module: partDrawMod,
          entryPoint: "fs_particles",
          targets: [{
            format: "rgba16float",
            blend: {
              color: { srcFactor: "src-alpha", dstFactor: "one", operation: "add" },
              alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
            },
          }],
        },
        depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" },
        primitive: { topology: "triangle-list", cullMode: "none" },
      });

      const skinDrawMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_SKINNED_DRAW_WGSL }, "flint-skinned-draw");
      skinnedDrawPipeline = await device.createRenderPipelineAsync({
        layout: "auto",
        vertex: {
          module: skinDrawMod,
          entryPoint: "vs_skinned",
          buffers: [{
            arrayStride: 32,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x4" },
              { shaderLocation: 1, offset: 16, format: "float32x4" },
            ],
          }],
        },
        fragment: { module: skinDrawMod, entryPoint: "fs_skinned", targets: [{ format: "rgba16float" }] },
        depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
        primitive: { topology: "triangle-list", cullMode: "back" },
      });
    } catch (drawErr) {
      if (drawErr && typeof drawErr.message === "string" && (drawErr.message.includes("WGSL compilation error") || drawErr.message.includes("Shader module validation error"))) {
        throw drawErr;
      }
      console.warn("[Flint WebGPU] Optional compute draw pipelines unavailable:", drawErr);
    }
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

  // HDR offscreen color, depth, planar water reflection, post ping-pong, and 5-mip bloom targets
  let hdrTexture = null;
  let hdrView = null;
  let depthTexture = null;
  let depthView = null;
  let opaqueHdrTexture = null;
  let opaqueHdrView = null;
  let opaqueDepthTexture = null;
  let opaqueDepthView = null;
  let waterReflTexture = null;
  let waterReflView = null;
  let waterReflDepth = null;
  let waterReflDepthView = null;
  let waterBindGroup = null;
  let postPingTextures = [];
  let postPingViews = [];
  let prevHdrTexture = null;
  let prevHdrView = null;
  let historyInMain = false;
  let bloomTextures = [];
  let bloomViews = [];
  let bloomUpTextures = [];
  let bloomUpViews = [];
  let bloomBindGroups = [];
  let bloomMip0BindGroups = new Map();
  let bloomUpBindGroups = [];
  let postBindGroups = new Map();
  let fxBindGroupCache = new Map();
  let rtWidth = 0;
  let rtHeight = 0;

  let lutTexture = null;
  let lutView = null;
  function getPostBindGroup(targetHdrView = hdrView) {
    const srcHdr = targetHdrView || hdrView;
    const bloomFinalView = bloomUpViews[0] || bloomViews[0];
    if (!postPipeline || typeof device.createBindGroup !== "function" || typeof postPipeline.getBindGroupLayout !== "function") return null;
    if (!srcHdr || !bloomFinalView || !lutView || !clampSampler) return null;
    const cached = postBindGroups.get(srcHdr);
    if (cached) return cached;
    const bg = device.createBindGroup({
      layout: postPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: postParamsBuffer } },
        { binding: 1, resource: srcHdr },
        { binding: 2, resource: bloomFinalView },
        { binding: 3, resource: lutView },
        { binding: 4, resource: clampSampler },
      ],
    });
    postBindGroups.set(srcHdr, bg);
    return bg;
  }
  function rebuildPostBindGroup() {
    postBindGroups.clear();
    getPostBindGroup(hdrView);
  }

  function ensureRenderTargets(w, h) {
    const tw = Math.max(1, w | 0);
    const th = Math.max(1, h | 0);
    if (tw === rtWidth && th === rtHeight && hdrTexture && depthTexture) return;
    hdrTexture?.destroy?.();
    depthTexture?.destroy?.();
    opaqueHdrTexture?.destroy?.();
    opaqueDepthTexture?.destroy?.();
    waterReflTexture?.destroy?.();
    waterReflDepth?.destroy?.();
    prevHdrTexture?.destroy?.();
    for (const pt of postPingTextures) pt?.destroy?.();
    for (const bt of bloomTextures) bt?.destroy?.();
    for (const ut of bloomUpTextures) ut?.destroy?.();
    postPingTextures = [];
    postPingViews = [];
    bloomTextures = [];
    bloomViews = [];
    bloomUpTextures = [];
    bloomUpViews = [];
    bloomBindGroups = [];
    bloomMip0BindGroups.clear();
    bloomUpBindGroups = [];
    postBindGroups.clear();
    fxBindGroupCache.clear();
    waterBindGroup = null;
    rtWidth = tw;
    rtHeight = th;

    hdrTexture = device.createTexture({
      size: [tw, th, 1],
      format: "rgba16float",
      usage: TEX_RENDER | TEX_BINDING | TEX_COPY_SRC,
    });
    hdrView = hdrTexture.createView?.() || null;
    depthTexture = device.createTexture({
      size: [tw, th, 1],
      format: "depth32float",
      usage: TEX_RENDER | TEX_BINDING | TEX_COPY_SRC,
    });
    depthView = depthTexture.createView?.() || null;
    opaqueHdrTexture = device.createTexture({
      size: [tw, th, 1],
      format: "rgba16float",
      usage: TEX_BINDING | TEX_COPY_DST | TEX_RENDER,
    });
    opaqueHdrView = opaqueHdrTexture.createView?.() || null;
    opaqueDepthTexture = device.createTexture({
      size: [tw, th, 1],
      format: "depth32float",
      usage: TEX_BINDING | TEX_COPY_DST | TEX_RENDER,
    });
    opaqueDepthView = opaqueDepthTexture.createView?.() || null;

    const rw = Math.max(1, tw >> 1);
    const rh = Math.max(1, th >> 1);
    waterReflTexture = device.createTexture({
      size: [rw, rh, 1],
      format: "rgba16float",
      usage: TEX_RENDER | TEX_BINDING,
    });
    waterReflView = waterReflTexture.createView?.() || null;
    waterReflDepth = device.createTexture({
      size: [rw, rh, 1],
      format: "depth32float",
      usage: TEX_RENDER,
    });
    waterReflDepthView = waterReflDepth.createView?.() || null;

    for (let pi = 0; pi < 2; pi++) {
      const ptex = device.createTexture({
        size: [tw, th, 1],
        format: "rgba16float",
        usage: TEX_RENDER | TEX_BINDING | TEX_COPY_SRC,
      });
      postPingTextures.push(ptex);
      postPingViews.push(ptex.createView?.() || null);
    }
    prevHdrTexture = prevHdrView = null;
    historyInMain = false;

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
      if (mip < 4) {
        const utex = device.createTexture({
          size: [bw, bh, 1],
          format: "rgba16float",
          usage: TEX_STORAGE | TEX_BINDING,
        });
        bloomUpTextures.push(utex);
        bloomUpViews.push(utex.createView?.() || null);
      }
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
      const mip0Sources = [hdrView, postPingViews[0], postPingViews[1]].filter(Boolean);
      for (const src0 of mip0Sources) {
        if (!bloomMip0BindGroups.has(src0) && bloomViews[0] && hdrView) {
          bloomMip0BindGroups.set(
            src0,
            device.createBindGroup({
              layout: bLayout,
              entries: [
                { binding: 0, resource: { buffer: bloomParamsBuffer, offset: 0, size: 32 } },
                { binding: 1, resource: src0 },
                { binding: 2, resource: clampSampler },
                { binding: 3, resource: bloomViews[0] },
                { binding: 4, resource: hdrView },
              ],
            }),
          );
        }
      }
      for (let mip = 0; mip < 5; mip++) {
        const srcV = mip === 0 ? hdrView : bloomViews[mip - 1];
        const dstV = bloomViews[mip];
        const baseFallbackV = hdrView;
        if (srcV && dstV && baseFallbackV) {
          const bg = mip === 0 && bloomMip0BindGroups.has(hdrView)
            ? bloomMip0BindGroups.get(hdrView)
            : device.createBindGroup({
                layout: bLayout,
                entries: [
                  { binding: 0, resource: { buffer: bloomParamsBuffer, offset: mip * matAlign, size: 32 } },
                  { binding: 1, resource: srcV },
                  { binding: 2, resource: clampSampler },
                  { binding: 3, resource: dstV },
                  { binding: 4, resource: baseFallbackV },
                ],
              });
          bloomBindGroups.push(bg);
        }
      }
      for (let mip = 0; mip < 4; mip++) {
        const srcCoarse = mip === 3 ? bloomViews[4] : bloomUpViews[mip + 1];
        const baseFine = bloomViews[mip];
        const dstUp = bloomUpViews[mip];
        const upIdx = 3 - mip;
        if (srcCoarse && baseFine && dstUp) {
          bloomUpBindGroups[mip] = device.createBindGroup({
            layout: bLayout,
            entries: [
              { binding: 0, resource: { buffer: bloomParamsBuffer, offset: (5 + upIdx) * matAlign, size: 32 } },
              { binding: 1, resource: srcCoarse },
              { binding: 2, resource: clampSampler },
              { binding: 3, resource: dstUp },
              { binding: 4, resource: baseFine },
            ],
          });
        }
      }
    }
    if (
      waterPipeline &&
      typeof device.createBindGroup === "function" &&
      waterReflView &&
      opaqueHdrView &&
      opaqueDepthView &&
      clampSampler
    ) {
      const wLayout = waterBindGroupLayout || waterPipeline.getBindGroupLayout?.(1);
      if (wLayout) {
        waterBindGroup = device.createBindGroup({
          layout: wLayout,
          entries: [
            { binding: 0, resource: { buffer: waterUniformBuffer } },
            { binding: 1, resource: waterReflView },
            { binding: 2, resource: opaqueHdrView },
            { binding: 3, resource: opaqueDepthView },
            { binding: 4, resource: clampSampler },
          ],
        });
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

  function uploadTexture(slot, tw, th, rgba, optsTex = {}) {
    if (!rgba || tw <= 0 || th <= 0) return null;
    const prev = gpuTextures.get(slot);
    if (optsTex.dynamic && prev?.dynamic && prev.width===tw && prev.height===th && optsTex.mipmaps===false) {
      device.queue.writeTexture({texture:prev.texture},rgba,{bytesPerRow:tw*4,rowsPerImage:th},[tw,th,1]);
      return prev;
    }
    if (prev && slot !== 0) prev.texture?.destroy?.();
    const generateMips = optsTex.mipmaps !== false && (tw > 1 || th > 1);
    const mipChain = generateMips ? generateMipmaps2D(tw, th, rgba) : {
      mipLevelCount: 1,
      levels: [{ width: tw, height: th, data: rgba instanceof Uint8Array ? rgba : new Uint8Array(rgba) }],
    };
    const tex = device.createTexture({
      size: [tw, th, 1],
      mipLevelCount: mipChain.mipLevelCount,
      format: "rgba8unorm",
      usage: TEX_BINDING | TEX_COPY_DST,
    });
    for (let mip = 0; mip < mipChain.levels.length; mip++) {
      const lv = mipChain.levels[mip];
      device.queue.writeTexture(
        { texture: tex, mipLevel: mip },
        lv.data,
        { bytesPerRow: lv.width * 4, rowsPerImage: lv.height },
        [lv.width, lv.height, 1],
      );
    }
    const entry = {
      texture: tex,
      view: tex.createView?.() || null,
      width: tw,
      height: th,
      mipLevelCount: mipChain.mipLevelCount, dynamic:!!optsTex.dynamic,
    };
    entry.opaque=!optsTex.dynamic;
    const pixels=mipChain.levels[0].data;
    if(entry.opaque)for(let i=3;i<pixels.length;i+=4)if(pixels[i]!==255){entry.opaque=false;break;}
    gpuTextures.set(slot, entry);
    if (mipChain.mipLevelCount > 1) {
      stats.mipmappedTextures += 1;
    }
    materialBindGroupCache.clear(); bindingEpoch++;
    return entry;
  }

  // Keep material seams in the shaded pass. The shadow shader reads xyz only,
  // so its indices can share positions even across UV, color and normal seams.
  // Two padded uint16 streams cost at most four extra bytes over one uint32
  // stream. A collision or full probe chain may miss a weld, never change xyz.
  function shadowIndices(vertices, indices, count) {
    const bits = new Uint32Array(vertices.buffer, vertices.byteOffset, vertices.length);
    const table = new Uint32Array(2 ** Math.ceil(Math.log2(2 * vertices.length / 14)));
    const mask = table.length - 1;
    let remapped = null;
    for (let i = 0; i < count; i++) {
      const id = indices[i], a = id * 14;
      const h = Math.imul(bits[a], 73856093) ^ Math.imul(bits[a + 1], 19349663) ^ Math.imul(bits[a + 2], 83492791);
      let slot = (h ^ (h >>> 16)) & mask;
      for (let probe = 0; probe < 8; probe++, slot = (slot + 1) & mask) {
        const other = table[slot] - 1;
        if (other === id) break;
        if (other < 0) { table[slot] = id + 1; break; }
        const b = other * 14;
        if (bits[a] !== bits[b] || bits[a + 1] !== bits[b + 1] || bits[a + 2] !== bits[b + 2]) continue;
        if (!remapped) remapped = indices.slice();
        remapped[i] = other;
        break;
      }
    }
    return remapped;
  }

  function uploadMesh(meshId, mesh) {
    if (!mesh?.source?.positions) return null;
    const { positions, normals, uvs, uvs1, colors, indices } = mesh.source;
    const vcount = Math.floor(positions.length / 3);
    if (vcount <= 0) return null;
    const prev = gpuMeshes.get(meshId);
    const reuse = mesh.mutable && prev?.staging && prev.source === mesh.source &&
      prev.vertexCount === vcount && prev.indexCount === (indices?.length || 0);
    if (prev && !reuse) {
      prev.vertexBuffer?.destroy?.();
      prev.indexBuffer?.destroy?.();
      prev.shadowIndexBuffer?.destroy?.();
    }
    // Interleave 56-byte vertex: pos(3f) + norm(3f) + uv0(2f) + color(4f) + uv1(2f)
    const interleaved = (reuse && prev.staging) || new Float32Array(vcount * 14);
    let x0=Infinity,y0=Infinity,z0=Infinity,x1=-Infinity,y1=-Infinity,z1=-Infinity;
    const hasNorm = normals && normals.length >= vcount * 3;
    const hasUv = uvs && uvs.length >= vcount * 2;
    const hasUv1 = uvs1 && uvs1.length >= vcount * 2;
    const hasCol = colors && colors.length >= vcount * 4;
    for (let i = 0; i < vcount; i++) {
      const dst = i * 14;
      interleaved[dst + 0] = positions[i * 3 + 0];
      interleaved[dst + 1] = positions[i * 3 + 1];
      interleaved[dst + 2] = positions[i * 3 + 2];
      const x=interleaved[dst],y=interleaved[dst+1],z=interleaved[dst+2];
      x0=Math.min(x0,x);y0=Math.min(y0,y);z0=Math.min(z0,z);
      x1=Math.max(x1,x);y1=Math.max(y1,y);z1=Math.max(z1,z);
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
      interleaved[dst + 12] = hasUv1 ? uvs1[i * 2 + 0] : interleaved[dst + 6];
      interleaved[dst + 13] = hasUv1 ? uvs1[i * 2 + 1] : interleaved[dst + 7];
    }
    const vbByteLen = Math.max(56, (interleaved.byteLength + 3) & ~3);
    const vertexBuffer = reuse ? prev.vertexBuffer : device.createBuffer({
      size: vbByteLen,
      usage: BUF_VERTEX | BUF_COPY_DST,
    });
    device.queue.writeBuffer(vertexBuffer, 0, interleaved);

    let indexBuffer = null;
    let shadowIndexBuffer = null;
    let indexFormat = "uint32";
    let indexCount = 0;
    if (indices && indices.length > 0) {
      let ids = indices instanceof Uint32Array ? indices : Uint32Array.from(indices);
      indexCount = ids.length;
      if (options.compactIndices !== false && !mesh.mutable && vcount <= 65535 &&
          ids.every(id => id < vcount)) {
        indexFormat = "uint16";
        const narrow = new Uint16Array(indexCount + (indexCount & 1));
        narrow.set(ids);
        ids = narrow;
        const shadows = shadowPipeline && shadowIndices(interleaved, ids, indexCount);
        if (shadows) {
          shadowIndexBuffer = device.createBuffer({size: shadows.byteLength, usage: BUF_INDEX | BUF_COPY_DST});
          device.queue.writeBuffer(shadowIndexBuffer, 0, shadows);
        }
      }
      indexBuffer = reuse ? prev.indexBuffer : device.createBuffer({
        size: ids.byteLength,
        usage: BUF_INDEX | BUF_COPY_DST,
      });
      device.queue.writeBuffer(indexBuffer, 0, ids);
    }
    let opaqueVertices=true;
    if(hasCol)for(let j=3;j<4*vcount;j+=4)if(colors[j]!==255){opaqueVertices=false;break;}
    const gpuMesh = {
      opaqueVertices,
      // Bounds match the f32 positions consumed by the vertex shader.
      localBox: [(x0+x1)/2,(y0+y1)/2,(z0+z1)/2,(x1-x0)/2,(y1-y0)/2,(z1-z0)/2],
      vertexBuffer,
      indexBuffer,
      shadowIndexBuffer,
      indexFormat,
      vertexCount: vcount,
      indexCount,
      revision: mesh.topologyRevision || 0, source:mesh.source,
      uploadRevision:mesh.uploadRevision || 0, staging:mesh.mutable ? interleaved : null,
      automaticMeshlets: !mesh.source.meshlets?.length,
      meshlets:mesh.source.meshlets?.length ? mesh.source.meshlets.slice() : undefined,
    };
    gpuMeshes.set(meshId, gpuMesh);
    return gpuMesh;
  }

  const customShaderParamsBuffers = new Map();

  function getMaterialBindGroup(albedoId, normalId, ormId, customShaderId = -1, detailId = 0) {
    const pBuf = customShaderParamsBuffers.get(customShaderId) || paramsBuffer;
    const pKey = pBuf === paramsBuffer ? -1 : customShaderId;
    const key = `${albedoId}|${normalId}|${ormId}|${detailId}|${pKey}`;
    const cached = materialBindGroupCache.get(key);
    if (cached) return cached;
    if (typeof device.createBindGroup !== "function" || !materialBindGroupLayout || !linearSampler) return null;
    const alb = gpuTextures.get(albedoId) || whiteFallbackTex;
    const nrm = normalId > 0 ? (gpuTextures.get(normalId) || flatNormalFallbackTex) : flatNormalFallbackTex;
    const orm = ormId > 0 ? (gpuTextures.get(ormId) || defaultOrmFallbackTex) : defaultOrmFallbackTex;
    const dtl = detailId > 0 ? (gpuTextures.get(detailId) || whiteFallbackTex) : whiteFallbackTex;
    if (!alb.view || !nrm.view || !orm.view || !dtl.view) return null;
    const bg = device.createBindGroup({
      layout: materialBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: pBuf } },
        { binding: 1, resource: alb.view },
        { binding: 2, resource: linearSampler },
        { binding: 3, resource: { buffer: audioBuffer } },
        { binding: 4, resource: { buffer: materialBuffer, offset: 0, size: 112 } },
        { binding: 5, resource: nrm.view },
        { binding: 6, resource: orm.view },
        { binding: 7, resource: dtl.view },
      ],
    });
    materialBindGroupCache.set(key, bg);
    return bg;
  }

  async function registerCustomShader(id, wgslSnippet, name = "custom", initialParams = null) {
    const built = buildWebGPUSurfaceModule(wgslSnippet, { name });
    const mod = await _createValidatedShaderModule({ code: built.code }, `flint-custom-${name}`);
    const baseDesc = {
      layout: surfacePipelineLayout,
      vertex: {
        module: mod,
        entryPoint: "vs_main",
        buffers: [
          {
            arrayStride: 56,
            attributes: [
              { shaderLocation: 0, offset: 0, format: "float32x3" },
              { shaderLocation: 1, offset: 12, format: "float32x3" },
              { shaderLocation: 2, offset: 24, format: "float32x2" },
              { shaderLocation: 3, offset: 32, format: "float32x4" },
              { shaderLocation: 4, offset: 48, format: "float32x2" },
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
      depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
      primitive: { topology: "triangle-list", cullMode: "none" },
    };
    const pipe = await device.createRenderPipelineAsync(baseDesc);
    if(id===-1 && !built.hasCustom){
      const variant=async(mainPass,unmapped,fastShading)=>{
        const source=buildWebGPUSurfaceModule("",{mainPass,unmapped,fastShading});
        const label="flint-surface-"+(mainPass?"early":"clip")+(unmapped?"-plain":"-mapped")+(fastShading?"-simple":"");
        const module=await _createValidatedShaderModule({code:source.code},label);
        return device.createRenderPipelineAsync({...baseDesc,label,
          vertex:{...baseDesc.vertex,module},fragment:{...baseDesc.fragment,module}});
      };
      // A driver rejecting an optional variant must not disable the
      // validated base pipeline or force a switch to another backend.
      const optional = (mainPass, unmapped, fast = false) => variant(mainPass, unmapped, fast).catch(err => {
        console.warn("[Flint WebGPU] Surface variant unavailable, using base PBR", err);
        return null;
      });
      [earlyPipeline,plainPipeline,plainClipPipeline,fastPlainPipeline,fastMappedPipeline]=await Promise.all([
        optional(true,false),optional(true,true),optional(false,true),
        optional(true,true,true),optional(true,false,true)]);
    } else if(id===-1) {
      earlyPipeline=plainPipeline=plainClipPipeline=fastPlainPipeline=fastMappedPipeline=null;
    }
    const transPipe = await device.createRenderPipelineAsync({
      ...baseDesc,
      depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" },
    });
    if (Array.isArray(initialParams) || ArrayBuffer.isView(initialParams)) {
      const f16 = new Float32Array(16);
      for (let i = 0; i < Math.min(16, initialParams.length); i++) {
        f16[i] = Number(initialParams[i]) || 0;
      }
      let pBuf = customShaderParamsBuffers.get(id);
      if (!pBuf) {
        pBuf = device.createBuffer({ size: 64, usage: BUF_UNIFORM | BUF_COPY_DST });
        customShaderParamsBuffers.set(id, pBuf);
        materialBindGroupCache.clear(); bindingEpoch++;
      }
      device.queue.writeBuffer(pBuf, 0, f16, 0, 16);
    }
    pipelines.set(id, pipe);
    transparentPipelines.set(id, transPipe);
    customShaders.set(id, built);
    stats.customPipelines = pipelines.size;
    return pipe;
  }

  const imageEffectEntries = [];
  async function registerImageEffect(entry) {
    if (!entry || entry.enabled === false || typeof entry.wgsl !== "string" || !entry.wgsl.trim()) return null;
    const mod = await _createValidatedShaderModule({ code: entry.wgsl }, `flint-fx-${entry.name || imageEffectEntries.length}`);
    const usesAudio = /\bflint_audio\b/.test(entry.wgsl);
    const pipe = await device.createRenderPipelineAsync({
      layout: fxPipelineLayout,
      vertex: { module: mod, entryPoint: "vs_image_effect" },
      fragment: { module: mod, entryPoint: "fs_image_effect", targets: [{ format: "rgba16float" }] },
      primitive: { topology: "triangle-list" },
    });
    const pBuf = device.createBuffer({ size: 64, usage: BUF_UNIFORM | BUF_COPY_DST });
    const f16 = new Float32Array(16);
    if (Array.isArray(entry.params) || ArrayBuffer.isView(entry.params)) {
      for (let i = 0; i < Math.min(16, entry.params.length); i++) {
        f16[i] = Number(entry.params[i]) || 0;
      }
    }
    device.queue.writeBuffer(pBuf, 0, f16, 0, 16);
    const rec = {
      name: entry.name || `effect_${imageEffectEntries.length}`,
      pipeline: pipe,
      paramsBuffer: pBuf,
      usesAudio,
      idx: imageEffectEntries.length,
    };
    imageEffectEntries.push(rec);
    stats.imageEffects = imageEffectEntries.length;
    return rec;
  }

  // Pre-compile default PBR pipeline and any metadata `emit_wgsl()` surface / image-effect shaders
  try {
    await registerCustomShader(-1, "", "default_pbr");
  } catch (err) {
    console.warn("[Flint WebGPU] Default PBR pipeline failed; falling back to WebGL2:", err);
    return null;
  }
  if (Array.isArray(options.customShaders)) {
    for (const entry of options.customShaders) {
      if (entry && typeof entry.wgsl === "string" && entry.wgsl.trim()) {
        try {
          await registerCustomShader(entry.id ?? 0, entry.wgsl, entry.name || "custom", entry.params || null);
        } catch (err) {
          console.warn("[Flint WebGPU] Custom WGSL shader failed, keeping default PBR:", err);
        }
      }
    }
  }
  if (Array.isArray(options.imageEffects)) {
    for (const entry of options.imageEffects) {
      try {
        await registerImageEffect(entry);
      } catch (err) {
        console.warn("[Flint WebGPU] ImageEffect WGSL compile failed, skipping pass:", err);
      }
    }
  }

  function _getFxBindGroup(fx, colorView, prevView) {
    if (!colorView || !clampSampler || typeof device.createBindGroup !== "function") return null;
    const pView = prevView || colorView;
    const key = `${fx.idx}|${colorView === hdrView ? "hdr" : (colorView === postPingViews[0] ? "p0" : "p1")}|${pView === prevHdrView ? "prev" : "cur"}`;
    const cached = fxBindGroupCache.get(key);
    if (cached) return cached;
    const layout = fxBindGroupLayout || fx.pipeline.getBindGroupLayout?.(0);
    if (!layout) return null;
    const entries = [
      { binding: 0, resource: { buffer: fx.paramsBuffer || defaultFxParamsBuffer } },
      { binding: 1, resource: { buffer: fxUniformBuffer } },
      { binding: 2, resource: colorView },
      { binding: 3, resource: pView },
      { binding: 4, resource: clampSampler },
    ];
    if (fxBindGroupLayout || fx.usesAudio) {
      entries.push({ binding: 5, resource: { buffer: audioBuffer } });
    }
    const bg = device.createBindGroup({ layout, entries });
    fxBindGroupCache.set(key, bg);
    return bg;
  }

  function _invertMat4(m, out) {
    const m00 = m[0], m01 = m[1], m02 = m[2], m03 = m[3];
    const m10 = m[4], m11 = m[5], m12 = m[6], m13 = m[7];
    const m20 = m[8], m21 = m[9], m22 = m[10], m23 = m[11];
    const m30 = m[12], m31 = m[13], m32 = m[14], m33 = m[15];
    const b00 = m00 * m11 - m01 * m10, b01 = m00 * m12 - m02 * m10, b02 = m00 * m13 - m03 * m10;
    const b03 = m01 * m12 - m02 * m11, b04 = m01 * m13 - m03 * m11, b05 = m02 * m13 - m03 * m12;
    const b06 = m20 * m31 - m21 * m30, b07 = m20 * m32 - m22 * m30, b08 = m20 * m33 - m23 * m30;
    const b09 = m21 * m32 - m22 * m31, b10 = m21 * m33 - m23 * m31, b11 = m22 * m33 - m23 * m32;
    const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (Math.abs(det) < 1e-12) {
      out.fill(0, 0, 16);
      out[0] = 1; out[5] = 1; out[10] = 1; out[15] = 1;
      return;
    }
    const inv = 1.0 / det;
    out[0]  = ( m11 * b11 - m12 * b10 + m13 * b09) * inv;
    out[1]  = (-m01 * b11 + m02 * b10 - m03 * b09) * inv;
    out[2]  = ( m31 * b05 - m32 * b04 + m33 * b03) * inv;
    out[3]  = (-m21 * b05 + m22 * b04 - m23 * b03) * inv;
    out[4]  = (-m10 * b11 + m12 * b08 - m13 * b07) * inv;
    out[5]  = ( m00 * b11 - m02 * b08 + m03 * b07) * inv;
    out[6]  = (-m30 * b05 + m32 * b02 - m33 * b01) * inv;
    out[7]  = ( m20 * b05 - m22 * b02 + m23 * b01) * inv;
    out[8]  = ( m10 * b10 - m11 * b08 + m13 * b06) * inv;
    out[9]  = (-m00 * b10 + m01 * b08 - m03 * b06) * inv;
    out[10] = ( m30 * b04 - m31 * b02 + m33 * b00) * inv;
    out[11] = (-m20 * b04 + m21 * b02 - m23 * b00) * inv;
    out[12] = (-m10 * b09 + m11 * b07 - m12 * b06) * inv;
    out[13] = ( m00 * b09 - m01 * b07 + m02 * b06) * inv;
    out[14] = (-m30 * b03 + m31 * b01 - m32 * b00) * inv;
    out[15] = ( m20 * b03 - m21 * b01 + m22 * b00) * inv;
  }

  function setAudioTelemetry(floats16) {
    if (disposed || !floats16) return;
    const arr = floats16 instanceof Float32Array ? floats16 : Float32Array.from(floats16);
    if (arr.length >= 16) {
      device.queue.writeBuffer(audioBuffer, 0, arr, 0, 16);
    }
  }

  function setCustomShaderParams(floats16, shaderId = -1) {
    if (disposed || !floats16) return;
    const arr = floats16 instanceof Float32Array ? floats16 : Float32Array.from(floats16);
    if (arr.length >= 16) {
      const targetBuf = shaderId >= 0 ? (customShaderParamsBuffers.get(shaderId) || paramsBuffer) : paramsBuffer;
      device.queue.writeBuffer(targetBuf, 0, arr, 0, 16);
    }
  }

  let wasmTransformsDirty = false;
  let wasmSyncedCount = 0;
  const wasmSyncedMap = new Map();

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
    wasmSyncedMap.clear();
    for (let i = 0; i < unpacked.count; i++) {
      const mOff = i * 16;
      const gOff = i * floatsPerDraw;
      wasmSyncedMap.set(unpacked.drawIds[i], mOff);
      for (let k = 0; k < 16; k++) slabGpuScratch[gOff + k] = unpacked.matrices[mOff + k];
      slabGpuScratch[gOff + 16] = 1; slabGpuScratch[gOff + 17] = 1; slabGpuScratch[gOff + 18] = 1; slabGpuScratch[gOff + 19] = 0;
      slabGpuScratch[gOff + 20] = 0; slabGpuScratch[gOff + 21] = 0; slabGpuScratch[gOff + 22] = 0; slabGpuScratch[gOff + 23] = 0.5;
      slabGpuScratch[gOff + 24] = 0; slabGpuScratch[gOff + 25] = 0; slabGpuScratch[gOff + 26] = 0; slabGpuScratch[gOff + 27] = 1;
    }
    uploadWords(transformBuffer, 0, slabGpuScratch, unpacked.count * floatsPerDraw);
    wasmSyncedCount = unpacked.count;
    wasmTransformsDirty = unpacked.count > 0;
    stats.slabTransformsSynced = unpacked.count;
    return unpacked;
  }

  function uploadSplats(flatVec4Data, count, vec4sPerSplat = 16, maxShDeg = 3) {
    const n = Math.max(0, count | 0);
    const stride = Math.max(4, vec4sPerSplat | 0);
    splatTotalCount = n;
    splatVec4Stride = stride;
    splatMaxShDeg = Math.max(0, Math.min(3, maxShDeg | 0));
    if (n === 0 || !flatVec4Data || flatVec4Data.length < n * stride * 4) {
      splatVisibleCount = 0;
      return;
    }
    const needBytes = Math.max(64, n * stride * 16);
    if (needBytes > splatDataByteCap) {
      splatDataBuffer?.destroy?.();
      splatDataByteCap = Math.max(needBytes, splatDataByteCap * 2);
      splatDataBuffer = device.createBuffer({
        size: splatDataByteCap,
        usage: BUF_STORAGE | BUF_COPY_DST,
      });
      splatBindGroupDirty = true;
    }
    device.queue.writeBuffer(splatDataBuffer, 0, flatVec4Data, 0, n * stride * 4);
    splatBindGroupDirty = true;
  }

  function hasGpuSplatSort() {
    return Boolean(
      splatPipeline &&
      computeEngine &&
      computeEngine.capabilities?.splatGpuSort &&
      typeof computeEngine.dispatchSplatSort === "function"
    );
  }

  function setSplatOrder(sortedIndicesU32, visibleCount) {
    const vis = Math.max(0, Math.min(splatTotalCount, visibleCount | 0));
    splatVisibleCount = vis;
    if (hasGpuSplatSort()) {
      stats.splatCpuOrderUploadsSkipped = (stats.splatCpuOrderUploadsSkipped || 0) + 1;
      return;
    }
    if (vis <= 0 || !sortedIndicesU32) return;
    const needBytes = Math.max(64, vis * 4);
    if (needBytes > splatIndexByteCap) {
      splatIndexBuffer?.destroy?.();
      splatIndexByteCap = Math.max(needBytes, splatIndexByteCap * 2);
      splatIndexBuffer = device.createBuffer({
        size: splatIndexByteCap,
        usage: BUF_STORAGE | BUF_COPY_DST,
      });
      splatBindGroupDirty = true;
    }
    device.queue.writeBuffer(splatIndexBuffer, 0, sortedIndicesU32, 0, vis);
  }

  function _ensureSplatBindGroup() {
    if (!splatPipeline || typeof device.createBindGroup !== "function") return null;
    if (!splatBindGroup || splatBindGroupDirty) {
      const layout = splatBindGroupLayout || splatPipeline.getBindGroupLayout?.(0);
      if (!layout) return null;
      splatBindGroup = device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: { buffer: splatUniformBuffer } },
          { binding: 1, resource: { buffer: splatDataBuffer } },
          { binding: 2, resource: { buffer: splatIndexBuffer } },
        ],
      });
      splatBindGroupDirty = false;
    }
    return splatBindGroup;
  }

  function _unpackSkyRgb(argb) {
    const r = ((argb >>> 16) & 255) / 255;
    const g = ((argb >>> 8) & 255) / 255;
    const b = (argb & 255) / 255;
    return [r * r, g * g, b * b];
  }

  // Each cache holds one exact sequence of commands. Resource identities,
  // instance counts, transform slots, dynamic offsets and indirect offsets
  // are part of the key. Writes into the same GPU buffers need no rebuild.
  function bundleCache(colorFormats) {
    let prior = [], next = [], saved = null, target = null;
    const record = {
      setPipeline(p) { next.push(0, p); },
      setBindGroup(i, bg, offsets) { next.push(1, i, bg, offsets?.[0]); },
      setVertexBuffer(i, vb) { next.push(2, i, vb); },
      setIndexBuffer(ib, type) { next.push(3, ib, type); },
      drawIndexed(n, copies, first, base, slot) { next.push(4, n, copies, first, base, slot); },
      draw(n, copies, first, slot) { next.push(5, n, copies, first, slot); },
      drawIndexedIndirect(buffer, offset) { next.push(6, buffer, offset); }
    };
    function emit(pass) {
      for (let i=0; i<next.length;) {
        switch (next[i++]) {
          case 0: pass.setPipeline(next[i++]); break;
          case 1: {
            const index=next[i++], group=next[i++], offset=next[i++];
            if (offset === undefined) pass.setBindGroup(index,group);
            else pass.setBindGroup(index,group,[offset]);
            break;
          }
          case 2: pass.setVertexBuffer(next[i++],next[i++]); break;
          case 3: pass.setIndexBuffer(next[i++],next[i++]); break;
          case 4: pass.drawIndexed(next[i++],next[i++],next[i++],next[i++],next[i++]); break;
          case 5: pass.draw(next[i++],next[i++],next[i++],next[i++]); break;
          case 6: pass.drawIndexedIndirect(next[i++],next[i++]); break;
        }
      }
    }
    return {
      begin(pass, count) {
        if (!device.createRenderBundleEncoder || !pass.executeBundles || options.renderBundles === false ||
            (options.renderBundles !== true && count < 8)) return pass;
        target=pass; next.length=0; return record;
      },
      finish(pass) {
        if (pass !== record) return;
        let same=prior.length===next.length;
        for (let i=0;same && i<next.length;i++) same=prior[i]===next[i];
        if (!same) {
          // Do not compile a new bundle for a list that changes every frame.
          saved=null;
          emit(target);
          const old=prior;prior=next;next=old;
        } else if (next.length) {
          if (!saved) {
            const encoder=device.createRenderBundleEncoder({colorFormats,depthStencilFormat:"depth32float"});
            emit(encoder);saved=[encoder.finish()];stats.bundleBuilds++;
          } else stats.bundleHits++;
          target.executeBundles(saved);
        }
        next.length=0;
        target=null;
      },
      clear() { prior.length=next.length=0;saved=target=null; }
    };
  }
  const mainBundles=bundleCache(["rgba16float"]), shadowBundles=bundleCache([]);
  stats.bundleBuilds=stats.bundleHits=0;
  stats.shadowHits=stats.shadowRenders=stats.hierarchyFrames=stats.prefixFrames=0;
  const prefixBundles=bundleCache(["rgba16float"]);
  // A camera rotation alone need not change the sun projection. Compare
  // the exact f32 projection and model bytes, including every instance.
  // uploadMesh returns a fresh record even for reused mutable buffers.
  const shadowMeshes=[],shadowCounts=[];
  const shadowWords=new Uint32Array(16*(1+maxTransforms));
  const lightBits=new Uint32Array(frameScratch.buffer,16*4,16);
  const modelBits=new Uint32Array(slabGpuScratch.buffer);
  let shadowValid=false;
  // Conservative support test against the six WebGPU homogeneous planes.
  // Use the actual packed transforms, including WASM updates and instances.
  // Expand the world bounds for f32 rounding, including cancellation. Invalid
  // values, projective models and shader displacement take the full path.
  function outsideProjection(item, vp, offset) {
    if ((item.draw.customShaderId ?? -1) >= 0 || customShaders.get(-1)?.hasCustom) return false;
    const box=item.gpuMesh.localBox, m=slabGpuScratch;
    const x=box[0], y=box[1], z=box[2], ex=box[3], ey=box[4], ez=box[5];
    for(let i=0;i<item.instanceCount;i++){
      const j=(item.slot+i)*(transformStride/4);
      if(m[j+3]!==0||m[j+7]!==0||m[j+11]!==0||m[j+15]!==1)return false;
      const a=m[j]*x+m[j+4]*y+m[j+8]*z+m[j+12];
      const b=m[j+1]*x+m[j+5]*y+m[j+9]*z+m[j+13];
      const c=m[j+2]*x+m[j+6]*y+m[j+10]*z+m[j+14];
      const dx=Math.abs(m[j])*ex+Math.abs(m[j+4])*ey+Math.abs(m[j+8])*ez;
      const dy=Math.abs(m[j+1])*ex+Math.abs(m[j+5])*ey+Math.abs(m[j+9])*ez;
      const dz=Math.abs(m[j+2])*ex+Math.abs(m[j+6])*ey+Math.abs(m[j+10])*ez;
      const ax=Math.abs(m[j]*x)+Math.abs(m[j+4]*y)+Math.abs(m[j+8]*z)+Math.abs(m[j+12])+dx;
      const ay=Math.abs(m[j+1]*x)+Math.abs(m[j+5]*y)+Math.abs(m[j+9]*z)+Math.abs(m[j+13])+dy;
      const az=Math.abs(m[j+2]*x)+Math.abs(m[j+6]*y)+Math.abs(m[j+10]*z)+Math.abs(m[j+14])+dz;
      if(!(ax+ay+az<1e35))return false;
      let rejected=false;
      const w=offset+3;
      for(let p=0;p<6;p++){
        const k=offset+(p>>1), sign=p&1?-1:1, useW=p===4?0:1;
        const u=vp[w]*useW+sign*vp[k],v=vp[w+4]*useW+sign*vp[k+4];
        const t=vp[w+8]*useW+sign*vp[k+8],d=vp[w+12]*useW+sign*vp[k+12];
        const radius=Math.abs(u)*dx+Math.abs(v)*dy+Math.abs(t)*dz;
        const scale=(Math.abs(vp[w])+Math.abs(vp[k]))*ax+
          (Math.abs(vp[w+4])+Math.abs(vp[k+4]))*ay+
          (Math.abs(vp[w+8])+Math.abs(vp[k+8]))*az+Math.abs(vp[w+12])+Math.abs(vp[k+12]);
        if(scale<1e35 && u*a+v*b+t*c+d+radius < -0.00001*(1+scale)){rejected=true;break;}
      }
      if(!rejected)return false;
    }
    return true;
  }

  function visibleIn(items, vp, offset) {
    // Avoid allocating a replacement list until there is an actual rejection.
    let kept=null;
    for(let i=0;i<items.length;i++){
      if(outsideProjection(items[i],vp,offset)){
        if(!kept)kept=items.slice(0,i);
      }else if(kept)kept.push(items[i]);
    }
    return kept||items;
  }

  function sameShadow(items) {
    if(options.shadowCache===false){shadowValid=false;return false;}
    let hit=shadowValid && shadowMeshes.length===items.length;
    let cursor=0;
    for(let k=0;k<16;k++){
      if(shadowWords[cursor]!==lightBits[k])hit=false;
      shadowWords[cursor++]=lightBits[k];
    }
    for(let i=0;i<items.length;i++){
      const item=items[i],n=item.instanceCount;
      if(shadowMeshes[i]!==item.gpuMesh||shadowCounts[i]!==n)hit=false;
      shadowMeshes[i]=item.gpuMesh;shadowCounts[i]=n;
      for(let j=0;j<n;j++){
        const start=(item.slot+j)*(transformStride/4);
        for(let k=0;k<16;k++){
          const word=modelBits[start+k];
          if(shadowWords[cursor]!==word)hit=false;
          shadowWords[cursor++]=word;
        }
      }
    }
    shadowMeshes.length=shadowCounts.length=items.length;
    shadowValid=false; // only a successful submission publishes a cache entry
    return hit;
  }

  // Attribute pass timestamps on sampled frames only. Existing modules can
  // keep accepting an ordinary command encoder. Never patch a device prototype.
  const profileCapacity=512;
  function profileEncoder(raw, sample) {
    function wrap(kind) {
      return (descriptor={})=>{
        if (descriptor.timestampWrites || sample.names.length >= (profileCapacity-2)/2) {
          sample.skipped++;
          return raw[kind](descriptor);
        }
        const begin=2+2*sample.names.length;
        sample.names.push(descriptor.label || kind);
        return raw[kind]({...descriptor,timestampWrites:{querySet:profileQueries,
          beginningOfPassWriteIndex:begin,endOfPassWriteIndex:begin+1}});
      };
    }
    const render=wrap("beginRenderPass"),compute=wrap("beginComputePass");
    return new Proxy(raw,{get(obj,key){
      if (key==="beginRenderPass") return render;
      if (key==="beginComputePass") return compute;
      const member=obj[key];
      return typeof member==="function"?member.bind(obj):member;
    }});
  }

  let lastFrameTime = null;
  let meshletsEnabled = options.meshlets !== false;
  const profileQueries = options.profile && features.includes("timestamp-query")
    ? device.createQuerySet({type:"timestamp",count:profileCapacity}) : null;
  const profileBuffer = profileQueries && device.createBuffer({size:8*profileCapacity,
    usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC});
  const profileRead = profileQueries && device.createBuffer({size:8*profileCapacity,
    usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});
  let profilePending = false;

  /**
   * Executes the real WebGPU Tier-1 frame graph onto the live visible canvas swapchain:
   *  0. Clustered light assignment compute pass + directional sun shadow map
   *  0.6 Planar water reflection pass (when water enabled)
   *  1. HDR `rgba16float` + `depth32float` main PBR pass with authentic `emit_wgsl()` pipelines
   *  1.5 Planar + SSR + Beer-Lambert water pass
   *  1.8 Executable `ImageEffect` ping-pong HDR passes
   *  2. 5-mip HDR `FLINT_WEBGPU_BLOOM_WGSL` downsample + upsample combine compute chain
   *  3. Full-screen AgX + 32^3 3D LUT + Kuwahara/ink/hatch post pass -> live swapchain present
   */
  function renderFrame({
    outputTexture = null,
    width: w = width,
    height: h = height,
    viewProj,
    eye = [0, 2, 5],
    forward = null,
    right = null,
    up = null,
    tanHalfFov = 0.520567,
    aspect = null,
    halfHeight = 0,
    time = 0,
    frame = null,
    draws = [],
    meshletCandidates = null, clipPlanes = null,
    geometry = [],
    lightRows = null,
    lookdevState = null,
  } = {}) {
    if (disposed || stats.deviceLost || !ctx || typeof device.createCommandEncoder !== "function") {
      return null;
    }
    const cpuStart = options.profile && performance.now();
    const frameDt = lastFrameTime === null ? (1.0 / 60.0) : Math.max(0.0, Math.min(0.1, time - lastFrameTime));
    lastFrameTime = time;
    const fw = Math.max(1, w | 0);
    const fh = Math.max(1, h | 0);
    width = fw;
    height = fh;
    ensureRenderTargets(fw, fh);
    const rawEncoder = viewBatch?.encoder || device.createCommandEncoder();
    const profileFrame = !viewBatch && profileQueries && !profilePending ? {names:[],skipped:0} : null;
    const encoder = profileFrame ? profileEncoder(rawEncoder,profileFrame) : rawEncoder;
    if (profileFrame) rawEncoder.beginComputePass({timestampWrites:{
      querySet:profileQueries,beginningOfPassWriteIndex:0}}).end();


    // 1. Upload lights (up to 64 punctual lights)
    const srcLights = lightRows || frame?.lights || [];
    const lightCount = Math.min(maxLights, Math.floor(srcLights.length / 16));
    if (lightCount > 0) {
      for (let i = 0; i < lightCount * 16; i++) {
        lightScratch[i] = srcLights[i];
      }
      uploadWords(lightBuffer, 0, lightScratch, lightCount * 16);
    }

    // 2. Upload frame uniforms (240 bytes = 60 floats: view_proj, light_view_proj, 7x vec4)
    if (viewProj && viewProj.length >= 16) {
      for (let i = 0; i < 16; i++) frameScratch[i] = viewProj[i];
    } else {
      frameScratch.fill(0, 0, 16);
      frameScratch[0] = 1; frameScratch[5] = 1; frameScratch[10] = 1; frameScratch[15] = 1;
    }
    const sun = frame?.sun || [-0.5, 0.9, 0.7];
    const sLen = Math.hypot(sun[0], sun[1], sun[2]) || 1.0;
    const sx = sun[0] / sLen, sy = sun[1] / sLen, sz = sun[2] / sLen;
    // Compute orthographic directional sun light_view_proj centered near camera
    const cx = eye[0] || 0, cy = eye[1] || 0, cz = eye[2] || 0;
    const upx = Math.abs(sy) > 0.95 ? 1 : 0, upy = Math.abs(sy) > 0.95 ? 0 : 1, upz = 0;
    let rx = upy * sz - upz * sy, ry = upz * sx - upx * sz, rz = upx * sy - upy * sx;
    const rLen = Math.hypot(rx, ry, rz) || 1.0;
    rx /= rLen; ry /= rLen; rz /= rLen;
    const ux = sy * rz - sz * ry, uy = sz * rx - sx * rz, uz = sx * ry - sy * rx;
    const ext = 28.0;
    const invE = 1.0 / ext;
    const invD = 1.0 / (2.0 * ext);
    const lpx = cx + sx * ext, lpy = cy + sy * ext, lpz = cz + sz * ext;
    const tx = -(rx * lpx + ry * lpy + rz * lpz);
    const ty = -(ux * lpx + uy * lpy + uz * lpz);
    const tz = (sx * lpx + sy * lpy + sz * lpz);
    // Column-major ortho VP mapping z in [0, 1] for WebGPU depth32float
    frameScratch[16] = rx * invE;  frameScratch[17] = ux * invE;  frameScratch[18] = -sx * invD; frameScratch[19] = 0;
    frameScratch[20] = ry * invE;  frameScratch[21] = uy * invE;  frameScratch[22] = -sy * invD; frameScratch[23] = 0;
    frameScratch[24] = rz * invE;  frameScratch[25] = uz * invE;  frameScratch[26] = -sz * invD; frameScratch[27] = 0;
    frameScratch[28] = tx * invE;  frameScratch[29] = ty * invE;  frameScratch[30] = tz * invD;  frameScratch[31] = 1;

    const sunlight = frame?.sunlight || [3.0, 3.0, 3.0];
    const sunScale = lookdevState?.sunScale ?? 1.0;
    const envStrength = frame?.environment ? frame.environment[0] : 1.0;
    const exposure = (frame?.environment ? frame.environment[1] : 1.0) * (lookdevState?.exposureScale ?? postState.exposure);
    const skyTop = frame?.sky ? _unpackSkyRgb(frame.sky[0]) : [0.06, 0.10, 0.18];
    const skyBot = frame?.sky ? _unpackSkyRgb(frame.sky[1]) : [0.16, 0.22, 0.30];
    const fogDensity = Number.isFinite(frame?.fogDensity) ? frame.fogDensity : 0.008;
    // eye_time
    frameScratch[32] = cx; frameScratch[33] = cy; frameScratch[34] = cz; frameScratch[35] = time;
    // sun_dir_strength
    frameScratch[36] = sx; frameScratch[37] = sy; frameScratch[38] = sz; frameScratch[39] = sunScale;
    // sun_color_env
    frameScratch[40] = sunlight[0]; frameScratch[41] = sunlight[1]; frameScratch[42] = sunlight[2]; frameScratch[43] = envStrength;
    // sky_zenith + lightCount
    frameScratch[44] = skyTop[0]; frameScratch[45] = skyTop[1]; frameScratch[46] = skyTop[2]; frameScratch[47] = lightCount;
    // sky_horizon + exposure
    frameScratch[48] = skyBot[0]; frameScratch[49] = skyBot[1]; frameScratch[50] = skyBot[2]; frameScratch[51] = exposure;
    // viewport_fog: (1/w, 1/h, fog_density, shadow_enabled)
    frameScratch[52] = 1.0 / fw; frameScratch[53] = 1.0 / fh; frameScratch[54] = fogDensity; frameScratch[55] = (shadowPipeline && shadowView) ? 1.0 : 0.0;
    // water_clip: disabled in main pass
    frameScratch[56] = 0.0; frameScratch[57] = 0.0; frameScratch[58] = 0.0; frameScratch[59] = 0.0;
    // IBL SH9 irradiance coefficients (9x vec4<f32> at floats 60..95) + ibl_params at 96..99
    const frameSh = frame?.irradianceSH;
    if (frameSh && frameSh.length >= 27) {
      for (let b = 0; b < 9; b++) {
        const src = Array.isArray(frameSh[b]) ? frameSh[b] : [frameSh[b * 3], frameSh[b * 3 + 1], frameSh[b * 3 + 2]];
        frameScratch[60 + b * 4 + 0] = Number(src?.[0]) || 0;
        frameScratch[60 + b * 4 + 1] = Number(src?.[1]) || 0;
        frameScratch[60 + b * 4 + 2] = Number(src?.[2]) || 0;
        frameScratch[60 + b * 4 + 3] = 0.0;
      }
      frameScratch[96] = 1.0;
      frameScratch[97] = Number.isFinite(frame?.iblStrength) ? frame.iblStrength : iblProbeState.strength;
      frameScratch[98] = 0.0;
      frameScratch[99] = 0.0;
    } else if (iblProbeState.enabled) {
      for (let i = 0; i < 36; i++) frameScratch[60 + i] = iblProbeState.sh[i];
      frameScratch[96] = 1.0;
      frameScratch[97] = iblProbeState.strength;
      frameScratch[98] = 0.0;
      frameScratch[99] = 0.0;
    } else {
      frameScratch.fill(0, 60, 100);
    }
    // lookdev_toon (floats 100..103) + lookdev_glass (floats 104..107)
    frameScratch[100] = Number(lookdevState?.toonStrength) || 0.0;
    frameScratch[101] = Math.max(2.0, Number(lookdevState?.toonBands) || 3.0);
    frameScratch[102] = Number(lookdevState?.toonRim) || 0.35;
    frameScratch[103] = 0.0;
    frameScratch[104] = Number(lookdevState?.glassEnabled) || 0.0;
    frameScratch[105] = Math.max(1.01, Number(lookdevState?.glassIor) || 1.5);
    frameScratch[106] = 0.0;
    frameScratch[107] = 0.0;
    uploadWords(frameBuffer, 0, frameScratch, 108);

    // 3. Pack draw transforms + material uniforms (256-byte aligned per draw; supports kind-grouped GPU-instanced batches)
    const drawList = Array.isArray(draws) ? draws : [];
    const drawCount = Math.min(drawList.length, maxDraws);
    const floatsPerTransform = transformStride / 4;
    const floatsPerMat = matAlign / 4;
    const drawItems = [];
    let nextTransformSlot = 0;
    let nextMatSlot = 0;
    let allMatchedWasmInOrder = wasmTransformsDirty && drawCount > 0;
    for (let i = 0; i < drawCount; i++) {
      const draw = drawList[i];
      if (!draw) continue;
      if (nextMatSlot >= maxDraws || nextTransformSlot >= maxTransforms) break;
      const meshSrc = geometry[draw.id];
      if (!meshSrc) continue;
      let gpuMesh = gpuMeshes.get(draw.id);
      if (meshChanged(gpuMesh,meshSrc)) {
        gpuMesh = uploadMesh(draw.id, meshSrc);
      }
      if (!gpuMesh) continue;

      const surf = draw.surface || [0.5, 0.0, 1.0, 0.0];
      const col = draw.color || [1, 1, 1];
      const em = draw.emission || [0, 0, 0];
      const coat = draw.coat || [0, 0.1];
      const uvScale = draw.uvScale || [1, 1];
      const maps = draw.maps || [0, 0, 0, 0];
      const detailMap = Number.isFinite(Number(draw.detailMap))
        ? Math.max(0, Math.trunc(Number(draw.detailMap)))
        : 0;

      const isGpuBatch = Boolean(
        draw.isInstancedBatch &&
        draw.instanceCount > 0 &&
        draw.instanceMatrices &&
        draw.instanceMatrices.length >= 16
      );
      const transformStart = nextTransformSlot;
      let batchInstCount = 1;
      if (isGpuBatch) {
        allMatchedWasmInOrder = false;
        const maxAvail = Math.min(
          draw.instanceCount | 0,
          Math.floor(draw.instanceMatrices.length / 16),
          maxTransforms - nextTransformSlot,
        );
        if (maxAvail <= 0) continue;
        batchInstCount = maxAvail;
        const mats = draw.instanceMatrices;
        const sMetal = surf[1] ?? 0;
        const sRough = surf[0] ?? 0.5;
        const sCoat = coat[0] ?? 0;
        const sOp = surf[2] ?? 1;
        for (let b = 0; b < batchInstCount; b++) {
          const tOff = (transformStart + b) * floatsPerTransform;
          const mBase = b * 16;
          for (let k = 0; k < 16; k++) slabGpuScratch[tOff + k] = mats[mBase + k];
          slabGpuScratch[tOff + 16] = 1; slabGpuScratch[tOff + 17] = 1; slabGpuScratch[tOff + 18] = 1; slabGpuScratch[tOff + 19] = sMetal;
          slabGpuScratch[tOff + 20] = 0; slabGpuScratch[tOff + 21] = 0; slabGpuScratch[tOff + 22] = 0; slabGpuScratch[tOff + 23] = sRough;
          slabGpuScratch[tOff + 24] = sCoat; slabGpuScratch[tOff + 25] = 0; slabGpuScratch[tOff + 26] = 0; slabGpuScratch[tOff + 27] = sOp;
        }
        nextTransformSlot += batchInstCount;
      } else {
        const tOff = transformStart * floatsPerTransform;
        const drawKey = draw.handle !== undefined ? draw.handle : draw.id;
        const wasmMatOff = wasmTransformsDirty ? wasmSyncedMap.get(drawKey) : undefined;
        if (wasmMatOff !== undefined) {
          for (let k = 0; k < 16; k++) slabGpuScratch[tOff + k] = slabCpuScratch[wasmMatOff + k];
          if (wasmMatOff !== transformStart * 16) allMatchedWasmInOrder = false;
        } else {
          allMatchedWasmInOrder = false;
          const m = draw.matrix;
          if (m && m.length >= 16) {
            for (let k = 0; k < 16; k++) slabGpuScratch[tOff + k] = m[k];
          } else {
            slabGpuScratch.fill(0, tOff, tOff + 16);
            slabGpuScratch[tOff + 0] = 1; slabGpuScratch[tOff + 5] = 1; slabGpuScratch[tOff + 10] = 1; slabGpuScratch[tOff + 15] = 1;
          }
        }
        if (allMatchedWasmInOrder && ((surf[1] ?? 0) !== 0 || (surf[0] ?? 0.5) !== 0.5 || (coat[0] ?? 0) !== 0 || (surf[2] ?? 1) !== 1)) {
          allMatchedWasmInOrder = false;
        }
        // Transform color_metallic, emission_roughness, pbr_extra
        slabGpuScratch[tOff + 16] = 1; slabGpuScratch[tOff + 17] = 1; slabGpuScratch[tOff + 18] = 1; slabGpuScratch[tOff + 19] = surf[1] ?? 0;
        slabGpuScratch[tOff + 20] = 0; slabGpuScratch[tOff + 21] = 0; slabGpuScratch[tOff + 22] = 0; slabGpuScratch[tOff + 23] = surf[0] ?? 0.5;
        slabGpuScratch[tOff + 24] = coat[0] ?? 0; slabGpuScratch[tOff + 25] = 0; slabGpuScratch[tOff + 26] = 0; slabGpuScratch[tOff + 27] = surf[2] ?? 1;
        nextTransformSlot += 1;
      }

      const matSlot = nextMatSlot++;
      const mOff = matSlot * floatsPerMat;
      // base_color_opacity
      matScratch[mOff + 0] = col[0]; matScratch[mOff + 1] = col[1]; matScratch[mOff + 2] = col[2]; matScratch[mOff + 3] = surf[2] ?? 1.0;
      // emissive_roughness
      matScratch[mOff + 4] = em[0]; matScratch[mOff + 5] = em[1]; matScratch[mOff + 6] = em[2]; matScratch[mOff + 7] = surf[0] ?? 0.5;
      // metallic_coat_irid_sss
      matScratch[mOff + 8] = surf[1] ?? 0.0; matScratch[mOff + 9] = coat[0] ?? 0.0; matScratch[mOff + 10] = 0.0; matScratch[mOff + 11] = 0.0;
      // uv_scale_flags
      matScratch[mOff + 12] = uvScale[0] ?? 1.0;
      matScratch[mOff + 13] = uvScale[1] ?? 1.0;
      matScratch[mOff + 14] = (maps[0] > 0 ? 1.0 : 0.0) + (maps[2] > 0 ? 0.25 : 0.0);
      matScratch[mOff + 15] = (maps[1] > 0 ? 1.0 : 0.0) + (detailMap > 0 ? 0.25 : 0.0);
      // sheen_spec (sheen rgb + sheen roughness)
      const sheen = draw.sheen || [0, 0, 0, 0.5];
      matScratch[mOff + 16] = sheen[0] ?? 0.0;
      matScratch[mOff + 17] = sheen[1] ?? 0.0;
      matScratch[mOff + 18] = sheen[2] ?? 0.0;
      matScratch[mOff + 19] = sheen[3] ?? 0.5;
      // extra_factors (specularFactor, occlusionStrength, uvMask, emissionMapFlag)
      matScratch[mOff + 20] = Number.isFinite(draw.specular) ? draw.specular : (Number.isFinite(draw.specularFactor) ? draw.specularFactor : 1.0);
      matScratch[mOff + 21] = Number.isFinite(draw.occlusionStrength) ? draw.occlusionStrength : 1.0;
      matScratch[mOff + 22] = Number.isFinite(draw.uvMask) ? draw.uvMask : 0.0;
      matScratch[mOff + 23] = (maps[3] > 0 || detailMap > 0) && (em[0] > 0 || em[1] > 0 || em[2] > 0) ? 1.0 : 0.0;
      // coat_extra (clearcoatRoughness, spotShadowStrength, 0, 0)
      matScratch[mOff + 24] = coat[1] ?? 0.1;
      matScratch[mOff + 25] = Number.isFinite(draw.spotShadow) ? draw.spotShadow : 0.85;
      matScratch[mOff + 26] = 0.0;
      matScratch[mOff + 27] = 0.0;

      // The default surface already multiplies base color and adds emission
      // from each transform. Move these factors there for adjacent opaque
      // copies of a mesh, so material seams and draw order remain unchanged.
      if (options.instanceColors !== false && !isGpuBatch && !draw.isWater &&
          (draw.customShaderId ?? -1) < 0 && !draw.blend && !draw.transparent &&
          (draw.opacity ?? surf[2] ?? 1) >= 0.995 &&
          (drawList[i-1]?.id === draw.id || drawList[i+1]?.id === draw.id)) {
        const tOff=transformStart*floatsPerTransform;
        for (let k=0;k<3;k++) {
          slabGpuScratch[tOff+16+k]=matScratch[mOff+k];
          slabGpuScratch[tOff+20+k]=matScratch[mOff+4+k];
          matScratch[mOff+k]=1;
          matScratch[mOff+4+k]=0;
        }
        allMatchedWasmInOrder=false;
      }
      const resolvedDetailMap = detailMap > 0 ? detailMap : (maps[3] || 0);
      const persistent=options.persistentDraws!==false;
      let item=persistent?drawRecords[matSlot]:null;
      if(!item){
        item={matSlot, offsets:[matSlot*matAlign], epoch:-1};
        if(persistent)drawRecords[matSlot]=item;
      }
      const shader=draw.customShaderId??-1;
      // Snapshot indices independently of mutable maps. Offsets and model
      // slots can move when visibility, batching or draw order changes.
      if(item.epoch!==bindingEpoch || item.shader!==shader || item.gpuMesh!==gpuMesh ||
          item.a!==maps[0] || item.n!==maps[1] || item.o!==maps[2] || item.detailMap!==resolvedDetailMap){
        item.epoch=bindingEpoch;item.shader=shader;item.gpuMesh=gpuMesh;
        item.a=maps[0];item.n=maps[1];item.o=maps[2];item.detailMap=resolvedDetailMap;
        item.group=null;
        if(persistent)stats.drawRecordUpdates++;
      }else stats.drawRecordHits++;
      item.slot=transformStart;item.instanceCount=batchInstCount;item.isInstancedBatch=isGpuBatch;
      item.draw=draw;item.maps=maps;item.clusterStart=undefined;item.occlusionBox=undefined;
      drawItems.push(item);
    }
    if (drawItems.length > 0) {
      if (!(allMatchedWasmInOrder && nextTransformSlot === wasmSyncedCount)) {
        uploadWords(transformBuffer, 0, slabGpuScratch, nextTransformSlot * floatsPerTransform);
      }
      uploadWords(materialBuffer, 0, matScratch, nextMatSlot * floatsPerMat);
    }
    wasmTransformsDirty = false;

    const waterDraws = drawItems.filter((it) => Boolean(it.draw.isWater));
    const sceneDraws = drawItems.filter((it) => !it.draw.isWater);
    const opaqueDraws = [];
    const rawTransparentDraws = [];
    for (let i = 0; i < sceneDraws.length; i++) {
      const it = sceneDraws[i];
      const op = Number.isFinite(it.draw.opacity) ? it.draw.opacity : (matScratch[it.matSlot * floatsPerMat + 3] ?? 1.0);
      if (Boolean(it.draw.blend) || Boolean(it.draw.transparent) || op < 0.995) {
        rawTransparentDraws.push(it);
      } else {
        opaqueDraws.push(it);
      }
    }
    const transparentDraws = rawTransparentDraws.length > 1
      ? sortTransparentDraws(rawTransparentDraws, [cx, cy, cz])
      : rawTransparentDraws;
    stats.transparentDraws = transparentDraws.length;
    let waterEnabled = lookdevState?.waterEnabled !== false && waterDraws.length > 0;
    if(waterEnabled && options.reflectionCulling!==false && waterPipeline &&
       waterDraws.every(it=>outsideProjection(it,frameScratch,0))){
      waterEnabled=false;
      stats.reflectionSkips++;
    }
    const primaryWaterDraw = waterDraws[0] || null;
    const waterLevelY = primaryWaterDraw?.draw?.matrix && primaryWaterDraw.draw.matrix.length >= 14
      ? primaryWaterDraw.draw.matrix[13]
      : 0.0;

    // 4. Upload post-processing uniforms
    const effBloom = Number.isFinite(lookdevState?.bloomIntensity)
      ? Math.max(0.0, lookdevState.bloomIntensity)
      : postState.bloomStrength;
    postScratch[0] = exposure;
    postScratch[1] = effBloom;
    postScratch[2] = postState.lutStrength;
    postScratch[3] = postState.inkStrength;
    postScratch[4] = postState.kuwaharaStrength;
    postScratch[5] = postState.hatchStrength;
    postScratch[6] = 1.0 / fw;
    postScratch[7] = 1.0 / fh;
    uploadWords(postParamsBuffer, 0, postScratch, 8);

    // Keep registered effects warm across temporary lookdev toggles.
    // On first registration the last unprocessed HDR frame still lives in
    // the main target. Preserve it before the next clear. Resize starts cold.
    const needHistory = imageEffectEntries.length > 0 || options.skipUnusedHistory === false;
    if (needHistory && !prevHdrTexture) {
      prevHdrTexture = device.createTexture({
        size: [fw, fh, 1], format: "rgba16float", usage: TEX_BINDING | TEX_COPY_DST,
      });
      prevHdrView = prevHdrTexture.createView?.() || null;
    }
    if (historyInMain && imageEffectEntries.length) {
      encoder.copyTextureToTexture?.({texture:hdrTexture}, {texture:prevHdrTexture}, [fw, fh, 1]);
      stats.historyCopies++;
    }
    const eligible = meshletsEnabled && meshletPass && device.features?.has("indirect-first-instance")
      && typeof flintSelectMeshlets==="function"
      ? flintSelectMeshlets(opaqueDraws, geometry, clipPlanes, meshletCandidates, options.meshletBudget ?? 64) : [];
    // Shade occluders once, in submission order. Only their actual depth
    // can remove later work. No second rasterization, bias, history or
    // changes to the strict-less depth test, even after a camera cut.
    const forceZ=options.hierarchicalZ===true;
    let split=0;
    if(options.hierarchicalZ!==false && meshletsEnabled && meshletPass &&
       device.features?.has("indirect-first-instance") && typeof flintOcclusionRanges==="function" &&
       frameScratch[104]<=0.5 && opaqueDraws.length>1 && (forceZ||opaqueDraws.length>=32) &&
       !customShaders.get(-1)?.hasCustom){
      let indices=0;
      for(const it of opaqueDraws){
        if((it.draw.customShaderId??-1)>=0||!it.gpuMesh.opaqueVertices||
           (it.maps[0]&&!gpuTextures.get(it.maps[0])?.opaque)||
           matScratch[it.matSlot*floatsPerMat+3]!==1)break;
        if(++split>=Math.floor(opaqueDraws.length/2))break;
      }
      if(split){
        const later=opaqueDraws.slice(split);
        for(const it of later)indices+=it.gpuMesh.indexCount*it.instanceCount;
        if((!forceZ && indices<300000)||!flintOcclusionRanges(later,eligible,forceZ))split=0;
      }
    }
    const clusters = meshletPass?.prepare(encoder,eligible,meshletTransfers);
    if(!clusters)split=0;
    stats.depthPrefix=split;
    stats.hierarchicalZ=false;
    stats.specializedDraws=stats.earlyDraws=0;
    stats.meshletsEnabled=meshletsEnabled;
    stats.automaticClusterDraws=eligible.filter(it=>it.gpuMesh.automaticMeshlets).length;
    stats.indirectMeshlets = clusters?.count || 0;

    // Pass -1: Wired WebGPU Compute Engine workloads (`sketch_webgpu_compute.js`: foliage / 64K particles / skinning)
    let dispatchedFoliage = null;
    let dispatchedParticles = null;
    let dispatchedSkinning = null;
    const grid = computeWorkload.surface?.grid;
    if (computeEngine && grid) {
      grid.encode(encoder, computeWorkload.surface);
      stats.computeDispatches += 2;
    }
    if (computeEngine) {
      if (computeWorkload.foliage && typeof computeEngine.dispatchFoliage === "function") {
        dispatchedFoliage = computeEngine.dispatchFoliage(encoder, {
          time,
          camX: cx,
          camY: cy,
          camZ: cz,
          ...computeWorkload.foliage,
        });
        stats.computeDispatches += 1;
      }
      if (computeWorkload.particles && typeof computeEngine.dispatchParticles64K === "function") {
        dispatchedParticles = computeEngine.dispatchParticles64K(encoder, {
          time,
          ...(grid ? {groundY: -1e20} : {}),
          ...computeWorkload.particles,
        });
        if (grid && dispatchedParticles.count) {
          grid.collideParticles(encoder, dispatchedParticles.buffer, dispatchedParticles.count);
          stats.computeDispatches += 1;
        }
        stats.computeDispatches += 1;
      }
      if (computeWorkload.skinning && typeof computeEngine.dispatchSkinning === "function") {
        dispatchedSkinning = computeEngine.dispatchSkinning(encoder, {time, ...computeWorkload.skinning});
        if (computeWorkload.skinning.clip) stats.computeDispatches += 1;
        stats.computeDispatches += 1;
      }
      if (computeDrawBgEngine !== computeEngine && typeof computeEngine.getGpuBuffers === "function" && typeof device.createBindGroup === "function") {
        const cBufs = computeEngine.getGpuBuffers();
        computeDrawBgEngine = computeEngine;
        foliageDrawBg = (foliageDrawPipeline && cBufs.foliageVisBuf && typeof foliageDrawPipeline.getBindGroupLayout === "function")
          ? device.createBindGroup({
            layout: foliageDrawPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: frameBuffer } },
              { binding: 1, resource: { buffer: cBufs.foliageVisBuf } },
            ],
          })
          : null;
        particlesDrawBg = (particlesDrawPipeline && cBufs.particleBuf && typeof particlesDrawPipeline.getBindGroupLayout === "function")
          ? device.createBindGroup({
            layout: particlesDrawPipeline.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: frameBuffer } },
              { binding: 1, resource: { buffer: cBufs.particleBuf } },
            ],
          })
          : null;
        skinnedDrawBg = (skinnedDrawPipeline && typeof skinnedDrawPipeline.getBindGroupLayout === "function")
          ? device.createBindGroup({
            layout: skinnedDrawPipeline.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: frameBuffer } }],
          })
          : null;
      }
    }

    function encodeSurfaceDrawList(pass, list, fbg, useTransparent = false, indirect = false) {
      const pipeTable = useTransparent ? transparentPipelines : pipelines;
      const defaultPipe = pipeTable.get(-1) || pipelines.get(-1);
      const mainOpaque=!useTransparent && fbg===frameBindGroup;
      function pipelineFor(item){
        const id=item.draw.customShaderId??-1;
        if(id>=0)return pipeTable.get(id)||pipelines.get(id)||defaultPipe;
        if(!mainOpaque)return defaultPipe;
        const early=options.earlyDepth!==false;
        const plain=options.specialize!==false && !item.detailMap &&
          !(item.maps[0]||item.maps[1]||item.maps[2]||item.maps[3]);
        if(early && options.fastShading!==false){
          const off=item.matSlot*floatsPerMat;
          const fast=plain?fastPlainPipeline:fastMappedPipeline;
          if(fast && matScratch[off+10]===0 && matScratch[off+11]===0 &&
             matScratch[off+16]===0 && matScratch[off+17]===0 && matScratch[off+18]===0)return fast;
        }
        if(plain){
          const variant=early?plainPipeline:plainClipPipeline;
          if(variant)return variant;
        }
        return early&&earlyPipeline?earlyPipeline:defaultPipe;
      }
      let activePipe = null;
      let calls = 0;
      let tris = 0;
      let instBatches = 0;
      let instDraws = 0;
      for (let i = 0; i < list.length; ) {
        const item = list[i];
        const customId = item.draw.customShaderId ?? -1;
        const pipe = pipelineFor(item);
        if (!pipe) { i++; continue; }
        let batchCount = 1;
        let drawInstances = item.isInstancedBatch ? (item.instanceCount || 1) : 1;
        const mOffA = item.matSlot * floatsPerMat;
        while (!useTransparent && !item.isInstancedBatch && i + batchCount < list.length) {
          const nxt = list[i + batchCount];
          if (nxt.isInstancedBatch || nxt.slot !== item.slot + batchCount) break;
          if (indirect && (item.clusterStart !== undefined || nxt.clusterStart !== undefined)) break;
          const nPipe = pipelineFor(nxt);
          if (
            nPipe !== pipe ||
            nxt.gpuMesh !== item.gpuMesh ||
            (nxt.maps[0] || 0) !== (item.maps[0] || 0) ||
            (nxt.maps[1] || 0) !== (item.maps[1] || 0) ||
            (nxt.maps[2] || 0) !== (item.maps[2] || 0) ||
            (nxt.maps[3] || 0) !== (item.maps[3] || 0) ||
            (nxt.detailMap || 0) !== (item.detailMap || 0)
          ) {
            break;
          }
          const mOffB = nxt.matSlot * floatsPerMat;
          let sameMat = true;
          for (let k = 0; k < 28; k++) {
            if (matScratch[mOffA + k] !== matScratch[mOffB + k]) { sameMat = false; break; }
          }
          if (!sameMat) break;
          batchCount++;
          drawInstances = batchCount;
        }
        const fast=pipe===fastPlainPipeline||pipe===fastMappedPipeline;
        if(fast)stats.fastDraws++;
        if(pipe===plainPipeline||pipe===plainClipPipeline||pipe===fastPlainPipeline)stats.specializedDraws++;
        if(fast||pipe===plainPipeline||pipe===earlyPipeline)stats.earlyDraws++;
        if (pipe !== activePipe) {
          pass.setPipeline(pipe);
          if (fbg) pass.setBindGroup(0, fbg);
          activePipe = pipe;
        }
        const matBg = item.group ||= getMaterialBindGroup(
          item.a || 0, item.n || 0, item.o || 0, customId, item.detailMap || 0);
        if (matBg) {
          if (hasDynamicMaterialOffset) {
            pass.setBindGroup(1, matBg, item.offsets);
          } else {
            pass.setBindGroup(1, matBg);
          }
        }
        pass.setVertexBuffer(0, item.gpuMesh.vertexBuffer);
        if (item.gpuMesh.indexBuffer && item.gpuMesh.indexCount > 0) {
          pass.setIndexBuffer(item.gpuMesh.indexBuffer, item.gpuMesh.indexFormat);
          if (indirect && item.clusterStart !== undefined) {
            const n = (item.occlusionBox||item.gpuMesh.meshlets).length / 8;
            for (let k=0;k<n;k++) pass.drawIndexedIndirect(clusters.commands,(item.clusterStart+k)*20);
            calls += n-1;
          } else pass.drawIndexed(item.gpuMesh.indexCount, drawInstances, 0, 0, item.slot);
          tris += Math.floor(item.gpuMesh.indexCount / 3) * drawInstances;
        } else {
          pass.draw(item.gpuMesh.vertexCount, drawInstances, 0, item.slot);
          tris += Math.floor(item.gpuMesh.vertexCount / 3) * drawInstances;
        }
        if (item.isInstancedBatch || drawInstances > 1) {
          instBatches++;
          instDraws += drawInstances;
        }
        calls++;
        i += batchCount;
      }
      return { calls, tris, instBatches, instDraws };
    }

    // Pass 0: Forward+ Light Clustering compute pass
    if (lightCount > 0 && clusterPipeline && clusterBindGroup) {
      const vp = frameScratch;
      const sxV = Math.hypot(vp[0], vp[4], vp[8]);
      const syV = Math.hypot(vp[1], vp[5], vp[9]);
      const sfV = Math.hypot(vp[3], vp[7], vp[11]);
      const szV = Math.hypot(vp[2], vp[6], vp[10]);
      const isPersp = sfV > 1e-5;
      const rxV = sxV > 1e-6 ? vp[0] / sxV : 1, ryV = sxV > 1e-6 ? vp[4] / sxV : 0, rzV = sxV > 1e-6 ? vp[8] / sxV : 0;
      const dotR = sxV > 1e-6 ? vp[12] / sxV : -(rxV * cx + ryV * cy + rzV * cz);
      const uxV = syV > 1e-6 ? vp[1] / syV : 0, uyV = syV > 1e-6 ? vp[5] / syV : 1, uzV = syV > 1e-6 ? vp[9] / syV : 0;
      const dotU = syV > 1e-6 ? vp[13] / syV : -(uxV * cx + uyV * cy + uzV * cz);
      let fxV, fyV, fzV, dotF;
      if (isPersp) {
        fxV = vp[3] / sfV; fyV = vp[7] / sfV; fzV = vp[11] / sfV;
        dotF = vp[15] / sfV;
      } else if (szV > 1e-6) {
        fxV = vp[2] / szV; fyV = vp[6] / szV; fzV = vp[10] / szV;
        dotF = vp[14] / szV;
      } else {
        fxV = 0; fyV = 0; fzV = 1;
        dotF = -cz;
      }
      const tanHalfFov = syV > 1e-4 ? 1.0 / syV : 0.52;
      const aspectRatio = (sxV > 1e-4 && syV > 1e-4) ? (syV / sxV) : (fw / fh);
      let nearP = 0.01;
      let farP = 1000.0;
      if (isPersp) {
        const zA = (vp[2] * fxV + vp[6] * fyV + vp[10] * fzV) / sfV;
        const zB = (vp[14] / sfV) - dotF * zA;
        if (zA > 1.000001 && zB < -1e-5) {
          const estNear = -zB / zA;
          const estFar = -zB / (zA - 1.0);
          if (Number.isFinite(estNear) && estNear >= 0.001 && estNear <= 10.0) nearP = estNear;
          if (Number.isFinite(estFar) && estFar > nearP + 1.0 && estFar <= 50000.0) farP = estFar;
        }
      }
      clusterScratch[0] = 16; clusterScratch[1] = 9; clusterScratch[2] = 24; clusterScratch[3] = lightCount;
      clusterFloatView[4] = nearP; clusterFloatView[5] = farP; clusterFloatView[6] = tanHalfFov; clusterFloatView[7] = aspectRatio;
      // Column-major world-to-view mat4x4 (+X right, +Y up, +Z forward); view[0].w flags ortho mode
      clusterFloatView[8]  = rxV;  clusterFloatView[9]  = uxV;  clusterFloatView[10] = fxV;  clusterFloatView[11] = isPersp ? 0.0 : 1.0;
      clusterFloatView[12] = ryV;  clusterFloatView[13] = uyV;  clusterFloatView[14] = fyV;  clusterFloatView[15] = 0.0;
      clusterFloatView[16] = rzV;  clusterFloatView[17] = uzV;  clusterFloatView[18] = fzV;  clusterFloatView[19] = 0.0;
      clusterFloatView[20] = dotR; clusterFloatView[21] = dotU; clusterFloatView[22] = dotF; clusterFloatView[23] = 1.0;
      uploadWords(clusterParamsBuffer, 0, clusterScratch, 24);
      const cPass = encoder.beginComputePass({label:"lights"});
      cPass.setPipeline(clusterPipeline);
      cPass.setBindGroup(0, clusterBindGroup);
      cPass.dispatchWorkgroups(4, 3, 6);
      cPass.end();
    }

    function depthDraws(pass,cache,pipeline,casters){
      const limit=casters.length;
      const sPass = cache.begin(pass,limit);
      sPass.setPipeline(pipeline);
      sPass.setBindGroup(0, shadowBindGroup);
      for (let i = 0; i < limit; ) {
        const first = casters[i];
        let count = 1;
        let instCount = first.isInstancedBatch ? (first.instanceCount || 1) : 1;
        if (!first.isInstancedBatch) {
          while (
            i + count < limit &&
            !casters[i + count].isInstancedBatch &&
            casters[i + count].gpuMesh === first.gpuMesh &&
            casters[i + count].slot === first.slot + count
          ) {
            count++;
          }
          instCount = count;
        }
        sPass.setVertexBuffer(0, first.gpuMesh.vertexBuffer);
        if (first.gpuMesh.indexBuffer && first.gpuMesh.indexCount > 0) {
          sPass.setIndexBuffer(first.gpuMesh.shadowIndexBuffer || first.gpuMesh.indexBuffer, first.gpuMesh.indexFormat);
          sPass.drawIndexed(first.gpuMesh.indexCount, instCount, 0, 0, first.slot);
        } else {
          sPass.draw(first.gpuMesh.vertexCount, instCount, 0, first.slot);
        }
        i += count;
      }
      cache.finish(sPass);
    }

    // Reuse only the actual light-space map. A change in caster membership,
    // geometry or light-space projection invalidates it, including an empty scene.
    const hasShadow=shadowPipeline && shadowView && frameBindGroup;
    const casters=hasShadow && options.shadowCulling!==false
      ? visibleIn(opaqueDraws,frameScratch,16) : opaqueDraws;
    stats.shadowCulled+=opaqueDraws.length-casters.length;
    const reuseShadow=hasShadow && sameShadow(casters);
    if(reuseShadow)stats.shadowHits++;
    else if(hasShadow && (opaqueDraws.length || stats.shadowRenders)){
      const shadow=encoder.beginRenderPass({label:"shadow",colorAttachments:[],
        depthStencilAttachment:{view:shadowView,depthLoadOp:"clear",depthStoreOp:"store",depthClearValue:1}});
      if(casters.length)depthDraws(shadow,shadowBundles,shadowPipeline,casters);
      shadow.end();
      stats.shadowRenders++;
    }

    // Pass 0.6: Planar Water Reflection Pass (mirrored camera above waterLevelY + oblique clip)
    if (waterEnabled && waterReflView && waterReflDepthView && frameReflBindGroup) {
      frameReflScratch.set(frameScratch);
      const h2 = 2.0 * waterLevelY;
      // Column-major viewProj * reflectY(waterLevelY): col 1 = -col 1, col 3 = col 3 + 2H * col 1
      frameReflScratch[4] = -frameScratch[4]; frameReflScratch[5] = -frameScratch[5];
      frameReflScratch[6] = -frameScratch[6]; frameReflScratch[7] = -frameScratch[7];
      frameReflScratch[12] = frameScratch[12] + h2 * frameScratch[4];
      frameReflScratch[13] = frameScratch[13] + h2 * frameScratch[5];
      frameReflScratch[14] = frameScratch[14] + h2 * frameScratch[6];
      frameReflScratch[15] = frameScratch[15] + h2 * frameScratch[7];
      frameReflScratch[33] = h2 - cy;
      frameReflScratch[56] = 1.0;
      frameReflScratch[57] = waterLevelY - 0.02;
      frameReflScratch[58] = 0.0;
      frameReflScratch[59] = 0.0;
      uploadWords(frameReflBuffer, 0, frameReflScratch, 108);
      const reflPass = encoder.beginRenderPass({label:"reflection",
        colorAttachments: [
          {
            view: waterReflView,
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: skyBot[0], g: skyBot[1], b: skyBot[2], a: 1.0 },
          },
        ],
        depthStencilAttachment: {
          view: waterReflDepthView,
          depthLoadOp: "clear",
          depthStoreOp: "store",
          depthClearValue: 1.0,
        },
      });
      if (skyPipeline) {
        reflPass.setPipeline(skyPipeline);
        reflPass.setBindGroup(0, frameReflBindGroup);
        reflPass.draw(3, 1, 0, 0);
      }
      const reflected=options.reflectionCulling!==false?visibleIn(opaqueDraws,frameReflScratch,0):opaqueDraws;
      const glass=options.reflectionCulling!==false?visibleIn(transparentDraws,frameReflScratch,0):transparentDraws;
      stats.reflectionCulled+=opaqueDraws.length+transparentDraws.length-reflected.length-glass.length;
      encodeSurfaceDrawList(reflPass, reflected, frameReflBindGroup, false);
      if (glass.length) encodeSurfaceDrawList(reflPass, glass, frameReflBindGroup, true);
      reflPass.end();
    }

    // Pass 1: HDR Sky + Main PBR / Custom `emit_wgsl()` Render Pass (opaque first, then back-to-front transparent)
    let drawCalls = 0;
    let triangles = 0;
    let instancedBatches = 0;
    let instancedDraws = 0;
    if (hdrView && depthView) {
      let mainPass = encoder.beginRenderPass({label:split?"opaquePrefix":"main",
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
      if (skyPipeline && frameBindGroup) {
        mainPass.setPipeline(skyPipeline);
        mainPass.setBindGroup(0, frameBindGroup);
        mainPass.draw(3, 1, 0, 0);
      }
      function opaqueSection(items,cache){
        const pass=cache.begin(mainPass,items.length);
        const res=encodeSurfaceDrawList(pass,items,frameBindGroup,false,Boolean(clusters));
        cache.finish(pass);
        drawCalls+=res.calls;
        triangles+=res.tris;
        instancedBatches+=res.instBatches;
        instancedDraws+=res.instDraws;
      }
      if(split){
        opaqueSection(opaqueDraws.slice(0,split),prefixBundles);
        mainPass.end();
        stats.prefixFrames++;
        stats.hierarchicalZ=meshletPass.occlude(encoder,depthView,fw,fh);
        if(stats.hierarchicalZ)stats.hierarchyFrames++;
        mainPass=encoder.beginRenderPass({label:"main",
          colorAttachments:[{view:hdrView,loadOp:"load",storeOp:"store"}],
          depthStencilAttachment:{view:depthView,depthLoadOp:"load",depthStoreOp:"store"}});
      }
      opaqueSection(split?opaqueDraws.slice(split):opaqueDraws,mainBundles);
      if (transparentDraws.length > 0) {
        const transRes = encodeSurfaceDrawList(mainPass, transparentDraws, frameBindGroup, true);
        drawCalls += transRes.calls;
        triangles += transRes.tris;
        instancedBatches += transRes.instBatches;
        instancedDraws += transRes.instDraws;
      }
      if (waterEnabled && !waterPipeline) {
        const wFallbackRes = encodeSurfaceDrawList(mainPass, waterDraws, frameBindGroup, true);
        drawCalls += wFallbackRes.calls;
        triangles += wFallbackRes.tris;
        instancedBatches += wFallbackRes.instBatches;
        instancedDraws += wFallbackRes.instDraws;
      }
      // Live Compute-Output Draws inside HDR main pass (`foliageIndirectBuf`, `skinOutBuf`, `particleBuf`)
      if (computeEngine && typeof computeEngine.getGpuBuffers === "function") {
        const cBufs = computeEngine.getGpuBuffers();
        if (dispatchedFoliage && foliageDrawPipeline && foliageDrawBg && foliageBladeVbo && foliageBladeIbo && cBufs.foliageIndirectBuf) {
          mainPass.setPipeline(foliageDrawPipeline);
          mainPass.setBindGroup(0, foliageDrawBg);
          mainPass.setVertexBuffer(0, foliageBladeVbo);
          mainPass.setIndexBuffer(foliageBladeIbo, "uint32");
          if (typeof mainPass.drawIndexedIndirect === "function") {
            mainPass.drawIndexedIndirect(cBufs.foliageIndirectBuf, 0);
          } else {
            mainPass.drawIndexed(15, dispatchedFoliage.instanceCount || 1, 0, 0, 0);
          }
          drawCalls++;
          stats.computeDraws += 1;
        }
        if (grid && skinnedDrawPipeline && skinnedDrawBg) {
          mainPass.setPipeline(skinnedDrawPipeline);
          mainPass.setBindGroup(0, skinnedDrawBg);
          mainPass.setIndexBuffer(grid.indices, "uint32");
          for (const layer of [1, 2]) {
            if (layer === 2 && computeWorkload.surface.drawWater === false) continue;
            mainPass.setVertexBuffer(0, layer === 1 ? grid.terrain : grid.water);
            mainPass.drawIndexed(grid.indexCount, 1, 0, 0, layer);
            triangles += grid.indexCount / 3;
            drawCalls++;
            stats.computeDraws++;
          }
        }
        if (dispatchedSkinning && skinnedDrawPipeline && skinnedDrawBg && cBufs.skinOutBuf && dispatchedSkinning.vertexCount > 0) {
          mainPass.setPipeline(skinnedDrawPipeline);
          mainPass.setBindGroup(0, skinnedDrawBg);
          mainPass.setVertexBuffer(0, cBufs.skinOutBuf);
          const skinIdxBuf = computeWorkload.skinning?.indexBuffer || null;
          const skinIdxCount = computeWorkload.skinning?.indexCount || 0;
          if (skinIdxBuf && skinIdxCount > 0) {
            mainPass.setIndexBuffer(skinIdxBuf, "uint32");
            mainPass.drawIndexed(skinIdxCount, 1, 0, 0, 0);
            triangles += Math.floor(skinIdxCount / 3);
          } else {
            mainPass.draw(dispatchedSkinning.vertexCount, 1, 0, 0);
            triangles += Math.floor(dispatchedSkinning.vertexCount / 3);
          }
          drawCalls++;
          stats.computeDraws += 1;
        }
        if (dispatchedParticles && particlesDrawPipeline && particlesDrawBg && cBufs.particleBuf && dispatchedParticles.count > 0) {
          mainPass.setPipeline(particlesDrawPipeline);
          mainPass.setBindGroup(0, particlesDrawBg);
          mainPass.draw(6, dispatchedParticles.count, 0, 0);
          drawCalls++;
          triangles += dispatchedParticles.count * 2;
          stats.computeDraws += 1;
        }
      }
      mainPass.end();
    }

    // Pass 1.5: Planar + SSR + Beer-Lambert Depth-Absorption Water Pass
    if (waterEnabled && waterPipeline && waterBindGroup && hdrView && depthView) {
      if (hdrTexture && opaqueHdrTexture) {
        encoder.copyTextureToTexture?.(
          { texture: hdrTexture },
          { texture: opaqueHdrTexture },
          [fw, fh, 1],
        );
      }
      if (depthTexture && opaqueDepthTexture) {
        encoder.copyTextureToTexture?.(
          { texture: depthTexture },
          { texture: opaqueDepthTexture },
          [fw, fh, 1],
        );
      }
      _invertMat4(frameScratch, waterScratch);
      const absorp = lookdevState?.waterAbsorption || [0.42, 0.14, 0.09];
      waterScratch[16] = absorp[0] ?? 0.42;
      waterScratch[17] = absorp[1] ?? 0.14;
      waterScratch[18] = absorp[2] ?? 0.09;
      waterScratch[19] = waterLevelY;
      waterScratch[20] = lookdevState?.waterWaveScale ?? 1.0;
      waterScratch[21] = time;
      waterScratch[22] = lookdevState?.waterFoamStrength ?? 0.85;
      waterScratch[23] = frameReflBindGroup ? 1.0 : 0.0;
      waterScratch[24] = fw;
      waterScratch[25] = fh;
      waterScratch[26] = 0.0;
      waterScratch[27] = 0.0;
      uploadWords(waterUniformBuffer, 0, waterScratch, 28);

      const waterPass = encoder.beginRenderPass({label:"water",
        colorAttachments: [{ view: hdrView, loadOp: "load", storeOp: "store" }],
        depthStencilAttachment: {
          view: depthView,
          depthLoadOp: "load",
          depthStoreOp: "store",
        },
      });
      waterPass.setPipeline(waterPipeline);
      if (frameBindGroup) waterPass.setBindGroup(0, frameBindGroup);
      waterPass.setBindGroup(1, waterBindGroup);
      for (let wi = 0; wi < waterDraws.length; wi++) {
        const wItem = waterDraws[wi];
        waterPass.setVertexBuffer(0, wItem.gpuMesh.vertexBuffer);
        if (wItem.gpuMesh.indexBuffer && wItem.gpuMesh.indexCount > 0) {
          waterPass.setIndexBuffer(wItem.gpuMesh.indexBuffer, wItem.gpuMesh.indexFormat);
          waterPass.drawIndexed(wItem.gpuMesh.indexCount, 1, 0, 0, wItem.slot);
          triangles += Math.floor(wItem.gpuMesh.indexCount / 3);
        } else {
          waterPass.draw(wItem.gpuMesh.vertexCount, 1, 0, wItem.slot);
          triangles += Math.floor(wItem.gpuMesh.vertexCount / 3);
        }
        drawCalls++;
      }
      waterPass.end();
    }

    // Pass 1.6: Native Depth-Sorted 3D Gaussian Splatting (`3DGS`) into HDR + Depth
    if ((splatVisibleCount > 0 || splatTotalCount > 0) && splatPipeline && hdrView && depthView) {
      const effAspect = Number.isFinite(aspect) && aspect > 0 ? aspect : (fw / Math.max(1, fh));
      const effTan = Number.isFinite(tanHalfFov) && tanHalfFov > 0 ? tanHalfFov : 0.520567;
      const effHalfH = Number.isFinite(halfHeight) && halfHeight > 0 ? halfHeight : 0.0;
      let spRgt = right;
      let spUp = up;
      let spFwd = forward;
      if (!spRgt || !spUp || !spFwd) {
        const rRaw = [frameScratch[0], frameScratch[4], frameScratch[8]];
        const uRaw = [frameScratch[1], frameScratch[5], frameScratch[9]];
        const fRaw = [frameScratch[3], frameScratch[7], frameScratch[11]];
        const rl = Math.hypot(rRaw[0], rRaw[1], rRaw[2]) || 1;
        const ul = Math.hypot(uRaw[0], uRaw[1], uRaw[2]) || 1;
        const fl = Math.hypot(fRaw[0], fRaw[1], fRaw[2]) || 1;
        spRgt = [rRaw[0] / rl, rRaw[1] / rl, rRaw[2] / rl];
        spUp = [uRaw[0] / ul, uRaw[1] / ul, uRaw[2] / ul];
        spFwd = [fRaw[0] / fl, fRaw[1] / fl, fRaw[2] / fl];
      }
      // Dispatch GPU depth-key + bitonic sort before drawing splats when computeEngine is active
      if (splatTotalCount > 1 && computeEngine && typeof computeEngine.dispatchSplatSort === "function") {
        let paddedSplatN = 1;
        while (paddedSplatN < splatTotalCount) paddedSplatN <<= 1;
        const needIdxBytes = Math.max(64, paddedSplatN * 4);
        if (needIdxBytes > splatIndexByteCap) {
          splatIndexBuffer?.destroy?.();
          splatIndexByteCap = Math.max(needIdxBytes, splatIndexByteCap * 2);
          splatIndexBuffer = device.createBuffer({
            size: splatIndexByteCap,
            usage: BUF_STORAGE | BUF_COPY_DST,
          });
          splatBindGroupDirty = true;
        }
        const sortRes = computeEngine.dispatchSplatSort(encoder, {
          groupSplatSort: options.groupSplatSort,
          stageWords: viewBatch ? stageWords : null,
          count: splatTotalCount,
          eye: [cx, cy, cz],
          forward: spFwd,
          vec4Stride: splatVec4Stride,
          splatDataBuffer,
          splatIndexBuffer,
        });
        if (sortRes && sortRes.passes > 0) {
          stats.sortPasses += sortRes.computePasses ?? sortRes.passes;
          stats.sortDispatches += sortRes.passes;
          if (splatVisibleCount <= 0) splatVisibleCount = splatTotalCount;
          stats.splatGpuSorts = (stats.splatGpuSorts || 0) + 1;
        }
      }
      const spBg = splatVisibleCount > 0 ? _ensureSplatBindGroup() : null;
      if (spBg) {
        for (let k = 0; k < 16; k++) splatUniformScratch[k] = frameScratch[k];
        splatUniformScratch[16] = cx; splatUniformScratch[17] = cy; splatUniformScratch[18] = cz; splatUniformScratch[19] = effTan;
        splatUniformScratch[20] = spFwd[0]; splatUniformScratch[21] = spFwd[1]; splatUniformScratch[22] = spFwd[2]; splatUniformScratch[23] = effAspect;
        splatUniformScratch[24] = spRgt[0]; splatUniformScratch[25] = spRgt[1]; splatUniformScratch[26] = spRgt[2]; splatUniformScratch[27] = effHalfH;
        splatUniformScratch[28] = spUp[0]; splatUniformScratch[29] = spUp[1]; splatUniformScratch[30] = spUp[2]; splatUniformScratch[31] = 0.01;
        splatUniformScratch[32] = fw; splatUniformScratch[33] = fh; splatUniformScratch[34] = splatMaxShDeg; splatUniformScratch[35] = splatVec4Stride;
        uploadWords(splatUniformBuffer, 0, splatUniformScratch, 36);

        const splatPass = encoder.beginRenderPass({label:"splats",
          colorAttachments: [{ view: hdrView, loadOp: "load", storeOp: "store" }],
          depthStencilAttachment: {
            view: depthView,
            depthLoadOp: "load",
            depthStoreOp: "store",
          },
        });
        splatPass.setPipeline(splatPipeline);
        splatPass.setBindGroup(0, spBg);
        splatPass.draw(6, splatVisibleCount, 0, 0);
        splatPass.end();
        drawCalls++;
      }
    }

    // Pass 1.8: Executable `ImageEffect` Ping-Pong Post-FX Passes
    let activeHdrTex = hdrTexture;
    let activeHdrView = hdrView;
    if (
      imageEffectEntries.length > 0 &&
      lookdevState?.imageEffectsEnabled !== false &&
      postPingViews.length >= 2
    ) {
      fxScratch[0] = time;
      fxScratch[1] = frameDt;
      fxScratch[2] = fw;
      fxScratch[3] = fh;
      uploadWords(fxUniformBuffer, 0, fxScratch, 4);
      let pingIdx = 0;
      for (let fi = 0; fi < imageEffectEntries.length; fi++) {
        const fx = imageEffectEntries[fi];
        const dstIdx = pingIdx;
        pingIdx = 1 - pingIdx;
        const dstTex = postPingTextures[dstIdx];
        const dstView = postPingViews[dstIdx];
        const fxBg = _getFxBindGroup(fx, activeHdrView, prevHdrView || activeHdrView);
        if (!dstView || !fxBg) continue;
        const fxPass = encoder.beginRenderPass({label:"effect",
          colorAttachments: [
            {
              view: dstView,
              loadOp: "clear",
              storeOp: "store",
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
            },
          ],
        });
        fxPass.setPipeline(fx.pipeline);
        fxPass.setBindGroup(0, fxBg);
        fxPass.draw(3, 1, 0, 0);
        fxPass.end();
        activeHdrTex = dstTex;
        activeHdrView = dstView;
      }
    }

    // Pass 2: 5-Mip HDR Compute Bloom Chain (Downsample 0..4 + Upsample Combine 3..0)
    if (effBloom > 0.001 && bloomPipeline && bloomBindGroups.length > 0) {
      const bThreshold = lookdevState?.bloomThreshold ?? 1.0;
      // Encode all parameter copies before opening the compute pass.
      // A command encoder cannot accept a copy while a pass is open.
      const levels=bloomBindGroups.length;
      const tiled=options.tiledBloom!==false;
      for(let i=0;i<levels+4;i++){
        const up=i>=levels, mip=up?3-(i-levels):i;
        const w=Math.max(1,fw>>(mip+1)), h=Math.max(1,fh>>(mip+1));
        const sw=up?Math.max(1,w>>1):w, sh=up?Math.max(1,h>>1):h;
        bloomScratch[0]=bThreshold;
        bloomScratch[1]=0.5;
        bloomScratch[2]=up?0.85:mip===0?1:0.75;
        bloomScratch[3]=up?2:mip===0?0:1;
        bloomScratch[4]=1/sw;
        bloomScratch[5]=1/sh;
        bloomScratch[6]=mip;
        // Small mips cannot amortize a workgroup barrier. On odd-sized
        // ascents the source texel is not an integral output-pixel offset.
        bloomScratch[7]=tiled && w>=16 && h>=16 ? (up?(w===2*sw&&h===2*sh?2:0):1) : 0;
        if(bloomScratch[7])stats.tiledBloomDispatches++;
        uploadWords(bloomParamsBuffer,i*matAlign,bloomScratch,8);
      }
      const chain=options.groupBloom!==false?encoder.beginComputePass({label:"bloomChain"}):null;
      if(chain){chain.setPipeline(bloomPipeline);stats.bloomPasses++;}
      for(let i=0;i<levels+4;i++){
        const up=i>=levels, mip=up?3-(i-levels):i;
        const bg=up?bloomUpBindGroups[mip]:mip===0?
          (bloomMip0BindGroups.get(activeHdrView)||bloomBindGroups[0]):bloomBindGroups[mip];
        if(!bg)continue;
        const pass=chain||encoder.beginComputePass({label:up?"bloomUp":"bloomDown"});
        if(!chain){pass.setPipeline(bloomPipeline);stats.bloomPasses++;}
        pass.setBindGroup(0,bg);
        pass.dispatchWorkgroups(Math.ceil(Math.max(1,fw>>(mip+1))/8),
                                Math.ceil(Math.max(1,fh>>(mip+1))/8),1);
        stats.bloomDispatches++;
        if(!chain)pass.end();
      }
      chain?.end();
    }

    // Pass 3: AgX + 3D LUT + Stylized Post -> Live Swapchain Canvas Present
    const swapTex = outputTexture || ctx.getCurrentTexture?.();
    const swapView = swapTex?.createView?.();
    const activePostBg = getPostBindGroup(activeHdrView);
    if (swapView && postPipeline && activePostBg) {
      const postPass = encoder.beginRenderPass({label:"post",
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
      postPass.setBindGroup(0, activePostBg);
      postPass.draw(3, 1, 0, 0);
      postPass.end();
    }

    historyInMain = !needHistory;
    if (activeHdrTex && needHistory) {
      stats.historyCopies++;
      encoder.copyTextureToTexture?.(
        { texture: activeHdrTex },
        { texture: prevHdrTexture },
        [fw, fh, 1],
      );
    }

    if (profileFrame) {
      rawEncoder.beginComputePass({timestampWrites:{querySet:profileQueries,endOfPassWriteIndex:1}}).end();
      const queryCount=2+profileFrame.names.length*2;
      rawEncoder.resolveQuerySet(profileQueries,0,queryCount,profileBuffer,0);
      rawEncoder.copyBufferToBuffer(profileBuffer,0,profileRead,0,8*queryCount);
    }
    if(!viewBatch){
      device.queue.submit?.([encoder.finish()]);
      stats.frameSubmissions++;
    }
    shadowValid=Boolean(hasShadow && options.shadowCache!==false && stats.shadowRenders);
    if (options.profile) stats.cpuSubmitMs = performance.now()-cpuStart;
    if (profileFrame) {
      profilePending = true;
      // Readback can finish several draws later. Publish the matching
      // frame number and submission sample together with its GPU time.
      const frame = stats.framesRendered + 1, submitMs = stats.cpuSubmitMs;
      profileRead.mapAsync(GPUMapMode.READ).then(()=>{
        const times = new BigUint64Array(profileRead.getMappedRange());
        const passes=Object.create(null);
        let invalid=0;
        for (let i=0;i<profileFrame.names.length;i++) {
          const name=profileFrame.names[i], elapsed=Number(times[3+2*i]-times[2+2*i]);
          if (elapsed<0) {invalid++;continue;}
          passes[name]=(passes[name]||0)+elapsed/1e6;
        }
        stats.gpuPassMs=Object.freeze(passes);
        stats.gpuPassCount=profileFrame.names.length;
        stats.gpuPassesSkipped=profileFrame.skipped+invalid;
        stats.gpuFrameMs = Number(times[1]-times[0])/1e6;
        stats.profiledFrame = frame;
        stats.profiledSubmitMs = submitMs;
        profileRead.unmap();
      }).catch((err)=>{if(!disposed)console.warn("[Flint WebGPU] GPU timestamp readback failed:", err);}).finally(()=>{profilePending=false;});
    }
    stats.drawCalls = drawCalls;
    stats.triangles = triangles;
    stats.instancedBatches = instancedBatches;
    stats.instancedDraws = instancedDraws;
    // Drop references to external scene objects between frames.
    if(options.persistentDraws!==false){
      for(const item of drawItems)item.draw=item.maps=null;
      drawRecords.length=drawItems.length;
    }else drawRecords.length=0;
    stats.framesRendered += 1;
    return { drawCalls, triangles, instancedBatches, instancedDraws, framesRendered: stats.framesRendered };
  }

  // Only bind the WebGPU swapchain context once ALL pipelines have compiled cleanly,
  // preserving the canvas for seamless WebGL2 fallback on any WebGPU error.
  ctx = canvas?.getContext?.("webgpu") || null;
  if (!ctx) {
    return null;
  }
  ctx.configure({ device, format: preferredFormat, alphaMode: "premultiplied" });
  globalThis.flintWebGPUDevice = device;

  let computeEngine = options.computeEngine || null;
  async function initComputeEngine(computeOpts = {}) {
    if (computeEngine) return computeEngine;
    const factory = typeof globalThis !== "undefined" ? globalThis.createFlintWebGPUComputeEngine : null;
    if (typeof factory === "function") {
      computeEngine = await factory(device, computeOpts);
    }
    return computeEngine;
  }

  function attachComputeEngine(engine) {
    computeEngine = engine || null;
    return computeEngine;
  }

  function setComputeWorkload(cfg = {}) {
    computeWorkload = {
      surface: cfg.surface ?? null,
      foliage: cfg.foliage ?? null,
      particles: cfg.particles ?? null,
      skinning: cfg.skinning ?? null,
    };
  }

  function setEnvironmentProbe(probe) {
    if (!probe || !probe.irradianceSH) {
      iblProbeState.enabled = false;
      iblProbeState.sh.fill(0);
      return;
    }
    const sh = probe.irradianceSH;
    for (let b = 0; b < 9; b++) {
      const src = Array.isArray(sh[b]) ? sh[b] : [sh[b * 3], sh[b * 3 + 1], sh[b * 3 + 2]];
      iblProbeState.sh[b * 4 + 0] = Number(src?.[0]) || 0;
      iblProbeState.sh[b * 4 + 1] = Number(src?.[1]) || 0;
      iblProbeState.sh[b * 4 + 2] = Number(src?.[2]) || 0;
      iblProbeState.sh[b * 4 + 3] = 0.0;
    }
    iblProbeState.strength = Number.isFinite(probe.strength) ? probe.strength : 1.0;
    iblProbeState.enabled = true;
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
      directionalShadows: Boolean(shadowPipeline),
      proceduralSky: Boolean(skyPipeline),
      planarWater: Boolean(waterPipeline),
      imageEffects: imageEffectEntries.length,
      computeParticles: Boolean(particlePipeline),
      splats3D: Boolean(splatPipeline),
      get splatGpuSort() { return hasGpuSplatSort(); },
      iblSh9: true,
      mipmaps2D: true,
      alphaSortedTransparency: true,
      agxOetfParity: true,
      computeEngineAvailable: typeof globalThis !== "undefined" && typeof globalThis.createFlintWebGPUComputeEngine === "function",
      computeDrawsWired: Boolean(foliageDrawPipeline || particlesDrawPipeline || skinnedDrawPipeline),
      lut3D: true,
      stylizedPost: Boolean(postPipeline),
    },
    initComputeEngine,
    attachComputeEngine,
    setComputeWorkload,
    setEnvironmentProbe,
    getComputeEngine: () => computeEngine,
    registerCustomShader,
    registerImageEffect,
    uploadMesh,
    uploadTexture,
    removeTexture(slot) {
      if (slot <= 0) return;
      gpuTextures.get(slot)?.texture?.destroy?.();
      gpuTextures.delete(slot);
      materialBindGroupCache.clear(); bindingEpoch++;
    },
    uploadSplats,
    setSplatOrder,
    hasGpuSplatSort,
    setAudioTelemetry,
    setCustomShaderParams,
    renderViews,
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
    getMeshletVisibility() { return meshletsEnabled && meshletPass ? meshletPass.visibility() : Promise.resolve({visible:0,total:0}); },
    setMeshletsEnabled(value) { meshletsEnabled = Boolean(value); },
    getStats() {
      return { ...stats, width, height, post: { ...postState } };
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      uploadSlots.clear();drawRecords.length=0;
      for(const page of stagingPages)page.buffer.destroy();
      stagingPages.length=0;
      mainBundles.clear();shadowBundles.clear();prefixBundles.clear();shadowMeshes.length=shadowCounts.length=0;
      meshletPass?.destroy();
      profileQueries?.destroy(); profileBuffer?.destroy(); profileRead?.destroy();
      frameBuffer.destroy();
      frameReflBuffer.destroy();
      waterUniformBuffer.destroy();
      fxUniformBuffer.destroy();
      defaultFxParamsBuffer.destroy();
      lightBuffer.destroy();
      transformBuffer.destroy();
      materialBuffer.destroy();
      paramsBuffer.destroy();
      for (const pb of customShaderParamsBuffers.values()) pb?.destroy?.();
      for (const fx of imageEffectEntries) fx.paramsBuffer?.destroy?.();
      audioBuffer.destroy();
      postParamsBuffer.destroy();
      bloomParamsBuffer.destroy();
      clusterParamsBuffer.destroy();
      clusterCountsBuffer.destroy();
      clusterIndicesBuffer.destroy();
      splatUniformBuffer.destroy();
      splatDataBuffer?.destroy?.();
      splatIndexBuffer?.destroy?.();
      hdrTexture?.destroy?.();
      depthTexture?.destroy?.();
      opaqueHdrTexture?.destroy?.();
      opaqueDepthTexture?.destroy?.();
      waterReflTexture?.destroy?.();
      waterReflDepth?.destroy?.();
      prevHdrTexture?.destroy?.();
      for (const pt of postPingTextures) pt?.destroy?.();
      for (const ut of bloomUpTextures) ut?.destroy?.();
      shadowTexture?.destroy?.();
      computeEngine?.dispose?.();
      computeEngine = null;
      foliageBladeVbo?.destroy?.();
      foliageBladeIbo?.destroy?.();
      for (const bt of bloomTextures) bt?.destroy?.();
      for (const m of gpuMeshes.values()) {
        m.vertexBuffer?.destroy?.();
        m.indexBuffer?.destroy?.();
        m.shadowIndexBuffer?.destroy?.();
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
