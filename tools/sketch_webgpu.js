// Flint Engine v5 — Zero-Dependency Forward+ WebGPU Tier-1 Renderer (`tools/sketch_webgpu.js`).
// Consumes pure-Mojo `shader_transpile.mojo:emit_wgsl()` custom shaders directly, provides
// Forward+ clustered lighting, rgba16float HDR 5-mip compute bloom, 32^3 .cube 3D LUT grading,
// stylized crease-ink / Kuwahara post-FX, GPU compute particles, zero-copy WASM transform slab
// upload, and automatic fallback to WebGL2 Tier-0 whenever WebGPU is unavailable or loses device.
// Zero external dependencies; NO SharedArrayBuffer / COOP-COEP headers required.

const FLINT_WEBGPU_CLUSTER_WGSL = /* wgsl */ `
struct FlintClusterParams {
  grid: vec4<u32>,       // (nx, ny, nz, light_count)
  proj_info: vec4<f32>,  // (near, far, z_scale, z_bias)
  view: mat4x4<f32>,     // world-to-view (+X right, +Y up, +Z forward); view[0].w > 0.5 => ortho; view[1].w = tan_half_fov; view[2].w = aspect; view[3].w = inv_sfV
};
@group(0) @binding(0) var<uniform> cluster_params: FlintClusterParams;
// Pre-transformed CPU view-space light bounding spheres: (view_cx, view_cy, view_cz, radius)
@group(0) @binding(1) var<storage, read> light_spheres: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> cluster_masks: array<vec4<u32>>;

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
  let light_count = min(min(cluster_params.grid.w, 128u), arrayLength(&light_spheres));

  // Build view-space AABB enclosing this frustum cluster (WebGPU top-left Y=0 -> NDC Y=+1)
  let near_p = max(0.01, cluster_params.proj_info.x);
  let far_p = max(near_p + 1.0, cluster_params.proj_info.y);
  let z_ratio = far_p / near_p;
  let inv_nz = 1.0 / f32(nz);
  let z0 = near_p * pow(z_ratio, f32(gid.z) * inv_nz);
  let z1 = near_p * pow(z_ratio, f32(gid.z + 1u) * inv_nz);
  let inv_nx = 1.0 / f32(nx);
  let inv_ny = 1.0 / f32(ny);
  let ndc_x0 = f32(gid.x) * inv_nx * 2.0 - 1.0;
  let ndc_x1 = f32(gid.x + 1u) * inv_nx * 2.0 - 1.0;
  let ndc_y0 = 1.0 - f32(gid.y + 1u) * inv_ny * 2.0;
  let ndc_y1 = 1.0 - f32(gid.y) * inv_ny * 2.0;
  let half_h = max(0.001, cluster_params.view[1].w);
  let half_w = half_h * max(0.001, cluster_params.view[2].w);
  let is_ortho = cluster_params.view[0].w > 0.5;
  let s0 = select(z0, 1.0, is_ortho);
  let s1 = select(z1, 1.0, is_ortho);
  let near_min_xy = vec2<f32>(ndc_x0 * half_w, ndc_y0 * half_h) * s0;
  let near_max_xy = vec2<f32>(ndc_x1 * half_w, ndc_y1 * half_h) * s0;
  let far_min_xy = vec2<f32>(ndc_x0 * half_w, ndc_y0 * half_h) * s1;
  let far_max_xy = vec2<f32>(ndc_x1 * half_w, ndc_y1 * half_h) * s1;
  let aabb_min = vec3<f32>(min(near_min_xy, far_min_xy), z0);
  let aabb_max = vec3<f32>(max(near_max_xy, far_max_xy), z1);

  var m0 = 0u;
  var m1 = 0u;
  var m2 = 0u;
  var m3 = 0u;
  for (var i = 0u; i < light_count; i = i + 1u) {
    let sp = light_spheres[i];
    if (sp.w <= 0.0) {
      continue;
    }
    if (sphere_intersects_aabb(sp.xyz, sp.w, aabb_min, aabb_max)) {
      let bit = 1u << (i & 31u);
      let word = i >> 5u;
      if (word == 0u) {
        m0 = m0 | bit;
      } else if (word == 1u) {
        m1 = m1 | bit;
      } else if (word == 2u) {
        m2 = m2 | bit;
      } else {
        m3 = m3 | bit;
      }
    }
  }
  cluster_masks[cluster_id] = vec4<u32>(m0, m1, m2, m3);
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
  let l = frame.sun_dir_int.xyz;
  let ndl = max(dot(n, l), 0.0);
  let lit = v.tint * (0.25 + 0.75 * ndl) * frame.sun_col_exp.rgb;
  return vec4<f32>(lit, 1.0);
}
`;

function _f16Prelude(useF16) {
  return useF16
    ? "enable f16;\nalias half = f16;\nalias half2 = vec2<f16>;\nalias half3 = vec3<f16>;\nalias half4 = vec4<f16>;\n"
    : "alias half = f32;\nalias half2 = vec2<f32>;\nalias half3 = vec3<f32>;\nalias half4 = vec4<f32>;\n";
}

// Graphics-native 4-tap bilinear render-pass bloom targeting rg11b10ufloat (zero compute drains,
// zero bloomUpTextures, hardware additive blending for upsample Mip 3->2->1, Mip 0 fused in fs_post).
function buildBloomGraphicsWGSL(useF16 = false) {
  return /* wgsl */ `${_f16Prelude(useF16)}
struct BloomParams {
  threshold_knee: vec4<f32>, // (threshold, knee, intensity, pass_mode: 0=bright+down, 1=down, 2=upsample)
  texel_size: vec4<f32>,     // (1/src_w, 1/src_h, mip_level, 0)
};
@group(0) @binding(0) var<uniform> bloom: BloomParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_sampler: sampler;

struct BloomVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bloom(@builtin(vertex_index) vid: u32) -> BloomVsOut {
  var p = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(3.0, -1.0),
    vec2<f32>(-1.0, 3.0),
  );
  var out: BloomVsOut;
  out.pos = vec4<f32>(p[vid], 0.0, 1.0);
  out.uv = vec2<f32>(p[vid].x * 0.5 + 0.5, 0.5 - p[vid].y * 0.5);
  return out;
}

@fragment
fn fs_bloom_down(inp: BloomVsOut) -> @location(0) vec4<f32> {
  let half_tx = bloom.texel_size.xy * 0.5;
  var sum = half3(textureSampleLevel(src_tex, src_sampler, inp.uv + vec2<f32>(-half_tx.x, -half_tx.y), 0.0).rgb);
  sum += half3(textureSampleLevel(src_tex, src_sampler, inp.uv + vec2<f32>( half_tx.x, -half_tx.y), 0.0).rgb);
  sum += half3(textureSampleLevel(src_tex, src_sampler, inp.uv + vec2<f32>(-half_tx.x,  half_tx.y), 0.0).rgb);
  sum += half3(textureSampleLevel(src_tex, src_sampler, inp.uv + vec2<f32>( half_tx.x,  half_tx.y), 0.0).rgb);
  sum = sum * half(0.25);
  if (bloom.threshold_knee.w < 0.5) {
    let luma = dot(sum, half3(half(0.2126), half(0.7152), half(0.0722)));
    let thr = half(bloom.threshold_knee.x);
    let knee = half(bloom.threshold_knee.y);
    let soft = clamp(luma - thr + knee, half(0.0), half(2.0) * knee);
    let contrib = max(luma - thr, (soft * soft) / max(half(0.001), half(4.0) * knee));
    sum = sum * (contrib / max(luma, half(0.001)));
  }
  return vec4<f32>(vec3<f32>(max(sum * half(bloom.threshold_knee.z), half3(half(0.0)))), 1.0);
}

@fragment
fn fs_bloom_up(inp: BloomVsOut) -> @location(0) vec4<f32> {
  let half_tx = bloom.texel_size.xy * 0.5;
  var sum = half3(textureSampleLevel(src_tex, src_sampler, inp.uv + vec2<f32>(-half_tx.x, -half_tx.y), 0.0).rgb);
  sum += half3(textureSampleLevel(src_tex, src_sampler, inp.uv + vec2<f32>( half_tx.x, -half_tx.y), 0.0).rgb);
  sum += half3(textureSampleLevel(src_tex, src_sampler, inp.uv + vec2<f32>(-half_tx.x,  half_tx.y), 0.0).rgb);
  sum += half3(textureSampleLevel(src_tex, src_sampler, inp.uv + vec2<f32>( half_tx.x,  half_tx.y), 0.0).rgb);
  sum = sum * half(0.25 * bloom.threshold_knee.z);
  return vec4<f32>(vec3<f32>(max(sum, half3(half(0.0)))), 1.0);
}
`;
}

// Compute bloom fallback (used when rg11b10ufloat-renderable is unavailable):
// Uses exact 49-textureLoad f16 shared-memory tile for 2x upsample (fixing the 144-tap over-fetch bug).
function buildBloomComputeWGSL(useF16 = false) {
  return /* wgsl */ `${_f16Prelude(useF16)}
struct BloomParams {
  threshold_knee: vec4<f32>, // (threshold, knee, intensity, pass_mode: 0=bright+down, 1=down, 2=upsample+add)
  texel_size: vec4<f32>,     // (1/w, 1/h, mip_level, step: 0=direct, 1=down10x10, 2=up7x7_49load)
};
@group(0) @binding(0) var<uniform> bloom: BloomParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var src_sampler: sampler;
@group(0) @binding(3) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var base_mip_tex: texture_2d<f32>;

var<workgroup> tile_down: array<half3, 100>;
var<workgroup> tile_up: array<half3, 49>;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>,
        @builtin(local_invocation_index) lane: u32) {
  let dims = textureDimensions(dst_tex);
  let step = u32(bloom.texel_size.w);
  var sum = half3(half(0.0));
  if (step == 2u) {
    // Exact 7x7 = 49 textureLoad source tile in f16 for 8x8 2x-upsample output block
    let src_dims = vec2<i32>(textureDimensions(src_tex));
    let src_max = max(vec2<i32>(0, 0), src_dims - vec2<i32>(1, 1));
    let src_origin = vec2<i32>((gid.xy - lid.xy) >> vec2<u32>(1u)) - vec2<i32>(1, 1);
    if (lane < 49u) {
      let sp = clamp(src_origin + vec2<i32>(i32(lane % 7u), i32(lane / 7u)), vec2<i32>(0, 0), src_max);
      tile_up[lane] = half3(textureLoad(src_tex, sp, 0).rgb);
    }
    workgroupBarrier();
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let sx = (lid.x >> 1u) + 1u;
    let sy = (lid.y >> 1u) + 1u;
    let even_x = (lid.x & 1u) == 0u;
    let even_y = (lid.y & 1u) == 0u;
    let wx0 = select(half(0.125), half(0.375), even_x);
    let wx1 = half(0.5);
    let wx2 = select(half(0.375), half(0.125), even_x);
    let wy0 = select(half(0.125), half(0.375), even_y);
    let wy1 = half(0.5);
    let wy2 = select(half(0.375), half(0.125), even_y);
    let r0 = (sy - 1u) * 7u + sx;
    let r1 = sy * 7u + sx;
    let r2 = (sy + 1u) * 7u + sx;
    let row0 = tile_up[r0 - 1u] * wx0 + tile_up[r0] * wx1 + tile_up[r0 + 1u] * wx2;
    let row1 = tile_up[r1 - 1u] * wx0 + tile_up[r1] * wx1 + tile_up[r1 + 1u] * wx2;
    let row2 = tile_up[r2 - 1u] * wx0 + tile_up[r2] * wx1 + tile_up[r2 + 1u] * wx2;
    sum = row0 * wy0 + row1 * wy1 + row2 * wy2;
  } else if (step == 1u) {
    let origin = vec2<i32>(gid.xy - lid.xy) - vec2<i32>(1, 1);
    let inv_dims = vec2<f32>(1.0) / vec2<f32>(dims);
    for (var i = lane; i < 100u; i += 64u) {
      let pixel = origin + vec2<i32>(i32(i % 10u), i32(i / 10u));
      let coord = (vec2<f32>(pixel) + vec2<f32>(0.5)) * inv_dims;
      tile_down[i] = half3(textureSampleLevel(src_tex, src_sampler, coord, 0.0).rgb);
    }
    workgroupBarrier();
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let c = (lid.y + 1u) * 10u + lid.x + 1u;
    sum = tile_down[c] * half(0.25)
        + (tile_down[c + 1u] + tile_down[c - 1u] + tile_down[c + 10u] + tile_down[c - 10u]) * half(0.125)
        + (tile_down[c + 11u] + tile_down[c + 9u] + tile_down[c - 9u] + tile_down[c - 11u]) * half(0.0625);
  } else {
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let dx = vec2<f32>(bloom.texel_size.x, 0.0);
    let dy = vec2<f32>(0.0, bloom.texel_size.y);
    sum = half3(textureSampleLevel(src_tex, src_sampler, uv, 0.0).rgb) * half(0.25);
    sum += (half3(textureSampleLevel(src_tex, src_sampler, uv + dx, 0.0).rgb)
          + half3(textureSampleLevel(src_tex, src_sampler, uv - dx, 0.0).rgb)
          + half3(textureSampleLevel(src_tex, src_sampler, uv + dy, 0.0).rgb)
          + half3(textureSampleLevel(src_tex, src_sampler, uv - dy, 0.0).rgb)) * half(0.125);
    sum += (half3(textureSampleLevel(src_tex, src_sampler, uv + dx + dy, 0.0).rgb)
          + half3(textureSampleLevel(src_tex, src_sampler, uv - dx + dy, 0.0).rgb)
          + half3(textureSampleLevel(src_tex, src_sampler, uv + dx - dy, 0.0).rgb)
          + half3(textureSampleLevel(src_tex, src_sampler, uv - dx - dy, 0.0).rgb)) * half(0.0625);
  }
  if (bloom.threshold_knee.w < 0.5) {
    let luma = dot(sum, half3(half(0.2126), half(0.7152), half(0.0722)));
    let thr = half(bloom.threshold_knee.x);
    let knee = half(bloom.threshold_knee.y);
    let soft = clamp(luma - thr + knee, half(0.0), half(2.0) * knee);
    let contrib = max(luma - thr, (soft * soft) / max(half(0.001), half(4.0) * knee));
    sum = sum * (contrib / max(luma, half(0.001)));
  } else if (bloom.threshold_knee.w >= 1.5) {
    let base_col = half3(textureLoad(base_mip_tex, vec2<i32>(gid.xy), 0).rgb);
    sum = base_col + sum * half(bloom.threshold_knee.z);
    textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(vec3<f32>(sum), 1.0));
    return;
  }
  textureStore(dst_tex, vec2<i32>(gid.xy), vec4<f32>(vec3<f32>(sum * half(bloom.threshold_knee.z)), 1.0));
}
`;
}

// 1-Pass Compute SPD Bloom (v37):
// Executes 3 dispatches in ONE `beginComputePass({ label: "bloom" })`:
//   1. `bloomSpdDown` (@workgroup_size(16,16), ceil(w/64) x ceil(h/64) WGs):
//      4 bilinear HDR taps -> Karis/soft-knee threshold -> writes mip0, mip1, mip2 via
//      subgroupShuffleXor + LDS, reduces mip3 & mip4 in LDS, fuses mip4*0.85 into mip3 in-place,
//      and writes mip3 (EXACTLY 4 rgba16float storage textures = 100% Core WebGPU 1.0!).
//   2. `bloomSpdUp` (mip3 -> mip2Up at w/8, mip2Up -> mip1Up at w/4): 4-tap bilinear tent + base mip load.
//   Mip0 + mip1Up*0.85 are fused directly inside `fs_post` / `fs_post_fast` (`BLOOM_FUSED_MIP1 = true`).
function buildBloomSpdDownWGSL(useF16 = false, useSubgroups = false, wide = false) {
  wide = wide && useSubgroups;
  const enableHeader = `${useF16 ? "enable f16;\n" : ""}${useSubgroups ? "enable subgroups;\n" : ""}`;
  const halfAliases = useF16
    ? "alias half = f16;\nalias half2 = vec2<f16>;\nalias half3 = vec3<f16>;\nalias half4 = vec4<f16>;\n"
    : "alias half = f32;\nalias half2 = vec2<f32>;\nalias half3 = vec3<f32>;\nalias half4 = vec4<f32>;\n";
  return /* wgsl */ `${enableHeader}${halfAliases}
struct BloomSpdDownParams {
  threshold_knee: vec4<f32>, // (threshold, knee, inv_4knee, intensity)
  inv_hdr_size: vec4<f32>,   // (1/hdr_w, 1/hdr_h, 0, 0)
};
@group(0) @binding(0) var<uniform> bloom: BloomSpdDownParams;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var clamp_sampler: sampler;
@group(0) @binding(3) var mip0_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var mip1_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(5) var mip2_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(6) var mip3_out: texture_storage_2d<rgba16float, write>;

${useSubgroups ? "" : "var<workgroup> spd_m1: array<half3, 256>;"}
${wide ? "" : "var<workgroup> spd_m2: array<half3, 64>;"}
var<workgroup> spd_m3: array<half3, 16>;
var<workgroup> spd_m4: array<half3, 4>;

fn compact1by1(x_in: u32) -> u32 {
  var x = x_in & 0x55555555u;
  x = (x | (x >> 1u)) & 0x33333333u;
  x = (x | (x >> 2u)) & 0x0f0f0f0fu;
  return x;
}

fn bloom_threshold(c: half3, thr: half, knee: half, inv4k: half) -> half3 {
  let luma = dot(c, half3(half(0.2126), half(0.7152), half(0.0722)));
  let soft = clamp(luma - thr + knee, half(0.0), half(2.0) * knee);
  let contrib = max(luma - thr, (soft * soft) * inv4k);
  return max(c * (contrib / max(luma, half(0.001))), half3(half(0.0)));
}

@compute @workgroup_size(16, 16)
fn bloomSpdDown(
  @builtin(workgroup_id) wg: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) lane: u32,
) {
  let lx = ${useSubgroups ? "compact1by1(lane)" : "lid.x"};
  let ly = ${useSubgroups ? "compact1by1(lane >> 1u)" : "lid.y"};

  let dim0 = textureDimensions(mip0_out);
  let dim1 = textureDimensions(mip1_out);
  let dim2 = textureDimensions(mip2_out);
  let dim3 = textureDimensions(mip3_out);

  let thr = half(bloom.threshold_knee.x);
  let knee = half(bloom.threshold_knee.y);
  let inv4k = half(bloom.threshold_knee.z);
  let inv_hdr = bloom.inv_hdr_size.xy;

  let p0 = wg.xy * 32u + vec2<u32>(lx, ly) * 2u;
  let uv00 = (vec2<f32>(p0 * 2u) + vec2<f32>(1.0, 1.0)) * inv_hdr;
  let dx = vec2<f32>(2.0 * inv_hdr.x, 0.0);
  let dy = vec2<f32>(0.0, 2.0 * inv_hdr.y);

  let c00 = bloom_threshold(half3(textureSampleLevel(hdr_tex, clamp_sampler, uv00, 0.0).rgb), thr, knee, inv4k);
  let c10 = bloom_threshold(half3(textureSampleLevel(hdr_tex, clamp_sampler, uv00 + dx, 0.0).rgb), thr, knee, inv4k);
  let c01 = bloom_threshold(half3(textureSampleLevel(hdr_tex, clamp_sampler, uv00 + dy, 0.0).rgb), thr, knee, inv4k);
  let c11 = bloom_threshold(half3(textureSampleLevel(hdr_tex, clamp_sampler, uv00 + dx + dy, 0.0).rgb), thr, knee, inv4k);

  if (p0.x < dim0.x && p0.y < dim0.y) { textureStore(mip0_out, vec2<i32>(p0), vec4<f32>(vec3<f32>(c00), 1.0)); }
  if (p0.x + 1u < dim0.x && p0.y < dim0.y) { textureStore(mip0_out, vec2<i32>(p0 + vec2<u32>(1u, 0u)), vec4<f32>(vec3<f32>(c10), 1.0)); }
  if (p0.x < dim0.x && p0.y + 1u < dim0.y) { textureStore(mip0_out, vec2<i32>(p0 + vec2<u32>(0u, 1u)), vec4<f32>(vec3<f32>(c01), 1.0)); }
  if (p0.x + 1u < dim0.x && p0.y + 1u < dim0.y) { textureStore(mip0_out, vec2<i32>(p0 + vec2<u32>(1u, 1u)), vec4<f32>(vec3<f32>(c11), 1.0)); }

  // Mip 1 (16x16 per WG)
  let v1 = (c00 + c10 + c01 + c11) * half(0.25 * 0.75);
  let p1 = wg.xy * 16u + vec2<u32>(lx, ly);
  if (p1.x < dim1.x && p1.y < dim1.y) {
    textureStore(mip1_out, vec2<i32>(p1), vec4<f32>(vec3<f32>(v1), 1.0));
  }

  ${useSubgroups ? `
  // Mip 2 (8x8 per WG) via Morton subgroupShuffleXor
  let a2 = v1 + subgroupShuffleXor(v1, 1u);
  let v2 = (a2 + subgroupShuffleXor(a2, 2u)) * half(0.25 * 0.75);
  if ((lane & 3u) == 0u) {
    let qid = lane >> 2u;
    let p2 = wg.xy * 8u + vec2<u32>(compact1by1(qid), compact1by1(qid >> 1u));
    if (p2.x < dim2.x && p2.y < dim2.y) {
      textureStore(mip2_out, vec2<i32>(p2), vec4<f32>(vec3<f32>(v2), 1.0));
    }
${wide ? `
  }
  // One Morton block fits in a subgroup. Leaders have the same four
  // mip-2 operands in the same addition order as the shared-memory path.
  let a3 = v2 + subgroupShuffleXor(v2, 4u);
  let v3 = (a3 + subgroupShuffleXor(a3, 8u)) * half(0.25 * 0.75);
  if ((lane & 15u) == 0u) {
    spd_m3[lane >> 4u] = v3;
  }
  workgroupBarrier();` : `
    spd_m2[qid] = v2;
  }
  workgroupBarrier();

  // Mip 3 (4x4 per WG) held in LDS for in-place Mip 4 upsample fusion
  let s2 = spd_m2[min(lane, 63u)];
  let a3 = s2 + subgroupShuffleXor(s2, 1u);
  let v3 = (a3 + subgroupShuffleXor(a3, 2u)) * half(0.25 * 0.75);
  if (lane < 64u && (lane & 3u) == 0u) {
    spd_m3[lane >> 2u] = v3;
  }
  workgroupBarrier();`}

  // Mip 4 (2x2 per WG) in LDS
  let s3 = spd_m3[min(lane, 15u)];
  let a4 = s3 + subgroupShuffleXor(s3, 1u);
  let v4 = (a4 + subgroupShuffleXor(a4, 2u)) * half(0.25 * 0.75);
  if (lane < 16u && (lane & 3u) == 0u) {
    spd_m4[lane >> 2u] = v4;
  }
  workgroupBarrier();

  // Fuse Mip 4 * 0.85 back into Mip 3 in-place and write mip3_out
  if (lane < 16u) {
    let m3x = compact1by1(lane);
    let m3y = compact1by1(lane >> 1u);
    let qx = m3x >> 1u;
    let qy = m3y >> 1u;
    let ox = 1u - qx;
    let oy = 1u - qy;
    let m4_tent = spd_m4[(qy << 1u) | qx] * half(0.5625)
                + spd_m4[(qy << 1u) | ox] * half(0.1875)
                + spd_m4[(oy << 1u) | qx] * half(0.1875)
                + spd_m4[(oy << 1u) | ox] * half(0.0625);
    let fused = spd_m3[lane] + m4_tent * half(0.85);
    let p3 = wg.xy * 4u + vec2<u32>(m3x, m3y);
    if (p3.x < dim3.x && p3.y < dim3.y) {
      textureStore(mip3_out, vec2<i32>(p3), vec4<f32>(vec3<f32>(fused), 1.0));
    }
  }
  ` : `
  // Core WebGPU 1.0 pure LDS reduction (zero subgroup requirement)
  spd_m1[ly * 16u + lx] = v1;
  workgroupBarrier();

  // Mip 2 (8x8 per WG)
  if (lx < 8u && ly < 8u) {
    let bx = lx * 2u;
    let by = ly * 2u;
    let v2 = (spd_m1[by * 16u + bx] + spd_m1[by * 16u + bx + 1u]
            + spd_m1[(by + 1u) * 16u + bx] + spd_m1[(by + 1u) * 16u + bx + 1u]) * half(0.25 * 0.75);
    let p2 = wg.xy * 8u + vec2<u32>(lx, ly);
    if (p2.x < dim2.x && p2.y < dim2.y) {
      textureStore(mip2_out, vec2<i32>(p2), vec4<f32>(vec3<f32>(v2), 1.0));
    }
    spd_m2[ly * 8u + lx] = v2;
  }
  workgroupBarrier();

  // Mip 3 (4x4 per WG)
  if (lx < 4u && ly < 4u) {
    let bx = lx * 2u;
    let by = ly * 2u;
    let v3 = (spd_m2[by * 8u + bx] + spd_m2[by * 8u + bx + 1u]
            + spd_m2[(by + 1u) * 8u + bx] + spd_m2[(by + 1u) * 8u + bx + 1u]) * half(0.25 * 0.75);
    spd_m3[ly * 4u + lx] = v3;
  }
  workgroupBarrier();

  // Mip 4 (2x2 per WG)
  if (lx < 2u && ly < 2u) {
    let bx = lx * 2u;
    let by = ly * 2u;
    let v4 = (spd_m3[by * 4u + bx] + spd_m3[by * 4u + bx + 1u]
            + spd_m3[(by + 1u) * 4u + bx] + spd_m3[(by + 1u) * 4u + bx + 1u]) * half(0.25 * 0.75);
    spd_m4[ly * 2u + lx] = v4;
  }
  workgroupBarrier();

  // Fuse Mip 4 * 0.85 back into Mip 3 in-place and write mip3_out
  if (lx < 4u && ly < 4u) {
    let qx = lx >> 1u;
    let qy = ly >> 1u;
    let ox = 1u - qx;
    let oy = 1u - qy;
    let m4_tent = spd_m4[(qy << 1u) | qx] * half(0.5625)
                + spd_m4[(qy << 1u) | ox] * half(0.1875)
                + spd_m4[(oy << 1u) | qx] * half(0.1875)
                + spd_m4[(oy << 1u) | ox] * half(0.0625);
    let fused = spd_m3[ly * 4u + lx] + m4_tent * half(0.85);
    let p3 = wg.xy * 4u + vec2<u32>(lx, ly);
    if (p3.x < dim3.x && p3.y < dim3.y) {
      textureStore(mip3_out, vec2<i32>(p3), vec4<f32>(vec3<f32>(fused), 1.0));
    }
  }
  `}
}
`;
}

function buildBloomSpdUpWGSL(useF16 = false) {
  return /* wgsl */ `${_f16Prelude(useF16)}
struct BloomSpdUpParams {
  inv_sizes: vec4<f32>, // (1/dst_w, 1/dst_h, 0.5/src_w, 0.5/src_h)
  weights: vec4<f32>,   // (up_weight, 0, 0, 0)
};
@group(0) @binding(0) var<uniform> params: BloomSpdUpParams;
@group(0) @binding(1) var src_coarse: texture_2d<f32>;
@group(0) @binding(2) var clamp_sampler: sampler;
@group(0) @binding(3) var base_fine: texture_2d<f32>;
@group(0) @binding(4) var dst_up: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn bloomSpdUp(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(dst_up);
  if (gid.x >= dims.x || gid.y >= dims.y) { return; }
  let uv = (vec2<f32>(gid.xy) + vec2<f32>(0.5)) * params.inv_sizes.xy;
  let h = params.inv_sizes.zw;
  var up = half3(textureSampleLevel(src_coarse, clamp_sampler, uv + vec2<f32>(-h.x, -h.y), 0.0).rgb);
  up += half3(textureSampleLevel(src_coarse, clamp_sampler, uv + vec2<f32>( h.x, -h.y), 0.0).rgb);
  up += half3(textureSampleLevel(src_coarse, clamp_sampler, uv + vec2<f32>(-h.x,  h.y), 0.0).rgb);
  up += half3(textureSampleLevel(src_coarse, clamp_sampler, uv + vec2<f32>( h.x,  h.y), 0.0).rgb);
  let base_col = half3(textureLoad(base_fine, vec2<i32>(gid.xy), 0).rgb);
  let out_col = max(base_col + up * half(0.25 * params.weights.x), half3(half(0.0)));
  textureStore(dst_up, vec2<i32>(gid.xy), vec4<f32>(vec3<f32>(out_col), 1.0));
}
`;
}

const FLINT_WEBGPU_BLOOM_SPD_DOWN_WGSL = buildBloomSpdDownWGSL(false, false);
const FLINT_WEBGPU_BLOOM_SPD_UP_WGSL = buildBloomSpdUpWGSL(false);
const FLINT_WEBGPU_BLOOM_WGSL = buildBloomComputeWGSL(false);
const FLINT_WEBGPU_BLOOM_GRAPHICS_WGSL = buildBloomGraphicsWGSL(false);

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

@vertex
fn vs_depth_prepass(@location(0) position: vec3<f32>, @builtin(instance_index) inst: u32) -> @builtin(position) vec4<f32> {
  let wp = draw_transforms[inst].model * vec4<f32>(position, 1.0);
  return frame.view_proj * wp;
}
`;

const FLINT_WEBGPU_SHADOW_SECTION_WGSL = /* wgsl */ `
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
  ibl_sh: array<vec4<f32>, 9>,
  ibl_params: vec4<f32>,
  lookdev_toon: vec4<f32>,
  lookdev_glass: vec4<f32>,
  section_min: vec4<f32>,
  section_max: vec4<f32>,
};
struct FlintDrawTransform {
  model: mat4x4<f32>,
  color_metallic: vec4<f32>,
  emission_roughness: vec4<f32>,
  pbr_extra: vec4<f32>,
};
@group(0) @binding(0) var<uniform> frame: FlintFrameUniforms;
@group(0) @binding(2) var<storage, read> draw_transforms: array<FlintDrawTransform>;

struct ShadowSecOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_shadow_sec(@location(0) position: vec3<f32>, @builtin(instance_index) inst: u32) -> ShadowSecOut {
  let wp = draw_transforms[inst].model * vec4<f32>(position, 1.0);
  var out: ShadowSecOut;
  out.pos = frame.light_view_proj * wp;
  out.world_pos = wp.xyz;
  return out;
}

@fragment
fn fs_shadow_sec(inp: ShadowSecOut) {
  if (frame.section_min.w > 0.5 && (any(inp.world_pos < frame.section_min.xyz) || any(inp.world_pos > frame.section_max.xyz))) {
    discard;
  }
}
`;

// R8: GPU 1x1 r32uint Pixel-Exact ID-Buffer Picking (honors active camera + 6-plane Section Box + 100K instancing)
const FLINT_WEBGPU_PICK_WGSL = /* wgsl */ `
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
  ibl_sh: array<vec4<f32>, 9>,
  ibl_params: vec4<f32>,
  lookdev_toon: vec4<f32>,
  lookdev_glass: vec4<f32>,
  section_min: vec4<f32>,
  section_max: vec4<f32>,
};
struct FlintPickParams {
  crop_scale_bias: vec4<f32>, // (fw, fh, -fw * ndc_x, -fh * ndc_y)
};
struct FlintDrawTransform {
  model: mat4x4<f32>,
  color_metallic: vec4<f32>,
  emission_roughness: vec4<f32>,
  pbr_extra: vec4<f32>,
};
@group(0) @binding(0) var<uniform> frame: FlintFrameUniforms;
@group(0) @binding(1) var<uniform> pick_params: FlintPickParams;
@group(0) @binding(2) var<storage, read> draw_transforms: array<FlintDrawTransform>;

struct PickVsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) @interpolate(flat) pick_id: u32,
};

@vertex
fn vs_pick(@location(0) position: vec3<f32>, @builtin(instance_index) inst: u32) -> PickVsOut {
  let wp = draw_transforms[inst].model * vec4<f32>(position, 1.0);
  let clip = frame.view_proj * wp;
  var out: PickVsOut;
  out.pos = vec4<f32>(
    clip.x * pick_params.crop_scale_bias.x + clip.w * pick_params.crop_scale_bias.z,
    clip.y * pick_params.crop_scale_bias.y + clip.w * pick_params.crop_scale_bias.w,
    clip.z,
    clip.w,
  );
  out.world_pos = wp.xyz;
  out.pick_id = inst + 1u;
  return out;
}

@fragment
fn fs_pick(inp: PickVsOut) -> @location(0) vec4<u32> {
  if (frame.section_min.w > 0.5 && (any(inp.world_pos < frame.section_min.xyz) || any(inp.world_pos > frame.section_max.xyz))) {
    discard;
  }
  return vec4<u32>(inp.pick_id, 0u, 0u, 1u);
}
`;

const FLINT_WEBGPU_SHADOW_ALPHA_WGSL = /* wgsl */ `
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
  ibl_sh: array<vec4<f32>, 9>,
  ibl_params: vec4<f32>,
  lookdev_toon: vec4<f32>,
  lookdev_glass: vec4<f32>,
  section_min: vec4<f32>,
  section_max: vec4<f32>,
};
struct FlintDrawTransform {
  model: mat4x4<f32>,
  color_metallic: vec4<f32>,
  emission_roughness: vec4<f32>,
  pbr_extra: vec4<f32>,
};
struct FlintMaterialUniforms {
  base_color_opacity: vec4<f32>,
  emissive_roughness: vec4<f32>,
  metallic_coat_irid_sss: vec4<f32>,
  uv_scale_flags: vec4<f32>,
  sheen_spec: vec4<f32>,
  extra_factors: vec4<f32>,
  coat_extra: vec4<f32>,
};
@group(0) @binding(0) var<uniform> frame: FlintFrameUniforms;
@group(0) @binding(2) var<storage, read> draw_transforms: array<FlintDrawTransform>;
@group(1) @binding(4) var<uniform> material: FlintMaterialUniforms;
@group(1) @binding(1) var flint_albedo_tex: texture_2d<f32>;
@group(1) @binding(2) var flint_sampler: sampler;

struct ShadowAlphaOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) world_pos: vec3<f32>,
};

@vertex
fn vs_shadow_alpha(
  @location(0) position: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @builtin(instance_index) inst: u32,
) -> ShadowAlphaOut {
  var out: ShadowAlphaOut;
  let wp = draw_transforms[inst].model * vec4<f32>(position, 1.0);
  out.pos = frame.light_view_proj * wp;
  out.world_pos = wp.xyz;
  out.uv = uv * material.uv_scale_flags.xy;
  return out;
}

@fragment
fn fs_shadow_alpha(inp: ShadowAlphaOut) {
  let a = textureSample(flint_albedo_tex, flint_sampler, inp.uv).a;
  if (a < material.coat_extra.z || (frame.section_min.w > 0.5 &&
      (any(inp.world_pos < frame.section_min.xyz) || any(inp.world_pos > frame.section_max.xyz)))) {
    discard;
  }
}
`;

const FLINT_WEBGPU_GTAO_WGSL = /* wgsl */ `
struct GtaoParams {
  dims_inv: vec4<f32>,   // (ao_w, ao_h, full_w, full_h)
  tuning: vec4<f32>,     // (radius_px, bias, strength, 0)
};
@group(0) @binding(0) var<uniform> gtao: GtaoParams;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var out_ao: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn cs_gtao(@builtin(global_invocation_id) gid: vec3<u32>) {
  let aw = u32(gtao.dims_inv.x);
  let ah = u32(gtao.dims_inv.y);
  if (gid.x >= aw || gid.y >= ah) { return; }

  let fw = i32(gtao.dims_inv.z);
  let fh = i32(gtao.dims_inv.w);
  let fc = clamp(vec2<i32>(i32(gid.x * 2u), i32(gid.y * 2u)), vec2<i32>(0), vec2<i32>(fw - 1, fh - 1));
  let dc = textureLoad(depth_tex, fc, 0);
  let dxp = textureLoad(depth_tex, clamp(fc + vec2<i32>(2, 0), vec2<i32>(0), vec2<i32>(fw - 1, fh - 1)), 0);
  let dxm = textureLoad(depth_tex, clamp(fc + vec2<i32>(-2, 0), vec2<i32>(0), vec2<i32>(fw - 1, fh - 1)), 0);
  let dyp = textureLoad(depth_tex, clamp(fc + vec2<i32>(0, 2), vec2<i32>(0), vec2<i32>(fw - 1, fh - 1)), 0);
  let dym = textureLoad(depth_tex, clamp(fc + vec2<i32>(0, -2), vec2<i32>(0), vec2<i32>(fw - 1, fh - 1)), 0);
  let zc_e = 1.0 / max(1e-4, 1.0 - dc);
  let zxp = 1.0 / max(1e-4, 1.0 - dxp);
  let zxm = 1.0 / max(1e-4, 1.0 - dxm);
  let zyp = 1.0 / max(1e-4, 1.0 - dyp);
  let zym = 1.0 / max(1e-4, 1.0 - dym);
  let z_lap = (abs(zxp + zxm - 2.0 * zc_e) + abs(zyp + zym - 2.0 * zc_e)) / max(0.25, zc_e);
  let z_grad = (abs(zxp - zxm) + abs(zyp - zym)) / max(0.35, zc_e);
  let edge_v = smoothstep(0.032, 0.14, max(z_lap * 1.4, z_grad * 0.65));
  if (dc >= 0.9997) {
    textureStore(out_ao, vec2<i32>(gid.xy), vec4<f32>(1.0, edge_v * 0.85, 1.0, 1.0));
    return;
  }

  let zc = 1.0 / max(1e-4, 1.0 - dc);
  let rad = gtao.tuning.x;
  let dirs = array<vec2<f32>, 8>(
    vec2<f32>( 1.0,  0.0), vec2<f32>(-1.0,  0.0),
    vec2<f32>( 0.0,  1.0), vec2<f32>( 0.0, -1.0),
    vec2<f32>( 0.707,  0.707), vec2<f32>(-0.707,  0.707),
    vec2<f32>( 0.707, -0.707), vec2<f32>(-0.707, -0.707),
  );
  let rot_a = f32(((gid.x & 3u) + (gid.y & 3u) * 4u)) * 0.3926991;
  let ca = cos(rot_a);
  let sa = sin(rot_a);

  var occ = 0.0;
  for (var i = 0; i < 8; i = i + 1) {
    let d0 = dirs[i];
    let rd = vec2<f32>(d0.x * ca - d0.y * sa, d0.x * sa + d0.y * ca);
    for (var s = 1; s <= 2; s = s + 1) {
      let step_r = rad * (f32(s) * 0.5);
      let sc = clamp(fc + vec2<i32>(rd * step_r), vec2<i32>(0), vec2<i32>(fw - 1, fh - 1));
      let ds = textureLoad(depth_tex, sc, 0);
      let zs = 1.0 / max(1e-4, 1.0 - ds);
      let dz = zc - zs;
      let range_w = smoothstep(0.0, 1.0, 1.0 - abs(dz) / max(0.35, zc * 0.22));
      let contrib = smoothstep(gtao.tuning.y * zc, 0.065 * zc, dz) * range_w;
      occ += contrib;
    }
  }
  let ao = clamp(1.0 - (occ / 16.0) * 1.45, 0.22, 1.0);
  textureStore(out_ao, vec2<i32>(gid.xy), vec4<f32>(ao, edge_v, ao, 1.0));
}
`;

function buildSkyWGSL(useF16 = false) {
  return /* wgsl */ `${_f16Prelude(useF16)}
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
  let h = clamp(half(inp.uv.y), half(0.0), half(1.0));
  let grad = pow(h, half(0.65));
  var col = mix(half3(frame.sky_horizon.rgb), half3(frame.sky_zenith.rgb), grad);
  let sun_h = clamp(half(frame.sun_dir_strength.y) * half(0.5) + half(0.5), half(0.0), half(1.0));
  let horizon_glow = exp(-abs(h - sun_h * half(0.45)) * half(6.0)) * half(0.18) * half(frame.sun_dir_strength.w);
  col += half3(frame.sun_color_env.rgb) * horizon_glow;
  return vec4<f32>(vec3<f32>(max(col, half3(half(0.0)))), 1.0);
}
`;
}

const FLINT_WEBGPU_SKY_WGSL = buildSkyWGSL(false);

function buildWaterWGSL(useF16 = false) {
  return /* wgsl */ `${_f16Prelude(useF16)}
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
  let foam_amp = half(water.wave_foam_time.z);
  let ph_x = inp.world_pos.x * ws * 2.1 + wt * 1.9;
  let ph_z = inp.world_pos.z * ws * 1.7 - wt * 1.4;
  let ph_d = (inp.world_pos.x - inp.world_pos.z) * ws * 3.3 + wt * 2.6;
  let w1 = sin(ph_x) * cos(ph_z);
  let w2 = cos(ph_d);
  let sin_d = sin(ph_d) * ws * 0.045;
  let slope = vec2<f32>(
    cos(ph_x) * ws * 0.075 - sin_d,
    -sin(ph_z) * ws * 0.065 + sin_d
  );
  let N_f32 = normalize(vec3<f32>(slope.x, 1.0, slope.y));
  let to_eye = frame.eye_time.xyz - inp.world_pos;
  let eye_dist_sq = dot(to_eye, to_eye);
  let inv_eye_dist = inverseSqrt(max(eye_dist_sq, 1e-12));
  let V_f32 = to_eye * inv_eye_dist;
  let L = half3(frame.sun_dir_strength.xyz);
  let R_f32 = reflect(-V_f32, N_f32);
  let N = half3(N_f32);
  let V = half3(V_f32);

  let absorp = max(half3(half(0.02)), half3(water.absorption_level.rgb));
  let transmittance = exp(-absorp * min(half(water_depth), half(24.0)));
  let refr_uv = clamp(screen_uv + N_f32.xz * (0.025 * min(1.0, water_depth)), vec2<f32>(0.002), vec2<f32>(0.998));
  let refr = half3(textureSampleLevel(opaque_hdr_tex, water_sampler, refr_uv, 0.0).rgb);
  let deep_col = mix(half3(half(0.02), half(0.09), half(0.14)), absorp * half(0.18), half(0.35));
  let underwater = refr * transmittance + (half3(half(1.0)) - transmittance) * deep_col;

  let refl_uv = clamp(screen_uv + N_f32.xz * 0.045, vec2<f32>(0.002), vec2<f32>(0.998));
  var refl_col = half3(textureSampleLevel(water_refl_tex, water_sampler, refl_uv, 0.0).rgb);
  if (water.wave_foam_time.w < 0.5) {
    refl_col = mix(half3(frame.sky_horizon.rgb), half3(frame.sky_zenith.rgb), clamp(half(R_f32.y) * half(0.5) + half(0.5), half(0.0), half(1.0)));
  }
  // Screen-space reflection (SSR) raymarch in opaque depth buffer with hoisted clip_0 / clip_d
  let clip_0 = frame.view_proj * vec4<f32>(inp.world_pos, 1.0);
  let clip_d = frame.view_proj * vec4<f32>(R_f32, 0.0);
  var ssr_hit = half(0.0);
  var ssr_col = half3(half(0.0));
  var ray_len = 0.35;
  for (var si = 0; si < 8; si = si + 1) {
    let clip_p = clip_0 + clip_d * ray_len;
    if (clip_p.w > 0.01) {
      let inv_w = 1.0 / clip_p.w;
      let ndc_p = clip_p.xyz * inv_w;
      let uv_p = vec2<f32>(ndc_p.x * 0.5 + 0.5, 0.5 - ndc_p.y * 0.5);
      if (uv_p.x > 0.01 && uv_p.x < 0.99 && uv_p.y > 0.01 && uv_p.y < 0.99 && ndc_p.z > 0.0 && ndc_p.z < 1.0) {
        let s_pix = clamp(vec2<i32>(uv_p * water.depth_dims.xy), vec2<i32>(0, 0), max_xy);
        let s_depth = textureLoad(opaque_depth_tex, s_pix, 0);
        if (s_depth < 0.9999 && ndc_p.z > s_depth && ndc_p.z < s_depth + 0.025) {
          ssr_col = half3(textureSampleLevel(opaque_hdr_tex, water_sampler, uv_p, 0.0).rgb);
          ssr_hit = half(0.78);
          break;
        }
      }
    }
    ray_len = ray_len * 1.45 + 0.25;
  }
  refl_col = mix(refl_col, ssr_col, ssr_hit);

  let ndv = clamp(dot(N, V), half(0.0), half(1.0));
  let omv = half(1.0) - ndv;
  let omv2 = omv * omv;
  let fresnel = half(0.02) + half(0.98) * (omv2 * omv2 * omv);
  let H = normalize(L + V);
  let ndh = max(dot(N, H), half(0.0));
  let h2 = ndh * ndh; let h4 = h2 * h2; let h8 = h4 * h4; let h16 = h8 * h8;
  let h32 = h16 * h16; let h64 = h32 * h32; let h192 = h64 * h64 * h64;
  let spec = h192 * half(2.2) * half3(frame.sun_color_env.rgb) * half(frame.sun_dir_strength.w);
  var col = mix(underwater, refl_col + spec, fresnel);

  let crest = smoothstep(half(0.55), half(0.95), half(0.5 + 0.5 * (w1 * 0.6 + w2 * 0.4)));
  let shore = smoothstep(half(0.45), half(0.0), half(water_depth));
  let foam_mask = clamp((crest * half(0.65) + shore * half(0.85)) * foam_amp, half(0.0), half(1.0));
  col = mix(col, half3(half(0.92), half(0.96), half(0.99)), foam_mask * half(0.65));

  let fog_density = frame.viewport_fog.z;
  if (fog_density > 0.00001) {
    let fog_dist = eye_dist_sq * inv_eye_dist;
    let fog_t = half(1.0) - exp(-min(half(fog_dist * fog_density), half(20.0)));
    col = mix(col, half3(frame.sky_horizon.rgb), clamp(fog_t, half(0.0), half(0.92)));
  }
  return vec4<f32>(vec3<f32>(max(col, half3(half(0.0)))), 1.0);
}
`;
}

const FLINT_WEBGPU_WATER_WGSL = buildWaterWGSL(false);

function buildPostWGSL(useF16 = false, captureColor = false) {
  return /* wgsl */ `${_f16Prelude(useF16)}
override BLOOM_FUSED_MIP1: bool = false;

struct PostParams {
  exposure_bloom_lut_ink: vec4<f32>,   // (exposure, bloom_strength, lut_strength, ink_strength)
  kuwahara_hatch_size: vec4<f32>,      // (kuwahara_strength, hatch_strength, inv_w, inv_h)
  arch_gtao: vec4<f32>,                // (gtao_strength, cad_edge_strength, blueprint_mode, oit_enabled)
};
@group(0) @binding(0) var<uniform> post: PostParams;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var lut_3d: texture_3d<f32>;
@group(0) @binding(4) var linear_sampler: sampler;
@group(0) @binding(5) var bloom1_tex: texture_2d<f32>;
@group(0) @binding(6) var gtao_tex: texture_2d<f32>;
@group(0) @binding(7) var oit_accum_tex: texture_2d<f32>;
@group(0) @binding(8) var oit_reveal_tex: texture_2d<f32>;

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

fn flint_agx_linear(hdr: half3) -> half3 {
  // Exact AgX + outset (pre-sRGB OETF) using Horner 6th-order polynomial
  let luma = half3(half(0.2126), half(0.7152), half(0.0722));
  let rgb0 = max(hdr, half3(half(0.0001)));
  let y = dot(rgb0, luma);
  let shadow = smoothstep(half(0.0), half(0.035), y);
  let rgb = max(half3(half(0.0001)), mix(half3(y), rgb0, half(0.38) + half(0.62) * shadow));
  let inset = half3(
    dot(rgb, half3(half(0.84247906), half(0.07843360), half(0.07922375))),
    dot(rgb, half3(half(0.04232824), half(0.87846864), half(0.07916613))),
    dot(rgb, half3(half(0.04237565), half(0.07843360), half(0.87914297))),
  );
  let x = clamp((log2(max(inset, half3(half(0.0001)))) + half3(half(12.47393))) * half(0.05555556), half3(half(0.0)), half3(half(1.0)));
  let sigmoid = (((((half(15.5) * x - half(40.14)) * x + half(31.96)) * x - half(6.868)) * x + half(0.4298)) * x + half(0.1191)) * x - half(0.00232);
  let c = pow(clamp(sigmoid, half3(half(0.0001)), half3(half(1.0))), half3(half(2.816)));
  let toe = half(1.0093) * c * (c + half3(half(0.0012))) / (c + half3(half(0.0105)));
  let outset = half3(
    dot(toe, half3(half(1.1968790), half(-0.0980209), half(-0.0988581))),
    dot(toe, half3(half(-0.0528969), half(1.1519031), half(-0.0990062))),
    dot(toe, half3(half(-0.0529716), half(-0.0980435), half(1.1510151))),
  );
  return clamp(mix(half3(dot(outset, luma)), outset, half(1.0) + half(0.24) * shadow), half3(half(0.0)), half3(half(1.0)));
}

fn flint_agx_tonemap(hdr: half3) -> half3 {
  let lin = flint_agx_linear(hdr);
  let srgb_lo = lin * half(12.92);
  let srgb_hi = half(1.055) * pow(max(lin, half3(half(0.0001))), half3(half(0.41666667))) - half3(half(0.055));
  return select(srgb_lo, srgb_hi, lin >= half3(half(0.0031308)));
}

// Fast path targeting *-srgb swapchain view (hardware sRGB OETF for free, zero LUT/ink/kuwahara/hatch)
@fragment
fn fs_post_fast(inp: VsOut) -> @location(0) vec4<f32> {
  let px_i = vec2<i32>(inp.pos.xy);
  var hdr = half3(textureLoad(hdr_tex, px_i, 0).rgb);
  let bloom_w = half(post.exposure_bloom_lut_ink.y);
  if (bloom_w > half(0.001)) {
    var blm = half3(textureSampleLevel(bloom_tex, linear_sampler, inp.uv, 0.0).rgb);
    if (BLOOM_FUSED_MIP1) {
      blm += half3(textureSampleLevel(bloom1_tex, linear_sampler, inp.uv, 0.0).rgb) * half(0.85);
    }
    hdr = hdr + blm * bloom_w;
  }
  let exposed = hdr * max(half(0.05), half(post.exposure_bloom_lut_ink.x));
  let lin = flint_agx_linear(exposed);
  return vec4<f32>(vec3<f32>(lin), 1.0);
}

@fragment
fn fs_post(inp: VsOut) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(textureDimensions(hdr_tex));
  let max_xy = max(vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
  let px_i = clamp(vec2<i32>(inp.pos.xy), vec2<i32>(0, 0), max_xy);
  var hdr = half3(textureLoad(hdr_tex, px_i, 0).rgb);

  // Half-res Compute GTAO contact shadows (opt-in via post.arch_gtao.x > 0.001)
  if (post.arch_gtao.x > 0.001) {
    let ao_val = half(textureSampleLevel(gtao_tex, linear_sampler, inp.uv, 0.0).r);
    hdr = hdr * mix(half(1.0), ao_val, clamp(half(post.arch_gtao.x), half(0.0), half(1.0)));
  }

  // R5: Weighted Blended OIT composite (McGuire-Bavoil 2013, opt-in via post.arch_gtao.w > 0.5)
  if (post.arch_gtao.w > 0.5) {
    let oit_accum = textureLoad(oit_accum_tex, px_i, 0);
    let oit_reveal = clamp(textureLoad(oit_reveal_tex, px_i, 0).r, 0.0, 1.0);
    if (oit_reveal < 0.999 || oit_accum.a > 1e-4) {
      let oit_avg = oit_accum.rgb / max(oit_accum.a, 1e-4);
      let oit_alpha = clamp(1.0 - oit_reveal, 0.0, 1.0);
      hdr = half3(mix(vec3<f32>(hdr), oit_avg, oit_alpha));
    }
  }

  // Optional Kuwahara-style painterly smoothing (mirroring sketch_effects.mojo)
  if (post.kuwahara_hatch_size.x > 0.01) {
    let s0 = half3(textureLoad(hdr_tex, clamp(px_i + vec2<i32>(-1, -1), vec2<i32>(0, 0), max_xy), 0).rgb);
    let s1 = half3(textureLoad(hdr_tex, clamp(px_i + vec2<i32>( 1, -1), vec2<i32>(0, 0), max_xy), 0).rgb);
    let s2 = half3(textureLoad(hdr_tex, clamp(px_i + vec2<i32>(-1,  1), vec2<i32>(0, 0), max_xy), 0).rgb);
    let s3 = half3(textureLoad(hdr_tex, clamp(px_i + vec2<i32>( 1,  1), vec2<i32>(0, 0), max_xy), 0).rgb);
    let avg = (hdr + s0 + s1 + s2 + s3) * half(0.2);
    hdr = mix(hdr, avg, clamp(half(post.kuwahara_hatch_size.x), half(0.0), half(1.0)));
  }

  let bloom_w = half(post.exposure_bloom_lut_ink.y);
  if (bloom_w > half(0.001)) {
    var blm = half3(textureSampleLevel(bloom_tex, linear_sampler, inp.uv, 0.0).rgb);
    if (BLOOM_FUSED_MIP1) {
      blm += half3(textureSampleLevel(bloom1_tex, linear_sampler, inp.uv, 0.0).rgb) * half(0.85);
    }
    hdr = hdr + blm * bloom_w;
  }

  let exposed = hdr * max(half(0.05), half(post.exposure_bloom_lut_ink.x));
  var ldr = flint_agx_tonemap(exposed);

  // Post-OETF 32^3 .cube 3D LUT grading
  if (post.exposure_bloom_lut_ink.z > 0.001) {
    let lut_coord = vec3<f32>(ldr) * (31.0 / 32.0) + vec3<f32>(0.5 / 32.0);
    let graded = half3(textureSampleLevel(lut_3d, linear_sampler, lut_coord, 0.0).rgb);
    ldr = mix(ldr, graded, clamp(half(post.exposure_bloom_lut_ink.z), half(0.0), half(1.0)));
  }

  // Architectural CAD Edge Contours ("Shaded with Edges") & Technical Hidden-Line Blueprint Mode
  if (post.arch_gtao.y > 0.001 || post.arch_gtao.z > 0.001) {
    let gtao_s = textureSampleLevel(gtao_tex, linear_sampler, inp.uv, 0.0);
    let cad_edge = half(gtao_s.g);
    let bp_w = clamp(half(post.arch_gtao.z), half(0.0), half(1.0));
    if (bp_w > half(0.001)) {
      let lum_b = dot(ldr, half3(half(0.299), half(0.587), half(0.114)));
      let paper = half3(half(0.89), half(0.92), half(0.96)) * (half(0.76) + lum_b * half(0.28)) * half(gtao_s.r);
      let bp_ink = mix(paper, half3(half(0.07), half(0.14), half(0.26)), clamp(cad_edge * half(1.15), half(0.0), half(0.92)));
      ldr = mix(ldr, bp_ink, bp_w);
    }
    if (post.arch_gtao.y > 0.001) {
      let e_w = clamp(cad_edge * half(post.arch_gtao.y), half(0.0), half(0.88));
      ldr = mix(ldr, half3(half(0.05), half(0.07), half(0.10)), e_w);
    }
  }

  // Optional Sobel luminance crease-ink outline (mirroring sketch_effects.mojo)
  if (post.exposure_bloom_lut_ink.w > 0.01) {
    let l_w = half3(half(0.3), half(0.59), half(0.11));
    let l_l = dot(half3(textureLoad(hdr_tex, clamp(px_i + vec2<i32>(-1,  0), vec2<i32>(0, 0), max_xy), 0).rgb), l_w);
    let l_r = dot(half3(textureLoad(hdr_tex, clamp(px_i + vec2<i32>( 1,  0), vec2<i32>(0, 0), max_xy), 0).rgb), l_w);
    let l_d = dot(half3(textureLoad(hdr_tex, clamp(px_i + vec2<i32>( 0, -1), vec2<i32>(0, 0), max_xy), 0).rgb), l_w);
    let l_u = dot(half3(textureLoad(hdr_tex, clamp(px_i + vec2<i32>( 0,  1), vec2<i32>(0, 0), max_xy), 0).rgb), l_w);
    let edge = smoothstep(half(0.18), half(0.45), abs(l_r - l_l) + abs(l_u - l_d));
    ldr = mix(ldr, half3(half(0.05), half(0.05), half(0.07)), edge * clamp(half(post.exposure_bloom_lut_ink.w), half(0.0), half(1.0)));
  }

  // Optional stylized screen-space cross-hatching in shadow bands (mirroring sketch_effects.mojo)
  if (post.kuwahara_hatch_size.y > 0.01) {
    let luma = dot(ldr, half3(half(0.2126), half(0.7152), half(0.0722)));
    let px = inp.pos.xy;
    let h1 = smoothstep(half(0.35), half(0.65), half(abs(sin((px.x + px.y) * 0.42))));
    let h2 = smoothstep(half(0.35), half(0.65), half(abs(sin((px.x - px.y) * 0.42))));
    let shadow_mask = smoothstep(half(0.55), half(0.12), luma);
    let deep_mask = smoothstep(half(0.28), half(0.05), luma);
    let ink_hatch = mix(half(1.0), h1, shadow_mask * half(0.55)) * mix(half(1.0), h2, deep_mask * half(0.45));
    ldr = mix(ldr, ldr * ink_hatch, clamp(half(post.kuwahara_hatch_size.y), half(0.0), half(1.0)));
  }

  return vec4<f32>(vec3<f32>(${captureColor ? "hdr" : "ldr"}), 1.0);
}
`;
}

const FLINT_WEBGPU_POST_WGSL = buildPostWGSL(false);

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
  section_min: vec4<f32>,      // (min_x, min_y, min_z, enabled)
  section_max: vec4<f32>,      // (max_x, max_y, max_z, 0)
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
  if (u_splat.section_min.w > 0.5 && (any(pos_w < u_splat.section_min.xyz) || any(pos_w > u_splat.section_max.xyz))) {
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

const _f16ConvF32 = new Float32Array(1);
const _f16ConvU32 = new Uint32Array(_f16ConvF32.buffer);

/**
 * Encodes an IEEE-754 float32 into IEEE-754 binary16 (uint16) with round-to-nearest-even.
 */
function f32ToF16(val) {
  _f16ConvF32[0] = val;
  const x = _f16ConvU32[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = x & 0x007fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x00800000) >>> (1 - exp);
    if ((mant & 0x00001000) && ((mant & 0x00002fff) !== 0)) mant += 0x00002000;
    return sign | (mant >>> 13);
  }
  if (exp >= 31) {
    if (((x >>> 23) & 0xff) === 0xff && mant !== 0) return sign | 0x7e00;
    return sign | 0x7bff; // clamp finite overflow to max finite f16 (65504)
  }
  if ((mant & 0x00001000) && ((mant & 0x00002fff) !== 0)) {
    mant += 0x00002000;
    if (mant & 0x00800000) {
      mant = 0;
      exp += 1;
      if (exp >= 31) return sign | 0x7bff;
    }
  }
  return sign | (exp << 10) | (mant >>> 13);
}

/**
 * Decodes an IEEE-754 binary16 (uint16) back into float32 (for verification & diagnostics).
 */
function f16ToF32(bits) {
  const s = (bits & 0x8000) ? -1 : 1;
  const e = (bits >>> 10) & 0x1f;
  const m = bits & 0x03ff;
  if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
  if (e === 31) return m ? NaN : s * Infinity;
  return s * Math.pow(2, e - 15) * (1 + m / 1024);
}

/**
 * Encodes a 3D unit normal into octahedral snorm16x2 (int16 pair, <0.003 deg max error).
 */
function encodeOctNormalI16(nx, ny, nz) {
  const l1 = Math.abs(nx) + Math.abs(ny) + Math.abs(nz);
  let ox = 0;
  let oy = 1;
  if (l1 > 1e-8) {
    ox = nx / l1;
    oy = ny / l1;
    if (nz < 0) {
      const tx = (1.0 - Math.abs(oy)) * (ox >= 0 ? 1.0 : -1.0);
      const ty = (1.0 - Math.abs(ox)) * (oy >= 0 ? 1.0 : -1.0);
      ox = tx;
      oy = ty;
    }
  }
  return [
    Math.max(-32767, Math.min(32767, Math.round(ox * 32767))),
    Math.max(-32767, Math.min(32767, Math.round(oy * 32767))),
  ];
}

/**
 * Decodes an octahedral snorm16x2 pair back into a unit float32 normal [nx, ny, nz].
 */
function decodeOctNormalF32(oxI16, oyI16) {
  let vx = Math.max(-1, Math.min(1, oxI16 / 32767));
  let vy = Math.max(-1, Math.min(1, oyI16 / 32767));
  const vz = 1.0 - Math.abs(vx) - Math.abs(vy);
  if (vz < 0) {
    const sx = vx >= 0 ? 1.0 : -1.0;
    const sy = vy >= 0 ? 1.0 : -1.0;
    const tx = (1.0 - Math.abs(vy)) * sx;
    const ty = (1.0 - Math.abs(vx)) * sy;
    vx = tx;
    vy = ty;
  }
  const len = Math.hypot(vx, vy, vz) || 1.0;
  return [vx / len, vy / len, vz / len];
}

/**
 * Packs mesh geometry into Split Quantized Vertex Streams:
 *   Stream 0 (`posF32`): 12 B/v (`float32x3` position) — bound alone in shadow & water passes
 *   Stream 1 (`attrBuf`):
 *     - Compact 16 B/v (`uvF32=false`): `snorm16x2` oct-normal @0, `float16x2` uv0 @4, `unorm8x4` color @8, `float16x2` uv1 @12
 *     - Wide 24 B/v (`uvF32=true`, auto-promoted if `max(|uv|) > 8.0`): `snorm16x2` @0, `unorm8x4` @4, `float32x2` uv0 @8, `float32x2` uv1 @16
 * Accepts pre-quantized `octNormalsI16` / `uvsF16` / `uvs1F16` directly when supplied.
 */
function packSplitVertexStreams(source, meshObj = null, reusePos = null, reuseAttr = null) {
  const { positions, normals, uvs, uvs1, colors } = source;
  const vcount = Math.floor((positions?.length || 0) / 3);
  const preOct = meshObj?.octNormalsI16 || source.octNormalsI16 || null;
  const preUvF16 = meshObj?.uvsF16 || source.uvsF16 || null;
  const preUv1F16 = meshObj?.uvs1F16 || source.uvs1F16 || null;
  const hasPreOct = Boolean(preOct && preOct.length >= vcount * 2);
  const hasPreUv = Boolean(preUvF16 && preUvF16.length >= vcount * 2);
  const hasPreUv1 = Boolean(preUv1F16 && preUv1F16.length >= vcount * 2);
  const hasNorm = Boolean(normals && normals.length >= vcount * 3);
  const hasUv = Boolean(uvs && uvs.length >= vcount * 2);
  const hasUv1 = Boolean(uvs1 && uvs1.length >= vcount * 2);
  const hasCol = Boolean(colors && colors.length >= vcount * 4);

  // Auto-promote UVs to float32x2 if max(|uv|) > 8.0 (unless pre-quantized f16 UVs supplied without float UVs)
  let uvF32 = false;
  if (!hasPreUv && hasUv) {
    for (let i = 0; i < vcount * 2; i++) {
      if (Math.abs(uvs[i]) > 8.0) { uvF32 = true; break; }
    }
  }
  if (!uvF32 && !hasPreUv1 && hasUv1) {
    for (let i = 0; i < vcount * 2; i++) {
      if (Math.abs(uvs1[i]) > 8.0) { uvF32 = true; break; }
    }
  }

  const posF32 = (reusePos && reusePos.length === vcount * 3) ? reusePos : new Float32Array(vcount * 3);
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  for (let i = 0; i < vcount; i++) {
    const p3 = i * 3;
    const x = positions[p3], y = positions[p3 + 1], z = positions[p3 + 2];
    posF32[p3] = x; posF32[p3 + 1] = y; posF32[p3 + 2] = z;
    if (x < x0) x0 = x; if (y < y0) y0 = y; if (z < z0) z0 = z;
    if (x > x1) x1 = x; if (y > y1) y1 = y; if (z > z1) z1 = z;
  }

  const attrStride = uvF32 ? 24 : 16;
  const attrBytes = Math.max(attrStride, vcount * attrStride);
  const attrBuf = (reuseAttr && reuseAttr.byteLength === attrBytes) ? reuseAttr : new ArrayBuffer(attrBytes);
  const attrI16 = new Int16Array(attrBuf);
  const attrU16 = new Uint16Array(attrBuf);
  const attrU8 = new Uint8Array(attrBuf);
  const attrF32 = uvF32 ? new Float32Array(attrBuf) : null;

  let opaqueVertices = true;
  for (let i = 0; i < vcount; i++) {
    let ox, oy;
    if (hasPreOct) {
      ox = preOct[i * 2];
      oy = preOct[i * 2 + 1];
    } else if (hasNorm) {
      const n3 = i * 3;
      const nx = normals[n3], ny = normals[n3 + 1], nz = normals[n3 + 2];
      const l1 = Math.abs(nx) + Math.abs(ny) + Math.abs(nz);
      if (l1 > 1e-8) {
        let fx = nx / l1, fy = ny / l1;
        if (nz < 0) {
          const tx = (1.0 - Math.abs(fy)) * (fx >= 0 ? 1.0 : -1.0);
          const ty = (1.0 - Math.abs(fx)) * (fy >= 0 ? 1.0 : -1.0);
          fx = tx; fy = ty;
        }
        ox = Math.max(-32767, Math.min(32767, Math.round(fx * 32767)));
        oy = Math.max(-32767, Math.min(32767, Math.round(fy * 32767)));
      } else {
        ox = 0; oy = 32767;
      }
    } else {
      ox = 0; oy = 32767;
    }

    let c0 = 255, c1 = 255, c2 = 255, c3 = 255;
    if (hasCol) {
      const c4 = i * 4;
      c0 = colors[c4]; c1 = colors[c4 + 1]; c2 = colors[c4 + 2]; c3 = colors[c4 + 3];
      if (c3 !== 255) opaqueVertices = false;
    }

    if (uvF32) {
      const baseI16 = i * 12;
      const baseU8 = i * 24;
      const baseF32 = i * 6;
      attrI16[baseI16 + 0] = ox;
      attrI16[baseI16 + 1] = oy;
      attrU8[baseU8 + 4] = c0; attrU8[baseU8 + 5] = c1; attrU8[baseU8 + 6] = c2; attrU8[baseU8 + 7] = c3;
      const u0 = hasUv ? uvs[i * 2] : 0;
      const v0 = hasUv ? uvs[i * 2 + 1] : 0;
      attrF32[baseF32 + 2] = u0;
      attrF32[baseF32 + 3] = v0;
      attrF32[baseF32 + 4] = hasUv1 ? uvs1[i * 2] : u0;
      attrF32[baseF32 + 5] = hasUv1 ? uvs1[i * 2 + 1] : v0;
    } else {
      const base16 = i * 8;
      const baseU8 = i * 16;
      attrI16[base16 + 0] = ox;
      attrI16[base16 + 1] = oy;
      const hu0 = hasPreUv ? preUvF16[i * 2] : (hasUv ? f32ToF16(uvs[i * 2]) : 0);
      const hv0 = hasPreUv ? preUvF16[i * 2 + 1] : (hasUv ? f32ToF16(uvs[i * 2 + 1]) : 0);
      attrU16[base16 + 2] = hu0;
      attrU16[base16 + 3] = hv0;
      attrU8[baseU8 + 8] = c0; attrU8[baseU8 + 9] = c1; attrU8[baseU8 + 10] = c2; attrU8[baseU8 + 11] = c3;
      attrU16[base16 + 6] = hasPreUv1 ? preUv1F16[i * 2] : (hasUv1 ? f32ToF16(uvs1[i * 2]) : hu0);
      attrU16[base16 + 7] = hasPreUv1 ? preUv1F16[i * 2 + 1] : (hasUv1 ? f32ToF16(uvs1[i * 2 + 1]) : hv0);
    }
  }

  return {
    posF32,
    attrBuf,
    attrStride,
    uvF32,
    localBox: [(x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2],
    opaqueVertices,
    vertexCount: vcount,
  };
}

const COMPRESSED_TEXTURE_FORMATS = Object.freeze({
  "bc7-rgba-unorm": { feature: "texture-compression-bc", blockW: 4, blockH: 4, bytesPerBlock: 16, isBc5Normal: false },
  "bc7-rgba-unorm-srgb": { feature: "texture-compression-bc", blockW: 4, blockH: 4, bytesPerBlock: 16, isBc5Normal: false },
  "bc5-rg-unorm": { feature: "texture-compression-bc", blockW: 4, blockH: 4, bytesPerBlock: 16, isBc5Normal: true },
  "astc-4x4-unorm": { feature: "texture-compression-astc", blockW: 4, blockH: 4, bytesPerBlock: 16, isBc5Normal: false },
  "astc-4x4-unorm-srgb": { feature: "texture-compression-astc", blockW: 4, blockH: 4, bytesPerBlock: 16, isBc5Normal: false },
  "etc2-rgba8unorm": { feature: "texture-compression-etc2", blockW: 4, blockH: 4, bytesPerBlock: 16, isBc5Normal: false },
  "etc2-rgba8unorm-srgb": { feature: "texture-compression-etc2", blockW: 4, blockH: 4, bytesPerBlock: 16, isBc5Normal: false },
});

function computeCompressedTextureLayout(w, h, format, mipCount = 1) {
  const info = COMPRESSED_TEXTURE_FORMATS[format];
  if (!info || w <= 0 || h <= 0 || (w % info.blockW) !== 0 || (h % info.blockH) !== 0) {
    return null;
  }
  const levels = [];
  const count = Math.max(1, mipCount | 0);
  for (let mip = 0; mip < count; mip++) {
    const mw = Math.max(1, w >> mip);
    const mh = Math.max(1, h >> mip);
    const blocksX = Math.max(1, Math.ceil(mw / info.blockW));
    const blocksY = Math.max(1, Math.ceil(mh / info.blockH));
    const bytesPerRow = blocksX * info.bytesPerBlock;
    levels.push({
      mip,
      width: mw,
      height: mh,
      blocksX,
      blocksY,
      bytesPerRow,
      rowsPerImage: blocksY,
      copyWidth: blocksX * info.blockW,
      copyHeight: blocksY * info.blockH,
      byteLength: bytesPerRow * blocksY,
    });
  }
  return { format, info, width: w, height: h, mipLevelCount: count, levels };
}

function computeSubRectUploadParams(x, y, subW, subH, fullW) {
  return {
    origin: [x | 0, y | 0, 0],
    offset: ((y | 0) * (fullW | 0) + (x | 0)) * 4,
    bytesPerRow: (fullW | 0) * 4,
    rowsPerImage: subH | 0,
    copySize: [subW | 0, subH | 0, 1],
  };
}

/**
 * Wraps a pure-Mojo `shader_transpile.mojo:emit_wgsl()` custom surface snippet into a complete
 * Forward+ PBR WebGPU vertex+fragment WGSL module without binding or struct collisions.
 * Supports `options.f16` (`alias half = f16`/`f32`) and WGSL `override` pipeline specialization.
 */
function buildWebGPUSurfaceModule(wgslSnippet = "", options = {}) {
  const snippet = String(wgslSnippet || "").trim();
  const hasCustom = Boolean(snippet && /\bfn\s+flint_eval_surface\s*\(/.test(snippet));
  const useF16 = Boolean(options.f16);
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

  const noMaps = Boolean(options.unmapped && !hasCustom);
  const simple = Boolean(options.mainPass && options.fastShading && !hasCustom);
  const useSubgroups = Boolean(options.subgroups);
  const useStorageMat = Boolean(options.storageMat && !hasCustom);
  const storageOnly = Boolean(useStorageMat && noMaps);
  const isOit = Boolean(options.oit);
  // OIT draws use a main-pass shader for all views, including clipped views.
  // Opaque section draws instead select the generic clipping pipeline.
  const sectionClip = !options.mainPass || isOit;
  const compareShadow = "textureSampleCompareLevel";

  const overrides = hasCustom ? "" : `
override HAS_ALBEDO_MAP: bool = ${noMaps ? "false" : "true"};
override HAS_NORMAL_MAP: bool = ${noMaps ? "false" : "true"};
override HAS_ORM_MAP: bool = ${noMaps ? "false" : "true"};
override HAS_DETAIL_MAP: bool = ${noMaps ? "false" : "true"};
override HAS_LIGHTS: bool = true;
override HAS_SHADOWS: bool = true;
override HAS_SPOT_SHADOWS: bool = false;
override HAS_FOG: bool = true;
override HAS_IBL_SH: bool = true;
override HAS_TOON: bool = true;
override HAS_GLASS: bool = true;
override HAS_FAST_LOBE: bool = ${simple || useStorageMat ? "true" : "false"};
override HAS_BC5_NORMAL: bool = false;
override HAS_UV1: bool = ${noMaps ? "false" : "true"};
`;

  const sgEnable = useSubgroups ? "enable subgroups;\n" : "";
  const prelude = `${useF16 ? "enable f16;\n" : ""}${sgEnable}${useF16
    ? "alias half = f16;\nalias half2 = vec2<f16>;\nalias half3 = vec3<f16>;\nalias half4 = vec4<f16>;\n"
    : "alias half = f32;\nalias half2 = vec2<f32>;\nalias half3 = vec3<f32>;\nalias half4 = vec4<f32>;\n"}${overrides}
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
  section_min: vec4<f32>,        // (min_x, min_y, min_z, section_enabled)
  section_max: vec4<f32>,        // (max_x, max_y, max_z, cut_poche_strength)
};
struct FlintLight {
  pos_radius: vec4<f32>,         // (pos.xyz, r_sq)
  color_intensity: vec4<f32>,    // (color.rgb * intensity, inv_r)
  dir_type: vec4<f32>,           // (dir.xyz, is_spot)
  cone_shadow: vec4<f32>,        // (inner_cos, outer_cos, cast_shadow, 0)
};
struct FlintDrawTransform {
  model: mat4x4<f32>,
  color_metallic: vec4<f32>,     // (rgb, metallic)
  emission_roughness: vec4<f32>, // (emissive_rgb, roughness)
  pbr_extra: vec4<f32>,          // (clearcoat, clearcoat_rough, spec_factor, opacity)
};
struct FlintClusterParams {
  grid: vec4<u32>,               // (nx, ny, nz, light_count)
  proj_info: vec4<f32>,          // (near, far, z_scale, z_bias)
  view: mat4x4<f32>,             // world-to-view (+X right, +Y up, +Z forward); view[0].w > 0.5 => ortho; view[3].w = inv_sfV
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
@group(0) @binding(1) var<uniform> lights: array<FlintLight, 128>;
@group(0) @binding(2) var<storage, read> draw_transforms: array<FlintDrawTransform>;
@group(0) @binding(3) var<storage, read> cluster_masks: array<vec4<u32>>;
@group(0) @binding(5) var<uniform> cluster_params: FlintClusterParams;
@group(0) @binding(6) var shadow_map: texture_depth_2d;
@group(0) @binding(7) var shadow_sampler: sampler_comparison;

${storageOnly ? "" : `${declaresParams ? "" : `struct FlintShaderParams { data: array<vec4<f32>, 4>, };
@group(1) @binding(0) var<uniform> flint_params: FlintShaderParams;`}
${declaresAlbedo ? "" : `@group(1) @binding(1) var flint_albedo_tex: texture_2d<f32>;`}
${declaresSampler ? "" : `@group(1) @binding(2) var flint_sampler: sampler;`}
${declaresAudio ? "" : `struct FlintAudioTelemetry { data: array<vec4<f32>, 4>, };
@group(1) @binding(3) var<uniform> flint_audio: FlintAudioTelemetry;`}
@group(1) @binding(4) var<uniform> material: FlintMaterialUniform;
${declaresNormal ? "" : `@group(1) @binding(5) var flint_normal_tex: texture_2d<f32>;`}
${declaresOrm ? "" : `@group(1) @binding(6) var flint_orm_tex: texture_2d<f32>;`}
${declaresDetail ? "" : `@group(1) @binding(7) var flint_detail_tex: texture_2d<f32>;`}`}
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

  const vertexInDecl = noMaps
    ? `struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) oct_normal: vec2<f32>,
  @location(3) color: vec4<f32>,
};`
    : `struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) oct_normal: vec2<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) color: vec4<f32>,
  @location(4) uv1: vec2<f32>,
};`;

  const vertexOutDecl = hasCustom
    ? `struct VertexOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) local_pos: vec3<f32>,
  @location(2) normal: vec3<f32>,
  @location(3) uv: vec2<f32>,
  @location(4) color: vec4<f32>,
  @location(5) @interpolate(flat) instance_id: u32,
  @location(6) uv1: vec2<f32>,
  @location(7) shadow_coord: vec3<f32>,
};`
    : storageOnly
      ? `struct VertexOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec4<f32>,
  @location(3) shadow_coord: vec3<f32>,
  @location(4) @interpolate(flat) instance_id: u32,
};`
      : useStorageMat
        ? `struct VertexOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) uv1: vec2<f32>,
  @location(4) color: vec4<f32>,
  @location(5) shadow_coord: vec3<f32>,
  @location(6) @interpolate(flat) instance_id: u32,
};`
        : noMaps
          ? `struct VertexOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec4<f32>,
  @location(3) @interpolate(flat) emissive: vec3<f32>,
  @location(4) shadow_coord: vec3<f32>,
};`
          : `struct VertexOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) uv1: vec2<f32>,
  @location(4) color: vec4<f32>,
  @location(5) @interpolate(flat) emissive: vec3<f32>,
  @location(6) shadow_coord: vec3<f32>,
};`;

  const vsAssignOut = hasCustom
    ? `  out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
  out.world_pos = wp;
  out.local_pos = v.position;
  out.normal = wn;
  out.uv = v_uv;
  out.color = v.color;
  out.instance_id = inst;
  out.uv1 = v_uv1;
  out.shadow_coord = vec3<f32>(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5, sp.z - 0.0018);`
    : storageOnly
      ? `  out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
  out.world_pos = wp;
  out.normal = wn;
  out.color = vec4<f32>(xform.color_metallic.rgb * v.color.rgb, xform.pbr_extra.w * v.color.a);
  out.shadow_coord = vec3<f32>(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5, sp.z - 0.0018);
  out.instance_id = inst;`
      : useStorageMat
        ? `  out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
  out.world_pos = wp;
  out.normal = wn;
  out.uv = v_uv;
  out.uv1 = v_uv1;
  out.color = vec4<f32>(xform.color_metallic.rgb * v.color.rgb, xform.pbr_extra.w * v.color.a);
  out.shadow_coord = vec3<f32>(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5, sp.z - 0.0018);
  out.instance_id = inst;`
        : noMaps
          ? `  out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
  out.world_pos = wp;
  out.normal = wn;
  out.color = vec4<f32>(material.base_color_opacity.rgb * xform.color_metallic.rgb * v.color.rgb, material.base_color_opacity.w * v.color.a);
  out.emissive = material.emissive_roughness.rgb + xform.emission_roughness.rgb;
  out.shadow_coord = vec3<f32>(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5, sp.z - 0.0018);`
          : `  out.clip_pos = frame.view_proj * vec4<f32>(wp, 1.0);
  out.world_pos = wp;
  out.normal = wn;
  out.uv = v_uv;
  out.uv1 = v_uv1;
  out.color = vec4<f32>(material.base_color_opacity.rgb * xform.color_metallic.rgb * v.color.rgb, material.base_color_opacity.w * v.color.a);
  out.emissive = material.emissive_roughness.rgb + xform.emission_roughness.rgb;
  out.shadow_coord = vec3<f32>(sp.x * 0.5 + 0.5, 0.5 - sp.y * 0.5, sp.z - 0.0018);`;

  const texFetchBlock = noMaps
    ? `  let albedo_tex = half4(half(1.0));
  let normal_tex = half3(half(0.0), half(0.0), half(1.0));
  let orm_tex = half4(half(1.0));
  let detail_tex = half4(half(1.0));`
    : hasCustom
      ? `  let uv_mask = u32(material.extra_factors.z + 0.5);
  let uv_albedo = select(inp.uv, inp.uv1, (uv_mask & 1u) != 0u);
  let uv_normal = select(inp.uv, inp.uv1, (uv_mask & 2u) != 0u);
  let uv_orm = select(inp.uv, inp.uv1, (uv_mask & 4u) != 0u);
  let uv_detail = select(inp.uv, inp.uv1, (uv_mask & 8u) != 0u);
  let albedo_tex = half4(textureSample(flint_albedo_tex, flint_sampler, uv_albedo));
  let normal_tex = half3(textureSample(flint_normal_tex, flint_sampler, uv_normal).xyz) * half(2.0) - half3(half(1.0));
  let orm_tex = half4(textureSample(flint_orm_tex, flint_sampler, uv_orm));
  let detail_tex = half4(textureSample(flint_detail_tex, flint_sampler, uv_detail));`
      : `  let uv_mask = select(0u, u32(material.extra_factors.z + 0.5), HAS_UV1);
  var albedo_tex = half4(half(1.0));
  if (HAS_ALBEDO_MAP) {
    let uv_albedo = select(inp.uv, inp.uv1, (uv_mask & 1u) != 0u);
    albedo_tex = half4(textureSample(flint_albedo_tex, flint_sampler, uv_albedo));
  }
  var normal_tex = half3(half(0.0), half(0.0), half(1.0));
  if (HAS_NORMAL_MAP) {
    let uv_normal = select(inp.uv, inp.uv1, (uv_mask & 2u) != 0u);
    let raw_n = textureSample(flint_normal_tex, flint_sampler, uv_normal);
    if (HAS_BC5_NORMAL${useStorageMat ? "" : " || material.uv_scale_flags.w >= 2.0"}) {
      let n_xy = half2(raw_n.xy) * half(2.0) - half2(half(1.0));
      normal_tex = half3(n_xy, sqrt(max(half(0.0), half(1.0) - dot(n_xy, n_xy))));
    } else {
      normal_tex = half3(raw_n.xyz) * half(2.0) - half3(half(1.0));
    }
  }
  var orm_tex = half4(half(1.0));
  if (HAS_ORM_MAP) {
    let uv_orm = select(inp.uv, inp.uv1, (uv_mask & 4u) != 0u);
    orm_tex = half4(textureSample(flint_orm_tex, flint_sampler, uv_orm));
  }
  var detail_tex = half4(half(1.0));
  if (HAS_DETAIL_MAP) {
    let uv_detail = select(inp.uv, inp.uv1, (uv_mask & 8u) != 0u);
    detail_tex = half4(textureSample(flint_detail_tex, flint_sampler, uv_detail));
  }`;

  const body = `
${vertexInDecl}
${vertexOutDecl}

fn flint_decode_oct_normal(e: vec2<f32>) -> vec3<f32> {
  var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    let sx = select(-1.0, 1.0, v.x >= 0.0);
    let sy = select(-1.0, 1.0, v.y >= 0.0);
    v = vec3<f32>((1.0 - abs(v.y)) * sx, (1.0 - abs(v.x)) * sy, v.z);
  }
  return normalize(v);
}

@vertex
fn vs_main(v: VertexIn, @builtin(instance_index) inst: u32) -> VertexOut {
  let xform = draw_transforms[inst];
  var wp = (xform.model * vec4<f32>(v.position, 1.0)).xyz;
  let local_n = flint_decode_oct_normal(v.oct_normal);
  let wn = normalize((xform.model * vec4<f32>(local_n, 0.0)).xyz);
  ${noMaps ? "" : useStorageMat ? `let v_uv = v.uv;
  let v_uv1 = v.uv1;` : `let v_uv = v.uv * material.uv_scale_flags.xy;
  let v_uv1 = v.uv1 * material.uv_scale_flags.xy;`}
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
  let sp = frame.light_view_proj * vec4<f32>(wp + wn * 0.03, 1.0);
  var out: VertexOut;
${vsAssignOut}
  return out;
}

fn flint_thin_film_iridescence(cos_theta: half, strength: half) -> half3 {
  if (strength <= half(0.001)) { return half3(half(1.0)); }
  let phase = (half(1.0) - clamp(cos_theta, half(0.0), half(1.0))) * half(6.2831853);
  let shift = half3(
    half(0.5) + half(0.5) * cos(phase),
    half(0.5) + half(0.5) * cos(phase + half(2.094)),
    half(0.5) + half(0.5) * cos(phase + half(4.188)),
  );
  return mix(half3(half(1.0)), shift * half(1.35), clamp(strength, half(0.0), half(1.0)));
}

fn flint_eval_sh9(d: half3) -> half3 {
  // L2 9-band spherical harmonics irradiance evaluation matching WebGL2 probe SH9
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

fn flint_eval_pmrem_env(d: half3, roughness: half) -> half3 {
  // Prefiltered multi-roughness environment cubemap / sky+SH9 specular lobe matching Tier-0 IBL
  let sky_t = clamp(d.y * half(0.5) + half(0.5), half(0.0001), half(1.0));
  let sky_col = mix(half3(frame.sky_horizon.rgb), half3(frame.sky_zenith.rgb), pow(sky_t, mix(half(0.65), half(1.15), roughness)));
  var env_base = sky_col;
  ${hasCustom ? `if (frame.ibl_params.x > 0.5) {
    let sh_dir = flint_eval_sh9(d);
    let sh_avg = max(half3(frame.ibl_sh[0].rgb) * half(0.282095), half3(half(0.0)));
    env_base = mix(sh_dir, sh_avg, clamp(roughness * roughness, half(0.0), half(1.0))) * half(frame.ibl_params.y);
  }` : `if (HAS_IBL_SH && frame.ibl_params.x > 0.5) {
    let sh_dir = flint_eval_sh9(d);
    let sh_avg = max(half3(frame.ibl_sh[0].rgb) * half(0.282095), half3(half(0.0)));
    env_base = mix(sh_dir, sh_avg, clamp(roughness * roughness, half(0.0), half(1.0))) * half(frame.ibl_params.y);
  }`}
  let sun_d = max(dot(d, half3(frame.sun_dir_strength.xyz)), half(0.0));
  let sun_lobe = select(
    half(0.0),
    pow(max(sun_d, half(0.0001)), mix(half(128.0), half(4.0), roughness)) * (half(1.0) - roughness * half(0.85)) * half(0.45),
    sun_d > half(0.001),
  );
  return env_base + half3(frame.sun_color_env.rgb) * sun_lobe;
}

${isOit ? `struct FlintOitOut {
  @location(0) accum: vec4<f32>,
  @location(1) reveal: vec4<f32>,
};` : ""}

@fragment
fn fs_main(inp: VertexOut${sectionClip ? ", @builtin(front_facing) front_facing: bool" : ""}) -> ${isOit ? "FlintOitOut" : "@location(0) vec4<f32>"} {
  ${options.mainPass ? "" : `if (frame.water_clip.x > 0.5 && inp.world_pos.y < frame.water_clip.y) {
    discard;
  }`}
  let to_eye = frame.eye_time.xyz - inp.world_pos;
  let eye_dist_sq = dot(to_eye, to_eye);
  let inv_eye_dist = inverseSqrt(max(eye_dist_sq, 1e-12));
  let V_f32 = to_eye * inv_eye_dist;
  let V = half3(V_f32);
  var N = half3(normalize(inp.normal));
${texFetchBlock}
  ${hasCustom ? `let xform = draw_transforms[inp.instance_id];
  var base_color = half3(material.base_color_opacity.rgb * xform.color_metallic.rgb * inp.color.rgb) * albedo_tex.rgb;
  var emissive = half3(material.emissive_roughness.rgb + xform.emission_roughness.rgb);
  var opacity = half(material.base_color_opacity.w * inp.color.a) * albedo_tex.a;
  var roughness = clamp(half(material.emissive_roughness.w) * orm_tex.g, half(0.04), half(1.0));
  var metallic = clamp(half(material.metallic_coat_irid_sss.x) * orm_tex.b, half(0.0), half(1.0));
  if (material.extra_factors.w > 0.5) {
    emissive = emissive * detail_tex.rgb;
  }
  let occlusion = mix(half(1.0), orm_tex.r, clamp(half(material.extra_factors.y), half(0.0), half(1.0)));
  var clearcoat = half(material.metallic_coat_irid_sss.y);
  var clearcoat_rough = clamp(half(material.coat_extra.x), half(0.04), half(1.0));
  let spec_factor = clamp(half(material.extra_factors.x), half(0.0), half(2.0));
  let sheen_col = half3(material.sheen_spec.rgb);
  let sheen_rough = clamp(half(material.sheen_spec.w), half(0.05), half(1.0));
  let spot_sh_w = clamp(half(material.coat_extra.y), half(0.0), half(1.0));` : useStorageMat ? `let xform = draw_transforms[inp.instance_id];
  var base_color = half3(inp.color.rgb) * albedo_tex.rgb;
  var emissive = half3(xform.emission_roughness.rgb);
  var opacity = half(inp.color.a) * albedo_tex.a;
  var roughness = clamp(half(xform.emission_roughness.w) * orm_tex.g, half(0.04), half(1.0));
  var metallic = clamp(half(xform.color_metallic.w) * orm_tex.b, half(0.0), half(1.0));
  ${storageOnly ? "" : `if (HAS_DETAIL_MAP) {
    emissive = emissive * detail_tex.rgb;
  }`}
  let occlusion = select(half(1.0), orm_tex.r, HAS_ORM_MAP);
  var clearcoat = half(xform.pbr_extra.x);
  var clearcoat_rough = clamp(half(xform.pbr_extra.y), half(0.04), half(1.0));
  let spec_factor = clamp(half(xform.pbr_extra.z), half(0.0), half(2.0));
  let sheen_col = half3(half(0.0));
  let sheen_rough = half(0.5);
  let spot_sh_w = half(0.85);` : `var base_color = half3(inp.color.rgb) * albedo_tex.rgb;
  var emissive = half3(inp.emissive);
  var opacity = half(inp.color.a) * albedo_tex.a;
  ${noMaps ? "" : `if (HAS_ALBEDO_MAP && material.coat_extra.z > 0.001 && f32(albedo_tex.a) < material.coat_extra.z) {
    discard;
  }`}
  var roughness = clamp(half(material.emissive_roughness.w) * orm_tex.g, half(0.04), half(1.0));
  var metallic = clamp(half(material.metallic_coat_irid_sss.x) * orm_tex.b, half(0.0), half(1.0));
  if (HAS_DETAIL_MAP && material.extra_factors.w > 0.5 && material.coat_extra.w <= 0.001) {
    emissive = emissive * detail_tex.rgb;
  }
  let occlusion = select(half(1.0), mix(half(1.0), orm_tex.r, clamp(half(material.extra_factors.y), half(0.0), half(1.0))), HAS_ORM_MAP);
  var clearcoat = half(material.metallic_coat_irid_sss.y);
  var clearcoat_rough = clamp(half(material.coat_extra.x), half(0.04), half(1.0));
  let spec_factor = clamp(half(material.extra_factors.x), half(0.0), half(2.0));
  let sheen_col = half3(material.sheen_spec.rgb);
  let sheen_rough = clamp(half(material.sheen_spec.w), half(0.05), half(1.0));
  let spot_sh_w = clamp(half(material.coat_extra.y), half(0.0), half(1.0));`}

  ${
    hasCustom
      ? `
  var sinp: FlintSurfaceIn;
  sinp.world_pos = inp.world_pos;
  sinp.local_pos = inp.local_pos;
  sinp.normal = vec3<f32>(N);
  sinp.uv = inp.uv;
  sinp.ddx_uv = dpdx(inp.uv);
  sinp.ddy_uv = dpdy(inp.uv);
  sinp.view_dir = V_f32;
  sinp.time = frame.eye_time.w;
  sinp.color = vec3<f32>(base_color);
  sinp.values = vec3<f32>(f32(roughness), f32(metallic), f32(orm_tex.r));
  sinp.has_texture = material.uv_scale_flags.z > 0.5;
  sinp.has_normal_tex = material.uv_scale_flags.w > 0.5;
  sinp.has_orm_tex = (material.uv_scale_flags.z - floor(material.uv_scale_flags.z)) > 0.1;
  sinp.has_detail_tex = (material.uv_scale_flags.w - floor(material.uv_scale_flags.w)) > 0.1;
  sinp.albedo_tex = select(0xFFFFu, 1u, sinp.has_texture);
  sinp.normal_tex = select(0xFFFFu, 5u, sinp.has_normal_tex);
  sinp.orm_tex = select(0xFFFFu, 6u, sinp.has_orm_tex);
  sinp.detail_tex = select(0xFFFFu, 7u, sinp.has_detail_tex);
  sinp.vertex_ao = f32(orm_tex.r);
  sinp.instance_id = inp.instance_id;
  sinp.material_id = 0u;
  sinp.camera_pos = frame.eye_time.xyz;
  let cs = flint_eval_surface(sinp);
  base_color = half3(cs.base_color);
  roughness = half(cs.roughness);
  metallic = half(cs.metallic);
  emissive = half3(cs.emissive);
  opacity = half(cs.opacity);
  clearcoat = half(cs.clearcoat);
  clearcoat_rough = half(cs.clearcoat_roughness);
  if (dot(cs.normal_ts.xy, cs.normal_ts.xy) > 1e-6) {
    let nf = vec3<f32>(N);
    let up_ref = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(nf.y) > 0.95);
    let T = normalize(cross(up_ref, nf));
    let B = cross(nf, T);
    N = half3(normalize(T * cs.normal_ts.x + B * cs.normal_ts.y + nf * max(0.01, cs.normal_ts.z)));
  }
  `
      : storageOnly ? "" : `
  if (HAS_NORMAL_MAP && ${useStorageMat ? "true" : "material.uv_scale_flags.w > 0.5"} && dot(normal_tex.xy, normal_tex.xy) > half(0.0001)) {
    let up_ref = select(half3(half(0.0), half(1.0), half(0.0)), half3(half(1.0), half(0.0), half(0.0)), abs(N.y) > half(0.95));
    let T = normalize(cross(up_ref, N));
    let B = cross(N, T);
    N = normalize(T * normal_tex.x + B * normal_tex.y + N * max(half(0.01), normal_tex.z));
  }
  `
  }

  // Forward+ PBR + thin-film iridescence + wrapped SSS + clearcoat (GGX D subnormal-safe in f16)
  let L = half3(frame.sun_dir_strength.xyz);
  let H = normalize(L + V);
  let ndl = max(dot(N, L), half(0.0));
  let ndv = max(dot(N, V), half(0.001));
  let ndh = max(dot(N, H), half(0.0));
  let alpha = roughness * roughness;
  let a2 = max(half(0.001), alpha * alpha);
  let denom = ndh * ndh * (a2 - half(1.0)) + half(1.0);
  let r_d = alpha / max(denom, half(0.001));
  let D = (r_d * r_d) * half(0.3183099);
  let f0_base = mix(half3(half(0.04) * spec_factor), base_color, metallic);
  let irid = ${simple || useStorageMat ? "half3(half(1.0))" : hasCustom ? "flint_thin_film_iridescence(ndv, half(material.metallic_coat_irid_sss.z))" : "select(flint_thin_film_iridescence(ndv, half(material.metallic_coat_irid_sss.z)), half3(half(1.0)), HAS_FAST_LOBE)"};
  let f0_irid = f0_base * irid;
  let omhv = half(1.0) - max(dot(H, V), half(0.0));
  let omhv2 = omhv * omhv;
  let F = f0_irid + (half3(half(1.0)) - f0_irid) * (omhv2 * omhv2 * omhv);
  let diff = base_color * (half(1.0) - metallic) * half(0.3183099);
  let spec = D * F * half(0.25);

  // Directional sun 4-tap PCF shadow map using hoisted ortho shadow_coord from vs_main
  // Uses textureSampleCompareLevel gated on front-facing/in-bounds pixels (back-facing pixels skip all 4 PCF taps!)
  var sun_shadow = half(1.0);
  if (${hasCustom ? "frame.viewport_fog.w > 0.5" : "HAS_SHADOWS && frame.viewport_fog.w > 0.5"}) {
    let suv = inp.shadow_coord.xy;
    let sz = inp.shadow_coord.z;
    let in_bounds = suv.x > 0.002 && suv.x < 0.998 && suv.y > 0.002 && suv.y < 0.998 && sz > 0.0 && sz < 1.0;
    if (in_bounds && (ndl > half(0.0) || ${hasCustom ? "frame.lookdev_toon.x > 0.01 || frame.sky_zenith.w > 0.0" : "HAS_TOON || HAS_SPOT_SHADOWS"})) {
      let texel = 1.0 / 1024.0;
      let sz_c = clamp(sz, 0.0, 1.0);
      let s0 = ${compareShadow}(shadow_map, shadow_sampler, clamp(suv + vec2<f32>(-texel, -texel), vec2<f32>(0.0), vec2<f32>(1.0)), sz_c);
      let s1 = ${compareShadow}(shadow_map, shadow_sampler, clamp(suv + vec2<f32>( texel, -texel), vec2<f32>(0.0), vec2<f32>(1.0)), sz_c);
      let s2 = ${compareShadow}(shadow_map, shadow_sampler, clamp(suv + vec2<f32>(-texel,  texel), vec2<f32>(0.0), vec2<f32>(1.0)), sz_c);
      let s3 = ${compareShadow}(shadow_map, shadow_sampler, clamp(suv + vec2<f32>( texel,  texel), vec2<f32>(0.0), vec2<f32>(1.0)), sz_c);
      sun_shadow = half((s0 + s1 + s2 + s3) * 0.25);
    }
  }

  // Wrapped subsurface scattering + optional lookdevToon quantized cel ramp
  let sss_w = ${simple || useStorageMat ? "half(0.0)" : hasCustom ? "clamp(half(material.metallic_coat_irid_sss.w), half(0.0), half(1.0))" : "select(clamp(half(material.metallic_coat_irid_sss.w), half(0.0), half(1.0)), half(0.0), HAS_FAST_LOBE)"};
  let wrap_ndl = max(half(0.0), (dot(N, L) + sss_w) / (half(1.0) + sss_w));
  var eff_ndl = mix(ndl, wrap_ndl, sss_w * half(0.5));
  if (${hasCustom ? "frame.lookdev_toon.x > 0.01" : "HAS_TOON && frame.lookdev_toon.x > 0.01"}) {
    let bands = max(half(2.0), half(frame.lookdev_toon.y));
    let q_ndl = floor(eff_ndl * bands + half(0.35)) / bands;
    eff_ndl = mix(eff_ndl, clamp(q_ndl, half(0.08), half(1.0)), clamp(half(frame.lookdev_toon.x), half(0.0), half(1.0)));
  }
  let sun_rgb = half3(frame.sun_color_env.rgb);
  var color = (diff * eff_ndl + spec * ndl) * sun_rgb * (half(frame.sun_dir_strength.w) * sun_shadow);

  // Sheen (Charlie/velvet grazing cloth lobe)
  ${simple || useStorageMat ? "if (false) {" : hasCustom ? "if (dot(sheen_col, sheen_col) > half(0.0001)) {" : "if (!HAS_FAST_LOBE && dot(sheen_col, sheen_col) > half(0.0001)) {"}
    let inv_r = half(1.0) / max(half(0.05), sheen_rough);
    let sin2h = max(half(0.0001), half(1.0) - ndh * ndh);
    let sheen_d = (half(2.0) + inv_r) * pow(sin2h, inv_r * half(0.5)) * half(0.15915494);
    let sheen_v = half(1.0) / (half(4.0) * (ndl + ndv - ndl * ndv + half(0.001)));
    color += sheen_col * (sheen_d * sheen_v * ndl * sun_shadow) * sun_rgb;
  }
  // Clearcoat specular lobe
  if (clearcoat > half(0.01)) {
    let ca2 = max(half(0.001), clearcoat_rough * clearcoat_rough);
    let cd = ndh * ndh * (ca2 - half(1.0)) + half(1.0);
    let r_cd = clearcoat_rough / max(cd, half(0.001));
    color += half3(clearcoat * (r_cd * r_cd) * half(0.3183099 * 0.25) * ndl * sun_shadow) * sun_rgb;
  }

  // Forward+ 128-bit bitmask clustered punctual lights with wave-uniform subgroupOr + early backface reject
  if (${hasCustom ? "true" : "HAS_LIGHTS"}) {
    let total_lights = min(u32(frame.sky_zenith.w), 128u);
    if (total_lights > 0u) {
      let nx = max(1u, cluster_params.grid.x);
      let ny = max(1u, cluster_params.grid.y);
      let nz = max(1u, cluster_params.grid.z);
      let uv_scr = clamp(inp.clip_pos.xy * frame.viewport_fog.xy, vec2<f32>(0.0), vec2<f32>(0.9999));
      let cx = min(nx - 1u, u32(uv_scr.x * f32(nx)));
      let cy = min(ny - 1u, u32(uv_scr.y * f32(ny)));
      let is_ortho = cluster_params.view[0].w > 0.5;
      let frag_depth = select(
        (1.0 / max(inp.clip_pos.w, 1e-6)) * cluster_params.view[3].w,
        cluster_params.view[0].z * inp.world_pos.x + cluster_params.view[1].z * inp.world_pos.y + cluster_params.view[2].z * inp.world_pos.z + cluster_params.view[3].z,
        is_ortho,
      );
      let near_p = max(0.01, cluster_params.proj_info.x);
      let cz_f = log2(max(frag_depth, near_p)) * cluster_params.proj_info.z + cluster_params.proj_info.w;
      let cz = clamp(u32(max(cz_f, 0.0)), 0u, nz - 1u);
      let cluster_id = cx + cy * nx + cz * nx * ny;
      var mask = cluster_masks[cluster_id];
      if (cluster_params.grid.w == 0u) {
        mask = vec4<u32>(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
      }
      ${useSubgroups ? `mask = vec4<u32>(
        subgroupOr(mask.x),
        subgroupOr(mask.y),
        subgroupOr(mask.z),
        subgroupOr(mask.w),
      );` : ""}
      let N_f32 = vec3<f32>(N);
      for (var wi = 0u; wi < 4u; wi = wi + 1u) {
        var bits = mask[wi];
        let base_idx = wi << 5u;
        while (bits != 0u) {
          let bit = countTrailingZeros(bits);
          bits = bits & (bits - 1u);
          let light_idx = base_idx + bit;
          if (light_idx >= total_lights) { break; }
          let pos_r2 = lights[light_idx].pos_radius;
          let to_l = pos_r2.xyz - inp.world_pos;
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
                  spot_atten = spot_atten * mix(half(1.0), sun_shadow, spot_sh_w);
                }
              }
              let col_invr = lights[light_idx].color_intensity;
              let fall = max(half(0.0), half(1.0) - half((dist_sq * inv_dist) * col_invr.w));
              let atten = spot_atten * (fall * fall) / (half(1.0) + half(dist_sq * 0.25));
              if (atten > half(0.0001)) {
                let lH = normalize(ld + V);
                let l_ndh = max(dot(N, lH), half(0.0));
                let l_denom = l_ndh * l_ndh * (a2 - half(1.0)) + half(1.0);
                let l_rd = alpha / max(l_denom, half(0.001));
                let l_D = (l_rd * l_rd) * half(0.3183099);
                let l_om = half(1.0) - max(dot(lH, V), half(0.0));
                let l_om2 = l_om * l_om;
                let l_F = f0_irid + (half3(half(1.0)) - f0_irid) * (l_om2 * l_om2 * l_om);
                let l_spec = l_D * l_F * half(0.25);
                color += (diff + l_spec) * half3(col_invr.rgb) * (atten * l_ndl);
              }
            }
          }
        }
      }
    }
  }

  // IBL SH9 probe irradiance + PMREM prefiltered cubemap specular IBL + occlusion
  let hemi_fallback = mix(half3(frame.sky_horizon.rgb), half3(frame.sky_zenith.rgb), clamp(N.y * half(0.5) + half(0.5), half(0.0), half(1.0)));
  var sh_irr = hemi_fallback;
  if (${hasCustom ? "frame.ibl_params.x > 0.5" : "HAS_IBL_SH && frame.ibl_params.x > 0.5"}) {
    sh_irr = flint_eval_sh9(N) * half(frame.ibl_params.y);
  }
  let R = reflect(-V, N);
  let env_refl = flint_eval_pmrem_env(R, roughness);
  let omv = half(1.0) - ndv;
  let omv2 = omv * omv;
  let omv5 = omv2 * omv2 * omv;
  let env_fresnel = f0_base + (max(half3(half(1.0) - roughness), f0_base) - f0_base) * omv5;
  let env_w = half(frame.sun_color_env.w) * occlusion;
  color += base_color * (half(1.0) - metallic) * sh_irr * env_w;
  color += env_fresnel * env_refl * env_w;

  ${(storageOnly || useStorageMat) ? "" : `
  // UV1 Baked Architectural GI Lightmap (Gap #1)
  if (${hasCustom ? "true" : "HAS_DETAIL_MAP"} && material.coat_extra.w > 0.001) {
    color += base_color * (half(1.0) - metallic) * detail_tex.rgb * half(material.coat_extra.w);
  }
  // Back-Lit Botanical Foliage & Sheer-Curtain Translucency (Gap #6)
  let trans_w = half(material.metallic_coat_irid_sss.w);
  if (trans_w > half(0.001)) {
    let back_l = pow(max(dot(V, -L), half(0.0)), half(3.0)) * half(0.65) + max(dot(-N, L), half(0.0)) * half(0.35);
    color += base_color * sun_rgb * (back_l * trans_w * half(frame.sun_dir_strength.w));
  }
  // Architectural Box-Projected Glass & Glazing Fresnel Reflection (Gap #3) + BIM X-Ray Ghosting (< 0)
  let glass_w = half(material.metallic_coat_irid_sss.z);
  if (glass_w > half(0.001)) {
    let fres_g2 = half(0.07) + half(0.93) * omv5;
    let refl_g2 = flint_eval_pmrem_env(R, half(0.05));
    color = mix(color, refl_g2 * half(1.22) + color * half(0.25), clamp(fres_g2 * glass_w, half(0.0), half(0.94)));
    opacity = max(opacity, clamp(fres_g2 * glass_w * half(0.86), half(0.0), half(0.94)));
  } else if (glass_w < half(-0.001)) {
    let xray_w = clamp(-glass_w, half(0.0), half(1.0));
    let rim_x = omv2;
    let ghost_col = mix(base_color * half(0.22), base_color * half(0.95) + half3(half(0.16), half(0.46), half(0.72)), rim_x);
    color = mix(color, ghost_col, xray_w);
    opacity = mix(opacity, clamp(opacity * (half(0.22) + half(0.78) * rim_x), half(0.06), half(0.88)), xray_w);
  }
  `}

  if (${hasCustom ? "frame.lookdev_toon.x > 0.01 && frame.lookdev_toon.z > 0.001" : "HAS_TOON && frame.lookdev_toon.x > 0.01 && frame.lookdev_toon.z > 0.001"}) {
    let rim = (omv2 * omv) * half(frame.lookdev_toon.z * frame.lookdev_toon.x);
    color += sun_rgb * rim * half(0.45);
  }
  if (${hasCustom ? "frame.lookdev_glass.x > 0.5" : "HAS_GLASS && frame.lookdev_glass.x > 0.5"}) {
    let ior = max(half(1.01), half(frame.lookdev_glass.y));
    let r_ior = (ior - half(1.0)) / (ior + half(1.0));
    let f0_g = r_ior * r_ior;
    let fres_g = f0_g + (half(1.0) - f0_g) * omv5;
    let refr_dir = refract(-V, N, half(1.0) / ior);
    let refr_n = select(R, normalize(refr_dir), dot(refr_dir, refr_dir) > half(0.01));
    let refr_col = flint_eval_pmrem_env(refr_n, roughness * half(0.5));
    color = mix(refr_col * base_color, env_refl + color * half(0.35), clamp(fres_g, half(0.05), half(0.98)));
    opacity = max(opacity * half(0.35), fres_g);
  }
  color += emissive;

  // Exponential aerial distance fog with subtle Mie sun scatter
  if (${hasCustom ? "frame.viewport_fog.z > 0.00001" : "HAS_FOG && frame.viewport_fog.z > 0.00001"}) {
    let fog_dist = eye_dist_sq * inv_eye_dist;
    let fog_t = half(1.0) - exp(-min(half(fog_dist * frame.viewport_fog.z), half(20.0)));
    let m_dot = max(dot(-V, L), half(0.0));
    let m2 = m_dot * m_dot;
    let mie = (m2 * m2 * m2) * half(0.25);
    let fog_col = half3(frame.sky_horizon.rgb) + sun_rgb * (mie * half(frame.sun_dir_strength.w * 0.2));
    color = mix(color, fog_col, clamp(fog_t, half(0.0), half(0.92)));
  }
  ${options.captureColor ? "color = base_color;" : ""}
  ${sectionClip ? `// Apply section capping after texture sampling and subgroup operations.
  if (frame.section_min.w > 0.5) {
    if (any(inp.world_pos < frame.section_min.xyz) || any(inp.world_pos > frame.section_max.xyz)) {
      discard;
    }
    if (frame.section_max.w > 0.01) {
      let d_min = inp.world_pos - frame.section_min.xyz;
      let d_max = frame.section_max.xyz - inp.world_pos;
      let dx_p = min(d_min.x, d_max.x);
      let dy_p = min(d_min.y, d_max.y);
      let dz_p = min(d_min.z, d_max.z);
      let plane_dist = min(min(dx_p, dy_p), dz_p);
      let rim_band = 1.0 - smoothstep(0.006, 0.035, plane_dist);
      let poche_w = clamp(frame.section_max.w, 0.0, 1.0);
      if (!front_facing) {
        let is_y_cut = (dy_p <= min(dx_p, dz_p));
        let is_x_cut = (dx_p <= dz_p);
        let u_p = select(select(inp.world_pos.x, inp.world_pos.z, is_x_cut), inp.world_pos.x, is_y_cut);
        let v_p = select(inp.world_pos.y, inp.world_pos.z, is_y_cut);
        // Crisp 45-degree architectural ANSI-31 diagonal cut hatching
        let diag45 = fract((u_p + v_p) * 9.5);
        let line_w = smoothstep(0.09, 0.15, diag45) * (1.0 - smoothstep(0.24, 0.30, diag45));
        let sub_diag = fract((u_p + v_p) * 19.0);
        let fine_w = smoothstep(0.45, 0.50, sub_diag) * (1.0 - smoothstep(0.54, 0.59, sub_diag)) * 0.25;
        let poche_base = vec3<f32>(0.15, 0.19, 0.25);
        let poche_hatch = vec3<f32>(0.34, 0.42, 0.52);
        var poche_col = mix(poche_base, poche_hatch, clamp(line_w + fine_w, 0.0, 1.0));
        // Sharp dark-ink + glowing-amber cut-profile rim right along the 6-plane intersection
        let amber_core = 1.0 - smoothstep(0.0, 0.015, plane_dist);
        let rim_col = mix(vec3<f32>(0.04, 0.05, 0.07), vec3<f32>(1.42, 0.66, 0.11), amber_core);
        poche_col = mix(poche_col, rim_col, rim_band * poche_w);
        ${isOit ? `let cap_z = (eye_dist_sq * inv_eye_dist) / 200.0;
        let cap_z2 = cap_z * cap_z;
        let cap_w = clamp(0.03 / (1e-5 + cap_z2 * cap_z2), 0.01, 3000.0);
        var oit_cap: FlintOitOut;
        oit_cap.accum = vec4<f32>(poche_col * cap_w, cap_w);
        oit_cap.reveal = vec4<f32>(1.0, 1.0, 1.0, 1.0);
        return oit_cap;` : `return vec4<f32>(poche_col, 1.0);`}
      } else if (rim_band > 0.001) {
        let ink_edge = 1.0 - smoothstep(0.014, 0.035, plane_dist);
        let amber_core = 1.0 - smoothstep(0.0, 0.014, plane_dist);
        let rim_tint = mix(vec3<f32>(0.04, 0.05, 0.08), vec3<f32>(1.48, 0.70, 0.12), amber_core);
        color = mix(color, half3(rim_tint), half(clamp(ink_edge * poche_w, 0.0, 0.96)));
      }
    }
  }` : ""}
  ${isOit ? `let oit_a = clamp(f32(opacity), 0.0, 1.0);
  let oit_z_norm = (eye_dist_sq * inv_eye_dist) / 200.0;
  let oit_z2 = oit_z_norm * oit_z_norm;
  let oit_w = oit_a * clamp(0.03 / (1e-5 + oit_z2 * oit_z2), 0.01, 3000.0);
  let oit_rgb = vec3<f32>(max(color, half3(half(0.0))));
  var oit_out: FlintOitOut;
  oit_out.accum = vec4<f32>(oit_rgb * oit_a * oit_w, oit_a * oit_w);
  oit_out.reveal = vec4<f32>(oit_a, oit_a, oit_a, oit_a);
  return oit_out;` : `return vec4<f32>(vec3<f32>(max(color, half3(half(0.0)))), f32(opacity));`}
}
`;

  return {
    code: `${prelude}\n${defaultSurfaceAbi}\n${hasCustom ? snippet : ""}\n${body}`,
    hasCustom,
    f16: useF16,
    shaderName: options.name || (hasCustom ? "custom_wgsl" : "default_pbr_wgsl"),
  };
}

/**
 * Probes WebGPU Tier-1 availability while respecting `?flintBackend=webgpu|webgl2`.
 */
async function probeWebGPUBackend({ preferredBackend = "webgpu", profile = false } = {}) {
  const pref = String(preferredBackend || "webgpu").toLowerCase();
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
    for (const feat of [
      "rg11b10ufloat-renderable",
      "shader-f16",
      "subgroups",
      "texture-compression-bc",
      "texture-compression-etc2",
      "texture-compression-astc",
      "float32-filterable",
      "indirect-first-instance",
    ]) {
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
 * Join GPU pass intervals to host notifications without mixing clock origins.
 * Each sequence number describes one sample (a frame or a batch). Missing
 * samples invalidate occupancy, but the change in delivery delay is still
 * meaningful. Keep GPU timestamps as integers until after subtraction.
 */
function createFlintGpuTimeline() {
  let previous = null;
  return function observe(sequence, beginNs, endNs, activeMs, notifiedMs) {
    if (!Number.isSafeInteger(sequence) || !Number.isFinite(notifiedMs) ||
        typeof beginNs !== "bigint" || typeof endNs !== "bigint" ||
        beginNs <= 0n || endNs <= beginNs || !Number.isFinite(activeMs) || activeMs < 0 ||
        (previous && (sequence <= previous.sequence || notifiedMs < previous.notifiedMs))) return null;
    const spanMs = Number(endNs - beginNs) / 1e6;
    const valid = previous && beginNs >= previous.endNs;
    const adjacent = valid && sequence === previous.sequence + 1;
    const gpuIntervalMs = valid ? Number(endNs - previous.endNs) / 1e6 : null;
    const notificationIntervalMs = valid ? notifiedMs - previous.notifiedMs : null;
    const result = {
      sequence, spanMs, activeMs, gpuIntervalMs, notificationIntervalMs,
      deliveryDeltaMs: valid ? notificationIntervalMs - gpuIntervalMs : null,
      gapMs: adjacent ? Number(beginNs - previous.endNs) / 1e6 : null,
      busyFraction: adjacent ? Math.min(1, activeMs / gpuIntervalMs) : null,
    };
    previous = { sequence, endNs, notifiedMs };
    return result;
  };
}

/**
 * A GPUCanvasContext-compatible render target. The single offscreen texture
 * never acquires a swapchain image. Latest mode rotates one texture per
 * completion group, plus the newest ready image waiting for a display tick.
 * The queue orders the presentation copy before any reuse of its source.
 */
function createFlintPresentationContext(canvas, {
  mode = "latest", clock = globalThis, onPresent = null, maxPending = 3,
} = {}) {
  if (mode !== "offscreen" && mode !== "latest") throw new TypeError("Invalid presentation mode");
  if (!Number.isSafeInteger(maxPending) || maxPending < 1 || maxPending > 64)
    throw new RangeError("Invalid presentation depth");
  const live = mode === "latest";
  const surface = live ? canvas.getContext("webgpu") : null;
  if (live && !surface) throw new Error("WebGPU display unavailable");
  const slots = [];
  let config, current, ready, tick, fault, disposed = false, generation = 0, serial = 0;
  let newest = 0, width = 0, height = 0, waiter = null;
  const direct = new Set();
  let stats;
  function resetStats() {
    stats = { mode, rendered: 0, presented: 0, lastIndex: -1, fallbacks: 0,
      peakTextures: slots.length, backpressure: 0 };
  }
  resetStats();
  function getStats() {
    return { ...stats, superseded: live ? stats.rendered - stats.presented : 0 };
  }
  function check() {
    if (disposed) throw new Error("Presentation context disposed");
    if (fault) throw fault;
  }
  function wake() { waiter?.(); waiter = null; }
  function cancelTick() {
    if (tick != null) clock.cancelAnimationFrame?.(tick);
    tick = null;
  }
  function retire() {
    generation++;
    cancelTick();
    for (const slot of slots) slot.texture.destroy();
    slots.length = 0;
    ready = current = null;
    wake();
  }
  function configure(desc) {
    check();
    if (config) retire();
    if (live) surface.configure({ ...desc, usage:
      (desc.usage ?? GPUTextureUsage.RENDER_ATTACHMENT) | GPUTextureUsage.COPY_DST });
    config = { ...desc };
    width = canvas.width;
    height = canvas.height;
  }
  function resize() {
    if (width !== canvas.width || height !== canvas.height) {
      retire();
      width = canvas.width;
      height = canvas.height;
    }
  }
  function getCurrentTexture() {
    check();
    if (!config) throw new Error("Presentation context is unconfigured");
    resize();
    if (!current) {
      current = slots.find(s => !s.busy && s !== ready);
      if (!current) {
        if (slots.length >= maxPending + 1) throw new Error("Presentation queue full");
        const texture = config.device.createTexture({
          label: "Flint offscreen frame", size: [Math.max(width, 1), Math.max(height, 1)],
          format: config.format, viewFormats: config.viewFormats || [],
          usage: (config.usage ?? GPUTextureUsage.RENDER_ATTACHMENT) | GPUTextureUsage.COPY_SRC,
        });
        current = { texture, busy: false };
        slots.push(current);
        stats.peakTextures = Math.max(stats.peakTextures, slots.length);
      }
    }
    return current.texture;
  }
  function present() {
    tick = null;
    try {
      if (disposed || !ready) return;
      resize();
      if (!ready) return;
      const slot = ready;
      const device = config.device;
      const encoder = device.createCommandEncoder({ label: "Flint presentation" });
      encoder.copyTextureToTexture({ texture: slot.texture },
        { texture: surface.getCurrentTexture() }, [slot.texture.width, slot.texture.height]);
      device.queue.submit([encoder.finish()]);
      ready = null;
      stats.presented++;
      stats.lastIndex = slot.index;
      onPresent?.(slot.index, clock.performance.now());
    } catch (error) {
      fault = error;
    } finally { wake(); }
  }
  // Seal immediately before the scheduler registers its existing queue fence.
  function seal(index, count = 1) {
    check();
    if (!current) return null;
    stats.rendered += count;
    if (!live) { current = null; return null; }
    const ticket = { slot: current, generation, serial: ++serial, index };
    current.busy = true;
    current = null;
    return ticket;
  }
  function complete(ticket) {
    if (!ticket || disposed || ticket.generation !== generation) return;
    ticket.slot.busy = false;
    if (ticket.serial <= newest) return;
    newest = ticket.serial;
    ready = ticket.slot;
    ready.index = ticket.index;
    if (tick == null && clock.requestAnimationFrame) tick = clock.requestAnimationFrame(present);
    else if (!clock.requestAnimationFrame) present();
  }
  function hasSlot() {
    return !live || current != null || slots.length < maxPending + 1 ||
      slots.some(slot => !slot.busy && slot !== ready);
  }
  function canSubmit() {
    check();
    if (!live || (direct.size < maxPending && hasSlot())) return true;
    stats.backpressure++;
    return false;
  }
  function submitted() {
    const ticket = seal(stats.rendered);
    if (!ticket) return;
    const done = config.device.queue.onSubmittedWorkDone().then(() => complete(ticket))
      .catch(error => { fault = error; }).finally(() => direct.delete(done));
    direct.add(done);
  }
  // Bulk producers must include the last display copy in their drain. A
  // background document may suspend animation callbacks indefinitely.
  async function flush() {
    if (direct.size) await Promise.all(direct);
    check();
    if (!live) return;
    if (ready) {
      await new Promise(resolve => {
        const timeout = clock.setTimeout(() => {
          cancelTick();
          stats.fallbacks++;
          present();
        }, 150);
        waiter = () => { clock.clearTimeout(timeout); resolve(); };
      });
    }
    check();
    if (stats.presented) await config.device.queue.onSubmittedWorkDone();
  }
  function unconfigure() {
    retire();
    surface?.unconfigure?.();
    config = null;
  }
  return { canvas, mode, maxPending, configure, unconfigure, getCurrentTexture,
    seal, complete, canSubmit, submitted, flush, getStats, hasSlot,
    beginRun() {
      check();
      if (direct.size || ready || waiter) throw new Error("Flush pending presentation before bulk rendering");
      resetStats();
    },
    discard() { retire(); },
    dispose() { if (!disposed) { disposed = true; unconfigure(); } },
  };
}

/**
 * A display loop and a bounded, offline producer share one queue. The display
 * loop never waits for the GPU. Offline producers submit synchronously and
 * retire groups in FIFO order, including a partial last group.
 */
function createFlintFrameScheduler(queue, clock = globalThis, readGpuTiming = null, presentation = null) {
  let loop = null, running = false, disposed = false;

  function checkIdle() {
    if (disposed) throw new Error("Frame scheduler disposed");
    if (loop || running) throw new Error("Frame scheduler already active");
  }

  function startFrameLoop(draw) {
    checkIdle();
    if (typeof draw !== "function") throw new TypeError("Expected a frame callback");
    let handle;
    function stop() {
      if (loop !== stop) return;
      loop = null;
      clock.cancelAnimationFrame(handle);
    }
    function tick(now) {
      if (loop !== stop) return;
      try {
        if (draw(now) === false) stop();
        if (loop === stop) handle = clock.requestAnimationFrame(tick);
      } catch (error) {
        stop();
        throw error;
      }
    }
    handle = clock.requestAnimationFrame(tick);
    loop = stop;
    return stop;
  }

  let scheduling = null, endpoint = null;
  // Capture the association synchronously. GPU mapping and queue completion
  // can then resolve in either order, even after another run has started.
  function captureEndpoint() {
    const batch = endpoint;
    if (!batch) return null;
    batch.tracked = true;
    return (begin, end, activeMs) => {
      if (disposed) return;
      batch.gpu = { begin, end, activeMs };
      if (batch.completedAt !== undefined) batch.join();
    };
  }
  const getSchedulingStats = () => scheduling && { ...scheduling };

  async function runFrames(count, draw, {
    framesPerBatch = 2, maxBatchesInFlight = Math.min(3, presentation?.maxPending ?? 3),
    minBatchesInFlight = Math.min(2, maxBatchesInFlight),
    adaptive = true, pacing = true, targetLatencyMs = 1000 / 60,
    contentionControl = adaptive && presentation?.mode === "latest",
    gpuActiveMs = null, onComplete = null, signal = null,
  } = {}) {
    checkIdle();
    if (!Number.isSafeInteger(count) || count < 0) throw new RangeError("Invalid frame count");
    if (typeof draw !== "function" || (onComplete !== null && typeof onComplete !== "function"))
      throw new TypeError("Expected frame callbacks");
    if (!Number.isInteger(framesPerBatch) || framesPerBatch < 1 || framesPerBatch > 256 ||
        !Number.isInteger(maxBatchesInFlight) || maxBatchesInFlight < 1 || maxBatchesInFlight > 64 ||
        !Number.isInteger(minBatchesInFlight) || minBatchesInFlight < 1 || minBatchesInFlight > maxBatchesInFlight)
      throw new RangeError("Expected 1..256 frames per batch and 1..64 ordered batch limits");
    if (!Number.isFinite(targetLatencyMs) || targetLatencyMs <= 0 ||
        (gpuActiveMs !== null && !(Number.isFinite(gpuActiveMs) && gpuActiveMs > 0)))
      throw new RangeError("Expected positive finite millisecond timings");

    if (presentation?.mode === "latest" && maxBatchesInFlight > presentation.maxPending)
      throw new RangeError("Batch limit exceeds presentation depth");
    const pending = [];
    const observe = createFlintGpuTimeline();
    let limit = maxBatchesInFlight, stagger = false, headroom = 0;
    let batches = 0, peakBatches = 0, failed = false, failure;
    let misses = 0, cooldown = 0;
    let samples = 0, late = 0, burst = 0, sumMs = 0, active = 0, profiled = 0;
    let previousTime = null, windowStart = null, gpu = readGpuTiming?.();
    const status = {
      limit, minimumUsed: limit, reductions: 0, increases: 0, pacedBatches: 0,
      midpointFences: 0, completions: 0, completionMs: null, busyFraction: null,
      gpuActiveMs, targetLatencyMs, adaptive, pacing, gpuCompletion: null,
      contentionControl, contentionReductions: 0, serviceMs: null,
    };
    scheduling = status;
    function check() {
      if (failed) throw failure;
      if (disposed) throw new Error("Frame scheduler disposed");
      if (signal?.aborted) throw signal.reason ?? new Error("Frame run aborted");
    }
    function fail(error) {
      if (!failed) { failed = true; failure = error; }
    }

    // Update only at retirement, in submission order. One unusually late
    // callback must not shrink the queue. Use an eight-group observation
    // window and leave headroom before expanding again.
    function feedback(batch) {
      const { completedAt, delay, size } = batch;
      const latest = readGpuTiming?.();
      if (latest && latest !== gpu && latest.activeMs > 0) {
        gpu = latest;
        gpuActiveMs = gpuActiveMs == null ? latest.activeMs : 0.75 * gpuActiveMs + 0.25 * latest.activeMs;
        status.gpuActiveMs = gpuActiveMs;
      }
      if (previousTime === null) {
        windowStart = previousTime = completedAt;
        return;
      }
      // A callback can be coalesced with a neighbour or arrive out of order.
      const now = Math.max(previousTime, completedAt);
      const service = now - previousTime;
      status.serviceMs = service;
      if (service < delay / (2 * limit)) burst++;
      // Two consecutive late completions with a service interruption are
      // direct evidence of backlog, even when the warmup GPU estimate was
      // small. A single burst or a missed display tick is insufficient.
      if (adaptive && contentionControl) {
        if (cooldown) cooldown--;
        const expected = gpuActiveMs == null ? targetLatencyMs / limit : gpuActiveMs * size;
        if (delay <= targetLatencyMs) misses = 0;
        else if (service > expected + targetLatencyMs / 8) misses++;
        else if (misses) misses++;
        if (misses >= 2 && !cooldown && limit > minBatchesInFlight) {
          status.limit = --limit;
          status.minimumUsed = Math.min(status.minimumUsed, limit);
          status.reductions++;
          status.contentionReductions++;
          cooldown = 8;
          headroom = misses = 0;
          stagger = false;
        }
      }
      previousTime = now;
      if (delay > targetLatencyMs) late++;
      sumMs += delay;
      if (gpuActiveMs !== null) {
        active += gpuActiveMs * size;
        profiled++;
      }
      if (++samples < 8) return;
      // Fraction of the observed service interval occupied by this stream's
      // timestamped passes. This is not device-wide utilization.
      const busy = profiled === samples && now > windowStart ? Math.min(1, active / (now - windowStart)) : null;
      status.busyFraction = busy;
      const mean = sumMs / samples;
      const pressure = late >= 2 || (late > 0 && mean > targetLatencyMs * 0.9);
      const starved = busy === null ? burst >= 3 : busy < 0.50;
      // A single easy window after shrinking is often just the old work
      // draining. Project the cost of the next slot for two full windows.
      const projected = mean * (limit + 1) / limit;
      headroom = late === 0 && projected < targetLatencyMs * 0.85 ? headroom + 1 : 0;
      if (adaptive && !cooldown && limit > minBatchesInFlight && pressure && !starved) {
        limit--;
        status.reductions++;
        status.minimumUsed = Math.min(status.minimumUsed, limit);
      } else if (adaptive && limit < maxBatchesInFlight && !cooldown && headroom >= 2) {
        limit++;
        status.increases++;
        headroom = 0;
      }
      status.limit = limit;
      // A midpoint fence releases part of a group early. Keep the normal
      // completion endpoint, and never insert a sleep or an extra submit.
      stagger = pacing && !cooldown && framesPerBatch > 1 && limit > 1 && !pressure &&
        (starved || (stagger && busy !== null && busy < 0.65));
      windowStart = now;
      samples = late = burst = sumMs = active = profiled = 0;
    }

    presentation?.beginRun();
    running = true;
    try {
      for (let first = 0; first < count; first += framesPerBatch) {
        check();
        let split = 0;
        // A reduced limit may require retiring more than one batch. While
        // refilling a split slot the old batch stays in the FIFO until its
        // final fence resolves. Never admit more frames than it released.
        while (pending.length >= limit) {
          const oldest = pending[0];
          if (pending.length === limit && stagger && oldest.midpoint && count - first > oldest.half) {
            await oldest.midpoint;
            check();
            // A partial refill may need both the oldest slot and a
            // previously completed frame which has not been displayed.
            if (!presentation || presentation.hasSlot()) {
              split = oldest.half;
              status.pacedBatches++;
              break;
            }
          }
          await oldest.done;
          check();
          pending.shift();
          feedback(oldest);
        }
        const size = Math.min(framesPerBatch, count - first);
        const batch = { size, half: Math.floor(size / 2), midpoint: null };
        for (let j = 0; j < size; j++) {
          if (split && j === split) {
            await pending[0].done;
            check();
            feedback(pending.shift());
            split = 0;
          }
          check();
          if (j + 1 === size) endpoint = batch;
          const result = draw(first + j);
          endpoint = null;
          if (typeof result?.then === "function") {
            await result;
            throw new TypeError("runFrames requires synchronous submission");
          }
          if (stagger && j + 1 === batch.half && first + size < count) {
            batch.midpoint = queue.onSubmittedWorkDone().catch(fail);
            status.midpointFences++;
          }
        }
        const sequence = batches;
        if (batch.tracked) batch.join = () => {
          const { begin, end, activeMs } = batch.gpu;
          const timing = observe(sequence, begin, end, activeMs, batch.completedAt);
          if (timing) {
            const { gpuIntervalMs, notificationIntervalMs, deliveryDeltaMs } = timing;
            status.gpuCompletion = Object.freeze({ sequence, gpuIntervalMs, notificationIntervalMs, deliveryDeltaMs });
          }
        };
        const ticket = presentation?.seal(first + size - 1, size);
        const start = clock.performance.now();
        const completion = queue.onSubmittedWorkDone().then(() => {
          batch.completedAt = clock.performance.now();
          batch.delay = batch.completedAt - start;
          presentation?.complete(ticket);
          if (batch.gpu) batch.join();
          status.completions++;
          status.completionMs = batch.delay;
          if (onComplete && !disposed) onComplete(first, size, batch.delay, batch.completedAt);
        }).catch(fail);
        batch.done = batch.midpoint ? Promise.all([batch.midpoint, completion]) : completion;
        pending.push(batch);
        batches++;
        peakBatches = Math.max(peakBatches, pending.length);
      }
      await Promise.all(pending.map(batch => batch.done));
      check();
      if (presentation) {
        await presentation.flush();
        check();
        status.presentation = presentation.getStats();
      }
      return { frames: count, batches, peakBatches };
    } catch (error) {
      endpoint = null;
      presentation?.discard();
      // A draw may throw after submitting a partial group.
      await Promise.allSettled([...pending.map(batch => batch.done),
        Promise.resolve().then(() => queue.onSubmittedWorkDone())]);
      throw error;
    } finally {
      running = false;
    }
  }

  return {
    startFrameLoop, runFrames, getSchedulingStats, captureEndpoint,
    get running() { return running; },
    dispose() { disposed = true; loop?.(); },
  };
}

/**
 * Creates a real pixel-rendering Forward+ WebGPU Tier-1 renderer bound directly to the live
 * visible `canvas`, or returns `null` so `sketch_web.html` falls back cleanly to WebGL2 Tier-0.
 */
async function createFlintWebGPURenderer(canvas, options = {}) {
  const probe = await probeWebGPUBackend({ preferredBackend: options.preferredBackend || "webgpu", profile: options.profile });
  if (!probe.supported || !probe.device) {
    return null;
  }
  const { device, features, preferredFormat } = probe;
  if (typeof canvas?.getContext !== "function") {
    return null;
  }
  const hasRg11b10 = features.includes("rg11b10ufloat-renderable");
  const hasF16 = features.includes("shader-f16") && options.f16 !== false;
  const hasSubgroups = features.includes("subgroups");
  const fxNeedsAlpha = Array.isArray(options.imageEffects) && options.imageEffects.some(
    (e) => e && e.enabled !== false && (e.needsAlpha === true || (typeof e.wgsl === "string" && /\btextureSample\([^)]*\)\s*\.a\b/.test(e.wgsl)))
  );
  const useRg11b10 = hasRg11b10 && options.hdrFormat !== "rgba16float" && !fxNeedsAlpha;
  const hdrFormat = useRg11b10 ? "rg11b10ufloat" : "rgba16float";
  const useSpdBloom = options.spdBloom !== false && options.graphicsBloom !== true;
  const wideBloom = useSpdBloom && hasSubgroups && options.wideBloom !== false &&
    (probe.adapter?.info?.subgroupMinSize ?? 0) >= 16;
  const useGraphicsBloom = !useSpdBloom && useRg11b10 && options.graphicsBloom !== false;
  const bloomModeLabel = useSpdBloom ? "compute-spd" : (useGraphicsBloom ? "graphics-rg11b10" : "compute-f16");
  const preferredSrgbFormat = preferredFormat.endsWith("-srgb") ? preferredFormat : `${preferredFormat}-srgb`;
  let srgbViewSupported = false;
  // Defer canvas.getContext("webgpu") until all pipelines compile so a failed WebGPU compile
  // never locks the <canvas> out of seamless WebGL2 fallback.
  let ctx = null;

  const _bufUsage = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage : {};
  const _texUsage = typeof GPUTextureUsage !== "undefined" ? GPUTextureUsage : {};
  const BUF_UNIFORM = _bufUsage.UNIFORM ?? 0x0040;
  const BUF_STORAGE = _bufUsage.STORAGE ?? 0x0080;
  const BUF_COPY_DST = _bufUsage.COPY_DST ?? 0x0008;
  const BUF_MAP_READ = _bufUsage.MAP_READ ?? 0x0001;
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
  const pipelinesF32Uv = new Map();
  let earlyPipeline = null, plainPipeline = null, plainClipPipeline = null;
  let fastPlainPipeline = null, fastMappedPipeline = null;
  let defaultMainMod = null, defaultPlainMod = null;
  let defaultMainStorageMod = null, defaultPlainStorageMod = null;
  let plainStoragePipeline = null;
  let plainStoragePrepassPipeline = null;
  let earlyPrepassPipeline = null;
  const specializedPipelines = new Map();
  const customShaders = new Map();
  const gpuMeshes = new Map();
  const gpuTextures = new Map();
  let textureRevision = 0;
  const materialBindGroupCache = new Map();
  // Packed slots own their cached bindings, never a caller's draw object.
  // Changes to data in a buffer need a write, not a new command or binding.
  const drawRecords = [];
  let bindingEpoch = 0;
  const transparentPipelines = new Map();
  const transparentPipelinesF32Uv = new Map();
  const oitPipelines = new Map();
  const oitPipelinesF32Uv = new Map();
  let _oitEnabled = false;
  let oitAccumTex = null;
  let oitAccumView = null;
  let oitRevealTex = null;
  let oitRevealView = null;
  let oitRtWidth = 0;
  let oitRtHeight = 0;
  // R6: Double-precision Relative-To-Eye (RTE) GIS origin + Dekker hi/lo split state
  const rteState = {
    eastings: 542100.0,
    northings: 4182400.0,
    elev: 12.0,
    epsgCode: "EPSG:32610",
    originHi: new Float32Array(3),
    originLo: new Float32Array(3),
  };
  function _updateRteSplit() {
    const eHi = Math.fround(rteState.eastings);
    const nHi = Math.fround(rteState.northings);
    const zHi = Math.fround(rteState.elev);
    rteState.originHi[0] = eHi;
    rteState.originHi[1] = nHi;
    rteState.originHi[2] = zHi;
    rteState.originLo[0] = Math.fround(rteState.eastings - eHi);
    rteState.originLo[1] = Math.fround(rteState.northings - nHi);
    rteState.originLo[2] = Math.fround(rteState.elev - zHi);
  }
  _updateRteSplit();
  // R8: Lazy 1x1 r32uint GPU pixel-exact ID-buffer picking state
  let pickBindGroupLayout = null;
  let pickBindGroup = null;
  let pickPipeline = null;
  let pickCullPipeline = null;
  let pickParamsBuffer = null;
  let pickIdTex = null;
  let pickIdView = null;
  let pickDepthTex = null;
  let pickDepthView = null;
  let pickReadbackBuf = null;
  let pickInitPromise = null;
  let pickChain = Promise.resolve();
  const pickParamsScratch = new Float32Array(4);
  let _lastPickDraws = [];
  let _lastPickViewport = { width: 1, height: 1 };
  const geometryAccelerators = [];
  let nextViewId = 1;
  function _tagView(v) {
    if (v && typeof v === "object" && !v._flintViewId) v._flintViewId = nextViewId++;
    return v;
  }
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
    hdrFormat,
    f16Enabled: hasF16,
    subgroupsEnabled: hasSubgroups,
    bloomMode: bloomModeLabel, wideBloom,
    customPipelines: 0,
    specializedPipelineCount: 0,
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
    compressedTextures: 0,
    textureSubRectUploads: 0,
    textureSubRectBytes: 0,
    triangles: 0,
    framesRendered: 0, lightCount: 0,
    uploadRequests: 0, uploadRequestedBytes: 0, uploadBytes: 0, uploadSkips: 0, uploadPartial: 0,
    historyCopies: 0, historySwaps: 0, bloomPasses: 0, bloomDispatches: 0,
    sortPasses: 0, sortDispatches: 0, fastDraws: 0, clusterSkips: 0,
    shadowCulled: 0, reflectionCulled: 0, reflectionSkips: 0,
    drawRecordHits: 0, drawRecordUpdates: 0, drawUploadSpans: 0,
    tiledBloomDispatches: 0, viewBatches: 0, batchedViews: 0,
    profileSamples: 0, profileDrops: 0, profileErrors: 0, captureFrames: 0, captureRetries: 0,
    frameSubmissions: 0, stagedBytes: 0, meshletBytes: 0,
    bufferGrows: 0,
    megabufferActive: false,
    visBufferActive: false,
    megabufferTris: 0,
    depthPrepassActive: false,
    deviceLost: false,
  };
  const sectionBoxState = {
    enabled: false,
    min: [-1000, -1000, -1000],
    max: [1000, 1000, 1000],
    cutPoche: 1.0,
  };
  const postState = {
    exposure: 1.0,
    bloomStrength: 0.25,
    lutStrength: 0.0,
    inkStrength: 0.0,
    kuwaharaStrength: 0.0,
    hatchStrength: 0.0,
    gtaoStrength: 0.0,
    gtaoRadius: 14.0,
    cadEdgeStrength: 0.0,
    blueprintMode: 0.0,
  };

  device.lost.then((info) => {
    stats.deviceLost = true;
    if (typeof options.onDeviceLost === "function") {
      options.onDeviceLost(info);
    }
  });

  // Allocate core GPU buffers (frame uniforms with L2 SH9 IBL + lookdev, Forward+ lights, growable WASM transform slab, audio & shader params)
  const frameBuffer = device.createBuffer({
    size: 480, // 2*mat4(32) + 7*vec4(28) + 9*vec4 SH9(36) + ibl_params(4) + lookdev_toon(4) + lookdev_glass(4) + section_min(4) + section_max(4) = 116 floats = 464B <= 480B
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const maxLights = 128;
  const lightBuffer = device.createBuffer({
    size: maxLights * 64,
    usage: BUF_STORAGE | BUF_UNIFORM | BUF_COPY_DST,
  });
  const lightSpheresBuffer = device.createBuffer({
    size: maxLights * 16,
    usage: BUF_STORAGE | BUF_COPY_DST,
  });
  const transformStride = 112; // mat4(64) + 3*vec4(48)
  let maxDraws = Math.max(1024, (options.initialDraws | 0) || 1024);
  let maxTransforms = Math.max(8192, (options.initialTransforms | 0) || 8192);
  let transformBuffer = device.createBuffer({
    size: maxTransforms * transformStride,
    usage: BUF_STORAGE | BUF_COPY_DST,
  });
  let meshletPass = typeof createFlintMeshletPass === "function" ? createFlintMeshletPass(device, frameBuffer, transformBuffer) : null;
  const matAlign = Math.max(256, device.limits?.minUniformBufferOffsetAlignment || 256);
  const floatsPerMat = matAlign / 4;
  let materialBuffer = device.createBuffer({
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
  const gtaoParamsBuffer = device.createBuffer({
    size: 32,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const frameReflBuffer = device.createBuffer({
    size: 480,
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
  let bloomParamsKey = null;
  const bloomParamsBuffer = device.createBuffer({
    size: 10 * matAlign,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const clusterParamsBuffer = device.createBuffer({
    size: 96,
    usage: BUF_UNIFORM | BUF_COPY_DST,
  });
  const clusterTotal = 16 * 9 * 24;
  const clusterMasksBuffer = device.createBuffer({
    size: clusterTotal * 16,
    usage: BUF_STORAGE | BUF_COPY_DST,
  });
  const splatUniformBuffer = device.createBuffer({
    size: 192, // mat4(16) + 7*vec4(28) = 44 floats = 176B <= 192B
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
  const splatUniformScratch = new Float32Array(44);

  const frameScratch = new Float32Array(116); // + section_min(4) + section_max(4) = 464B <= 480B
  const frameReflScratch = new Float32Array(116);
  const waterScratch = new Float32Array(28); // mat4(16) + 3*vec4(12) = 112B <= 128B waterUniformBuffer
  const fxScratch = new Float32Array(4);
  const lightScratch = new Float32Array(maxLights * 16);
  const lightSpheresScratch = new Float32Array(maxLights * 4);
  const lightSpheresU32 = new Uint32Array(lightSpheresScratch.buffer);
  let matScratch = new Float32Array((maxDraws * matAlign) / 4);
  const postScratch = new Float32Array(12);
  const gtaoScratch = new Float32Array(8);
  const bloomAllScratch = new Float32Array((10 * matAlign) / 4);
  const clusterScratch = new Uint32Array(24);
  const clusterFloatView = new Float32Array(clusterScratch.buffer);
  const clusterCacheWords = new Uint32Array(24 + maxLights * 4);
  let clusterCacheValid = false;
  let clusterCacheLightCount = -1;
  let slabCpuScratch = new Float32Array(maxDraws * 16);
  let slabGpuScratch = new Float32Array((maxTransforms * transformStride) / 4);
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
        if (presentation && !scheduler.running) presentation.submitted();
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
      bloomParamsKey = null;
      presentation?.discard();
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
    format: "depth16unorm",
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
  const oitZeroFallbackTex = createSolidTexture(0, 0, 0, 0);
  gpuTextures.set(0, whiteFallbackTex);

  // Explicit surface pipeline layout guarantees identical Group 0 / Group 1 bindings for both
  // default PBR and custom `emit_wgsl()` shaders (even when custom shaders omit some uniforms).
  let frameBindGroupLayout = null;
  let materialBindGroupLayout = null;
  let waterBindGroupLayout = null;
  let fxBindGroupLayout = null;
  let splatBindGroupLayout = null;
  let postBindGroupLayout = null;
  let bloomGfxBindGroupLayout = null;
  let shadowBindGroupLayout = null;
  let surfacePipelineLayout = "auto";
  let frameOnlyLayout = "auto";
  let waterPipelineLayout = "auto";
  let fxPipelineLayout = "auto";
  let splatPipelineLayout = "auto";
  let postPipelineLayout = "auto";
  let bloomGfxPipelineLayout = "auto";
  let hasDynamicMaterialOffset = false;
  if (typeof device.createBindGroupLayout === "function" && typeof device.createPipelineLayout === "function") {
    frameBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 2, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: STAGE_FRAG, buffer: { type: "read-only-storage" } },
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
    postBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 2, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 3, visibility: STAGE_FRAG, texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 4, visibility: STAGE_FRAG, sampler: { type: "filtering" } },
        { binding: 5, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 6, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 7, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 8, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
      ],
    });
    bloomGfxBindGroupLayout = device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 1, visibility: STAGE_FRAG, texture: { sampleType: "float" } },
        { binding: 2, visibility: STAGE_FRAG, sampler: { type: "filtering" } },
      ],
    });
    surfacePipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [frameBindGroupLayout, materialBindGroupLayout],
    });
    frameOnlyLayout = device.createPipelineLayout({
      bindGroupLayouts: [frameBindGroupLayout],
    });
    waterPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [frameBindGroupLayout, waterBindGroupLayout],
    });
    fxPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [fxBindGroupLayout],
    });
    postPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [postBindGroupLayout],
    });
    bloomGfxPipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [bloomGfxBindGroupLayout],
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
  let shadowBindGroup = null;
  function rebuildFrameBindGroups() {
    if (typeof device.createBindGroup === "function" && frameBindGroupLayout) {
      const fgEntries = [
        { binding: 0, resource: { buffer: frameBuffer } },
        { binding: 1, resource: { buffer: lightBuffer } },
        { binding: 2, resource: { buffer: transformBuffer } },
        { binding: 3, resource: { buffer: clusterMasksBuffer } },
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
    if (typeof device.createBindGroup === "function" && shadowBindGroupLayout) {
      shadowBindGroup = device.createBindGroup({
        layout: shadowBindGroupLayout,
        entries: [
          { binding: 0, resource: { buffer: frameBuffer } },
          { binding: 2, resource: { buffer: transformBuffer } },
        ],
      });
    }
    pickBindGroup = null;
  }
  rebuildFrameBindGroups();

  // Compile core HDR post, bloom, cluster, shadow, sky, water, and particle shaders asynchronously
  let postPipeline = null;
  let postFastPipeline = null;
  let bloomPipeline = null;
  let bloomSpdDownPipeline = null;
  let bloomSpdUpPipeline = null;
  let bloomDownPipeline = null;
  let bloomUpPipeline = null;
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
  let shadowCullPipeline = null;
  let shadowSectionPipeline = null;
  let shadowAlphaPipeline = null;
  let shadowAlphaPipelineF32Uv = null;
  let gtaoPipeline = null;
  let depthPrepassPipeline = null;
  let depthPrepassCullPipeline = null;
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
    const fuseBloomMip1 = (useSpdBloom || useGraphicsBloom) ? 1 : 0;
    const postMod = await _createValidatedShaderModule({ code: buildPostWGSL(hasF16, options.captureColor) }, "flint-post");
    postPipeline = await device.createRenderPipelineAsync({
      layout: postPipelineLayout,
      vertex: { module: postMod, entryPoint: "vs_post" },
      fragment: {
        module: postMod,
        entryPoint: "fs_post",
        constants: { BLOOM_FUSED_MIP1: fuseBloomMip1 },
        targets: [{ format: preferredFormat }],
      },
      primitive: { topology: "triangle-list" },
    });
    try {
      postFastPipeline = await device.createRenderPipelineAsync({
        layout: postPipelineLayout,
        vertex: { module: postMod, entryPoint: "vs_post" },
        fragment: {
          module: postMod,
          entryPoint: "fs_post_fast",
          constants: { BLOOM_FUSED_MIP1: fuseBloomMip1 },
          targets: [{ format: preferredSrgbFormat }],
        },
        primitive: { topology: "triangle-list" },
      });
    } catch (_srgbPipeErr) {
      postFastPipeline = null;
    }
    if (frameBindGroupLayout && typeof device.createPipelineLayout === "function") {
      const shadowMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_SHADOW_WGSL }, "flint-shadow");
      shadowBindGroupLayout = device.createBindGroupLayout({ entries: [
        { binding: 0, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "uniform" } },
        { binding: 2, visibility: STAGE_VERT, buffer: { type: "read-only-storage" } },
      ] });
      rebuildFrameBindGroups();
      const shadowPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [shadowBindGroupLayout] });
      const shadowBaseDesc = {
        layout: shadowPipeLayout,
        vertex: {
          module: shadowMod,
          entryPoint: "vs_shadow",
          buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }],
        },
        depthStencil: { format: "depth16unorm", depthWriteEnabled: true, depthCompare: "less" },
        primitive: { topology: "triangle-list", cullMode: "none" },
      };
      [shadowPipeline, shadowCullPipeline, depthPrepassPipeline, depthPrepassCullPipeline] = await Promise.all([
        device.createRenderPipelineAsync(shadowBaseDesc),
        device.createRenderPipelineAsync({ ...shadowBaseDesc, primitive: { topology: "triangle-list", cullMode: "back" } }),
        device.createRenderPipelineAsync({
          ...shadowBaseDesc,
          vertex: { ...shadowBaseDesc.vertex, entryPoint: "vs_depth_prepass" },
          depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
          primitive: { topology: "triangle-list", cullMode: "none" },
        }).catch(() => null),
        device.createRenderPipelineAsync({
          ...shadowBaseDesc,
          vertex: { ...shadowBaseDesc.vertex, entryPoint: "vs_depth_prepass" },
          depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
          primitive: { topology: "triangle-list", cullMode: "back" },
        }).catch(() => null),
      ]);
      // BIM Section-Box Clipped Shadow Pipeline (zero cost when sectionBox is off)
      try {
        const shadowSecMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_SHADOW_SECTION_WGSL }, "flint-shadow-section");
        shadowSectionPipeline = await device.createRenderPipelineAsync({
          layout: shadowPipeLayout,
          vertex: {
            module: shadowSecMod,
            entryPoint: "vs_shadow_sec",
            buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }],
          },
          fragment: { module: shadowSecMod, entryPoint: "fs_shadow_sec", targets: [] },
          depthStencil: { format: "depth16unorm", depthWriteEnabled: true, depthCompare: "less" },
          primitive: { topology: "triangle-list", cullMode: "none" },
        }).catch(() => null);
      } catch (_secShErr) {
        shadowSectionPipeline = null;
      }
      // Alpha-cutout foliage dappled shadow pipelines (Gap #2)
      try {
        const shadowAlphaMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_SHADOW_ALPHA_WGSL }, "flint-shadow-alpha");
        const shadowAlphaPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [shadowBindGroupLayout, materialBindGroupLayout] });
        const alphaBufsF16 = [
          { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] },
          { arrayStride: 16, attributes: [{ shaderLocation: 2, offset: 4, format: "float16x2" }] },
        ];
        const alphaBufsF32 = [
          { arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] },
          { arrayStride: 24, attributes: [{ shaderLocation: 2, offset: 8, format: "float32x2" }] },
        ];
        const shadowAlphaBase = {
          layout: shadowAlphaPipeLayout,
          vertex: { module: shadowAlphaMod, entryPoint: "vs_shadow_alpha", buffers: alphaBufsF16 },
          fragment: { module: shadowAlphaMod, entryPoint: "fs_shadow_alpha", targets: [] },
          depthStencil: { format: "depth16unorm", depthWriteEnabled: true, depthCompare: "less" },
          primitive: { topology: "triangle-list", cullMode: "none" },
        };
        [shadowAlphaPipeline, shadowAlphaPipelineF32Uv] = await Promise.all([
          device.createRenderPipelineAsync(shadowAlphaBase).catch(() => null),
          device.createRenderPipelineAsync({ ...shadowAlphaBase, vertex: { ...shadowAlphaBase.vertex, buffers: alphaBufsF32 } }).catch(() => null),
        ]);
      } catch (_alphaShErr) {
        shadowAlphaPipeline = null;
        shadowAlphaPipelineF32Uv = null;
      }
      // Half-resolution Compute GTAO pipeline (Gap #4)
      try {
        const gtaoMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_GTAO_WGSL }, "flint-gtao");
        gtaoPipeline = await device.createComputePipelineAsync({
          label: "flint-gtao",
          layout: "auto",
          compute: { module: gtaoMod, entryPoint: "cs_gtao" },
        }).catch(() => null);
      } catch (_gtaoErr) {
        gtaoPipeline = null;
      }
      const skyMod = await _createValidatedShaderModule({ code: buildSkyWGSL(hasF16) }, "flint-sky");
      skyPipeline = await device.createRenderPipelineAsync({
        layout: frameOnlyLayout,
        vertex: { module: skyMod, entryPoint: "vs_sky" },
        fragment: { module: skyMod, entryPoint: "fs_sky", targets: [{ format: hdrFormat }] },
        depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" },
        primitive: { topology: "triangle-list" },
      });
    }
    const waterMod = await _createValidatedShaderModule({ code: buildWaterWGSL(hasF16) }, "flint-water");
    waterPipeline = await device.createRenderPipelineAsync({
      layout: waterPipelineLayout,
      vertex: {
        module: waterMod,
        entryPoint: "vs_water",
        buffers: [
          {
            arrayStride: 12,
            attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }],
          },
        ],
      },
      fragment: {
        module: waterMod,
        entryPoint: "fs_water",
        targets: [{
          format: hdrFormat,
          blend: {
            color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        }],
      },
      depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" },
      primitive: { topology: "triangle-list", cullMode: "none" },
    });
    if (useSpdBloom) {
      const [spdDownMod, spdUpMod] = await Promise.all([
        _createValidatedShaderModule({ code: buildBloomSpdDownWGSL(hasF16, hasSubgroups, wideBloom) }, "flint-bloom-spd-down"),
        _createValidatedShaderModule({ code: buildBloomSpdUpWGSL(hasF16) }, "flint-bloom-spd-up"),
      ]);
      [bloomSpdDownPipeline, bloomSpdUpPipeline] = await Promise.all([
        device.createComputePipelineAsync({
          label: "flint-bloom-spd-down",
          layout: "auto",
          compute: { module: spdDownMod, entryPoint: "bloomSpdDown" },
        }),
        device.createComputePipelineAsync({
          label: "flint-bloom-spd-up",
          layout: "auto",
          compute: { module: spdUpMod, entryPoint: "bloomSpdUp" },
        }),
      ]);
    } else if (useGraphicsBloom) {
      const bloomGfxMod = await _createValidatedShaderModule({ code: buildBloomGraphicsWGSL(hasF16) }, "flint-bloom-gfx");
      [bloomDownPipeline, bloomUpPipeline] = await Promise.all([
        device.createRenderPipelineAsync({
          label: "flint-bloom-down-gfx",
          layout: bloomGfxPipelineLayout,
          vertex: { module: bloomGfxMod, entryPoint: "vs_bloom" },
          fragment: { module: bloomGfxMod, entryPoint: "fs_bloom_down", targets: [{ format: hdrFormat }] },
          primitive: { topology: "triangle-list" },
        }),
        device.createRenderPipelineAsync({
          label: "flint-bloom-up-gfx",
          layout: bloomGfxPipelineLayout,
          vertex: { module: bloomGfxMod, entryPoint: "vs_bloom" },
          fragment: {
            module: bloomGfxMod,
            entryPoint: "fs_bloom_up",
            targets: [{
              format: hdrFormat,
              blend: {
                color: { srcFactor: "one", dstFactor: "one", operation: "add" },
                alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
              },
            }],
          },
          primitive: { topology: "triangle-list" },
        }),
      ]);
    } else {
      const bloomMod = await _createValidatedShaderModule({ code: buildBloomComputeWGSL(hasF16) }, "flint-bloom");
      bloomPipeline = await device.createComputePipelineAsync({
        layout: "auto",
        compute: { module: bloomMod, entryPoint: "main" },
      });
    }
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
          format: hdrFormat,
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
        fragment: { module: foliageDrawMod, entryPoint: "fs_foliage", targets: [{ format: hdrFormat }] },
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
            format: hdrFormat,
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
        fragment: { module: skinDrawMod, entryPoint: "fs_skinned", targets: [{ format: hdrFormat }] },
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
          { binding: 1, resource: { buffer: lightSpheresBuffer } },
          { binding: 2, resource: { buffer: clusterMasksBuffer } },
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
  let waterReflTexture = null;
  let waterReflView = null;
  let waterReflDepth = null;
  let waterReflDepthView = null;
  let waterBindGroup = null;
  let gtaoTexture = null;
  let gtaoView = null;
  let gtaoBindGroup = null;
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
    const bloomFinalView = (useSpdBloom || useGraphicsBloom) ? bloomViews[0] : (bloomUpViews[0] || bloomViews[0]);
    const bloom1View = useSpdBloom ? (bloomUpViews[1] || bloomViews[1] || bloomFinalView) : (bloomViews[1] || bloomFinalView);
    if (!postPipeline || typeof device.createBindGroup !== "function") return null;
    const pLayout = postBindGroupLayout || postPipeline.getBindGroupLayout?.(0);
    if (!pLayout || !srcHdr || !bloomFinalView || !lutView || !clampSampler) return null;
    const cached = postBindGroups.get(srcHdr);
    if (cached) return cached;
    const entries = [
      { binding: 0, resource: { buffer: postParamsBuffer } },
      { binding: 1, resource: srcHdr },
      { binding: 2, resource: bloomFinalView },
      { binding: 3, resource: lutView },
      { binding: 4, resource: clampSampler },
      { binding: 5, resource: bloom1View },
      { binding: 6, resource: gtaoView || whiteFallbackTex.view },
      { binding: 7, resource: (_oitEnabled && oitAccumView) ? oitAccumView : oitZeroFallbackTex.view },
      { binding: 8, resource: (_oitEnabled && oitRevealView) ? oitRevealView : whiteFallbackTex.view },
    ];
    const bg = device.createBindGroup({ layout: pLayout, entries });
    postBindGroups.set(srcHdr, bg);
    return bg;
  }
  function ensureOitTargets(w, h) {
    if (!_oitEnabled) return;
    const tw = Math.max(1, w | 0);
    const th = Math.max(1, h | 0);
    if (oitAccumTex && oitRevealTex && oitRtWidth === tw && oitRtHeight === th) return;
    oitAccumTex?.destroy?.();
    oitRevealTex?.destroy?.();
    oitAccumTex = device.createTexture({
      size: [tw, th, 1],
      format: "rgba16float",
      usage: TEX_RENDER | TEX_BINDING,
    });
    oitAccumView = _tagView(oitAccumTex.createView?.() || null);
    oitRevealTex = device.createTexture({
      size: [tw, th, 1],
      format: "r8unorm",
      usage: TEX_RENDER | TEX_BINDING,
    });
    oitRevealView = _tagView(oitRevealTex.createView?.() || null);
    oitRtWidth = tw;
    oitRtHeight = th;
    postBindGroups.clear();
  }
  function rebuildPostBindGroup() {
    postBindGroups.clear();
    getPostBindGroup(hdrView);
  }

  function getBloomMip0BindGroup(srcView) {
    if (!srcView || !bloomViews[0] || !clampSampler || typeof device.createBindGroup !== "function") return null;
    const cached = bloomMip0BindGroups.get(srcView);
    if (cached) return cached;
    if (useSpdBloom && bloomSpdDownPipeline && typeof bloomSpdDownPipeline.getBindGroupLayout === "function") {
      if (!bloomViews[1] || !bloomViews[2] || !bloomViews[3]) return null;
      const bg = device.createBindGroup({
        layout: bloomSpdDownPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: bloomParamsBuffer, offset: 0, size: 32 } },
          { binding: 1, resource: srcView },
          { binding: 2, resource: clampSampler },
          { binding: 3, resource: bloomViews[0] },
          { binding: 4, resource: bloomViews[1] },
          { binding: 5, resource: bloomViews[2] },
          { binding: 6, resource: bloomViews[3] },
        ],
      });
      bloomMip0BindGroups.set(srcView, bg);
      return bg;
    }
    if (useGraphicsBloom && bloomDownPipeline) {
      const layout = bloomGfxBindGroupLayout || bloomDownPipeline.getBindGroupLayout?.(0);
      if (!layout) return null;
      const bg = device.createBindGroup({
        layout,
        entries: [
          { binding: 0, resource: { buffer: bloomParamsBuffer, offset: 0, size: 32 } },
          { binding: 1, resource: srcView },
          { binding: 2, resource: clampSampler },
        ],
      });
      bloomMip0BindGroups.set(srcView, bg);
      return bg;
    }
    if (bloomPipeline && typeof bloomPipeline.getBindGroupLayout === "function") {
      const bLayout = bloomPipeline.getBindGroupLayout(0);
      const bg = device.createBindGroup({
        layout: bLayout,
        entries: [
          { binding: 0, resource: { buffer: bloomParamsBuffer, offset: 0, size: 32 } },
          { binding: 1, resource: srcView },
          { binding: 2, resource: clampSampler },
          { binding: 3, resource: bloomViews[0] },
          { binding: 4, resource: hdrView || srcView },
        ],
      });
      bloomMip0BindGroups.set(srcView, bg);
      return bg;
    }
    return null;
  }

  function ensureRenderTargets(w, h) {
    const tw = Math.max(1, w | 0);
    const th = Math.max(1, h | 0);
    if (tw === rtWidth && th === rtHeight && hdrTexture && depthTexture) return;
    hdrTexture?.destroy?.();
    depthTexture?.destroy?.();
    opaqueHdrTexture?.destroy?.();
    waterReflTexture?.destroy?.();
    waterReflDepth?.destroy?.();
    gtaoTexture?.destroy?.();
    gtaoTexture = null;
    gtaoView = null;
    gtaoBindGroup = null;
    oitAccumTex?.destroy?.();
    oitRevealTex?.destroy?.();
    oitAccumTex = null;
    oitAccumView = null;
    oitRevealTex = null;
    oitRevealView = null;
    oitRtWidth = 0;
    oitRtHeight = 0;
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
      format: hdrFormat,
      usage: TEX_RENDER | TEX_BINDING | TEX_COPY_SRC | TEX_COPY_DST,
    });
    hdrView = _tagView(hdrTexture.createView?.() || null);
    depthTexture = device.createTexture({
      size: [tw, th, 1],
      format: "depth32float",
      usage: TEX_RENDER | TEX_BINDING,
    });
    depthView = _tagView(depthTexture.createView?.() || null);
    opaqueHdrTexture = device.createTexture({
      size: [tw, th, 1],
      format: hdrFormat,
      usage: TEX_BINDING | TEX_COPY_DST | TEX_RENDER,
    });
    opaqueHdrView = _tagView(opaqueHdrTexture.createView?.() || null);

    const rw = Math.max(1, tw >> 1);
    const rh = Math.max(1, th >> 1);
    waterReflTexture = device.createTexture({
      size: [rw, rh, 1],
      format: hdrFormat,
      usage: TEX_RENDER | TEX_BINDING,
    });
    waterReflView = _tagView(waterReflTexture.createView?.() || null);
    waterReflDepth = device.createTexture({
      size: [rw, rh, 1],
      format: "depth32float",
      usage: TEX_RENDER,
    });
    waterReflDepthView = _tagView(waterReflDepth.createView?.() || null);
    gtaoTexture = device.createTexture({
      size: [rw, rh, 1],
      format: "rgba8unorm",
      usage: TEX_STORAGE | TEX_BINDING,
    });
    gtaoView = _tagView(gtaoTexture.createView?.() || null);
    if (gtaoPipeline && depthView && gtaoView && typeof device.createBindGroup === "function") {
      gtaoBindGroup = device.createBindGroup({
        layout: gtaoPipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: gtaoParamsBuffer } },
          { binding: 1, resource: depthView },
          { binding: 2, resource: gtaoView },
        ],
      });
    }

    for (let pi = 0; pi < 2; pi++) {
      const ptex = device.createTexture({
        size: [tw, th, 1],
        format: hdrFormat,
        usage: TEX_RENDER | TEX_BINDING | TEX_COPY_SRC | TEX_COPY_DST,
      });
      postPingTextures.push(ptex);
      postPingViews.push(_tagView(ptex.createView?.() || null));
    }
    prevHdrTexture = prevHdrView = null;
    historyInMain = false;

    let bw = Math.max(1, tw >> 1);
    let bh = Math.max(1, th >> 1);
    const bloomMipCount = useSpdBloom ? 4 : 5;
    for (let mip = 0; mip < bloomMipCount; mip++) {
      const btex = device.createTexture({
        size: [bw, bh, 1],
        format: useGraphicsBloom ? hdrFormat : "rgba16float",
        usage: useGraphicsBloom ? (TEX_RENDER | TEX_BINDING) : (TEX_STORAGE | TEX_BINDING),
      });
      bloomTextures.push(btex);
      bloomViews.push(_tagView(btex.createView?.() || null));
      if (useSpdBloom) {
        if (mip === 1 || mip === 2) {
          const utex = device.createTexture({
            size: [bw, bh, 1],
            format: "rgba16float",
            usage: TEX_STORAGE | TEX_BINDING,
          });
          bloomUpTextures[mip] = utex;
          bloomUpViews[mip] = _tagView(utex.createView?.() || null);
        }
      } else if (!useGraphicsBloom && mip < 4) {
        const utex = device.createTexture({
          size: [bw, bh, 1],
          format: "rgba16float",
          usage: TEX_STORAGE | TEX_BINDING,
        });
        bloomUpTextures.push(utex);
        bloomUpViews.push(_tagView(utex.createView?.() || null));
      }
      bw = Math.max(1, bw >> 1);
      bh = Math.max(1, bh >> 1);
    }
    if (useSpdBloom && bloomSpdDownPipeline && bloomSpdUpPipeline && typeof device.createBindGroup === "function" && clampSampler) {
      for (const src0 of [hdrView, postPingViews[0], postPingViews[1]]) {
        if (src0) getBloomMip0BindGroup(src0);
      }
      if (hdrView && bloomMip0BindGroups.has(hdrView)) {
        bloomBindGroups.push(bloomMip0BindGroups.get(hdrView));
      }
      const upLayout = bloomSpdUpPipeline.getBindGroupLayout?.(0);
      if (upLayout && bloomViews[3] && bloomViews[2] && bloomUpViews[2] && bloomViews[1] && bloomUpViews[1]) {
        // Dispatch 2: mip3 -> mip2Up (slot 1 in bloomParamsBuffer)
        bloomUpBindGroups[2] = device.createBindGroup({
          layout: upLayout,
          entries: [
            { binding: 0, resource: { buffer: bloomParamsBuffer, offset: 1 * matAlign, size: 32 } },
            { binding: 1, resource: bloomViews[3] },
            { binding: 2, resource: clampSampler },
            { binding: 3, resource: bloomViews[2] },
            { binding: 4, resource: bloomUpViews[2] },
          ],
        });
        // Dispatch 3: mip2Up -> mip1Up (slot 2 in bloomParamsBuffer)
        bloomUpBindGroups[1] = device.createBindGroup({
          layout: upLayout,
          entries: [
            { binding: 0, resource: { buffer: bloomParamsBuffer, offset: 2 * matAlign, size: 32 } },
            { binding: 1, resource: bloomUpViews[2] },
            { binding: 2, resource: clampSampler },
            { binding: 3, resource: bloomViews[1] },
            { binding: 4, resource: bloomUpViews[1] },
          ],
        });
      }
    } else if (useGraphicsBloom && bloomDownPipeline && bloomUpPipeline && typeof device.createBindGroup === "function" && clampSampler) {
      const gLayout = bloomGfxBindGroupLayout || bloomDownPipeline.getBindGroupLayout?.(0);
      if (gLayout) {
        for (const src0 of [hdrView, postPingViews[0], postPingViews[1]]) {
          if (src0) getBloomMip0BindGroup(src0);
        }
        for (let mip = 0; mip < 5; mip++) {
          const srcV = mip === 0 ? hdrView : bloomViews[mip - 1];
          if (srcV) {
            const bg = mip === 0 && bloomMip0BindGroups.has(hdrView)
              ? bloomMip0BindGroups.get(hdrView)
              : device.createBindGroup({
                  layout: gLayout,
                  entries: [
                    { binding: 0, resource: { buffer: bloomParamsBuffer, offset: mip * matAlign, size: 32 } },
                    { binding: 1, resource: srcV },
                    { binding: 2, resource: clampSampler },
                  ],
                });
            bloomBindGroups.push(bg);
          }
        }
        // Upsample Mip 3 -> Mip 2 -> Mip 1 ONLY (Mip 0 upsample is fused in fs_post!)
        for (let mip = 1; mip <= 3; mip++) {
          const srcCoarse = bloomViews[mip + 1];
          const upIdx = 3 - mip;
          if (srcCoarse) {
            bloomUpBindGroups[mip] = device.createBindGroup({
              layout: gLayout,
              entries: [
                { binding: 0, resource: { buffer: bloomParamsBuffer, offset: (5 + upIdx) * matAlign, size: 32 } },
                { binding: 1, resource: srcCoarse },
                { binding: 2, resource: clampSampler },
              ],
            });
          }
        }
      }
    } else if (
      bloomPipeline &&
      typeof device.createBindGroup === "function" &&
      typeof bloomPipeline.getBindGroupLayout === "function" &&
      clampSampler
    ) {
      const bLayout = bloomPipeline.getBindGroupLayout(0);
      const mip0Sources = [hdrView, postPingViews[0], postPingViews[1]].filter(Boolean);
      for (const src0 of mip0Sources) getBloomMip0BindGroup(src0);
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
      depthView &&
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
            { binding: 3, resource: depthView },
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

  function evictMaterialSlot(slot) {
    const sStr = String(slot);
    for (const key of materialBindGroupCache.keys()) {
      const parts = key.split("|");
      if (parts[0] === sStr || parts[1] === sStr || parts[2] === sStr || parts[3] === sStr) {
        materialBindGroupCache.delete(key);
      }
    }
    bindingEpoch++;
  }

  function uploadTexture(slot, tw, th, rgba, optsTex = {}) {
    if (!rgba || tw <= 0 || th <= 0) return null;
    const prev = gpuTextures.get(slot);
    if (optsTex.dynamic && prev?.dynamic && prev.width === tw && prev.height === th && optsTex.mipmaps === false) {
      device.queue.writeTexture({ texture: prev.texture }, rgba, { bytesPerRow: tw * 4, rowsPerImage: th }, [tw, th, 1]);
      prev.revision = ++textureRevision;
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
      mipLevelCount: mipChain.mipLevelCount,
      dynamic: !!optsTex.dynamic,
      revision: ++textureRevision,
      isBc5Normal: false,
    };
    entry.opaque = !optsTex.dynamic;
    const pixels = mipChain.levels[0].data;
    if (entry.opaque) for (let i = 3; i < pixels.length; i += 4) if (pixels[i] !== 255) { entry.opaque = false; break; }
    gpuTextures.set(slot, entry);
    if (mipChain.mipLevelCount > 1) {
      stats.mipmappedTextures += 1;
    }
    evictMaterialSlot(slot);
    return entry;
  }

  function uploadTextureSubRect(slot, x, y, subW, subH, fullW, rgba) {
    const entry = gpuTextures.get(slot);
    if (!entry || !entry.texture || !rgba || subW <= 0 || subH <= 0 || fullW <= 0) return false;
    if (x < 0 || y < 0 || x + subW > entry.width || y + subH > entry.height) return false;
    const p = computeSubRectUploadParams(x, y, subW, subH, fullW);
    device.queue.writeTexture(
      { texture: entry.texture, origin: p.origin },
      rgba,
      { offset: p.offset, bytesPerRow: p.bytesPerRow, rowsPerImage: p.rowsPerImage },
      p.copySize,
    );
    entry.revision = ++textureRevision;
    stats.textureSubRectUploads += 1;
    stats.textureSubRectBytes += subW * subH * 4;
    return true;
  }

  function uploadCompressedTexture(slot, w, h, format, mipLevels, optsTex = {}) {
    const info = COMPRESSED_TEXTURE_FORMATS[format];
    if (!info || !features.includes(info.feature)) return null;
    const mipArr = Array.isArray(mipLevels) ? mipLevels : (mipLevels ? [mipLevels] : []);
    if (mipArr.length === 0) return null;
    const layout = computeCompressedTextureLayout(w, h, format, mipArr.length);
    if (!layout) return null;
    const prev = gpuTextures.get(slot);
    if (prev && slot !== 0) prev.texture?.destroy?.();
    const tex = device.createTexture({
      size: [w, h, 1],
      mipLevelCount: layout.mipLevelCount,
      format,
      usage: TEX_BINDING | TEX_COPY_DST,
    });
    for (let mip = 0; mip < layout.levels.length; mip++) {
      const lv = layout.levels[mip];
      const raw = mipArr[mip];
      const bytes = raw instanceof Uint8Array ? raw : (raw?.data instanceof Uint8Array ? raw.data : new Uint8Array(raw?.data || raw));
      device.queue.writeTexture(
        { texture: tex, mipLevel: mip },
        bytes,
        { bytesPerRow: lv.bytesPerRow, rowsPerImage: lv.rowsPerImage },
        [lv.copyWidth, lv.copyHeight, 1],
      );
    }
    const entry = {
      texture: tex,
      view: tex.createView?.() || null,
      width: w,
      height: h,
      format,
      mipLevelCount: layout.mipLevelCount,
      compressed: true,
      revision: ++textureRevision,
      isBc5Normal: info.isBc5Normal,
      dynamic: false,
      opaque: optsTex.opaque !== false,
    };
    gpuTextures.set(slot, entry);
    stats.compressedTextures += 1;
    if (layout.mipLevelCount > 1) stats.mipmappedTextures += 1;
    evictMaterialSlot(slot);
    return entry;
  }

  // Keep material seams in the shaded pass. The shadow shader reads Stream 0 xyz only,
  // so its indices can share positions even across UV, color and normal seams.
  function shadowIndices(posF32, indices, count) {
    const bits = new Uint32Array(posF32.buffer, posF32.byteOffset, posF32.length);
    const vcount = Math.max(1, Math.floor(posF32.length / 3));
    const table = new Uint32Array(2 ** Math.ceil(Math.log2(Math.max(4, 2 * vcount))));
    const mask = table.length - 1;
    let remapped = null;
    for (let i = 0; i < count; i++) {
      const id = indices[i], a = id * 3;
      const h = Math.imul(bits[a], 73856093) ^ Math.imul(bits[a + 1], 19349663) ^ Math.imul(bits[a + 2], 83492791);
      let slot = (h ^ (h >>> 16)) & mask;
      for (let probe = 0; probe < 8; probe++, slot = (slot + 1) & mask) {
        const other = table[slot] - 1;
        if (other === id) break;
        if (other < 0) { table[slot] = id + 1; break; }
        const b = other * 3;
        if (bits[a] !== bits[b] || bits[a + 1] !== bits[b + 1] || bits[a + 2] !== bits[b + 2]) continue;
        if (!remapped) remapped = indices.slice();
        remapped[i] = other;
        break;
      }
    }
    return remapped;
  }

  function removeMesh(meshId) {
    const mesh = gpuMeshes.get(meshId);
    if (!mesh) return;
    mesh.posBuffer?.destroy?.();
    mesh.attrBuffer?.destroy?.();
    mesh.indexBuffer?.destroy?.();
    mesh.shadowIndexBuffer?.destroy?.();
    gpuMeshes.delete(meshId);
  }

  function uploadMesh(meshId, mesh) {
    if (!mesh?.source?.positions) return null;
    const { positions, indices } = mesh.source;
    const vcount = Math.floor(positions.length / 3);
    if (vcount <= 0) return null;
    const prev = gpuMeshes.get(meshId);
    const packed = packSplitVertexStreams(
      mesh.source,
      mesh,
      mesh.mutable && prev?.stagingPos ? prev.stagingPos : null,
      mesh.mutable && prev?.stagingAttr ? prev.stagingAttr : null,
    );
    const reuse = Boolean(
      mesh.mutable &&
      prev?.stagingPos &&
      prev.source === mesh.source &&
      prev.vertexCount === vcount &&
      prev.attrStride === packed.attrStride &&
      prev.indexCount === (indices?.length || 0)
    );
    if (prev && !reuse) removeMesh(meshId);
    const posByteLen = Math.max(12, (packed.posF32.byteLength + 3) & ~3);
    const attrByteLen = Math.max(packed.attrStride, (packed.attrBuf.byteLength + 3) & ~3);
    const posBuffer = reuse ? prev.posBuffer : device.createBuffer({
      size: posByteLen,
      usage: BUF_VERTEX | BUF_COPY_DST,
    });
    const attrBuffer = reuse ? prev.attrBuffer : device.createBuffer({
      size: attrByteLen,
      usage: BUF_VERTEX | BUF_COPY_DST,
    });
    device.queue.writeBuffer(posBuffer, 0, packed.posF32);
    device.queue.writeBuffer(attrBuffer, 0, packed.attrBuf);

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
        const shadows = shadowPipeline && shadowIndices(packed.posF32, ids, indexCount);
        if (shadows) {
          shadowIndexBuffer = device.createBuffer({ size: shadows.byteLength, usage: BUF_INDEX | BUF_COPY_DST });
          device.queue.writeBuffer(shadowIndexBuffer, 0, shadows);
        }
      }
      indexBuffer = reuse ? prev.indexBuffer : device.createBuffer({
        size: ids.byteLength,
        usage: BUF_INDEX | BUF_COPY_DST,
      });
      device.queue.writeBuffer(indexBuffer, 0, ids);
    }
    const gpuMesh = {
      opaqueVertices: packed.opaqueVertices,
      localBox: packed.localBox,
      vertexBuffer: posBuffer, // Stream 0 alias for backwards compatibility
      posBuffer,
      attrBuffer,
      attrStride: packed.attrStride,
      uvF32: packed.uvF32,
      indexBuffer,
      shadowIndexBuffer,
      indexFormat,
      vertexCount: vcount,
      indexCount,
      revision: mesh.topologyRevision || 0,
      source: mesh.source,
      uploadRevision: mesh.uploadRevision || 0,
      staging: mesh.mutable ? packed.posF32 : null,
      stagingPos: mesh.mutable ? packed.posF32 : null,
      stagingAttr: mesh.mutable ? packed.attrBuf : null,
      automaticMeshlets: !mesh.source.meshlets?.length,
      meshlets: mesh.source.meshlets?.length ? mesh.source.meshlets.slice() : undefined,
    };
    gpuMeshes.set(meshId, gpuMesh);
    for (let ai = 0; ai < geometryAccelerators.length; ai++) {
      geometryAccelerators[ai]?.onUploadMesh?.(meshId, gpuMesh, mesh);
    }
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

  const _surfaceVertexBuffersF16 = [
    {
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }],
    },
    {
      arrayStride: 16,
      attributes: [
        { shaderLocation: 1, offset: 0, format: "snorm16x2" },
        { shaderLocation: 2, offset: 4, format: "float16x2" },
        { shaderLocation: 3, offset: 8, format: "unorm8x4" },
        { shaderLocation: 4, offset: 12, format: "float16x2" },
      ],
    },
  ];
  const _surfaceVertexBuffersF32 = [
    {
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }],
    },
    {
      arrayStride: 24,
      attributes: [
        { shaderLocation: 1, offset: 0, format: "snorm16x2" },
        { shaderLocation: 3, offset: 4, format: "unorm8x4" },
        { shaderLocation: 2, offset: 8, format: "float32x2" },
        { shaderLocation: 4, offset: 16, format: "float32x2" },
      ],
    },
  ];
  const _alphaBlendState = {
    color: { srcFactor: "src-alpha", dstFactor: "one-minus-src-alpha", operation: "add" },
    alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
  };

  function _getSpecializedSurfacePipeline(mask, optsSpec) {
    const cached = specializedPipelines.get(mask);
    if (cached && cached !== "pending") return cached;
    if (cached === "pending") return null;
    const useSto = Boolean(optsSpec.storageMat);
    const mod = optsSpec.unmapped
      ? (useSto ? (defaultPlainStorageMod || defaultPlainMod) : defaultPlainMod)
      : (useSto ? (defaultMainStorageMod || defaultMainMod) : defaultMainMod);
    if (!mod) return null;
    const storageOnly = Boolean(useSto && optsSpec.unmapped && mod === defaultPlainStorageMod && frameOnlyLayout !== "auto");
    specializedPipelines.set(mask, "pending");
    const desc = {
      label: `flint-spec-${mask.toString(16)}`,
      layout: storageOnly ? frameOnlyLayout : surfacePipelineLayout,
      vertex: {
        module: mod,
        entryPoint: "vs_main",
        buffers: optsSpec.uvF32 ? _surfaceVertexBuffersF32 : _surfaceVertexBuffersF16,
      },
      fragment: {
        module: mod,
        entryPoint: "fs_main",
        constants: {
          HAS_ALBEDO_MAP: optsSpec.hasAlbedo ? 1 : 0,
          HAS_NORMAL_MAP: optsSpec.hasNormal ? 1 : 0,
          HAS_ORM_MAP: optsSpec.hasOrm ? 1 : 0,
          HAS_DETAIL_MAP: optsSpec.hasDetail ? 1 : 0,
          HAS_LIGHTS: optsSpec.hasLights ? 1 : 0,
          HAS_SHADOWS: optsSpec.hasShadows ? 1 : 0,
          HAS_SPOT_SHADOWS: optsSpec.hasSpotShadows ? 1 : 0,
          HAS_FOG: optsSpec.hasFog ? 1 : 0,
          HAS_IBL_SH: optsSpec.hasIblSh ? 1 : 0,
          HAS_TOON: optsSpec.hasToon ? 1 : 0,
          HAS_GLASS: optsSpec.hasGlass ? 1 : 0,
          HAS_FAST_LOBE: optsSpec.fastLobe ? 1 : 0,
          HAS_BC5_NORMAL: optsSpec.hasBc5 ? 1 : 0,
          HAS_UV1: optsSpec.hasUv1 ? 1 : 0,
        },
        targets: [{ format: hdrFormat }], // Write-only opaque ROP (NO blend!)
      },
      depthStencil: {
        format: "depth32float",
        depthWriteEnabled: !optsSpec.depthPrepass,
        depthCompare: optsSpec.depthPrepass ? "less-equal" : "less",
      },
      primitive: { topology: "triangle-list", cullMode: optsSpec.cullBack ? "back" : "none" },
    };
    device.createRenderPipelineAsync(desc).then((p) => {
      if (!disposed) {
        if (useSto) p._storageMat = true;
        if (storageOnly) p._storageOnly = true;
        specializedPipelines.set(mask, p);
        stats.specializedPipelineCount = specializedPipelines.size;
      }
    }).catch(() => {
      specializedPipelines.delete(mask);
    });
    return null;
  }

  async function registerCustomShader(id, wgslSnippet, name = "custom", initialParams = null) {
    const built = buildWebGPUSurfaceModule(wgslSnippet, { name, captureColor: options.captureColor, f16: hasF16, subgroups: hasSubgroups });
    const mod = await _createValidatedShaderModule({ code: built.code }, `flint-custom-${name}`);
    const customWritesOpacity = built.hasCustom && /\bopacity\s*=/.test(String(wgslSnippet || "")) &&
      !/\bopacity\s*=\s*1\.0?\s*;/.test(String(wgslSnippet || ""));
    const opaqueTarget = customWritesOpacity
      ? { format: hdrFormat, blend: _alphaBlendState }
      : { format: hdrFormat }; // Write-only ROP (zero framebuffer read-modify-write for opaque draws!)
    const transTarget = { format: hdrFormat, blend: _alphaBlendState };
    const baseDesc = {
      layout: surfacePipelineLayout,
      vertex: {
        module: mod,
        entryPoint: "vs_main",
        buffers: _surfaceVertexBuffersF16,
      },
      fragment: {
        module: mod,
        entryPoint: "fs_main",
        targets: [opaqueTarget],
      },
      depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
      primitive: { topology: "triangle-list", cullMode: "none" },
    };
    const [pipe, pipeF32, transPipe, transPipeF32] = await Promise.all([
      device.createRenderPipelineAsync(baseDesc),
      device.createRenderPipelineAsync({
        ...baseDesc,
        vertex: { ...baseDesc.vertex, buffers: _surfaceVertexBuffersF32 },
      }).catch(() => null),
      device.createRenderPipelineAsync({
        ...baseDesc,
        fragment: { ...baseDesc.fragment, targets: [transTarget] },
        depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" },
      }),
      device.createRenderPipelineAsync({
        ...baseDesc,
        vertex: { ...baseDesc.vertex, buffers: _surfaceVertexBuffersF32 },
        fragment: { ...baseDesc.fragment, targets: [transTarget] },
        depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" },
      }).catch(() => null),
    ]);
    if (id === -1 && !built.hasCustom) {
      specializedPipelines.clear();
      const variant = async (mainPass, unmapped, fastShading, storageMat = false, depthPrepass = false) => {
        const source = buildWebGPUSurfaceModule("", { mainPass, unmapped, fastShading, storageMat, captureColor: options.captureColor, f16: hasF16, subgroups: hasSubgroups });
        const label = "flint-surface-" + (mainPass ? "early" : "clip") + (unmapped ? "-plain" : "-mapped") + (fastShading ? "-simple" : "") + (storageMat ? "-sto" : "") + (depthPrepass ? "-zpre" : "");
        const module = await _createValidatedShaderModule({ code: source.code }, label);
        if (mainPass && !unmapped && !fastShading && !storageMat && !depthPrepass) defaultMainMod = module;
        if (mainPass && unmapped && !fastShading && !storageMat && !depthPrepass) defaultPlainMod = module;
        if (mainPass && !unmapped && storageMat && !depthPrepass) defaultMainStorageMod = module;
        if (mainPass && unmapped && storageMat && !depthPrepass) defaultPlainStorageMod = module;
        const useFrameOnly = Boolean(storageMat && unmapped && frameOnlyLayout !== "auto");
        const p = await device.createRenderPipelineAsync({
          ...baseDesc,
          label,
          layout: useFrameOnly ? frameOnlyLayout : surfacePipelineLayout,
          vertex: { ...baseDesc.vertex, module },
          fragment: { ...baseDesc.fragment, module, targets: [{ format: hdrFormat }] },
          depthStencil: depthPrepass
            ? { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" }
            : baseDesc.depthStencil,
        });
        if (storageMat) p._storageMat = true;
        if (useFrameOnly) p._storageOnly = true;
        return p;
      };
      // A driver rejecting an optional variant must not disable the
      // validated base pipeline or force a switch to another backend.
      const optional = (mainPass, unmapped, fast = false, sto = false, zpre = false) => variant(mainPass, unmapped, fast, sto, zpre).catch((err) => {
        console.warn("[Flint WebGPU] Surface variant unavailable, using base PBR", err);
        return null;
      });
      [earlyPipeline, plainPipeline, plainClipPipeline, fastPlainPipeline, fastMappedPipeline, plainStoragePipeline] = await Promise.all([
        optional(true, false), optional(true, true), optional(false, true),
        optional(true, true, true), optional(true, false, true),
        optional(true, true, true, true),
      ]);
      // Precompile prepass-ready fallback pipelines reusing compiled modules (zero extra WGSL compile!)
      if (defaultPlainStorageMod && frameOnlyLayout !== "auto") {
        device.createRenderPipelineAsync({
          ...baseDesc,
          label: "flint-surface-plain-sto-zpre",
          layout: frameOnlyLayout,
          vertex: { ...baseDesc.vertex, module: defaultPlainStorageMod },
          fragment: { ...baseDesc.fragment, module: defaultPlainStorageMod, targets: [{ format: hdrFormat }] },
          depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" },
        }).then((p) => {
          if (disposed) return;
          p._storageMat = true;
          p._storageOnly = true;
          plainStoragePrepassPipeline = p;
        }).catch((err) => {
          if (!disposed) console.warn("[Flint WebGPU] Storage-material depth prepass variant unavailable:", err);
        });
      }
      if (defaultMainMod) {
        device.createRenderPipelineAsync({
          ...baseDesc,
          label: "flint-surface-early-zpre",
          layout: surfacePipelineLayout,
          vertex: { ...baseDesc.vertex, module: defaultMainMod },
          fragment: { ...baseDesc.fragment, module: defaultMainMod, targets: [{ format: hdrFormat }] },
          depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" },
        }).then((p) => {
          if (!disposed) earlyPrepassPipeline = p;
        }).catch((err) => {
          if (!disposed) console.warn("[Flint WebGPU] Depth prepass unavailable, using single-pass shading:", err);
        });
      }
      // Compile mapped storage-mat module asynchronously for textured instanced batching
      optional(true, false, true, true);
    } else if (id === -1) {
      defaultMainMod = defaultPlainMod = defaultMainStorageMod = defaultPlainStorageMod = null;
      plainStoragePipeline = plainStoragePrepassPipeline = earlyPrepassPipeline = null;
      specializedPipelines.clear();
      earlyPipeline = plainPipeline = plainClipPipeline = fastPlainPipeline = fastMappedPipeline = null;
    }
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
    if (pipeF32) pipelinesF32Uv.set(id, pipeF32);
    transparentPipelines.set(id, transPipe);
    if (transPipeF32) transparentPipelinesF32Uv.set(id, transPipeF32);
    // A replacement shader cannot use an earlier revision's OIT variants
    // while its own pipelines are pending or if compilation fails.
    oitPipelines.delete(id);
    oitPipelinesF32Uv.delete(id);
    // R5: Compile opt-in Weighted Blended OIT MRT pipelines (accum rgba16float ONE/ONE + reveal r8unorm ZERO/ONE_MINUS_SRC_ALPHA)
    try {
      const oitBuilt = buildWebGPUSurfaceModule(wgslSnippet, { name: `${name}_oit`, mainPass: true, captureColor: options.captureColor, f16: hasF16, subgroups: hasSubgroups, oit: true });
      const oitMod = await _createValidatedShaderModule({ code: oitBuilt.code }, `flint-oit-${name}`);
      const oitTargets = [
        {
          format: "rgba16float",
          blend: {
            color: { srcFactor: "one", dstFactor: "one", operation: "add" },
            alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
          },
        },
        {
          format: "r8unorm",
          blend: {
            color: { srcFactor: "zero", dstFactor: "one-minus-src-alpha", operation: "add" },
            alpha: { srcFactor: "zero", dstFactor: "one-minus-src-alpha", operation: "add" },
          },
        },
      ];
      const oitBaseDesc = {
        layout: surfacePipelineLayout,
        vertex: { module: oitMod, entryPoint: "vs_main", buffers: _surfaceVertexBuffersF16 },
        fragment: { module: oitMod, entryPoint: "fs_main", targets: oitTargets },
        depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "less-equal" },
        primitive: { topology: "triangle-list", cullMode: "none" },
      };
      const [oitPipe, oitPipeF32] = await Promise.all([
        device.createRenderPipelineAsync(oitBaseDesc).catch(() => null),
        device.createRenderPipelineAsync({
          ...oitBaseDesc,
          vertex: { ...oitBaseDesc.vertex, buffers: _surfaceVertexBuffersF32 },
        }).catch(() => null),
      ]);
      if (oitPipe) oitPipelines.set(id, oitPipe);
      if (oitPipeF32) oitPipelinesF32Uv.set(id, oitPipeF32);
    } catch (_oitErr) {
      // Optional OIT pipeline unavailable on this adapter; falls back cleanly to alpha-sorted transparency
    }
    customShaders.set(id, built);
    stats.customPipelines = pipelines.size;
    return pipe;
  }

  const imageEffectEntries = [];
  async function registerImageEffect(entry) {
    if (!entry || entry.enabled === false || typeof entry.wgsl !== "string" || !entry.wgsl.trim()) return null;
    const mod = await _createValidatedShaderModule({ code: entry.wgsl }, `flint-fx-${entry.name || imageEffectEntries.length}`);
    const usesAudio = /\bflint_audio\b/.test(entry.wgsl);
    const usesPrev = Boolean(entry.usesPrev === true || /@binding\(\s*3\s*\)|\bprev(?:_tex|_hdr|_frame|_color)?\b/.test(entry.wgsl));
    const pipe = await device.createRenderPipelineAsync({
      layout: fxPipelineLayout,
      vertex: { module: mod, entryPoint: "vs_image_effect" },
      fragment: { module: mod, entryPoint: "fs_image_effect", targets: [{ format: hdrFormat }] },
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
      usesPrev,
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
    const cId = _tagView(colorView)._flintViewId || 0;
    const pId = _tagView(pView)._flintViewId || 0;
    const key = `${fx.idx}|${cId}|${pId}`;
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
    ensureDrawCapacity(count, count);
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
    return options.captureColor ? [r, g, b] : [r * r, g * g, b * b];
  }

  // Each cache holds one exact sequence of commands. Resource identities,
  // instance counts, transform slots, dynamic offsets and indirect offsets
  // are part of the key. Writes into the same GPU buffers need no rebuild.
  function bundleCache(colorFormats, depthStencilFormat = "depth32float") {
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
            const encoder=device.createRenderBundleEncoder({colorFormats,depthStencilFormat});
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
  const mainBundles = bundleCache([hdrFormat], "depth32float");
  const shadowBundles = bundleCache([], "depth16unorm");
  const prepassBundles = bundleCache([], "depth32float");
  stats.bundleBuilds = stats.bundleHits = 0;
  stats.shadowHits = stats.shadowRenders = stats.hierarchyFrames = stats.prefixFrames = 0;
  const prefixBundles = bundleCache([hdrFormat], "depth32float");
  // A camera rotation alone need not change the sun projection. Compare
  // the exact f32 projection and model bytes, including every instance.
  // uploadMesh returns a fresh record even for reused mutable buffers.
  const shadowMeshes = [], shadowCounts = [], shadowCutouts = [];
  let shadowWords = new Uint32Array(16 * (1 + maxTransforms));
  const lightBits = new Uint32Array(frameScratch.buffer, 16 * 4, 16);
  const shadowSection = new Float32Array(7); // min.xyz, enabled, max.xyz
  let modelBits = new Uint32Array(slabGpuScratch.buffer);
  let shadowValid = false;

  // Dynamic 2x growable transformBuffer / materialBuffer (replaces silent maxDraws=1024 truncation)
  function ensureDrawCapacity(needDraws, needTransforms) {
    const hardMaxDraws = Math.min(65536, Math.floor((device.limits?.maxBufferSize || 268435456) / matAlign));
    const hardMaxTransforms = Math.min(131072, Math.floor((device.limits?.maxStorageBufferBindingSize || 134217728) / transformStride));
    const targetDraws = Math.min(hardMaxDraws, Math.max(0, needDraws | 0));
    const targetTransforms = Math.min(hardMaxTransforms, Math.max(0, needTransforms | 0));
    if (targetDraws > maxDraws) {
      let nextDraws = maxDraws;
      while (nextDraws < targetDraws && nextDraws < hardMaxDraws) nextDraws = Math.min(hardMaxDraws, nextDraws * 2);
      if (nextDraws > maxDraws) {
        const oldMat = materialBuffer;
        maxDraws = nextDraws;
        materialBuffer = device.createBuffer({
          size: maxDraws * matAlign,
          usage: BUF_UNIFORM | BUF_COPY_DST,
        });
        const nextMatScratch = new Float32Array((maxDraws * matAlign) / 4);
        nextMatScratch.set(matScratch);
        matScratch = nextMatScratch;
        const nextCpuScratch = new Float32Array(maxDraws * 16);
        nextCpuScratch.set(slabCpuScratch);
        slabCpuScratch = nextCpuScratch;
        uploadSlots.delete(oldMat);
        materialBindGroupCache.clear();
        bindingEpoch++;
        mainBundles.clear();
        prefixBundles.clear();
        if (viewBatch) retiring.push(oldMat); else oldMat?.destroy?.();
        stats.bufferGrows += 1;
      }
    }
    if (targetTransforms > maxTransforms) {
      let nextT = maxTransforms;
      while (nextT < targetTransforms && nextT < hardMaxTransforms) nextT = Math.min(hardMaxTransforms, nextT * 2);
      if (nextT > maxTransforms) {
        const oldTf = transformBuffer;
        maxTransforms = nextT;
        transformBuffer = device.createBuffer({
          size: maxTransforms * transformStride,
          usage: BUF_STORAGE | BUF_COPY_DST,
        });
        const nextGpuScratch = new Float32Array((maxTransforms * transformStride) / 4);
        nextGpuScratch.set(slabGpuScratch);
        slabGpuScratch = nextGpuScratch;
        modelBits = new Uint32Array(slabGpuScratch.buffer);
        shadowWords = new Uint32Array(16 * (1 + maxTransforms));
        shadowValid = false;
        uploadSlots.delete(oldTf);
        rebuildFrameBindGroups();
        if (meshletPass && typeof createFlintMeshletPass === "function") {
          meshletPass.destroy?.();
          meshletPass = createFlintMeshletPass(device, frameBuffer, transformBuffer);
        }
        mainBundles.clear();
        shadowBundles.clear();
        prefixBundles.clear();
        if (viewBatch) retiring.push(oldTf); else oldTf?.destroy?.();
        stats.bufferGrows += 1;
      }
    }
  }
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
    // The section box also clips shadow casters. The hatch strength only
    // affects the color pass, so it does not invalidate this cache.
    for (let k = 0; k < shadowSection.length; k++) {
      const value = frameScratch[108 + k];
      if (shadowSection[k] !== value) hit = false;
      shadowSection[k] = value;
    }
    let cutoutCount = 0;
    let cursor=0;
    for(let k=0;k<16;k++){
      if(shadowWords[cursor]!==lightBits[k])hit=false;
      shadowWords[cursor++]=lightBits[k];
    }
    for(let i=0;i<items.length;i++){
      const item=items[i],n=item.instanceCount;
      if(shadowMeshes[i]!==item.gpuMesh||shadowCounts[i]!==n)hit=false;
      shadowMeshes[i]=item.gpuMesh;shadowCounts[i]=n;
      if (item.cutout && shadowAlphaPipeline) {
        // Only cutout shadows sample albedo. Retain scalar keys, never textures.
        const key = shadowCutouts[cutoutCount++] ??= {};
        const off = item.matSlot * floatsPerMat;
        const u = matScratch[off + 12], v = matScratch[off + 13];
        const cutoff = matScratch[off + 26];
        const revision = gpuTextures.get(item.a)?.revision ?? 0;
        if (key.index !== i || key.revision !== revision || key.cutoff !== cutoff ||
            key.u !== u || key.v !== v) hit = false;
        key.index = i;
        key.revision = revision;
        key.cutoff = cutoff;
        key.u = u;
        key.v = v;
      }
      for(let j=0;j<n;j++){
        const start=(item.slot+j)*(transformStride/4);
        for(let k=0;k<16;k++){
          const word=modelBits[start+k];
          if(shadowWords[cursor]!==word)hit=false;
          shadowWords[cursor++]=word;
        }
      }
    }
    if (shadowCutouts.length !== cutoutCount) hit = false;
    shadowCutouts.length = cutoutCount;
    shadowMeshes.length=shadowCounts.length=items.length;
    shadowValid=false; // only a successful submission publishes a cache entry
    return hit;
  }

  // Attribute pass timestamps on sampled frames without injecting empty compute bookends.
  // gpuFrameMs is derived from max(end) - min(begin) across real labeled passes.
  const profileCapacity = 512;
  function profileEncoder(raw, sample) {
    function wrap(kind) {
      return (descriptor = {}) => {
        if (descriptor.timestampWrites || sample.names.length >= profileCapacity / 2) {
          sample.skipped++;
          return raw[kind](descriptor);
        }
        const begin = 2 * sample.names.length;
        sample.names.push(descriptor.label || kind);
        return raw[kind]({
          ...descriptor,
          timestampWrites: {
            querySet: profileQueries,
            beginningOfPassWriteIndex: begin,
            endOfPassWriteIndex: begin + 1,
          },
        });
      };
    }
    const render = wrap("beginRenderPass"), compute = wrap("beginComputePass");
    return new Proxy(raw, {
      get(obj, key) {
        if (key === "beginRenderPass") return render;
        if (key === "beginComputePass") return compute;
        const member = obj[key];
        return typeof member === "function" ? member.bind(obj) : member;
      },
    });
  }

  let cachedGroupRef = null;
  let cachedGroupLen = -1;
  let cachedGroupOctant = "";
  let cachedGroupEpoch = -1;
  let cachedGroupOrder = null;

  // Auto-Wired Static Opaque Accelerator (Megabuffer + 1-Draw Shadow + 2-Phase SPD Hi-Z + 32-Bit VisBuffer)
  const autoMegaAvailable = Boolean(
    options.megabuffer !== false &&
    typeof globalThis !== "undefined" &&
    typeof globalThis.createFlintMegaBuffer === "function" &&
    typeof globalThis.createFlintVisBuffer === "function" &&
    typeof globalThis.createFlintSpdHiZ === "function"
  );
  let autoMega = null;
  let autoVisBuf = null;
  let autoHiZ = null;
  let autoMegaCheckRef = null;
  let autoMegaCheckLen = -1;
  let autoMegaCheckEpoch = -1;
  let autoMegaCheckHighLights = false;
  let autoMegaEligible = false;
  let autoMegaTris = 0;
  let autoMegaDrawSet = null;
  let autoMegaInstRecords = [];
  let autoMegaHasHistory = false;
  let autoMegaLastW = 0;
  let autoMegaLastH = 0;

  function _destroyAutoMega() {
    autoMega?.destroy?.();
    autoVisBuf?.destroy?.();
    autoHiZ?.destroy?.();
    autoMega = autoVisBuf = autoHiZ = null;
    autoMegaEligible = false;
    autoMegaTris = 0;
    autoMegaDrawSet = null;
    autoMegaInstRecords = [];
    autoMegaHasHistory = false;
  }

  function _syncAutoMega(rawDrawList, geometry, lightCount, allowMega) {
    if (!autoMegaAvailable || !allowMega || !rawDrawList || rawDrawList.length === 0) {
      return false;
    }
    const highLights = lightCount >= 32;
    const sameKey =
      rawDrawList === autoMegaCheckRef &&
      rawDrawList.length === autoMegaCheckLen &&
      bindingEpoch === autoMegaCheckEpoch &&
      (!highLights || autoMegaCheckHighLights || autoMegaEligible);
    if (sameKey) {
      if (!autoMegaEligible || !autoMega) return false;
      // Fast O(N) transform change check (~5 us for 1k instances) so moved objects stay exact
      for (let i = 0; i < autoMegaInstRecords.length; i++) {
        const rec = autoMegaInstRecords[i];
        const m = rec.batchIndex >= 0 ? rec.draw.instanceMatrices : rec.draw.matrix;
        const off = rec.batchIndex >= 0 ? rec.batchIndex * 16 : 0;
        if (!m || m.length < off + 16) continue;
        if (
          m[off + 0] !== rec.m0 || m[off + 5] !== rec.m5 || m[off + 10] !== rec.m10 ||
          m[off + 12] !== rec.m12 || m[off + 13] !== rec.m13 || m[off + 14] !== rec.m14
        ) {
          const matView = rec.batchIndex >= 0 ? m.subarray(off, off + 16) : m;
          autoMega.updateInstanceTransform(rec.instId, matView);
          rec.m0 = m[off + 0]; rec.m5 = m[off + 5]; rec.m10 = m[off + 10];
          rec.m12 = m[off + 12]; rec.m13 = m[off + 13]; rec.m14 = m[off + 14];
        }
      }
      return true;
    }

    autoMegaCheckRef = rawDrawList;
    autoMegaCheckLen = rawDrawList.length;
    autoMegaCheckEpoch = bindingEpoch;
    autoMegaCheckHighLights = highLights;

    // Scan eligible static closed untextured opaque default-PBR draws
    let eligibleTris = 0;
    const eligibleDraws = [];
    for (let i = 0; i < rawDrawList.length; i++) {
      const d = rawDrawList[i];
      if (!d || d.isWater || (d.customShaderId ?? -1) >= 0 || d.blend || d.transparent) continue;
      if (!(d.doubleSided === false || d.cullMode === "back")) continue;
      const maps = d.maps || [0, 0, 0, 0];
      const detailMap = Number.isFinite(Number(d.detailMap)) ? Math.max(0, Math.trunc(Number(d.detailMap))) : 0;
      if (maps[0] || maps[1] || maps[2] || maps[3] || detailMap) continue;
      const surf = d.surface || [0.5, 0.0, 1.0, 0.0];
      const op = Number.isFinite(d.opacity) ? d.opacity : (surf[2] ?? 1.0);
      if (op < 0.995) continue;
      const sheen = d.sheen;
      if (sheen && ((sheen[0] || 0) !== 0 || (sheen[1] || 0) !== 0 || (sheen[2] || 0) !== 0)) continue;
      const meshSrc = geometry[d.id];
      if (!meshSrc || meshSrc.mutable || !meshSrc.source?.positions || !meshSrc.source?.indices) continue;
      const idxLen = meshSrc.source.indices.length;
      if (idxLen < 3) continue;
      let gpuMesh = gpuMeshes.get(d.id);
      if (meshChanged(gpuMesh, meshSrc)) gpuMesh = uploadMesh(d.id, meshSrc);
      if (!gpuMesh || !gpuMesh.opaqueVertices) continue;
      const isBatch = Boolean(d.isInstancedBatch && d.instanceCount > 0 && d.instanceMatrices && d.instanceMatrices.length >= 16);
      const copies = isBatch ? Math.min(d.instanceCount | 0, Math.floor(d.instanceMatrices.length / 16)) : 1;
      if (copies <= 0) continue;
      eligibleTris += Math.floor(idxLen / 3) * copies;
      eligibleDraws.push({ d, meshSrc, isBatch, copies });
    }

    const shouldActivate =
      eligibleDraws.length > 0 &&
      (options.megabuffer === true || eligibleTris >= 500000);

    if (!shouldActivate) {
      if (autoMega) _destroyAutoMega();
      autoMegaEligible = false;
      return false;
    }

    _destroyAutoMega();
    try {
      autoMega = globalThis.createFlintMegaBuffer(device, {
        reversedZ: false,
        colorFormat: hdrFormat,
        depthFormat: "depth32float",
        collectStats: Boolean(options.megabufferStats),
      });
      autoVisBuf = globalThis.createFlintVisBuffer(device, {
        reversedZ: false,
        hdrFormat,
        depthFormat: "depth32float",
      });
      autoHiZ = globalThis.createFlintSpdHiZ(device, {
        reversedZ: false,
        minTriangles: 0,
      });

      const meshHandles = new Map();
      const matCache = new Map();
      const drawSet = new Set();
      const records = [];
      const ident = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

      for (let i = 0; i < eligibleDraws.length; i++) {
        const { d, meshSrc, isBatch, copies } = eligibleDraws[i];
        let mh = meshHandles.get(d.id);
        if (!mh) {
          mh = autoMega.addMesh(meshSrc.source);
          meshHandles.set(d.id, mh);
        }
        const col = d.color || [1, 1, 1];
        const em = d.emission || [0, 0, 0];
        const surf = d.surface || [0.5, 0.0, 1.0, 0.0];
        const coat = d.coat || [0, 0.1];
        const specFactor = Number.isFinite(d.specular) ? d.specular : (Number.isFinite(d.specularFactor) ? d.specularFactor : 1.0);
        const occStrength = Number.isFinite(d.occlusionStrength) ? d.occlusionStrength : 1.0;
        const rough = surf[0] ?? 0.5;
        const metal = surf[1] ?? 0.0;
        const cStr = coat[0] ?? 0.0;
        const cRough = coat[1] ?? 0.1;
        const mKey = `${col[0]}|${col[1]}|${col[2]}|${em[0]}|${em[1]}|${em[2]}|${rough}|${metal}|${cStr}|${cRough}|${specFactor}|${occStrength}`;
        let matId = matCache.get(mKey);
        if (matId === undefined) {
          matId = autoMega.addMaterial({
            baseColor: [col[0], col[1], col[2], 1.0],
            emissive: [em[0], em[1], em[2]],
            roughness: rough,
            metallic: metal,
            aoStrength: occStrength,
            clearcoat: cStr,
            clearcoatRoughness: cRough,
            specularFactor: specFactor,
          });
          matCache.set(mKey, matId);
        }
        if (isBatch) {
          const mats = d.instanceMatrices;
          for (let b = 0; b < copies; b++) {
            const off = b * 16;
            const matView = mats.subarray(off, off + 16);
            const instId = autoMega.addInstance({ mesh: mh, model: matView, materialId: matId });
            records.push({
              draw: d, instId, batchIndex: b,
              m0: mats[off + 0], m5: mats[off + 5], m10: mats[off + 10],
              m12: mats[off + 12], m13: mats[off + 13], m14: mats[off + 14],
            });
          }
        } else {
          const m = d.matrix && d.matrix.length >= 16 ? d.matrix : ident;
          const instId = autoMega.addInstance({ mesh: mh, model: m, materialId: matId });
          records.push({
            draw: d, instId, batchIndex: -1,
            m0: m[0], m5: m[5], m10: m[10],
            m12: m[12], m13: m[13], m14: m[14],
          });
        }
        drawSet.add(d);
      }
      autoMega.flush();
      autoMegaDrawSet = drawSet;
      autoMegaInstRecords = records;
      autoMegaTris = eligibleTris;
      autoMegaEligible = true;
      autoMegaHasHistory = false;
      return true;
    } catch (megaErr) {
      console.warn("[Flint WebGPU] Auto Megabuffer/VisBuffer init failed; falling back to direct:", megaErr);
      _destroyAutoMega();
      autoMegaEligible = false;
      return false;
    }
  }

  let lastFrameTime = null;
  let meshletsEnabled = options.meshlets !== false;
  const profileQueries = options.profile && features.includes("timestamp-query")
    ? device.createQuerySet({type:"timestamp",count:profileCapacity}) : null;
  const profileBuffer = profileQueries && device.createBuffer({size:8*profileCapacity,
    usage:GPUBufferUsage.QUERY_RESOLVE|GPUBufferUsage.COPY_SRC});
  const observeGpuFrame = createFlintGpuTimeline();
  // The display context is acquired only after the pipelines compile.
  let presentation = null, scheduler;
  // Only staging buffers are mapped. The ordered GPU copies can share one
  // resolve buffer and one query set, even with several outstanding maps.
  function readbackPool(label) {
    const slots = [];
    return {
      acquire(size) {
        let slot = slots.find(s => !s.busy && s.size >= size) || slots.find(s => !s.busy);
        if (!slot) {
          if (slots.length === 3) return null;
          slot = { size: 0, busy: false };
          slots.push(slot);
        }
        if (slot.size < size) {
          const buffer = device.createBuffer({ label, size, usage: BUF_COPY_DST | BUF_MAP_READ });
          slot.buffer?.destroy();
          slot.size = size;
          slot.buffer = buffer;
        }
        return slot;
      },
      async read(slot, size, decode) {
        slot.busy = true;
        let mapped = false;
        try {
          await slot.buffer.mapAsync(GPUMapMode.READ, 0, size);
          mapped = true;
          if (disposed || stats.deviceLost) throw new Error("WebGPU renderer unavailable");
          return decode(slot.buffer.getMappedRange(0, size));
        } finally {
          if (mapped && !disposed) slot.buffer.unmap();
          slot.busy = false;
        }
      },
      destroy() {
        for (const slot of slots) slot.buffer.destroy();
        slots.length = 0;
      },
    };
  }
  const timestamps = readbackPool("Flint timestamps");
  const captures = readbackPool("Flint RGBA capture");

  // A null result means backpressure: no frame was submitted. Retry on a
  // later tick. The resolved pixels are owned by the caller after unmapping.
  function captureFrame(frame) {
    const texture = frame?.outputTexture;
    if (disposed || stats.deviceLost || viewBatch) throw new Error("Cannot capture in this renderer state");
    const required = TEX_RENDER | TEX_COPY_SRC;
    if (!texture || texture.format !== preferredFormat || !/^(bgra|rgba)8unorm(-srgb)?$/.test(texture.format) ||
        (texture.usage & required) !== required || texture.sampleCount !== 1 ||
        texture.dimension !== "2d" || texture.depthOrArrayLayers !== 1)
      throw new TypeError("Expected a single-sample 2D COPY_SRC render target in the canvas format");
    const { width, height } = texture;
    if ((frame.width ?? width) !== width || (frame.height ?? height) !== height)
      throw new RangeError("Capture dimensions must match the output texture");
    const stride = width * 4, bytesPerRow = Math.ceil(stride / 256) * 256;
    const size = bytesPerRow * height;
    if (size > device.limits?.maxBufferSize) throw new RangeError("Capture exceeds maxBufferSize");
    const slot = captures.acquire(size);
    if (!slot) { stats.captureRetries++; return null; }
    if (!encodeFrame({ ...frame, width, height }, { buffer: slot.buffer, bytesPerRow }))
      throw new Error("Capture rendering failed");
    stats.captureFrames++;
    return captures.read(slot, size, range => {
      const src = new Uint8Array(range);
      const rgba = new Uint8ClampedArray(stride * height);
      for (let y = 0; y < height; y++)
        rgba.set(src.subarray(y * bytesPerRow, y * bytesPerRow + stride), y * stride);
      if (preferredFormat.startsWith("bgra")) {
        for (let i = 0; i < rgba.length; i += 4) {
          const b = rgba[i]; rgba[i] = rgba[i + 2]; rgba[i + 2] = b;
        }
      }
      return rgba;
    });
  }

  // Keep capture destinations private. Array callbacks may pass an index
  // and an array after the public view argument.
  function renderFrame(view) {
    return encodeFrame(view, null);
  }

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
  function encodeFrame({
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
  } = {}, capture = null) {
    if (disposed || stats.deviceLost || !ctx || typeof device.createCommandEncoder !== "function") {
      return null;
    }
    if (!outputTexture && presentation && !scheduler.running && !presentation.canSubmit()) return null;
    const cpuStart = options.profile && performance.now();
    const frameDt = lastFrameTime === null ? (1.0 / 60.0) : Math.max(0.0, Math.min(0.1, time - lastFrameTime));
    lastFrameTime = time;
    const fw = Math.max(1, w | 0);
    const fh = Math.max(1, h | 0);
    width = fw;
    height = fh;
    ensureRenderTargets(fw, fh);
    const rawEncoder = viewBatch?.encoder || device.createCommandEncoder();
    const profileSlot = !viewBatch && profileQueries && timestamps.acquire(8 * profileCapacity);
    if (!viewBatch && profileQueries && !profileSlot) stats.profileDrops++;
    const profileFrame = profileSlot ? { names: [], skipped: 0 } : null;
    const encoder = profileFrame ? profileEncoder(rawEncoder, profileFrame) : rawEncoder;

    // 1. Upload lights (up to 128 punctual lights; pre-pack (pos, r_sq) and (color*intensity, inv_r) on CPU!)
    const srcLights = lightRows || frame?.lights || [];
    const lightCount = Math.min(maxLights, Math.floor(srcLights.length / 16));
    stats.lightCount = lightCount;
    let sceneHasSpotShadows = false;
    if (lightCount > 0) {
      for (let li = 0; li < lightCount; li++) {
        const base = li * 16;
        const r = srcLights[base + 3];
        const intensity = srcLights[base + 7];
        lightScratch[base + 0] = srcLights[base + 0];
        lightScratch[base + 1] = srcLights[base + 1];
        lightScratch[base + 2] = srcLights[base + 2];
        lightScratch[base + 3] = r > 0 ? r * r : 0.0; // r_sq
        lightScratch[base + 4] = srcLights[base + 4] * intensity; // color * intensity
        lightScratch[base + 5] = srcLights[base + 5] * intensity;
        lightScratch[base + 6] = srcLights[base + 6] * intensity;
        lightScratch[base + 7] = r > 1e-6 ? 1.0 / r : 0.0; // inv_r
        const isSpot = srcLights[base + 11] > 0.5;
        if (isSpot) {
          const dx = srcLights[base + 8], dy = srcLights[base + 9], dz = srcLights[base + 10];
          const dl = Math.hypot(dx, dy, dz);
          if (dl > 1e-6) {
            lightScratch[base + 8] = dx / dl;
            lightScratch[base + 9] = dy / dl;
            lightScratch[base + 10] = dz / dl;
          } else {
            lightScratch[base + 8] = 0; lightScratch[base + 9] = -1; lightScratch[base + 10] = 0;
          }
          lightScratch[base + 11] = 1.0;
          const outerCos = srcLights[base + 13];
          lightScratch[base + 12] = Math.max(srcLights[base + 12], outerCos + 0.001);
          lightScratch[base + 13] = outerCos;
          const castSh = srcLights[base + 14];
          lightScratch[base + 14] = castSh;
          if (castSh > 0.5) sceneHasSpotShadows = true;
        } else {
          lightScratch[base + 8] = 0; lightScratch[base + 9] = -1; lightScratch[base + 10] = 0;
          lightScratch[base + 11] = 0.0;
          lightScratch[base + 12] = srcLights[base + 12];
          lightScratch[base + 13] = srcLights[base + 13];
          lightScratch[base + 14] = 0.0;
        }
        lightScratch[base + 15] = srcLights[base + 15];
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
    // section_min (floats 108..111) + section_max (floats 112..115) for BIM 6-plane Section Box
    const sb = frame?.sectionBox || lookdevState?.sectionBox || sectionBoxState;
    const sbOn = Boolean(sb && sb.enabled);
    frameScratch[108] = sb?.min?.[0] ?? -1000;
    frameScratch[109] = sb?.min?.[1] ?? -1000;
    frameScratch[110] = sb?.min?.[2] ?? -1000;
    frameScratch[111] = sbOn ? 1.0 : 0.0;
    frameScratch[112] = sb?.max?.[0] ?? 1000;
    frameScratch[113] = sb?.max?.[1] ?? 1000;
    frameScratch[114] = sb?.max?.[2] ?? 1000;
    frameScratch[115] = sbOn ? (Number.isFinite(sb.cutPoche) ? sb.cutPoche : 1.0) : 0.0;
    uploadWords(frameBuffer, 0, frameScratch, 116);

    // 3. Group default opaque draws by (cullBack, uvF32, textures, mesh) with coarse front-to-back order,
    //    then pack draw transforms (with Group-0 storage PBR params) + material uniforms contiguously!
    const rawDrawList = Array.isArray(draws) ? draws : [];
    const lookdevGlass = frameScratch[104] > 0.5;
    const forceZ = options.hierarchicalZ === true || options.hierarchicalZ === "split";
    const canGroupOpaque = options.groupDraws !== false && !forceZ && !lookdevGlass && !customShaders.get(-1)?.hasCustom && rawDrawList.length > 1;
    let drawList = rawDrawList;
    if (canGroupOpaque) {
      const fRawX = forward ? forward[0] : frameScratch[3];
      const fRawY = forward ? forward[1] : frameScratch[7];
      const fRawZ = forward ? forward[2] : frameScratch[11];
      const fRawL = Math.hypot(fRawX, fRawY, fRawZ) || 1;
      // Quantized coarse forward axis (stable during gallery/corridor orbits -> 100% transform dirty-skip & bundle hits!)
      const qfx = Math.round((fRawX / fRawL) * 2);
      const qfy = Math.round((fRawY / fRawL) * 2);
      const qfz = Math.round((fRawZ / fRawL) * 2);
      const octKey = `${qfx},${qfy},${qfz}`;
      if (
        cachedGroupOrder &&
        cachedGroupRef === rawDrawList &&
        cachedGroupLen === rawDrawList.length &&
        cachedGroupOctant === octKey &&
        cachedGroupEpoch === bindingEpoch
      ) {
        drawList = cachedGroupOrder;
      } else {
        const groups = new Map();
        const groupList = [];
        const tailDraws = [];
        for (let i = 0; i < rawDrawList.length; i++) {
          const d = rawDrawList[i];
          if (!d) continue;
          const meshSrc = geometry[d.id];
          if (!meshSrc) continue;
          let gpuMesh = gpuMeshes.get(d.id);
          if (meshChanged(gpuMesh, meshSrc)) gpuMesh = uploadMesh(d.id, meshSrc);
          if (!gpuMesh) continue;
          const surf = d.surface || [0.5, 0.0, 1.0, 0.0];
          const maps = d.maps || [0, 0, 0, 0];
          const op = Number.isFinite(d.opacity) ? d.opacity : (surf[2] ?? 1.0);
          const albTex = maps[0] ? gpuTextures.get(maps[0]) : null;
          const nonOpaqueTex = Boolean(albTex && albTex.opaque === false);
          const isOpaqueDefault =
            !d.isWater &&
            (d.customShaderId ?? -1) < 0 &&
            !d.blend && !d.transparent &&
            op >= 0.995 &&
            gpuMesh.opaqueVertices &&
            !nonOpaqueTex;
          if (!isOpaqueDefault) {
            tailDraws.push(d);
            continue;
          }
          const detailMap = Number.isFinite(Number(d.detailMap)) ? Math.max(0, Math.trunc(Number(d.detailMap))) : 0;
          const resolvedDetail = detailMap > 0 ? detailMap : (maps[3] || 0);
          const cullBack = (d.doubleSided === false || d.cullMode === "back") ? 1 : 0;
          const uvF32 = gpuMesh.uvF32 ? 1 : 0;
          const gKey = `${cullBack}|${uvF32}|${maps[0] || 0}|${maps[1] || 0}|${maps[2] || 0}|${resolvedDetail}|${d.id}`;
          let grp = groups.get(gKey);
          if (!grp) {
            grp = { draws: [], minDepth: Infinity };
            groups.set(gKey, grp);
            groupList.push(grp);
          }
          let px = 0, py = 0, pz = 0;
          const m = d.isInstancedBatch ? d.instanceMatrices : d.matrix;
          if (m && m.length >= 16) { px = m[12]; py = m[13]; pz = m[14]; }
          const depth = px * qfx + py * qfy + pz * qfz;
          if (depth < grp.minDepth) grp.minDepth = depth;
          grp.draws.push({ d, depth });
        }
        if (groupList.length > 0 && groupList.length < rawDrawList.length) {
          groupList.sort((a, b) => a.minDepth - b.minDepth);
          const ordered = [];
          for (let g = 0; g < groupList.length; g++) {
            const arr = groupList[g].draws;
            if (arr.length > 1) arr.sort((a, b) => a.depth - b.depth);
            for (let j = 0; j < arr.length; j++) ordered.push(arr[j].d);
          }
          for (let j = 0; j < tailDraws.length; j++) ordered.push(tailDraws[j]);
          drawList = ordered;
          cachedGroupRef = rawDrawList;
          cachedGroupLen = rawDrawList.length;
          cachedGroupOctant = octKey;
          cachedGroupEpoch = bindingEpoch;
          cachedGroupOrder = ordered;
        }
      }
    }
    let estimatedTransforms = 0;
    for (let i = 0; i < drawList.length; i++) {
      const d = drawList[i];
      if (!d) continue;
      if (d.isInstancedBatch && d.instanceCount > 0 && d.instanceMatrices && d.instanceMatrices.length >= 16) {
        estimatedTransforms += Math.min(d.instanceCount | 0, Math.floor(d.instanceMatrices.length / 16));
      } else {
        estimatedTransforms += 1;
      }
    }
    ensureDrawCapacity(drawList.length, estimatedTransforms);
    const drawCount = Math.min(drawList.length, maxDraws);
    const floatsPerTransform = transformStride / 4;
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
      const sheen = draw.sheen || [0, 0, 0, 0.5];
      const specFactor = Number.isFinite(draw.specular) ? draw.specular : (Number.isFinite(draw.specularFactor) ? draw.specularFactor : 1.0);
      const occStrength = Number.isFinite(draw.occlusionStrength) ? draw.occlusionStrength : 1.0;
      const uvMask = Number.isFinite(draw.uvMask) ? draw.uvMask : 0.0;
      const spotShVal = Number.isFinite(draw.spotShadow) ? draw.spotShadow : 0.85;
      const shader = draw.customShaderId ?? -1;
      const isDefaultPbr = shader < 0 && !draw.isWater;
      const sRough = surf[0] ?? 0.5;
      const sMetal = surf[1] ?? 0.0;
      const sOp = Number.isFinite(draw.opacity) ? draw.opacity : (surf[2] ?? 1.0);
      const sCoat = coat[0] ?? 0.0;
      const sCoatRough = coat[1] ?? 0.1;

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
        const tColR = isDefaultPbr ? col[0] : 1;
        const tColG = isDefaultPbr ? col[1] : 1;
        const tColB = isDefaultPbr ? col[2] : 1;
        const tEmR = isDefaultPbr ? em[0] : 0;
        const tEmG = isDefaultPbr ? em[1] : 0;
        const tEmB = isDefaultPbr ? em[2] : 0;
        for (let b = 0; b < batchInstCount; b++) {
          const tOff = (transformStart + b) * floatsPerTransform;
          const mBase = b * 16;
          for (let k = 0; k < 16; k++) slabGpuScratch[tOff + k] = mats[mBase + k];
          slabGpuScratch[tOff + 16] = tColR; slabGpuScratch[tOff + 17] = tColG; slabGpuScratch[tOff + 18] = tColB; slabGpuScratch[tOff + 19] = sMetal;
          slabGpuScratch[tOff + 20] = tEmR;  slabGpuScratch[tOff + 21] = tEmG;  slabGpuScratch[tOff + 22] = tEmB;  slabGpuScratch[tOff + 23] = sRough;
          slabGpuScratch[tOff + 24] = sCoat; slabGpuScratch[tOff + 25] = sCoatRough; slabGpuScratch[tOff + 26] = specFactor; slabGpuScratch[tOff + 27] = sOp;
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
        const tColR = isDefaultPbr ? col[0] : 1;
        const tColG = isDefaultPbr ? col[1] : 1;
        const tColB = isDefaultPbr ? col[2] : 1;
        const tEmR = isDefaultPbr ? em[0] : 0;
        const tEmG = isDefaultPbr ? em[1] : 0;
        const tEmB = isDefaultPbr ? em[2] : 0;
        if (allMatchedWasmInOrder && (tColR !== 1 || tColG !== 1 || tColB !== 1 || tEmR !== 0 || tEmG !== 0 || tEmB !== 0 || sMetal !== 0 || sRough !== 0.5 || sCoat !== 0 || sOp !== 1)) {
          allMatchedWasmInOrder = false;
        }
        // Transform color_metallic, emission_roughness, pbr_extra (Group-0 storage PBR!)
        slabGpuScratch[tOff + 16] = tColR; slabGpuScratch[tOff + 17] = tColG; slabGpuScratch[tOff + 18] = tColB; slabGpuScratch[tOff + 19] = sMetal;
        slabGpuScratch[tOff + 20] = tEmR;  slabGpuScratch[tOff + 21] = tEmG;  slabGpuScratch[tOff + 22] = tEmB;  slabGpuScratch[tOff + 23] = sRough;
        slabGpuScratch[tOff + 24] = sCoat; slabGpuScratch[tOff + 25] = sCoatRough; slabGpuScratch[tOff + 26] = specFactor; slabGpuScratch[tOff + 27] = sOp;
        nextTransformSlot += 1;
      }

      const matSlot = nextMatSlot++;
      const mOff = matSlot * floatsPerMat;
      // For default PBR, color & emission live in draw_transforms (so material base_color=1, emissive=0 -> exact match for both storage & legacy paths!)
      matScratch[mOff + 0] = isDefaultPbr ? 1.0 : col[0];
      matScratch[mOff + 1] = isDefaultPbr ? 1.0 : col[1];
      matScratch[mOff + 2] = isDefaultPbr ? 1.0 : col[2];
      matScratch[mOff + 3] = sOp;
      matScratch[mOff + 4] = isDefaultPbr ? 0.0 : em[0];
      matScratch[mOff + 5] = isDefaultPbr ? 0.0 : em[1];
      matScratch[mOff + 6] = isDefaultPbr ? 0.0 : em[2];
      matScratch[mOff + 7] = sRough;
      const xrayAmt = Number.isFinite(draw.xray) ? Math.max(0.0, Math.min(1.0, draw.xray)) : 0.0;
      const glassReflect = xrayAmt > 0.001 ? -xrayAmt : (Number.isFinite(draw.glassReflect) ? draw.glassReflect : 0.0);
      const translucency = Number.isFinite(draw.translucency) ? draw.translucency : (surf[3] || 0.0);
      const alphaCutoff = Number.isFinite(draw.alphaCutoff) ? draw.alphaCutoff : 0.0;
      const lightmapIntensity = Number.isFinite(draw.lightmapIntensity) ? draw.lightmapIntensity : 0.0;
      const effUvMask = uvMask || (lightmapIntensity > 0.001 ? 8 : 0);
      matScratch[mOff + 8] = sMetal; matScratch[mOff + 9] = sCoat; matScratch[mOff + 10] = glassReflect; matScratch[mOff + 11] = translucency;
      matScratch[mOff + 12] = uvScale[0] ?? 1.0;
      matScratch[mOff + 13] = uvScale[1] ?? 1.0;
      matScratch[mOff + 14] = (maps[0] > 0 ? 1.0 : 0.0) + (maps[2] > 0 ? 0.25 : 0.0);
      // Section clipping and pending specializations use the generic shader.
      // Encode no normal / XYZ / BC5 as 0 / 1 / 2, retaining the detail bit.
      const normalFormat = maps[1] > 0 ? (gpuTextures.get(maps[1])?.isBc5Normal ? 2 : 1) : 0;
      matScratch[mOff + 15] = normalFormat + (detailMap > 0 ? 0.25 : 0.0);
      matScratch[mOff + 16] = sheen[0] ?? 0.0;
      matScratch[mOff + 17] = sheen[1] ?? 0.0;
      matScratch[mOff + 18] = sheen[2] ?? 0.0;
      matScratch[mOff + 19] = sheen[3] ?? 0.5;
      matScratch[mOff + 20] = specFactor;
      matScratch[mOff + 21] = occStrength;
      matScratch[mOff + 22] = effUvMask;
      matScratch[mOff + 23] = (maps[3] > 0 || detailMap > 0) && (em[0] > 0 || em[1] > 0 || em[2] > 0) && lightmapIntensity <= 0.001 ? 1.0 : 0.0;
      matScratch[mOff + 24] = sCoatRough;
      matScratch[mOff + 25] = spotShVal;
      matScratch[mOff + 26] = alphaCutoff;
      matScratch[mOff + 27] = lightmapIntensity;

      const resolvedDetailMap = detailMap > 0 ? detailMap : (maps[3] || 0);
      const hasAnyMap = Boolean(maps[0] || maps[1] || maps[2] || resolvedDetailMap);
      const canStorageMat = Boolean(
        isDefaultPbr &&
        !sbOn &&
        alphaCutoff <= 0.001 &&
        lightmapIntensity <= 0.001 &&
        translucency <= 0.001 &&
        Math.abs(glassReflect) <= 0.001 &&
        (sheen[0] || 0) === 0 && (sheen[1] || 0) === 0 && (sheen[2] || 0) === 0 &&
        (!hasAnyMap || ((uvScale[0] ?? 1) === 1 && (uvScale[1] ?? 1) === 1 && effUvMask === 0 && occStrength === 1.0 && !(resolvedDetailMap && (em[0] === 0 && em[1] === 0 && em[2] === 0)))) &&
        (!sceneHasSpotShadows || spotShVal === 0.85)
      );
      const persistent=options.persistentDraws!==false;
      let item=persistent?drawRecords[matSlot]:null;
      if(!item){
        item={matSlot, offsets:[matSlot*matAlign], epoch:-1};
        if(persistent)drawRecords[matSlot]=item;
      }
      if(item.epoch!==bindingEpoch || item.shader!==shader || item.gpuMesh!==gpuMesh ||
          item.a!==maps[0] || item.n!==maps[1] || item.o!==maps[2] || item.detailMap!==resolvedDetailMap){
        item.epoch=bindingEpoch;item.shader=shader;item.gpuMesh=gpuMesh;
        item.a=maps[0];item.n=maps[1];item.o=maps[2];item.detailMap=resolvedDetailMap;
        item.group=null;
        if(persistent)stats.drawRecordUpdates++;
      }else stats.drawRecordHits++;
      item.slot=transformStart;item.instanceCount=batchInstCount;item.isInstancedBatch=isGpuBatch;
      item.canStorageMat=canStorageMat;
      item.cutout = alphaCutoff > 0.001 && maps[0] > 0;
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
      const albTex = it.maps[0] ? gpuTextures.get(it.maps[0]) : null;
      const nonOpaqueTex = Boolean(!it.cutout && albTex && albTex.opaque === false);
      if (
        Boolean(it.draw.blend) ||
        Boolean(it.draw.transparent) ||
        (it.draw.xray || 0) > 0.001 ||
        op < 0.995 ||
        lookdevGlass ||
        !it.gpuMesh.opaqueVertices ||
        nonOpaqueTex
      ) {
        rawTransparentDraws.push(it);
      } else {
        opaqueDraws.push(it);
      }
    }
    ensureOitTargets(fw, fh);
    const useOitThisFrame = Boolean(
      _oitEnabled &&
      oitAccumView &&
      oitRevealView &&
      oitPipelines.get(-1) &&
      rawTransparentDraws.length > 0 &&
      // Every transparent draw needs the matching two-target shader and
      // vertex layout. Otherwise sort the whole set in the regular pass.
      rawTransparentDraws.every(it =>
        (it.gpuMesh.uvF32 ? oitPipelinesF32Uv : oitPipelines).has(it.draw.customShaderId ?? -1))
    );
    const transparentDraws = (!useOitThisFrame && rawTransparentDraws.length > 1)
      ? sortTransparentDraws(rawTransparentDraws, [cx, cy, cz])
      : rawTransparentDraws;
    stats.transparentDraws = transparentDraws.length;
    stats.oitActive = useOitThisFrame;
    // R8: Snapshot draw metadata for zero-overhead on-demand GPU 1x1 r32uint pixel picking
    _lastPickViewport = { width: fw, height: fh };
    _lastPickDraws = new Array(sceneDraws.length);
    for (let pi = 0; pi < sceneDraws.length; pi++) {
      const it = sceneDraws[pi];
      const d = it.draw;
      _lastPickDraws[pi] = {
        gpuMesh: it.gpuMesh,
        slot: it.slot,
        instanceCount: it.instanceCount || 1,
        isInstancedBatch: Boolean(it.isInstancedBatch),
        bimId: d.bimId !== undefined ? (d.bimId | 0) : (d.id | 0),
        instanceBimIds: d.instanceBimIds || null,
        drawId: d.id,
        handle: d.handle !== undefined ? d.handle : d.id,
        cullBack: d.doubleSided === false || d.cullMode === "back",
        pickable: d.pickable !== false,
      };
    }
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
    postScratch[8] = postState.gtaoStrength;
    postScratch[9] = postState.cadEdgeStrength;
    postScratch[10] = postState.blueprintMode;
    postScratch[11] = useOitThisFrame ? 1.0 : 0.0;
    uploadWords(postParamsBuffer, 0, postScratch, 12);

    // Skip prevHdrTexture allocation & copy when no registered ImageEffect references binding 3 (`prev`).
    const needHistory = imageEffectEntries.some((fx) => fx.usesPrev) || options.skipUnusedHistory === false;
    if (needHistory && !prevHdrTexture) {
      prevHdrTexture = device.createTexture({
        size: [fw, fh, 1],
        format: hdrFormat,
        usage: TEX_RENDER | TEX_BINDING | TEX_COPY_SRC | TEX_COPY_DST,
      });
      prevHdrView = _tagView(prevHdrTexture.createView?.() || null);
    }
    if (historyInMain && needHistory && prevHdrTexture) {
      if (options.swapHistory !== false) {
        const tmpTex = hdrTexture; hdrTexture = prevHdrTexture; prevHdrTexture = tmpTex;
        const tmpView = hdrView; hdrView = prevHdrView; prevHdrView = tmpView;
        stats.historySwaps++;
      } else {
        encoder.copyTextureToTexture?.({ texture: hdrTexture }, { texture: prevHdrTexture }, [fw, fh, 1]);
        stats.historyCopies++;
      }
    }
    for (let ai = 0; ai < geometryAccelerators.length; ai++) {
      geometryAccelerators[ai]?.onBeginFrame?.(encoder, { fw, fh, frameScratch, opaqueDraws, transparentDraws });
    }
    const eligible = meshletsEnabled && meshletPass && device.features?.has("indirect-first-instance")
      && typeof flintSelectMeshlets==="function"
      ? flintSelectMeshlets(opaqueDraws, geometry, clipPlanes, meshletCandidates, options.meshletBudget ?? 64) : [];
    // Shade occluders once, in submission order. Only their actual depth
    // can remove later work. No second rasterization, bias, history or
    // changes to the strict-less depth test, even after a camera cut.
    // v36: Never split `mainPass` mid-frame by default (legacy `opaquePrefix` split forces
    // a 24 B/px HDR+Depth store/reload and breaks instancing on the second half). Only engage
    // legacy mid-frame split when explicitly requested (`hierarchicalZ: true | "split"`).
    let split=0;
    if(forceZ && !sbOn && meshletsEnabled && meshletPass &&
       device.features?.has("indirect-first-instance") && typeof flintOcclusionRanges==="function" &&
       frameScratch[104]<=0.5 && opaqueDraws.length>1 &&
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
      const hasFoliageW = Boolean(computeWorkload.foliage && typeof computeEngine.dispatchFoliage === "function");
      const hasPartW = Boolean(computeWorkload.particles && typeof computeEngine.dispatchParticles64K === "function");
      const hasSkinW = Boolean(computeWorkload.skinning && typeof computeEngine.dispatchSkinning === "function");
      const canShareSimPass =
        computeEngine.capabilities?.sharedComputePass &&
        !grid &&
        !computeWorkload.skinning?.clip &&
        ((hasFoliageW ? 1 : 0) + (hasPartW ? 1 : 0) + (hasSkinW ? 1 : 0)) > 1;
      const sharedSimPass = canShareSimPass ? encoder.beginComputePass({ label: "flint-compute-sim" }) : null;
      if (hasFoliageW) {
        dispatchedFoliage = computeEngine.dispatchFoliage(encoder, {
          time,
          camX: cx,
          camY: cy,
          camZ: cz,
          ...computeWorkload.foliage,
          ...(sharedSimPass ? { pass: sharedSimPass } : {}),
        });
        stats.computeDispatches += 1;
      }
      if (hasPartW) {
        dispatchedParticles = computeEngine.dispatchParticles64K(encoder, {
          time,
          ...(grid ? { groundY: -1e20 } : {}),
          ...computeWorkload.particles,
          ...(sharedSimPass ? { pass: sharedSimPass } : {}),
        });
        if (grid && dispatchedParticles.count) {
          grid.collideParticles(encoder, dispatchedParticles.buffer, dispatchedParticles.count);
          stats.computeDispatches += 1;
        }
        stats.computeDispatches += 1;
      }
      if (hasSkinW) {
        dispatchedSkinning = computeEngine.dispatchSkinning(encoder, {
          time,
          ...computeWorkload.skinning,
          ...(sharedSimPass ? { pass: sharedSimPass } : {}),
        });
        if (computeWorkload.skinning.clip) stats.computeDispatches += 1;
        stats.computeDispatches += 1;
      }
      sharedSimPass?.end();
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

    function encodeSurfaceDrawList(pass, list, fbg, useTransparent = false, indirect = false, depthPrepass = false, useOit = false) {
      const pipeTable = useOit ? oitPipelines : (useTransparent ? transparentPipelines : pipelines);
      const pipeTableF32 = useOit ? oitPipelinesF32Uv : (useTransparent ? transparentPipelinesF32Uv : pipelinesF32Uv);
      const defaultPipe = useOit ? oitPipelines.get(-1) : (pipeTable.get(-1) || pipelines.get(-1));
      const defaultPipeF32 = useOit ? (oitPipelinesF32Uv.get(-1) || defaultPipe) : (pipeTableF32.get(-1) || pipelinesF32Uv.get(-1) || defaultPipe);
      const mainOpaque = !useTransparent && !useOit && fbg === frameBindGroup;
      const sceneHasLights = lightCount > 0;
      const sceneHasShadows = frameScratch[55] > 0.5;
      const sceneHasFog = frameScratch[54] > 0.00001;
      const sceneHasIblSh = frameScratch[96] > 0.5;
      const sceneHasToon = frameScratch[100] > 0.01;
      const sceneHasGlass = frameScratch[104] > 0.5;
      function pipelineFor(item) {
        const id = item.draw.customShaderId ?? -1;
        const uvF32 = Boolean(item.gpuMesh.uvF32);
        if (id >= 0) {
          return (uvF32 ? pipeTableF32.get(id) : pipeTable.get(id)) || pipeTable.get(id) || pipelines.get(id) || (uvF32 ? defaultPipeF32 : defaultPipe);
        }
        // The generic shader handles water and section clipping. Keep discard
        // out of ordinary untextured variants to preserve early depth testing.
        if (!mainOpaque || sbOn) return uvF32 ? defaultPipeF32 : defaultPipe;
        const early = options.earlyDepth !== false;
        const hasAlbedo = Boolean(item.a);
        const hasNormal = Boolean(item.n);
        const hasOrm = Boolean(item.o);
        const hasDetail = Boolean(item.detailMap);
        const plain = options.specialize !== false && !hasAlbedo && !hasNormal && !hasOrm && !hasDetail;
        const off = item.matSlot * floatsPerMat;
        const fastLobe = options.fastShading !== false &&
          matScratch[off + 10] === 0 && matScratch[off + 11] === 0 &&
          matScratch[off + 16] === 0 && matScratch[off + 17] === 0 && matScratch[off + 18] === 0;
        const cullBack = item.draw.doubleSided === false || item.draw.cullMode === "back";
        const hasBc5 = matScratch[off + 15] >= 2;
        const hasUv1 = matScratch[off + 22] > 0.5;
        const storageMat = Boolean(item.canStorageMat && options.storageMaterials !== false && (plain ? defaultPlainStorageMod : defaultMainStorageMod));
        if (early && options.specialize !== false && (defaultMainMod || defaultPlainMod)) {
          const mask =
            (hasAlbedo ? 1 : 0) | (hasNormal ? 2 : 0) | (hasOrm ? 4 : 0) | (hasDetail ? 8 : 0) |
            (sceneHasLights ? 16 : 0) | (sceneHasShadows ? 32 : 0) | (sceneHasFog ? 64 : 0) |
            (sceneHasIblSh ? 128 : 0) | (sceneHasToon ? 256 : 0) | (sceneHasGlass ? 512 : 0) |
            (fastLobe ? 1024 : 0) | (hasBc5 ? 2048 : 0) | (hasUv1 ? 4096 : 0) |
            (cullBack ? 8192 : 0) | (uvF32 ? 16384 : 0) | (plain ? 32768 : 0) |
            (sceneHasSpotShadows ? 65536 : 0) | (storageMat ? 131072 : 0) |
            (depthPrepass ? 262144 : 0);
          const spec = _getSpecializedSurfacePipeline(mask, {
            hasAlbedo, hasNormal, hasOrm, hasDetail,
            hasLights: sceneHasLights, hasShadows: sceneHasShadows, hasSpotShadows: sceneHasSpotShadows,
            hasFog: sceneHasFog, hasIblSh: sceneHasIblSh, hasToon: sceneHasToon, hasGlass: sceneHasGlass,
            fastLobe, hasBc5, hasUv1, cullBack, uvF32, unmapped: plain, storageMat, depthPrepass,
          });
          if (spec) return spec;
        }
        if (depthPrepass) {
          if (storageMat && plain && plainStoragePrepassPipeline) return plainStoragePrepassPipeline;
          if (earlyPrepassPipeline) return earlyPrepassPipeline;
        }
        if (uvF32) return defaultPipeF32;
        if (early && storageMat && plain && plainStoragePipeline) return plainStoragePipeline;
        if (early && fastLobe) {
          const fast = plain ? fastPlainPipeline : fastMappedPipeline;
          if (fast) return fast;
        }
        if (plain) {
          const variant = early ? plainPipeline : plainClipPipeline;
          if (variant) return variant;
        }
        return early && earlyPipeline ? earlyPipeline : defaultPipe;
      }
      let activePipe = null;
      let activeBg1 = null;
      let activeBg1Off = -1;
      let activePosBuf = null;
      let activeAttrBuf = null;
      let activeIdxBuf = null;
      let activeIdxFmt = null;
      let calls = 0;
      let tris = 0;
      let instBatches = 0;
      let instDraws = 0;
      const zeroOffsetArr = [0];
      for (let i = 0; i < list.length; ) {
        const item = list[i];
        const customId = item.draw.customShaderId ?? -1;
        const pipe = pipelineFor(item);
        if (!pipe) { i++; continue; }
        let batchCount = 1;
        let drawInstances = item.instanceCount || 1;
        // Eligible materials can still be using a uniform fallback while the
        // storage pipeline compiles. Only the latter can batch unlike materials.
        const useSto = Boolean(pipe._storageMat);
        const mOffA = item.matSlot * floatsPerMat;
        while (!useTransparent && i + batchCount < list.length) {
          const nxt = list[i + batchCount];
          if (nxt.slot !== item.slot + drawInstances) break;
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
          if (!(useSto && nxt.canStorageMat)) {
            if (item.isInstancedBatch || nxt.isInstancedBatch) break;
            const mOffB = nxt.matSlot * floatsPerMat;
            let sameMat = true;
            for (let k = 0; k < 28; k++) {
              if (matScratch[mOffA + k] !== matScratch[mOffB + k]) { sameMat = false; break; }
            }
            if (!sameMat) break;
          }
          drawInstances += nxt.instanceCount || 1;
          batchCount++;
        }
        const fast = pipe === fastPlainPipeline || pipe === fastMappedPipeline || pipe !== defaultPipe;
        if (fast) stats.fastDraws++;
        if (pipe !== defaultPipe && pipe !== earlyPipeline) stats.specializedDraws++;
        if (mainOpaque) stats.earlyDraws++;
        if (pipe !== activePipe) {
          pass.setPipeline(pipe);
          if (fbg) pass.setBindGroup(0, fbg);
          activePipe = pipe;
        }
        if (!pipe._storageOnly) {
          const matBg = item.group ||= getMaterialBindGroup(
            item.a || 0, item.n || 0, item.o || 0, customId, item.detailMap || 0);
          if (matBg) {
            const wantOff = useSto ? 0 : item.offsets[0];
            if (matBg !== activeBg1 || wantOff !== activeBg1Off) {
              if (hasDynamicMaterialOffset) {
                pass.setBindGroup(1, matBg, useSto ? zeroOffsetArr : item.offsets);
              } else {
                pass.setBindGroup(1, matBg);
              }
              activeBg1 = matBg;
              activeBg1Off = wantOff;
            }
          }
        }
        const posBuf = item.gpuMesh.posBuffer || item.gpuMesh.vertexBuffer;
        if (posBuf !== activePosBuf) {
          pass.setVertexBuffer(0, posBuf);
          activePosBuf = posBuf;
        }
        const attrBuf = item.gpuMesh.attrBuffer || null;
        if (attrBuf && attrBuf !== activeAttrBuf) {
          pass.setVertexBuffer(1, attrBuf);
          activeAttrBuf = attrBuf;
        }
        if (item.gpuMesh.indexBuffer && item.gpuMesh.indexCount > 0) {
          if (item.gpuMesh.indexBuffer !== activeIdxBuf || item.gpuMesh.indexFormat !== activeIdxFmt) {
            pass.setIndexBuffer(item.gpuMesh.indexBuffer, item.gpuMesh.indexFormat);
            activeIdxBuf = item.gpuMesh.indexBuffer;
            activeIdxFmt = item.gpuMesh.indexFormat;
          }
          if (indirect && item.clusterStart !== undefined) {
            const n = (item.occlusionBox || item.gpuMesh.meshlets).length / 8;
            for (let k = 0; k < n; k++) pass.drawIndexedIndirect(clusters.commands, (item.clusterStart + k) * 20);
            calls += n - 1;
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

    // Pass 0: Forward+ Light Clustering compute pass (CPU pre-transformed view-space spheres + dirty-skip)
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
      const nzSlices = 24;
      const zScale = nzSlices / Math.log2(farP / nearP);
      const zBias = -Math.log2(nearP) * zScale;
      clusterScratch[0] = 16; clusterScratch[1] = 9; clusterScratch[2] = nzSlices; clusterScratch[3] = lightCount;
      // proj_info: (near, far, z_scale, z_bias)
      clusterFloatView[4] = nearP; clusterFloatView[5] = farP; clusterFloatView[6] = zScale; clusterFloatView[7] = zBias;
      // Column-major world-to-view mat4x4 (+X right, +Y up, +Z forward)
      // view[0].w = is_ortho, view[1].w = tanHalfFov, view[2].w = aspectRatio, view[3].w = inv_sfV
      clusterFloatView[8]  = rxV;  clusterFloatView[9]  = uxV;  clusterFloatView[10] = fxV;  clusterFloatView[11] = isPersp ? 0.0 : 1.0;
      clusterFloatView[12] = ryV;  clusterFloatView[13] = uyV;  clusterFloatView[14] = fyV;  clusterFloatView[15] = tanHalfFov;
      clusterFloatView[16] = rzV;  clusterFloatView[17] = uzV;  clusterFloatView[18] = fzV;  clusterFloatView[19] = aspectRatio;
      clusterFloatView[20] = dotR; clusterFloatView[21] = dotU; clusterFloatView[22] = dotF; clusterFloatView[23] = isPersp ? (1.0 / sfV) : 1.0;

      // Pre-transform light bounding spheres into view space on CPU (read original radius from srcLights!)
      for (let li = 0; li < lightCount; li++) {
        const lb = li * 16;
        const sb = li * 4;
        const px = srcLights[lb + 0], py = srcLights[lb + 1], pz = srcLights[lb + 2];
        const radius = srcLights[lb + 3];
        if (radius <= 0) {
          lightSpheresScratch[sb] = 0; lightSpheresScratch[sb + 1] = 0; lightSpheresScratch[sb + 2] = 0; lightSpheresScratch[sb + 3] = 0;
          continue;
        }
        let scx = rxV * px + ryV * py + rzV * pz + dotR;
        let scy = uxV * px + uyV * py + uzV * pz + dotU;
        let scz = fxV * px + fyV * py + fzV * pz + dotF;
        let sr = radius;
        if (lightScratch[lb + 11] > 0.5) {
          const dx = lightScratch[lb + 8], dy = lightScratch[lb + 9], dz = lightScratch[lb + 10];
          const vdx = rxV * dx + ryV * dy + rzV * dz;
          const vdy = uxV * dx + uyV * dy + uzV * dz;
          const vdz = fxV * dx + fyV * dy + fzV * dz;
          const dlen = Math.hypot(vdx, vdy, vdz);
          const outerCos = Math.max(-1.0, Math.min(1.0, lightScratch[lb + 13]));
          if (dlen > 1e-6 && outerCos > 0.0) {
            const sdx = vdx / dlen, sdy = vdy / dlen, sdz = vdz / dlen;
            if (outerCos > 0.70710678) {
              sr = radius / (2.0 * outerCos);
              scx += sdx * sr; scy += sdy * sr; scz += sdz * sr;
            } else {
              sr = radius * Math.sqrt(Math.max(0.0, 1.0 - outerCos * outerCos));
              const shift = radius * outerCos;
              scx += sdx * shift; scy += sdy * shift; scz += sdz * shift;
            }
          }
        }
        lightSpheresScratch[sb] = scx;
        lightSpheresScratch[sb + 1] = scy;
        lightSpheresScratch[sb + 2] = scz;
        lightSpheresScratch[sb + 3] = sr;
      }

      // Dirty-skip clusterPipeline when lights & camera view/projection are unchanged
      let clusterSame = !viewBatch && clusterCacheValid && clusterCacheLightCount === lightCount;
      for (let k = 0; k < 24; k++) {
        if (clusterCacheWords[k] !== clusterScratch[k]) clusterSame = false;
        clusterCacheWords[k] = clusterScratch[k];
      }
      for (let k = 0; k < lightCount * 4; k++) {
        if (clusterCacheWords[24 + k] !== lightSpheresU32[k]) clusterSame = false;
        clusterCacheWords[24 + k] = lightSpheresU32[k];
      }
      clusterCacheLightCount = lightCount;
      clusterCacheValid = !viewBatch;

      uploadWords(clusterParamsBuffer, 0, clusterScratch, 24);
      uploadWords(lightSpheresBuffer, 0, lightSpheresScratch, lightCount * 4);
      if (clusterSame) {
        stats.clusterSkips += 1;
      } else {
        const cPass = encoder.beginComputePass({ label: "lights" });
        cPass.setPipeline(clusterPipeline);
        cPass.setBindGroup(0, clusterBindGroup);
        cPass.dispatchWorkgroups(4, 3, 6);
        cPass.end();
      }
    }

    // Pass 0.2: Dispatch 3DGS GPU depth-key + bitonic sort BEFORE mainPass (enables drawing splats inside mainPass!)
    const hasSplats = (splatVisibleCount > 0 || splatTotalCount > 0) && Boolean(splatPipeline) && Boolean(hdrView) && Boolean(depthView);
    let activeSplatBg = null;
    if (hasSplats) {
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
      activeSplatBg = splatVisibleCount > 0 ? _ensureSplatBindGroup() : null;
      if (activeSplatBg) {
        for (let k = 0; k < 16; k++) splatUniformScratch[k] = frameScratch[k];
        splatUniformScratch[16] = cx; splatUniformScratch[17] = cy; splatUniformScratch[18] = cz; splatUniformScratch[19] = effTan;
        splatUniformScratch[20] = spFwd[0]; splatUniformScratch[21] = spFwd[1]; splatUniformScratch[22] = spFwd[2]; splatUniformScratch[23] = effAspect;
        splatUniformScratch[24] = spRgt[0]; splatUniformScratch[25] = spRgt[1]; splatUniformScratch[26] = spRgt[2]; splatUniformScratch[27] = effHalfH;
        splatUniformScratch[28] = spUp[0]; splatUniformScratch[29] = spUp[1]; splatUniformScratch[30] = spUp[2]; splatUniformScratch[31] = 0.01;
        splatUniformScratch[32] = fw; splatUniformScratch[33] = fh; splatUniformScratch[34] = splatMaxShDeg; splatUniformScratch[35] = splatVec4Stride;
        for (let k = 0; k < 8; k++) splatUniformScratch[36 + k] = frameScratch[108 + k];
        uploadWords(splatUniformBuffer, 0, splatUniformScratch, 44);
      }
    }

    function depthDraws(pass, cache, pipeline, cullPipe, casters) {
      const limit = casters.length;
      const sPass = cache.begin(pass, limit);
      let activeShadowPipe = null;
      let activePosBuf = null;
      let activeIdxBuf = null;
      let activeIdxFmt = null;
      sPass.setBindGroup(0, shadowBindGroup);
      for (let i = 0; i < limit; ) {
        const first = casters[i];
        const useCull = Boolean(cullPipe && (first.draw.doubleSided === false || first.draw.cullMode === "back"));
        const wantPipe = useCull ? cullPipe : pipeline;
        if (wantPipe !== activeShadowPipe) {
          sPass.setPipeline(wantPipe);
          activeShadowPipe = wantPipe;
        }
        let count = 1;
        let instCount = first.instanceCount || 1;
        while (
          i + count < limit &&
          casters[i + count].gpuMesh === first.gpuMesh &&
          casters[i + count].slot === first.slot + instCount &&
          Boolean(casters[i + count].draw.doubleSided === false || casters[i + count].draw.cullMode === "back") === useCull
        ) {
          instCount += casters[i + count].instanceCount || 1;
          count++;
        }
        // Bind ONLY Stream 0 posBuffer (12 B/v) with VB/IB dedup!
        const posBuf = first.gpuMesh.posBuffer || first.gpuMesh.vertexBuffer;
        if (posBuf !== activePosBuf) {
          sPass.setVertexBuffer(0, posBuf);
          activePosBuf = posBuf;
        }
        if (first.gpuMesh.indexBuffer && first.gpuMesh.indexCount > 0) {
          const idxBuf = first.gpuMesh.shadowIndexBuffer || first.gpuMesh.indexBuffer;
          if (idxBuf !== activeIdxBuf || first.gpuMesh.indexFormat !== activeIdxFmt) {
            sPass.setIndexBuffer(idxBuf, first.gpuMesh.indexFormat);
            activeIdxBuf = idxBuf;
            activeIdxFmt = first.gpuMesh.indexFormat;
          }
          sPass.drawIndexed(first.gpuMesh.indexCount, instCount, 0, 0, first.slot);
        } else {
          sPass.draw(first.gpuMesh.vertexCount, instCount, 0, first.slot);
        }
        i += count;
      }
      cache.finish(sPass);
    }

    // Check Auto-Wired Static Opaque Megabuffer + 2-Phase SPD Hi-Z + 32-Bit VisBuffer eligibility
    const allowAutoMega = Boolean(
      !viewBatch &&
      !forceZ &&
      !lookdevGlass &&
      !sbOn &&
      !customShaders.get(-1)?.hasCustom &&
      geometryAccelerators.length === 0 &&
      hdrView && depthView
    );
    const autoMegaActive = _syncAutoMega(rawDrawList, geometry, lightCount, allowAutoMega);
    if (autoMegaActive && (fw !== autoMegaLastW || fh !== autoMegaLastH)) {
      autoMegaHasHistory = false;
      autoMegaLastW = fw;
      autoMegaLastH = fh;
    }
    stats.megabufferActive = autoMegaActive;
    stats.visBufferActive = autoMegaActive;
    stats.megabufferTris = autoMegaActive ? autoMegaTris : 0;

    // Reuse only the actual light-space map. A change in caster membership,
    // geometry or light-space projection invalidates it, including an empty scene.
    const hasShadow = shadowPipeline && shadowView && frameBindGroup;
    const shadowCandidates = lookdevGlass ? sceneDraws : opaqueDraws;
    const casters = hasShadow && options.shadowCulling !== false
      ? visibleIn(shadowCandidates, frameScratch, 16) : shadowCandidates;
    stats.shadowCulled += shadowCandidates.length - casters.length;
    const reuseShadow = hasShadow && sameShadow(casters);
    if (reuseShadow) stats.shadowHits++;
    else if (hasShadow && (shadowCandidates.length || stats.shadowRenders)) {
      let useMegaShadow = false;
      if (autoMegaActive && autoMega && options.megabufferShadow !== false) {
        if (options.megabufferShadow === true) {
          useMegaShadow = true;
        } else {
          // Use hardware-indexed shadowIndexBuffer + shadowBundles when casters collapse to <=16 instanced draws
          // (4x post-transform vertex cache reuse!); switch to 1-Draw Megabuffer Shadow for >16 unique draw batches!
          let shadowBatches = 0;
          for (let ci = 0; ci < casters.length; ) {
            const first = casters[ci];
            const useCull = Boolean(shadowCullPipeline && (first.draw.doubleSided === false || first.draw.cullMode === "back"));
            let cnt = 1, ic = first.instanceCount || 1;
            while (
              ci + cnt < casters.length &&
              casters[ci + cnt].gpuMesh === first.gpuMesh &&
              casters[ci + cnt].slot === first.slot + ic &&
              Boolean(casters[ci + cnt].draw.doubleSided === false || casters[ci + cnt].draw.cullMode === "back") === useCull
            ) { ic += casters[ci + cnt].instanceCount || 1; cnt++; }
            shadowBatches++;
            if (shadowBatches > 16) { useMegaShadow = true; break; }
            ci += cnt;
          }
        }
      }
      function drawAlphaCasters(pass, alphaList) {
        if (!alphaList.length || !shadowAlphaPipeline || !shadowBindGroup) return;
        pass.setBindGroup(0, shadowBindGroup);
        let activePipe = null;
        for (let ai = 0; ai < alphaList.length; ai++) {
          const item = alphaList[ai];
          const wantPipe = (item.gpuMesh.uvF32 && shadowAlphaPipelineF32Uv) ? shadowAlphaPipelineF32Uv : shadowAlphaPipeline;
          if (!wantPipe || !item.gpuMesh.attrBuffer) continue;
          if (!item.group) {
            item.group = getMaterialBindGroup(item.a, item.n, item.o, item.shader, item.detailMap);
          }
          if (!item.group) continue;
          if (wantPipe !== activePipe) {
            pass.setPipeline(wantPipe);
            activePipe = wantPipe;
          }
          pass.setBindGroup(1, item.group, item.offsets);
          pass.setVertexBuffer(0, item.gpuMesh.posBuffer || item.gpuMesh.vertexBuffer);
          pass.setVertexBuffer(1, item.gpuMesh.attrBuffer);
          const ic = item.instanceCount || 1;
          if (item.gpuMesh.indexBuffer && item.gpuMesh.indexCount > 0) {
            pass.setIndexBuffer(item.gpuMesh.indexBuffer, item.gpuMesh.indexFormat);
            pass.drawIndexed(item.gpuMesh.indexCount, ic, 0, 0, item.slot);
          } else {
            pass.draw(item.gpuMesh.vertexCount, ic, 0, item.slot);
          }
        }
      }
      const alphaCasters = shadowAlphaPipeline
        ? casters.filter((it) => it.cutout)
        : [];
      const solidCasters = alphaCasters.length
        ? casters.filter((it) => !it.cutout)
        : casters;
      const activeShadowPipe = (sbOn && shadowSectionPipeline) ? shadowSectionPipeline : shadowPipeline;
      const activeShadowCullPipe = (sbOn && shadowSectionPipeline) ? shadowSectionPipeline : shadowCullPipeline;
      if (useMegaShadow) {
        const fallbackCasters = solidCasters.filter((it) => !autoMegaDrawSet.has(it.draw));
        autoMega.encodeShadowCull(encoder, {
          lightViewProj: frameScratch.subarray(16, 32),
          sunDir: [sx, sy, sz],
          width: 1024,
          height: 1024,
          enableConeCull: true,
        });
        const shadow = encoder.beginRenderPass({ label: "shadow", colorAttachments: [],
          depthStencilAttachment: { view: shadowView, depthLoadOp: "clear", depthStoreOp: "store", depthClearValue: 1 } });
        autoMega.drawShadow(shadow, frameBuffer);
        if (fallbackCasters.length) depthDraws(shadow, shadowBundles, activeShadowPipe, activeShadowCullPipe, fallbackCasters);
        if (alphaCasters.length) drawAlphaCasters(shadow, alphaCasters);
        shadow.end();
        stats.shadowRenders++;
      } else {
        const shadow = encoder.beginRenderPass({ label: "shadow", colorAttachments: [],
          depthStencilAttachment: { view: shadowView, depthLoadOp: "clear", depthStoreOp: "store", depthClearValue: 1 } });
        if (solidCasters.length) depthDraws(shadow, shadowBundles, activeShadowPipe, activeShadowCullPipe, solidCasters);
        if (alphaCasters.length) drawAlphaCasters(shadow, alphaCasters);
        shadow.end();
        stats.shadowRenders++;
      }
    }

    // Pass 0.6: Planar Water Reflection Pass (depthStoreOp: "discard" + Late-Sky Early-Z!)
    if (waterEnabled && waterReflView && waterReflDepthView && frameReflBindGroup) {
      frameReflScratch.set(frameScratch);
      const h2 = 2.0 * waterLevelY;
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
      uploadWords(frameReflBuffer, 0, frameReflScratch, 116);
      const reflPass = encoder.beginRenderPass({
        label: "reflection",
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
          depthStoreOp: "discard",
          depthClearValue: 1.0,
        },
      });
      const reflected = options.reflectionCulling !== false ? visibleIn(opaqueDraws, frameReflScratch, 0) : opaqueDraws;
      const glass = options.reflectionCulling !== false ? visibleIn(transparentDraws, frameReflScratch, 0) : transparentDraws;
      stats.reflectionCulled += opaqueDraws.length + transparentDraws.length - reflected.length - glass.length;
      encodeSurfaceDrawList(reflPass, reflected, frameReflBindGroup, false);
      // Late-Sky Early-Z: draw sky AFTER opaque geometry so hardware Early-Z skips occluded sky pixels
      if (skyPipeline) {
        reflPass.setPipeline(skyPipeline);
        reflPass.setBindGroup(0, frameReflBindGroup);
        reflPass.draw(3, 1, 0, 0);
      }
      if (glass.length) encodeSurfaceDrawList(reflPass, glass, frameReflBindGroup, true);
      reflPass.end();
    }

    // Pass 1: HDR Main PBR / Custom `emit_wgsl()` Render Pass (or Auto-Wired 2-Phase SPD Hi-Z + 32-Bit VisBuffer)
    let drawCalls = 0;
    let triangles = 0;
    let instancedBatches = 0;
    let instancedDraws = 0;
    const inlineSplatsInMain = Boolean(activeSplatBg && !waterEnabled);
    const wantGtao = Boolean((postState.gtaoStrength > 0.001 || postState.cadEdgeStrength > 0.001 || postState.blueprintMode > 0.001) && gtaoPipeline && gtaoBindGroup && depthView && gtaoView);
    const mainNeedsDepthStore = Boolean(waterEnabled || wantGtao || useOitThisFrame || (activeSplatBg && !inlineSplatsInMain));
    stats.depthPrepassActive = false;
    if (hdrView && depthView && autoMegaActive && autoMega && autoVisBuf && autoHiZ) {
      const vpSub = frameScratch.subarray(0, 16);
      autoMega.updateCamera({
        viewProj: vpSub,
        cameraPos: [cx, cy, cz],
        sunDir: [sx, sy, sz],
        sunColor: sunlight,
        width: fw,
        height: fh,
      });
      const hasIndirectFirstInst = Boolean(device.features?.has("indirect-first-instance"));
      const hadHistory = autoMegaHasHistory && hasIndirectFirstInst;

      // Phase 1: Previous-frame Hi-Z + Frustum + Normal-Cone + Subpixel Cull -> 32-Bit VisBuffer Raster
      autoMega.encodeCull(encoder, {
        vp: vpSub,
        cameraPos: [cx, cy, cz],
        width: fw,
        height: fh,
        hiz: hadHistory ? autoHiZ : null,
        enableHiZ: hadHistory,
        phase: 1,
      });
      autoVisBuf.encodeVisRaster(encoder, autoMega, depthView, fw, fh, {
        frameBuffer,
        loadOp: "clear",
        allocateHdr: false,
        label: "visRasterP1",
      });
      drawCalls += 1;

      // Build current-frame SPD Hi-Z depth pyramid (1 compute pass!)
      autoHiZ.build(encoder, depthView, fw, fh, { force: true });
      autoMegaHasHistory = true;

      // Phase 2: GPU-driven indirect re-test of occluded candidates -> VisBuffer Raster (loadOp: "load")
      if (hadHistory) {
        autoMega.encodeCull(encoder, {
          vp: vpSub,
          cameraPos: [cx, cy, cz],
          width: fw,
          height: fh,
          hiz: autoHiZ,
          enableHiZ: true,
          phase: 2,
          indirectPhase2: true,
        });
        autoVisBuf.encodeVisRaster(encoder, autoMega, depthView, fw, fh, {
          frameBuffer,
          loadOp: "load",
          allocateHdr: false,
          label: "visRasterP2",
        });
        drawCalls += 1;
      }
      triangles += autoMegaTris;

      const fallbackOpaque = opaqueDraws.filter((it) => !autoMegaDrawSet.has(it.draw));
      const hasPostVisDraws = Boolean(
        fallbackOpaque.length > 0 ||
        (!useOitThisFrame && transparentDraws.length > 0) ||
        (waterEnabled && !waterPipeline) ||
        dispatchedFoliage ||
        grid ||
        dispatchedSkinning ||
        dispatchedParticles ||
        inlineSplatsInMain
      );
      const visResolveOpts = {
        hdrView,
        hdrFormat,
        frameBuffer,
        lightBuffer,
        clusterMasksBuffer,
        clusterParamsBuffer,
        shadowView,
        shadowSampler,
        forceRenderResolve: hdrFormat !== "rgba16float",
        label: "visResolve",
      };

      if (!hasPostVisDraws) {
        // Zero-split standalone resolve (1 color-only render pass for rg11b10ufloat, or 1 compute pass for rgba16float)
        autoVisBuf.encodeVisResolve(encoder, autoMega, visResolveOpts);
        drawCalls += 1;
      } else {
        // Inline resolve + fallback opaque + transparent + compute + splats in ONE mainPass!
        const mainPass = encoder.beginRenderPass({
          label: "main",
          colorAttachments: [{
            view: hdrView,
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: skyBot[0], g: skyBot[1], b: skyBot[2], a: 1.0 },
          }],
          depthStencilAttachment: {
            view: depthView,
            depthLoadOp: "load",
            depthStoreOp: mainNeedsDepthStore ? "store" : "discard",
          },
        });
        autoVisBuf.drawVisResolve(mainPass, autoMega, { ...visResolveOpts, depthFormat: "depth32float" });
        drawCalls += 1;
        if (fallbackOpaque.length > 0) {
          const pass = mainBundles.begin(mainPass, fallbackOpaque.length);
          const res = encodeSurfaceDrawList(pass, fallbackOpaque, frameBindGroup, false, false, false);
          mainBundles.finish(pass);
          drawCalls += res.calls;
          triangles += res.tris;
          instancedBatches += res.instBatches;
          instancedDraws += res.instDraws;
        }
        if (!useOitThisFrame && transparentDraws.length > 0) {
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
        if (computeEngine && typeof computeEngine.getGpuBuffers === "function") {
          const cBufs = computeEngine.getGpuBuffers();
          if (dispatchedFoliage && foliageDrawPipeline && foliageDrawBg && foliageBladeVbo && foliageBladeIbo && cBufs.foliageIndirectBuf) {
            mainPass.setPipeline(foliageDrawPipeline);
            mainPass.setBindGroup(0, foliageDrawBg);
            mainPass.setVertexBuffer(0, foliageBladeVbo);
            mainPass.setIndexBuffer(foliageBladeIbo, "uint32");
            if (typeof mainPass.drawIndexedIndirect === "function") mainPass.drawIndexedIndirect(cBufs.foliageIndirectBuf, 0);
            else mainPass.drawIndexed(15, dispatchedFoliage.instanceCount || 1, 0, 0, 0);
            drawCalls++; stats.computeDraws += 1;
          }
          if (grid && skinnedDrawPipeline && skinnedDrawBg) {
            mainPass.setPipeline(skinnedDrawPipeline);
            mainPass.setBindGroup(0, skinnedDrawBg);
            mainPass.setIndexBuffer(grid.indices, "uint32");
            for (const layer of [1, 2]) {
              if (layer === 2 && computeWorkload.surface.drawWater === false) continue;
              mainPass.setVertexBuffer(0, layer === 1 ? grid.terrain : grid.water);
              mainPass.drawIndexed(grid.indexCount, 1, 0, 0, layer);
              triangles += grid.indexCount / 3; drawCalls++; stats.computeDraws++;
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
            drawCalls++; stats.computeDraws += 1;
          }
          if (dispatchedParticles && particlesDrawPipeline && particlesDrawBg && cBufs.particleBuf && dispatchedParticles.count > 0) {
            mainPass.setPipeline(particlesDrawPipeline);
            mainPass.setBindGroup(0, particlesDrawBg);
            mainPass.draw(6, dispatchedParticles.count, 0, 0);
            drawCalls++; triangles += dispatchedParticles.count * 2; stats.computeDraws += 1;
          }
        }
        if (inlineSplatsInMain) {
          mainPass.setPipeline(splatPipeline);
          mainPass.setBindGroup(0, activeSplatBg);
          mainPass.draw(6, splatVisibleCount, 0, 0);
          drawCalls++;
        }
        mainPass.end();
      }
    } else if (hdrView && depthView) {
      // Standalone Position-Only Depth Prepass for high-light / high-overdraw scenes (when Megabuffer/VisBuffer not active)
      // Every draw needs a compatible less-equal fallback while its specialized
      // pipeline compiles. The storage-only variant cannot shade mapped materials,
      // and the precompiled fallback uses the compact vertex layout.
      let canPrepass = Boolean(
        !split && !sbOn && !lookdevGlass && !customShaders.get(-1)?.hasCustom &&
        depthPrepassPipeline && earlyPrepassPipeline && options.depthPrepass !== false &&
        geometryAccelerators.length === 0 && opaqueDraws.length > 0
      );
      let opaqueTris = 0;
      if (canPrepass) {
        for (const item of opaqueDraws) {
          // A position-only pass would fill holes discarded by the cutout shader.
          if ((item.draw.customShaderId ?? -1) >= 0 || item.gpuMesh.uvF32 || item.cutout) {
            canPrepass = false;
            break;
          }
          opaqueTris += Math.floor((item.gpuMesh.indexCount || item.gpuMesh.vertexCount) / 3) * (item.instanceCount || 1);
        }
      }
      const useDepthPrepass = canPrepass &&
        (options.depthPrepass === true || (lightCount >= 16 && opaqueTris >= 50000));
      stats.depthPrepassActive = useDepthPrepass;
      if (useDepthPrepass) {
        const prepass = encoder.beginRenderPass({
          label: "depthPrepass",
          colorAttachments: [],
          depthStencilAttachment: {
            view: depthView,
            depthLoadOp: "clear",
            depthStoreOp: "store",
            depthClearValue: 1.0,
          },
        });
        depthDraws(prepass, prepassBundles, depthPrepassPipeline, depthPrepassCullPipeline, opaqueDraws);
        prepass.end();
      }
      let mainPass = encoder.beginRenderPass({
        label: split ? "opaquePrefix" : "main",
        colorAttachments: [
          {
            view: hdrView,
            loadOp: "clear",
            storeOp: "store",
            clearValue: options.captureColor
              ? { r: skyTop[0], g: skyTop[1], b: skyTop[2], a: 1.0 }
              : { r: skyBot[0], g: skyBot[1], b: skyBot[2], a: 1.0 },
          },
        ],
        depthStencilAttachment: {
          view: depthView,
          depthLoadOp: useDepthPrepass ? "load" : "clear",
          depthStoreOp: (split || mainNeedsDepthStore) ? "store" : "discard",
          ...(useDepthPrepass ? {} : { depthClearValue: 1.0 }),
        },
      });
      function opaqueSection(items, cache) {
        const pass = cache.begin(mainPass, items.length);
        const res = encodeSurfaceDrawList(pass, items, frameBindGroup, false, Boolean(clusters), useDepthPrepass);
        cache.finish(pass);
        drawCalls += res.calls;
        triangles += res.tris;
        instancedBatches += res.instBatches;
        instancedDraws += res.instDraws;
      }
      if (split) {
        opaqueSection(opaqueDraws.slice(0, split), prefixBundles);
        mainPass.end();
        stats.prefixFrames++;
        stats.hierarchicalZ = meshletPass.occlude(encoder, depthView, fw, fh);
        if (stats.hierarchicalZ) stats.hierarchyFrames++;
        mainPass = encoder.beginRenderPass({
          label: "main",
          colorAttachments: [{ view: hdrView, loadOp: "load", storeOp: "store" }],
          depthStencilAttachment: {
            view: depthView,
            depthLoadOp: "load",
            depthStoreOp: mainNeedsDepthStore ? "store" : "discard",
          },
        });
      }
      let accelHandledOpaque = false;
      for (let ai = 0; ai < geometryAccelerators.length; ai++) {
        const accRes = geometryAccelerators[ai]?.onEncodeOpaque?.(mainPass, split ? opaqueDraws.slice(split) : opaqueDraws, frameBindGroup);
        if (accRes) {
          accelHandledOpaque = true;
          drawCalls += accRes.calls || 0;
          triangles += accRes.tris || 0;
        }
      }
      if (!accelHandledOpaque) {
        opaqueSection(split ? opaqueDraws.slice(split) : opaqueDraws, mainBundles);
      }
      // Late-Sky Early-Z: draw sky AFTER opaque geometry and BEFORE transparents (z = 0.999999, less-equal)
      if (!options.captureColor && skyPipeline && frameBindGroup) {
        mainPass.setPipeline(skyPipeline);
        mainPass.setBindGroup(0, frameBindGroup);
        mainPass.draw(3, 1, 0, 0);
      }
      if (!useOitThisFrame && transparentDraws.length > 0) {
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
      // Inline 3DGS splats directly inside mainPass when !waterEnabled (eliminates splatPass split!)
      if (inlineSplatsInMain) {
        mainPass.setPipeline(splatPipeline);
        mainPass.setBindGroup(0, activeSplatBg);
        mainPass.draw(6, splatVisibleCount, 0, 0);
        drawCalls++;
      }
      mainPass.end();
    }

    // Pass 1.4: Opt-in McGuire-Bavoil Weighted Blended OIT pass (zero CPU sorting, depthReadOnly: true)
    if (useOitThisFrame && oitAccumView && oitRevealView && depthView) {
      const oitPass = encoder.beginRenderPass({
        label: "oit",
        colorAttachments: [
          {
            view: oitAccumView,
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
          },
          {
            view: oitRevealView,
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: 1, g: 1, b: 1, a: 1 },
          },
        ],
        depthStencilAttachment: {
          view: depthView,
          depthReadOnly: true,
        },
      });
      const oitRes = encodeSurfaceDrawList(oitPass, transparentDraws, frameBindGroup, true, false, false, true);
      oitPass.end();
      drawCalls += oitRes.calls;
      triangles += oitRes.tris;
      instancedBatches += oitRes.instBatches;
      instancedDraws += oitRes.instDraws;
    }

    // Pass 1.5: Planar + SSR + Beer-Lambert Water Pass (depthReadOnly: true — ZERO opaqueDepthTexture copy!)
    if (waterEnabled && waterPipeline && waterBindGroup && hdrView && depthView) {
      if (hdrTexture && opaqueHdrTexture) {
        encoder.copyTextureToTexture?.(
          { texture: hdrTexture },
          { texture: opaqueHdrTexture },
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

      const waterPass = encoder.beginRenderPass({
        label: "water",
        colorAttachments: [{ view: hdrView, loadOp: "load", storeOp: "store" }],
        depthStencilAttachment: {
          view: depthView,
          depthReadOnly: true,
        },
      });
      waterPass.setPipeline(waterPipeline);
      if (frameBindGroup) waterPass.setBindGroup(0, frameBindGroup);
      waterPass.setBindGroup(1, waterBindGroup);
      for (let wi = 0; wi < waterDraws.length; wi++) {
        const wItem = waterDraws[wi];
        // Bind ONLY Stream 0 posBuffer (12 B/v)!
        waterPass.setVertexBuffer(0, wItem.gpuMesh.posBuffer || wItem.gpuMesh.vertexBuffer);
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

    // Pass 1.6: 3DGS Splats after water when waterEnabled (depthReadOnly: true)
    if (activeSplatBg && !inlineSplatsInMain) {
      const splatPass = encoder.beginRenderPass({
        label: "splats",
        colorAttachments: [{ view: hdrView, loadOp: "load", storeOp: "store" }],
        depthStencilAttachment: {
          view: depthView,
          depthReadOnly: true,
        },
      });
      splatPass.setPipeline(splatPipeline);
      splatPass.setBindGroup(0, activeSplatBg);
      splatPass.draw(6, splatVisibleCount, 0, 0);
      splatPass.end();
      drawCalls++;
    }

    // Pass 1.8: Executable `ImageEffect` Ping-Pong Post-FX Passes
    let activeHdrTex = hdrTexture;
    let activeHdrView = hdrView;
    let activePingIdx = -1;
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
        const fxPass = encoder.beginRenderPass({
          label: "effect",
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
        activePingIdx = dstIdx;
      }
    }

    // Pass 1.9: Half-res Compute GTAO Contact Shadows (opt-in via gtaoStrength > 0.001)
    if (wantGtao) {
      const aoW = Math.max(1, fw >> 1);
      const aoH = Math.max(1, fh >> 1);
      gtaoScratch[0] = aoW;
      gtaoScratch[1] = aoH;
      gtaoScratch[2] = fw;
      gtaoScratch[3] = fh;
      gtaoScratch[4] = postState.gtaoRadius || 14.0;
      gtaoScratch[5] = 0.004;
      gtaoScratch[6] = postState.gtaoStrength;
      gtaoScratch[7] = 0.0;
      uploadWords(gtaoParamsBuffer, 0, gtaoScratch, 8);
      const gtaoPass = encoder.beginComputePass({ label: "gtao" });
      gtaoPass.setPipeline(gtaoPipeline);
      gtaoPass.setBindGroup(0, gtaoBindGroup);
      gtaoPass.dispatchWorkgroups(Math.ceil(aoW / 8), Math.ceil(aoH / 8), 1);
      gtaoPass.end();
    }

    // Pass 2: HDR Bloom
    //   - 1-Pass Compute SPD Bloom (default): 1 compute pass, 3 dispatches (bloomSpdDown mip0..mip4->mip3 + bloomUp2 + bloomUp1)
    //   - Graphics-Native rg11b10ufloat (opt-in `graphicsBloom: true`)
    //   - Legacy compute fallback (opt-in `spdBloom: false`)
    if (effBloom > 0.001) {
      const bThreshold = lookdevState?.bloomThreshold ?? 1.0;
      const wordsPerBloomSlice = matAlign >> 2;
      if (useSpdBloom && bloomSpdDownPipeline && bloomSpdUpPipeline) {
        const downBg = getBloomMip0BindGroup(activeHdrView) || bloomBindGroups[0];
        const up2Bg = bloomUpBindGroups[2];
        const up1Bg = bloomUpBindGroups[1];
        if (downBg && up2Bg && up1Bg) {
          const bKnee = 0.5;
          const w1 = Math.max(1, fw >> 2), h1 = Math.max(1, fh >> 2);
          const w2 = Math.max(1, fw >> 3), h2 = Math.max(1, fh >> 3);
          const w3 = Math.max(1, fw >> 4), h3 = Math.max(1, fh >> 4);
          if (!bloomParamsKey || bloomParamsKey.w !== fw || bloomParamsKey.h !== fh ||
              bloomParamsKey.threshold !== bThreshold || options.dirtyUploads === false) {
            // Slice 0: bloomSpdDown params
            bloomAllScratch[0] = bThreshold;
            bloomAllScratch[1] = bKnee;
            bloomAllScratch[2] = 1.0 / Math.max(0.001, 4.0 * bKnee);
            bloomAllScratch[3] = 1.0;
            bloomAllScratch[4] = 1.0 / fw;
            bloomAllScratch[5] = 1.0 / fh;
            bloomAllScratch[6] = 0.0;
            bloomAllScratch[7] = 0.0;
            // Slice 1: bloomUp2 (mip3 -> mip2Up)
            const b1 = wordsPerBloomSlice;
            bloomAllScratch[b1 + 0] = 1.0 / w2;
            bloomAllScratch[b1 + 1] = 1.0 / h2;
            bloomAllScratch[b1 + 2] = 0.5 / w3;
            bloomAllScratch[b1 + 3] = 0.5 / h3;
            bloomAllScratch[b1 + 4] = 0.85;
            bloomAllScratch[b1 + 5] = 0.0;
            bloomAllScratch[b1 + 6] = 0.0;
            bloomAllScratch[b1 + 7] = 0.0;
            // Slice 2: bloomUp1 (mip2Up -> mip1Up)
            const b2 = 2 * wordsPerBloomSlice;
            bloomAllScratch[b2 + 0] = 1.0 / w1;
            bloomAllScratch[b2 + 1] = 1.0 / h1;
            bloomAllScratch[b2 + 2] = 0.5 / w2;
            bloomAllScratch[b2 + 3] = 0.5 / h2;
            bloomAllScratch[b2 + 4] = 0.85;
            bloomAllScratch[b2 + 5] = 0.0;
            bloomAllScratch[b2 + 6] = 0.0;
            bloomAllScratch[b2 + 7] = 0.0;
            uploadWords(bloomParamsBuffer, 0, bloomAllScratch, 3 * wordsPerBloomSlice);
            bloomParamsKey = { w: fw, h: fh, threshold: bThreshold };
          }

          const bPass = encoder.beginComputePass({ label: "bloom" });
          bPass.setPipeline(bloomSpdDownPipeline);
          bPass.setBindGroup(0, downBg);
          bPass.dispatchWorkgroups(Math.ceil(fw / 64), Math.ceil(fh / 64), 1);
          bPass.setPipeline(bloomSpdUpPipeline);
          bPass.setBindGroup(0, up2Bg);
          bPass.dispatchWorkgroups(Math.ceil(w2 / 8), Math.ceil(h2 / 8), 1);
          bPass.setBindGroup(0, up1Bg);
          bPass.dispatchWorkgroups(Math.ceil(w1 / 8), Math.ceil(h1 / 8), 1);
          bPass.end();
          stats.bloomPasses += 1;
          stats.bloomDispatches += 3;
        }
      } else if (useGraphicsBloom && bloomDownPipeline && bloomUpPipeline && bloomBindGroups.length > 0) {
        const levels = bloomBindGroups.length;
        // Pack all 5 downsample + 3 upsample (Mip 3, 2, 1) parameter slices in ONE batched upload
        for (let mip = 0; mip < levels; mip++) {
          const sw = mip === 0 ? fw : Math.max(1, fw >> mip);
          const sh = mip === 0 ? fh : Math.max(1, fh >> mip);
          const base = mip * wordsPerBloomSlice;
          bloomAllScratch[base + 0] = bThreshold;
          bloomAllScratch[base + 1] = 0.5;
          bloomAllScratch[base + 2] = mip === 0 ? 1.0 : 0.75;
          bloomAllScratch[base + 3] = mip === 0 ? 0.0 : 1.0;
          bloomAllScratch[base + 4] = 1.0 / sw;
          bloomAllScratch[base + 5] = 1.0 / sh;
          bloomAllScratch[base + 6] = mip;
          bloomAllScratch[base + 7] = 0.0;
        }
        for (let mip = 3; mip >= 1; mip--) {
          const upIdx = 3 - mip;
          const sw = Math.max(1, fw >> (mip + 2));
          const sh = Math.max(1, fh >> (mip + 2));
          const base = (5 + upIdx) * wordsPerBloomSlice;
          bloomAllScratch[base + 0] = bThreshold;
          bloomAllScratch[base + 1] = 0.5;
          bloomAllScratch[base + 2] = 0.85;
          bloomAllScratch[base + 3] = 2.0;
          bloomAllScratch[base + 4] = 1.0 / sw;
          bloomAllScratch[base + 5] = 1.0 / sh;
          bloomAllScratch[base + 6] = mip;
          bloomAllScratch[base + 7] = 0.0;
        }
        uploadWords(bloomParamsBuffer, 0, bloomAllScratch, 8 * wordsPerBloomSlice);
        for (let mip = 0; mip < levels; mip++) {
          const bg = mip === 0 ? (getBloomMip0BindGroup(activeHdrView) || bloomBindGroups[0]) : bloomBindGroups[mip];
          const dstView = bloomViews[mip];
          if (!bg || !dstView) continue;
          const bPass = encoder.beginRenderPass({
            label: `bloomDown${mip}`,
            colorAttachments: [{ view: dstView, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
          });
          bPass.setPipeline(bloomDownPipeline);
          bPass.setBindGroup(0, bg);
          bPass.draw(3, 1, 0, 0);
          bPass.end();
          stats.bloomPasses++;
          stats.bloomDispatches++;
        }
        for (let mip = 3; mip >= 1; mip--) {
          const bg = bloomUpBindGroups[mip];
          const dstView = bloomViews[mip];
          if (!bg || !dstView) continue;
          const bPass = encoder.beginRenderPass({
            label: `bloomUp${mip}`,
            colorAttachments: [{ view: dstView, loadOp: "load", storeOp: "store" }],
          });
          bPass.setPipeline(bloomUpPipeline);
          bPass.setBindGroup(0, bg);
          bPass.draw(3, 1, 0, 0);
          bPass.end();
          stats.bloomPasses++;
          stats.bloomDispatches++;
        }
      } else if (bloomPipeline && bloomBindGroups.length > 0) {
        const levels = bloomBindGroups.length;
        const tiled = options.tiledBloom !== false;
        const totalBloomPasses = levels + 4;
        for (let i = 0; i < totalBloomPasses; i++) {
          const up = i >= levels, mip = up ? 3 - (i - levels) : i;
          const bw = Math.max(1, fw >> (mip + 1)), bh = Math.max(1, fh >> (mip + 1));
          const sw = up ? Math.max(1, bw >> 1) : bw, sh = up ? Math.max(1, bh >> 1) : bh;
          const base = i * wordsPerBloomSlice;
          bloomAllScratch[base + 0] = bThreshold;
          bloomAllScratch[base + 1] = 0.5;
          bloomAllScratch[base + 2] = up ? 0.85 : (mip === 0 ? 1.0 : 0.75);
          bloomAllScratch[base + 3] = up ? 2.0 : (mip === 0 ? 0.0 : 1.0);
          bloomAllScratch[base + 4] = 1.0 / sw;
          bloomAllScratch[base + 5] = 1.0 / sh;
          bloomAllScratch[base + 6] = mip;
          bloomAllScratch[base + 7] = tiled && bw >= 16 && bh >= 16 ? (up ? (bw === 2 * sw && bh === 2 * sh ? 2 : 0) : 1) : 0;
          if (bloomAllScratch[base + 7]) stats.tiledBloomDispatches++;
        }
        // Single batched upload for all compute bloom pass uniforms
        uploadWords(bloomParamsBuffer, 0, bloomAllScratch, totalBloomPasses * wordsPerBloomSlice);
        const chain = options.groupBloom !== false ? encoder.beginComputePass({ label: "bloomChain" }) : null;
        if (chain) { chain.setPipeline(bloomPipeline); stats.bloomPasses++; }
        for (let i = 0; i < totalBloomPasses; i++) {
          const up = i >= levels, mip = up ? 3 - (i - levels) : i;
          const bg = up ? bloomUpBindGroups[mip] : (mip === 0 ? (getBloomMip0BindGroup(activeHdrView) || bloomBindGroups[0]) : bloomBindGroups[mip]);
          if (!bg) continue;
          const pass = chain || encoder.beginComputePass({ label: up ? "bloomUp" : "bloomDown" });
          if (!chain) { pass.setPipeline(bloomPipeline); stats.bloomPasses++; }
          pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(Math.max(1, fw >> (mip + 1)) / 8), Math.ceil(Math.max(1, fh >> (mip + 1)) / 8), 1);
          stats.bloomDispatches++;
          if (!chain) pass.end();
        }
        chain?.end();
      }
    }

    // Pass 3: AgX + 3D LUT + Stylized Post -> Live Swapchain Canvas Present
    // Use postFastPipeline targeting *-srgb swapchain view for FREE hardware sRGB OETF when LUT/ink/kuwahara/hatch are off!
    const useFastPost = Boolean(
      !options.captureColor &&
      !outputTexture &&
      !useOitThisFrame &&
      srgbViewSupported &&
      postFastPipeline &&
      postState.gtaoStrength <= 0.001 &&
      postState.cadEdgeStrength <= 0.001 &&
      postState.blueprintMode <= 0.001 &&
      postState.lutStrength <= 0.001 &&
      postState.inkStrength <= 0.01 &&
      postState.kuwaharaStrength <= 0.01 &&
      postState.hatchStrength <= 0.01
    );
    const swapTex = outputTexture || ctx.getCurrentTexture?.();
    const swapView = useFastPost
      ? (swapTex?.createView?.({ format: preferredSrgbFormat }) || swapTex?.createView?.())
      : swapTex?.createView?.();
    const activePostPipe = useFastPost ? postFastPipeline : postPipeline;
    const activePostBg = getPostBindGroup(activeHdrView);
    if (swapView && activePostPipe && activePostBg) {
      const postPass = encoder.beginRenderPass({
        label: "post",
        colorAttachments: [
          {
            view: swapView,
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          },
        ],
      });
      postPass.setPipeline(activePostPipe);
      postPass.setBindGroup(0, activePostBg);
      postPass.draw(3, 1, 0, 0);
      postPass.end();
    }

    historyInMain = !needHistory;
    if (activeHdrTex && needHistory && prevHdrTexture) {
      if (options.swapHistory !== false) {
        if (activePingIdx === 0) {
          const tT = postPingTextures[0]; postPingTextures[0] = prevHdrTexture; prevHdrTexture = tT;
          const tV = postPingViews[0]; postPingViews[0] = prevHdrView; prevHdrView = tV;
        } else if (activePingIdx === 1) {
          const tT = postPingTextures[1]; postPingTextures[1] = prevHdrTexture; prevHdrTexture = tT;
          const tV = postPingViews[1]; postPingViews[1] = prevHdrView; prevHdrView = tV;
        } else {
          const tT = hdrTexture; hdrTexture = prevHdrTexture; prevHdrTexture = tT;
          const tV = hdrView; hdrView = prevHdrView; prevHdrView = tV;
        }
        stats.historySwaps++;
      } else {
        stats.historyCopies++;
        encoder.copyTextureToTexture?.(
          { texture: activeHdrTex },
          { texture: prevHdrTexture },
          [fw, fh, 1],
        );
      }
    }

    if (capture) rawEncoder.copyTextureToBuffer({ texture: outputTexture }, capture, [fw, fh, 1]);
    if (profileFrame && profileFrame.names.length > 0) {
      const queryCount = profileFrame.names.length * 2;
      rawEncoder.resolveQuerySet(profileQueries, 0, queryCount, profileBuffer, 0);
      rawEncoder.copyBufferToBuffer(profileBuffer, 0, profileSlot.buffer, 0, 8 * queryCount);
    }
    if (!viewBatch) {
      device.queue.submit?.([encoder.finish()]);
      if (!outputTexture && presentation && !scheduler.running) presentation.submitted();
      stats.frameSubmissions++;
    }
    shadowValid = Boolean(hasShadow && options.shadowCache !== false && stats.shadowRenders);
    if (options.profile) stats.cpuSubmitMs = performance.now() - cpuStart;
    if (profileFrame && profileFrame.names.length > 0) {
      const frameNum = stats.framesRendered + 1, submitMs = stats.cpuSubmitMs;
      const submittedAt = performance.now();
      const endpoint = scheduler.captureEndpoint();
      timestamps.read(profileSlot, 16 * profileFrame.names.length, range => {
        const notifiedAt = performance.now();
        stats.profileSamples++;
        if (!endpoint && frameNum <= stats.profiledFrame) return;
        const times = new BigUint64Array(range);
        const passes = Object.create(null);
        let invalid = 0, activeMs = 0;
        let minBegin = null;
        let maxEnd = null;
        for (let i = 0; i < profileFrame.names.length; i++) {
          const b = times[2 * i];
          const e = times[2 * i + 1];
          const elapsed = Number(e - b);
          if (elapsed < 0) { invalid++; continue; }
          if (minBegin === null || b < minBegin) minBegin = b;
          if (maxEnd === null || e > maxEnd) maxEnd = e;
          activeMs += elapsed / 1e6;
          const name = profileFrame.names[i];
          passes[name] = (passes[name] || 0) + elapsed / 1e6;
        }
        if (!invalid && !profileFrame.skipped) endpoint?.(minBegin, maxEnd, activeMs);
        if (frameNum <= stats.profiledFrame) return;
        const timing = !invalid && !profileFrame.skipped &&
          observeGpuFrame(frameNum, minBegin, maxEnd, activeMs, notifiedAt);
        stats.gpuTiming = timing ? Object.freeze(timing) : null;
        stats.profileReadbackMs = notifiedAt - submittedAt;
        stats.gpuPassMs = Object.freeze(passes);
        stats.gpuPassCount = profileFrame.names.length;
        stats.gpuPassesSkipped = profileFrame.skipped + invalid;
        stats.gpuFrameMs = (minBegin !== null && maxEnd !== null) ? Number(maxEnd - minBegin) / 1e6 : 0;
        stats.profiledFrame = frameNum;
        stats.profiledSubmitMs = submitMs;
      }).catch(err => {
        if (!disposed) {
          stats.profileErrors++;
          console.warn("[Flint WebGPU] GPU timestamp readback failed:", err);
        }
      });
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
  if (options.presentation && options.presentation !== "direct") {
    presentation = createFlintPresentationContext(canvas, {
      mode: options.presentation, onPresent: options.onPresent,
      maxPending: options.maxPresentationBatches ?? 3,
    });
  }
  scheduler = createFlintFrameScheduler(device.queue, globalThis, () => stats.gpuTiming, presentation);
  ctx = presentation || canvas?.getContext?.("webgpu") || null;
  if (!ctx) {
    return null;
  }
  try {
    if (postFastPipeline && preferredSrgbFormat !== preferredFormat) {
      ctx.configure({
        device,
        format: preferredFormat,
        viewFormats: [preferredSrgbFormat],
        alphaMode: "premultiplied",
      });
      srgbViewSupported = true;
    } else {
      ctx.configure({ device, format: preferredFormat, alphaMode: "premultiplied" });
      srgbViewSupported = preferredSrgbFormat === preferredFormat && Boolean(postFastPipeline);
    }
  } catch (_cfgErr) {
    ctx.configure({ device, format: preferredFormat, alphaMode: "premultiplied" });
    srgbViewSupported = false;
  }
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

  function registerGeometryAccelerator(acc) {
    if (!acc || typeof acc !== "object") return false;
    if (!geometryAccelerators.includes(acc)) {
      geometryAccelerators.push(acc);
      acc.onAttach?.(getInternalState());
    }
    return true;
  }

  // R5: Opt-in McGuire-Bavoil Weighted Blended OIT toggle (disabled by default)
  function setOitEnabled(enabled) {
    const next = Boolean(enabled);
    if (_oitEnabled !== next) {
      _oitEnabled = next;
      postBindGroups.clear();
    }
    return _oitEnabled;
  }

  // R6: Double-precision RTE Origin + Dekker hi/lo split helper
  function setRteOrigin(eastings, northings, elev = 0.0, epsgCode = "EPSG:32610") {
    if (Number.isFinite(Number(eastings))) rteState.eastings = Number(eastings);
    if (Number.isFinite(Number(northings))) rteState.northings = Number(northings);
    if (Number.isFinite(Number(elev))) rteState.elev = Number(elev);
    if (typeof epsgCode === "string" && epsgCode.trim()) rteState.epsgCode = epsgCode.trim();
    _updateRteSplit();
    return getRteCoords(0, 0, 0);
  }

  function getRteOrigin() {
    return {
      eastings: rteState.eastings,
      northings: rteState.northings,
      elev: rteState.elev,
      epsgCode: rteState.epsgCode,
      dekker: {
        originHi: [rteState.originHi[0], rteState.originHi[1], rteState.originHi[2]],
        originLo: [rteState.originLo[0], rteState.originLo[1], rteState.originLo[2]],
      },
    };
  }

  function getRteCoords(localX = 0.0, localY = 0.0, localZ = 0.0) {
    const lx = Number(localX) || 0.0;
    const ly = Number(localY) || 0.0;
    const lz = Number(localZ) || 0.0;
    const eastings = rteState.eastings + lx;
    const northings = rteState.northings - lz;
    const elev = rteState.elev + ly;
    const eHi = Math.fround(eastings), eLo = Math.fround(eastings - eHi);
    const nHi = Math.fround(northings), nLo = Math.fround(northings - nHi);
    const zHi = Math.fround(elev), zLo = Math.fround(elev - zHi);
    const naiveFloat32JitterMm = Math.hypot(eastings - eHi, northings - nHi, elev - zHi) * 1000.0;
    const rteResidualMm = Math.hypot(eastings - (eHi + eLo), northings - (nHi + nLo), elev - (zHi + zLo)) * 1000.0;
    const fmtNum = (v) => v.toLocaleString("en-US", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
    const signZ = elev >= 0 ? "+" : "";
    return {
      eastings,
      northings,
      elev,
      epsgCode: rteState.epsgCode,
      local: [lx, ly, lz],
      origin: {
        eastings: rteState.eastings,
        northings: rteState.northings,
        elev: rteState.elev,
        epsgCode: rteState.epsgCode,
      },
      dekker: {
        hi: [eHi, nHi, zHi],
        lo: [eLo, nLo, zLo],
        originHi: [rteState.originHi[0], rteState.originHi[1], rteState.originHi[2]],
        originLo: [rteState.originLo[0], rteState.originLo[1], rteState.originLo[2]],
        naiveFloat32JitterMm,
        rteResidualMm,
      },
      formatted: `E: ${fmtNum(eastings)} m, N: ${fmtNum(northings)} m, Z: ${signZ}${elev.toFixed(3)} m`,
    };
  }

  // R8: GPU 1x1 r32uint Pixel-Exact ID-Buffer Picking honoring active camera + 6-plane Section Box + 100K instancing
  async function _ensurePickResources() {
    if (pickPipeline && pickIdTex && pickDepthTex && pickReadbackBuf && pickParamsBuffer) return true;
    if (pickInitPromise) return pickInitPromise;
    pickInitPromise = (async () => {
      if (disposed || typeof device.createBindGroupLayout !== "function") return false;
      const pickMod = await _createValidatedShaderModule({ code: FLINT_WEBGPU_PICK_WGSL }, "flint-pick-r32uint");
      pickBindGroupLayout = device.createBindGroupLayout({
        entries: [
          { binding: 0, visibility: STAGE_VERT | STAGE_FRAG, buffer: { type: "uniform" } },
          { binding: 1, visibility: STAGE_VERT, buffer: { type: "uniform" } },
          { binding: 2, visibility: STAGE_VERT, buffer: { type: "read-only-storage" } },
        ],
      });
      const pickPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [pickBindGroupLayout] });
      const basePickDesc = {
        label: "flint-pick-r32uint",
        layout: pickPipeLayout,
        vertex: {
          module: pickMod,
          entryPoint: "vs_pick",
          buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }] }],
        },
        fragment: {
          module: pickMod,
          entryPoint: "fs_pick",
          targets: [{ format: "r32uint" }],
        },
        depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less" },
        primitive: { topology: "triangle-list", cullMode: "none" },
      };
      [pickPipeline, pickCullPipeline] = await Promise.all([
        device.createRenderPipelineAsync(basePickDesc),
        device.createRenderPipelineAsync({
          ...basePickDesc,
          label: "flint-pick-r32uint-cull",
          primitive: { topology: "triangle-list", cullMode: "back" },
        }).catch(() => null),
      ]);
      pickParamsBuffer = device.createBuffer({
        size: 16,
        usage: BUF_UNIFORM | BUF_COPY_DST,
      });
      pickIdTex = device.createTexture({
        size: [1, 1, 1],
        format: "r32uint",
        usage: TEX_RENDER | TEX_COPY_SRC,
      });
      pickIdView = pickIdTex.createView();
      pickDepthTex = device.createTexture({
        size: [1, 1, 1],
        format: "depth32float",
        usage: TEX_RENDER,
      });
      pickDepthView = pickDepthTex.createView();
      pickReadbackBuf = device.createBuffer({
        size: 256, // bytesPerRow must be a multiple of 256 for copyTextureToBuffer
        usage: BUF_COPY_DST | BUF_MAP_READ,
      });
      pickBindGroup = null;
      return Boolean(pickPipeline);
    })().catch((err) => {
      pickInitPromise = null;
      console.warn("[Flint WebGPU] GPU ID pick init failed:", err);
      return false;
    });
    return pickInitPromise;
  }

  function _resolvePickedSlot(rawId, drawsSnap, px, py) {
    if (!rawId) {
      return { hit: false, bimId: -1, drawId: -1, handle: -1, instanceIndex: -1, slot: -1, rawId: 0, pixel: [px, py] };
    }
    const targetSlot = (rawId - 1) >>> 0;
    for (let i = 0; i < drawsSnap.length; i++) {
      const rec = drawsSnap[i];
      if (targetSlot >= rec.slot && targetSlot < rec.slot + rec.instanceCount) {
        const localInst = targetSlot - rec.slot;
        const resolvedBimId = rec.instanceBimIds && localInst < rec.instanceBimIds.length
          ? (rec.instanceBimIds[localInst] | 0)
          : rec.bimId;
        return {
          hit: true,
          bimId: resolvedBimId,
          drawId: rec.drawId,
          handle: rec.handle,
          instanceIndex: localInst,
          slot: targetSlot,
          rawId,
          pixel: [px, py],
        };
      }
    }
    return { hit: false, bimId: -1, drawId: -1, handle: -1, instanceIndex: -1, slot: targetSlot, rawId, pixel: [px, py] };
  }

  function pickElementAtPixel(px, py) {
    const runPick = async () => {
      if (disposed || !_lastPickDraws.length) {
        return { hit: false, bimId: -1, drawId: -1, handle: -1, instanceIndex: -1, slot: -1, rawId: 0, pixel: [px, py] };
      }
      const ready = await _ensurePickResources();
      if (!ready || disposed) {
        return { hit: false, bimId: -1, drawId: -1, handle: -1, instanceIndex: -1, slot: -1, rawId: 0, pixel: [px, py] };
      }
      const fw = Math.max(1, _lastPickViewport.width | 0);
      const fh = Math.max(1, _lastPickViewport.height | 0);
      const cx = Math.max(0, Math.min(fw - 1, Number(px) || 0));
      const cy = Math.max(0, Math.min(fh - 1, Number(py) || 0));
      const ndcX = ((cx + 0.5) / fw) * 2.0 - 1.0;
      const ndcY = 1.0 - ((cy + 0.5) / fh) * 2.0;
      pickParamsScratch[0] = fw;
      pickParamsScratch[1] = fh;
      pickParamsScratch[2] = -fw * ndcX;
      pickParamsScratch[3] = -fh * ndcY;
      device.queue.writeBuffer(pickParamsBuffer, 0, pickParamsScratch, 0, 4);
      if (!pickBindGroup) {
        pickBindGroup = device.createBindGroup({
          layout: pickBindGroupLayout,
          entries: [
            { binding: 0, resource: { buffer: frameBuffer } },
            { binding: 1, resource: { buffer: pickParamsBuffer } },
            { binding: 2, resource: { buffer: transformBuffer } },
          ],
        });
      }
      const drawsSnap = _lastPickDraws;
      const encoder = device.createCommandEncoder({ label: "flint-pick-r32uint" });
      const pass = encoder.beginRenderPass({
        label: "pick1x1",
        colorAttachments: [
          {
            view: pickIdView,
            loadOp: "clear",
            storeOp: "store",
            clearValue: { r: 0, g: 0, b: 0, a: 0 },
          },
        ],
        depthStencilAttachment: {
          view: pickDepthView,
          depthLoadOp: "clear",
          depthStoreOp: "discard",
          depthClearValue: 1.0,
        },
      });
      let activePickPipe = null;
      for (let i = 0; i < drawsSnap.length; i++) {
        const rec = drawsSnap[i];
        if (!rec.pickable || !rec.gpuMesh) continue;
        const posBuf = rec.gpuMesh.posBuffer || rec.gpuMesh.vertexBuffer;
        if (!posBuf) continue;
        const pipe = (rec.cullBack && pickCullPipeline) ? pickCullPipeline : pickPipeline;
        if (pipe !== activePickPipe) {
          pass.setPipeline(pipe);
          pass.setBindGroup(0, pickBindGroup);
          activePickPipe = pipe;
        }
        pass.setVertexBuffer(0, posBuf);
        if (rec.gpuMesh.indexBuffer && rec.gpuMesh.indexCount > 0) {
          pass.setIndexBuffer(rec.gpuMesh.indexBuffer, rec.gpuMesh.indexFormat);
          pass.drawIndexed(rec.gpuMesh.indexCount, rec.instanceCount, 0, 0, rec.slot);
        } else {
          pass.draw(rec.gpuMesh.vertexCount, rec.instanceCount, 0, rec.slot);
        }
      }
      pass.end();
      encoder.copyTextureToBuffer(
        { texture: pickIdTex },
        { buffer: pickReadbackBuf, bytesPerRow: 256, rowsPerImage: 1 },
        [1, 1, 1],
      );
      device.queue.submit([encoder.finish()]);
      const mapReadFlag = typeof GPUMapMode !== "undefined" ? GPUMapMode.READ : 1;
      await pickReadbackBuf.mapAsync(mapReadFlag, 0, 4);
      const rawId = new Uint32Array(pickReadbackBuf.getMappedRange(0, 4))[0] >>> 0;
      pickReadbackBuf.unmap();
      return _resolvePickedSlot(rawId, drawsSnap, cx, cy);
    };
    // Surface each readback failure to its caller and allow the next pick
    // to run after either outcome.
    pickChain = pickChain.then(runPick, runPick);
    return pickChain;
  }

  function getInternalState() {
    return {
      device,
      ctx,
      features,
      preferredFormat,
      preferredSrgbFormat,
      hdrFormat,
      useSpdBloom,
      useGraphicsBloom,
      hasF16,
      hasSubgroups,
      width,
      height,
      frameBuffer,
      frameReflBuffer,
      lightBuffer,
      lightSpheresBuffer,
      clusterMasksBuffer,
      clusterParamsBuffer,
      shadowView,
      shadowSampler,
      transformBuffer,
      materialBuffer,
      frameBindGroupLayout,
      materialBindGroupLayout,
      surfacePipelineLayout,
      frameBindGroup,
      hdrTexture,
      hdrView,
      depthTexture,
      depthView,
      gpuMeshes,
      gpuTextures,
      pipelines,
      pipelinesF32Uv,
      transparentPipelines,
      maxDraws,
      maxTransforms,
      maxLights,
      transformStride,
      matAlign,
      stats,
    };
  }

  return {
    backend: "webgpu",
    tier: 1,
    device,
    getDevice: () => device,
    getInternalState,
    registerGeometryAccelerator,
    capabilities: {
      features,
      preferredFormat,
      preferredSrgbFormat,
      hdrFormat,
      srgbHardwarePost: srgbViewSupported,
      f16Enabled: hasF16,
      subgroupsEnabled: hasSubgroups,
      bloomMode: bloomModeLabel, wideBloom,
      hdrBloom: Boolean((bloomSpdDownPipeline && bloomSpdUpPipeline) || bloomPipeline || (bloomDownPipeline && bloomUpPipeline)),
      clusteredLighting: Boolean(clusterPipeline),
      maxLights,
      directionalShadows: Boolean(shadowPipeline),
      alphaCutoutShadows: Boolean(shadowAlphaPipeline),
      sectionBox: Boolean(shadowSectionPipeline),
      gtao: Boolean(gtaoPipeline),
      weightedBlendedOit: Boolean(oitPipelines.get(-1)),
      gpuIdPick: true,
      rteDoublePrecision: true,
      shadowFormat: "depth16unorm",
      proceduralSky: Boolean(skyPipeline),
      planarWater: Boolean(waterPipeline),
      imageEffects: imageEffectEntries.length,
      computeParticles: Boolean(particlePipeline),
      splats3D: Boolean(splatPipeline),
      get splatGpuSort() { return hasGpuSplatSort(); },
      iblSh9: true,
      mipmaps2D: true,
      compressedTextures: features.includes("texture-compression-bc") || features.includes("texture-compression-astc") || features.includes("texture-compression-etc2"),
      subRectTextureUpload: true,
      splitQuantizedVertices: true,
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
    removeMesh,
    uploadTexture,
    uploadTextureSubRect,
    uploadCompressedTexture,
    removeTexture(slot) {
      if (slot <= 0) return;
      gpuTextures.get(slot)?.texture?.destroy?.();
      gpuTextures.delete(slot);
      evictMaterialSlot(slot);
    },
    uploadSplats,
    setSplatOrder,
    hasGpuSplatSort,
    setAudioTelemetry,
    setCustomShaderParams,
    presentation,
    renderViews,
    renderFrame,
    captureFrame,
    runFrames: scheduler.runFrames,
    getSchedulingStats: scheduler.getSchedulingStats,
    startFrameLoop: scheduler.startFrameLoop,
    setLut3D(cubeTextOrLut) {
      const lut = typeof cubeTextOrLut === "string" ? parseCubeLut3D(cubeTextOrLut) : cubeTextOrLut;
      if (lut && lut.data && lut.size >= 2) {
        uploadLut3D(lut);
        postState.lutStrength = 1.0;
      }
    },
    setSectionBox({ enabled, min, max, cutPoche } = {}) {
      if (typeof enabled === "boolean") sectionBoxState.enabled = enabled;
      const bounds = (v, fallback) => v.slice(0, 3).map(n => Number.isFinite(Number(n)) ? Number(n) : fallback);
      if (Array.isArray(min) && min.length >= 3) sectionBoxState.min = bounds(min, -1000);
      if (Array.isArray(max) && max.length >= 3) sectionBoxState.max = bounds(max, 1000);
      if (Number.isFinite(cutPoche)) sectionBoxState.cutPoche = cutPoche;
    },
    setOitEnabled,
    isOitEnabled: () => _oitEnabled,
    setRteOrigin,
    getRteCoords,
    getRteOrigin,
    pickElementAtPixel,
    setStylizedPost({ exposure, bloomStrength, lutStrength, inkStrength, kuwaharaStrength, hatchStrength, gtaoStrength, gtaoRadius, cadEdgeStrength, blueprintMode } = {}) {
      if (Number.isFinite(exposure)) postState.exposure = exposure;
      if (Number.isFinite(bloomStrength)) postState.bloomStrength = bloomStrength;
      if (Number.isFinite(lutStrength)) postState.lutStrength = lutStrength;
      if (Number.isFinite(inkStrength)) postState.inkStrength = inkStrength;
      if (Number.isFinite(kuwaharaStrength)) postState.kuwaharaStrength = kuwaharaStrength;
      if (Number.isFinite(hatchStrength)) postState.hatchStrength = hatchStrength;
      if (Number.isFinite(gtaoStrength)) postState.gtaoStrength = gtaoStrength;
      if (Number.isFinite(gtaoRadius)) postState.gtaoRadius = gtaoRadius;
      if (Number.isFinite(cadEdgeStrength)) postState.cadEdgeStrength = cadEdgeStrength;
      if (Number.isFinite(blueprintMode)) postState.blueprintMode = blueprintMode;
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
      scheduler.dispose();
      presentation?.dispose();
      uploadSlots.clear();drawRecords.length=0;
      for(const page of stagingPages)page.buffer.destroy();
      stagingPages.length=0;
      mainBundles.clear();shadowBundles.clear();prefixBundles.clear();prepassBundles.clear();shadowMeshes.length=shadowCounts.length=0;
      _destroyAutoMega();
      meshletPass?.destroy();
      profileQueries?.destroy(); profileBuffer?.destroy();
      timestamps.destroy(); captures.destroy();
      frameBuffer.destroy();
      frameReflBuffer.destroy();
      waterUniformBuffer.destroy();
      fxUniformBuffer.destroy();
      defaultFxParamsBuffer.destroy();
      for (const acc of geometryAccelerators) acc?.onDispose?.();
      geometryAccelerators.length = 0;
      lightBuffer.destroy();
      lightSpheresBuffer.destroy();
      transformBuffer.destroy();
      materialBuffer.destroy();
      paramsBuffer.destroy();
      for (const pb of customShaderParamsBuffers.values()) pb?.destroy?.();
      for (const fx of imageEffectEntries) fx.paramsBuffer?.destroy?.();
      audioBuffer.destroy();
      postParamsBuffer.destroy();
      gtaoParamsBuffer.destroy();
      gtaoTexture?.destroy?.();
      oitAccumTex?.destroy?.();
      oitRevealTex?.destroy?.();
      oitZeroFallbackTex?.texture?.destroy?.();
      pickParamsBuffer?.destroy?.();
      pickIdTex?.destroy?.();
      pickDepthTex?.destroy?.();
      pickReadbackBuf?.destroy?.();
      _lastPickDraws = [];
      bloomParamsBuffer.destroy();
      clusterParamsBuffer.destroy();
      clusterMasksBuffer.destroy();
      splatUniformBuffer.destroy();
      splatDataBuffer?.destroy?.();
      splatIndexBuffer?.destroy?.();
      hdrTexture?.destroy?.();
      depthTexture?.destroy?.();
      opaqueHdrTexture?.destroy?.();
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
        m.posBuffer?.destroy?.();
        m.attrBuffer?.destroy?.();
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

if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    FLINT_WEBGPU_CLUSTER_WGSL,
    FLINT_WEBGPU_PARTICLES_WGSL,
    FLINT_WEBGPU_FOLIAGE_DRAW_WGSL,
    FLINT_WEBGPU_PARTICLES_DRAW_WGSL,
    FLINT_WEBGPU_SKINNED_DRAW_WGSL,
    FLINT_WEBGPU_BLOOM_SPD_DOWN_WGSL,
    FLINT_WEBGPU_BLOOM_SPD_UP_WGSL,
    FLINT_WEBGPU_BLOOM_WGSL,
    FLINT_WEBGPU_BLOOM_GRAPHICS_WGSL,
    FLINT_WEBGPU_SHADOW_WGSL,
    FLINT_WEBGPU_PICK_WGSL,
    FLINT_WEBGPU_SKY_WGSL,
    FLINT_WEBGPU_WATER_WGSL,
    FLINT_WEBGPU_POST_WGSL,
    FLINT_WEBGPU_3DGS_WGSL,
    buildBloomSpdDownWGSL,
    buildBloomSpdUpWGSL,
    buildBloomGraphicsWGSL,
    buildBloomComputeWGSL,
    buildSkyWGSL,
    buildWaterWGSL,
    buildPostWGSL,
    buildWebGPUSurfaceModule,
    f32ToF16,
    f16ToF32,
    encodeOctNormalI16,
    decodeOctNormalF32,
    packSplitVertexStreams,
    COMPRESSED_TEXTURE_FORMATS,
    computeCompressedTextureLayout,
    computeSubRectUploadParams,
    generateMipmaps2D,
    sortTransparentDraws,
    parseCubeLut3D,
    buildIdentityLut3D,
    unpackWasmTransformSlab,
    probeWebGPUBackend,
    createFlintGpuTimeline,
    createFlintFrameScheduler,
    createFlintPresentationContext,
    createFlintWebGPURenderer,
  };
}
