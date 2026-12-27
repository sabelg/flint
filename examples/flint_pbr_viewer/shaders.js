/**
 * Flint PBR Viewer — Filament-Grade Multi-Pass WebGPU WGSL Shader Library
 * =======================================================================
 * Exposes `window.FlintShaders` with 7 production Tint-strict WGSL shaders:
 *
 *  1. DFG_LUT_COMPUTE_WGSL          — 128x128 rgba16float Multi-Scatter GGX + Charlie Cloth DFG LUT
 *  2. IBL_BAKE_COMPUTE_WGSL         — 256x128x5 rgba16float Studio HDR Env + GGX Prefilter Baker (4 rigs)
 *  3. SHADOW_DEPTH_WGSL             — 1024x1024 depth32float vertex-only shadow map pass
 *  4. STUDIO_FLOOR_AND_SKY_WGSL     — HDR studio cyclorama backdrop + shadow-catching floor (9-tap Vogel PCF)
 *  5. FILAMENT_PBR_WGSL             — Multi-lobe Filament BSDF (Aniso GGX, Multi-Scatter, Clearcoat,
 *                                     Refraction/Dispersion + Diamond Sparkle, Charlie Sheen, SSS, Debug views)
 *  6. BLOOM_PREFILTER_AND_BLUR_WGSL — Karis soft-knee HDR bright pass + 9-tap separable Gaussian H/V blur
 *  7. POST_DOF_TONEMAP_WGSL         — Physical Depth-of-Field 12-tap Golden-Angle bokeh + Bloom + ACES/AgX + sRGB
 *
 * Zero external dependencies. 100% strict WebGPU Tint WGSL.
 */
(function (globalScope) {
  'use strict';

  // ===========================================================================
  // 1. DFG_LUT_COMPUTE_WGSL
  //    Entry point : cs_dfg_lut (@workgroup_size(8, 8, 1))
  //    @group(0) @binding(0) dfg_out : texture_storage_2d<rgba16float, write>
  //    Output channels:
  //      R = F_c * G_Vis integral (Fresnel bias term for Filament multi-scatter)
  //      G = G_Vis integral       (directional albedo E(NoV) for Fdez-Aguera energy comp)
  //      B = Charlie cloth sheen DFG integral (Estevez & Kulla + Neubelt V)
  //      A = 1.0
  // ===========================================================================
  const DFG_LUT_COMPUTE_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const INV_PI: f32 = 0.31830988618;
const NUM_SAMPLES: u32 = 64u;

@group(0) @binding(0) var dfg_out: texture_storage_2d<rgba16float, write>;

fn hammersley(i: u32, n: u32) -> vec2<f32> {
  let ri = f32(reverseBits(i)) * 2.3283064365386963e-10;
  return vec2<f32>(f32(i) / f32(n), ri);
}

fn importance_sample_ggx(xi: vec2<f32>, alpha: f32) -> vec3<f32> {
  let a2 = alpha * alpha;
  let phi = TWO_PI * xi.x;
  let cos_theta = sqrt(saturate((1.0 - xi.y) / max(1.0 + (a2 - 1.0) * xi.y, 1e-6)));
  let sin_theta = sqrt(saturate(1.0 - cos_theta * cos_theta));
  return vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);
}

fn v_smith_ggx_correlated(no_v: f32, no_l: f32, alpha: f32) -> f32 {
  let a2 = alpha * alpha;
  let ggx_v = no_l * sqrt(no_v * no_v * (1.0 - a2) + a2);
  let ggx_l = no_v * sqrt(no_l * no_l * (1.0 - a2) + a2);
  return 0.5 / max(ggx_v + ggx_l, 1e-6);
}

fn d_charlie(alpha: f32, no_h: f32) -> f32 {
  let inv_r = 1.0 / max(alpha, 0.0078125);
  let cos2h = no_h * no_h;
  let sin2h = max(1.0 - cos2h, 0.0078125);
  return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / TWO_PI;
}

fn v_neubelt(no_v: f32, no_l: f32) -> f32 {
  return clamp(1.0 / max(4.0 * (no_l + no_v - no_l * no_v), 1e-5), 0.0, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_dfg_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
  let dims = textureDimensions(dfg_out);
  if (gid.x >= dims.x || gid.y >= dims.y) {
    return;
  }

  let no_v = clamp((f32(gid.x) + 0.5) / f32(dims.x), 1e-4, 1.0);
  let perceptual_roughness = clamp((f32(gid.y) + 0.5) / f32(dims.y), 0.02, 1.0);
  let alpha = max(perceptual_roughness * perceptual_roughness, 0.002);

  let v_vec = vec3<f32>(sqrt(saturate(1.0 - no_v * no_v)), 0.0, no_v);

  var acc_fc_gvis: f32 = 0.0;
  var acc_gvis: f32 = 0.0;
  var acc_charlie: f32 = 0.0;

  for (var i: u32 = 0u; i < NUM_SAMPLES; i = i + 1u) {
    let xi = hammersley(i, NUM_SAMPLES);

    // Multi-scatter GGX split-sum integration
    let h_vec = importance_sample_ggx(xi, alpha);
    let l_vec = normalize(2.0 * dot(v_vec, h_vec) * h_vec - v_vec);
    let no_l = saturate(l_vec.z);
    let no_h = saturate(h_vec.z);
    let vo_h = saturate(dot(v_vec, h_vec));

    if (no_l > 0.0) {
      let vis = v_smith_ggx_correlated(no_v, no_l, alpha);
      let g_vis = (4.0 * vis * vo_h * no_l) / max(no_h, 1e-5);
      let fc = pow(max(1.0 - vo_h, 0.0), 5.0);
      acc_fc_gvis = acc_fc_gvis + fc * g_vis;
      acc_gvis = acc_gvis + g_vis;
    }

    // Charlie cloth sheen uniform-hemisphere integration (PDF = 1 / (2 * PI))
    let phi_c = TWO_PI * xi.x;
    let cos_theta_c = 1.0 - xi.y;
    let sin_theta_c = sqrt(saturate(1.0 - cos_theta_c * cos_theta_c));
    let lc = vec3<f32>(sin_theta_c * cos(phi_c), sin_theta_c * sin(phi_c), cos_theta_c);
    let hc = normalize(v_vec + lc);
    let no_lc = saturate(lc.z);
    let no_hc = saturate(hc.z);
    if (no_lc > 0.0) {
      let dc = d_charlie(alpha, no_hc);
      let vc = v_neubelt(no_v, no_lc);
      acc_charlie = acc_charlie + (vc * dc * no_lc * TWO_PI);
    }
  }

  let inv_n = 1.0 / f32(NUM_SAMPLES);
  let dfg_r = clamp(acc_fc_gvis * inv_n, 0.0, 1.0);
  let dfg_g = clamp(acc_gvis * inv_n, 0.0, 1.0);
  let dfg_b = clamp(acc_charlie * inv_n, 0.0, 1.0);

  textureStore(dfg_out, vec2<u32>(gid.xy), vec4<f32>(dfg_r, dfg_g, dfg_b, 1.0));
}
`;

  // ===========================================================================
  // 2. IBL_BAKE_COMPUTE_WGSL
  //    Entry point : cs_ibl_bake (@workgroup_size(8, 8, 1))
  //    Dispatch    : (ceil(width/8), ceil(height/8), 5)
  //    @group(0) @binding(0) bake    : uniform IblBakeUniforms (16 bytes)
  //    @group(0) @binding(1) env_out : texture_storage_2d_array<rgba16float, write>
  //    Layers (5):
  //      0 -> roughness 0.00 (mirror sharp HDR studio env)
  //      1 -> roughness 0.22 (GGX prefiltered)
  //      2 -> roughness 0.48 (GGX prefiltered)
  //      3 -> roughness 0.74 (GGX prefiltered)
  //      4 -> roughness 1.00 (cosine-weighted diffuse irradiance)
  //    Presets (rig_id):
  //      0 = Jewelry Lightbox
  //      1 = Golden Sunset
  //      2 = Showroom Gallery
  //      3 = Neon Cyber Studio
  // ===========================================================================
  const IBL_BAKE_COMPUTE_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;
const PREFILTER_SAMPLES: u32 = 64u;

struct IblBakeUniforms {
  rig_id: u32,
  width: u32,
  height: u32,
  num_layers: u32,
};

@group(0) @binding(0) var<uniform> bake: IblBakeUniforms;
@group(0) @binding(1) var env_out: texture_storage_2d_array<rgba16float, write>;

fn hammersley(i: u32, n: u32) -> vec2<f32> {
  let ri = f32(reverseBits(i)) * 2.3283064365386963e-10;
  return vec2<f32>(f32(i) / f32(n), ri);
}

fn equirect_uv_to_dir(uv: vec2<f32>) -> vec3<f32> {
  let phi = (uv.x - 0.5) * TWO_PI;
  let theta = uv.y * PI;
  let sin_t = sin(theta);
  return vec3<f32>(sin_t * cos(phi), cos(theta), sin_t * sin(phi));
}

fn build_onb(n: vec3<f32>) -> mat3x3<f32> {
  let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.999);
  let t = normalize(cross(up, n));
  let b = cross(n, t);
  return mat3x3<f32>(t, b, n);
}

fn softbox_rect(d: vec3<f32>, center: vec3<f32>, right: vec3<f32>, up: vec3<f32>, half_size: vec2<f32>, feather: f32) -> f32 {
  let denom = dot(d, center);
  if (denom <= 0.05) {
    return 0.0;
  }
  let p = d / denom - center;
  let px = abs(dot(p, right));
  let py = abs(dot(p, up));
  let fx = 1.0 - smoothstep(half_size.x - feather, half_size.x + feather, px);
  let fy = 1.0 - smoothstep(half_size.y - feather, half_size.y + feather, py);
  return fx * fy;
}

fn eval_jewelry_lightbox(d: vec3<f32>) -> vec3<f32> {
  // Deep high-contrast studio cyclorama for sparkling jewelry & chrome
  let horizon = exp(-abs(d.y) * 5.0);
  var col = mix(vec3<f32>(0.025, 0.028, 0.036), vec3<f32>(0.075, 0.082, 0.098), saturate(d.y * 0.5 + 0.5));
  col = col + vec3<f32>(0.04, 0.042, 0.05) * horizon;

  // Overhead primary softbox
  let top_box = softbox_rect(d, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), vec2<f32>(0.68, 0.48), 0.08);
  col = col + vec3<f32>(14.5, 14.2, 13.8) * top_box;

  // Key warm-white left softbox strip
  let key_c = normalize(vec3<f32>(-0.85, 0.42, 0.32));
  let key_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), key_c));
  let key_u = cross(key_c, key_r);
  let key_box = softbox_rect(d, key_c, key_r, key_u, vec2<f32>(0.24, 0.55), 0.05);
  col = col + vec3<f32>(11.8, 10.4, 8.9) * key_box;

  // Cool rim accent card on right
  let rim_c = normalize(vec3<f32>(0.82, 0.34, -0.46));
  let rim_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), rim_c));
  let rim_u = cross(rim_c, rim_r);
  let rim_box = softbox_rect(d, rim_c, rim_r, rim_u, vec2<f32>(0.20, 0.62), 0.05);
  col = col + vec3<f32>(7.4, 9.2, 11.8) * rim_box;

  // Front subtle fill reflector card
  let fill_c = normalize(vec3<f32>(0.18, 0.22, 0.96));
  let fill_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), fill_c));
  let fill_u = cross(fill_c, fill_r);
  let fill_box = softbox_rect(d, fill_c, fill_r, fill_u, vec2<f32>(0.55, 0.16), 0.09);
  col = col + vec3<f32>(2.8, 2.75, 2.7) * fill_box;

  // Crisp studio pinpoint sparkles for diamond fire
  let s1 = pow(saturate(dot(d, normalize(vec3<f32>(0.38, 0.85, 0.36)))), 220.0);
  let s2 = pow(saturate(dot(d, normalize(vec3<f32>(-0.46, 0.78, -0.42)))), 260.0);
  col = col + vec3<f32>(28.0, 27.0, 25.0) * s1 + vec3<f32>(20.0, 23.0, 28.0) * s2;

  // Dark grounded velvet floor bounce
  let floor_mask = smoothstep(0.02, -0.18, d.y);
  col = mix(col, vec3<f32>(0.018, 0.020, 0.026), floor_mask);
  return col;
}

fn eval_golden_sunset(d: vec3<f32>) -> vec3<f32> {
  let sun_dir = normalize(vec3<f32>(0.72, 0.19, 0.66));
  let up_t = saturate(d.y);

  // Atmospheric gradient: peach horizon -> rose mid-sky -> deep indigo zenith
  let zenith = vec3<f32>(0.055, 0.095, 0.26);
  let mid_sky = vec3<f32>(0.68, 0.28, 0.22);
  let horizon_col = vec3<f32>(2.35, 0.96, 0.38);

  var sky = mix(horizon_col, mid_sky, smoothstep(0.0, 0.28, up_t));
  sky = mix(sky, zenith, smoothstep(0.22, 0.85, up_t));

  // Sun disc + Mie scattering aureole
  let sun_cos = saturate(dot(d, sun_dir));
  let mie_halo = pow(sun_cos, 10.0) * vec3<f32>(2.4, 0.92, 0.34);
  let corona = pow(sun_cos, 96.0) * vec3<f32>(8.5, 4.4, 1.8);
  let sun_disc = smoothstep(0.9965, 0.9992, sun_cos) * vec3<f32>(42.0, 28.0, 14.0);
  sky = sky + mie_halo + corona + sun_disc;

  // Opposite sky cool purple twilight bounce
  let anti_sun = pow(saturate(dot(d, -sun_dir)), 3.0) * smoothstep(-0.1, 0.35, d.y);
  sky = sky + vec3<f32>(0.18, 0.14, 0.36) * anti_sun;

  // Warm terracotta sunset ground reflection
  let ground_t = smoothstep(0.03, -0.12, d.y);
  let ground_col = mix(vec3<f32>(0.42, 0.22, 0.15), vec3<f32>(0.09, 0.06, 0.07), saturate(-d.y * 1.6));
  let horiz_len = length(vec2<f32>(d.x, d.z));
  let horiz_dir = select(vec2<f32>(1.0, 0.0), vec2<f32>(d.x, d.z) / max(horiz_len, 1e-5), horiz_len > 1e-4);
  let sun_horiz = normalize(vec2<f32>(sun_dir.x, sun_dir.z));
  let ground_glint = pow(saturate(dot(horiz_dir, sun_horiz)), 8.0) * smoothstep(0.0, 0.1, horiz_len);
  let ground_final = ground_col + vec3<f32>(0.55, 0.24, 0.09) * ground_glint * (1.0 - saturate(-d.y * 2.5));

  return mix(sky, ground_final, ground_t);
}

fn eval_showroom_gallery(d: vec3<f32>) -> vec3<f32> {
  // Architectural daylight gallery with 3 overhead skylight bays
  let sky_t = saturate(d.y);
  var col = mix(vec3<f32>(0.36, 0.38, 0.42), vec3<f32>(0.55, 0.62, 0.72), sky_t);

  // Subtle architectural gallery wall band
  let wall_band = smoothstep(-0.02, 0.06, d.y) * (1.0 - smoothstep(0.32, 0.50, d.y));
  col = mix(col, vec3<f32>(0.48, 0.47, 0.45), wall_band * 0.65);

  // 3 ceiling daylight skylight bays
  let bay_c = softbox_rect(d, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), vec2<f32>(0.22, 0.92), 0.04);
  let bay_l = softbox_rect(d, normalize(vec3<f32>(-0.55, 0.84, 0.0)), normalize(vec3<f32>(0.84, 0.55, 0.0)), vec3<f32>(0.0, 0.0, 1.0), vec2<f32>(0.16, 0.85), 0.04);
  let bay_r = softbox_rect(d, normalize(vec3<f32>(0.55, 0.84, 0.0)), normalize(vec3<f32>(0.84, -0.55, 0.0)), vec3<f32>(0.0, 0.0, 1.0), vec2<f32>(0.16, 0.85), 0.04);
  col = col + vec3<f32>(9.2, 9.4, 9.8) * (bay_c + 0.75 * bay_l + 0.75 * bay_r);

  // Tall side gallery window with crisp daylight
  let win_c = normalize(vec3<f32>(0.92, 0.25, 0.30));
  let win_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), win_c));
  let win_u = cross(win_c, win_r);
  let win_box = softbox_rect(d, win_c, win_r, win_u, vec2<f32>(0.36, 0.34), 0.05);
  col = col + vec3<f32>(6.8, 7.2, 8.0) * win_box;

  // Clean polished concrete floor bounce
  let floor_mask = smoothstep(0.01, -0.08, d.y);
  let floor_col = mix(vec3<f32>(0.24, 0.25, 0.27), vec3<f32>(0.11, 0.12, 0.14), saturate(-d.y * 1.4));
  return mix(col, floor_col, floor_mask);
}

fn eval_neon_cyber_studio(d: vec3<f32>) -> vec3<f32> {
  // Deep midnight obsidian chamber
  var col = mix(vec3<f32>(0.012, 0.016, 0.032), vec3<f32>(0.035, 0.025, 0.065), saturate(d.y * 0.5 + 0.5));

  // Electric cyan left vertical LED tube strip
  let cyan_c = normalize(vec3<f32>(-0.88, 0.18, 0.44));
  let cyan_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), cyan_c));
  let cyan_u = cross(cyan_c, cyan_r);
  let cyan_tube = softbox_rect(d, cyan_c, cyan_r, cyan_u, vec2<f32>(0.08, 0.82), 0.04);
  let cyan_glow = softbox_rect(d, cyan_c, cyan_r, cyan_u, vec2<f32>(0.34, 1.05), 0.26);
  col = col + vec3<f32>(0.06, 0.96, 1.0) * (cyan_tube * 16.0 + cyan_glow * 1.4);

  // Vivid magenta right vertical LED tube strip
  let mag_c = normalize(vec3<f32>(0.88, 0.16, -0.45));
  let mag_r = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), mag_c));
  let mag_u = cross(mag_c, mag_r);
  let mag_tube = softbox_rect(d, mag_c, mag_r, mag_u, vec2<f32>(0.08, 0.82), 0.04);
  let mag_glow = softbox_rect(d, mag_c, mag_r, mag_u, vec2<f32>(0.34, 1.05), 0.26);
  col = col + vec3<f32>(1.0, 0.08, 0.64) * (mag_tube * 16.0 + mag_glow * 1.4);

  // Overhead cool-violet light bar
  let top_bar = softbox_rect(d, vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), vec2<f32>(0.85, 0.12), 0.05);
  col = col + vec3<f32>(5.5, 4.8, 10.5) * top_bar;

  // Back horizon neon rim line
  let back_rim = exp(-abs(d.y - 0.04) * 26.0) * smoothstep(-0.2, -0.8, d.z);
  col = col + vec3<f32>(0.45, 0.12, 1.15) * back_rim * 3.0;

  // Reflective dark cyber floor with subtle cyan/magenta spill
  let floor_mask = smoothstep(0.01, -0.09, d.y);
  let spill = mix(vec3<f32>(0.02, 0.12, 0.16), vec3<f32>(0.15, 0.02, 0.11), saturate(d.x * 0.5 + 0.5));
  col = mix(col, spill * (0.45 + 0.55 * (1.0 - saturate(-d.y * 1.6))), floor_mask);
  return col;
}

fn eval_studio_env(d: vec3<f32>, rig_id: u32) -> vec3<f32> {
  if (rig_id == 0u) {
    return eval_jewelry_lightbox(d);
  }
  if (rig_id == 1u) {
    return eval_golden_sunset(d);
  }
  if (rig_id == 2u) {
    return eval_showroom_gallery(d);
  }
  return eval_neon_cyber_studio(d);
}

fn layer_to_roughness(layer: u32) -> f32 {
  if (layer == 0u) {
    return 0.0;
  }
  if (layer == 1u) {
    return 0.22;
  }
  if (layer == 2u) {
    return 0.48;
  }
  if (layer == 3u) {
    return 0.74;
  }
  return 1.0;
}

fn importance_sample_ggx_world(xi: vec2<f32>, alpha: f32, onb: mat3x3<f32>) -> vec3<f32> {
  let a2 = alpha * alpha;
  let phi = TWO_PI * xi.x;
  let cos_theta = sqrt(saturate((1.0 - xi.y) / max(1.0 + (a2 - 1.0) * xi.y, 1e-6)));
  let sin_theta = sqrt(saturate(1.0 - cos_theta * cos_theta));
  let h_local = vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);
  return normalize(onb * h_local);
}

@compute @workgroup_size(8, 8, 1)
fn cs_ibl_bake(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= bake.width || gid.y >= bake.height || gid.z >= bake.num_layers) {
    return;
  }

  let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(bake.width), (f32(gid.y) + 0.5) / f32(bake.height));
  let n_vec = equirect_uv_to_dir(uv);
  let layer = gid.z;

  // Layer 0: crisp mirror reflection (direct HDR studio evaluation)
  if (layer == 0u) {
    let crisp = eval_studio_env(n_vec, bake.rig_id);
    textureStore(env_out, vec2<u32>(gid.xy), layer, vec4<f32>(crisp, 1.0));
    return;
  }

  let onb = build_onb(n_vec);

  // Layer 4: cosine-weighted hemisphere diffuse irradiance (E(N) / PI)
  if (layer >= 4u) {
    var irrad = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < PREFILTER_SAMPLES; i = i + 1u) {
      let xi = hammersley(i, PREFILTER_SAMPLES);
      let phi = TWO_PI * xi.x;
      let cos_theta = sqrt(saturate(1.0 - xi.y));
      let sin_theta = sqrt(saturate(xi.y));
      let l_local = vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);
      let l_world = normalize(onb * l_local);
      irrad = irrad + eval_studio_env(l_world, bake.rig_id);
    }
    let final_irrad = irrad / f32(PREFILTER_SAMPLES);
    textureStore(env_out, vec2<u32>(gid.xy), layer, vec4<f32>(final_irrad, 1.0));
    return;
  }

  // Layers 1..3: GGX importance-sampled specular prefilter
  let perceptual_roughness = layer_to_roughness(layer);
  let alpha = max(perceptual_roughness * perceptual_roughness, 0.01);
  let v_vec = n_vec;

  var prefiltered = vec3<f32>(0.0);
  var total_weight: f32 = 0.0;

  for (var i: u32 = 0u; i < PREFILTER_SAMPLES; i = i + 1u) {
    let xi = hammersley(i, PREFILTER_SAMPLES);
    let h_vec = importance_sample_ggx_world(xi, alpha, onb);
    let l_vec = normalize(2.0 * dot(v_vec, h_vec) * h_vec - v_vec);
    let no_l = saturate(dot(n_vec, l_vec));
    if (no_l > 0.0) {
      prefiltered = prefiltered + eval_studio_env(l_vec, bake.rig_id) * no_l;
      total_weight = total_weight + no_l;
    }
  }

  let out_col = prefiltered / max(total_weight, 1e-4);
  textureStore(env_out, vec2<u32>(gid.xy), layer, vec4<f32>(out_col, 1.0));
}
`;

  // ===========================================================================
  // 3. SHADOW_DEPTH_WGSL
  //    Entry point : vs_shadow (vertex-only depth pass for 1024x1024 depth32float)
  //    @group(0) @binding(0) frame : uniform ShadowFrameUniforms (prefix-compatible with FrameUniforms!)
  //    Vertex input: @location(0) pos : vec3<f32>
  // ===========================================================================
  const SHADOW_DEPTH_WGSL = /* wgsl */ `
struct ShadowFrameUniforms {
  mvp: mat4x4<f32>,
  model: mat4x4<f32>,
  light_vp: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> frame: ShadowFrameUniforms;

@vertex
fn vs_shadow(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
  let world_pos = frame.model * vec4<f32>(pos, 1.0);
  return frame.light_vp * world_pos;
}
`;

  // ===========================================================================
  // 4. STUDIO_FLOOR_AND_SKY_WGSL
  //    Entry points:
  //      - vs_sky / fs_sky     (3-vertex fullscreen triangle HDR studio backdrop)
  //      - vs_floor / fs_floor (6-vertex infinite cyclorama shadow-catcher at y = studio.env_params.z)
  //    @group(0) @binding(0) studio      : uniform StudioUniforms (256 bytes)
  //    @group(0) @binding(1) env_array   : texture_2d_array<f32>
  //    @group(0) @binding(2) env_samp    : sampler
  //    @group(0) @binding(3) shadow_map  : texture_depth_2d
  //    @group(0) @binding(4) shadow_samp : sampler_comparison
  // ===========================================================================
  const STUDIO_FLOOR_AND_SKY_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const INV_TWO_PI: f32 = 0.15915494309;
const GOLDEN_ANGLE: f32 = 2.39996322973;

struct StudioUniforms {
  view_proj: mat4x4<f32>,
  inv_view_proj: mat4x4<f32>,
  light_vp: mat4x4<f32>,
  cam_pos: vec4<f32>,      // xyz = camera position, w = time
  light_dir: vec4<f32>,    // xyz = normalized dir toward light, w = light_intensity
  light_color: vec4<f32>,  // rgb = light color, w = ibl_rotation (0..1)
  env_params: vec4<f32>,   // x = ibl_intensity, y = shadow_bias, z = floor_y (-0.85), w = show_env_bg (0..1)
};

@group(0) @binding(0) var<uniform> studio: StudioUniforms;
@group(0) @binding(1) var env_array: texture_2d_array<f32>;
@group(0) @binding(2) var env_samp: sampler;
@group(0) @binding(3) var shadow_map: texture_depth_2d;
@group(0) @binding(4) var shadow_samp: sampler_comparison;

fn dir_to_equirect_uv(d: vec3<f32>, rot: f32) -> vec2<f32> {
  let n = normalize(d);
  let u = fract(atan2(n.z, n.x) * INV_TWO_PI + 0.5 + rot);
  let v = clamp(acos(clamp(n.y, -1.0, 1.0)) * INV_PI, 0.002, 0.998);
  return vec2<f32>(u, v);
}

fn sample_studio_env(d: vec3<f32>, layer_f: f32, rot: f32) -> vec3<f32> {
  let uv = dir_to_equirect_uv(d, rot);
  let clamped = clamp(layer_f, 0.0, 4.0);
  let l0 = i32(floor(clamped));
  let l1 = min(l0 + 1, 4);
  let frac = clamped - f32(l0);
  let c0 = textureSampleLevel(env_array, env_samp, uv, l0, 0.0).rgb;
  let c1 = textureSampleLevel(env_array, env_samp, uv, l1, 0.0).rgb;
  return mix(c0, c1, frac);
}

fn interleaved_gradient_noise(pixel_pos: vec2<f32>) -> f32 {
  let magic = vec3<f32>(0.06711056, 0.00583715, 52.9829189);
  return fract(magic.z * fract(dot(pixel_pos, magic.xy)));
}

// 9-tap rotated Vogel-disc PCF strictly in uniform control flow
fn sample_shadow_pcf9(shadow_clip: vec4<f32>, frag_xy: vec2<f32>, bias: f32) -> f32 {
  let ndc = shadow_clip.xyz / max(shadow_clip.w, 1e-5);
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let in_bounds = (uv.x >= 0.002) && (uv.x <= 0.998) && (uv.y >= 0.002) && (uv.y <= 0.998) && (ndc.z >= 0.0) && (ndc.z <= 1.0);
  let ref_depth = clamp(ndc.z - bias, 0.0, 1.0);

  let rot_angle = interleaved_gradient_noise(frag_xy) * 6.28318530718;
  let texel_radius = 2.4 / 1024.0;

  var shadow_sum: f32 = 0.0;
  for (var i: i32 = 0; i < 9; i = i + 1) {
    let r = sqrt((f32(i) + 0.5) / 9.0) * texel_radius;
    let theta = f32(i) * GOLDEN_ANGLE + rot_angle;
    let offset = vec2<f32>(cos(theta), sin(theta)) * r;
    let tap_uv = clamp(uv + offset, vec2<f32>(0.001), vec2<f32>(0.999));
    shadow_sum = shadow_sum + textureSampleCompare(shadow_map, shadow_samp, tap_uv, ref_depth);
  }

  return select(1.0, shadow_sum / 9.0, in_bounds);
}

// --- Sky / Studio Cyclorama Backdrop ---
struct SkyVsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyVsOut {
  var pos = vec2<f32>(-1.0, -1.0);
  if (vid == 1u) {
    pos = vec2<f32>(3.0, -1.0);
  } else if (vid == 2u) {
    pos = vec2<f32>(-1.0, 3.0);
  }
  var out_v: SkyVsOut;
  out_v.clip_pos = vec4<f32>(pos, 0.99999, 1.0);
  out_v.ndc = pos;
  return out_v;
}

@fragment
fn fs_sky(in_v: SkyVsOut) -> @location(0) vec4<f32> {
  let far_clip = vec4<f32>(in_v.ndc, 1.0, 1.0);
  let far_world_h = studio.inv_view_proj * far_clip;
  let safe_w = select(far_world_h.w, 1e-5, abs(far_world_h.w) < 1e-5);
  let far_world = far_world_h.xyz / safe_w;
  let view_dir = normalize(far_world - studio.cam_pos.xyz);

  let ibl_rot = studio.light_color.w;
  let ibl_int = studio.env_params.x;

  // Softly blurred HDR studio reflection + smooth cyclorama studio cove gradient
  let env_soft = sample_studio_env(view_dir, 1.85, ibl_rot) * ibl_int * 0.42;
  let env_diffuse = sample_studio_env(view_dir, 4.0, ibl_rot) * ibl_int * 0.28;
  let cove_grad = smoothstep(-0.45, 0.55, view_dir.y);
  let studio_base = mix(vec3<f32>(0.022, 0.024, 0.032), vec3<f32>(0.055, 0.062, 0.078), cove_grad);

  // Subtle radial studio backdrop glow behind hero
  let bg_mix = clamp(studio.env_params.w, 0.0, 1.0);
  let backdrop = mix(studio_base + env_diffuse * 0.55, env_soft + studio_base * 0.35, 0.35 + 0.55 * bg_mix);
  return vec4<f32>(backdrop, 1.0);
}

// --- Shadow-Catching Infinite Studio Pedestal Floor ---
struct FloorVsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) shadow_pos: vec4<f32>,
};

@vertex
fn vs_floor(@builtin(vertex_index) vid: u32) -> FloorVsOut {
  let extent: f32 = 22.0;
  var xz = vec2<f32>(-extent, -extent);
  if (vid == 1u) {
    xz = vec2<f32>(extent, -extent);
  } else if (vid == 2u) {
    xz = vec2<f32>(extent, extent);
  } else if (vid == 3u) {
    xz = vec2<f32>(-extent, -extent);
  } else if (vid == 4u) {
    xz = vec2<f32>(extent, extent);
  } else if (vid == 5u) {
    xz = vec2<f32>(-extent, extent);
  }

  let floor_y = studio.env_params.z;
  let w_pos = vec3<f32>(xz.x, floor_y, xz.y);

  var out_v: FloorVsOut;
  out_v.clip_pos = studio.view_proj * vec4<f32>(w_pos, 1.0);
  out_v.world_pos = w_pos;
  out_v.shadow_pos = studio.light_vp * vec4<f32>(w_pos, 1.0);
  return out_v;
}

@fragment
fn fs_floor(in_v: FloorVsOut) -> @location(0) vec4<f32> {
  // Always compute 9-tap rotated Vogel-disc PCF in uniform control flow
  let shadow = sample_shadow_pcf9(in_v.shadow_pos, in_v.clip_pos.xy, max(studio.env_params.y, 0.0012));

  let n_vec = vec3<f32>(0.0, 1.0, 0.0);
  let v_vec = normalize(studio.cam_pos.xyz - in_v.world_pos);
  let l_vec = normalize(studio.light_dir.xyz);
  let no_v = max(dot(n_vec, v_vec), 0.001);
  let no_l = saturate(dot(n_vec, l_vec));

  let dist = length(in_v.world_pos.xz);
  let ibl_rot = studio.light_color.w;
  let ibl_int = studio.env_params.x;

  // Radial studio cyclorama pedestal falloff & subtle contact darkening under hero
  let radial_fade = 1.0 - smoothstep(2.2, 14.5, dist);
  let contact_ao = mix(0.46, 1.0, smoothstep(0.15, 1.45, dist));
  let ring_d = (dist - 1.55) * 4.5;
  let pedestal_ring = exp(-(ring_d * ring_d)) * 0.045;

  // Satin cyclorama surface response (subtle IBL sheen + key illumination + crisp shadow)
  let irrad = sample_studio_env(n_vec, 4.0, ibl_rot) * ibl_int;
  let refl_dir = reflect(-v_vec, n_vec);
  let floor_spec_env = sample_studio_env(refl_dir, 2.6, ibl_rot) * ibl_int;
  let fresnel = 0.03 + 0.22 * pow(max(1.0 - no_v, 0.0), 5.0);

  let floor_albedo = vec3<f32>(0.11, 0.115, 0.128) + vec3<f32>(pedestal_ring);
  let direct = floor_albedo * INV_PI * studio.light_color.rgb * studio.light_dir.w * no_l;
  let indirect = floor_albedo * irrad * 0.55 + floor_spec_env * fresnel * 0.42;

  // Grounded shadow darkening preserves cool ambient shadow tint
  let shadow_term = mix(0.20, 1.0, shadow);
  let lit_floor = (direct * shadow + indirect * mix(0.52, 1.0, shadow)) * contact_ao * shadow_term;

  let alpha = saturate(radial_fade * (0.94 - 0.12 * (1.0 - shadow)));
  return vec4<f32>(lit_floor, alpha);
}
`;

  // ===========================================================================
  // 5. FILAMENT_PBR_WGSL (The Crown Jewel — Multi-Lobe Filament BSDF)
  //    Entry points : vs_main, fs_main
  //    Vertex inputs:
  //      @location(0) pos     : vec3<f32>
  //      @location(1) normal  : vec3<f32>
  //      @location(2) uv      : vec2<f32>
  //      @location(3) tangent : vec4<f32> (xyz = tangent, w = handedness)
  //    Bind group @group(0):
  //      @binding(0) frame       : uniform FrameUniforms (256 bytes)
  //      @binding(1) mat         : uniform MatUniforms   (80 bytes)
  //      @binding(2) env_array   : texture_2d_array<f32>
  //      @binding(3) env_samp    : sampler
  //      @binding(4) dfg_lut     : texture_2d<f32>
  //      @binding(5) shadow_map  : texture_depth_2d
  //      @binding(6) shadow_samp : sampler_comparison
  //      @binding(7) albedo_tex  : texture_2d<f32>
  // ===========================================================================
  const FILAMENT_PBR_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const INV_TWO_PI: f32 = 0.15915494309;
const GOLDEN_ANGLE: f32 = 2.39996322973;

struct FrameUniforms {
  mvp: mat4x4<f32>,         // offset 0
  model: mat4x4<f32>,       // offset 64
  light_vp: mat4x4<f32>,    // offset 128
  cam_pos: vec4<f32>,       // offset 192: xyz = camera world pos, w = time
  light_dir: vec4<f32>,     // offset 208: xyz = light dir (toward light), w = light_intensity
  light_color: vec4<f32>,   // offset 224: rgb = light color, w = ibl_rotation
  env_params: vec4<f32>,    // offset 240: x = ibl_intensity, y = shadow_bias, z = debug_mode, w = has_albedo_tex
};

struct MatUniforms {
  base_color: vec4<f32>,    // offset 0:  rgb = linear base color, w = opacity
  pbr_a: vec4<f32>,         // offset 16: x = metallic, y = roughness, z = clearcoat, w = clearcoat_roughness
  pbr_b: vec4<f32>,         // offset 32: x = transmission, y = ior, z = dispersion, w = anisotropy
  sheen_col: vec4<f32>,     // offset 48: rgb = sheen_color, w = sheen_roughness
  sss_col: vec4<f32>,       // offset 64: rgb = subsurface_color, w = subsurface_amount
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> mat: MatUniforms;
@group(0) @binding(2) var env_array: texture_2d_array<f32>;
@group(0) @binding(3) var env_samp: sampler;
@group(0) @binding(4) var dfg_lut: texture_2d<f32>;
@group(0) @binding(5) var shadow_map: texture_depth_2d;
@group(0) @binding(6) var shadow_samp: sampler_comparison;
@group(0) @binding(7) var albedo_tex: texture_2d<f32>;

struct VsIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) tangent: vec4<f32>,
};

struct VsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) world_pos: vec3<f32>,
  @location(1) world_normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) world_tangent: vec4<f32>,
  @location(4) shadow_pos: vec4<f32>,
};

@vertex
fn vs_main(v: VsIn) -> VsOut {
  var out_v: VsOut;
  let world_pos4 = frame.model * vec4<f32>(v.pos, 1.0);
  let normal_mat = mat3x3<f32>(
    frame.model[0].xyz,
    frame.model[1].xyz,
    frame.model[2].xyz
  );

  out_v.clip_pos = frame.mvp * vec4<f32>(v.pos, 1.0);
  out_v.world_pos = world_pos4.xyz;
  out_v.world_normal = normal_mat * v.normal;
  out_v.uv = v.uv;
  out_v.world_tangent = vec4<f32>(normal_mat * v.tangent.xyz, v.tangent.w);
  out_v.shadow_pos = frame.light_vp * world_pos4;
  return out_v;
}

// --- Environment Sampling Helpers ---
fn dir_to_equirect_uv(d: vec3<f32>, rot: f32) -> vec2<f32> {
  let n = normalize(d);
  let u = fract(atan2(n.z, n.x) * INV_TWO_PI + 0.5 + rot);
  let v = clamp(acos(clamp(n.y, -1.0, 1.0)) * INV_PI, 0.002, 0.998);
  return vec2<f32>(u, v);
}

fn roughness_to_layer(perceptual_roughness: f32) -> f32 {
  let r = saturate(perceptual_roughness);
  if (r <= 0.22) {
    return r / 0.22;
  }
  if (r <= 0.48) {
    return 1.0 + (r - 0.22) / 0.26;
  }
  if (r <= 0.74) {
    return 2.0 + (r - 0.48) / 0.26;
  }
  return 3.0 + (r - 0.74) / 0.26;
}

fn sample_env_roughness(d: vec3<f32>, perceptual_roughness: f32, rot: f32) -> vec3<f32> {
  let uv = dir_to_equirect_uv(d, rot);
  let lf = clamp(roughness_to_layer(perceptual_roughness), 0.0, 4.0);
  let l0 = i32(floor(lf));
  let l1 = min(l0 + 1, 4);
  let frac = lf - f32(l0);
  let c0 = textureSampleLevel(env_array, env_samp, uv, l0, 0.0).rgb;
  let c1 = textureSampleLevel(env_array, env_samp, uv, l1, 0.0).rgb;
  return mix(c0, c1, frac);
}

fn sample_env_irradiance(n_vec: vec3<f32>, rot: f32) -> vec3<f32> {
  let uv = dir_to_equirect_uv(n_vec, rot);
  return textureSampleLevel(env_array, env_samp, uv, 4, 0.0).rgb;
}

// --- Filament Microfacet BSDF Functions ---
fn f_schlick(f0: vec3<f32>, f90: f32, vo_h: f32) -> vec3<f32> {
  let fc = pow(max(1.0 - vo_h, 0.0), 5.0);
  return f0 + (vec3<f32>(f90) - f0) * fc;
}

fn f_schlick_scalar(f0: f32, f90: f32, vo_h: f32) -> f32 {
  let fc = pow(max(1.0 - vo_h, 0.0), 5.0);
  return f0 + (f90 - f0) * fc;
}

fn d_ggx(alpha: f32, no_h: f32) -> f32 {
  let a = no_h * alpha;
  let k = alpha / max(1.0 - no_h * no_h + a * a, 1e-6);
  return k * k * INV_PI;
}

fn d_ggx_anisotropic(no_h: f32, h_vec: vec3<f32>, t_vec: vec3<f32>, b_vec: vec3<f32>, at: f32, ab: f32) -> f32 {
  let to_h = dot(t_vec, h_vec);
  let bo_h = dot(b_vec, h_vec);
  let a2 = at * ab;
  let v = vec3<f32>(ab * to_h, at * bo_h, a2 * no_h);
  let v2 = dot(v, v);
  let w2 = a2 / max(v2, 1e-7);
  return a2 * w2 * w2 * INV_PI;
}

fn v_smith_ggx_correlated_anisotropic(at: f32, ab: f32, to_v: f32, bo_v: f32, to_l: f32, bo_l: f32, no_v: f32, no_l: f32) -> f32 {
  let lambda_v = no_l * length(vec3<f32>(at * to_v, ab * bo_v, no_v));
  let lambda_l = no_v * length(vec3<f32>(at * to_l, ab * bo_l, no_l));
  return clamp(0.5 / max(lambda_v + lambda_l, 1e-6), 0.0, 1.0);
}

fn v_kelemen(lo_h: f32) -> f32 {
  return clamp(0.25 / max(lo_h * lo_h, 1e-4), 0.0, 1.0);
}

fn d_charlie(alpha: f32, no_h: f32) -> f32 {
  let inv_r = 1.0 / max(alpha, 0.0078125);
  let cos2h = no_h * no_h;
  let sin2h = max(1.0 - cos2h, 0.0078125);
  return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / (2.0 * PI);
}

fn v_neubelt(no_v: f32, no_l: f32) -> f32 {
  return clamp(1.0 / max(4.0 * (no_l + no_v - no_l * no_v), 1e-5), 0.0, 1.0);
}

fn safe_refract(incident: vec3<f32>, normal: vec3<f32>, eta: f32) -> vec3<f32> {
  let r = refract(incident, normal, eta);
  if (dot(r, r) < 1e-5) {
    return reflect(incident, normal);
  }
  return normalize(r);
}

fn interleaved_gradient_noise(pixel_pos: vec2<f32>) -> f32 {
  let magic = vec3<f32>(0.06711056, 0.00583715, 52.9829189);
  return fract(magic.z * fract(dot(pixel_pos, magic.xy)));
}

// 9-tap rotated Vogel-disc PCF strictly in uniform control flow
fn sample_shadow_pcf9(shadow_clip: vec4<f32>, frag_xy: vec2<f32>, bias: f32) -> f32 {
  let ndc = shadow_clip.xyz / max(shadow_clip.w, 1e-5);
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let in_bounds = (uv.x >= 0.002) && (uv.x <= 0.998) && (uv.y >= 0.002) && (uv.y <= 0.998) && (ndc.z >= 0.0) && (ndc.z <= 1.0);
  let ref_depth = clamp(ndc.z - bias, 0.0, 1.0);

  let rot_angle = interleaved_gradient_noise(frag_xy) * 6.28318530718;
  let texel_radius = 2.0 / 1024.0;

  var shadow_sum: f32 = 0.0;
  for (var i: i32 = 0; i < 9; i = i + 1) {
    let r = sqrt((f32(i) + 0.5) / 9.0) * texel_radius;
    let theta = f32(i) * GOLDEN_ANGLE + rot_angle;
    let offset = vec2<f32>(cos(theta), sin(theta)) * r;
    let tap_uv = clamp(uv + offset, vec2<f32>(0.001), vec2<f32>(0.999));
    shadow_sum = shadow_sum + textureSampleCompare(shadow_map, shadow_samp, tap_uv, ref_depth);
  }

  return select(1.0, shadow_sum / 9.0, in_bounds);
}

@fragment
fn fs_main(in_v: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
  // 1. Uniform-control-flow texture reads FIRST (strict Tint requirement)
  let sampled_albedo = textureSample(albedo_tex, env_samp, in_v.uv);

  let n_len = length(in_v.world_normal);
  let n_raw = select(vec3<f32>(0.0, 1.0, 0.0), in_v.world_normal / max(n_len, 1e-6), n_len > 1e-6);
  let n_vec = select(-n_raw, n_raw, is_front);
  let l_vec = normalize(frame.light_dir.xyz);
  let slope_bias = max(frame.env_params.y, 0.0008) * (1.0 + 1.5 * (1.0 - saturate(dot(n_vec, l_vec))));
  let shadow = sample_shadow_pcf9(in_v.shadow_pos, in_v.clip_pos.xy, slope_bias);

  // 2. Build orthonormal TBN frame with safe fallback if tangent is degenerate
  let t_proj = in_v.world_tangent.xyz - n_vec * dot(n_vec, in_v.world_tangent.xyz);
  let t_len2 = dot(t_proj, t_proj);
  let fallback_up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n_vec.y) < 0.99);
  let t_vec = select(normalize(cross(fallback_up, n_vec)), t_proj * inverseSqrt(max(t_len2, 1e-8)), t_len2 > 1e-6);
  let handedness = select(-1.0, 1.0, in_v.world_tangent.w >= 0.0);
  let b_vec = normalize(cross(n_vec, t_vec)) * handedness;

  let v_vec = normalize(frame.cam_pos.xyz - in_v.world_pos);
  let h_vec = normalize(v_vec + l_vec);

  let no_v = max(dot(n_vec, v_vec), 1e-4);
  let no_l = saturate(dot(n_vec, l_vec));
  let no_h = saturate(dot(n_vec, h_vec));
  let lo_h = saturate(dot(l_vec, h_vec));
  let vo_h = saturate(dot(v_vec, h_vec));

  // 3. Unpack Filament material parameters
  let has_tex = frame.env_params.w > 0.5;
  let albedo = select(mat.base_color.rgb, mat.base_color.rgb * sampled_albedo.rgb, has_tex);
  let opacity = saturate(mat.base_color.w);

  let metallic = saturate(mat.pbr_a.x);
  let perceptual_roughness = clamp(mat.pbr_a.y, 0.045, 1.0);
  let roughness = perceptual_roughness * perceptual_roughness;
  let clearcoat = saturate(mat.pbr_a.z);
  let clearcoat_perceptual_roughness = clamp(mat.pbr_a.w, 0.045, 1.0);
  let clearcoat_roughness = clearcoat_perceptual_roughness * clearcoat_perceptual_roughness;

  let transmission = saturate(mat.pbr_b.x);
  let ior = max(mat.pbr_b.y, 1.0);
  let dispersion = saturate(mat.pbr_b.z);
  let anisotropy = clamp(mat.pbr_b.w, -1.0, 1.0);

  let sheen_color = max(mat.sheen_col.rgb, vec3<f32>(0.0));
  let sheen_perceptual_roughness = clamp(mat.sheen_col.w, 0.07, 1.0);
  let sheen_roughness = sheen_perceptual_roughness * sheen_perceptual_roughness;
  let max_sheen = max(sheen_color.r, max(sheen_color.g, sheen_color.b));

  let sss_color = max(mat.sss_col.rgb, vec3<f32>(0.0));
  let sss_amount = saturate(mat.sss_col.w);

  let ibl_intensity = frame.env_params.x;
  let ibl_rot = frame.light_color.w;
  let debug_mode = u32(round(frame.env_params.z));

  // Diagnostic debug views (1..4)
  if (debug_mode == 1u) {
    return vec4<f32>(n_vec * 0.5 + vec3<f32>(0.5), 1.0);
  }
  if (debug_mode == 2u) {
    return vec4<f32>(perceptual_roughness, metallic, 0.0, 1.0);
  }
  if (debug_mode == 3u) {
    return vec4<f32>(clearcoat, saturate(max_sheen), transmission, 1.0);
  }
  if (debug_mode == 4u) {
    let pure_refl = sample_env_roughness(reflect(-v_vec, n_vec), perceptual_roughness, ibl_rot) * ibl_intensity;
    return vec4<f32>(pure_refl, 1.0);
  }

  // Physical dielectric F0 from IOR (0.04 @ IOR 1.5, 0.172 @ diamond IOR 2.42)
  let ior_ratio = (ior - 1.0) / (ior + 1.0);
  let dielectric_f0 = clamp(ior_ratio * ior_ratio, 0.0, 1.0);
  let f0 = mix(vec3<f32>(dielectric_f0), albedo, metallic);
  let f90 = saturate(dot(f0, vec3<f32>(50.0 * 0.33)));
  let diffuse_color = albedo * (1.0 - metallic) * (1.0 - transmission);

  // 4. Multi-scatter DFG lookup + Fdez-Aguera energy compensation
  let dfg = textureSampleLevel(dfg_lut, env_samp, vec2<f32>(no_v, perceptual_roughness), 0.0);
  let energy_comp = vec3<f32>(1.0) + f0 * (1.0 / max(dfg.y, 0.05) - 1.0);

  // 5. Direct Lighting: Anisotropic GGX Specular + Lambertian Diffuse
  let at = max(roughness * (1.0 + anisotropy), 0.002);
  let ab = max(roughness * (1.0 - anisotropy), 0.002);

  let to_v = dot(t_vec, v_vec);
  let bo_v = dot(b_vec, v_vec);
  let to_l = dot(t_vec, l_vec);
  let bo_l = dot(b_vec, l_vec);

  let d_spec = d_ggx_anisotropic(no_h, h_vec, t_vec, b_vec, at, ab);
  let v_spec = v_smith_ggx_correlated_anisotropic(at, ab, to_v, bo_v, to_l, bo_l, no_v, no_l);
  let f_spec = f_schlick(f0, f90, lo_h);
  let fr_base = (d_spec * v_spec) * f_spec * energy_comp;

  let fd_base = diffuse_color * INV_PI;

  // Charlie Cloth Sheen direct lobe (Estevez & Kulla + Neubelt V)
  let sheen_dfg = textureSampleLevel(dfg_lut, env_samp, vec2<f32>(no_v, sheen_perceptual_roughness), 0.0).z;
  let sheen_albedo_scale = saturate(1.0 - max_sheen * sheen_dfg);
  var fr_sheen = vec3<f32>(0.0);
  if (max_sheen > 0.001) {
    let dc = d_charlie(sheen_roughness, no_h);
    let vc = v_neubelt(no_v, no_l);
    fr_sheen = sheen_color * (dc * vc);
  }

  // Clearcoat direct lobe (independent IOR = 1.5, F0 = 0.04)
  let d_coat = d_ggx(clearcoat_roughness, no_h);
  let v_coat = v_kelemen(lo_h);
  let f_coat = f_schlick_scalar(0.04, 1.0, lo_h) * clearcoat;
  let fr_coat = d_coat * v_coat * f_coat;

  let light_radiance = frame.light_color.rgb * frame.light_dir.w;
  let base_direct = (fd_base * sheen_albedo_scale + fr_base * sheen_albedo_scale + fr_sheen) * (1.0 - f_coat) + vec3<f32>(fr_coat);
  var color = base_direct * light_radiance * no_l * shadow;

  // 6. Subsurface Scattering Lobe (wrapped diffuse + backlit view-dependent translucency)
  if (sss_amount > 0.001) {
    let wrap = 0.5 * sss_amount;
    let no_l_wrap = saturate((dot(n_vec, l_vec) + wrap) / ((1.0 + wrap) * (1.0 + wrap)));
    let back_dir = normalize(-l_vec + n_vec * 0.45);
    let back_scatter = pow(saturate(dot(v_vec, back_dir)), 3.0);
    let sss_shadow = 0.35 + 0.65 * shadow;
    let sss_direct = sss_color * sss_amount * (1.0 - metallic) * light_radiance * (no_l_wrap * 0.48 + back_scatter * 0.95) * sss_shadow;
    color = color + sss_direct * (1.0 - f_coat);
  }

  // 7. Image-Based Lighting (Multi-Scatter Specular + Anisotropic Bent Reflection + Diffuse + Sheen + Clearcoat)
  let aniso_dir = select(t_vec, b_vec, anisotropy >= 0.0);
  let aniso_tangent = cross(aniso_dir, v_vec);
  let aniso_tan_len2 = dot(aniso_tangent, aniso_tangent);
  let aniso_normal = select(n_vec, normalize(cross(aniso_tangent, aniso_dir)), aniso_tan_len2 > 1e-6);
  let bend_factor = abs(anisotropy) * saturate(5.0 * perceptual_roughness);
  let bent_normal = normalize(mix(n_vec, aniso_normal, bend_factor));
  let r_vec = reflect(-v_vec, bent_normal);

  let env_irrad = sample_env_irradiance(n_vec, ibl_rot) * ibl_intensity;
  let env_spec = sample_env_roughness(r_vec, perceptual_roughness, ibl_rot) * ibl_intensity;

  // Filament multi-scatter IBL specular: mix(dfg.x, dfg.y, f0) * energy_comp
  let f_ab = mix(vec3<f32>(dfg.x), vec3<f32>(dfg.y), f0);
  let ibl_spec = env_spec * f_ab * energy_comp;

  // Multi-scatter energy-conserving diffuse IBL
  let kd_ibl = max(vec3<f32>(1.0) - f_ab * energy_comp, vec3<f32>(0.0)) * (1.0 - metallic) * (1.0 - transmission);
  let ibl_diff = albedo * kd_ibl * env_irrad;

  // Subtle SSS wrap IBL fill
  var ibl_sss = vec3<f32>(0.0);
  if (sss_amount > 0.001) {
    let back_irrad = sample_env_irradiance(-n_vec, ibl_rot) * ibl_intensity;
    ibl_sss = sss_color * sss_amount * (1.0 - metallic) * (env_irrad * 0.25 + back_irrad * 0.35);
  }

  // Charlie Cloth Sheen IBL
  var ibl_sheen = vec3<f32>(0.0);
  if (max_sheen > 0.001) {
    let env_sheen = sample_env_roughness(reflect(-v_vec, n_vec), sheen_perceptual_roughness, ibl_rot) * ibl_intensity;
    ibl_sheen = sheen_color * sheen_dfg * mix(env_irrad, env_sheen, 0.55);
  }

  // 8. Refraction / Transmission + RGB Chromatic Dispersion + High-IOR Diamond Sparkle
  var ibl_trans = vec3<f32>(0.0);
  if (transmission > 0.001) {
    let ior_r = max(ior - dispersion * 0.09, 1.01);
    let ior_g = max(ior, 1.01);
    let ior_b = max(ior + dispersion * 0.09, 1.01);

    let refr_r = safe_refract(-v_vec, n_vec, 1.0 / ior_r);
    let refr_g = safe_refract(-v_vec, n_vec, 1.0 / ior_g);
    let refr_b = safe_refract(-v_vec, n_vec, 1.0 / ior_b);

    let refr_rough = clamp(perceptual_roughness * 0.85, 0.0, 1.0);
    let tr_r = sample_env_roughness(refr_r, refr_rough, ibl_rot).r;
    let tr_g = sample_env_roughness(refr_g, refr_rough, ibl_rot).g;
    let tr_b = sample_env_roughness(refr_b, refr_rough, ibl_rot).b;
    var refr_rad = vec3<f32>(tr_r, tr_g, tr_b) * ibl_intensity;

    // Internal diamond / crystal double-bounce sparkle & rainbow fire for high IOR (> 1.8)
    if (ior > 1.8) {
      let diamond_strength = saturate((ior - 1.8) / 0.62);
      let facet_n = normalize(-n_vec + t_vec * 0.38 + b_vec * 0.27);
      let b2_r = reflect(refr_r, normalize(facet_n + t_vec * (dispersion * 0.14)));
      let b2_g = reflect(refr_g, facet_n);
      let b2_b = reflect(refr_b, normalize(facet_n - t_vec * (dispersion * 0.14)));

      let spark_r = sample_env_roughness(b2_r, 0.0, ibl_rot).r;
      let spark_g = sample_env_roughness(b2_g, 0.0, ibl_rot).g;
      let spark_b = sample_env_roughness(b2_b, 0.0, ibl_rot).b;
      let internal_fire = vec3<f32>(spark_r, spark_g, spark_b) * ibl_intensity;

      // Secondary opposing internal total-internal-reflection bounce
      let b3_g = reflect(b2_g, normalize(n_vec - b_vec * 0.32));
      let internal_scint = sample_env_roughness(b3_g, 0.04, ibl_rot) * ibl_intensity;

      refr_rad = refr_rad * 0.65 + internal_fire * (0.68 * diamond_strength) + internal_scint * (0.32 * diamond_strength);
    }

    // Beer-Lambert volume absorption tinted by base color
    let thickness = mix(0.65, 2.25, 1.0 - no_v);
    let sigma_a = vec3<f32>(1.0) - clamp(albedo, vec3<f32>(0.02), vec3<f32>(1.0));
    let absorption = exp(-sigma_a * thickness * 1.45);

    let f_trans = f_schlick(vec3<f32>(dielectric_f0), 1.0, no_v);
    ibl_trans = refr_rad * absorption * (vec3<f32>(1.0) - f_trans) * transmission * (1.0 - metallic);
  }

  // Clearcoat IBL lobe + energy attenuation of base IBL
  let fc_ibl = f_schlick_scalar(0.04, 1.0, no_v) * clearcoat;
  var ibl_coat = vec3<f32>(0.0);
  if (clearcoat > 0.001) {
    let r_coat = reflect(-v_vec, n_vec);
    ibl_coat = sample_env_roughness(r_coat, clearcoat_perceptual_roughness, ibl_rot) * ibl_intensity * fc_ibl;
  }

  let base_ibl = (ibl_diff + ibl_spec + ibl_sss + ibl_trans) * sheen_albedo_scale + ibl_sheen;
  color = color + base_ibl * (1.0 - fc_ibl) + ibl_coat;

  return vec4<f32>(max(color, vec3<f32>(0.0)), opacity);
}
`;

  // ===========================================================================
  // 6. BLOOM_PREFILTER_AND_BLUR_WGSL
  //    Entry points:
  //      - vs_quad            (3-vertex fullscreen triangle)
  //      - fs_bloom_prefilter (Karis 4-tap downsample + soft-knee HDR bright pass)
  //      - fs_bloom_blur      (separable 9-tap Gaussian H/V blur)
  //    @group(0) @binding(0) bloom       : uniform BloomUniforms (16 bytes)
  //    @group(0) @binding(1) src_tex     : texture_2d<f32>
  //    @group(0) @binding(2) linear_samp : sampler
  // ===========================================================================
  const BLOOM_PREFILTER_AND_BLUR_WGSL = /* wgsl */ `
struct BloomUniforms {
  texel_dir: vec2<f32>, // prefilter: (1/src_w, 1/src_h); blur: (1/w, 0) for H or (0, 1/h) for V
  threshold: f32,       // bright-pass threshold (default 1.15)
  knee: f32,            // soft-knee width (default 0.5)
};

@group(0) @binding(0) var<uniform> bloom: BloomUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_samp: sampler;

struct QuadVsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_quad(@builtin(vertex_index) vid: u32) -> QuadVsOut {
  var pos = vec2<f32>(-1.0, -1.0);
  if (vid == 1u) {
    pos = vec2<f32>(3.0, -1.0);
  } else if (vid == 2u) {
    pos = vec2<f32>(-1.0, 3.0);
  }
  var out_v: QuadVsOut;
  out_v.clip_pos = vec4<f32>(pos, 0.0, 1.0);
  out_v.uv = vec2<f32>(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
  return out_v;
}

fn luma_hdr(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn karis_weight(c: vec3<f32>) -> f32 {
  return 1.0 / (1.0 + luma_hdr(c));
}

@fragment
fn fs_bloom_prefilter(in_v: QuadVsOut) -> @location(0) vec4<f32> {
  // Karis-weighted 4-tap box filter suppresses sub-pixel specular fireflies
  let d = bloom.texel_dir * 0.5;
  let c0 = min(textureSampleLevel(src_tex, linear_samp, in_v.uv + vec2<f32>(-d.x, -d.y), 0.0).rgb, vec3<f32>(18.0));
  let c1 = min(textureSampleLevel(src_tex, linear_samp, in_v.uv + vec2<f32>( d.x, -d.y), 0.0).rgb, vec3<f32>(18.0));
  let c2 = min(textureSampleLevel(src_tex, linear_samp, in_v.uv + vec2<f32>(-d.x,  d.y), 0.0).rgb, vec3<f32>(18.0));
  let c3 = min(textureSampleLevel(src_tex, linear_samp, in_v.uv + vec2<f32>( d.x,  d.y), 0.0).rgb, vec3<f32>(18.0));

  let w0 = karis_weight(c0);
  let w1 = karis_weight(c1);
  let w2 = karis_weight(c2);
  let w3 = karis_weight(c3);
  let hdr = (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / max(w0 + w1 + w2 + w3, 1e-5);

  // Soft-knee bright-pass threshold (default threshold = 1.15)
  let brightness = max(hdr.r, max(hdr.g, hdr.b));
  let knee = max(bloom.knee, 0.01);
  let soft = clamp(brightness - bloom.threshold + knee, 0.0, 2.0 * knee);
  let soft_quad = (soft * soft) / (4.0 * knee + 1e-5);
  let contrib = max(soft_quad, brightness - bloom.threshold) / max(brightness, 1e-5);

  return vec4<f32>(max(hdr * contrib, vec3<f32>(0.0)), 1.0);
}

@fragment
fn fs_bloom_blur(in_v: QuadVsOut) -> @location(0) vec4<f32> {
  // Separable 9-tap Gaussian filter along bloom.texel_dir
  let step_uv = bloom.texel_dir;

  var acc = textureSampleLevel(src_tex, linear_samp, in_v.uv, 0.0).rgb * 0.22702703;
  acc = acc + textureSampleLevel(src_tex, linear_samp, in_v.uv + step_uv * 1.0, 0.0).rgb * 0.19459459;
  acc = acc + textureSampleLevel(src_tex, linear_samp, in_v.uv - step_uv * 1.0, 0.0).rgb * 0.19459459;
  acc = acc + textureSampleLevel(src_tex, linear_samp, in_v.uv + step_uv * 2.0, 0.0).rgb * 0.12162162;
  acc = acc + textureSampleLevel(src_tex, linear_samp, in_v.uv - step_uv * 2.0, 0.0).rgb * 0.12162162;
  acc = acc + textureSampleLevel(src_tex, linear_samp, in_v.uv + step_uv * 3.0, 0.0).rgb * 0.05405405;
  acc = acc + textureSampleLevel(src_tex, linear_samp, in_v.uv - step_uv * 3.0, 0.0).rgb * 0.05405405;
  acc = acc + textureSampleLevel(src_tex, linear_samp, in_v.uv + step_uv * 4.0, 0.0).rgb * 0.01621622;
  acc = acc + textureSampleLevel(src_tex, linear_samp, in_v.uv - step_uv * 4.0, 0.0).rgb * 0.01621622;

  return vec4<f32>(max(acc, vec3<f32>(0.0)), 1.0);
}
`;

  // ===========================================================================
  // 7. POST_DOF_TONEMAP_WGSL
  //    Entry points : vs_post, fs_post
  //    @group(0) @binding(0) post        : uniform PostUniforms (32 bytes)
  //    @group(0) @binding(1) hdr_tex     : texture_2d<f32>
  //    @group(0) @binding(2) bloom_tex   : texture_2d<f32>
  //    @group(0) @binding(3) depth_tex   : texture_depth_2d (sampled via textureLoad)
  //    @group(0) @binding(4) linear_samp : sampler
  // ===========================================================================
  const POST_DOF_TONEMAP_WGSL = /* wgsl */ `
const GOLDEN_ANGLE: f32 = 2.39996322973;

struct PostUniforms {
  dof_params: vec4<f32>,   // x = focus_dist, y = aperture, z = near_plane, w = far_plane
  grade_params: vec4<f32>, // x = exposure, y = bloom_strength, z = tonemap_mode (0=ACES, 1=AgX), w = vignette
};

@group(0) @binding(0) var<uniform> post: PostUniforms;
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var depth_tex: texture_depth_2d;
@group(0) @binding(4) var linear_samp: sampler;

struct PostVsOut {
  @builtin(position) clip_pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_post(@builtin(vertex_index) vid: u32) -> PostVsOut {
  var pos = vec2<f32>(-1.0, -1.0);
  if (vid == 1u) {
    pos = vec2<f32>(3.0, -1.0);
  } else if (vid == 2u) {
    pos = vec2<f32>(-1.0, 3.0);
  }
  var out_v: PostVsOut;
  out_v.clip_pos = vec4<f32>(pos, 0.0, 1.0);
  out_v.uv = vec2<f32>(pos.x * 0.5 + 0.5, 0.5 - pos.y * 0.5);
  return out_v;
}

fn linearize_depth(raw_d: f32, z_near: f32, z_far: f32) -> f32 {
  return (z_near * z_far) / max(z_far - raw_d * (z_far - z_near), 1e-5);
}

// Stephen Hill ACES Filmic RRT + ODT fitted curve
fn tonemap_aces(x_in: vec3<f32>) -> vec3<f32> {
  let aces_in = mat3x3<f32>(
    vec3<f32>(0.59719, 0.07600, 0.02840),
    vec3<f32>(0.35458, 0.90834, 0.13383),
    vec3<f32>(0.04823, 0.01566, 0.83777)
  );
  let aces_out = mat3x3<f32>(
    vec3<f32>( 1.60475, -0.10208, -0.00327),
    vec3<f32>(-0.53108,  1.10813, -0.07276),
    vec3<f32>(-0.07367, -0.00605,  1.07602)
  );

  let v = aces_in * max(x_in, vec3<f32>(0.0));
  let a = v * (v + vec3<f32>(0.0245786)) - vec3<f32>(0.000090537);
  let b = v * (0.983729 * v + vec3<f32>(0.4329510)) + vec3<f32>(0.238081);
  let rrt = a / max(b, vec3<f32>(1e-5));
  return saturate(aces_out * rrt);
}

// AgX-inspired tone mapper (inset matrix + log2 sigmoid + outset matrix)
fn agx_contrast_approx(x: vec3<f32>) -> vec3<f32> {
  let x2 = x * x;
  let x4 = x2 * x2;
  return 15.5 * x4 * x2
       - 40.14 * x4 * x
       + 31.96 * x4
       - 6.868 * x2 * x
       + 0.4298 * x2
       + 0.1191 * x
       - vec3<f32>(0.00232);
}

fn tonemap_agx(x_in: vec3<f32>) -> vec3<f32> {
  let agx_in = mat3x3<f32>(
    vec3<f32>(0.84247906, 0.04232824, 0.04237565),
    vec3<f32>(0.07843360, 0.87846864, 0.07843360),
    vec3<f32>(0.07922375, 0.07916613, 0.87914297)
  );
  let agx_out = mat3x3<f32>(
    vec3<f32>( 1.19687901, -0.05289685, -0.05297164),
    vec3<f32>(-0.09802088,  1.15190313, -0.09804345),
    vec3<f32>(-0.09902974, -0.09896118,  1.15107367)
  );

  let min_ev: f32 = -12.47393;
  let max_ev: f32 = 4.026069;

  var val = agx_in * max(x_in, vec3<f32>(1e-6));
  val = clamp(log2(val), vec3<f32>(min_ev), vec3<f32>(max_ev));
  val = (val - vec3<f32>(min_ev)) / (max_ev - min_ev);
  val = agx_contrast_approx(val);

  // Subtle punchy studio look + outset back to linear sRGB before final OETF
  let luma = dot(val, vec3<f32>(0.2126, 0.7152, 0.0722));
  val = mix(vec3<f32>(luma), val, 1.12);
  val = saturate(agx_out * val);
  return pow(max(val, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn linear_to_srgb_ch(c: f32) -> f32 {
  let clamped = saturate(c);
  return select(1.055 * pow(max(clamped, 1e-6), 1.0 / 2.4) - 0.055, clamped * 12.92, clamped <= 0.0031308);
}

fn linear_to_srgb(col: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(
    linear_to_srgb_ch(col.r),
    linear_to_srgb_ch(col.g),
    linear_to_srgb_ch(col.b)
  );
}

@fragment
fn fs_post(in_v: PostVsOut) -> @location(0) vec4<f32> {
  let depth_dims = textureDimensions(depth_tex);
  let dims_f = vec2<f32>(depth_dims);
  let max_px = vec2<i32>(depth_dims) - vec2<i32>(1, 1);

  let center_px = clamp(vec2<i32>(in_v.uv * dims_f), vec2<i32>(0, 0), max_px);
  let raw_depth = textureLoad(depth_tex, center_px, 0);

  let focus_dist = max(post.dof_params.x, 0.05);
  let aperture = max(post.dof_params.y, 0.0);
  let z_near = max(post.dof_params.z, 0.005);
  let z_far = max(post.dof_params.w, z_near + 1.0);

  let linear_depth = linearize_depth(raw_depth, z_near, z_far);
  let coc = clamp(abs(linear_depth - focus_dist) * aperture, 0.0, 1.0);

  var hdr_col = textureSampleLevel(hdr_tex, linear_samp, in_v.uv, 0.0).rgb;

  // Physical 12-tap Golden-Angle Bokeh disc filter when aperture is active
  if (aperture > 0.001 && coc > 0.005) {
    let max_blur_px: f32 = 14.0;
    let inv_dims = vec2<f32>(1.0) / max(dims_f, vec2<f32>(1.0));
    let blur_radius_uv = (coc * max_blur_px) * inv_dims;

    var bokeh_sum = hdr_col;
    var weight_sum: f32 = 1.0;

    for (var i: i32 = 0; i < 12; i = i + 1) {
      let r = sqrt((f32(i) + 0.5) / 12.0);
      let theta = f32(i) * GOLDEN_ANGLE;
      let offset_uv = vec2<f32>(cos(theta), sin(theta)) * (r * blur_radius_uv);
      let tap_uv = clamp(in_v.uv + offset_uv, vec2<f32>(0.001), vec2<f32>(0.999));

      let tap_px = clamp(vec2<i32>(tap_uv * dims_f), vec2<i32>(0, 0), max_px);
      let tap_raw_d = textureLoad(depth_tex, tap_px, 0);
      let tap_depth = linearize_depth(tap_raw_d, z_near, z_far);
      let tap_coc = clamp(abs(tap_depth - focus_dist) * aperture, 0.0, 1.0);

      let tap_col = textureSampleLevel(hdr_tex, linear_samp, tap_uv, 0.0).rgb;

      // Foreground-safe depth weight + creamy specular bokeh weighting
      let depth_w = select(1.0, saturate(tap_coc * 2.5), tap_depth > linear_depth + 0.02);
      let highlight_w = 1.0 + 0.35 * saturate(dot(tap_col, vec3<f32>(0.2126, 0.7152, 0.0722)) - 0.85);
      let w = depth_w * highlight_w;

      bokeh_sum = bokeh_sum + tap_col * w;
      weight_sum = weight_sum + w;
    }

    hdr_col = bokeh_sum / max(weight_sum, 1e-4);
  }

  // Add HDR bloom
  let bloom_col = textureSampleLevel(bloom_tex, linear_samp, in_v.uv, 0.0).rgb;
  hdr_col = hdr_col + bloom_col * max(post.grade_params.y, 0.0);

  // Exposure + subtle optical studio vignette
  let exposure = max(post.grade_params.x, 0.01);
  hdr_col = hdr_col * exposure;

  let v_uv = in_v.uv * 2.0 - vec2<f32>(1.0);
  let vignette_strength = clamp(post.grade_params.w, 0.0, 1.0);
  let vignette = 1.0 - vignette_strength * 0.38 * dot(v_uv, v_uv);
  hdr_col = hdr_col * max(vignette, 0.2);

  // Selectable ACES Filmic (0) or AgX-inspired (1) tone mapping
  let use_agx = post.grade_params.z > 0.5;
  let mapped = select(tonemap_aces(hdr_col), tonemap_agx(hdr_col), use_agx);

  // Linear-to-sRGB IEC 61966-2-1 gamma encoding
  return vec4<f32>(linear_to_srgb(mapped), 1.0);
}
`;

  // ===========================================================================
  // Metadata & Uniform Layout Reference (16-byte std140 aligned)
  // ===========================================================================
  const LAYOUTS = {
    IBL_BAKE_UNIFORMS_BYTES: 16,
    FRAME_UNIFORMS_BYTES: 256,
    STUDIO_UNIFORMS_BYTES: 256,
    MAT_UNIFORMS_BYTES: 80,
    BLOOM_UNIFORMS_BYTES: 16,
    POST_UNIFORMS_BYTES: 32,
    DFG_SIZE: 128,
    IBL_WIDTH: 256,
    IBL_HEIGHT: 128,
    IBL_LAYERS: 5,
    SHADOW_MAP_SIZE: 1024,
  };

  globalScope.FlintShaders = {
    DFG_LUT_COMPUTE_WGSL,
    IBL_BAKE_COMPUTE_WGSL,
    SHADOW_DEPTH_WGSL,
    STUDIO_FLOOR_AND_SKY_WGSL,
    FILAMENT_PBR_WGSL,
    BLOOM_PREFILTER_AND_BLUR_WGSL,
    POST_DOF_TONEMAP_WGSL,
    LAYOUTS,
  };
})(typeof window !== 'undefined' ? window : globalThis);
