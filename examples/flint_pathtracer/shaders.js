'use strict';

(function (globalScope) {
  const LAYOUTS = {
    PRIM_BYTES: 80,
    PRIM_FLOATS: 20,
    PT_UNIFORMS_BYTES: 272,
    PT_UNIFORMS_FLOATS: 68,
    DENOISE_UNIFORMS_BYTES: 32,
    DISPLAY_UNIFORMS_BYTES: 32,
    WORKGROUP_SIZE: [8, 8, 1],
    ENTRY_POINTS: {
      pathtrace: 'cs_pathtrace',
      denoise: 'cs_atrous',
      display_vs: 'vs_disp',
      display_fs: 'fs_disp',
    },
    PRIM_TYPES: {
      SPHERE: 0,
      BOX: 1,
      PRISM: 2,
      CYLINDER: 3,
    },
    MAT_TYPES: {
      DIFFUSE: 0,
      METAL: 1,
      GLASS: 2,
      CLEARCOAT: 3,
      EMISSIVE: 4,
    },
    TONE_MODES: {
      ACES: 0,
      AGX: 1,
      REINHARD: 2,
    },
    PT_BINDINGS: {
      UNIFORMS: 0,
      PRIMS: 1,
      ACCUM: 2,
      GBUF_NORM: 3,
      GBUF_ALBEDO: 4,
    },
    DENOISE_BINDINGS: {
      UNIFORMS: 0,
      SRC_BUF: 1,
      GBUF_NORM: 2,
      GBUF_ALBEDO: 3,
      DST_BUF: 4,
    },
    DISPLAY_BINDINGS: {
      UNIFORMS: 0,
      RAW_ACCUM: 1,
      DENOISED_BUF: 2,
    },
    PT_UNIFORM_OFFSETS: {
      cam_pos: 0,
      cam_fwd: 16,
      cam_right: 32,
      cam_up: 48,
      dims_frame: 64,
      pt_cfg: 80,
      sun_dir: 96,
      sun_color: 112,
      sky_zenith: 128,
      sky_horizon: 144,
      fog_params: 160,
      fog_color: 176,
      fog_min: 192,
      fog_max: 208,
      light_pos: 224,
      light_dir: 240,
      light_col: 256,
    },
    DENOISE_UNIFORM_OFFSETS: {
      width: 0,
      height: 4,
      step_size: 8,
      pass_idx: 12,
      sigma_color: 16,
      sigma_norm: 20,
      sigma_depth: 24,
      strength: 28,
    },
    DISPLAY_UNIFORM_OFFSETS: {
      width: 0,
      height: 4,
      tone_mode: 8,
      denoise_on: 12,
      exposure: 16,
      split_x: 20,
      vignette: 24,
      pad: 28,
    },
  };

  // =========================================================================
  // 1. PATHTRACE_COMPUTE_WGSL
  //    Progressive Monte Carlo Path Tracer + Volumetric Media + Focused
  //    Spectral Glass Caustic Beams + Hero-Wavelength Cauchy Dispersion
  // =========================================================================
  const PATHTRACE_COMPUTE_WGSL = /* wgsl */ `
const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;
const TWO_PI: f32 = 6.28318530718;
const T_MIN: f32 = 0.0012;
const T_MAX: f32 = 1e6;

struct PTUniforms {
    cam_pos: vec4<f32>,      // xyz = pos, w = aperture
    cam_fwd: vec4<f32>,      // xyz = forward, w = focus_dist
    cam_right: vec4<f32>,    // xyz = right, w = tan_half_fov
    cam_up: vec4<f32>,       // xyz = up, w = aspect
    dims_frame: vec4<u32>,   // x = width, y = height, z = frame_idx, w = sample_base
    pt_cfg: vec4<u32>,       // x = max_bounces, y = spp_per_frame, z = prim_count, w = sky_mode
    sun_dir: vec4<f32>,      // xyz = normalized sun dir, w = sun_intensity
    sun_color: vec4<f32>,    // rgb = sun color, w = ior_override_scale
    sky_zenith: vec4<f32>,   // rgb = zenith, w = dispersion_scale
    sky_horizon: vec4<f32>,  // rgb = horizon, w = caustic_boost
    fog_params: vec4<f32>,   // x = fog_density, y = fog_g, z = fog_max_dist, w = pad
    fog_color: vec4<f32>,    // rgb = fog scattering tint, w = pad
    fog_min: vec4<f32>,      // xyz = fog box min, w = pad
    fog_max: vec4<f32>,      // xyz = fog box max, w = pad
    light_pos: vec4<f32>,    // xyz = spot/area light pos, w = light_radius
    light_dir: vec4<f32>,    // xyz = normalized spot dir, w = cos_outer
    light_col: vec4<f32>,    // rgb = light color * intensity, w = cos_inner
};

struct Prim {
    type_mat: vec4<f32>,     // x = prim_type, y = mat_type, z = caustic_flag, w = ior
    p0: vec4<f32>,           // Sphere(center, radius); Box/Prism/Cyl(center, yaw_rad)
    p1: vec4<f32>,           // Sphere(absorption_rgb, 0); Box/Prism(half_extents, 0); Cyl(radius, half_height, 0, 0)
    albedo_rough: vec4<f32>, // rgb = albedo, w = roughness
    emissive_disp: vec4<f32>,// rgb = emissive, w = dispersion
};

struct HitInfo {
    hit: bool,
    t: f32,
    prim_idx: u32,
    front_face: bool,
    pos: vec3<f32>,
    geom_n: vec3<f32>,
    shade_n: vec3<f32>,
};

@group(0) @binding(0) var<uniform> u: PTUniforms;
@group(0) @binding(1) var<storage, read> prims: array<Prim>;
@group(0) @binding(2) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> gbuf_norm: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> gbuf_albedo: array<vec4<f32>>;

// ---- PCG32 RNG ----

fn pcg_hash(v_in: u32) -> u32 {
    let st = v_in * 747796405u + 2891336453u;
    let word = ((st >> ((st >> 28u) + 4u)) ^ st) * 277803737u;
    return (word >> 22u) ^ word;
}

fn pcg_next(state: ptr<function, u32>) -> u32 {
    let old = *state;
    *state = old * 747796405u + 2891336453u;
    let word = ((old >> ((old >> 28u) + 4u)) ^ old) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(state: ptr<function, u32>) -> f32 {
    return f32(pcg_next(state)) * (1.0 / 4294967296.0);
}

// ---- Math & Sampling Helpers ----

fn safe_normalize(v: vec3<f32>) -> vec3<f32> {
    let l2 = dot(v, v);
    if (l2 < 1e-12) {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return v * inverseSqrt(l2);
}

fn smooth_range(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / max(e1 - e0, 1e-5), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn build_onb(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let bt = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bt, n);
}

fn rot_y_to_local(v: vec3<f32>, c: f32, s: f32) -> vec3<f32> {
    return vec3<f32>(c * v.x - s * v.z, v.y, s * v.x + c * v.z);
}

fn rot_y_to_world(v: vec3<f32>, c: f32, s: f32) -> vec3<f32> {
    return vec3<f32>(c * v.x + s * v.z, v.y, -s * v.x + c * v.z);
}

fn sample_concentric_disk(u1: f32, u2: f32) -> vec2<f32> {
    let sx = 2.0 * u1 - 1.0;
    let sy = 2.0 * u2 - 1.0;
    if (abs(sx) < 1e-6 && abs(sy) < 1e-6) {
        return vec2<f32>(0.0, 0.0);
    }
    var r: f32 = 0.0;
    var theta: f32 = 0.0;
    if (abs(sx) > abs(sy)) {
        r = sx;
        theta = (0.25 * PI) * (sy / sx);
    } else {
        r = sy;
        theta = (0.5 * PI) - (0.25 * PI) * (sx / sy);
    }
    return vec2<f32>(r * cos(theta), r * sin(theta));
}

fn sample_cosine_hemisphere(n: vec3<f32>, u1: f32, u2: f32) -> vec3<f32> {
    let r = sqrt(max(u1, 0.0));
    let phi = TWO_PI * u2;
    let x = r * cos(phi);
    let y = r * sin(phi);
    let z = sqrt(max(0.0, 1.0 - u1));
    let basis = build_onb(n);
    return safe_normalize(basis * vec3<f32>(x, y, z));
}

fn sample_ggx_half(n: vec3<f32>, alpha: f32, u1: f32, u2: f32) -> vec3<f32> {
    let a2 = max(alpha * alpha, 1e-5);
    let phi = TWO_PI * u1;
    let cos_theta = sqrt(max(0.0, (1.0 - u2) / max(1.0 + (a2 - 1.0) * u2, 1e-6)));
    let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
    let h_local = vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);
    let basis = build_onb(n);
    return safe_normalize(basis * h_local);
}

fn ggx_d(ndoth: f32, alpha: f32) -> f32 {
    let a2 = max(alpha * alpha, 1e-5);
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

fn smith_g1(ndotv: f32, alpha: f32) -> f32 {
    let a2 = max(alpha * alpha, 1e-5);
    let nv = max(ndotv, 1e-5);
    return (2.0 * nv) / (nv + sqrt(a2 + (1.0 - a2) * nv * nv));
}

fn fresnel_schlick_vec(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (vec3<f32>(1.0) - f0) * (m2 * m2 * m);
}

fn fresnel_schlick_scalar(cos_theta: f32, f0: f32) -> f32 {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (1.0 - f0) * (m2 * m2 * m);
}

fn dielectric_f0(ior: f32) -> f32 {
    let r0 = (1.0 - ior) / (1.0 + ior);
    return r0 * r0;
}

// ---- Henyey-Greenstein Phase Function ----

fn hg_phase(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * cos_theta, 1e-4);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

fn dual_lobe_phase(cos_theta: f32, g: f32) -> f32 {
    return 0.72 * hg_phase(cos_theta, g) + 0.28 * (0.25 * INV_PI);
}

fn sample_hg(dir_in: vec3<f32>, g: f32, u1: f32, u2: f32) -> vec3<f32> {
    var cos_theta: f32 = 0.0;
    if (abs(g) < 1e-3) {
        cos_theta = 1.0 - 2.0 * u1;
    } else {
        let sq = (1.0 - g * g) / max(1.0 - g + 2.0 * g * u1, 1e-5);
        cos_theta = clamp((1.0 + g * g - sq * sq) / (2.0 * g), -1.0, 1.0);
    }
    let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
    let phi = TWO_PI * u2;
    let basis = build_onb(dir_in);
    return safe_normalize(basis * vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta));
}

// ---- 5-Band Energy-Conserving Spectral Weights ----

fn spectrum_rgb(band: i32) -> vec3<f32> {
    // Normalized so sum over bands 0..4 equals exact vec3(1.0, 1.0, 1.0)
    if (band == 0i) { return vec3<f32>(0.4525, 0.0279, 0.0000); }
    if (band == 1i) { return vec3<f32>(0.3846, 0.2558, 0.0000); }
    if (band == 2i) { return vec3<f32>(0.0362, 0.4419, 0.0714); }
    if (band == 3i) { return vec3<f32>(0.0000, 0.2558, 0.4524); }
    return vec3<f32>(0.1267, 0.0186, 0.4762);
}

fn effective_ior(prim: Prim) -> f32 {
    let sc = select(1.0, u.sun_color.w, u.sun_color.w > 0.01);
    return clamp(prim.type_mat.w * sc, 1.02, 2.65);
}

fn effective_disp(prim: Prim) -> f32 {
    return max(prim.emissive_disp.w * max(u.sky_zenith.w, 0.0), 0.0);
}

fn glass_sigma_a(prim: Prim) -> vec3<f32> {
    let ptype = i32(prim.type_mat.x + 0.5);
    if (ptype == 0i) {
        return max(prim.p1.xyz, vec3<f32>(0.0));
    }
    let tint = clamp(prim.albedo_rough.rgb, vec3<f32>(0.02), vec3<f32>(1.0));
    return max(vec3<f32>(1.0) - tint, vec3<f32>(0.0));
}

// ---- Exact Ray-Primitive Intersections ----

fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, bmin: vec3<f32>, bmax: vec3<f32>) -> vec2<f32> {
    let sd = vec3<f32>(
        select(rd.x, 1e-8, abs(rd.x) < 1e-8),
        select(rd.y, 1e-8, abs(rd.y) < 1e-8),
        select(rd.z, 1e-8, abs(rd.z) < 1e-8)
    );
    let inv_d = vec3<f32>(1.0) / sd;
    let t0 = (bmin - ro) * inv_d;
    let t1 = (bmax - ro) * inv_d;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let t_enter = max(max(tmin_v.x, tmin_v.y), tmin_v.z);
    let t_exit = min(min(tmax_v.x, tmax_v.y), tmax_v.z);
    return vec2<f32>(t_enter, t_exit);
}

fn intersect_sphere(ro: vec3<f32>, rd: vec3<f32>, center: vec3<f32>, radius: f32, t_min: f32, t_max: f32) -> vec4<f32> {
    let oc = ro - center;
    let b = dot(oc, rd);
    let c_val = dot(oc, oc) - radius * radius;
    let disc = b * b - c_val;
    if (disc < 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let sq = sqrt(disc);
    var t = -b - sq;
    if (t <= t_min) {
        t = -b + sq;
    }
    if (t <= t_min || t >= t_max) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let n = (ro + rd * t - center) / max(radius, 1e-6);
    return vec4<f32>(n, t);
}

fn intersect_box(ro: vec3<f32>, rd: vec3<f32>, center: vec3<f32>, yaw: f32, he: vec3<f32>, t_min: f32, t_max: f32) -> vec4<f32> {
    let cy = cos(yaw);
    let sy = sin(yaw);
    let lro = rot_y_to_local(ro - center, cy, sy);
    let lrd = rot_y_to_local(rd, cy, sy);

    let sd = vec3<f32>(
        select(lrd.x, 1e-8, abs(lrd.x) < 1e-8),
        select(lrd.y, 1e-8, abs(lrd.y) < 1e-8),
        select(lrd.z, 1e-8, abs(lrd.z) < 1e-8)
    );
    let inv_d = vec3<f32>(1.0) / sd;
    let t0s = (-he - lro) * inv_d;
    let t1s = (he - lro) * inv_d;
    let tmin_v = min(t0s, t1s);
    let tmax_v = max(t0s, t1s);
    let t_enter = max(max(tmin_v.x, tmin_v.y), tmin_v.z);
    let t_exit = min(min(tmax_v.x, tmax_v.y), tmax_v.z);

    if (t_exit < max(t_enter, t_min) || t_enter >= t_max) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }

    var t_hit: f32 = -1.0;
    var ln = vec3<f32>(0.0, 1.0, 0.0);
    if (t_enter > t_min) {
        t_hit = t_enter;
        if (tmin_v.x >= tmin_v.y && tmin_v.x >= tmin_v.z) {
            ln = vec3<f32>(-sign(sd.x), 0.0, 0.0);
        } else if (tmin_v.y >= tmin_v.z) {
            ln = vec3<f32>(0.0, -sign(sd.y), 0.0);
        } else {
            ln = vec3<f32>(0.0, 0.0, -sign(sd.z));
        }
    } else if (t_exit > t_min && t_exit < t_max) {
        t_hit = t_exit;
        if (tmax_v.x <= tmax_v.y && tmax_v.x <= tmax_v.z) {
            ln = vec3<f32>(sign(sd.x), 0.0, 0.0);
        } else if (tmax_v.y <= tmax_v.z) {
            ln = vec3<f32>(0.0, sign(sd.y), 0.0);
        } else {
            ln = vec3<f32>(0.0, 0.0, sign(sd.z));
        }
    } else {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }

    let wn = safe_normalize(rot_y_to_world(ln, cy, sy));
    return vec4<f32>(wn, t_hit);
}

fn prism_plane_normal(idx: i32) -> vec3<f32> {
    if (idx == 0i) { return vec3<f32>(0.0, 0.0, -1.0); }
    if (idx == 1i) { return vec3<f32>(0.8660254, 0.0, 0.5); }
    if (idx == 2i) { return vec3<f32>(-0.8660254, 0.0, 0.5); }
    if (idx == 3i) { return vec3<f32>(0.0, 1.0, 0.0); }
    return vec3<f32>(0.0, -1.0, 0.0);
}

fn prism_plane_dist(idx: i32) -> f32 {
    if (idx < 3i) {
        return 0.5;
    }
    return 1.0;
}

fn intersect_prism(ro: vec3<f32>, rd: vec3<f32>, center: vec3<f32>, yaw: f32, he: vec3<f32>, t_min: f32, t_max: f32) -> vec4<f32> {
    let cy = cos(yaw);
    let sy = sin(yaw);
    let safe_he = max(he, vec3<f32>(1e-4));
    let inv_he = vec3<f32>(1.0) / safe_he;
    let u_ro = rot_y_to_local(ro - center, cy, sy) * inv_he;
    let u_rd = rot_y_to_local(rd, cy, sy) * inv_he;

    var t_enter: f32 = -1e20;
    var t_exit: f32 = 1e20;
    var n_enter = vec3<f32>(0.0, 1.0, 0.0);
    var n_exit = vec3<f32>(0.0, 1.0, 0.0);

    for (var i: i32 = 0i; i < 5i; i = i + 1i) {
        let pn = prism_plane_normal(i);
        let pd = prism_plane_dist(i);
        let denom = dot(pn, u_rd);
        let num = pd - dot(pn, u_ro);
        if (abs(denom) < 1e-8) {
            if (num < 0.0) {
                return vec4<f32>(0.0, 0.0, 0.0, -1.0);
            }
        } else {
            let tp = num / denom;
            if (denom < 0.0) {
                if (tp > t_enter) {
                    t_enter = tp;
                    n_enter = pn;
                }
            } else {
                if (tp < t_exit) {
                    t_exit = tp;
                    n_exit = pn;
                }
            }
        }
    }

    if (t_enter > t_exit) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }

    var t_hit: f32 = -1.0;
    var un = vec3<f32>(0.0, 1.0, 0.0);
    if (t_enter > t_min && t_enter < t_max) {
        t_hit = t_enter;
        un = n_enter;
    } else if (t_exit > t_min && t_exit < t_max) {
        t_hit = t_exit;
        un = n_exit;
    } else {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }

    let ln = safe_normalize(un * inv_he);
    let wn = safe_normalize(rot_y_to_world(ln, cy, sy));
    return vec4<f32>(wn, t_hit);
}

fn intersect_cylinder(ro: vec3<f32>, rd: vec3<f32>, center: vec3<f32>, yaw: f32, radius: f32, hh: f32, t_min: f32, t_max: f32) -> vec4<f32> {
    let cy = cos(yaw);
    let sy = sin(yaw);
    let lro = rot_y_to_local(ro - center, cy, sy);
    let lrd = rot_y_to_local(rd, cy, sy);

    var best_t: f32 = t_max;
    var best_n = vec3<f32>(0.0, 1.0, 0.0);
    var found: bool = false;

    let a = lrd.x * lrd.x + lrd.z * lrd.z;
    let b = lro.x * lrd.x + lro.z * lrd.z;
    let c_val = lro.x * lro.x + lro.z * lro.z - radius * radius;
    if (a > 1e-8) {
        let disc = b * b - a * c_val;
        if (disc >= 0.0) {
            let sq = sqrt(disc);
            let t0 = (-b - sq) / a;
            if (t0 > t_min && t0 < best_t) {
                let y0 = lro.y + t0 * lrd.y;
                if (abs(y0) <= hh) {
                    best_t = t0;
                    best_n = vec3<f32>((lro.x + t0 * lrd.x) / max(radius, 1e-6), 0.0, (lro.z + t0 * lrd.z) / max(radius, 1e-6));
                    found = true;
                }
            }
            let t1 = (-b + sq) / a;
            if (t1 > t_min && t1 < best_t) {
                let y1 = lro.y + t1 * lrd.y;
                if (abs(y1) <= hh) {
                    best_t = t1;
                    best_n = vec3<f32>((lro.x + t1 * lrd.x) / max(radius, 1e-6), 0.0, (lro.z + t1 * lrd.z) / max(radius, 1e-6));
                    found = true;
                }
            }
        }
    }

    if (abs(lrd.y) > 1e-8) {
        let t_top = (hh - lro.y) / lrd.y;
        if (t_top > t_min && t_top < best_t) {
            let px = lro.x + t_top * lrd.x;
            let pz = lro.z + t_top * lrd.z;
            if (px * px + pz * pz <= radius * radius) {
                best_t = t_top;
                best_n = vec3<f32>(0.0, 1.0, 0.0);
                found = true;
            }
        }
        let t_bot = (-hh - lro.y) / lrd.y;
        if (t_bot > t_min && t_bot < best_t) {
            let px = lro.x + t_bot * lrd.x;
            let pz = lro.z + t_bot * lrd.z;
            if (px * px + pz * pz <= radius * radius) {
                best_t = t_bot;
                best_n = vec3<f32>(0.0, -1.0, 0.0);
                found = true;
            }
        }
    }

    if (!found) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    let wn = safe_normalize(rot_y_to_world(best_n, cy, sy));
    return vec4<f32>(wn, best_t);
}

fn intersect_prim(ro: vec3<f32>, rd: vec3<f32>, prim: Prim, t_min: f32, t_max: f32) -> vec4<f32> {
    let ptype = i32(prim.type_mat.x + 0.5);
    if (ptype == 0i) {
        return intersect_sphere(ro, rd, prim.p0.xyz, prim.p0.w, t_min, t_max);
    }
    if (ptype == 1i) {
        return intersect_box(ro, rd, prim.p0.xyz, prim.p0.w, prim.p1.xyz, t_min, t_max);
    }
    if (ptype == 2i) {
        return intersect_prism(ro, rd, prim.p0.xyz, prim.p0.w, prim.p1.xyz, t_min, t_max);
    }
    return intersect_cylinder(ro, rd, prim.p0.xyz, prim.p0.w, prim.p1.x, prim.p1.y, t_min, t_max);
}

fn trace_scene(ro: vec3<f32>, rd: vec3<f32>, prim_count: u32) -> HitInfo {
    var best: HitInfo;
    best.hit = false;
    best.t = T_MAX;
    best.prim_idx = 0u;
    best.front_face = true;
    best.pos = vec3<f32>(0.0);
    best.geom_n = vec3<f32>(0.0, 1.0, 0.0);
    best.shade_n = vec3<f32>(0.0, 1.0, 0.0);

    for (var i: u32 = 0u; i < prim_count; i = i + 1u) {
        let res = intersect_prim(ro, rd, prims[i], T_MIN, best.t);
        if (res.w > T_MIN && res.w < best.t) {
            best.hit = true;
            best.t = res.w;
            best.prim_idx = i;
            best.geom_n = res.xyz;
        }
    }

    if (best.hit) {
        best.pos = ro + rd * best.t;
        best.front_face = dot(rd, best.geom_n) < 0.0;
        best.shade_n = select(-best.geom_n, best.geom_n, best.front_face);
    }
    return best;
}

// Shadow ray returning RGB visibility (0 = opaque occluded, tinted/0 for glass)
fn trace_shadow_vis(ro: vec3<f32>, rd: vec3<f32>, max_t: f32, prim_count: u32, ignore_idx: i32, allow_glass_trans: bool) -> vec3<f32> {
    var vis = vec3<f32>(1.0);
    for (var i: u32 = 0u; i < prim_count; i = i + 1u) {
        if (i32(i) == ignore_idx) {
            continue;
        }
        let prim = prims[i];
        let mtype = i32(prim.type_mat.y + 0.5);
        // Emissive emitters do not self-shadow lights
        if (mtype == 4i) {
            continue;
        }
        let res = intersect_prim(ro, rd, prim, T_MIN, max_t);
        if (res.w > T_MIN && res.w < max_t) {
            if (mtype == 2i && allow_glass_trans) {
                let tint = exp(-glass_sigma_a(prim) * 0.8);
                vis = vis * tint * 0.35;
            } else {
                return vec3<f32>(0.0);
            }
        }
    }
    return vis;
}

fn trace_opaque_occluded(ro: vec3<f32>, rd: vec3<f32>, max_t: f32, prim_count: u32, skip_glass: bool) -> bool {
    for (var i: u32 = 0u; i < prim_count; i = i + 1u) {
        let prim = prims[i];
        let mtype = i32(prim.type_mat.y + 0.5);
        if (mtype == 4i) {
            continue;
        }
        if (skip_glass && mtype == 2i) {
            continue;
        }
        let res = intersect_prim(ro, rd, prim, T_MIN, max_t);
        if (res.w > T_MIN && res.w < max_t) {
            return true;
        }
    }
    return false;
}

// ---- Spotlight, Fog Transmittance & Sky ----

fn eval_spot_cone(from_light_dir: vec3<f32>) -> f32 {
    let cos_outer = u.light_dir.w;
    if (cos_outer <= -0.999) {
        return 1.0;
    }
    let cos_inner = max(u.light_col.w, cos_outer + 1e-4);
    let c = dot(from_light_dir, safe_normalize(u.light_dir.xyz));
    return smooth_range(cos_outer, cos_inner, c);
}

fn fog_transmittance(p0: vec3<f32>, rd: vec3<f32>, dist: f32) -> f32 {
    let sigma_t = u.fog_params.x;
    if (sigma_t <= 0.0001) {
        return 1.0;
    }
    let seg = intersect_aabb(p0, rd, u.fog_min.xyz, u.fog_max.xyz);
    let t0 = max(seg.x, 0.0);
    let t1 = min(seg.y, min(dist, max(u.fog_params.z, 0.1)));
    if (t1 <= t0) {
        return 1.0;
    }
    return exp(-sigma_t * (t1 - t0));
}

fn eval_sky(rd: vec3<f32>, include_sun_disc: bool) -> vec3<f32> {
    if (u.pt_cfg.w == 0u) {
        let up_t = clamp(rd.y, 0.0, 1.0);
        let grad = mix(u.sky_horizon.rgb, u.sky_zenith.rgb, pow(up_t, 0.7));
        let ground_fade = select(0.35, 1.0, rd.y >= 0.0);
        return grad * ground_fade;
    }

    // Physical Rayleigh + Mie sunset/daylight sky
    let sun_d = safe_normalize(u.sun_dir.xyz);
    let sun_int = u.sun_dir.w;
    let elev = clamp(rd.y, 0.0, 1.0);
    let horizon_factor = pow(1.0 - elev, 3.2);
    var sky = mix(u.sky_zenith.rgb, u.sky_horizon.rgb, horizon_factor);

    let sun_cos = max(dot(rd, sun_d), 0.0);
    let mie_broad = pow(sun_cos, 10.0) * 0.35;
    let mie_tight = pow(sun_cos, 96.0) * 1.4;
    sky = sky + u.sun_color.rgb * (mie_broad + mie_tight) * max(sun_int * 0.25, 0.15);

    if (include_sun_disc && sun_int > 1e-4 && sun_cos > 0.9992) {
        sky = sky + u.sun_color.rgb * sun_int * 6.0;
    }

    if (rd.y < 0.0) {
        let down_t = clamp(-rd.y * 4.0, 0.0, 1.0);
        sky = mix(u.sky_horizon.rgb * 0.45, u.sky_horizon.rgb * 0.12, down_t);
    }
    return sky;
}

// ---- Exact Snell Refraction Helper ----

fn snell_refract(v_in: vec3<f32>, n_face: vec3<f32>, eta: f32) -> vec4<f32> {
    // Returns vec4(refracted_dir, valid_flag: 1.0 or 0.0 for TIR)
    let cos_i = clamp(dot(-v_in, n_face), 0.0, 1.0);
    let sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i);
    if (sin2_t >= 1.0) {
        return vec4<f32>(reflect(v_in, n_face), 0.0);
    }
    let dir_t = safe_normalize(eta * v_in + (eta * cos_i - sqrt(max(0.0, 1.0 - sin2_t))) * n_face);
    return vec4<f32>(dir_t, 1.0);
}

// ---- Focused Glass-Caustic NEE (Volumetric Beams & Diffuse Floor Caustics) ----

fn eval_sphere_caustic_light(
    p: vec3<f32>,
    prim: Prim,
    l_axis: vec3<f32>,
    l_radiance: vec3<f32>,
    l_origin: vec3<f32>,
    is_directional: bool,
    is_volumetric: bool,
    surf_n: vec3<f32>,
    view_dir: vec3<f32>,
    prim_count: u32
) -> vec3<f32> {
    let center = prim.p0.xyz;
    let radius = max(prim.p0.w, 0.02);
    let rel = p - center;
    let dist_c = length(rel);
    if (dist_c <= radius * 0.98) {
        return vec3<f32>(0.0);
    }

    let z = dot(rel, l_axis);
    if (z <= radius * 0.15) {
        return vec3<f32>(0.0);
    }

    let r_vec = rel - l_axis * z;
    let rho = length(r_vec);
    // Quick bounding cone reject
    if (rho > radius * 2.8 + z * 0.95) {
        return vec3<f32>(0.0);
    }

    // Check opaque occlusion from exit surface of sphere to p
    let exit_pt = center + l_axis * min(radius * 0.96, z * 0.7);
    let to_exit = exit_pt - p;
    let d_exit = length(to_exit);
    if (d_exit > 0.02) {
        if (trace_opaque_occluded(p, to_exit / d_exit, d_exit - 0.01, prim_count, true)) {
            return vec3<f32>(0.0);
        }
    }

    // Check opaque occlusion from entry side of sphere to light
    let entry_pt = center - l_axis * (radius * 1.03);
    if (is_directional) {
        if (trace_opaque_occluded(entry_pt, -l_axis, T_MAX, prim_count, true)) {
            return vec3<f32>(0.0);
        }
    } else {
        let to_l = l_origin - entry_pt;
        let dl = length(to_l);
        if (dl > 0.02 && trace_opaque_occluded(entry_pt, to_l / dl, dl - 0.02, prim_count, true)) {
            return vec3<f32>(0.0);
        }
    }

    let base_ior = effective_ior(prim);
    let disp = effective_disp(prim);
    let abs_trans = exp(-glass_sigma_a(prim) * (radius * 1.45));
    let f0 = dielectric_f0(base_ior);
    let fres_trans = (1.0 - f0) * (1.0 - f0);

    // Direction of refracted caustic beam arriving at p
    let f_mid = base_ior * radius / max(2.0 * (base_ior - 1.0), 0.08);
    let focus_pt = center + l_axis * f_mid;
    let beam_dir = safe_normalize(select(focus_pt - p, p - focus_pt, z >= f_mid));
    let beam_in = safe_normalize(mix(l_axis, beam_dir, 0.35));

    var geom_factor: f32 = 1.0;
    if (is_volumetric) {
        let cos_sc = dot(view_dir, beam_in);
        geom_factor = dual_lobe_phase(cos_sc, clamp(u.fog_params.y, -0.92, 0.92)) * 2.8;
    } else {
        let ndotl = max(dot(surf_n, -beam_in), 0.0);
        if (ndotl <= 1e-4) {
            return vec3<f32>(0.0);
        }
        geom_factor = ndotl * INV_PI * 1.65;
    }

    // Fog transmittance along beam
    var fog_t: f32 = 1.0;
    if (!is_directional) {
        let to_l_all = l_origin - p;
        let dl_all = length(to_l_all);
        fog_t = fog_transmittance(p, to_l_all / max(dl_all, 1e-5), dl_all);
    } else {
        fog_t = fog_transmittance(p, -l_axis, max(u.fog_params.z, 0.1));
    }

    var spec_sum = vec3<f32>(0.0);
    for (var b: i32 = 0i; b < 5i; b = b + 1i) {
        let s_off = (f32(b) - 2.0) * 0.5; // -1.0 .. +1.0
        let n_b = clamp(base_ior + s_off * 0.085 * disp, 1.04, 2.65);
        let f_b = n_b * radius / max(2.0 * (n_b - 1.0), 0.08);
        let w_min = radius * 0.068;
        let conv = abs(1.0 - z / f_b);
        let w_z = max(w_min, radius * conv * 0.72 + 0.032 * radius * (z / max(f_b, 0.1)));
        let u_r = rho / max(w_z, 1e-4);
        if (u_r < 2.6) {
            let core = exp(-u_r * u_r * 2.35);
            // Spherical-aberration caustic envelope ring
            let ring_d = u_r - 0.76;
            let ring = 0.42 * exp(-ring_d * ring_d * 14.0);
            let axial_fade = smooth_range(radius * 0.15, radius * 0.92, z);
            let focus_gain = clamp((radius * radius) / (w_z * w_z + 0.018 * radius * radius), 0.35, 16.0);
            let intensity = (core + ring) * axial_fade * focus_gain;
            spec_sum = spec_sum + spectrum_rgb(b) * intensity;
        }
    }

    return l_radiance * spec_sum * abs_trans * fres_trans * geom_factor * fog_t;
}

fn eval_prism_caustic_light(
    p: vec3<f32>,
    prim: Prim,
    l_axis: vec3<f32>,
    l_radiance: vec3<f32>,
    l_origin: vec3<f32>,
    is_directional: bool,
    is_volumetric: bool,
    surf_n: vec3<f32>,
    view_dir: vec3<f32>,
    prim_count: u32
) -> vec3<f32> {
    let center = prim.p0.xyz;
    let yaw = prim.p0.w;
    let he = max(prim.p1.xyz, vec3<f32>(0.02));
    let cy = cos(yaw);
    let sy = sin(yaw);

    // Quick vertical slab check (prism refracts primarily in XZ plane)
    let rel_w = p - center;
    let beam_r = max(he.x, he.z) * 0.55;
    if (length(rel_w) < beam_r * 0.55) {
        return vec3<f32>(0.0);
    }

    let l_in = safe_normalize(rot_y_to_local(l_axis, cy, sy));

    // Find entry lateral face (0..2) most facing incoming light
    var entry_idx: i32 = 0i;
    var min_dot: f32 = 1e9;
    for (var fi: i32 = 0i; fi < 3i; fi = fi + 1i) {
        let fn_i = safe_normalize(prism_plane_normal(fi) / he);
        let d_i = dot(l_in, fn_i);
        if (d_i < min_dot) {
            min_dot = d_i;
            entry_idx = fi;
        }
    }
    if (min_dot >= -0.05) {
        return vec3<f32>(0.0);
    }
    let n_entry_l = safe_normalize(prism_plane_normal(entry_idx) / he);

    // Opaque shadow checks from light to prism entry & prism center to p
    let entry_w = center + rot_y_to_world(n_entry_l * (beam_r * 1.15), cy, sy);
    if (is_directional) {
        if (trace_opaque_occluded(entry_w, -l_axis, T_MAX, prim_count, true)) {
            return vec3<f32>(0.0);
        }
    } else {
        let to_l = l_origin - entry_w;
        let dl = length(to_l);
        if (dl > 0.02 && trace_opaque_occluded(entry_w, to_l / dl, dl - 0.02, prim_count, true)) {
            return vec3<f32>(0.0);
        }
    }
    let to_c = center - p;
    let dc = length(to_c);
    if (dc > beam_r * 1.2) {
        if (trace_opaque_occluded(p, to_c / dc, dc - beam_r * 0.9, prim_count, true)) {
            return vec3<f32>(0.0);
        }
    }

    let base_ior = effective_ior(prim);
    let disp = effective_disp(prim);
    let abs_trans = exp(-glass_sigma_a(prim) * (beam_r * 1.2));
    let f0 = dielectric_f0(base_ior);
    let fres_trans = (1.0 - f0) * (1.0 - f0);

    var fog_t: f32 = 1.0;
    if (!is_directional) {
        let to_l_all = l_origin - p;
        let dl_all = length(to_l_all);
        fog_t = fog_transmittance(p, to_l_all / max(dl_all, 1e-5), dl_all);
    } else {
        fog_t = fog_transmittance(p, -l_axis, max(u.fog_params.z, 0.1));
    }

    var spec_sum = vec3<f32>(0.0);
    for (var b: i32 = 0i; b < 5i; b = b + 1i) {
        let s_off = (f32(b) - 2.0) * 0.5; // -1..+1
        let n_b = clamp(base_ior + s_off * 0.095 * disp, 1.04, 2.65);

        // Refract into prism
        let r1 = snell_refract(l_in, n_entry_l, 1.0 / n_b);
        if (r1.w < 0.5) {
            continue;
        }
        let l_mid = r1.xyz;

        // Choose exit lateral face with largest positive dot(l_mid, face_n)
        var exit_idx: i32 = (entry_idx + 1i) % 3i;
        var max_dot: f32 = -1e9;
        for (var fj: i32 = 0i; fj < 3i; fj = fj + 1i) {
            if (fj == entry_idx) {
                continue;
            }
            let fn_j = safe_normalize(prism_plane_normal(fj) / he);
            let dj = dot(l_mid, fn_j);
            if (dj > max_dot) {
                max_dot = dj;
                exit_idx = fj;
            }
        }
        let n_exit_l = safe_normalize(prism_plane_normal(exit_idx) / he);

        // Refract out of prism (flip normal to oppose l_mid)
        let r2 = snell_refract(l_mid, -n_exit_l, n_b);
        if (r2.w < 0.5) {
            continue;
        }
        let l_out = r2.xyz;
        let w_out = safe_normalize(rot_y_to_world(l_out, cy, sy));

        // Project p relative to prism exit origin along w_out
        let exit_o = center + rot_y_to_world(n_exit_l * (beam_r * 0.55), cy, sy);
        let d_p = p - exit_o;
        let z_b = dot(d_p, w_out);
        if (z_b <= 0.02) {
            continue;
        }

        let perp = d_p - w_out * z_b;
        let perp_l = rot_y_to_local(perp, cy, sy);
        // Horizontal spread grows gently with z_b; vertical constrained by prism height
        let w_horiz = max(beam_r * 0.24, beam_r * 0.18 + z_b * 0.032);
        let w_vert = max(he.y * 0.82, 0.08);
        let perp_xz = length(vec2<f32>(perp_l.x, perp_l.z));
        let u_h = perp_xz / w_horiz;
        let u_v = abs(perp_l.y) / w_vert;

        if (u_h < 2.6 && u_v < 1.35) {
            let prof_h = exp(-u_h * u_h * 2.6);
            let prof_v = 1.0 - smooth_range(0.72, 1.25, u_v);
            let z_fade = smooth_range(0.02, 0.28, z_b) / (1.0 + z_b * 0.18);
            var g_fac: f32 = 1.0;
            if (is_volumetric) {
                g_fac = dual_lobe_phase(dot(view_dir, w_out), clamp(u.fog_params.y, -0.92, 0.92)) * 3.4;
            } else {
                let ndotl = max(dot(surf_n, -w_out), 0.0);
                g_fac = ndotl * INV_PI * 2.4;
            }
            spec_sum = spec_sum + spectrum_rgb(b) * (prof_h * prof_v * z_fade * g_fac * 4.5);
        }
    }

    return l_radiance * spec_sum * abs_trans * fres_trans * fog_t;
}

fn eval_focused_caustics(
    p: vec3<f32>,
    is_volumetric: bool,
    surf_n: vec3<f32>,
    view_dir: vec3<f32>,
    prim_count: u32
) -> vec3<f32> {
    let boost = max(u.sky_horizon.w, 0.0);
    if (boost <= 1e-4) {
        return vec3<f32>(0.0);
    }

    let has_spot = (u.light_col.r + u.light_col.g + u.light_col.b) > 1e-4;
    let has_sun = u.sun_dir.w > 1e-4;
    if (!has_spot && !has_sun) {
        return vec3<f32>(0.0);
    }

    var total = vec3<f32>(0.0);
    for (var i: u32 = 0u; i < prim_count; i = i + 1u) {
        let prim = prims[i];
        if (prim.type_mat.z < 0.5) {
            continue;
        }
        let ptype = i32(prim.type_mat.x + 0.5);
        let center = prim.p0.xyz;

        // 1) Spotlight -> Glass Caustic
        if (has_spot) {
            let from_l = center - u.light_pos.xyz;
            let dist_l = length(from_l);
            if (dist_l > 0.05) {
                let l_axis = from_l / dist_l;
                let cone = eval_spot_cone(l_axis);
                if (cone > 1e-4) {
                    let p_dist = length(p - u.light_pos.xyz);
                    let atten = cone / max(p_dist * p_dist, 0.12);
                    let l_rad = u.light_col.rgb * atten;
                    if (ptype == 0i) {
                        total = total + eval_sphere_caustic_light(
                            p, prim, l_axis, l_rad, u.light_pos.xyz, false,
                            is_volumetric, surf_n, view_dir, prim_count
                        );
                    } else if (ptype == 2i) {
                        total = total + eval_prism_caustic_light(
                            p, prim, l_axis, l_rad, u.light_pos.xyz, false,
                            is_volumetric, surf_n, view_dir, prim_count
                        );
                    } else {
                        // Cylinder or Glass Box lens approximation
                        var proxy = prim;
                        let r_eq = select(max(prim.p1.x, prim.p1.z), prim.p1.x, ptype == 3i);
                        proxy.p0 = vec4<f32>(center, r_eq);
                        total = total + eval_sphere_caustic_light(
                            p, proxy, l_axis, l_rad, u.light_pos.xyz, false,
                            is_volumetric, surf_n, view_dir, prim_count
                        );
                    }
                }
            }
        }

        // 2) Sun -> Glass Caustic
        if (has_sun) {
            let l_axis = -safe_normalize(u.sun_dir.xyz);
            let l_rad = u.sun_color.rgb * u.sun_dir.w;
            if (ptype == 0i) {
                total = total + eval_sphere_caustic_light(
                    p, prim, l_axis, l_rad, vec3<f32>(0.0), true,
                    is_volumetric, surf_n, view_dir, prim_count
                );
            } else if (ptype == 2i) {
                total = total + eval_prism_caustic_light(
                    p, prim, l_axis, l_rad, vec3<f32>(0.0), true,
                    is_volumetric, surf_n, view_dir, prim_count
                );
            }
        }
    }
    return total * boost;
}

// ---- Volumetric Point Direct Light NEE ----

fn eval_volumetric_nee(
    p_scat: vec3<f32>,
    view_dir: vec3<f32>,
    prim_count: u32,
    rng: ptr<function, u32>
) -> vec3<f32> {
    var rad = vec3<f32>(0.0);
    let fog_g = clamp(u.fog_params.y, -0.92, 0.92);

    // 1) Spotlight direct scatter
    if ((u.light_col.r + u.light_col.g + u.light_col.b) > 1e-4) {
        var l_pt = u.light_pos.xyz;
        if (u.light_pos.w > 1e-4) {
            let dk = sample_concentric_disk(rand01(rng), rand01(rng)) * u.light_pos.w;
            let lb = build_onb(safe_normalize(u.light_dir.xyz));
            l_pt = l_pt + lb * vec3<f32>(dk.x, dk.y, 0.0);
        }
        let to_l = l_pt - p_scat;
        let dist = length(to_l);
        if (dist > 0.02) {
            let l_dir = to_l / dist;
            let cone = eval_spot_cone(-l_dir);
            if (cone > 1e-4) {
                let vis = trace_shadow_vis(p_scat, l_dir, dist - 0.01, prim_count, -1i, false);
                if (vis.x + vis.y + vis.z > 1e-4) {
                    let tr = fog_transmittance(p_scat, l_dir, dist);
                    let ph = dual_lobe_phase(dot(view_dir, -l_dir), fog_g);
                    let atten = cone / max(dist * dist, 0.12);
                    rad = rad + u.light_col.rgb * vis * (atten * tr * ph);
                }
            }
        }
    }

    // 2) Sun direct scatter
    if (u.sun_dir.w > 1e-4) {
        let sun_d = safe_normalize(u.sun_dir.xyz);
        let vis = trace_shadow_vis(p_scat, sun_d, T_MAX, prim_count, -1i, false);
        if (vis.x + vis.y + vis.z > 1e-4) {
            let tr = fog_transmittance(p_scat, sun_d, max(u.fog_params.z, 0.1));
            let ph = dual_lobe_phase(dot(view_dir, -sun_d), fog_g);
            rad = rad + u.sun_color.rgb * u.sun_dir.w * vis * (tr * ph);
        }
    }

    // 3) Focused volumetric glass caustic beams
    rad = rad + eval_focused_caustics(p_scat, true, vec3<f32>(0.0, 1.0, 0.0), view_dir, prim_count);

    return rad;
}

// ---- Surface Direct Light NEE ----

fn eval_surface_brdf_nee(
    p: vec3<f32>,
    n: vec3<f32>,
    v_dir: vec3<f32>,
    l_dir: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    mtype: i32,
    ior: f32
) -> vec3<f32> {
    let ndotl = max(dot(n, l_dir), 0.0);
    if (ndotl <= 1e-5) {
        return vec3<f32>(0.0);
    }
    let ndotv = max(dot(n, v_dir), 1e-4);

    if (mtype == 0i) {
        return albedo * (ndotl * INV_PI);
    }

    let h = safe_normalize(v_dir + l_dir);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v_dir, h), 0.0);

    if (mtype == 1i) {
        let alpha = max(rough * rough, 0.002);
        let d_val = ggx_d(ndoth, alpha);
        let g_val = smith_g1(ndotv, alpha) * smith_g1(ndotl, alpha);
        let f_val = fresnel_schlick_vec(vdoth, albedo);
        let spec = (d_val * g_val) * f_val / max(4.0 * ndotv * ndotl, 1e-4);
        return min(spec * ndotl, vec3<f32>(16.0));
    }

    if (mtype == 3i) {
        // Clearcoat: dielectric coat (F0=0.04) over diffuse base
        let coat_r = max(0.025, rough * 0.25);
        let coat_a = coat_r * coat_r;
        let d_c = ggx_d(ndoth, coat_a);
        let g_c = smith_g1(ndotv, coat_a) * smith_g1(ndotl, coat_a);
        let f_c = fresnel_schlick_scalar(vdoth, 0.04);
        let spec = vec3<f32>(min((d_c * g_c * f_c) / max(4.0 * ndotv * ndotl, 1e-4), 16.0));
        let diff = albedo * ((1.0 - f_c) * INV_PI);
        return (spec + diff) * ndotl;
    }

    // Dielectric glass subtle front specular glint
    let f0 = dielectric_f0(ior);
    let alpha = max(rough * rough, 0.004);
    let d_g = ggx_d(ndoth, alpha);
    let g_g = smith_g1(ndotv, alpha) * smith_g1(ndotl, alpha);
    let f_g = fresnel_schlick_scalar(vdoth, f0);
    let spec_g = min((d_g * g_g * f_g) / max(4.0 * ndotv * ndotl, 1e-4), 12.0);
    return vec3<f32>(spec_g * ndotl);
}

fn eval_surface_nee(
    p: vec3<f32>,
    n: vec3<f32>,
    v_dir: vec3<f32>,
    albedo: vec3<f32>,
    rough: f32,
    mtype: i32,
    ior: f32,
    prim_count: u32,
    rng: ptr<function, u32>
) -> vec3<f32> {
    var direct = vec3<f32>(0.0);
    let orig = p + n * 0.0015;

    // 1) Spotlight / Area Light NEE
    if ((u.light_col.r + u.light_col.g + u.light_col.b) > 1e-4) {
        var l_pt = u.light_pos.xyz;
        if (u.light_pos.w > 1e-4) {
            let dk = sample_concentric_disk(rand01(rng), rand01(rng)) * u.light_pos.w;
            let lb = build_onb(safe_normalize(u.light_dir.xyz));
            l_pt = l_pt + lb * vec3<f32>(dk.x, dk.y, 0.0);
        }
        let to_l = l_pt - orig;
        let dist = length(to_l);
        if (dist > 0.02) {
            let l_dir = to_l / dist;
            let cone = eval_spot_cone(-l_dir);
            if (cone > 1e-4 && dot(n, l_dir) > 0.0) {
                let vis = trace_shadow_vis(orig, l_dir, dist - 0.01, prim_count, -1i, false);
                if (vis.x + vis.y + vis.z > 1e-4) {
                    let tr = fog_transmittance(orig, l_dir, dist);
                    let atten = cone / max(dist * dist, 0.12);
                    let brdf = eval_surface_brdf_nee(p, n, v_dir, l_dir, albedo, rough, mtype, ior);
                    direct = direct + u.light_col.rgb * vis * brdf * (atten * tr);
                }
            }
        }
    }

    // 2) Directional Sun NEE (with slight angular disc jitter)
    if (u.sun_dir.w > 1e-4) {
        let base_sun = safe_normalize(u.sun_dir.xyz);
        let sb = build_onb(base_sun);
        let sj = sample_concentric_disk(rand01(rng), rand01(rng)) * 0.014;
        let sun_d = safe_normalize(base_sun + sb * vec3<f32>(sj.x, sj.y, 0.0));
        if (dot(n, sun_d) > 0.0) {
            let vis = trace_shadow_vis(orig, sun_d, T_MAX, prim_count, -1i, false);
            if (vis.x + vis.y + vis.z > 1e-4) {
                let tr = fog_transmittance(orig, sun_d, max(u.fog_params.z, 0.1));
                let brdf = eval_surface_brdf_nee(p, n, v_dir, sun_d, albedo, rough, mtype, ior);
                direct = direct + u.sun_color.rgb * u.sun_dir.w * vis * brdf * tr;
            }
        }
    }

    // 3) Emissive Primitives NEE (reservoir-like uniform pick among emissive prims)
    var em_count: u32 = 0u;
    var chosen_em: u32 = 0u;
    for (var i: u32 = 0u; i < prim_count; i = i + 1u) {
        let pm = i32(prims[i].type_mat.y + 0.5);
        if (pm == 4i) {
            em_count = em_count + 1u;
            if (rand01(rng) * f32(em_count) < 1.0) {
                chosen_em = i;
            }
        }
    }
    if (em_count > 0u) {
        let ep = prims[chosen_em];
        let e_type = i32(ep.type_mat.x + 0.5);
        var e_pt = ep.p0.xyz;
        var e_area: f32 = 1.0;
        if (e_type == 0i) {
            let r = max(ep.p0.w, 0.05);
            let sdir = sample_cosine_hemisphere(safe_normalize(orig - e_pt), rand01(rng), rand01(rng));
            e_pt = e_pt + sdir * r;
            e_area = 2.0 * PI * r * r;
        } else if (e_type == 1i) {
            let he = ep.p1.xyz;
            let cy = cos(ep.p0.w);
            let sy = sin(ep.p0.w);
            let jx = (rand01(rng) * 2.0 - 1.0) * he.x;
            let jz = (rand01(rng) * 2.0 - 1.0) * he.z;
            e_pt = e_pt + rot_y_to_world(vec3<f32>(jx, -he.y - 0.002, jz), cy, sy);
            e_area = 4.0 * max(he.x * he.z, 0.01);
        }
        let to_e = e_pt - orig;
        let dist_e = length(to_e);
        if (dist_e > 0.02) {
            let l_e = to_e / dist_e;
            if (dot(n, l_e) > 0.0) {
                let vis = trace_shadow_vis(orig, l_e, dist_e - 0.02, prim_count, i32(chosen_em), false);
                if (vis.x + vis.y + vis.z > 1e-4) {
                    let tr = fog_transmittance(orig, l_e, dist_e);
                    let brdf = eval_surface_brdf_nee(p, n, v_dir, l_e, albedo, rough, mtype, ior);
                    let g_term = min(e_area / max(dist_e * dist_e, 0.15), 4.0);
                    direct = direct + ep.emissive_disp.rgb * vis * brdf * (g_term * tr * f32(em_count) * 0.35);
                }
            }
        }
    }

    // 4) Focused Glass Caustics on Diffuse & Clearcoat Surfaces
    if (mtype == 0i || mtype == 3i) {
        let caust = eval_focused_caustics(p, false, n, -v_dir, prim_count);
        direct = direct + caust * albedo;
    }

    return direct;
}

// ---- Main Path-Tracing Compute Entry Point ----

@compute @workgroup_size(8, 8, 1)
fn cs_pathtrace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let width = u.dims_frame.x;
    let height = u.dims_frame.y;
    if (gid.x >= width || gid.y >= height) {
        return;
    }

    let idx = gid.y * width + gid.x;
    let prim_count = min(u.pt_cfg.z, arrayLength(&prims));
    let max_bounces = min(max(u.pt_cfg.x, 1u), 16u);
    let spp = min(max(u.pt_cfg.y, 1u), 16u);
    let frame_idx = u.dims_frame.z;
    let sample_base = u.dims_frame.w;

    var rad_sum = vec3<f32>(0.0);
    var first_norm = vec3<f32>(0.0, 0.0, 0.0);
    var first_depth: f32 = 1e4;
    var first_albedo = vec3<f32>(0.0, 0.0, 0.0);
    var first_rough: f32 = 1.0;

    let inv_w = 1.0 / f32(width);
    let inv_h = 1.0 / f32(height);
    let tan_hfov = u.cam_right.w;
    let aspect = u.cam_up.w;
    let aperture = u.cam_pos.w;
    let focus_dist = max(u.cam_fwd.w, 0.1);
    let fog_density = u.fog_params.x;
    let fog_g = clamp(u.fog_params.y, -0.92, 0.92);
    let fog_max_dist = max(u.fog_params.z, 0.1);

    for (var s: u32 = 0u; s < spp; s = s + 1u) {
        var rng = pcg_hash(
            pcg_hash(gid.x * 1973u + gid.y * 9277u + 131u) ^
            pcg_hash((sample_base + s) * 26699u + frame_idx * 7919u + 911u)
        );

        let jx = rand01(&rng);
        let jy = rand01(&rng);
        let u_ndc = ((f32(gid.x) + jx) * inv_w) * 2.0 - 1.0;
        let v_ndc = 1.0 - ((f32(gid.y) + jy) * inv_h) * 2.0;

        var ro = u.cam_pos.xyz;
        var rd = safe_normalize(
            u.cam_fwd.xyz +
            u.cam_right.xyz * (u_ndc * aspect * tan_hfov) +
            u.cam_up.xyz * (v_ndc * tan_hfov)
        );

        // Thin-lens Depth of Field (Shirley-Chiu concentric disk)
        if (aperture > 1e-4) {
            let focus_pt = ro + rd * focus_dist;
            let lens_uv = sample_concentric_disk(rand01(&rng), rand01(&rng)) * aperture;
            ro = ro + u.cam_right.xyz * lens_uv.x + u.cam_up.xyz * lens_uv.y;
            rd = safe_normalize(focus_pt - ro);
        }

        var throughput = vec3<f32>(1.0);
        var rad = vec3<f32>(0.0);
        var hero_ch: i32 = -1i;
        var specular_bounce: bool = true;

        for (var bounce: u32 = 0u; bounce < max_bounces; bounce = bounce + 1u) {
            let hit = trace_scene(ro, rd, prim_count);
            let max_seg_t = select(fog_max_dist, min(hit.t, fog_max_dist), hit.hit);

            // ---- Volumetric Participating Media ----
            if (fog_density > 0.0001) {
                let fbox = intersect_aabb(ro, rd, u.fog_min.xyz, u.fog_max.xyz);
                let seg_a = max(fbox.x, 0.0);
                let seg_b = min(fbox.y, max_seg_t);
                if (seg_b > seg_a + 1e-4) {
                    let seg_len = seg_b - seg_a;
                    if (bounce == 0u) {
                        // Variance-reduced 2-strata truncated exponential single-scattering on primary ray
                        let p_scat_prob = 1.0 - exp(-fog_density * seg_len);
                        if (p_scat_prob > 1e-5) {
                            let xi0 = 0.5 * rand01(&rng);
                            let xi1 = 0.5 + 0.5 * rand01(&rng);
                            let t_s0 = -log(max(1.0 - xi0 * p_scat_prob, 1e-6)) / fog_density;
                            let t_s1 = -log(max(1.0 - xi1 * p_scat_prob, 1e-6)) / fog_density;
                            let p0 = ro + rd * (seg_a + t_s0);
                            let p1 = ro + rd * (seg_a + t_s1);
                            let vol_in = 0.5 * (
                                eval_volumetric_nee(p0, rd, prim_count, &rng) +
                                eval_volumetric_nee(p1, rd, prim_count, &rng)
                            );
                            rad = rad + throughput * u.fog_color.rgb * (p_scat_prob * vol_in);
                            throughput = throughput * (1.0 - p_scat_prob);
                        }
                    } else {
                        // Unbiased free-flight random walk for multi-bounce volumetric scattering
                        let t_free = -log(max(1.0 - rand01(&rng), 1e-6)) / fog_density;
                        if (t_free < seg_len) {
                            let p_scat = ro + rd * (seg_a + t_free);
                            throughput = throughput * u.fog_color.rgb;
                            rad = rad + throughput * eval_volumetric_nee(p_scat, rd, prim_count, &rng);
                            ro = p_scat;
                            rd = sample_hg(rd, fog_g, rand01(&rng), rand01(&rng));
                            specular_bounce = false;
                            continue;
                        }
                    }
                }
            }

            // ---- Sky Miss ----
            if (!hit.hit) {
                rad = rad + throughput * eval_sky(rd, specular_bounce);
                if (bounce == 0u && s == 0u) {
                    first_norm = vec3<f32>(0.0);
                    first_depth = 1e4;
                    first_albedo = vec3<f32>(0.0);
                    first_rough = 1.0;
                }
                break;
            }

            let prim = prims[hit.prim_idx];
            let mtype = i32(prim.type_mat.y + 0.5);
            let albedo = prim.albedo_rough.rgb;
            let rough = clamp(prim.albedo_rough.w, 0.01, 1.0);
            let ior = effective_ior(prim);

            if (bounce == 0u && s == 0u) {
                first_norm = hit.shade_n;
                first_depth = hit.t;
                first_albedo = select(albedo, prim.emissive_disp.rgb, mtype == 4i);
                first_rough = rough;
            }

            // ---- Material 4: Emissive ----
            if (mtype == 4i) {
                let em_scale = select(0.65, 1.0, specular_bounce || bounce == 0u);
                rad = rad + throughput * prim.emissive_disp.rgb * em_scale;
                break;
            }

            let v_dir = -rd;

            // ---- Material 0: Diffuse ----
            if (mtype == 0i) {
                rad = rad + throughput * eval_surface_nee(
                    hit.pos, hit.shade_n, v_dir, albedo, rough, 0i, ior, prim_count, &rng
                );
                throughput = throughput * albedo;
                ro = hit.pos + hit.shade_n * 0.0015;
                rd = sample_cosine_hemisphere(hit.shade_n, rand01(&rng), rand01(&rng));
                specular_bounce = false;
            }
            // ---- Material 1: GGX Metal ----
            else if (mtype == 1i) {
                rad = rad + throughput * eval_surface_nee(
                    hit.pos, hit.shade_n, v_dir, albedo, rough, 1i, ior, prim_count, &rng
                );
                let alpha = max(rough * rough, 0.002);
                let h = sample_ggx_half(hit.shade_n, alpha, rand01(&rng), rand01(&rng));
                let l_dir = safe_normalize(reflect(rd, h));
                let ndotl = dot(hit.shade_n, l_dir);
                if (ndotl <= 1e-4) {
                    break;
                }
                let ndotv = max(dot(hit.shade_n, v_dir), 1e-4);
                let ndoth = max(dot(hit.shade_n, h), 1e-4);
                let vdoth = max(dot(v_dir, h), 1e-4);
                let g_val = smith_g1(ndotv, alpha) * smith_g1(ndotl, alpha);
                let f_val = fresnel_schlick_vec(vdoth, albedo);
                let w_ggx = min((g_val * vdoth) / max(ndotv * ndoth, 1e-4), 4.0);
                throughput = throughput * f_val * w_ggx;
                ro = hit.pos + hit.shade_n * 0.0015;
                rd = l_dir;
                specular_bounce = rough < 0.2;
            }
            // ---- Material 2: Dielectric Glass / Crystal + Cauchy RGB Dispersion ----
            else if (mtype == 2i) {
                // Beer-Lambert absorption through interior when exiting
                if (!hit.front_face) {
                    throughput = throughput * exp(-glass_sigma_a(prim) * hit.t);
                }

                // Hero-wavelength Cauchy RGB dispersion split
                let disp = effective_disp(prim);
                if (disp > 0.01 && hero_ch < 0i) {
                    let pick = min(i32(rand01(&rng) * 3.0), 2i);
                    hero_ch = pick;
                    if (pick == 0i) {
                        throughput = throughput * vec3<f32>(3.0, 0.0, 0.0);
                    } else if (pick == 1i) {
                        throughput = throughput * vec3<f32>(0.0, 3.0, 0.0);
                    } else {
                        throughput = throughput * vec3<f32>(0.0, 0.0, 3.0);
                    }
                }

                var ior_ch = ior;
                if (hero_ch >= 0i && disp > 0.01) {
                    ior_ch = clamp(ior + (f32(hero_ch) - 1.0) * 0.065 * disp, 1.02, 2.65);
                }

                // Subtle front-face specular glint from direct lights
                if (hit.front_face) {
                    rad = rad + throughput * eval_surface_nee(
                        hit.pos, hit.shade_n, v_dir, albedo, rough, 2i, ior_ch, prim_count, &rng
                    ) * 0.65;
                }

                var h_n = hit.shade_n;
                if (rough > 0.015) {
                    h_n = sample_ggx_half(hit.shade_n, rough * rough, rand01(&rng), rand01(&rng));
                }

                let eta = select(ior_ch, 1.0 / ior_ch, hit.front_face);
                let cos_i = clamp(dot(v_dir, h_n), 0.0, 1.0);
                let sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i);
                let f0 = dielectric_f0(ior_ch);
                let fres = fresnel_schlick_scalar(cos_i, f0);

                if (sin2_t >= 1.0 || rand01(&rng) < fres) {
                    rd = safe_normalize(reflect(rd, h_n));
                    ro = hit.pos + hit.shade_n * 0.0018;
                } else {
                    rd = safe_normalize(eta * rd + (eta * cos_i - sqrt(max(0.0, 1.0 - sin2_t))) * h_n);
                    ro = hit.pos - hit.shade_n * 0.0018;
                }
                specular_bounce = true;
            }
            // ---- Material 3: Clearcoat ----
            else {
                rad = rad + throughput * eval_surface_nee(
                    hit.pos, hit.shade_n, v_dir, albedo, rough, 3i, ior, prim_count, &rng
                );
                let cos_v = clamp(dot(hit.shade_n, v_dir), 0.0, 1.0);
                let f_coat = fresnel_schlick_scalar(cos_v, 0.04);
                let p_coat = clamp(f_coat, 0.08, 0.92);
                if (rand01(&rng) < p_coat) {
                    let coat_r = max(0.025, rough * 0.25);
                    let coat_a = coat_r * coat_r;
                    let h = sample_ggx_half(hit.shade_n, coat_a, rand01(&rng), rand01(&rng));
                    let l_dir = safe_normalize(reflect(rd, h));
                    let ndotl = dot(hit.shade_n, l_dir);
                    if (ndotl <= 1e-4) {
                        break;
                    }
                    let ndotv = max(dot(hit.shade_n, v_dir), 1e-4);
                    let ndoth = max(dot(hit.shade_n, h), 1e-4);
                    let vdoth = max(dot(v_dir, h), 1e-4);
                    let g_val = smith_g1(ndotv, coat_a) * smith_g1(ndotl, coat_a);
                    let f_h = fresnel_schlick_scalar(vdoth, 0.04);
                    let w_c = min((f_h * g_val * vdoth) / max(ndotv * ndoth * p_coat, 1e-4), 4.0);
                    throughput = throughput * w_c;
                    ro = hit.pos + hit.shade_n * 0.0015;
                    rd = l_dir;
                    specular_bounce = true;
                } else {
                    throughput = throughput * albedo * ((1.0 - f_coat) / (1.0 - p_coat));
                    ro = hit.pos + hit.shade_n * 0.0015;
                    rd = sample_cosine_hemisphere(hit.shade_n, rand01(&rng), rand01(&rng));
                    specular_bounce = false;
                }
            }

            // Russian Roulette termination on deeper bounces
            if (bounce >= 3u) {
                let p_rr = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.08, 0.95);
                if (rand01(&rng) > p_rr) {
                    break;
                }
                throughput = throughput / p_rr;
            }
        }

        // Firefly clamp & NaN guard
        let clamped_r = clamp(rad.r, 0.0, 28.0);
        let clamped_g = clamp(rad.g, 0.0, 28.0);
        let clamped_b = clamp(rad.b, 0.0, 28.0);
        rad_sum = rad_sum + vec3<f32>(
            select(0.0, clamped_r, clamped_r == clamped_r),
            select(0.0, clamped_g, clamped_g == clamped_g),
            select(0.0, clamped_b, clamped_b == clamped_b)
        );
    }

    // Write G-buffer (first-hit world normal + linear depth, albedo + roughness)
    gbuf_norm[idx] = vec4<f32>(first_norm, first_depth);
    gbuf_albedo[idx] = vec4<f32>(first_albedo, first_rough);

    // Progressive accumulation
    let spp_f = f32(spp);
    if (frame_idx == 0u) {
        accum[idx] = vec4<f32>(rad_sum, spp_f);
    } else {
        accum[idx] = accum[idx] + vec4<f32>(rad_sum, spp_f);
    }
}
`;

  // =========================================================================
  // 2. ATROUS_DENOISE_COMPUTE_WGSL
  //    5x5 Edge-Avoiding A-Trous Wavelet Denoiser (Color + Normal + Depth)
  // =========================================================================
  const ATROUS_DENOISE_COMPUTE_WGSL = /* wgsl */ `
struct DenoiseUniforms {
    width: u32,
    height: u32,
    step_size: u32,
    pass_idx: u32,
    sigma_color: f32,
    sigma_norm: f32,
    sigma_depth: f32,
    strength: f32,
};

@group(0) @binding(0) var<uniform> u: DenoiseUniforms;
@group(0) @binding(1) var<storage, read> src_buf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gbuf_norm: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> gbuf_albedo: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> dst_buf: array<vec4<f32>>;

fn atrous_h(d: i32) -> f32 {
    let ad = abs(d);
    if (ad == 0i) {
        return 0.375;
    }
    if (ad == 1i) {
        return 0.25;
    }
    return 0.0625;
}

fn read_src_rgb(idx: u32) -> vec3<f32> {
    let v = src_buf[idx];
    if (u.pass_idx == 0u) {
        return v.rgb / max(v.w, 1.0);
    }
    return v.rgb;
}

fn luma_rgb(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn tone_compress(c: vec3<f32>) -> vec3<f32> {
    let m = max(c, vec3<f32>(0.0));
    return m / (vec3<f32>(1.0) + m);
}

@compute @workgroup_size(8, 8, 1)
fn cs_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= u.width || gid.y >= u.height) {
        return;
    }

    let cx = i32(gid.x);
    let cy = i32(gid.y);
    let w_i = i32(u.width);
    let h_i = i32(u.height);
    let idx = gid.y * u.width + gid.x;

    let c_center = read_src_rgb(idx);
    if (u.strength <= 0.001) {
        dst_buf[idx] = vec4<f32>(c_center, 1.0);
        return;
    }

    let nd_center = gbuf_norm[idx];
    let n_center = nd_center.xyz;
    let d_center = nd_center.w;
    let alb_center = gbuf_albedo[idx].rgb;
    let is_sky_c = d_center > 9000.0;

    let tc_center = tone_compress(c_center);
    let lum_center = luma_rgb(tc_center);

    let step_i = max(i32(u.step_size), 1i);
    let sc = max(u.sigma_color, 0.01);
    let sn = max(u.sigma_norm, 0.01);
    let sd = max(u.sigma_depth, 0.005);
    let inv_2sc2 = 1.0 / (2.0 * sc * sc);
    let inv_sn2 = 1.0 / (sn * sn);

    var sum_col = vec3<f32>(0.0);
    var sum_w: f32 = 0.0;

    for (var dy: i32 = -2i; dy <= 2i; dy = dy + 1i) {
        let wy = atrous_h(dy);
        let sy = clamp(cy + dy * step_i, 0i, h_i - 1i);
        let row_off = u32(sy) * u.width;

        for (var dx: i32 = -2i; dx <= 2i; dx = dx + 1i) {
            let sx = clamp(cx + dx * step_i, 0i, w_i - 1i);
            let s_idx = row_off + u32(sx);

            let c_tap = read_src_rgb(s_idx);
            let nd_tap = gbuf_norm[s_idx];
            let n_tap = nd_tap.xyz;
            let d_tap = nd_tap.w;
            let is_sky_t = d_tap > 9000.0;

            var w_geom: f32 = 1.0;
            if (is_sky_c != is_sky_t) {
                w_geom = 0.0;
            } else if (!is_sky_c) {
                let n_diff = max(0.0, 1.0 - max(dot(n_center, n_tap), 0.0));
                let w_norm = exp(-n_diff * inv_sn2);

                let d_rel = abs(d_center - d_tap) / max(min(d_center, d_tap), 0.25);
                let w_depth = exp(-d_rel / sd);

                let a_diff = alb_center - gbuf_albedo[s_idx].rgb;
                let w_alb = exp(-dot(a_diff, a_diff) * 4.0);

                w_geom = w_norm * w_depth * w_alb;
            }

            let tc_tap = tone_compress(c_tap);
            let c_diff = tc_center - tc_tap;
            let l_diff = lum_center - luma_rgb(tc_tap);
            let col_dist2 = dot(c_diff, c_diff) + l_diff * l_diff * 2.0;
            let w_col = exp(-col_dist2 * inv_2sc2);

            let w = wy * atrous_h(dx) * w_col * w_geom;
            sum_col = sum_col + c_tap * w;
            sum_w = sum_w + w;
        }
    }

    let filtered = sum_col / max(sum_w, 1e-6);
    let out_rgb = mix(c_center, filtered, clamp(u.strength, 0.0, 1.0));
    dst_buf[idx] = vec4<f32>(out_rgb, 1.0);
}
`;

  // =========================================================================
  // 3. DISPLAY_TONEMAP_WGSL
  //    Fullscreen Display Pass + A/B Split Wipe + ACES / AgX / Reinhard + sRGB
  // =========================================================================
  const DISPLAY_TONEMAP_WGSL = /* wgsl */ `
struct DisplayUniforms {
    width: u32,
    height: u32,
    tone_mode: u32,
    denoise_on: u32,
    exposure: f32,
    split_x: f32,
    vignette: f32,
    pad: f32,
};

struct VSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: DisplayUniforms;
@group(0) @binding(1) var<storage, read> raw_accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> denoised_buf: array<vec4<f32>>;

@vertex
fn vs_disp(@builtin(vertex_index) vid: u32) -> VSOut {
    var out_v: VSOut;
    if (vid == 0u) {
        out_v.pos = vec4<f32>(-1.0, -1.0, 0.0, 1.0);
        out_v.uv = vec2<f32>(0.0, 1.0);
    } else if (vid == 1u) {
        out_v.pos = vec4<f32>(3.0, -1.0, 0.0, 1.0);
        out_v.uv = vec2<f32>(2.0, 1.0);
    } else {
        out_v.pos = vec4<f32>(-1.0, 3.0, 0.0, 1.0);
        out_v.uv = vec2<f32>(0.0, -1.0);
    }
    return out_v;
}

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = vec3<f32>(0.03);
    let c = 2.43;
    let d = vec3<f32>(0.59);
    let e = vec3<f32>(0.14);
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn agx_contrast_curve(x: vec3<f32>) -> vec3<f32> {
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

fn tonemap_agx(val: vec3<f32>) -> vec3<f32> {
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104)
    );
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116)
    );
    let min_ev = -12.47393;
    let max_ev = 4.026069;

    var v = agx_mat * max(val, vec3<f32>(1e-6));
    v = clamp(log2(v), vec3<f32>(min_ev), vec3<f32>(max_ev));
    v = (v - vec3<f32>(min_ev)) / (max_ev - min_ev);
    v = agx_contrast_curve(v);
    v = clamp(agx_mat_inv * v, vec3<f32>(0.0), vec3<f32>(1.0));
    // Convert AgX display-encoded curve back to linear for unified IEC sRGB OETF
    return pow(v, vec3<f32>(2.2));
}

fn tonemap_reinhard(x: vec3<f32>) -> vec3<f32> {
    let m = max(x, vec3<f32>(0.0));
    return m / (vec3<f32>(1.0) + m);
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(col: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch(col.r),
        linear_to_srgb_ch(col.g),
        linear_to_srgb_ch(col.b)
    );
}

@fragment
fn fs_disp(in_v: VSOut) -> @location(0) vec4<f32> {
    let uv = clamp(in_v.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let px = min(u32(uv.x * f32(u.width)), max(u.width, 1u) - 1u);
    let py = min(u32(uv.y * f32(u.height)), max(u.height, 1u) - 1u);
    let idx = py * u.width + px;

    let raw_v = raw_accum[idx];
    let raw_col = raw_v.rgb / max(raw_v.w, 1.0);
    let den_col = denoised_buf[idx].rgb;

    var hdr = den_col;
    if (u.denoise_on == 0u || uv.x < u.split_x) {
        hdr = raw_col;
    }

    hdr = max(hdr, vec3<f32>(0.0)) * max(u.exposure, 0.0);

    var ldr = vec3<f32>(0.0);
    if (u.tone_mode == 0u) {
        ldr = tonemap_aces(hdr);
    } else if (u.tone_mode == 1u) {
        ldr = tonemap_agx(hdr);
    } else {
        ldr = tonemap_reinhard(hdr);
    }

    if (u.vignette > 0.001) {
        let vc = uv - vec2<f32>(0.5, 0.5);
        let vig = 1.0 - clamp(u.vignette, 0.0, 1.0) * dot(vc, vc) * 1.45;
        ldr = ldr * clamp(vig, 0.15, 1.0);
    }

    var srgb = linear_to_srgb(ldr);

    // Subtle crisp A/B split-wipe divider line
    if (u.denoise_on != 0u && u.split_x > 0.001 && u.split_x < 0.999) {
        let split_px = abs(uv.x - u.split_x) * f32(u.width);
        if (split_px < 1.1) {
            srgb = mix(srgb, vec3<f32>(0.96, 0.98, 1.0), 0.88);
        } else if (split_px < 2.2) {
            srgb = srgb * 0.45;
        }
    }

    return vec4<f32>(srgb, 1.0);
}
`;

  const FlintPTShaders = {
    PATHTRACE_COMPUTE_WGSL,
    ATROUS_DENOISE_COMPUTE_WGSL,
    DISPLAY_TONEMAP_WGSL,
    LAYOUTS,
  };

  if (typeof window !== 'undefined') {
    window.FlintPTShaders = FlintPTShaders;
  } else if (typeof globalScope !== 'undefined') {
    globalScope.FlintPTShaders = FlintPTShaders;
  }
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = FlintPTShaders;
  }
})(typeof globalThis !== 'undefined' ? globalThis : this);
