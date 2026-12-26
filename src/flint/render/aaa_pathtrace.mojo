"""Milestone M3.3: Pure-Mojo Offline Multi-Bounce Monte Carlo Path Tracer (`aaa_pathtrace.mojo`).

Implements a `ShaderDsl` + `SPV_KHR_ray_query` compute pipeline (`aaa_pathtrace_shader`) supporting:
  1. Owen-scrambled Sobol sub-pixel anti-aliasing + physical thin-lens aperture DOF
     (`aperture_fstop`, `focus_distance_m`, Shirley-Chiu concentric disk sampling).
  2. Optional camera shutter temporal interpolation across `[t, t + shutter_seconds]`
     plus multi-subframe TLAS + camera stepping via `StageCaptureContextResource`.
  3. Multi-bounce Monte Carlo path tracing (`max_bounces` in `1..16`):
     - Hardware RT closest-hit with alpha-masked candidate confirmation (`emit_rt_trace_and_unpack_gbuffer_hit`).
     - NEE direct sun light (area sun disc jitter + `emit_rt_shadow_query` + `emit_direct_multilobe_bsdf`).
     - NEE local/clustered & LTC area lights (`emit_eval_single_cluster_light` + shadow ray).
     - Exact dielectric glass Fresnel / Snell refraction / Beer-Lambert absorption (`AAA_INSTANCE_GLASS_BIT`).
     - GGX-VNDF specular (`emit_heitz_bounded_vndf_dir`) vs cosine-weighted diffuse (`emit_cosine_hemisphere_dir`)
       importance sampling + Russian roulette (`bounce >= 2`).
     - Seamless sky/HDRI/3D Nubis volumetric clouds miss evaluation (`emit_eval_sky_and_clouds_for_ray_spv`).
  4. Optional reuse of paths across pixels and frames while the view is live (`_pt_reuse_paths`).
  5. Progressive `RGBA32F` accumulation in `BIND_AAA_HISTORY` (`1 / sample_idx` arithmetic mean)
     resolved into `BIND_AAA_HDR_OUT` (`pix * 8`) for Bloom, Auto-Exposure, Display Tonemap & Readback.
"""
from std.collections import List
from std.math import acos, cos, floor, max, min, sin, sqrt
from std.memory import bitcast
from flint.core.math import Vec3
from flint.render.spirv import AaaSpirvModule, MODEL_GL_COMPUTE
from flint.render.shader_dsl import ShaderDsl
from flint.render.aaa_visbuffer import (
    AAA_BACKGROUND_WORD,
    AAA_CAMERA_FAR_WORD,
    AAA_INSTANCE_WORDS,
    AAA_ORTHO_HEIGHT_WORD,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_BRDF_LUT,
    BIND_AAA_CLUSTERS,
    BIND_AAA_ENV_CUBE,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_INDICES,
    BIND_AAA_INSTANCES,
    BIND_AAA_LTC_LUT,
    BIND_AAA_MATERIALS,
    BIND_AAA_POST_SCRATCH,
    BIND_AAA_TLAS,
    BIND_AAA_VERTICES,
    AAA_MAX_BINDLESS,
    emit_background_color,
    emit_mat4_mul_point,
    emit_vec3_cross,
    emit_vec3_dot,
    emit_vec3_normalize,
)
from flint.render.aaa_bsdf import emit_bsdf_eval_ggx_smith_spv, emit_ggx_stretched, emit_bsdf_eval_spv, emit_bsdf_pdf_spv, emit_bsdf_sample_spv
from flint.render.aaa_clustered_lights import (
    AAA_CLUSTER_LIGHTS_BASE,
    AAA_CLUSTER_LIGHT_WORDS,
    AAA_LIGHT_LTC_RECT,
    emit_eval_single_cluster_light,
)
from flint.render.aaa_glass import (
    AAA_GLASS_ENTRY_WORDS,
    AAA_GLASS_MAX_DISPERSION,
    AAA_GLOBALS_GLASS_COUNT_WORD,
    AAA_GLOBALS_GLASS_TABLE_WORD,
    AAA_INSTANCE_GLASS_BIT,
    AAA_MAX_GLASS_MATERIALS,
)
from flint.render.aaa_raytracing import (
    AAA_RT_MASK_GLASS,
    RAY_FLAG_OPAQUE_KHR,
    emit_rt_shadow_query,
    emit_rt_trace_and_unpack_gbuffer_hit,
)
from flint.render.aaa_sky_atmosphere import (
    emit_oct_decode_normal_spv,
    emit_oct_encode_normal_spv,
)
from flint.render.sota_atmo_clouds import emit_sota_sky_and_clouds_for_ray_spv
from flint.render.aaa_visbuffer_shade import emit_pcg_hash_f01

# Verified-free `BIND_AAA_GLOBALS` slots (`[226..255]` and `[520..599]`)
comptime AAA_GLOBALS_PT_FLAGS_WORD: Int = 226
comptime AAA_GLOBALS_PT_SAMPLE_IDX_WORD: Int = 227
comptime AAA_GLOBALS_PT_SPP_WORD: Int = 228
comptime AAA_GLOBALS_PT_MAX_BOUNCES_WORD: Int = 229
comptime AAA_GLOBALS_PT_ACCUM_OFF_WORD: Int = 230
comptime AAA_GLOBALS_PT_HIST_OUT_OFF_WORD: Int = 231
comptime AAA_GLOBALS_PT_OUTPUT_W_WORD: Int = 232
comptime AAA_GLOBALS_PT_OUTPUT_H_WORD: Int = 233
comptime AAA_GLOBALS_PT_APERTURE_FSTOP_WORD: Int = 234
comptime AAA_GLOBALS_PT_FOCUS_DIST_WORD: Int = 235
comptime AAA_GLOBALS_PT_LENS_RADIUS_WORD: Int = 236
comptime AAA_GLOBALS_PT_FOCAL_LEN_M_WORD: Int = 237
comptime AAA_GLOBALS_PT_SHUTTER_SEC_WORD: Int = 238
comptime AAA_GLOBALS_PT_SHUTTER_FRAC_WORD: Int = 239
comptime AAA_GLOBALS_PT_FRAME_WORD: Int = 233  # frames path traced so far (the height is Push[1])
comptime AAA_GLOBALS_PT_N_INSTANCES_WORD: Int = 240
comptime AAA_GLOBALS_PT_N_MATERIALS_WORD: Int = 241
comptime AAA_GLOBALS_PT_N_LIGHTS_WORD: Int = 242
comptime AAA_GLOBALS_PT_FIREFLY_CLAMP_WORD: Int = 243
comptime AAA_GLOBALS_PT_ADAPTIVE_TOL_WORD: Int = 244
comptime AAA_GLOBALS_PT_ENV_ALIAS_OFF_WORD: Int = 245

# Block B: `[520..535]` shutter-start camera basis (`prev_cam_pos, prev_near_z, prev_fwd, prev_tan_x, prev_right, prev_tan_y, prev_up, prev_fov_y`)
comptime AAA_GLOBALS_PT_PREV_CAM_WORD: Int = 520

comptime AAA_PT_FLAG_ACTIVE: UInt32 = 1
comptime AAA_PT_FLAG_HAS_TLAS: UInt32 = 2
comptime AAA_PT_FLAG_DOF_ENABLED: UInt32 = 4
comptime AAA_PT_FLAG_CAM_SHUTTER_INTERP: UInt32 = 8
comptime AAA_PT_FLAG_ORTHO: UInt32 = 16
comptime AAA_PT_FLAG_RESET_ACCUM: UInt32 = 32
comptime AAA_PT_FLAG_ADAPTIVE_SEM: UInt32 = 64
comptime AAA_PT_FLAG_DEMOD_ALBEDO: UInt32 = 128
comptime AAA_PT_FLAG_REUSE: UInt32 = 256  # resample paths across pixels and frames
comptime AAA_PT_FLAG_REUSE_HISTORY: UInt32 = 512  # the previous frame left reservoirs behind
comptime PT_RESERVOIR_WORDS: Int = 16
comptime PT_REUSE_NEIGHBOURS: Int = 3  # one reprojected pixel and two around it
comptime PT_REUSE_CAP: Float32 = 20.0  # frames of history a reservoir may stand for
comptime AAA_PT_FLAG_CAUSTICS: UInt32 = 1024  # photons carry the sun through glass (`aaa_pathtrace_photons.mojo`)
comptime AAA_PT_FLAG_METAL_CAUSTICS: UInt32 = 2048  # photons also own the sun reflected by polished metal
comptime PT_CACHE_SLOTS: Int = 1 << 19
comptime PT_CACHE_WORDS: Int = 6  # key, mean radiance over albedo (rgb), samples, last frame used
comptime PT_CACHE_READY: Float32 = 32.0  # samples a cell needs before paths may end in it
comptime PT_CACHE_CAP: Float32 = 512.0  # after this many the mean follows changes instead of settling
comptime PT_EXTRA_MATERIALS: Int = 1024  # material ids covered by the side table of the path tracer
comptime PT_SPLAT_SCALE: Float32 = 1024.0
comptime PT_EXTRA_WORDS: Int = 4  # anisotropy, angle, scatter per metre, forwardness
comptime AAA_PT_ACCUM_WORDS: Int = 6  # [sum_r, sum_g, sum_b, cnt_f, welford_m2, mean_luma]

# Precomputed 64x32 equal-solid-angle HDRI Vose Alias Table (`cos_theta in [-1, 1]` x `phi in [0, 2*pi]`)
comptime PT_ENV_ALIAS_W: Int = 64
comptime PT_ENV_ALIAS_H: Int = 32
comptime PT_ENV_ALIAS_CELLS: Int = PT_ENV_ALIAS_W * PT_ENV_ALIAS_H  # 2048 cells
comptime PT_ENV_ALIAS_WORDS: Int = PT_ENV_ALIAS_CELLS * 2  # 2 u32/cell: [alias_u16 | prob_q16<<16, pdf_f32]


def build_hdri_env_alias_table(cell_weights: List[Float32]) -> List[UInt32]:
    """Builds a 64x32 (`2048`-cell) Vose Alias Table for O(1) HDRI importance sampling.
    Each cell covers equal solid angle `4*pi / 2048`, so `pdf_i = (2048 / (4*pi)) * (w_i / sum_w)`.
    Packed layout (`PT_ENV_ALIAS_WORDS = 4096` u32 words):
      - `word[i*2 + 0] = (alias_idx & 0xFFFF) | (prob_q16 << 16)`
      - `word[i*2 + 1] = bitcast[u32](pdf_i)`
    """
    var n = PT_ENV_ALIAS_CELLS
    var w = List[Float32](length=n, fill=Float32(1.0e-3))
    var tot = Float32(0.0)
    for i in range(n):
        var v = cell_weights[i] if i < len(cell_weights) else Float32(1.0e-3)
        var clamped = max(Float32(1.0e-4), v)
        w[i] = clamped
        tot += clamped
    if tot <= Float32(1.0e-8):
        tot = Float32(n)

    var scaled = List[Float32](capacity=n)
    var small = List[Int](capacity=n)
    var large = List[Int](capacity=n)
    var inv_tot = Float32(1.0) / tot
    var fn_f = Float32(n)
    for i in range(n):
        var s_i = w[i] * inv_tot * fn_f
        scaled.append(s_i)
        if s_i < Float32(1.0):
            small.append(i)
        else:
            large.append(i)

    var prob = List[Float32](length=n, fill=Float32(1.0))
    var alias = List[Int](length=n, fill=0)
    for i in range(n):
        alias[i] = i

    while len(small) > 0 and len(large) > 0:
        var l = small.pop()
        var g = large.pop()
        prob[l] = max(Float32(0.0), min(Float32(1.0), scaled[l]))
        alias[l] = g
        scaled[g] = (scaled[g] + scaled[l]) - Float32(1.0)
        if scaled[g] < Float32(1.0):
            small.append(g)
        else:
            large.append(g)
    while len(large) > 0:
        var g = large.pop()
        prob[g] = Float32(1.0)
        alias[g] = g
    while len(small) > 0:
        var l = small.pop()
        prob[l] = Float32(1.0)
        alias[l] = l

    # Solid angle per equal-area `(cos_theta, phi)` cell = `4*pi / 2048` -> inv = `2048 / (4*pi)`
    var inv_cell_omega = Float32(n) / Float32(12.566370614)
    var out = List[UInt32](capacity=n * 2)
    for i in range(n):
        var pq = max(0, min(65535, Int(prob[i] * Float32(65535.0) + Float32(0.5))))
        var packed = UInt32(alias[i] & 0xFFFF) | (UInt32(pq) << UInt32(16))
        var pdf_i = max(Float32(1.0e-5), (w[i] * inv_tot) * inv_cell_omega)
        out.append(packed)
        out.append(bitcast[DType.uint32](pdf_i))
    return out^


def build_hdri_env_alias_table_from_sh9(
    sh9: List[Vec3],
    sun_dir: Vec3 = Vec3(0.0, 1.0, 0.0),
    sun_radiance: Vec3 = Vec3(0.0, 0.0, 0.0),
) -> List[UInt32]:
    """Precomputes a 64x32 HDRI Vose Alias Table by evaluating spherical-harmonic environment + optional sun luminance."""
    var weights = List[Float32](capacity=PT_ENV_ALIAS_CELLS)
    var has_sh = len(sh9) >= 9
    var sun_lum = Float32(0.2126) * max(Float32(0.0), sun_radiance.x) + Float32(0.7152) * max(Float32(0.0), sun_radiance.y) + Float32(0.0722) * max(Float32(0.0), sun_radiance.z)
    var sd = sun_dir.normalized() if sun_lum > Float32(1e-4) else Vec3(0.0, 1.0, 0.0)
    for r in range(PT_ENV_ALIAS_H):
        var cos_t = Float32(-1.0) + (Float32(r) + Float32(0.5)) * (Float32(2.0) / Float32(PT_ENV_ALIAS_H))
        var sin_t = sqrt(max(Float32(0.0), Float32(1.0) - cos_t * cos_t))
        for c in range(PT_ENV_ALIAS_W):
            var phi = (Float32(c) + Float32(0.5)) * (Float32(6.28318531) / Float32(PT_ENV_ALIAS_W))
            var dx = sin_t * cos(phi)
            var dy = cos_t
            var dz = sin_t * sin(phi)
            var lum = Float32(1.0)
            if has_sh:
                var y0 = Float32(0.282095)
                var y1 = Float32(0.488603) * dy
                var y2 = Float32(0.488603) * dz
                var y3 = Float32(0.488603) * dx
                var y4 = Float32(1.092548) * dx * dy
                var y5 = Float32(1.092548) * dy * dz
                var y6 = Float32(0.315392) * (Float32(3.0) * dz * dz - Float32(1.0))
                var y7 = Float32(1.092548) * dx * dz
                var y8 = Float32(0.546274) * (dx * dx - dy * dy)
                var col = (
                    sh9[0] * y0 + sh9[1] * y1 + sh9[2] * y2 + sh9[3] * y3
                    + sh9[4] * y4 + sh9[5] * y5 + sh9[6] * y6 + sh9[7] * y7 + sh9[8] * y8
                )
                lum = max(Float32(1.0e-3), Float32(0.2126) * max(Float32(0.0), col.x) + Float32(0.7152) * max(Float32(0.0), col.y) + Float32(0.0722) * max(Float32(0.0), col.z))
            if sun_lum > Float32(1e-4):
                var d_sun = max(Float32(0.0), dx * sd.x + dy * sd.y + dz * sd.z)
                var d2 = d_sun * d_sun
                var d8 = d2 * d2 * d2 * d2
                lum += sun_lum * d8 * d8 * Float32(0.5)
            weights.append(lum)
    return build_hdri_env_alias_table(weights)


def build_hdri_env_alias_table_from_hdr(
    hdr_rgb: List[Float32], img_w: Int, img_h: Int, rotation_deg: Float32 = 0.0
) -> List[UInt32]:
    """Precomputes the 64x32 equal-solid-angle alias table of an equirectangular HDR image. A cell weighs the
    mean luminance of every texel inside it, so a sun smaller than a cell still counts. Bilinear lookup spreads a
    texel into its neighbors, so they count at least half as much. Directions follow
    `emit_sample_hdri_equirect_spv`: `u = phi / 2 pi + 0.5 - rotation / 360`."""
    var sums = List[Float64](length=PT_ENV_ALIAS_CELLS, fill=0)
    var areas = List[Float64](length=PT_ENV_ALIAS_CELLS, fill=0)
    if img_w <= 0 or img_h <= 0 or len(hdr_rgb) < img_w * img_h * 3:
        return build_hdri_env_alias_table(List[Float32]())
    var turn = rotation_deg / Float32(360.0)

    @always_inline
    def luminance(x: Int, y: Int) {imm} -> Float32:
        var idx = (y * img_w + x) * 3
        return (
            Float32(0.2126) * max(Float32(0.0), hdr_rgb[idx])
            + Float32(0.7152) * max(Float32(0.0), hdr_rgb[idx + 1])
            + Float32(0.0722) * max(Float32(0.0), hdr_rgb[idx + 2])
        )

    for y in range(img_h):
        var theta = (Float32(y) + Float32(0.5)) / Float32(img_h) * Float32(3.14159265)
        var row = min(PT_ENV_ALIAS_H - 1, Int((cos(theta) + Float32(1.0)) * Float32(0.5) * Float32(PT_ENV_ALIAS_H)))
        var ring = Float64(sin(theta))
        for x in range(img_w):
            var f = (Float32(x) + Float32(0.5)) / Float32(img_w) - Float32(0.5) + turn
            var col = min(PT_ENV_ALIAS_W - 1, Int((f - floor(f)) * Float32(PT_ENV_ALIAS_W)))
            var cell = row * PT_ENV_ALIAS_W + col
            var beside = max(luminance((x + 1) % img_w, y), luminance((x + img_w - 1) % img_w, y))
            beside = max(beside, max(luminance(x, max(0, y - 1)), luminance(x, min(img_h - 1, y + 1))))
            sums[cell] += Float64(max(luminance(x, y), beside * Float32(0.5))) * ring
            areas[cell] += ring
    var weights = List[Float32](capacity=PT_ENV_ALIAS_CELLS)
    for r in range(PT_ENV_ALIAS_H):
        var cos_t = Float32(-1.0) + (Float32(r) + Float32(0.5)) * (Float32(2.0) / Float32(PT_ENV_ALIAS_H))
        var sy = max(0, min(img_h - 1, Int(acos(cos_t) * Float32(0.3183098861837907) * Float32(img_h))))
        for c in range(PT_ENV_ALIAS_W):
            var cell = r * PT_ENV_ALIAS_W + c
            if areas[cell] > 0:
                weights.append(max(Float32(1.0e-3), Float32(sums[cell] / areas[cell])))
                continue
            # Images coarser than the table: take the texel under the cell center.
            var u = (Float32(c) + Float32(0.5)) / Float32(PT_ENV_ALIAS_W) + Float32(0.5) - turn
            weights.append(max(Float32(1.0e-3), luminance(max(0, min(img_w - 1, Int((u - floor(u)) * Float32(img_w)))), sy)))
    return build_hdri_env_alias_table(weights)


def sample_hdri_env_alias_cpu(
    alias_words: List[UInt32], u0: Float32, u1: Float32, u2: Float32
) -> Tuple[Vec3, Float32]:
    """CPU twin of `_pt_env_alias_sample`: O(1) Vose alias draw returning `(dir, solid_angle_pdf)`."""
    if len(alias_words) < PT_ENV_ALIAS_WORDS:
        var cos_t = Float32(-1.0) + Float32(2.0) * u0
        var sin_t = sqrt(max(Float32(0.0), Float32(1.0) - cos_t * cos_t))
        var phi = u1 * Float32(6.28318531)
        return (Vec3(sin_t * cos(phi), cos_t, sin_t * sin(phi)), Float32(0.07957747))
    var scaled = max(Float32(0.0), min(Float32(PT_ENV_ALIAS_CELLS - 1), u0 * Float32(PT_ENV_ALIAS_CELLS)))
    var idx = Int(scaled)
    var frac = scaled - Float32(idx)
    var packed = alias_words[idx * 2]
    var alias_i = Int(packed & UInt32(0xFFFF))
    var prob_f = Float32(Int((packed >> UInt32(16)) & UInt32(0xFFFF))) * Float32(1.0 / 65535.0)
    var sel = idx if frac < prob_f else alias_i
    var row = sel // PT_ENV_ALIAS_W
    var col = sel % PT_ENV_ALIAS_W
    var cos_t = Float32(-1.0) + (Float32(row) + u1) * (Float32(2.0) / Float32(PT_ENV_ALIAS_H))
    var sin_t = sqrt(max(Float32(0.0), Float32(1.0) - cos_t * cos_t))
    var phi = (Float32(col) + u2) * (Float32(6.28318531) / Float32(PT_ENV_ALIAS_W))
    var pdf_i = bitcast[DType.float32](alias_words[sel * 2 + 1])
    return (Vec3(sin_t * cos(phi), cos_t, sin_t * sin(phi)), max(Float32(1.0e-5), pdf_i))


def _pt_env_alias_sample(
    mut s: AaaSpirvModule,
    b_hist: UInt32,
    alias_off: UInt32,
    u0: UInt32,
    u1: UInt32,
    u2: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    """O(1) GPU 64x32 HDRI Vose Alias Table lookup from `BIND_AAA_HISTORY[alias_off..]`.
    Returns `(dx, dy, dz, pdf_solid_angle)` with uniform-sphere fallback if `alias_off == 0`."""
    var has_tbl = s.ine(alias_off, s.uint(0))
    var out_dx = s.fvar(s.float(0.0))
    var out_dy = s.fvar(s.float(1.0))
    var out_dz = s.fvar(s.float(0.0))
    var out_pdf = s.fvar(s.float(0.07957747))  # 1 / (4*pi)

    s.begin_if(has_tbl)
    var f_idx = s.fmul(u0, s.float(Float32(PT_ENV_ALIAS_CELLS)))
    var idx = s.umin(s.uint(UInt32(PT_ENV_ALIAS_CELLS - 1)), s.saturate_uint(f_idx))
    var frac = s.fsub(f_idx, s.float_from_uint(idx))
    var entry_addr = s.iadd(alias_off, s.imul(idx, s.uint(2)))
    var packed = s.load_word(b_hist, entry_addr)
    var alias_i = s.bit_and(packed, s.uint(0xFFFF))
    var prob_f = s.fmul(s.float_from_uint(s.shr(packed, s.uint(16))), s.float(1.0 / 65535.0))
    var sel = s.select_u(s.flt(frac, prob_f), idx, alias_i)
    var row = s.udiv(sel, s.uint(UInt32(PT_ENV_ALIAS_W)))
    var col = s.umod(sel, s.uint(UInt32(PT_ENV_ALIAS_W)))
    var cos_t = s.nclamp(
        s.fma(s.fadd(s.float_from_uint(row), u1), s.float(2.0 / Float32(PT_ENV_ALIAS_H)), s.float(-1.0)),
        s.float(-0.9999),
        s.float(0.9999),
    )
    var sin_t = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(cos_t, cos_t))))
    var phi = s.fmul(s.fadd(s.float_from_uint(col), u2), s.float(6.28318531 / Float32(PT_ENV_ALIAS_W)))
    var pdf_i = s.nmax(s.float(1.0e-5), s.load_float(b_hist, s.iadd(alias_off, s.iadd(s.imul(sel, s.uint(2)), s.uint(1)))))
    s.store(out_dx, s.fmul(sin_t, s.fcos(phi)))
    s.store(out_dy, cos_t)
    s.store(out_dz, s.fmul(sin_t, s.fsin(phi)))
    s.store(out_pdf, pdf_i)
    s.begin_else()
    var cos_u = s.nclamp(s.fma(u0, s.float(2.0), s.float(-1.0)), s.float(-0.9999), s.float(0.9999))
    var sin_u = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(cos_u, cos_u))))
    var phi_u = s.fmul(u1, s.float(6.28318531))
    s.store(out_dx, s.fmul(sin_u, s.fcos(phi_u)))
    s.store(out_dy, cos_u)
    s.store(out_dz, s.fmul(sin_u, s.fsin(phi_u)))
    s.store(out_pdf, s.float(0.07957747))
    s.end_if()
    return (s.load_f(out_dx), s.load_f(out_dy), s.load_f(out_dz), s.load_f(out_pdf))


def _pt_env_alias_pdf(
    mut s: AaaSpirvModule,
    b_hist: UInt32,
    alias_off: UInt32,
    dx: UInt32,
    dy: UInt32,
    dz: UInt32,
) -> UInt32:
    """O(1) exact solid-angle PDF matching `_pt_env_alias_sample` for miss-ray Veach MIS."""
    var out_pdf = s.fvar(s.float(0.07957747))
    s.begin_if(s.ine(alias_off, s.uint(0)))
    var r_f = s.fmul(s.nclamp(s.fma(dy, s.float(0.5), s.float(0.5)), s.float(0.0), s.float(0.9999)), s.float(Float32(PT_ENV_ALIAS_H)))
    var row = s.umin(s.uint(UInt32(PT_ENV_ALIAS_H - 1)), s.saturate_uint(r_f))
    var phi_raw = s.fatan2(dz, dx)
    var phi = s.select_f(s.flt(phi_raw, s.float(0.0)), s.fadd(phi_raw, s.float(6.28318531)), phi_raw)
    var c_f = s.fmul(s.nclamp(s.fmul(phi, s.float(0.15915494)), s.float(0.0), s.float(0.9999)), s.float(Float32(PT_ENV_ALIAS_W)))
    var col = s.umin(s.uint(UInt32(PT_ENV_ALIAS_W - 1)), s.saturate_uint(c_f))
    var sel = s.iadd(s.imul(row, s.uint(UInt32(PT_ENV_ALIAS_W))), col)
    var pdf_i = s.nmax(s.float(1.0e-5), s.load_float(b_hist, s.iadd(alias_off, s.iadd(s.imul(sel, s.uint(2)), s.uint(1)))))
    s.store(out_pdf, pdf_i)
    s.end_if()
    return s.load_f(out_pdf)


struct PtSampler(Copyable, Movable):
    """Owen-scrambled Sobol points (Burley 2020, "Practical Hash-based Owen Scrambling"), padded in pairs.

    `index` is the sample number, `seed` a hash of the pixel and `group` a variable holding the path segment.
    Every random decision owns a fixed `(group, slot)`, so the samples of a pixel stay evenly spread for that
    decision whatever happens elsewhere on the path."""
    var index: UInt32
    var seed: UInt32
    var group: UInt32

    def __init__(out self, index: UInt32, seed: UInt32, group: UInt32):
        self.index = index
        self.seed = seed
        self.group = group


comptime PT_SLOTS: Int = 24  # decisions per path segment
comptime OP_BIT_REVERSE: UInt32 = 204
comptime PT_DEPTH_HALF: Float32 = 300.0  # metres at which the stored distance is one half


def _pt_owen_bits(mut s: AaaSpirvModule, x_in: UInt32, seed: UInt32) -> UInt32:
    """Laine-Karras permutation: each bit is flipped by a hash of the lower ones (input is bit-reversed)."""
    var x = s.iadd(x_in, seed)
    x = s.bit_xor(x, s.imul(x, s.uint(0x6C50B47C)))
    x = s.bit_xor(x, s.imul(x, s.uint(0xB82F1E52)))
    x = s.bit_xor(x, s.imul(x, s.uint(0xC7AFE638)))
    return s.bit_xor(x, s.imul(x, s.uint(0x8D22F6E6)))


def _pt_rand2(mut s: AaaSpirvModule, smp: PtSampler, slot: Int) -> Tuple[UInt32, UInt32]:
    """Two stratified numbers in [0, 1) for decision `slot` of the current segment."""
    var key = s.bit_xor(
        smp.seed, s.imul(s.iadd(s.imul(s.load_u(smp.group), s.uint(UInt32(PT_SLOTS))), s.uint(UInt32(slot + 1))), s.uint(0x9E3779B9))
    )
    var h = emit_pcg_hash_f01(s, key)[0]
    # Shuffle the order in which this decision walks the sequence, or paired decisions would correlate.
    var i = s.unary(OP_BIT_REVERSE, s.type_uint, _pt_owen_bits(s, s.unary(OP_BIT_REVERSE, s.type_uint, smp.index), h))
    # Bit-reversed second Sobol dimension: a Pascal triangle modulo 2, applied one level at a time.
    var j = s.bit_xor(i, s.shr(s.bit_and(i, s.uint(0xAAAAAAAA)), s.uint(1)))
    j = s.bit_xor(j, s.shr(s.bit_and(j, s.uint(0xCCCCCCCC)), s.uint(2)))
    j = s.bit_xor(j, s.shr(s.bit_and(j, s.uint(0xF0F0F0F0)), s.uint(4)))
    j = s.bit_xor(j, s.shr(s.bit_and(j, s.uint(0xFF00FF00)), s.uint(8)))
    j = s.bit_xor(j, s.shr(j, s.uint(16)))
    var hx = s.imul(s.bit_xor(h, s.uint(0x5BD1E995)), s.uint(0x2C1B3C6D))
    var hy = s.imul(s.bit_xor(h, s.uint(0x1B873593)), s.uint(0x297A2D39))
    var x = s.unary(OP_BIT_REVERSE, s.type_uint, _pt_owen_bits(s, i, hx))
    var y = s.unary(OP_BIT_REVERSE, s.type_uint, _pt_owen_bits(s, j, hy))
    var scale = s.float(1.0 / 16777216.0)
    return (
        s.fmul(s.float_from_uint(s.shr(x, s.uint(8))), scale),
        s.fmul(s.float_from_uint(s.shr(y, s.uint(8))), scale),
    )


@always_inline
def _pt_sanitize_nonneg(mut s: AaaSpirvModule, val: UInt32, max_v: Float32 = 1.0e20) -> UInt32:
    var ok = s.logical_and(s.fge(val, s.float(0.0)), s.flt(val, s.float(max_v)))
    return s.select_f(ok, val, s.float(0.0))


@always_inline
def _pt_mis_power2(mut s: AaaSpirvModule, pdf_a: UInt32, pdf_b: UInt32) -> UInt32:
    """Veach power heuristic (`beta = 2`): `pdf_a^2 / (pdf_a^2 + pdf_b^2)`."""
    var a2 = s.fmul(pdf_a, pdf_a)
    var b2 = s.fmul(pdf_b, pdf_b)
    return s.fdiv(a2, s.nmax(s.float(1.0e-12), s.fadd(a2, b2)))


def _pt_light_window(
    mut s: AaaSpirvModule, d2: UInt32, radius: UInt32
) -> UInt32:
    """Range falloff of an area light by squared distance to its center (same curve as the LTC path)."""
    var q = s.fdiv(d2, s.nmax(s.float(0.01), s.fmul(radius, radius)))
    var t = s.nclamp(s.fsub(s.float(1.0), s.fmul(q, q)), s.float(0.0), s.float(1.0))
    return s.fmul(t, t)


struct PtReservoir(Copyable, Movable):
    """Shader variables of the path reuse at the first rough vertex `x1` of a path.

    Everything beyond `x1` is described by the point `y` it is connected to (a surface, a light or a sky direction)
    and the radiance `lo` leaving `y`. That suffix can be reconnected to `x1` of another pixel, which is what makes
    reuse possible (reconnection shift of ReSTIR PT, Lin et al. 2022, with the lights in the same reservoir as in
    ReSTIR PT Enhanced, Lin et al. 2026). Densities are per area at `y`, so the shift has a unit Jacobian."""
    var y: List[UInt32]  # position, or direction when `kind` is 2
    var yn: List[UInt32]
    var lo: List[UInt32]
    var kind: UInt32  # 0 none, 1 surface or light, 2 sky
    var wsum: UInt32
    var rng: UInt32

    def __init__(out self, mut s: AaaSpirvModule, seed: UInt32):
        self.y = List[UInt32]()
        self.yn = List[UInt32]()
        self.lo = List[UInt32]()
        for _ in range(3):
            self.y.append(s.fvar(s.float(0.0)))
            self.yn.append(s.fvar(s.float(0.0)))
            self.lo.append(s.fvar(s.float(0.0)))
        self.kind = s.uvar(s.uint(0))
        self.wsum = s.fvar(s.float(0.0))
        self.rng = s.uvar(seed)


def _pt_luma(mut s: AaaSpirvModule, r: UInt32, g: UInt32, b: UInt32) -> UInt32:
    return s.fma(r, s.float(0.2126), s.fma(g, s.float(0.7152), s.fmul(b, s.float(0.0722))))


def _pt_offer(
    mut s: AaaSpirvModule,
    r: PtReservoir,
    y: Tuple[UInt32, UInt32, UInt32],
    n: Tuple[UInt32, UInt32, UInt32],
    lo: Tuple[UInt32, UInt32, UInt32],
    kind: UInt32,
    w_in: UInt32,
):
    """Weighted reservoir sampling: keeps this candidate with probability `w / sum of weights`."""
    var w = _pt_sanitize_nonneg(s, w_in)
    s.store(r.wsum, s.fadd(s.load_f(r.wsum), w))
    var u = emit_pcg_hash_f01(s, s.load_u(r.rng))
    s.store(r.rng, u[0])
    s.begin_if(s.logical_and(s.fgt(w, s.float(0.0)), s.flt(s.fmul(u[1], s.load_f(r.wsum)), w)))
    s.store(r.y[0], y[0]); s.store(r.y[1], y[1]); s.store(r.y[2], y[2])
    s.store(r.yn[0], n[0]); s.store(r.yn[1], n[1]); s.store(r.yn[2], n[2])
    s.store(r.lo[0], lo[0]); s.store(r.lo[1], lo[1]); s.store(r.lo[2], lo[2])
    s.store(r.kind, kind)
    s.end_if()


def _pt_connect(
    mut s: AaaSpirvModule,
    x: Tuple[UInt32, UInt32, UInt32],
    y: Tuple[UInt32, UInt32, UInt32],
    yn: Tuple[UInt32, UInt32, UInt32],
    kind: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32]:
    """Direction from `x` to `y`, distance, and `cos(y) / distance^2` (1 for the sky, 0 from behind)."""
    var sky = s.ieq(kind, s.uint(2))
    var dx = s.select_f(sky, y[0], s.fsub(y[0], x[0]))
    var dy = s.select_f(sky, y[1], s.fsub(y[1], x[1]))
    var dz = s.select_f(sky, y[2], s.fsub(y[2], x[2]))
    var d2 = s.nmax(s.float(1.0e-8), emit_vec3_dot(s, dx, dy, dz, dx, dy, dz))
    var inv = s.inverse_sqrt(d2)
    var l = (s.fmul(dx, inv), s.fmul(dy, inv), s.fmul(dz, inv))
    var c = s.nmax(s.float(0.0), s.fneg(emit_vec3_dot(s, l[0], l[1], l[2], yn[0], yn[1], yn[2])))
    return (l[0], l[1], l[2], s.select_f(sky, s.float(1.0e4), s.fsqrt(d2)), s.select_f(sky, s.float(1.0), s.fdiv(c, d2)))


def _pt_unblocked(
    mut s: AaaSpirvModule,
    tlas_var: UInt32,
    b_verts: UInt32,
    b_indices: UInt32,
    b_instances: UInt32,
    b_materials: UInt32,
    bindless_arr: Tuple[UInt32, UInt32],
    x: Tuple[UInt32, UInt32, UInt32],
    n: Tuple[UInt32, UInt32, UInt32],
    y: Tuple[UInt32, UInt32, UInt32],
    yn: Tuple[UInt32, UInt32, UInt32],
    kind: UInt32,
) -> UInt32:
    """1 when nothing stands between `x` and `y`. The ray runs between points lifted off both surfaces. Aiming from
    the lifted start along `y - x` would end below a surface facing `x` and call shallow connections blocked, which
    made a ceiling over a shelf up to 14% too bright."""
    var up = s.float(0.004)  # what `emit_rt_shadow_query` adds to its origin
    var o = (s.fma(n[0], up, x[0]), s.fma(n[1], up, x[1]), s.fma(n[2], up, x[2]))
    var e = (s.fma(yn[0], up, y[0]), s.fma(yn[1], up, y[1]), s.fma(yn[2], up, y[2]))
    var sky = s.ieq(kind, s.uint(2))
    var dx = s.select_f(sky, y[0], s.fsub(e[0], o[0]))
    var dy = s.select_f(sky, y[1], s.fsub(e[1], o[1]))
    var dz = s.select_f(sky, y[2], s.fsub(e[2], o[2]))
    var d2 = s.nmax(s.float(1.0e-10), emit_vec3_dot(s, dx, dy, dz, dx, dy, dz))
    var inv = s.inverse_sqrt(d2)
    var far = s.select_f(sky, s.float(1.0e4), s.nmax(s.float(0.0021), s.fsqrt(d2)))
    return emit_rt_shadow_query(
        s, tlas_var, x[0], x[1], x[2], n[0], n[1], n[2], s.fmul(dx, inv), s.fmul(dy, inv), s.fmul(dz, inv), far,
        b_verts=b_verts, b_indices=b_indices, b_instances=b_instances, b_materials=b_materials, bindless_arr=bindless_arr, cull_mask=0xFF,
    )


def _pt_simple_target(
    mut s: AaaSpirvModule,
    n: Tuple[UInt32, UInt32, UInt32],
    v: Tuple[UInt32, UInt32, UInt32],
    alb: Tuple[UInt32, UInt32, UInt32],
    metal: UInt32,
    rough: UInt32,
    l: Tuple[UInt32, UInt32, UInt32],
    g: UInt32,
    lo: Tuple[UInt32, UInt32, UInt32],
) -> UInt32:
    """Luminance a pixel would receive over the connection: Lambert plus GGX. Only used to share credit between
    pixels, where any function works that is the same on both sides, so coat and cloth are left out."""
    var ndl = emit_vec3_dot(s, n[0], n[1], n[2], l[0], l[1], l[2])
    var ndv = s.nmax(s.float(1.0e-3), emit_vec3_dot(s, n[0], n[1], n[2], v[0], v[1], v[2]))
    var h = emit_vec3_normalize(s, s.fadd(v[0], l[0]), s.fadd(v[1], l[1]), s.fadd(v[2], l[2]))
    var ndh = s.nmax(s.float(0.0), emit_vec3_dot(s, n[0], n[1], n[2], h[0], h[1], h[2]))
    var a = s.nmax(s.float(0.004), s.fmul(rough, rough))
    var ggx = emit_bsdf_eval_ggx_smith_spv(s, ndv, s.nmax(s.float(1.0e-4), ndl), ndh, a)
    var spec = s.fmul(ggx[0], ggx[1])
    var dif = s.fmul(s.fsub(s.float(1.0), metal), s.float(0.318309886))
    var out = List[UInt32]()
    for c in [alb[0], alb[1], alb[2]]:
        out.append(s.fma(c, dif, s.fmul(spec, s.fma(s.fsub(c, s.float(0.04)), metal, s.float(0.06)))))
    var e = _pt_luma(s, s.fmul(out[0], lo[0]), s.fmul(out[1], lo[1]), s.fmul(out[2], lo[2]))
    return s.select_f(s.fgt(ndl, s.float(1.0e-4)), s.fmul(s.fmul(e, ndl), g), s.float(0.0))


def _pt_pack_unit(mut s: AaaSpirvModule, x: UInt32, y: UInt32, z: UInt32) -> UInt32:
    var o = emit_oct_encode_normal_spv(s, x, y, z)
    return s.pack_f16x2(o[0], o[1])


def _pt_unpack_unit(mut s: AaaSpirvModule, w: UInt32) -> Tuple[UInt32, UInt32, UInt32]:
    var o = s.unpack_f16x2(w)
    return emit_oct_decode_normal_spv(s, o[0], o[1])


def _pt_pack_albedo(mut s: AaaSpirvModule, r: UInt32, g: UInt32, b: UInt32, m: UInt32) -> UInt32:
    var out = s.uint(0)
    var at = UInt32(0)
    for c in [r, g, b, m]:
        var q = s.saturate_uint(s.fma(s.nclamp(c, s.float(0.0), s.float(1.0)), s.float(255.0), s.float(0.5)))
        out = s.bit_or(out, s.shl(q, s.uint(at)))
        at += 8
    return out


def _pt_unpack_albedo(mut s: AaaSpirvModule, w: UInt32) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    var c = List[UInt32]()
    for k in range(4):
        c.append(s.fmul(s.float_from_uint(s.bit_and(s.shr(w, s.uint(UInt32(8 * k))), s.uint(255))), s.float(1.0 / 255.0)))
    return (c[0], c[1], c[2], c[3])


def _pt_add_area_light_hits(
    mut s: AaaSpirvModule,
    b_clusters: UInt32,
    n_lights: UInt32,
    o: Tuple[UInt32, UInt32, UInt32],
    d: Tuple[UInt32, UInt32, UInt32],
    t_hit: UInt32,
    prev_was_delta: UInt32,
    prev_pdf: UInt32,
    res: PtReservoir,
    from_x1: UInt32,
    x1_f: Tuple[UInt32, UInt32, UInt32],
) -> Tuple[UInt32, UInt32, UInt32]:
    """Radiance of every rectangle light the segment crosses before `t_hit`. Lights do not occlude, here
    or in light sampling. After a scattering bounce each one carries the power-heuristic complement of
    the area-sampling weight, after glass it carries weight 1. When `from_x1` holds they are offered to the
    reservoir instead of being returned (`x1_f` = material over density at `x1`)."""
    var out_r = s.fvar(s.float(0.0))
    var out_g = s.fvar(s.float(0.0))
    var out_b = s.fvar(s.float(0.0))
    var fn_l = s.float_from_uint(s.umax(n_lights, s.uint(1)))
    var i_v = s.uvar(s.uint(0))
    s.begin_loop()
    var i = s.load_u(i_v)
    s.break_if(s.uge(i, n_lights))
    var w = s.iadd(s.uint(UInt32(AAA_CLUSTER_LIGHTS_BASE)), s.imul(i, s.uint(UInt32(AAA_CLUSTER_LIGHT_WORDS))))
    var kind = s.bit_and(s.load_word(b_clusters, s.iadd(w, s.uint(7))), s.uint(0xFF))
    s.begin_if(s.ieq(kind, s.uint(AAA_LIGHT_LTC_RECT)))
    var f = List[UInt32]()
    for k in range(16):
        f.append(s.load_float(b_clusters, s.iadd(w, s.uint(UInt32(k)))))
    var c = (s.fsub(f[0], o[0]), s.fsub(f[1], o[1]), s.fsub(f[2], o[2]))
    var m = emit_vec3_cross(s, f[8], f[9], f[10], f[12], f[13], f[14])
    var m_len = s.fsqrt(s.nmax(s.float(1.0e-12), emit_vec3_dot(s, m[0], m[1], m[2], m[0], m[1], m[2])))
    var dn = emit_vec3_dot(s, d[0], d[1], d[2], m[0], m[1], m[2])
    var faces = s.logical_or(s.fgt(f[11], s.float(0.5)), s.flt(dn, s.float(0.0)))
    var crosses = s.fgt(s.fabs(dn), s.fmul(m_len, s.float(1.0e-6)))
    s.begin_if(s.logical_and(faces, crosses))
    var t = s.fdiv(emit_vec3_dot(s, c[0], c[1], c[2], m[0], m[1], m[2]), dn)
    var q = (
        s.fsub(s.fmul(d[0], t), c[0]),
        s.fsub(s.fmul(d[1], t), c[1]),
        s.fsub(s.fmul(d[2], t), c[2]),
    )
    var in_u = s.fle(
        s.fabs(emit_vec3_dot(s, q[0], q[1], q[2], f[8], f[9], f[10])),
        emit_vec3_dot(s, f[8], f[9], f[10], f[8], f[9], f[10]),
    )
    var in_v = s.fle(
        s.fabs(emit_vec3_dot(s, q[0], q[1], q[2], f[12], f[13], f[14])),
        emit_vec3_dot(s, f[12], f[13], f[14], f[12], f[13], f[14]),
    )
    var in_t = s.logical_and(s.fgt(t, s.float(0.001)), s.flt(t, t_hit))
    s.begin_if(s.logical_and(in_t, s.logical_and(in_u, in_v)))
    # Solid-angle density of picking this light uniformly and a point on its 4|u x v| surface.
    var pdf = s.fdiv(s.fmul(t, t), s.nmax(s.float(1.0e-12), s.fmul(s.fmul(s.float(4.0), s.fabs(dn)), fn_l)))
    var mis = s.select_f(s.ine(prev_was_delta, s.uint(0)), s.float(1.0), _pt_mis_power2(s, prev_pdf, pdf))
    var win = _pt_light_window(s, emit_vec3_dot(s, c[0], c[1], c[2], c[0], c[1], c[2]), f[3])
    var g = s.fmul(mis, win)
    s.begin_if(from_x1)
    var le = (s.fmul(f[4], win), s.fmul(f[5], win), s.fmul(f[6], win))
    var side = s.fdiv(s.select_f(s.flt(dn, s.float(0.0)), s.float(1.0), s.float(-1.0)), m_len)
    var at = (s.fma(d[0], t, o[0]), s.fma(d[1], t, o[1]), s.fma(d[2], t, o[2]))
    var at_n = (s.fmul(m[0], side), s.fmul(m[1], side), s.fmul(m[2], side))
    _pt_offer(
        s, res, at, at_n, le, s.uint(1),
        s.fmul(mis, _pt_luma(s, s.fmul(x1_f[0], le[0]), s.fmul(x1_f[1], le[1]), s.fmul(x1_f[2], le[2]))),
    )
    s.begin_else()
    s.store(out_r, s.fma(f[4], g, s.load_f(out_r)))
    s.store(out_g, s.fma(f[5], g, s.load_f(out_g)))
    s.store(out_b, s.fma(f[6], g, s.load_f(out_b)))
    s.end_if()
    s.end_if()
    s.end_if()
    s.end_if()
    s.store(i_v, s.iadd(i, s.uint(1)))
    s.end_loop()
    return (s.load_f(out_r), s.load_f(out_g), s.load_f(out_b))


def _pt_glass_transmittance(
    mut s: AaaSpirvModule,
    tlas_var: UInt32,
    b_instances: UInt32,
    b_globals: UInt32,
    p: Tuple[UInt32, UInt32, UInt32],
    n: Tuple[UInt32, UInt32, UInt32],
    l: Tuple[UInt32, UInt32, UInt32],
    t_max: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Tint and normal-incidence Fresnel loss of the glass on a straight line to the sun, a point, a spot or a
    tube. A bent path can never reach those lights, so they shine straight through as in the raster renderer.
    Each surface keeps `sqrt(tint) * (1 - F0)`. Eight surfaces are followed."""
    var tr = s.fvar(s.float(1.0))
    var tg = s.fvar(s.float(1.0))
    var tb = s.fvar(s.float(1.0))
    var t0 = s.fvar(s.float(0.002))
    var ro = s.vec3(
        s.fma(n[0], s.float(0.004), p[0]), s.fma(n[1], s.float(0.004), p[1]), s.fma(n[2], s.float(0.004), p[2])
    )
    var rd = s.vec3(l[0], l[1], l[2])
    var n_glass = s.umin(
        s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_GLASS_COUNT_WORD))), s.uint(UInt32(AAA_MAX_GLASS_MATERIALS))
    )
    var k_v = s.uvar(s.uint(0))
    s.begin_if(s.ine(n_glass, s.uint(0)))
    s.begin_loop()
    s.break_if(s.uge(s.load_u(k_v), s.uint(8)))
    var rq = s.ray_query_var()
    s.ray_query_init(rq, tlas_var, s.uint(RAY_FLAG_OPAQUE_KHR), s.uint(AAA_RT_MASK_GLASS), ro, s.load_f(t0), rd, t_max)
    s.begin_loop()
    s.break_if(s.logical_not(s.ray_query_proceed(rq)))
    s.end_loop()
    s.break_if(s.ieq(s.ray_query_committed_type(rq), s.uint(0)))
    var inst = s.ray_query_committed_instance_id(rq)
    var mat_id = s.bit_and(
        s.load_word(b_instances, s.iadd(s.imul(inst, s.uint(UInt32(AAA_INSTANCE_WORDS))), s.uint(39))), s.uint(0xFFFF)
    )
    var gi_v = s.uvar(s.uint(0))
    s.store(gi_v, s.uint(0))
    s.begin_loop()
    var gi = s.load_u(gi_v)
    s.break_if(s.uge(gi, n_glass))
    var e = s.iadd(s.uint(UInt32(AAA_GLOBALS_GLASS_TABLE_WORD)), s.imul(gi, s.uint(UInt32(AAA_GLASS_ENTRY_WORDS))))
    s.begin_if(s.ieq(s.bit_and(s.load_word(b_globals, e), s.uint(0xFFFF)), mat_id))
    var ior = s.load_float(b_globals, s.iadd(e, s.uint(1)))
    var r0 = s.fdiv(s.fsub(ior, s.float(1.0)), s.fadd(ior, s.float(1.0)))
    var keep = s.fsub(s.float(1.0), s.fmul(r0, r0))
    s.store(tr, s.fmul(s.load_f(tr), s.fmul(keep, s.fsqrt(s.load_float(b_globals, s.iadd(e, s.uint(2)))))))
    s.store(tg, s.fmul(s.load_f(tg), s.fmul(keep, s.fsqrt(s.load_float(b_globals, s.iadd(e, s.uint(3)))))))
    s.store(tb, s.fmul(s.load_f(tb), s.fmul(keep, s.fsqrt(s.load_float(b_globals, s.iadd(e, s.uint(4)))))))
    s.end_if()
    s.store(gi_v, s.iadd(gi, s.uint(1)))
    s.end_loop()
    s.store(t0, s.fadd(s.ray_query_committed_t(rq), s.float(0.0005)))
    s.store(k_v, s.iadd(s.load_u(k_v), s.uint(1)))
    s.end_loop()
    s.end_if()
    return (s.load_f(tr), s.load_f(tg), s.load_f(tb))


def _pt_build_ortho_basis(
    mut s: AaaSpirvModule,
    dx: UInt32,
    dy: UInt32,
    dz: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32, UInt32]:
    var up_is_y = s.flt(s.fabs(dy), s.float(0.92))
    var hx = s.select_f(up_is_y, s.float(0.0), s.float(1.0))
    var hy = s.select_f(up_is_y, s.float(1.0), s.float(0.0))
    var t_raw = emit_vec3_cross(s, hx, hy, s.float(0.0), dx, dy, dz)
    var tang = emit_vec3_normalize(s, t_raw[0], t_raw[1], t_raw[2])
    var bitan = emit_vec3_cross(s, dx, dy, dz, tang[0], tang[1], tang[2])
    return (tang[0], tang[1], tang[2], bitan[0], bitan[1], bitan[2])


def _pt_brushed_frame(
    mut s: AaaSpirvModule, n: Tuple[UInt32, UInt32, UInt32], tu: Tuple[UInt32, UInt32, UInt32], amount: UInt32, angle: UInt32, rough: UInt32
) -> List[UInt32]:
    """Tangent along the brushing, bitangent, and the two highlight widths (`flint.prisma.trace.finish`)."""
    var k = emit_vec3_dot(s, tu[0], tu[1], tu[2], n[0], n[1], n[2])
    var fx = s.fsub(tu[0], s.fmul(n[0], k))
    var fy = s.fsub(tu[1], s.fmul(n[1], k))
    var fz = s.fsub(tu[2], s.fmul(n[2], k))
    var len2 = emit_vec3_dot(s, fx, fy, fz, fx, fy, fz)
    var flat = s.fgt(len2, s.float(1.0e-20))
    var inv = s.inverse_sqrt(s.nmax(s.float(1.0e-20), len2))
    var any = _pt_build_ortho_basis(s, n[0], n[1], n[2])
    var ux = s.select_f(flat, s.fmul(fx, inv), any[0])
    var uy = s.select_f(flat, s.fmul(fy, inv), any[1])
    var uz = s.select_f(flat, s.fmul(fz, inv), any[2])
    var w = emit_vec3_cross(s, n[0], n[1], n[2], ux, uy, uz)
    var c = s.fcos(angle)
    var sn = s.fsin(angle)
    var t = emit_vec3_normalize(s, s.fma(ux, c, s.fmul(w[0], sn)), s.fma(uy, c, s.fmul(w[1], sn)), s.fma(uz, c, s.fmul(w[2], sn)))
    var b = emit_vec3_cross(s, n[0], n[1], n[2], t[0], t[1], t[2])
    var a = s.fmul(rough, rough)
    var aspect = s.fsqrt(s.fsub(s.float(1.0), s.fmul(s.float(0.9), s.nclamp(amount, s.float(0.0), s.float(1.0)))))
    return [
        t[0], t[1], t[2], b[0], b[1], b[2], s.nmax(s.float(0.004), s.fmul(a, aspect)), s.nmax(s.float(0.004), s.fdiv(a, aspect)),
    ]


def _pt_visible_normal(
    mut s: AaaSpirvModule, n: Tuple[UInt32, UInt32, UInt32], v: Tuple[UInt32, UInt32, UInt32], a: UInt32, u1: UInt32, u2: UInt32
) -> Tuple[UInt32, UInt32, UInt32]:
    """GGX normal as seen from `v` (spherical caps, Dupuy and Benyoub 2023)."""
    var b = _pt_build_ortho_basis(s, n[0], n[1], n[2])
    var vz = s.nmax(s.float(1.0e-4), emit_vec3_dot(s, v[0], v[1], v[2], n[0], n[1], n[2]))
    var w = emit_vec3_normalize(
        s, s.fmul(a, emit_vec3_dot(s, v[0], v[1], v[2], b[0], b[1], b[2])), s.fmul(a, emit_vec3_dot(s, v[0], v[1], v[2], b[3], b[4], b[5])), vz
    )
    var phi = s.fmul(u2, s.float(6.283185307))
    var z = s.fma(s.fsub(s.float(1.0), u1), s.fadd(s.float(1.0), w[2]), s.fneg(w[2]))
    var r = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(z, z))))
    var h = emit_vec3_normalize(
        s, s.fmul(a, s.fma(r, s.fcos(phi), w[0])), s.fmul(a, s.fma(r, s.fsin(phi), w[1])), s.nmax(s.float(1.0e-5), s.fadd(z, w[2]))
    )
    return emit_vec3_normalize(
        s,
        s.fma(b[0], h[0], s.fma(b[3], h[1], s.fmul(n[0], h[2]))),
        s.fma(b[1], h[0], s.fma(b[4], h[1], s.fmul(n[1], h[2]))),
        s.fma(b[2], h[0], s.fma(b[5], h[1], s.fmul(n[2], h[2]))),
    )


def _pt_glass_entry(mut s: AaaSpirvModule, b_globals: UInt32, mat_id: UInt32) -> UInt32:
    """Word offset of the material's glass table entry, or 0xFFFFFFFF."""
    var n_glass = s.umin(s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_GLASS_COUNT_WORD))), s.uint(UInt32(AAA_MAX_GLASS_MATERIALS)))
    var g_entry = s.uvar(s.uint(0xFFFFFFFF))
    s.store(g_entry, s.uint(0xFFFFFFFF))
    var gi_v = s.uvar(s.uint(0))
    s.store(gi_v, s.uint(0))
    s.begin_loop()
    var gi = s.load_u(gi_v)
    s.break_if(s.uge(gi, n_glass))
    var e_off = s.iadd(s.uint(UInt32(AAA_GLOBALS_GLASS_TABLE_WORD)), s.imul(gi, s.uint(UInt32(AAA_GLASS_ENTRY_WORDS))))
    s.begin_if(s.ieq(s.bit_and(s.load_word(b_globals, e_off), s.uint(0xFFFF)), mat_id))
    s.store(g_entry, e_off)
    s.break_if(s.ieq(s.uint(1), s.uint(1)))
    s.end_if()
    s.store(gi_v, s.iadd(gi, s.uint(1)))
    s.end_loop()
    return s.load_u(g_entry)


def _pt_extras(mut s: AaaSpirvModule, b_hist: UInt32, off: UInt32, mat_id: UInt32) -> List[UInt32]:
    """`[anisotropy, angle, scatter per metre, forwardness]` of a material (zeros without a table)."""
    var has = s.logical_and(s.ine(off, s.uint(0)), s.ult(mat_id, s.uint(UInt32(PT_EXTRA_MATERIALS))))
    var out = List[UInt32]()
    for _ in range(PT_EXTRA_WORDS):
        var e = s.fvar(s.float(0.0))
        s.store(e, s.float(0.0))
        out.append(e)
    s.begin_if(has)
    for k in range(PT_EXTRA_WORDS):
        s.store(out[k], s.load_float(b_hist, s.iadd(off, s.iadd(s.imul(mat_id, s.uint(UInt32(PT_EXTRA_WORDS))), s.uint(UInt32(k))))))
    s.end_if()
    var vals = List[UInt32]()
    for k in range(PT_EXTRA_WORDS):
        vals.append(s.load_f(out[k]))
    return vals^


def _pt_absorb(mut s: AaaSpirvModule, tint: UInt32, optical: UInt32) -> UInt32:
    return s.exp2(s.fmul(s.log2(s.nmax(tint, s.float(1.0e-3))), optical))


def _pt_scatter_inside(
    mut s: AaaSpirvModule,
    b_globals: UInt32,
    e_base: UInt32,
    extra: List[UInt32],
    rnd: PtSampler,
    o: Tuple[UInt32, UInt32, UInt32],
    d: Tuple[UInt32, UInt32, UInt32],
    h_t: UInt32,
    front: UInt32,
    tp: Tuple[UInt32, UInt32, UInt32],
    ro: Tuple[UInt32, UInt32, UInt32],
    rd: Tuple[UInt32, UInt32, UInt32],
) -> UInt32:
    """Free flight through a cloudy body. True (as a variable) when the ray scattered before reaching the surface:
    `ro` and `rd` then hold the new ray (Henyey-Greenstein) and `tp` the absorption up to there."""
    var done = s.uvar(s.uint(0))
    s.store(done, s.uint(0))
    var sigma = extra[2]
    s.begin_if(s.logical_and(s.fgt(sigma, s.float(0.0)), s.ieq(front, s.uint(0))))
    var u_t = _pt_rand2(s, rnd, 12)[0]
    var t = s.fdiv(s.fmul(s.log2(s.fsub(s.float(1.0), u_t)), s.float(-0.69314718)), sigma)
    s.begin_if(s.flt(t, h_t))
    s.store(done, s.uint(1))
    var optical = s.fmul(t, s.load_float(b_globals, s.iadd(e_base, s.uint(6))))
    s.store(tp[0], s.fmul(s.load_f(tp[0]), _pt_absorb(s, s.load_float(b_globals, s.iadd(e_base, s.uint(2))), optical)))
    s.store(tp[1], s.fmul(s.load_f(tp[1]), _pt_absorb(s, s.load_float(b_globals, s.iadd(e_base, s.uint(3))), optical)))
    s.store(tp[2], s.fmul(s.load_f(tp[2]), _pt_absorb(s, s.load_float(b_globals, s.iadd(e_base, s.uint(4))), optical)))
    s.store(ro[0], s.fma(d[0], t, o[0])); s.store(ro[1], s.fma(d[1], t, o[1])); s.store(ro[2], s.fma(d[2], t, o[2]))
    var g = extra[3]
    var u = _pt_rand2(s, rnd, 13)
    var even = s.fsub(s.float(1.0), s.fmul(s.float(2.0), u[0]))
    var safe_g = s.select_f(s.flt(s.fabs(g), s.float(0.01)), s.float(0.01), g)
    var q = s.fdiv(s.fsub(s.float(1.0), s.fmul(g, g)), s.fadd(s.fsub(s.float(1.0), g), s.fmul(s.fmul(s.float(2.0), g), u[0])))
    var lobed = s.fdiv(s.fsub(s.fma(g, g, s.float(1.0)), s.fmul(q, q)), s.fmul(s.float(2.0), safe_g))
    var c = s.nclamp(s.select_f(s.flt(s.fabs(g), s.float(0.01)), even, lobed), s.float(-1.0), s.float(1.0))
    var sn = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(c, c))))
    var phi = s.fmul(u[1], s.float(6.283185307))
    var x = s.fmul(sn, s.fcos(phi))
    var y = s.fmul(sn, s.fsin(phi))
    var b = _pt_build_ortho_basis(s, d[0], d[1], d[2])
    var nd = emit_vec3_normalize(
        s, s.fma(b[0], x, s.fma(b[3], y, s.fmul(d[0], c))), s.fma(b[1], x, s.fma(b[4], y, s.fmul(d[1], c))), s.fma(b[2], x, s.fma(b[5], y, s.fmul(d[2], c)))
    )
    s.store(rd[0], nd[0]); s.store(rd[1], nd[1]); s.store(rd[2], nd[2])
    s.end_if()
    s.end_if()
    return done


def _pt_glass_interface(
    mut s: AaaSpirvModule,
    b_globals: UInt32,
    e_base: UInt32,
    turn: UInt32,
    rnd: PtSampler,
    cur: Tuple[UInt32, UInt32, UInt32],
    macro: Tuple[UInt32, UInt32, UInt32],
    gn: Tuple[UInt32, UInt32, UInt32],
    p: Tuple[UInt32, UInt32, UInt32],
    h_t: UInt32,
    front: UInt32,
    band: UInt32,
    tp: Tuple[UInt32, UInt32, UInt32],
    ro: Tuple[UInt32, UInt32, UInt32],
    rd: Tuple[UInt32, UInt32, UInt32],
    special: Bool = True,
) -> UInt32:
    """One glass surface for camera paths and photons alike: absorption on the way out, dispersion, exact Fresnel,
    and reflection or refraction chosen at random. Updates `tp`, `ro`, `rd` and `band`; returns the roughness."""
    var cur_dx = cur[0]; var cur_dy = cur[1]; var cur_dz = cur[2]
    var gnx = gn[0]; var gny = gn[1]; var gnz = gn[2]
    var hx = p[0]; var hy = p[1]; var hz = p[2]
    var tp_r = tp[0]; var tp_g = tp[1]; var tp_b = tp[2]
    var ro_x = ro[0]; var ro_y = ro[1]; var ro_z = ro[2]
    var rd_x = rd[0]; var rd_y = rd[1]; var rd_z = rd[2]
    var ior_mid = s.load_float(b_globals, s.iadd(e_base, s.uint(1)))
    var spread = s.fmul(
        s.float_from_uint(s.shr(s.load_word(b_globals, e_base), s.uint(16))), s.float(AAA_GLASS_MAX_DISPERSION / 65535.0)
    )
    # The first dispersive surface commits the path to one of three wavelengths at three times the weight.
    # Consecutive samples of a pixel take turns, so every multiple of three samples is balanced.
    s.begin_if(s.logical_and(s.fgt(spread, s.float(0.0)), s.ieq(s.load_u(band), s.uint(3))))
    var pick = s.umod(turn, s.uint(3))
    s.store(band, pick)
    s.store(tp_r, s.fmul(s.load_f(tp_r), s.select_f(s.ieq(pick, s.uint(0)), s.float(3.0), s.float(0.0))))
    s.store(tp_g, s.fmul(s.load_f(tp_g), s.select_f(s.ieq(pick, s.uint(1)), s.float(3.0), s.float(0.0))))
    s.store(tp_b, s.fmul(s.load_f(tp_b), s.select_f(s.ieq(pick, s.uint(2)), s.float(3.0), s.float(0.0))))
    s.end_if()
    # Cauchy index at 650, 532 and 460 nm around the authored mid-spectrum value.
    var shift = s.select_f(
        s.ieq(s.load_u(band), s.uint(0)), s.float(-0.494),
        s.select_f(s.ieq(s.load_u(band), s.uint(2)), s.float(0.506), s.float(0.0)),
    )
    var ior = s.nmax(s.float(1.0), s.fma(spread, shift, ior_mid))
    var tint_r = s.load_float(b_globals, s.iadd(e_base, s.uint(2)))
    var tint_g = s.load_float(b_globals, s.iadd(e_base, s.uint(3)))
    var tint_b = s.load_float(b_globals, s.iadd(e_base, s.uint(4)))
    var density = s.load_float(b_globals, s.iadd(e_base, s.uint(6)))
    var glass_rough = s.load_float(b_globals, s.iadd(e_base, s.uint(7)))

    var entering = s.ine(front, s.uint(0))
    # Beer-Lambert volumetric absorption on exit segments (or surface tint on thin zero-density sheets)
    s.begin_if(s.logical_not(entering))
    var thick = s.fmul(h_t, density)
    var thin_sh = s.fle(thick, s.float(1.0e-5))
    var tr_r = s.select_f(thin_sh, tint_r, s.exp2(s.fmul(s.log2(s.nmax(tint_r, s.float(1.0e-3))), thick)))
    var tr_g = s.select_f(thin_sh, tint_g, s.exp2(s.fmul(s.log2(s.nmax(tint_g, s.float(1.0e-3))), thick)))
    var tr_b = s.select_f(thin_sh, tint_b, s.exp2(s.fmul(s.log2(s.nmax(tint_b, s.float(1.0e-3))), thick)))
    s.store(tp_r, s.fmul(s.load_f(tp_r), tr_r))
    s.store(tp_g, s.fmul(s.load_f(tp_g), tr_g))
    s.store(tp_b, s.fmul(s.load_f(tp_b), tr_b))
    s.end_if()

    var eta = s.select_f(entering, s.fdiv(s.float(1.0), ior), ior)
    # Frosted surface: refract and reflect at a visible microfacet normal. Below 0.05 the surface is polished.
    var nx = macro[0]
    var ny = macro[1]
    var nz = macro[2]
    var frosted = s.fgt(glass_rough, s.float(0.05))
    var a_g = s.nmax(s.float(0.004), s.fmul(glass_rough, glass_rough))
    if special:
        var u_m = _pt_rand2(s, rnd, 15)
        var micro = _pt_visible_normal(s, macro, (s.fneg(cur_dx), s.fneg(cur_dy), s.fneg(cur_dz)), a_g, u_m[0], u_m[1])
        nx = s.select_f(frosted, micro[0], macro[0])
        ny = s.select_f(frosted, micro[1], macro[1])
        nz = s.select_f(frosted, micro[2], macro[2])
    var cos_i = s.nclamp(s.fneg(emit_vec3_dot(s, cur_dx, cur_dy, cur_dz, nx, ny, nz)), s.float(0.0), s.float(1.0))
    var sin2_t = s.fmul(s.fmul(eta, eta), s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(cos_i, cos_i))))
    var k_snell = s.fsub(s.float(1.0), sin2_t)
    var is_tir = s.flt(k_snell, s.float(0.0))
    # Unpolarized Fresnel reflectance, exact on both sides of the surface (`flint.prisma.optics.dielectric`).
    var cos_t = s.fsqrt(s.nmax(s.float(0.0), k_snell))
    var rs_d = s.fdiv(s.fsub(s.fmul(eta, cos_i), cos_t), s.nmax(s.float(1.0e-7), s.fadd(s.fmul(eta, cos_i), cos_t)))
    var rp_d = s.fdiv(s.fsub(s.fmul(eta, cos_t), cos_i), s.nmax(s.float(1.0e-7), s.fadd(s.fmul(eta, cos_t), cos_i)))
    var fres_d = s.nmin(s.float(1.0), s.fmul(s.float(0.5), s.fma(rs_d, rs_d, s.fmul(rp_d, rp_d))))
    var u_fres = _pt_rand2(s, rnd, 11)[0]
    var do_refl = s.logical_or(is_tir, s.flt(u_fres, fres_d))

    var eps_g = s.float(0.002)
    s.begin_if(do_refl)
    var two_ci = s.fmul(s.float(2.0), cos_i)
    var rr_d = emit_vec3_normalize(
        s,
        s.fma(nx, two_ci, cur_dx),
        s.fma(ny, two_ci, cur_dy),
        s.fma(nz, two_ci, cur_dz),
    )
    s.store(ro_x, s.fma(gnx, eps_g, hx))
    s.store(ro_y, s.fma(gny, eps_g, hy))
    s.store(ro_z, s.fma(gnz, eps_g, hz))
    s.store(rd_x, rr_d[0]); s.store(rd_y, rr_d[1]); s.store(rd_z, rr_d[2])
    s.begin_else()
    var sq_k = s.fsqrt(s.nmax(s.float(0.0), k_snell))
    var n_scale = s.fsub(s.fmul(eta, cos_i), sq_k)
    var rt_d = emit_vec3_normalize(
        s,
        s.fma(cur_dx, eta, s.fmul(nx, n_scale)),
        s.fma(cur_dy, eta, s.fmul(ny, n_scale)),
        s.fma(cur_dz, eta, s.fmul(nz, n_scale)),
    )
    s.store(ro_x, s.fsub(hx, s.fmul(gnx, eps_g)))
    s.store(ro_y, s.fsub(hy, s.fmul(gny, eps_g)))
    s.store(ro_z, s.fsub(hz, s.fmul(gnz, eps_g)))
    s.store(rd_x, rt_d[0]); s.store(rd_y, rt_d[1]); s.store(rd_z, rt_d[2])
    s.end_if()
    if special:
        s.begin_if(frosted)
        # Shadowing of the way out; a direction on the wrong side of the surface is lost
        var out_n = emit_vec3_dot(s, s.load_f(rd_x), s.load_f(rd_y), s.load_f(rd_z), macro[0], macro[1], macro[2])
        var side_ok = s.select_f(do_refl, out_n, s.fneg(out_n))
        var g1o = s.fdiv(
            s.fmul(s.float(2.0), side_ok),
            s.nmax(s.float(1.0e-4), s.fadd(side_ok, s.fsqrt(s.fma(s.fmul(a_g, a_g), s.fsub(s.float(1.0), s.fmul(side_ok, side_ok)), s.fmul(side_ok, side_ok))))),
        )
        var keep = s.select_f(s.fgt(side_ok, s.float(1.0e-4)), g1o, s.float(0.0))
        s.store(tp_r, s.fmul(s.load_f(tp_r), keep))
        s.store(tp_g, s.fmul(s.load_f(tp_g), keep))
        s.store(tp_b, s.fmul(s.load_f(tp_b), keep))
        s.end_if()
    return glass_rough


def _pt_cache_find(
    mut s: AaaSpirvModule,
    b_hist: UInt32,
    off: UInt32,
    p: Tuple[UInt32, UInt32, UInt32],
    n: Tuple[UInt32, UInt32, UInt32],
    cam: Tuple[UInt32, UInt32, UInt32],
    frame: UInt32,
    rng: UInt32,
    claim: Bool,
) -> UInt32:
    """Word offset of the cache cell around `p`, or 0. Cells are cubes of 1 to 2% of the distance to the camera, one
    for each main direction of the normal, kept in a hash table with four probes (after spatial hashing, Binder et
    al. 2018). The position is jittered by half a cell, which hides the borders. `claim` takes a free or stale slot."""
    var dx = s.fsub(p[0], cam[0]); var dy = s.fsub(p[1], cam[1]); var dz = s.fsub(p[2], cam[2])
    var dist = s.fsqrt(s.fadd(emit_vec3_dot(s, dx, dy, dz, dx, dy, dz), s.float(1.0e-6)))
    var level = s.nclamp(s.ffloor(s.log2(s.fmul(dist, s.float(0.02)))), s.float(-8.0), s.float(8.0))
    var inv = s.exp2(s.fneg(level))
    var r0 = emit_pcg_hash_f01(s, rng)
    var r1 = emit_pcg_hash_f01(s, r0[0])
    var r2 = emit_pcg_hash_f01(s, r1[0])

    def cell(mut s: AaaSpirvModule, x: UInt32, inv: UInt32, r: UInt32) -> UInt32:
        return s.uint_from_float(s.ffloor(s.fadd(s.fma(x, inv, s.float(1048576.0)), s.fsub(r, s.float(0.5)))))

    var a = cell(s, p[0], inv, r0[1])
    var b = cell(s, p[1], inv, r1[1])
    var c = cell(s, p[2], inv, r2[1])
    var ax = s.fabs(n[0]); var ay = s.fabs(n[1]); var az = s.fabs(n[2])
    var is_x = s.logical_and(s.fge(ax, ay), s.fge(ax, az))
    var is_y = s.logical_and(s.logical_not(is_x), s.fge(ay, az))
    var side = s.select_u(is_x, s.uint(0), s.select_u(is_y, s.uint(2), s.uint(4)))
    var main = s.select_f(is_x, n[0], s.select_f(is_y, n[1], n[2]))
    side = s.bit_or(s.bit_or(side, s.select_u(s.flt(main, s.float(0.0)), s.uint(1), s.uint(0))), s.shl(s.uint_from_float(s.fadd(level, s.float(8.0))), s.uint(3)))
    var h = emit_pcg_hash_f01(s, a)[0]
    h = emit_pcg_hash_f01(s, s.bit_xor(s.imul(h, s.uint(0x9E3779B9)), b))[0]
    h = emit_pcg_hash_f01(s, s.bit_xor(s.imul(h, s.uint(0x9E3779B9)), c))[0]
    h = emit_pcg_hash_f01(s, s.bit_xor(s.imul(h, s.uint(0x9E3779B9)), side))[0]
    var key = s.bit_or(emit_pcg_hash_f01(s, s.bit_xor(h, s.uint(0x7F4A7C15)))[0], s.uint(1))
    var found = s.uvar(s.uint(0))
    for probe in range(4):
        var at = s.iadd(off, s.imul(s.bit_and(s.iadd(h, s.uint(UInt32(probe))), s.uint(UInt32(PT_CACHE_SLOTS - 1))), s.uint(UInt32(PT_CACHE_WORDS))))
        s.begin_if(s.ieq(s.load_u(found), s.uint(0)))
        var k = s.load_word(b_hist, at)
        s.begin_if(s.ieq(k, key))
        s.store(found, at)
        s.end_if()
        if claim:
            var stale = s.ult(s.uint(120), s.isub(frame, s.load_word(b_hist, s.iadd(at, s.uint(5)))))
            s.begin_if(s.logical_and(s.ine(k, key), s.logical_or(s.ieq(k, s.uint(0)), stale)))
            s.store_word(b_hist, at, key)
            s.store_float(b_hist, s.iadd(at, s.uint(4)), s.float(0.0))
            s.store(found, at)
            s.end_if()
        s.end_if()
    return s.load_u(found)


def _pt_reuse_paths(
    mut s: AaaSpirvModule,
    tlas_var: UInt32,
    b_verts: UInt32,
    b_indices: UInt32,
    b_instances: UInt32,
    b_materials: UInt32,
    b_globals: UInt32,
    b_hist: UInt32,
    bindless_arr: Tuple[UInt32, UInt32],
    reuse: UInt32,
    pt_flags: UInt32,
    pix: UInt32,
    w_u: UInt32,
    h_u: UInt32,
    fw: UInt32,
    fh: UInt32,
    rs: UInt32,
    res: PtReservoir,
    x1: List[UInt32],
    x1m: List[UInt32],
    x1_f: List[UInt32],
    x2p: List[UInt32],
    kept: List[UInt32],
    rad: Tuple[UInt32, UInt32, UInt32],
    prim: Tuple[UInt32, UInt32, UInt32],
):
    """Merges this pixel's new path with reservoirs of the previous frame and shades the survivor.

    Each old reservoir gets the pairwise weight of generalized resampled importance sampling, with a shadow ray in
    both directions, so the result keeps the brightness of plain path tracing while the camera moves. The renderer
    drops the old reservoirs when anything else changes."""
    s.begin_if(reuse)
    var cur = s.iadd(s.push_word(11), s.imul(pix, s.uint(UInt32(PT_RESERVOIR_WORDS))))
    s.store_word(b_hist, s.iadd(cur, s.uint(8)), s.uint(0))
    var state = s.load_u(rs)
    s.begin_if(s.ine(state, s.uint(0)))
    var p = (s.load_f(x1[0]), s.load_f(x1[1]), s.load_f(x1[2]))
    var n = (s.load_f(x1[3]), s.load_f(x1[4]), s.load_f(x1[5]))
    var gn = (s.load_f(x1[6]), s.load_f(x1[7]), s.load_f(x1[8]))
    var v = (s.load_f(x1[9]), s.load_f(x1[10]), s.load_f(x1[11]))
    var m = List[UInt32]()
    for k in range(19):
        m.append(s.load_f(x1m[k]))
    for k in range(15, len(x1)):
        m.append(s.load_f(x1[k]))
    # The path beyond x1 joins the lights sampled at x1
    s.begin_if(s.ieq(state, s.uint(2)))
    var suffix = (s.load_f(rad[0]), s.load_f(rad[1]), s.load_f(rad[2]))
    var x2 = (s.load_f(x2p[0]), s.load_f(x2p[1]), s.load_f(x2p[2]))
    var x2n = (s.load_f(x2p[3]), s.load_f(x2p[4]), s.load_f(x2p[5]))
    _pt_offer(
        s, res, x2, x2n, suffix, s.uint(1),
        _pt_luma(s, s.fmul(s.load_f(x1_f[0]), suffix[0]), s.fmul(s.load_f(x1_f[1]), suffix[1]), s.fmul(s.load_f(x1_f[2]), suffix[2])),
    )
    s.end_if()
    s.begin_if(s.logical_or(s.ieq(state, s.uint(1)), s.ieq(state, s.uint(2))))
    s.store(rad[0], s.load_f(kept[0])); s.store(rad[1], s.load_f(kept[1])); s.store(rad[2], s.load_f(kept[2]))
    s.end_if()

    def shade(
        mut s: AaaSpirvModule, n: Tuple[UInt32, UInt32, UInt32], v: Tuple[UInt32, UInt32, UInt32], m: List[UInt32],
        gn: Tuple[UInt32, UInt32, UInt32], c: Tuple[UInt32, UInt32, UInt32, UInt32, UInt32], lo: Tuple[UInt32, UInt32, UInt32],
    ) -> Tuple[UInt32, UInt32, UInt32]:
        var brushed = List[UInt32]()
        for k in range(19, len(m)):
            brushed.append(m[k])
        var wide = emit_ggx_stretched(s, n, brushed, v, (c[0], c[1], c[2])) if len(brushed) == 8 else List[UInt32]()
        var f = emit_bsdf_eval_spv(
            s, n[0], n[1], n[2], v[0], v[1], v[2], c[0], c[1], c[2], m[0], m[1], m[2], m[3], m[4], m[5], s.float(1.0),
            m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14], m[15], m[16], m[17], m[18], stretched=wide,
        )
        var front = s.logical_and(
            s.fgt(emit_vec3_dot(s, n[0], n[1], n[2], c[0], c[1], c[2]), s.float(1.0e-4)),
            s.fgt(emit_vec3_dot(s, gn[0], gn[1], gn[2], c[0], c[1], c[2]), s.float(1.0e-4)),
        )
        var g = s.select_f(front, c[4], s.float(0.0))
        return (s.fmul(s.fmul(f[0], lo[0]), g), s.fmul(s.fmul(f[1], lo[1]), g), s.fmul(s.fmul(f[2], lo[2]), g))

    var y0 = (s.load_f(res.y[0]), s.load_f(res.y[1]), s.load_f(res.y[2]))
    var yn0 = (s.load_f(res.yn[0]), s.load_f(res.yn[1]), s.load_f(res.yn[2]))
    var lo0 = (s.load_f(res.lo[0]), s.load_f(res.lo[1]), s.load_f(res.lo[2]))
    var kind0 = s.load_u(res.kind)
    var c0 = _pt_connect(s, p, y0, yn0, kind0)
    var e0 = shade(s, n, v, m, gn, c0, lo0)
    var pick = List[UInt32]()  # contribution over W of the survivor
    pick.append(s.fvar(e0[0])); pick.append(s.fvar(e0[1])); pick.append(s.fvar(e0[2]))
    var t0 = _pt_luma(s, e0[0], e0[1], e0[2])
    var target = s.fvar(t0)
    var some0 = s.logical_and(s.fgt(t0, s.float(1.0e-12)), s.fgt(s.load_f(res.wsum), s.float(0.0)))
    var w0 = s.select_f(some0, s.load_f(res.wsum), s.float(0.0))
    var alb = (m[0], m[1], m[2])
    var a0 = _pt_simple_target(s, n, v, alb, m[7], m[6], (c0[0], c0[1], c0[2]), c0[4], lo0)

    # Reservoirs of the previous frame: the pixel this surface came from, and two near it
    var clip = emit_mat4_mul_point(s, b_globals, s.uint(16), s.load_f(prim[0]), s.load_f(prim[1]), s.load_f(prim[2]))
    var iw = s.fdiv(s.float(1.0), s.nmax(s.float(1.0e-4), clip[3]))
    var fx = s.fmul(s.fma(s.fmul(clip[0], iw), s.float(0.5), s.float(0.5)), fw)
    var fy = s.fmul(s.fma(s.fmul(clip[1], iw), s.float(-0.5), s.float(0.5)), fh)
    var usable = s.logical_and(s.ine(s.bit_and(pt_flags, s.uint(AAA_PT_FLAG_REUSE_HISTORY)), s.uint(0)), s.fgt(clip[3], s.float(1.0e-4)))
    var bases = List[UInt32]()
    var conf = List[UInt32]()
    var total = s.fvar(s.float(1.0))
    for k in range(PT_REUSE_NEIGHBOURS):
        var qx = fx
        var qy = fy
        if k > 0:
            var u0 = emit_pcg_hash_f01(s, s.load_u(res.rng))
            var u1 = emit_pcg_hash_f01(s, u0[0])
            s.store(res.rng, u1[0])
            var rad_px = s.fmul(s.fsqrt(u0[1]), s.float(18.0))
            var ang = s.fmul(u1[1], s.float(6.283185307))
            qx = s.fma(rad_px, s.fcos(ang), fx)
            qy = s.fma(rad_px, s.fsin(ang), fy)
        var inside = s.logical_and(
            s.logical_and(s.fge(qx, s.float(0.0)), s.flt(qx, fw)), s.logical_and(s.fge(qy, s.float(0.0)), s.flt(qy, fh))
        )
        var ok = s.logical_and(usable, inside)
        var ix = s.umin(s.saturate_uint(qx), s.isub(w_u, s.uint(1)))
        var iy = s.umin(s.saturate_uint(qy), s.isub(h_u, s.uint(1)))
        var base = s.iadd(s.push_word(12), s.imul(s.iadd(s.imul(iy, w_u), ix), s.uint(UInt32(PT_RESERVOIR_WORDS))))
        var c_v = s.fvar(s.float(0.0))
        s.begin_if(ok)
        var qn = _pt_unpack_unit(s, s.load_word(b_hist, s.iadd(base, s.uint(12))))
        var alike = s.fgt(emit_vec3_dot(s, n[0], n[1], n[2], qn[0], qn[1], qn[2]), s.float(0.7))
        var frames = s.float_from_uint(s.bit_and(s.load_word(b_hist, s.iadd(base, s.uint(8))), s.uint(255)))
        s.store(c_v, s.select_f(alike, s.nmin(frames, s.float(PT_REUSE_CAP)), s.float(0.0)))
        s.end_if()
        s.store(total, s.fadd(s.load_f(total), s.load_f(c_v)))
        bases.append(base)
        conf.append(c_v)
    var all_c = s.load_f(total)
    var old_c = s.fsub(all_c, s.float(1.0))
    var inv_c = s.fdiv(s.float(1.0), all_c)
    var m0 = s.fvar(inv_c)  # share of the new path
    var wsum = s.fvar(s.float(0.0))
    for k in range(PT_REUSE_NEIGHBOURS):
        var ck = s.load_f(conf[k])
        s.begin_if(s.fgt(ck, s.float(0.0)))
        var b = bases[k]

        def word(mut s: AaaSpirvModule, b_hist: UInt32, b: UInt32, i: Int) -> UInt32:
            return s.load_float(b_hist, s.iadd(b, s.uint(UInt32(i))))

        var qp = (word(s, b_hist, b, 9), word(s, b_hist, b, 10), word(s, b_hist, b, 11))
        var qn = _pt_unpack_unit(s, s.load_word(b_hist, s.iadd(b, s.uint(12))))
        var qv = _pt_unpack_unit(s, s.load_word(b_hist, s.iadd(b, s.uint(13))))
        var qa = _pt_unpack_albedo(s, s.load_word(b_hist, s.iadd(b, s.uint(14))))
        var qr = word(s, b_hist, b, 15)
        # Could that pixel have found the new path?
        s.begin_if(some0)
        var cb = _pt_connect(s, qp, y0, yn0, kind0)
        var ab = _pt_simple_target(s, qn, qv, (qa[0], qa[1], qa[2]), qa[3], qr, (cb[0], cb[1], cb[2]), cb[4], lo0)
        var seen_b = s.fvar(s.float(0.0))
        s.begin_if(s.fgt(ab, s.float(0.0)))
        s.store(seen_b, _pt_unblocked(
            s, tlas_var, b_verts, b_indices, b_instances, b_materials, bindless_arr, qp, qn, y0, yn0, kind0
        ))
        s.end_if()
        var theirs = s.fmul(old_c, s.fmul(ab, s.load_f(seen_b)))
        s.store(m0, s.fma(s.fmul(ck, inv_c), s.fdiv(a0, s.nmax(s.float(1.0e-20), s.fadd(theirs, a0))), s.load_f(m0)))
        s.end_if()
        # Its path, reconnected to this surface
        var wk = word(s, b_hist, b, 7)
        s.begin_if(s.fgt(wk, s.float(0.0)))
        var yk = (word(s, b_hist, b, 0), word(s, b_hist, b, 1), word(s, b_hist, b, 2))
        var ynk = _pt_unpack_unit(s, s.load_word(b_hist, s.iadd(b, s.uint(3))))
        var lok = (word(s, b_hist, b, 4), word(s, b_hist, b, 5), word(s, b_hist, b, 6))
        var kindk = s.bit_and(s.shr(s.load_word(b_hist, s.iadd(b, s.uint(8))), s.uint(8)), s.uint(3))
        var ck_c = _pt_connect(s, p, yk, ynk, kindk)
        var ek = shade(s, n, v, m, gn, ck_c, lok)
        var tk = _pt_luma(s, ek[0], ek[1], ek[2])
        s.begin_if(s.fgt(tk, s.float(1.0e-12)))
        var seen = _pt_unblocked(
            s, tlas_var, b_verts, b_indices, b_instances, b_materials, bindless_arr, p, n, yk, ynk, kindk
        )
        s.begin_if(s.fgt(seen, s.float(0.5)))
        var ck_q = _pt_connect(s, qp, yk, ynk, kindk)
        var own = s.fmul(old_c, _pt_simple_target(s, qn, qv, (qa[0], qa[1], qa[2]), qa[3], qr, (ck_q[0], ck_q[1], ck_q[2]), ck_q[4], lok))
        var here = _pt_simple_target(s, n, v, alb, m[7], m[6], (ck_c[0], ck_c[1], ck_c[2]), ck_c[4], lok)
        var mk = s.fmul(s.fmul(ck, inv_c), s.fdiv(own, s.nmax(s.float(1.0e-20), s.fadd(own, here))))
        var w = _pt_sanitize_nonneg(s, s.fmul(s.fmul(mk, tk), wk))
        s.store(wsum, s.fadd(s.load_f(wsum), w))
        var u = emit_pcg_hash_f01(s, s.load_u(res.rng))
        s.store(res.rng, u[0])
        s.begin_if(s.logical_and(s.fgt(w, s.float(0.0)), s.flt(s.fmul(u[1], s.load_f(wsum)), w)))
        s.store(res.y[0], yk[0]); s.store(res.y[1], yk[1]); s.store(res.y[2], yk[2])
        s.store(res.yn[0], ynk[0]); s.store(res.yn[1], ynk[1]); s.store(res.yn[2], ynk[2])
        s.store(res.lo[0], lok[0]); s.store(res.lo[1], lok[1]); s.store(res.lo[2], lok[2])
        s.store(res.kind, kindk)
        s.store(pick[0], ek[0]); s.store(pick[1], ek[1]); s.store(pick[2], ek[2])
        s.store(target, tk)
        s.end_if()
        s.end_if()
        s.end_if()
        s.end_if()
        s.end_if()

    # The new path competes last, once its share is known
    var wn = _pt_sanitize_nonneg(s, s.fmul(s.load_f(m0), w0))
    s.store(wsum, s.fadd(s.load_f(wsum), wn))
    var un = emit_pcg_hash_f01(s, s.load_u(res.rng))
    s.begin_if(s.logical_and(s.fgt(wn, s.float(0.0)), s.flt(s.fmul(un[1], s.load_f(wsum)), wn)))
    s.store(res.y[0], y0[0]); s.store(res.y[1], y0[1]); s.store(res.y[2], y0[2])
    s.store(res.yn[0], yn0[0]); s.store(res.yn[1], yn0[1]); s.store(res.yn[2], yn0[2])
    s.store(res.lo[0], lo0[0]); s.store(res.lo[1], lo0[1]); s.store(res.lo[2], lo0[2])
    s.store(res.kind, kind0)
    s.store(pick[0], e0[0]); s.store(pick[1], e0[1]); s.store(pick[2], e0[2])
    s.store(target, t0)
    s.end_if()
    var tw = s.load_f(target)
    var big_w = s.select_f(
        s.logical_and(s.fgt(tw, s.float(1.0e-12)), s.fgt(s.load_f(wsum), s.float(0.0))),
        s.fdiv(s.load_f(wsum), s.nmax(s.float(1.0e-12), tw)), s.float(0.0),
    )
    s.store(rad[0], s.fma(s.fmul(s.load_f(x1[12]), s.load_f(pick[0])), big_w, s.load_f(rad[0])))
    s.store(rad[1], s.fma(s.fmul(s.load_f(x1[13]), s.load_f(pick[1])), big_w, s.load_f(rad[1])))
    s.store(rad[2], s.fma(s.fmul(s.load_f(x1[14]), s.load_f(pick[2])), big_w, s.load_f(rad[2])))

    var frames_new = s.saturate_uint(s.fadd(s.nmin(all_c, s.float(PT_REUSE_CAP + 1.0)), s.float(0.5)))
    var out = [
        s.load_f(res.y[0]), s.load_f(res.y[1]), s.load_f(res.y[2]),
        s.bitcast_float(_pt_pack_unit(s, s.load_f(res.yn[0]), s.load_f(res.yn[1]), s.load_f(res.yn[2]))),
        s.load_f(res.lo[0]), s.load_f(res.lo[1]), s.load_f(res.lo[2]), big_w,
    ]
    for k in range(8):
        s.store_word(b_hist, s.iadd(cur, s.uint(UInt32(k))), s.bitcast_uint(out[k]))
    s.store_word(b_hist, s.iadd(cur, s.uint(8)), s.bit_or(frames_new, s.shl(s.load_u(res.kind), s.uint(8))))
    s.store_float(b_hist, s.iadd(cur, s.uint(9)), p[0])
    s.store_float(b_hist, s.iadd(cur, s.uint(10)), p[1])
    s.store_float(b_hist, s.iadd(cur, s.uint(11)), p[2])
    s.store_word(b_hist, s.iadd(cur, s.uint(12)), _pt_pack_unit(s, n[0], n[1], n[2]))
    s.store_word(b_hist, s.iadd(cur, s.uint(13)), _pt_pack_unit(s, v[0], v[1], v[2]))
    s.store_word(b_hist, s.iadd(cur, s.uint(14)), _pt_pack_albedo(s, m[0], m[1], m[2], m[7]))
    s.store_float(b_hist, s.iadd(cur, s.uint(15)), m[6])
    s.end_if()
    s.end_if()


def aaa_pathtrace_shader(enable_ray_query: Bool = True, special: Bool = True, resample: Bool = True, cached: Bool = False) -> List[UInt32]:
    """Multi-bounce Monte Carlo path tracer (`group = 8 x 8` at native `output_w x output_h`).
    Push[0]=out_w, Push[1]=out_h, Push[2]=sample_idx, Push[3]=max_bounces,
    Push[4]=accum_word_off, Push[5]=hist_out_off, Push[6]=reset_accum (0|1), Push[7]=pt_flags,
    Push[8]=denoise_guides_off, Push[9]=mean albedo + normal off (0 = off), Push[10]=restart number, Push[11]=reservoirs of this frame, Push[12]=of the last one,
    Push[13]=side table of materials (0 = none), Push[14]=photon splats (0 = none).
    `special` compiles brushed metal, frosted glass and scattering, `resample` the path reuse, `cached` the radiance
    cache (Push[15]=its offset): paths end at the third rough surface with light remembered from earlier frames. Scenes without them run
    about a third faster with a smaller shader."""
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        enable_ray_query=enable_ray_query,
         ir_only=False,
    )
    ref s = dsl.raw_module()[]

    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var b_clusters = s.buffer(BIND_AAA_CLUSTERS)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)
    var env_cube = s.sampled_image_2d(BIND_AAA_ENV_CUBE, is_cube=True)
    var brdf_lut = s.sampled_image_2d(BIND_AAA_BRDF_LUT)
    var ltc_lut = s.sampled_image_2d(BIND_AAA_LTC_LUT)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var tlas_var: UInt32 = 0
    if enable_ray_query:
        tlas_var = s.acceleration_structure(BIND_AAA_TLAS)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var sample_idx = s.push_word(2)
    var max_bounces = s.umin(s.umax(s.push_word(3), s.uint(1)), s.uint(16))
    var accum_off = s.push_word(4)
    var hist_out_off = s.push_word(5)
    var reset_accum = s.ine(s.push_word(6), s.uint(0))
    var pt_flags = s.push_word(7)
    var guide_off = s.push_word(8)
    var aov_off = s.push_word(9)
    s.return_if(s.logical_or(s.uge(px, w_u), s.uge(py, h_u)))

    # Optional early stop (`pt_adaptive_sem_tol > 0`): skip a pixel once its standard error falls below `tol`
    # times its mean, after 64 samples and with a small floor for black pixels. Biased where light is rare.
    var pix = s.iadd(s.imul(py, w_u), px)
    var acc_base = s.iadd(accum_off, s.imul(pix, s.uint(UInt32(AAA_PT_ACCUM_WORDS))))
    var adaptive_on = s.logical_and(
        s.logical_not(reset_accum),
        s.ine(s.bit_and(pt_flags, s.uint(UInt32(AAA_PT_FLAG_ADAPTIVE_SEM))), s.uint(0)),
    )
    var adaptive_tol = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_PT_ADAPTIVE_TOL_WORD)))
    var env_alias_off = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_PT_ENV_ALIAS_OFF_WORD)))
    var sem_converged = s.uvar(s.uint(0))
    var conv_var_v = s.fvar(s.float(0.0))
    s.begin_if(s.logical_and(adaptive_on, s.fgt(adaptive_tol, s.float(0.0))))
    var chk_n = _pt_sanitize_nonneg(s, s.load_float(b_hist, s.iadd(acc_base, s.uint(3))), Float32(1.0e12))
    s.begin_if(s.fge(chk_n, s.float(64.0)))
    var chk_m2 = _pt_sanitize_nonneg(s, s.load_float(b_hist, s.iadd(acc_base, s.uint(4))), Float32(1.0e24))
    var chk_ml = _pt_sanitize_nonneg(s, s.load_float(b_hist, s.iadd(acc_base, s.uint(5))), Float32(1.0e20))
    var chk_var = s.fdiv(chk_m2, s.fsub(chk_n, s.float(1.0)))
    var chk_sem2 = s.fdiv(chk_var, chk_n)
    var tol2 = s.fmul(s.fmul(adaptive_tol, adaptive_tol), s.nmax(s.float(1.0e-4), s.fmul(chk_ml, chk_ml)))
    s.begin_if(s.flt(chk_sem2, tol2))
    s.store(sem_converged, s.uint(1))
    s.store(conv_var_v, chk_var)
    s.end_if()
    s.end_if()
    s.end_if()
    var demod_albedo = s.ine(s.bit_and(pt_flags, s.uint(UInt32(AAA_PT_FLAG_DEMOD_ALBEDO))), s.uint(0))
    s.begin_if(s.ine(s.load_u(sem_converged), s.uint(0)))
    # Resolve accumulated `fin_sum / fin_cnt` from `BIND_AAA_HISTORY` back into `BIND_AAA_HDR_OUT`
    # so in-place `SotaMlDenoiser` (`PT_DENOISE`) always receives raw converged radiance, never re-filtering prior output!
    # When `AAA_PT_FLAG_DEMOD_ALBEDO` is set, restore crisp term + albedo from `b_post[1024 + pix * 8]` and demodulate cleanly.
    var c_sum_r = _pt_sanitize_nonneg(s, s.load_float(b_hist, acc_base), Float32(1.0e24))
    var c_sum_g = _pt_sanitize_nonneg(s, s.load_float(b_hist, s.iadd(acc_base, s.uint(1))), Float32(1.0e24))
    var c_sum_b = _pt_sanitize_nonneg(s, s.load_float(b_hist, s.iadd(acc_base, s.uint(2))), Float32(1.0e24))
    var c_cnt = s.nmax(s.float(1.0), _pt_sanitize_nonneg(s, s.load_float(b_hist, s.iadd(acc_base, s.uint(3))), Float32(1.0e12)))
    var c_inv = s.fdiv(s.float(1.0), c_cnt)
    var c_res_r = s.fmul(c_sum_r, c_inv)
    var c_res_g = s.fmul(c_sum_g, c_inv)
    var c_res_b = s.fmul(c_sum_b, c_inv)
    # Read persistent crisp + albedo guides from dedicated `b_hist[guide_off + pix * 6]` (never clobbered by Bloom/post-FX!)
    var c_crisp_r_v = s.fvar(s.float(0.0)); var c_crisp_g_v = s.fvar(s.float(0.0)); var c_crisp_b_v = s.fvar(s.float(0.0))
    var c_alb_r_v = s.fvar(s.float(1.0)); var c_alb_g_v = s.fvar(s.float(1.0)); var c_alb_b_v = s.fvar(s.float(1.0))
    var c_post_b = s.iadd(s.uint(1024), s.imul(pix, s.uint(8)))
    s.begin_if(s.ine(guide_off, s.uint(0)))
    var c_gb = s.iadd(guide_off, s.imul(pix, s.uint(6)))
    s.store(c_crisp_r_v, s.load_float(b_hist, c_gb))
    s.store(c_crisp_g_v, s.load_float(b_hist, s.iadd(c_gb, s.uint(1))))
    s.store(c_crisp_b_v, s.load_float(b_hist, s.iadd(c_gb, s.uint(2))))
    s.store(c_alb_r_v, s.nmax(s.float(0.03), s.load_float(b_hist, s.iadd(c_gb, s.uint(3)))))
    s.store(c_alb_g_v, s.nmax(s.float(0.03), s.load_float(b_hist, s.iadd(c_gb, s.uint(4)))))
    s.store(c_alb_b_v, s.nmax(s.float(0.03), s.load_float(b_hist, s.iadd(c_gb, s.uint(5)))))
    # Re-populate `b_post[1024 + pix * 8]` for this frame's `SotaMlDenoiser` pass
    s.store_float(b_post, c_post_b, s.load_f(c_crisp_r_v))
    s.store_float(b_post, s.iadd(c_post_b, s.uint(1)), s.load_f(c_crisp_g_v))
    s.store_float(b_post, s.iadd(c_post_b, s.uint(2)), s.load_f(c_crisp_b_v))
    s.store_float(b_post, s.iadd(c_post_b, s.uint(3)), s.load_f(c_alb_r_v))
    s.store_float(b_post, s.iadd(c_post_b, s.uint(4)), s.load_f(c_alb_g_v))
    s.store_float(b_post, s.iadd(c_post_b, s.uint(5)), s.load_f(c_alb_b_v))
    s.store_float(b_post, s.iadd(c_post_b, s.uint(6)), s.float(0.0))
    s.store_float(b_post, s.iadd(c_post_b, s.uint(7)), s.float(0.0))
    s.begin_else()
    s.store(c_crisp_r_v, s.load_float(b_post, c_post_b))
    s.store(c_crisp_g_v, s.load_float(b_post, s.iadd(c_post_b, s.uint(1))))
    s.store(c_crisp_b_v, s.load_float(b_post, s.iadd(c_post_b, s.uint(2))))
    s.store(c_alb_r_v, s.nmax(s.float(0.03), s.load_float(b_post, s.iadd(c_post_b, s.uint(3)))))
    s.store(c_alb_g_v, s.nmax(s.float(0.03), s.load_float(b_post, s.iadd(c_post_b, s.uint(4)))))
    s.store(c_alb_b_v, s.nmax(s.float(0.03), s.load_float(b_post, s.iadd(c_post_b, s.uint(5)))))
    s.end_if()
    var c_out_r = s.select_f(demod_albedo, s.fdiv(s.nmax(s.float(0.0), s.fsub(c_res_r, s.load_f(c_crisp_r_v))), s.load_f(c_alb_r_v)), c_res_r)
    var c_out_g = s.select_f(demod_albedo, s.fdiv(s.nmax(s.float(0.0), s.fsub(c_res_g, s.load_f(c_crisp_g_v))), s.load_f(c_alb_g_v)), c_res_g)
    var c_out_b = s.select_f(demod_albedo, s.fdiv(s.nmax(s.float(0.0), s.fsub(c_res_b, s.load_f(c_crisp_b_v))), s.load_f(c_alb_b_v)), c_res_b)
    var c_hdr_b = s.imul(pix, s.uint(8))
    s.store_float(b_hdr, c_hdr_b, c_out_r)
    s.store_float(b_hdr, s.iadd(c_hdr_b, s.uint(1)), c_out_g)
    s.store_float(b_hdr, s.iadd(c_hdr_b, s.uint(2)), c_out_b)
    s.store_float(b_hdr, s.iadd(c_hdr_b, s.uint(4)), s.load_f(conv_var_v))
    var c_hout = s.iadd(hist_out_off, s.imul(pix, s.uint(4)))
    s.store_float(b_hist, c_hout, c_res_r)
    s.store_float(b_hist, s.iadd(c_hout, s.uint(1)), c_res_g)
    s.store_float(b_hist, s.iadd(c_hout, s.uint(2)), c_res_b)
    s.end_if()
    s.return_if(s.ine(s.load_u(sem_converged), s.uint(0)))

    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)

    # One seed per pixel and per restart. Without the restart number a moving camera would draw the same
    # noise in every frame and a temporal filter could not remove it.
    var seed_a = emit_pcg_hash_f01(s, s.bit_xor(px, s.imul(s.push_word(10), s.uint(0x2545F491))))[0]
    var seed_b = emit_pcg_hash_f01(s, s.iadd(seed_a, s.imul(py, s.uint(0x9E3779B9))))[0]
    var rnd = PtSampler(sample_idx, seed_b, s.uvar(s.uint(0)))

    # Load current camera basis (`b_globals[32..46]`)
    var cpos_x = s.fvar(s.load_float(b_globals, s.uint(32)))
    var cpos_y = s.fvar(s.load_float(b_globals, s.uint(33)))
    var cpos_z = s.fvar(s.load_float(b_globals, s.uint(34)))
    var cfwd_x = s.fvar(s.load_float(b_globals, s.uint(36)))
    var cfwd_y = s.fvar(s.load_float(b_globals, s.uint(37)))
    var cfwd_z = s.fvar(s.load_float(b_globals, s.uint(38)))
    var tan_x_v = s.fvar(s.load_float(b_globals, s.uint(39)))
    var crgt_x = s.fvar(s.load_float(b_globals, s.uint(40)))
    var crgt_y = s.fvar(s.load_float(b_globals, s.uint(41)))
    var crgt_z = s.fvar(s.load_float(b_globals, s.uint(42)))
    var tan_y_v = s.fvar(s.load_float(b_globals, s.uint(43)))
    var cup_x = s.fvar(s.load_float(b_globals, s.uint(44)))
    var cup_y = s.fvar(s.load_float(b_globals, s.uint(45)))
    var cup_z = s.fvar(s.load_float(b_globals, s.uint(46)))

    # Optional single-frame camera shutter interpolation (`prev_cam` `[520..535]` -> `cur_cam`)
    var shutter_interp = s.ine(s.bit_and(pt_flags, s.uint(UInt32(AAA_PT_FLAG_CAM_SHUTTER_INTERP))), s.uint(0))
    var shutter_frac = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_PT_SHUTTER_FRAC_WORD)))
    s.begin_if(s.logical_and(shutter_interp, s.fgt(shutter_frac, s.float(1.0e-5))))
    var u_sh = _pt_rand2(s, rnd, 2)[0]
    var tau = s.nclamp(s.fsub(s.float(1.0), s.fmul(u_sh, shutter_frac)), s.float(0.0), s.float(1.0))
    var pbase = UInt32(AAA_GLOBALS_PT_PREV_CAM_WORD)
    var px0 = s.load_float(b_globals, s.uint(pbase + 0))
    var py0 = s.load_float(b_globals, s.uint(pbase + 1))
    var pz0 = s.load_float(b_globals, s.uint(pbase + 2))
    var fx0 = s.load_float(b_globals, s.uint(pbase + 4))
    var fy0 = s.load_float(b_globals, s.uint(pbase + 5))
    var fz0 = s.load_float(b_globals, s.uint(pbase + 6))
    var tx0 = s.load_float(b_globals, s.uint(pbase + 7))
    var rx0 = s.load_float(b_globals, s.uint(pbase + 8))
    var ry0 = s.load_float(b_globals, s.uint(pbase + 9))
    var rz0 = s.load_float(b_globals, s.uint(pbase + 10))
    var ty0 = s.load_float(b_globals, s.uint(pbase + 11))
    var ux0 = s.load_float(b_globals, s.uint(pbase + 12))
    var uy0 = s.load_float(b_globals, s.uint(pbase + 13))
    var uz0 = s.load_float(b_globals, s.uint(pbase + 14))
    s.store(cpos_x, s.fma(s.fsub(s.load_f(cpos_x), px0), tau, px0))
    s.store(cpos_y, s.fma(s.fsub(s.load_f(cpos_y), py0), tau, py0))
    s.store(cpos_z, s.fma(s.fsub(s.load_f(cpos_z), pz0), tau, pz0))
    var f_i = emit_vec3_normalize(
        s,
        s.fma(s.fsub(s.load_f(cfwd_x), fx0), tau, fx0),
        s.fma(s.fsub(s.load_f(cfwd_y), fy0), tau, fy0),
        s.fma(s.fsub(s.load_f(cfwd_z), fz0), tau, fz0),
    )
    var r_i = emit_vec3_normalize(
        s,
        s.fma(s.fsub(s.load_f(crgt_x), rx0), tau, rx0),
        s.fma(s.fsub(s.load_f(crgt_y), ry0), tau, ry0),
        s.fma(s.fsub(s.load_f(crgt_z), rz0), tau, rz0),
    )
    var u_i = emit_vec3_normalize(
        s,
        s.fma(s.fsub(s.load_f(cup_x), ux0), tau, ux0),
        s.fma(s.fsub(s.load_f(cup_y), uy0), tau, uy0),
        s.fma(s.fsub(s.load_f(cup_z), uz0), tau, uz0),
    )
    s.store(cfwd_x, f_i[0]); s.store(cfwd_y, f_i[1]); s.store(cfwd_z, f_i[2])
    s.store(crgt_x, r_i[0]); s.store(crgt_y, r_i[1]); s.store(crgt_z, r_i[2])
    s.store(cup_x, u_i[0]); s.store(cup_y, u_i[1]); s.store(cup_z, u_i[2])
    s.store(tan_x_v, s.fma(s.fsub(s.load_f(tan_x_v), tx0), tau, tx0))
    s.store(tan_y_v, s.fma(s.fsub(s.load_f(tan_y_v), ty0), tau, ty0))
    s.end_if()

    var cam_px = s.load_f(cpos_x); var cam_py = s.load_f(cpos_y); var cam_pz = s.load_f(cpos_z)
    var fwd_x = s.load_f(cfwd_x); var fwd_y = s.load_f(cfwd_y); var fwd_z = s.load_f(cfwd_z)
    var rgt_x = s.load_f(crgt_x); var rgt_y = s.load_f(crgt_y); var rgt_z = s.load_f(crgt_z)
    var up_x = s.load_f(cup_x); var up_y = s.load_f(cup_y); var up_z = s.load_f(cup_z)
    var tan_x = s.load_f(tan_x_v); var tan_y = s.load_f(tan_y_v)

    # Sub-pixel stratified/PCG jitter (Y-sign matches `emit_pixel_camera_ray` in `aaa_rt_shadow.mojo`)
    # The offset inside the pixel is shared by the whole frame, so edges stay straight before they are averaged
    var u_jit = _pt_rand2(s, PtSampler(sample_idx, emit_pcg_hash_f01(s, s.push_word(10))[0], rnd.group), 0)
    var jx = u_jit[0]
    var jy = u_jit[1]
    var fx_p = s.fadd(s.float_from_uint(px), jx)
    var fy_p = s.fadd(s.float_from_uint(py), jy)
    var ndc_x = s.fsub(s.fmul(s.fdiv(fx_p, fw), s.float(2.0)), s.float(1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(s.fdiv(fy_p, fh), s.float(2.0)))

    var ortho_h = s.load_float(b_globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD)))
    var is_ortho = s.fgt(ortho_h, s.float(0.0))
    var x_off = s.fmul(ndc_x, tan_x)
    var y_off = s.fmul(ndc_y, tan_y)
    var d_pin = emit_vec3_normalize(
        s,
        s.fma(rgt_x, x_off, s.fma(up_x, y_off, fwd_x)),
        s.fma(rgt_y, x_off, s.fma(up_y, y_off, fwd_y)),
        s.fma(rgt_z, x_off, s.fma(up_z, y_off, fwd_z)),
    )

    var ro_x = s.fvar(s.select_f(is_ortho, s.fma(rgt_x, x_off, s.fma(up_x, y_off, cam_px)), cam_px))
    var ro_y = s.fvar(s.select_f(is_ortho, s.fma(rgt_y, x_off, s.fma(up_y, y_off, cam_py)), cam_py))
    var ro_z = s.fvar(s.select_f(is_ortho, s.fma(rgt_z, x_off, s.fma(up_z, y_off, cam_pz)), cam_pz))
    var rd_x = s.fvar(s.select_f(is_ortho, fwd_x, d_pin[0]))
    var rd_y = s.fvar(s.select_f(is_ortho, fwd_y, d_pin[1]))
    var rd_z = s.fvar(s.select_f(is_ortho, fwd_z, d_pin[2]))

    # Physical thin-lens aperture sampling (Shirley-Chiu concentric unit disk)
    var lens_r = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_PT_LENS_RADIUS_WORD)))
    var focus_d = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_PT_FOCUS_DIST_WORD)))
    var dof_on = s.logical_and(
        s.logical_not(is_ortho),
        s.logical_and(s.fgt(lens_r, s.float(1.0e-6)), s.fgt(focus_d, s.float(0.05))),
    )
    s.begin_if(dof_on)
    var u_lens = _pt_rand2(s, rnd, 1)
    var u_dk0 = u_lens[0]
    var u_dk1 = u_lens[1]
    var sx_d = s.fma(u_dk0, s.float(2.0), s.float(-1.0))
    var sy_d = s.fma(u_dk1, s.float(2.0), s.float(-1.0))
    var ax_d = s.fabs(sx_d)
    var ay_d = s.fabs(sy_d)
    var tiny_d = s.logical_and(s.flt(ax_d, s.float(1.0e-6)), s.flt(ay_d, s.float(1.0e-6)))
    var x_dom = s.fgt(ax_d, ay_d)
    var safe_sx = s.select_f(s.flt(ax_d, s.float(1.0e-6)), s.float(1.0), sx_d)
    var safe_sy = s.select_f(s.flt(ay_d, s.float(1.0e-6)), s.float(1.0), sy_d)
    var r_dk = s.select_f(tiny_d, s.float(0.0), s.select_f(x_dom, sx_d, sy_d))
    var th_x = s.fmul(s.float(0.78539816), s.fdiv(sy_d, safe_sx))
    var th_y = s.fsub(s.float(1.57079633), s.fmul(s.float(0.78539816), s.fdiv(sx_d, safe_sy)))
    var th_dk = s.select_f(x_dom, th_x, th_y)
    var disk_x = s.fmul(s.fmul(r_dk, s.fcos(th_dk)), lens_r)
    var disk_y = s.fmul(s.fmul(r_dk, s.fsin(th_dk)), lens_r)

    var cos_foc = s.nmax(s.float(1.0e-4), emit_vec3_dot(s, d_pin[0], d_pin[1], d_pin[2], fwd_x, fwd_y, fwd_z))
    var t_focus = s.fdiv(focus_d, cos_foc)
    var pf_x = s.fma(d_pin[0], t_focus, cam_px)
    var pf_y = s.fma(d_pin[1], t_focus, cam_py)
    var pf_z = s.fma(d_pin[2], t_focus, cam_pz)

    var ap_x = s.fma(rgt_x, disk_x, s.fma(up_x, disk_y, cam_px))
    var ap_y = s.fma(rgt_y, disk_x, s.fma(up_y, disk_y, cam_py))
    var ap_z = s.fma(rgt_z, disk_x, s.fma(up_z, disk_y, cam_pz))
    var rd_dof = emit_vec3_normalize(s, s.fsub(pf_x, ap_x), s.fsub(pf_y, ap_y), s.fsub(pf_z, ap_z))
    s.store(ro_x, ap_x); s.store(ro_y, ap_y); s.store(ro_z, ap_z)
    s.store(rd_x, rd_dof[0]); s.store(rd_y, rd_dof[1]); s.store(rd_z, rd_dof[2])
    s.end_if()

    # Path state
    var far_z = s.nmax(s.float(1.0), s.load_float(b_globals, s.uint(UInt32(AAA_CAMERA_FAR_WORD))))
    var tp_r = s.fvar(s.float(1.0))
    var tp_g = s.fvar(s.float(1.0))
    var tp_b = s.fvar(s.float(1.0))
    var rad_r = s.fvar(s.float(0.0))
    var rad_g = s.fvar(s.float(0.0))
    var rad_b = s.fvar(s.float(0.0))
    var prim_t = s.fvar(far_z)
    var prim_hit = s.uvar(s.uint(0))
    var prim_hx = s.fvar(s.float(0.0))
    var prim_hy = s.fvar(s.float(0.0))
    var prim_hz = s.fvar(s.float(0.0))
    var prim_nx = s.fvar(s.float(0.0))
    var prim_ny = s.fvar(s.float(1.0))
    var prim_nz = s.fvar(s.float(0.0))
    var prim_alb_r = s.fvar(s.float(1.0))
    var prim_alb_g = s.fvar(s.float(1.0))
    var prim_alb_b = s.fvar(s.float(1.0))
    var prim_crisp_r = s.fvar(s.float(0.0))
    var prim_crisp_g = s.fvar(s.float(0.0))
    var prim_crisp_b = s.fvar(s.float(0.0))
    var prim_rough = s.fvar(s.float(0.5))
    # Guides for an image denoiser: color and normal of the first surface that is neither glass nor a mirror
    var aov_open = s.uvar(s.uint(1))
    var aov = List[UInt32]()
    for _ in range(6):
        aov.append(s.fvar(s.float(0.0)))
    var cam_dist = s.fvar(s.float(0.0))
    var ray_rough_a = s.fvar(s.float(0.0))
    var prev_bsdf_pdf = s.fvar(s.float(1.0))
    var prev_was_delta = s.uvar(s.uint(1))

    var sun_x = s.load_float(b_globals, s.uint(48))
    var sun_y = s.load_float(b_globals, s.uint(49))
    var sun_z = s.load_float(b_globals, s.uint(50))
    var sun_ang_r = s.load_float(b_globals, s.uint(51))
    var sun_r = s.load_float(b_globals, s.uint(52))
    var sun_g = s.load_float(b_globals, s.uint(53))
    var sun_b = s.load_float(b_globals, s.uint(54))
    var ibl_int = s.load_float(b_globals, s.uint(55))
    var firefly_clamp = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_PT_FIREFLY_CLAMP_WORD)))
    var has_tlas = s.ine(s.bit_and(pt_flags, s.uint(UInt32(AAA_PT_FLAG_HAS_TLAS))), s.uint(0))
    var n_lights = s.load_word(b_clusters, s.uint(0))

    # Path reuse. `rs`: 0 = no rough vertex yet, 1 = just left it, 2 = collecting radiance beyond the next vertex,
    # 3 = the next vertex is glass or a mirror and cannot be reconnected, so the rest is added as it is.
    var reuse = s.logical_and(s.ine(s.bit_and(pt_flags, s.uint(AAA_PT_FLAG_REUSE)), s.uint(0)), has_tlas)
    if not resample:
        reuse = s.ieq(s.uint(0), s.uint(1))
    var rs = s.uvar(s.uint(0))
    var res = PtReservoir(s, s.bit_xor(seed_b, s.imul(sample_idx, s.uint(0x9E3779B9))))
    var x1 = List[UInt32]()  # position 0-2, normal 3-5, geometric normal 6-8, view 9-11, throughput 12-14, brushed frame 15-22
    for _ in range(23 if special else 15):
        x1.append(s.fvar(s.float(0.0)))
    var x1m = List[UInt32]()  # albedo 0-2, F0 3-5, rough, metal, coat, coat rough, sheen 10-12, sheen rough, sss 14-16, LUT 17-18
    for _ in range(19):
        x1m.append(s.fvar(s.float(0.0)))
    var x1_f = List[UInt32]()  # material over density of the direction taken at x1
    var kept = List[UInt32]()  # radiance gathered before x1 was left
    var x2p = List[UInt32]()  # position and geometric normal of the vertex after x1
    for _ in range(6):
        x2p.append(s.fvar(s.float(0.0)))
    for _ in range(3):
        x1_f.append(s.fvar(s.float(0.0)))
        kept.append(s.fvar(s.float(0.0)))

    # `bounce` counts scattering events against the budget. Glass interfaces only count as segments, so a
    # path does not go black inside a goblet. `band` is the wavelength carried after a dispersive surface.
    var bounce = s.uvar(s.uint(0))
    var segment = s.uvar(s.uint(0))
    var band = s.uvar(s.uint(3))
    var chain = s.uvar(s.uint(0))
    var frame_no = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_PT_FRAME_WORD)))
    var learn = List[UInt32]()  # cache: 1 when set, then position, normal, throughput with albedo, radiance so far
    learn.append(s.uvar(s.uint(0)))
    for _ in range(12):
        learn.append(s.fvar(s.float(0.0)))
    s.begin_loop()
    var b_cur = s.load_u(bounce)
    var seg = s.load_u(segment)
    s.break_if(s.logical_or(s.uge(b_cur, max_bounces), s.uge(seg, s.iadd(max_bounces, s.select_u(s.ine(s.push_word(13), s.uint(0)), s.uint(128), s.uint(24))))))
    var last_bounce = s.uge(s.iadd(b_cur, s.uint(1)), max_bounces)
    s.store(rnd.group, s.iadd(seg, s.uint(1)))

    var cur_ox = s.load_f(ro_x); var cur_oy = s.load_f(ro_y); var cur_oz = s.load_f(ro_z)
    var cur_dx = s.load_f(rd_x); var cur_dy = s.load_f(rd_y); var cur_dz = s.load_f(rd_z)

    var hit_flag = s.uvar(s.uint(0))
    var g_t = s.fvar(far_z)
    var g_px = s.fvar(s.float(0.0)); var g_py = s.fvar(s.float(0.0)); var g_pz = s.fvar(s.float(0.0))
    var g_nx = s.fvar(s.float(0.0)); var g_ny = s.fvar(s.float(1.0)); var g_nz = s.fvar(s.float(0.0))
    var g_gnx = s.fvar(s.float(0.0)); var g_gny = s.fvar(s.float(1.0)); var g_gnz = s.fvar(s.float(0.0))
    var g_ff = s.uvar(s.uint(1))
    var g_w39 = s.uvar(s.uint(0))
    var g_mat = s.uvar(s.uint(0))
    var g_ar = s.fvar(s.float(0.0)); var g_ag = s.fvar(s.float(0.0)); var g_ab = s.fvar(s.float(0.0))
    var g_rough = s.fvar(s.float(0.5))
    var g_metal = s.fvar(s.float(0.0))
    var g_er = s.fvar(s.float(0.0)); var g_eg = s.fvar(s.float(0.0)); var g_eb = s.fvar(s.float(0.0))
    var g_cc = s.fvar(s.float(0.0)); var g_ccr = s.fvar(s.float(0.08))
    var g_shr = s.fvar(s.float(0.0)); var g_shg = s.fvar(s.float(0.0)); var g_shb = s.fvar(s.float(0.0))
    var g_sh_rgh = s.fvar(s.float(0.5))
    var g_sssr = s.fvar(s.float(0.0)); var g_sssg = s.fvar(s.float(0.0)); var g_sssb = s.fvar(s.float(0.0))
    var g_unlit = s.uvar(s.uint(0))
    var g_two = s.uvar(s.uint(0))
    var g_tx = s.fvar(s.float(0.0)); var g_ty = s.fvar(s.float(0.0)); var g_tz = s.fvar(s.float(0.0))

    if enable_ray_query:
        s.begin_if(has_tlas)
        var gh = emit_rt_trace_and_unpack_gbuffer_hit(
            s,
            tlas_var,
            b_verts,
            b_indices,
            b_instances,
            b_materials,
            b_globals,
            bindless_arr,
            cur_ox, cur_oy, cur_oz,
            cur_dx, cur_dy, cur_dz,
            s.float(0.001),
            s.float(10000.0),
            s.load_f(cam_dist),
            s.load_f(ray_rough_a),
            cull_mask=UInt32(0xFF),
        )
        s.store(hit_flag, gh.hit)
        s.store(g_t, gh.t_hit)
        s.store(g_px, gh.px); s.store(g_py, gh.py); s.store(g_pz, gh.pz)
        s.store(g_nx, gh.nx); s.store(g_ny, gh.ny); s.store(g_nz, gh.nz)
        s.store(g_gnx, gh.gnx); s.store(g_gny, gh.gny); s.store(g_gnz, gh.gnz)
        s.store(g_ff, gh.front_face)
        s.store(g_w39, gh.inst_w39)
        s.store(g_mat, gh.mat_id)
        s.store(g_ar, gh.alb_r); s.store(g_ag, gh.alb_g); s.store(g_ab, gh.alb_b)
        s.store(g_rough, gh.rough)
        s.store(g_metal, gh.metal)
        s.store(g_er, gh.em_r); s.store(g_eg, gh.em_g); s.store(g_eb, gh.em_b)
        s.store(g_cc, gh.clearcoat); s.store(g_ccr, gh.clearcoat_rough)
        s.store(g_shr, gh.sheen_r); s.store(g_shg, gh.sheen_g); s.store(g_shb, gh.sheen_b)
        s.store(g_sh_rgh, gh.sheen_rough)
        s.store(g_sssr, gh.sss_r); s.store(g_sssg, gh.sss_g); s.store(g_sssb, gh.sss_b)
        s.store(g_unlit, gh.is_unlit)
        s.store(g_two, gh.is_two_sided)
        s.store(g_tx, gh.tan_x); s.store(g_ty, gh.tan_y); s.store(g_tz, gh.tan_z)
        s.end_if()

    # Rectangle lights crossed on the way to the hit (or to the sky)
    s.begin_if(s.logical_and(s.ine(seg, s.uint(0)), s.ine(n_lights, s.uint(0))))
    var seg_end = s.select_f(s.ieq(s.load_u(hit_flag), s.uint(0)), s.float(1.0e30), s.load_f(g_t))
    var on_path = _pt_add_area_light_hits(
        s, b_clusters, n_lights, (cur_ox, cur_oy, cur_oz), (cur_dx, cur_dy, cur_dz), seg_end,
        s.load_u(prev_was_delta), s.load_f(prev_bsdf_pdf),
        res, s.ieq(s.load_u(rs), s.uint(1)), (s.load_f(x1_f[0]), s.load_f(x1_f[1]), s.load_f(x1_f[2])),
    )
    s.store(rad_r, s.fma(s.load_f(tp_r), on_path[0], s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.load_f(tp_g), on_path[1], s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.load_f(tp_b), on_path[2], s.load_f(rad_b)))
    s.end_if()

    # Miss Branch -> Solid background (primary) or HDRI / Bruneton Sky + 3D Nubis Clouds
    s.begin_if(s.ieq(s.load_u(hit_flag), s.uint(0)))
    var bg_word = s.load_float(b_globals, s.uint(UInt32(AAA_BACKGROUND_WORD)))
    var use_solid_bg = s.logical_and(s.ieq(seg, s.uint(0)), s.flt(bg_word, s.float(0.0)))
    var miss_r = s.fvar(s.float(0.0))
    var miss_g = s.fvar(s.float(0.0))
    var miss_b = s.fvar(s.float(0.0))
    s.begin_if(use_solid_bg)
    var sb_col = emit_background_color(s, b_globals, (s.float(0.0), s.float(0.0), s.float(0.0)))
    s.store(miss_r, sb_col[0])
    s.store(miss_g, sb_col[1])
    s.store(miss_b, sb_col[2])
    s.begin_else()
    var env_s = s.sample_cube_lod(env_cube, s.vec3(cur_dx, cur_dy, cur_dz), s.float(0.0))
    var pref_r = s.fmul(s.extract_f(env_s, 0), ibl_int)
    var pref_g = s.fmul(s.extract_f(env_s, 1), ibl_int)
    var pref_b = s.fmul(s.extract_f(env_s, 2), ibl_int)
    var sky_col = emit_sota_sky_and_clouds_for_ray_spv(
        s,
        b_globals,
        b_hist,
        env_cube,
        bindless_arr,
        cur_ox, cur_oy, cur_oz,
        cur_dx, cur_dy, cur_dz,
        fh,
        pref_r, pref_g, pref_b,
        s.float(0.0),
        cloud_steps=8,
    )
    var sr_c = _pt_sanitize_nonneg(s, sky_col[0])
    var sg_c = _pt_sanitize_nonneg(s, sky_col[1])
    var sb_c = _pt_sanitize_nonneg(s, sky_col[2])
    # Only light that scattered and then crossed glass is capped: nothing samples it directly, and an uncapped sun
    # there needs thousands of samples. Every other path has a low-noise partner in sky sampling.
    var through_glass = s.logical_and(s.ine(b_cur, s.uint(0)), s.ine(s.load_u(prev_was_delta), s.uint(0)))
    s.begin_if(s.logical_and(through_glass, s.fgt(firefly_clamp, s.float(0.0))))
    s.store(miss_r, s.nmin(sr_c, firefly_clamp))
    s.store(miss_g, s.nmin(sg_c, firefly_clamp))
    s.store(miss_b, s.nmin(sb_c, firefly_clamp))
    s.begin_else()
    s.store(miss_r, sr_c)
    s.store(miss_g, sg_c)
    s.store(miss_b, sb_c)
    s.end_if()
    s.end_if()

    # Power-heuristic Veach MIS against precomputed 64x32 HDRI Vose Alias Table on non-delta indirect bounces
    var miss_mis = s.fvar(s.float(1.0))
    s.begin_if(s.logical_and(s.ine(seg, s.uint(0)), s.logical_and(s.ieq(s.load_u(prev_was_delta), s.uint(0)), s.fgt(ibl_int, s.float(1.0e-4)))))
    var pdf_env = _pt_env_alias_pdf(s, b_hist, env_alias_off, cur_dx, cur_dy, cur_dz)
    s.store(miss_mis, _pt_mis_power2(s, s.load_f(prev_bsdf_pdf), pdf_env))
    s.end_if()
    var mw_f = s.load_f(miss_mis)
    s.begin_if(s.ine(s.load_u(aov_open), s.uint(0)))
    s.store(aov[0], s.nclamp(s.fmul(s.load_f(tp_r), s.load_f(miss_r)), s.float(0.0), s.float(1.0)))
    s.store(aov[1], s.nclamp(s.fmul(s.load_f(tp_g), s.load_f(miss_g)), s.float(0.0), s.float(1.0)))
    s.store(aov[2], s.nclamp(s.fmul(s.load_f(tp_b), s.load_f(miss_b)), s.float(0.0), s.float(1.0)))
    s.store(aov_open, s.uint(0))
    s.end_if()
    s.begin_if(s.ieq(s.load_u(rs), s.uint(1)))
    var sky_lo = (s.load_f(miss_r), s.load_f(miss_g), s.load_f(miss_b))
    _pt_offer(
        s, res, (cur_dx, cur_dy, cur_dz), (s.float(0.0), s.float(0.0), s.float(0.0)), sky_lo, s.uint(2),
        s.fmul(mw_f, _pt_luma(s, s.fmul(s.load_f(x1_f[0]), sky_lo[0]), s.fmul(s.load_f(x1_f[1]), sky_lo[1]), s.fmul(s.load_f(x1_f[2]), sky_lo[2]))),
    )
    s.begin_else()
    s.store(rad_r, s.fma(s.fmul(s.load_f(tp_r), mw_f), s.load_f(miss_r), s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.fmul(s.load_f(tp_g), mw_f), s.load_f(miss_g), s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.fmul(s.load_f(tp_b), mw_f), s.load_f(miss_b), s.load_f(rad_b)))
    s.end_if()
    s.break_if(s.ieq(s.uint(1), s.uint(1)))
    s.end_if()

    # Hit Branch
    var h_t = s.load_f(g_t)
    var hx = s.load_f(g_px); var hy = s.load_f(g_py); var hz = s.load_f(g_pz)
    var nx = s.load_f(g_nx); var ny = s.load_f(g_ny); var nz = s.load_f(g_nz)
    var gnx = s.load_f(g_gnx); var gny = s.load_f(g_gny); var gnz = s.load_f(g_gnz)
    var alb_r = s.load_f(g_ar); var alb_g = s.load_f(g_ag); var alb_b = s.load_f(g_ab)
    var rough = s.load_f(g_rough)
    var metal = s.load_f(g_metal)
    var em_r = s.load_f(g_er); var em_g = s.load_f(g_eg); var em_b = s.load_f(g_eb)

    s.begin_if(s.ieq(seg, s.uint(0)))
    s.store(prim_t, h_t)
    s.store(prim_hit, s.uint(1))
    s.store(prim_hx, hx)
    s.store(prim_hy, hy)
    s.store(prim_hz, hz)
    s.store(prim_nx, nx)
    s.store(prim_ny, ny)
    s.store(prim_nz, nz)
    var is_prim_glass = s.ine(s.bit_and(s.load_u(g_w39), s.uint(AAA_INSTANCE_GLASS_BIT)), s.uint(0))
    var is_prim_unlit = s.ine(s.load_u(g_unlit), s.uint(0))
    var is_prim_mirror = s.logical_and(s.fgt(metal, s.float(0.85)), s.flt(rough, s.float(0.12)))
    var skip_demod = s.logical_or(s.logical_or(is_prim_glass, is_prim_unlit), is_prim_mirror)
    # Split diffuse + specular demodulation weight (`(1 - metal) * alb + F0`, #013):
    # prevents metallic/glossy specular radiance from blowing up when divided by near-zero diffuse albedo!
    var p_one_m_met = s.fsub(s.float(1.0), metal)
    var p_f0_r = s.fma(s.fsub(alb_r, s.float(0.04)), metal, s.float(0.04))
    var p_f0_g = s.fma(s.fsub(alb_g, s.float(0.04)), metal, s.float(0.04))
    var p_f0_b = s.fma(s.fsub(alb_b, s.float(0.04)), metal, s.float(0.04))
    var dem_r = s.nmax(s.float(0.03), s.fma(p_one_m_met, alb_r, p_f0_r))
    var dem_g = s.nmax(s.float(0.03), s.fma(p_one_m_met, alb_g, p_f0_g))
    var dem_b = s.nmax(s.float(0.03), s.fma(p_one_m_met, alb_b, p_f0_b))
    s.store(prim_alb_r, s.select_f(skip_demod, s.float(1.0), dem_r))
    s.store(prim_alb_g, s.select_f(skip_demod, s.float(1.0), dem_g))
    s.store(prim_alb_b, s.select_f(skip_demod, s.float(1.0), dem_b))
    # Preserve crisp primary emission & unlit surfaces outside the spatial denoiser filter
    s.store(prim_crisp_r, s.select_f(is_prim_unlit, s.fadd(em_r, alb_r), em_r))
    s.store(prim_crisp_g, s.select_f(is_prim_unlit, s.fadd(em_g, alb_g), em_g))
    s.store(prim_crisp_b, s.select_f(is_prim_unlit, s.fadd(em_b, alb_b), em_b))
    s.store(prim_rough, s.nclamp(rough, s.float(0.02), s.float(1.0)))
    s.end_if()
    s.store(cam_dist, s.fadd(s.load_f(cam_dist), h_t))
    var aov_glass = s.ine(s.bit_and(s.load_u(g_w39), s.uint(AAA_INSTANCE_GLASS_BIT)), s.uint(0))
    var aov_mirror = s.logical_and(s.fgt(metal, s.float(0.85)), s.flt(rough, s.float(0.12)))
    s.begin_if(s.logical_and(s.ine(s.load_u(aov_open), s.uint(0)), s.logical_not(s.logical_or(aov_glass, aov_mirror))))
    s.store(aov[0], s.nclamp(s.fmul(s.load_f(tp_r), alb_r), s.float(0.0), s.float(1.0)))
    s.store(aov[1], s.nclamp(s.fmul(s.load_f(tp_g), alb_g), s.float(0.0), s.float(1.0)))
    s.store(aov[2], s.nclamp(s.fmul(s.load_f(tp_b), alb_b), s.float(0.0), s.float(1.0)))
    s.store(aov[3], nx); s.store(aov[4], ny); s.store(aov[5], nz)
    s.store(aov_open, s.uint(0))
    s.end_if()

    # The vertex after x1: reconnectable when it scatters widely, else the path goes on as if nothing was split
    s.begin_if(s.ieq(s.load_u(rs), s.uint(1)))
    s.begin_if(s.logical_or(aov_glass, s.logical_and(s.fgt(metal, s.float(0.5)), s.flt(rough, s.float(0.25)))))
    s.store(rs, s.uint(3))
    s.store(tp_r, s.fmul(s.load_f(tp_r), s.fmul(s.load_f(x1[12]), s.load_f(x1_f[0]))))
    s.store(tp_g, s.fmul(s.load_f(tp_g), s.fmul(s.load_f(x1[13]), s.load_f(x1_f[1]))))
    s.store(tp_b, s.fmul(s.load_f(tp_b), s.fmul(s.load_f(x1[14]), s.load_f(x1_f[2]))))
    s.store(rad_r, s.load_f(kept[0])); s.store(rad_g, s.load_f(kept[1])); s.store(rad_b, s.load_f(kept[2]))
    s.begin_else()
    s.store(rs, s.uint(2))
    s.store(x2p[0], hx); s.store(x2p[1], hy); s.store(x2p[2], hz)
    s.store(x2p[3], gnx); s.store(x2p[4], gny); s.store(x2p[5], gnz)
    s.end_if()
    s.end_if()

    # Emissive contribution
    s.store(rad_r, s.fma(s.load_f(tp_r), em_r, s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.load_f(tp_g), em_g, s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.load_f(tp_b), em_b, s.load_f(rad_b)))

    var wide_lobe = s.logical_and(s.flt(metal, s.float(0.5)), s.fge(rough, s.float(0.25)))
    if cached:
        var cam_c = (s.load_float(b_globals, s.uint(32)), s.load_float(b_globals, s.uint(33)), s.load_float(b_globals, s.uint(34)))
        var plain_c = s.logical_and(
            wide_lobe, s.logical_not(s.logical_or(aov_glass, s.logical_or(s.ine(s.load_u(g_unlit), s.uint(0)), s.fgt(s.load_f(g_cc), s.float(0.05)))))
        )
        var c_seed = s.bit_xor(seed_b, s.imul(s.iadd(s.imul(sample_idx, s.uint(64)), seg), s.uint(0x9E3779B9)))
        var c_at = s.uvar(s.uint(0))
        s.store(c_at, s.uint(0))
        # Third rough surface: use the cell if it has seen enough light
        s.begin_if(s.logical_and(plain_c, s.uge(b_cur, s.uint(2))))
        s.store(c_at, _pt_cache_find(s, b_hist, s.push_word(15), (hx, hy, hz), (nx, ny, nz), cam_c, frame_no, c_seed, False))
        s.end_if()
        var c_ok = s.uvar(s.uint(0))
        s.store(c_ok, s.uint(0))
        s.begin_if(s.ine(s.load_u(c_at), s.uint(0)))
        var c_b = s.load_u(c_at)
        s.begin_if(s.fge(s.load_float(b_hist, s.iadd(c_b, s.uint(4))), s.float(PT_CACHE_READY)))
        s.store(c_ok, s.uint(1))
        s.store(rad_r, s.fma(s.fmul(s.load_f(tp_r), alb_r), s.load_float(b_hist, s.iadd(c_b, s.uint(1))), s.load_f(rad_r)))
        s.store(rad_g, s.fma(s.fmul(s.load_f(tp_g), alb_g), s.load_float(b_hist, s.iadd(c_b, s.uint(2))), s.load_f(rad_g)))
        s.store(rad_b, s.fma(s.fmul(s.load_f(tp_b), alb_b), s.load_float(b_hist, s.iadd(c_b, s.uint(3))), s.load_f(rad_b)))
        s.end_if()
        s.end_if()
        s.break_if(s.ine(s.load_u(c_ok), s.uint(0)))
        # Second rough surface: remember what this path brings back to it
        s.begin_if(s.logical_and(plain_c, s.logical_and(s.ieq(b_cur, s.uint(1)), s.ieq(s.load_u(learn[0]), s.uint(0)))))
        s.store(learn[0], s.uint(1))
        var l_vals = [
            hx, hy, hz, nx, ny, nz, s.fmul(s.load_f(tp_r), alb_r), s.fmul(s.load_f(tp_g), alb_g), s.fmul(s.load_f(tp_b), alb_b),
            s.load_f(rad_r), s.load_f(rad_g), s.load_f(rad_b),
        ]
        for k in range(12):
            s.store(learn[1 + k], l_vals[k])
        s.end_if()

    # Unlit materials terminate cleanly with albedo
    s.begin_if(s.ine(s.load_u(g_unlit), s.uint(0)))
    s.store(rad_r, s.fma(s.load_f(tp_r), alb_r, s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.load_f(tp_g), alb_g, s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.load_f(tp_b), alb_b, s.load_f(rad_b)))
    s.break_if(s.ieq(s.uint(1), s.uint(1)))
    s.end_if()

    # Check Glass / Dielectric Material (`AAA_INSTANCE_GLASS_BIT`)
    var is_glass = s.ine(s.bit_and(s.load_u(g_w39), s.uint(AAA_INSTANCE_GLASS_BIT)), s.uint(0))
    var handled_glass = s.uvar(s.uint(0))
    s.store(handled_glass, s.uint(0))
    var extra = _pt_extras(s, b_hist, s.push_word(13), s.load_u(g_mat)) if special else List[UInt32]()
    s.begin_if(is_glass)
    var mat_id = s.load_u(g_mat)
    var e_base = _pt_glass_entry(s, b_globals, mat_id)
    s.begin_if(s.ine(e_base, s.uint(0xFFFFFFFF)))
    s.store(handled_glass, s.uint(1))
    var tp_v = (tp_r, tp_g, tp_b)
    var ro_v = (ro_x, ro_y, ro_z)
    var rd_v = (rd_x, rd_y, rd_z)
    if special:
        var inside = _pt_scatter_inside(
            s, b_globals, e_base, extra, rnd, (cur_ox, cur_oy, cur_oz), (cur_dx, cur_dy, cur_dz), h_t, s.load_u(g_ff), tp_v, ro_v, rd_v
        )
        s.begin_if(s.ine(s.load_u(inside), s.uint(0)))
        # Sunlight reaches a point inside along the straight line, thinned by the body. Other lights are found by the
        # rays that leave it.
        s.begin_if(s.ine(s.load_u(aov_open), s.uint(0)))
        s.store(aov[0], s.nclamp(s.load_f(tp_r), s.float(0.0), s.float(1.0)))
        s.store(aov[1], s.nclamp(s.load_f(tp_g), s.float(0.0), s.float(1.0)))
        s.store(aov[2], s.nclamp(s.load_f(tp_b), s.float(0.0), s.float(1.0)))
        s.store(aov[3], s.load_f(prim_nx)); s.store(aov[4], s.load_f(prim_ny)); s.store(aov[5], s.load_f(prim_nz))
        s.store(aov_open, s.uint(0))
        s.end_if()
        if enable_ray_query:
            s.begin_if(s.fgt(s.fadd(sun_r, s.fadd(sun_g, sun_b)), s.float(1.0e-5)))
            var q_s = (s.load_f(ro_x), s.load_f(ro_y), s.load_f(ro_z))
            var rq_s = s.ray_query_var()
            s.ray_query_init(
                rq_s, tlas_var, s.uint(RAY_FLAG_OPAQUE_KHR), s.uint(AAA_RT_MASK_GLASS), s.vec3(q_s[0], q_s[1], q_s[2]), s.float(0.0),
                s.vec3(sun_x, sun_y, sun_z), s.float(1000.0),
            )
            s.begin_loop()
            s.break_if(s.logical_not(s.ray_query_proceed(rq_s)))
            s.end_loop()
            var way = s.select_f(s.ieq(s.ray_query_committed_type(rq_s), s.uint(0)), s.float(0.0), s.ray_query_committed_t(rq_s))
            var lit = emit_rt_shadow_query(
                s, tlas_var, q_s[0], q_s[1], q_s[2], s.float(0.0), s.float(0.0), s.float(0.0), sun_x, sun_y, sun_z, s.float(10000.0),
                b_verts=b_verts, b_indices=b_indices, b_instances=b_instances, b_materials=b_materials, bindless_arr=bindless_arr,
            )
            var gg = extra[3]
            var mu = emit_vec3_dot(s, cur_dx, cur_dy, cur_dz, sun_x, sun_y, sun_z)
            var den = s.nmax(s.float(1.0e-4), s.fsub(s.fma(gg, gg, s.float(1.0)), s.fmul(s.fmul(s.float(2.0), gg), mu)))
            var phase = s.fdiv(s.fmul(s.float(0.0795774715), s.fsub(s.float(1.0), s.fmul(gg, gg))), s.fmul(den, s.fsqrt(den)))
            var thin = s.fmul(s.fmul(lit, phase), s.exp2(s.fmul(s.fmul(extra[2], way), s.float(-1.44269504))))
            var opt = s.fmul(way, s.load_float(b_globals, s.iadd(e_base, s.uint(6))))
            s.store(rad_r, s.fma(s.fmul(s.load_f(tp_r), sun_r), s.fmul(thin, _pt_absorb(s, s.load_float(b_globals, s.iadd(e_base, s.uint(2))), opt)), s.load_f(rad_r)))
            s.store(rad_g, s.fma(s.fmul(s.load_f(tp_g), sun_g), s.fmul(thin, _pt_absorb(s, s.load_float(b_globals, s.iadd(e_base, s.uint(3))), opt)), s.load_f(rad_g)))
            s.store(rad_b, s.fma(s.fmul(s.load_f(tp_b), sun_b), s.fmul(thin, _pt_absorb(s, s.load_float(b_globals, s.iadd(e_base, s.uint(4))), opt)), s.load_f(rad_b)))
            s.end_if()
        s.store(ray_rough_a, s.float(0.5))
        s.begin_else()
    var glass_rough = _pt_glass_interface(
        s, b_globals, e_base, s.iadd(s.iadd(px, s.imul(py, s.uint(2))), sample_idx), rnd, (cur_dx, cur_dy, cur_dz), (nx, ny, nz),
        (gnx, gny, gnz), (hx, hy, hz), h_t, s.load_u(g_ff), band, tp_v, ro_v, rd_v, special,
    )
    s.store(ray_rough_a, s.nmax(s.load_f(ray_rough_a), s.fmul(glass_rough, glass_rough)))
    if special:
        s.end_if()
    s.store(prev_was_delta, s.uint(1))
    s.end_if()
    s.end_if()

    s.begin_if(s.ieq(s.load_u(handled_glass), s.uint(0)))

    # Standard Opaque/Multi-Lobe PBR Hit
    var vx = s.fneg(cur_dx)
    var vy = s.fneg(cur_dy)
    var vz = s.fneg(cur_dz)
    # A two-sided material with subsurface is a thin sheet: a leaf, a petal, paper. That share of the light it
    # scatters leaves on the far side, a little more saturated for having crossed it. One side is picked at random,
    # so everything below sees an ordinary surface and no energy is added.
    var thin = s.logical_and(s.ine(s.load_u(g_two), s.uint(0)), s.fgt(s.load_f(g_sssg), s.float(0.001)))
    var cross = s.logical_and(thin, s.flt(_pt_rand2(s, rnd, 11)[0], s.load_f(g_sssg)))
    var v_n = s.fmul(s.float(-2.0), emit_vec3_dot(s, nx, ny, nz, vx, vy, vz))
    vx = s.select_f(cross, s.fma(nx, v_n, vx), vx)
    vy = s.select_f(cross, s.fma(ny, v_n, vy), vy)
    vz = s.select_f(cross, s.fma(nz, v_n, vz), vz)
    nx = s.select_f(cross, s.fneg(nx), nx); ny = s.select_f(cross, s.fneg(ny), ny); nz = s.select_f(cross, s.fneg(nz), nz)
    gnx = s.select_f(cross, s.fneg(gnx), gnx); gny = s.select_f(cross, s.fneg(gny), gny); gnz = s.select_f(cross, s.fneg(gnz), gnz)
    var alb_top = s.nmax(s.float(1.0e-4), s.nmax(alb_r, s.nmax(alb_g, alb_b)))
    alb_r = s.select_f(cross, s.fmul(alb_r, s.fsqrt(s.fdiv(alb_r, alb_top))), alb_r)
    alb_g = s.select_f(cross, s.fmul(alb_g, s.fsqrt(s.fdiv(alb_g, alb_top))), alb_g)
    alb_b = s.select_f(cross, s.fmul(alb_b, s.fsqrt(s.fdiv(alb_b, alb_top))), alb_b)
    s.store(g_sssr, s.select_f(thin, s.float(0.0), s.load_f(g_sssr)))
    s.store(g_sssg, s.select_f(thin, s.float(0.0), s.load_f(g_sssg)))
    s.store(g_sssb, s.select_f(thin, s.float(0.0), s.load_f(g_sssb)))
    var ndotv = s.nmax(s.float(1.0e-4), emit_vec3_dot(s, nx, ny, nz, vx, vy, vz))
    var frame = List[UInt32]()
    if special:
        frame = _pt_brushed_frame(s, (nx, ny, nz), (s.load_f(g_tx), s.load_f(g_ty), s.load_f(g_tz)), extra[0], extra[1], rough)
    var one_m_met = s.fsub(s.float(1.0), metal)
    var f0_r = s.fma(s.float(0.04), one_m_met, s.fmul(alb_r, metal))
    var f0_g = s.fma(s.float(0.04), one_m_met, s.fmul(alb_g, metal))
    var f0_b = s.fma(s.float(0.04), one_m_met, s.fmul(alb_b, metal))
    var f90 = s.float(1.0)
    var lut_s = s.sample_2d_lod(brdf_lut, s.vec2(s.nclamp(ndotv, s.float(0.01), s.float(0.99)), s.nclamp(rough, s.float(0.01), s.float(0.99))), s.float(0.0))
    var lut_a = s.extract_f(lut_s, 0)
    var lut_b = s.extract_f(lut_s, 1)

    # Precompute lobe selection probability `p_spec` once for consistent MIS PDF across NEE & indirect bounce
    var om_nv_m = s.fsub(s.float(1.0), ndotv)
    var om_nv2_m = s.fmul(om_nv_m, om_nv_m)
    var om_nv5_m = s.fmul(s.fmul(om_nv2_m, om_nv2_m), om_nv_m)
    var fv_r_m = s.fma(s.fsub(s.float(1.0), f0_r), om_nv5_m, f0_r)
    var fv_g_m = s.fma(s.fsub(s.float(1.0), f0_g), om_nv5_m, f0_g)
    var fv_b_m = s.fma(s.fsub(s.float(1.0), f0_b), om_nv5_m, f0_b)
    var lum_spec_m = s.fma(s.float(0.2126), fv_r_m, s.fma(s.float(0.7152), fv_g_m, s.fmul(s.float(0.0722), fv_b_m)))
    var lum_diff_m = s.fmul(one_m_met, s.fma(s.float(0.2126), alb_r, s.fma(s.float(0.7152), alb_g, s.fmul(s.float(0.0722), alb_b))))
    var p_spec = s.nclamp(s.fdiv(lum_spec_m, s.nmax(s.float(1.0e-4), s.fadd(lum_spec_m, lum_diff_m))), s.float(0.08), s.float(0.92))

    var at_x1 = s.logical_and(
        s.logical_and(reuse, s.ieq(s.load_u(rs), s.uint(0))), s.logical_or(s.fge(rough, s.float(0.2)), s.flt(metal, s.float(0.5)))
    )
    s.begin_if(at_x1)
    var x1_vals = [hx, hy, hz, nx, ny, nz, gnx, gny, gnz, vx, vy, vz, s.load_f(tp_r), s.load_f(tp_g), s.load_f(tp_b)]
    for k in range(15):
        s.store(x1[k], x1_vals[k])
    for k in range(len(frame)):
        s.store(x1[15 + k], frame[k])
    var x1m_vals = [
        alb_r, alb_g, alb_b, f0_r, f0_g, f0_b, rough, metal, s.load_f(g_cc), s.load_f(g_ccr), s.load_f(g_shr), s.load_f(g_shg),
        s.load_f(g_shb), s.load_f(g_sh_rgh), s.load_f(g_sssr), s.load_f(g_sssg), s.load_f(g_sssb), lut_a, lut_b,
    ]
    for k in range(19):
        s.store(x1m[k], x1m_vals[k])
    s.store(rs, s.uint(4))  # at x1: replaced below when the path leaves it
    s.end_if()

    # A rough surface seen directly, then only glass or polished metal: photons own the sun at the end of such a
    # path, so it is not sampled here. `chain` is 1 on that way.
    var polished = s.logical_and(s.fgt(metal, s.float(0.5)), s.flt(rough, s.float(0.25)))
    var photons_own = s.logical_and(
        s.logical_and(polished, s.ine(s.load_u(chain), s.uint(0))),
        s.ine(s.bit_and(pt_flags, s.uint(AAA_PT_FLAG_METAL_CAUSTICS)), s.uint(0)),
    )
    s.store(chain, s.select_u(polished, s.load_u(chain), s.select_u(s.ieq(seg, s.uint(0)), s.uint(1), s.uint(0))))

    # NEE 1: Direct Sun Light (area cone jitter + shadow ray + multi-lobe BSDF + Veach MIS)
    var u_sun = _pt_rand2(s, rnd, 0)
    var u_s0 = u_sun[0]
    var u_s1 = u_sun[1]
    var s_rad_cone = s.nclamp(sun_ang_r, s.float(0.0), s.float(0.20))
    var r_cone = s.fmul(s_rad_cone, s.fsqrt(u_s0))
    var phi_cone = s.fmul(u_s1, s.float(6.283185307))
    var sun_basis = _pt_build_ortho_basis(s, sun_x, sun_y, sun_z)
    var l_sun = emit_vec3_normalize(
        s,
        s.fma(sun_basis[0], s.fmul(r_cone, s.fcos(phi_cone)), s.fma(sun_basis[3], s.fmul(r_cone, s.fsin(phi_cone)), sun_x)),
        s.fma(sun_basis[1], s.fmul(r_cone, s.fcos(phi_cone)), s.fma(sun_basis[4], s.fmul(r_cone, s.fsin(phi_cone)), sun_y)),
        s.fma(sun_basis[2], s.fmul(r_cone, s.fcos(phi_cone)), s.fma(sun_basis[5], s.fmul(r_cone, s.fsin(phi_cone)), sun_z)),
    )
    var ndotl_s = emit_vec3_dot(s, nx, ny, nz, l_sun[0], l_sun[1], l_sun[2])
    var sun_e = s.fadd(sun_r, s.fadd(sun_g, sun_b))
    s.begin_if(s.logical_and(s.logical_not(photons_own), s.logical_and(s.fgt(ndotl_s, s.float(0.0005)), s.fgt(sun_e, s.float(1.0e-5)))))
    var vis_sun = s.fvar(s.float(1.0))
    var vis_glass = s.fvar(s.float(1.0))
    s.store(vis_glass, s.float(1.0))
    if enable_ray_query:
        s.begin_if(has_tlas)
        var svis = emit_rt_shadow_query(
            s, tlas_var, hx, hy, hz, gnx, gny, gnz,
            l_sun[0], l_sun[1], l_sun[2], s.float(10000.0),
            b_verts=b_verts, b_indices=b_indices, b_instances=b_instances, b_materials=b_materials, bindless_arr=bindless_arr,
        )
        # Photons deliver the sun behind glass wherever the camera sees the surface directly
        s.begin_if(s.logical_and(s.ine(s.bit_and(pt_flags, s.uint(AAA_PT_FLAG_CAUSTICS)), s.uint(0)), s.ieq(seg, s.uint(0))))
        s.store(vis_glass, emit_rt_shadow_query(
            s, tlas_var, hx, hy, hz, gnx, gny, gnz, l_sun[0], l_sun[1], l_sun[2], s.float(10000.0), cull_mask=AAA_RT_MASK_GLASS,
        ))
        s.end_if()
        s.store(vis_sun, s.fmul(svis, s.load_f(vis_glass)))
        s.end_if()
    var v_sun = s.load_f(vis_sun)
    s.begin_if(s.fgt(v_sun, s.float(0.001)))
    var sun_tr = (s.float(1.0), s.float(1.0), s.float(1.0))
    if enable_ray_query:
        sun_tr = _pt_glass_transmittance(s, tlas_var, b_instances, b_globals, (hx, hy, hz), (gnx, gny, gnz), l_sun, s.float(10000.0))
    var str_bsdf_s = emit_ggx_stretched(s, (nx, ny, nz), frame, (vx, vy, vz), (l_sun[0], l_sun[1], l_sun[2])) if special else List[UInt32]()
    var bsdf_s = emit_bsdf_eval_spv(
        s, nx, ny, nz, vx, vy, vz, l_sun[0], l_sun[1], l_sun[2],
        alb_r, alb_g, alb_b, f0_r, f0_g, f0_b, f90,
        rough, metal,
        s.load_f(g_cc), s.load_f(g_ccr),
        s.load_f(g_shr), s.load_f(g_shg), s.load_f(g_shb), s.load_f(g_sh_rgh),
        s.load_f(g_sssr), s.load_f(g_sssg), s.load_f(g_sssb),
        lut_a, lut_b, stretched=str_bsdf_s,
    )
    # Full weight: scattered rays that miss do not collect the sun's irradiance, so nothing complements a MIS share.
    s.store(rad_r, s.fma(s.fmul(s.load_f(tp_r), s.fmul(v_sun, sun_tr[0])), s.fmul(bsdf_s[0], sun_r), s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.fmul(s.load_f(tp_g), s.fmul(v_sun, sun_tr[1])), s.fmul(bsdf_s[1], sun_g), s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.fmul(s.load_f(tp_b), s.fmul(v_sun, sun_tr[2])), s.fmul(bsdf_s[2], sun_b), s.load_f(rad_b)))
    s.end_if()
    s.end_if()

    # NEE 2: 4-Candidate RIS Local / Clustered & LTC Area Lights + Surface-Point Sampling + Veach MIS
    s.begin_if(s.ine(n_lights, s.uint(0)))
    var fn_lights = s.float_from_uint(n_lights)
    var ris_li = s.uvar(s.uint(0))
    var ris_phat = s.fvar(s.float(0.0))
    var ris_wsum = s.fvar(s.float(0.0))
    for c_i in range(4):
        var u_light = _pt_rand2(s, rnd, 1 + c_i)
        var u_cand = u_light[0]
        var u_pick = u_light[1]
        var ci = s.umin(s.isub(n_lights, s.uint(1)), s.saturate_uint(s.fmul(u_cand, fn_lights)))
        var c_off = s.iadd(s.uint(UInt32(AAA_CLUSTER_LIGHTS_BASE)), s.imul(ci, s.uint(UInt32(AAA_CLUSTER_LIGHT_WORDS))))
        var c_dx = s.fsub(s.load_float(b_clusters, c_off), hx)
        var c_dy = s.fsub(s.load_float(b_clusters, s.iadd(c_off, s.uint(1))), hy)
        var c_dz = s.fsub(s.load_float(b_clusters, s.iadd(c_off, s.uint(2))), hz)
        var c_rad = s.nmax(s.float(0.05), s.load_float(b_clusters, s.iadd(c_off, s.uint(3))))
        var c_luma = s.fma(
            s.load_float(b_clusters, s.iadd(c_off, s.uint(4))), s.float(0.2126),
            s.fma(
                s.load_float(b_clusters, s.iadd(c_off, s.uint(5))), s.float(0.7152),
                s.fmul(s.load_float(b_clusters, s.iadd(c_off, s.uint(6))), s.float(0.0722)),
            ),
        )
        var c_kind = s.bit_and(s.load_word(b_clusters, s.iadd(c_off, s.uint(7))), s.uint(0xFF))
        var c_d2 = s.nmax(s.float(1.0e-5), emit_vec3_dot(s, c_dx, c_dy, c_dz, c_dx, c_dy, c_dz))
        var c_invd = s.inverse_sqrt(c_d2)
        var c_ndl = s.nmax(s.float(0.0), s.fmul(emit_vec3_dot(s, nx, ny, nz, c_dx, c_dy, c_dz), c_invd))
        var c_ndl_eff = s.select_f(s.uge(c_kind, s.uint(UInt32(AAA_LIGHT_LTC_RECT))), s.nmax(s.float(0.15), c_ndl), c_ndl)
        var c_win = s.nclamp(s.fsub(s.float(1.0), s.fdiv(c_d2, s.fmul(c_rad, c_rad))), s.float(0.0), s.float(1.0))
        var c_att = s.fdiv(s.fmul(c_win, c_win), s.fadd(c_d2, s.float(0.25)))
        var c_phat = s.nmax(s.float(1.0e-5), s.fmul(s.fmul(c_luma, c_att), c_ndl_eff))
        var c_w = s.fmul(c_phat, fn_lights)
        var new_ws = s.fadd(s.load_f(ris_wsum), c_w)
        s.store(ris_wsum, new_ws)
        s.begin_if(s.flt(s.fmul(u_pick, new_ws), c_w))
        s.store(ris_li, ci)
        s.store(ris_phat, c_phat)
        s.end_if()

    var li = s.load_u(ris_li)
    var sel_phat = s.load_f(ris_phat)
    var ris_w = s.select_f(s.fgt(sel_phat, s.float(1.0e-7)), s.fdiv(s.load_f(ris_wsum), s.fmul(s.float(4.0), sel_phat)), s.float(0.0))
    s.begin_if(s.fgt(ris_w, s.float(0.0)))
    var l_off = s.iadd(s.uint(UInt32(AAA_CLUSTER_LIGHTS_BASE)), s.imul(li, s.uint(UInt32(AAA_CLUSTER_LIGHT_WORDS))))
    var lpx = s.load_float(b_clusters, l_off)
    var lpy = s.load_float(b_clusters, s.iadd(l_off, s.uint(1)))
    var lpz = s.load_float(b_clusters, s.iadd(l_off, s.uint(2)))
    var l_kind = s.bit_and(s.load_word(b_clusters, s.iadd(l_off, s.uint(7))), s.uint(0xFF))
    var l_ux = s.load_float(b_clusters, s.iadd(l_off, s.uint(8)))
    var l_uy = s.load_float(b_clusters, s.iadd(l_off, s.uint(9)))
    var l_uz = s.load_float(b_clusters, s.iadd(l_off, s.uint(10)))
    var l_vx = s.load_float(b_clusters, s.iadd(l_off, s.uint(12)))
    var l_vy = s.load_float(b_clusters, s.iadd(l_off, s.uint(13)))
    var l_vz = s.load_float(b_clusters, s.iadd(l_off, s.uint(14)))
    var is_area_l = s.uge(l_kind, s.uint(UInt32(AAA_LIGHT_LTC_RECT)))
    var is_rect_l = s.ieq(l_kind, s.uint(UInt32(AAA_LIGHT_LTC_RECT)))
    var spx = s.fvar(lpx); var spy = s.fvar(lpy); var spz = s.fvar(lpz)
    var area_l = s.fvar(s.float(0.01))
    s.begin_if(is_area_l)
    # Stratified random point on rectangular / tube area emitter surface for soft penumbra shadows
    var u_area = _pt_rand2(s, rnd, 5)
    var su = s.fma(u_area[0], s.float(2.0), s.float(-1.0))
    var sv = s.fma(u_area[1], s.float(2.0), s.float(-1.0))
    s.store(spx, s.fma(l_ux, su, s.fma(l_vx, sv, lpx)))
    s.store(spy, s.fma(l_uy, su, s.fma(l_vy, sv, lpy)))
    s.store(spz, s.fma(l_uz, su, s.fma(l_vz, sv, lpz)))
    var ulen = s.fsqrt(s.nmax(s.float(1.0e-6), emit_vec3_dot(s, l_ux, l_uy, l_uz, l_ux, l_uy, l_uz)))
    var vlen = s.fsqrt(s.nmax(s.float(1.0e-6), emit_vec3_dot(s, l_vx, l_vy, l_vz, l_vx, l_vy, l_vz)))
    s.store(area_l, s.nmax(s.float(1.0e-4), s.fmul(s.float(4.0), s.fmul(ulen, vlen))))
    s.end_if()
    var rel_x = s.fsub(s.load_f(spx), hx)
    var rel_y = s.fsub(s.load_f(spy), hy)
    var rel_z = s.fsub(s.load_f(spz), hz)
    var d2_l = s.nmax(s.float(1.0e-6), emit_vec3_dot(s, rel_x, rel_y, rel_z, rel_x, rel_y, rel_z))
    var d_l = s.fsqrt(d2_l)
    var inv_dl = s.fdiv(s.float(1.0), d_l)
    var ldx = s.fmul(rel_x, inv_dl); var ldy = s.fmul(rel_y, inv_dl); var ldz = s.fmul(rel_z, inv_dl)
    var ndotl_l = emit_vec3_dot(s, nx, ny, nz, ldx, ldy, ldz)
    var try_light = s.logical_or(s.fgt(ndotl_l, s.float(0.0)), s.logical_and(is_area_l, s.logical_not(is_rect_l)))
    s.begin_if(try_light)
    var vis_l = s.fvar(s.float(1.0))
    if enable_ray_query:
        s.begin_if(has_tlas)
        var t_lmax = s.nmax(s.float(0.01), s.fsub(d_l, s.float(0.02)))
        var lvis = emit_rt_shadow_query(
            s, tlas_var, hx, hy, hz, gnx, gny, gnz,
            ldx, ldy, ldz, t_lmax,
            b_verts=b_verts, b_indices=b_indices, b_instances=b_instances, b_materials=b_materials, bindless_arr=bindless_arr,
        )
        s.store(vis_l, lvis)
        s.end_if()
    var v_l = s.load_f(vis_l)
    s.begin_if(s.logical_and(is_rect_l, s.fgt(v_l, s.float(0.001))))
    # Rectangle: evaluate the material toward the sampled point and share the estimate with scattered rays
    # that cross the light. Glass blocks this ray, since the scattered path also carries the light it bends.
    var clear_l = s.fvar(s.float(1.0))
    if enable_ray_query:
        var gvis = emit_rt_shadow_query(
            s, tlas_var, hx, hy, hz, gnx, gny, gnz,
            ldx, ldy, ldz, s.nmax(s.float(0.01), s.fsub(d_l, s.float(0.02))), cull_mask=AAA_RT_MASK_GLASS,
        )
        s.store(clear_l, gvis)
    var lm = emit_vec3_cross(s, l_ux, l_uy, l_uz, l_vx, l_vy, l_vz)
    var l_dn = s.fneg(emit_vec3_dot(s, ldx, ldy, ldz, lm[0], lm[1], lm[2]))
    var two_sided = s.fgt(s.load_float(b_clusters, s.iadd(l_off, s.uint(11))), s.float(0.5))
    var l_area = s.fmul(s.float(4.0), s.select_f(two_sided, s.fabs(l_dn), s.nmax(s.float(0.0), l_dn)))
    s.begin_if(s.logical_and(s.fgt(l_area, s.float(0.0)), s.fgt(s.load_f(clear_l), s.float(0.0))))
    var str_bsdf_l = emit_ggx_stretched(s, (nx, ny, nz), frame, (vx, vy, vz), (ldx, ldy, ldz)) if special else List[UInt32]()
    var bsdf_l = emit_bsdf_eval_spv(
        s, nx, ny, nz, vx, vy, vz, ldx, ldy, ldz,
        alb_r, alb_g, alb_b, f0_r, f0_g, f0_b, f90,
        rough, metal,
        s.load_f(g_cc), s.load_f(g_ccr),
        s.load_f(g_shr), s.load_f(g_shg), s.load_f(g_shb), s.load_f(g_sh_rgh),
        s.load_f(g_sssr), s.load_f(g_sssg), s.load_f(g_sssb),
        lut_a, lut_b, stretched=str_bsdf_l,
    )
    var h_rl = emit_vec3_normalize(s, s.fadd(vx, ldx), s.fadd(vy, ldy), s.fadd(vz, ldz))
    var ndoth_rl = s.nmax(s.float(0.0), emit_vec3_dot(s, nx, ny, nz, h_rl[0], h_rl[1], h_rl[2]))
    var pdf_scatter = emit_bsdf_pdf_spv(s, ndotl_l, ndotv, ndoth_rl, rough, p_spec, s.load_f(g_cc), s.load_f(g_ccr), str_bsdf_l)
    var pdf_point = s.fdiv(d2_l, s.nmax(s.float(1.0e-12), s.fmul(l_area, fn_lights)))
    var mis_rl = s.select_f(last_bounce, s.float(1.0), _pt_mis_power2(s, pdf_point, pdf_scatter))
    var cdx = s.fsub(lpx, hx); var cdy = s.fsub(lpy, hy); var cdz = s.fsub(lpz, hz)
    var l_win = _pt_light_window(s, emit_vec3_dot(s, cdx, cdy, cdz, cdx, cdy, cdz), s.load_float(b_clusters, s.iadd(l_off, s.uint(3))))
    var w_rl = s.fmul(s.fmul(s.fmul(s.load_f(clear_l), v_l), s.fmul(mis_rl, ris_w)), s.fmul(l_win, s.fdiv(l_area, d2_l)))
    var le_r = s.load_float(b_clusters, s.iadd(l_off, s.uint(4)))
    var le_g = s.load_float(b_clusters, s.iadd(l_off, s.uint(5)))
    var le_b = s.load_float(b_clusters, s.iadd(l_off, s.uint(6)))
    s.begin_if(at_x1)
    var lm_side = s.fdiv(
        s.select_f(s.fgt(l_dn, s.float(0.0)), s.float(1.0), s.float(-1.0)),
        s.fsqrt(s.nmax(s.float(1.0e-12), emit_vec3_dot(s, lm[0], lm[1], lm[2], lm[0], lm[1], lm[2]))),
    )
    _pt_offer(
        s, res, (s.load_f(spx), s.load_f(spy), s.load_f(spz)), (s.fmul(lm[0], lm_side), s.fmul(lm[1], lm_side), s.fmul(lm[2], lm_side)),
        (s.fmul(le_r, l_win), s.fmul(le_g, l_win), s.fmul(le_b, l_win)), s.uint(1),
        s.fmul(w_rl, _pt_luma(s, s.fmul(bsdf_l[0], le_r), s.fmul(bsdf_l[1], le_g), s.fmul(bsdf_l[2], le_b))),
    )
    s.begin_else()
    s.store(rad_r, s.fma(s.fmul(s.load_f(tp_r), w_rl), s.fmul(bsdf_l[0], le_r), s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.fmul(s.load_f(tp_g), w_rl), s.fmul(bsdf_l[1], le_g), s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.fmul(s.load_f(tp_b), w_rl), s.fmul(bsdf_l[2], le_b), s.load_f(rad_b)))
    s.end_if()
    s.end_if()
    s.end_if()
    s.begin_if(s.logical_and(s.logical_not(is_rect_l), s.fgt(v_l, s.float(0.001))))
    var l_tr = (s.float(1.0), s.float(1.0), s.float(1.0))
    if enable_ray_query:
        l_tr = _pt_glass_transmittance(
            s, tlas_var, b_instances, b_globals, (hx, hy, hz), (gnx, gny, gnz), (ldx, ldy, ldz),
            s.nmax(s.float(0.01), s.fsub(d_l, s.float(0.02))),
        )
    var l_col = emit_eval_single_cluster_light(
        s, b_clusters, ltc_lut, li, hx, hy, hz, nx, ny, nz, vx, vy, vz, ndotv,
        alb_r, alb_g, alb_b, f0_r, f0_g, f0_b, f90, lut_a, lut_b, rough, metal,
    )
    # Points, spots and tubes have no surface a scattered ray can hit, so light sampling keeps full weight.
    var w_l = s.fmul(v_l, ris_w)
    s.store(rad_r, s.fma(s.fmul(s.load_f(tp_r), s.fmul(w_l, l_tr[0])), l_col[0], s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.fmul(s.load_f(tp_g), s.fmul(w_l, l_tr[1])), l_col[1], s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.fmul(s.load_f(tp_b), s.fmul(w_l, l_tr[2])), l_col[2], s.load_f(rad_b)))
    s.end_if()
    s.end_if()
    s.end_if()
    s.end_if()

    # NEE 3: Precomputed 64x32 HDRI Vose Alias Table Importance Sampling with Exact Matching Veach MIS PDF
    s.begin_if(s.fgt(ibl_int, s.float(1.0e-4)))
    var u_env = _pt_rand2(s, rnd, 6)
    var u_e0 = u_env[0]
    var u_e1 = u_env[1]
    var u_e2 = _pt_rand2(s, rnd, 7)[0]
    var l_env = _pt_env_alias_sample(s, b_hist, env_alias_off, u_e0, u_e1, u_e2)
    var ndotl_e = s.nmax(s.float(0.0), emit_vec3_dot(s, nx, ny, nz, l_env[0], l_env[1], l_env[2]))
    var ngdotl_e = emit_vec3_dot(s, gnx, gny, gnz, l_env[0], l_env[1], l_env[2])
    s.begin_if(s.logical_and(s.fgt(ndotl_e, s.float(0.005)), s.fgt(ngdotl_e, s.float(0.005))))
    var vis_e = s.fvar(s.float(1.0))
    if enable_ray_query:
        s.begin_if(has_tlas)
        var evis = emit_rt_shadow_query(
            s, tlas_var, hx, hy, hz, gnx, gny, gnz,
            l_env[0], l_env[1], l_env[2], s.float(10000.0),
            b_verts=b_verts, b_indices=b_indices, b_instances=b_instances, b_materials=b_materials, bindless_arr=bindless_arr,
            cull_mask=0xFF,
        )
        s.store(vis_e, evis)
        s.end_if()
    var v_e = s.load_f(vis_e)
    s.begin_if(s.fgt(v_e, s.float(0.001)))
    # The same radiance a scattered ray would collect in this direction, or the two estimates disagree.
    var env_nee = s.sample_cube_lod(env_cube, s.vec3(l_env[0], l_env[1], l_env[2]), s.float(0.0))
    var sky_n = emit_sota_sky_and_clouds_for_ray_spv(
        s,
        b_globals,
        b_hist,
        env_cube,
        bindless_arr,
        hx, hy, hz,
        l_env[0], l_env[1], l_env[2],
        fh,
        s.fmul(s.extract_f(env_nee, 0), ibl_int),
        s.fmul(s.extract_f(env_nee, 1), ibl_int),
        s.fmul(s.extract_f(env_nee, 2), ibl_int),
        s.float(0.0),
        cloud_steps=8,
    )
    var er_n = _pt_sanitize_nonneg(s, sky_n[0])
    var eg_n = _pt_sanitize_nonneg(s, sky_n[1])
    var eb_n = _pt_sanitize_nonneg(s, sky_n[2])
    var str_bsdf_e = emit_ggx_stretched(s, (nx, ny, nz), frame, (vx, vy, vz), (l_env[0], l_env[1], l_env[2])) if special else List[UInt32]()
    var bsdf_e = emit_bsdf_eval_spv(
        s, nx, ny, nz, vx, vy, vz, l_env[0], l_env[1], l_env[2],
        alb_r, alb_g, alb_b, f0_r, f0_g, f0_b, f90,
        rough, metal,
        s.load_f(g_cc), s.load_f(g_ccr),
        s.load_f(g_shr), s.load_f(g_shg), s.load_f(g_shb), s.load_f(g_sh_rgh),
        s.load_f(g_sssr), s.load_f(g_sssg), s.load_f(g_sssb),
        lut_a, lut_b, stretched=str_bsdf_e,
    )
    var h_env = emit_vec3_normalize(s, s.fadd(vx, l_env[0]), s.fadd(vy, l_env[1]), s.fadd(vz, l_env[2]))
    var ndoth_e = s.nmax(s.float(0.0), emit_vec3_dot(s, nx, ny, nz, h_env[0], h_env[1], h_env[2]))
    var pdf_bsdf_e = emit_bsdf_pdf_spv(s, ndotl_e, ndotv, ndoth_e, rough, p_spec, s.load_f(g_cc), s.load_f(g_ccr), str_bsdf_e)
    var pdf_nee_e = l_env[3]
    var mis_e = s.select_f(last_bounce, s.float(1.0), _pt_mis_power2(s, pdf_nee_e, pdf_bsdf_e))
    var w_e = s.fdiv(s.fmul(v_e, mis_e), pdf_nee_e)
    s.begin_if(at_x1)
    _pt_offer(
        s, res, (l_env[0], l_env[1], l_env[2]), (s.float(0.0), s.float(0.0), s.float(0.0)), (er_n, eg_n, eb_n), s.uint(2),
        s.fmul(w_e, _pt_luma(s, s.fmul(bsdf_e[0], er_n), s.fmul(bsdf_e[1], eg_n), s.fmul(bsdf_e[2], eb_n))),
    )
    s.begin_else()
    s.store(rad_r, s.fma(s.fmul(s.load_f(tp_r), w_e), s.fmul(bsdf_e[0], er_n), s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.fmul(s.load_f(tp_g), w_e), s.fmul(bsdf_e[1], eg_n), s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.fmul(s.load_f(tp_b), w_e), s.fmul(bsdf_e[2], eb_n), s.load_f(rad_b)))
    s.end_if()
    s.end_if()
    s.end_if()
    s.end_if()

    # Stop if no remaining bounces
    s.break_if(last_bounce)

    # Unified 3-Lobe Indirect BSDF Importance Sampling (Clearcoat GGX-VNDF + Base Specular GGX-VNDF + Cosine Diffuse)
    # Matches exact mixture probabilities in `emit_bsdf_pdf_spv`: `w_cc = clamp(cc_w, 0, 1) * 0.25`.
    var cc_w = s.nclamp(s.load_f(g_cc), s.float(0.0), s.float(1.0))
    var cc_r = s.nclamp(s.load_f(g_ccr), s.float(0.03), s.float(1.0))
    var w_cc = s.fmul(cc_w, s.float(0.25))

    var u_lobe = _pt_rand2(s, rnd, 8)[0]
    var u_dir = _pt_rand2(s, rnd, 9)
    var u_b1 = u_dir[0]
    var u_b2 = u_dir[1]
    var pick_cc = s.flt(u_lobe, w_cc)
    var u_base = s.nclamp(
        s.fdiv(s.fsub(u_lobe, w_cc), s.nmax(s.float(1.0e-5), s.fsub(s.float(1.0), w_cc))),
        s.float(0.0),
        s.float(0.999999),
    )
    var eff_smp_r = s.select_f(pick_cc, cc_r, rough)
    var eff_smp_ps = s.select_f(pick_cc, s.float(1.0), p_spec)
    var eff_smp_u = s.select_f(pick_cc, s.float(0.0), u_base)
    # The coat is polished evenly, so only the base uses the brushed widths
    var smp_frame = frame.copy()
    if special:
        smp_frame[6] = s.select_f(pick_cc, s.nmax(s.float(0.004), s.fmul(cc_r, cc_r)), frame[6])
        smp_frame[7] = s.select_f(pick_cc, s.nmax(s.float(0.004), s.fmul(cc_r, cc_r)), frame[7])
    var smp = emit_bsdf_sample_spv(s, nx, ny, nz, vx, vy, vz, eff_smp_r, eff_smp_ps, eff_smp_u, u_b1, u_b2, smp_frame)
    var lx_b = smp[0]
    var ly_b = smp[1]
    var lz_b = smp[2]
    var sample_spec = s.logical_or(pick_cc, smp[4])
    var ndotl_b = emit_vec3_dot(s, nx, ny, nz, lx_b, ly_b, lz_b)
    var ngdotl_b = emit_vec3_dot(s, gnx, gny, gnz, lx_b, ly_b, lz_b)
    s.break_if(s.logical_or(s.fle(ndotl_b, s.float(0.0001)), s.fle(ngdotl_b, s.float(0.0001))))

    var str_bsdf_ind = emit_ggx_stretched(s, (nx, ny, nz), frame, (vx, vy, vz), (lx_b, ly_b, lz_b)) if special else List[UInt32]()
    var bsdf_ind = emit_bsdf_eval_spv(
        s, nx, ny, nz, vx, vy, vz, lx_b, ly_b, lz_b,
        alb_r, alb_g, alb_b, f0_r, f0_g, f0_b, f90,
        rough, metal,
        cc_w, cc_r,
        s.load_f(g_shr), s.load_f(g_shg), s.load_f(g_shb), s.load_f(g_sh_rgh),
        s.load_f(g_sssr), s.load_f(g_sssg), s.load_f(g_sssb),
        lut_a, lut_b, stretched=str_bsdf_ind,
    )
    var h_b = emit_vec3_normalize(s, s.fadd(vx, lx_b), s.fadd(vy, ly_b), s.fadd(vz, lz_b))
    var ndoth_b = s.nmax(s.float(0.0), emit_vec3_dot(s, nx, ny, nz, h_b[0], h_b[1], h_b[2]))
    var pdf_b = emit_bsdf_pdf_spv(s, ndotl_b, ndotv, ndoth_b, rough, p_spec, cc_w, cc_r, str_bsdf_ind)
    var inv_pdf_b = s.fdiv(s.float(1.0), s.nmax(s.float(1.0e-5), pdf_b))
    s.store(tp_r, s.fmul(s.load_f(tp_r), s.fmul(bsdf_ind[0], inv_pdf_b)))
    s.store(tp_g, s.fmul(s.load_f(tp_g), s.fmul(bsdf_ind[1], inv_pdf_b)))
    s.store(tp_b, s.fmul(s.load_f(tp_b), s.fmul(bsdf_ind[2], inv_pdf_b)))
    s.begin_if(at_x1)
    # Beyond x1 the path starts over with weight 1 and an empty sum: what it collects is the radiance reaching x1.
    s.store(rs, s.uint(1))
    s.store(x1_f[0], s.fmul(bsdf_ind[0], inv_pdf_b))
    s.store(x1_f[1], s.fmul(bsdf_ind[1], inv_pdf_b))
    s.store(x1_f[2], s.fmul(bsdf_ind[2], inv_pdf_b))
    s.store(kept[0], s.load_f(rad_r)); s.store(kept[1], s.load_f(rad_g)); s.store(kept[2], s.load_f(rad_b))
    s.store(rad_r, s.float(0.0)); s.store(rad_g, s.float(0.0)); s.store(rad_b, s.float(0.0))
    s.store(tp_r, s.float(1.0)); s.store(tp_g, s.float(1.0)); s.store(tp_b, s.float(1.0))
    s.end_if()
    s.store(rd_x, lx_b); s.store(rd_y, ly_b); s.store(rd_z, lz_b)
    var alpha_b = s.nmax(s.float(0.002), s.fmul(eff_smp_r, eff_smp_r))
    s.store(ray_rough_a, s.select_f(sample_spec, s.nmax(s.load_f(ray_rough_a), alpha_b), s.float(0.5)))
    s.store(prev_bsdf_pdf, pdf_b)
    s.store(prev_was_delta, s.uint(0))

    var eps_b = s.float(0.002)
    s.store(ro_x, s.fma(gnx, eps_b, hx))
    s.store(ro_y, s.fma(gny, eps_b, hy))
    s.store(ro_z, s.fma(gnz, eps_b, hz))

    # Russian Roulette starting at bounce >= 2
    s.begin_if(s.uge(b_cur, s.uint(2)))
    var max_tp = s.nmax(s.load_f(tp_r), s.nmax(s.load_f(tp_g), s.load_f(tp_b)))
    var p_rr = s.nclamp(max_tp, s.float(0.05), s.float(0.95))
    var u_rr = _pt_rand2(s, rnd, 10)[0]
    s.break_if(s.fgt(u_rr, p_rr))
    var inv_rr = s.fdiv(s.float(1.0), p_rr)
    s.store(tp_r, s.fmul(s.load_f(tp_r), inv_rr))
    s.store(tp_g, s.fmul(s.load_f(tp_g), inv_rr))
    s.store(tp_b, s.fmul(s.load_f(tp_b), inv_rr))
    s.end_if()
    s.end_if()  # end opaque PBR branch (`handled_glass == 0`)

    s.store(bounce, s.iadd(b_cur, s.select_u(s.ieq(s.load_u(handled_glass), s.uint(0)), s.uint(1), s.uint(0))))
    s.store(segment, s.iadd(seg, s.uint(1)))
    s.end_loop()

    if cached:
        s.begin_if(s.ine(s.load_u(learn[0]), s.uint(0)))
        var cam_l = (s.load_float(b_globals, s.uint(32)), s.load_float(b_globals, s.uint(33)), s.load_float(b_globals, s.uint(34)))
        var at_l = _pt_cache_find(
            s, b_hist, s.push_word(15), (s.load_f(learn[1]), s.load_f(learn[2]), s.load_f(learn[3])),
            (s.load_f(learn[4]), s.load_f(learn[5]), s.load_f(learn[6])), cam_l, frame_no,
            s.bit_xor(seed_b, s.imul(sample_idx, s.uint(0x6C078965))), True,
        )
        s.begin_if(s.ine(at_l, s.uint(0)))
        # Invocations may race here; a lost update only drops a sample
        var had = s.nmin(s.load_float(b_hist, s.iadd(at_l, s.uint(4))), s.float(PT_CACHE_CAP))
        var step_l = s.fdiv(s.float(1.0), s.fadd(had, s.float(1.0)))
        var totals = [s.load_f(rad_r), s.load_f(rad_g), s.load_f(rad_b)]
        for k in range(3):
            var t_l = s.load_f(learn[7 + k])
            var got = _pt_sanitize_nonneg(s, s.fdiv(s.fsub(totals[k], s.load_f(learn[10 + k])), s.nmax(s.float(1.0e-6), t_l)), Float32(1.0e6))
            var old = s.select_f(s.fgt(had, s.float(0.5)), s.load_float(b_hist, s.iadd(at_l, s.uint(UInt32(1 + k)))), s.float(0.0))
            s.store_float(b_hist, s.iadd(at_l, s.uint(UInt32(1 + k))), s.fma(s.fsub(got, old), step_l, old))
        s.store_float(b_hist, s.iadd(at_l, s.uint(4)), s.fadd(had, s.float(1.0)))
        s.store_word(b_hist, s.iadd(at_l, s.uint(5)), frame_no)
        s.end_if()
        s.end_if()

    if enable_ray_query and resample:
        _pt_reuse_paths(
            s, tlas_var, b_verts, b_indices, b_instances, b_materials, b_globals, b_hist, bindless_arr,
            reuse, pt_flags, pix, w_u, h_u, fw, fh, rs, res, x1, x1m, x1_f, x2p, kept, (rad_r, rad_g, rad_b),
            (prim_hx, prim_hy, prim_hz),
        )

    # Photons that landed on this pixel, in 1/1024 steps
    s.begin_if(s.ine(s.push_word(14), s.uint(0)))
    var sp = s.iadd(s.push_word(14), s.imul(pix, s.uint(3)))
    s.store(rad_r, s.fma(s.float_from_uint(s.load_word(b_hist, sp)), s.float(1.0 / PT_SPLAT_SCALE), s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.float_from_uint(s.load_word(b_hist, s.iadd(sp, s.uint(1)))), s.float(1.0 / PT_SPLAT_SCALE), s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.float_from_uint(s.load_word(b_hist, s.iadd(sp, s.uint(2)))), s.float(1.0 / PT_SPLAT_SCALE), s.load_f(rad_b)))
    s.end_if()

    # Progressive accumulation + exact online Welford `M2` luminance variance in `BIND_AAA_HISTORY` (`AAA_PT_ACCUM_WORDS = 6`)
    var sample_r = _pt_sanitize_nonneg(s, s.load_f(rad_r))
    var sample_g = _pt_sanitize_nonneg(s, s.load_f(rad_g))
    var sample_b = _pt_sanitize_nonneg(s, s.load_f(rad_b))
    var samp_luma = s.fma(sample_r, s.float(0.2126), s.fma(sample_g, s.float(0.7152), s.fmul(sample_b, s.float(0.0722))))

    var sum_r = s.fvar(sample_r)
    var sum_g = s.fvar(sample_g)
    var sum_b = s.fvar(sample_b)
    var cnt_f = s.fvar(s.float(1.0))
    var m2_v = s.fvar(s.float(0.0))
    var ml_v = s.fvar(samp_luma)

    s.begin_if(s.logical_not(reset_accum))
    var pr_r = _pt_sanitize_nonneg(s, s.load_float(b_hist, acc_base), Float32(1.0e24))
    var pr_g = _pt_sanitize_nonneg(s, s.load_float(b_hist, s.iadd(acc_base, s.uint(1))), Float32(1.0e24))
    var pr_b = _pt_sanitize_nonneg(s, s.load_float(b_hist, s.iadd(acc_base, s.uint(2))), Float32(1.0e24))
    var pr_n = _pt_sanitize_nonneg(s, s.load_float(b_hist, s.iadd(acc_base, s.uint(3))), Float32(1.0e12))
    var pr_m2 = _pt_sanitize_nonneg(s, s.load_float(b_hist, s.iadd(acc_base, s.uint(4))), Float32(1.0e24))
    var pr_ml = _pt_sanitize_nonneg(s, s.load_float(b_hist, s.iadd(acc_base, s.uint(5))), Float32(1.0e20))
    var new_n = s.fadd(pr_n, s.float(1.0))
    var delta1 = s.fsub(samp_luma, pr_ml)
    var new_ml = s.fadd(pr_ml, s.fdiv(delta1, s.nmax(s.float(1.0), new_n)))
    var delta2 = s.fsub(samp_luma, new_ml)
    var new_m2 = s.fma(delta1, delta2, pr_m2)
    s.store(sum_r, s.fadd(pr_r, sample_r))
    s.store(sum_g, s.fadd(pr_g, sample_g))
    s.store(sum_b, s.fadd(pr_b, sample_b))
    s.store(cnt_f, new_n)
    s.store(m2_v, s.nmax(s.float(0.0), new_m2))
    s.store(ml_v, new_ml)
    s.end_if()

    var fin_sum_r = s.load_f(sum_r)
    var fin_sum_g = s.load_f(sum_g)
    var fin_sum_b = s.load_f(sum_b)
    var fin_cnt = s.nmax(s.float(1.0), s.load_f(cnt_f))
    var fin_m2 = s.load_f(m2_v)
    var fin_ml = s.load_f(ml_v)
    s.store_float(b_hist, acc_base, fin_sum_r)
    s.store_float(b_hist, s.iadd(acc_base, s.uint(1)), fin_sum_g)
    s.store_float(b_hist, s.iadd(acc_base, s.uint(2)), fin_sum_b)
    s.store_float(b_hist, s.iadd(acc_base, s.uint(3)), fin_cnt)
    s.store_float(b_hist, s.iadd(acc_base, s.uint(4)), fin_m2)
    s.store_float(b_hist, s.iadd(acc_base, s.uint(5)), fin_ml)

    var inv_cnt = s.fdiv(s.float(1.0), fin_cnt)
    s.begin_if(s.ine(aov_off, s.uint(0)))
    for k in range(6):
        var a_at = s.iadd(aov_off, s.iadd(s.imul(pix, s.uint(6)), s.uint(UInt32(k))))
        var a_new = s.load_f(aov[k])
        var a_old = s.select_f(s.fgt(fin_cnt, s.float(1.5)), s.load_float(b_hist, a_at), a_new)
        s.store_float(b_hist, a_at, s.fma(s.fsub(a_new, a_old), inv_cnt, a_old))
    # After the guides: how far the first surface is, as d / (d + PT_DEPTH_HALF) so that the mean stays bounded
    var z_at = s.iadd(aov_off, s.iadd(s.imul(s.imul(w_u, h_u), s.uint(6)), pix))
    var z_new = s.fdiv(s.load_f(prim_t), s.fadd(s.load_f(prim_t), s.float(PT_DEPTH_HALF)))
    var z_old = s.select_f(s.fgt(fin_cnt, s.float(1.5)), s.load_float(b_hist, z_at), z_new)
    s.store_float(b_hist, z_at, s.fma(s.fsub(z_new, z_old), inv_cnt, z_old))
    s.end_if()
    var res_r = s.fmul(fin_sum_r, inv_cnt)
    var res_g = s.fmul(fin_sum_g, inv_cnt)
    var res_b = s.fmul(fin_sum_b, inv_cnt)
    var res_z = s.load_f(prim_t)

    # Write resolved (or albedo-demodulated when `AAA_PT_FLAG_DEMOD_ALBEDO` is set) HDR + Guide AOVs
    # to `BIND_AAA_HDR_OUT` AND crisp + primary-hit albedo guides to `BIND_AAA_POST_SCRATCH[1024 + pix * 8]` for `SotaMlDenoiser`!
    var p_alb_r = s.nmax(s.float(0.03), s.load_f(prim_alb_r))
    var p_alb_g = s.nmax(s.float(0.03), s.load_f(prim_alb_g))
    var p_alb_b = s.nmax(s.float(0.03), s.load_f(prim_alb_b))
    var p_crisp_r = s.load_f(prim_crisp_r)
    var p_crisp_g = s.load_f(prim_crisp_g)
    var p_crisp_b = s.load_f(prim_crisp_b)
    var out_hdr_r = s.select_f(demod_albedo, s.fdiv(s.nmax(s.float(0.0), s.fsub(res_r, p_crisp_r)), p_alb_r), res_r)
    var out_hdr_g = s.select_f(demod_albedo, s.fdiv(s.nmax(s.float(0.0), s.fsub(res_g, p_crisp_g)), p_alb_g), res_g)
    var out_hdr_b = s.select_f(demod_albedo, s.fdiv(s.nmax(s.float(0.0), s.fsub(res_b, p_crisp_b)), p_alb_b), res_b)

    var hdr_base = s.imul(pix, s.uint(8))
    var oct_n = emit_oct_encode_normal_spv(s, s.load_f(prim_nx), s.load_f(prim_ny), s.load_f(prim_nz))
    var sample_var = s.select_f(
        s.fgt(fin_cnt, s.float(1.5)),
        s.fdiv(fin_m2, s.fsub(fin_cnt, s.float(1.0))),
        s.float(0.0),
    )
    s.store_float(b_hdr, hdr_base, out_hdr_r)
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(1)), out_hdr_g)
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(2)), out_hdr_b)
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(3)), res_z)
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(4)), sample_var)
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(5)), s.load_f(prim_rough))
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(6)), oct_n[0])
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(7)), oct_n[1])

    # Demodulated crisp + albedo guide record at `SOTA_ML_POST_BASE = 1024` for live `sota_ml_denoise`
    # AND persistent copy in `b_hist[guide_off + pix * 6]` so `sem_converged` frames never read clobbered post scratch!
    # Project primary hit through `prev_view_proj` (`b_globals[16..31]`) for exact screen-space motion vectors (#013)!
    var cur_u_mv = s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw)
    var cur_v_mv = s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh)
    var pclip = emit_mat4_mul_point(s, b_globals, s.uint(16), s.load_f(prim_hx), s.load_f(prim_hy), s.load_f(prim_hz))
    var valid_mv = s.logical_and(s.ine(s.load_u(prim_hit), s.uint(0)), s.fgt(pclip[3], s.float(1.0e-4)))
    var inv_pw = s.fdiv(s.float(1.0), s.nmax(s.float(1.0e-4), pclip[3]))
    var prev_u_mv = s.fma(s.fmul(pclip[0], inv_pw), s.float(0.5), s.float(0.5))
    var prev_v_mv = s.fma(s.fmul(pclip[1], inv_pw), s.float(-0.5), s.float(0.5))
    var pt_mv_u = s.select_f(valid_mv, s.fsub(cur_u_mv, prev_u_mv), s.float(0.0))
    var pt_mv_v = s.select_f(valid_mv, s.fsub(cur_v_mv, prev_v_mv), s.float(0.0))
    var g_post_base = s.iadd(s.uint(1024), s.imul(pix, s.uint(8)))
    s.store_float(b_post, g_post_base, p_crisp_r)
    s.store_float(b_post, s.iadd(g_post_base, s.uint(1)), p_crisp_g)
    s.store_float(b_post, s.iadd(g_post_base, s.uint(2)), p_crisp_b)
    s.store_float(b_post, s.iadd(g_post_base, s.uint(3)), p_alb_r)
    s.store_float(b_post, s.iadd(g_post_base, s.uint(4)), p_alb_g)
    s.store_float(b_post, s.iadd(g_post_base, s.uint(5)), p_alb_b)
    s.store_float(b_post, s.iadd(g_post_base, s.uint(6)), pt_mv_u)
    s.store_float(b_post, s.iadd(g_post_base, s.uint(7)), pt_mv_v)
    s.begin_if(s.ine(guide_off, s.uint(0)))
    var p_gb = s.iadd(guide_off, s.imul(pix, s.uint(6)))
    s.store_float(b_hist, p_gb, p_crisp_r)
    s.store_float(b_hist, s.iadd(p_gb, s.uint(1)), p_crisp_g)
    s.store_float(b_hist, s.iadd(p_gb, s.uint(2)), p_crisp_b)
    s.store_float(b_hist, s.iadd(p_gb, s.uint(3)), p_alb_r)
    s.store_float(b_hist, s.iadd(p_gb, s.uint(4)), p_alb_g)
    s.store_float(b_hist, s.iadd(p_gb, s.uint(5)), p_alb_b)
    s.end_if()

    # Mirror resolved linear HDR to `BIND_AAA_HISTORY[hist_out_off + pix * 4]` for `readback_resolved_hdr()`
    var h_out = s.iadd(hist_out_off, s.imul(pix, s.uint(4)))
    s.store_float(b_hist, h_out, res_r)
    s.store_float(b_hist, s.iadd(h_out, s.uint(1)), res_g)
    s.store_float(b_hist, s.iadd(h_out, s.uint(2)), res_b)
    s.store_float(b_hist, s.iadd(h_out, s.uint(3)), res_z)

    return s.finish()
