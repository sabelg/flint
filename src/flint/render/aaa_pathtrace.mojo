"""Milestone M3.3: Pure-Mojo Offline Multi-Bounce Monte Carlo Path Tracer (`aaa_pathtrace.mojo`).

Implements a `ShaderDsl` + `SPV_KHR_ray_query` compute pipeline (`aaa_pathtrace_shader`) supporting:
  1. Stratified/PCG sub-pixel anti-aliasing + physical thin-lens aperture DOF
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
  4. Progressive `RGBA32F` accumulation in `BIND_AAA_HISTORY` (`1 / sample_idx` arithmetic mean)
     resolved into `BIND_AAA_HDR_OUT` (`pix * 8`) for Bloom, Auto-Exposure, Display Tonemap & Readback.
"""
from std.math import cos, sin, sqrt
from flint.render.spirv import AaaSpirvModule, MODEL_GL_COMPUTE
from flint.render.shader_dsl import ShaderDsl
from flint.render.aaa_visbuffer import (
    AAA_BACKGROUND_WORD,
    AAA_CAMERA_FAR_WORD,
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
    emit_vec3_cross,
    emit_vec3_dot,
    emit_vec3_normalize,
)
from flint.render.aaa_bsdf import emit_bsdf_eval_spv, emit_bsdf_pdf_spv
from flint.render.aaa_clustered_lights import (
    AAA_CLUSTER_LIGHTS_BASE,
    AAA_CLUSTER_LIGHT_WORDS,
    AAA_LIGHT_LTC_RECT,
    emit_eval_single_cluster_light,
)
from flint.render.aaa_glass import (
    AAA_GLASS_ENTRY_WORDS,
    AAA_GLOBALS_GLASS_COUNT_WORD,
    AAA_GLOBALS_GLASS_TABLE_WORD,
    AAA_INSTANCE_GLASS_BIT,
    AAA_MAX_GLASS_MATERIALS,
)
from flint.render.aaa_raytracing import (
    emit_rt_shadow_query,
    emit_rt_trace_and_unpack_gbuffer_hit,
)
from flint.render.aaa_sky_atmosphere import (
    emit_eval_sky_and_clouds_for_ray_spv,
    emit_oct_encode_normal_spv,
)
from flint.render.aaa_visbuffer_shade import (
    emit_cosine_hemisphere_dir,
    emit_heitz_bounded_vndf_dir,
    emit_pcg_hash_f01,
)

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
comptime AAA_GLOBALS_PT_N_INSTANCES_WORD: Int = 240
comptime AAA_GLOBALS_PT_N_MATERIALS_WORD: Int = 241
comptime AAA_GLOBALS_PT_N_LIGHTS_WORD: Int = 242
comptime AAA_GLOBALS_PT_FIREFLY_CLAMP_WORD: Int = 243

# Block B: `[520..535]` shutter-start camera basis (`prev_cam_pos, prev_near_z, prev_fwd, prev_tan_x, prev_right, prev_tan_y, prev_up, prev_fov_y`)
comptime AAA_GLOBALS_PT_PREV_CAM_WORD: Int = 520

comptime AAA_PT_FLAG_ACTIVE: UInt32 = 1
comptime AAA_PT_FLAG_HAS_TLAS: UInt32 = 2
comptime AAA_PT_FLAG_DOF_ENABLED: UInt32 = 4
comptime AAA_PT_FLAG_CAM_SHUTTER_INTERP: UInt32 = 8
comptime AAA_PT_FLAG_ORTHO: UInt32 = 16
comptime AAA_PT_FLAG_RESET_ACCUM: UInt32 = 32
comptime AAA_PT_ACCUM_WORDS: Int = 6  # [sum_r, sum_g, sum_b, cnt_f, welford_m2, mean_luma]


def _pt_env_2d_cdf_weights(
    mut s: AaaSpirvModule, env_cube: Tuple[UInt32, UInt32]
) -> Tuple[List[UInt32], List[UInt32], UInt32]:
    """Builds a 4x4 equal-solid-angle spherical 2D-CDF (`cos_theta in [-1, 1]`, `phi in [0, 2*pi]`)
    directly from coarse `lod = 4.0` cubemap taps so HDRI NEE and miss-ray MIS share an identical
    analytical solid-angle PDF `(4 / pi) * (w_rc / tot_w)`."""
    var cells = List[UInt32](capacity=16)
    var row_w = List[UInt32](capacity=4)
    var tot_w = s.float(0.0)
    for r in range(4):
        var cos_t = Float32(-1.0) + (Float32(r) + Float32(0.5)) * Float32(0.5)
        var sin_t = sqrt(max(Float32(0.0), Float32(1.0) - cos_t * cos_t))
        var rw = s.float(0.0)
        for c in range(4):
            var phi = (Float32(c) + Float32(0.5)) * Float32(1.57079633)
            var dx = sin_t * cos(phi)
            var dz = sin_t * sin(phi)
            var tap = s.sample_cube_lod(env_cube, s.vec3(s.float(dx), s.float(cos_t), s.float(dz)), s.float(4.0))
            var luma = s.fma(
                s.extract_f(tap, 0), s.float(0.2126),
                s.fma(s.extract_f(tap, 1), s.float(0.7152), s.fmul(s.extract_f(tap, 2), s.float(0.0722))),
            )
            var w_rc = s.nmax(s.float(1.0e-3), luma)
            cells.append(w_rc)
            rw = s.fadd(rw, w_rc)
        row_w.append(rw)
        tot_w = s.fadd(tot_w, rw)
    return (cells^, row_w^, s.nmax(s.float(1.0e-4), tot_w))


def _pt_env_2d_cdf_sample(
    mut s: AaaSpirvModule,
    env_cube: Tuple[UInt32, UInt32],
    u0: UInt32,
    u1: UInt32,
) -> Tuple[UInt32, UInt32, UInt32, UInt32]:
    """Importance-samples a direction from the 4x4 equal-solid-angle HDRI 2D-CDF.
    Returns `(dx, dy, dz, pdf_solid_angle)`."""
    var cdf = _pt_env_2d_cdf_weights(s, env_cube)
    var cells = cdf[0].copy()
    var row_w = cdf[1].copy()
    var tot_w = cdf[2]

    # Marginal 1D row inversion (`cos_theta` stratum `r in 0..3`)
    var target_r = s.fmul(u0, tot_w)
    var r0 = row_w[0]
    var r01 = s.fadd(r0, row_w[1])
    var r012 = s.fadd(r01, row_w[2])
    var is_r0 = s.flt(target_r, r0)
    var is_r1 = s.logical_and(s.logical_not(is_r0), s.flt(target_r, r01))
    var is_r2 = s.logical_and(s.logical_not(s.logical_or(is_r0, is_r1)), s.flt(target_r, r012))

    var r_base = s.select_f(is_r0, s.float(-1.0), s.select_f(is_r1, s.float(-0.5), s.select_f(is_r2, s.float(0.0), s.float(0.5))))
    var r_cdf_lo = s.select_f(is_r0, s.float(0.0), s.select_f(is_r1, r0, s.select_f(is_r2, r01, r012)))
    var r_sel_w = s.nmax(s.float(1.0e-4), s.select_f(is_r0, row_w[0], s.select_f(is_r1, row_w[1], s.select_f(is_r2, row_w[2], row_w[3]))))
    var frac_r = s.nclamp(s.fdiv(s.fsub(target_r, r_cdf_lo), r_sel_w), s.float(0.0), s.float(1.0))
    var cos_t = s.nclamp(s.fma(frac_r, s.float(0.5), r_base), s.float(-0.9999), s.float(0.9999))
    var sin_t = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(cos_t, cos_t))))

    # Conditional 1D column inversion (`phi` stratum `c in 0..3` for selected row)
    var c0 = s.select_f(is_r0, cells[0], s.select_f(is_r1, cells[4], s.select_f(is_r2, cells[8], cells[12])))
    var c1 = s.select_f(is_r0, cells[1], s.select_f(is_r1, cells[5], s.select_f(is_r2, cells[9], cells[13])))
    var c2 = s.select_f(is_r0, cells[2], s.select_f(is_r1, cells[6], s.select_f(is_r2, cells[10], cells[14])))
    var c3 = s.select_f(is_r0, cells[3], s.select_f(is_r1, cells[7], s.select_f(is_r2, cells[11], cells[15])))

    var target_c = s.fmul(u1, r_sel_w)
    var c01 = s.fadd(c0, c1)
    var c012 = s.fadd(c01, c2)
    var is_c0 = s.flt(target_c, c0)
    var is_c1 = s.logical_and(s.logical_not(is_c0), s.flt(target_c, c01))
    var is_c2 = s.logical_and(s.logical_not(s.logical_or(is_c0, is_c1)), s.flt(target_c, c012))

    var c_base = s.select_f(is_c0, s.float(0.0), s.select_f(is_c1, s.float(1.57079633), s.select_f(is_c2, s.float(3.14159265), s.float(4.71238898))))
    var c_cdf_lo = s.select_f(is_c0, s.float(0.0), s.select_f(is_c1, c0, s.select_f(is_c2, c01, c012)))
    var c_sel_w = s.nmax(s.float(1.0e-4), s.select_f(is_c0, c0, s.select_f(is_c1, c1, s.select_f(is_c2, c2, c3))))
    var frac_c = s.nclamp(s.fdiv(s.fsub(target_c, c_cdf_lo), c_sel_w), s.float(0.0), s.float(1.0))
    var phi = s.fma(frac_c, s.float(1.57079633), c_base)

    var dx = s.fmul(sin_t, s.fcos(phi))
    var dz = s.fmul(sin_t, s.fsin(phi))
    # Each of the 16 cells has solid angle `4*pi / 16 = pi / 4` -> `pdf = (4 / pi) * (c_sel_w / tot_w)`
    var pdf_env = s.nmax(s.float(1.0e-5), s.fmul(s.float(1.27323954), s.fdiv(c_sel_w, tot_w)))
    return (dx, cos_t, dz, pdf_env)


def _pt_env_2d_cdf_pdf(
    mut s: AaaSpirvModule,
    env_cube: Tuple[UInt32, UInt32],
    dx: UInt32,
    dy: UInt32,
    dz: UInt32,
) -> UInt32:
    """Exact matching solid-angle PDF `(4 / pi) * (w_rc / tot_w)` for miss rays against `_pt_env_2d_cdf_sample`."""
    var cdf = _pt_env_2d_cdf_weights(s, env_cube)
    var cells = cdf[0].copy()
    var tot_w = cdf[2]

    var is_r0 = s.flt(dy, s.float(-0.5))
    var is_r1 = s.logical_and(s.logical_not(is_r0), s.flt(dy, s.float(0.0)))
    var is_r2 = s.logical_and(s.logical_not(s.logical_or(is_r0, is_r1)), s.flt(dy, s.float(0.5)))

    var phi_raw = s.fatan2(dz, dx)
    var phi = s.select_f(s.flt(phi_raw, s.float(0.0)), s.fadd(phi_raw, s.float(6.28318531)), phi_raw)
    var is_c0 = s.flt(phi, s.float(1.57079633))
    var is_c1 = s.logical_and(s.logical_not(is_c0), s.flt(phi, s.float(3.14159265)))
    var is_c2 = s.logical_and(s.logical_not(s.logical_or(is_c0, is_c1)), s.flt(phi, s.float(4.71238898)))

    var c0 = s.select_f(is_r0, cells[0], s.select_f(is_r1, cells[4], s.select_f(is_r2, cells[8], cells[12])))
    var c1 = s.select_f(is_r0, cells[1], s.select_f(is_r1, cells[5], s.select_f(is_r2, cells[9], cells[13])))
    var c2 = s.select_f(is_r0, cells[2], s.select_f(is_r1, cells[6], s.select_f(is_r2, cells[10], cells[14])))
    var c3 = s.select_f(is_r0, cells[3], s.select_f(is_r1, cells[7], s.select_f(is_r2, cells[11], cells[15])))
    var c_sel_w = s.select_f(is_c0, c0, s.select_f(is_c1, c1, s.select_f(is_c2, c2, c3)))
    return s.nmax(s.float(1.0e-5), s.fmul(s.float(1.27323954), s.fdiv(c_sel_w, tot_w)))


@always_inline
def _pt_rand_f01(mut s: AaaSpirvModule, rng_var: UInt32) -> UInt32:
    var res = emit_pcg_hash_f01(s, s.load_u(rng_var))
    s.store(rng_var, res[0])
    return res[1]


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


@always_inline
def _pt_eval_bsdf_pdf(
    mut s: AaaSpirvModule,
    ndotl: UInt32,
    ndotv: UInt32,
    ndoth: UInt32,
    rough: UInt32,
    p_spec: UInt32,
    cc_weight: UInt32,
    cc_rough: UInt32,
) -> UInt32:
    """Delegates to unified `aaa_bsdf.emit_bsdf_pdf_spv`."""
    return emit_bsdf_pdf_spv(s, ndotl, ndotv, ndoth, rough, p_spec, cc_weight, cc_rough)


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


def aaa_pathtrace_shader(enable_ray_query: Bool = True) -> List[UInt32]:
    """Multi-bounce Monte Carlo path tracer (`group = 8 x 8` at native `output_w x output_h`).
    Push[0]=out_w, Push[1]=out_h, Push[2]=sample_idx, Push[3]=max_bounces,
    Push[4]=accum_word_off, Push[5]=hist_out_off, Push[6]=reset_accum (0|1), Push[7]=pt_flags."""
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        enable_ray_query=enable_ray_query,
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
    s.return_if(s.logical_or(s.uge(px, w_u), s.uge(py, h_u)))

    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)

    # Independent pixel + sample PRNG initialization (2 warm-up hashes to avoid pixel correlation)
    var s0 = s.bit_xor(
        s.iadd(s.imul(px, s.uint(1973)), s.imul(py, s.uint(9277))),
        s.iadd(s.imul(sample_idx, s.uint(26699)), s.uint(0x9E3779B9)),
    )
    var rng = s.uvar(s.bit_or(s0, s.uint(1)))
    _ = _pt_rand_f01(s, rng)
    _ = _pt_rand_f01(s, rng)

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
    var u_sh = _pt_rand_f01(s, rng)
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
    var jx = _pt_rand_f01(s, rng)
    var jy = _pt_rand_f01(s, rng)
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
    var u_dk0 = _pt_rand_f01(s, rng)
    var u_dk1 = _pt_rand_f01(s, rng)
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
    var prim_nx = s.fvar(s.float(0.0))
    var prim_ny = s.fvar(s.float(1.0))
    var prim_nz = s.fvar(s.float(0.0))
    var prim_alb_r = s.fvar(s.float(1.0))
    var prim_alb_g = s.fvar(s.float(1.0))
    var prim_alb_b = s.fvar(s.float(1.0))
    var prim_rough = s.fvar(s.float(0.5))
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

    var bounce = s.uvar(s.uint(0))
    s.begin_loop()
    var b_cur = s.load_u(bounce)
    s.break_if(s.uge(b_cur, max_bounces))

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
        s.end_if()

    # Miss Branch -> Solid background (primary) or HDRI / Bruneton Sky + 3D Nubis Clouds
    s.begin_if(s.ieq(s.load_u(hit_flag), s.uint(0)))
    var bg_word = s.load_float(b_globals, s.uint(UInt32(AAA_BACKGROUND_WORD)))
    var use_solid_bg = s.logical_and(s.ieq(b_cur, s.uint(0)), s.flt(bg_word, s.float(0.0)))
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
    var sky_col = emit_eval_sky_and_clouds_for_ray_spv(
        s,
        b_globals,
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
    s.begin_if(s.logical_and(s.ine(b_cur, s.uint(0)), s.fgt(firefly_clamp, s.float(0.0))))
    s.store(miss_r, s.nmin(sr_c, firefly_clamp))
    s.store(miss_g, s.nmin(sg_c, firefly_clamp))
    s.store(miss_b, s.nmin(sb_c, firefly_clamp))
    s.begin_else()
    s.store(miss_r, sr_c)
    s.store(miss_g, sg_c)
    s.store(miss_b, sb_c)
    s.end_if()
    s.end_if()

    # Power-heuristic Veach MIS against 2D-CDF HDRI NEE on non-delta indirect bounces (exact matching `pdf_env`!)
    var miss_mis = s.fvar(s.float(1.0))
    s.begin_if(s.logical_and(s.ine(b_cur, s.uint(0)), s.logical_and(s.ieq(s.load_u(prev_was_delta), s.uint(0)), s.fgt(ibl_int, s.float(1.0e-4)))))
    var pdf_env = _pt_env_2d_cdf_pdf(s, env_cube, cur_dx, cur_dy, cur_dz)
    s.store(miss_mis, _pt_mis_power2(s, s.load_f(prev_bsdf_pdf), pdf_env))
    s.end_if()
    var mw_f = s.load_f(miss_mis)
    s.store(rad_r, s.fma(s.fmul(s.load_f(tp_r), mw_f), s.load_f(miss_r), s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.fmul(s.load_f(tp_g), mw_f), s.load_f(miss_g), s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.fmul(s.load_f(tp_b), mw_f), s.load_f(miss_b), s.load_f(rad_b)))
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

    s.begin_if(s.ieq(b_cur, s.uint(0)))
    s.store(prim_t, h_t)
    s.store(prim_nx, nx)
    s.store(prim_ny, ny)
    s.store(prim_nz, nz)
    s.store(prim_alb_r, s.nmax(s.float(0.01), alb_r))
    s.store(prim_alb_g, s.nmax(s.float(0.01), alb_g))
    s.store(prim_alb_b, s.nmax(s.float(0.01), alb_b))
    s.store(prim_rough, s.nclamp(rough, s.float(0.02), s.float(1.0)))
    s.end_if()
    s.store(cam_dist, s.fadd(s.load_f(cam_dist), h_t))

    # Emissive contribution
    s.store(rad_r, s.fma(s.load_f(tp_r), em_r, s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.load_f(tp_g), em_g, s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.load_f(tp_b), em_b, s.load_f(rad_b)))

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
    s.begin_if(is_glass)
    var mat_id = s.load_u(g_mat)
    var n_glass = s.umin(s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_GLASS_COUNT_WORD))), s.uint(UInt32(AAA_MAX_GLASS_MATERIALS)))
    var g_entry = s.uvar(s.uint(0xFFFFFFFF))
    var gi_v = s.uvar(s.uint(0))
    s.begin_loop()
    var gi = s.load_u(gi_v)
    s.break_if(s.uge(gi, n_glass))
    var e_off = s.iadd(s.uint(UInt32(AAA_GLOBALS_GLASS_TABLE_WORD)), s.imul(gi, s.uint(UInt32(AAA_GLASS_ENTRY_WORDS))))
    s.begin_if(s.ieq(s.load_word(b_globals, e_off), mat_id))
    s.store(g_entry, e_off)
    s.break_if(s.ieq(s.uint(1), s.uint(1)))
    s.end_if()
    s.store(gi_v, s.iadd(gi, s.uint(1)))
    s.end_loop()

    var e_base = s.load_u(g_entry)
    s.begin_if(s.ine(e_base, s.uint(0xFFFFFFFF)))
    s.store(handled_glass, s.uint(1))
    var ior = s.nmax(s.float(1.0), s.load_float(b_globals, s.iadd(e_base, s.uint(1))))
    var tint_r = s.load_float(b_globals, s.iadd(e_base, s.uint(2)))
    var tint_g = s.load_float(b_globals, s.iadd(e_base, s.uint(3)))
    var tint_b = s.load_float(b_globals, s.iadd(e_base, s.uint(4)))
    var density = s.load_float(b_globals, s.iadd(e_base, s.uint(6)))
    var glass_rough = s.load_float(b_globals, s.iadd(e_base, s.uint(7)))

    var entering = s.ine(s.load_u(g_ff), s.uint(0))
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
    var cos_i = s.nclamp(s.fneg(emit_vec3_dot(s, cur_dx, cur_dy, cur_dz, nx, ny, nz)), s.float(0.0), s.float(1.0))
    var r0_d = s.fdiv(s.fsub(ior, s.float(1.0)), s.fadd(ior, s.float(1.0)))
    var f0_d = s.fmul(r0_d, r0_d)
    var om_d = s.fsub(s.float(1.0), cos_i)
    var om2_d = s.fmul(om_d, om_d)
    var fres_d = s.fma(s.fsub(s.float(1.0), f0_d), s.fmul(s.fmul(om2_d, om2_d), om_d), f0_d)

    var sin2_t = s.fmul(s.fmul(eta, eta), s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(cos_i, cos_i))))
    var k_snell = s.fsub(s.float(1.0), sin2_t)
    var is_tir = s.flt(k_snell, s.float(0.0))
    var u_fres = _pt_rand_f01(s, rng)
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
    s.store(ray_rough_a, s.nmax(s.load_f(ray_rough_a), s.fmul(glass_rough, glass_rough)))
    s.store(prev_was_delta, s.uint(1))
    s.end_if()
    s.end_if()

    s.begin_if(s.ieq(s.load_u(handled_glass), s.uint(0)))

    # Standard Opaque/Multi-Lobe PBR Hit
    var vx = s.fneg(cur_dx)
    var vy = s.fneg(cur_dy)
    var vz = s.fneg(cur_dz)
    var ndotv = s.nmax(s.float(1.0e-4), emit_vec3_dot(s, nx, ny, nz, vx, vy, vz))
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

    # NEE 1: Direct Sun Light (area cone jitter + shadow ray + multi-lobe BSDF + Veach MIS)
    var u_s0 = _pt_rand_f01(s, rng)
    var u_s1 = _pt_rand_f01(s, rng)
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
    s.begin_if(s.logical_and(s.fgt(ndotl_s, s.float(0.0005)), s.fgt(sun_e, s.float(1.0e-5))))
    var vis_sun = s.fvar(s.float(1.0))
    if enable_ray_query:
        s.begin_if(has_tlas)
        var svis = emit_rt_shadow_query(
            s, tlas_var, hx, hy, hz, gnx, gny, gnz,
            l_sun[0], l_sun[1], l_sun[2], s.float(10000.0),
            b_verts=b_verts, b_indices=b_indices, b_instances=b_instances, b_materials=b_materials, bindless_arr=bindless_arr,
        )
        s.store(vis_sun, svis)
        s.end_if()
    var v_sun = s.load_f(vis_sun)
    s.begin_if(s.fgt(v_sun, s.float(0.001)))
    var bsdf_s = emit_bsdf_eval_spv(
        s, nx, ny, nz, vx, vy, vz, l_sun[0], l_sun[1], l_sun[2],
        alb_r, alb_g, alb_b, f0_r, f0_g, f0_b, f90,
        rough, metal,
        s.load_f(g_cc), s.load_f(g_ccr),
        s.load_f(g_shr), s.load_f(g_shg), s.load_f(g_shb), s.load_f(g_sh_rgh),
        s.load_f(g_sssr), s.load_f(g_sssg), s.load_f(g_sssb),
        lut_a, lut_b,
    )
    var h_sun = emit_vec3_normalize(s, s.fadd(vx, l_sun[0]), s.fadd(vy, l_sun[1]), s.fadd(vz, l_sun[2]))
    var ndoth_s = s.nmax(s.float(0.0), emit_vec3_dot(s, nx, ny, nz, h_sun[0], h_sun[1], h_sun[2]))
    var pdf_bsdf_sun = _pt_eval_bsdf_pdf(s, ndotl_s, ndotv, ndoth_s, rough, p_spec, s.load_f(g_cc), s.load_f(g_ccr))
    var omega_sun = s.nmax(s.float(1.0e-5), s.fmul(s.float(3.14159265), s.fmul(s_rad_cone, s_rad_cone)))
    var pdf_sun = s.fdiv(s.float(1.0), omega_sun)
    var mis_sun = s.select_f(s.fgt(s_rad_cone, s.float(0.001)), _pt_mis_power2(s, pdf_sun, pdf_bsdf_sun), s.float(1.0))
    var w_sun = s.fmul(v_sun, mis_sun)
    s.store(rad_r, s.fma(s.fmul(s.load_f(tp_r), w_sun), s.fmul(bsdf_s[0], sun_r), s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.fmul(s.load_f(tp_g), w_sun), s.fmul(bsdf_s[1], sun_g), s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.fmul(s.load_f(tp_b), w_sun), s.fmul(bsdf_s[2], sun_b), s.load_f(rad_b)))
    s.end_if()
    s.end_if()

    # NEE 2: 4-Candidate RIS Local / Clustered & LTC Area Lights + Surface-Point Sampling + Veach MIS
    s.begin_if(s.ine(n_lights, s.uint(0)))
    var fn_lights = s.float_from_uint(n_lights)
    var ris_li = s.uvar(s.uint(0))
    var ris_phat = s.fvar(s.float(0.0))
    var ris_wsum = s.fvar(s.float(0.0))
    for _ in range(4):
        var u_cand = _pt_rand_f01(s, rng)
        var u_pick = _pt_rand_f01(s, rng)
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
    var spx = s.fvar(lpx); var spy = s.fvar(lpy); var spz = s.fvar(lpz)
    var area_l = s.fvar(s.float(0.01))
    s.begin_if(is_area_l)
    # Stratified random point on rectangular / tube area emitter surface for soft penumbra shadows
    var su = s.fma(_pt_rand_f01(s, rng), s.float(2.0), s.float(-1.0))
    var sv = s.fma(_pt_rand_f01(s, rng), s.float(2.0), s.float(-1.0))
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
    var try_light = s.logical_or(s.fgt(ndotl_l, s.float(0.0)), is_area_l)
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
    s.begin_if(s.fgt(v_l, s.float(0.001)))
    var l_col = emit_eval_single_cluster_light(
        s, b_clusters, ltc_lut, li, hx, hy, hz, nx, ny, nz, vx, vy, vz, ndotv,
        alb_r, alb_g, alb_b, f0_r, f0_g, f0_b, f90, lut_a, lut_b, rough, metal,
    )
    var h_loc = emit_vec3_normalize(s, s.fadd(vx, ldx), s.fadd(vy, ldy), s.fadd(vz, ldz))
    var ndoth_l = s.nmax(s.float(0.0), emit_vec3_dot(s, nx, ny, nz, h_loc[0], h_loc[1], h_loc[2]))
    var pdf_bsdf_l = _pt_eval_bsdf_pdf(s, s.nmax(s.float(0.0), ndotl_l), ndotv, ndoth_l, rough, p_spec, s.load_f(g_cc), s.load_f(g_ccr))
    var pdf_area = s.fdiv(d2_l, s.nmax(s.float(1.0e-4), s.fmul(ris_w, s.load_f(area_l))))
    var mis_l = s.select_f(is_area_l, _pt_mis_power2(s, pdf_area, pdf_bsdf_l), s.float(1.0))
    var w_l = s.fmul(s.fmul(v_l, mis_l), ris_w)
    s.store(rad_r, s.fma(s.fmul(s.load_f(tp_r), w_l), l_col[0], s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.fmul(s.load_f(tp_g), w_l), l_col[1], s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.fmul(s.load_f(tp_b), w_l), l_col[2], s.load_f(rad_b)))
    s.end_if()
    s.end_if()
    s.end_if()
    s.end_if()

    # NEE 3: 2D-CDF HDRI / Environment Importance Sampling with Exact Matching Veach MIS PDF
    s.begin_if(s.fgt(ibl_int, s.float(1.0e-4)))
    var u_e0 = _pt_rand_f01(s, rng)
    var u_e1 = _pt_rand_f01(s, rng)
    var l_env = _pt_env_2d_cdf_sample(s, env_cube, u_e0, u_e1)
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
        )
        s.store(vis_e, evis)
        s.end_if()
    var v_e = s.load_f(vis_e)
    s.begin_if(s.fgt(v_e, s.float(0.001)))
    var env_nee = s.sample_cube_lod(env_cube, s.vec3(l_env[0], l_env[1], l_env[2]), s.float(0.0))
    var er_n = _pt_sanitize_nonneg(s, s.fmul(s.extract_f(env_nee, 0), ibl_int))
    var eg_n = _pt_sanitize_nonneg(s, s.fmul(s.extract_f(env_nee, 1), ibl_int))
    var eb_n = _pt_sanitize_nonneg(s, s.fmul(s.extract_f(env_nee, 2), ibl_int))
    var bsdf_e = emit_bsdf_eval_spv(
        s, nx, ny, nz, vx, vy, vz, l_env[0], l_env[1], l_env[2],
        alb_r, alb_g, alb_b, f0_r, f0_g, f0_b, f90,
        rough, metal,
        s.load_f(g_cc), s.load_f(g_ccr),
        s.load_f(g_shr), s.load_f(g_shg), s.load_f(g_shb), s.load_f(g_sh_rgh),
        s.load_f(g_sssr), s.load_f(g_sssg), s.load_f(g_sssb),
        lut_a, lut_b,
    )
    var h_env = emit_vec3_normalize(s, s.fadd(vx, l_env[0]), s.fadd(vy, l_env[1]), s.fadd(vz, l_env[2]))
    var ndoth_e = s.nmax(s.float(0.0), emit_vec3_dot(s, nx, ny, nz, h_env[0], h_env[1], h_env[2]))
    var pdf_bsdf_e = _pt_eval_bsdf_pdf(s, ndotl_e, ndotv, ndoth_e, rough, p_spec, s.load_f(g_cc), s.load_f(g_ccr))
    var pdf_nee_e = l_env[3]
    var mis_e = _pt_mis_power2(s, pdf_nee_e, pdf_bsdf_e)
    var w_e = s.fdiv(s.fmul(v_e, mis_e), pdf_nee_e)
    s.store(rad_r, s.fma(s.fmul(s.load_f(tp_r), w_e), s.fmul(bsdf_e[0], er_n), s.load_f(rad_r)))
    s.store(rad_g, s.fma(s.fmul(s.load_f(tp_g), w_e), s.fmul(bsdf_e[1], eg_n), s.load_f(rad_g)))
    s.store(rad_b, s.fma(s.fmul(s.load_f(tp_b), w_e), s.fmul(bsdf_e[2], eb_n), s.load_f(rad_b)))
    s.end_if()
    s.end_if()
    s.end_if()

    # Stop if no remaining bounces
    s.break_if(s.uge(s.iadd(b_cur, s.uint(1)), max_bounces))

    # Multi-Lobe Indirect BSDF Importance Sampling (GGX-VNDF + Kulla-Conty + Clearcoat + Charlie Sheen + Cosine Diffuse)
    var ess = s.nmax(s.float(0.05), s.fadd(lut_a, lut_b))
    var kulla_scale = s.fdiv(s.fsub(s.float(1.0), ess), ess)
    var kc_r = s.fma(f0_r, kulla_scale, s.float(1.0))
    var kc_g = s.fma(f0_g, kulla_scale, s.float(1.0))
    var kc_b = s.fma(f0_b, kulla_scale, s.float(1.0))
    var cc_w = s.nclamp(s.load_f(g_cc), s.float(0.0), s.float(1.0))
    var cc_r = s.nclamp(s.load_f(g_ccr), s.float(0.03), s.float(1.0))
    var cc_fres = s.fmul(cc_w, s.fma(s.float(0.96), om_nv5_m, s.float(0.04)))
    var cc_atten = s.fsub(s.float(1.0), s.fmul(cc_fres, s.float(0.5)))
    var sheen_max = s.nmax(s.load_f(g_shr), s.nmax(s.load_f(g_shg), s.load_f(g_shb)))
    var sheen_atten = s.fsub(s.float(1.0), s.fmul(s.nclamp(sheen_max, s.float(0.0), s.float(1.0)), s.float(0.28)))

    var u_lobe = _pt_rand_f01(s, rng)
    var u_b1 = _pt_rand_f01(s, rng)
    var u_b2 = _pt_rand_f01(s, rng)
    var sample_spec = s.flt(u_lobe, p_spec)

    s.begin_if(sample_spec)
    var eff_spec_r = s.select_f(s.fgt(cc_fres, s.float(0.15)), s.nmin(rough, cc_r), rough)
    var l_sp = emit_heitz_bounded_vndf_dir(
        s, nx, ny, nz, gnx, gny, gnz, vx, vy, vz, eff_spec_r, u_b1, u_b2, s.fgt(eff_spec_r, s.float(0.048)),
    )
    var ndotl_sp = emit_vec3_dot(s, nx, ny, nz, l_sp[0], l_sp[1], l_sp[2])
    var ngdotl_sp = emit_vec3_dot(s, gnx, gny, gnz, l_sp[0], l_sp[1], l_sp[2])
    s.break_if(s.logical_or(s.fle(ndotl_sp, s.float(0.0001)), s.fle(ngdotl_sp, s.float(0.0001))))
    var h_sp = emit_vec3_normalize(s, s.fadd(vx, l_sp[0]), s.fadd(vy, l_sp[1]), s.fadd(vz, l_sp[2]))
    var ndoth_sp = s.nmax(s.float(0.0), emit_vec3_dot(s, nx, ny, nz, h_sp[0], h_sp[1], h_sp[2]))
    var vdoth_sp = s.nmax(s.float(0.0), emit_vec3_dot(s, vx, vy, vz, h_sp[0], h_sp[1], h_sp[2]))
    var om_sp = s.fsub(s.float(1.0), vdoth_sp)
    var om2_sp = s.fmul(om_sp, om_sp)
    var om5_sp = s.fmul(s.fmul(om2_sp, om2_sp), om_sp)
    var f_sp_r = s.fma(s.fmul(s.fma(s.fsub(s.float(1.0), f0_r), om5_sp, f0_r), kc_r), cc_atten, cc_fres)
    var f_sp_g = s.fma(s.fmul(s.fma(s.fsub(s.float(1.0), f0_g), om5_sp, f0_g), kc_g), cc_atten, cc_fres)
    var f_sp_b = s.fma(s.fmul(s.fma(s.fsub(s.float(1.0), f0_b), om5_sp, f0_b), kc_b), cc_atten, cc_fres)

    var alpha_sp = s.nmax(s.float(0.002), s.fmul(eff_spec_r, eff_spec_r))
    var a2_sp = s.fmul(alpha_sp, alpha_sp)
    var g1_l = s.fdiv(
        s.fmul(s.float(2.0), ndotl_sp),
        s.nmax(s.float(1.0e-4), s.fadd(ndotl_sp, s.fsqrt(s.fma(s.fmul(ndotl_sp, ndotl_sp), s.fsub(s.float(1.0), a2_sp), a2_sp)))),
    )
    var w_sp_scale = s.fdiv(g1_l, p_spec)
    s.store(tp_r, s.fmul(s.load_f(tp_r), s.fmul(f_sp_r, w_sp_scale)))
    s.store(tp_g, s.fmul(s.load_f(tp_g), s.fmul(f_sp_g, w_sp_scale)))
    s.store(tp_b, s.fmul(s.load_f(tp_b), s.fmul(f_sp_b, w_sp_scale)))
    s.store(rd_x, l_sp[0]); s.store(rd_y, l_sp[1]); s.store(rd_z, l_sp[2])
    s.store(ray_rough_a, s.nmax(s.load_f(ray_rough_a), alpha_sp))
    s.store(prev_bsdf_pdf, _pt_eval_bsdf_pdf(s, ndotl_sp, ndotv, ndoth_sp, eff_spec_r, p_spec, cc_w, cc_r))
    s.store(prev_was_delta, s.uint(0))

    s.begin_else()
    var l_df = emit_cosine_hemisphere_dir(s, nx, ny, nz, u_b1, u_b2)
    var ndotl_df = s.nmax(s.float(0.0001), emit_vec3_dot(s, nx, ny, nz, l_df[0], l_df[1], l_df[2]))
    var ngdotl_df = emit_vec3_dot(s, gnx, gny, gnz, l_df[0], l_df[1], l_df[2])
    s.break_if(s.fle(ngdotl_df, s.float(0.0001)))
    var h_df = emit_vec3_normalize(s, s.fadd(vx, l_df[0]), s.fadd(vy, l_df[1]), s.fadd(vz, l_df[2]))
    var ndoth_df = s.nmax(s.float(0.0), emit_vec3_dot(s, nx, ny, nz, h_df[0], h_df[1], h_df[2]))
    var vdoth_df = s.nmax(s.float(0.0), emit_vec3_dot(s, vx, vy, vz, h_df[0], h_df[1], h_df[2]))
    var om_df = s.fsub(s.float(1.0), vdoth_df)
    var om2_df = s.fmul(om_df, om_df)
    var om5_df = s.fmul(s.fmul(om2_df, om2_df), om_df)
    var f_df_r = s.fma(s.fsub(s.float(1.0), f0_r), om5_df, f0_r)
    var f_df_g = s.fma(s.fsub(s.float(1.0), f0_g), om5_df, f0_g)
    var f_df_b = s.fma(s.fsub(s.float(1.0), f0_b), om5_df, f0_b)
    var inv_pd = s.fmul(s.fmul(cc_atten, sheen_atten), s.fdiv(one_m_met, s.fsub(s.float(1.0), p_spec)))
    var kd_r = s.fma(alb_r, s.fmul(s.fsub(s.float(1.0), f_df_r), inv_pd), s.fmul(s.load_f(g_shr), s.float(0.25)))
    var kd_g = s.fma(alb_g, s.fmul(s.fsub(s.float(1.0), f_df_g), inv_pd), s.fmul(s.load_f(g_shg), s.float(0.25)))
    var kd_b = s.fma(alb_b, s.fmul(s.fsub(s.float(1.0), f_df_b), inv_pd), s.fmul(s.load_f(g_shb), s.float(0.25)))
    s.store(tp_r, s.fmul(s.load_f(tp_r), kd_r))
    s.store(tp_g, s.fmul(s.load_f(tp_g), kd_g))
    s.store(tp_b, s.fmul(s.load_f(tp_b), kd_b))
    s.store(rd_x, l_df[0]); s.store(rd_y, l_df[1]); s.store(rd_z, l_df[2])
    s.store(ray_rough_a, s.float(0.5))
    s.store(prev_bsdf_pdf, _pt_eval_bsdf_pdf(s, ndotl_df, ndotv, ndoth_df, rough, p_spec, cc_w, cc_r))
    s.store(prev_was_delta, s.uint(0))
    s.end_if()

    var eps_b = s.float(0.002)
    s.store(ro_x, s.fma(gnx, eps_b, hx))
    s.store(ro_y, s.fma(gny, eps_b, hy))
    s.store(ro_z, s.fma(gnz, eps_b, hz))

    # Russian Roulette starting at bounce >= 2
    s.begin_if(s.uge(b_cur, s.uint(2)))
    var max_tp = s.nmax(s.load_f(tp_r), s.nmax(s.load_f(tp_g), s.load_f(tp_b)))
    var p_rr = s.nclamp(max_tp, s.float(0.05), s.float(0.95))
    var u_rr = _pt_rand_f01(s, rng)
    s.break_if(s.fgt(u_rr, p_rr))
    var inv_rr = s.fdiv(s.float(1.0), p_rr)
    s.store(tp_r, s.fmul(s.load_f(tp_r), inv_rr))
    s.store(tp_g, s.fmul(s.load_f(tp_g), inv_rr))
    s.store(tp_b, s.fmul(s.load_f(tp_b), inv_rr))
    s.end_if()
    s.end_if()  # end opaque PBR branch (`handled_glass == 0`)

    s.store(bounce, s.iadd(b_cur, s.uint(1)))
    s.end_loop()

    # Progressive accumulation + exact online Welford `M2` luminance variance in `BIND_AAA_HISTORY` (`AAA_PT_ACCUM_WORDS = 6`)
    var sample_r = _pt_sanitize_nonneg(s, s.load_f(rad_r))
    var sample_g = _pt_sanitize_nonneg(s, s.load_f(rad_g))
    var sample_b = _pt_sanitize_nonneg(s, s.load_f(rad_b))
    var samp_luma = s.fma(sample_r, s.float(0.2126), s.fma(sample_g, s.float(0.7152), s.fmul(sample_b, s.float(0.0722))))

    var pix = s.iadd(s.imul(py, w_u), px)
    var acc_base = s.iadd(accum_off, s.imul(pix, s.uint(UInt32(AAA_PT_ACCUM_WORDS))))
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
    var res_r = s.fmul(fin_sum_r, inv_cnt)
    var res_g = s.fmul(fin_sum_g, inv_cnt)
    var res_b = s.fmul(fin_sum_b, inv_cnt)
    var res_z = s.load_f(prim_t)

    # Write resolved linear HDR + Guide AOVs (Welford sample variance `M2 / (n - 1)` + roughness + octahedral normal)
    # to `BIND_AAA_HDR_OUT` AND primary-hit albedo guide to `BIND_AAA_POST_SCRATCH[1024 + pix * 8]` for live `SotaMlDenoiser`!
    var hdr_base = s.imul(pix, s.uint(8))
    var oct_n = emit_oct_encode_normal_spv(s, s.load_f(prim_nx), s.load_f(prim_ny), s.load_f(prim_nz))
    var sample_var = s.select_f(
        s.fgt(fin_cnt, s.float(1.5)),
        s.fdiv(fin_m2, s.fsub(fin_cnt, s.float(1.0))),
        s.float(0.0),
    )
    s.store_float(b_hdr, hdr_base, res_r)
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(1)), res_g)
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(2)), res_b)
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(3)), res_z)
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(4)), sample_var)
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(5)), s.load_f(prim_rough))
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(6)), oct_n[0])
    s.store_float(b_hdr, s.iadd(hdr_base, s.uint(7)), oct_n[1])

    # Demodulated albedo guide record at `SOTA_ML_POST_BASE = 1024` for live `sota_ml_denoise`
    var g_post_base = s.iadd(s.uint(1024), s.imul(pix, s.uint(8)))
    s.store_float(b_post, g_post_base, s.float(0.0))
    s.store_float(b_post, s.iadd(g_post_base, s.uint(1)), s.float(0.0))
    s.store_float(b_post, s.iadd(g_post_base, s.uint(2)), s.float(0.0))
    s.store_float(b_post, s.iadd(g_post_base, s.uint(3)), s.load_f(prim_alb_r))
    s.store_float(b_post, s.iadd(g_post_base, s.uint(4)), s.load_f(prim_alb_g))
    s.store_float(b_post, s.iadd(g_post_base, s.uint(5)), s.load_f(prim_alb_b))
    s.store_float(b_post, s.iadd(g_post_base, s.uint(6)), s.float(0.0))
    s.store_float(b_post, s.iadd(g_post_base, s.uint(7)), s.float(0.0))

    # Mirror resolved linear HDR to `BIND_AAA_HISTORY[hist_out_off + pix * 4]` for `readback_resolved_hdr()`
    var h_out = s.iadd(hist_out_off, s.imul(pix, s.uint(4)))
    s.store_float(b_hist, h_out, res_r)
    s.store_float(b_hist, s.iadd(h_out, s.uint(1)), res_g)
    s.store_float(b_hist, s.iadd(h_out, s.uint(2)), res_b)
    s.store_float(b_hist, s.iadd(h_out, s.uint(3)), res_z)

    return s.finish()
