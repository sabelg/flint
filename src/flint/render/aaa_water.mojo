"""Commercial Engine v2 (Pillar III): Dielectric `Beer-Lambert` Refracting, Caustic &
Foaming Water Compute Pass (`aaa_water.mojo`).

Replaces opaque `metallic = 0.84` liquid-mercury water meshes with a physically based
post-`SVGF`/`ReBLUR` dielectric water pass (`IOR = 1.333`, `F0 = 0.020`):
  - 4-wave Gerstner swell + dual counter-scrolling capillary normals + raindrop ripple rings
  - Silhouette-guarded Snell screen-space refraction (`z_tap > z_water` prevents foreground bleeding!)
  - **Beer-Lambert Optical Depth Absorption** `exp(-sigma_water * d_opt)` (cyan-emerald shallow -> deep navy)
  - Animated Voronoi cellular shallow-water sun caustics on the sculpted lakebed (`shadowed by VSM`)
  - Hardware `SPV_KHR_ray_query` textured reflection (`emit_rt_textured_hit_shade`) + GGX sun glints
  - Breaking shoreline & bridge-piling lace foam (`d_perp < 0.35m`), writing TSR reactive mask to `b_oit`!
"""
from std.math import cos, exp, floor, log, max, min, sin, sqrt
from flint.core.math import Vec3
from flint.render.spirv import AaaSpirvModule, MODEL_GL_COMPUTE
from flint.render.aaa_sky_atmosphere import (
    AAA_GLOBALS_CLOUD_SHADOW_META_WORD,
    emit_eval_hdri_or_env_sky_spv,
    emit_eval_sky_and_clouds_for_ray_spv,
    emit_oct_decode_normal_spv,
    emit_oct_encode_normal_spv,
    emit_sample_cloud_shadow_spv,
)
from flint.render.aaa_visbuffer import (
    emit_camera_ray, emit_projection_scale,
    AAA_MAX_BINDLESS,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_CLUSTERS,
    BIND_AAA_DEPTH_TEX,
    BIND_AAA_ENV_CUBE,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_INDICES,
    BIND_AAA_INSTANCES,
    BIND_AAA_MATERIALS,
    BIND_AAA_OIT_NODES,
    BIND_AAA_POST_SCRATCH,
    BIND_AAA_SURFCACHE,
    BIND_AAA_TLAS,
    BIND_AAA_VERTICES,
    BIND_AAA_VSM_TABLE,
    BIND_AAA_VSM_TEX,
    emit_mat4_mul_point,
    emit_vec3_dot,
    emit_vec3_normalize,
)
from flint.render.aaa_vsm import emit_sample_vsm_depth
from flint.render.aaa_ibl import (
    AAA_GLOBALS_HDRI_WORD,
    AAA_HDRI_FLAG_ACTIVE,
    AAA_HDRI_FLAG_SHOW_BACKGROUND,
    emit_eval_sh9_irradiance,
)
from flint.render.aaa_raytracing import emit_rt_textured_hit_shade
from flint.render.aaa_oit_volumetrics import AAA_OIT_REACTIVE_BASE_WORDS

# `BIND_AAA_GLOBALS` words of the water surface's look (written by `FlintAaaVulkanRenderer`):
#   +0 shape (u32: 0 = the bounds rectangle, 1 = the ellipse inscribed in it), +1 wave amplitude scale
#   (1 = open-water swell, ~0.3 = a calm pond), +2 shoreline foam band (m of depth), +3 foam amount
comptime AAA_GLOBALS_WATER_SHAPE_WORD: Int = 600
# Live 2-Cascade Choppy FFT Ocean Globals (`b_globals[616..622]`):
#   +0 enabled_u32 (0 = legacy Gerstner, 1 = 2-cascade FFT in `BIND_AAA_HISTORY`)
#   +1 c0_surface_off_u32, +2 c1_surface_off_u32, +3 fft_n_u32
#   +4 inv_len0_f32, +5 inv_len1_f32, +6 choppiness_f32
comptime AAA_GLOBALS_FFT_OCEAN_WORD: Int = 616
# Live Wind-Mirror SSBO (`[626..631]` metadata + `[3040..3295]` 16x16 packed f16x2 `(vx, vz)`)
comptime AAA_GLOBALS_WATER_WIND_MIRROR_WORD: Int = 626
# Live Shallow-Water Height/Velocity Grid (`b_globals[632..637]` -> `BIND_AAA_HISTORY[hist_off..]`):
#   +0 enabled_u32, +1 origin_x, +2 origin_z, +3 inv_extent, +4 dim_u32, +5 hist_off_u32
#   Each cell = 2 words: word0 = pack_f16x2(height_m, foam_01), word1 = pack_f16x2(vel_x, vel_z)
comptime AAA_GLOBALS_SHALLOW_WATER_WORD: Int = 632
comptime AAA_SHALLOW_WATER_MAX_DIM: Int = 64


@always_inline
def eval_dielectric_water_fresnel_cpu(ndotv: Float32) -> Float32:
    """Exact Schlick dielectric Fresnel for pure water (`IOR = 1.333 -> F0 = ((1.333-1)/(1.333+1))^2 = 0.020`)."""
    var c = max(Float32(0.0), min(Float32(1.0), ndotv))
    var om = Float32(1.0) - c
    var om2 = om * om
    return Float32(0.020) + Float32(0.980) * (om2 * om2 * om)


def eval_beer_lambert_water_cpu(
    bed_rgb: Vec3,
    absorption_rgb: Vec3,
    optical_depth: Float32,
    deep_scatter_rgb: Vec3,
) -> Vec3:
    """Evaluates Beer-Lambert spectral water absorption `L_bed * exp(-sigma * d) + L_deep * (1 - exp(-sigma * d))`."""
    var d = max(Float32(0.0), optical_depth)
    var tx = exp(-max(Float32(0.0), absorption_rgb.x) * d)
    var ty = exp(-max(Float32(0.0), absorption_rgb.y) * d)
    var tz = exp(-max(Float32(0.0), absorption_rgb.z) * d)
    return Vec3(
        bed_rgb.x * tx + deep_scatter_rgb.x * (Float32(1.0) - tx),
        bed_rgb.y * ty + deep_scatter_rgb.y * (Float32(1.0) - ty),
        bed_rgb.z * tz + deep_scatter_rgb.z * (Float32(1.0) - tz),
    )


def eval_nyquist_lean_water_alpha2_cpu(dx_px: Float32, shallow_damp: Float32 = 1.0) -> Float32:
    """CPU reference for 8-wave Beaufort Nyquist bandlimiting + analytical LEAN slope-variance transfer (`alpha^2`)."""
    var k_arr = [
        Float32(0.42), Float32(0.71), Float32(1.18), Float32(1.95),
        Float32(3.15), Float32(4.85), Float32(6.90), Float32(9.20),
    ]
    var amp_arr = [
        Float32(0.052), Float32(0.038), Float32(0.026), Float32(0.017),
        Float32(0.011), Float32(0.0072), Float32(0.0048), Float32(0.0034),
    ]
    var sigma2 = Float32(0.0)
    for wi in range(8):
        var kf = k_arr[wi]
        var af = amp_arr[wi] * shallow_damp
        var t_nyq = max(Float32(0.0), min(Float32(1.0), (Float32(2.6) - kf * dx_px) / Float32(2.05)))
        var w_nyq = t_nyq * t_nyq * (Float32(3.0) - Float32(2.0) * t_nyq)
        var ak = af * kf
        sigma2 += (Float32(1.0) - w_nyq * w_nyq) * Float32(0.5) * ak * ak
    return max(Float32(0.0012), min(Float32(0.35), Float32(0.0012) + Float32(2.0) * sigma2))


def _emit_voronoi_caustics_spv(mut s: AaaSpirvModule, ux: UInt32, uz: UInt32, time_s: UInt32) -> UInt32:
    """Dual-layer animated cellular Voronoi caustic interference pattern for shallow sunlit lakebeds."""
    var acc = s.fvar(s.float(0.0))
    for layer in range(2):
        var sc = s.float(Float32(1.65) if layer == 0 else Float32(2.35))
        var spd = s.float(Float32(0.55) if layer == 0 else Float32(-0.42))
        var px_c = s.fma(ux, sc, s.fmul(time_s, spd))
        var pz_c = s.fma(uz, sc, s.fmul(time_s, s.fmul(spd, s.float(0.73))))
        var ix0 = s.ffloor(px_c)
        var iz0 = s.ffloor(pz_c)
        var min_d2 = s.fvar(s.float(4.0))
        for oz in range(-1, 2):
            for ox in range(-1, 2):
                var cx = s.fadd(ix0, s.float(Float32(ox)))
                var cz = s.fadd(iz0, s.float(Float32(oz)))
                var h1 = s.fract(s.fmul(s.fsin(s.fma(cx, s.float(127.1), s.fmul(cz, s.float(311.7)))), s.float(43758.5453)))
                var h2 = s.fract(s.fmul(s.fsin(s.fma(cx, s.float(269.5), s.fmul(cz, s.float(183.3)))), s.float(43758.5453)))
                var jx = s.fma(s.float(0.35), s.fsin(s.fma(time_s, s.float(1.7), s.fmul(h1, s.float(6.283185)))), s.float(0.5))
                var jz = s.fma(s.float(0.35), s.fcos(s.fma(time_s, s.float(1.5), s.fmul(h2, s.float(6.283185)))), s.float(0.5))
                var dx = s.fsub(s.fadd(cx, jx), px_c)
                var dz = s.fsub(s.fadd(cz, jz), pz_c)
                var d2 = s.fma(dx, dx, s.fmul(dz, dz))
                s.store(min_d2, s.nmin(s.load_f(min_d2), d2))
        var md = s.fsqrt(s.nmax(s.float(0.0), s.load_f(min_d2)))
        var ridge = s.fpow(s.nclamp(md, s.float(0.0), s.float(1.0)), s.float(3.2))
        s.store(acc, s.fma(ridge, s.float(0.95), s.load_f(acc)))
    return s.load_f(acc)


def aaa_water_refract_shader(enable_ray_query: Bool) -> List[UInt32]:
    """Post-`SVGF`/`ReBLUR` Dielectric Water Compute Shader (`group = 8 x 8`).
    Push[0] = render_w, Push[1] = render_h, Push[2] = src_hdr_copy_off (`1024` in `BIND_AAA_POST_SCRATCH`).
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        enable_ray_query=enable_ray_query,
    )
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var b_vsm = s.buffer(BIND_AAA_VSM_TABLE)
    var b_surfcache = s.buffer(BIND_AAA_SURFCACHE)
    var b_oit = s.buffer(BIND_AAA_OIT_NODES)
    var b_clusters = s.buffer(BIND_AAA_CLUSTERS)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)

    var vsm_samp = s.sampled_image_2d(BIND_AAA_VSM_TEX)
    var env_cube = s.sampled_image_2d(BIND_AAA_ENV_CUBE, is_cube=True)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var tlas_var: UInt32 = 0
    if enable_ray_query:
        tlas_var = s.acceleration_structure(BIND_AAA_TLAS)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var copy_off = s.push_word(2)
    s.return_if(s.logical_or(s.uge(px, w_u), s.uge(py, h_u)))

    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var tan_y = s.load_float(b_globals, s.uint(43))

    var water_y = s.load_float(b_globals, s.uint(140))


    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var jit_x = s.load_float(b_globals, s.uint(101))
    var jit_y = s.load_float(b_globals, s.uint(102))
    var fx0 = s.fsub(s.fadd(s.float_from_uint(px), s.float(0.5)), s.fmul(jit_x, s.fmul(fw, s.float(0.5))))
    var fy0 = s.fadd(s.fadd(s.float_from_uint(py), s.float(0.5)), s.fmul(jit_y, s.fmul(fh, s.float(0.5))))
    var ndc_x = s.fsub(s.fmul(s.fdiv(fx0, fw), s.float(2.0)), s.float(1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(s.fdiv(fy0, fh), s.float(2.0)))

    var camera_ray = emit_camera_ray(s, b_globals, ndc_x, ndc_y)
    var rd = camera_ray.direction
    # Allow both above-water (`rd.y < 0`) and underwater upward Snell's window rays (`rd.y > 0`)
    var cam_below_water = s.flt(camera_ray.origin[1], water_y)
    var wrong_ray_dir = s.logical_or(
        s.logical_and(cam_below_water, s.fle(rd[1], s.float(1e-4))),
        s.logical_and(s.logical_not(cam_below_water), s.fge(rd[1], s.float(-1e-4))),
    )
    s.return_if(wrong_ray_dir)

    var pix_idx = s.iadd(s.imul(py, w_u), px)
    var c_src_base = s.iadd(copy_off, s.imul(pix_idx, s.uint(8)))
    var z_bed = s.load_float(b_post, s.iadd(c_src_base, s.uint(3)))

    var t_water = s.fdiv(s.fsub(water_y, camera_ray.origin[1]), rd[1])
    var cos_fwd = s.nmax(s.float(0.02), emit_vec3_dot(s, rd[0], rd[1], rd[2], fwd_x, fwd_y, fwd_z))
    var z_water = s.fmul(t_water, cos_fwd)
    s.return_if(s.logical_or(s.fle(t_water, s.float(0.05)), s.fge(z_water, z_bed)))

    var wx = s.fma(rd[0], t_water, camera_ray.origin[0])
    var wz = s.fma(rd[2], t_water, camera_ray.origin[2])
    var bmin_x = s.load_float(b_globals, s.uint(144))
    var bmin_z = s.load_float(b_globals, s.uint(145))
    var bmax_x = s.load_float(b_globals, s.uint(146))
    var bmax_z = s.load_float(b_globals, s.uint(147))
    var out_bounds = s.logical_or(
        s.logical_or(s.flt(wx, bmin_x), s.fgt(wx, bmax_x)),
        s.logical_or(s.flt(wz, bmin_z), s.fgt(wz, bmax_z)),
    )
    s.return_if(out_bounds)
    # Elliptical pond (`b_globals[AAA_GLOBALS_WATER_SHAPE_WORD] == 1`): the ellipse inscribed in the bounds
    var is_ellipse = s.ieq(s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_WATER_SHAPE_WORD))), s.uint(1))
    var ex_n = s.fdiv(s.fsub(wx, s.fmul(s.fadd(bmin_x, bmax_x), s.float(0.5))), s.nmax(s.float(1e-4), s.fmul(s.fsub(bmax_x, bmin_x), s.float(0.5))))
    var ez_n = s.fdiv(s.fsub(wz, s.fmul(s.fadd(bmin_z, bmax_z), s.float(0.5))), s.nmax(s.float(1e-4), s.fmul(s.fsub(bmax_z, bmin_z), s.float(0.5))))
    s.return_if(s.logical_and(is_ellipse, s.fgt(s.fma(ex_n, ex_n, s.fmul(ez_n, ez_n)), s.float(1.0))))
    var wave_sc = s.nclamp(s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_WATER_SHAPE_WORD + 1))), s.float(0.0), s.float(4.0))
    var foam_band = s.nclamp(s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_WATER_SHAPE_WORD + 2))), s.float(0.0), s.float(4.0))
    var foam_amt = s.nclamp(s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_WATER_SHAPE_WORD + 3))), s.float(0.0), s.float(2.0))

    # Underwater ray distance & vertical depth `d_perp` (`z_bed >= 1e5` = open-ocean deep water, no seabed hit)
    var is_sky_bed = s.fge(z_bed, s.float(1e5))
    var raw_t_under = s.nmax(s.float(0.0), s.fsub(s.fdiv(z_bed, cos_fwd), t_water))
    var d_perp = s.select_f(
        is_sky_bed,
        s.float(80.0),
        s.nmax(s.float(0.0), s.fmul(raw_t_under, s.fneg(rd[1]))),
    )

    var time_s = s.load_float(b_globals, s.uint(123))
    var rain_int = s.load_float(b_globals, s.uint(125))
    var shallow_damp = s.nclamp(s.fmul(d_perp, s.float(1.6)), s.float(0.15), s.float(1.0))

    # 1. 8-Wave Irrational Golden-Angle Beaufort Spectrum + Nyquist Bandlimiting & LEAN Variance Transfer!
    var dx_px = s.nmax(
        s.float(0.02),
        s.fdiv(
            s.fdiv(s.fmul(s.float(2.0), s.fmul(emit_projection_scale(s, b_globals, t_water), tan_y)), fh),
            s.nmax(s.float(0.06), s.fneg(rd[1])),
        ),
    )
    var dx_w = s.fvar(s.float(0.0))
    var dz_w = s.fvar(s.float(0.0))
    var crest_h = s.fvar(s.float(0.0))
    var sigma2_lean = s.fvar(s.float(0.0))
    var k_arr = [
        Float32(0.42), Float32(0.71), Float32(1.18), Float32(1.95),
        Float32(3.15), Float32(4.85), Float32(6.90), Float32(9.20),
    ]
    var amp_arr = [
        Float32(0.052), Float32(0.038), Float32(0.026), Float32(0.017),
        Float32(0.011), Float32(0.0072), Float32(0.0048), Float32(0.0034),
    ]
    for wi in range(8):
        var kf = k_arr[wi]
        var af = amp_arr[wi]
        var ang_f = Float32(wi) * Float32(2.39996323) + Float32(0.37)
        var kx_f = cos(ang_f) * kf
        var kz_f = sin(ang_f) * kf
        var om_f = sqrt(Float32(9.81) * kf)

        var t_nyq = s.nclamp(
            s.fmul(s.fsub(s.float(2.6), s.fmul(s.float(kf), dx_px)), s.float(1.0 / 2.05)),
            s.float(0.0),
            s.float(1.0),
        )
        var w_nyq = s.fmul(s.fmul(t_nyq, t_nyq), s.fma(t_nyq, s.float(-2.0), s.float(3.0)))
        var a_eff = s.fmul(s.fmul(s.float(af), shallow_damp), wave_sc)
        var a_res = s.fmul(a_eff, w_nyq)
        var ph = s.fma(wx, s.float(kx_f), s.fma(wz, s.float(kz_f), s.fmul(time_s, s.float(om_f))))
        var cs = s.fmul(s.fcos(ph), a_res)
        s.store(dx_w, s.fma(cs, s.float(kx_f), s.load_f(dx_w)))
        s.store(dz_w, s.fma(cs, s.float(kz_f), s.load_f(dz_w)))
        s.store(crest_h, s.fma(s.fsin(ph), a_res, s.load_f(crest_h)))

        # Unresolved sub-pixel wave slope energy transfers directly into analytical LEAN GGX roughness!
        var ak = s.fmul(a_eff, s.float(kf))
        var lost_w = s.fsub(s.float(1.0), s.fmul(w_nyq, w_nyq))
        s.store(sigma2_lean, s.fma(lost_w, s.fmul(s.float(0.5), s.fmul(ak, ak)), s.load_f(sigma2_lean)))

    s.begin_if(s.fgt(rain_int, s.float(0.01)))
    s.begin_if(s.flt(t_water, s.float(40.0)))
    var r_rip = s.fmul(
        s.fsin(s.fma(s.fsqrt(s.fma(s.fract(s.fmul(wx, s.float(2.7))), s.fract(s.fmul(wx, s.float(2.7))), s.float(0.01))), s.float(42.0), s.fmul(time_s, s.float(-16.0)))),
        s.fmul(rain_int, s.float(0.035)),
    )
    s.store(dx_w, s.fadd(s.load_f(dx_w), r_rip))
    s.store(dz_w, s.fsub(s.load_f(dz_w), r_rip))
    s.end_if()
    s.store(sigma2_lean, s.fma(rain_int, s.float(0.0035), s.load_f(sigma2_lean)))
    s.end_if()

    # Opt-in 2-Cascade Choppy FFT Ocean Surface Sampling (`BIND_AAA_HISTORY`, wrapping 4-tap bilinear!)
    var fft_foam_v = s.fvar(s.float(0.0))
    var fft_en = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_FFT_OCEAN_WORD)))
    s.begin_if(s.ine(fft_en, s.uint(0)))
    var c0_off = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_FFT_OCEAN_WORD + 1)))
    var c1_off = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_FFT_OCEAN_WORD + 2)))
    var fft_n = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_FFT_OCEAN_WORD + 3)))
    var inv_l0 = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_FFT_OCEAN_WORD + 4)))
    var inv_l1 = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_FFT_OCEAN_WORD + 5)))
    s.begin_if(s.uge(fft_n, s.uint(4)))
    var f_fn = s.float_from_uint(fft_n)
    var n_mask = s.isub(fft_n, s.uint(1))

    # Cascade 0 (180m Deep Swell) wrapping bilinear lookup
    var u0 = s.fract(s.fmul(wx, inv_l0))
    var v0 = s.fract(s.fmul(wz, inv_l0))
    var fx0_f = s.fmul(u0, f_fn); var fz0_f = s.fmul(v0, f_fn)
    var ix0 = s.bit_and(s.saturate_uint(fx0_f), n_mask); var iz0 = s.bit_and(s.saturate_uint(fz0_f), n_mask)
    var ix1 = s.bit_and(s.iadd(ix0, s.uint(1)), n_mask); var iz1 = s.bit_and(s.iadd(iz0, s.uint(1)), n_mask)
    var tx0 = s.fract(fx0_f); var tz0 = s.fract(fz0_f)
    var p00_0 = s.iadd(c0_off, s.imul(s.iadd(s.imul(iz0, fft_n), ix0), s.uint(4)))
    var p10_0 = s.iadd(c0_off, s.imul(s.iadd(s.imul(iz0, fft_n), ix1), s.uint(4)))
    var p01_0 = s.iadd(c0_off, s.imul(s.iadd(s.imul(iz1, fft_n), ix0), s.uint(4)))
    var p11_0 = s.iadd(c0_off, s.imul(s.iadd(s.imul(iz1, fft_n), ix1), s.uint(4)))
    var h0_r0 = s.fma(s.fsub(s.load_float(b_hist, p10_0), s.load_float(b_hist, p00_0)), tx0, s.load_float(b_hist, p00_0))
    var h0_r1 = s.fma(s.fsub(s.load_float(b_hist, p11_0), s.load_float(b_hist, p01_0)), tx0, s.load_float(b_hist, p01_0))
    var c0_h = s.fma(s.fsub(h0_r1, h0_r0), tz0, h0_r0)
    var sx0_r0 = s.fma(s.fsub(s.load_float(b_hist, s.iadd(p10_0, s.uint(1))), s.load_float(b_hist, s.iadd(p00_0, s.uint(1)))), tx0, s.load_float(b_hist, s.iadd(p00_0, s.uint(1))))
    var sx0_r1 = s.fma(s.fsub(s.load_float(b_hist, s.iadd(p11_0, s.uint(1))), s.load_float(b_hist, s.iadd(p01_0, s.uint(1)))), tx0, s.load_float(b_hist, s.iadd(p01_0, s.uint(1))))
    var c0_sx = s.fma(s.fsub(sx0_r1, sx0_r0), tz0, sx0_r0)
    var sz0_r0 = s.fma(s.fsub(s.load_float(b_hist, s.iadd(p10_0, s.uint(2))), s.load_float(b_hist, s.iadd(p00_0, s.uint(2)))), tx0, s.load_float(b_hist, s.iadd(p00_0, s.uint(2))))
    var sz0_r1 = s.fma(s.fsub(s.load_float(b_hist, s.iadd(p11_0, s.uint(2))), s.load_float(b_hist, s.iadd(p01_0, s.uint(2)))), tx0, s.load_float(b_hist, s.iadd(p01_0, s.uint(2))))
    var c0_sz = s.fma(s.fsub(sz0_r1, sz0_r0), tz0, sz0_r0)
    var fm0_r0 = s.fma(s.fsub(s.load_float(b_hist, s.iadd(p10_0, s.uint(3))), s.load_float(b_hist, s.iadd(p00_0, s.uint(3)))), tx0, s.load_float(b_hist, s.iadd(p00_0, s.uint(3))))
    var fm0_r1 = s.fma(s.fsub(s.load_float(b_hist, s.iadd(p11_0, s.uint(3))), s.load_float(b_hist, s.iadd(p01_0, s.uint(3)))), tx0, s.load_float(b_hist, s.iadd(p01_0, s.uint(3))))
    var c0_fm = s.fma(s.fsub(fm0_r1, fm0_r0), tz0, fm0_r0)

    # Cascade 1 (24m High-Frequency Chop) wrapping bilinear lookup
    var u1 = s.fract(s.fmul(wx, inv_l1))
    var v1 = s.fract(s.fmul(wz, inv_l1))
    var fx1_f = s.fmul(u1, f_fn); var fz1_f = s.fmul(v1, f_fn)
    var jx0 = s.bit_and(s.saturate_uint(fx1_f), n_mask); var jz0 = s.bit_and(s.saturate_uint(fz1_f), n_mask)
    var jx1 = s.bit_and(s.iadd(jx0, s.uint(1)), n_mask); var jz1 = s.bit_and(s.iadd(jz0, s.uint(1)), n_mask)
    var tx1 = s.fract(fx1_f); var tz1 = s.fract(fz1_f)
    var p00_1 = s.iadd(c1_off, s.imul(s.iadd(s.imul(jz0, fft_n), jx0), s.uint(4)))
    var p10_1 = s.iadd(c1_off, s.imul(s.iadd(s.imul(jz0, fft_n), jx1), s.uint(4)))
    var p01_1 = s.iadd(c1_off, s.imul(s.iadd(s.imul(jz1, fft_n), jx0), s.uint(4)))
    var p11_1 = s.iadd(c1_off, s.imul(s.iadd(s.imul(jz1, fft_n), jx1), s.uint(4)))
    var h1_r0 = s.fma(s.fsub(s.load_float(b_hist, p10_1), s.load_float(b_hist, p00_1)), tx1, s.load_float(b_hist, p00_1))
    var h1_r1 = s.fma(s.fsub(s.load_float(b_hist, p11_1), s.load_float(b_hist, p01_1)), tx1, s.load_float(b_hist, p01_1))
    var c1_h = s.fma(s.fsub(h1_r1, h1_r0), tz1, h1_r0)
    var sx1_r0 = s.fma(s.fsub(s.load_float(b_hist, s.iadd(p10_1, s.uint(1))), s.load_float(b_hist, s.iadd(p00_1, s.uint(1)))), tx1, s.load_float(b_hist, s.iadd(p00_1, s.uint(1))))
    var sx1_r1 = s.fma(s.fsub(s.load_float(b_hist, s.iadd(p11_1, s.uint(1))), s.load_float(b_hist, s.iadd(p01_1, s.uint(1)))), tx1, s.load_float(b_hist, s.iadd(p01_1, s.uint(1))))
    var c1_sx = s.fma(s.fsub(sx1_r1, sx1_r0), tz1, sx1_r0)
    var sz1_r0 = s.fma(s.fsub(s.load_float(b_hist, s.iadd(p10_1, s.uint(2))), s.load_float(b_hist, s.iadd(p00_1, s.uint(2)))), tx1, s.load_float(b_hist, s.iadd(p00_1, s.uint(2))))
    var sz1_r1 = s.fma(s.fsub(s.load_float(b_hist, s.iadd(p11_1, s.uint(2))), s.load_float(b_hist, s.iadd(p01_1, s.uint(2)))), tx1, s.load_float(b_hist, s.iadd(p01_1, s.uint(2))))
    var c1_sz = s.fma(s.fsub(sz1_r1, sz1_r0), tz1, sz1_r0)
    var fm1_r0 = s.fma(s.fsub(s.load_float(b_hist, s.iadd(p10_1, s.uint(3))), s.load_float(b_hist, s.iadd(p00_1, s.uint(3)))), tx1, s.load_float(b_hist, s.iadd(p00_1, s.uint(3))))
    var fm1_r1 = s.fma(s.fsub(s.load_float(b_hist, s.iadd(p11_1, s.uint(3))), s.load_float(b_hist, s.iadd(p01_1, s.uint(3)))), tx1, s.load_float(b_hist, s.iadd(p01_1, s.uint(3))))
    var c1_fm = s.fma(s.fsub(fm1_r1, fm1_r0), tz1, fm1_r0)

    var fft_scale = s.fmul(shallow_damp, wave_sc)
    s.store(dx_w, s.fmul(s.fma(c1_sx, s.float(0.55), c0_sx), fft_scale))
    s.store(dz_w, s.fmul(s.fma(c1_sz, s.float(0.55), c0_sz), fft_scale))
    s.store(crest_h, s.fmul(s.fma(c1_h, s.float(0.35), c0_h), fft_scale))
    s.store(fft_foam_v, s.nclamp(s.nmax(c0_fm, s.fmul(c1_fm, s.float(0.85))), s.float(0.0), s.float(1.0)))
    s.end_if()
    s.end_if()

    # Live Wind-Mirror SSBO modulation (`b_globals[AAA_GLOBALS_WATER_WIND_MIRROR_WORD..]`)
    var wwm_en = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_WATER_WIND_MIRROR_WORD)))
    s.begin_if(s.ine(wwm_en, s.uint(0)))
    var wwm_ox = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_WATER_WIND_MIRROR_WORD + 1)))
    var wwm_oz = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_WATER_WIND_MIRROR_WORD + 2)))
    var wwm_inv = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_WATER_WIND_MIRROR_WORD + 3)))
    var wwm_dim = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_WATER_WIND_MIRROR_WORD + 4)))
    var wwm_base = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_WATER_WIND_MIRROR_WORD + 5)))
    var wwm_u = s.nclamp(s.fmul(s.fsub(wx, wwm_ox), wwm_inv), s.float(0.0), s.float(0.9999))
    var wwm_v = s.nclamp(s.fmul(s.fsub(wz, wwm_oz), wwm_inv), s.float(0.0), s.float(0.9999))
    var wwm_df = s.nmax(s.float(1.0), s.float_from_uint(wwm_dim))
    var wwm_gx = s.saturate_uint(s.fmul(wwm_u, wwm_df))
    var wwm_gz = s.saturate_uint(s.fmul(wwm_v, wwm_df))
    var wwm_pk = s.load_word(b_globals, s.iadd(wwm_base, s.iadd(s.imul(wwm_gz, wwm_dim), wwm_gx)))
    var wwm_vel = s.unpack_f16x2(wwm_pk)
    var wwm_spd = s.fsqrt(s.fma(wwm_vel[0], wwm_vel[0], s.fmul(wwm_vel[1], wwm_vel[1])))
    var wwm_rip = s.fmul(s.fsin(s.fma(wx, s.float(3.2), s.fma(wz, s.float(2.9), s.fmul(time_s, s.float(-6.5))))), s.nmin(s.float(0.08), s.fmul(wwm_spd, s.float(0.008))))
    s.store(dx_w, s.fadd(s.load_f(dx_w), s.fmul(wwm_rip, s.float(0.85))))
    s.store(dz_w, s.fadd(s.load_f(dz_w), s.fmul(wwm_rip, s.float(0.65))))
    s.store(sigma2_lean, s.fma(s.nmin(s.float(1.0), s.fmul(wwm_spd, s.float(0.05))), s.float(0.004), s.load_f(sigma2_lean)))
    s.end_if()

    # Live Shallow-Water Height/Velocity Grid Sampling (`b_globals[AAA_GLOBALS_SHALLOW_WATER_WORD..]` -> `BIND_AAA_HISTORY`)
    var sw_en = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_SHALLOW_WATER_WORD)))
    s.begin_if(s.ine(sw_en, s.uint(0)))
    var sw_ox = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_SHALLOW_WATER_WORD + 1)))
    var sw_oz = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_SHALLOW_WATER_WORD + 2)))
    var sw_inv = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_SHALLOW_WATER_WORD + 3)))
    var sw_dim = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_SHALLOW_WATER_WORD + 4)))
    var sw_off = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_SHALLOW_WATER_WORD + 5)))
    var sw_u = s.fmul(s.fsub(wx, sw_ox), sw_inv)
    var sw_v = s.fmul(s.fsub(wz, sw_oz), sw_inv)
    var in_sw = s.logical_and(
        s.logical_and(s.fge(sw_u, s.float(0.0)), s.flt(sw_u, s.float(1.0))),
        s.logical_and(s.fge(sw_v, s.float(0.0)), s.flt(sw_v, s.float(1.0))),
    )
    s.begin_if(s.logical_and(in_sw, s.uge(sw_dim, s.uint(2))))
    var sw_df = s.float_from_uint(sw_dim)
    var sw_max = s.isub(sw_dim, s.uint(1))
    var sx_u = s.umin(sw_max, s.saturate_uint(s.fmul(sw_u, sw_df)))
    var sz_u = s.umin(sw_max, s.saturate_uint(s.fmul(sw_v, sw_df)))
    var sx_r = s.umin(sw_max, s.iadd(sx_u, s.uint(1)))
    var sz_d = s.umin(sw_max, s.iadd(sz_u, s.uint(1)))
    var sw_c = s.iadd(sw_off, s.imul(s.iadd(s.imul(sz_u, sw_dim), sx_u), s.uint(2)))
    var sw_r = s.iadd(sw_off, s.imul(s.iadd(s.imul(sz_u, sw_dim), sx_r), s.uint(2)))
    var sw_d = s.iadd(sw_off, s.imul(s.iadd(s.imul(sz_d, sw_dim), sx_u), s.uint(2)))
    var sw_hf = s.unpack_f16x2(s.load_word(b_hist, sw_c))
    var sw_vel = s.unpack_f16x2(s.load_word(b_hist, s.iadd(sw_c, s.uint(1))))
    var sw_hr = s.unpack_f16x2(s.load_word(b_hist, sw_r))[0]
    var sw_hd = s.unpack_f16x2(s.load_word(b_hist, sw_d))[0]
    var sw_grad_scale = s.fmul(sw_inv, sw_df)
    var sw_dhdx = s.nclamp(s.fmul(s.fsub(sw_hr, sw_hf[0]), sw_grad_scale), s.float(-0.65), s.float(0.65))
    var sw_dhdz = s.nclamp(s.fmul(s.fsub(sw_hd, sw_hf[0]), sw_grad_scale), s.float(-0.65), s.float(0.65))
    var sw_spd = s.fsqrt(s.fma(sw_vel[0], sw_vel[0], s.fmul(sw_vel[1], sw_vel[1])))
    s.store(dx_w, s.fadd(s.load_f(dx_w), sw_dhdx))
    s.store(dz_w, s.fadd(s.load_f(dz_w), sw_dhdz))
    s.store(crest_h, s.fadd(s.load_f(crest_h), sw_hf[0]))
    var sw_foam = s.nclamp(s.fadd(sw_hf[1], s.fmul(sw_spd, s.float(0.25))), s.float(0.0), s.float(1.0))
    s.store(fft_foam_v, s.nmax(s.load_f(fft_foam_v), sw_foam))
    s.end_if()
    s.end_if()

    var a2_w = s.nclamp(s.fma(s.load_f(sigma2_lean), s.float(2.0), s.float(0.0012)), s.float(0.0012), s.float(0.35))
    var rough_w = s.fsqrt(a2_w)
    var nw = emit_vec3_normalize(s, s.fneg(s.load_f(dx_w)), s.float(1.0), s.fneg(s.load_f(dz_w)))

    # 2. Silhouette-Guarded Snell Screen-Space Refraction (`IOR = 1.333`)
    var cur_u = s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw)
    var cur_v = s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh)
    var refr_amp = s.fmul(s.nclamp(d_perp, s.float(0.0), s.float(1.2)), s.float(0.045))
    var ru = s.nclamp(s.fma(nw[0], refr_amp, cur_u), s.float(0.001), s.float(0.999))
    var rv = s.nclamp(s.fma(nw[2], refr_amp, cur_v), s.float(0.001), s.float(0.999))
    var rpx = s.umin(s.isub(w_u, s.uint(1)), s.saturate_uint(s.fmul(ru, fw)))
    var rpy = s.umin(s.isub(h_u, s.uint(1)), s.saturate_uint(s.fmul(rv, fh)))
    var r_src_base = s.iadd(copy_off, s.imul(s.iadd(s.imul(rpy, w_u), rpx), s.uint(8)))
    var z_tap = s.load_float(b_post, s.iadd(r_src_base, s.uint(3)))

    # Guard: if refracted pixel is in front of water (`z_tap <= z_water`), fall back to unperturbed center sample!
    var refr_valid = s.fgt(z_tap, s.fadd(z_water, s.float(0.02)))
    var use_src = s.select_u(refr_valid, r_src_base, c_src_base)
    var use_z_bed = s.select_f(refr_valid, z_tap, z_bed)
    var use_is_sky_bed = s.fge(use_z_bed, s.float(1e5))
    var eff_under = s.select_f(
        use_is_sky_bed,
        s.float(80.0),
        s.nmax(s.float(0.0), s.fsub(s.fdiv(use_z_bed, cos_fwd), t_water)),
    )

    var bed_r = s.fvar(s.load_float(b_post, use_src))
    var bed_g = s.fvar(s.load_float(b_post, s.iadd(use_src, s.uint(1))))
    var bed_b = s.fvar(s.load_float(b_post, s.iadd(use_src, s.uint(2))))

    var sun_x = s.load_float(b_globals, s.uint(48))
    var sun_y = s.load_float(b_globals, s.uint(49))
    var sun_z = s.load_float(b_globals, s.uint(50))
    var sun_r = s.load_float(b_globals, s.uint(52))
    var sun_g = s.load_float(b_globals, s.uint(53))
    var sun_b = s.load_float(b_globals, s.uint(54))
    var ibl_int = s.load_float(b_globals, s.uint(55))
    var r_flags = s.load_word(b_globals, s.uint(99))
    var max_env_mip = s.load_float(b_globals, s.uint(103))

    # VSM Sun Shadow on Water Surface (modulates both shallow caustics & specular sun glints!)
    var sun_vis_w = s.fvar(s.float(1.0))
    s.begin_if(s.ine(s.bit_and(r_flags, s.uint(1)), s.uint(0)))
    var wclip = emit_mat4_mul_point(s, b_globals, s.uint(56), wx, water_y, wz)
    var wlu = s.fma(wclip[0], s.float(0.5), s.float(0.5))
    var wlv = s.fma(s.fneg(wclip[1]), s.float(0.5), s.float(0.5))
    var in_wv = s.logical_and(
        s.logical_and(s.fgt(wlu, s.float(0.002)), s.flt(wlu, s.float(0.998))),
        s.logical_and(s.fgt(wlv, s.float(0.002)), s.flt(wlv, s.float(0.998))),
    )
    s.begin_if(s.logical_and(in_wv, s.flt(wclip[2], s.float(0.999))))
    var wvz = emit_sample_vsm_depth(s, b_vsm, vsm_samp, wlu, wlv)
    s.store(sun_vis_w, s.select_f(s.flt(wvz, s.fsub(wclip[2], s.float(0.002))), s.float(0.0), s.float(1.0)))
    s.end_if()
    s.end_if()

    # Coupled Volumetric Cloud Shadow on Water Surface (no-op = 1.0 when strength <= 0.001)
    var w_cs_off = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_CLOUD_SHADOW_META_WORD + 0)))
    var w_cs_dim = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_CLOUD_SHADOW_META_WORD + 1)))
    var w_cloud_tr = emit_sample_cloud_shadow_spv(s, b_globals, b_hist, w_cs_off, w_cs_dim, wx, water_y, wz)
    s.store(sun_vis_w, s.fmul(s.load_f(sun_vis_w), w_cloud_tr))

    # 3. Procedural Voronoi Shallow Sun Caustics on Lakebed (`z_bed < 1e5 && d_perp < 6.0m`)
    s.begin_if(s.logical_and(s.flt(use_z_bed, s.float(1e5)), s.flt(d_perp, s.float(6.0))))
    var bx_ca = s.fma(rd[0], s.fadd(t_water, eff_under), s.fma(nw[0], s.float(0.35), camera_ray.origin[0]))
    var bz_ca = s.fma(rd[2], s.fadd(t_water, eff_under), s.fma(nw[2], s.float(0.35), camera_ray.origin[2]))
    var caust = _emit_voronoi_caustics_spv(s, bx_ca, bz_ca, time_s)
    var ca_win = s.fmul(
        s.exp2(s.fmul(d_perp, s.float(-0.65))),
        s.fmul(s.nclamp(s.fmul(d_perp, s.float(4.0)), s.float(0.0), s.float(1.0)), s.load_f(sun_vis_w)),
    )
    var ca_str = s.fmul(caust, s.fmul(ca_win, s.float(0.28)))
    s.store(bed_r, s.fma(sun_r, ca_str, s.load_f(bed_r)))
    s.store(bed_g, s.fma(sun_g, ca_str, s.load_f(bed_g)))
    s.store(bed_b, s.fma(sun_b, ca_str, s.load_f(bed_b)))
    s.end_if()

    # 4. Beer-Lambert Optical Depth Absorption (`exp(-sigma_water * d_opt)`)
    var sig_r = s.nmax(s.float(0.01), s.load_float(b_globals, s.uint(141)))
    var sig_g = s.nmax(s.float(0.01), s.load_float(b_globals, s.uint(142)))
    var sig_b = s.nmax(s.float(0.01), s.load_float(b_globals, s.uint(143)))
    var d_opt = s.fmul(eff_under, s.float(1.15))
    var neg_log2e = s.float(-1.44269504)
    var tr_r = s.exp2(s.fmul(s.fmul(sig_r, d_opt), neg_log2e))
    var tr_g = s.exp2(s.fmul(s.fmul(sig_g, d_opt), neg_log2e))
    var tr_b = s.exp2(s.fmul(s.fmul(sig_b, d_opt), neg_log2e))

    var sh_up = emit_eval_sh9_irradiance(s, b_globals, 72, s.float(0.0), s.float(1.0), s.float(0.0))
    var sun_up = s.fmul(s.nmax(s.float(0.0), sun_y), s.float(0.18))
    var deep_r = s.fmul(s.fma(sh_up[0], ibl_int, s.fmul(sun_r, sun_up)), s.float(0.025))
    var deep_g = s.fmul(s.fma(sh_up[1], ibl_int, s.fmul(sun_g, sun_up)), s.float(0.105))
    var deep_b = s.fmul(s.fma(sh_up[2], ibl_int, s.fmul(sun_b, sun_up)), s.float(0.135))

    var sub_r = s.fma(s.load_f(bed_r), tr_r, s.fmul(deep_r, s.fsub(s.float(1.0), tr_r)))
    var sub_g = s.fma(s.load_f(bed_g), tr_g, s.fmul(deep_g, s.fsub(s.float(1.0), tr_g)))
    var sub_b = s.fma(s.load_f(bed_b), tr_b, s.fmul(deep_b, s.fsub(s.float(1.0), tr_b)))

    # 5. Pure Dielectric Fresnel (`IOR = 1.333 -> F0 = 0.020`) + Textured Hardware RT Reflection!
    var vx = s.fneg(rd[0]); var vy = s.fneg(rd[1]); var vz = s.fneg(rd[2])
    var ndotv = s.nclamp(emit_vec3_dot(s, nw[0], nw[1], nw[2], vx, vy, vz), s.float(0.001), s.float(1.0))
    var omv = s.fsub(s.float(1.0), ndotv)
    var omv2 = s.fmul(omv, omv)
    var f_water = s.fma(s.float(0.980), s.fmul(s.fmul(omv2, omv2), omv), s.float(0.020))

    var two_nv = s.fmul(s.float(2.0), emit_vec3_dot(s, nw[0], nw[1], nw[2], vx, vy, vz))
    var r_raw = emit_vec3_normalize(
        s,
        s.fsub(s.fmul(nw[0], two_nv), vx),
        s.nmax(s.float(0.008), s.fsub(s.fmul(nw[1], two_nv), vy)),
        s.fsub(s.fmul(nw[2], two_nv), vz),
    )

    var env_lod_w = s.fmul(s.nclamp(rough_w, s.float(0.05), s.float(0.65)), max_env_mip)
    var env_w = s.sample_cube_lod(env_cube, s.vec3(r_raw[0], r_raw[1], r_raw[2]), env_lod_w)
    var pref_refl_r = s.fmul(s.extract_f(env_w, 0), ibl_int)
    var pref_refl_g = s.fmul(s.extract_f(env_w, 1), ibl_int)
    var pref_refl_b = s.fmul(s.extract_f(env_w, 2), ibl_int)
    var refl_r = s.fvar(pref_refl_r)
    var refl_g = s.fvar(pref_refl_g)
    var refl_b = s.fvar(pref_refl_b)

    if enable_ray_query:
        s.begin_if(s.ine(s.bit_and(r_flags, s.uint(4)), s.uint(0)))
        var rt_w = emit_rt_textured_hit_shade(
            s,
            tlas_var,
            b_verts,
            b_indices,
            b_instances,
            b_materials,
            b_globals,
            b_vsm,
            b_surfcache,
            b_clusters,
            vsm_samp,
            env_cube,
            bindless_arr,
            wx, s.fadd(water_y, s.float(0.015)), wz,
            r_raw[0], r_raw[1], r_raw[2],
            s.float(0.02), s.float(280.0),
            t_water, s.nmax(s.float(0.003), a2_w),
            pref_refl_r, pref_refl_g, pref_refl_b,
        )
        s.store(refl_r, rt_w[0])
        s.store(refl_g, rt_w[1])
        s.store(refl_b, rt_w[2])
        s.begin_if(s.ieq(rt_w[3], s.uint(0)))
        var sky_w = emit_eval_sky_and_clouds_for_ray_spv(
            s,
            b_globals,
            env_cube,
            bindless_arr,
            wx, water_y, wz,
            r_raw[0], r_raw[1], r_raw[2],
            fh,
            pref_refl_r, pref_refl_g, pref_refl_b,
            rough_w,
            cloud_steps=8,
        )
        s.store(refl_r, sky_w[0])
        s.store(refl_g, sky_w[1])
        s.store(refl_b, sky_w[2])
        s.end_if()
        s.begin_else()
        var sky_w_fb = emit_eval_sky_and_clouds_for_ray_spv(
            s,
            b_globals,
            env_cube,
            bindless_arr,
            wx, water_y, wz,
            r_raw[0], r_raw[1], r_raw[2],
            fh,
            pref_refl_r, pref_refl_g, pref_refl_b,
            rough_w,
            cloud_steps=8,
        )
        s.store(refl_r, sky_w_fb[0])
        s.store(refl_g, sky_w_fb[1])
        s.store(refl_b, sky_w_fb[2])
        s.end_if()
    else:
        var sky_w_nr = emit_eval_sky_and_clouds_for_ray_spv(
            s,
            b_globals,
            env_cube,
            bindless_arr,
            wx, water_y, wz,
            r_raw[0], r_raw[1], r_raw[2],
            fh,
            pref_refl_r, pref_refl_g, pref_refl_b,
            rough_w,
            cloud_steps=8,
        )
        s.store(refl_r, sky_w_nr[0])
        s.store(refl_g, sky_w_nr[1])
        s.store(refl_b, sky_w_nr[2])

    # Crisp LEAN-Filtered GGX Sun Specular Glint on Water Capillary Crests
    var h_sun = emit_vec3_normalize(s, s.fadd(vx, sun_x), s.fadd(vy, sun_y), s.fadd(vz, sun_z))
    var ndoth = s.nmax(s.float(0.0), emit_vec3_dot(s, nw[0], nw[1], nw[2], h_sun[0], h_sun[1], h_sun[2]))
    var ndotl_w = s.nmax(s.float(0.0), emit_vec3_dot(s, nw[0], nw[1], nw[2], sun_x, sun_y, sun_z))
    var d_den = s.fma(s.fmul(ndoth, ndoth), s.fsub(a2_w, s.float(1.0)), s.float(1.0))
    var d_ggx = s.fdiv(a2_w, s.nmax(s.float(1e-5), s.fmul(s.float(3.14159265), s.fmul(d_den, d_den))))
    var sun_glint = s.nmin(s.float(24.0), s.fmul(d_ggx, s.fmul(s.float(0.025), s.fmul(ndotl_w, s.load_f(sun_vis_w)))))

    var om_fw = s.fsub(s.float(1.0), f_water)
    var wat_r_v = s.fvar(s.fma(s.load_f(refl_r), f_water, s.fma(sub_r, om_fw, s.fmul(sun_r, sun_glint))))
    var wat_g_v = s.fvar(s.fma(s.load_f(refl_g), f_water, s.fma(sub_g, om_fw, s.fmul(sun_g, sun_glint))))
    var wat_b_v = s.fvar(s.fma(s.load_f(refl_b), f_water, s.fma(sub_b, om_fw, s.fmul(sun_b, sun_glint))))

    # 5b. Clustered Local / Boardwalk / Firework GGX Water Specular Glints (`BIND_AAA_CLUSTERS`)!
    s.begin_if(s.ine(s.bit_and(r_flags, s.uint(32)), s.uint(0)))
    var tot_wl = s.umin(s.load_word(b_clusters, s.uint(0)), s.uint(24))
    var li_v = s.uvar(s.uint(0))
    s.begin_loop()
    var li = s.load_u(li_v)
    s.break_if(s.uge(li, tot_wl))
    var l_off = s.iadd(s.uint(16), s.imul(li, s.uint(16)))
    var lpx = s.load_float(b_clusters, l_off)
    var lpy = s.load_float(b_clusters, s.iadd(l_off, s.uint(1)))
    var lpz = s.load_float(b_clusters, s.iadd(l_off, s.uint(2)))
    var lrad = s.load_float(b_clusters, s.iadd(l_off, s.uint(3)))
    var lrr = s.load_float(b_clusters, s.iadd(l_off, s.uint(4)))
    var lrg = s.load_float(b_clusters, s.iadd(l_off, s.uint(5)))
    var lrb = s.load_float(b_clusters, s.iadd(l_off, s.uint(6)))
    var kind_l = s.load_word(b_clusters, s.iadd(l_off, s.uint(7)))
    var aux_x = s.load_float(b_clusters, s.iadd(l_off, s.uint(8)))
    var aux_y = s.load_float(b_clusters, s.iadd(l_off, s.uint(9)))
    var aux_z = s.load_float(b_clusters, s.iadd(l_off, s.uint(10)))
    var p0_l = s.load_float(b_clusters, s.iadd(l_off, s.uint(11)))
    var avx_x = s.load_float(b_clusters, s.iadd(l_off, s.uint(12)))
    var avx_y = s.load_float(b_clusters, s.iadd(l_off, s.uint(13)))
    var avx_z = s.load_float(b_clusters, s.iadd(l_off, s.uint(14)))
    var p1_l = s.load_float(b_clusters, s.iadd(l_off, s.uint(15)))

    var tx_l = s.fvar(lpx)
    var ty_l = s.fvar(lpy)
    var tz_l = s.fvar(lpz)
    s.begin_if(s.uge(kind_l, s.uint(2)))
    var cwx = s.fsub(wx, lpx)
    var cwy = s.fsub(water_y, lpy)
    var cwz = s.fsub(wz, lpz)
    var u_l2 = s.nmax(s.float(1e-6), s.fma(aux_x, aux_x, s.fma(aux_y, aux_y, s.fmul(aux_z, aux_z))))
    var tu_c = s.nclamp(s.fdiv(emit_vec3_dot(s, cwx, cwy, cwz, aux_x, aux_y, aux_z), u_l2), s.float(-1.0), s.float(1.0))
    var tv_c = s.fvar(s.float(0.0))
    s.begin_if(s.ieq(kind_l, s.uint(2)))
    var v_l2 = s.nmax(s.float(1e-6), s.fma(avx_x, avx_x, s.fma(avx_y, avx_y, s.fmul(avx_z, avx_z))))
    s.store(tv_c, s.nclamp(s.fdiv(emit_vec3_dot(s, cwx, cwy, cwz, avx_x, avx_y, avx_z), v_l2), s.float(-1.0), s.float(1.0)))
    s.end_if()
    var ftv = s.load_f(tv_c)
    s.store(tx_l, s.fma(aux_x, tu_c, s.fma(avx_x, ftv, lpx)))
    s.store(ty_l, s.fma(aux_y, tu_c, s.fma(avx_y, ftv, lpy)))
    s.store(tz_l, s.fma(aux_z, tu_c, s.fma(avx_z, ftv, lpz)))
    s.end_if()

    var dlx = s.fsub(s.load_f(tx_l), wx)
    var dly = s.fsub(s.load_f(ty_l), water_y)
    var dlz = s.fsub(s.load_f(tz_l), wz)
    var d2_l = s.nmax(s.float(0.04), s.fma(dlx, dlx, s.fma(dly, dly, s.fmul(dlz, dlz))))
    var r2_l = s.nmax(s.float(0.04), s.fmul(lrad, lrad))
    s.begin_if(s.logical_and(s.fgt(dly, s.float(0.02)), s.flt(d2_l, r2_l)))
    var inv_dl = s.inverse_sqrt(d2_l)
    var lx_w = s.fmul(dlx, inv_dl); var ly_w = s.fmul(dly, inv_dl); var lz_w = s.fmul(dlz, inv_dl)
    var ndotl_l = s.nmax(s.float(0.0), emit_vec3_dot(s, nw[0], nw[1], nw[2], lx_w, ly_w, lz_w))
    var q_l = s.fdiv(d2_l, r2_l)
    var q2_l = s.nclamp(s.fsub(s.float(1.0), s.fmul(q_l, q_l)), s.float(0.0), s.float(1.0))
    var att_l = s.fvar(s.fdiv(s.fmul(q2_l, q2_l), s.fadd(d2_l, s.float(0.45))))
    s.begin_if(s.ieq(kind_l, s.uint(1)))
    var cos_sp = s.fneg(emit_vec3_dot(s, lx_w, ly_w, lz_w, aux_x, aux_y, aux_z))
    var sw_l = s.nclamp(s.fmul(s.fsub(cos_sp, p0_l), p1_l), s.float(0.0), s.float(1.0))
    s.store(att_l, s.fmul(s.load_f(att_l), s.fmul(sw_l, sw_l)))
    s.end_if()
    var hl_w = emit_vec3_normalize(s, s.fadd(vx, lx_w), s.fadd(vy, ly_w), s.fadd(vz, lz_w))
    var nh_l = s.nmax(s.float(0.0), emit_vec3_dot(s, nw[0], nw[1], nw[2], hl_w[0], hl_w[1], hl_w[2]))
    var a2_loc = s.nmax(s.float(0.0035), a2_w)
    var den_l = s.fma(s.fmul(nh_l, nh_l), s.fsub(a2_loc, s.float(1.0)), s.float(1.0))
    var dggx_l = s.fdiv(a2_loc, s.nmax(s.float(1e-4), s.fmul(s.float(3.14159265), s.fmul(den_l, den_l))))
    var gl_w = s.nmin(s.float(16.0), s.fmul(dggx_l, s.fmul(f_water, s.fmul(ndotl_l, s.load_f(att_l)))))
    s.store(wat_r_v, s.fma(lrr, gl_w, s.load_f(wat_r_v)))
    s.store(wat_g_v, s.fma(lrg, gl_w, s.load_f(wat_g_v)))
    s.store(wat_b_v, s.fma(lrb, gl_w, s.load_f(wat_b_v)))
    s.end_if()

    s.store(li_v, s.iadd(li, s.uint(1)))
    s.end_loop()
    s.end_if()

    var wat_r = s.load_f(wat_r_v)
    var wat_g = s.load_f(wat_g_v)
    var wat_b = s.load_f(wat_b_v)

    # 6. Domain-Warped Cellular Lace Shoreline (`d_perp < 0.48m`) & Wave-Crest Whitecap Foam
    var shore_t = s.nclamp(s.fdiv(s.fsub(foam_band, d_perp), s.nmax(s.float(1e-3), s.fmul(foam_band, s.float(0.94)))), s.float(0.0), s.float(1.0))
    var warp_x = s.fma(nw[0], s.float(0.65), s.fma(s.fsin(s.fma(wz, s.float(1.7), time_s)), s.float(0.28), wx))
    var warp_z = s.fma(nw[2], s.float(0.65), s.fma(s.fcos(s.fma(wx, s.float(1.5), s.fmul(time_s, s.float(0.85)))), s.float(0.28), wz))
    var cell_f1 = _emit_voronoi_caustics_spv(s, s.fmul(warp_x, s.float(1.35)), s.fmul(warp_z, s.float(1.35)), s.fmul(time_s, s.float(0.45)))
    var lace = s.nclamp(s.fma(cell_f1, s.float(0.75), s.float(0.22)), s.float(0.0), s.float(1.0))
    var crest_foam_base = s.nclamp(s.fmul(s.fsub(s.load_f(crest_h), s.float(0.068)), s.float(11.0)), s.float(0.0), s.float(0.42))
    var crest_foam = s.nmax(crest_foam_base, s.fmul(s.load_f(fft_foam_v), s.float(0.65)))
    var foam_w = s.nclamp(s.fmul(s.fma(s.fmul(shore_t, shore_t), lace, s.fmul(crest_foam, lace)), foam_amt), s.float(0.0), s.float(0.88))
    var foam_lit_r = s.fmul(s.fma(sun_r, s.fmul(s.nmax(s.float(0.0), sun_y), s.fmul(s.load_f(sun_vis_w), s.float(0.3183))), s.fmul(sh_up[0], ibl_int)), s.float(0.90))
    var foam_lit_g = s.fmul(s.fma(sun_g, s.fmul(s.nmax(s.float(0.0), sun_y), s.fmul(s.load_f(sun_vis_w), s.float(0.3183))), s.fmul(sh_up[1], ibl_int)), s.float(0.92))
    var foam_lit_b = s.fmul(s.fma(sun_b, s.fmul(s.nmax(s.float(0.0), sun_y), s.fmul(s.load_f(sun_vis_w), s.float(0.3183))), s.fmul(sh_up[2], ibl_int)), s.float(0.95))

    var fin_r_raw = s.fma(s.fsub(foam_lit_r, wat_r), foam_w, wat_r)
    var fin_g_raw = s.fma(s.fsub(foam_lit_g, wat_g), foam_w, wat_g)
    var fin_b_raw = s.fma(s.fsub(foam_lit_b, wat_b), foam_w, wat_b)

    # Seamless open-ocean atmospheric horizon aerial-perspective blend (`is_sky_bed && t_water > 350m`)
    var hor_r_g = s.load_float(b_globals, s.uint(164))
    var hor_g_g = s.load_float(b_globals, s.uint(165))
    var hor_b_g = s.load_float(b_globals, s.uint(166))
    var has_hor_anc = s.fgt(s.fadd(hor_r_g, s.fadd(hor_g_g, hor_b_g)), s.float(1e-5))
    var cos_sun_h = s.fma(rd[0], sun_x, s.fmul(rd[2], sun_z))
    var mie_h = s.fmul(
        s.fpow(s.nclamp(s.fma(cos_sun_h, s.float(0.5), s.float(0.5)), s.float(0.0), s.float(1.0)), s.float(8.0)),
        s.float(0.41),
    )
    var env_hor = s.sample_cube_lod(env_cube, s.vec3(rd[0], s.float(0.02), rd[2]), s.float(0.0))
    var sky_hr_v = s.fvar(s.select_f(has_hor_anc, s.fma(sun_r, mie_h, hor_r_g), s.fmul(s.extract_f(env_hor, 0), ibl_int)))
    var sky_hg_v = s.fvar(s.select_f(has_hor_anc, s.fma(sun_g, mie_h, hor_g_g), s.fmul(s.extract_f(env_hor, 1), ibl_int)))
    var sky_hb_v = s.fvar(s.select_f(has_hor_anc, s.fma(sun_b, mie_h, hor_b_g), s.fmul(s.extract_f(env_hor, 2), ibl_int)))
    var hdri_flags_w = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_HDRI_WORD)))
    var is_hdri_bg_w = s.logical_and(
        s.ine(s.bit_and(hdri_flags_w, s.uint(AAA_HDRI_FLAG_ACTIVE)), s.uint(0)),
        s.ine(s.bit_and(hdri_flags_w, s.uint(AAA_HDRI_FLAG_SHOW_BACKGROUND)), s.uint(0)),
    )
    s.begin_if(is_hdri_bg_w)
    var hdri_hor = emit_eval_hdri_or_env_sky_spv(s, b_globals, env_cube, bindless_arr, rd[0], s.float(0.02), rd[2])
    s.store(sky_hr_v, hdri_hor[0])
    s.store(sky_hg_v, hdri_hor[1])
    s.store(sky_hb_v, hdri_hor[2])
    s.end_if()
    var sky_hr = s.load_f(sky_hr_v)
    var sky_hg = s.load_f(sky_hg_v)
    var sky_hb = s.load_f(sky_hb_v)
    var dist_far = s.nmax(s.float(0.0), s.fsub(t_water, s.float(350.0)))
    var hor_haze = s.select_f(
        is_sky_bed,
        s.fsub(s.float(1.0), s.exp2(s.fmul(dist_far, s.float(-0.00095)))),
        s.float(0.0),
    )
    var fin_r = s.fma(s.fsub(sky_hr, fin_r_raw), hor_haze, fin_r_raw)
    var fin_g = s.fma(s.fsub(sky_hg, fin_g_raw), hor_haze, fin_g_raw)
    var fin_b = s.fma(s.fsub(sky_hb, fin_b_raw), hor_haze, fin_b_raw)

    # Exact planar camera motion vector at water surface `(wx, water_y, wz)`
    var p_clip = emit_mat4_mul_point(s, b_globals, s.uint(16), wx, water_y, wz)
    var inv_pw = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), p_clip[3]))
    var prev_u = s.fma(s.fmul(p_clip[0], inv_pw), s.float(0.5), s.float(0.5))
    var prev_v = s.fma(s.fneg(s.fmul(p_clip[1], inv_pw)), s.float(0.5), s.float(0.5))
    var vel_u = s.fsub(cur_u, prev_u)
    var vel_v = s.fsub(cur_v, prev_v)

    var out_base = s.imul(pix_idx, s.uint(8))
    s.store_float(b_hdr, out_base, fin_r)
    s.store_float(b_hdr, s.iadd(out_base, s.uint(1)), fin_g)
    s.store_float(b_hdr, s.iadd(out_base, s.uint(2)), fin_b)
    s.store_float(b_hdr, s.iadd(out_base, s.uint(3)), z_water)
    s.store_float(b_hdr, s.iadd(out_base, s.uint(4)), vel_u)
    s.store_float(b_hdr, s.iadd(out_base, s.uint(5)), vel_v)
    var oct_nw = emit_oct_encode_normal_spv(s, nw[0], nw[1], nw[2])
    s.store_float(b_hdr, s.iadd(out_base, s.uint(6)), oct_nw[0])
    s.store_float(b_hdr, s.iadd(out_base, s.uint(7)), oct_nw[1])

    # Mark dynamic wave surface reactive mask for `FlintTSR v3`
    var react_slot = s.iadd(s.uint(UInt32(AAA_OIT_REACTIVE_BASE_WORDS)), pix_idx)
    s.store_float(b_oit, react_slot, s.float(0.28))
    return s.finish()


# ============================================================================
# Coupled Multi-Cascade JONSWAP/Stockham FFT Ocean & Shoreline Wetness (Bet F)
# ============================================================================

comptime OCEAN_FFT_TWO_PI: Float32 = 6.28318530
comptime OCEAN_FFT_GRAVITY: Float32 = 9.81


@always_inline
def _ocean_rng_f01(mut state: UInt32) -> Float32:
    state = state * UInt32(747796405) + UInt32(2891336453)
    var wd = ((state >> ((state >> UInt32(28)) + UInt32(4))) ^ state) * UInt32(277803737)
    var res = (wd >> UInt32(22)) ^ wd
    return Float32(res & UInt32(0x00FFFFFF)) / Float32(16777216.0)


@always_inline
def _ocean_gauss(mut state: UInt32) -> Tuple[Float32, Float32]:
    var u1 = max(Float32(1.0e-6), _ocean_rng_f01(state))
    var u2 = _ocean_rng_f01(state)
    var r = sqrt(Float32(-2.0) * log(u1))
    return (r * cos(OCEAN_FFT_TWO_PI * u2), r * sin(OCEAN_FFT_TWO_PI * u2))


@fieldwise_init
struct FftOceanConfig(Copyable, ImplicitlyCopyable, Movable):
    """Wind-coupled multi-cascade JONSWAP/Phillips FFT ocean & shoreline wetness configuration."""
    var wind_speed_mps: Float32
    var wind_dir_x: Float32
    var wind_dir_z: Float32
    var cascade0_length_m: Float32
    var cascade1_length_m: Float32
    var choppiness: Float32
    var foam_jacobian_thresh: Float32
    var rain_intensity: Float32
    var shoreline_wet_band_m: Float32

    @staticmethod
    def default_swell() -> Self:
        return Self(
            Float32(11.0),
            Float32(0.82),
            Float32(0.57),
            Float32(180.0),
            Float32(24.0),
            Float32(1.15),
            Float32(0.62),
            Float32(0.0),
            Float32(1.25),
        )


def _radix2_ifft_1d_cpu(mut re: List[Float32], mut im: List[Float32], n: Int):
    """In-place radix-2 inverse FFT (bit-reversal + butterfly stages, unnormalized)."""
    var j = 0
    for i in range(n):
        if i < j:
            var tr = re[i]; re[i] = re[j]; re[j] = tr
            var ti = im[i]; im[i] = im[j]; im[j] = ti
        var bit = n >> 1
        while bit > 0 and (j & bit) != 0:
            j ^= bit
            bit >>= 1
        j |= bit

    var length = 2
    while length <= n:
        var half = length >> 1
        var ang_step = OCEAN_FFT_TWO_PI / Float32(length)
        var start = 0
        while start < n:
            for k in range(half):
                var ang = ang_step * Float32(k)
                var wr = cos(ang)
                var wi = sin(ang)
                var u_i = start + k
                var v_i = start + k + half
                var vr = re[v_i] * wr - im[v_i] * wi
                var vi = re[v_i] * wi + im[v_i] * wr
                re[v_i] = re[u_i] - vr
                im[v_i] = im[u_i] - vi
                re[u_i] = re[u_i] + vr
                im[u_i] = im[u_i] + vi
            start += length
        length <<= 1


def _ifft_2d_cpu(mut re: List[Float32], mut im: List[Float32], n: Int):
    var row_r = List[Float32](length=n, fill=Float32(0.0))
    var row_i = List[Float32](length=n, fill=Float32(0.0))
    for y in range(n):
        var base = y * n
        for x in range(n):
            row_r[x] = re[base + x]
            row_i[x] = im[base + x]
        _radix2_ifft_1d_cpu(row_r, row_i, n)
        for x in range(n):
            re[base + x] = row_r[x]
            im[base + x] = row_i[x]
    for x in range(n):
        for y in range(n):
            row_r[y] = re[y * n + x]
            row_i[y] = im[y * n + x]
        _radix2_ifft_1d_cpu(row_r, row_i, n)
        var inv_n2 = Float32(1.0) / Float32(n * n)
        for y in range(n):
            var sign = Float32(-1.0) if (((x + y) & 1) != 0) else Float32(1.0)
            re[y * n + x] = row_r[y] * sign * inv_n2
            im[y * n + x] = row_i[y] * sign * inv_n2


struct FftOceanCascade(Copyable, Movable):
    """Single power-of-2 JONSWAP/Phillips FFT ocean cascade (`height`, `slope_x`, `slope_z`, `foam`)."""
    var n: Int
    var length_m: Float32
    var h0_re: List[Float32]
    var h0_im: List[Float32]
    var omega: List[Float32]
    var height: List[Float32]
    var slope_x: List[Float32]
    var slope_z: List[Float32]
    var jacobian_foam: List[Float32]

    def __init__(out self, n: Int = 32, length_m: Float32 = 180.0):
        var p2 = 8
        while p2 * 2 <= max(8, n) and p2 < 256:
            p2 *= 2
        self.n = p2
        self.length_m = max(Float32(2.0), length_m)
        var tot = p2 * p2
        self.h0_re = List[Float32](length=tot, fill=Float32(0.0))
        self.h0_im = List[Float32](length=tot, fill=Float32(0.0))
        self.omega = List[Float32](length=tot, fill=Float32(0.0))
        self.height = List[Float32](length=tot, fill=Float32(0.0))
        self.slope_x = List[Float32](length=tot, fill=Float32(0.0))
        self.slope_z = List[Float32](length=tot, fill=Float32(0.0))
        self.jacobian_foam = List[Float32](length=tot, fill=Float32(0.0))

    def init_spectrum(mut self, cfg: FftOceanConfig, seed: UInt32 = 0x0CEAA001):
        """Initialize directional Phillips/JONSWAP wave spectrum `H0(k)` coupled to wind speed & direction."""
        var n = self.n
        var rng = seed if seed != 0 else UInt32(1)
        var wlen = sqrt(cfg.wind_dir_x * cfg.wind_dir_x + cfg.wind_dir_z * cfg.wind_dir_z + Float32(1.0e-6))
        var wdx = cfg.wind_dir_x / wlen
        var wdz = cfg.wind_dir_z / wlen
        var v = max(Float32(0.5), cfg.wind_speed_mps)
        var l_max = (v * v) / OCEAN_FFT_GRAVITY
        var damp = self.length_m * Float32(0.0015)
        var amp_scale = Float32(0.018) * Float32(n)

        for my in range(n):
            var ky = OCEAN_FFT_TWO_PI * Float32(my - n // 2) / self.length_m
            for mx in range(n):
                var kx = OCEAN_FFT_TWO_PI * Float32(mx - n // 2) / self.length_m
                var k2 = kx * kx + ky * ky
                var idx = my * n + mx
                if k2 < Float32(1.0e-6):
                    self.h0_re[idx] = Float32(0.0)
                    self.h0_im[idx] = Float32(0.0)
                    self.omega[idx] = Float32(0.0)
                    continue
                var k = sqrt(k2)
                var kdotw = (kx * wdx + ky * wdz) / k
                var phillips = (
                    amp_scale
                    * exp(-Float32(1.0) / (k2 * l_max * l_max))
                    / (k2 * k2)
                    * (kdotw * kdotw)
                    * exp(-k2 * damp * damp)
                )
                if kdotw < Float32(0.0):
                    phillips *= Float32(0.25)
                var s_amp = sqrt(max(Float32(0.0), phillips) * Float32(0.5))
                var g = _ocean_gauss(rng)
                self.h0_re[idx] = g[0] * s_amp
                self.h0_im[idx] = g[1] * s_amp
                self.omega[idx] = sqrt(OCEAN_FFT_GRAVITY * k)

    def step_fft_cpu(mut self, time_s: Float32, choppiness: Float32 = 1.15, foam_thresh: Float32 = 0.62):
        """Evaluate dispersion `H(k, t)` and execute 2D inverse FFTs for height, slopes, and Jacobian foam."""
        var n = self.n
        var tot = n * n
        var h_re = List[Float32](length=tot, fill=Float32(0.0))
        var h_im = List[Float32](length=tot, fill=Float32(0.0))
        var sx_re = List[Float32](length=tot, fill=Float32(0.0))
        var sx_im = List[Float32](length=tot, fill=Float32(0.0))
        var sz_re = List[Float32](length=tot, fill=Float32(0.0))
        var sz_im = List[Float32](length=tot, fill=Float32(0.0))
        var jxx_re = List[Float32](length=tot, fill=Float32(0.0))
        var jxx_im = List[Float32](length=tot, fill=Float32(0.0))
        var jzz_re = List[Float32](length=tot, fill=Float32(0.0))
        var jzz_im = List[Float32](length=tot, fill=Float32(0.0))

        for my in range(n):
            var ky = OCEAN_FFT_TWO_PI * Float32(my - n // 2) / self.length_m
            var neg_y = (n - my) % n
            for mx in range(n):
                var kx = OCEAN_FFT_TWO_PI * Float32(mx - n // 2) / self.length_m
                var neg_x = (n - mx) % n
                var idx = my * n + mx
                var neg_idx = neg_y * n + neg_x
                var wt = self.omega[idx] * time_s
                var cw = cos(wt)
                var sw = sin(wt)
                # H(k,t) = H0(k) e^{iwt} + conj(H0(-k)) e^{-iwt}
                var a_re = self.h0_re[idx] * cw - self.h0_im[idx] * sw
                var a_im = self.h0_re[idx] * sw + self.h0_im[idx] * cw
                var b_re = self.h0_re[neg_idx] * cw - self.h0_im[neg_idx] * sw
                var b_im = -self.h0_re[neg_idx] * sw - self.h0_im[neg_idx] * cw
                var hr = a_re + b_re
                var hi = a_im + b_im
                h_re[idx] = hr
                h_im[idx] = hi
                # Slope spectra: i * k * H(k, t)
                sx_re[idx] = -kx * hi
                sx_im[idx] = kx * hr
                sz_re[idx] = -ky * hi
                sz_im[idx] = ky * hr
                # Horizontal displacement derivative spectra for Jacobian folding foam
                var k = sqrt(kx * kx + ky * ky + Float32(1.0e-6))
                jxx_re[idx] = -(kx * kx / k) * hr
                jxx_im[idx] = -(kx * kx / k) * hi
                jzz_re[idx] = -(ky * ky / k) * hr
                jzz_im[idx] = -(ky * ky / k) * hi

        _ifft_2d_cpu(h_re, h_im, n)
        _ifft_2d_cpu(sx_re, sx_im, n)
        _ifft_2d_cpu(sz_re, sz_im, n)
        _ifft_2d_cpu(jxx_re, jxx_im, n)
        _ifft_2d_cpu(jzz_re, jzz_im, n)

        for i in range(tot):
            self.height[i] = h_re[i]
            self.slope_x[i] = sx_re[i]
            self.slope_z[i] = sz_re[i]
            var jac = (Float32(1.0) + choppiness * jxx_re[i]) * (Float32(1.0) + choppiness * jzz_re[i])
            self.jacobian_foam[i] = max(Float32(0.0), min(Float32(1.0), (foam_thresh - jac) * Float32(2.2)))

    def sample_world(self, wx: Float32, wz: Float32) -> Tuple[Float32, Float32, Float32, Float32]:
        """Bilinear wrap lookup `(height, slope_x, slope_z, foam)` at world `(wx, wz)`."""
        var u = wx / self.length_m
        var v = wz / self.length_m
        u = u - floor(u)
        v = v - floor(v)
        var fx = u * Float32(self.n)
        var fz = v * Float32(self.n)
        var x0 = Int(floor(fx)) % self.n
        var z0 = Int(floor(fz)) % self.n
        var x1 = (x0 + 1) % self.n
        var z1 = (z0 + 1) % self.n
        var tx = fx - floor(fx)
        var tz = fz - floor(fz)

        def _bilerp(buf: List[Float32], nn: Int, a0: Int, b0: Int, a1: Int, b1: Int, rx: Float32, rz: Float32) -> Float32:
            var v00 = buf[b0 * nn + a0]
            var v10 = buf[b0 * nn + a1]
            var v01 = buf[b1 * nn + a0]
            var v11 = buf[b1 * nn + a1]
            var r0 = v00 + (v10 - v00) * rx
            var r1 = v01 + (v11 - v01) * rx
            return r0 + (r1 - r0) * rz

        return (
            _bilerp(self.height, self.n, x0, z0, x1, z1, tx, tz),
            _bilerp(self.slope_x, self.n, x0, z0, x1, z1, tx, tz),
            _bilerp(self.slope_z, self.n, x0, z0, x1, z1, tx, tz),
            _bilerp(self.jacobian_foam, self.n, x0, z0, x1, z1, tx, tz),
        )


struct MultiCascadeFftOcean(Copyable, Movable):
    """2-Cascade Coupled Wind-Driven FFT Ocean (180m Deep Swell + 24m Chop) + Cloud Shadow Coupling."""
    var config: FftOceanConfig
    var cascade0: FftOceanCascade
    var cascade1: FftOceanCascade

    def __init__(out self, cfg: FftOceanConfig = FftOceanConfig.default_swell(), grid_n: Int = 32):
        self.config = cfg
        self.cascade0 = FftOceanCascade(grid_n, cfg.cascade0_length_m)
        self.cascade1 = FftOceanCascade(grid_n, cfg.cascade1_length_m)
        self.cascade0.init_spectrum(cfg, UInt32(0x0CEAA001))
        self.cascade1.init_spectrum(cfg, UInt32(0x0CEAA002))

    def step_cpu(mut self, time_s: Float32):
        self.cascade0.step_fft_cpu(time_s, self.config.choppiness, self.config.foam_jacobian_thresh)
        self.cascade1.step_fft_cpu(time_s, self.config.choppiness * Float32(0.8), self.config.foam_jacobian_thresh)

    def sample_surface_cpu(
        self,
        wx: Float32,
        wz: Float32,
        cloud_shadow_tr: Float32 = 1.0,
    ) -> Tuple[Float32, Vec3, Float32, Float32]:
        """Return `(height_m, unit_normal, whitecap_foam_01, coupled_sun_visibility)` at `(wx, wz)`."""
        var s0 = self.cascade0.sample_world(wx, wz)
        var s1 = self.cascade1.sample_world(wx, wz)
        var h = s0[0] + s1[0] * Float32(0.35)
        var sx = s0[1] + s1[1] * Float32(0.55)
        var sz = s0[2] + s1[2] * Float32(0.55)
        var nrm = Vec3(-sx, Float32(1.0), -sz).normalized()
        var foam = max(Float32(0.0), min(Float32(1.0), max(s0[3], s1[3] * Float32(0.85))))
        var sun_vis = max(Float32(0.08), min(Float32(1.0), cloud_shadow_tr))
        return (h, nrm, foam, sun_vis)


def eval_shoreline_wetness_cpu(
    surface_y: Float32,
    water_y: Float32,
    wave_surge_h: Float32,
    surface_ny: Float32,
    base_roughness: Float32,
    rain_intensity: Float32 = 0.0,
    wet_band_m: Float32 = 1.25,
) -> Tuple[Float32, Float32, Float32]:
    """Compute coupled shoreline splash/capillary + rain wetness `(wetness_01, albedo_darken, out_roughness)`.

    Porous rock/sand near the waterline or under rain darkens by up to 45% (internal reflection trapping)
    and drops roughness toward glassy `0.08` for crisp sky/sun reflections.
    """
    var eff_water_y = water_y + max(Float32(0.0), wave_surge_h)
    var h_above = surface_y - eff_water_y
    var shore_w = Float32(0.0)
    if h_above <= Float32(0.0):
        shore_w = Float32(1.0)
    elif h_above < max(Float32(0.05), wet_band_m):
        var t = Float32(1.0) - h_above / max(Float32(0.05), wet_band_m)
        shore_w = t * t * (Float32(3.0) - Float32(2.0) * t)
    var up_mask = max(Float32(0.0), min(Float32(1.0), (surface_ny - Float32(0.15)) / Float32(0.65)))
    var rain_w = max(Float32(0.0), min(Float32(1.0), rain_intensity * Float32(0.95) * up_mask))
    var wetness = max(Float32(0.0), min(Float32(1.0), max(shore_w, rain_w)))
    var albedo_darken = Float32(1.0) - Float32(0.45) * wetness
    var rough_out = base_roughness * (Float32(1.0) - wetness) + Float32(0.08) * wetness
    return (wetness, albedo_darken, max(Float32(0.04), min(Float32(1.0), rough_out)))


def ocean_fft_spectrum_time_shader() -> List[UInt32]:
    """GPU Compute Shader (`group = 8 x 8`): Time-advance JONSWAP/Phillips spectrum `H(k, t)` / choppy `Dx, Dz`.

    Operates inside a dedicated `GpuBufferLayout` region in `BIND_AAA_HISTORY` (never colliding with Bloom/UI).
    Push[0]=N (power-of-2), Push[1]=src_h0_off (4 words/texel: h0_re, h0_im, omega, pad),
    Push[2]=dst_spec_off (2 words/texel: re, im), Push[3]=time_s_f32, Push[4]=patch_length_m_f32,
    Push[5]=spec_mode (0=height H, 1=choppy Dx=-i*(kx/|k|)*H, 2=choppy Dz=-i*(kz/|k|)*H).
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var mx = s.invocation_axis(0)
    var my = s.invocation_axis(1)
    var n_u = s.push_word(0)
    var src_off = s.push_word(1)
    var dst_off = s.push_word(2)
    var time_s = s.push_float(3)
    var patch_len = s.nmax(s.float(1.0), s.push_float(4))
    var spec_mode = s.push_word(5)
    s.return_if(s.logical_or(s.uge(mx, n_u), s.uge(my, n_u)))

    var neg_x = s.umod(s.isub(n_u, mx), n_u)
    var neg_y = s.umod(s.isub(n_u, my), n_u)
    var idx = s.iadd(s.imul(my, n_u), mx)
    var nidx = s.iadd(s.imul(neg_y, n_u), neg_x)

    var s0 = s.iadd(src_off, s.imul(idx, s.uint(4)))
    var s1 = s.iadd(src_off, s.imul(nidx, s.uint(4)))
    var h0r = s.load_float(b_hist, s0)
    var h0i = s.load_float(b_hist, s.iadd(s0, s.uint(1)))
    var om = s.load_float(b_hist, s.iadd(s0, s.uint(2)))
    var nh0r = s.load_float(b_hist, s1)
    var nh0i = s.load_float(b_hist, s.iadd(s1, s.uint(1)))

    var wt = s.fmul(om, time_s)
    var cw = s.fcos(wt)
    var sw = s.fsin(wt)
    var ar = s.fsub(s.fmul(h0r, cw), s.fmul(h0i, sw))
    var ai = s.fma(h0r, sw, s.fmul(h0i, cw))
    var br = s.fsub(s.fmul(nh0r, cw), s.fmul(nh0i, sw))
    var bi = s.fneg(s.fma(nh0r, sw, s.fmul(nh0i, cw)))
    var hr = s.fadd(ar, br)
    var hi = s.fadd(ai, bi)

    var out_r = s.fvar(hr)
    var out_i = s.fvar(hi)
    s.begin_if(s.ine(spec_mode, s.uint(0)))
    var half_n_f = s.fmul(s.float_from_uint(n_u), s.float(0.5))
    var k_scale = s.fdiv(s.float(OCEAN_FFT_TWO_PI), patch_len)
    var kx = s.fmul(s.fsub(s.float_from_uint(mx), half_n_f), k_scale)
    var kz = s.fmul(s.fsub(s.float_from_uint(my), half_n_f), k_scale)
    var k_len = s.fsqrt(s.nmax(s.float(1e-6), s.fma(kx, kx, s.fmul(kz, kz))))
    var inv_k = s.fdiv(s.float(1.0), k_len)
    var k_comp = s.select_f(s.ieq(spec_mode, s.uint(1)), s.fmul(kx, inv_k), s.fmul(kz, inv_k))
    # Multiply H(k, t) by (-i * k_comp) -> (k_comp * hi, -k_comp * hr)
    s.store(out_r, s.fmul(k_comp, hi))
    s.store(out_i, s.fneg(s.fmul(k_comp, hr)))
    s.end_if()

    var d0 = s.iadd(dst_off, s.imul(idx, s.uint(2)))
    s.store_float(b_hist, d0, s.load_f(out_r))
    s.store_float(b_hist, s.iadd(d0, s.uint(1)), s.load_f(out_i))
    return s.finish()


def ocean_fft_butterfly_1d_shader() -> List[UInt32]:
    """GPU Compute Shader (`group = 8 x 8`): Stockham Radix-2 1D Inverse FFT Butterfly Stage in `BIND_AAA_HISTORY`.

    Push[0]=N, Push[1]=src_off, Push[2]=dst_off, Push[3]=stage_stride (1,2,4..N/2), Push[4]=is_vertical (0|1).
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var gx = s.invocation_axis(0)
    var gy = s.invocation_axis(1)
    var n_u = s.push_word(0)
    var src_off = s.push_word(1)
    var dst_off = s.push_word(2)
    var stride = s.push_word(3)
    var is_vert = s.ine(s.push_word(4), s.uint(0))
    s.return_if(s.logical_or(s.uge(gx, n_u), s.uge(gy, n_u)))

    var half_n = s.shr(n_u, s.uint(1))
    var coord = s.select_u(is_vert, gy, gx)
    var other = s.select_u(is_vert, gx, gy)
    var k = s.umod(coord, stride)
    var span = s.shl(stride, s.uint(1))
    var block = s.udiv(coord, span)
    var in_lo = s.iadd(s.imul(block, stride), k)
    var in_hi = s.iadd(in_lo, half_n)
    var is_upper = s.uge(s.umod(coord, span), stride)

    var idx0 = s.select_u(is_vert, s.iadd(s.imul(in_lo, n_u), other), s.iadd(s.imul(other, n_u), in_lo))
    var idx1 = s.select_u(is_vert, s.iadd(s.imul(in_hi, n_u), other), s.iadd(s.imul(other, n_u), in_hi))
    var p0 = s.iadd(src_off, s.imul(idx0, s.uint(2)))
    var p1 = s.iadd(src_off, s.imul(idx1, s.uint(2)))
    var ar = s.load_float(b_hist, p0)
    var ai = s.load_float(b_hist, s.iadd(p0, s.uint(1)))
    var br = s.load_float(b_hist, p1)
    var bi = s.load_float(b_hist, s.iadd(p1, s.uint(1)))

    var ang = s.fdiv(s.fmul(s.float(OCEAN_FFT_TWO_PI), s.float_from_uint(k)), s.float_from_uint(span))
    var wr = s.fcos(ang)
    var wi = s.fsin(ang)
    var tr = s.fsub(s.fmul(br, wr), s.fmul(bi, wi))
    var ti = s.fma(br, wi, s.fmul(bi, wr))
    var out_r = s.select_f(is_upper, s.fsub(ar, tr), s.fadd(ar, tr))
    var out_i = s.select_f(is_upper, s.fsub(ai, ti), s.fadd(ai, ti))

    var out_idx = s.iadd(s.imul(gy, n_u), gx)
    var dp = s.iadd(dst_off, s.imul(out_idx, s.uint(2)))
    s.store_float(b_hist, dp, out_r)
    s.store_float(b_hist, s.iadd(dp, s.uint(1)), out_i)
    return s.finish()


def ocean_fft_pack_surface_shader() -> List[UInt32]:
    """GPU Compute Shader (`group = 8 x 8`): Pack IFFT spatial `(H, Dx, Dz)` into `(height, slope_x, slope_z, jacobian_foam)`.

    Push[0]=N, Push[1]=h_off, Push[2]=dx_off, Push[3]=dz_off, Push[4]=dst_surf_off (4 words/texel in `BIND_AAA_HISTORY`),
    Push[5]=patch_length_m_f32, Push[6]=choppiness_f32, Push[7]=foam_thresh_f32.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var gx = s.invocation_axis(0)
    var gy = s.invocation_axis(1)
    var n_u = s.push_word(0)
    var h_off = s.push_word(1)
    var dx_off = s.push_word(2)
    var dz_off = s.push_word(3)
    var dst_off = s.push_word(4)
    var patch_len = s.nmax(s.float(1.0), s.push_float(5))
    var chop = s.push_float(6)
    var foam_th = s.nmax(s.float(0.1), s.push_float(7))
    s.return_if(s.logical_or(s.uge(gx, n_u), s.uge(gy, n_u)))

    var n_mask = s.isub(n_u, s.uint(1))
    var xm = s.bit_and(s.isub(s.iadd(gx, n_u), s.uint(1)), n_mask)
    var xp = s.bit_and(s.iadd(gx, s.uint(1)), n_mask)
    var ym = s.bit_and(s.isub(s.iadd(gy, n_u), s.uint(1)), n_mask)
    var yp = s.bit_and(s.iadd(gy, s.uint(1)), n_mask)

    var f_n = s.float_from_uint(n_u)
    var inv_n2 = s.fdiv(s.float(1.0), s.nmax(s.float(1.0), s.fmul(f_n, f_n)))
    var inv_2dx = s.fdiv(f_n, s.fmul(s.float(2.0), patch_len))

    def _load_real(mut m: AaaSpirvModule, buf: UInt32, base: UInt32, ix: UInt32, iy: UInt32, nu: UInt32, inv_sc: UInt32) -> UInt32:
        var par = m.bit_and(m.iadd(ix, iy), m.uint(1))
        var sg = m.select_f(m.ieq(par, m.uint(0)), inv_sc, m.fneg(inv_sc))
        var p = m.iadd(base, m.imul(m.iadd(m.imul(iy, nu), ix), m.uint(2)))
        return m.fmul(m.load_float(buf, p), sg)

    var h_c = _load_real(s, b_hist, h_off, gx, gy, n_u, inv_n2)
    var h_xm = _load_real(s, b_hist, h_off, xm, gy, n_u, inv_n2)
    var h_xp = _load_real(s, b_hist, h_off, xp, gy, n_u, inv_n2)
    var h_ym = _load_real(s, b_hist, h_off, gx, ym, n_u, inv_n2)
    var h_yp = _load_real(s, b_hist, h_off, gx, yp, n_u, inv_n2)
    var sl_x = s.fmul(s.fsub(h_xp, h_xm), inv_2dx)
    var sl_z = s.fmul(s.fsub(h_yp, h_ym), inv_2dx)

    var dx_xm = _load_real(s, b_hist, dx_off, xm, gy, n_u, inv_n2)
    var dx_xp = _load_real(s, b_hist, dx_off, xp, gy, n_u, inv_n2)
    var dx_ym = _load_real(s, b_hist, dx_off, gx, ym, n_u, inv_n2)
    var dx_yp = _load_real(s, b_hist, dx_off, gx, yp, n_u, inv_n2)
    var dz_xm = _load_real(s, b_hist, dz_off, xm, gy, n_u, inv_n2)
    var dz_xp = _load_real(s, b_hist, dz_off, xp, gy, n_u, inv_n2)
    var dz_ym = _load_real(s, b_hist, dz_off, gx, ym, n_u, inv_n2)
    var dz_yp = _load_real(s, b_hist, dz_off, gx, yp, n_u, inv_n2)

    var jxx = s.fma(s.fmul(s.fsub(dx_xp, dx_xm), inv_2dx), chop, s.float(1.0))
    var jzz = s.fma(s.fmul(s.fsub(dz_yp, dz_ym), inv_2dx), chop, s.float(1.0))
    var jxz = s.fmul(s.fmul(s.fsub(dx_yp, dx_ym), inv_2dx), chop)
    var jzx = s.fmul(s.fmul(s.fsub(dz_xp, dz_xm), inv_2dx), chop)
    var jac = s.fsub(s.fmul(jxx, jzz), s.fmul(jxz, jzx))
    var foam = s.nclamp(s.fmul(s.fsub(foam_th, jac), s.float(2.2)), s.float(0.0), s.float(1.0))

    var out_p = s.iadd(dst_off, s.imul(s.iadd(s.imul(gy, n_u), gx), s.uint(4)))
    s.store_float(b_hist, out_p, h_c)
    s.store_float(b_hist, s.iadd(out_p, s.uint(1)), sl_x)
    s.store_float(b_hist, s.iadd(out_p, s.uint(2)), sl_z)
    s.store_float(b_hist, s.iadd(out_p, s.uint(3)), foam)
    return s.finish()


def ocean_cloud_coupled_wetness_shader() -> List[UInt32]:
    """GPU Compute Shader (`group = 8 x 8`): Legacy standalone Cloud-Shadow + Wetness helper (uses octahedral normals & `BIND_AAA_HISTORY`).

    Note: Live `FlintAaaVulkanRenderer` applies cloud shadows and shoreline/rain wetness PRE-BSDF inside
    `aaa_visbuffer_shade.mojo` so specular reflections brighten on wet surfaces and emissives stay un-darkened.
    Push[0]=w, Push[1]=h, Push[2]=cloud_shadow_off (in `BIND_AAA_HISTORY`), Push[3]=cloud_shadow_dim,
    Push[4]=wet_band_m_f32.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_hist = s.buffer(BIND_AAA_HISTORY)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var sh_off = s.push_word(2)
    var sh_dim = s.push_word(3)
    var wet_band = s.nmax(s.float(0.05), s.push_float(4))
    s.return_if(s.logical_or(s.uge(px, w_u), s.uge(py, h_u)))

    var pix = s.iadd(s.imul(py, w_u), px)
    var hb = s.imul(pix, s.uint(8))
    var cz = s.load_float(b_hdr, s.iadd(hb, s.uint(3)))
    s.return_if(s.fge(cz, s.float(1e5)))

    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var ndc_x = s.fsub(s.fmul(s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw), s.float(2.0)), s.float(1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh), s.float(2.0)))
    var ray = emit_camera_ray(s, b_globals, ndc_x, ndc_y)
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var cos_fwd = s.nmax(s.float(0.05), emit_vec3_dot(s, ray.direction[0], ray.direction[1], ray.direction[2], fwd_x, fwd_y, fwd_z))
    var t_hit = s.fdiv(cz, cos_fwd)
    var wx = s.fma(ray.direction[0], t_hit, ray.origin[0])
    var wy = s.fma(ray.direction[1], t_hit, ray.origin[1])
    var wz = s.fma(ray.direction[2], t_hit, ray.origin[2])

    var cloud_tr = emit_sample_cloud_shadow_spv(s, b_globals, b_hist, sh_off, sh_dim, wx, wy, wz)
    var water_y = s.load_float(b_globals, s.uint(140))
    var rain_int = s.load_float(b_globals, s.uint(125))
    var oct_x = s.load_float(b_hdr, s.iadd(hb, s.uint(6)))
    var oct_y = s.load_float(b_hdr, s.iadd(hb, s.uint(7)))
    var n_dec = emit_oct_decode_normal_spv(s, oct_x, oct_y)
    var ny = n_dec[1]
    var h_above = s.nmax(s.float(0.0), s.fsub(wy, water_y))
    var t_sh = s.nclamp(s.fsub(s.float(1.0), s.fdiv(h_above, wet_band)), s.float(0.0), s.float(1.0))
    var shore_w = s.fmul(s.fmul(t_sh, t_sh), s.fma(t_sh, s.float(-2.0), s.float(3.0)))
    var rain_w = s.nclamp(s.fmul(rain_int, s.nmax(s.float(0.0), ny)), s.float(0.0), s.float(1.0))
    var wet = s.nmax(shore_w, rain_w)
    var darken = s.fma(wet, s.float(-0.45), s.float(1.0))
    var mod_factor = s.fmul(cloud_tr, darken)

    s.store_float(b_hdr, hb, s.fmul(s.load_float(b_hdr, hb), mod_factor))
    s.store_float(b_hdr, s.iadd(hb, s.uint(1)), s.fmul(s.load_float(b_hdr, s.iadd(hb, s.uint(1))), mod_factor))
    s.store_float(b_hdr, s.iadd(hb, s.uint(2)), s.fmul(s.load_float(b_hdr, s.iadd(hb, s.uint(2))), mod_factor))
    return s.finish()


# ============================================================================
# Flint v6: Sloped/Mesh Water, Underwater Volume & HZB Screen-Space Refraction
# ============================================================================

@fieldwise_init
struct AaaWaterVolumeDesc(Copyable, ImplicitlyCopyable, Movable):
    """Describes an arbitrary sloped/mesh water body supporting underwater camera immersion."""
    var plane_point: Vec3
    var plane_normal: Vec3
    var absorption_rgb: Vec3
    var scatter_rgb: Vec3
    var ior: Float32

    @staticmethod
    def river(origin: Vec3, slope_normal: Vec3) -> Self:
        return Self(
            origin,
            slope_normal.normalized(),
            Vec3(0.42, 0.14, 0.06),
            Vec3(0.03, 0.14, 0.20),
            Float32(1.333),
        )


def eval_water_underwater_and_sloped_cpu(
    cam_pos: Vec3,
    hit_pos: Vec3,
    bg_rgb: Vec3,
    vol: AaaWaterVolumeDesc,
) -> Tuple[Vec3, Bool]:
    """Evaluates underwater Beer-Lambert extinction + in-scattering when the camera is submerged
    (`(cam_pos - plane_point).dot(plane_normal) <= 0`), supporting arbitrarily sloped rivers/pools.
    Returns `(shaded_rgb, is_underwater)`.
    """
    var signed_h = (cam_pos - vol.plane_point).dot(vol.plane_normal)
    var is_submerged = signed_h <= Float32(0.0)
    if not is_submerged:
        return (bg_rgb, False)
    var dist = max(Float32(0.0), (hit_pos - cam_pos).length())
    var tr_r = exp(-vol.absorption_rgb.x * dist)
    var tr_g = exp(-vol.absorption_rgb.y * dist)
    var tr_b = exp(-vol.absorption_rgb.z * dist)
    var out_r = bg_rgb.x * tr_r + vol.scatter_rgb.x * (Float32(1.0) - tr_r)
    var out_g = bg_rgb.y * tr_g + vol.scatter_rgb.y * (Float32(1.0) - tr_g)
    var out_b = bg_rgb.z * tr_b + vol.scatter_rgb.z * (Float32(1.0) - tr_b)
    return (Vec3(out_r, out_g, out_b), True)


def aaa_water_hzb_refract_and_underwater_shader() -> List[UInt32]:
    """SPIR-V 1.5 compute shader: unified non-RT HZB mip-pyramid screen-space water refraction,
    HZB SSR reflections, static motion vectors, exact sloped ray-plane intersection, and signed
    perpendicular underwater `d_perp` Beer-Lambert extinction / scatter / Snell's window.
    Bindings:
      `BIND_AAA_HDR_OUT`      = HDR+depth+vel+oct_normal output (`8` f32 words/pixel)
      `BIND_AAA_POST_SCRATCH` = race-free scene HDR copy at `Push[8]` (`8` f32 words/pixel)
      `BIND_AAA_GLOBALS`      = ViewProj (`[0..15]`), PrevViewProj (`[16..31]`), camera (`[32..46]`), `water_y` (`[140]`), bounds (`[144..147]`)
      `BIND_AAA_DEPTH_TEX`    = Reverse-Z Hi-Z mip pyramid (`sampler2D`)
      `BIND_AAA_ENV_CUBE`     = Environment cubemap fallback for SSR miss (`samplerCube`)
    Push[0]=width, Push[1]=height, Push[2]=absorb_scale_bits, Push[3]=slope_x_bits, Push[4]=slope_z_bits,
    Push[5]=scatter_r_bits, Push[6]=scatter_g_bits, Push[7]=scatter_b_bits, Push[8]=scene_copy_word_off.
    """
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var hiz_tex = s.sampled_image_2d(BIND_AAA_DEPTH_TEX)
    var env_cube = s.sampled_image_2d(BIND_AAA_ENV_CUBE, is_cube=True)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w = s.push_word(0)
    var h = s.push_word(1)
    var abs_scale = s.nmax(s.float(0.05), s.push_float(2))
    var slope_x = s.push_float(3)
    var slope_z = s.push_float(4)
    var raw_sr = s.push_float(5)
    var raw_sg = s.push_float(6)
    var raw_sb = s.push_float(7)
    var scene_copy_off = s.push_word(8)
    var use_scene_copy = s.ine(scene_copy_off, s.uint(0))
    var has_sc = s.fgt(s.fadd(raw_sr, s.fadd(raw_sg, raw_sb)), s.float(1e-4))
    var sc_r = s.select_f(has_sc, raw_sr, s.float(0.03))
    var sc_g = s.select_f(has_sc, raw_sg, s.float(0.14))
    var sc_b = s.select_f(has_sc, raw_sb, s.float(0.20))
    s.return_if(s.logical_or(s.uge(px, w), s.uge(py, h)))

    var cam_x = s.load_float(b_globals, s.uint(32))
    var cam_y = s.load_float(b_globals, s.uint(33))
    var cam_z = s.load_float(b_globals, s.uint(34))
    var base_water_y = s.load_float(b_globals, s.uint(140))
    var bmin_x = s.load_float(b_globals, s.uint(144))
    var bmin_z = s.load_float(b_globals, s.uint(145))
    var bmax_x = s.load_float(b_globals, s.uint(146))
    var bmax_z = s.load_float(b_globals, s.uint(147))
    var ctr_x = s.fmul(s.fadd(bmin_x, bmax_x), s.float(0.5))
    var ctr_z = s.fmul(s.fadd(bmin_z, bmax_z), s.float(0.5))

    # Unit sloped water plane normal `N_p = normalize(-slope_x, 1, -slope_z)` and signed perpendicular distance `d_perp`
    var np_n = emit_vec3_normalize(s, s.fneg(slope_x), s.float(1.0), s.fneg(slope_z))
    var npx = np_n[0]
    var npy = np_n[1]
    var npz = np_n[2]
    var d_perp = emit_vec3_dot(
        s,
        s.fsub(cam_x, ctr_x),
        s.fsub(cam_y, base_water_y),
        s.fsub(cam_z, ctr_z),
        npx,
        npy,
        npz,
    )

    var fw = s.float_from_uint(w)
    var fh = s.float_from_uint(h)
    var u0 = s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw)
    var v0 = s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh)
    var ndc_x = s.fma(u0, s.float(2.0), s.float(-1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(v0, s.float(2.0)))
    var cam_ray = emit_camera_ray(s, b_globals, ndc_x, ndc_y)
    var rd = cam_ray.direction
    var ray_ndot = emit_vec3_dot(s, rd[0], rd[1], rd[2], npx, npy, npz)

    var pix = s.iadd(s.imul(py, w), px)
    var hb = s.imul(pix, s.uint(8))
    var src_hb = s.iadd(scene_copy_off, hb)
    var z_d_v = s.fvar(s.float(0.0))
    var r0_v = s.fvar(s.float(0.0))
    var g0_v = s.fvar(s.float(0.0))
    var b0_v = s.fvar(s.float(0.0))
    s.begin_if(use_scene_copy)
    s.store(z_d_v, s.nmax(s.float(0.0), s.nmin(s.float(120.0), s.load_float(b_post, s.iadd(src_hb, s.uint(3))))))
    s.store(r0_v, s.load_float(b_post, src_hb))
    s.store(g0_v, s.load_float(b_post, s.iadd(src_hb, s.uint(1))))
    s.store(b0_v, s.load_float(b_post, s.iadd(src_hb, s.uint(2))))
    s.begin_else()
    s.store(z_d_v, s.nmax(s.float(0.0), s.nmin(s.float(120.0), s.load_float(b_hdr, s.iadd(hb, s.uint(3))))))
    s.store(r0_v, s.load_float(b_hdr, hb))
    s.store(g0_v, s.load_float(b_hdr, s.iadd(hb, s.uint(1))))
    s.store(b0_v, s.load_float(b_hdr, s.iadd(hb, s.uint(2))))
    s.end_if()
    var z_d = s.load_f(z_d_v)
    var r0 = s.load_f(r0_v)
    var g0 = s.load_f(g0_v)
    var b0 = s.load_f(b0_v)

    var underwater = s.fle(d_perp, s.float(0.0))
    s.begin_if(underwater)
    # Exact signed underwater distance `d_perp <= 0`: ray exits sloped surface at `t_surf = -d_perp / dot(rd, N_p)`
    var t_surf = s.select_f(
        s.fgt(ray_ndot, s.float(1e-4)),
        s.fdiv(s.fneg(d_perp), ray_ndot),
        s.float(120.0),
    )
    var path_len = s.nmin(z_d, s.nmax(s.float(0.0), t_surf))
    var k = s.fmul(path_len, abs_scale)
    var tr_r = s.exp2(s.fmul(k, s.float(-0.606)))
    var tr_g = s.exp2(s.fmul(k, s.float(-0.202)))
    var tr_b = s.exp2(s.fmul(k, s.float(-0.086)))
    # Snell's window cone relative to true sloped plane normal (`cos_theta = dot(rd, N_p) > 0.661` for IOR=1.333)
    var snell_w = s.nclamp(s.fmul(s.fsub(ray_ndot, s.float(0.661)), s.float(3.2)), s.float(0.0), s.float(1.0))
    var snell_boost = s.fma(snell_w, s.float(0.35), s.float(1.0))
    s.store_float(b_hdr, hb, s.fmul(s.fma(r0, tr_r, s.fmul(sc_r, s.fsub(s.float(1.0), tr_r))), snell_boost))
    s.store_float(b_hdr, s.iadd(hb, s.uint(1)), s.fmul(s.fma(g0, tr_g, s.fmul(sc_g, s.fsub(s.float(1.0), tr_g))), snell_boost))
    s.store_float(b_hdr, s.iadd(hb, s.uint(2)), s.fmul(s.fma(b0, tr_b, s.fmul(sc_b, s.fsub(s.float(1.0), tr_b))), snell_boost))
    s.begin_else()
    # Above-water exact ray-plane intersection: `t_hit = -d_perp / dot(rd, N_p)` when `dot(rd, N_p) < -1e-4`
    s.begin_if(s.flt(ray_ndot, s.float(-1e-4)))
    var t_hit = s.fdiv(s.fneg(d_perp), ray_ndot)
    var hx = s.fma(rd[0], t_hit, cam_x)
    var hy = s.fma(rd[1], t_hit, cam_y)
    var hz = s.fma(rd[2], t_hit, cam_z)
    var in_vol = s.logical_and(
        s.logical_and(s.fgt(t_hit, s.float(0.05)), s.flt(t_hit, z_d)),
        s.logical_and(
            s.logical_and(s.fge(hx, bmin_x), s.fle(hx, bmax_x)),
            s.logical_and(s.fge(hz, bmin_z), s.fle(hz, bmax_z)),
        ),
    )
    s.begin_if(in_vol)
    var z_rev0 = s.extract_f(s.sample_2d_lod(hiz_tex, s.vec2(u0, v0), s.float(0.0)), 0)
    var oct_n = emit_oct_decode_normal_spv(s, s.load_float(b_hdr, s.iadd(hb, s.uint(6))), s.load_float(b_hdr, s.iadd(hb, s.uint(7))))
    var du = s.fmul(s.fadd(oct_n[0], slope_x), s.fdiv(s.float(8.0), fw))
    var dv = s.fmul(s.fadd(oct_n[2], slope_z), s.fdiv(s.float(8.0), fh))
    var best_u = s.fvar(u0)
    var best_v = s.fvar(v0)
    var mip_v = s.fvar(s.float(2.0))
    var si_v = s.uvar(s.uint(0))
    s.begin_loop()
    var si = s.load_u(si_v)
    s.break_if(s.uge(si, s.uint(4)))
    var f_s = s.fmul(s.fadd(s.float_from_uint(si), s.float(1.0)), s.float(0.25))
    var nu = s.nclamp(s.fma(du, f_s, u0), s.float(0.001), s.float(0.999))
    var nv = s.nclamp(s.fma(dv, f_s, v0), s.float(0.001), s.float(0.999))
    var hd = s.extract_f(s.sample_2d_lod(hiz_tex, s.vec2(nu, nv), s.load_f(mip_v)), 0)
    s.begin_if(s.fle(hd, s.fadd(z_rev0, s.float(1e-4))))
    s.store(best_u, nu)
    s.store(best_v, nv)
    s.store(mip_v, s.nmax(s.float(0.0), s.fsub(s.load_f(mip_v), s.float(1.0))))
    s.end_if()
    s.store(si_v, s.iadd(si, s.uint(1)))
    s.end_loop()
    var sx = s.umin(s.isub(w, s.uint(1)), s.uint_from_float(s.fmul(s.load_f(best_u), fw)))
    var sy = s.umin(s.isub(h, s.uint(1)), s.uint_from_float(s.fmul(s.load_f(best_v), fh)))
    var shb = s.imul(s.iadd(s.imul(sy, w), sx), s.uint(8))
    var z_bed_v = s.fvar(z_d)
    var sr_v = s.fvar(r0)
    var sg_v = s.fvar(g0)
    var sb_v = s.fvar(b0)
    s.begin_if(use_scene_copy)
    var c_shb = s.iadd(scene_copy_off, shb)
    s.store(z_bed_v, s.load_float(b_post, s.iadd(c_shb, s.uint(3))))
    s.store(sr_v, s.load_float(b_post, c_shb))
    s.store(sg_v, s.load_float(b_post, s.iadd(c_shb, s.uint(1))))
    s.store(sb_v, s.load_float(b_post, s.iadd(c_shb, s.uint(2))))
    s.begin_else()
    s.store(z_bed_v, s.load_float(b_hdr, s.iadd(shb, s.uint(3))))
    s.store(sr_v, s.load_float(b_hdr, shb))
    s.store(sg_v, s.load_float(b_hdr, s.iadd(shb, s.uint(1))))
    s.store(sb_v, s.load_float(b_hdr, s.iadd(shb, s.uint(2))))
    s.end_if()
    var depth_w = s.nmax(s.float(0.05), s.fsub(s.load_f(z_bed_v), t_hit))
    var kw = s.fmul(depth_w, abs_scale)
    var wr_t = s.exp2(s.fmul(kw, s.float(-0.606)))
    var wg_t = s.exp2(s.fmul(kw, s.float(-0.202)))
    var wb_t = s.exp2(s.fmul(kw, s.float(-0.086)))
    var refr_r = s.fma(s.load_f(sr_v), wr_t, s.fmul(sc_r, s.fsub(s.float(1.0), wr_t)))
    var refr_g = s.fma(s.load_f(sg_v), wg_t, s.fmul(sc_g, s.fsub(s.float(1.0), wg_t)))
    var refr_b = s.fma(s.load_f(sb_v), wb_t, s.fmul(sc_b, s.fsub(s.float(1.0), wb_t)))

    # HZB Screen-Space Reflections (SSR) along mirror-reflected ray `R = rd - 2*dot(rd, N_p)*N_p` with env-cube fallback
    var two_dn = s.fmul(s.float(2.0), ray_ndot)
    var rdx = s.fsub(rd[0], s.fmul(two_dn, npx))
    var rdy = s.fsub(rd[1], s.fmul(two_dn, npy))
    var rdz = s.fsub(rd[2], s.fmul(two_dn, npz))
    var env_s = s.sample_cube_lod(env_cube, s.vec3(rdx, rdy, rdz), s.float(0.0))
    var refl_r = s.fvar(s.extract_f(env_s, 0))
    var refl_g = s.fvar(s.extract_f(env_s, 1))
    var refl_b = s.fvar(s.extract_f(env_s, 2))

    var ssr_hit = s.uvar(s.uint(0))
    var ssr_k = s.uvar(s.uint(1))
    s.begin_loop()
    var sk = s.load_u(ssr_k)
    s.break_if(s.uge(sk, s.uint(7)))
    s.begin_if(s.ieq(s.load_u(ssr_hit), s.uint(0)))
    var step_m = s.fmul(s.float_from_uint(sk), s.float(1.75))
    var spx = s.fma(rdx, step_m, hx)
    var spy = s.fma(rdy, step_m, hy)
    var spz = s.fma(rdz, step_m, hz)
    var rclip = emit_mat4_mul_point(s, b_globals, s.uint(0), spx, spy, spz)
    s.begin_if(s.fgt(rclip[3], s.float(0.05)))
    var inv_rw = s.fdiv(s.float(1.0), rclip[3])
    var ru = s.fma(s.fmul(rclip[0], inv_rw), s.float(0.5), s.float(0.5))
    var rv = s.fma(s.fneg(s.fmul(rclip[1], inv_rw)), s.float(0.5), s.float(0.5))
    var rz_rev = s.fmul(rclip[2], inv_rw)
    var r_in = s.logical_and(
        s.logical_and(s.fgt(ru, s.float(0.005)), s.flt(ru, s.float(0.995))),
        s.logical_and(s.fgt(rv, s.float(0.005)), s.flt(rv, s.float(0.995))),
    )
    s.begin_if(r_in)
    var hiz_r = s.extract_f(s.sample_2d_lod(hiz_tex, s.vec2(ru, rv), s.float(1.0)), 0)
    # Reverse-Z hit: scene surface is closer to camera than reflected ray point (`hiz_r >= rz_rev`)
    s.begin_if(s.logical_and(s.fgt(hiz_r, s.float(1e-5)), s.fge(hiz_r, rz_rev)))
    var rx_i = s.umin(s.isub(w, s.uint(1)), s.uint_from_float(s.fmul(ru, fw)))
    var ry_i = s.umin(s.isub(h, s.uint(1)), s.uint_from_float(s.fmul(rv, fh)))
    var r_hb = s.imul(s.iadd(s.imul(ry_i, w), rx_i), s.uint(8))
    var r_off = s.select_u(use_scene_copy, s.iadd(scene_copy_off, r_hb), r_hb)
    var edge_f = s.nclamp(
        s.fmul(s.nmin(s.nmin(ru, s.fsub(s.float(1.0), ru)), s.nmin(rv, s.fsub(s.float(1.0), rv))), s.float(8.0)),
        s.float(0.0),
        s.float(1.0),
    )
    var om_ef = s.fsub(s.float(1.0), edge_f)
    s.begin_if(use_scene_copy)
    s.store(refl_r, s.fma(s.load_float(b_post, r_off), edge_f, s.fmul(s.load_f(refl_r), om_ef)))
    s.store(refl_g, s.fma(s.load_float(b_post, s.iadd(r_off, s.uint(1))), edge_f, s.fmul(s.load_f(refl_g), om_ef)))
    s.store(refl_b, s.fma(s.load_float(b_post, s.iadd(r_off, s.uint(2))), edge_f, s.fmul(s.load_f(refl_b), om_ef)))
    s.begin_else()
    s.store(refl_r, s.fma(s.load_float(b_hdr, r_off), edge_f, s.fmul(s.load_f(refl_r), om_ef)))
    s.store(refl_g, s.fma(s.load_float(b_hdr, s.iadd(r_off, s.uint(1))), edge_f, s.fmul(s.load_f(refl_g), om_ef)))
    s.store(refl_b, s.fma(s.load_float(b_hdr, s.iadd(r_off, s.uint(2))), edge_f, s.fmul(s.load_f(refl_b), om_ef)))
    s.end_if()
    s.store(ssr_hit, s.uint(1))
    s.end_if()
    s.end_if()
    s.end_if()
    s.end_if()
    s.store(ssr_k, s.iadd(sk, s.uint(1)))
    s.end_loop()

    # Schlick Fresnel dielectric water blend (`F0 = 0.02`, `cos_v = clamp(-dot(rd, N_p), 0, 1)`)
    var om_v = s.nclamp(s.fadd(s.float(1.0), ray_ndot), s.float(0.0), s.float(1.0))
    var om2_v = s.fmul(om_v, om_v)
    var fres = s.fma(s.float(0.98), s.fmul(s.fmul(om2_v, om2_v), om_v), s.float(0.02))
    var om_fres = s.fsub(s.float(1.0), fres)
    s.store_float(b_hdr, hb, s.fma(s.load_f(refl_r), fres, s.fmul(refr_r, om_fres)))
    s.store_float(b_hdr, s.iadd(hb, s.uint(1)), s.fma(s.load_f(refl_g), fres, s.fmul(refr_g, om_fres)))
    s.store_float(b_hdr, s.iadd(hb, s.uint(2)), s.fma(s.load_f(refl_b), fres, s.fmul(refr_b, om_fres)))
    s.store_float(b_hdr, s.iadd(hb, s.uint(3)), t_hit)

    # Static water-surface motion vectors via `prev_view_proj` (`b_globals[16..31]`) for artifact-free TSR4
    var pclip = emit_mat4_mul_point(s, b_globals, s.uint(16), hx, hy, hz)
    var inv_pw = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), pclip[3]))
    var prev_u = s.fma(s.fmul(pclip[0], inv_pw), s.float(0.5), s.float(0.5))
    var prev_v = s.fma(s.fneg(s.fmul(pclip[1], inv_pw)), s.float(0.5), s.float(0.5))
    s.store_float(b_hdr, s.iadd(hb, s.uint(4)), s.fsub(u0, prev_u))
    s.store_float(b_hdr, s.iadd(hb, s.uint(5)), s.fsub(v0, prev_v))
    s.end_if()
    s.end_if()
    s.end_if()
    return s.finish()
