"""Optical RT Spectral Dispersion & Photon-Guided Water/Glass Caustics (`flint.render.aaa_caustics_rt`).

Pure-Mojo `ShaderDsl` Vulkan 1.3 compute pipeline delivering real-time RGB spectral caustics
from refracting water waves and `SPV_KHR_ray_query` glass occluders (`AAA_RT_MASK_GLASS`):
  1. `caustics_photon_splat_shader(enable_ray_query)`: traces a camera-centered sun-aligned
     photon grid through the refracting water wave field (and hardware RT `AAA_RT_MASK_GLASS`
     refractors when `enable_ray_query=True`) with 3-wavelength Cauchy RGB dispersion
     (650 nm / 532 nm / 460 nm), computing wave-curvature Jacobian focusing and depositing
     focused RGB irradiance into a `GpuBufferLayout`-managed Caustic Map in `BIND_AAA_HISTORY`.
  2. `caustics_blur_shader()`: separable 5-tap Gaussian filter (horizontal / vertical) producing
     smooth, crisp optical caustic filaments at low sample counts.
  3. `caustics_composite_shader()`: reconstructs world position & signed octahedral normal
     from `BIND_AAA_HDR_OUT`, bilinearly samples the Caustic Map, and adds prismatic spectral
     caustics onto illuminated receiving surfaces (seabeds, stained-glass floors, walls).
"""

from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from std.utils import StaticTuple
from flint.core.math import Vec3
from flint.render.spirv import MODEL_GL_COMPUTE
from flint.render.shader_dsl import (
    GpuBool,
    GpuF32,
    GpuU32,
    GpuVec3,
    ShaderDsl,
    abs_f,
    clamp_f,
    cos_f,
    dot,
    floor_f,
    max_f,
    min_f,
    normalize,
    select_f,
    select_u,
    sin_f,
    sqrt_f,
)
from flint.render.aaa_visbuffer import (
    AAA_INSTANCE_WORDS,
    AAA_PUSH_WORDS,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_INDICES,
    BIND_AAA_INSTANCES,
    BIND_AAA_TLAS,
    BIND_AAA_VERTICES,
    BIND_AAA_VSM_TABLE,
    BIND_AAA_VSM_TEX,
    emit_camera_ray,
    emit_mat4_mul_dir,
    emit_vec3_dot,
    emit_vec3_normalize,
)
from flint.render.aaa_raytracing import (
    AAA_RT_MASK_GLASS,
    RAY_FLAG_OPAQUE_KHR,
)
from flint.render.aaa_sky_atmosphere import emit_oct_decode_normal_spv
from flint.render.aaa_vsm import emit_vsm_pcss_shadow

# ---------------------------------------------------------------------------
# Configuration & Layout Constants (`BIND_AAA_GLOBALS[3024..3031]`)
# ---------------------------------------------------------------------------

comptime CAUSTICS_DEFAULT_DIM: Int = 128
comptime AAA_GLOBALS_CAUSTICS_WORD: Int = 3024  # +0: origin_x, +1: origin_z, +2: inv_extent, +3: intensity, +4: dispersion, +5: water_y, +6: map_off, +7: map_dim


@fieldwise_init
struct CausticsRtConfig(Copyable, ImplicitlyCopyable, Movable):
    """Configuration for optical RT spectral dispersion & water/glass caustics."""

    var map_dim: Int
    var world_extent_m: Float32
    var intensity: Float32
    var dispersion: Float32
    var water_y: Float32
    var glass_ior: Float32
    var wave_freq: Float32
    var wave_amp: Float32

    def __init__(out self):
        self.map_dim = CAUSTICS_DEFAULT_DIM
        self.world_extent_m = Float32(28.0)
        self.intensity = Float32(1.45)
        self.dispersion = Float32(0.055)
        self.water_y = Float32(1.6)
        self.glass_ior = Float32(1.45)
        self.wave_freq = Float32(1.35)
        self.wave_amp = Float32(0.18)


def caustics_rt_history_words(map_dim: Int) -> Int:
    """Words reserved in `BIND_AAA_HISTORY` for ping + pong RGBA32F caustic maps (`2 * dim * dim * 4`)."""
    var d = max(16, map_dim)
    return d * d * 4 * 2


# ---------------------------------------------------------------------------
# Pure-Mojo `ShaderDsl` Compute Shaders
# ---------------------------------------------------------------------------

def _emit_snell_refract_dsl(
    mut dsl: ShaderDsl,
    inc: GpuVec3,
    nrm: GpuVec3,
    eta: GpuF32,
) -> GpuVec3:
    """Exact Snell refraction direction `refract(inc, nrm, eta)` in `ShaderDsl`."""
    var cosi = clamp_f(-dot(inc, nrm), Float32(-1.0), Float32(1.0))
    var k = dsl.f32(1.0) - eta * eta * (dsl.f32(1.0) - cosi * cosi)
    var valid = k.gt(Float32(0.0))
    var sqrt_k = sqrt_f(max_f(k, Float32(1.0e-5)))
    var c = eta * cosi - sqrt_k
    var rx = select_f(valid, inc.x() * eta + nrm.x() * c, inc.x())
    var ry = select_f(valid, inc.y() * eta + nrm.y() * c, inc.y())
    var rz = select_f(valid, inc.z() * eta + nrm.z() * c, inc.z())
    return normalize(GpuVec3(rx, ry, rz))


def _emit_water_wave_slope_dsl(
    mut dsl: ShaderDsl,
    wx: GpuF32,
    wz: GpuF32,
    t_sec: GpuF32,
    freq: GpuF32,
    amp: GpuF32,
) -> Tuple[GpuF32, GpuF32, GpuF32]:
    """Multi-octave Gerstner-like wave slopes `(dh_dx, dh_dz, laplacian)` for optical focusing."""
    var p1 = wx * freq + wz * (freq * dsl.f32(0.62)) + t_sec * dsl.f32(1.9)
    var p2 = wx * (freq * dsl.f32(-1.35)) + wz * (freq * dsl.f32(1.18)) - t_sec * dsl.f32(2.4)
    var p3 = wx * (freq * dsl.f32(0.55)) - wz * (freq * dsl.f32(1.85)) + t_sec * dsl.f32(1.3)

    var c1 = cos_f(p1)
    var c2 = cos_f(p2)
    var c3 = cos_f(p3)
    var s1 = sin_f(p1)
    var s2 = sin_f(p2)
    var s3 = sin_f(p3)

    var dh_dx = amp * (c1 * freq + c2 * (freq * dsl.f32(-0.85)) + c3 * (freq * dsl.f32(0.35)))
    var dh_dz = amp * (c1 * (freq * dsl.f32(0.62)) + c2 * (freq * dsl.f32(0.75)) + c3 * (freq * dsl.f32(-1.05)))
    # Second derivative (curvature) focuses parallel sun rays into bright caustic filaments!
    var lap = -amp * freq * freq * (
        s1 * dsl.f32(1.38) + s2 * dsl.f32(1.95) + s3 * dsl.f32(2.10)
    )
    return (dh_dx, dh_dz, lap)


def caustics_photon_splat_shader(enable_ray_query: Bool = False) -> List[UInt32]:
    """Pure-Mojo `ShaderDsl` compute shader (`group=8x8`) generating a camera-centered
    optical RGB spectral dispersion Caustic Map in `BIND_AAA_HISTORY`.

    Evaluates 3-wavelength Cauchy dispersion (650/532/460 nm) through refracting water waves
    and (when `enable_ray_query=True`) hardware `SPV_KHR_ray_query` against `AAA_RT_MASK_GLASS`
    refractors in `BIND_AAA_TLAS`.

    Push[0]=dim, Push[1]=dst_off (in `BIND_AAA_HISTORY`), Push[2]=origin_x_f32,
    Push[3]=origin_z_f32, Push[4]=extent_m_f32, Push[5]=time_sec_f32,
    Push[6]=dispersion_f32, Push[7]=intensity_f32, Push[8]=water_y_f32,
    Push[9]=glass_ior_f32, Push[10]=wave_freq_f32, Push[11]=wave_amp_f32.
    """
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_ray_query=enable_ray_query,
         ir_only=False,
    )
    var b_globals = dsl.buffer(BIND_AAA_GLOBALS)
    var b_hist = dsl.buffer(BIND_AAA_HISTORY)
    var b_verts: UInt32 = 0
    var b_indices: UInt32 = 0
    var b_instances: UInt32 = 0
    var tlas_var: UInt32 = 0
    if enable_ray_query:
        var mr = dsl.raw_module()
        b_verts = mr[].buffer(BIND_AAA_VERTICES)
        b_indices = mr[].buffer(BIND_AAA_INDICES)
        b_instances = mr[].buffer(BIND_AAA_INSTANCES)
        tlas_var = mr[].acceleration_structure(BIND_AAA_TLAS)

    var dim = dsl.push_u32(0)
    var dst_off = dsl.push_u32(1)
    var origin_x = dsl.push_f32(2)
    var origin_z = dsl.push_f32(3)
    var extent_m = max_f(dsl.push_f32(4), Float32(2.0))
    var t_sec = dsl.push_f32(5)
    var dispersion = clamp_f(dsl.push_f32(6), Float32(0.0), Float32(0.25))
    var intensity = max_f(dsl.push_f32(7), Float32(0.0))
    var water_y = dsl.push_f32(8)
    var base_ior = clamp_f(dsl.push_f32(9), Float32(1.05), Float32(2.2))
    var wave_freq = max_f(dsl.push_f32(10), Float32(0.1))
    var wave_amp = max_f(dsl.push_f32(11), Float32(0.01))

    var gx = dsl.global_id_x()
    var gy = dsl.global_id_y()
    dsl.return_if(gx.ge(dim) | gy.ge(dim))

    var u = (gx.to_f32() + dsl.f32(0.5)) / dim.to_f32()
    var v = (gy.to_f32() + dsl.f32(0.5)) / dim.to_f32()
    var wx = origin_x + u * extent_m
    var wz = origin_z + v * extent_m

    var sun_dir = normalize(
        GpuVec3(
            b_globals.load_f32(dsl.u32(48)),
            max_f(b_globals.load_f32(dsl.u32(49)), Float32(0.15)),
            b_globals.load_f32(dsl.u32(50)),
        )
    )
    var inc = GpuVec3(-sun_dir.x(), -sun_dir.y(), -sun_dir.z())
    var inc_x_v = dsl.var_f32(inc.x())
    var inc_y_v = dsl.var_f32(inc.y())
    var inc_z_v = dsl.var_f32(inc.z())

    # Optional hardware SPV_KHR_ray_query through glass TLAS (`AAA_RT_MASK_GLASS`) with real glass-normal refraction
    var glass_boost = dsl.var_f32_const(1.0)
    var glass_disp_extra = dsl.var_f32_const(0.0)
    if enable_ray_query:
        var m = dsl.raw_module()
        var rq = m[].ray_query_var()
        var ray_orig = m[].vec3(wx.id, (water_y + dsl.f32(8.0)).id, wz.id)
        var ray_dir = m[].vec3(inc.x().id, inc.y().id, inc.z().id)
        m[].ray_query_init(
            rq,
            tlas_var,
            m[].uint(RAY_FLAG_OPAQUE_KHR),
            m[].uint(AAA_RT_MASK_GLASS),
            ray_orig,
            m[].float(0.01),
            ray_dir,
            m[].float(64.0),
        )
        dsl.begin_loop()
        var cont = GpuBool(dsl.mod_addr, m[].ray_query_proceed(rq))
        dsl.break_if(~cont)
        dsl.end_loop()
        var ctype = GpuU32(dsl.mod_addr, m[].ray_query_committed_type(rq))
        var hit_glass = ctype.ne(UInt32(0))
        dsl.if_then(hit_glass)
        var hit_t = GpuF32(dsl.mod_addr, m[].ray_query_committed_t(rq))
        # Fetch hit glass triangle's barycentric world-space normal and Snell-refract the photon ray through it!
        var h_inst = m[].ray_query_committed_instance_id(rq)
        var h_prim = m[].ray_query_committed_prim_index(rq)
        var h_bary = m[].ray_query_committed_barycentrics(rq)
        var hb1 = m[].extract_f(h_bary, 0)
        var hb2 = m[].extract_f(h_bary, 1)
        var hb0 = m[].fsub(m[].fsub(m[].float(1.0), hb1), hb2)
        var h_ibase = m[].imul(h_inst, m[].uint(UInt32(AAA_INSTANCE_WORDS)))
        var h_ioff = m[].iadd(m[].load_word(b_instances, m[].iadd(h_ibase, m[].uint(38))), m[].imul(h_prim, m[].uint(3)))
        var hv0 = m[].imul(m[].load_word(b_indices, h_ioff), m[].uint(12))
        var hv1 = m[].imul(m[].load_word(b_indices, m[].iadd(h_ioff, m[].uint(1))), m[].uint(12))
        var hv2 = m[].imul(m[].load_word(b_indices, m[].iadd(h_ioff, m[].uint(2))), m[].uint(12))
        var hlx = m[].fma(m[].load_float(b_verts, m[].iadd(hv0, m[].uint(3))), hb0, m[].fma(m[].load_float(b_verts, m[].iadd(hv1, m[].uint(3))), hb1, m[].fmul(m[].load_float(b_verts, m[].iadd(hv2, m[].uint(3))), hb2)))
        var hly = m[].fma(m[].load_float(b_verts, m[].iadd(hv0, m[].uint(4))), hb0, m[].fma(m[].load_float(b_verts, m[].iadd(hv1, m[].uint(4))), hb1, m[].fmul(m[].load_float(b_verts, m[].iadd(hv2, m[].uint(4))), hb2)))
        var hlz = m[].fma(m[].load_float(b_verts, m[].iadd(hv0, m[].uint(5))), hb0, m[].fma(m[].load_float(b_verts, m[].iadd(hv1, m[].uint(5))), hb1, m[].fmul(m[].load_float(b_verts, m[].iadd(hv2, m[].uint(5))), hb2)))
        var hn_raw = emit_mat4_mul_dir(m[], b_instances, h_ibase, hlx, hly, hlz)
        var hn = emit_vec3_normalize(m[], hn_raw[0], hn_raw[1], hn_raw[2])
        # Orient glass normal to oppose incoming photon ray (`dot(gn, inc) <= 0`)
        var hdot = emit_vec3_dot(m[], hn[0], hn[1], hn[2], inc.x().id, inc.y().id, inc.z().id)
        var hflip = m[].select_f(m[].fgt(hdot, m[].float(0.0)), m[].float(-1.0), m[].float(1.0))
        var gn = GpuVec3(
            GpuF32(dsl.mod_addr, m[].fmul(hn[0], hflip)),
            GpuF32(dsl.mod_addr, m[].fmul(hn[1], hflip)),
            GpuF32(dsl.mod_addr, m[].fmul(hn[2], hflip)),
        )
        var g_ref = _emit_snell_refract_dsl(dsl, inc, gn, dsl.f32(1.0) / base_ior)
        inc_x_v.set(g_ref.x())
        inc_y_v.set(g_ref.y())
        inc_z_v.set(g_ref.z())
        # Convergent glass prism boosts chromatic dispersion & spectral caustic intensity
        var prism_focus = clamp_f(dsl.f32(1.0) + dsl.f32(1.35) / (dsl.f32(1.0) + hit_t * dsl.f32(0.15)), Float32(1.0), Float32(2.6))
        glass_boost.set(prism_focus)
        glass_disp_extra.set(dsl.f32(0.045))
        dsl.end_if()

    var eff_inc = GpuVec3(inc_x_v.get(), inc_y_v.get(), inc_z_v.get())
    var eff_disp = dispersion + glass_disp_extra.get()
    # Evaluate 3 Cauchy dispersion wavelengths: Red (650nm), Green (532nm), Blue (460nm)
    var ior_r = max_f(base_ior - eff_disp, Float32(1.02))
    var ior_g = base_ior
    var ior_b = base_ior + eff_disp

    var depth_drop = max_f(water_y, Float32(0.6))
    var sl0 = _emit_water_wave_slope_dsl(dsl, wx, wz, t_sec, wave_freq, wave_amp)
    var n0 = normalize(GpuVec3(-sl0[0], dsl.f32(1.0), -sl0[1]))

    var ref_r = _emit_snell_refract_dsl(dsl, eff_inc, n0, dsl.f32(1.0) / ior_r)
    var ref_g = _emit_snell_refract_dsl(dsl, eff_inc, n0, dsl.f32(1.0) / ior_g)
    var ref_b = _emit_snell_refract_dsl(dsl, eff_inc, n0, dsl.f32(1.0) / ior_b)

    # Project refracted rays along depth_drop and measure inverse Jacobian focusing per channel!
    var tr = depth_drop / max_f(abs_f(ref_r.y()), Float32(0.25))
    var tg = depth_drop / max_f(abs_f(ref_g.y()), Float32(0.25))
    var tb = depth_drop / max_f(abs_f(ref_b.y()), Float32(0.25))

    var sl_r = _emit_water_wave_slope_dsl(dsl, wx + ref_r.x() * tr, wz + ref_r.z() * tr, t_sec, wave_freq, wave_amp)
    var sl_g = _emit_water_wave_slope_dsl(dsl, wx + ref_g.x() * tg, wz + ref_g.z() * tg, t_sec, wave_freq, wave_amp)
    var sl_b = _emit_water_wave_slope_dsl(dsl, wx + ref_b.x() * tb, wz + ref_b.z() * tb, t_sec, wave_freq, wave_amp)

    # Jacobian determinant `det_J = max(0.18, 1.0 - focus_k * laplacian)` -> caustic energy ~ `1 / det_J`
    var foc_scale = dsl.f32(0.32) * depth_drop
    var cr_raw = max_f(dsl.f32(1.0) / max_f(dsl.f32(1.0) - foc_scale * sl_r[2], Float32(0.18)) - dsl.f32(0.82), Float32(0.0))
    var cg_raw = max_f(dsl.f32(1.0) / max_f(dsl.f32(1.0) - foc_scale * sl_g[2], Float32(0.18)) - dsl.f32(0.82), Float32(0.0))
    var cb_raw = max_f(dsl.f32(1.0) / max_f(dsl.f32(1.0) - foc_scale * sl_b[2], Float32(0.18)) - dsl.f32(0.82), Float32(0.0))

    var scale = intensity * glass_boost.get() * dsl.f32(0.45)
    var sun_r = b_globals.load_f32(dsl.u32(52))
    var sun_g = b_globals.load_f32(dsl.u32(53))
    var sun_b = b_globals.load_f32(dsl.u32(54))

    var out_r = clamp_f(cr_raw * cr_raw * scale * sun_r, Float32(0.0), Float32(8.0))
    var out_g = clamp_f(cg_raw * cg_raw * scale * sun_g, Float32(0.0), Float32(8.0))
    var out_b = clamp_f(cb_raw * cb_raw * scale * sun_b, Float32(0.0), Float32(8.0))

    # Fixed-point 12-bit (`* 4096`) `OpAtomicIAdd` photon splatting along refracted R/G/B exit rays!
    var inv_ext = dsl.f32(1.0) / max_f(extent_m, Float32(1e-3))
    var fdim = dim.to_f32()
    var max_idx = dim - UInt32(1)
    var zero_f = dsl.f32(0.0)
    var max_fdim = fdim - dsl.f32(1.0)
    var fx_r = clamp_f((wx + ref_r.x() * tr - origin_x) * inv_ext * fdim, zero_f, max_fdim)
    var fz_r = clamp_f((wz + ref_r.z() * tr - origin_z) * inv_ext * fdim, zero_f, max_fdim)
    var fx_g = clamp_f((wx + ref_g.x() * tg - origin_x) * inv_ext * fdim, zero_f, max_fdim)
    var fz_g = clamp_f((wz + ref_g.z() * tg - origin_z) * inv_ext * fdim, zero_f, max_fdim)
    var fx_b = clamp_f((wx + ref_b.x() * tb - origin_x) * inv_ext * fdim, zero_f, max_fdim)
    var fz_b = clamp_f((wz + ref_b.z() * tb - origin_z) * inv_ext * fdim, zero_f, max_fdim)

    var sx_r_raw = fx_r.saturate_u32()
    var sy_r_raw = fz_r.saturate_u32()
    var sx_g_raw = fx_g.saturate_u32()
    var sy_g_raw = fz_g.saturate_u32()
    var sx_b_raw = fx_b.saturate_u32()
    var sy_b_raw = fz_b.saturate_u32()
    var sx_r = select_u(sx_r_raw.lt(dim), sx_r_raw, max_idx)
    var sy_r = select_u(sy_r_raw.lt(dim), sy_r_raw, max_idx)
    var sx_g = select_u(sx_g_raw.lt(dim), sx_g_raw, max_idx)
    var sy_g = select_u(sy_g_raw.lt(dim), sy_g_raw, max_idx)
    var sx_b = select_u(sx_b_raw.lt(dim), sx_b_raw, max_idx)
    var sy_b = select_u(sy_b_raw.lt(dim), sy_b_raw, max_idx)

    var fp_scale = dsl.f32(4096.0)
    var q_r = (out_r * fp_scale).saturate_u32()
    var q_g = (out_g * fp_scale).saturate_u32()
    var q_b = (out_b * fp_scale).saturate_u32()
    var q_a = (glass_boost.get() * fp_scale).saturate_u32()

    var base_r = dst_off + (sy_r * dim + sx_r) * UInt32(4)
    var base_g = dst_off + (sy_g * dim + sx_g) * UInt32(4)
    var base_b = dst_off + (sy_b * dim + sx_b) * UInt32(4)
    _ = b_hist.atomic_add(base_r + UInt32(0), q_r)
    _ = b_hist.atomic_add(base_g + UInt32(1), q_g)
    _ = b_hist.atomic_add(base_b + UInt32(2), q_b)
    _ = b_hist.atomic_add(base_g + UInt32(3), q_a)

    return dsl.finish()


def caustics_blur_shader() -> List[UInt32]:
    """Pure-Mojo `ShaderDsl` separable 5-tap Gaussian filter (`group=8x8`) for the Caustic Map.

    Push[0]=dim, Push[1]=src_off, Push[2]=dst_off, Push[3]=axis (0=horiz, 1=vert).
    """
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hist = dsl.buffer(BIND_AAA_HISTORY)
    var dim = dsl.push_u32(0)
    var src_off = dsl.push_u32(1)
    var dst_off = dsl.push_u32(2)
    var axis = dsl.push_u32(3)

    var gx = dsl.global_id_x()
    var gy = dsl.global_id_y()
    dsl.return_if(gx.ge(dim) | gy.ge(dim))

    var is_v = axis.ne(UInt32(0))
    var max_i = dim - UInt32(1)
    var acc_r = dsl.var_f32_const(0.0)
    var acc_g = dsl.var_f32_const(0.0)
    var acc_b = dsl.var_f32_const(0.0)

    # 5-tap weights: [0.0625, 0.25, 0.375, 0.25, 0.0625]
    var weights = StaticTuple[Float32, 5](0.0625, 0.25, 0.375, 0.25, 0.0625)
    for k in range(5):
        var delta = k - 2
        var sx_h: GpuU32
        var sy_v: GpuU32
        if delta < 0:
            var ud = UInt32(-delta)
            sx_h = select_u(gx.ge(ud), gx - ud, dsl.u32(0))
            sy_v = select_u(gy.ge(ud), gy - ud, dsl.u32(0))
        elif delta > 0:
            var ud = UInt32(delta)
            var tx = gx + ud
            var ty = gy + ud
            sx_h = select_u(tx.lt(dim), tx, max_i)
            sy_v = select_u(ty.lt(dim), ty, max_i)
        else:
            sx_h = gx
            sy_v = gy
        var sx = select_u(is_v, gx, sx_h)
        var sy = select_u(is_v, sy_v, gy)
        var sb = src_off + (sy * dim + sx) * UInt32(4)
        var w = dsl.f32(weights[k])
        # Horizontal pass (`axis == 0`) decodes 12-bit fixed-point atomic splat words -> linear Float32!
        var inv_fp = dsl.f32(1.0 / 4096.0)
        var sr_v = select_f(is_v, b_hist.load_f32(sb + UInt32(0)), b_hist.load_u32(sb + UInt32(0)).to_f32() * inv_fp)
        var sg_v = select_f(is_v, b_hist.load_f32(sb + UInt32(1)), b_hist.load_u32(sb + UInt32(1)).to_f32() * inv_fp)
        var sb_v = select_f(is_v, b_hist.load_f32(sb + UInt32(2)), b_hist.load_u32(sb + UInt32(2)).to_f32() * inv_fp)
        acc_r.set(acc_r.get() + sr_v * w)
        acc_g.set(acc_g.get() + sg_v * w)
        acc_b.set(acc_b.get() + sb_v * w)

    var db = dst_off + (gy * dim + gx) * UInt32(4)
    b_hist.store_f32(db + UInt32(0), min_f(acc_r.get(), Float32(8.0)))
    b_hist.store_f32(db + UInt32(1), min_f(acc_g.get(), Float32(8.0)))
    b_hist.store_f32(db + UInt32(2), min_f(acc_b.get(), Float32(8.0)))
    var c_sb = src_off + (gy * dim + gx) * UInt32(4) + UInt32(3)
    var sa_v = select_f(is_v, b_hist.load_f32(c_sb), b_hist.load_u32(c_sb).to_f32() * dsl.f32(1.0 / 4096.0))
    b_hist.store_f32(db + UInt32(3), sa_v)

    return dsl.finish()


def caustics_composite_shader() -> List[UInt32]:
    """Pure-Mojo `ShaderDsl` compute shader (`group=8x8`) compositing the RGB Caustic Map
    onto world-space surfaces in `BIND_AAA_HDR_OUT` using reconstructed position & octahedral normal.

    Push[0]=render_w, Push[1]=render_h, Push[2]=map_off, Push[3]=map_dim,
    Push[4]=origin_x_f32, Push[5]=origin_z_f32, Push[6]=inv_extent_f32, Push[7]=water_y_f32.
    """
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS, ir_only=False)
    var b_globals = dsl.buffer(BIND_AAA_GLOBALS)
    var b_hdr = dsl.buffer(BIND_AAA_HDR_OUT)
    var b_hist = dsl.buffer(BIND_AAA_HISTORY)
    var b_vsm = dsl.raw_module()[].buffer(BIND_AAA_VSM_TABLE)
    var vsm_samp = dsl.raw_module()[].sampled_image_2d(BIND_AAA_VSM_TEX)

    var w = dsl.push_u32(0)
    var h = dsl.push_u32(1)
    var map_off = dsl.push_u32(2)
    var map_dim = dsl.push_u32(3)
    var origin_x = dsl.push_f32(4)
    var origin_z = dsl.push_f32(5)
    var inv_extent = dsl.push_f32(6)
    var water_y = dsl.push_f32(7)

    var gx = dsl.global_id_x()
    var gy = dsl.global_id_y()
    dsl.return_if(gx.ge(w) | gy.ge(h))

    var pix = gy * w + gx
    var hb = pix * UInt32(8)
    var z_lin = b_hdr.load_f32(hb + UInt32(3))
    dsl.return_if(z_lin.le(Float32(0.001)) | z_lin.gt(Float32(5000.0)))

    var m = dsl.raw_module()
    var ndc_x = ((gx.to_f32() + dsl.f32(0.5)) / w.to_f32()) * dsl.f32(2.0) - dsl.f32(1.0)
    var ndc_y = dsl.f32(1.0) - ((gy.to_f32() + dsl.f32(0.5)) / h.to_f32()) * dsl.f32(2.0)
    var cam_ray = emit_camera_ray(m[], b_globals.buf_id, ndc_x.id, ndc_y.id)
    var ro = GpuVec3(
        GpuF32(dsl.mod_addr, cam_ray.origin[0]),
        GpuF32(dsl.mod_addr, cam_ray.origin[1]),
        GpuF32(dsl.mod_addr, cam_ray.origin[2]),
    )
    var rd = GpuVec3(
        GpuF32(dsl.mod_addr, cam_ray.direction[0]),
        GpuF32(dsl.mod_addr, cam_ray.direction[1]),
        GpuF32(dsl.mod_addr, cam_ray.direction[2]),
    )
    var wp = ro + rd * z_lin

    var oct_x = b_hdr.load_f32(hb + UInt32(6))
    var oct_y = b_hdr.load_f32(hb + UInt32(7))
    var dec_n = emit_oct_decode_normal_spv(m[], oct_x.id, oct_y.id)
    var ny = GpuF32(dsl.mod_addr, dec_n[1])

    # Project world XZ into camera-centered Caustic Map
    var u = (wp.x() - origin_x) * inv_extent
    var v = (wp.z() - origin_z) * inv_extent
    var in_bounds = u.gt(Float32(0.0)) & u.lt(Float32(1.0)) & v.gt(Float32(0.0)) & v.lt(Float32(1.0))
    var below_water = wp.y().lt(water_y + dsl.f32(2.0))
    var up_weight = clamp_f(ny * dsl.f32(0.85) + dsl.f32(0.25), Float32(0.0), Float32(1.0))

    dsl.if_then(in_bounds & below_water & up_weight.gt(Float32(0.01)))
    var df = (map_dim - UInt32(1)).to_f32()
    var fx = clamp_f(u * df, Float32(0.0), Float32(4095.0))
    var fy = clamp_f(v * df, Float32(0.0), Float32(4095.0))
    var x0 = GpuU32(dsl.mod_addr, m[].uint_from_float(floor_f(fx).id))
    var y0 = GpuU32(dsl.mod_addr, m[].uint_from_float(floor_f(fy).id))
    var max_i = map_dim - UInt32(1)
    var x1 = select_u(x0.lt(max_i), x0 + UInt32(1), max_i)
    var y1 = select_u(y0.lt(max_i), y0 + UInt32(1), max_i)
    var tx = fx - x0.to_f32()
    var ty = fy - y0.to_f32()

    var b00 = map_off + (y0 * map_dim + x0) * UInt32(4)
    var b10 = map_off + (y0 * map_dim + x1) * UInt32(4)
    var b01 = map_off + (y1 * map_dim + x0) * UInt32(4)
    var b11 = map_off + (y1 * map_dim + x1) * UInt32(4)

    var w00 = (dsl.f32(1.0) - tx) * (dsl.f32(1.0) - ty)
    var w10 = tx * (dsl.f32(1.0) - ty)
    var w01 = (dsl.f32(1.0) - tx) * ty
    var w11 = tx * ty

    var cr = (
        b_hist.load_f32(b00 + UInt32(0)) * w00
        + b_hist.load_f32(b10 + UInt32(0)) * w10
        + b_hist.load_f32(b01 + UInt32(0)) * w01
        + b_hist.load_f32(b11 + UInt32(0)) * w11
    )
    var cg = (
        b_hist.load_f32(b00 + UInt32(1)) * w00
        + b_hist.load_f32(b10 + UInt32(1)) * w10
        + b_hist.load_f32(b01 + UInt32(1)) * w01
        + b_hist.load_f32(b11 + UInt32(1)) * w11
    )
    var cb = (
        b_hist.load_f32(b00 + UInt32(2)) * w00
        + b_hist.load_f32(b10 + UInt32(2)) * w10
        + b_hist.load_f32(b01 + UInt32(2)) * w01
        + b_hist.load_f32(b11 + UInt32(2)) * w11
    )

    # Edge fade near clipmap boundary + VSM sun visibility gating (prevents caustics in deep shadows)
    var ex = min_f(u, dsl.f32(1.0) - u)
    var ez = min_f(v, dsl.f32(1.0) - v)
    var edge_fade = clamp_f(min_f(ex, ez) * dsl.f32(8.0), Float32(0.0), Float32(1.0))
    var sun_vis = GpuF32(
        dsl.mod_addr,
        emit_vsm_pcss_shadow(
            m[],
            b_globals.buf_id,
            b_vsm,
            vsm_samp,
            wp.x().id,
            wp.y().id,
            wp.z().id,
            dec_n[0],
            dec_n[1],
            dec_n[2],
            m[].float(0.004),
        ),
    )
    var gain = up_weight * edge_fade * clamp_f(sun_vis, Float32(0.0), Float32(1.0))

    b_hdr.store_f32(hb + UInt32(0), b_hdr.load_f32(hb + UInt32(0)) + cr * gain)
    b_hdr.store_f32(hb + UInt32(1), b_hdr.load_f32(hb + UInt32(1)) + cg * gain)
    b_hdr.store_f32(hb + UInt32(2), b_hdr.load_f32(hb + UInt32(2)) + cb * gain)
    dsl.end_if()

    return dsl.finish()
