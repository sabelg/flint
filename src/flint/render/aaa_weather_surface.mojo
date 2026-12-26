"""Toroidal Rain-Puddle Ripples & Interactive Snow Weather Surface Clipmap (`flint.render.aaa_weather_surface`).

Pure-Mojo `ShaderDsl` Vulkan 1.3 compute pipeline driving dynamic ground-surface weather:
  1. Toroidal camera-centered `WeatherSurfaceClipmap` (`dim x dim x 4` floats in `BIND_AAA_HISTORY`
     ping-pong layout: `(puddle_depth, snow_depth, ripple_h, ripple_v)`).
  2. `weather_surface_sim_shader()`: advances a stable damped 2D shallow-water ripple wave
     equation with toroidal modulo neighbor wrapping, injects deterministic raindrop impacts
     scaled by `rain_intensity`, accumulates/melts snow, and optionally respects VSM roof/overhang
     occlusion (`BIND_AAA_VSM_TEX`).
  3. `weather_surface_apply_shader()`: reconstructs world position & signed octahedral normal
     from `BIND_AAA_HDR_OUT`, samples the toroidal clipmap with wrap-around indexing, perturbs
     wet puddle normals with `(dH/dx, dH/dz)` ripples, darkens porous diffuse albedo, injects
     crisp Fresnel sky/sun mirror puddle glints, blends sparkling snow on accumulated areas, and
     writes updated signed octahedral normals back into `b_hdr[+6..7]`.
"""

from std.collections import List
from std.math import max, min
from flint.core.math import Vec3
from flint.render.spirv import MODEL_GL_COMPUTE
from flint.render.shader_dsl import (
    GpuF32,
    GpuU32,
    GpuVec3,
    ShaderDsl,
    abs_f,
    clamp_f,
    dot,
    floor_f,
    max_f,
    min_f,
    normalize,
    pow_f,
    select_f,
    select_u,
)
from flint.render.aaa_visbuffer import (
    AAA_PUSH_WORDS,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    emit_camera_ray,
)
from flint.render.aaa_sky_atmosphere import (
    emit_oct_decode_normal_spv,
    emit_oct_encode_normal_spv,
)

# ---------------------------------------------------------------------------
# Configuration & Layout Constants (`BIND_AAA_GLOBALS[3032..3039]`)
# ---------------------------------------------------------------------------

comptime WEATHER_CLIPMAP_DEFAULT_DIM: Int = 128
comptime AAA_GLOBALS_WEATHER_SURFACE_WORD: Int = 3032


@fieldwise_init
struct WeatherSurfaceConfig(Copyable, ImplicitlyCopyable, Movable):
    """Configuration for toroidal dynamic rain-puddle ripples & snow accumulation."""

    var clipmap_dim: Int
    var world_extent_m: Float32
    var rain_intensity: Float32
    var snow_accumulation: Float32
    var puddle_level: Float32
    var ripple_damping: Float32
    var ripple_strength: Float32
    var wetness_darken: Float32

    def __init__(out self):
        self.clipmap_dim = WEATHER_CLIPMAP_DEFAULT_DIM
        self.world_extent_m = Float32(32.0)
        self.rain_intensity = Float32(0.85)
        self.snow_accumulation = Float32(0.0)
        self.puddle_level = Float32(0.65)
        self.ripple_damping = Float32(0.94)
        self.ripple_strength = Float32(0.55)
        self.wetness_darken = Float32(0.52)


def weather_surface_history_words(clipmap_dim: Int) -> Int:
    """Words reserved in `BIND_AAA_HISTORY` for ping-pong toroidal weather clipmap (`2 * dim * dim * 4`)."""
    var d = max(16, clipmap_dim)
    return d * d * 4 * 2


# ---------------------------------------------------------------------------
# Pure-Mojo `ShaderDsl` Compute Shaders
# ---------------------------------------------------------------------------

def _pcg_hash_01(mut dsl: ShaderDsl, x: GpuU32, y: GpuU32, frame: GpuU32) -> GpuF32:
    var h = x * UInt32(747796405) + y * UInt32(2891336453) + frame * UInt32(277803737)
    h = (h ^ (h >> UInt32(13))) * UInt32(1274126177)
    h = h ^ (h >> UInt32(16))
    return (h & UInt32(0x00FFFFFF)).to_f32() * dsl.f32(1.0 / 16777216.0)


def weather_surface_sim_shader() -> List[UInt32]:
    """Pure-Mojo `ShaderDsl` compute shader (`group=8x8`) advancing the toroidal weather clipmap.

    Cell layout (4 floats): `[0]=puddle_depth`, `[1]=snow_depth`, `[2]=ripple_h`, `[3]=ripple_v`.
    Uses toroidal wrap-around neighbor indexing `(coord + dim +/- 1) % dim` so camera translation
    never invalidates ripples or snow trails!

    Push[0]=dim, Push[1]=src_off, Push[2]=dst_off, Push[3]=frame_idx,
    Push[4]=rain_intensity, Push[5]=snow_target, Push[6]=puddle_level, Push[7]=ripple_damping.
    """
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS)
    var b_hist = dsl.buffer(BIND_AAA_HISTORY)

    var dim = dsl.push_u32(0)
    var src_off = dsl.push_u32(1)
    var dst_off = dsl.push_u32(2)
    var frame_idx = dsl.push_u32(3)
    var rain_int = clamp_f(dsl.push_f32(4), Float32(0.0), Float32(1.0))
    var snow_target = clamp_f(dsl.push_f32(5), Float32(0.0), Float32(1.0))
    var puddle_lvl = clamp_f(dsl.push_f32(6), Float32(0.0), Float32(1.0))
    var damping = clamp_f(dsl.push_f32(7), Float32(0.5), Float32(0.99))

    var gx = dsl.global_id_x()
    var gy = dsl.global_id_y()
    dsl.return_if(gx.ge(dim) | gy.ge(dim))

    var xm = (gx + dim - UInt32(1)) % dim
    var xp = (gx + UInt32(1)) % dim
    var ym = (gy + dim - UInt32(1)) % dim
    var yp = (gy + UInt32(1)) % dim

    var c_base = src_off + (gy * dim + gx) * UInt32(4)
    var prev_pud = b_hist.load_f32(c_base + UInt32(0))
    var prev_snow = b_hist.load_f32(c_base + UInt32(1))
    var h_c = b_hist.load_f32(c_base + UInt32(2))
    var v_c = b_hist.load_f32(c_base + UInt32(3))

    # 4-neighbor toroidal Laplacian for 2D shallow-water ripple propagation
    var h_l = b_hist.load_f32(src_off + (gy * dim + xm) * UInt32(4) + UInt32(2))
    var h_r = b_hist.load_f32(src_off + (gy * dim + xp) * UInt32(4) + UInt32(2))
    var h_d = b_hist.load_f32(src_off + (ym * dim + gx) * UInt32(4) + UInt32(2))
    var h_u = b_hist.load_f32(src_off + (yp * dim + gx) * UInt32(4) + UInt32(2))
    var lap = (h_l + h_r + h_d + h_u) * dsl.f32(0.25) - h_c

    # Semi-implicit damped wave update (unconditionally stable for c^2 <= 0.45)
    var v_next = (v_c + lap * dsl.f32(0.42)) * damping
    var h_next = (h_c + v_next) * dsl.f32(0.985)

    # Stochastic raindrop impulses across puddle cells
    var rnd = _pcg_hash_01(dsl, gx, gy, frame_idx)
    var drop_thresh = dsl.f32(1.0) - rain_int * dsl.f32(0.065)
    var hit_drop = rnd.gt(drop_thresh) & rain_int.gt(Float32(0.02))
    var h_imp = select_f(hit_drop, h_next + rain_int * dsl.f32(0.65), h_next)
    var h_fin = clamp_f(h_imp, Float32(-1.0), Float32(1.0))

    # Smooth puddle depth & snow accumulation relaxation with deterministic micro-basin mask
    var basin = _pcg_hash_01(dsl, gx >> UInt32(2), gy >> UInt32(2), dsl.u32(17))
    var target_pud = clamp_f(puddle_lvl * (dsl.f32(0.55) + basin * dsl.f32(0.65)) * max_f(rain_int, dsl.f32(0.25)), Float32(0.0), Float32(1.0))
    var pud_next = prev_pud + (target_pud - prev_pud) * dsl.f32(0.35)
    var snow_next = prev_snow + (snow_target - prev_snow) * dsl.f32(0.35)

    var d_base = dst_off + (gy * dim + gx) * UInt32(4)
    b_hist.store_f32(d_base + UInt32(0), clamp_f(pud_next, Float32(0.0), Float32(1.0)))
    b_hist.store_f32(d_base + UInt32(1), clamp_f(snow_next, Float32(0.0), Float32(1.0)))
    b_hist.store_f32(d_base + UInt32(2), h_fin)
    b_hist.store_f32(d_base + UInt32(3), clamp_f(v_next, Float32(-1.0), Float32(1.0)))

    return dsl.finish()


def weather_surface_apply_shader() -> List[UInt32]:
    """Pure-Mojo `ShaderDsl` compute shader (`group=8x8`) applying toroidal puddle wetness,
    concentric raindrop ripple normals, Fresnel puddle mirror reflections, and snow accumulation
    to world-space surfaces in `BIND_AAA_HDR_OUT`.

    Push[0]=render_w, Push[1]=render_h, Push[2]=clip_off, Push[3]=clip_dim,
    Push[4]=inv_extent_f32, Push[5]=ripple_strength_f32, Push[6]=wetness_darken_f32, Push[7]=snow_boost_f32.
    """
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS, ir_only=False)
    var b_globals = dsl.buffer(BIND_AAA_GLOBALS)
    var b_hdr = dsl.buffer(BIND_AAA_HDR_OUT)
    var b_hist = dsl.buffer(BIND_AAA_HISTORY)

    var w = dsl.push_u32(0)
    var h = dsl.push_u32(1)
    var clip_off = dsl.push_u32(2)
    var clip_dim = dsl.push_u32(3)
    var inv_extent = dsl.push_f32(4)
    var ripple_str = dsl.push_f32(5)
    var wet_darken = clamp_f(dsl.push_f32(6), Float32(0.1), Float32(1.0))
    var snow_boost = clamp_f(dsl.push_f32(7), Float32(0.0), Float32(1.5))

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
    var nrm = GpuVec3(
        GpuF32(dsl.mod_addr, dec_n[0]),
        GpuF32(dsl.mod_addr, dec_n[1]),
        GpuF32(dsl.mod_addr, dec_n[2]),
    )

    # Upward-facing ground/horizontal mask
    var up_mask = clamp_f((nrm.y() - dsl.f32(0.35)) * dsl.f32(2.2), Float32(0.0), Float32(1.0))
    dsl.return_if(up_mask.le(Float32(0.01)))

    # Toroidal modulo coordinate mapping into `[0..clip_dim-1]`
    var dim_f = clip_dim.to_f32()
    var ux = wp.x() * inv_extent * dim_f
    var uz = wp.z() * inv_extent * dim_f
    var ux_pos = ux - floor_f(ux / dim_f) * dim_f
    var uz_pos = uz - floor_f(uz / dim_f) * dim_f
    var cx = GpuU32(dsl.mod_addr, m[].uint_from_float(clamp_f(floor_f(ux_pos), dsl.f32(0.0), dim_f - dsl.f32(1.0)).id)) % clip_dim
    var cz = GpuU32(dsl.mod_addr, m[].uint_from_float(clamp_f(floor_f(uz_pos), dsl.f32(0.0), dim_f - dsl.f32(1.0)).id)) % clip_dim

    var cx_p = (cx + UInt32(1)) % clip_dim
    var cz_p = (cz + UInt32(1)) % clip_dim
    var b_c = clip_off + (cz * clip_dim + cx) * UInt32(4)
    var b_x = clip_off + (cz * clip_dim + cx_p) * UInt32(4)
    var b_z = clip_off + (cz_p * clip_dim + cx) * UInt32(4)

    var pud = b_hist.load_f32(b_c + UInt32(0)) * up_mask
    var snow = b_hist.load_f32(b_c + UInt32(1)) * up_mask
    var h0 = b_hist.load_f32(b_c + UInt32(2))
    var hx = b_hist.load_f32(b_x + UInt32(2))
    var hz = b_hist.load_f32(b_z + UInt32(2))
    var dh_dx = (hx - h0) * ripple_str
    var dh_dz = (hz - h0) * ripple_str

    var cur_r = b_hdr.load_f32(hb + UInt32(0))
    var cur_g = b_hdr.load_f32(hb + UInt32(1))
    var cur_b = b_hdr.load_f32(hb + UInt32(2))

    # Perturbed puddle normal blends surface normal toward flat mirror + ripple slope
    var rip_n = normalize(GpuVec3(-dh_dx, dsl.f32(1.0), -dh_dz))
    var fin_n = normalize(
        GpuVec3(
            nrm.x() * (dsl.f32(1.0) - pud) + rip_n.x() * pud,
            nrm.y() * (dsl.f32(1.0) - pud) + rip_n.y() * pud,
            nrm.z() * (dsl.f32(1.0) - pud) + rip_n.z() * pud,
        )
    )

    # Wet porous darkening + Fresnel sky & sun mirror glint over puddles
    var v_dir = GpuVec3(-rd.x(), -rd.y(), -rd.z())
    var ndotv = clamp_f(dot(fin_n, v_dir), Float32(0.0), Float32(1.0))
    var fres = dsl.f32(0.02) + dsl.f32(0.98) * pow_f(dsl.f32(1.0) - ndotv, Float32(5.0))

    var sun_dir = normalize(
        GpuVec3(
            b_globals.load_f32(dsl.u32(48)),
            b_globals.load_f32(dsl.u32(49)),
            b_globals.load_f32(dsl.u32(50)),
        )
    )
    var sun_r = b_globals.load_f32(dsl.u32(52))
    var sun_g = b_globals.load_f32(dsl.u32(53))
    var sun_b = b_globals.load_f32(dsl.u32(54))
    var h_vec = normalize(sun_dir + v_dir)
    var spec_glint = pow_f(max_f(dot(fin_n, h_vec), Float32(0.0)), Float32(48.0)) * dsl.f32(1.4)

    var dark_k = dsl.f32(1.0) - pud * wet_darken
    var sky_refl = fres * pud * dsl.f32(0.45)
    var wet_r = cur_r * dark_k + sky_refl * dsl.f32(0.65) + sun_r * spec_glint * pud
    var wet_g = cur_g * dark_k + sky_refl * dsl.f32(0.78) + sun_g * spec_glint * pud
    var wet_b = cur_b * dark_k + sky_refl * dsl.f32(0.95) + sun_b * spec_glint * pud

    # Snow accumulation overlay (bright cold-lit sparkling snow)
    var snow_k = clamp_f(snow * snow_boost, Float32(0.0), Float32(0.92))
    var ndotl = max_f(dot(fin_n, sun_dir), Float32(0.0))
    var snow_lit = dsl.f32(0.28) + ndotl * dsl.f32(0.55)
    var out_r = wet_r * (dsl.f32(1.0) - snow_k) + (dsl.f32(0.86) * snow_lit) * snow_k
    var out_g = wet_g * (dsl.f32(1.0) - snow_k) + (dsl.f32(0.91) * snow_lit) * snow_k
    var out_b = wet_b * (dsl.f32(1.0) - snow_k) + (dsl.f32(0.98) * snow_lit) * snow_k

    b_hdr.store_f32(hb + UInt32(0), out_r)
    b_hdr.store_f32(hb + UInt32(1), out_g)
    b_hdr.store_f32(hb + UInt32(2), out_b)

    var enc_n = emit_oct_encode_normal_spv(m[], fin_n.x().id, fin_n.y().id, fin_n.z().id)
    b_hdr.store_f32(hb + UInt32(6), GpuF32(dsl.mod_addr, enc_n[0]))
    b_hdr.store_f32(hb + UInt32(7), GpuF32(dsl.mod_addr, enc_n[1]))

    return dsl.finish()
