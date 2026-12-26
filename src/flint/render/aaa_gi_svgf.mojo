"""Milestone 3 (`V14`): Lumen-Class Multi-Bounce Mesh Surface Cache, Full Deferred
`VisBuffer` Multi-Lobe + VSM + `SPV_KHR_ray_query` Shader, `SVGF` Wavelet Denoiser &
512-spp Unbiased Monte-Carlo Reference Path Tracer (`aaa_gi_svgf.mojo`).
"""
from std.math import cos, exp, max, min, sin, sqrt
from flint.core.math import Vec2, Vec3
from flint.core.transform import Mat4
from flint.render.spirv import AaaSpirvModule, DECORATION_NON_WRITABLE, MODEL_GL_COMPUTE, OP_DECORATE, emit
from flint.render.shader_dsl import BufferRef, GpuBool, GpuF32, GpuU32, ShaderDsl
from flint.render.aaa_visbuffer import (
    AAA_INSTANCE_WORDS,
    AAA_MAX_BINDLESS,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_CLUSTERS,
    BIND_AAA_ENV_CUBE,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_INDICES,
    BIND_AAA_INSTANCES,
    BIND_AAA_MATERIALS,
    BIND_AAA_MESHLETS,
    BIND_AAA_POST_SCRATCH,
    BIND_AAA_SKINNING,
    BIND_AAA_SURFCACHE,
    BIND_AAA_TLAS,
    BIND_AAA_VERTICES,
    BIND_AAA_VIS_TEX,
    emit_mat4_mul_dir,
    emit_mat4_mul_point,
    emit_ray_barycentrics,
    emit_camera_ray,
    emit_background_color,
    emit_vec3_cross,
    emit_vec3_dot,
    emit_vec3_normalize,
)
from flint.render.aaa_bsdf import (
    AAA_MATERIAL_WORDS,
    AAA_MAT_INTERIOR_PARALLAX,
    emit_decode_material_tex_ids,
    emit_rnm_blend,
)
from flint.render.material_graph import (
    AAA_GLOBALS_TERRAIN_CLIPMAP_WORD,
    AAA_GLOBALS_TERRAIN_META_WORD,
)
from flint.render.aaa_ibl import emit_eval_sh9_irradiance
from flint.render.aaa_raytracing import (
    emit_decode_vertex_color_rgb_spv,
    emit_froxel_local_lighting_at_hit,
    emit_rt_shadow_query,
    emit_rt_surface_cache_ray,
    emit_window_suite_prng_spv,
)
from flint.render.sota_gi_core import (
    SOTA_CTRL_ACCUM_N,
    SOTA_CTRL_CLAMP,
    SOTA_CTRL_CONTACT_RADIUS,
    SOTA_CTRL_CONTACT_RAYS,
    SOTA_CTRL_CUR_BANK,
    SOTA_CTRL_FLAGS,
    SOTA_CTRL_MODE,
    SOTA_CTRL_PIXEL_RAYS,
    SOTA_CTRL_PT_BOUNCES,
    SOTA_FLAG_ACCUMULATE,
    SOTA_FLAG_PT_WRC_TERMINATE,
    SOTA_FLAG_WRC_VALID,
    SOTA_GI_MODE_WRC,
    _ctrl,
    _ctrl_f,
    emit_sota_gi_mode,
    emit_sota_wrc_irradiance,
)
from flint.render.sota_gi_world_cache import (
    emit_sota_direct_at,
    emit_sota_trace_surface,
)
from flint.render.sota_gi_restir import (
    emit_sota_disk_offset,
    emit_sota_gi_jacobian,
    emit_sota_gi_phat,
)
from flint.render.aaa_skinning_rt import (
    AAA_GLOBALS_SKIN_PREV_POS_BASE_WORD,
    AAA_SKIN_PREV_POS_BASE,
)
from flint.render.aaa_sky_atmosphere import (
    OCT_NORMAL_UNPACK_SCALE,
    emit_eval_hdri_or_env_sky_spv,
    emit_oct_decode_normal_spv,
    emit_oct_encode_normal_spv,
)
from flint.render.aaa_visbuffer_shade import (
    AAA_FLAG_AERIAL_PERSPECTIVE as _AAA_FLAG_AERIAL_PERSPECTIVE,
    AAA_FLAG_CLUSTERED_LIGHTS as _AAA_FLAG_CLUSTERED_LIGHTS,
    AAA_FLAG_FURNACE_WHITE_DOME as _AAA_FLAG_FURNACE_WHITE_DOME,
    AAA_FLAG_GLASS as _AAA_FLAG_GLASS,
    AAA_FLAG_RESTIR_DI as _AAA_FLAG_RESTIR_DI,
    AAA_FLAG_RT_REFLECTIONS as _AAA_FLAG_RT_REFLECTIONS,
    AAA_FLAG_RT_SHADOWS as _AAA_FLAG_RT_SHADOWS,
    AAA_FLAG_RT_SURFACE_GI as _AAA_FLAG_RT_SURFACE_GI,
    AAA_FLAG_VSM as _AAA_FLAG_VSM,
    AAA_SHADE_CLASS_ALL as _AAA_SHADE_CLASS_ALL,
    AAA_SHADE_CLASS_COMPLEX as _AAA_SHADE_CLASS_COMPLEX,
    AAA_SHADE_CLASS_COUNT as _AAA_SHADE_CLASS_COUNT,
    AAA_SHADE_CLASS_CUSTOM as _AAA_SHADE_CLASS_CUSTOM,
    AAA_SHADE_CLASS_FOLIAGE_SSS as _AAA_SHADE_CLASS_FOLIAGE_SSS,
    AAA_SHADE_CLASS_SKY as _AAA_SHADE_CLASS_SKY,
    AAA_SHADE_CLASS_STANDARD_PBR as _AAA_SHADE_CLASS_STANDARD_PBR,
    AAA_SHADE_CLASS_UNLIT as _AAA_SHADE_CLASS_UNLIT,
    emit_classify_material_spv,
    emit_cosine_hemisphere_dir,
    emit_pcg_hash_f01,
    emit_shade_pixel_coords,
    emit_visbuffer_shade_lighting_and_output,
    emit_visbuffer_shade_preamble,
    tile_classify_word_offset as _tile_classify_word_offset,
)

# Render feature flags in `BIND_AAA_GLOBALS[99]` (re-exported from `aaa_visbuffer_shade.mojo`)
comptime AAA_FLAG_VSM: UInt32 = _AAA_FLAG_VSM
comptime AAA_FLAG_RT_SHADOWS: UInt32 = _AAA_FLAG_RT_SHADOWS
comptime AAA_FLAG_RT_REFLECTIONS: UInt32 = _AAA_FLAG_RT_REFLECTIONS
comptime AAA_FLAG_RT_SURFACE_GI: UInt32 = _AAA_FLAG_RT_SURFACE_GI
comptime AAA_FLAG_FURNACE_WHITE_DOME: UInt32 = _AAA_FLAG_FURNACE_WHITE_DOME
comptime AAA_FLAG_CLUSTERED_LIGHTS: UInt32 = _AAA_FLAG_CLUSTERED_LIGHTS
comptime AAA_FLAG_AERIAL_PERSPECTIVE: UInt32 = _AAA_FLAG_AERIAL_PERSPECTIVE
comptime AAA_FLAG_RESTIR_DI: UInt32 = _AAA_FLAG_RESTIR_DI
comptime AAA_FLAG_GLASS: UInt32 = _AAA_FLAG_GLASS
comptime AAA_FLAG_RESTIR_GI: UInt32 = 512      # Opt-in Spatio-Temporal ReSTIR GI (default OFF)
comptime AAA_FLAG_NEURAL_NRC: UInt32 = 1024    # Opt-in MAX GPU Tensor-Core TC-NRC GI (default OFF)

comptime AAA_SHADE_CLASS_SKY: Int = _AAA_SHADE_CLASS_SKY
comptime AAA_SHADE_CLASS_UNLIT: Int = _AAA_SHADE_CLASS_UNLIT
comptime AAA_SHADE_CLASS_STANDARD_PBR: Int = _AAA_SHADE_CLASS_STANDARD_PBR
comptime AAA_SHADE_CLASS_FOLIAGE_SSS: Int = _AAA_SHADE_CLASS_FOLIAGE_SSS
comptime AAA_SHADE_CLASS_COMPLEX: Int = _AAA_SHADE_CLASS_COMPLEX
comptime AAA_SHADE_CLASS_CUSTOM: Int = _AAA_SHADE_CLASS_CUSTOM
comptime AAA_SHADE_CLASS_COUNT: Int = _AAA_SHADE_CLASS_COUNT
comptime AAA_SHADE_CLASS_ALL: Int = _AAA_SHADE_CLASS_ALL


@always_inline
def tile_classify_word_offset(max_pix: Int) -> Int:
    return _tile_classify_word_offset(max_pix)


@always_inline
def svgf_accumulate_moments_cpu(
    prev_m1: Float32,
    prev_m2: Float32,
    luma: Float32,
    history_len: Float32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Evaluates SVGF temporal exponential moving average of luminance moments and variance.
    Returns: (m1, m2, variance, new_history_len).
    """
    var new_len = min(Float32(24.0), history_len + Float32(1.0))
    var alpha = Float32(1.0) / new_len
    var om_alpha = Float32(1.0) - alpha
    var m1 = om_alpha * prev_m1 + alpha * luma
    var m2 = om_alpha * prev_m2 + alpha * (luma * luma)
    var variance = max(Float32(0.0), m2 - m1 * m1)
    if new_len < Float32(4.0):
        variance *= (Float32(4.0) / new_len)
    return (m1, m2, variance, new_len)


def eval_virtual_depth_reprojection_cpu(
    cam_pos: Vec3,
    primary_pos: Vec3,
    t_hit: Float32,
    hit_valid: Bool,
    prev_view_proj: List[Float32],
    cur_uv: Vec2,
) -> Tuple[Float32, Vec2]:
    """Computes virtual depth z_virtual = ||P - C|| + t_hit and the reprojected specular UV.
    Returns: (z_virtual, prev_specular_uv).
    """
    var d_primary = (primary_pos - cam_pos).length()
    var z_virtual = (d_primary + t_hit) if hit_valid else Float32(100000.0)

    var cam_ray_dir = (primary_pos - cam_pos).normalized()
    var p_virtual = cam_pos + cam_ray_dir * z_virtual

    # Project with prev_view_proj (4x4 column-major matrix)
    var clip_x = prev_view_proj[0] * p_virtual.x + prev_view_proj[4] * p_virtual.y + prev_view_proj[8] * p_virtual.z + prev_view_proj[12]
    var clip_y = prev_view_proj[1] * p_virtual.x + prev_view_proj[5] * p_virtual.y + prev_view_proj[9] * p_virtual.z + prev_view_proj[13]
    var clip_w = prev_view_proj[3] * p_virtual.x + prev_view_proj[7] * p_virtual.y + prev_view_proj[11] * p_virtual.z + prev_view_proj[15]

    var inv_w = Float32(1.0) / (clip_w if abs(clip_w) > Float32(1e-5) else Float32(1e-5))
    var prev_uv = Vec2(
        (clip_x * inv_w) * Float32(0.5) + Float32(0.5),
        -(clip_y * inv_w) * Float32(0.5) + Float32(0.5),
    )
    return (z_virtual, prev_uv)


def eval_cofactor_gram_schmidt_tbn_cpu(
    m: Mat4,
    ln: Vec3,
    lt: Vec3,
    bitan_sign: Float32 = 1.0,
) -> Tuple[Vec3, Vec3, Vec3]:
    """CPU reference for Cofactor Normal Matrix + Gram-Schmidt Orthonormal TBN under non-uniform scale."""
    var c0 = Vec3(m.values[0], m.values[1], m.values[2])
    var c1 = Vec3(m.values[4], m.values[5], m.values[6])
    var c2 = Vec3(m.values[8], m.values[9], m.values[10])
    var cof0 = c1.cross(c2)
    var cof1 = c2.cross(c0)
    var cof2 = c0.cross(c1)
    var det = c0.dot(cof0)
    var d_sign = Float32(-1.0) if det < Float32(0.0) else Float32(1.0)
    var wn_raw = (cof0 * ln.x + cof1 * ln.y + cof2 * ln.z) * d_sign
    var wn = wn_raw.normalized() if wn_raw.length_squared() > Float32(1e-12) else Vec3(0.0, 1.0, 0.0)

    var wt_raw = c0 * lt.x + c1 * lt.y + c2 * lt.z
    var wt_gs = wt_raw - wn * wt_raw.dot(wn)
    var wt: Vec3
    if wt_gs.length_squared() > Float32(1e-8):
        wt = wt_gs.normalized()
    else:
        var h = Vec3(0.0, 1.0, 0.0) if abs(wn.y) < Float32(0.92) else Vec3(1.0, 0.0, 0.0)
        wt = h.cross(wn).normalized()
    var s_bit = Float32(-1.0) if bitan_sign < Float32(0.0) else Float32(1.0)
    var wb = wn.cross(wt) * (s_bit * d_sign)
    return (wn, wt, wb)


def surface_cache_update_shader(enable_ray_query: Bool) -> List[UInt32]:
    """Lumen-Class Direct + Multi-Bounce Mesh Surface-Cache Updater (`BIND_AAA_SURFCACHE`).
    Invocation X = instance_idx, Invocation Y = instance_local_tri_idx!
    Push[0] = instance_count, Push[1] = bounce_pass (0 = direct sun + emissive, 1 = +1 indirect bounce!).
    Note: each instance stores `surfcache_base` in `b_surfcache` header `[inst_idx]` (`0..255`),
    and Surface-Cache triangle radiance slots start at word `1024 + (sc_base + tri_idx) * 4`
    (OR `sc_base` already includes the `256`-slot = `1024`-word header offset so `TLAS` `custom_index`
    addresses `b_surfcache[(custom_index + prim_id) * 4]` directly with zero offset addition!!).
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=4,
        group_height=16,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        enable_ray_query=enable_ray_query,
    )
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_surfcache = s.buffer(BIND_AAA_SURFCACHE)
    var b_clusters = s.buffer(BIND_AAA_CLUSTERS)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var tlas_var: UInt32 = 0
    if enable_ray_query:
        tlas_var = s.acceleration_structure(BIND_AAA_TLAS)

    var inst_idx = s.iadd(s.push_word(2), s.invocation_axis(0))
    var local_tri = s.iadd(s.push_word(3), s.invocation_axis(1))
    var inst_count = s.push_word(0)
    var bounce_pass = s.push_word(1)
    s.return_if(s.uge(inst_idx, inst_count))

    # Per-instance Surface-Cache metadata header in `b_surfcache[inst_idx * 4 .. +3]`:
    # [0] = sc_slot_base (>= 256), [1] = mesh_first_index, [2] = mesh_tri_count, [3] = material_id
    var hdr_off = s.imul(inst_idx, s.uint(4))
    var sc_base = s.load_word(b_surfcache, hdr_off)
    var first_idx = s.load_word(b_surfcache, s.iadd(hdr_off, s.uint(1)))
    var tri_cnt = s.load_word(b_surfcache, s.iadd(hdr_off, s.uint(2)))
    var mat_id = s.load_word(b_surfcache, s.iadd(hdr_off, s.uint(3)))
    s.return_if(s.uge(local_tri, tri_cnt))

    var idx_off = s.iadd(first_idx, s.imul(local_tri, s.uint(3)))
    var i0 = s.imul(s.load_word(b_indices, idx_off), s.uint(12))
    var i1 = s.imul(s.load_word(b_indices, s.iadd(idx_off, s.uint(1))), s.uint(12))
    var i2 = s.imul(s.load_word(b_indices, s.iadd(idx_off, s.uint(2))), s.uint(12))

    var inst_base = s.imul(inst_idx, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var p0 = emit_mat4_mul_point(s, b_instances, inst_base, s.load_float(b_verts, i0), s.load_float(b_verts, s.iadd(i0, s.uint(1))), s.load_float(b_verts, s.iadd(i0, s.uint(2))))
    var p1 = emit_mat4_mul_point(s, b_instances, inst_base, s.load_float(b_verts, i1), s.load_float(b_verts, s.iadd(i1, s.uint(1))), s.load_float(b_verts, s.iadd(i1, s.uint(2))))
    var p2 = emit_mat4_mul_point(s, b_instances, inst_base, s.load_float(b_verts, i2), s.load_float(b_verts, s.iadd(i2, s.uint(1))), s.load_float(b_verts, s.iadd(i2, s.uint(2))))

    var third = s.float(0.33333334)
    var cx = s.fmul(s.fadd(s.fadd(p0[0], p1[0]), p2[0]), third)
    var cy = s.fmul(s.fadd(s.fadd(p0[1], p1[1]), p2[1]), third)
    var cz = s.fmul(s.fadd(s.fadd(p0[2], p1[2]), p2[2]), third)

    var n0 = emit_mat4_mul_dir(s, b_instances, inst_base, s.load_float(b_verts, s.iadd(i0, s.uint(3))), s.load_float(b_verts, s.iadd(i0, s.uint(4))), s.load_float(b_verts, s.iadd(i0, s.uint(5))))
    var wn = emit_vec3_normalize(s, n0[0], n0[1], n0[2])

    var r_flags_sc = s.load_word(b_globals, s.uint(99))
    var is_furnace_sc = s.ine(s.bit_and(r_flags_sc, s.uint(AAA_FLAG_FURNACE_WHITE_DOME)), s.uint(0))

    var m_base = s.imul(mat_id, s.uint(UInt32(AAA_MATERIAL_WORDS)))
    var alb_r_v = s.fvar(s.load_float(b_materials, m_base))
    var alb_g_v = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(1))))
    var alb_b_v = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(2))))
    var met = s.load_float(b_materials, s.iadd(m_base, s.uint(5)))
    var em_r_v = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(8))))
    var em_g_v = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(9))))
    var em_b_v = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(10))))
    var tex_pk = s.load_word(b_materials, s.iadd(m_base, s.uint(23)))
    var t_alb_sc = s.bit_and(s.load_word(b_materials, s.iadd(m_base, s.uint(24))), s.uint(0xFFFF))

    var cu = s.fmul(s.fadd(s.fadd(s.load_float(b_verts, s.iadd(i0, s.uint(9))), s.load_float(b_verts, s.iadd(i1, s.uint(9)))), s.load_float(b_verts, s.iadd(i2, s.uint(9)))), third)
    var cv = s.fmul(s.fadd(s.fadd(s.load_float(b_verts, s.iadd(i0, s.uint(10))), s.load_float(b_verts, s.iadd(i1, s.uint(10)))), s.load_float(b_verts, s.iadd(i2, s.uint(10)))), third)

    s.begin_if(s.ult(t_alb_sc, s.uint(UInt32(AAA_MAX_BINDLESS))))
    var s_tx = s.sample_bindless_lod(bindless_arr, t_alb_sc, s.vec2(cu, cv), s.float(1.0))
    var tx_r = s.extract_f(s_tx, 0)
    var tx_g = s.extract_f(s_tx, 1)
    var tx_b = s.extract_f(s_tx, 2)
    s.store(alb_r_v, s.fmul(s.load_f(alb_r_v), tx_r))
    s.store(alb_g_v, s.fmul(s.load_f(alb_g_v), tx_g))
    s.store(alb_b_v, s.fmul(s.load_f(alb_b_v), tx_b))
    s.store(em_r_v, s.fmul(s.load_f(em_r_v), tx_r))
    s.store(em_g_v, s.fmul(s.load_f(em_g_v), tx_g))
    s.store(em_b_v, s.fmul(s.load_f(em_b_v), tx_b))
    s.end_if()

    # Decode 24-bit sRGB vertex colors (`vertex_words[11][8..31]`) and apply to both albedo & emissive!
    var sc_m0 = s.load_word(b_verts, s.iadd(i0, s.uint(11)))
    var sc_m1 = s.load_word(b_verts, s.iadd(i1, s.uint(11)))
    var sc_m2 = s.load_word(b_verts, s.iadd(i2, s.uint(11)))
    var svc0 = emit_decode_vertex_color_rgb_spv(s, sc_m0, is_furnace_sc)
    var svc1 = emit_decode_vertex_color_rgb_spv(s, sc_m1, is_furnace_sc)
    var svc2 = emit_decode_vertex_color_rgb_spv(s, sc_m2, is_furnace_sc)
    var svcr = s.fmul(s.fadd(s.fadd(svc0[0], svc1[0]), svc2[0]), third)
    var svcg = s.fmul(s.fadd(s.fadd(svc0[1], svc1[1]), svc2[1]), third)
    var svcb = s.fmul(s.fadd(s.fadd(svc0[2], svc1[2]), svc2[2]), third)
    s.store(alb_r_v, s.fmul(s.load_f(alb_r_v), svcr))
    s.store(alb_g_v, s.fmul(s.load_f(alb_g_v), svcg))
    s.store(alb_b_v, s.fmul(s.load_f(alb_b_v), svcb))
    s.store(em_r_v, s.fmul(s.load_f(em_r_v), svcr))
    s.store(em_g_v, s.fmul(s.load_f(em_g_v), svcg))
    s.store(em_b_v, s.fmul(s.load_f(em_b_v), svcb))

    # 4-Bay Interior Window Suite Glow in `LumenSurfaceCache` so skyscraper windows cast GI onto streets/balconies!
    var sc_int_par = s.ine(s.bit_and(tex_pk, s.uint(AAA_MAT_INTERIOR_PARALLAX)), s.uint(0))
    s.begin_if(s.logical_and(s.logical_not(is_furnace_sc), s.logical_and(sc_int_par, s.flt(met, s.float(0.45)))))
    var sc_suite = emit_window_suite_prng_spv(s, inst_idx, cu, cv)
    var sc_lit = s.flt(sc_suite[0], s.float(0.70))
    var sc_wint = s.select_f(sc_lit, s.fma(sc_suite[1], s.float(0.55), s.float(0.42)), s.float(0.02))
    var sc_kr = s.fma(s.float(-0.22), sc_suite[1], s.float(1.02))
    var sc_kg = s.fma(s.float(0.14), sc_suite[1], s.float(0.78))
    var sc_kb = s.fma(s.float(0.52), sc_suite[1], s.float(0.48))
    s.store(em_r_v, s.fma(sc_kr, sc_wint, s.load_f(em_r_v)))
    s.store(em_g_v, s.fma(sc_kg, sc_wint, s.load_f(em_g_v)))
    s.store(em_b_v, s.fma(sc_kb, sc_wint, s.load_f(em_b_v)))
    s.end_if()

    var alb_r = s.load_f(alb_r_v)
    var alb_g = s.load_f(alb_g_v)
    var alb_b = s.load_f(alb_b_v)
    var em_r = s.load_f(em_r_v)
    var em_g = s.load_f(em_g_v)
    var em_b = s.load_f(em_b_v)

    var diff_Scale = s.fsub(s.float(1.0), met)
    var kd_r = s.fmul(alb_r, diff_Scale)
    var kd_g = s.fmul(alb_g, diff_Scale)
    var kd_b = s.fmul(alb_b, diff_Scale)

    var sun_x = s.load_float(b_globals, s.uint(48))
    var sun_y = s.load_float(b_globals, s.uint(49))
    var sun_z = s.load_float(b_globals, s.uint(50))
    var sun_r = s.load_float(b_globals, s.uint(52))
    var sun_g = s.load_float(b_globals, s.uint(53))
    var sun_b = s.load_float(b_globals, s.uint(54))

    var ndotl = s.nmax(s.float(0.0), emit_vec3_dot(s, wn[0], wn[1], wn[2], sun_x, sun_y, sun_z))
    var sh_vis = s.fvar(s.float(1.0))
    var sky_occ = s.fvar(s.float(1.0))
    if enable_ray_query:
        s.begin_if(s.fgt(ndotl, s.float(0.001)))
        var rt_s = emit_rt_shadow_query(
            s, tlas_var, cx, cy, cz, wn[0], wn[1], wn[2], sun_x, sun_y, sun_z, s.float(500.0),
            b_verts=b_verts, b_indices=b_indices, b_instances=b_instances, b_materials=b_materials, bindless_arr=bindless_arr,
        )
        s.store(sh_vis, rt_s)
        s.end_if()

        # Upward sky-occlusion probe prevents open-sky SH leaking into tunnels, interiors & ride soffits!
        s.begin_if(s.logical_not(is_furnace_sc))
        var sky_up = emit_vec3_normalize(
            s,
            s.fmul(wn[0], s.float(0.35)),
            s.nmax(s.float(0.25), s.fma(wn[1], s.float(0.35), s.float(0.85))),
            s.fmul(wn[2], s.float(0.35)),
        )
        var up_vis = emit_rt_shadow_query(
            s, tlas_var, cx, cy, cz, wn[0], wn[1], wn[2], sky_up[0], sky_up[1], sky_up[2], s.float(65.0),
            b_verts=b_verts, b_indices=b_indices, b_instances=b_instances, b_materials=b_materials, bindless_arr=bindless_arr,
        )
        s.store(sky_occ, s.fma(up_vis, s.float(0.84), s.float(0.16)))
        s.end_if()

    var inv_pi = s.float(0.318309886)
    var d_scale = s.fmul(s.fmul(ndotl, s.load_f(sh_vis)), inv_pi)
    var sky_dir_sh = emit_eval_sh9_irradiance(s, b_globals, 72, wn[0], wn[1], wn[2])
    var ibl_dir_int = s.fmul(s.load_float(b_globals, s.uint(55)), s.load_f(sky_occ))
    var night_bounce_r = s.fmul(sky_dir_sh[0], ibl_dir_int)
    var night_bounce_g = s.fmul(sky_dir_sh[1], ibl_dir_int)
    var night_bounce_b = s.fmul(sky_dir_sh[2], ibl_dir_int)
    var out_r = s.fvar(s.fma(kd_r, s.fadd(s.fmul(sun_r, d_scale), night_bounce_r), em_r))
    var out_g = s.fvar(s.fma(kd_g, s.fadd(s.fmul(sun_g, d_scale), night_bounce_g), em_g))
    var out_b = s.fvar(s.fma(kd_b, s.fadd(s.fmul(sun_b, d_scale), night_bounce_b), em_b))

    # Direct Clustered Local & `LTC` Area Light Injection into `LumenSurfaceCache`!
    s.begin_if(s.ine(s.bit_and(r_flags_sc, s.uint(AAA_FLAG_CLUSTERED_LIGHTS)), s.uint(0)))
    var loc_sc = emit_froxel_local_lighting_at_hit(s, b_clusters, b_globals, cx, cy, cz, wn[0], wn[1], wn[2])
    s.store(out_r, s.fma(kd_r, loc_sc[0], s.load_f(out_r)))
    s.store(out_g, s.fma(kd_g, loc_sc[1], s.load_f(out_g)))
    s.store(out_b, s.fma(kd_b, loc_sc[2], s.load_f(out_b)))
    s.end_if()

    if enable_ray_query:
        # Bounce 1+: gather multi-bounce indirect diffuse radiance from other Surface-Cache triangles!
        s.begin_if(s.ine(bounce_pass, s.uint(0)))
        var sky_sh = emit_eval_sh9_irradiance(s, b_globals, 72, wn[0], wn[1], wn[2])
        var ibl_int = s.load_float(b_globals, s.uint(55))
        var miss_r = s.fmul(sky_sh[0], ibl_int)
        var miss_g = s.fmul(sky_sh[1], ibl_int)
        var miss_b = s.fmul(sky_sh[2], ibl_int)

        var gi_r = s.fvar(s.float(0.0))
        var gi_g = s.fvar(s.float(0.0))
        var gi_b = s.fvar(s.float(0.0))
        var seed0 = s.iadd(s.imul(inst_idx, s.uint(9781)), s.imul(local_tri, s.uint(6271)))
        var ro_x = s.fma(wn[0], s.float(0.008), cx)
        var ro_y = s.fma(wn[1], s.float(0.008), cy)
        var ro_z = s.fma(wn[2], s.float(0.008), cz)

        for ray_k in range(16):
            var h1 = emit_pcg_hash_f01(s, s.iadd(seed0, s.uint(UInt32(ray_k * 19 + 3))))
            var h2 = emit_pcg_hash_f01(s, h1[0])
            var sx = s.float(Float32(ray_k & 3))
            var sy = s.float(Float32(ray_k >> 2))
            var u1_s = s.fmul(s.fadd(sx, h1[1]), s.float(0.25))
            var u2_s = s.fmul(s.fadd(sy, h2[1]), s.float(0.25))
            var rdir = emit_cosine_hemisphere_dir(s, wn[0], wn[1], wn[2], u1_s, u2_s)
            var hit_rad = emit_rt_surface_cache_ray(
                s, tlas_var, b_surfcache, ro_x, ro_y, ro_z, rdir[0], rdir[1], rdir[2],
                s.float(0.005), s.float(200.0), miss_r, miss_g, miss_b,
                b_instances=b_instances,
                b_materials=b_materials,
                b_verts=b_verts,
                b_indices=b_indices,
                bindless_arr=bindless_arr,
            )
            s.store(gi_r, s.fadd(s.load_f(gi_r), hit_rad[0]))
            s.store(gi_g, s.fadd(s.load_f(gi_g), hit_rad[1]))
            s.store(gi_b, s.fadd(s.load_f(gi_b), hit_rad[2]))

        var inv16 = s.float(0.0625)
        s.store(out_r, s.fma(kd_r, s.fmul(s.load_f(gi_r), inv16), s.load_f(out_r)))
        s.store(out_g, s.fma(kd_g, s.fmul(s.load_f(gi_g), inv16), s.load_f(out_g)))
        s.store(out_b, s.fma(kd_b, s.fmul(s.load_f(gi_b), inv16), s.load_f(out_b)))
        s.end_if()

    var sc_word = s.imul(s.iadd(sc_base, local_tri), s.uint(4))
    s.store_float(b_surfcache, sc_word, s.load_f(out_r))
    s.store_float(b_surfcache, s.iadd(sc_word, s.uint(1)), s.load_f(out_g))
    s.store_float(b_surfcache, s.iadd(sc_word, s.uint(2)), s.load_f(out_b))
    s.store_float(b_surfcache, s.iadd(sc_word, s.uint(3)), s.float(1.0))

    return s.finish()


@always_inline
def _svgf_mark_readonly_ssbo(mut s: AaaSpirvModule, buf_id: UInt32):
    emit(s.decorations, OP_DECORATE, buf_id, DECORATION_NON_WRITABLE)


def aaa_tile_classify_shader() -> List[UInt32]:
    """8x8 LDS-reduced VisBuffer Material-ID Tile Classifier (`BIND_AAA_POST_SCRATCH`).
    Push[0]=render_w, Push[1]=render_h, Push[2]=n_mats, Push[7]=tile_base, Push[8]=num_tiles.
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=False,
        enable_ray_query=False,
    )
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    _svgf_mark_readonly_ssbo(s, b_materials)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)
    var vis_samp = s.sampled_image_2d(BIND_AAA_VIS_TEX, is_uint=True)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var lx = s.local_axis(0)
    var ly = s.local_axis(1)
    var lid = s.iadd(s.imul(ly, s.uint(8)), lx)
    var wg_x = s.workgroup_axis(0)
    var wg_y = s.workgroup_axis(1)

    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var n_mats = s.push_word(2)
    var tile_base = s.push_word(7)
    var num_tiles = s.push_word(8)

    var my_mask = s.uvar(s.uint(0))
    var in_bounds = s.logical_and(s.ult(px, w_u), s.ult(py, h_u))
    s.begin_if(in_bounds)
    var vis_uv4 = s.texel_fetch_u2d(vis_samp, s.uvec2(px, py), s.uint(0))
    var vis0 = s.extract_u(vis_uv4, 0)
    var vis1 = s.extract_u(vis_uv4, 1)
    var mat_id = s.shr(vis1, s.uint(16))
    var cls_surf = emit_classify_material_spv(s, b_materials, mat_id, n_mats)
    var cls = s.select_u(s.ieq(vis0, s.uint(0)), s.uint(UInt32(AAA_SHADE_CLASS_SKY)), cls_surf)
    s.store(my_mask, s.shl(s.uint(1), cls))
    s.end_if()

    var lds_mask = s.workgroup_array_u32(64)
    s.store_workgroup_u32(lds_mask[0], lds_mask[1], lid, s.load_u(my_mask))
    s.workgroup_barrier()

    for stride in [32, 16, 8, 4, 2, 1]:
        s.begin_if(s.ult(lid, s.uint(UInt32(stride))))
        var a_m = s.load_workgroup_u32(lds_mask[0], lds_mask[1], lid)
        var b_m = s.load_workgroup_u32(lds_mask[0], lds_mask[1], s.iadd(lid, s.uint(UInt32(stride))))
        s.store_workgroup_u32(lds_mask[0], lds_mask[1], lid, s.bit_or(a_m, b_m))
        s.end_if()
        s.workgroup_barrier()

    var tile_mask = s.load_workgroup_u32(lds_mask[0], lds_mask[1], s.uint(0))
    var tile_coord = s.bit_or(s.bit_and(wg_x, s.uint(0xFFFF)), s.shl(s.bit_and(wg_y, s.uint(0xFFFF)), s.uint(16)))
    s.begin_if(s.ult(lid, s.uint(UInt32(AAA_SHADE_CLASS_COUNT))))
    s.begin_if(s.logical_and(s.ieq(wg_x, s.uint(0)), s.ieq(wg_y, s.uint(0))))
    var cmd_base = s.iadd(tile_base, s.imul(lid, s.uint(4)))
    s.store_word(b_post, s.iadd(cmd_base, s.uint(1)), s.uint(1))
    s.store_word(b_post, s.iadd(cmd_base, s.uint(2)), s.uint(1))
    s.end_if()
    s.begin_if(s.ine(s.bit_and(s.shr(tile_mask, lid), s.uint(1)), s.uint(0)))
    var slot_idx = s.atomic_add_word(b_post, s.iadd(tile_base, s.imul(lid, s.uint(4))), s.uint(1))
    var list_idx = s.iadd(
        s.iadd(tile_base, s.uint(UInt32(AAA_SHADE_CLASS_COUNT * 4))),
        s.iadd(s.imul(lid, num_tiles), slot_idx),
    )
    s.store_word(b_post, list_idx, tile_coord)
    s.end_if()
    s.end_if()
    return s.finish()


def aaa_shade_sky_shader(use_tile_list: Bool = True) -> List[UInt32]:
    """Specialized Sky & Nubis Cloud/Celestial Pass (`vis0 == 0`, zero geometry/BSDF/RT overhead)."""
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        enable_ray_query=False,
    )
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    _svgf_mark_readonly_ssbo(s, b_globals)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var vis_samp = s.sampled_image_2d(BIND_AAA_VIS_TEX, is_uint=True)
    var env_cube = s.sampled_image_2d(BIND_AAA_ENV_CUBE, is_cube=True)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)

    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var demod_gi = s.ine(s.push_word(3), s.uint(0))
    var demod_spec = s.ine(s.push_word(4), s.uint(0))
    var spec_in_off = s.push_word(5)

    var pxy = emit_shade_pixel_coords(s, b_post, use_tile_list)
    var px = pxy[0]
    var py = pxy[1]
    s.return_if(s.logical_or(s.uge(px, w_u), s.uge(py, h_u)))

    var vis_uv4 = s.texel_fetch_u2d(vis_samp, s.uvec2(px, py), s.uint(0))
    var vis0 = s.extract_u(vis_uv4, 0)
    s.return_if(s.ine(vis0, s.uint(0)))

    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var r_flags = s.load_word(b_globals, s.uint(99))
    var jit_x = s.load_float(b_globals, s.uint(101))
    var jit_y = s.load_float(b_globals, s.uint(102))

    var fx0 = s.fsub(s.fadd(s.float_from_uint(px), s.float(0.5)), s.fmul(jit_x, s.fmul(fw, s.float(0.5))))
    var fy0 = s.fadd(s.fadd(s.float_from_uint(py), s.float(0.5)), s.fmul(jit_y, s.fmul(fh, s.float(0.5))))
    var ndc_x = s.fsub(s.fmul(s.fdiv(fx0, fw), s.float(2.0)), s.float(1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(s.fdiv(fy0, fh), s.float(2.0)))
    var center_ray = emit_camera_ray(s, b_globals, ndc_x, ndc_y)
    var ray_c = center_ray.direction

    var pix_idx_u = s.iadd(s.imul(py, w_u), px)
    var out_pix_base = s.imul(pix_idx_u, s.uint(8))
    var post_pix_base = s.iadd(s.uint(1024), out_pix_base)
    var spec_pix_base = s.iadd(spec_in_off, s.imul(pix_idx_u, s.uint(4)))
    var is_furnace = s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_FURNACE_WHITE_DOME)), s.uint(0))

    # Single-path sky: HDRI/env cube or furnace dome here; physical sky, clouds & aerial perspective via `SotaAtmosphere`!
    var env_bg = emit_eval_hdri_or_env_sky_spv(
        s, b_globals, env_cube, bindless_arr, ray_c[0], ray_c[1], ray_c[2]
    )
    var bg_r = s.select_f(is_furnace, s.float(1.0), env_bg[0])
    var bg_g = s.select_f(is_furnace, s.float(1.0), env_bg[1])
    var bg_b = s.select_f(is_furnace, s.float(1.0), env_bg[2])
    var bg = emit_background_color(s, b_globals, (bg_r, bg_g, bg_b))

    s.begin_if(demod_gi)
    s.store_float(b_post, post_pix_base, bg[0])
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(1)), bg[1])
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(2)), bg[2])
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(3)), s.float(0.0))
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(4)), s.float(0.0))
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(5)), s.float(0.0))
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(6)), s.float(0.0))
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(7)), s.float(0.0))
    s.end_if()
    s.begin_if(demod_spec)
    var zero_f16 = s.pack_f16x2(s.float(0.0), s.float(0.0))
    var sky_r_f16 = s.pack_f16x2(s.float(0.0), s.float(1.0))
    var sky_t_f16 = s.pack_f16x2(s.float(0.0), s.float(32768.0))
    s.store_word(b_hist, spec_pix_base, zero_f16)
    s.store_word(b_hist, s.iadd(spec_pix_base, s.uint(1)), sky_r_f16)
    s.store_word(b_hist, s.iadd(spec_pix_base, s.uint(2)), zero_f16)
    s.store_word(b_hist, s.iadd(spec_pix_base, s.uint(3)), sky_t_f16)
    s.end_if()
    s.store_float(b_hdr, out_pix_base, s.select_f(demod_gi, s.float(0.0), bg[0]))
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(1)), s.select_f(demod_gi, s.float(0.0), bg[1]))
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(2)), s.select_f(demod_gi, s.float(0.0), bg[2]))
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(3)), s.float(1e6))
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(4)), s.float(0.0))
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(5)), s.float(0.0))
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(6)), s.float(0.0))
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(7)), s.float(0.0))
    return s.finish()


def aaa_shade_unlit_shader(use_tile_list: Bool = True) -> List[UInt32]:
    """Specialized Unlit / UI-In-World VisBuffer Pass (`MAT_DOMAIN_UNLIT_UI`, zero VSM/BSDF/RT overhead)."""
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        enable_ray_query=False,
    )
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_meshlets = s.buffer(BIND_AAA_MESHLETS)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_skinning = s.buffer(BIND_AAA_SKINNING)
    _svgf_mark_readonly_ssbo(s, b_verts)
    _svgf_mark_readonly_ssbo(s, b_indices)
    _svgf_mark_readonly_ssbo(s, b_meshlets)
    _svgf_mark_readonly_ssbo(s, b_instances)
    _svgf_mark_readonly_ssbo(s, b_materials)
    _svgf_mark_readonly_ssbo(s, b_globals)
    _svgf_mark_readonly_ssbo(s, b_skinning)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var vis_samp = s.sampled_image_2d(BIND_AAA_VIS_TEX, is_uint=True)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)

    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var demod_gi = s.ine(s.push_word(3), s.uint(0))
    var demod_spec = s.ine(s.push_word(4), s.uint(0))
    var spec_in_off = s.push_word(5)
    var n_mats_u = s.push_word(8)

    var pxy = emit_shade_pixel_coords(s, b_post, use_tile_list)
    var px = pxy[0]
    var py = pxy[1]
    s.return_if(s.logical_or(s.uge(px, w_u), s.uge(py, h_u)))

    var vis_uv4 = s.texel_fetch_u2d(vis_samp, s.uvec2(px, py), s.uint(0))
    var vis0 = s.extract_u(vis_uv4, 0)
    var vis1 = s.extract_u(vis_uv4, 1)
    s.return_if(s.ieq(vis0, s.uint(0)))

    var mat_id = s.shr(vis1, s.uint(16))
    var pix_cls = emit_classify_material_spv(s, b_materials, mat_id, n_mats_u)
    s.return_if(s.ine(pix_cls, s.uint(UInt32(AAA_SHADE_CLASS_UNLIT))))

    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var cam_x = s.load_float(b_globals, s.uint(32))
    var cam_y = s.load_float(b_globals, s.uint(33))
    var cam_z = s.load_float(b_globals, s.uint(34))
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var r_flags = s.load_word(b_globals, s.uint(99))
    var jit_x = s.load_float(b_globals, s.uint(101))
    var jit_y = s.load_float(b_globals, s.uint(102))

    var fx0 = s.fsub(s.fadd(s.float_from_uint(px), s.float(0.5)), s.fmul(jit_x, s.fmul(fw, s.float(0.5))))
    var fy0 = s.fadd(s.fadd(s.float_from_uint(py), s.float(0.5)), s.fmul(jit_y, s.fmul(fh, s.float(0.5))))
    var ndc_x = s.fsub(s.fmul(s.fdiv(fx0, fw), s.float(2.0)), s.float(1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(s.fdiv(fy0, fh), s.float(2.0)))
    var step_nx = s.fdiv(s.float(2.0), fw)
    var step_ny = s.fneg(s.fdiv(s.float(2.0), fh))

    var center_ray = emit_camera_ray(s, b_globals, ndc_x, ndc_y)
    var ray_c = center_ray.direction
    var neighbor_x = emit_camera_ray(s, b_globals, s.fadd(ndc_x, step_nx), ndc_y)
    var ray_dx = neighbor_x.direction
    var neighbor_y = emit_camera_ray(s, b_globals, ndc_x, s.fadd(ndc_y, step_ny))
    var ray_dy = neighbor_y.direction

    var pix_idx_u = s.iadd(s.imul(py, w_u), px)
    var out_pix_base = s.imul(pix_idx_u, s.uint(8))
    var post_pix_base = s.iadd(s.uint(1024), out_pix_base)
    var spec_pix_base = s.iadd(spec_in_off, s.imul(pix_idx_u, s.uint(4)))
    var is_furnace = s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_FURNACE_WHITE_DOME)), s.uint(0))

    var inst_id = s.bit_or(
        s.shr(vis0, s.uint(22)),
        s.shl(s.bit_and(s.shr(vis1, s.uint(8)), s.uint(0xFF)), s.uint(10)),
    )
    var ml_id = s.isub(s.bit_and(vis0, s.uint(0x3FFFFF)), s.uint(1))
    var local_prim = s.bit_and(vis1, s.uint(0xFF))

    var ml_base = s.imul(ml_id, s.uint(12))
    var first_tri = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(8)))
    var global_tri = s.iadd(first_tri, local_prim)
    var idx_off = s.imul(global_tri, s.uint(3))
    var vi0 = s.load_word(b_indices, idx_off)
    var vi1 = s.load_word(b_indices, s.iadd(idx_off, s.uint(1)))
    var vi2 = s.load_word(b_indices, s.iadd(idx_off, s.uint(2)))
    var v0_off = s.imul(vi0, s.uint(12))
    var v1_off = s.imul(vi1, s.uint(12))
    var v2_off = s.imul(vi2, s.uint(12))

    var inst_base = s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var l0x = s.load_float(b_verts, v0_off); var l0y = s.load_float(b_verts, s.iadd(v0_off, s.uint(1))); var l0z = s.load_float(b_verts, s.iadd(v0_off, s.uint(2)))
    var l1x = s.load_float(b_verts, v1_off); var l1y = s.load_float(b_verts, s.iadd(v1_off, s.uint(1))); var l1z = s.load_float(b_verts, s.iadd(v1_off, s.uint(2)))
    var l2x = s.load_float(b_verts, v2_off); var l2y = s.load_float(b_verts, s.iadd(v2_off, s.uint(1))); var l2z = s.load_float(b_verts, s.iadd(v2_off, s.uint(2)))

    var p0 = emit_mat4_mul_point(s, b_instances, inst_base, l0x, l0y, l0z)
    var p1 = emit_mat4_mul_point(s, b_instances, inst_base, l1x, l1y, l1z)
    var p2 = emit_mat4_mul_point(s, b_instances, inst_base, l2x, l2y, l2z)

    var bary = emit_ray_barycentrics(
        s,
        center_ray.origin[0], center_ray.origin[1], center_ray.origin[2],
        ray_c[0], ray_c[1], ray_c[2],
        ray_dx[0], ray_dx[1], ray_dx[2],
        ray_dy[0], ray_dy[1], ray_dy[2],
        p0[0], p0[1], p0[2],
        p1[0], p1[1], p1[2],
        p2[0], p2[1], p2[2],
        neighbor_x.origin, neighbor_y.origin,
    )
    var b1 = bary[0]
    var b2 = bary[1]
    var b0 = s.fsub(s.fsub(s.float(1.0), b1), b2)

    var wx = s.fma(p0[0], b0, s.fma(p1[0], b1, s.fmul(p2[0], b2)))
    var wy = s.fma(p0[1], b0, s.fma(p1[1], b1, s.fmul(p2[1], b2)))
    var wz = s.fma(p0[2], b0, s.fma(p1[2], b1, s.fmul(p2[2], b2)))
    var loc_x = s.fvar(s.fma(l0x, b0, s.fma(l1x, b1, s.fmul(l2x, b2))))
    var loc_y = s.fvar(s.fma(l0y, b0, s.fma(l1y, b1, s.fmul(l2y, b2))))
    var loc_z = s.fvar(s.fma(l0z, b0, s.fma(l1z, b1, s.fmul(l2z, b2))))

    var inst_flags_u = s.bit_and(s.shr(s.load_word(b_instances, s.iadd(inst_base, s.uint(34))), s.uint(16)), s.uint(1))
    s.begin_if(s.ieq(inst_flags_u, s.uint(1)))
    var skin_first_slot = s.load_word(b_instances, s.iadd(inst_base, s.uint(36)))
    var mesh_first_vtx = s.load_word(b_instances, s.iadd(inst_base, s.uint(37)))
    var lvi0 = s.iadd(skin_first_slot, s.isub(vi0, mesh_first_vtx))
    var lvi1 = s.iadd(skin_first_slot, s.isub(vi1, mesh_first_vtx))
    var lvi2 = s.iadd(skin_first_slot, s.isub(vi2, mesh_first_vtx))
    var raw_spb = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_SKIN_PREV_POS_BASE_WORD)))
    var eff_spb = s.select_u(s.ieq(raw_spb, s.uint(0)), s.uint(UInt32(AAA_SKIN_PREV_POS_BASE)), raw_spb)
    var sp0 = s.iadd(eff_spb, s.imul(lvi0, s.uint(3)))
    var sp1 = s.iadd(eff_spb, s.imul(lvi1, s.uint(3)))
    var sp2 = s.iadd(eff_spb, s.imul(lvi2, s.uint(3)))
    s.store(loc_x, s.fma(s.load_float(b_skinning, sp0), b0, s.fma(s.load_float(b_skinning, sp1), b1, s.fmul(s.load_float(b_skinning, sp2), b2))))
    s.store(loc_y, s.fma(s.load_float(b_skinning, s.iadd(sp0, s.uint(1))), b0, s.fma(s.load_float(b_skinning, s.iadd(sp1, s.uint(1))), b1, s.fmul(s.load_float(b_skinning, s.iadd(sp2, s.uint(1))), b2))))
    s.store(loc_z, s.fma(s.load_float(b_skinning, s.iadd(sp0, s.uint(2))), b0, s.fma(s.load_float(b_skinning, s.iadd(sp1, s.uint(2))), b1, s.fmul(s.load_float(b_skinning, s.iadd(sp2, s.uint(2))), b2))))
    s.end_if()

    var prev_wp = emit_mat4_mul_point(s, b_instances, s.iadd(inst_base, s.uint(16)), s.load_f(loc_x), s.load_f(loc_y), s.load_f(loc_z))
    var prev_clip = emit_mat4_mul_point(s, b_globals, s.uint(16), prev_wp[0], prev_wp[1], prev_wp[2])
    var prev_inv_w = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), prev_clip[3]))
    var prev_u = s.fma(s.fmul(prev_clip[0], prev_inv_w), s.float(0.5), s.float(0.5))
    var prev_v = s.fma(s.fneg(s.fmul(prev_clip[1], prev_inv_w)), s.float(0.5), s.float(0.5))
    var vel_u = s.fsub(s.fdiv(fx0, fw), prev_u)
    var vel_v = s.fsub(s.fdiv(fy0, fh), prev_v)

    var c0x = s.load_float(b_instances, inst_base)
    var c0y = s.load_float(b_instances, s.iadd(inst_base, s.uint(1)))
    var c0z = s.load_float(b_instances, s.iadd(inst_base, s.uint(2)))
    var c1x = s.load_float(b_instances, s.iadd(inst_base, s.uint(4)))
    var c1y = s.load_float(b_instances, s.iadd(inst_base, s.uint(5)))
    var c1z = s.load_float(b_instances, s.iadd(inst_base, s.uint(6)))
    var c2x = s.load_float(b_instances, s.iadd(inst_base, s.uint(8)))
    var c2y = s.load_float(b_instances, s.iadd(inst_base, s.uint(9)))
    var c2z = s.load_float(b_instances, s.iadd(inst_base, s.uint(10)))
    var cof0 = emit_vec3_cross(s, c1x, c1y, c1z, c2x, c2y, c2z)
    var cof1 = emit_vec3_cross(s, c2x, c2y, c2z, c0x, c0y, c0z)
    var cof2 = emit_vec3_cross(s, c0x, c0y, c0z, c1x, c1y, c1z)
    var det_sign = s.select_f(s.flt(emit_vec3_dot(s, c0x, c0y, c0z, cof0[0], cof0[1], cof0[2]), s.float(0.0)), s.float(-1.0), s.float(1.0))

    var n0x = s.load_float(b_verts, s.iadd(v0_off, s.uint(3))); var n0y = s.load_float(b_verts, s.iadd(v0_off, s.uint(4))); var n0z = s.load_float(b_verts, s.iadd(v0_off, s.uint(5)))
    var n1x = s.load_float(b_verts, s.iadd(v1_off, s.uint(3))); var n1y = s.load_float(b_verts, s.iadd(v1_off, s.uint(4))); var n1z = s.load_float(b_verts, s.iadd(v1_off, s.uint(5)))
    var n2x = s.load_float(b_verts, s.iadd(v2_off, s.uint(3))); var n2y = s.load_float(b_verts, s.iadd(v2_off, s.uint(4))); var n2z = s.load_float(b_verts, s.iadd(v2_off, s.uint(5)))
    var ln_x = s.fma(n0x, b0, s.fma(n1x, b1, s.fmul(n2x, b2)))
    var ln_y = s.fma(n0y, b0, s.fma(n1y, b1, s.fmul(n2y, b2)))
    var ln_z = s.fma(n0z, b0, s.fma(n1z, b1, s.fmul(n2z, b2)))
    var wn_geom = emit_vec3_normalize(
        s,
        s.fmul(s.fma(cof0[0], ln_x, s.fma(cof1[0], ln_y, s.fmul(cof2[0], ln_z))), det_sign),
        s.fmul(s.fma(cof0[1], ln_x, s.fma(cof1[1], ln_y, s.fmul(cof2[1], ln_z))), det_sign),
        s.fmul(s.fma(cof0[2], ln_x, s.fma(cof1[2], ln_y, s.fmul(cof2[2], ln_z))), det_sign),
    )

    var u0 = s.load_float(b_verts, s.iadd(v0_off, s.uint(9))); var v0_t = s.load_float(b_verts, s.iadd(v0_off, s.uint(10)))
    var u1 = s.load_float(b_verts, s.iadd(v1_off, s.uint(9))); var v1_t = s.load_float(b_verts, s.iadd(v1_off, s.uint(10)))
    var u2 = s.load_float(b_verts, s.iadd(v2_off, s.uint(9))); var v2_t = s.load_float(b_verts, s.iadd(v2_off, s.uint(10)))
    var uv_u = s.fma(u0, b0, s.fma(u1, b1, s.fmul(u2, b2)))
    var uv_v = s.fma(v0_t, b0, s.fma(v1_t, b1, s.fmul(v2_t, b2)))
    var b0_dx = s.fsub(s.fsub(s.float(1.0), bary[2]), bary[3])
    var b0_dy = s.fsub(s.fsub(s.float(1.0), bary[4]), bary[5])
    var grad_bias_scale = s.exp2(s.load_float(b_globals, s.uint(127)))
    var ddx_u = s.fmul(s.fsub(s.fma(u0, b0_dx, s.fma(u1, bary[2], s.fmul(u2, bary[3]))), uv_u), grad_bias_scale)
    var ddx_v = s.fmul(s.fsub(s.fma(v0_t, b0_dx, s.fma(v1_t, bary[2], s.fmul(v2_t, bary[3]))), uv_v), grad_bias_scale)
    var ddy_u = s.fmul(s.fsub(s.fma(u0, b0_dy, s.fma(u1, bary[4], s.fmul(u2, bary[5]))), uv_u), grad_bias_scale)
    var ddy_v = s.fmul(s.fsub(s.fma(v0_t, b0_dy, s.fma(v1_t, bary[4], s.fmul(v2_t, bary[5]))), uv_v), grad_bias_scale)

    var rel_cam_x = s.fsub(wx, cam_x)
    var rel_cam_y = s.fsub(wy, cam_y)
    var rel_cam_z = s.fsub(wz, cam_z)
    var z_lin = s.nmax(s.float(0.01), emit_vec3_dot(s, rel_cam_x, rel_cam_y, rel_cam_z, fwd_x, fwd_y, fwd_z))
    var cam_dist = s.fsqrt(s.nmax(s.float(1e-6), emit_vec3_dot(s, rel_cam_x, rel_cam_y, rel_cam_z, rel_cam_x, rel_cam_y, rel_cam_z)))

    var m_base = s.imul(mat_id, s.uint(UInt32(AAA_MATERIAL_WORDS)))
    var alb_r = s.fvar(s.load_float(b_materials, m_base))
    var alb_g = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(1))))
    var alb_b = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(2))))
    var em_r_v = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(8))))
    var em_g_v = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(9))))
    var em_b_v = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(10))))
    var t_alb = s.bit_and(s.load_word(b_materials, s.iadd(m_base, s.uint(24))), s.uint(0xFFFF))

    s.begin_if(s.ult(t_alb, s.uint(UInt32(AAA_MAX_BINDLESS))))
    var s_alb = s.sample_bindless_grad(bindless_arr, t_alb, s.vec2(uv_u, uv_v), s.vec2(ddx_u, ddx_v), s.vec2(ddy_u, ddy_v))
    var sa_r = s.extract_f(s_alb, 0)
    var sa_g = s.extract_f(s_alb, 1)
    var sa_b = s.extract_f(s_alb, 2)
    s.store(alb_r, s.fmul(s.load_f(alb_r), sa_r))
    s.store(alb_g, s.fmul(s.load_f(alb_g), sa_g))
    s.store(alb_b, s.fmul(s.load_f(alb_b), sa_b))
    s.store(em_r_v, s.fmul(s.load_f(em_r_v), sa_r))
    s.store(em_g_v, s.fmul(s.load_f(em_g_v), sa_g))
    s.store(em_b_v, s.fmul(s.load_f(em_b_v), sa_b))
    s.end_if()

    var meta0 = s.load_word(b_verts, s.iadd(v0_off, s.uint(11)))
    var meta1 = s.load_word(b_verts, s.iadd(v1_off, s.uint(11)))
    var meta2 = s.load_word(b_verts, s.iadd(v2_off, s.uint(11)))
    var vc0 = emit_decode_vertex_color_rgb_spv(s, meta0, is_furnace)
    var vc1 = emit_decode_vertex_color_rgb_spv(s, meta1, is_furnace)
    var vc2 = emit_decode_vertex_color_rgb_spv(s, meta2, is_furnace)
    var vcr = s.fma(vc0[0], b0, s.fma(vc1[0], b1, s.fmul(vc2[0], b2)))
    var vcg = s.fma(vc0[1], b0, s.fma(vc1[1], b1, s.fmul(vc2[1], b2)))
    var vcb = s.fma(vc0[2], b0, s.fma(vc1[2], b1, s.fmul(vc2[2], b2)))

    var ur = s.fmul(s.fadd(s.load_f(alb_r), s.load_f(em_r_v)), vcr)
    var ug = s.fmul(s.fadd(s.load_f(alb_g), s.load_f(em_g_v)), vcg)
    var ub = s.fmul(s.fadd(s.load_f(alb_b), s.load_f(em_b_v)), vcb)
    # Aerial perspective is applied single-path by `SotaAtmosphere` (`sota_atmo_record_apply`).
    _ = cam_dist
    s.begin_if(demod_spec)
    var zero_f16 = s.pack_f16x2(s.float(0.0), s.float(0.0))
    var rough_f16 = s.pack_f16x2(s.float(0.0), s.float(1.0))
    var dist_f16 = s.pack_f16x2(s.float(0.0), s.float(32768.0))
    s.store_word(b_hist, spec_pix_base, zero_f16)
    s.store_word(b_hist, s.iadd(spec_pix_base, s.uint(1)), rough_f16)
    s.store_word(b_hist, s.iadd(spec_pix_base, s.uint(2)), zero_f16)
    s.store_word(b_hist, s.iadd(spec_pix_base, s.uint(3)), dist_f16)
    s.end_if()
    s.begin_if(demod_gi)
    s.store_float(b_post, post_pix_base, ur)
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(1)), ug)
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(2)), ub)
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(3)), s.float(0.0))
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(4)), s.float(0.0))
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(5)), s.float(0.0))
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(6)), vel_u)
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(7)), vel_v)
    s.end_if()
    s.store_float(b_hdr, out_pix_base, ur)
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(1)), ug)
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(2)), ub)
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(3)), z_lin)
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(4)), vel_u)
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(5)), vel_v)
    var oct_u = emit_oct_encode_normal_spv(s, wn_geom[0], wn_geom[1], wn_geom[2])
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(6)), oct_u[0])
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(7)), oct_u[1])
    return s.finish()


def aaa_deferred_shade_shader(enable_ray_query: Bool) -> List[UInt32]:
    """Legacy monolithic wrapper preserved for existing SPIR-V validation tests."""
    return aaa_deferred_shade_class_shader(enable_ray_query, AAA_SHADE_CLASS_ALL, use_tile_list=False)


def aaa_deferred_shade_class_shader(
    enable_ray_query: Bool,
    shade_class: Int,
    use_tile_list: Bool = True,
    packed_meshlets: Bool = False,
    compact_raster: Bool = False,
) -> List[UInt32]:
    """Specialized AAA Deferred `VisBuffer` Compute Material & Lighting Shader for `shade_class`
    (`STANDARD_PBR`, `FOLIAGE_SSS`, `COMPLEX`, or `ALL`). Supports direct `PackedMeshletBuffer`
    unpacking when `packed_meshlets=True` (#065) and lean compact raster mode when `compact_raster=True`."""
    var is_all = shade_class == AAA_SHADE_CLASS_ALL
    var def_terrain = (not compact_raster) and (is_all or (shade_class == AAA_SHADE_CLASS_STANDARD_PBR))
    return aaa_deferred_shade_class_shader_tuned(
        enable_ray_query=(False if compact_raster else enable_ray_query),
        shade_class=shade_class,
        use_tile_list=use_tile_list,
        packed_meshlets=packed_meshlets,
        enable_terrain=def_terrain,
        enable_decals=(not compact_raster),
        enable_pom=(not compact_raster),
        enable_contact_shadow=(not compact_raster),
        enable_probes=(not compact_raster),
        enable_weather_masks=(not compact_raster),
        enable_float16=False,
    )


def aaa_deferred_shade_pbr_raster_fast_shader(
    use_tile_list: Bool = True,
    packed_meshlets: Bool = False,
    enable_float16: Bool = False,
) -> List[UInt32]:
    """Ultra-lean non-RT `STANDARD_PBR` raster shader with zero terrain splat, decals, POM, contact shadows,
    local probes, or weather masks — maximizes Blackwell occupancy on pure PBR scenes like Sponza!"""
    return aaa_deferred_shade_class_shader_tuned(
        enable_ray_query=False,
        shade_class=AAA_SHADE_CLASS_STANDARD_PBR,
        use_tile_list=use_tile_list,
        packed_meshlets=packed_meshlets,
        enable_terrain=False,
        enable_decals=False,
        enable_pom=False,
        enable_contact_shadow=False,
        enable_probes=False,
        enable_weather_masks=False,
        enable_float16=enable_float16,
    )


def aaa_deferred_shade_class_shader_tuned(
    enable_ray_query: Bool,
    shade_class: Int,
    use_tile_list: Bool = True,
    packed_meshlets: Bool = False,
    enable_terrain: Bool = False,
    enable_decals: Bool = True,
    enable_pom: Bool = True,
    enable_contact_shadow: Bool = True,
    enable_probes: Bool = True,
    enable_weather_masks: Bool = True,
    enable_float16: Bool = False,
) -> List[UInt32]:
    """Compile-time feature-gated AAA Deferred `VisBuffer` Compute Material & Lighting Shader.
    Gates optional subsystems (terrain splatting, OBB decals, 6-step POM, contact shadows,
    local reflection probes, weather/shoreline masks, and optional `Float16` color narrowing)
    to slash register pressure and increase SM warp occupancy."""
    var is_all = shade_class == AAA_SHADE_CLASS_ALL
    var emit_terrain = enable_terrain and (is_all or (shade_class == AAA_SHADE_CLASS_STANDARD_PBR))
    var emit_clearcoat = is_all or (shade_class == AAA_SHADE_CLASS_COMPLEX)
    var emit_iridescence = is_all or (shade_class == AAA_SHADE_CLASS_COMPLEX)
    var emit_sheen = is_all or (shade_class == AAA_SHADE_CLASS_COMPLEX)
    var emit_sss = is_all or (shade_class == AAA_SHADE_CLASS_FOLIAGE_SSS) or (shade_class == AAA_SHADE_CLASS_COMPLEX)
    var emit_wetness = is_all or (shade_class == AAA_SHADE_CLASS_COMPLEX)
    var emit_parallax = is_all or (shade_class == AAA_SHADE_CLASS_COMPLEX)

    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=True,
        enable_ray_query=enable_ray_query,
        enable_float16=enable_float16,
    )
    var pre = emit_visbuffer_shade_preamble(
        s,
        enable_ray_query,
        shade_class,
        use_tile_list=use_tile_list,
        packed_meshlets=packed_meshlets,
        enable_pom=enable_pom,
    )
    var b_materials = pre.b_materials
    var b_globals = pre.b_globals
    var bindless_arr = pre.bindless_arr
    var is_furnace = pre.is_furnace
    var mat_id = pre.mat_id
    var b0 = pre.b0
    var b1 = pre.b1
    var b2 = pre.b2
    var wx = pre.wx
    var wy = pre.wy
    var wz = pre.wz
    var uv_u = pre.uv_u
    var uv_v = pre.uv_v
    var ddx_u = pre.ddx_u
    var ddx_v = pre.ddx_v
    var ddy_u = pre.ddy_u
    var ddy_v = pre.ddy_v
    var meta0 = pre.meta0
    var meta1 = pre.meta1
    var meta2 = pre.meta2

    # Load Enterprise BSDF Material + Bindless `BC7` / `BC5` Hardware Anisotropic Textures!
    # Gate optional multi-lobe material fields so `STANDARD_PBR` skips 12 dead `b_materials` SSBO loads!
    var m_base = s.imul(mat_id, s.uint(UInt32(AAA_MATERIAL_WORDS)))
    var alb_r = s.fvar(s.load_float(b_materials, m_base))
    var alb_g = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(1))))
    var alb_b = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(2))))
    var spec_fac_v = s.fvar(s.fabs(s.load_float(b_materials, s.iadd(m_base, s.uint(3)))))
    var rough = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(4))))
    var metal = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(5))))
    var zero_f = s.float(0.0)
    var ccoat = s.load_float(b_materials, s.iadd(m_base, s.uint(6))) if emit_clearcoat else zero_f
    var ccoat_r_v = s.fvar(s.fabs(s.load_float(b_materials, s.iadd(m_base, s.uint(7)))) if emit_clearcoat else s.float(0.1))
    var em_r_v = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(8))))
    var em_g_v = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(9))))
    var em_b_v = s.fvar(s.load_float(b_materials, s.iadd(m_base, s.uint(10))))
    var raw_det_scale = s.load_float(b_materials, s.iadd(m_base, s.uint(11)))
    var is_wet_road_mat = s.flt(raw_det_scale, zero_f) if emit_wetness else s.ieq(s.uint(1), s.uint(0))
    var det_scale = s.fabs(raw_det_scale)
    var det_str = s.load_float(b_materials, s.iadd(m_base, s.uint(12)))
    var irid_w = s.load_float(b_materials, s.iadd(m_base, s.uint(13))) if emit_iridescence else zero_f
    var irid_nm = s.load_float(b_materials, s.iadd(m_base, s.uint(14))) if emit_iridescence else zero_f
    var irid_ior = s.load_float(b_materials, s.iadd(m_base, s.uint(15))) if emit_iridescence else s.float(1.3)
    var sh_r = s.load_float(b_materials, s.iadd(m_base, s.uint(16))) if emit_sheen else zero_f
    var sh_g = s.load_float(b_materials, s.iadd(m_base, s.uint(17))) if emit_sheen else zero_f
    var sh_b = s.load_float(b_materials, s.iadd(m_base, s.uint(18))) if emit_sheen else zero_f
    var sh_rough = s.fabs(s.load_float(b_materials, s.iadd(m_base, s.uint(19)))) if emit_sheen else s.float(0.5)
    var sss_r = s.load_float(b_materials, s.iadd(m_base, s.uint(20))) if emit_sss else zero_f
    var sss_g = s.load_float(b_materials, s.iadd(m_base, s.uint(21))) if emit_sss else zero_f
    var sss_b = s.load_float(b_materials, s.iadd(m_base, s.uint(22))) if emit_sss else zero_f
    var tex_pack = s.load_word(b_materials, s.iadd(m_base, s.uint(23))) if emit_parallax else s.uint(0)
    var tex_ids = emit_decode_material_tex_ids(s, b_materials, m_base)
    var t_alb = tex_ids[0]
    var t_nrm = tex_ids[1]
    var t_orm = tex_ids[2]
    var t_det = tex_ids[3]
    var has_int_parallax = (
        s.ine(s.bit_and(tex_pack, s.uint(AAA_MAT_INTERIOR_PARALLAX)), s.uint(0))
        if emit_parallax
        else s.ieq(s.uint(1), s.uint(0))
    )
    var max_bindless_u = s.uint(UInt32(AAA_MAX_BINDLESS))
    var max_splat_base_u = s.uint(UInt32(AAA_MAX_BINDLESS - 8))
    var max_bindless_last_u = s.uint(UInt32(AAA_MAX_BINDLESS - 1))

    var mat_ao = s.fvar(pre.vtx_ao)

    var uv_vec = s.vec2(uv_u, uv_v)
    var ddx_vec = s.vec2(ddx_u, ddx_v)
    var ddy_vec = s.vec2(ddy_u, ddy_v)

    var tn_x = s.fvar(s.float(0.0))
    var tn_y = s.fvar(s.float(0.0))
    var tn_z = s.fvar(s.float(1.0))
    var road_paint_orm_v = s.fvar(s.float(-1.0))

    # 4-Layer Frostbite Height-Modulated Terrain Splatting (`(meta0 & 2) != 0`) vs Standard Mesh
    if emit_terrain:
        var is_terrain_splat = s.ine(s.bit_and(meta0, s.uint(2)), s.uint(0))
        var tc_active = s.ine(
            s.bit_and(s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_TERRAIN_META_WORD))), s.uint(1)),
            s.uint(0),
        )
        s.begin_if(s.logical_and(is_terrain_splat, s.logical_or(s.ult(t_alb, max_splat_base_u), tc_active)))
        var inv255 = s.float(1.0 / 255.0)
        var w_sand = s.fmul(s.fma(s.float_from_uint(s.bit_and(s.shr(meta0, s.uint(8)), s.uint(0xFF))), b0, s.fma(s.float_from_uint(s.bit_and(s.shr(meta1, s.uint(8)), s.uint(0xFF))), b1, s.fmul(s.float_from_uint(s.bit_and(s.shr(meta2, s.uint(8)), s.uint(0xFF))), b2))), inv255)
        var w_rock = s.fmul(s.fma(s.float_from_uint(s.bit_and(s.shr(meta0, s.uint(16)), s.uint(0xFF))), b0, s.fma(s.float_from_uint(s.bit_and(s.shr(meta1, s.uint(16)), s.uint(0xFF))), b1, s.fmul(s.float_from_uint(s.bit_and(s.shr(meta2, s.uint(16)), s.uint(0xFF))), b2))), inv255)
        var w_cobb = s.fmul(s.fma(s.float_from_uint(s.shr(meta0, s.uint(24))), b0, s.fma(s.float_from_uint(s.shr(meta1, s.uint(24))), b1, s.fmul(s.float_from_uint(s.shr(meta2, s.uint(24))), b2))), inv255)
        var w_gras = s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fadd(w_sand, s.fadd(w_rock, w_cobb))))

        var w_arr = [w_gras, w_sand, w_rock, w_cobb]
        var r_arr = [s.float(0.82), s.float(0.64), s.float(0.74), s.float(0.48)]
        var proc_r = [Float32(0.18), Float32(0.52), Float32(0.32), Float32(0.74)]
        var proc_g = [Float32(0.34), Float32(0.45), Float32(0.31), Float32(0.77)]
        var proc_b = [Float32(0.11), Float32(0.28), Float32(0.30), Float32(0.82)]
        var ar_k = List[UInt32]()
        var ag_k = List[UInt32]()
        var ab_k = List[UInt32]()
        var hk_arr = List[UInt32]()
        for k_sp in range(4):
            var clip_alb_pk = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_TERRAIN_CLIPMAP_WORD + 8 + (k_sp >> 1))))
            var clip_alb_slot = s.bit_and(s.shr(clip_alb_pk, s.uint(UInt32((k_sp & 1) * 16))), s.uint(0xFFFF))
            var has_clip_alb = s.logical_and(tc_active, s.ult(clip_alb_slot, max_bindless_u))
            var has_legacy_alb = s.ult(t_alb, max_splat_base_u)
            var lr_k_v = s.fvar(s.float(proc_r[k_sp]))
            var lg_k_v = s.fvar(s.float(proc_g[k_sp]))
            var lb_k_v = s.fvar(s.float(proc_b[k_sp]))
            var h_bias_v = s.fvar(s.float(0.0))
            s.begin_if(s.logical_or(has_clip_alb, has_legacy_alb))
            var legacy_slot_a = s.umin(max_bindless_last_u, s.iadd(t_alb, s.uint(UInt32(k_sp * 2))))
            var slot_a = s.select_u(has_clip_alb, clip_alb_slot, legacy_slot_a)
            var s_sp = s.sample_bindless_grad(bindless_arr, slot_a, uv_vec, ddx_vec, ddy_vec)
            s.store(lr_k_v, s.extract_f(s_sp, 0))
            s.store(lg_k_v, s.extract_f(s_sp, 1))
            s.store(lb_k_v, s.extract_f(s_sp, 2))
            s.store(h_bias_v, s.extract_f(s_sp, 3))
            s.end_if()
            var lr_k = s.load_f(lr_k_v)
            var lg_k = s.load_f(lg_k_v)
            var lb_k = s.load_f(lb_k_v)
            if k_sp == 0:
                # Macro park lawn-mower stripes + 26m/68m chlorophyll FBM (zero grass tiling repetition!)
                var mow = s.fmul(s.fsin(s.fmul(s.fma(wx, s.float(0.78), s.fmul(wz, s.float(0.62))), s.float(1.95))), s.float(0.055))
                var ch_a = s.fmul(s.fsin(s.fma(wx, s.float(0.095), s.fmul(wz, s.float(0.072)))), s.fcos(s.fma(wx, s.float(-0.061), s.fmul(wz, s.float(0.108)))))
                var ch_b = s.fmul(s.fsin(s.fma(wx, s.float(0.240), s.fmul(wz, s.float(-0.195)))), s.float(0.45))
                var ch_m = s.nclamp(s.fma(ch_a, s.float(0.65), ch_b), s.float(-1.0), s.float(1.0))
                var gr_mr = s.select_f(is_furnace, s.float(1.0), s.fma(ch_m, s.float(-0.07), s.fadd(s.float(1.0), mow)))
                var gr_mg = s.select_f(is_furnace, s.float(1.0), s.fma(ch_m, s.float(0.09), s.fadd(s.float(1.0), mow)))
                var gr_mb = s.select_f(is_furnace, s.float(1.0), s.fma(ch_m, s.float(0.03), s.fadd(s.float(1.0), s.fmul(mow, s.float(0.7)))))
                lr_k = s.fmul(lr_k, gr_mr)
                lg_k = s.fmul(lg_k, gr_mg)
                lb_k = s.fmul(lb_k, gr_mb)
            ar_k.append(lr_k)
            ag_k.append(lg_k)
            ab_k.append(lb_k)
            var h_raw = s.fadd(w_arr[k_sp], s.load_f(h_bias_v))
            hk_arr.append(s.select_f(s.fgt(w_arr[k_sp], s.float(0.002)), h_raw, s.float(-10.0)))

        var h_max = s.nmax(s.nmax(hk_arr[0], hk_arr[1]), s.nmax(hk_arr[2], hk_arr[3]))
        var tw_arr = List[UInt32]()
        for k_sp in range(4):
            var dh = s.nmax(s.float(0.0), s.fadd(s.fsub(hk_arr[k_sp], h_max), s.float(0.16)))
            var tw = s.select_f(s.fgt(w_arr[k_sp], s.float(0.002)), s.fmul(dh, dh), s.float(0.0))
            tw_arr.append(tw)
        var inv_tw = s.fdiv(s.float(1.0), s.nmax(s.float(1e-5), s.fadd(s.fadd(tw_arr[0], tw_arr[1]), s.fadd(tw_arr[2], tw_arr[3]))))
        var nw0 = s.fmul(tw_arr[0], inv_tw); var nw1 = s.fmul(tw_arr[1], inv_tw)
        var nw2 = s.fmul(tw_arr[2], inv_tw); var nw3 = s.fmul(tw_arr[3], inv_tw)
        var nw_list = [nw0, nw1, nw2, nw3]

        var sp_ar = s.fma(ar_k[0], nw0, s.fma(ar_k[1], nw1, s.fma(ar_k[2], nw2, s.fmul(ar_k[3], nw3))))
        var sp_ag = s.fma(ag_k[0], nw0, s.fma(ag_k[1], nw1, s.fma(ag_k[2], nw2, s.fmul(ag_k[3], nw3))))
        var sp_ab = s.fma(ab_k[0], nw0, s.fma(ab_k[1], nw1, s.fma(ab_k[2], nw2, s.fmul(ab_k[3], nw3))))
        var sp_rg = s.fma(r_arr[0], nw0, s.fma(r_arr[1], nw1, s.fma(r_arr[2], nw2, s.fmul(r_arr[3], nw3))))
        s.store(alb_r, s.fmul(s.load_f(alb_r), sp_ar))
        s.store(alb_g, s.fmul(s.load_f(alb_g), sp_ag))
        s.store(alb_b, s.fmul(s.load_f(alb_b), sp_ab))
        s.store(rough, s.nclamp(sp_rg, s.float(0.04), s.float(1.0)))

        s.begin_if(s.logical_or(s.ult(t_nrm, max_splat_base_u), tc_active))
        var acc_nx = s.fvar(s.float(0.0))
        var acc_ny = s.fvar(s.float(0.0))
        var acc_nz = s.fvar(s.float(0.0))
        for k_sp in range(4):
            var clip_nrm_pk = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_TERRAIN_CLIPMAP_WORD + 10 + (k_sp >> 1))))
            var clip_nrm_slot = s.bit_and(s.shr(clip_nrm_pk, s.uint(UInt32((k_sp & 1) * 16))), s.uint(0xFFFF))
            var has_clip_nrm = s.logical_and(tc_active, s.ult(clip_nrm_slot, max_bindless_u))
            var has_legacy_nrm = s.ult(t_nrm, max_splat_base_u)
            s.begin_if(s.logical_and(s.fgt(nw_list[k_sp], s.float(0.01)), s.logical_or(has_clip_nrm, has_legacy_nrm)))
            var legacy_slot_n = s.umin(max_bindless_last_u, s.iadd(t_nrm, s.uint(UInt32(k_sp * 2))))
            var slot_n = s.select_u(has_clip_nrm, clip_nrm_slot, legacy_slot_n)
            var sn_sp = s.sample_bindless_grad(bindless_arr, slot_n, uv_vec, ddx_vec, ddy_vec)
            var snx = s.fma(s.extract_f(sn_sp, 0), s.float(2.0), s.float(-1.0))
            var sny = s.fma(s.extract_f(sn_sp, 1), s.float(2.0), s.float(-1.0))
            var snz = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fma(snx, snx, s.fmul(sny, sny)))))
            s.store(acc_nx, s.fma(snx, nw_list[k_sp], s.load_f(acc_nx)))
            s.store(acc_ny, s.fma(sny, nw_list[k_sp], s.load_f(acc_ny)))
            s.store(acc_nz, s.fma(snz, nw_list[k_sp], s.load_f(acc_nz)))
            s.begin_else()
            s.store(acc_nz, s.fadd(s.load_f(acc_nz), nw_list[k_sp]))
            s.end_if()
        var sp_tn = emit_vec3_normalize(s, s.load_f(acc_nx), s.load_f(acc_ny), s.nmax(s.float(0.05), s.load_f(acc_nz)))
        s.store(tn_x, sp_tn[0]); s.store(tn_y, sp_tn[1]); s.store(tn_z, sp_tn[2])
        s.end_if()

        s.begin_else()

    s.begin_if(s.ult(t_alb, max_bindless_u))
    var s_alb = s.sample_bindless_grad(bindless_arr, t_alb, uv_vec, ddx_vec, ddy_vec)
    var sa_r = s.extract_f(s_alb, 0)
    var sa_g = s.extract_f(s_alb, 1)
    var sa_b = s.extract_f(s_alb, 2)
    s.store(alb_r, s.fmul(s.load_f(alb_r), sa_r))
    s.store(alb_g, s.fmul(s.load_f(alb_g), sa_g))
    s.store(alb_b, s.fmul(s.load_f(alb_b), sa_b))
    s.store(em_r_v, s.fmul(s.load_f(em_r_v), sa_r))
    s.store(em_g_v, s.fmul(s.load_f(em_g_v), sa_g))
    s.store(em_b_v, s.fmul(s.load_f(em_b_v), sa_b))
    s.end_if()

    # 24-Bit sRGB Vertex Color (`vertex_words[11][8..31]`) multiplied into BOTH `alb_rgb` and `em_rgb`!
    var vc0 = emit_decode_vertex_color_rgb_spv(s, meta0, is_furnace)
    var vc1 = emit_decode_vertex_color_rgb_spv(s, meta1, is_furnace)
    var vc2 = emit_decode_vertex_color_rgb_spv(s, meta2, is_furnace)
    var vcr = s.fma(vc0[0], b0, s.fma(vc1[0], b1, s.fmul(vc2[0], b2)))
    var vcg = s.fma(vc0[1], b0, s.fma(vc1[1], b1, s.fmul(vc2[1], b2)))
    var vcb = s.fma(vc0[2], b0, s.fma(vc1[2], b1, s.fmul(vc2[2], b2)))
    s.store(alb_r, s.fmul(s.load_f(alb_r), vcr))
    s.store(alb_g, s.fmul(s.load_f(alb_g), vcg))
    s.store(alb_b, s.fmul(s.load_f(alb_b), vcb))
    s.store(em_r_v, s.fmul(s.load_f(em_r_v), vcr))
    s.store(em_g_v, s.fmul(s.load_f(em_g_v), vcg))
    s.store(em_b_v, s.fmul(s.load_f(em_b_v), vcb))

    s.begin_if(s.ult(t_orm, max_bindless_u))
    var s_orm = s.sample_bindless_grad(bindless_arr, t_orm, uv_vec, ddx_vec, ddy_vec)
    s.store(mat_ao, s.fmul(s.load_f(mat_ao), s.extract_f(s_orm, 0)))
    s.store(rough, s.nclamp(s.fmul(s.load_f(rough), s.extract_f(s_orm, 1)), s.float(0.04), s.float(1.0)))
    var orm_b = s.extract_f(s_orm, 2)
    if emit_wetness:
        s.begin_if(is_wet_road_mat)
        # On road materials, `ORM.b` carries explicit thermoplastic lane-paint mask (`metal = 0.0`)!
        s.store(road_paint_orm_v, orm_b)
        s.store(metal, s.float(0.0))
        s.begin_else()
        s.store(metal, s.nclamp(s.fmul(s.load_f(metal), orm_b), s.float(0.0), s.float(1.0)))
        s.end_if()
    else:
        s.store(metal, s.nclamp(s.fmul(s.load_f(metal), orm_b), s.float(0.0), s.float(1.0)))
    s.end_if()

    # Macro + Micro-Detail BC5 Tangent Normal Mapping (`RNM`)
    s.begin_if(s.ult(t_nrm, max_bindless_u))
    var s_nrm = s.sample_bindless_grad(bindless_arr, t_nrm, uv_vec, ddx_vec, ddy_vec)
    var mx = s.fma(s.extract_f(s_nrm, 0), s.float(2.0), s.float(-1.0))
    var my = s.fma(s.extract_f(s_nrm, 1), s.float(2.0), s.float(-1.0))
    var mz = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fma(mx, mx, s.fmul(my, my)))))
    s.store(tn_x, mx); s.store(tn_y, my); s.store(tn_z, mz)
    s.end_if()

    var has_det_nrm = (
        s.logical_and(
            s.logical_not(has_int_parallax),
            s.logical_and(s.ult(t_det, max_bindless_u), s.fgt(det_str, s.float(0.001))),
        )
        if emit_parallax
        else s.logical_and(s.ult(t_det, max_bindless_u), s.fgt(det_str, s.float(0.001)))
    )
    s.begin_if(has_det_nrm)
    var det_uv = s.vec2(s.fmul(uv_u, det_scale), s.fmul(uv_v, det_scale))
    var det_ddx = s.vec2(s.fmul(ddx_u, det_scale), s.fmul(ddx_v, det_scale))
    var det_ddy = s.vec2(s.fmul(ddy_u, det_scale), s.fmul(ddy_v, det_scale))
    var s_det = s.sample_bindless_grad(bindless_arr, t_det, det_uv, det_ddx, det_ddy)
    var dx_n = s.fma(s.extract_f(s_det, 0), s.float(2.0), s.float(-1.0))
    var dy_n = s.fma(s.extract_f(s_det, 1), s.float(2.0), s.float(-1.0))
    var dz_n = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fma(dx_n, dx_n, s.fmul(dy_n, dy_n)))))
    var rnm = emit_rnm_blend(s, s.load_f(tn_x), s.load_f(tn_y), s.load_f(tn_z), dx_n, dy_n, dz_n, det_str)
    s.store(tn_x, rnm[0]); s.store(tn_y, rnm[1]); s.store(tn_z, rnm[2])
    s.end_if()
    if emit_terrain:
        s.end_if()

    emit_visbuffer_shade_lighting_and_output(
        s,
        pre,
        wx,
        wy,
        wz,
        alb_r,
        alb_g,
        alb_b,
        spec_fac_v,
        rough,
        metal,
        ccoat,
        ccoat_r_v,
        em_r_v,
        em_g_v,
        em_b_v,
        det_scale,
        det_str,
        irid_w,
        irid_nm,
        irid_ior,
        sh_r,
        sh_g,
        sh_b,
        sh_rough,
        sss_r,
        sss_g,
        sss_b,
        tn_x,
        tn_y,
        tn_z,
        mat_ao,
        is_wet_road_mat,
        road_paint_orm_v,
        has_int_parallax,
        t_det,
        enable_ray_query,
        is_all,
        emit_clearcoat,
        emit_iridescence,
        emit_sheen,
        emit_sss,
        emit_wetness,
        emit_parallax,
        enable_decals=enable_decals,
        enable_contact_shadow=enable_contact_shadow,
        enable_probes=enable_probes,
        enable_weather_masks=enable_weather_masks,
        enable_float16=enable_float16,
    )

    return s.finish()


def svgf_temporal_reproject_shader() -> List[UInt32]:
    """Pass 1: SVGF Temporal Reprojection & Moments Accumulation authored strictly in Pure-Mojo `ShaderDsl(ir_only=True)`
    using native `IR_OP_PACK_F16X2` / `IR_OP_UNPACK_F16X2` (#010).
    Push[0] = w_u, Push[1] = h_u, Push[2] = hist_in_words, Push[3] = hist_out_words, Push[4] = frame_index, Push[5] enables slope-aware rejection under jitter.
    """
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
        min_u,
        pack_f16x2,
        select_u,
        select_f,
        select_vec3,
        unpack_f16x2,
    )

    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS, ir_only=True)
    var b_hdr = dsl.buffer[8](BIND_AAA_HDR_OUT)
    var b_hist = dsl.buffer[1](BIND_AAA_HISTORY)

    var px = dsl.global_id_x()
    var py = dsl.global_id_y()
    var w_u = dsl.push_u32(0)
    var h_u = dsl.push_u32(1)
    var hist_in_off = dsl.push_u32(2)
    var hist_out_off = dsl.push_u32(3)
    var frame_idx = dsl.push_u32(4)
    var hist_cap_raw = dsl.push_f32(6)
    var hist_cap = select_f(hist_cap_raw.gt(0.5), hist_cap_raw, dsl.f32(24.0))
    dsl.return_if(px.ge(w_u) | py.ge(h_u))

    var pix_idx = py * w_u + px
    var c_base = b_hdr.base_word(pix_idx)

    var cur_rgb = b_hdr.load_vec3(c_base)
    var cur_z = b_hdr.load_f32(c_base + 3)
    var vel_u = b_hdr.load_f32(c_base + 4)
    var vel_v = b_hdr.load_f32(c_base + 5)
    var cur_nx = b_hdr.load_f32(c_base + 6)
    var cur_ny = b_hdr.load_f32(c_base + 7)

    var luma_weights = dsl.vec3_const(0.2126, 0.7152, 0.0722)
    var cur_luma = dot(cur_rgb, luma_weights)
    var cur_luma_sq = cur_luma * cur_luma

    var fw = w_u.to_f32()
    var fh = h_u.to_f32()
    var cur_u = (px.to_f32() + dsl.f32(0.5)) / fw
    var cur_v = (py.to_f32() + dsl.f32(0.5)) / fh
    var prev_u = cur_u - vel_u
    var prev_v = cur_v - vel_v

    var in_bounds = prev_u.ge(0.0) & prev_u.lt(1.0) & prev_v.ge(0.0) & prev_v.lt(1.0) & frame_idx.ne(0)

    # 2x2 geometry-weighted bilinear history validation using packed 2D octahedral normals in slot `[+7]`
    var hfx = clamp_f(prev_u * fw - dsl.f32(0.5), dsl.f32(0.0), fw - dsl.f32(1.0))
    var hfy = clamp_f(prev_v * fh - dsl.f32(0.5), dsl.f32(0.0), fh - dsl.f32(1.0))
    var hx0 = floor_f(hfx).saturate_u32()
    var hy0 = floor_f(hfy).saturate_u32()
    var hx1 = min_u(w_u - 1, hx0 + 1)
    var hy1 = min_u(h_u - 1, hy0 + 1)
    var tx_f = clamp_f(hfx - floor_f(hfx), dsl.f32(0.0), dsl.f32(1.0))
    var ty_f = clamp_f(hfy - floor_f(hfy), dsl.f32(0.0), dsl.f32(1.0))
    var ox_f = dsl.f32(1.0) - tx_f
    var oy_f = dsl.f32(1.0) - ty_f

    var tolerance = dsl.var_f32(max_f(cur_z * 0.012, 0.0096))
    dsl.if_then(dsl.push_u32(5).ne(0))
    # A bilinear history fetch can legitimately move along a sloped surface.
    # Use the shallower side on each axis to avoid widening across a silhouette.
    var xl = select_u(px.ge(1), px - 1, px)
    var xr = min_u(w_u - 1, px + 1)
    var yu = select_u(py.ge(1), py - 1, py)
    var yd = min_u(h_u - 1, py + 1)
    var dx = min_f(abs_f(b_hdr.load_f32(b_hdr.base_word(py * w_u + xl) + 3) - cur_z),
                   abs_f(b_hdr.load_f32(b_hdr.base_word(py * w_u + xr) + 3) - cur_z))
    var dy = min_f(abs_f(b_hdr.load_f32(b_hdr.base_word(yu * w_u + px) + 3) - cur_z),
                   abs_f(b_hdr.load_f32(b_hdr.base_word(yd * w_u + px) + 3) - cur_z))
    tolerance.set(tolerance.get() + min_f(dx + dy, cur_z * 0.25) * 1.5)
    dsl.end_if()
    var tol_v = tolerance.get()

    var acc_rgb = dsl.var_vec3(dsl.vec3_const(0.0, 0.0, 0.0))
    var acc_len = dsl.var_f32_const(0.0)
    var acc_m1 = dsl.var_f32_const(0.0)
    var acc_m2 = dsl.var_f32_const(0.0)
    var acc_w = dsl.var_f32_const(0.0)
    var c_xs = [hx0, hx1, hx0, hx1]
    var c_ys = [hy0, hy0, hy1, hy1]
    var c_ws = [ox_f * oy_f, tx_f * oy_f, ox_f * ty_f, tx_f * ty_f]
    for ci in range(4):
        var cb = hist_in_off + (c_ys[ci] * w_u + c_xs[ci]) * dsl.u32(8)
        var cz_p = b_hist.load_f32(cb + 6)
        var oct_pk = b_hist.load_u32(cb + 7)
        var oct_unp = unpack_f16x2(oct_pk)
        var pnx_c = oct_unp[0]
        var pny_c = oct_unp[1]
        var nd_c = abs_f(cur_nx - pnx_c) + abs_f(cur_ny - pny_c)
        var tap_ok = in_bounds & abs_f(cur_z - cz_p).lt(tol_v) & nd_c.lt(0.32) & cur_z.lt(1e5)
        var tw = select_f(tap_ok, c_ws[ci], dsl.f32(0.0))
        acc_rgb.set(acc_rgb.get() + b_hist.load_vec3(cb) * tw)
        acc_len.set(acc_len.get() + b_hist.load_f32(cb + 3) * tw)
        acc_m1.set(acc_m1.get() + b_hist.load_f32(cb + 4) * tw)
        acc_m2.set(acc_m2.get() + b_hist.load_f32(cb + 5) * tw)
        acc_w.set(acc_w.get() + tw)

    var w_tot = acc_w.get()
    var is_consistent = w_tot.gt(1e-4)

    var res_rgb = dsl.var_vec3(cur_rgb)
    var res_m1 = dsl.var_f32(cur_luma)
    var res_m2 = dsl.var_f32(cur_luma_sq)
    var res_len = dsl.var_f32_const(1.0)

    dsl.if_then(is_consistent)
    var inv_w = dsl.f32(1.0) / max_f(w_tot, 1e-4)
    var prev_rgb = acc_rgb.get() * inv_w
    var prev_len = acc_len.get() * inv_w
    var prev_m1 = acc_m1.get() * inv_w
    var prev_m2 = acc_m2.get() * inv_w
    var new_len = min_f(prev_len + dsl.f32(1.0), hist_cap)
    var alpha = dsl.f32(1.0) / new_len
    var om_a = dsl.f32(1.0) - alpha
    res_rgb.set(cur_rgb * alpha + prev_rgb * om_a)
    res_m1.set(cur_luma * alpha + prev_m1 * om_a)
    res_m2.set(cur_luma_sq * alpha + prev_m2 * om_a)
    res_len.set(new_len)
    dsl.end_if()

    var fin_rgb = res_rgb.get()
    var fin_m1 = res_m1.get()
    var fin_m2 = res_m2.get()
    var fin_len = res_len.get()

    var raw_var_l = max_f(fin_m2 - fin_m1 * fin_m1, 0.0)
    var boosted_var_l = raw_var_l * (dsl.f32(4.0) / fin_len)
    var var_l = select_f(fin_len.lt(4.0), boosted_var_l, raw_var_l)

    # Write to b_hdr for Pass 2 (À-Trous Wavelet):
    b_hdr.store_vec3(c_base, fin_rgb)
    b_hdr.store_f32(c_base + 4, var_l)      # Slot 4 stores True Var(L)
    b_hdr.store_f32(c_base + 5, fin_len)
    b_hdr.store_f32(c_base + 6, cur_nx)
    b_hdr.store_f32(c_base + 7, cur_ny)

    # Store into persistent history for Frame N+1 (slot `[+7]` packs full 2D octahedral `(cur_nx, cur_ny)` as `f16x2`):
    var out_base = hist_out_off + pix_idx * dsl.u32(8)
    b_hist.store_vec3(out_base, fin_rgb)
    b_hist.store_f32(out_base + 3, fin_len)
    b_hist.store_f32(out_base + 4, fin_m1)
    b_hist.store_f32(out_base + 5, fin_m2)
    b_hist.store_f32(out_base + 6, cur_z)
    b_hist.store_u32(out_base + 7, pack_f16x2(cur_nx, cur_ny))

    return dsl.finish()


@always_inline
def _emit_svgf_atrous_body[
    ENABLE_EDGE_STOP: Bool,
    FROM_HIST: Bool,
    STEP1_LDS: Bool,
](
    mut dsl: ShaderDsl,
    b_hdr: BufferRef[8],
    b_hist: BufferRef[8],
    b_post: BufferRef[1],
    px: GpuU32,
    py: GpuU32,
    w_u: GpuU32,
    h_u: GpuU32,
    step_u: GpuU32,
    sigma_luma: GpuF32,
    remodulate: GpuBool,
    scratch_base: GpuU32,
):
    from flint.render.shader_dsl import (
        GpuVec3,
        abs_f,
        clamp_f,
        dot,
        exp2_f,
        fma_f,
        max_f,
        min_f,
        min_u,
        normalize,
        select_f,
        select_u,
        sqrt_f,
    )

    comptime LDS_STRIDE: Int = 100
    comptime LDS_PLANES: Int = 7 if ENABLE_EDGE_STOP else 5
    var c_rgb: GpuVec3
    var cz: GpuF32
    var c_var_center: GpuF32
    var cvv: GpuF32
    var packed_x: GpuF32
    var packed_y: GpuF32
    var pix_idx = py * w_u + px
    var c_base = b_hdr.base_word(pix_idx)
    var h_c_base = scratch_base + c_base
    var luma_weights = dsl.vec3_const(0.2126, 0.7152, 0.0722)

    comptime if STEP1_LDS:
        # Cooperative 10x10 LDS halo load for 8x8 workgroup (all 64 threads hit workgroup_barrier uniformly!)
        var lds_tile = dsl.shared_array_f32[LDS_PLANES * LDS_STRIDE]()
        var lx = px & UInt32(7)
        var ly = py & UInt32(7)
        var ltid = (ly << UInt32(3)) | lx
        var tile_x0 = px - lx
        var tile_y0 = py - ly
        var w_max = select_u(w_u.ge(UInt32(1)), w_u - UInt32(1), dsl.u32(0))
        var h_max = select_u(h_u.ge(UInt32(1)), h_u - UInt32(1), dsl.u32(0))

        # First 64 halo texels (slots 0..63)
        var tx0 = ltid % UInt32(10)
        var ty0 = ltid // UInt32(10)
        var gx0 = select_u((tile_x0 + tx0).ge(UInt32(1)), min_u(w_max, (tile_x0 + tx0) - UInt32(1)), dsl.u32(0))
        var gy0 = select_u((tile_y0 + ty0).ge(UInt32(1)), min_u(h_max, (tile_y0 + ty0) - UInt32(1)), dsl.u32(0))
        var sb0 = (scratch_base + b_hdr.base_word(gy0 * w_u + gx0)) if FROM_HIST else b_hdr.base_word(gy0 * w_u + gx0)
        comptime if FROM_HIST:
            var rgb0 = b_hist.load_vec3(sb0)
            lds_tile.store(ltid, rgb0.x())
            lds_tile.store(ltid + UInt32(100), rgb0.y())
            lds_tile.store(ltid + UInt32(200), rgb0.z())
            lds_tile.store(ltid + UInt32(300), b_hist.load_f32(sb0 + UInt32(3)))
            lds_tile.store(ltid + UInt32(400), b_hist.load_f32(sb0 + UInt32(4)))
            comptime if ENABLE_EDGE_STOP:
                lds_tile.store(ltid + UInt32(500), b_hist.load_f32(sb0 + UInt32(6)))
                lds_tile.store(ltid + UInt32(600), b_hist.load_f32(sb0 + UInt32(7)))
        else:
            var rgb0 = b_hdr.load_vec3(sb0)
            lds_tile.store(ltid, rgb0.x())
            lds_tile.store(ltid + UInt32(100), rgb0.y())
            lds_tile.store(ltid + UInt32(200), rgb0.z())
            lds_tile.store(ltid + UInt32(300), b_hdr.load_f32(sb0 + UInt32(3)))
            lds_tile.store(ltid + UInt32(400), b_hdr.load_f32(sb0 + UInt32(4)))
            comptime if ENABLE_EDGE_STOP:
                lds_tile.store(ltid + UInt32(500), b_hdr.load_f32(sb0 + UInt32(6)))
                lds_tile.store(ltid + UInt32(600), b_hdr.load_f32(sb0 + UInt32(7)))

        # Remaining 36 halo texels (slots 64..99)
        dsl.if_then(ltid.lt(UInt32(36)))
        var slot1 = ltid + UInt32(64)
        var tx1 = slot1 % UInt32(10)
        var ty1 = slot1 // UInt32(10)
        var gx1 = select_u((tile_x0 + tx1).ge(UInt32(1)), min_u(w_max, (tile_x0 + tx1) - UInt32(1)), dsl.u32(0))
        var gy1 = select_u((tile_y0 + ty1).ge(UInt32(1)), min_u(h_max, (tile_y0 + ty1) - UInt32(1)), dsl.u32(0))
        var sb1 = (scratch_base + b_hdr.base_word(gy1 * w_u + gx1)) if FROM_HIST else b_hdr.base_word(gy1 * w_u + gx1)
        comptime if FROM_HIST:
            var rgb1 = b_hist.load_vec3(sb1)
            lds_tile.store(slot1, rgb1.x())
            lds_tile.store(slot1 + UInt32(100), rgb1.y())
            lds_tile.store(slot1 + UInt32(200), rgb1.z())
            lds_tile.store(slot1 + UInt32(300), b_hist.load_f32(sb1 + UInt32(3)))
            lds_tile.store(slot1 + UInt32(400), b_hist.load_f32(sb1 + UInt32(4)))
            comptime if ENABLE_EDGE_STOP:
                lds_tile.store(slot1 + UInt32(500), b_hist.load_f32(sb1 + UInt32(6)))
                lds_tile.store(slot1 + UInt32(600), b_hist.load_f32(sb1 + UInt32(7)))
        else:
            var rgb1 = b_hdr.load_vec3(sb1)
            lds_tile.store(slot1, rgb1.x())
            lds_tile.store(slot1 + UInt32(100), rgb1.y())
            lds_tile.store(slot1 + UInt32(200), rgb1.z())
            lds_tile.store(slot1 + UInt32(300), b_hdr.load_f32(sb1 + UInt32(3)))
            lds_tile.store(slot1 + UInt32(400), b_hdr.load_f32(sb1 + UInt32(4)))
            comptime if ENABLE_EDGE_STOP:
                lds_tile.store(slot1 + UInt32(500), b_hdr.load_f32(sb1 + UInt32(6)))
                lds_tile.store(slot1 + UInt32(600), b_hdr.load_f32(sb1 + UInt32(7)))
        dsl.end_if()
        dsl.workgroup_barrier()
        dsl.return_if(px.ge(w_u) | py.ge(h_u))

        var c_slot = (ly + UInt32(1)) * UInt32(10) + (lx + UInt32(1))
        c_rgb = GpuVec3(lds_tile.load(c_slot), lds_tile.load(c_slot + UInt32(100)), lds_tile.load(c_slot + UInt32(200)))
        cz = lds_tile.load(c_slot + UInt32(300))
        c_var_center = lds_tile.load(c_slot + UInt32(400))
        comptime if FROM_HIST:
            cvv = b_hist.load_f32(h_c_base + UInt32(5))
        else:
            cvv = b_hdr.load_f32(c_base + UInt32(5))
        comptime if ENABLE_EDGE_STOP:
            packed_x = lds_tile.load(c_slot + UInt32(500))
            packed_y = lds_tile.load(c_slot + UInt32(600))
        else:
            comptime if FROM_HIST:
                packed_x = b_hist.load_f32(h_c_base + UInt32(6))
                packed_y = b_hist.load_f32(h_c_base + UInt32(7))
            else:
                packed_x = b_hdr.load_f32(c_base + UInt32(6))
                packed_y = b_hdr.load_f32(c_base + UInt32(7))

        var cnx = clamp_f(packed_x * OCT_NORMAL_UNPACK_SCALE, -1.0, 1.0)
        var cny = clamp_f(packed_y * OCT_NORMAL_UNPACK_SCALE, -1.0, 1.0)
        var c_oz = dsl.f32(1.0) - abs_f(cnx) - abs_f(cny)
        var c_neg = c_oz.lt(0.0)
        var c_sx = select_f(cnx.ge(0.0), dsl.f32(1.0), dsl.f32(-1.0))
        var c_sy = select_f(cny.ge(0.0), dsl.f32(1.0), dsl.f32(-1.0))
        var c_nrm = normalize(
            GpuVec3(
                select_f(c_neg, (dsl.f32(1.0) - abs_f(cny)) * c_sx, cnx),
                select_f(c_neg, (dsl.f32(1.0) - abs_f(cnx)) * c_sy, cny),
                c_oz,
            )
        )
        var c_luma = dot(c_rgb, luma_weights)

        var sum_rgb = dsl.var_vec3(dsl.vec3_const(0.0, 0.0, 0.0))
        var sum_var = dsl.var_f32_const(0.0)
        var sum_w = dsl.var_f32_const(0.0)

        dsl.if_then(cz.gt(1e5))
        sum_rgb.set(c_rgb)
        sum_var.set(c_var_center)
        sum_w.set(dsl.f32(1.0))
        dsl.else_branch()

        var z_slope = dsl.f32(0.0)
        comptime if ENABLE_EDGE_STOP:
            var zl = lds_tile.load(UInt32(300) + (ly + UInt32(1)) * UInt32(10) + lx)
            var zr = lds_tile.load(UInt32(300) + (ly + UInt32(1)) * UInt32(10) + (lx + UInt32(2)))
            var zu = lds_tile.load(UInt32(300) + ly * UInt32(10) + (lx + UInt32(1)))
            var zd = lds_tile.load(UInt32(300) + (ly + UInt32(2)) * UInt32(10) + (lx + UInt32(1)))
            var dz_dx = min_f(abs_f(cz - zl), abs_f(zr - cz))
            var dz_dy = min_f(abs_f(cz - zu), abs_f(zd - cz))
            z_slope = max_f(dz_dx, dz_dy)
        var z_tol = max_f(max_f(cz * Float32(0.08), Float32(0.05)), fma_f(z_slope, dsl.f32(2.0), dsl.f32(0.005)))

        var k_weights = [Float32(0.25), Float32(0.5), Float32(0.25)]
        for ky in range(-1, 2):
            for kx in range(-1, 2):
                var kw = dsl.f32(k_weights[ky + 1] * k_weights[kx + 1])
                var n_slot = (ly + UInt32(ky + 1)) * UInt32(10) + (lx + UInt32(kx + 1))
                var n_rgb = GpuVec3(
                    lds_tile.load(n_slot),
                    lds_tile.load(n_slot + UInt32(100)),
                    lds_tile.load(n_slot + UInt32(200)),
                )
                var w_tot = kw
                comptime if ENABLE_EDGE_STOP:
                    var nz_l = lds_tile.load(n_slot + UInt32(300))
                    var nnx = clamp_f(lds_tile.load(n_slot + UInt32(500)) * OCT_NORMAL_UNPACK_SCALE, -1.0, 1.0)
                    var nny = clamp_f(lds_tile.load(n_slot + UInt32(600)) * OCT_NORMAL_UNPACK_SCALE, -1.0, 1.0)
                    var n_oz = dsl.f32(1.0) - abs_f(nnx) - abs_f(nny)
                    var n_neg = n_oz.lt(0.0)
                    var n_sx = select_f(nnx.ge(0.0), dsl.f32(1.0), dsl.f32(-1.0))
                    var n_sy = select_f(nny.ge(0.0), dsl.f32(1.0), dsl.f32(-1.0))
                    var n_nrm = normalize(
                        GpuVec3(
                            select_f(n_neg, (dsl.f32(1.0) - abs_f(nny)) * n_sx, nnx),
                            select_f(n_neg, (dsl.f32(1.0) - abs_f(nnx)) * n_sy, nny),
                            n_oz,
                        )
                    )
                    var ndot = max_f(dot(c_nrm, n_nrm), 0.0)
                    # 5 squarings = exact ndot^32 with zero log2/exp2 SFUs
                    var nd2 = ndot * ndot
                    var nd4 = nd2 * nd2
                    var nd8 = nd4 * nd4
                    var nd16 = nd8 * nd8
                    var w_n = nd16 * nd16
                    var dz = abs_f(cz - nz_l) / z_tol
                    var n_luma = dot(n_rgb, luma_weights)
                    var l_diff = abs_f(c_luma - n_luma)
                    var s_scaled = fma_f(sigma_luma, sqrt_f(max_f(c_var_center, 1e-5)), dsl.f32(0.001))
                    var dl = l_diff / max_f(s_scaled, 0.01)
                    var w_zl = exp2_f(-((dz + dl) * 1.442695))
                    w_tot = kw * (w_n * w_zl)

                var cur_acc = sum_rgb.get()
                sum_rgb.set(
                    GpuVec3(
                        fma_f(n_rgb.x(), w_tot, cur_acc.x()),
                        fma_f(n_rgb.y(), w_tot, cur_acc.y()),
                        fma_f(n_rgb.z(), w_tot, cur_acc.z()),
                    )
                )
                var n_var = lds_tile.load(n_slot + UInt32(400))
                sum_var.set(fma_f(n_var, w_tot * w_tot, sum_var.get()))
                sum_w.set(sum_w.get() + w_tot)
        dsl.end_if()

        var inv_sw = Float32(1.0) / max_f(sum_w.get(), 1e-5)
        var f_rgb = sum_rgb.get() * inv_sw
        var f_var = sum_var.get() * (inv_sw * inv_sw)
        var out_rgb = dsl.var_vec3(f_rgb)
        var out_s4 = dsl.var_f32(f_var)
        var out_s5 = dsl.var_f32(cvv)

        dsl.if_then(remodulate)
        var p_base = dsl.u32(1024) + c_base
        var crisp_rgb = b_post.load_vec3(p_base)
        var dw_rgb = b_post.load_vec3(p_base + UInt32(3))
        out_rgb.set(
            GpuVec3(
                fma_f(dw_rgb.x(), f_rgb.x(), crisp_rgb.x()),
                fma_f(dw_rgb.y(), f_rgb.y(), crisp_rgb.y()),
                fma_f(dw_rgb.z(), f_rgb.z(), crisp_rgb.z()),
            )
        )
        out_s4.set(b_post.load_f32(p_base + UInt32(6)))
        out_s5.set(b_post.load_f32(p_base + UInt32(7)))
        dsl.end_if()

        var w_rgb = out_rgb.get()
        var w_s4 = out_s4.get()
        var w_s5 = out_s5.get()
        comptime if FROM_HIST:
            b_hdr.store_vec3(c_base, w_rgb)
            b_hdr.store_f32(c_base + 3, cz)
            b_hdr.store_f32(c_base + 4, w_s4)
            b_hdr.store_f32(c_base + 5, w_s5)
            b_hdr.store_f32(c_base + 6, packed_x)
            b_hdr.store_f32(c_base + 7, packed_y)
        else:
            b_hist.store_vec3(h_c_base, w_rgb)
            b_hist.store_f32(h_c_base + 3, cz)
            b_hist.store_f32(h_c_base + 4, w_s4)
            b_hist.store_f32(h_c_base + 5, w_s5)
            b_hist.store_f32(h_c_base + 6, packed_x)
            b_hist.store_f32(h_c_base + 7, packed_y)
        return

    # Non-LDS specialized single-buffer path (step >= 1, reads strictly ONE source SSBO!)
    comptime if FROM_HIST:
        c_rgb = b_hist.load_vec3(h_c_base)
        cz = b_hist.load_f32(h_c_base + 3)
        c_var_center = b_hist.load_f32(h_c_base + 4)
        cvv = b_hist.load_f32(h_c_base + 5)
        packed_x = b_hist.load_f32(h_c_base + 6)
        packed_y = b_hist.load_f32(h_c_base + 7)
    else:
        c_rgb = b_hdr.load_vec3(c_base)
        cz = b_hdr.load_f32(c_base + 3)
        c_var_center = b_hdr.load_f32(c_base + 4)
        cvv = b_hdr.load_f32(c_base + 5)
        packed_x = b_hdr.load_f32(c_base + 6)
        packed_y = b_hdr.load_f32(c_base + 7)

    # Decode disk-scaled octahedral coordinates only for the edge weights.
    # The next wavelet iteration reads the original packed coordinates.
    var cnx = clamp_f(packed_x * OCT_NORMAL_UNPACK_SCALE, -1.0, 1.0)
    var cny = clamp_f(packed_y * OCT_NORMAL_UNPACK_SCALE, -1.0, 1.0)
    var c_oz = dsl.f32(1.0) - abs_f(cnx) - abs_f(cny)
    var c_neg = c_oz.lt(0.0)
    var c_sx = select_f(cnx.ge(0.0), dsl.f32(1.0), dsl.f32(-1.0))
    var c_sy = select_f(cny.ge(0.0), dsl.f32(1.0), dsl.f32(-1.0))
    var c_nrm = normalize(
        GpuVec3(
            select_f(c_neg, (dsl.f32(1.0) - abs_f(cny)) * c_sx, cnx),
            select_f(c_neg, (dsl.f32(1.0) - abs_f(cnx)) * c_sy, cny),
            c_oz,
        )
    )
    var c_luma = dot(c_rgb, luma_weights)

    var sum_rgb = dsl.var_vec3(dsl.vec3_const(0.0, 0.0, 0.0))
    var sum_var = dsl.var_f32_const(0.0)
    var sum_w = dsl.var_f32_const(0.0)

    dsl.if_then(cz.gt(1e5))
    sum_rgb.set(c_rgb)
    sum_var.set(c_var_center)
    sum_w.set(dsl.f32(1.0))
    dsl.else_branch()

    # Depth-gradient (`z_slope`) via min one-sided finite differences (preserves silhouettes while
    # preventing noise-locked grazing planes, #010)
    var z_slope = dsl.f32(0.0)
    comptime if ENABLE_EDGE_STOP:
        var xm1 = select_u(px.ge(UInt32(1)), px - UInt32(1), dsl.u32(0))
        var xp1 = min_u(w_u - UInt32(1), px + UInt32(1))
        var ym1 = select_u(py.ge(UInt32(1)), py - UInt32(1), dsl.u32(0))
        var yp1 = min_u(h_u - UInt32(1), py + UInt32(1))
        var bl = b_hdr.base_word(py * w_u + xm1)
        var br = b_hdr.base_word(py * w_u + xp1)
        var bu = b_hdr.base_word(ym1 * w_u + px)
        var bd = b_hdr.base_word(yp1 * w_u + px)
        var zl: GpuF32
        var zr: GpuF32
        var zu: GpuF32
        var zd: GpuF32
        comptime if FROM_HIST:
            zl = b_hist.load_f32(scratch_base + bl + 3)
            zr = b_hist.load_f32(scratch_base + br + 3)
            zu = b_hist.load_f32(scratch_base + bu + 3)
            zd = b_hist.load_f32(scratch_base + bd + 3)
        else:
            zl = b_hdr.load_f32(bl + 3)
            zr = b_hdr.load_f32(br + 3)
            zu = b_hdr.load_f32(bu + 3)
            zd = b_hdr.load_f32(bd + 3)
        var dz_dx = min_f(abs_f(cz - zl), abs_f(zr - cz))
        var dz_dy = min_f(abs_f(cz - zu), abs_f(zd - cz))
        z_slope = max_f(dz_dx, dz_dy)
    var step_f = step_u.to_f32()
    var z_tol = max_f(max_f(cz * Float32(0.08), Float32(0.05)), fma_f(z_slope, step_f * Float32(2.0), dsl.f32(0.005)))

    var k_weights = [Float32(0.25), Float32(0.5), Float32(0.25)]
    for ky in range(-1, 2):
        for kx in range(-1, 2):
            var kw = dsl.f32(k_weights[ky + 1] * k_weights[kx + 1])
            var sx_u = px
            if kx < 0:
                sx_u = select_u(px.ge(step_u), px - step_u, dsl.u32(0))
            elif kx > 0:
                sx_u = min_u(w_u - UInt32(1), px + step_u)
            var sy_u = py
            if ky < 0:
                sy_u = select_u(py.ge(step_u), py - step_u, dsl.u32(0))
            elif ky > 0:
                sy_u = min_u(h_u - UInt32(1), py + step_u)

            var n_base = b_hdr.base_word(sy_u * w_u + sx_u)
            var h_n_base = scratch_base + n_base
            var n_rgb: GpuVec3
            var n_var: GpuF32
            comptime if FROM_HIST:
                n_rgb = b_hist.load_vec3(h_n_base)
            else:
                n_rgb = b_hdr.load_vec3(n_base)
            var w_tot = kw
            comptime if ENABLE_EDGE_STOP:
                var nz_l: GpuF32
                var nnx: GpuF32
                var nny: GpuF32
                comptime if FROM_HIST:
                    nz_l = b_hist.load_f32(h_n_base + 3)
                    nnx = b_hist.load_f32(h_n_base + 6)
                    nny = b_hist.load_f32(h_n_base + 7)
                else:
                    nz_l = b_hdr.load_f32(n_base + 3)
                    nnx = b_hdr.load_f32(n_base + 6)
                    nny = b_hdr.load_f32(n_base + 7)
                nnx = clamp_f(nnx * OCT_NORMAL_UNPACK_SCALE, -1.0, 1.0)
                nny = clamp_f(nny * OCT_NORMAL_UNPACK_SCALE, -1.0, 1.0)
                var n_oz = dsl.f32(1.0) - abs_f(nnx) - abs_f(nny)
                var n_neg = n_oz.lt(0.0)
                var n_sx = select_f(nnx.ge(0.0), dsl.f32(1.0), dsl.f32(-1.0))
                var n_sy = select_f(nny.ge(0.0), dsl.f32(1.0), dsl.f32(-1.0))
                var n_nrm = normalize(
                    GpuVec3(
                        select_f(n_neg, (dsl.f32(1.0) - abs_f(nny)) * n_sx, nnx),
                        select_f(n_neg, (dsl.f32(1.0) - abs_f(nnx)) * n_sy, nny),
                        n_oz,
                    )
                )
                var ndot = max_f(dot(c_nrm, n_nrm), 0.0)
                # 5 squarings = exact ndot^32 with zero log2/exp2 SFUs
                var nd2 = ndot * ndot
                var nd4 = nd2 * nd2
                var nd8 = nd4 * nd4
                var nd16 = nd8 * nd8
                var w_n = nd16 * nd16
                var dz = abs_f(cz - nz_l) / z_tol
                var n_luma = dot(n_rgb, luma_weights)
                var l_diff = abs_f(c_luma - n_luma)
                var s_scaled = fma_f(sigma_luma, sqrt_f(max_f(c_var_center, 1e-5)), dsl.f32(0.001))
                var dl = l_diff / max_f(s_scaled, 0.01)
                var w_zl = exp2_f(-((dz + dl) * 1.442695))
                w_tot = kw * (w_n * w_zl)

            var cur_acc = sum_rgb.get()
            sum_rgb.set(
                GpuVec3(
                    fma_f(n_rgb.x(), w_tot, cur_acc.x()),
                    fma_f(n_rgb.y(), w_tot, cur_acc.y()),
                    fma_f(n_rgb.z(), w_tot, cur_acc.z()),
                )
            )
            comptime if FROM_HIST:
                n_var = b_hist.load_f32(h_n_base + 4)
            else:
                n_var = b_hdr.load_f32(n_base + 4)
            sum_var.set(fma_f(n_var, w_tot * w_tot, sum_var.get()))
            sum_w.set(sum_w.get() + w_tot)
    dsl.end_if()

    var inv_sw = Float32(1.0) / max_f(sum_w.get(), 1e-5)
    var f_rgb = sum_rgb.get() * inv_sw
    var f_var = sum_var.get() * (inv_sw * inv_sw)
    var out_rgb = dsl.var_vec3(f_rgb)
    var out_s4 = dsl.var_f32(f_var)
    var out_s5 = dsl.var_f32(cvv)

    dsl.if_then(remodulate)
    var p_base = dsl.u32(1024) + c_base
    var crisp_rgb = b_post.load_vec3(p_base)
    var dw_rgb = b_post.load_vec3(p_base + UInt32(3))
    out_rgb.set(
        GpuVec3(
            fma_f(dw_rgb.x(), f_rgb.x(), crisp_rgb.x()),
            fma_f(dw_rgb.y(), f_rgb.y(), crisp_rgb.y()),
            fma_f(dw_rgb.z(), f_rgb.z(), crisp_rgb.z()),
        )
    )
    out_s4.set(b_post.load_f32(p_base + UInt32(6)))
    out_s5.set(b_post.load_f32(p_base + UInt32(7)))
    dsl.end_if()

    var w_rgb = out_rgb.get()
    var w_s4 = out_s4.get()
    var w_s5 = out_s5.get()
    comptime if FROM_HIST:
        b_hdr.store_vec3(c_base, w_rgb)
        b_hdr.store_f32(c_base + 3, cz)
        b_hdr.store_f32(c_base + 4, w_s4)
        b_hdr.store_f32(c_base + 5, w_s5)
        b_hdr.store_f32(c_base + 6, packed_x)
        b_hdr.store_f32(c_base + 7, packed_y)
    else:
        b_hist.store_vec3(h_c_base, w_rgb)
        b_hist.store_f32(h_c_base + 3, cz)
        b_hist.store_f32(h_c_base + 4, w_s4)
        b_hist.store_f32(h_c_base + 5, w_s5)
        b_hist.store_f32(h_c_base + 6, packed_x)
        b_hist.store_f32(h_c_base + 7, packed_y)


def svgf_atrous_shader_specialized[
    ENABLE_EDGE_STOP: Bool = True,
    FROM_HIST_MODE: Int = -1,
    STEP1_LDS: Bool = False,
]() -> List[UInt32]:
    """`SVGF` Edge-Stopping `À-Trous` Wavelet Denoiser authored strictly in `ShaderDsl(ir_only=True)`
    with depth-gradient (`z_slope`) edge-stopping, 5-squaring `ndot^32` (zero `Pow` SFU),
    compile-time `FROM_HIST_MODE` (`0` = `b_hdr -> b_hist`, `1` = `b_hist -> b_hdr`, `-1` = branched
    zero-dual-load runtime dispatch), and optional `STEP1_LDS` `10x10` cooperative LDS tile caching."""
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS, ir_only=True)
    var b_hdr = dsl.buffer[8](BIND_AAA_HDR_OUT)
    var b_hist = dsl.buffer[8](BIND_AAA_HISTORY)
    var b_post = dsl.buffer[1](BIND_AAA_POST_SCRATCH)

    var px = dsl.global_id_x()
    var py = dsl.global_id_y()
    var w_u = dsl.push_u32(0)
    var h_u = dsl.push_u32(1)
    var step_u = dsl.push_u32(2)
    var from_hist = dsl.push_u32(3).ne(0)
    var sigma_luma = dsl.push_f32(4)
    var remodulate = dsl.push_u32(5).ne(0)
    var scratch_base = dsl.push_u32(6)

    comptime if FROM_HIST_MODE == 0:
        comptime if not STEP1_LDS:
            dsl.return_if(px.ge(w_u) | py.ge(h_u))
        _emit_svgf_atrous_body[ENABLE_EDGE_STOP, False, STEP1_LDS](
            dsl, b_hdr, b_hist, b_post, px, py, w_u, h_u, step_u, sigma_luma, remodulate, scratch_base
        )
    elif FROM_HIST_MODE == 1:
        comptime if not STEP1_LDS:
            dsl.return_if(px.ge(w_u) | py.ge(h_u))
        _emit_svgf_atrous_body[ENABLE_EDGE_STOP, True, STEP1_LDS](
            dsl, b_hdr, b_hist, b_post, px, py, w_u, h_u, step_u, sigma_luma, remodulate, scratch_base
        )
    else:
        dsl.return_if(px.ge(w_u) | py.ge(h_u))
        dsl.if_then(from_hist)
        _emit_svgf_atrous_body[ENABLE_EDGE_STOP, True, False](
            dsl, b_hdr, b_hist, b_post, px, py, w_u, h_u, step_u, sigma_luma, remodulate, scratch_base
        )
        dsl.else_branch()
        _emit_svgf_atrous_body[ENABLE_EDGE_STOP, False, False](
            dsl, b_hdr, b_hist, b_post, px, py, w_u, h_u, step_u, sigma_luma, remodulate, scratch_base
        )
        dsl.end_if()

    return dsl.finish()


def svgf_atrous_hdr_to_hist_shader[
    ENABLE_EDGE_STOP: Bool = True,
    STEP1_LDS: Bool = False,
]() -> List[UInt32]:
    """Specialized SVGF À-Trous pass reading ONLY `BIND_AAA_HDR_OUT` and writing `BIND_AAA_HISTORY`."""
    return svgf_atrous_shader_specialized[ENABLE_EDGE_STOP, 0, STEP1_LDS]()


def svgf_atrous_hist_to_hdr_shader[
    ENABLE_EDGE_STOP: Bool = True,
    STEP1_LDS: Bool = False,
]() -> List[UInt32]:
    """Specialized SVGF À-Trous pass reading ONLY `BIND_AAA_HISTORY` and writing `BIND_AAA_HDR_OUT`."""
    return svgf_atrous_shader_specialized[ENABLE_EDGE_STOP, 1, STEP1_LDS]()


def svgf_atrous_step1_lds_shader[
    ENABLE_EDGE_STOP: Bool = True,
    FROM_HIST: Bool = False,
]() -> List[UInt32]:
    """Step-1 SVGF À-Trous with `10x10` cooperative LDS tile caching (`8x8` workgroup, zero global neighbor loads)."""
    return svgf_atrous_shader_specialized[ENABLE_EDGE_STOP, 1 if FROM_HIST else 0, True]()


def svgf_atrous_shader() -> List[UInt32]:
    return svgf_atrous_shader_specialized[True]()


def sota_gi_path_lowres_resolve_shader(enable_ray_query: Bool = False) -> List[UInt32]:
    """Generalized `SOTA_GI_MODE_PATH` & `SOTA_GI_MODE_WRC` diffuse GI resolve shader (#010/#016).
    Supports BOTH reduced-res (`scale > 1`, writing 8-word cells into `BIND_AAA_HISTORY[lowres_base..]`
    for `sota_gi_path_bilateral_upsample_shader`) AND full-res (`scale == 1`, writing directly into
    `BIND_AAA_HDR_OUT[c_base + 0..2]` and skipping bilateral upsample!), honoring `SOTA_FLAG_ACCUMULATE`
    progressive Monte Carlo averaging (`push[11]` = `accum_base` in `BIND_AAA_HISTORY`) and primary
    `SOTA_GI_MODE_WRC` probe irradiance lookup (`push[12]` = optional mode override)."""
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
    var b_glob = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var b_sc = s.buffer(BIND_AAA_SURFCACHE)
    var b_clusters = s.buffer(BIND_AAA_CLUSTERS)
    var env_cube = s.sampled_image_2d(BIND_AAA_ENV_CUBE, is_cube=True)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var tlas_var: UInt32 = 0
    if enable_ray_query:
        tlas_var = s.acceleration_structure(BIND_AAA_TLAS)

    var bx = s.invocation_axis(0)
    var by = s.invocation_axis(1)
    var full_w = s.push_word(0)
    var full_h = s.push_word(1)
    var low_w = s.push_word(2)
    var low_h = s.push_word(3)
    var scale_u = s.umax(s.uint(1), s.push_word(4))
    var jx = s.push_word(5)
    var jy = s.push_word(6)
    var lowres_base = s.push_word(7)
    var frame_idx = s.push_word(8)
    var max_ray_dist = s.nmax(s.float(1.0), s.push_float(9))
    var direct_blend_raw = s.push_float(10)
    var accum_base = s.push_word(11)
    var mode_override = s.push_word(12)
    s.return_if(s.logical_or(s.uge(bx, low_w), s.uge(by, low_h)))

    var is_fullres = s.ieq(scale_u, s.uint(1))
    var sx = s.umin(s.isub(full_w, s.uint(1)), s.iadd(s.imul(bx, scale_u), jx))
    var sy = s.umin(s.isub(full_h, s.uint(1)), s.iadd(s.imul(by, scale_u), jy))
    var pix_full = s.iadd(s.imul(sy, full_w), sx)
    var c_base = s.imul(pix_full, s.uint(8))
    var c_r = s.load_float(b_hdr, c_base)
    var c_g = s.load_float(b_hdr, s.iadd(c_base, s.uint(1)))
    var c_b = s.load_float(b_hdr, s.iadd(c_base, s.uint(2)))
    var cz = s.load_float(b_hdr, s.iadd(c_base, s.uint(3)))
    var cnx = s.load_float(b_hdr, s.iadd(c_base, s.uint(6)))
    var cny = s.load_float(b_hdr, s.iadd(c_base, s.uint(7)))
    var out_base = s.iadd(lowres_base, s.imul(s.iadd(s.imul(by, low_w), bx), s.uint(8)))

    s.begin_if(s.fgt(cz, s.float(1e5)))
    s.begin_if(s.logical_not(is_fullres))
    s.store_float(b_hist, out_base, c_r)
    s.store_float(b_hist, s.iadd(out_base, s.uint(1)), c_g)
    s.store_float(b_hist, s.iadd(out_base, s.uint(2)), c_b)
    s.store_float(b_hist, s.iadd(out_base, s.uint(3)), cz)
    s.store_float(b_hist, s.iadd(out_base, s.uint(4)), cnx)
    s.store_float(b_hist, s.iadd(out_base, s.uint(5)), cny)
    s.store_float(b_hist, s.iadd(out_base, s.uint(6)), s.float(0.0))
    s.store_float(b_hist, s.iadd(out_base, s.uint(7)), s.float(0.0))
    s.end_if()
    s.begin_else()

    var nrm = emit_oct_decode_normal_spv(s, cnx, cny)
    var nx = nrm[0]
    var ny = nrm[1]
    var nz = nrm[2]

    # Exact primary world position from view-space linear depth `cz` (`dot(P - cam, fwd) == cz`)
    var cam_x = s.load_float(b_glob, s.uint(32))
    var cam_y = s.load_float(b_glob, s.uint(33))
    var cam_z = s.load_float(b_glob, s.uint(34))
    var fwd_x = s.load_float(b_glob, s.uint(36))
    var fwd_y = s.load_float(b_glob, s.uint(37))
    var fwd_z = s.load_float(b_glob, s.uint(38))
    var tan_x = s.load_float(b_glob, s.uint(39))
    var rgt_x = s.load_float(b_glob, s.uint(40))
    var rgt_y = s.load_float(b_glob, s.uint(41))
    var rgt_z = s.load_float(b_glob, s.uint(42))
    var tan_y = s.load_float(b_glob, s.uint(43))
    var up_x = s.load_float(b_glob, s.uint(44))
    var up_y = s.load_float(b_glob, s.uint(45))
    var up_z = s.load_float(b_glob, s.uint(46))
    var ndc_x = s.fma(
        s.fdiv(s.fadd(s.float_from_uint(sx), s.float(0.5)), s.nmax(s.float_from_uint(full_w), s.float(1.0))),
        s.float(2.0),
        s.float(-1.0),
    )
    var ndc_y = s.fsub(
        s.float(1.0),
        s.fmul(
            s.fdiv(s.fadd(s.float_from_uint(sy), s.float(0.5)), s.nmax(s.float_from_uint(full_h), s.float(1.0))),
            s.float(2.0),
        ),
    )
    var vx_u = s.fma(rgt_x, s.fmul(ndc_x, tan_x), s.fma(up_x, s.fmul(ndc_y, tan_y), fwd_x))
    var vy_u = s.fma(rgt_y, s.fmul(ndc_x, tan_x), s.fma(up_y, s.fmul(ndc_y, tan_y), fwd_y))
    var vz_u = s.fma(rgt_z, s.fmul(ndc_x, tan_x), s.fma(up_z, s.fmul(ndc_y, tan_y), fwd_z))
    var hit_px = s.fma(vx_u, cz, cam_x)
    var hit_py = s.fma(vy_u, cz, cam_y)
    var hit_pz = s.fma(vz_u, cz, cam_z)

    # Control block words (`SOTA_CTRL_MODE`, `SOTA_CTRL_FLAGS`, `SOTA_CTRL_PT_BOUNCES`, `SOTA_CTRL_ACCUM_N`, ...)
    var ctrl_mode = _ctrl(s, b_sc, SOTA_CTRL_MODE)
    var eff_mode = s.select_u(s.ine(mode_override, s.uint(0)), mode_override, ctrl_mode)
    var is_wrc_mode = s.ieq(eff_mode, s.uint(UInt32(SOTA_GI_MODE_WRC)))
    var ctrl_flags = _ctrl(s, b_sc, SOTA_CTRL_FLAGS)
    var wrc_valid = s.ine(s.bit_and(ctrl_flags, s.uint(SOTA_FLAG_WRC_VALID)), s.uint(0))
    var is_accum = s.logical_and(
        is_fullres,
        s.logical_and(
            s.ine(s.bit_and(ctrl_flags, s.uint(SOTA_FLAG_ACCUMULATE)), s.uint(0)),
            s.ine(accum_base, s.uint(0)),
        ),
    )
    var accum_n = _ctrl(s, b_sc, SOTA_CTRL_ACCUM_N)
    var wrc_term = s.logical_and(
        wrc_valid,
        s.ine(s.bit_and(ctrl_flags, s.uint(SOTA_FLAG_PT_WRC_TERMINATE)), s.uint(0)),
    )
    var cur_bank = _ctrl(s, b_sc, SOTA_CTRL_CUR_BANK)
    var raw_bounces = _ctrl(s, b_sc, SOTA_CTRL_PT_BOUNCES)
    var max_bounces = s.select_u(s.ine(raw_bounces, s.uint(0)), s.umin(raw_bounces, s.uint(8)), s.uint(2))
    var raw_prays = _ctrl(s, b_sc, SOTA_CTRL_PIXEL_RAYS)
    var pixel_rays = s.select_u(s.ine(raw_prays, s.uint(0)), s.umin(raw_prays, s.uint(4)), s.uint(1))
    var raw_clamp = _ctrl_f(s, b_sc, SOTA_CTRL_CLAMP)
    var firefly_clamp = s.select_f(s.fgt(raw_clamp, s.float(0.1)), raw_clamp, s.float(12.0))
    var ibl_int = s.load_float(b_glob, s.uint(55))
    var sky_r = s.load_float(b_glob, s.uint(72))
    var sky_g = s.load_float(b_glob, s.uint(73))
    var sky_b = s.load_float(b_glob, s.uint(74))
    var hemi_k = s.fmul(ibl_int, s.fmul(s.float(0.28), s.nmax(s.fma(ny, s.float(0.5), s.float(0.5)), s.float(0.15))))

    var rad_r = s.fvar(s.float(0.0))
    var rad_g = s.fvar(s.float(0.0))
    var rad_b = s.fvar(s.float(0.0))
    var vis_v = s.fvar(s.float(1.0))

    s.begin_if(is_wrc_mode)
    # Primary `SOTA_GI_MODE_WRC` World Radiance Cache irradiance lookup (zero per-pixel bounce rays!)
    var wrc_hit = s.uvar(s.uint(0))
    s.begin_if(wrc_valid)
    var wi_p = emit_sota_wrc_irradiance(s, b_sc, cur_bank, hit_px, hit_py, hit_pz, nx, ny, nz)
    s.begin_if(s.fgt(wi_p[3], s.float(1e-4)))
    s.store(rad_r, wi_p[0])
    s.store(rad_g, wi_p[1])
    s.store(rad_b, wi_p[2])
    s.store(wrc_hit, s.uint(1))
    s.end_if()
    s.end_if()
    s.begin_if(s.ieq(s.load_u(wrc_hit), s.uint(0)))
    s.store(rad_r, s.fmul(sky_r, hemi_k))
    s.store(rad_g, s.fmul(sky_g, hemi_k))
    s.store(rad_b, s.fmul(sky_b, hemi_k))
    s.end_if()
    if enable_ray_query:
        var c_rays = _ctrl(s, b_sc, SOTA_CTRL_CONTACT_RAYS)
        s.begin_if(s.ine(c_rays, s.uint(0)))
        var c_rad = s.nmax(s.float(0.15), _ctrl_f(s, b_sc, SOTA_CTRL_CONTACT_RADIUS))
        var c_seed = s.bit_xor(
            s.bit_xor(s.imul(sx, s.uint(1973)), s.imul(sy, s.uint(9277))),
            s.bit_xor(s.imul(frame_idx, s.uint(26699)), s.uint(0x85EBCA6B)),
        )
        var ch1 = emit_pcg_hash_f01(s, c_seed)
        var ch2 = emit_pcg_hash_f01(s, ch1[0])
        var cdir = emit_cosine_hemisphere_dir(s, nx, ny, nz, ch1[1], ch2[1])
        var cro_x = s.fma(nx, s.float(0.015), hit_px)
        var cro_y = s.fma(ny, s.float(0.015), hit_py)
        var cro_z = s.fma(nz, s.float(0.015), hit_pz)
        var c_hit = emit_sota_trace_surface(
            s, tlas_var, b_verts, b_indices, b_instances, b_materials, bindless_arr,
            cro_x, cro_y, cro_z, cdir[0], cdir[1], cdir[2], c_rad,
        )
        s.begin_if(c_hit.hit)
        var ao_k = s.nclamp(s.fdiv(c_hit.t, c_rad), s.float(0.18), s.float(1.0))
        s.store(rad_r, s.fmul(s.load_f(rad_r), ao_k))
        s.store(rad_g, s.fmul(s.load_f(rad_g), ao_k))
        s.store(rad_b, s.fmul(s.load_f(rad_b), ao_k))
        s.store(vis_v, ao_k)
        s.end_if()
        s.end_if()
    s.begin_else()
    if enable_ray_query:
        var seed_init = s.bit_xor(
            s.bit_xor(s.imul(sx, s.uint(1973)), s.imul(sy, s.uint(9277))),
            s.bit_xor(s.imul(frame_idx, s.uint(26699)), s.uint(0x9E3779B9)),
        )
        var rng_v = s.uvar(seed_init)
        var sum_r = s.fvar(s.float(0.0))
        var sum_g = s.fvar(s.float(0.0))
        var sum_b = s.fvar(s.float(0.0))
        var ray_v = s.uvar(s.uint(0))
        s.begin_loop()
        var r_cur = s.load_u(ray_v)
        s.break_if(s.uge(r_cur, pixel_rays))

        var thr_r = s.fvar(s.float(1.0))
        var thr_g = s.fvar(s.float(1.0))
        var thr_b = s.fvar(s.float(1.0))
        var cur_px = s.fvar(hit_px)
        var cur_py = s.fvar(hit_py)
        var cur_pz = s.fvar(hit_pz)
        var cur_nx_v = s.fvar(nx)
        var cur_ny_v = s.fvar(ny)
        var cur_nz_v = s.fvar(nz)
        var bounce_v = s.uvar(s.uint(0))

        s.begin_loop()
        var b_cur = s.load_u(bounce_v)
        s.break_if(s.uge(b_cur, max_bounces))

        var h1 = emit_pcg_hash_f01(s, s.iadd(s.load_u(rng_v), s.imul(b_cur, s.uint(747796405))))
        var h2 = emit_pcg_hash_f01(s, h1[0])
        s.store(rng_v, h2[0])

        var cnx_l = s.load_f(cur_nx_v)
        var cny_l = s.load_f(cur_ny_v)
        var cnz_l = s.load_f(cur_nz_v)
        var bdir = emit_cosine_hemisphere_dir(s, cnx_l, cny_l, cnz_l, h1[1], h2[1])
        var ro_x = s.fma(cnx_l, s.float(0.015), s.load_f(cur_px))
        var ro_y = s.fma(cny_l, s.float(0.015), s.load_f(cur_py))
        var ro_z = s.fma(cnz_l, s.float(0.015), s.load_f(cur_pz))

        var hit = emit_sota_trace_surface(
            s, tlas_var, b_verts, b_indices, b_instances, b_materials, bindless_arr,
            ro_x, ro_y, ro_z, bdir[0], bdir[1], bdir[2], max_ray_dist,
        )
        var tr = s.load_f(thr_r)
        var tg = s.load_f(thr_g)
        var tb = s.load_f(thr_b)
        var done_v = s.uvar(s.uint(0))

        s.begin_if(s.logical_not(hit.hit))
        # Sky miss: evaluate environment cubemap along bounce ray
        var env = s.sample_cube_lod(env_cube, s.vec3(bdir[0], bdir[1], bdir[2]), s.float(1.0))
        s.store(sum_r, s.fma(tr, s.fmul(s.extract_f(env, 0), ibl_int), s.load_f(sum_r)))
        s.store(sum_g, s.fma(tg, s.fmul(s.extract_f(env, 1), ibl_int), s.load_f(sum_g)))
        s.store(sum_b, s.fma(tb, s.fmul(s.extract_f(env, 2), ibl_int), s.load_f(sum_b)))
        s.store(done_v, s.uint(1))
        s.begin_else()
        s.begin_if(hit.backface)
        s.begin_if(s.ieq(b_cur, s.uint(0)))
        s.store(vis_v, s.float(0.0))
        s.end_if()
        s.store(done_v, s.uint(1))
        s.begin_else()
        s.begin_if(s.ieq(b_cur, s.uint(0)))
        s.store(vis_v, s.nclamp(s.fdiv(hit.t, max_ray_dist), s.float(0.15), s.float(0.85)))
        s.end_if()
        # Hit emission + NEE direct lighting (sun RT shadow + clustered lights)
        var hox = s.fma(hit.nx, s.float(0.004), hit.px)
        var hoy = s.fma(hit.ny, s.float(0.004), hit.py)
        var hoz = s.fma(hit.nz, s.float(0.004), hit.pz)
        var dl = emit_sota_direct_at(
            s, tlas_var, b_verts, b_indices, b_instances, b_materials, b_glob, b_clusters, bindless_arr,
            hox, hoy, hoz, hit.nx, hit.ny, hit.nz,
        )
        s.store(sum_r, s.fma(tr, s.fma(hit.kd_r, dl[0], hit.em_r), s.load_f(sum_r)))
        s.store(sum_g, s.fma(tg, s.fma(hit.kd_g, dl[1], hit.em_g), s.load_f(sum_g)))
        s.store(sum_b, s.fma(tb, s.fma(hit.kd_b, dl[2], hit.em_b), s.load_f(sum_b)))

        var next_b = s.iadd(b_cur, s.uint(1))
        var is_last = s.uge(next_b, max_bounces)
        s.begin_if(is_last)
        # Terminate final bounce into the World Radiance Cache (`emit_sota_wrc_irradiance`) when valid
        s.begin_if(wrc_term)
        var wi = emit_sota_wrc_irradiance(s, b_sc, cur_bank, hit.px, hit.py, hit.pz, hit.nx, hit.ny, hit.nz)
        s.begin_if(s.fgt(wi[3], s.float(1e-4)))
        s.store(sum_r, s.fma(s.fmul(tr, hit.kd_r), wi[0], s.load_f(sum_r)))
        s.store(sum_g, s.fma(s.fmul(tg, hit.kd_g), wi[1], s.load_f(sum_g)))
        s.store(sum_b, s.fma(s.fmul(tb, hit.kd_b), wi[2], s.load_f(sum_b)))
        s.end_if()
        s.end_if()
        s.store(done_v, s.uint(1))
        s.begin_else()
        var n_tr = s.fmul(tr, hit.kd_r)
        var n_tg = s.fmul(tg, hit.kd_g)
        var n_tb = s.fmul(tb, hit.kd_b)
        s.store(thr_r, n_tr)
        s.store(thr_g, n_tg)
        s.store(thr_b, n_tb)
        s.store(cur_px, hit.px)
        s.store(cur_py, hit.py)
        s.store(cur_pz, hit.pz)
        s.store(cur_nx_v, hit.nx)
        s.store(cur_ny_v, hit.ny)
        s.store(cur_nz_v, hit.nz)
        var max_thr = s.nmax(n_tr, s.nmax(n_tg, n_tb))
        s.begin_if(s.flt(max_thr, s.float(1e-3)))
        s.store(done_v, s.uint(1))
        s.end_if()
        s.end_if()
        s.end_if()
        s.end_if()

        s.break_if(s.ine(s.load_u(done_v), s.uint(0)))
        s.store(bounce_v, s.iadd(b_cur, s.uint(1)))
        s.end_loop()

        s.store(ray_v, s.iadd(r_cur, s.uint(1)))
        s.end_loop()

        var inv_pr = s.fdiv(s.float(1.0), s.float_from_uint(pixel_rays))
        s.store(rad_r, s.fmul(s.load_f(sum_r), inv_pr))
        s.store(rad_g, s.fmul(s.load_f(sum_g), inv_pr))
        s.store(rad_b, s.fmul(s.load_f(sum_b), inv_pr))
    else:
        # Non-RT fallback: WRC probe lookup when available, else depth-aware neighborhood + sky SH0
        var used_wrc = s.uvar(s.uint(0))
        s.begin_if(wrc_valid)
        var wi0 = emit_sota_wrc_irradiance(s, b_sc, cur_bank, hit_px, hit_py, hit_pz, nx, ny, nz)
        s.begin_if(s.fgt(wi0[3], s.float(1e-4)))
        s.store(rad_r, wi0[0])
        s.store(rad_g, wi0[1])
        s.store(rad_b, wi0[2])
        s.store(used_wrc, s.uint(1))
        s.end_if()
        s.end_if()
        s.begin_if(s.ieq(s.load_u(used_wrc), s.uint(0)))
        s.store(rad_r, s.fma(c_r, s.float(0.75), s.fmul(s.fmul(sky_r, hemi_k), s.float(0.25))))
        s.store(rad_g, s.fma(c_g, s.float(0.75), s.fmul(s.fmul(sky_g, hemi_k), s.float(0.25))))
        s.store(rad_b, s.fma(c_b, s.float(0.75), s.fmul(s.fmul(sky_b, hemi_k), s.float(0.25))))
        s.end_if()
    s.end_if()

    # Firefly luma clamp (`SOTA_CTRL_CLAMP`, default 12.0)
    var rr = s.nmax(s.float(0.0), s.load_f(rad_r))
    var rg = s.nmax(s.float(0.0), s.load_f(rad_g))
    var rb = s.nmax(s.float(0.0), s.load_f(rad_b))
    var r_luma = s.fma(rr, s.float(0.2126), s.fma(rg, s.float(0.7152), s.fmul(rb, s.float(0.0722))))
    var clamp_s = s.select_f(
        s.fgt(r_luma, firefly_clamp),
        s.fdiv(firefly_clamp, s.nmax(r_luma, s.float(1e-4))),
        s.float(1.0),
    )
    var cl_r = s.fmul(rr, clamp_s)
    var cl_g = s.fmul(rg, clamp_s)
    var cl_b = s.fmul(rb, clamp_s)

    s.begin_if(is_fullres)
    # Full-res (`scale == 1`): write directly into `b_hdr` (skipping bilateral upsample!)
    # and apply progressive Monte Carlo accumulation when `SOTA_FLAG_ACCUMULATE` is active.
    var fin_r = s.fvar(cl_r)
    var fin_g = s.fvar(cl_g)
    var fin_b = s.fvar(cl_b)
    s.begin_if(is_accum)
    var a_off = s.iadd(accum_base, s.imul(pix_full, s.uint(4)))
    s.begin_if(s.ieq(accum_n, s.uint(0)))
    s.store_float(b_hist, a_off, cl_r)
    s.store_float(b_hist, s.iadd(a_off, s.uint(1)), cl_g)
    s.store_float(b_hist, s.iadd(a_off, s.uint(2)), cl_b)
    s.store_float(b_hist, s.iadd(a_off, s.uint(3)), s.float(1.0))
    s.begin_else()
    var pr = s.load_float(b_hist, a_off)
    var pg = s.load_float(b_hist, s.iadd(a_off, s.uint(1)))
    var pb = s.load_float(b_hist, s.iadd(a_off, s.uint(2)))
    var pn = s.nmax(s.float(0.0), s.load_float(b_hist, s.iadd(a_off, s.uint(3))))
    var nr = s.fadd(pr, cl_r)
    var ng = s.fadd(pg, cl_g)
    var nb = s.fadd(pb, cl_b)
    var nn = s.fadd(pn, s.float(1.0))
    s.store_float(b_hist, a_off, nr)
    s.store_float(b_hist, s.iadd(a_off, s.uint(1)), ng)
    s.store_float(b_hist, s.iadd(a_off, s.uint(2)), nb)
    s.store_float(b_hist, s.iadd(a_off, s.uint(3)), nn)
    var inv_n = s.fdiv(s.float(1.0), s.nmax(s.float(1.0), nn))
    s.store(fin_r, s.fmul(nr, inv_n))
    s.store(fin_g, s.fmul(ng, inv_n))
    s.store(fin_b, s.fmul(nb, inv_n))
    s.end_if()
    s.end_if()

    var eff_bw = s.select_f(
        is_accum,
        s.float(1.0),
        s.select_f(s.fgt(direct_blend_raw, s.float(1e-4)), s.nclamp(direct_blend_raw, s.float(0.0), s.float(1.0)), s.float(1.0)),
    )
    var one_m_bw = s.fsub(s.float(1.0), eff_bw)
    s.store_float(b_hdr, c_base, s.fma(s.load_f(fin_r), eff_bw, s.fmul(c_r, one_m_bw)))
    s.store_float(b_hdr, s.iadd(c_base, s.uint(1)), s.fma(s.load_f(fin_g), eff_bw, s.fmul(c_g, one_m_bw)))
    s.store_float(b_hdr, s.iadd(c_base, s.uint(2)), s.fma(s.load_f(fin_b), eff_bw, s.fmul(c_b, one_m_bw)))
    s.begin_else()
    s.store_float(b_hist, out_base, cl_r)
    s.store_float(b_hist, s.iadd(out_base, s.uint(1)), cl_g)
    s.store_float(b_hist, s.iadd(out_base, s.uint(2)), cl_b)
    s.store_float(b_hist, s.iadd(out_base, s.uint(3)), cz)
    s.store_float(b_hist, s.iadd(out_base, s.uint(4)), cnx)
    s.store_float(b_hist, s.iadd(out_base, s.uint(5)), cny)
    s.store_float(b_hist, s.iadd(out_base, s.uint(6)), s.float(1.0))
    s.store_float(b_hist, s.iadd(out_base, s.uint(7)), s.load_f(vis_v))
    s.end_if()
    s.end_if()

    return s.finish()


def sota_gi_path_bilateral_upsample_shader() -> List[UInt32]:
    """Live `ShaderDsl(ir_only=True)` bilateral tent-upsample shader for reduced-res `SOTA_GI_MODE_PATH` (#010).
    Reconstructs full-res indirect radiance from the 2x2 reduced-res tent neighborhood with depth &
    normal edge-stopping, writing directly into `BIND_AAA_HDR_OUT[c_base + 0..2]`."""
    from flint.render.shader_dsl import (
        GpuF32,
        GpuVec3,
        ShaderDsl,
        abs_f,
        clamp_f,
        dot,
        exp2_f,
        floor_f,
        fma_f,
        max_f,
        min_f,
        min_u,
        mix_vec3,
        normalize,
        pow_f,
        select_f,
        select_vec3,
    )

    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=AAA_PUSH_WORDS, ir_only=True)
    var b_hdr = dsl.buffer[8](BIND_AAA_HDR_OUT)
    var b_hist = dsl.buffer[8](BIND_AAA_HISTORY)

    var px = dsl.global_id_x()
    var py = dsl.global_id_y()
    var full_w = dsl.push_u32(0)
    var full_h = dsl.push_u32(1)
    var low_w = dsl.push_u32(2)
    var low_h = dsl.push_u32(3)
    var scale_u = dsl.push_u32(4)
    var jx = dsl.push_u32(5)
    var jy = dsl.push_u32(6)
    var lowres_base = dsl.push_u32(7)
    var blend_w = dsl.push_f32(8)
    var tent_raw = dsl.push_f32(9)
    var tent_r = select_f(tent_raw.gt(0.05), clamp_f(tent_raw, 0.1, 2.0), dsl.f32(1.0))
    var inv_tent_r = dsl.f32(1.0) / tent_r
    dsl.return_if(px.ge(full_w) | py.ge(full_h))

    var c_base = b_hdr.base_word(py * full_w + px)
    var cz = b_hdr.load_f32(c_base + 3)
    dsl.return_if(cz.gt(1e5))

    var c_rgb = b_hdr.load_vec3(c_base)
    var cnx = b_hdr.load_f32(c_base + 6)
    var cny = b_hdr.load_f32(c_base + 7)
    var c_oz = dsl.f32(1.0) - abs_f(cnx) - abs_f(cny)
    var c_neg = c_oz.lt(0.0)
    var c_sx = select_f(cnx.ge(0.0), dsl.f32(1.0), dsl.f32(-1.0))
    var c_sy = select_f(cny.ge(0.0), dsl.f32(1.0), dsl.f32(-1.0))
    var c_nrm = normalize(
        GpuVec3(
            select_f(c_neg, (dsl.f32(1.0) - abs_f(cny)) * c_sx, cnx),
            select_f(c_neg, (dsl.f32(1.0) - abs_f(cnx)) * c_sy, cny),
            c_oz,
        )
    )

    var inv_s = Float32(1.0) / max_f(scale_u.to_f32(), 1.0)
    var max_lx = max_f(low_w.to_f32() - Float32(1.0), 0.0)
    var max_ly = max_f(low_h.to_f32() - Float32(1.0), 0.0)
    var fx = clamp_f((px.to_f32() - jx.to_f32()) * inv_s, dsl.f32(0.0), max_lx)
    var fy = clamp_f((py.to_f32() - jy.to_f32()) * inv_s, dsl.f32(0.0), max_ly)
    var fx0 = floor_f(fx)
    var fy0 = floor_f(fy)
    var frac_x = clamp_f(fx - fx0, 0.0, 1.0)
    var frac_y = clamp_f(fy - fy0, 0.0, 1.0)
    var x0 = fx0.saturate_u32()
    var y0 = fy0.saturate_u32()
    var x1 = min_u(low_w - UInt32(1), x0 + UInt32(1))
    var y1 = min_u(low_h - UInt32(1), y0 + UInt32(1))

    var sum_rgb = dsl.var_vec3(dsl.vec3_const(0.0, 0.0, 0.0))
    var sum_w = dsl.var_f32_const(0.0)

    for dy in range(2):
        var cy_u = y0 if dy == 0 else y1
        var dist_y = frac_y if dy == 0 else (dsl.f32(1.0) - frac_y)
        var wy = clamp_f(dsl.f32(1.0) - dist_y * inv_tent_r, 0.04, 1.0)
        for dx in range(2):
            var cx_u = x0 if dx == 0 else x1
            var dist_x = frac_x if dx == 0 else (dsl.f32(1.0) - frac_x)
            var wx = clamp_f(dsl.f32(1.0) - dist_x * inv_tent_r, 0.04, 1.0)
            var t_base = lowres_base + b_hist.base_word(cy_u * low_w + cx_u)
            var t_rgb = b_hist.load_vec3(t_base)
            var tz = b_hist.load_f32(t_base + 3)
            var tnx = b_hist.load_f32(t_base + 4)
            var tny = b_hist.load_f32(t_base + 5)
            var t_valid = b_hist.load_f32(t_base + 6)
            var t_oz = dsl.f32(1.0) - abs_f(tnx) - abs_f(tny)
            var t_neg = t_oz.lt(0.0)
            var t_sx = select_f(tnx.ge(0.0), dsl.f32(1.0), dsl.f32(-1.0))
            var t_sy = select_f(tny.ge(0.0), dsl.f32(1.0), dsl.f32(-1.0))
            var t_nrm = normalize(
                GpuVec3(
                    select_f(t_neg, (dsl.f32(1.0) - abs_f(tny)) * t_sx, tnx),
                    select_f(t_neg, (dsl.f32(1.0) - abs_f(tnx)) * t_sy, tny),
                    t_oz,
                )
            )
            var w_n = pow_f(max_f(dot(c_nrm, t_nrm), 0.0), 16.0)
            var dz = abs_f(cz - tz) / max_f(cz * 0.10, 0.06)
            var w_z = exp2_f(-(dz * 1.442695))
            var w_tent = (wx * wy + Float32(0.02)) * w_n * w_z * t_valid
            var acc = sum_rgb.get()
            sum_rgb.set(
                GpuVec3(
                    fma_f(t_rgb.x(), w_tent, acc.x()),
                    fma_f(t_rgb.y(), w_tent, acc.y()),
                    fma_f(t_rgb.z(), w_tent, acc.z()),
                )
            )
            sum_w.set(sum_w.get() + w_tent)

    var sw = sum_w.get()
    var up_rgb = sum_rgb.get() * (Float32(1.0) / max_f(sw, 1e-5))
    var out_rgb = select_vec3(sw.gt(1e-4), mix_vec3(c_rgb, up_rgb, clamp_f(blend_w, 0.0, 1.0)), c_rgb)
    b_hdr.store_vec3(c_base, out_rgb)
    return dsl.finish()


# ============================================================================
# Spatio-Temporal ReSTIR GI + Zero-Copy TC-NRC Query/Suffix Export & Merge
# ============================================================================

comptime RESTIR_GI_RESERVOIR_WORDS: Int = 12
comptime RESTIR_GI_MAX_M_TEMPORAL: UInt32 = 16
comptime NRC_EXPORT_QUERY_WORDS: Int = 10
comptime NRC_EXPORT_SUFFIX_WORDS: Int = 14
# Dedicated OPAQUE_FD SharedGpuBuffer SSBO bindings inside `nrc_desc_sets` (reusing the 16-SSBO AAA layout;
# NEVER colliding with `BIND_AAA_SURFCACHE` or `BIND_AAA_POST_SCRATCH`!).
comptime BIND_AAA_NRC_QUERIES: Int = 13
comptime BIND_AAA_NRC_TRAIN: Int = 14
comptime BIND_AAA_NRC_RADIANCE: Int = 15


@always_inline
def restir_gi_reservoir_ping_offset(max_pix: Int, base_offset: Int = 0) -> Int:
    """Word offset inside `BIND_AAA_HISTORY` for ReSTIR GI ping reservoir buffer (never in `POST_SCRATCH`)."""
    if base_offset > 0:
        return base_offset
    return ((max_pix * 72 + 63) // 64) * 64


@always_inline
def restir_gi_reservoir_pong_offset(max_pix: Int, base_offset: Int = 0) -> Int:
    """Word offset inside `BIND_AAA_HISTORY` for ReSTIR GI pong reservoir buffer (never in `POST_SCRATCH`)."""
    return restir_gi_reservoir_ping_offset(max_pix, base_offset) + max_pix * RESTIR_GI_RESERVOIR_WORDS


@fieldwise_init
struct RestirGiReservoir(Copyable, ImplicitlyCopyable, Movable):
    """48-byte (12-word) per-pixel Spatio-Temporal ReSTIR GI secondary-bounce reservoir."""
    var sample_pos: Vec3
    var sample_normal: Vec3
    var sample_radiance: Vec3
    var w_sum: Float32
    var m: UInt32
    var w_ucw: Float32

    @staticmethod
    def empty() -> Self:
        return Self(
            Vec3(0.0, 0.0, 0.0),
            Vec3(0.0, 1.0, 0.0),
            Vec3(0.0, 0.0, 0.0),
            Float32(0.0),
            UInt32(0),
            Float32(0.0),
        )

    def target_pdf(self) -> Float32:
        return max(
            Float32(0.0),
            Float32(0.2126) * self.sample_radiance.x
            + Float32(0.7152) * self.sample_radiance.y
            + Float32(0.0722) * self.sample_radiance.z,
        )

    def update(
        mut self,
        s_pos: Vec3,
        s_nrm: Vec3,
        s_rad: Vec3,
        sample_weight: Float32,
        rand01: Float32,
    ) -> Bool:
        var w = max(Float32(0.0), sample_weight)
        self.w_sum += w
        self.m += UInt32(1)
        if w > Float32(0.0) and rand01 * self.w_sum < w:
            self.sample_pos = s_pos
            self.sample_normal = s_nrm
            self.sample_radiance = s_rad
            return True
        return False

    def finalize(mut self):
        var p_hat = self.target_pdf()
        var den = Float32(max(UInt32(1), self.m)) * p_hat
        self.w_ucw = (self.w_sum / den) if den > Float32(1.0e-7) else Float32(0.0)

    def clamp_m(mut self, max_m: UInt32 = RESTIR_GI_MAX_M_TEMPORAL):
        if self.m > max_m and self.m > UInt32(0):
            self.w_sum *= Float32(max_m) / Float32(self.m)
            self.m = max_m

    def resolved_radiance(self) -> Vec3:
        return self.sample_radiance * self.w_ucw


def restir_gi_jacobian_cpu(
    cur_pos: Vec3,
    prev_pos: Vec3,
    sample_pos: Vec3,
    sample_normal: Vec3,
) -> Float32:
    """Shift-mapping solid-angle Jacobian `|J| = (cos_q / cos_r) * (dist_r^2 / dist_q^2)` clamped to `[0.1, 10.0]`."""
    var d_cur = sample_pos - cur_pos
    var d_prev = sample_pos - prev_pos
    var l2_cur = max(Float32(1.0e-4), d_cur.x * d_cur.x + d_cur.y * d_cur.y + d_cur.z * d_cur.z)
    var l2_prev = max(Float32(1.0e-4), d_prev.x * d_prev.x + d_prev.y * d_prev.y + d_prev.z * d_prev.z)
    var inv_c = Float32(1.0) / sqrt(l2_cur)
    var inv_p = Float32(1.0) / sqrt(l2_prev)
    var cos_c = max(Float32(0.0), -(d_cur.x * sample_normal.x + d_cur.y * sample_normal.y + d_cur.z * sample_normal.z) * inv_c)
    var cos_p = max(Float32(1.0e-4), -(d_prev.x * sample_normal.x + d_prev.y * sample_normal.y + d_prev.z * sample_normal.z) * inv_p)
    var jac = (cos_c / cos_p) * (l2_prev / l2_cur)
    if cos_c <= Float32(1.0e-4):
        return Float32(0.0)
    return max(Float32(0.1), min(Float32(10.0), jac))


def restir_gi_spatiotemporal_combine_cpu(
    cur_pos: Vec3,
    cur_res: RestirGiReservoir,
    neighbor_positions: List[Vec3],
    neighbor_reservoirs: List[RestirGiReservoir],
    rand_vals: List[Float32],
    nrc_fallback_rgb: Vec3 = Vec3(0.0, 0.0, 0.0),
    nrc_blend: Float32 = 0.0,
) -> Tuple[RestirGiReservoir, Vec3]:
    """Combine current + temporal/spatial ReSTIR GI reservoirs with clamped Jacobian & optional TC-NRC fusion."""
    var out = RestirGiReservoir.empty()
    var p_cur = cur_res.target_pdf()
    var w_cur = p_cur * cur_res.w_ucw * Float32(cur_res.m)
    out.w_sum = w_cur
    out.m = cur_res.m
    out.sample_pos = cur_res.sample_pos
    out.sample_normal = cur_res.sample_normal
    out.sample_radiance = cur_res.sample_radiance

    var n_nb = min(len(neighbor_positions), len(neighbor_reservoirs))
    for i in range(n_nb):
        var nb = neighbor_reservoirs[i]
        nb.clamp_m(RESTIR_GI_MAX_M_TEMPORAL)
        if nb.m == UInt32(0):
            continue
        var jac = restir_gi_jacobian_cpu(cur_pos, neighbor_positions[i], nb.sample_pos, nb.sample_normal)
        var p_nb = nb.target_pdf() * jac
        var w_nb = p_nb * nb.w_ucw * Float32(nb.m)
        out.w_sum += w_nb
        out.m += nb.m
        var u = rand_vals[i] if i < len(rand_vals) else Float32(0.5)
        if w_nb > Float32(0.0) and u * out.w_sum < w_nb:
            out.sample_pos = nb.sample_pos
            out.sample_normal = nb.sample_normal
            out.sample_radiance = nb.sample_radiance

    out.finalize()
    var gi_rgb = out.resolved_radiance()
    var b = max(Float32(0.0), min(Float32(1.0), nrc_blend))
    var fused = gi_rgb * (Float32(1.0) - b) + nrc_fallback_rgb * b
    return (out, fused)


def restir_gi_sample_and_nrc_export_shader(enable_ray_query: Bool = True) -> List[UInt32]:
    """ReSTIR GI Secondary Bounce Trace + Zero-Copy TC-NRC Query & 2% Training-Suffix Export Pass.

    - Writes GI reservoirs into persistent `BIND_AAA_HISTORY` (never colliding with `POST_SCRATCH`).
    - Reads RT surface cache strictly read-only from `BIND_AAA_SURFCACHE`.
    - Exports TC-NRC queries to dedicated `OPAQUE_FD` `BIND_AAA_NRC_QUERIES` and 2% training suffixes
      to dedicated `OPAQUE_FD` `BIND_AAA_NRC_TRAIN` for zero-copy MAX GPU Tensor-Core execution.
    - Decodes signed octahedral normals from `b_hdr[+6, +7]`.

    Early-outs untouched when `(BIND_AAA_GLOBALS[99] & (AAA_FLAG_RESTIR_GI | AAA_FLAG_NEURAL_NRC)) == 0`.
    Push[0]=w, Push[1]=h, Push[2]=gi_res_dst_off (in `BIND_AAA_HISTORY`), Push[3]=nrc_query_off
    (in `BIND_AAA_NRC_QUERIES`), Push[4]=nrc_train_off (in `BIND_AAA_NRC_TRAIN`), Push[5]=frame_idx.
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_ray_query=enable_ray_query,
    )
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var b_surfcache = s.buffer(BIND_AAA_SURFCACHE)
    var b_nrc_q = s.buffer(BIND_AAA_NRC_QUERIES)
    var b_nrc_tr = s.buffer(BIND_AAA_NRC_TRAIN)
    var tlas_var: UInt32 = 0
    if enable_ray_query:
        tlas_var = s.acceleration_structure(BIND_AAA_TLAS)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var gi_dst_off = s.push_word(2)
    var nrc_q_off = s.push_word(3)
    var nrc_tr_off = s.push_word(4)
    var frame_idx = s.push_word(5)
    var r_flags = s.load_word(b_globals, s.uint(99))
    var active_mask = s.uint(AAA_FLAG_RESTIR_GI | AAA_FLAG_NEURAL_NRC)
    s.return_if(
        s.logical_or(
            s.ieq(s.bit_and(r_flags, active_mask), s.uint(0)),
            s.logical_or(s.uge(px, w_u), s.uge(py, h_u)),
        )
    )

    var pix = s.iadd(s.imul(py, w_u), px)
    var h_base = s.imul(pix, s.uint(8))
    var cz = s.load_float(b_hdr, s.iadd(h_base, s.uint(3)))
    var r_base = s.iadd(gi_dst_off, s.imul(pix, s.uint(UInt32(RESTIR_GI_RESERVOIR_WORDS))))

    var spx = s.fvar(s.float(0.0)); var spy = s.fvar(s.float(0.0)); var spz = s.fvar(s.float(0.0))
    var snx = s.fvar(s.float(0.0)); var sny = s.fvar(s.float(1.0)); var snz = s.fvar(s.float(0.0))
    var srr = s.fvar(s.float(0.0)); var srg = s.fvar(s.float(0.0)); var srb = s.fvar(s.float(0.0))
    var r_m = s.uvar(s.uint(0))
    var r_ucw = s.fvar(s.float(0.0))
    var is_surface = s.flt(cz, s.float(1e5))

    s.begin_if(is_surface)
    var oct_x = s.load_float(b_hdr, s.iadd(h_base, s.uint(6)))
    var oct_y = s.load_float(b_hdr, s.iadd(h_base, s.uint(7)))
    var n_dec = emit_oct_decode_normal_spv(s, oct_x, oct_y)
    var nx = n_dec[0]
    var ny = n_dec[1]
    var nz = n_dec[2]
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

    var seed0 = s.iadd(s.imul(pix, s.uint(2654435761)), s.imul(frame_idx, s.uint(2246822519)))
    var h0 = emit_pcg_hash_f01(s, seed0)
    var h1 = emit_pcg_hash_f01(s, h0[0])
    var hemi = emit_cosine_hemisphere_dir(s, nx, ny, nz, h0[1], h1[1])

    var sh_sky = emit_eval_sh9_irradiance(s, b_globals, 72, hemi[0], hemi[1], hemi[2])
    var ibl_int = s.load_float(b_globals, s.uint(55))
    var rad_r = s.fvar(s.fmul(sh_sky[0], ibl_int))
    var rad_g = s.fvar(s.fmul(sh_sky[1], ibl_int))
    var rad_b = s.fvar(s.fmul(sh_sky[2], ibl_int))
    var hit_dist = s.fvar(s.float(16.0))

    if enable_ray_query:
        var ro_x = s.fma(nx, s.float(0.01), wx)
        var ro_y = s.fma(ny, s.float(0.01), wy)
        var ro_z = s.fma(nz, s.float(0.01), wz)
        var gi_hit = emit_rt_surface_cache_ray(
            s, tlas_var, b_surfcache,
            ro_x, ro_y, ro_z,
            hemi[0], hemi[1], hemi[2],
            s.float(0.01), s.float(64.0),
            s.load_f(rad_r), s.load_f(rad_g), s.load_f(rad_b),
        )
        s.store(rad_r, gi_hit[0])
        s.store(rad_g, gi_hit[1])
        s.store(rad_b, gi_hit[2])
        s.store(hit_dist, s.select_f(s.ine(gi_hit[3], s.uint(0)), gi_hit[4], s.float(16.0)))

    var d_h = s.load_f(hit_dist)
    s.store(spx, s.fma(hemi[0], d_h, wx))
    s.store(spy, s.fma(hemi[1], d_h, wy))
    s.store(spz, s.fma(hemi[2], d_h, wz))
    s.store(snx, s.fneg(hemi[0]))
    s.store(sny, s.fneg(hemi[1]))
    s.store(snz, s.fneg(hemi[2]))
    s.store(srr, s.load_f(rad_r))
    s.store(srg, s.load_f(rad_g))
    s.store(srb, s.load_f(rad_b))
    s.store(r_m, s.uint(1))
    s.store(r_ucw, s.float(1.0))

    # Zero-copy TC-NRC query export (`[N * 10]` -> `BIND_AAA_NRC_QUERIES`) + stratified 2% suffix export (`[K * 14]` -> `BIND_AAA_NRC_TRAIN`)
    s.begin_if(s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_NEURAL_NRC)), s.uint(0)))
    var qb = s.iadd(nrc_q_off, s.imul(pix, s.uint(UInt32(NRC_EXPORT_QUERY_WORDS))))
    s.store_float(b_nrc_q, qb, s.load_f(spx))
    s.store_float(b_nrc_q, s.iadd(qb, s.uint(1)), s.load_f(spy))
    s.store_float(b_nrc_q, s.iadd(qb, s.uint(2)), s.load_f(spz))
    s.store_float(b_nrc_q, s.iadd(qb, s.uint(3)), s.load_f(snx))
    s.store_float(b_nrc_q, s.iadd(qb, s.uint(4)), s.load_f(sny))
    s.store_float(b_nrc_q, s.iadd(qb, s.uint(5)), s.load_f(snz))
    s.store_float(b_nrc_q, s.iadd(qb, s.uint(6)), s.fneg(ray.direction[0]))
    s.store_float(b_nrc_q, s.iadd(qb, s.uint(7)), s.fneg(ray.direction[1]))
    s.store_float(b_nrc_q, s.iadd(qb, s.uint(8)), s.fneg(ray.direction[2]))
    s.store_float(b_nrc_q, s.iadd(qb, s.uint(9)), s.float(0.5))

    var mod50 = s.umod(pix, s.uint(50))
    var train_sel = s.umod(frame_idx, s.uint(50))
    s.begin_if(s.ieq(mod50, train_sel))
    var tr_slot = s.udiv(pix, s.uint(50))
    var tb = s.iadd(nrc_tr_off, s.imul(tr_slot, s.uint(UInt32(NRC_EXPORT_SUFFIX_WORDS))))
    s.store_float(b_nrc_tr, tb, wx)
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(1)), wy)
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(2)), wz)
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(3)), nx)
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(4)), ny)
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(5)), nz)
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(6)), s.fneg(ray.direction[0]))
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(7)), s.fneg(ray.direction[1]))
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(8)), s.fneg(ray.direction[2]))
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(9)), s.float(0.5))
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(10)), s.load_f(srr))
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(11)), s.load_f(srg))
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(12)), s.load_f(srb))
    s.store_float(b_nrc_tr, s.iadd(tb, s.uint(13)), s.float(1.0))
    s.end_if()
    s.end_if()

    s.begin_else()
    # Sky pixel: zero-weight training slot & safe default query so MAX TC-NRC never sees stale/NaN data
    s.begin_if(s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_NEURAL_NRC)), s.uint(0)))
    var qb_s = s.iadd(nrc_q_off, s.imul(pix, s.uint(UInt32(NRC_EXPORT_QUERY_WORDS))))
    s.store_float(b_nrc_q, qb_s, s.float(0.0))
    s.store_float(b_nrc_q, s.iadd(qb_s, s.uint(1)), s.float(0.0))
    s.store_float(b_nrc_q, s.iadd(qb_s, s.uint(2)), s.float(0.0))
    s.store_float(b_nrc_q, s.iadd(qb_s, s.uint(3)), s.float(0.0))
    s.store_float(b_nrc_q, s.iadd(qb_s, s.uint(4)), s.float(1.0))
    s.store_float(b_nrc_q, s.iadd(qb_s, s.uint(5)), s.float(0.0))
    s.store_float(b_nrc_q, s.iadd(qb_s, s.uint(6)), s.float(0.0))
    s.store_float(b_nrc_q, s.iadd(qb_s, s.uint(7)), s.float(0.0))
    s.store_float(b_nrc_q, s.iadd(qb_s, s.uint(8)), s.float(1.0))
    s.store_float(b_nrc_q, s.iadd(qb_s, s.uint(9)), s.float(0.5))
    var mod50_s = s.umod(pix, s.uint(50))
    var train_sel_s = s.umod(frame_idx, s.uint(50))
    s.begin_if(s.ieq(mod50_s, train_sel_s))
    var tr_slot_s = s.udiv(pix, s.uint(50))
    var tb_s = s.iadd(nrc_tr_off, s.imul(tr_slot_s, s.uint(UInt32(NRC_EXPORT_SUFFIX_WORDS))))
    s.store_float(b_nrc_tr, s.iadd(tb_s, s.uint(13)), s.float(0.0))
    s.end_if()
    s.end_if()
    s.end_if()

    var lum_s = s.fma(s.load_f(srr), s.float(0.2126), s.fma(s.load_f(srg), s.float(0.7152), s.fmul(s.load_f(srb), s.float(0.0722))))
    s.store_float(b_hist, r_base, s.load_f(spx))
    s.store_float(b_hist, s.iadd(r_base, s.uint(1)), s.load_f(spy))
    s.store_float(b_hist, s.iadd(r_base, s.uint(2)), s.load_f(spz))
    s.store_float(b_hist, s.iadd(r_base, s.uint(3)), s.load_f(snx))
    s.store_float(b_hist, s.iadd(r_base, s.uint(4)), s.load_f(sny))
    s.store_float(b_hist, s.iadd(r_base, s.uint(5)), s.load_f(snz))
    s.store_float(b_hist, s.iadd(r_base, s.uint(6)), s.load_f(srr))
    s.store_float(b_hist, s.iadd(r_base, s.uint(7)), s.load_f(srg))
    s.store_float(b_hist, s.iadd(r_base, s.uint(8)), s.load_f(srb))
    s.store_float(b_hist, s.iadd(r_base, s.uint(9)), lum_s)
    s.store_word(b_hist, s.iadd(r_base, s.uint(10)), s.load_u(r_m))
    s.store_float(b_hist, s.iadd(r_base, s.uint(11)), s.load_f(r_ucw))
    return s.finish()


def restir_gi_spatiotemporal_nrc_merge_shader(enable_ray_query: Bool = False) -> List[UInt32]:
    """Unified Spatio-Temporal ReSTIR GI Reuse + World Radiance Cache + TC-NRC Fusion Pass.

    - Reads/writes GI reservoirs in persistent `BIND_AAA_HISTORY` (never `POST_SCRATCH`).
    - Temporal reuse + 4-tap disk spatial neighbor reuse (`emit_sota_disk_offset`) with
      clamped solid-angle Jacobian `|J| in [0.1, 10.0]` (`emit_sota_gi_jacobian`) and
      `emit_rt_shadow_query` visibility checks on reused spatial samples when `enable_ray_query=True`.
    - Integrates `sota_gi_core` World Radiance Cache irradiance fallback when WRC mode is active,
      plus TC-NRC radiance from dedicated `OPAQUE_FD` `BIND_AAA_NRC_RADIANCE`.
    - Decodes signed octahedral normals from `b_hdr[+6, +7]`.

    Early-outs untouched when `(BIND_AAA_GLOBALS[99] & (AAA_FLAG_RESTIR_GI | AAA_FLAG_NEURAL_NRC)) == 0`.
    Push[0]=w, Push[1]=h, Push[2]=cur_gi_off, Push[3]=prev_gi_off, Push[4]=dst_gi_off (all in `BIND_AAA_HISTORY`),
    Push[5]=nrc_rad_off (in `BIND_AAA_NRC_RADIANCE`), Push[6]=frame_idx, Push[7]=nrc_blend_f32,
    Push[8]=replace_hdr_gi (`1` = write demodulated irradiance directly into `b_hdr[0..2]` before SVGF, `0` = add scaled).
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_ray_query=enable_ray_query,
    )
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_hist = s.buffer(BIND_AAA_HISTORY)
    var b_surfcache = s.buffer(BIND_AAA_SURFCACHE)
    var b_nrc_rad = s.buffer(BIND_AAA_NRC_RADIANCE)
    var tlas_var: UInt32 = 0
    if enable_ray_query:
        tlas_var = s.acceleration_structure(BIND_AAA_TLAS)

    var px = s.invocation_axis(0)
    var py = s.invocation_axis(1)
    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var cur_off = s.push_word(2)
    var prev_off = s.push_word(3)
    var dst_off = s.push_word(4)
    var nrc_rad_off = s.push_word(5)
    var frame_idx = s.push_word(6)
    var nrc_blend = s.nclamp(s.push_float(7), s.float(0.0), s.float(1.0))
    var replace_hdr_gi = s.ine(s.push_word(8), s.uint(0))
    var r_flags = s.load_word(b_globals, s.uint(99))
    var active_mask = s.uint(AAA_FLAG_RESTIR_GI | AAA_FLAG_NEURAL_NRC)
    s.return_if(
        s.logical_or(
            s.ieq(s.bit_and(r_flags, active_mask), s.uint(0)),
            s.logical_or(s.uge(px, w_u), s.uge(py, h_u)),
        )
    )

    var pix = s.iadd(s.imul(py, w_u), px)
    var c_base = s.iadd(cur_off, s.imul(pix, s.uint(UInt32(RESTIR_GI_RESERVOIR_WORDS))))
    var out_px = s.fvar(s.load_float(b_hist, c_base))
    var out_py = s.fvar(s.load_float(b_hist, s.iadd(c_base, s.uint(1))))
    var out_pz = s.fvar(s.load_float(b_hist, s.iadd(c_base, s.uint(2))))
    var out_nx = s.fvar(s.load_float(b_hist, s.iadd(c_base, s.uint(3))))
    var out_ny = s.fvar(s.load_float(b_hist, s.iadd(c_base, s.uint(4))))
    var out_nz = s.fvar(s.load_float(b_hist, s.iadd(c_base, s.uint(5))))
    var out_rr = s.fvar(s.load_float(b_hist, s.iadd(c_base, s.uint(6))))
    var out_rg = s.fvar(s.load_float(b_hist, s.iadd(c_base, s.uint(7))))
    var out_rb = s.fvar(s.load_float(b_hist, s.iadd(c_base, s.uint(8))))
    var out_ws = s.fvar(s.load_float(b_hist, s.iadd(c_base, s.uint(9))))
    var out_m = s.uvar(s.load_word(b_hist, s.iadd(c_base, s.uint(10))))
    var out_ucw = s.fvar(s.load_float(b_hist, s.iadd(c_base, s.uint(11))))

    var h_base = s.imul(pix, s.uint(8))
    var cz = s.load_float(b_hdr, s.iadd(h_base, s.uint(3)))
    s.begin_if(s.flt(cz, s.float(1e5)))
    var vel_u = s.load_float(b_hdr, s.iadd(h_base, s.uint(4)))
    var vel_v = s.load_float(b_hdr, s.iadd(h_base, s.uint(5)))
    var oct_x = s.load_float(b_hdr, s.iadd(h_base, s.uint(6)))
    var oct_y = s.load_float(b_hdr, s.iadd(h_base, s.uint(7)))
    var n_dec = emit_oct_decode_normal_spv(s, oct_x, oct_y)
    var nx = n_dec[0]
    var ny = n_dec[1]
    var nz = n_dec[2]
    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    var cur_u = s.fdiv(s.fadd(s.float_from_uint(px), s.float(0.5)), fw)
    var cur_v = s.fdiv(s.fadd(s.float_from_uint(py), s.float(0.5)), fh)
    var ndc_x = s.fma(cur_u, s.float(2.0), s.float(-1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(cur_v, s.float(2.0)))
    var ray = emit_camera_ray(s, b_globals, ndc_x, ndc_y)
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var cos_fwd = s.nmax(s.float(0.05), emit_vec3_dot(s, ray.direction[0], ray.direction[1], ray.direction[2], fwd_x, fwd_y, fwd_z))
    var t_cur = s.fdiv(cz, cos_fwd)
    var wx = s.fma(ray.direction[0], t_cur, ray.origin[0])
    var wy = s.fma(ray.direction[1], t_cur, ray.origin[1])
    var wz = s.fma(ray.direction[2], t_cur, ray.origin[2])

    var seed_v = s.uvar(s.iadd(s.imul(pix, s.uint(7919)), s.imul(frame_idx, s.uint(104729))))

    # 1. Temporal reservoir reuse with clamped solid-angle Jacobian `|J|`
    var pu = s.fsub(cur_u, vel_u)
    var pv = s.fsub(cur_v, vel_v)
    var in_b = s.logical_and(
        s.logical_and(s.fge(pu, s.float(0.0)), s.flt(pu, s.float(1.0))),
        s.logical_and(s.fge(pv, s.float(0.0)), s.flt(pv, s.float(1.0))),
    )
    s.begin_if(s.logical_and(in_b, s.ine(frame_idx, s.uint(0))))
    var ppx = s.umin(s.isub(w_u, s.uint(1)), s.saturate_uint(s.fmul(pu, fw)))
    var ppy = s.umin(s.isub(h_u, s.uint(1)), s.saturate_uint(s.fmul(pv, fh)))
    var ppix = s.iadd(s.imul(ppy, w_u), ppx)
    var ph_base = s.imul(ppix, s.uint(8))
    var pz = s.load_float(b_hdr, s.iadd(ph_base, s.uint(3)))
    var poct_x = s.load_float(b_hdr, s.iadd(ph_base, s.uint(6)))
    var poct_y = s.load_float(b_hdr, s.iadd(ph_base, s.uint(7)))
    var pn_dec = emit_oct_decode_normal_spv(s, poct_x, poct_y)
    var rel_dz = s.fdiv(s.fabs(s.fsub(cz, pz)), s.nmax(s.float(0.05), cz))
    var ndot = emit_vec3_dot(s, nx, ny, nz, pn_dec[0], pn_dec[1], pn_dec[2])
    var p_base = s.iadd(prev_off, s.imul(ppix, s.uint(UInt32(RESTIR_GI_RESERVOIR_WORDS))))
    var pm = s.umin(s.load_word(b_hist, s.iadd(p_base, s.uint(10))), s.uint(RESTIR_GI_MAX_M_TEMPORAL))
    var pucw = s.load_float(b_hist, s.iadd(p_base, s.uint(11)))
    s.begin_if(s.logical_and(s.logical_and(s.flt(rel_dz, s.float(0.10)), s.fgt(ndot, s.float(0.90))), s.ine(pm, s.uint(0))))
    var psx = s.load_float(b_hist, p_base)
    var psy = s.load_float(b_hist, s.iadd(p_base, s.uint(1)))
    var psz = s.load_float(b_hist, s.iadd(p_base, s.uint(2)))
    var psnx = s.load_float(b_hist, s.iadd(p_base, s.uint(3)))
    var psny = s.load_float(b_hist, s.iadd(p_base, s.uint(4)))
    var psnz = s.load_float(b_hist, s.iadd(p_base, s.uint(5)))
    var prr = s.load_float(b_hist, s.iadd(p_base, s.uint(6)))
    var prg = s.load_float(b_hist, s.iadd(p_base, s.uint(7)))
    var prb = s.load_float(b_hist, s.iadd(p_base, s.uint(8)))
    var p_ndc_x = s.fma(pu, s.float(2.0), s.float(-1.0))
    var p_ndc_y = s.fsub(s.float(1.0), s.fmul(pv, s.float(2.0)))
    var p_ray = emit_camera_ray(s, b_globals, p_ndc_x, p_ndc_y)
    var p_cos = s.nmax(s.float(0.05), emit_vec3_dot(s, p_ray.direction[0], p_ray.direction[1], p_ray.direction[2], fwd_x, fwd_y, fwd_z))
    var p_t = s.fdiv(pz, p_cos)
    var ox = s.fma(p_ray.direction[0], p_t, p_ray.origin[0])
    var oy = s.fma(p_ray.direction[1], p_t, p_ray.origin[1])
    var oz = s.fma(p_ray.direction[2], p_t, p_ray.origin[2])
    var ph_t = emit_sota_gi_phat(s, wx, wy, wz, nx, ny, nz, psx, psy, psz, prr, prg, prb)
    var jac_t = emit_sota_gi_jacobian(s, wx, wy, wz, ox, oy, oz, psx, psy, psz, psnx, psny, psnz, ph_t[2], ph_t[3], ph_t[4], ph_t[5])
    var p_eff_t = s.select_f(jac_t[1], ph_t[0], s.float(0.0))
    var w_prev = s.fmul(s.fmul(p_eff_t, s.nmax(pucw, s.float(0.0))), s.fmul(s.float_from_uint(pm), jac_t[0]))
    var new_ws = s.fadd(s.load_f(out_ws), w_prev)
    var m_add_t = s.select_u(jac_t[1], pm, s.uint(0))
    var new_m = s.iadd(s.load_u(out_m), m_add_t)
    var hr = emit_pcg_hash_f01(s, s.load_u(seed_v))
    s.store(seed_v, hr[0])
    s.store(out_ws, new_ws)
    s.store(out_m, new_m)
    s.begin_if(s.logical_and(s.fgt(w_prev, s.float(0.0)), s.flt(s.fmul(hr[1], new_ws), w_prev)))
    s.store(out_px, psx)
    s.store(out_py, psy)
    s.store(out_pz, psz)
    s.store(out_nx, psnx)
    s.store(out_ny, psny)
    s.store(out_nz, psnz)
    s.store(out_rr, prr)
    s.store(out_rg, prg)
    s.store(out_rb, prb)
    s.end_if()
    s.end_if()
    s.end_if()

    # 2. Disk spatial neighbor reuse (4 taps, r = 12 px) with clamped `|J|` and `emit_rt_shadow_query` visibility!
    var spatial_src_off = s.select_u(s.ine(frame_idx, s.uint(0)), prev_off, cur_off)
    var sp_radius = s.float(12.0)
    for _ in range(4):
        var h_u1 = emit_pcg_hash_f01(s, s.load_u(seed_v))
        var h_u2 = emit_pcg_hash_f01(s, h_u1[0])
        var h_pick = emit_pcg_hash_f01(s, h_u2[0])
        s.store(seed_v, h_pick[0])
        var nb_pix = emit_sota_disk_offset(s, px, py, w_u, h_u, sp_radius, h_u1[1], h_u2[1])
        var nh_base = s.imul(nb_pix, s.uint(8))
        var nz_n = s.load_float(b_hdr, s.iadd(nh_base, s.uint(3)))
        var noct_x = s.load_float(b_hdr, s.iadd(nh_base, s.uint(6)))
        var noct_y = s.load_float(b_hdr, s.iadd(nh_base, s.uint(7)))
        var nn_dec = emit_oct_decode_normal_spv(s, noct_x, noct_y)
        var rel_dz_n = s.fdiv(s.fabs(s.fsub(cz, nz_n)), s.nmax(s.float(0.05), cz))
        var ndot_n = emit_vec3_dot(s, nx, ny, nz, nn_dec[0], nn_dec[1], nn_dec[2])
        var nb_base = s.iadd(spatial_src_off, s.imul(nb_pix, s.uint(UInt32(RESTIR_GI_RESERVOIR_WORDS))))
        var nm = s.umin(s.load_word(b_hist, s.iadd(nb_base, s.uint(10))), s.uint(RESTIR_GI_MAX_M_TEMPORAL))
        var nucw = s.load_float(b_hist, s.iadd(nb_base, s.uint(11)))
        var geom_ok = s.logical_and(
            s.logical_and(s.flt(nz_n, s.float(1e5)), s.flt(rel_dz_n, s.float(0.10))),
            s.logical_and(s.fgt(ndot_n, s.float(0.80)), s.ine(nm, s.uint(0))),
        )
        s.begin_if(geom_ok)
        var nsx = s.load_float(b_hist, nb_base)
        var nsy = s.load_float(b_hist, s.iadd(nb_base, s.uint(1)))
        var nsz = s.load_float(b_hist, s.iadd(nb_base, s.uint(2)))
        var nsnx = s.load_float(b_hist, s.iadd(nb_base, s.uint(3)))
        var nsny = s.load_float(b_hist, s.iadd(nb_base, s.uint(4)))
        var nsnz = s.load_float(b_hist, s.iadd(nb_base, s.uint(5)))
        var nrr = s.load_float(b_hist, s.iadd(nb_base, s.uint(6)))
        var nrg = s.load_float(b_hist, s.iadd(nb_base, s.uint(7)))
        var nrb = s.load_float(b_hist, s.iadd(nb_base, s.uint(8)))
        var nb_px_u = s.umod(nb_pix, w_u)
        var nb_py_u = s.udiv(nb_pix, w_u)
        var nb_u = s.fdiv(s.fadd(s.float_from_uint(nb_px_u), s.float(0.5)), fw)
        var nb_v = s.fdiv(s.fadd(s.float_from_uint(nb_py_u), s.float(0.5)), fh)
        var nb_ray = emit_camera_ray(s, b_globals, s.fma(nb_u, s.float(2.0), s.float(-1.0)), s.fsub(s.float(1.0), s.fmul(nb_v, s.float(2.0))))
        var nb_cos = s.nmax(s.float(0.05), emit_vec3_dot(s, nb_ray.direction[0], nb_ray.direction[1], nb_ray.direction[2], fwd_x, fwd_y, fwd_z))
        var nb_t = s.fdiv(nz_n, nb_cos)
        var nox = s.fma(nb_ray.direction[0], nb_t, nb_ray.origin[0])
        var noy = s.fma(nb_ray.direction[1], nb_t, nb_ray.origin[1])
        var noz = s.fma(nb_ray.direction[2], nb_t, nb_ray.origin[2])
        var ph_n = emit_sota_gi_phat(s, wx, wy, wz, nx, ny, nz, nsx, nsy, nsz, nrr, nrg, nrb)
        var jac_n = emit_sota_gi_jacobian(s, wx, wy, wz, nox, noy, noz, nsx, nsy, nsz, nsnx, nsny, nsnz, ph_n[2], ph_n[3], ph_n[4], ph_n[5])
        var p_eff_n = s.fvar(s.select_f(jac_n[1], ph_n[0], s.float(0.0)))
        if enable_ray_query:
            s.begin_if(s.fgt(s.load_f(p_eff_n), s.float(0.0)))
            var vis_n = emit_rt_shadow_query(
                s, tlas_var, wx, wy, wz, nx, ny, nz, ph_n[2], ph_n[3], ph_n[4],
                s.nmax(s.float(0.001), s.fsub(s.fmul(ph_n[5], s.float(0.995)), s.float(0.01))),
            )
            s.store(p_eff_n, s.fmul(s.load_f(p_eff_n), vis_n))
            s.end_if()
        var p_eff_val = s.load_f(p_eff_n)
        var w_sp = s.fmul(s.fmul(p_eff_val, s.nmax(nucw, s.float(0.0))), s.fmul(s.float_from_uint(nm), jac_n[0]))
        var sp_ws = s.fadd(s.load_f(out_ws), w_sp)
        var sp_dark = s.fle(s.fma(nrr, s.float(0.2126), s.fma(nrg, s.float(0.7152), s.fmul(nrb, s.float(0.0722)))), s.float(0.0))
        var m_add_sp = s.select_u(s.logical_or(s.fgt(p_eff_val, s.float(0.0)), sp_dark), nm, s.uint(0))
        s.store(out_ws, sp_ws)
        s.store(out_m, s.iadd(s.load_u(out_m), m_add_sp))
        s.begin_if(s.logical_and(s.fgt(w_sp, s.float(0.0)), s.flt(s.fmul(h_pick[1], sp_ws), w_sp)))
        s.store(out_px, nsx)
        s.store(out_py, nsy)
        s.store(out_pz, nsz)
        s.store(out_nx, nsnx)
        s.store(out_ny, nsny)
        s.store(out_nz, nsnz)
        s.store(out_rr, nrr)
        s.store(out_rg, nrg)
        s.store(out_rb, nrb)
        s.end_if()
        s.end_if()

    # Finalize unbiased contribution weight `W = w_sum / (M * p_hat(y))`
    var fin_ph = emit_sota_gi_phat(
        s, wx, wy, wz, nx, ny, nz,
        s.load_f(out_px), s.load_f(out_py), s.load_f(out_pz),
        s.load_f(out_rr), s.load_f(out_rg), s.load_f(out_rb),
    )
    var fin_den = s.fmul(s.float_from_uint(s.load_u(out_m)), fin_ph[0])
    s.store(out_ucw, s.select_f(s.fgt(fin_den, s.float(1e-7)), s.fdiv(s.load_f(out_ws), fin_den), s.float(0.0)))

    # Unified World Radiance Cache fallback when `sota_gi_world_cache` is active and reservoir has zero weight
    var gi_scale = s.fmul(s.load_f(out_ucw), fin_ph[1])
    var gi_r = s.fvar(s.fmul(s.load_f(out_rr), gi_scale))
    var gi_g = s.fvar(s.fmul(s.load_f(out_rg), gi_scale))
    var gi_b = s.fvar(s.fmul(s.load_f(out_rb), gi_scale))
    var wrc_mode = emit_sota_gi_mode(s, b_surfcache)
    s.begin_if(s.logical_and(s.ine(wrc_mode, s.uint(0)), s.fle(s.load_f(out_ucw), s.float(1e-7))))
    var wrc_rgb = emit_sota_wrc_irradiance(s, b_surfcache, _ctrl(s, b_surfcache, SOTA_CTRL_CUR_BANK), wx, wy, wz, nx, ny, nz)
    s.begin_if(s.fgt(wrc_rgb[3], s.float(1e-4)))
    s.store(gi_r, wrc_rgb[0])
    s.store(gi_g, wrc_rgb[1])
    s.store(gi_b, wrc_rgb[2])
    s.end_if()
    s.end_if()

    # Fuse TC-NRC multi-bounce radiance from dedicated `OPAQUE_FD` `BIND_AAA_NRC_RADIANCE`
    s.begin_if(s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_NEURAL_NRC)), s.uint(0)))
    var nb = s.iadd(nrc_rad_off, s.imul(pix, s.uint(3)))
    var nr = s.nmax(s.float(0.0), s.nmin(s.float(16.0), s.load_float(b_nrc_rad, nb)))
    var ng = s.nmax(s.float(0.0), s.nmin(s.float(16.0), s.load_float(b_nrc_rad, s.iadd(nb, s.uint(1)))))
    var nbv = s.nmax(s.float(0.0), s.nmin(s.float(16.0), s.load_float(b_nrc_rad, s.iadd(nb, s.uint(2)))))
    var om_b = s.fsub(s.float(1.0), nrc_blend)
    s.store(gi_r, s.fma(nr, nrc_blend, s.fmul(s.load_f(gi_r), om_b)))
    s.store(gi_g, s.fma(ng, nrc_blend, s.fmul(s.load_f(gi_g), om_b)))
    s.store(gi_b, s.fma(nbv, nrc_blend, s.fmul(s.load_f(gi_b), om_b)))
    s.end_if()

    var cur_hr = s.load_float(b_hdr, h_base)
    var cur_hg = s.load_float(b_hdr, s.iadd(h_base, s.uint(1)))
    var cur_hb = s.load_float(b_hdr, s.iadd(h_base, s.uint(2)))
    var out_hr = s.select_f(replace_hdr_gi, s.load_f(gi_r), s.fma(s.load_f(gi_r), s.float(0.35), cur_hr))
    var out_hg = s.select_f(replace_hdr_gi, s.load_f(gi_g), s.fma(s.load_f(gi_g), s.float(0.35), cur_hg))
    var out_hb = s.select_f(replace_hdr_gi, s.load_f(gi_b), s.fma(s.load_f(gi_b), s.float(0.35), cur_hb))
    s.store_float(b_hdr, h_base, out_hr)
    s.store_float(b_hdr, s.iadd(h_base, s.uint(1)), out_hg)
    s.store_float(b_hdr, s.iadd(h_base, s.uint(2)), out_hb)
    s.end_if()

    var d_base = s.iadd(dst_off, s.imul(pix, s.uint(UInt32(RESTIR_GI_RESERVOIR_WORDS))))
    s.store_float(b_hist, d_base, s.load_f(out_px))
    s.store_float(b_hist, s.iadd(d_base, s.uint(1)), s.load_f(out_py))
    s.store_float(b_hist, s.iadd(d_base, s.uint(2)), s.load_f(out_pz))
    s.store_float(b_hist, s.iadd(d_base, s.uint(3)), s.load_f(out_nx))
    s.store_float(b_hist, s.iadd(d_base, s.uint(4)), s.load_f(out_ny))
    s.store_float(b_hist, s.iadd(d_base, s.uint(5)), s.load_f(out_nz))
    s.store_float(b_hist, s.iadd(d_base, s.uint(6)), s.load_f(out_rr))
    s.store_float(b_hist, s.iadd(d_base, s.uint(7)), s.load_f(out_rg))
    s.store_float(b_hist, s.iadd(d_base, s.uint(8)), s.load_f(out_rb))
    s.store_float(b_hist, s.iadd(d_base, s.uint(9)), s.load_f(out_ws))
    s.store_word(b_hist, s.iadd(d_base, s.uint(10)), s.load_u(out_m))
    s.store_float(b_hist, s.iadd(d_base, s.uint(11)), s.load_f(out_ucw))
    return s.finish()
