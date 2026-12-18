"""Factored AAA Deferred VisBuffer Shading Preamble, Lighting Epilogue & Classification (`aaa_visbuffer_shade.mojo`).

Extracted from `aaa_gi_svgf.mojo` so custom `SurfaceShader` compilation (`surface_shader.mojo`)
shares the exact deferred VisBuffer decode, PBR multi-lobe BSDF, VSM/RT shadows, clustered+LTC
lights, SH9+RT GI, cubemap+RT reflections, Kulla-Conty synthesis, clearcoat, aerial perspective,
and SVGF/ReBLUR outputs without importing SVGF / SurfaceCache / PathTracer into sketch guests.
"""
from flint.render.spirv import (
    AaaSpirvModule,
    DECORATION_NON_WRITABLE,
    MODEL_GL_COMPUTE,
    OP_DECORATE,
    emit,
)
from flint.render.aaa_visbuffer import (
    AAA_IMPOSTOR_VIS_ML_P1,
    AAA_INSTANCE_FLVM_PAGE_BIT,
    AAA_INSTANCE_WORDS,
    AAA_MAX_BINDLESS,
    AAA_ORTHO_HEIGHT_WORD,
    AAA_PUSH_WORDS,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_BRDF_LUT,
    BIND_AAA_CLUSTERS,
    BIND_AAA_DEPTH_TEX,
    BIND_AAA_ENV_CUBE,
    BIND_AAA_FLVM_PAGE_POOL,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_INDICES,
    BIND_AAA_INSTANCES,
    BIND_AAA_LTC_LUT,
    BIND_AAA_MATERIALS,
    BIND_AAA_MESHLETS,
    BIND_AAA_POST_SCRATCH,
    BIND_AAA_SKINNING,
    BIND_AAA_SURFCACHE,
    BIND_AAA_TLAS,
    BIND_AAA_VERTICES,
    BIND_AAA_VIS_TEX,
    BIND_AAA_VSM_TABLE,
    BIND_AAA_VSM_TEX,
    emit_decode_instance_tint_rgb_spv,
    emit_mat4_mul_point,
    emit_ray_barycentrics,
    emit_background_color,
    emit_vec3_cross,
    emit_vec3_dot,
    emit_vec3_normalize,
)
from flint.render.aaa_bsdf import (
    AAA_MATERIAL_WORDS,
    AAA_MAT_INTERIOR_PARALLAX,
    AAA_MAT_SSS_BIT,
    emit_direct_multilobe_bsdf,
    emit_iridescence_f0,
    emit_kaplanyan_specular_aa,
)
from flint.render.aaa_showcase_effects import (
    emit_forzatech_road_wetness_spv,
    emit_parallax_windowbox_spv,
)
from flint.render.aaa_vsm import emit_vsm_pcss_shadow
from flint.render.material_graph import (
    AAA_GLOBALS_DECAL_COUNT_WORD,
    AAA_GLOBALS_DECAL_TABLE_WORD,
    AAA_MAX_DECALS,
    DECAL_BLEND_ALBEDO,
    DECAL_BLEND_METALLIC,
    DECAL_BLEND_NORMAL,
    DECAL_BLEND_ROUGHNESS,
    DECAL_BLEND_STAIN_MULTIPLY,
    GPU_DECAL_VOLUME_WORDS,
)
from flint.render.aaa_foliage_field import DECAL_BLEND_EMISSIVE
from flint.render.aaa_post_tsr import AAA_POST_BLOOM_BASE
from flint.render.aaa_ibl import (
    emit_eval_local_reflection_probes_spv,
    emit_eval_sh9_irradiance,
)
from flint.render.aaa_raytracing import (
    RAY_FLAG_OPAQUE_KHR,
    emit_rt_shadow_query,
    emit_rt_surface_cache_ray,
    emit_rt_textured_hit_shade,
)
from flint.render.aaa_clustered_lights import (
    AAA_CLUSTER_LIGHTS_BASE,
    AAA_CLUSTER_LIGHT_WORDS,
    AAA_DECAL_CLUSTER_COUNTS_BASE,
    AAA_DECAL_CLUSTER_HEADER_BASE,
    AAA_DECAL_CLUSTER_IDS_BASE,
    AAA_DECAL_CLUSTER_ID_WORDS_PER_CELL,
    AAA_DECAL_CLUSTER_MAX_PER_CELL,
    AAA_GLOBALS_RESTIR_WORD,
    AAA_TOTAL_CLUSTERS,
    emit_eval_clustered_and_ltc_lights,
    emit_eval_single_cluster_light,
    emit_restir_candidate_selection_spv,
)
from flint.render.aaa_skinning_rt import (
    AAA_GLOBALS_SKIN_PREV_POS_BASE_WORD,
    AAA_SKIN_PREV_POS_BASE,
)
from flint.render.sota_shadow_contact import emit_sota_shadow_contact
from flint.render.aaa_sky_atmosphere import (
    AAA_GLOBALS_CLOUD_SHADOW_META_WORD,
    emit_oct_encode_normal_spv,
    emit_sample_cloud_shadow_spv,
)
from flint.render.sota_gi_core import (
    SOTA_CTRL_MODE,
    SOTA_GI_BASE,
    SOTA_GI_MODE_PATH,
)

# Render feature flags in `BIND_AAA_GLOBALS[99]`
comptime AAA_FLAG_VSM: UInt32 = 1
comptime AAA_FLAG_RT_SHADOWS: UInt32 = 2
comptime AAA_FLAG_RT_REFLECTIONS: UInt32 = 4
comptime AAA_FLAG_RT_SURFACE_GI: UInt32 = 8
comptime AAA_FLAG_FURNACE_WHITE_DOME: UInt32 = 16
comptime AAA_FLAG_CLUSTERED_LIGHTS: UInt32 = 32
comptime AAA_FLAG_AERIAL_PERSPECTIVE: UInt32 = 64
comptime AAA_FLAG_RESTIR_DI: UInt32 = 128
comptime AAA_FLAG_GLASS: UInt32 = 256
comptime _AAA_FLAG_RESTIR_GI_BIT: UInt32 = 512
comptime _AAA_FLAG_NEURAL_NRC_BIT: UInt32 = 1024
comptime AAA_GLOBALS_SHORE_WET_WORD: Int = 623  # Float32: coupled shoreline wetness band meters (0 = off)

comptime AAA_SHADE_CLASS_SKY: Int = 0
comptime AAA_SHADE_CLASS_UNLIT: Int = 1
comptime AAA_SHADE_CLASS_STANDARD_PBR: Int = 2
comptime AAA_SHADE_CLASS_FOLIAGE_SSS: Int = 3
comptime AAA_SHADE_CLASS_COMPLEX: Int = 4
comptime AAA_SHADE_CLASS_CUSTOM: Int = 5
comptime AAA_SHADE_CLASS_COUNT: Int = 6
comptime AAA_SHADE_CLASS_ALL: Int = -1


@always_inline
def tile_classify_word_offset(max_pix: Int) -> Int:
    return AAA_POST_BLOOM_BASE + max_pix * 8


def emit_pcg_hash_f01(mut s: AaaSpirvModule, seed_in: UInt32) -> Tuple[UInt32, UInt32]:
    """Fast GPU PCG hash returning `(next_seed_u32, uniform_float_01)`."""
    var st = s.iadd(s.imul(seed_in, s.uint(747796405)), s.uint(2891336453))
    var wd = s.imul(s.bit_xor(s.shr(st, s.iadd(s.shr(st, s.uint(28)), s.uint(4))), st), s.uint(277803737))
    var res = s.bit_xor(s.shr(wd, s.uint(22)), wd)
    var f01 = s.fmul(s.float_from_uint(s.bit_and(res, s.uint(0x00FFFFFF))), s.float(1.0 / 16777216.0))
    return (res, f01)


def emit_cosine_hemisphere_dir(
    mut s: AaaSpirvModule,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
    u1: UInt32,
    u2: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Builds an orthonormal basis around `N` and maps `(u1, u2)` to a cosine-weighted hemisphere ray."""
    var r = s.fsqrt(s.nclamp(u1, s.float(0.0), s.float(1.0)))
    var phi = s.fmul(u2, s.float(6.283185307))
    var lx = s.fmul(r, s.fcos(phi))
    var ly = s.fmul(r, s.fsin(phi))
    var lz = s.fsqrt(s.nmax(s.float(0.0001), s.fsub(s.float(1.0), u1)))

    var up_is_y = s.flt(s.fabs(ny), s.float(0.92))
    var hx = s.select_f(up_is_y, s.float(0.0), s.float(1.0))
    var hy = s.select_f(up_is_y, s.float(1.0), s.float(0.0))
    var hz = s.float(0.0)
    var t_raw = emit_vec3_cross(s, hx, hy, hz, nx, ny, nz)
    var tang = emit_vec3_normalize(s, t_raw[0], t_raw[1], t_raw[2])
    var bitan = emit_vec3_cross(s, nx, ny, nz, tang[0], tang[1], tang[2])

    var wx = s.fma(tang[0], lx, s.fma(bitan[0], ly, s.fmul(nx, lz)))
    var wy = s.fma(tang[1], lx, s.fma(bitan[1], ly, s.fmul(ny, lz)))
    var wz = s.fma(tang[2], lx, s.fma(bitan[2], ly, s.fmul(nz, lz)))
    return emit_vec3_normalize(s, wx, wy, wz)


def emit_decode_vertex_ao_spv(mut s: AaaSpirvModule, meta: UInt32) -> UInt32:
    """Decodes per-vertex AO supporting both legacy `(ao_u8 << 8) | 0xFFFF0000` and `bits 2..7` (`0..63`)."""
    var is_legacy = s.ieq(s.bit_and(meta, s.uint(0xFFFF0000)), s.uint(0xFFFF0000))
    var leg_ao = s.fmul(s.float_from_uint(s.bit_and(s.shr(meta, s.uint(8)), s.uint(0xFF))), s.float(1.0 / 255.0))
    var new_ao = s.fmul(s.float_from_uint(s.bit_and(s.shr(meta, s.uint(2)), s.uint(0x3F))), s.float(1.0 / 63.0))
    return s.select_f(is_legacy, leg_ao, new_ao)


def emit_jimenez_multibounce_ao_spv(
    mut s: AaaSpirvModule,
    vis_ao: UInt32,
    alb_r: UInt32,
    alb_g: UInt32,
    alb_b: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Jimenez et al. (SIGGRAPH 2016) cubic multi-bounce albedo-tinted ambient occlusion."""
    var out = List[UInt32]()
    for rho in [alb_r, alb_g, alb_b]:
        var a = s.fma(s.float(2.0404), rho, s.float(-0.3324))
        var b = s.fma(s.float(-4.7951), rho, s.float(0.6417))
        var c = s.fma(s.float(2.7552), rho, s.float(0.6903))
        var poly = s.fmul(s.fma(s.fma(vis_ao, a, b), vis_ao, c), vis_ao)
        out.append(s.nclamp(s.nmax(vis_ao, poly), s.float(0.0), s.float(1.0)))
    return (out[0], out[1], out[2])


def emit_gtso_spec_occlusion_spv(
    mut s: AaaSpirvModule,
    ndotv: UInt32,
    vis_ao: UInt32,
    roughness: UInt32,
) -> UInt32:
    """Lagarde & de Rousiers / Jimenez Ground-Truth Specular Occlusion (`GTSO`)."""
    var alpha = s.fmul(roughness, roughness)
    var expo = s.exp2(s.fma(s.float(-16.0), alpha, s.float(-1.0)))
    var base = s.nmax(s.float(1e-4), s.fadd(ndotv, vis_ao))
    return s.nclamp(s.fadd(s.fsub(s.fpow(base, expo), s.float(1.0)), vis_ao), s.float(0.0), s.float(1.0))


def emit_heitz_bounded_vndf_dir(
    mut s: AaaSpirvModule,
    nx: UInt32,
    ny: UInt32,
    nz: UInt32,
    gnx: UInt32,
    gny: UInt32,
    gnz: UInt32,
    vx: UInt32,
    vy: UInt32,
    vz: UInt32,
    eff_rough: UInt32,
    u1: UInt32,
    u2: UInt32,
    use_stochastic: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """SPIR-V Heitz 2018 Spherical-Cap Bounded `VNDF` reflection direction sampler."""
    var two_nv = s.fmul(s.float(2.0), emit_vec3_dot(s, nx, ny, nz, vx, vy, vz))
    var mir_x = s.fsub(s.fmul(nx, two_nv), vx)
    var mir_y = s.fsub(s.fmul(ny, two_nv), vy)
    var mir_z = s.fsub(s.fmul(nz, two_nv), vz)

    var out_x = s.fvar(mir_x)
    var out_y = s.fvar(mir_y)
    var out_z = s.fvar(mir_z)

    s.begin_if(s.logical_and(use_stochastic, s.fgt(eff_rough, s.float(0.048))))
    var up_is_y = s.flt(s.fabs(ny), s.float(0.92))
    var hx_u = s.select_f(up_is_y, s.float(0.0), s.float(1.0))
    var hy_u = s.select_f(up_is_y, s.float(1.0), s.float(0.0))
    var t_raw = emit_vec3_cross(s, hx_u, hy_u, s.float(0.0), nx, ny, nz)
    var tang = emit_vec3_normalize(s, t_raw[0], t_raw[1], t_raw[2])
    var bitan = emit_vec3_cross(s, nx, ny, nz, tang[0], tang[1], tang[2])

    var vlx = emit_vec3_dot(s, vx, vy, vz, tang[0], tang[1], tang[2])
    var vly = emit_vec3_dot(s, vx, vy, vz, bitan[0], bitan[1], bitan[2])
    var vlz = s.nmax(s.float(1e-4), emit_vec3_dot(s, vx, vy, vz, nx, ny, nz))

    var alpha = s.nclamp(s.fmul(s.fmul(eff_rough, eff_rough), s.float(0.82)), s.float(0.002), s.float(0.32))
    var vh = emit_vec3_normalize(s, s.fmul(alpha, vlx), s.fmul(alpha, vly), vlz)

    var lensq = s.fma(vh[0], vh[0], s.fmul(vh[1], vh[1]))
    var has_t1 = s.fgt(lensq, s.float(1e-6))
    var inv_l1 = s.inverse_sqrt(s.nmax(s.float(1e-8), lensq))
    var t1x = s.select_f(has_t1, s.fmul(s.fneg(vh[1]), inv_l1), s.float(1.0))
    var t1y = s.select_f(has_t1, s.fmul(vh[0], inv_l1), s.float(0.0))
    var t1z = s.float(0.0)
    var t2 = emit_vec3_cross(s, vh[0], vh[1], vh[2], t1x, t1y, t1z)

    var rad = s.fsqrt(s.nclamp(u1, s.float(0.0), s.float(0.999)))
    var phi = s.fmul(u2, s.float(6.283185307))
    var p1 = s.fmul(rad, s.fcos(phi))
    var p2_raw = s.fmul(rad, s.fsin(phi))
    var s_cap = s.fmul(s.float(0.5), s.fadd(s.float(1.0), vh[2]))
    var p2 = s.fma(
        s.fsub(s.float(1.0), s_cap),
        s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fmul(p1, p1)))),
        s.fmul(s_cap, p2_raw),
    )
    var p3 = s.fsqrt(s.nmax(s.float(0.0), s.fsub(s.float(1.0), s.fma(p1, p1, s.fmul(p2, p2)))))

    var nhx = s.fma(t1x, p1, s.fma(t2[0], p2, s.fmul(vh[0], p3)))
    var nhy = s.fma(t1y, p1, s.fma(t2[1], p2, s.fmul(vh[1], p3)))
    var nhz = s.fma(t1z, p1, s.fma(t2[2], p2, s.fmul(vh[2], p3)))
    var h_loc = emit_vec3_normalize(s, s.fmul(alpha, nhx), s.fmul(alpha, nhy), s.nmax(s.float(1e-4), nhz))

    var hwx = s.fma(tang[0], h_loc[0], s.fma(bitan[0], h_loc[1], s.fmul(nx, h_loc[2])))
    var hwy = s.fma(tang[1], h_loc[0], s.fma(bitan[1], h_loc[1], s.fmul(ny, h_loc[2])))
    var hwz = s.fma(tang[2], h_loc[0], s.fma(bitan[2], h_loc[1], s.fmul(nz, h_loc[2])))
    var hw = emit_vec3_normalize(s, hwx, hwy, hwz)

    var two_vh = s.fmul(s.float(2.0), s.nmax(s.float(0.0), emit_vec3_dot(s, vx, vy, vz, hw[0], hw[1], hw[2])))
    var l_cand = emit_vec3_normalize(
        s,
        s.fsub(s.fmul(hw[0], two_vh), vx),
        s.fsub(s.fmul(hw[1], two_vh), vy),
        s.fsub(s.fmul(hw[2], two_vh), vz),
    )
    var above_geom = s.fgt(emit_vec3_dot(s, gnx, gny, gnz, l_cand[0], l_cand[1], l_cand[2]), s.float(0.002))
    s.begin_if(above_geom)
    s.store(out_x, l_cand[0])
    s.store(out_y, l_cand[1])
    s.store(out_z, l_cand[2])
    s.end_if()
    s.end_if()

    return (s.load_f(out_x), s.load_f(out_y), s.load_f(out_z))


def emit_classify_material_spv(
    mut s: AaaSpirvModule,
    b_materials: UInt32,
    mat_id: UInt32,
    n_mats: UInt32,
) -> UInt32:
    """Mutually exclusive material shade-class classifier matching `aaa_tile_classify_shader` and
    `aaa_deferred_shade_class_shader`:
      5 = CUSTOM (`word[14] < 0`)
      1 = UNLIT (`word[19] < 0`)
      4 = COMPLEX (`clearcoat > 0.001 || iridescence > 0.001 || max(sheen_color) > 0.001 || word[11] < 0 || interior_parallax`)
      3 = FOLIAGE_SSS (`word[3] < 0 || word[7] < 0 || AAA_MAT_SSS_BIT`)
      2 = STANDARD_PBR (default opaque PBR + terrain splat).
    """
    var has_n = s.ine(n_mats, s.uint(0))
    var eff_mat = s.select_u(has_n, s.umin(mat_id, s.isub(s.umax(n_mats, s.uint(1)), s.uint(1))), mat_id)
    var m_base = s.imul(eff_mat, s.uint(UInt32(AAA_MATERIAL_WORDS)))

    var w3 = s.load_float(b_materials, s.iadd(m_base, s.uint(3)))
    var w6 = s.load_float(b_materials, s.iadd(m_base, s.uint(6)))
    var w7 = s.load_float(b_materials, s.iadd(m_base, s.uint(7)))
    var w11 = s.load_float(b_materials, s.iadd(m_base, s.uint(11)))
    var w13 = s.load_float(b_materials, s.iadd(m_base, s.uint(13)))
    var w14 = s.load_float(b_materials, s.iadd(m_base, s.uint(14)))
    var w16 = s.load_float(b_materials, s.iadd(m_base, s.uint(16)))
    var w17 = s.load_float(b_materials, s.iadd(m_base, s.uint(17)))
    var w18 = s.load_float(b_materials, s.iadd(m_base, s.uint(18)))
    var w19 = s.load_float(b_materials, s.iadd(m_base, s.uint(19)))
    var w23 = s.load_word(b_materials, s.iadd(m_base, s.uint(23)))

    var is_custom = s.flt(w14, s.float(0.0))
    var is_unlit = s.flt(w19, s.float(0.0))
    var max_sheen = s.nmax(w16, s.nmax(w17, w18))
    var has_cc = s.fgt(w6, s.float(0.001))
    var has_irid = s.fgt(w13, s.float(0.001))
    var has_sheen = s.fgt(max_sheen, s.float(0.001))
    var has_wet = s.flt(w11, s.float(0.0))
    var has_par = s.ine(s.bit_and(w23, s.uint(AAA_MAT_INTERIOR_PARALLAX)), s.uint(0))
    var is_complex = s.logical_or(
        s.logical_or(has_cc, has_irid),
        s.logical_or(has_sheen, s.logical_or(has_wet, has_par)),
    )
    var has_am = s.flt(w3, s.float(0.0))
    var has_fol = s.flt(w7, s.float(0.0))
    var has_sss = s.ine(s.bit_and(w23, s.uint(AAA_MAT_SSS_BIT)), s.uint(0))
    var is_foliage = s.logical_or(has_am, s.logical_or(has_fol, has_sss))

    return s.select_u(
        is_custom,
        s.uint(UInt32(AAA_SHADE_CLASS_CUSTOM)),
        s.select_u(
            is_unlit,
            s.uint(UInt32(AAA_SHADE_CLASS_UNLIT)),
            s.select_u(
                is_complex,
                s.uint(UInt32(AAA_SHADE_CLASS_COMPLEX)),
                s.select_u(
                    is_foliage,
                    s.uint(UInt32(AAA_SHADE_CLASS_FOLIAGE_SSS)),
                    s.uint(UInt32(AAA_SHADE_CLASS_STANDARD_PBR)),
                ),
            ),
        ),
    )


def emit_shade_pixel_coords(
    mut s: AaaSpirvModule,
    b_post: UInt32,
    use_tile_list: Bool,
) -> Tuple[UInt32, UInt32]:
    if not use_tile_list:
        return (s.invocation_axis(0), s.invocation_axis(1))
    var tile_list_base = s.push_word(7)
    var wg_x = s.workgroup_axis(0)
    var tile_coord = s.load_word(b_post, s.iadd(tile_list_base, wg_x))
    var tx = s.bit_and(tile_coord, s.uint(0xFFFF))
    var ty = s.shr(tile_coord, s.uint(16))
    var px = s.iadd(s.imul(tx, s.uint(8)), s.local_axis(0))
    var py = s.iadd(s.imul(ty, s.uint(8)), s.local_axis(1))
    return (px, py)


struct VisBufferShadePreamble(Copyable, Movable):
    var b_verts: UInt32
    var b_indices: UInt32
    var b_meshlets: UInt32
    var b_instances: UInt32
    var b_materials: UInt32
    var b_globals: UInt32
    var b_hdr: UInt32
    var b_vsm: UInt32
    var b_surfcache: UInt32
    var b_clusters: UInt32
    var b_skinning: UInt32
    var b_post: UInt32
    var b_hist: UInt32
    var depth_samp: Tuple[UInt32, UInt32]
    var vsm_samp: Tuple[UInt32, UInt32]
    var env_cube: Tuple[UInt32, UInt32]
    var brdf_lut: Tuple[UInt32, UInt32]
    var ltc_lut: Tuple[UInt32, UInt32]
    var bindless_arr: Tuple[UInt32, UInt32]
    var tlas_var: UInt32
    var w_u: UInt32
    var h_u: UInt32
    var gi_rays_u: UInt32
    var demod_gi: UInt32
    var demod_spec: UInt32
    var spec_in_off: UInt32
    var n_mats_u: UInt32
    var px: UInt32
    var py: UInt32
    var pix_idx_u: UInt32
    var out_pix_base: UInt32
    var post_pix_base: UInt32
    var spec_pix_base: UInt32
    var r_flags: UInt32
    var frame_idx: UInt32
    var max_env_mip: UInt32
    var time_sec: UInt32
    var is_furnace: UInt32
    var ray_c: Tuple[UInt32, UInt32, UInt32]
    var vx: UInt32
    var vy: UInt32
    var vz: UInt32
    var inst_id: UInt32
    var mat_id: UInt32
    var b0: UInt32
    var b1: UInt32
    var b2: UInt32
    var wx: UInt32
    var wy: UInt32
    var wz: UInt32
    var cur_loc_x: UInt32
    var cur_loc_y: UInt32
    var cur_loc_z: UInt32
    var vel_u: UInt32
    var vel_v: UInt32
    var wn_geom: Tuple[UInt32, UInt32, UInt32]
    var wn_dx: Tuple[UInt32, UInt32, UInt32]
    var wn_dy: Tuple[UInt32, UInt32, UInt32]
    var wt_u: Tuple[UInt32, UInt32, UInt32]
    var wb_u: Tuple[UInt32, UInt32, UInt32]
    var uv_u: UInt32
    var uv_v: UInt32
    var ddx_u: UInt32
    var ddx_v: UInt32
    var ddy_u: UInt32
    var ddy_v: UInt32
    var z_lin: UInt32
    var cam_dist: UInt32
    var meta0: UInt32
    var meta1: UInt32
    var meta2: UInt32
    var vtx_ao: UInt32
    var mat_w26: UInt32
    var mat_w27: UInt32

    def __init__(out self):
        self.b_verts = 0
        self.b_indices = 0
        self.b_meshlets = 0
        self.b_instances = 0
        self.b_materials = 0
        self.b_globals = 0
        self.b_hdr = 0
        self.b_vsm = 0
        self.b_surfcache = 0
        self.b_clusters = 0
        self.b_skinning = 0
        self.b_post = 0
        self.b_hist = 0
        self.depth_samp = (0, 0)
        self.vsm_samp = (0, 0)
        self.env_cube = (0, 0)
        self.brdf_lut = (0, 0)
        self.ltc_lut = (0, 0)
        self.bindless_arr = (0, 0)
        self.tlas_var = 0
        self.w_u = 0
        self.h_u = 0
        self.gi_rays_u = 0
        self.demod_gi = 0
        self.demod_spec = 0
        self.spec_in_off = 0
        self.n_mats_u = 0
        self.px = 0
        self.py = 0
        self.pix_idx_u = 0
        self.out_pix_base = 0
        self.post_pix_base = 0
        self.spec_pix_base = 0
        self.r_flags = 0
        self.frame_idx = 0
        self.max_env_mip = 0
        self.time_sec = 0
        self.is_furnace = 0
        self.ray_c = (0, 0, 0)
        self.vx = 0
        self.vy = 0
        self.vz = 0
        self.inst_id = 0
        self.mat_id = 0
        self.b0 = 0
        self.b1 = 0
        self.b2 = 0
        self.wx = 0
        self.wy = 0
        self.wz = 0
        self.cur_loc_x = 0
        self.cur_loc_y = 0
        self.cur_loc_z = 0
        self.vel_u = 0
        self.vel_v = 0
        self.wn_geom = (0, 0, 0)
        self.wn_dx = (0, 0, 0)
        self.wn_dy = (0, 0, 0)
        self.wt_u = (0, 0, 0)
        self.wb_u = (0, 0, 0)
        self.uv_u = 0
        self.uv_v = 0
        self.ddx_u = 0
        self.ddx_v = 0
        self.ddy_u = 0
        self.ddy_v = 0
        self.z_lin = 0
        self.cam_dist = 0
        self.meta0 = 0
        self.meta1 = 0
        self.meta2 = 0
        self.vtx_ao = 0
        self.mat_w26 = 0
        self.mat_w27 = 0


@always_inline
def _shade_mark_readonly_ssbo(mut s: AaaSpirvModule, buf_id: UInt32):
    """Emits `OpDecorate <buf_id> NonWritable` (24) so Blackwell routes read-only SSBOs through constant/RO cache."""
    emit(s.decorations, OP_DECORATE, buf_id, DECORATION_NON_WRITABLE)


def _emit_camera_ray_from_basis(
    mut s: AaaSpirvModule,
    ortho: UInt32,
    cam_x: UInt32,
    cam_y: UInt32,
    cam_z: UInt32,
    fwd_x: UInt32,
    fwd_y: UInt32,
    fwd_z: UInt32,
    rgt_x: UInt32,
    rgt_y: UInt32,
    rgt_z: UInt32,
    up_x: UInt32,
    up_y: UInt32,
    up_z: UInt32,
    tan_x: UInt32,
    tan_y: UInt32,
    ndc_x: UInt32,
    ndc_y: UInt32,
) -> Tuple[Tuple[UInt32, UInt32, UInt32], Tuple[UInt32, UInt32, UInt32]]:
    """Constructs `(origin, normalized_dir)` from pre-hoisted camera basis with ZERO `b_globals` loads!"""
    var x = s.fmul(ndc_x, tan_x)
    var y = s.fmul(ndc_y, tan_y)
    var off_x = s.fma(rgt_x, x, s.fmul(up_x, y))
    var off_y = s.fma(rgt_y, x, s.fmul(up_y, y))
    var off_z = s.fma(rgt_z, x, s.fmul(up_z, y))
    var ox = s.select_f(ortho, s.fadd(cam_x, off_x), cam_x)
    var oy = s.select_f(ortho, s.fadd(cam_y, off_y), cam_y)
    var oz = s.select_f(ortho, s.fadd(cam_z, off_z), cam_z)
    var dx = s.select_f(ortho, fwd_x, s.fadd(off_x, fwd_x))
    var dy = s.select_f(ortho, fwd_y, s.fadd(off_y, fwd_y))
    var dz = s.select_f(ortho, fwd_z, s.fadd(off_z, fwd_z))
    return ((ox, oy, oz), emit_vec3_normalize(s, dx, dy, dz))


def _emit_mat3x4_mul_point(
    mut s: AaaSpirvModule,
    buf: UInt32,
    mat_base: UInt32,
    px: UInt32,
    py: UInt32,
    pz: UInt32,
) -> Tuple[UInt32, UInt32, UInt32]:
    """Affine column-major 3x4 `Mat4 * vec4(px, py, pz, 1.0)` (12 loads instead of 16 — skips unused row 3!)."""
    var m0 = s.load_float(buf, mat_base)
    var m1 = s.load_float(buf, s.iadd(mat_base, s.uint(1)))
    var m2 = s.load_float(buf, s.iadd(mat_base, s.uint(2)))
    var m4 = s.load_float(buf, s.iadd(mat_base, s.uint(4)))
    var m5 = s.load_float(buf, s.iadd(mat_base, s.uint(5)))
    var m6 = s.load_float(buf, s.iadd(mat_base, s.uint(6)))
    var m8 = s.load_float(buf, s.iadd(mat_base, s.uint(8)))
    var m9 = s.load_float(buf, s.iadd(mat_base, s.uint(9)))
    var m10 = s.load_float(buf, s.iadd(mat_base, s.uint(10)))
    var m12 = s.load_float(buf, s.iadd(mat_base, s.uint(12)))
    var m13 = s.load_float(buf, s.iadd(mat_base, s.uint(13)))
    var m14 = s.load_float(buf, s.iadd(mat_base, s.uint(14)))
    return (
        s.fma(m0, px, s.fma(m4, py, s.fma(m8, pz, m12))),
        s.fma(m1, px, s.fma(m5, py, s.fma(m9, pz, m13))),
        s.fma(m2, px, s.fma(m6, py, s.fma(m10, pz, m14))),
    )


def _emit_unpack_quantized_corner(
    mut s: AaaSpirvModule,
    b_verts: UInt32,
    b_indices: UInt32,
    min_x: UInt32,
    min_y: UInt32,
    min_z: UInt32,
    ext_x: UInt32,
    ext_y: UInt32,
    ext_z: UInt32,
    vtx_base_word: UInt32,
    mi_base_word: UInt32,
    mi_byte_off: UInt32,
    local_corner_idx: UInt32,
    is_flvm: Bool,
) -> Tuple[UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32]:
    """Unpacks one quantized triangle corner using a pre-hoisted 8-word meshlet/FLVM header (24 loads -> 8!)."""
    var byte_pos = s.iadd(mi_byte_off, local_corner_idx)
    var idx_w_addr = s.iadd(mi_base_word, s.shr(byte_pos, s.uint(2))) if is_flvm else s.shr(byte_pos, s.uint(2))
    var idx_word = s.load_word(b_indices, idx_w_addr)
    var byte_shift = s.shl(s.bit_and(byte_pos, s.uint(3)), s.uint(3))
    var local_v = s.bit_and(s.shr(idx_word, byte_shift), s.uint(0xFF))

    var v_word_base = s.iadd(vtx_base_word, s.imul(local_v, s.uint(3))) if is_flvm else s.imul(
        s.iadd(vtx_base_word, local_v), s.uint(3)
    )
    var w0 = s.load_word(b_verts, v_word_base)
    var w1 = s.load_word(b_verts, s.iadd(v_word_base, s.uint(1)))
    var w2 = s.load_word(b_verts, s.iadd(v_word_base, s.uint(2)))

    var inv_u16 = s.float(1.0 / 65535.0)
    var qx = s.float_from_uint(s.bit_and(w0, s.uint(0xFFFF)))
    var qy = s.float_from_uint(s.shr(w0, s.uint(16)))
    var qz = s.float_from_uint(s.bit_and(w1, s.uint(0xFFFF)))
    var px = s.fma(s.fmul(qx, inv_u16), ext_x, min_x)
    var py = s.fma(s.fmul(qy, inv_u16), ext_y, min_y)
    var pz = s.fma(s.fmul(qz, inv_u16), ext_z, min_z)
    var uv = s.unpack_f16x2(w2)

    var bx_u = s.bit_and(s.shr(w1, s.uint(16)), s.uint(0xFF))
    var by_u = s.bit_and(s.shr(w1, s.uint(24)), s.uint(0xFF))
    var bx_f = s.float_from_uint(bx_u)
    var by_f = s.float_from_uint(by_u)
    var sx_f = s.select_f(s.fge(bx_f, s.float(128.0)), s.fsub(bx_f, s.float(256.0)), bx_f)
    var sy_f = s.select_f(s.fge(by_f, s.float(128.0)), s.fsub(by_f, s.float(256.0)), by_f)
    var ox = s.nclamp(s.fmul(sx_f, s.float(1.0 / 127.0)), s.float(-1.0), s.float(1.0))
    var oy = s.nclamp(s.fmul(sy_f, s.float(1.0 / 127.0)), s.float(-1.0), s.float(1.0))
    var oz = s.fsub(s.fsub(s.float(1.0), s.fabs(ox)), s.fabs(oy))
    var sign_x = s.select_f(s.fge(ox, s.float(0.0)), s.float(1.0), s.float(-1.0))
    var sign_y = s.select_f(s.fge(oy, s.float(0.0)), s.float(1.0), s.float(-1.0))
    var fold = s.flt(oz, s.float(0.0))
    var rx = s.select_f(fold, s.fmul(s.fsub(s.float(1.0), s.fabs(oy)), sign_x), ox)
    var ry = s.select_f(fold, s.fmul(s.fsub(s.float(1.0), s.fabs(ox)), sign_y), oy)
    var nrm = emit_vec3_normalize(s, rx, ry, oz)
    return (px, py, pz, uv[0], uv[1], nrm[0], nrm[1], nrm[2])


def _emit_f16_mul(mut s: AaaSpirvModule, a: UInt32, b: UInt32) -> UInt32:
    """Narrows safe color/lighting multiply through native `Float16` (`OpFConvert` + `OpFMul` f16)."""
    var ha = s.f32_to_f16(s.nclamp(a, s.float(-65000.0), s.float(65000.0)))
    var hb = s.f32_to_f16(s.nclamp(b, s.float(-65000.0), s.float(65000.0)))
    return s.f16_to_f32(s.f16_mul(ha, hb))


def _emit_f16_fma(mut s: AaaSpirvModule, a: UInt32, b: UInt32, c: UInt32) -> UInt32:
    """Narrows safe color/lighting FMA (`a * b + c`) through native `Float16`."""
    var ha = s.f32_to_f16(s.nclamp(a, s.float(-65000.0), s.float(65000.0)))
    var hb = s.f32_to_f16(s.nclamp(b, s.float(-65000.0), s.float(65000.0)))
    var hc = s.f32_to_f16(s.nclamp(c, s.float(-65000.0), s.float(65000.0)))
    return s.f16_to_f32(s.f16_add(s.f16_mul(ha, hb), hc))


def emit_visbuffer_shade_preamble(
    mut s: AaaSpirvModule,
    enable_ray_query: Bool,
    shade_class: Int,
    use_tile_list: Bool = True,
    custom_shader_push_check: Bool = False,
    packed_meshlets: Bool = False,
    enable_pom: Bool = True,
) -> VisBufferShadePreamble:
    """Emits VisBuffer descriptor bindings (`NonWritable` on read-only SSBOs!), early-exit guards,
    hoisted camera ray basis (45 -> 15 loads), hoisted 8-word packed-meshlet/FLVM headers (24 -> 8 loads),
    hoisted 3x4 instance matrix (57 -> 12 loads), motion vectors, cofactor TBN, UV gradients, and optional POM."""
    var is_all = shade_class == AAA_SHADE_CLASS_ALL

    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_meshlets = s.buffer(BIND_AAA_MESHLETS)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_globals = s.buffer(BIND_AAA_GLOBALS)
    var b_hdr = s.buffer(BIND_AAA_HDR_OUT)
    var b_vsm = s.buffer(BIND_AAA_VSM_TABLE)
    var b_surfcache = s.buffer(BIND_AAA_SURFCACHE)
    var b_clusters = s.buffer(BIND_AAA_CLUSTERS)
    var b_skinning = s.buffer(BIND_AAA_SKINNING)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)
    var b_hist = s.buffer(BIND_AAA_HISTORY)

    # Mark ALL read-only compute SSBOs with `DECORATION_NON_WRITABLE` (24) for Blackwell RO/Constant cache!
    _shade_mark_readonly_ssbo(s, b_verts)
    _shade_mark_readonly_ssbo(s, b_indices)
    _shade_mark_readonly_ssbo(s, b_meshlets)
    _shade_mark_readonly_ssbo(s, b_instances)
    _shade_mark_readonly_ssbo(s, b_materials)
    _shade_mark_readonly_ssbo(s, b_globals)
    _shade_mark_readonly_ssbo(s, b_vsm)
    _shade_mark_readonly_ssbo(s, b_surfcache)
    _shade_mark_readonly_ssbo(s, b_clusters)
    _shade_mark_readonly_ssbo(s, b_skinning)

    var vis_samp = s.sampled_image_2d(BIND_AAA_VIS_TEX, is_uint=True)
    var depth_samp = s.sampled_image_2d(BIND_AAA_DEPTH_TEX)
    var vsm_samp = s.sampled_image_2d(BIND_AAA_VSM_TEX)
    var env_cube = s.sampled_image_2d(BIND_AAA_ENV_CUBE, is_cube=True)
    var brdf_lut = s.sampled_image_2d(BIND_AAA_BRDF_LUT)
    var ltc_lut = s.sampled_image_2d(BIND_AAA_LTC_LUT)
    var bindless_arr = s.bindless_sampled_array_2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var tlas_var: UInt32 = 0
    if enable_ray_query:
        tlas_var = s.acceleration_structure(BIND_AAA_TLAS)

    var w_u = s.push_word(0)
    var h_u = s.push_word(1)
    var gi_rays_u = s.push_word(2)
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
    # Flint v13 #015: Reserve `AAA_IMPOSTOR_VIS_ML_P1` (`0x3FFFFF`) so impostor pixels are never decoded
    # as meshlet triangles in either split-class or monolithic VisBuffer shade passes.
    var vis_ml_p1 = s.bit_and(vis0, s.uint(0x3FFFFF))
    s.return_if(s.ieq(vis_ml_p1, s.uint(AAA_IMPOSTOR_VIS_ML_P1)))
    if not is_all:
        s.return_if(s.ieq(vis0, s.uint(0)))
        var mat_id_cls = s.shr(vis1, s.uint(16))
        var pix_cls = emit_classify_material_spv(s, b_materials, mat_id_cls, n_mats_u)
        s.return_if(s.ine(pix_cls, s.uint(UInt32(shade_class))))
        if custom_shader_push_check:
            var has_n_cls = s.ine(n_mats_u, s.uint(0))
            var eff_mat_cls = s.select_u(has_n_cls, s.umin(mat_id_cls, s.isub(s.umax(n_mats_u, s.uint(1)), s.uint(1))), mat_id_cls)
            var m_base_cls = s.imul(eff_mat_cls, s.uint(UInt32(AAA_MATERIAL_WORDS)))
            var w14_cls = s.load_float(b_materials, s.iadd(m_base_cls, s.uint(14)))
            s.return_if(s.fgt(w14_cls, s.float(-0.5)))
            var pix_sh_id = s.isub(s.saturate_uint(s.fabs(w14_cls)), s.uint(1))
            s.return_if(s.ine(pix_sh_id, s.push_word(9)))

    var fw = s.float_from_uint(w_u)
    var fh = s.float_from_uint(h_u)
    # Hoist camera basis ONCE (15 loads instead of 51 across 3x `emit_camera_ray` + preamble!)
    var cam_x = s.load_float(b_globals, s.uint(32))
    var cam_y = s.load_float(b_globals, s.uint(33))
    var cam_z = s.load_float(b_globals, s.uint(34))
    var fwd_x = s.load_float(b_globals, s.uint(36))
    var fwd_y = s.load_float(b_globals, s.uint(37))
    var fwd_z = s.load_float(b_globals, s.uint(38))
    var tan_x = s.load_float(b_globals, s.uint(39))
    var rgt_x = s.load_float(b_globals, s.uint(40))
    var rgt_y = s.load_float(b_globals, s.uint(41))
    var rgt_z = s.load_float(b_globals, s.uint(42))
    var tan_y = s.load_float(b_globals, s.uint(43))
    var up_x = s.load_float(b_globals, s.uint(44))
    var up_y = s.load_float(b_globals, s.uint(45))
    var up_z = s.load_float(b_globals, s.uint(46))
    var is_ortho = s.fgt(s.load_float(b_globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0))

    var r_flags = s.load_word(b_globals, s.uint(99))
    var frame_idx = s.load_word(b_globals, s.uint(100))
    var jit_x = s.load_float(b_globals, s.uint(101))
    var jit_y = s.load_float(b_globals, s.uint(102))
    var max_env_mip = s.load_float(b_globals, s.uint(103))
    var time_sec = s.load_float(b_globals, s.uint(123))

    var fx0 = s.fsub(s.fadd(s.float_from_uint(px), s.float(0.5)), s.fmul(jit_x, s.fmul(fw, s.float(0.5))))
    var fy0 = s.fadd(s.fadd(s.float_from_uint(py), s.float(0.5)), s.fmul(jit_y, s.fmul(fh, s.float(0.5))))
    var ndc_x = s.fsub(s.fmul(s.fdiv(fx0, fw), s.float(2.0)), s.float(1.0))
    var ndc_y = s.fsub(s.float(1.0), s.fmul(s.fdiv(fy0, fh), s.float(2.0)))
    var step_nx = s.fdiv(s.float(2.0), fw)
    var step_ny = s.fneg(s.fdiv(s.float(2.0), fh))

    var center_ray = _emit_camera_ray_from_basis(
        s, is_ortho, cam_x, cam_y, cam_z, fwd_x, fwd_y, fwd_z, rgt_x, rgt_y, rgt_z, up_x, up_y, up_z, tan_x, tan_y, ndc_x, ndc_y
    )
    var ray_c = center_ray[1]
    var neighbor_x = _emit_camera_ray_from_basis(
        s, is_ortho, cam_x, cam_y, cam_z, fwd_x, fwd_y, fwd_z, rgt_x, rgt_y, rgt_z, up_x, up_y, up_z, tan_x, tan_y, s.fadd(ndc_x, step_nx), ndc_y
    )
    var ray_dx = neighbor_x[1]
    var neighbor_y = _emit_camera_ray_from_basis(
        s, is_ortho, cam_x, cam_y, cam_z, fwd_x, fwd_y, fwd_z, rgt_x, rgt_y, rgt_z, up_x, up_y, up_z, tan_x, tan_y, ndc_x, s.fadd(ndc_y, step_ny)
    )
    var ray_dy = neighbor_y[1]

    var pix_idx_u = s.iadd(s.imul(py, w_u), px)
    var out_pix_base = s.imul(pix_idx_u, s.uint(8))
    var post_pix_base = s.iadd(s.uint(1024), out_pix_base)
    var spec_pix_base = s.iadd(spec_in_off, s.imul(pix_idx_u, s.uint(4)))
    var is_furnace = s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_FURNACE_WHITE_DOME)), s.uint(0))

    if is_all:
        s.begin_if(s.ieq(vis0, s.uint(0)))
        # Single-path sky: base env cube / furnace dome here; physical sky, clouds & aerial perspective via `SotaAtmosphere`!
        var env_bg = s.sample_cube_lod(env_cube, s.vec3(ray_c[0], ray_c[1], ray_c[2]), s.float(0.0))
        var bg_r = s.select_f(is_furnace, s.float(1.0), s.extract_f(env_bg, 0))
        var bg_g = s.select_f(is_furnace, s.float(1.0), s.extract_f(env_bg, 1))
        var bg_b = s.select_f(is_furnace, s.float(1.0), s.extract_f(env_bg, 2))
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
        s.begin_else()

    var inst_id = s.bit_or(
        s.shr(vis0, s.uint(22)),
        s.shl(s.bit_and(s.shr(vis1, s.uint(8)), s.uint(0xFF)), s.uint(10)),
    )
    var ml_id = s.isub(s.bit_and(vis0, s.uint(0x3FFFFF)), s.uint(1))
    var mat_id = s.shr(vis1, s.uint(16))
    var local_prim = s.bit_and(vis1, s.uint(0xFF))

    var inst_base = s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS)))
    var vi0 = s.uint(0); var vi1 = s.uint(0); var vi2 = s.uint(0)
    var v0_off = s.uint(0); var v1_off = s.uint(0); var v2_off = s.uint(0)
    var l0x: UInt32; var l0y: UInt32; var l0z: UInt32
    var l1x: UInt32; var l1y: UInt32; var l1z: UInt32
    var l2x: UInt32; var l2y: UInt32; var l2z: UInt32
    var n0x: UInt32; var n0y: UInt32; var n0z: UInt32
    var n1x: UInt32; var n1y: UInt32; var n1z: UInt32
    var n2x: UInt32; var n2y: UInt32; var n2z: UInt32
    var u0: UInt32; var v0_t: UInt32
    var u1: UInt32; var v1_t: UInt32
    var u2: UInt32; var v2_t: UInt32

    if packed_meshlets:
        var b_flvm_pool = s.buffer(BIND_AAA_FLVM_PAGE_POOL)
        _shade_mark_readonly_ssbo(s, b_flvm_pool)
        var inst_w39_p = s.load_word(b_instances, s.iadd(inst_base, s.uint(39)))
        var is_flvm_p = s.ine(s.bit_and(inst_w39_p, s.uint(AAA_INSTANCE_FLVM_PAGE_BIT)), s.uint(0))
        var flvm_pw_raw = s.push_word(10)
        var flvm_pw = s.select_u(s.ine(flvm_pw_raw, s.uint(0)), s.umax(s.uint(64), flvm_pw_raw), s.uint(4096))
        var c0_idx = s.imul(local_prim, s.uint(3))
        var l0x_v = s.fvar(s.float(0.0)); var l0y_v = s.fvar(s.float(0.0)); var l0z_v = s.fvar(s.float(0.0))
        var l1x_v = s.fvar(s.float(0.0)); var l1y_v = s.fvar(s.float(0.0)); var l1z_v = s.fvar(s.float(0.0))
        var l2x_v = s.fvar(s.float(0.0)); var l2y_v = s.fvar(s.float(0.0)); var l2z_v = s.fvar(s.float(0.0))
        var n0x_v = s.fvar(s.float(0.0)); var n0y_v = s.fvar(s.float(1.0)); var n0z_v = s.fvar(s.float(0.0))
        var n1x_v = s.fvar(s.float(0.0)); var n1y_v = s.fvar(s.float(1.0)); var n1z_v = s.fvar(s.float(0.0))
        var n2x_v = s.fvar(s.float(0.0)); var n2y_v = s.fvar(s.float(1.0)); var n2z_v = s.fvar(s.float(0.0))
        var u0_v = s.fvar(s.float(0.0)); var v0_v = s.fvar(s.float(0.0))
        var u1_v = s.fvar(s.float(0.0)); var v1_v = s.fvar(s.float(0.0))
        var u2_v = s.fvar(s.float(0.0)); var v2_v = s.fvar(s.float(0.0))
        s.begin_if(is_flvm_p)
        var f_slot = s.bit_and(ml_id, s.uint(0xFFFF))
        var f_pbase = s.imul(f_slot, flvm_pw)
        # Hoist FLVM 8-word page header ONCE for all 3 triangle corners (24 loads -> 8!)
        var f_min_x = s.load_float(b_flvm_pool, f_pbase)
        var f_min_y = s.load_float(b_flvm_pool, s.iadd(f_pbase, s.uint(1)))
        var f_min_z = s.load_float(b_flvm_pool, s.iadd(f_pbase, s.uint(2)))
        var f_ext_x = s.load_float(b_flvm_pool, s.iadd(f_pbase, s.uint(3)))
        var f_ext_y = s.load_float(b_flvm_pool, s.iadd(f_pbase, s.uint(4)))
        var f_ext_z = s.load_float(b_flvm_pool, s.iadd(f_pbase, s.uint(5)))
        var f_voff = s.iadd(f_pbase, s.load_word(b_flvm_pool, s.iadd(f_pbase, s.uint(6))))
        var f_mioff = s.load_word(b_flvm_pool, s.iadd(f_pbase, s.uint(7)))
        var fk0 = _emit_unpack_quantized_corner(s, b_flvm_pool, b_flvm_pool, f_min_x, f_min_y, f_min_z, f_ext_x, f_ext_y, f_ext_z, f_voff, f_pbase, f_mioff, c0_idx, True)
        var fk1 = _emit_unpack_quantized_corner(s, b_flvm_pool, b_flvm_pool, f_min_x, f_min_y, f_min_z, f_ext_x, f_ext_y, f_ext_z, f_voff, f_pbase, f_mioff, s.iadd(c0_idx, s.uint(1)), True)
        var fk2 = _emit_unpack_quantized_corner(s, b_flvm_pool, b_flvm_pool, f_min_x, f_min_y, f_min_z, f_ext_x, f_ext_y, f_ext_z, f_voff, f_pbase, f_mioff, s.iadd(c0_idx, s.uint(2)), True)
        s.store(l0x_v, fk0[0]); s.store(l0y_v, fk0[1]); s.store(l0z_v, fk0[2]); s.store(u0_v, fk0[3]); s.store(v0_v, fk0[4]); s.store(n0x_v, fk0[5]); s.store(n0y_v, fk0[6]); s.store(n0z_v, fk0[7])
        s.store(l1x_v, fk1[0]); s.store(l1y_v, fk1[1]); s.store(l1z_v, fk1[2]); s.store(u1_v, fk1[3]); s.store(v1_v, fk1[4]); s.store(n1x_v, fk1[5]); s.store(n1y_v, fk1[6]); s.store(n1z_v, fk1[7])
        s.store(l2x_v, fk2[0]); s.store(l2y_v, fk2[1]); s.store(l2z_v, fk2[2]); s.store(u2_v, fk2[3]); s.store(v2_v, fk2[4]); s.store(n2x_v, fk2[5]); s.store(n2y_v, fk2[6]); s.store(n2z_v, fk2[7])
        s.begin_else()
        # Hoist PackedMeshlet 8-word header ONCE for all 3 triangle corners (24 loads -> 8!)
        var pm_base = s.imul(ml_id, s.uint(8))
        var pm_min_x = s.load_float(b_meshlets, pm_base)
        var pm_min_y = s.load_float(b_meshlets, s.iadd(pm_base, s.uint(1)))
        var pm_min_z = s.load_float(b_meshlets, s.iadd(pm_base, s.uint(2)))
        var pm_ext_x = s.load_float(b_meshlets, s.iadd(pm_base, s.uint(3)))
        var pm_ext_y = s.load_float(b_meshlets, s.iadd(pm_base, s.uint(4)))
        var pm_ext_z = s.load_float(b_meshlets, s.iadd(pm_base, s.uint(5)))
        var pm_voff = s.load_word(b_meshlets, s.iadd(pm_base, s.uint(6)))
        var pm_mioff = s.shr(s.load_word(b_meshlets, s.iadd(pm_base, s.uint(7))), s.uint(8))
        var pk0 = _emit_unpack_quantized_corner(s, b_verts, b_indices, pm_min_x, pm_min_y, pm_min_z, pm_ext_x, pm_ext_y, pm_ext_z, pm_voff, s.uint(0), pm_mioff, c0_idx, False)
        var pk1 = _emit_unpack_quantized_corner(s, b_verts, b_indices, pm_min_x, pm_min_y, pm_min_z, pm_ext_x, pm_ext_y, pm_ext_z, pm_voff, s.uint(0), pm_mioff, s.iadd(c0_idx, s.uint(1)), False)
        var pk2 = _emit_unpack_quantized_corner(s, b_verts, b_indices, pm_min_x, pm_min_y, pm_min_z, pm_ext_x, pm_ext_y, pm_ext_z, pm_voff, s.uint(0), pm_mioff, s.iadd(c0_idx, s.uint(2)), False)
        s.store(l0x_v, pk0[0]); s.store(l0y_v, pk0[1]); s.store(l0z_v, pk0[2]); s.store(u0_v, pk0[3]); s.store(v0_v, pk0[4]); s.store(n0x_v, pk0[5]); s.store(n0y_v, pk0[6]); s.store(n0z_v, pk0[7])
        s.store(l1x_v, pk1[0]); s.store(l1y_v, pk1[1]); s.store(l1z_v, pk1[2]); s.store(u1_v, pk1[3]); s.store(v1_v, pk1[4]); s.store(n1x_v, pk1[5]); s.store(n1y_v, pk1[6]); s.store(n1z_v, pk1[7])
        s.store(l2x_v, pk2[0]); s.store(l2y_v, pk2[1]); s.store(l2z_v, pk2[2]); s.store(u2_v, pk2[3]); s.store(v2_v, pk2[4]); s.store(n2x_v, pk2[5]); s.store(n2y_v, pk2[6]); s.store(n2z_v, pk2[7])
        s.end_if()
        l0x = s.load_f(l0x_v); l0y = s.load_f(l0y_v); l0z = s.load_f(l0z_v); u0 = s.load_f(u0_v); v0_t = s.load_f(v0_v); n0x = s.load_f(n0x_v); n0y = s.load_f(n0y_v); n0z = s.load_f(n0z_v)
        l1x = s.load_f(l1x_v); l1y = s.load_f(l1y_v); l1z = s.load_f(l1z_v); u1 = s.load_f(u1_v); v1_t = s.load_f(v1_v); n1x = s.load_f(n1x_v); n1y = s.load_f(n1y_v); n1z = s.load_f(n1z_v)
        l2x = s.load_f(l2x_v); l2y = s.load_f(l2y_v); l2z = s.load_f(l2z_v); u2 = s.load_f(u2_v); v2_t = s.load_f(v2_v); n2x = s.load_f(n2x_v); n2y = s.load_f(n2y_v); n2z = s.load_f(n2z_v)
    else:
        var ml_base = s.imul(ml_id, s.uint(12))
        var first_tri = s.load_word(b_meshlets, s.iadd(ml_base, s.uint(8)))
        var global_tri = s.iadd(first_tri, local_prim)
        var idx_off = s.imul(global_tri, s.uint(3))
        vi0 = s.load_word(b_indices, idx_off)
        vi1 = s.load_word(b_indices, s.iadd(idx_off, s.uint(1)))
        vi2 = s.load_word(b_indices, s.iadd(idx_off, s.uint(2)))
        v0_off = s.imul(vi0, s.uint(12))
        v1_off = s.imul(vi1, s.uint(12))
        v2_off = s.imul(vi2, s.uint(12))
        l0x = s.load_float(b_verts, v0_off); l0y = s.load_float(b_verts, s.iadd(v0_off, s.uint(1))); l0z = s.load_float(b_verts, s.iadd(v0_off, s.uint(2)))
        l1x = s.load_float(b_verts, v1_off); l1y = s.load_float(b_verts, s.iadd(v1_off, s.uint(1))); l1z = s.load_float(b_verts, s.iadd(v1_off, s.uint(2)))
        l2x = s.load_float(b_verts, v2_off); l2y = s.load_float(b_verts, s.iadd(v2_off, s.uint(1))); l2z = s.load_float(b_verts, s.iadd(v2_off, s.uint(2)))
        n0x = s.load_float(b_verts, s.iadd(v0_off, s.uint(3))); n0y = s.load_float(b_verts, s.iadd(v0_off, s.uint(4))); n0z = s.load_float(b_verts, s.iadd(v0_off, s.uint(5)))
        n1x = s.load_float(b_verts, s.iadd(v1_off, s.uint(3))); n1y = s.load_float(b_verts, s.iadd(v1_off, s.uint(4))); n1z = s.load_float(b_verts, s.iadd(v1_off, s.uint(5)))
        n2x = s.load_float(b_verts, s.iadd(v2_off, s.uint(3))); n2y = s.load_float(b_verts, s.iadd(v2_off, s.uint(4))); n2z = s.load_float(b_verts, s.iadd(v2_off, s.uint(5)))
        u0 = s.load_float(b_verts, s.iadd(v0_off, s.uint(9))); v0_t = s.load_float(b_verts, s.iadd(v0_off, s.uint(10)))
        u1 = s.load_float(b_verts, s.iadd(v1_off, s.uint(9))); v1_t = s.load_float(b_verts, s.iadd(v1_off, s.uint(10)))
        u2 = s.load_float(b_verts, s.iadd(v2_off, s.uint(9))); v2_t = s.load_float(b_verts, s.iadd(v2_off, s.uint(10)))

    # Hoist instance 3x4 affine model matrix ONCE (12 loads instead of 57 across p0, p1, p2 & cofactor!)
    var c0x = s.load_float(b_instances, inst_base)
    var c0y = s.load_float(b_instances, s.iadd(inst_base, s.uint(1)))
    var c0z = s.load_float(b_instances, s.iadd(inst_base, s.uint(2)))
    var c1x = s.load_float(b_instances, s.iadd(inst_base, s.uint(4)))
    var c1y = s.load_float(b_instances, s.iadd(inst_base, s.uint(5)))
    var c1z = s.load_float(b_instances, s.iadd(inst_base, s.uint(6)))
    var c2x = s.load_float(b_instances, s.iadd(inst_base, s.uint(8)))
    var c2y = s.load_float(b_instances, s.iadd(inst_base, s.uint(9)))
    var c2z = s.load_float(b_instances, s.iadd(inst_base, s.uint(10)))
    var t3x = s.load_float(b_instances, s.iadd(inst_base, s.uint(12)))
    var t3y = s.load_float(b_instances, s.iadd(inst_base, s.uint(13)))
    var t3z = s.load_float(b_instances, s.iadd(inst_base, s.uint(14)))

    var p0 = (
        s.fma(c0x, l0x, s.fma(c1x, l0y, s.fma(c2x, l0z, t3x))),
        s.fma(c0y, l0x, s.fma(c1y, l0y, s.fma(c2y, l0z, t3y))),
        s.fma(c0z, l0x, s.fma(c1z, l0y, s.fma(c2z, l0z, t3z))),
    )
    var p1 = (
        s.fma(c0x, l1x, s.fma(c1x, l1y, s.fma(c2x, l1z, t3x))),
        s.fma(c0y, l1x, s.fma(c1y, l1y, s.fma(c2y, l1z, t3y))),
        s.fma(c0z, l1x, s.fma(c1z, l1y, s.fma(c2z, l1z, t3z))),
    )
    var p2 = (
        s.fma(c0x, l2x, s.fma(c1x, l2y, s.fma(c2x, l2z, t3x))),
        s.fma(c0y, l2x, s.fma(c1y, l2y, s.fma(c2y, l2z, t3y))),
        s.fma(c0z, l2x, s.fma(c1z, l2y, s.fma(c2z, l2z, t3z))),
    )

    var bary = emit_ray_barycentrics(
        s,
        center_ray[0][0], center_ray[0][1], center_ray[0][2],
        ray_c[0], ray_c[1], ray_c[2],
        ray_dx[0], ray_dx[1], ray_dx[2],
        ray_dy[0], ray_dy[1], ray_dy[2],
        p0[0], p0[1], p0[2],
        p1[0], p1[1], p1[2],
        p2[0], p2[1], p2[2],
        neighbor_x[0], neighbor_y[0],
    )
    var b1 = bary[0]
    var b2 = bary[1]
    var b0 = s.fsub(s.fsub(s.float(1.0), b1), b2)

    var wx = s.fma(p0[0], b0, s.fma(p1[0], b1, s.fmul(p2[0], b2)))
    var wy = s.fma(p0[1], b0, s.fma(p1[1], b1, s.fmul(p2[1], b2)))
    var wz = s.fma(p0[2], b0, s.fma(p1[2], b1, s.fmul(p2[2], b2)))
    var cur_loc_x = s.fma(l0x, b0, s.fma(l1x, b1, s.fmul(l2x, b2)))
    var cur_loc_y = s.fma(l0y, b0, s.fma(l1y, b1, s.fmul(l2y, b2)))
    var cur_loc_z = s.fma(l0z, b0, s.fma(l1z, b1, s.fmul(l2z, b2)))
    var loc_x = s.fvar(cur_loc_x)
    var loc_y = s.fvar(cur_loc_y)
    var loc_z = s.fvar(cur_loc_z)

    if not packed_meshlets:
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

    var prev_wp = _emit_mat3x4_mul_point(s, b_instances, s.iadd(inst_base, s.uint(16)), s.load_f(loc_x), s.load_f(loc_y), s.load_f(loc_z))
    var prev_clip = emit_mat4_mul_point(s, b_globals, s.uint(16), prev_wp[0], prev_wp[1], prev_wp[2])
    var prev_inv_w = s.fdiv(s.float(1.0), s.nmax(s.float(1e-4), prev_clip[3]))
    var prev_u = s.fma(s.fmul(prev_clip[0], prev_inv_w), s.float(0.5), s.float(0.5))
    var prev_v = s.fma(s.fneg(s.fmul(prev_clip[1], prev_inv_w)), s.float(0.5), s.float(0.5))
    var cur_u = s.fdiv(fx0, fw)
    var cur_v = s.fdiv(fy0, fh)
    var vel_u = s.fsub(cur_u, prev_u)
    var vel_v = s.fsub(cur_v, prev_v)

    # Reuse hoisted `(c0, c1, c2)` columns directly for cofactor matrix (0 extra `b_instances` loads!)
    var cof0 = emit_vec3_cross(s, c1x, c1y, c1z, c2x, c2y, c2z)
    var cof1 = emit_vec3_cross(s, c2x, c2y, c2z, c0x, c0y, c0z)
    var cof2 = emit_vec3_cross(s, c0x, c0y, c0z, c1x, c1y, c1z)
    var det_m = emit_vec3_dot(s, c0x, c0y, c0z, cof0[0], cof0[1], cof0[2])
    var det_sign = s.select_f(s.flt(det_m, s.float(0.0)), s.float(-1.0), s.float(1.0))

    var ln_x = s.fma(n0x, b0, s.fma(n1x, b1, s.fmul(n2x, b2)))
    var ln_y = s.fma(n0y, b0, s.fma(n1y, b1, s.fmul(n2y, b2)))
    var ln_z = s.fma(n0z, b0, s.fma(n1z, b1, s.fmul(n2z, b2)))
    var wn_cx = s.fmul(s.fma(cof0[0], ln_x, s.fma(cof1[0], ln_y, s.fmul(cof2[0], ln_z))), det_sign)
    var wn_cy = s.fmul(s.fma(cof0[1], ln_x, s.fma(cof1[1], ln_y, s.fmul(cof2[1], ln_z))), det_sign)
    var wn_cz = s.fmul(s.fma(cof0[2], ln_x, s.fma(cof1[2], ln_y, s.fmul(cof2[2], ln_z))), det_sign)
    var wn_geom = emit_vec3_normalize(s, wn_cx, wn_cy, wn_cz)

    var lt_x: UInt32; var lt_y: UInt32; var lt_z: UInt32
    var meta0: UInt32; var meta1: UInt32; var meta2: UInt32
    if packed_meshlets:
        lt_x = s.fsub(l1x, l0x)
        lt_y = s.fsub(l1y, l0y)
        lt_z = s.fsub(l1z, l0z)
        meta0 = s.uint(0xFC)  # ao = 63/63 = 1.0, tangent sign = +1
        meta1 = s.uint(0xFC)
        meta2 = s.uint(0xFC)
    else:
        var t0x = s.load_float(b_verts, s.iadd(v0_off, s.uint(6))); var t0y = s.load_float(b_verts, s.iadd(v0_off, s.uint(7))); var t0z = s.load_float(b_verts, s.iadd(v0_off, s.uint(8)))
        var t1x = s.load_float(b_verts, s.iadd(v1_off, s.uint(6))); var t1y = s.load_float(b_verts, s.iadd(v1_off, s.uint(7))); var t1z = s.load_float(b_verts, s.iadd(v1_off, s.uint(8)))
        var t2x = s.load_float(b_verts, s.iadd(v2_off, s.uint(6))); var t2y = s.load_float(b_verts, s.iadd(v2_off, s.uint(7))); var t2z = s.load_float(b_verts, s.iadd(v2_off, s.uint(8)))
        lt_x = s.fma(t0x, b0, s.fma(t1x, b1, s.fmul(t2x, b2)))
        lt_y = s.fma(t0y, b0, s.fma(t1y, b1, s.fmul(t2y, b2)))
        lt_z = s.fma(t0z, b0, s.fma(t1z, b1, s.fmul(t2z, b2)))
        meta0 = s.load_word(b_verts, s.iadd(v0_off, s.uint(11)))
        meta1 = s.load_word(b_verts, s.iadd(v1_off, s.uint(11)))
        meta2 = s.load_word(b_verts, s.iadd(v2_off, s.uint(11)))
    var wt_rx = s.fma(c0x, lt_x, s.fma(c1x, lt_y, s.fmul(c2x, lt_z)))
    var wt_ry = s.fma(c0y, lt_x, s.fma(c1y, lt_y, s.fmul(c2y, lt_z)))
    var wt_rz = s.fma(c0z, lt_x, s.fma(c1z, lt_y, s.fmul(c2z, lt_z)))
    var td_n = emit_vec3_dot(s, wt_rx, wt_ry, wt_rz, wn_geom[0], wn_geom[1], wn_geom[2])
    var gs_tx = s.fsub(wt_rx, s.fmul(td_n, wn_geom[0]))
    var gs_ty = s.fsub(wt_ry, s.fmul(td_n, wn_geom[1]))
    var gs_tz = s.fsub(wt_rz, s.fmul(td_n, wn_geom[2]))
    var gs_l2 = emit_vec3_dot(s, gs_tx, gs_ty, gs_tz, gs_tx, gs_ty, gs_tz)
    var fb_up_y = s.flt(s.fabs(wn_geom[1]), s.float(0.92))
    var fb_hx = s.select_f(fb_up_y, s.float(0.0), s.float(1.0))
    var fb_hy = s.select_f(fb_up_y, s.float(1.0), s.float(0.0))
    var fb_t = emit_vec3_cross(s, fb_hx, fb_hy, s.float(0.0), wn_geom[0], wn_geom[1], wn_geom[2])
    var gs_ok = s.fgt(gs_l2, s.float(1e-8))
    var wt_u = emit_vec3_normalize(
        s,
        s.select_f(gs_ok, gs_tx, fb_t[0]),
        s.select_f(gs_ok, gs_ty, fb_t[1]),
        s.select_f(gs_ok, gs_tz, fb_t[2]),
    )
    var t_sign = s.fmul(s.select_f(s.ieq(s.bit_and(meta0, s.uint(1)), s.uint(0)), s.float(1.0), s.float(-1.0)), det_sign)
    var wb_raw = emit_vec3_cross(s, wn_geom[0], wn_geom[1], wn_geom[2], wt_u[0], wt_u[1], wt_u[2])
    var wb_u = (s.fmul(wb_raw[0], t_sign), s.fmul(wb_raw[1], t_sign), s.fmul(wb_raw[2], t_sign))

    var uv_u = s.fma(u0, b0, s.fma(u1, b1, s.fmul(u2, b2)))
    var uv_v = s.fma(v0_t, b0, s.fma(v1_t, b1, s.fmul(v2_t, b2)))

    var b0_dx = s.fsub(s.fsub(s.float(1.0), bary[2]), bary[3])
    var b0_dy = s.fsub(s.fsub(s.float(1.0), bary[4]), bary[5])

    var lndx_x = s.fma(n0x, b0_dx, s.fma(n1x, bary[2], s.fmul(n2x, bary[3])))
    var lndx_y = s.fma(n0y, b0_dx, s.fma(n1y, bary[2], s.fmul(n2y, bary[3])))
    var lndx_z = s.fma(n0z, b0_dx, s.fma(n1z, bary[2], s.fmul(n2z, bary[3])))
    var wndx_cx = s.fmul(s.fma(cof0[0], lndx_x, s.fma(cof1[0], lndx_y, s.fmul(cof2[0], lndx_z))), det_sign)
    var wndx_cy = s.fmul(s.fma(cof0[1], lndx_x, s.fma(cof1[1], lndx_y, s.fmul(cof2[1], lndx_z))), det_sign)
    var wndx_cz = s.fmul(s.fma(cof0[2], lndx_x, s.fma(cof1[2], lndx_y, s.fmul(cof2[2], lndx_z))), det_sign)
    var wn_dx = emit_vec3_normalize(s, wndx_cx, wndx_cy, wndx_cz)

    var lndy_x = s.fma(n0x, b0_dy, s.fma(n1x, bary[4], s.fmul(n2x, bary[5])))
    var lndy_y = s.fma(n0y, b0_dy, s.fma(n1y, bary[4], s.fmul(n2y, bary[5])))
    var lndy_z = s.fma(n0z, b0_dy, s.fma(n1z, bary[4], s.fmul(n2z, bary[5])))
    var wndy_cx = s.fmul(s.fma(cof0[0], lndy_x, s.fma(cof1[0], lndy_y, s.fmul(cof2[0], lndy_z))), det_sign)
    var wndy_cy = s.fmul(s.fma(cof0[1], lndy_x, s.fma(cof1[1], lndy_y, s.fmul(cof2[1], lndy_z))), det_sign)
    var wndy_cz = s.fmul(s.fma(cof0[2], lndy_x, s.fma(cof1[2], lndy_y, s.fmul(cof2[2], lndy_z))), det_sign)
    var wn_dy = emit_vec3_normalize(s, wndy_cx, wndy_cy, wndy_cz)

    var mip_bias_g = s.load_float(b_globals, s.uint(127))
    var grad_bias_scale = s.exp2(mip_bias_g)
    var ddx_u = s.fmul(s.fsub(s.fma(u0, b0_dx, s.fma(u1, bary[2], s.fmul(u2, bary[3]))), uv_u), grad_bias_scale)
    var ddx_v = s.fmul(s.fsub(s.fma(v0_t, b0_dx, s.fma(v1_t, bary[2], s.fmul(v2_t, bary[3]))), uv_v), grad_bias_scale)
    var ddy_u = s.fmul(s.fsub(s.fma(u0, b0_dy, s.fma(u1, bary[4], s.fmul(u2, bary[5]))), uv_u), grad_bias_scale)
    var ddy_v = s.fmul(s.fsub(s.fma(v0_t, b0_dy, s.fma(v1_t, bary[4], s.fmul(v2_t, bary[5]))), uv_v), grad_bias_scale)

    # Flint v12/v23 (#080): Decode `MaterialAsset` SSBO `words[26..27]` (`height_slot`, `bent_normal_slot`, `aux_slot`, `weather_mask_slot`)
    # and run 6-step Steep Parallax Occlusion Mapping (POM) UV displacement when `height_slot` is bound,
    # skipping POM whenever thin-film iridescence (`irid_w > 0.001`) repurposes `height_slot` as nm thickness!
    var m_base_ex = s.imul(mat_id, s.uint(UInt32(AAA_MATERIAL_WORDS)))
    var mat_w26 = s.load_word(b_materials, s.iadd(m_base_ex, s.uint(26)))
    var mat_w27 = s.load_word(b_materials, s.iadd(m_base_ex, s.uint(27)))
    if enable_pom:
        var height_slot = s.bit_and(mat_w26, s.uint(0xFFFF))
        var irid_w_pom = s.load_float(b_materials, s.iadd(m_base_ex, s.uint(13)))
        var pom_u_v = s.fvar(uv_u)
        var pom_v_v = s.fvar(uv_v)
        var has_pom = s.logical_and(
            s.logical_and(s.logical_not(is_furnace), s.fle(irid_w_pom, s.float(0.001))),
            s.ult(height_slot, s.uint(UInt32(AAA_MAX_BINDLESS))),
        )
        s.begin_if(has_pom)
        var vx_p = s.fneg(ray_c[0]); var vy_p = s.fneg(ray_c[1]); var vz_p = s.fneg(ray_c[2])
        var vt_x = emit_vec3_dot(s, vx_p, vy_p, vz_p, wt_u[0], wt_u[1], wt_u[2])
        var vt_y = emit_vec3_dot(s, vx_p, vy_p, vz_p, wb_u[0], wb_u[1], wb_u[2])
        var vt_z = s.nmax(s.float(0.25), s.fabs(emit_vec3_dot(s, vx_p, vy_p, vz_p, wn_geom[0], wn_geom[1], wn_geom[2])))
        var pom_scale = s.fdiv(s.float(0.035), vt_z)
        var step_du = s.fmul(s.fneg(vt_x), s.fmul(pom_scale, s.float(1.0 / 6.0)))
        var step_dv = s.fmul(s.fneg(vt_y), s.fmul(pom_scale, s.float(1.0 / 6.0)))
        var pom_ddx = s.vec2(ddx_u, ddx_v)
        var pom_ddy = s.vec2(ddy_u, ddy_v)
        var cur_u_p = s.fvar(uv_u)
        var cur_v_p = s.fvar(uv_v)
        var prev_u_p = s.fvar(uv_u)
        var prev_v_p = s.fvar(uv_v)
        var layer_d = s.fvar(s.float(0.0))
        var prev_diff = s.fvar(s.float(1.0))
        var pom_hit = s.uvar(s.uint(0))
        var pom_i = s.uvar(s.uint(0))
        s.begin_loop()
        var pi_u = s.load_u(pom_i)
        s.break_if(s.uge(pi_u, s.uint(6)))
        s.begin_if(s.ieq(s.load_u(pom_hit), s.uint(0)))
        var cu = s.load_f(cur_u_p)
        var cv = s.load_f(cur_v_p)
        var h_s = s.extract_f(s.sample_bindless_grad(bindless_arr, height_slot, s.vec2(cu, cv), pom_ddx, pom_ddy), 0)
        var surf_d = s.fsub(s.float(1.0), s.nclamp(h_s, s.float(0.0), s.float(1.0)))
        var ld = s.load_f(layer_d)
        var diff = s.fsub(surf_d, ld)
        s.begin_if(s.fle(diff, s.float(0.0)))
        var p_diff = s.load_f(prev_diff)
        var w_lin = s.nclamp(s.fdiv(p_diff, s.nmax(s.float(1e-4), s.fsub(p_diff, diff))), s.float(0.0), s.float(1.0))
        var pu = s.load_f(prev_u_p)
        var pv = s.load_f(prev_v_p)
        s.store(pom_u_v, s.fma(s.fsub(cu, pu), w_lin, pu))
        s.store(pom_v_v, s.fma(s.fsub(cv, pv), w_lin, pv))
        s.store(pom_hit, s.uint(1))
        s.begin_else()
        s.store(prev_u_p, cu)
        s.store(prev_v_p, cv)
        s.store(prev_diff, diff)
        s.store(cur_u_p, s.fadd(cu, step_du))
        s.store(cur_v_p, s.fadd(cv, step_dv))
        s.store(layer_d, s.fadd(ld, s.float(1.0 / 6.0)))
        s.end_if()
        s.end_if()
        s.store(pom_i, s.iadd(pi_u, s.uint(1)))
        s.end_loop()
        s.begin_if(s.ieq(s.load_u(pom_hit), s.uint(0)))
        s.store(pom_u_v, s.load_f(cur_u_p))
        s.store(pom_v_v, s.load_f(cur_v_p))
        s.end_if()
        s.end_if()
        uv_u = s.load_f(pom_u_v)
        uv_v = s.load_f(pom_v_v)

    var rel_cam_x = s.fsub(wx, cam_x)
    var rel_cam_y = s.fsub(wy, cam_y)
    var rel_cam_z = s.fsub(wz, cam_z)
    var z_lin = s.nmax(s.float(0.01), emit_vec3_dot(s, rel_cam_x, rel_cam_y, rel_cam_z, fwd_x, fwd_y, fwd_z))
    var cam_dist = s.fsqrt(s.nmax(s.float(1e-6), emit_vec3_dot(s, rel_cam_x, rel_cam_y, rel_cam_z, rel_cam_x, rel_cam_y, rel_cam_z)))

    var vao0 = emit_decode_vertex_ao_spv(s, meta0)
    var vao1 = emit_decode_vertex_ao_spv(s, meta1)
    var vao2 = emit_decode_vertex_ao_spv(s, meta2)
    var vtx_ao = s.select_f(is_furnace, s.float(1.0), s.fma(vao0, b0, s.fma(vao1, b1, s.fmul(vao2, b2))))

    var out = VisBufferShadePreamble()
    out.b_verts = b_verts
    out.b_indices = b_indices
    out.b_meshlets = b_meshlets
    out.b_instances = b_instances
    out.b_materials = b_materials
    out.b_globals = b_globals
    out.b_hdr = b_hdr
    out.b_vsm = b_vsm
    out.b_surfcache = b_surfcache
    out.b_clusters = b_clusters
    out.b_skinning = b_skinning
    out.b_post = b_post
    out.b_hist = b_hist
    out.depth_samp = depth_samp
    out.vsm_samp = vsm_samp
    out.env_cube = env_cube
    out.brdf_lut = brdf_lut
    out.ltc_lut = ltc_lut
    out.bindless_arr = bindless_arr
    out.tlas_var = tlas_var
    out.w_u = w_u
    out.h_u = h_u
    out.gi_rays_u = gi_rays_u
    out.demod_gi = demod_gi
    out.demod_spec = demod_spec
    out.spec_in_off = spec_in_off
    out.n_mats_u = n_mats_u
    out.px = px
    out.py = py
    out.pix_idx_u = pix_idx_u
    out.out_pix_base = out_pix_base
    out.post_pix_base = post_pix_base
    out.spec_pix_base = spec_pix_base
    out.r_flags = r_flags
    out.frame_idx = frame_idx
    out.max_env_mip = max_env_mip
    out.time_sec = time_sec
    out.is_furnace = is_furnace
    out.ray_c = ray_c
    out.vx = s.fneg(ray_c[0])
    out.vy = s.fneg(ray_c[1])
    out.vz = s.fneg(ray_c[2])
    out.inst_id = inst_id
    out.mat_id = mat_id
    out.b0 = b0
    out.b1 = b1
    out.b2 = b2
    out.wx = wx
    out.wy = wy
    out.wz = wz
    out.cur_loc_x = cur_loc_x
    out.cur_loc_y = cur_loc_y
    out.cur_loc_z = cur_loc_z
    out.vel_u = vel_u
    out.vel_v = vel_v
    out.wn_geom = wn_geom
    out.wn_dx = wn_dx
    out.wn_dy = wn_dy
    out.wt_u = wt_u
    out.wb_u = wb_u
    out.uv_u = uv_u
    out.uv_v = uv_v
    out.ddx_u = ddx_u
    out.ddx_v = ddx_v
    out.ddy_u = ddy_u
    out.ddy_v = ddy_v
    out.z_lin = z_lin
    out.cam_dist = cam_dist
    out.meta0 = meta0
    out.meta1 = meta1
    out.meta2 = meta2
    out.vtx_ao = vtx_ao
    out.mat_w26 = mat_w26
    out.mat_w27 = mat_w27
    return out^


def _emit_visbuffer_obb_decals(
    mut s: AaaSpirvModule,
    b_globals: UInt32,
    b_clusters: UInt32,
    bindless_arr: Tuple[UInt32, UInt32],
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    vx: UInt32,
    vy: UInt32,
    vz: UInt32,
    z_lin: UInt32,
    w_u: UInt32,
    h_u: UInt32,
    is_furnace: UInt32,
    nx_v: UInt32,
    ny_v: UInt32,
    nz_v: UInt32,
    alb_r: UInt32,
    alb_g: UInt32,
    alb_b: UInt32,
    rough: UInt32,
    metal: UInt32,
    em_r_v: UInt32,
    em_g_v: UInt32,
    em_b_v: UInt32,
):
    """Emits cluster-culled OBB decal evaluation (albedo, ORM, RNM normals, emissive)."""
    var n_decals = s.umin(
        s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_DECAL_COUNT_WORD))),
        s.uint(UInt32(AAA_MAX_DECALS)),
    )
    s.begin_if(s.logical_and(s.ine(n_decals, s.uint(0)), s.logical_not(is_furnace)))
    var dec_hdr_base = s.uint(UInt32(AAA_DECAL_CLUSTER_HEADER_BASE))
    var dec_cl_en = s.ine(s.load_word(b_clusters, dec_hdr_base), s.uint(0))
    var use_dec_cluster = s.logical_and(dec_cl_en, s.uge(n_decals, s.uint(9)))
    var dec_iter_cnt = s.uvar(n_decals)
    var dec_cell_id_base = s.uvar(s.uint(0))
    var dec_use_cl_v = s.uvar(s.uint(0))

    s.begin_if(use_dec_cluster)
    s.store(dec_use_cl_v, s.uint(1))
    var dgx = s.load_word(b_clusters, s.iadd(dec_hdr_base, s.uint(1)))
    var dgy = s.load_word(b_clusters, s.iadd(dec_hdr_base, s.uint(2)))
    var dgz = s.load_word(b_clusters, s.iadd(dec_hdr_base, s.uint(3)))
    var dwmin_x = s.load_float(b_clusters, s.iadd(dec_hdr_base, s.uint(5)))
    var dwmin_y = s.load_float(b_clusters, s.iadd(dec_hdr_base, s.uint(6)))
    var dwmin_z = s.load_float(b_clusters, s.iadd(dec_hdr_base, s.uint(7)))
    var dinv_x = s.load_float(b_clusters, s.iadd(dec_hdr_base, s.uint(8)))
    var dinv_y = s.load_float(b_clusters, s.iadd(dec_hdr_base, s.uint(9)))
    var dinv_z = s.load_float(b_clusters, s.iadd(dec_hdr_base, s.uint(10)))
    var dfx = s.fmul(s.fsub(wx, dwmin_x), dinv_x)
    var dfy = s.fmul(s.fsub(wy, dwmin_y), dinv_y)
    var dfz = s.fmul(s.fsub(wz, dwmin_z), dinv_z)
    var fgx = s.float_from_uint(dgx)
    var fgy = s.float_from_uint(dgy)
    var fgz = s.float_from_uint(dgz)
    var in_cl_x = s.logical_and(s.fge(dfx, s.float(0.0)), s.flt(dfx, fgx))
    var in_cl_y = s.logical_and(s.fge(dfy, s.float(0.0)), s.flt(dfy, fgy))
    var in_cl_z = s.logical_and(s.fge(dfz, s.float(0.0)), s.flt(dfz, fgz))
    s.begin_if(s.logical_and(s.logical_and(in_cl_x, in_cl_y), in_cl_z))
    var dcx = s.umin(s.isub(dgx, s.uint(1)), s.uint_from_float(dfx))
    var dcy = s.umin(s.isub(dgy, s.uint(1)), s.uint_from_float(dfy))
    var dcz = s.umin(s.isub(dgz, s.uint(1)), s.uint_from_float(dfz))
    var d_cell = s.umin(
        s.iadd(s.imul(s.iadd(s.imul(dcz, dgy), dcy), dgx), dcx),
        s.uint(UInt32(AAA_TOTAL_CLUSTERS - 1)),
    )
    var d_ccnt = s.umin(
        s.load_word(b_clusters, s.iadd(s.uint(UInt32(AAA_DECAL_CLUSTER_COUNTS_BASE)), d_cell)),
        s.uint(UInt32(AAA_DECAL_CLUSTER_MAX_PER_CELL)),
    )
    s.store(dec_iter_cnt, d_ccnt)
    s.store(
        dec_cell_id_base,
        s.iadd(
            s.uint(UInt32(AAA_DECAL_CLUSTER_IDS_BASE)),
            s.imul(d_cell, s.uint(UInt32(AAA_DECAL_CLUSTER_ID_WORDS_PER_CELL))),
        ),
    )
    s.begin_else()
    s.store(dec_iter_cnt, s.uint(0))
    s.end_if()
    s.end_if()

    var dec_is_ortho = s.fgt(s.load_float(b_globals, s.uint(UInt32(AAA_ORTHO_HEIGHT_WORD))), s.float(0.0))
    var dec_z_scale = s.select_f(dec_is_ortho, s.float(1.0), z_lin)
    var dec_tan_x = s.fmul(dec_z_scale, s.fabs(s.load_float(b_globals, s.uint(39))))
    var dec_tan_y = s.fmul(dec_z_scale, s.fabs(s.load_float(b_globals, s.uint(43))))
    var dec_px_w = s.nmax(
        s.fdiv(s.fmul(s.float(2.0), dec_tan_x), s.nmax(s.float(1.0), s.float_from_uint(w_u))),
        s.fdiv(s.fmul(s.float(2.0), dec_tan_y), s.nmax(s.float(1.0), s.float_from_uint(h_u))),
    )

    var dec_i = s.uvar(s.uint(0))
    var dec_cnt_final = s.load_u(dec_iter_cnt)
    var dec_is_cl = s.ine(s.load_u(dec_use_cl_v), s.uint(0))
    var dec_id_base_u = s.load_u(dec_cell_id_base)
    s.begin_loop()
    var di_loop = s.load_u(dec_i)
    s.break_if(s.uge(di_loop, dec_cnt_final))
    var di_v = s.uvar(di_loop)
    s.begin_if(dec_is_cl)
    var packed_id_w = s.load_word(b_clusters, s.iadd(dec_id_base_u, s.shr(di_loop, s.uint(1))))
    var id_shift = s.imul(s.bit_and(di_loop, s.uint(1)), s.uint(16))
    s.store(di_v, s.bit_and(s.shr(packed_id_w, id_shift), s.uint(0xFFFF)))
    s.end_if()
    var di_u = s.load_u(di_v)
    s.begin_if(s.ult(di_u, n_decals))
    var d_off = s.iadd(s.uint(UInt32(AAA_GLOBALS_DECAL_TABLE_WORD)), s.imul(di_u, s.uint(UInt32(GPU_DECAL_VOLUME_WORDS))))
    var loc_d = emit_mat4_mul_point(s, b_globals, d_off, wx, wy, wz)
    var in_x = s.fle(s.fabs(loc_d[0]), s.float(0.5))
    var in_y = s.fle(s.fabs(loc_d[1]), s.float(0.5))
    var in_z = s.fle(s.fabs(loc_d[2]), s.float(0.5))
    s.begin_if(s.logical_and(s.logical_and(in_x, in_y), in_z))
    var d_r0x = s.load_float(b_globals, s.iadd(d_off, s.uint(0)))
    var d_r0y = s.load_float(b_globals, s.iadd(d_off, s.uint(4)))
    var d_r0z = s.load_float(b_globals, s.iadd(d_off, s.uint(8)))
    var d_r2x = s.load_float(b_globals, s.iadd(d_off, s.uint(2)))
    var d_r2y = s.load_float(b_globals, s.iadd(d_off, s.uint(6)))
    var d_r2z = s.load_float(b_globals, s.iadd(d_off, s.uint(10)))
    var d_up = emit_vec3_normalize(
        s,
        s.load_float(b_globals, s.iadd(d_off, s.uint(1))),
        s.load_float(b_globals, s.iadd(d_off, s.uint(5))),
        s.load_float(b_globals, s.iadd(d_off, s.uint(9))),
    )
    var d_cos = emit_vec3_dot(s, s.load_f(nx_v), s.load_f(ny_v), s.load_f(nz_v), d_up[0], d_up[1], d_up[2])
    var d_fade_cos = s.load_float(b_globals, s.iadd(d_off, s.uint(22)))
    s.begin_if(s.fgt(d_cos, d_fade_cos))
    var ang_fade = s.nclamp(
        s.fdiv(s.fsub(d_cos, d_fade_cos), s.nmax(s.float(0.05), s.fsub(s.float(1.0), d_fade_cos))),
        s.float(0.0),
        s.float(1.0),
    )
    var box_fade = s.nclamp(s.fmul(s.fsub(s.float(0.5), s.fabs(loc_d[1])), s.float(6.0)), s.float(0.0), s.float(1.0))
    var d_op = s.load_float(b_globals, s.iadd(d_off, s.uint(21)))
    var d_uv = s.vec2(s.fadd(loc_d[0], s.float(0.5)), s.fadd(loc_d[2], s.float(0.5)))

    var d_du_m = s.fsqrt(s.nmax(s.float(1e-8), s.fma(d_r0x, d_r0x, s.fma(d_r0y, d_r0y, s.fmul(d_r0z, d_r0z)))))
    var d_dv_m = s.fsqrt(s.nmax(s.float(1e-8), s.fma(d_r2x, d_r2x, s.fma(d_r2y, d_r2y, s.fmul(d_r2z, d_r2z)))))
    var d_ndotv = s.nmax(
        s.float(0.25),
        s.fabs(emit_vec3_dot(s, s.load_f(nx_v), s.load_f(ny_v), s.load_f(nz_v), vx, vy, vz)),
    )
    var max_deriv = s.fdiv(
        s.fmul(s.fmul(dec_px_w, s.nmax(d_du_m, d_dv_m)), s.float(512.0)),
        s.fmul(s.nmax(s.float(0.25), s.fabs(d_cos)), d_ndotv),
    )
    var d_lod = s.nclamp(s.log2(s.nmax(s.float(1.0), max_deriv)), s.float(0.0), s.float(9.0))

    var d_w16 = s.load_word(b_globals, s.iadd(d_off, s.uint(16)))
    var d_w17 = s.load_word(b_globals, s.iadd(d_off, s.uint(17)))
    var d_alb_slot = s.bit_and(d_w16, s.uint(0xFFFF))
    var d_nrm_slot = s.shr(d_w16, s.uint(16))
    var d_orm_slot = s.bit_and(d_w17, s.uint(0xFFFF))
    var d_flags = s.shr(d_w17, s.uint(16))

    var d_r = s.fvar(s.load_float(b_globals, s.iadd(d_off, s.uint(18))))
    var d_g = s.fvar(s.load_float(b_globals, s.iadd(d_off, s.uint(19))))
    var d_b = s.fvar(s.load_float(b_globals, s.iadd(d_off, s.uint(20))))
    var d_a = s.fvar(s.fmul(d_op, s.fmul(ang_fade, box_fade)))

    s.begin_if(s.ult(d_alb_slot, s.uint(UInt32(AAA_MAX_BINDLESS))))
    var d_tex = s.sample_bindless_lod(bindless_arr, d_alb_slot, d_uv, d_lod)
    s.store(d_r, s.fmul(s.load_f(d_r), s.extract_f(d_tex, 0)))
    s.store(d_g, s.fmul(s.load_f(d_g), s.extract_f(d_tex, 1)))
    s.store(d_b, s.fmul(s.load_f(d_b), s.extract_f(d_tex, 2)))
    s.store(d_a, s.fmul(s.load_f(d_a), s.extract_f(d_tex, 3)))
    s.end_if()

    var dw = s.nclamp(s.load_f(d_a), s.float(0.0), s.float(1.0))
    var inv_dw = s.fsub(s.float(1.0), dw)
    s.begin_if(s.ine(s.bit_and(d_flags, s.uint(UInt32(DECAL_BLEND_ALBEDO))), s.uint(0)))
    var is_mul = s.ine(s.bit_and(d_flags, s.uint(UInt32(DECAL_BLEND_STAIN_MULTIPLY))), s.uint(0))
    var cur_ar = s.load_f(alb_r); var cur_ag = s.load_f(alb_g); var cur_ab = s.load_f(alb_b)
    var tgt_r = s.select_f(is_mul, s.fmul(cur_ar, s.load_f(d_r)), s.load_f(d_r))
    var tgt_g = s.select_f(is_mul, s.fmul(cur_ag, s.load_f(d_g)), s.load_f(d_g))
    var tgt_b = s.select_f(is_mul, s.fmul(cur_ab, s.load_f(d_b)), s.load_f(d_b))
    s.store(alb_r, s.fma(cur_ar, inv_dw, s.fmul(tgt_r, dw)))
    s.store(alb_g, s.fma(cur_ag, inv_dw, s.fmul(tgt_g, dw)))
    s.store(alb_b, s.fma(cur_ab, inv_dw, s.fmul(tgt_b, dw)))
    s.end_if()

    var want_d_rough = s.ine(s.bit_and(d_flags, s.uint(UInt32(DECAL_BLEND_ROUGHNESS))), s.uint(0))
    var want_d_metal = s.ine(s.bit_and(d_flags, s.uint(UInt32(DECAL_BLEND_METALLIC))), s.uint(0))
    var has_d_orm = s.ult(d_orm_slot, s.uint(UInt32(AAA_MAX_BINDLESS)))
    s.begin_if(s.logical_and(s.logical_or(want_d_rough, want_d_metal), has_d_orm))
    var d_orm = s.sample_bindless_lod(bindless_arr, d_orm_slot, d_uv, d_lod)
    s.begin_if(want_d_rough)
    s.store(rough, s.nclamp(s.fma(s.load_f(rough), inv_dw, s.fmul(s.extract_f(d_orm, 1), dw)), s.float(0.04), s.float(1.0)))
    s.end_if()
    s.begin_if(want_d_metal)
    s.store(metal, s.nclamp(s.fma(s.load_f(metal), inv_dw, s.fmul(s.extract_f(d_orm, 2), dw)), s.float(0.0), s.float(1.0)))
    s.end_if()
    s.end_if()
    s.begin_if(s.logical_and(want_d_metal, s.logical_not(has_d_orm)))
    s.store(metal, s.nclamp(s.fma(s.load_f(metal), inv_dw, dw), s.float(0.0), s.float(1.0)))
    s.end_if()

    s.begin_if(
        s.logical_and(
            s.ine(s.bit_and(d_flags, s.uint(UInt32(DECAL_BLEND_NORMAL))), s.uint(0)),
            s.ult(d_nrm_slot, s.uint(UInt32(AAA_MAX_BINDLESS))),
        )
    )
    var d_ntex = s.sample_bindless_lod(bindless_arr, d_nrm_slot, d_uv, d_lod)
    var d_tnx = s.fma(s.extract_f(d_ntex, 0), s.float(2.0), s.float(-1.0))
    var d_tny = s.fma(s.extract_f(d_ntex, 1), s.float(2.0), s.float(-1.0))
    var d_tnz = s.fsqrt(s.nmax(s.float(0.01), s.fsub(s.float(1.0), s.fma(d_tnx, d_tnx, s.fmul(d_tny, d_tny)))))
    var d_tan = emit_vec3_normalize(s, d_r0x, d_r0y, d_r0z)
    var d_bitan = emit_vec3_normalize(s, d_r2x, d_r2y, d_r2z)
    var dn_bnx = s.load_f(nx_v); var dn_bny = s.load_f(ny_v); var dn_bnz = s.load_f(nz_v)
    var rnm_tx = emit_vec3_dot(s, dn_bnx, dn_bny, dn_bnz, d_tan[0], d_tan[1], d_tan[2])
    var rnm_ty = emit_vec3_dot(s, dn_bnx, dn_bny, dn_bnz, d_bitan[0], d_bitan[1], d_bitan[2])
    var rnm_tz = s.fadd(s.nmax(s.float(0.01), emit_vec3_dot(s, dn_bnx, dn_bny, dn_bnz, d_up[0], d_up[1], d_up[2])), s.float(1.0))
    var u_raw = emit_vec3_normalize(
        s,
        s.fmul(d_tnx, dw),
        s.fmul(d_tny, dw),
        s.fma(d_tnz, dw, inv_dw),
    )
    var rnm_ux = s.fneg(u_raw[0]); var rnm_uy = s.fneg(u_raw[1]); var rnm_uz = u_raw[2]
    var rnm_dot = s.fdiv(
        emit_vec3_dot(s, rnm_tx, rnm_ty, rnm_tz, rnm_ux, rnm_uy, rnm_uz),
        s.nmax(s.float(1e-4), rnm_tz),
    )
    var rl_x = s.fsub(s.fmul(rnm_tx, rnm_dot), rnm_ux)
    var rl_y = s.fsub(s.fmul(rnm_ty, rnm_dot), rnm_uy)
    var rl_z = s.fsub(s.fmul(rnm_tz, rnm_dot), rnm_uz)
    var rw_n = emit_vec3_normalize(
        s,
        s.fma(d_tan[0], rl_x, s.fma(d_bitan[0], rl_y, s.fmul(d_up[0], rl_z))),
        s.fma(d_tan[1], rl_x, s.fma(d_bitan[1], rl_y, s.fmul(d_up[1], rl_z))),
        s.fma(d_tan[2], rl_x, s.fma(d_bitan[2], rl_y, s.fmul(d_up[2], rl_z))),
    )
    s.store(nx_v, rw_n[0]); s.store(ny_v, rw_n[1]); s.store(nz_v, rw_n[2])
    s.end_if()

    s.begin_if(s.ine(s.bit_and(d_flags, s.uint(UInt32(DECAL_BLEND_EMISSIVE))), s.uint(0)))
    s.store(em_r_v, s.fma(s.load_f(d_r), dw, s.load_f(em_r_v)))
    s.store(em_g_v, s.fma(s.load_f(d_g), dw, s.load_f(em_g_v)))
    s.store(em_b_v, s.fma(s.load_f(d_b), dw, s.load_f(em_b_v)))
    s.end_if()

    s.end_if()
    s.end_if()
    s.end_if()
    s.store(dec_i, s.iadd(di_loop, s.uint(1)))
    s.end_loop()
    s.end_if()


def _emit_visbuffer_weather_and_shore(
    mut s: AaaSpirvModule,
    b_globals: UInt32,
    bindless_arr: Tuple[UInt32, UInt32],
    mat_w27: UInt32,
    ex_uv: UInt32,
    ex_ddx: UInt32,
    ex_ddy: UInt32,
    wy: UInt32,
    ny: UInt32,
    is_furnace: UInt32,
    alb_r: UInt32,
    alb_g: UInt32,
    alb_b: UInt32,
    rough: UInt32,
    metal: UInt32,
    mat_ao: UInt32,
):
    """Emits `MaterialAsset` weather_mask / cavity aux_slot & coupled shoreline/rain wetness."""
    var aux_slot_ex = s.bit_and(mat_w27, s.uint(0xFFFF))
    var weather_slot_ex = s.shr(mat_w27, s.uint(16))
    s.begin_if(s.logical_and(s.logical_not(is_furnace), s.ult(weather_slot_ex, s.uint(UInt32(AAA_MAX_BINDLESS)))))
    var wm_s = s.sample_bindless_grad(bindless_arr, weather_slot_ex, ex_uv, ex_ddx, ex_ddy)
    var wm_wear = s.nclamp(s.extract_f(wm_s, 0), s.float(0.0), s.float(1.0))
    var wm_dirt = s.nclamp(s.extract_f(wm_s, 1), s.float(0.0), s.float(1.0))
    var wm_wet = s.nclamp(s.extract_f(wm_s, 2), s.float(0.0), s.float(1.0))
    var wm_moss = s.nclamp(s.extract_f(wm_s, 3), s.float(0.0), s.float(1.0))
    var wm_any = s.fgt(s.nmax(s.nmax(wm_wear, wm_dirt), s.nmax(wm_wet, wm_moss)), s.float(0.001))
    s.begin_if(wm_any)
    var wear_w = s.fmul(wm_wear, s.float(0.32))
    var om_wear = s.fsub(s.float(1.0), wear_w)
    var ar_w0 = s.fma(s.float(0.58), wear_w, s.fmul(s.load_f(alb_r), om_wear))
    var ag_w0 = s.fma(s.float(0.56), wear_w, s.fmul(s.load_f(alb_g), om_wear))
    var ab_w0 = s.fma(s.float(0.54), wear_w, s.fmul(s.load_f(alb_b), om_wear))
    var dirt_w = s.fmul(wm_dirt, s.float(0.55))
    var om_dirt = s.fsub(s.float(1.0), dirt_w)
    var ar_w1 = s.fma(s.float(0.42), dirt_w, s.fmul(ar_w0, om_dirt))
    var ag_w1 = s.fma(s.float(0.27), dirt_w, s.fmul(ag_w0, om_dirt))
    var ab_w1 = s.fma(s.float(0.16), dirt_w, s.fmul(ab_w0, om_dirt))
    var moss_w = s.fmul(wm_moss, s.float(0.60))
    var om_moss = s.fsub(s.float(1.0), moss_w)
    var ar_w2 = s.fma(s.float(0.14), moss_w, s.fmul(ar_w1, om_moss))
    var ag_w2 = s.fma(s.float(0.24), moss_w, s.fmul(ag_w1, om_moss))
    var ab_w2 = s.fma(s.float(0.08), moss_w, s.fmul(ab_w1, om_moss))
    var wm_dk = s.fma(wm_wet, s.float(-0.35), s.float(1.0))
    s.store(alb_r, s.fmul(ar_w2, wm_dk))
    s.store(alb_g, s.fmul(ag_w2, wm_dk))
    s.store(alb_b, s.fmul(ab_w2, wm_dk))
    var r_wm0 = s.load_f(rough)
    var r_wm1 = s.fma(s.fsub(s.float(0.28), r_wm0), s.fmul(wm_wear, s.float(0.35)), r_wm0)
    var r_wm2 = s.fma(s.fsub(s.float(0.88), r_wm1), s.fmul(wm_dirt, s.float(0.65)), r_wm1)
    var r_wm3 = s.fma(s.fsub(s.float(0.92), r_wm2), s.fmul(wm_moss, s.float(0.75)), r_wm2)
    var r_wm4 = s.nclamp(s.fma(s.fsub(s.float(0.08), r_wm3), s.fmul(wm_wet, s.float(0.85)), r_wm3), s.float(0.04), s.float(1.0))
    s.store(rough, r_wm4)
    var diel_cov = s.nclamp(s.nmax(s.fmul(wm_dirt, s.float(0.85)), wm_moss), s.float(0.0), s.float(1.0))
    s.store(metal, s.fmul(s.load_f(metal), s.fsub(s.float(1.0), diel_cov)))
    s.store(mat_ao, s.fmul(s.load_f(mat_ao), s.fma(s.nmax(wm_dirt, wm_moss), s.float(-0.35), s.float(1.0))))
    s.end_if()
    s.end_if()
    s.begin_if(s.logical_and(s.logical_not(is_furnace), s.ult(aux_slot_ex, s.uint(UInt32(AAA_MAX_BINDLESS)))))
    var aux_s = s.sample_bindless_grad(bindless_arr, aux_slot_ex, ex_uv, ex_ddx, ex_ddy)
    var cav_ao = s.nclamp(s.extract_f(aux_s, 0), s.float(0.20), s.float(1.0))
    s.store(mat_ao, s.fmul(s.load_f(mat_ao), cav_ao))
    s.end_if()

    var shore_wet_band = s.load_float(b_globals, s.uint(UInt32(AAA_GLOBALS_SHORE_WET_WORD)))
    s.begin_if(s.logical_and(s.logical_not(is_furnace), s.fgt(shore_wet_band, s.float(0.001))))
    var w_lvl_y = s.load_float(b_globals, s.uint(140))
    var rain_w_g = s.load_float(b_globals, s.uint(125))
    var h_abv = s.nmax(s.float(0.0), s.fsub(wy, w_lvl_y))
    var t_sw = s.nclamp(s.fsub(s.float(1.0), s.fdiv(h_abv, s.nmax(s.float(0.05), shore_wet_band))), s.float(0.0), s.float(1.0))
    var shore_w = s.fmul(s.fmul(t_sw, t_sw), s.fma(t_sw, s.float(-2.0), s.float(3.0)))
    var up_m = s.nclamp(s.fmul(s.fsub(ny, s.float(0.15)), s.float(1.0 / 0.65)), s.float(0.0), s.float(1.0))
    var rain_m = s.nclamp(s.fmul(s.fmul(rain_w_g, s.float(0.95)), up_m), s.float(0.0), s.float(1.0))
    var wet_f = s.nclamp(s.nmax(shore_w, rain_m), s.float(0.0), s.float(1.0))
    var alb_dk = s.fma(wet_f, s.float(-0.45), s.float(1.0))
    var cur_r_pre = s.load_f(rough)
    var wet_r_out = s.nclamp(s.fma(s.fsub(s.float(0.08), cur_r_pre), wet_f, cur_r_pre), s.float(0.04), s.float(1.0))
    s.store(alb_r, s.fmul(s.load_f(alb_r), alb_dk))
    s.store(alb_g, s.fmul(s.load_f(alb_g), alb_dk))
    s.store(alb_b, s.fmul(s.load_f(alb_b), alb_dk))
    s.store(rough, wet_r_out)
    s.end_if()


def emit_visbuffer_shade_lighting_and_output(
    mut s: AaaSpirvModule,
    pre: VisBufferShadePreamble,
    wx: UInt32,
    wy: UInt32,
    wz: UInt32,
    alb_r: UInt32,
    alb_g: UInt32,
    alb_b: UInt32,
    spec_fac_v: UInt32,
    rough: UInt32,
    metal: UInt32,
    ccoat: UInt32,
    ccoat_r_v: UInt32,
    em_r_v: UInt32,
    em_g_v: UInt32,
    em_b_v: UInt32,
    det_scale: UInt32,
    det_str: UInt32,
    irid_w: UInt32,
    irid_nm: UInt32,
    irid_ior: UInt32,
    sh_r: UInt32,
    sh_g: UInt32,
    sh_b: UInt32,
    sh_rough: UInt32,
    sss_r: UInt32,
    sss_g: UInt32,
    sss_b: UInt32,
    tn_x: UInt32,
    tn_y: UInt32,
    tn_z: UInt32,
    mat_ao: UInt32,
    is_wet_road_mat: UInt32,
    road_paint_orm_v: UInt32,
    has_int_parallax: UInt32,
    t_det: UInt32,
    enable_ray_query: Bool,
    is_all: Bool,
    emit_clearcoat: Bool,
    emit_iridescence: Bool,
    emit_sheen: Bool,
    emit_sss: Bool,
    emit_wetness: Bool,
    emit_parallax: Bool,
    enable_decals: Bool = True,
    enable_contact_shadow: Bool = True,
    enable_probes: Bool = True,
    enable_weather_masks: Bool = True,
    enable_float16: Bool = False,
):
    """Shared VisBuffer TBN transform, OBB decals, Kaplanyan Specular AA, VSM/RT shadows,
    direct multi-lobe BSDF, clustered+LTC lights, SH9+RT GI, cubemap+RT reflections, Kulla-Conty,
    clearcoat, aerial perspective, `b_hist`, `b_post`, and `b_hdr` output emission."""
    var b_verts = pre.b_verts
    var b_indices = pre.b_indices
    var b_instances = pre.b_instances
    var b_materials = pre.b_materials
    var b_globals = pre.b_globals
    var b_hdr = pre.b_hdr
    var b_vsm = pre.b_vsm
    var b_surfcache = pre.b_surfcache
    var b_clusters = pre.b_clusters
    var b_post = pre.b_post
    var b_hist = pre.b_hist
    var vsm_samp = pre.vsm_samp
    var env_cube = pre.env_cube
    var brdf_lut = pre.brdf_lut
    var ltc_lut = pre.ltc_lut
    var bindless_arr = pre.bindless_arr
    var tlas_var = pre.tlas_var
    var w_u = pre.w_u
    var h_u = pre.h_u
    var gi_rays_u = pre.gi_rays_u
    var demod_gi = pre.demod_gi
    var demod_spec = pre.demod_spec
    var px = pre.px
    var py = pre.py
    var pix_idx_u = pre.pix_idx_u
    var out_pix_base = pre.out_pix_base
    var post_pix_base = pre.post_pix_base
    var spec_pix_base = pre.spec_pix_base
    var r_flags = pre.r_flags
    var frame_idx = pre.frame_idx
    var max_env_mip = pre.max_env_mip
    var is_furnace = pre.is_furnace
    var ray_c = pre.ray_c
    var vx = pre.vx
    var vy = pre.vy
    var vz = pre.vz
    var inst_id = pre.inst_id
    var vel_u = pre.vel_u
    var vel_v = pre.vel_v
    var wn_geom = pre.wn_geom
    var wn_dx = pre.wn_dx
    var wn_dy = pre.wn_dy
    var wt_u = pre.wt_u
    var wb_u = pre.wb_u
    var uv_u = pre.uv_u
    var uv_v = pre.uv_v
    var ddx_u = pre.ddx_u
    var ddx_v = pre.ddx_v
    var ddy_u = pre.ddy_u
    var ddy_v = pre.ddy_v
    var z_lin = pre.z_lin
    var cam_dist = pre.cam_dist

    # Per-instance RGB shade tint from `AAA_INSTANCE_TINT_WORD` (zero material cloning #079)
    var inst_tint = emit_decode_instance_tint_rgb_spv(
        s, b_instances, s.imul(inst_id, s.uint(UInt32(AAA_INSTANCE_WORDS))), is_furnace
    )
    s.store(alb_r, s.fmul(s.load_f(alb_r), inst_tint[0]))
    s.store(alb_g, s.fmul(s.load_f(alb_g), inst_tint[1]))
    s.store(alb_b, s.fmul(s.load_f(alb_b), inst_tint[2]))

    var lx_n = s.load_f(tn_x); var ly_n = s.load_f(tn_y); var lz_n = s.load_f(tn_z)
    var wn = emit_vec3_normalize(
        s,
        s.fma(wt_u[0], lx_n, s.fma(wb_u[0], ly_n, s.fmul(wn_geom[0], lz_n))),
        s.fma(wt_u[1], lx_n, s.fma(wb_u[1], ly_n, s.fmul(wn_geom[1], lz_n))),
        s.fma(wt_u[2], lx_n, s.fma(wb_u[2], ly_n, s.fmul(wn_geom[2], lz_n))),
    )

    var raw_nv = emit_vec3_dot(s, wn[0], wn[1], wn[2], vx, vy, vz)
    var flip_n = s.select_f(s.flt(raw_nv, s.float(0.0)), s.float(-1.0), s.float(1.0))
    var nx_v = s.fvar(s.fmul(wn[0], flip_n))
    var ny_v = s.fvar(s.fmul(wn[1], flip_n))
    var nz_v = s.fvar(s.fmul(wn[2], flip_n))

    if enable_decals:
        _emit_visbuffer_obb_decals(
            s,
            b_globals,
            b_clusters,
            bindless_arr,
            wx, wy, wz,
            vx, vy, vz,
            z_lin,
            w_u, h_u,
            is_furnace,
            nx_v, ny_v, nz_v,
            alb_r, alb_g, alb_b,
            rough, metal,
            em_r_v, em_g_v, em_b_v,
        )

    s.begin_if(s.logical_not(is_furnace))
    var uv_g2 = s.fma(ddx_u, ddx_u, s.fma(ddx_v, ddx_v, s.fma(ddy_u, ddy_u, s.fmul(ddy_v, ddy_v))))
    var det_g2 = s.fmul(uv_g2, s.fmul(det_scale, det_scale))
    var kap_aa = emit_kaplanyan_specular_aa(
        s,
        wn_geom[0], wn_geom[1], wn_geom[2],
        wn_dx[0], wn_dx[1], wn_dx[2],
        wn_dy[0], wn_dy[1], wn_dy[2],
        s.load_f(rough), s.load_f(ccoat_r_v),
        det_g2, det_str,
    )
    s.store(rough, kap_aa[0])
    s.store(ccoat_r_v, kap_aa[1])
    s.end_if()

    var wet_retro_v = s.fvar(s.float(0.0))
    if emit_wetness:
        var weather_wetness = s.load_float(b_globals, s.uint(124))
        s.begin_if(s.logical_and(s.logical_not(is_furnace), s.logical_and(is_wet_road_mat, s.fgt(weather_wetness, s.float(0.001)))))
        var rain_int_g = s.load_float(b_globals, s.uint(125))
        var time_sec_g = s.load_float(b_globals, s.uint(123))
        var damp_unsub = emit_forzatech_road_wetness_spv(
            s,
            weather_wetness,
            rain_int_g,
            time_sec_g,
            wx,
            wz,
            uv_u,
            cam_dist,
            s.load_f(road_paint_orm_v),
            alb_r,
            alb_g,
            alb_b,
            rough,
            metal,
            spec_fac_v,
            nx_v,
            ny_v,
            nz_v,
        )
        s.store(wet_retro_v, damp_unsub)
        s.end_if()

    if emit_parallax:
        s.begin_if(s.logical_and(s.logical_not(is_furnace), s.logical_and(has_int_parallax, s.flt(s.load_f(metal), s.float(0.45)))))
        var win_rgb = emit_parallax_windowbox_spv(
            s,
            bindless_arr,
            t_det,
            inst_id,
            uv_u,
            uv_v,
            cam_dist,
            ray_c[0], ray_c[1], ray_c[2],
            wt_u[0], wt_u[1], wt_u[2],
            wb_u[0], wb_u[1], wb_u[2],
            nx_v, ny_v, nz_v,
        )
        s.store(em_r_v, s.fadd(s.load_f(em_r_v), win_rgb[0]))
        s.store(em_g_v, s.fadd(s.load_f(em_g_v), win_rgb[1]))
        s.store(em_b_v, s.fadd(s.load_f(em_b_v), win_rgb[2]))
        s.end_if()

    var nx = s.load_f(nx_v)
    var ny = s.load_f(ny_v)
    var nz = s.load_f(nz_v)

    var ex_uv = s.vec2(uv_u, uv_v)
    var ex_ddx = s.vec2(ddx_u, ddx_v)
    var ex_ddy = s.vec2(ddy_u, ddy_v)
    if enable_weather_masks:
        _emit_visbuffer_weather_and_shore(
            s,
            b_globals,
            bindless_arr,
            pre.mat_w27,
            ex_uv, ex_ddx, ex_ddy,
            wy, ny,
            is_furnace,
            alb_r, alb_g, alb_b,
            rough, metal, mat_ao,
        )

    var ndotv = s.nmax(s.float(1e-3), emit_vec3_dot(s, nx, ny, nz, vx, vy, vz))

    var cur_alb_r = s.load_f(alb_r)
    var cur_alb_g = s.load_f(alb_g)
    var cur_alb_b = s.load_f(alb_b)
    var spec_fac = s.load_f(spec_fac_v)
    var cur_rough = s.load_f(rough)
    var cur_metal = s.load_f(metal)
    var ccoat_r = s.load_f(ccoat_r_v)
    var em_r = s.load_f(em_r_v)
    var em_g = s.load_f(em_g_v)
    var em_b = s.load_f(em_b_v)

    var one_m_met = s.fsub(s.float(1.0), cur_metal)
    var diel_f0 = s.fmul(s.float(0.04), spec_fac)
    var f90 = s.fma(spec_fac, one_m_met, cur_metal)
    var base_f0_r = s.fma(diel_f0, one_m_met, s.fmul(cur_alb_r, cur_metal))
    var base_f0_g = s.fma(diel_f0, one_m_met, s.fmul(cur_alb_g, cur_metal))
    var base_f0_b = s.fma(diel_f0, one_m_met, s.fmul(cur_alb_b, cur_metal))
    var eff_irid_nm = irid_nm
    if emit_iridescence:
        # Flint v22 #080: Spatially varying thin-film iridescence thickness from `height_slot` (`mat_w26[0..15]`)
        var irid_nm_v = s.fvar(irid_nm)
        var height_slot_irid = s.bit_and(pre.mat_w26, s.uint(0xFFFF))
        s.begin_if(
            s.logical_and(
                s.logical_not(is_furnace),
                s.logical_and(
                    s.fgt(irid_w, s.float(0.001)),
                    s.ult(height_slot_irid, s.uint(UInt32(AAA_MAX_BINDLESS))),
                ),
            )
        )
        var irid_h_s = s.sample_bindless_grad(bindless_arr, height_slot_irid, ex_uv, ex_ddx, ex_ddy)
        var irid_h01 = s.nclamp(s.extract_f(irid_h_s, 0), s.float(0.0), s.float(1.0))
        var base_nm = s.fma(irid_h01, s.float(870.0), s.float(140.0))
        var nm_scale = s.nclamp(s.fmul(irid_nm, s.float(1.0 / 550.0)), s.float(0.2), s.float(3.0))
        s.store(irid_nm_v, s.nclamp(s.fmul(base_nm, nm_scale), s.float(100.0), s.float(1400.0)))
        s.end_if()
        eff_irid_nm = s.load_f(irid_nm_v)
    var f0 = (
        emit_iridescence_f0(s, base_f0_r, base_f0_g, base_f0_b, ndotv, irid_w, eff_irid_nm, irid_ior)
        if emit_iridescence
        else (base_f0_r, base_f0_g, base_f0_b)
    )

    var lut_uv = s.vec2(s.nclamp(ndotv, s.float(0.01), s.float(0.99)), s.nclamp(cur_rough, s.float(0.01), s.float(0.99)))
    var lut_s = s.sample_2d_lod(brdf_lut, lut_uv, s.float(0.0))
    var lut_a = s.extract_f(lut_s, 0)
    var lut_b = s.extract_f(lut_s, 1)

    var cc_a = s.float(0.0)
    var cc_b = s.float(0.0)
    if emit_clearcoat:
        var lut_cc_uv = s.vec2(s.nclamp(ndotv, s.float(0.01), s.float(0.99)), s.nclamp(ccoat_r, s.float(0.01), s.float(0.99)))
        var lut_cc = s.sample_2d_lod(brdf_lut, lut_cc_uv, s.float(0.0))
        cc_a = s.extract_f(lut_cc, 0)
        cc_b = s.extract_f(lut_cc, 1)

    var sun_x = s.load_float(b_globals, s.uint(48))
    var sun_y = s.load_float(b_globals, s.uint(49))
    var sun_z = s.load_float(b_globals, s.uint(50))
    var sun_ang_r = s.load_float(b_globals, s.uint(51))
    var sun_rad_r = s.load_float(b_globals, s.uint(52))
    var sun_rad_g = s.load_float(b_globals, s.uint(53))
    var sun_rad_b = s.load_float(b_globals, s.uint(54))
    var ibl_int = s.load_float(b_globals, s.uint(55))

    var sun_vis = s.fvar(s.float(1.0))
    var use_rt_sun = s.logical_and(
        s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_RT_SHADOWS)), s.uint(0)), s.ine(s.push_word(6), s.uint(0))
    ) if enable_ray_query else s.ieq(s.uint(1), s.uint(0))
    s.begin_if(s.logical_and(s.logical_not(use_rt_sun), s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_VSM)), s.uint(0))))
    var vsm_v = emit_vsm_pcss_shadow(
        s, b_globals, b_vsm, vsm_samp, wx, wy, wz, nx, ny, nz, sun_ang_r, px=px, py=py, frame_idx=frame_idx
    )
    s.store(sun_vis, vsm_v)
    s.end_if()
    if enable_ray_query:
        s.begin_if(use_rt_sun)
        s.store(sun_vis, s.load_float(b_hist, s.iadd(s.push_word(6), pix_idx_u)))
        s.end_if()

    # Screen-space close-range contact shadow refinement (`sota_shadow_contact`, raster/VSM sun path only;
    # RT sun shadows already have exact contacts and furnace dome has no directional sun occluders)
    if enable_contact_shadow:
        s.begin_if(s.logical_and(s.logical_not(use_rt_sun), s.logical_not(is_furnace)))
        var contact_vis = emit_sota_shadow_contact(
            s,
            b_globals,
            pre.depth_samp,
            px,
            py,
            w_u,
            h_u,
            wx,
            wy,
            wz,
            wn_geom[0],
            wn_geom[1],
            wn_geom[2],
            sun_x,
            sun_y,
            sun_z,
        )
        s.store(sun_vis, s.nmin(s.load_f(sun_vis), contact_vis))
        s.end_if()

    # Coupled volumetric CloudShadowMap transmittance (zero-cost early-out = 1.0 when strength <= 0.001)
    var cs_off = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_CLOUD_SHADOW_META_WORD + 0)))
    var cs_dim = s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_CLOUD_SHADOW_META_WORD + 1)))
    var cloud_tr = emit_sample_cloud_shadow_spv(s, b_globals, b_hist, cs_off, cs_dim, wx, wy, wz)
    s.store(sun_vis, s.fmul(s.load_f(sun_vis), cloud_tr))

    var direct = emit_direct_multilobe_bsdf(
        s,
        nx, ny, nz,
        vx, vy, vz,
        sun_x, sun_y, sun_z,
        cur_alb_r, cur_alb_g, cur_alb_b,
        f0[0], f0[1], f0[2], f90,
        cur_rough, cur_metal,
        ccoat, ccoat_r,
        sh_r, sh_g, sh_b, sh_rough,
        sss_r, sss_g, sss_b,
        lut_a, lut_b,
        enable_clearcoat=emit_clearcoat,
        enable_sheen=emit_sheen,
        enable_sss=emit_sss,
    )
    var sv = s.load_f(sun_vis)
    var dir_r = s.fvar(s.fmul(direct[0], s.fmul(sun_rad_r, sv)))
    var dir_g = s.fvar(s.fmul(direct[1], s.fmul(sun_rad_g, sv)))
    var dir_b = s.fvar(s.fmul(direct[2], s.fmul(sun_rad_b, sv)))

    s.begin_if(s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_CLUSTERED_LIGHTS)), s.uint(0)))
    if enable_ray_query:
        s.begin_if(
            s.logical_and(
                s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_RT_SHADOWS)), s.uint(0)),
                s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_RESTIR_DI)), s.uint(0)),
            )
        )
        # When the live 3-pass Spatio-Temporal ReSTIR DI pipeline is active (`b_globals[624] != 0`),
        # skip the legacy 4-candidate inline RIS loop so lights are evaluated once by the spatial reservoir pass!
        var restir_di_live = s.ine(s.load_word(b_globals, s.uint(UInt32(AAA_GLOBALS_RESTIR_WORD))), s.uint(0))
        s.begin_if(s.logical_not(restir_di_live))
        var restir_res = emit_restir_candidate_selection_spv(
            s, b_clusters,
            px, py, w_u, h_u, z_lin,
            wx, wy, wz,
            nx, ny, nz,
            frame_idx,
            num_candidates=4,
        )
        var final_light_id = restir_res[0]
        var restir_w_sum = restir_res[1]
        var restir_m = restir_res[2]
        var restir_pdf = restir_res[3]

        s.begin_if(s.logical_and(s.ine(final_light_id, s.uint(0xFFFFFFFF)), s.fgt(restir_pdf, s.float(1e-6))))
        var restir_w = s.fdiv(restir_w_sum, s.fmul(s.float_from_uint(restir_m), restir_pdf))
        var l_off = s.iadd(s.uint(UInt32(AAA_CLUSTER_LIGHTS_BASE)), s.imul(final_light_id, s.uint(UInt32(AAA_CLUSTER_LIGHT_WORDS))))
        var lpx = s.load_float(b_clusters, l_off)
        var lpy = s.load_float(b_clusters, s.iadd(l_off, s.uint(1)))
        var lpz = s.load_float(b_clusters, s.iadd(l_off, s.uint(2)))

        var rlx = s.fsub(lpx, wx); var rly = s.fsub(lpy, wy); var rlz = s.fsub(lpz, wz)
        var ldist2 = s.fma(rlx, rlx, s.fma(rly, rly, s.fmul(rlz, rlz)))
        var ldist = s.fsqrt(s.nmax(s.float(1e-6), ldist2))
        var inv_ld = s.fdiv(s.float(1.0), ldist)
        var ldir_x = s.fmul(rlx, inv_ld); var ldir_y = s.fmul(rly, inv_ld); var ldir_z = s.fmul(rlz, inv_ld)

        var vis = emit_rt_shadow_query(
            s, tlas_var,
            wx, wy, wz,
            nx, ny, nz,
            ldir_x, ldir_y, ldir_z,
            s.nmax(s.float(0.05), s.fsub(ldist, s.float(0.22))),
            b_verts=b_verts, b_indices=b_indices, b_instances=b_instances, b_materials=b_materials, bindless_arr=bindless_arr,
        )

        s.begin_if(s.fgt(vis, s.float(0.0)))
        var unshadowed_rgb = emit_eval_single_cluster_light(
            s, b_clusters, ltc_lut, final_light_id,
            wx, wy, wz, nx, ny, nz, vx, vy, vz, ndotv,
            cur_alb_r, cur_alb_g, cur_alb_b,
            f0[0], f0[1], f0[2], f90,
            lut_a, lut_b, cur_rough, cur_metal,
        )
        var eff_w = s.fmul(vis, restir_w)
        s.store(dir_r, s.fma(unshadowed_rgb[0], eff_w, s.load_f(dir_r)))
        s.store(dir_g, s.fma(unshadowed_rgb[1], eff_w, s.load_f(dir_g)))
        s.store(dir_b, s.fma(unshadowed_rgb[2], eff_w, s.load_f(dir_b)))
        s.end_if()
        s.end_if()
        s.end_if()

        s.begin_else()
        var do_hero_sh = s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_RT_SHADOWS)), s.uint(0))
        var om_nv_wet = s.fsub(s.float(1.0), ndotv)
        var retro_gain = s.fma(s.load_f(wet_retro_v), s.fmul(s.float(0.32), s.fmul(om_nv_wet, om_nv_wet)), s.float(1.0))
        var cl_rgb = emit_eval_clustered_and_ltc_lights(
            s, b_clusters, ltc_lut,
            px, py, w_u, h_u, z_lin,
            wx, wy, wz,
            nx, ny, nz,
            vx, vy, vz, ndotv,
            cur_alb_r, cur_alb_g, cur_alb_b,
            f0[0], f0[1], f0[2], f90,
            lut_a, lut_b, cur_rough, cur_metal,
            enable_top2_rt_shadows=True,
            tlas_var=tlas_var,
            do_rt_shadows_cond=do_hero_sh,
            b_verts=b_verts,
            b_indices=b_indices,
            b_instances=b_instances,
            b_materials=b_materials,
            bindless_arr=bindless_arr,
        )
        s.store(dir_r, s.fma(cl_rgb[0], retro_gain, s.load_f(dir_r)))
        s.store(dir_g, s.fma(cl_rgb[1], retro_gain, s.load_f(dir_g)))
        s.store(dir_b, s.fma(cl_rgb[2], retro_gain, s.load_f(dir_b)))
        s.end_if()
    else:
        var om_nv_wet = s.fsub(s.float(1.0), ndotv)
        var retro_gain = s.fma(s.load_f(wet_retro_v), s.fmul(s.float(0.32), s.fmul(om_nv_wet, om_nv_wet)), s.float(1.0))
        var cl_rgb = emit_eval_clustered_and_ltc_lights(
            s, b_clusters, ltc_lut,
            px, py, w_u, h_u, z_lin,
            wx, wy, wz,
            nx, ny, nz,
            vx, vy, vz, ndotv,
            cur_alb_r, cur_alb_g, cur_alb_b,
            f0[0], f0[1], f0[2], f90,
            lut_a, lut_b, cur_rough, cur_metal,
        )
        s.store(dir_r, s.fma(cl_rgb[0], retro_gain, s.load_f(dir_r)))
        s.store(dir_g, s.fma(cl_rgb[1], retro_gain, s.load_f(dir_g)))
        s.store(dir_b, s.fma(cl_rgb[2], retro_gain, s.load_f(dir_b)))
    s.end_if()

    var sh_irr0 = emit_eval_sh9_irradiance(s, b_globals, 72, nx, ny, nz)
    var gi_r = s.fvar(s.select_f(is_furnace, s.float(1.0), s.fmul(sh_irr0[0], ibl_int)))
    var gi_g = s.fvar(s.select_f(is_furnace, s.float(1.0), s.fmul(sh_irr0[1], ibl_int)))
    var gi_b = s.fvar(s.select_f(is_furnace, s.float(1.0), s.fmul(sh_irr0[2], ibl_int)))
    var rt_ao_v = s.fvar(s.float(1.0))
    var diff_ao_v = s.fvar(s.load_f(mat_ao))
    var bent_nx = s.fvar(nx)
    var bent_ny = s.fvar(ny)
    var bent_nz = s.fvar(nz)

    # Flint v12 (#080): Decode `MaterialAsset` SSBO `words[26]` high16 `bent_normal_slot` for baked bent normals
    # and specular cone occlusion (`emit_gtso_spec_occlusion_spv` + `r_dot_bn` + SH9 ambient steering)!
    var bn_slot_ex = s.shr(pre.mat_w26, s.uint(16))
    s.begin_if(s.logical_and(s.logical_not(is_furnace), s.ult(bn_slot_ex, s.uint(UInt32(AAA_MAX_BINDLESS)))))
    var bn_s = s.sample_bindless_grad(bindless_arr, bn_slot_ex, ex_uv, ex_ddx, ex_ddy)
    var btx = s.fma(s.extract_f(bn_s, 0), s.float(2.0), s.float(-1.0))
    var bty = s.fma(s.extract_f(bn_s, 1), s.float(2.0), s.float(-1.0))
    var btz = s.fma(s.extract_f(bn_s, 2), s.float(2.0), s.float(-1.0))
    var bn_len = s.nclamp(s.fsqrt(s.nmax(s.float(1e-5), s.fma(btx, btx, s.fma(bty, bty, s.fmul(btz, btz))))), s.float(0.20), s.float(1.0))
    var bn_w = emit_vec3_normalize(
        s,
        s.fma(wt_u[0], btx, s.fma(wb_u[0], bty, s.fmul(wn_geom[0], btz))),
        s.fma(wt_u[1], btx, s.fma(wb_u[1], bty, s.fmul(wn_geom[1], btz))),
        s.fma(wt_u[2], btx, s.fma(wb_u[2], bty, s.fmul(wn_geom[2], btz))),
    )
    s.store(bent_nx, bn_w[0])
    s.store(bent_ny, bn_w[1])
    s.store(bent_nz, bn_w[2])
    var cone_occ = s.fmul(bn_len, s.nclamp(s.extract_f(bn_s, 3), s.float(0.25), s.float(1.0)))
    s.store(mat_ao, s.fmul(s.load_f(mat_ao), cone_occ))
    s.store(diff_ao_v, s.fmul(s.load_f(diff_ao_v), cone_occ))
    var sh_bn_ex = emit_eval_sh9_irradiance(s, b_globals, 72, bn_w[0], bn_w[1], bn_w[2])
    s.store(gi_r, s.fmul(sh_bn_ex[0], ibl_int))
    s.store(gi_g, s.fmul(sh_bn_ex[1], ibl_int))
    s.store(gi_b, s.fmul(sh_bn_ex[2], ibl_int))
    s.end_if()

    var pix_seed = s.iadd(s.imul(pix_idx_u, s.uint(1973)), s.imul(frame_idx, s.uint(9277)))

    if enable_ray_query:
        var use_neural_gi = s.ine(s.bit_and(r_flags, s.uint(_AAA_FLAG_RESTIR_GI_BIT | _AAA_FLAG_NEURAL_NRC_BIT)), s.uint(0))
        # Flint v20 #010: Read active SOTA GI mode from `b_surfcache[SOTA_GI_BASE + SOTA_CTRL_MODE]` so
        # `SOTA_GI_MODE_PATH` skips both redundant full-res RT GI and the redundant 2-ray RT AO fallback loop
        # (`sota_gi_path_lowres_resolve_shader` already computes multi-bounce path-traced GI + contact AO!).
        var sota_gi_mode = s.load_word(b_surfcache, s.uint(UInt32(SOTA_GI_BASE + SOTA_CTRL_MODE)))
        var is_sota_path_mode = s.ieq(sota_gi_mode, s.uint(UInt32(SOTA_GI_MODE_PATH)))
        var has_rt_gi = s.logical_and(
            s.logical_not(s.logical_or(use_neural_gi, is_sota_path_mode)),
            s.logical_and(
                s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_RT_SURFACE_GI)), s.uint(0)),
                s.ult(s.uint(0), gi_rays_u),
            ),
        )
        s.begin_if(has_rt_gi)
        var miss_r = s.load_f(gi_r)
        var miss_g = s.load_f(gi_g)
        var miss_b = s.load_f(gi_b)
        var miss_pk = s.nmax(miss_r, s.nmax(miss_g, miss_b))
        var low_spp_cap = s.nmax(s.float(0.38), s.fmul(miss_pk, s.float(2.8)))
        var gi_cap = s.select_f(s.uge(gi_rays_u, s.uint(32)), s.float(4.0), low_spp_cap)
        var acc_gr = s.fvar(s.float(0.0))
        var acc_gg = s.fvar(s.float(0.0))
        var acc_gb = s.fvar(s.float(0.0))
        var acc_ao = s.fvar(s.float(0.0))
        var acc_bnx = s.fvar(s.float(0.0))
        var acc_bny = s.fvar(s.float(0.0))
        var acc_bnz = s.fvar(s.float(0.0))
        var ro_x = s.fma(nx, s.float(0.006), wx)
        var ro_y = s.fma(ny, s.float(0.006), wy)
        var ro_z = s.fma(nz, s.float(0.006), wz)
        var rk = s.uvar(s.uint(0))
        var inv_n = s.fdiv(s.float(1.0), s.float_from_uint(gi_rays_u))

        s.begin_loop()
        var k_cur = s.load_u(rk)
        s.break_if(s.uge(k_cur, gi_rays_u))
        var h_a = emit_pcg_hash_f01(s, s.iadd(pix_seed, s.imul(k_cur, s.uint(26699))))
        var h_b = emit_pcg_hash_f01(s, h_a[0])
        var strat_u1 = s.fract(s.fadd(s.fmul(s.fadd(s.float_from_uint(k_cur), s.float(0.5)), inv_n), h_a[1]))
        var strat_u2 = s.fract(s.fadd(s.fmul(s.float_from_uint(k_cur), s.float(0.6180339887)), h_b[1]))
        var gdir = emit_cosine_hemisphere_dir(s, nx, ny, nz, strat_u1, strat_u2)
        var sc_hit = emit_rt_surface_cache_ray(
            s, tlas_var, b_surfcache, ro_x, ro_y, ro_z, gdir[0], gdir[1], gdir[2],
            s.float(0.004), s.float(200.0), miss_r, miss_g, miss_b,
            b_instances=b_instances,
            b_materials=b_materials,
            b_verts=b_verts,
            b_indices=b_indices,
            bindless_arr=bindless_arr,
        )
        var hit_pk = s.nmax(sc_hit[0], s.nmax(sc_hit[1], sc_hit[2]))
        var gi_cw = s.fdiv(gi_cap, s.nmax(gi_cap, hit_pk))
        s.store(acc_gr, s.fma(sc_hit[0], gi_cw, s.load_f(acc_gr)))
        s.store(acc_gg, s.fma(sc_hit[1], gi_cw, s.load_f(acc_gg)))
        s.store(acc_gb, s.fma(sc_hit[2], gi_cw, s.load_f(acc_gb)))

        var is_h = s.ine(sc_hit[3], s.uint(0))
        var occ_t = s.select_f(is_h, s.nclamp(s.fsub(s.float(1.0), s.fmul(sc_hit[4], s.float(1.0 / 1.8))), s.float(0.0), s.float(1.0)), s.float(0.0))
        var ray_ao = s.fsub(s.float(1.0), s.fmul(occ_t, occ_t))
        s.store(acc_ao, s.fadd(s.load_f(acc_ao), ray_ao))
        var bn_w = s.select_f(is_h, s.nclamp(s.fmul(sc_hit[4], s.float(1.0 / 18.0)), s.float(0.0), s.float(1.0)), s.float(1.0))
        s.store(acc_bnx, s.fma(gdir[0], bn_w, s.load_f(acc_bnx)))
        s.store(acc_bny, s.fma(gdir[1], bn_w, s.load_f(acc_bny)))
        s.store(acc_bnz, s.fma(gdir[2], bn_w, s.load_f(acc_bnz)))

        s.store(rk, s.iadd(k_cur, s.uint(1)))
        s.end_loop()

        s.store(gi_r, s.fmul(s.load_f(acc_gr), inv_n))
        s.store(gi_g, s.fmul(s.load_f(acc_gg), inv_n))
        s.store(gi_b, s.fmul(s.load_f(acc_gb), inv_n))
        var rtao_res = s.select_f(is_furnace, s.float(1.0), s.fmul(s.load_f(acc_ao), inv_n))
        s.store(rt_ao_v, rtao_res)
        s.store(diff_ao_v, s.select_f(is_furnace, s.float(1.0), s.fmul(s.load_f(mat_ao), s.fma(rtao_res, s.float(0.75), s.float(0.25)))))
        var bn_l2 = emit_vec3_dot(s, s.load_f(acc_bnx), s.load_f(acc_bny), s.load_f(acc_bnz), s.load_f(acc_bnx), s.load_f(acc_bny), s.load_f(acc_bnz))
        s.begin_if(s.fgt(bn_l2, s.float(1e-4)))
        var bn_u = emit_vec3_normalize(s, s.load_f(acc_bnx), s.load_f(acc_bny), s.load_f(acc_bnz))
        s.store(bent_nx, bn_u[0]); s.store(bent_ny, bn_u[1]); s.store(bent_nz, bn_u[2])
        s.end_if()

        s.begin_else()
        var rt_any = s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_RT_SHADOWS | AAA_FLAG_RT_REFLECTIONS)), s.uint(0))
        s.begin_if(s.logical_and(s.logical_not(s.logical_or(is_furnace, is_sota_path_mode)), rt_any))
        var ro2_x = s.fma(nx, s.float(0.008), wx)
        var ro2_y = s.fma(ny, s.float(0.008), wy)
        var ro2_z = s.fma(nz, s.float(0.008), wz)
        var sum_ao2 = s.fvar(s.float(0.0))
        var bn2_x = s.fvar(s.fmul(nx, s.float(0.30)))
        var bn2_y = s.fvar(s.fmul(ny, s.float(0.30)))
        var bn2_z = s.fvar(s.fmul(nz, s.float(0.30)))
        for ao_k in range(2):
            var ha2 = emit_pcg_hash_f01(s, s.iadd(pix_seed, s.uint(UInt32(ao_k * 31337 + 71))))
            var hb2 = emit_pcg_hash_f01(s, ha2[0])
            var u1_a = s.fract(s.fadd(s.float(Float32(ao_k) * Float32(0.5) + Float32(0.25)), ha2[1]))
            var adir = emit_cosine_hemisphere_dir(s, nx, ny, nz, u1_a, hb2[1])
            var rq_ao = s.ray_query_var()
            s.ray_query_init(
                rq_ao, tlas_var, s.uint(RAY_FLAG_OPAQUE_KHR), s.uint(0xFF),
                s.vec3(ro2_x, ro2_y, ro2_z), s.float(0.005),
                s.vec3(adir[0], adir[1], adir[2]), s.float(6.0),
            )
            s.begin_loop()
            var cont_ao = s.ray_query_proceed(rq_ao)
            s.break_if(s.logical_not(cont_ao))
            s.end_loop()
            var hk_ao = s.ray_query_committed_type(rq_ao)
            var ht_ao = s.select_f(s.ieq(hk_ao, s.uint(0)), s.float(6.0), s.ray_query_committed_t(rq_ao))
            var occ2 = s.nclamp(s.fsub(s.float(1.0), s.fmul(ht_ao, s.float(1.0 / 1.8))), s.float(0.0), s.float(1.0))
            s.store(sum_ao2, s.fadd(s.load_f(sum_ao2), s.fsub(s.float(1.0), s.fmul(occ2, occ2))))
            var bw2 = s.nclamp(s.fmul(ht_ao, s.float(1.0 / 6.0)), s.float(0.0), s.float(1.0))
            s.store(bn2_x, s.fma(adir[0], bw2, s.load_f(bn2_x)))
            s.store(bn2_y, s.fma(adir[1], bw2, s.load_f(bn2_y)))
            s.store(bn2_z, s.fma(adir[2], bw2, s.load_f(bn2_z)))

        var v_ao2 = s.fmul(s.load_f(sum_ao2), s.float(0.5))
        s.store(rt_ao_v, v_ao2)
        s.store(diff_ao_v, s.fmul(s.load_f(mat_ao), v_ao2))
        var bn2_u = emit_vec3_normalize(s, s.load_f(bn2_x), s.load_f(bn2_y), s.load_f(bn2_z))
        s.store(bent_nx, bn2_u[0]); s.store(bent_ny, bn2_u[1]); s.store(bent_nz, bn2_u[2])
        var sh_bent = emit_eval_sh9_irradiance(s, b_globals, 72, bn2_u[0], bn2_u[1], bn2_u[2])
        s.store(gi_r, s.fmul(sh_bent[0], ibl_int))
        s.store(gi_g, s.fmul(sh_bent[1], ibl_int))
        s.store(gi_b, s.fmul(sh_bent[2], ibl_int))
        s.end_if()
        s.end_if()

    var spec_ao = s.select_f(is_furnace, s.float(1.0), s.fmul(s.load_f(mat_ao), s.load_f(rt_ao_v)))
    var gtso_sub = emit_gtso_spec_occlusion_spv(s, ndotv, spec_ao, cur_rough)

    var two_nv = s.fmul(s.float(2.0), emit_vec3_dot(s, nx, ny, nz, vx, vy, vz))
    var rx = s.fsub(s.fmul(nx, two_nv), vx)
    var ry = s.fsub(s.fmul(ny, two_nv), vy)
    var rz = s.fsub(s.fmul(nz, two_nv), vz)

    var bnx = s.load_f(bent_nx); var bny = s.load_f(bent_ny); var bnz = s.load_f(bent_nz)
    var r_dot_bn = s.nclamp(emit_vec3_dot(s, rx, ry, rz, bnx, bny, bnz), s.float(0.0), s.float(1.0))
    var overpass_guard = s.select_f(is_furnace, s.float(1.0), s.fma(s.fsub(s.float(1.0), spec_ao), s.fma(r_dot_bn, s.float(0.75), s.float(0.25)), spec_ao))
    var env_occ_sub = s.fmul(gtso_sub, s.nmin(s.float(1.0), s.fadd(overpass_guard, s.fmul(cur_rough, s.float(0.35)))))

    var spec_mip = s.fmul(cur_rough, max_env_mip)
    var env_sp = s.sample_cube_lod(env_cube, s.vec3(rx, ry, rz), spec_mip)
    var refl_r = s.fvar(s.select_f(is_furnace, s.float(1.0), s.fmul(s.extract_f(env_sp, 0), s.fmul(ibl_int, env_occ_sub))))
    var refl_g = s.fvar(s.select_f(is_furnace, s.float(1.0), s.fmul(s.extract_f(env_sp, 1), s.fmul(ibl_int, env_occ_sub))))
    var refl_b = s.fvar(s.select_f(is_furnace, s.float(1.0), s.fmul(s.extract_f(env_sp, 2), s.fmul(ibl_int, env_occ_sub))))
    # Parallax Box-Projected Local Reflection Probes (up to 16 active local probes blended smoothly over global sky IBL)
    if enable_probes:
        emit_eval_local_reflection_probes_spv(
            s,
            b_globals,
            env_cube,
            bindless_arr,
            AAA_MAX_BINDLESS,
            wx,
            wy,
            wz,
            rx,
            ry,
            rz,
            spec_mip,
            ibl_int,
            env_occ_sub,
            is_furnace,
            refl_r,
            refl_g,
            refl_b,
        )

    var ccoat_env_r = s.uint(0)
    var ccoat_env_g = s.uint(0)
    var ccoat_env_b = s.uint(0)
    var eff_rt_rough = cur_rough
    if emit_clearcoat:
        var gtso_cc = emit_gtso_spec_occlusion_spv(s, ndotv, spec_ao, ccoat_r)
        var env_occ_cc = s.fmul(gtso_cc, overpass_guard)
        var cc_mip = s.fmul(ccoat_r, max_env_mip)
        var env_cc = s.sample_cube_lod(env_cube, s.vec3(rx, ry, rz), cc_mip)
        ccoat_env_r = s.fvar(s.select_f(is_furnace, s.float(1.0), s.fmul(s.extract_f(env_cc, 0), s.fmul(ibl_int, env_occ_cc))))
        ccoat_env_g = s.fvar(s.select_f(is_furnace, s.float(1.0), s.fmul(s.extract_f(env_cc, 1), s.fmul(ibl_int, env_occ_cc))))
        ccoat_env_b = s.fvar(s.select_f(is_furnace, s.float(1.0), s.fmul(s.extract_f(env_cc, 2), s.fmul(ibl_int, env_occ_cc))))

        var ccoat_eff_r = s.fma(s.fsub(ccoat_r, s.float(1.0)), ccoat, s.float(1.0))
        eff_rt_rough = s.nmin(cur_rough, ccoat_eff_r)
    var spec_hit_t = s.fvar(s.float(32768.0))

    if enable_ray_query:
        s.begin_if(s.logical_and(s.ine(s.bit_and(r_flags, s.uint(AAA_FLAG_RT_REFLECTIONS)), s.uint(0)), s.flt(eff_rt_rough, s.float(0.58))))
        var g_fnx = s.fmul(wn_geom[0], flip_n)
        var g_fny = s.fmul(wn_geom[1], flip_n)
        var g_fnz = s.fmul(wn_geom[2], flip_n)
        var n_relax = s.nclamp(s.fdiv(s.fsub(eff_rt_rough, s.float(0.04)), s.float(0.54)), s.float(0.0), s.float(0.75))
        var om_nr = s.fsub(s.float(1.0), n_relax)
        var r_nrm = emit_vec3_normalize(
            s,
            s.fma(g_fnx, n_relax, s.fmul(nx, om_nr)),
            s.fma(g_fny, n_relax, s.fmul(ny, om_nr)),
            s.fma(g_fnz, n_relax, s.fmul(nz, om_nr)),
        )

        var f_px = s.float_from_uint(px)
        var f_py = s.float_from_uint(py)
        var f_fr = s.float_from_uint(s.bit_and(frame_idx, s.uint(63)))
        var ign = s.fract(s.fmul(s.float(52.9829189), s.fract(s.fma(f_px, s.float(0.06711056), s.fmul(f_py, s.float(0.00583715))))))
        var u1_v = s.fract(s.fma(f_fr, s.float(0.754877666), ign))
        var h_vn = emit_pcg_hash_f01(s, s.iadd(pix_seed, s.uint(54321)))
        var u2_v = s.fract(s.fma(f_fr, s.float(0.569840291), h_vn[1]))
        var use_vndf = s.logical_and(demod_spec, s.logical_not(is_furnace))
        var r_dir = emit_heitz_bounded_vndf_dir(
            s,
            r_nrm[0], r_nrm[1], r_nrm[2],
            g_fnx, g_fny, g_fnz,
            vx, vy, vz,
            eff_rt_rough, u1_v, u2_v, use_vndf,
        )

        var ro_rx = s.fma(g_fnx, s.float(0.006), wx)
        var ro_ry = s.fma(g_fny, s.float(0.006), wy)
        var ro_rz = s.fma(g_fnz, s.float(0.006), wz)
        var alpha_rt = s.fmul(eff_rt_rough, eff_rt_rough)
        var rt_ref = emit_rt_textured_hit_shade(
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
            ro_rx, ro_ry, ro_rz,
            r_dir[0], r_dir[1], r_dir[2],
            s.float(0.004), s.float(260.0),
            cam_dist, alpha_rt,
            s.load_f(refl_r), s.load_f(refl_g), s.load_f(refl_b),
        )
        var hit_ok = s.ine(rt_ref[3], s.uint(0))
        s.store(spec_hit_t, s.select_f(hit_ok, rt_ref[4], s.float(32768.0)))

        s.begin_if(hit_ok)
        var cone_r = s.fmul(alpha_rt, rt_ref[4])
        var ref_pk = s.nmax(rt_ref[0], s.nmax(rt_ref[1], rt_ref[2]))
        var gloss_cap = s.select_f(
            s.fgt(eff_rt_rough, s.float(0.075)),
            s.nmax(s.float(3.5), s.fdiv(s.float(28.0), s.fma(cone_r, s.float(4.0), s.float(1.0)))),
            s.float(64.0),
        )
        var ref_cw = s.fdiv(gloss_cap, s.nmax(gloss_cap, ref_pk))
        var hr_c = s.fmul(rt_ref[0], ref_cw)
        var hg_c = s.fmul(rt_ref[1], ref_cw)
        var hb_c = s.fmul(rt_ref[2], ref_cw)

        var sub_cone = s.fmul(s.fmul(cur_rough, cur_rough), rt_ref[4])
        var sub_atten = s.select_f(demod_spec, s.float(1.0), s.fdiv(s.float(1.0), s.fma(sub_cone, s.float(1.4), s.float(1.0))))
        var sub_fade = s.nclamp(s.fdiv(s.fsub(s.float(0.58), cur_rough), s.float(0.24)), s.float(0.0), s.float(1.0))
        var sub_bw = s.fmul(sub_fade, sub_atten)
        var om_sbw = s.fsub(s.float(1.0), sub_bw)
        s.store(refl_r, s.fma(hr_c, sub_bw, s.fmul(s.load_f(refl_r), om_sbw)))
        s.store(refl_g, s.fma(hg_c, sub_bw, s.fmul(s.load_f(refl_g), om_sbw)))
        s.store(refl_b, s.fma(hb_c, sub_bw, s.fmul(s.load_f(refl_b), om_sbw)))

        if emit_clearcoat:
            s.begin_if(s.fgt(ccoat, s.float(0.001)))
            var cc_fade = s.nclamp(s.fdiv(s.fsub(s.float(0.58), ccoat_r), s.float(0.24)), s.float(0.0), s.float(1.0))
            var om_ccw = s.fsub(s.float(1.0), cc_fade)
            s.store(ccoat_env_r, s.fma(hr_c, cc_fade, s.fmul(s.load_f(ccoat_env_r), om_ccw)))
            s.store(ccoat_env_g, s.fma(hg_c, cc_fade, s.fmul(s.load_f(ccoat_env_g), om_ccw)))
            s.store(ccoat_env_b, s.fma(hb_c, cc_fade, s.fmul(s.load_f(ccoat_env_b), om_ccw)))
            s.end_if()
        s.end_if()
        s.end_if()

    var e_ss = s.nclamp(s.fadd(lut_a, lut_b), s.float(0.02), s.float(1.0))
    var om_ess = s.fsub(s.float(1.0), e_ss)

    var fss_r = s.fma(f0[0], lut_a, s.fmul(f90, lut_b))
    var fss_g = s.fma(f0[1], lut_a, s.fmul(f90, lut_b))
    var fss_b = s.fma(f0[2], lut_a, s.fmul(f90, lut_b))

    var inv21 = s.float(1.0 / 21.0)
    var favg_r = s.fma(s.fsub(f90, f0[0]), inv21, f0[0])
    var favg_g = s.fma(s.fsub(f90, f0[1]), inv21, f0[1])
    var favg_b = s.fma(s.fsub(f90, f0[2]), inv21, f0[2])

    var spec_tot_r = s.fma(s.fdiv(s.fmul(fss_r, favg_r), s.nmax(s.float(1e-4), s.fsub(s.float(1.0), s.fmul(favg_r, om_ess)))), om_ess, fss_r)
    var spec_tot_g = s.fma(s.fdiv(s.fmul(fss_g, favg_g), s.nmax(s.float(1e-4), s.fsub(s.float(1.0), s.fmul(favg_g, om_ess)))), om_ess, fss_g)
    var spec_tot_b = s.fma(s.fdiv(s.fmul(fss_b, favg_b), s.nmax(s.float(1e-4), s.fsub(s.float(1.0), s.fmul(favg_b, om_ess)))), om_ess, fss_b)

    var kd_gi_r = s.fmul(one_m_met, s.nmax(s.float(0.0), s.fsub(s.float(1.0), spec_tot_r)))
    var kd_gi_g = s.fmul(one_m_met, s.nmax(s.float(0.0), s.fsub(s.float(1.0), spec_tot_g)))
    var kd_gi_b = s.fmul(one_m_met, s.nmax(s.float(0.0), s.fsub(s.float(1.0), spec_tot_b)))

    var raw_dao = s.select_f(is_furnace, s.float(1.0), s.load_f(diff_ao_v))
    var mb_ao = emit_jimenez_multibounce_ao_spv(s, raw_dao, cur_alb_r, cur_alb_g, cur_alb_b)

    var r_coat = s.fmul(ccoat, s.fadd(s.fmul(s.float(0.04), cc_a), cc_b)) if emit_clearcoat else s.float(0.0)
    var om_rc = s.fsub(s.float(1.0), r_coat) if emit_clearcoat else s.float(1.0)

    var spec_out_r = (
        s.fma(r_coat, s.load_f(ccoat_env_r), s.fmul(om_rc, s.fmul(spec_tot_r, s.load_f(refl_r))))
        if emit_clearcoat
        else (_emit_f16_mul(s, spec_tot_r, s.load_f(refl_r)) if enable_float16 else s.fmul(spec_tot_r, s.load_f(refl_r)))
    )
    var spec_out_g = (
        s.fma(r_coat, s.load_f(ccoat_env_g), s.fmul(om_rc, s.fmul(spec_tot_g, s.load_f(refl_g))))
        if emit_clearcoat
        else (_emit_f16_mul(s, spec_tot_g, s.load_f(refl_g)) if enable_float16 else s.fmul(spec_tot_g, s.load_f(refl_g)))
    )
    var spec_out_b = (
        s.fma(r_coat, s.load_f(ccoat_env_b), s.fmul(om_rc, s.fmul(spec_tot_b, s.load_f(refl_b))))
        if emit_clearcoat
        else (_emit_f16_mul(s, spec_tot_b, s.load_f(refl_b)) if enable_float16 else s.fmul(spec_tot_b, s.load_f(refl_b)))
    )

    var mod_r_v = s.fvar(s.nmax(s.float(1e-4), s.fma(om_rc, spec_tot_r, r_coat) if emit_clearcoat else spec_tot_r))
    var mod_g_v = s.fvar(s.nmax(s.float(1e-4), s.fma(om_rc, spec_tot_g, r_coat) if emit_clearcoat else spec_tot_g))
    var mod_b_v = s.fvar(s.nmax(s.float(1e-4), s.fma(om_rc, spec_tot_b, r_coat) if emit_clearcoat else spec_tot_b))
    var demod_sr = s.fdiv(spec_out_r, s.load_f(mod_r_v))
    var demod_sg = s.fdiv(spec_out_g, s.load_f(mod_g_v))
    var demod_sb = s.fdiv(spec_out_b, s.load_f(mod_b_v))

    var non_spec_r = s.fmul(om_rc, s.fadd(s.load_f(dir_r), em_r)) if emit_clearcoat else s.fadd(s.load_f(dir_r), em_r)
    var non_spec_g = s.fmul(om_rc, s.fadd(s.load_f(dir_g), em_g)) if emit_clearcoat else s.fadd(s.load_f(dir_g), em_g)
    var non_spec_b = s.fmul(om_rc, s.fadd(s.load_f(dir_b), em_b)) if emit_clearcoat else s.fadd(s.load_f(dir_b), em_b)

    var crisp_r = s.fvar(s.select_f(demod_spec, non_spec_r, s.fadd(non_spec_r, spec_out_r)))
    var crisp_g = s.fvar(s.select_f(demod_spec, non_spec_g, s.fadd(non_spec_g, spec_out_g)))
    var crisp_b = s.fvar(s.select_f(demod_spec, non_spec_b, s.fadd(non_spec_b, spec_out_b)))

    var dw_r = s.fvar(s.fmul(s.fmul(kd_gi_r, cur_alb_r), s.fmul(om_rc, mb_ao[0]) if emit_clearcoat else mb_ao[0]))
    var dw_g = s.fvar(s.fmul(s.fmul(kd_gi_g, cur_alb_g), s.fmul(om_rc, mb_ao[1]) if emit_clearcoat else mb_ao[1]))
    var dw_b = s.fvar(s.fmul(s.fmul(kd_gi_b, cur_alb_b), s.fmul(om_rc, mb_ao[2]) if emit_clearcoat else mb_ao[2]))
    # Aerial perspective is applied single-path by `SotaAtmosphere` (`sota_atmo_record_apply`).

    s.begin_if(demod_spec)
    var pk0 = s.pack_f16x2(demod_sr, demod_sg)
    var pk1 = s.pack_f16x2(demod_sb, eff_rt_rough)
    var pk2 = s.pack_f16x2(s.load_f(mod_r_v), s.load_f(mod_g_v))
    var pk3 = s.pack_f16x2(s.load_f(mod_b_v), s.nmin(s.load_f(spec_hit_t), s.float(32768.0)))
    s.store_word(b_hist, spec_pix_base, pk0)
    s.store_word(b_hist, s.iadd(spec_pix_base, s.uint(1)), pk1)
    s.store_word(b_hist, s.iadd(spec_pix_base, s.uint(2)), pk2)
    s.store_word(b_hist, s.iadd(spec_pix_base, s.uint(3)), pk3)
    s.end_if()

    var c_fin_r = s.load_f(crisp_r)
    var c_fin_g = s.load_f(crisp_g)
    var c_fin_b = s.load_f(crisp_b)
    var d_fin_r = s.load_f(dw_r)
    var d_fin_g = s.load_f(dw_g)
    var d_fin_b = s.load_f(dw_b)
    var g_fin_r = s.load_f(gi_r)
    var g_fin_g = s.load_f(gi_g)
    var g_fin_b = s.load_f(gi_b)

    # Eliminate duplicate 59 MB `b_post[+6..+7]` RMW write when `demod_gi == False` (`b_hdr[+4..+5]` receives `vel_u, vel_v`!)
    s.begin_if(demod_gi)
    s.store_float(b_post, post_pix_base, c_fin_r)
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(1)), c_fin_g)
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(2)), c_fin_b)
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(3)), d_fin_r)
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(4)), d_fin_g)
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(5)), d_fin_b)
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(6)), vel_u)
    s.store_float(b_post, s.iadd(post_pix_base, s.uint(7)), vel_v)
    s.end_if()

    var hdr_out_r = s.select_f(
        demod_gi, g_fin_r, _emit_f16_fma(s, d_fin_r, g_fin_r, c_fin_r) if enable_float16 else s.fma(d_fin_r, g_fin_r, c_fin_r)
    )
    var hdr_out_g = s.select_f(
        demod_gi, g_fin_g, _emit_f16_fma(s, d_fin_g, g_fin_g, c_fin_g) if enable_float16 else s.fma(d_fin_g, g_fin_g, c_fin_g)
    )
    var hdr_out_b = s.select_f(
        demod_gi, g_fin_b, _emit_f16_fma(s, d_fin_b, g_fin_b, c_fin_b) if enable_float16 else s.fma(d_fin_b, g_fin_b, c_fin_b)
    )

    var oct_n = emit_oct_encode_normal_spv(s, nx, ny, nz)
    s.store_float(b_hdr, out_pix_base, hdr_out_r)
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(1)), hdr_out_g)
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(2)), hdr_out_b)
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(3)), z_lin)
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(4)), vel_u)
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(5)), vel_v)
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(6)), oct_n[0])
    s.store_float(b_hdr, s.iadd(out_pix_base, s.uint(7)), oct_n[1])
    if is_all:
        s.end_if()


def aaa_visbuffer_tile_classify_shader() -> List[UInt32]:
    """8x8 LDS-reduced VisBuffer Material-ID Tile Classifier (`BIND_AAA_POST_SCRATCH`, Flint v13 #015).
    Identical ABI to `aaa_tile_classify_shader`, plus skips reserved impostor sentinel pixels
    (`(vis0 & 0x3FFFFF) == AAA_IMPOSTOR_VIS_ML_P1`) so impostor-only tiles emit zero shade workgroups.
    Push[0]=render_w, Push[1]=render_h, Push[2]=n_mats, Push[7]=tile_base, Push[8]=num_tiles.
    """
    var s = AaaSpirvModule(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=AAA_PUSH_WORDS,
        enable_bindless=False,
        enable_ray_query=False,
        enable_subgroups=True,
    )
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    _shade_mark_readonly_ssbo(s, b_materials)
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
    var vis_ml_p1 = s.bit_and(vis0, s.uint(0x3FFFFF))
    var is_impostor = s.ieq(vis_ml_p1, s.uint(AAA_IMPOSTOR_VIS_ML_P1))
    s.begin_if(s.logical_not(is_impostor))
    var mat_id = s.shr(vis1, s.uint(16))
    var cls_surf = emit_classify_material_spv(s, b_materials, mat_id, n_mats)
    var cls = s.select_u(s.ieq(vis0, s.uint(0)), s.uint(UInt32(AAA_SHADE_CLASS_SKY)), cls_surf)
    s.store(my_mask, s.shl(s.uint(1), cls))
    s.end_if()
    s.end_if()

    # Subgroup `OpGroupNonUniformBitwiseOr` reduction: collapses 6-step 7-barrier LDS tree -> 1 barrier!
    # Every subgroup size >= 8 (Wave8/16/32/64) contains a lane with `(lid & 7) == 0`.
    var sg_mask = s.subgroup_bitwise_or(s.load_u(my_mask))
    var lds_mask = s.workgroup_array_u32(8)
    s.begin_if(s.ieq(s.bit_and(lid, s.uint(7)), s.uint(0)))
    s.store_workgroup_u32(lds_mask[0], lds_mask[1], s.shr(lid, s.uint(3)), sg_mask)
    s.end_if()
    s.workgroup_barrier()

    var tile_mask = s.load_workgroup_u32(lds_mask[0], lds_mask[1], s.uint(0))
    for sg_slot in range(1, 8):
        tile_mask = s.bit_or(tile_mask, s.load_workgroup_u32(lds_mask[0], lds_mask[1], s.uint(UInt32(sg_slot))))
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
