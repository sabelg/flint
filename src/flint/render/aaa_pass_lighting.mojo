"""Modular GI Surface-Cache, Volumetric Froxel, RT Sun Shadow, SVGF & Specular ReBLUR Passes (`aaa_pass_lighting.mojo`).

Extracted from `FlintAaaVulkanRenderer.render_frame()` to shrink `aaa_renderer.mojo`,
eliminate per-frame push-constant heap allocations (`zero_push_scratch`), and lift
GI Surface-Cache dispatch to handle up to `AAA_SURFCACHE_MAX_INSTANCES` (4,096) instances
and `AAA_SURFCACHE_MAX_MESH_TRIS` (65,536) triangles/hero mesh without wasting workgroups!
"""
from std.memory import bitcast
from flint.core.math import Vec3
from flint.platform.vulkan import (
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    GpuBuffer,
    PIPELINE_BOTTOM,
    PIPELINE_COMPUTE,
    PIPELINE_TOP,
    PIPELINE_TRANSFER,
    VulkanGpu,
)
from flint.render.spirv import MODEL_GL_COMPUTE
from flint.render.aaa_bsdf import AAA_MATERIAL_WORDS
from flint.render.aaa_visbuffer import (
    AAA_INSTANCE_WORDS,
    AAA_PUSH_WORDS,
    AaaSpirvModule,
    BIND_AAA_INDICES,
    BIND_AAA_INSTANCES,
    BIND_AAA_MATERIALS,
    BIND_AAA_SURFCACHE,
    BIND_AAA_VERTICES,
    emit_mat4_mul_dir,
    emit_mat4_mul_point,
    emit_vec3_normalize,
)
from flint.render.sota_gi_core import (
    SOTA_CTRL_CUR_BANK,
    SOTA_CTRL_FLAGS,
    SOTA_FLAG_WRC_FEEDS_SURFCACHE,
    SOTA_GI_BASE,
    SOTA_GI_CTRL_WORDS,
    SOTA_GI_PROBE_WORDS,
    emit_sota_wrc_irradiance,
    sota_gi_bank_offset,
)
from flint.render.sota_gi_world_cache import SotaGiSettings
from flint.render.aaa_froxel_volumetrics import (
    AAA_FROXEL_X,
    AAA_FROXEL_Y,
    AAA_FROXEL_Z,
)
from flint.render.aaa_pass_staging import (
    AAA_SURFCACHE_SMALL_TRI_BUCKET,
    zero_push_scratch,
)
from flint.render.aaa_rt_shadow import (
    rt_shadow_filtered_offset,
    rt_shadow_raw_offset,
)
from flint.render.aaa_spec_reblur import (
    spec_reblur_hist_ping_offset,
    spec_reblur_hist_pong_offset,
    spec_reblur_scratch_offset,
)
from flint.render.aaa_clustered_lights import (
    RESTIR_DI_INITIAL_CANDIDATES,
    restir_di_reservoir_ping_offset,
    restir_di_reservoir_pong_offset,
)
from flint.render.aaa_gi_svgf import (
    AAA_FLAG_NEURAL_NRC,
    AAA_FLAG_RESTIR_DI,
    AAA_FLAG_RESTIR_GI,
    restir_gi_reservoir_ping_offset,
    restir_gi_reservoir_pong_offset,
)


def record_surface_cache_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_surfcache: Int,
    pipe_layout: Int,
    desc_set: Int,
    sc_inst_count: Int,
    sc_tri_counts: List[Int],
    gi_bounces: Int,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    wrc_active: Bool = False,
):
    """Records Lumen-style Direct + Multi-Bounce Mesh Surface Cache update (`BIND_AAA_SURFCACHE`).
    Dispatches small-to-medium instances (`<= AAA_SURFCACHE_SMALL_TRI_BUCKET`) in one tight grid,
    then dispatches remaining triangles of hero meshes (`> 2,048` tris, up to `65,536` tris) per
    instance via `push[3] = tri_offset` so hero meshes never inflate workgroup counts for small props!
    When `wrc_active=True`, runs 1 direct bounce so `record_wrc_probe_update_pass` +
    `aaa_surfcache_wrc_bounce_cur_bank_shader` (`SOTA_CTRL_CUR_BANK`) supply multi-bounce GI without double-counting."""
    if pipe_surfcache == 0 or sc_inst_count <= 0:
        return
    var q_sc = next_q
    if use_prof and q_sc + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_sc, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("LumenSurfaceCache"), q_sc))

    var max_base_tri = 0
    var has_hero_tris = False
    var sc_len = min(sc_inst_count, len(sc_tri_counts))
    for s_i in range(sc_len):
        var tc = sc_tri_counts[s_i]
        if tc <= 0:
            continue
        var base_tc = min(tc, AAA_SURFCACHE_SMALL_TRI_BUCKET)
        if base_tc > max_base_tri:
            max_base_tri = base_tc
        if tc > AAA_SURFCACHE_SMALL_TRI_BUCKET:
            has_hero_tris = True

    if max_base_tri > 0:
        var n_bounces = 1 if wrc_active else max(1, min(2, gi_bounces))
        for bounce in range(n_bounces):
            # 1. Unified base pass across all active instances covering triangles `[0 .. max_base_tri - 1]`
            zero_push_scratch(push_scratch)
            push_scratch[0] = UInt32(sc_len)
            push_scratch[1] = UInt32(bounce)
            push_scratch[2] = UInt32(0)
            push_scratch[3] = UInt32(0)
            vk.dispatch_aaa(
                cur_slot,
                pipe_surfcache,
                pipe_layout,
                desc_set,
                push_scratch,
                (sc_len + 3) // 4,
                (max_base_tri + 15) // 16,
            )

            # 2. Dedicated zero-waste tail pass for hero meshes exceeding `AAA_SURFCACHE_SMALL_TRI_BUCKET`
            if has_hero_tris:
                for s_i in range(sc_len):
                    var tc = sc_tri_counts[s_i]
                    if tc <= AAA_SURFCACHE_SMALL_TRI_BUCKET:
                        continue
                    var tri_off = AAA_SURFCACHE_SMALL_TRI_BUCKET
                    while tri_off < tc:
                        var chunk = min(tc - tri_off, 65536)
                        zero_push_scratch(push_scratch)
                        push_scratch[0] = UInt32(s_i + 1)
                        push_scratch[1] = UInt32(bounce)
                        push_scratch[2] = UInt32(s_i)
                        push_scratch[3] = UInt32(tri_off)
                        vk.dispatch_aaa(
                            cur_slot,
                            pipe_surfcache,
                            pipe_layout,
                            desc_set,
                            push_scratch,
                            1,
                            (chunk + 15) // 16,
                        )
                        tri_off += chunk

            vk.memory_barrier2(
                cur_slot,
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_WRITE),
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
            )

    if use_prof and q_sc + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_sc + 1, PIPELINE_BOTTOM)


def record_froxel_volumetrics_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_froxel_inject: Int,
    pipe_froxel_prefix: Int,
    pipe_layout: Int,
    desc_set: Int,
    frox_in: Int,
    frox_out: Int,
    frox_prefix: Int,
    eff_frox_fr: Int,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records `160 x 90 x 64` Temporal Froxel Volumetric Scattering Injection + Prefix Integration."""
    var q_fi = next_q
    if use_prof and q_fi + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_fi, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("FroxelInjectAndReproject"), q_fi))

    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(frox_in)
    push_scratch[1] = UInt32(frox_out)
    push_scratch[2] = UInt32(eff_frox_fr)
    vk.dispatch_aaa(
        cur_slot,
        pipe_froxel_inject,
        pipe_layout,
        desc_set,
        push_scratch,
        (AAA_FROXEL_X + 7) // 8,
        (AAA_FROXEL_Y + 3) // 4,
        AAA_FROXEL_Z,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )

    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(frox_out)
    push_scratch[1] = UInt32(frox_prefix)
    vk.dispatch_aaa(
        cur_slot,
        pipe_froxel_prefix,
        pipe_layout,
        desc_set,
        push_scratch,
        (AAA_FROXEL_X + 7) // 8,
        (AAA_FROXEL_Y + 3) // 4,
        1,
    )
    if use_prof and q_fi + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_fi + 1, PIPELINE_BOTTOM)
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )


def record_rt_sun_shadow_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_trace: Int,
    pipe_filter: Int,
    pipe_layout: Int,
    desc_set: Int,
    render_w: Int,
    render_h: Int,
    max_pix: Int,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
) -> Int:
    """Records area-sun RT shadow trace + penumbra-sized edge-stopped denoise. Returns filtered offset."""
    var q_rs = next_q
    if use_prof and q_rs + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_rs, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("RtSoftSunShadows"), q_rs))
    var rt_sun_flt_off = rt_shadow_filtered_offset(max_pix)
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(rt_shadow_raw_offset(max_pix))
    push_scratch[3] = UInt32(rt_sun_flt_off)
    vk.dispatch_aaa(
        cur_slot,
        pipe_trace,
        pipe_layout,
        desc_set,
        push_scratch,
        (render_w + 7) // 8,
        (render_h + 7) // 8,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
    vk.dispatch_aaa(
        cur_slot,
        pipe_filter,
        pipe_layout,
        desc_set,
        push_scratch,
        (render_w + 7) // 8,
        (render_h + 7) // 8,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
    if use_prof and q_rs + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_rs + 1, PIPELINE_BOTTOM)
    return rt_sun_flt_off


def record_svgf_denoise_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_reproject: Int,
    pipe_atrous: Int,
    pipe_layout: Int,
    desc_set: Int,
    render_w: Int,
    render_h: Int,
    max_pix: Int,
    frame_index: Int,
    camera_cut: Bool,
    svgf_jitter_depth: Bool,
    svgf_passes: Int,
    svgf_sigma_luma: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    svgf_atrous_scratch: Int = 0,
    svgf_history_cap: Float32 = Float32(24.0),
    pipe_atrous_step1_lds: Int = 0,
    pipe_atrous_hdr_to_hist: Int = 0,
    pipe_atrous_hist_to_hdr: Int = 0,
):
    """Records `SVGF` Temporal Reprojection + Moments Variance Edge-Stopping `À-Trous` Wavelet Denoiser."""
    var q_sv = next_q
    if use_prof and q_sv + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_sv, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("SvgfTemporalAndAtrous"), q_sv))

    var svgf_hist_in = (max_pix * 8) if (frame_index & 1) == 0 else 0
    var svgf_hist_out = 0 if (frame_index & 1) == 0 else (max_pix * 8)
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(svgf_hist_in)
    push_scratch[3] = UInt32(svgf_hist_out)
    push_scratch[4] = UInt32(0 if camera_cut else frame_index)
    push_scratch[5] = UInt32(1 if svgf_jitter_depth else 0)
    push_scratch[6] = bitcast[DType.uint32](max(Float32(1.0), svgf_history_cap))
    vk.dispatch_aaa(
        cur_slot,
        pipe_reproject,
        pipe_layout,
        desc_set,
        push_scratch,
        (render_w + 7) // 8,
        (render_h + 7) // 8,
    )
    var n_steps = ((svgf_passes + 1) // 2) * 2
    if n_steps > 0:
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )
    for st_i in range(n_steps):
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(render_w)
        push_scratch[1] = UInt32(render_h)
        push_scratch[2] = UInt32(1 << st_i)
        push_scratch[3] = UInt32(st_i & 1)
        push_scratch[4] = bitcast[DType.uint32](svgf_sigma_luma)
        push_scratch[5] = UInt32(1) if (st_i + 1 == n_steps) else UInt32(0)
        push_scratch[6] = UInt32(max(0, svgf_atrous_scratch))
        var active_atrous_pipe = pipe_atrous
        if st_i == 0 and pipe_atrous_step1_lds != 0:
            active_atrous_pipe = pipe_atrous_step1_lds
        elif (st_i & 1) == 0 and pipe_atrous_hdr_to_hist != 0:
            active_atrous_pipe = pipe_atrous_hdr_to_hist
        elif (st_i & 1) == 1 and pipe_atrous_hist_to_hdr != 0:
            active_atrous_pipe = pipe_atrous_hist_to_hdr
        vk.dispatch_aaa(
            cur_slot,
            active_atrous_pipe,
            pipe_layout,
            desc_set,
            push_scratch,
            (render_w + 7) // 8,
            (render_h + 7) // 8,
        )
        if st_i + 1 < n_steps:
            vk.memory_barrier2(
                cur_slot,
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_WRITE),
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
            )
    if use_prof and q_sv + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_sv + 1, PIPELINE_BOTTOM)


def record_spec_reblur_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_temp: Int,
    pipe_atrous: Int,
    pipe_layout: Int,
    desc_set: Int,
    render_w: Int,
    render_h: Int,
    max_pix: Int,
    frame_index: Int,
    spec_in_off: Int,
    eff_rb_frame: Int,
    spec_reblur_passes: Int,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    prev_render_w: Int = 0,
    prev_render_h: Int = 0,
):
    """Records `NRD ReBLUR`-Lite Dual Virtual-Depth Spatiotemporal Specular Denoiser with DRS UV-rescaling (#007)."""
    var q_rb = next_q
    if use_prof and q_rb + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_rb, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("SpecReblurTemporalAtrous"), q_rb))
    var spec_h_in = spec_reblur_hist_ping_offset(max_pix) if (frame_index & 1) == 0 else spec_reblur_hist_pong_offset(max_pix)
    var spec_h_out = spec_reblur_hist_pong_offset(max_pix) if (frame_index & 1) == 0 else spec_reblur_hist_ping_offset(max_pix)
    var spec_scratch = spec_reblur_scratch_offset(max_pix)

    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(spec_in_off)
    push_scratch[3] = UInt32(spec_h_in)
    push_scratch[4] = UInt32(spec_h_out)
    push_scratch[5] = UInt32(spec_scratch)
    push_scratch[6] = UInt32(eff_rb_frame)
    push_scratch[7] = UInt32(prev_render_w if prev_render_w > 0 else render_w)
    push_scratch[8] = UInt32(prev_render_h if prev_render_h > 0 else render_h)
    vk.dispatch_aaa(
        cur_slot,
        pipe_temp,
        pipe_layout,
        desc_set,
        push_scratch,
        (render_w + 7) // 8,
        (render_h + 7) // 8,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )

    var n_rb = max(1, spec_reblur_passes)
    for rb_i in range(n_rb):
        var rb_src = spec_scratch if (rb_i & 1) == 0 else spec_h_in
        var rb_dst = spec_h_in if (rb_i & 1) == 0 else spec_scratch
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(render_w)
        push_scratch[1] = UInt32(render_h)
        push_scratch[2] = UInt32(1 << rb_i)
        push_scratch[3] = UInt32(rb_src)
        push_scratch[4] = UInt32(rb_dst)
        push_scratch[5] = UInt32(spec_in_off)
        push_scratch[6] = UInt32(1) if (rb_i + 1 == n_rb) else UInt32(0)
        push_scratch[7] = UInt32(spec_scratch)
        vk.dispatch_aaa(
            cur_slot,
            pipe_atrous,
            pipe_layout,
            desc_set,
            push_scratch,
            (render_w + 7) // 8,
            (render_h + 7) // 8,
        )
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )
    if use_prof and q_rb + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_rb + 1, PIPELINE_BOTTOM)


def record_sota_gi_path_lowres_passes(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_resolve: Int,
    pipe_upsample: Int,
    pipe_layout: Int,
    desc_set: Int,
    render_w: Int,
    render_h: Int,
    scale: Int,
    jx: Int,
    jy: Int,
    lowres_base: Int,
    frame_index: Int,
    max_ray_dist: Float32,
    blend_weight: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    upsample_tent: Float32 = Float32(0.5),
) -> Bool:
    """Records live reduced-res multi-bounce `SOTA_GI_MODE_PATH` resolve + `ShaderDsl(ir_only=True)`
    bilateral tent-upsample passes into `BIND_AAA_HISTORY[lowres_base..]` and `BIND_AAA_HDR_OUT` (#010/#016)."""
    if pipe_resolve == 0 or pipe_upsample == 0 or scale <= 1 or render_w <= 0 or render_h <= 0:
        return False
    var eff_s = max(2, min(4, scale))
    var low_w = max(1, (render_w + eff_s - 1) // eff_s)
    var low_h = max(1, (render_h + eff_s - 1) // eff_s)

    var q_gi = next_q
    if use_prof and q_gi + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_gi, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("SotaGiPathLowResResolveUpsample"), q_gi))

    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(low_w)
    push_scratch[3] = UInt32(low_h)
    push_scratch[4] = UInt32(eff_s)
    push_scratch[5] = UInt32(max(0, jx % eff_s))
    push_scratch[6] = UInt32(max(0, jy % eff_s))
    push_scratch[7] = UInt32(lowres_base)
    push_scratch[8] = UInt32(frame_index)
    push_scratch[9] = bitcast[DType.uint32](max(Float32(1.0), max_ray_dist))
    vk.dispatch_aaa(
        cur_slot,
        pipe_resolve,
        pipe_layout,
        desc_set,
        push_scratch,
        (low_w + 7) // 8,
        (low_h + 7) // 8,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )

    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(low_w)
    push_scratch[3] = UInt32(low_h)
    push_scratch[4] = UInt32(eff_s)
    push_scratch[5] = UInt32(max(0, jx % eff_s))
    push_scratch[6] = UInt32(max(0, jy % eff_s))
    push_scratch[7] = UInt32(lowres_base)
    push_scratch[8] = bitcast[DType.uint32](blend_weight)
    push_scratch[9] = bitcast[DType.uint32](max(Float32(0.1), min(Float32(2.0), upsample_tent)))
    vk.dispatch_aaa(
        cur_slot,
        pipe_upsample,
        pipe_layout,
        desc_set,
        push_scratch,
        (render_w + 7) // 8,
        (render_h + 7) // 8,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
    if use_prof and q_gi + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_gi + 1, PIPELINE_BOTTOM)
    return True


def record_restir_di_passes(
    mut vk: VulkanGpu,
    cur_slot: Int,
    r_flags: UInt32,
    pipe_initial: Int,
    pipe_temporal: Int,
    pipe_spatial: Int,
    pipe_layout: Int,
    desc_set: Int,
    render_w: Int,
    render_h: Int,
    max_pix: Int,
    frame_index: Int,
    camera_cut: Bool,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    num_candidates: Int = RESTIR_DI_INITIAL_CANDIDATES,
    spatial_radius_px: Float32 = 12.0,
    ping_off: Int = -1,
    pong_off: Int = -1,
    shade_mode: Int = 0,
) -> Bool:
    """Opt-in Spatio-Temporal ReSTIR DI pass chain (Initial RIS -> Temporal Reuse -> Pairwise-MIS Spatial).

    Strictly no-op (returns False) unless `(r_flags & AAA_FLAG_RESTIR_DI) != 0` and pipelines are bound,
    keeping default golden renders bit-exact. Reservoirs reside in `BIND_AAA_HISTORY` at `ping_off`/`pong_off`
    from the centralized `GpuBufferLayout`.
    """
    if (r_flags & AAA_FLAG_RESTIR_DI) == UInt32(0) or pipe_initial == 0:
        return False
    var q_di = next_q
    if use_prof and q_di + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_di, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("ReSTIR_DI_SpatioTemporal"), q_di))

    var ping = ping_off if ping_off >= 0 else restir_di_reservoir_ping_offset(max_pix)
    var pong = pong_off if pong_off >= 0 else restir_di_reservoir_pong_offset(max_pix)
    var cur_in = ping if (frame_index & 1) == 0 else pong
    var prev_in = pong if (frame_index & 1) == 0 else ping
    var eff_frame = 0 if camera_cut else frame_index
    var gx = (render_w + 7) // 8
    var gy = (render_h + 7) // 8

    # 1. Initial M=32 RIS + RT visibility verification
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(cur_in)
    push_scratch[3] = UInt32(eff_frame)
    push_scratch[4] = UInt32(max(1, num_candidates))
    vk.dispatch_aaa(cur_slot, pipe_initial, pipe_layout, desc_set, push_scratch, gx, gy)
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )

    # 2. Motion-vector Temporal Reuse (clamped M <= 20)
    if pipe_temporal != 0:
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(render_w)
        push_scratch[1] = UInt32(render_h)
        push_scratch[2] = UInt32(cur_in)
        push_scratch[3] = UInt32(prev_in)
        push_scratch[4] = UInt32(cur_in)
        push_scratch[5] = UInt32(eff_frame)
        vk.dispatch_aaa(cur_slot, pipe_temporal, pipe_layout, desc_set, push_scratch, gx, gy)
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )

    # 3. 5-Tap Low-Discrepancy Pairwise-MIS Spatial Reuse + Live Direct Lighting Resolve
    if pipe_spatial != 0:
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(render_w)
        push_scratch[1] = UInt32(render_h)
        push_scratch[2] = UInt32(cur_in)
        push_scratch[3] = UInt32(prev_in)
        push_scratch[4] = UInt32(eff_frame)
        push_scratch[5] = bitcast[DType.uint32](spatial_radius_px)
        push_scratch[6] = UInt32(max(0, shade_mode))
        vk.dispatch_aaa(cur_slot, pipe_spatial, pipe_layout, desc_set, push_scratch, gx, gy)
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )

    if use_prof and q_di + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_di + 1, PIPELINE_BOTTOM)
    return True


def record_restir_gi_sample_nrc_export_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    r_flags: UInt32,
    pipe_gi_sample: Int,
    pipe_layout: Int,
    nrc_desc_set: Int,
    render_w: Int,
    render_h: Int,
    max_pix: Int,
    frame_index: Int,
    camera_cut: Bool,
    nrc_query_off: Int,
    nrc_train_off: Int,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    ping_off: Int = -1,
    pong_off: Int = -1,
) -> Bool:
    """Submit A of the 2-Submit `SharedGpuTimeline` split: ReSTIR GI Secondary Bounce + OPAQUE_FD NRC Export."""
    var active = (r_flags & (AAA_FLAG_RESTIR_GI | AAA_FLAG_NEURAL_NRC)) != UInt32(0)
    if not active or pipe_gi_sample == 0:
        return False

    var q_ex = next_q
    if use_prof and q_ex + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_ex, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("ReSTIR_GI_And_NRC_Export"), q_ex))

    var ping = ping_off if ping_off >= 0 else restir_gi_reservoir_ping_offset(max_pix)
    var pong = pong_off if pong_off >= 0 else restir_gi_reservoir_pong_offset(max_pix)
    var eff_frame = 0 if camera_cut else frame_index
    # On reset the previous history is dead. Stage the candidates there so every
    # spatial tap reads a completed sample while the merge writes the current bank.
    var write_ping = ((frame_index & 1) == 0) != (eff_frame == 0)
    var sample_off = ping if write_ping else pong
    var gx = (render_w + 7) // 8
    var gy = (render_h + 7) // 8

    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(sample_off)
    push_scratch[3] = UInt32(nrc_query_off)
    push_scratch[4] = UInt32(nrc_train_off)
    push_scratch[5] = UInt32(eff_frame)
    vk.dispatch_aaa(cur_slot, pipe_gi_sample, pipe_layout, nrc_desc_set, push_scratch, gx, gy)
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )

    if use_prof and q_ex + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_ex + 1, PIPELINE_BOTTOM)
    return True


def record_restir_gi_nrc_merge_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    r_flags: UInt32,
    pipe_gi_merge: Int,
    pipe_layout: Int,
    nrc_desc_set: Int,
    render_w: Int,
    render_h: Int,
    max_pix: Int,
    frame_index: Int,
    camera_cut: Bool,
    nrc_rad_off: Int,
    nrc_blend: Float32,
    replace_hdr_gi: Bool,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    ping_off: Int = -1,
    pong_off: Int = -1,
) -> Bool:
    """Submit B of the 2-Submit `SharedGpuTimeline` split: ReSTIR GI Reuse + OPAQUE_FD TC-NRC Irradiance Merge."""
    var active = (r_flags & (AAA_FLAG_RESTIR_GI | AAA_FLAG_NEURAL_NRC)) != UInt32(0)
    if not active or pipe_gi_merge == 0:
        return False

    var q_mg = next_q
    if use_prof and q_mg + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_mg, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("ReSTIR_GI_NRC_Merge"), q_mg))

    var ping = ping_off if ping_off >= 0 else restir_gi_reservoir_ping_offset(max_pix)
    var pong = pong_off if pong_off >= 0 else restir_gi_reservoir_pong_offset(max_pix)
    var dst = ping if (frame_index & 1) == 0 else pong
    var prev_in = pong if (frame_index & 1) == 0 else ping
    var eff_frame = 0 if camera_cut else frame_index
    var gx = (render_w + 7) // 8
    var gy = (render_h + 7) // 8

    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(prev_in if eff_frame == 0 else dst)
    push_scratch[3] = UInt32(prev_in)
    push_scratch[4] = UInt32(dst)
    push_scratch[5] = UInt32(nrc_rad_off)
    push_scratch[6] = UInt32(eff_frame)
    push_scratch[7] = bitcast[DType.uint32](nrc_blend)
    push_scratch[8] = UInt32(1) if replace_hdr_gi else UInt32(0)
    vk.dispatch_aaa(cur_slot, pipe_gi_merge, pipe_layout, nrc_desc_set, push_scratch, gx, gy)
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )

    if use_prof and q_mg + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_mg + 1, PIPELINE_BOTTOM)
    return True


def record_restir_gi_nrc_passes(
    mut vk: VulkanGpu,
    cur_slot: Int,
    r_flags: UInt32,
    pipe_gi_sample: Int,
    pipe_gi_merge: Int,
    pipe_layout: Int,
    desc_set: Int,
    render_w: Int,
    render_h: Int,
    max_pix: Int,
    frame_index: Int,
    camera_cut: Bool,
    nrc_query_off: Int,
    nrc_train_off: Int,
    nrc_rad_off: Int,
    nrc_blend: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    ping_off: Int = -1,
    pong_off: Int = -1,
    replace_hdr_gi: Bool = True,
) -> Bool:
    """Opt-in Spatio-Temporal ReSTIR GI + MAX GPU TC-NRC combined hook (non-NRC single-submit convenience)."""
    var did_ex = record_restir_gi_sample_nrc_export_pass(
        vk, cur_slot, r_flags, pipe_gi_sample, pipe_layout, desc_set,
        render_w, render_h, max_pix, frame_index, camera_cut,
        nrc_query_off, nrc_train_off, push_scratch, use_prof, next_q, q_limit, prof_pairs,
        ping_off=ping_off, pong_off=pong_off,
    )
    if not did_ex:
        return False
    _ = record_restir_gi_nrc_merge_pass(
        vk, cur_slot, r_flags, pipe_gi_merge, pipe_layout, desc_set,
        render_w, render_h, max_pix, frame_index, camera_cut,
        nrc_rad_off, nrc_blend, replace_hdr_gi, push_scratch, use_prof, next_q, q_limit, prof_pairs,
        ping_off=ping_off, pong_off=pong_off,
    )
    return True


def record_wrc_probe_update_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    mut sota_gi: SotaGiSettings,
    mode: Int,
    frame_index: Int,
    cam_pos: Vec3,
    cam_fwd: Vec3,
    render_w: Int,
    render_h: Int,
    max_pix: Int,
    inst_count: Int,
    restir_di: Bool,
    ctrl_staging: GpuBuffer,
    prev_surfcache: GpuBuffer,
    cur_surfcache: GpuBuffer,
    pipe_wrc_update: Int,
    pipe_layout: Int,
    desc_set: Int,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
) -> Bool:
    """Flint v10 live DDGI World Radiance Cache pass: uploads `SOTA_CTRL_*`, propagates previous probe bank
    across frame-ring `BIND_AAA_SURFCACHE` slots, and dispatches `sota_gi_probe_update_shader` so
    `emit_sota_wrc_irradiance` in `restir_gi_spatiotemporal_nrc_merge_shader` reads live probes!"""
    if pipe_wrc_update == 0 or ctrl_staging.cpu_address == 0 or cur_surfcache.vk_buffer == 0:
        return False
    if not sota_gi.uses_wrc(mode):
        return False

    var q_wrc = next_q
    if use_prof and q_wrc + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_wrc, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("DdgiWrcProbeUpdate"), q_wrc))

    # 1. Pack `SOTA_CTRL_*` control block into host-visible staging buffer at word offset 0
    sota_gi.write_ctrl(
        ctrl_staging.cpu_address,
        mode,
        frame_index,
        cam_pos,
        cam_fwd,
        render_w,
        render_h,
        max_pix,
        inst_count,
        restir_di=restir_di,
        region_ready=True,
        base_word_offset=0,
    )

    # 2. Copy `SOTA_CTRL_*` (64 words) + previous probe bank (for ping-pong temporal hysteresis) into `cur_surfcache`
    var ctrl_bytes = SOTA_GI_CTRL_WORDS * 4
    var ctrl_dst_off = SOTA_GI_BASE * 4
    if cur_surfcache.size >= ctrl_dst_off + ctrl_bytes:
        vk.copy_buffer(cur_slot, ctrl_staging, 0, cur_surfcache, ctrl_dst_off, ctrl_bytes)
    var probe_cnt = sota_gi.probe_count()
    var prev_bank = sota_gi.wrc_frames & 1
    var prev_bank_byte_off = sota_gi_bank_offset(prev_bank) * 4
    var bank_bytes = probe_cnt * SOTA_GI_PROBE_WORDS * 4
    if (
        sota_gi.wrc_frames > 0
        and prev_surfcache.vk_buffer != 0
        and prev_surfcache.vk_buffer != cur_surfcache.vk_buffer
        and prev_surfcache.size >= prev_bank_byte_off + bank_bytes
        and cur_surfcache.size >= prev_bank_byte_off + bank_bytes
    ):
        vk.copy_buffer(cur_slot, prev_surfcache, prev_bank_byte_off, cur_surfcache, prev_bank_byte_off, bank_bytes)

    vk.memory_barrier2(
        cur_slot,
        PIPELINE_TRANSFER,
        Int(ACCESS_TRANSFER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )

    # 3. Dispatch 1 workgroup (64 rays) per DDGI probe
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(probe_cnt)
    vk.dispatch_aaa(cur_slot, pipe_wrc_update, pipe_layout, desc_set, push_scratch, probe_cnt, 1)
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )

    if use_prof and q_wrc + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_wrc + 1, PIPELINE_BOTTOM)
    return True


def aaa_surfcache_wrc_bounce_cur_bank_shader() -> List[UInt32]:
    """Flint v14 live DDGI WRC -> Mesh Surface-Cache multi-bounce injector (`group = 4 x 16`).
    Samples `SOTA_CTRL_CUR_BANK` (the freshly updated probe bank written by `record_wrc_probe_update_pass`
    immediately before this pass), injecting `albedo * (1 - metallic) / pi * WRC(centroid, normal)` into
    each active triangle's surface-cache radiance slot even on frame 0 without double-counting direct GI.
    Push[0]=inst_count, Push[1]=bounce_gain_f32 (default 1.0), Push[2]=inst_offset, Push[3]=tri_offset."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=4, group_height=16, push_words=AAA_PUSH_WORDS)
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_indices = s.buffer(BIND_AAA_INDICES)
    var b_instances = s.buffer(BIND_AAA_INSTANCES)
    var b_materials = s.buffer(BIND_AAA_MATERIALS)
    var b_surfcache = s.buffer(BIND_AAA_SURFCACHE)

    var inst_idx = s.iadd(s.push_word(2), s.invocation_axis(0))
    var local_tri = s.iadd(s.push_word(3), s.invocation_axis(1))
    var inst_count = s.push_word(0)
    var gain = s.nmax(s.float(0.0), s.push_float(1))
    s.return_if(s.uge(inst_idx, inst_count))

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

    var flags = s.load_word(b_surfcache, s.uint(UInt32(SOTA_GI_BASE + SOTA_CTRL_FLAGS)))
    var want = s.ine(s.bit_and(flags, s.uint(UInt32(SOTA_FLAG_WRC_FEEDS_SURFCACHE))), s.uint(0))
    s.begin_if(want)
    var cur_bank = s.load_word(b_surfcache, s.uint(UInt32(SOTA_GI_BASE + SOTA_CTRL_CUR_BANK)))
    var wi = emit_sota_wrc_irradiance(s, b_surfcache, cur_bank, cx, cy, cz, wn[0], wn[1], wn[2])
    var m_base = s.imul(mat_id, s.uint(UInt32(AAA_MATERIAL_WORDS)))
    var alb_r = s.load_float(b_materials, m_base)
    var alb_g = s.load_float(b_materials, s.iadd(m_base, s.uint(1)))
    var alb_b = s.load_float(b_materials, s.iadd(m_base, s.uint(2)))
    var met = s.nclamp(s.load_float(b_materials, s.iadd(m_base, s.uint(5))), s.float(0.0), s.float(1.0))
    var diff_scale = s.fmul(s.fsub(s.float(1.0), met), s.fmul(s.float(0.318309886), gain))
    var sc_w = s.imul(s.iadd(sc_base, local_tri), s.uint(4))
    var cur_r = s.load_float(b_surfcache, sc_w)
    var cur_g = s.load_float(b_surfcache, s.iadd(sc_w, s.uint(1)))
    var cur_b = s.load_float(b_surfcache, s.iadd(sc_w, s.uint(2)))
    s.store_float(b_surfcache, sc_w, s.fma(s.fmul(alb_r, diff_scale), wi[0], cur_r))
    s.store_float(b_surfcache, s.iadd(sc_w, s.uint(1)), s.fma(s.fmul(alb_g, diff_scale), wi[1], cur_g))
    s.store_float(b_surfcache, s.iadd(sc_w, s.uint(2)), s.fma(s.fmul(alb_b, diff_scale), wi[2], cur_b))
    s.end_if()
    return s.finish()


def record_surfcache_wrc_bounce_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_surfcache_wrc_bounce: Int,
    pipe_layout: Int,
    desc_set: Int,
    sc_inst_count: Int,
    sc_tri_counts: List[Int],
    mut push_scratch: List[UInt32],
    bounce_gain: Float32 = 1.0,
) -> Bool:
    """Injects live DDGI WRC multi-bounce indirect irradiance (`sota_surfcache_wrc_bounce_shader`)
    into active mesh surface-cache triangles after `record_wrc_probe_update_pass` populates `SOTA_CTRL_*`."""
    if pipe_surfcache_wrc_bounce == 0 or sc_inst_count <= 0:
        return False
    var sc_len = min(sc_inst_count, len(sc_tri_counts))
    var max_base_tri = 0
    var has_hero_tris = False
    for s_i in range(sc_len):
        var tc = sc_tri_counts[s_i]
        if tc <= 0:
            continue
        var base_tc = min(tc, AAA_SURFCACHE_SMALL_TRI_BUCKET)
        if base_tc > max_base_tri:
            max_base_tri = base_tc
        if tc > AAA_SURFCACHE_SMALL_TRI_BUCKET:
            has_hero_tris = True
    if max_base_tri <= 0:
        return False
    var gain_bits = bitcast[DType.uint32](max(Float32(0.0), bounce_gain))
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(sc_len)
    push_scratch[1] = gain_bits
    push_scratch[2] = UInt32(0)
    push_scratch[3] = UInt32(0)
    vk.dispatch_aaa(
        cur_slot,
        pipe_surfcache_wrc_bounce,
        pipe_layout,
        desc_set,
        push_scratch,
        (sc_len + 3) // 4,
        (max_base_tri + 15) // 16,
    )
    if has_hero_tris:
        for s_i in range(sc_len):
            var tc = sc_tri_counts[s_i]
            if tc <= AAA_SURFCACHE_SMALL_TRI_BUCKET:
                continue
            var tri_off = AAA_SURFCACHE_SMALL_TRI_BUCKET
            while tri_off < tc:
                var chunk = min(tc - tri_off, 65536)
                zero_push_scratch(push_scratch)
                push_scratch[0] = UInt32(s_i + 1)
                push_scratch[1] = gain_bits
                push_scratch[2] = UInt32(s_i)
                push_scratch[3] = UInt32(tri_off)
                vk.dispatch_aaa(
                    cur_slot,
                    pipe_surfcache_wrc_bounce,
                    pipe_layout,
                    desc_set,
                    push_scratch,
                    1,
                    (chunk + 15) // 16,
                )
                tri_off += chunk
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
    return True


def record_sdf_gi_volume_cone_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_sdf_cone: Int,
    pipe_layout: Int,
    desc_set: Int,
    render_w: Int,
    render_h: Int,
    vol_word_off: Int,
    ao_weight: Float32,
    gi_weight: Float32,
    demod_gi: Bool,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
) -> Bool:
    """Flint v10 live non-RT 5-cone SDF Volume AO + 1-bounce GI pass reading `FLSD` volume in `BIND_AAA_HISTORY`."""
    if pipe_sdf_cone == 0 or vol_word_off < 0:
        return False

    var q_sd = next_q
    if use_prof and q_sd + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_sd, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("SdfGiVolumeConeAoGi"), q_sd))

    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(vol_word_off)
    push_scratch[3] = bitcast[DType.uint32](ao_weight)
    push_scratch[4] = bitcast[DType.uint32](gi_weight)
    push_scratch[5] = UInt32(1) if demod_gi else UInt32(0)
    vk.dispatch_aaa(
        cur_slot,
        pipe_sdf_cone,
        pipe_layout,
        desc_set,
        push_scratch,
        (render_w + 7) // 8,
        (render_h + 7) // 8,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )

    if use_prof and q_sd + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_sd + 1, PIPELINE_BOTTOM)
    return True
