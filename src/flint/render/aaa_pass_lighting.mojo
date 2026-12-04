"""Modular GI Surface-Cache, Volumetric Froxel, RT Sun Shadow, SVGF & Specular ReBLUR Passes (`aaa_pass_lighting.mojo`).

Extracted from `FlintAaaVulkanRenderer.render_frame()` to shrink `aaa_renderer.mojo`,
eliminate per-frame push-constant heap allocations (`zero_push_scratch`), and lift
GI Surface-Cache dispatch to handle up to `AAA_SURFCACHE_MAX_INSTANCES` (4,096) instances
and `AAA_SURFCACHE_MAX_MESH_TRIS` (65,536) triangles/hero mesh without wasting workgroups!
"""
from std.memory import bitcast
from flint.platform.vulkan import (
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    PIPELINE_BOTTOM,
    PIPELINE_COMPUTE,
    PIPELINE_TOP,
    VulkanGpu,
)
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
):
    """Records Lumen-style Direct + Multi-Bounce Mesh Surface Cache update (`BIND_AAA_SURFCACHE`).
    Dispatches small-to-medium instances (`<= AAA_SURFCACHE_SMALL_TRI_BUCKET`) in one tight grid,
    then dispatches remaining triangles of hero meshes (`> 2,048` tris, up to `65,536` tris) per
    instance via `push[3] = tri_offset` so hero meshes never inflate workgroup counts for small props!"""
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
        var n_bounces = max(1, min(2, gi_bounces))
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
        (AAA_FROXEL_Y + 5) // 6,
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
        (AAA_FROXEL_Y + 5) // 6,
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
    vk.dispatch_aaa(
        cur_slot,
        pipe_reproject,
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

    var n_steps = ((svgf_passes + 1) // 2) * 2
    for st_i in range(n_steps):
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(render_w)
        push_scratch[1] = UInt32(render_h)
        push_scratch[2] = UInt32(1 << st_i)
        push_scratch[3] = UInt32(st_i & 1)
        push_scratch[4] = bitcast[DType.uint32](svgf_sigma_luma)
        push_scratch[5] = UInt32(1) if (st_i + 1 == n_steps) else UInt32(0)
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
):
    """Records `NRD ReBLUR`-Lite Dual Virtual-Depth Spatiotemporal Specular Denoiser."""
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
