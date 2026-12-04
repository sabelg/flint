"""Modular Translucency, Water, Froxel Composite, OIT & 64K GPU Particle Passes (`aaa_pass_effects.mojo`).

Extracted from `FlintAaaVulkanRenderer.render_frame()` to keep `aaa_renderer.mojo`
compact and eliminate all per-frame push-constant heap allocations (`zero_push_scratch`).
"""
from std.ffi import external_call
from std.memory import bitcast
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vulkan import (
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    PIPELINE_BOTTOM,
    PIPELINE_COMPUTE,
    PIPELINE_TOP,
    PIPELINE_TRANSFER,
    VulkanGpu,
)
from flint.render.aaa_gpu_particles import (
    AAA_EMITTER_WORDS,
    AAA_MAX_PARTICLES,
    AAA_MAX_PARTICLE_EMITTERS,
    AaaParticleEmitter,
    gpu_particles_emitters_word_offset,
    gpu_particles_pool_word_offset,
    gpu_particles_tile_bins_word_offset,
    gpu_particles_tile_count,
    gpu_particles_tile_counts_word_offset,
)
from flint.render.aaa_oit_volumetrics import AAA_MAX_OIT_PRIMS
from flint.render.aaa_pass_staging import zero_push_scratch
from flint.render.aaa_post_tsr import AAA_POST_BLOOM_BASE


def record_npr_cel_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_npr_cel_shade: Int,
    pipe_layout: Int,
    desc_set: Int,
    render_w: Int,
    render_h: Int,
    rt_sun_flt_off: Int,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records Stylized Anime NPR Cel, Outline & Eroding 3D Mesh VFX Resolve."""
    var q_cel = next_q
    if use_prof and q_cel + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_cel, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("NprCelAndStylizedVfxShade"), q_cel))
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(rt_sun_flt_off)
    vk.dispatch_aaa(
        cur_slot,
        pipe_npr_cel_shade,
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
    if use_prof and q_cel + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_cel + 1, PIPELINE_BOTTOM)


def record_rt_glass_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_glass_refract: Int,
    pipe_layout: Int,
    desc_set: Int,
    render_w: Int,
    render_h: Int,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records Ray-Traced Refractive Glass pass over the shaded, denoised HDR frame."""
    var q_gl = next_q
    if use_prof and q_gl + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_gl, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("RtRefractiveGlass"), q_gl))
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    vk.dispatch_aaa(
        cur_slot,
        pipe_glass_refract,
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
    if use_prof and q_gl + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_gl + 1, PIPELINE_BOTTOM)


def record_water_refract_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_water_refract: Int,
    pipe_layout: Int,
    desc_set: Int,
    buf_hdr_out: GpuBuffer,
    buf_post_scratch: GpuBuffer,
    render_w: Int,
    render_h: Int,
    use_rt_frame: Bool,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records Dielectric Beer-Lambert Refracting + Caustic + Foaming Water pass."""
    var q_wt = next_q
    if use_prof and q_wt + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_wt, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("DielectricBeerLambertWater"), q_wt))
    vk.memory_barrier2(
        cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ)
    )
    vk.copy_buffer(
        cur_slot,
        buf_hdr_out,
        0,
        buf_post_scratch,
        AAA_POST_BLOOM_BASE * 4,
        render_w * render_h * 8 * 4,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_TRANSFER,
        Int(ACCESS_TRANSFER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(AAA_POST_BLOOM_BASE)
    push_scratch[3] = UInt32(1) if use_rt_frame else UInt32(0)
    vk.dispatch_aaa(
        cur_slot,
        pipe_water_refract,
        pipe_layout,
        desc_set,
        push_scratch,
        (render_w + 7) // 8,
        (render_h + 7) // 8,
    )
    if use_prof and q_wt + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_wt + 1, PIPELINE_BOTTOM)
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )


def record_froxel_march_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_froxel_march: Int,
    pipe_layout: Int,
    desc_set: Int,
    render_w: Int,
    render_h: Int,
    frox_prefix: Int,
    frox_out: Int,
    run_rain: Bool,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records 64-Slice Hillaire Froxel Prefix-LUT Composite + GPU Froxel-Lit 3D Rain Streaks."""
    var q_fm = next_q
    if use_prof and q_fm + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_fm, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("FroxelRaymarchAndRain"), q_fm))
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(frox_prefix)
    push_scratch[3] = UInt32(1) if run_rain else UInt32(0)
    push_scratch[4] = UInt32(frox_out)
    vk.dispatch_aaa(
        cur_slot,
        pipe_froxel_march,
        pipe_layout,
        desc_set,
        push_scratch,
        (render_w + 7) // 8,
        (render_h + 7) // 8,
    )
    if use_prof and q_fm + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_fm + 1, PIPELINE_BOTTOM)
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )


def record_oit_volumetrics_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_oit_vol: Int,
    pipe_layout: Int,
    desc_set: Int,
    oit_staging: GpuBuffer,
    buf_oit_nodes: GpuBuffer,
    oit_plume_copy_bytes: Int,
    render_w: Int,
    render_h: Int,
    num_plumes: Int,
    preserve_react: Bool,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records Per-Pixel 4-Node Exact OIT + 6-Way Lightmapped Volumetric Plumes."""
    if oit_plume_copy_bytes > 0:
        vk.copy_buffer(cur_slot, oit_staging, 0, buf_oit_nodes, 0, oit_plume_copy_bytes)
        vk.memory_barrier2(
            cur_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ)
        )
    var q_oit = next_q
    if use_prof and q_oit + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_oit, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("Oit6WayVolumetrics"), q_oit))
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(num_plumes)
    push_scratch[3] = UInt32(1) if preserve_react else UInt32(0)
    vk.dispatch_aaa(
        cur_slot,
        pipe_oit_vol,
        pipe_layout,
        desc_set,
        push_scratch,
        (render_w + 7) // 8,
        (render_h + 7) // 8,
    )
    if use_prof and q_oit + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_oit + 1, PIPELINE_BOTTOM)
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )


def record_gpu_particles_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_clear: Int,
    pipe_sim: Int,
    pipe_comp: Int,
    pipe_layout: Int,
    desc_set: Int,
    oit_staging: GpuBuffer,
    buf_oit_nodes: GpuBuffer,
    render_w: Int,
    render_h: Int,
    max_pix: Int,
    particle_dt_sec: Float32,
    frox_prefix: Int,
    froxel_lit: Bool,
    frame_particle_emitters: List[AaaParticleEmitter],
    mut particle_ring_cursor: Int,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records `64K` GPU Compute Particle Simulation, `16x16` Tile Binning & Froxel-Lit Composite."""
    var q_pt = next_q
    if use_prof and q_pt + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_pt, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("GpuComputeParticles64K"), q_pt))
    var em_off = gpu_particles_emitters_word_offset(max_pix)
    var pool_off = gpu_particles_pool_word_offset(max_pix)
    var t_cnt_off = gpu_particles_tile_counts_word_offset(max_pix)
    var num_tiles = gpu_particles_tile_count(render_w, render_h)
    var t_bin_off = gpu_particles_tile_bins_word_offset(max_pix, num_tiles)
    var n_em = min(AAA_MAX_PARTICLE_EMITTERS, len(frame_particle_emitters))
    if n_em > 0:
        var em_words = List[UInt32](capacity=n_em * AAA_EMITTER_WORDS)
        for e_i in range(n_em):
            var sc_e = max(0, min(4095, frame_particle_emitters[e_i].spawn_count))
            frame_particle_emitters[e_i].append_words(em_words, particle_ring_cursor)
            particle_ring_cursor = (particle_ring_cursor + sc_e) & 0xFFFF
        var em_stage_off = AAA_MAX_OIT_PRIMS * 16 * 4
        var em_bytes = len(em_words) * 4
        _ = external_call["memcpy", Int](
            oit_staging.cpu_address + em_stage_off, Int(em_words.unsafe_ptr()), em_bytes
        )
        vk.copy_buffer(cur_slot, oit_staging, em_stage_off, buf_oit_nodes, em_off * 4, em_bytes)
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_TRANSFER,
            Int(ACCESS_TRANSFER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )
        _ = len(em_words)

    var tiles_x = (render_w + 15) // 16
    var tiles_y = (render_h + 15) // 16

    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(t_cnt_off)
    push_scratch[1] = UInt32(num_tiles)
    vk.dispatch_aaa(
        cur_slot, pipe_clear, pipe_layout, desc_set, push_scratch, (num_tiles + 63) // 64, 1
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
    push_scratch[2] = bitcast[DType.uint32](max(Float32(0.0005), min(Float32(0.1), particle_dt_sec)))
    push_scratch[3] = UInt32(n_em)
    push_scratch[4] = UInt32(em_off)
    push_scratch[5] = UInt32(pool_off)
    push_scratch[6] = UInt32(t_cnt_off)
    push_scratch[7] = UInt32(t_bin_off)
    vk.dispatch_aaa(
        cur_slot, pipe_sim, pipe_layout, desc_set, push_scratch, (AAA_MAX_PARTICLES + 63) // 64, 1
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
    push_scratch[2] = UInt32(pool_off)
    push_scratch[3] = UInt32(t_cnt_off)
    push_scratch[4] = UInt32(t_bin_off)
    push_scratch[5] = UInt32(frox_prefix)
    push_scratch[6] = UInt32(1) if froxel_lit else UInt32(0)
    vk.dispatch_aaa(cur_slot, pipe_comp, pipe_layout, desc_set, push_scratch, tiles_x, tiles_y)
    if use_prof and q_pt + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_pt + 1, PIPELINE_BOTTOM)
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
