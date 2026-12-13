"""Modular Translucency, Water, Froxel Composite, OIT & 64K GPU Particle Passes (`aaa_pass_effects.mojo`).

Extracted from `FlintAaaVulkanRenderer.render_frame()` to keep `aaa_renderer.mojo`
compact and eliminate all per-frame push-constant heap allocations (`zero_push_scratch`).
"""
from std.ffi import external_call
from std.memory import bitcast
from flint.core.math import Vec3
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vulkan import (
    ACCESS_INDIRECT_READ,
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    PIPELINE_BOTTOM,
    PIPELINE_COMPUTE,
    PIPELINE_DRAW_INDIRECT,
    PIPELINE_TOP,
    PIPELINE_TRANSFER,
    VulkanGpu,
)
from flint.render.aaa_gpu_particles import (
    AAA_EMITTER_WORDS,
    AAA_MAX_MESH_PARTICLES,
    AAA_MAX_PARTICLES,
    AAA_MAX_PARTICLE_EMITTERS,
    AAA_MAX_RIBBON_CTRL_PTS,
    AAA_VFX_MESH_IND_WORD,
    AAA_VFX_RIBBON_IND_WORD,
    AAA_VFX_RIBBON_VERTS_WORD,
    AAA_VFX_SUB_RING_WORD,
    AaaParticleEmitter,
    GpuMeshParticleInstance,
    GpuRibbonStripDesc,
    GpuSubEmitterRing,
    PARTICLE_FLAG_ADDITIVE,
    PARTICLE_FLAG_DEPTH_SORTED,
    PARTICLE_FLAG_FLIPBOOK,
    PARTICLE_FLAG_STRETCH,
    PARTICLE_FLAG_SUB_EMITTER,
    PARTICLE_GENERIC,
    VFX_FLIPBOOK_SLOT_NONE,
    VFX_GPU_CARRIER_MESH,
    VFX_GPU_CARRIER_STRIP,
    gpu_particles_emitters_word_offset,
    gpu_particles_mesh_insts_word_offset,
    gpu_particles_pool_word_offset,
    gpu_particles_ribbon_pts_word_offset,
    gpu_particles_tile_bins_word_offset,
    gpu_particles_tile_count,
    gpu_particles_tile_counts_word_offset,
)
from flint.render.aaa_oit_volumetrics import AAA_MAX_OIT_PRIMS
from flint.render.aaa_pass_staging import zero_push_scratch
from flint.render.aaa_post_tsr import AAA_POST_BLOOM_BASE
from flint.render.gpu_tile_sort import TILE_SORT_BLOCK_SIZE, TILE_SORT_BUCKETS
from flint.render.spirv import AaaSpirvModule, MODEL_GL_COMPUTE


def gs3d_indirect_radix_histogram_shader(
    bind_keys: Int,
    bind_hist: Int,
    push_words: Int = 16,
    bind_keys_alt: Int = -1,
    count_word: Int = 1,
) -> List[UInt32]:
    """Indirect-dispatch 256-lane 4-bit radix digit histogram reading live `expanded_keys` directly
    from `b_hist[count_word]` (`GS3D_META_EXPANDED_KEYS_WORD`) so `vkCmdDispatchIndirect` skips
    all trailing sentinel keys!
    Push[0] = max_n, Push[1] = bit_shift (0..28), Push[2] = num_blocks, Push[3] = hist_off, Push[4] = use_alt_keys."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=TILE_SORT_BLOCK_SIZE, group_height=1, push_words=push_words)
    var b_keys = s.buffer(bind_keys)
    var b_hist = b_keys if bind_hist == bind_keys else s.buffer(bind_hist)
    var b_keys_alt = b_keys
    if bind_keys_alt >= 0 and bind_keys_alt != bind_keys and bind_keys_alt != bind_hist:
        b_keys_alt = s.buffer(bind_keys_alt)

    var lds_h = s.workgroup_array_u32(TILE_SORT_BUCKETS)
    var lds_ptr = lds_h[0]
    var lds_var = lds_h[1]

    var lid = s.local_axis(0)
    var wgid = s.workgroup_axis(0)
    var gid = s.invocation_axis(0)
    var n_cap = s.push_word(0)
    var shift = s.push_word(1)
    var num_blocks = s.push_word(2)
    var hist_off = s.push_word(3)
    var use_alt = s.ine(s.push_word(4), s.uint(0))
    var n_live = s.umin(n_cap, s.load_word(b_hist, s.uint(UInt32(count_word)))) if count_word >= 0 else n_cap

    var is_bkt = s.ult(lid, s.uint(UInt32(TILE_SORT_BUCKETS)))
    s.begin_if(is_bkt)
    s.store_workgroup_u32(lds_ptr, lds_var, lid, s.uint(0))
    s.end_if()
    s.workgroup_barrier()

    var in_b = s.ult(gid, n_live)
    s.begin_if(in_b)
    var k_v = s.uvar(s.uint(0))
    if bind_keys_alt >= 0 and bind_keys_alt != bind_keys:
        s.begin_if(use_alt)
        s.store(k_v, s.load_word(b_keys_alt, gid))
        s.begin_else()
        s.store(k_v, s.load_word(b_keys, gid))
        s.end_if()
    else:
        s.store(k_v, s.load_word(b_keys, gid))
    var d = s.bit_and(s.shr(s.load_u(k_v), shift), s.uint(15))
    _ = s.atomic_add_workgroup_u32(lds_ptr, lds_var, d, s.uint(1))
    s.end_if()
    s.workgroup_barrier()

    s.begin_if(is_bkt)
    var cnt = s.load_workgroup_u32(lds_ptr, lds_var, lid)
    var out_idx = s.iadd(hist_off, s.iadd(s.imul(lid, num_blocks), wgid))
    s.store_word(b_hist, out_idx, cnt)
    s.end_if()
    return s.finish()


def gs3d_indirect_radix_scatter_shader(
    bind_kin: Int,
    bind_vin: Int,
    bind_off: Int,
    bind_kout: Int,
    bind_vout: Int,
    push_words: Int = 16,
    count_word: Int = 1,
) -> List[UInt32]:
    """Indirect-dispatch stable 256-lane 4-bit radix scatter reading live `expanded_keys` from
    `b_off[count_word]` (`GS3D_META_EXPANDED_KEYS_WORD`) for zero wasted sentinel scatter workgroups!
    Push[0] = max_n, Push[1] = bit_shift, Push[2] = num_blocks, Push[3] = off_base, Push[4] = swap_ab (0|1)."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=TILE_SORT_BLOCK_SIZE, group_height=1, push_words=push_words)
    var b_kin = s.buffer(bind_kin)
    var b_vin = s.buffer(bind_vin)
    var b_off = s.buffer(bind_off)
    var b_kout = s.buffer(bind_kout)
    var b_vout = s.buffer(bind_vout)

    var lds_d = s.workgroup_array_u32(TILE_SORT_BLOCK_SIZE)
    var lds_base = s.workgroup_array_u32(TILE_SORT_BUCKETS)

    var lid = s.local_axis(0)
    var wgid = s.workgroup_axis(0)
    var gid = s.invocation_axis(0)
    var n_cap = s.push_word(0)
    var shift = s.push_word(1)
    var num_blocks = s.push_word(2)
    var off_base = s.push_word(3)
    var swap_ab = s.ine(s.push_word(4), s.uint(0))
    var n_live = s.umin(n_cap, s.load_word(b_off, s.uint(UInt32(count_word)))) if count_word >= 0 else n_cap

    var is_bkt = s.ult(lid, s.uint(UInt32(TILE_SORT_BUCKETS)))
    s.begin_if(is_bkt)
    var off_idx = s.iadd(off_base, s.iadd(s.imul(lid, num_blocks), wgid))
    s.store_workgroup_u32(lds_base[0], lds_base[1], lid, s.load_word(b_off, off_idx))
    s.end_if()

    var in_b = s.ult(gid, n_live)
    var key_v = s.uvar(s.uint(0))
    var val_v = s.uvar(s.uint(0))
    var dig_v = s.uvar(s.uint(16))
    s.begin_if(in_b)
    s.begin_if(swap_ab)
    var k2 = s.load_word(b_kout, gid)
    s.store(key_v, k2)
    s.store(val_v, s.load_word(b_vout, gid))
    s.store(dig_v, s.bit_and(s.shr(k2, shift), s.uint(15)))
    s.begin_else()
    var k = s.load_word(b_kin, gid)
    s.store(key_v, k)
    s.store(val_v, s.load_word(b_vin, gid))
    s.store(dig_v, s.bit_and(s.shr(k, shift), s.uint(15)))
    s.end_if()
    s.end_if()
    s.store_workgroup_u32(lds_d[0], lds_d[1], lid, s.load_u(dig_v))
    s.workgroup_barrier()

    s.begin_if(in_b)
    var my_d = s.load_u(dig_v)
    var rank_v = s.uvar(s.uint(0))
    var j_v = s.uvar(s.uint(0))
    s.begin_loop()
    var j_cur = s.load_u(j_v)
    s.break_if(s.uge(j_cur, lid))
    var other_d = s.load_workgroup_u32(lds_d[0], lds_d[1], j_cur)
    var same = s.ieq(other_d, my_d)
    s.store(rank_v, s.iadd(s.load_u(rank_v), s.select_u(same, s.uint(1), s.uint(0))))
    s.store(j_v, s.iadd(j_cur, s.uint(1)))
    s.end_loop()

    var dst = s.iadd(s.load_workgroup_u32(lds_base[0], lds_base[1], my_d), s.load_u(rank_v))
    s.begin_if(swap_ab)
    s.store_word(b_kin, dst, s.load_u(key_v))
    s.store_word(b_vin, dst, s.load_u(val_v))
    s.begin_else()
    s.store_word(b_kout, dst, s.load_u(key_v))
    s.store_word(b_vout, dst, s.load_u(val_v))
    s.end_if()
    s.end_if()
    return s.finish()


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


def record_glass_hzb_ssr_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_glass_hzb_ssr: Int,
    pipe_layout: Int,
    desc_set: Int,
    buf_hdr_out: GpuBuffer,
    buf_post_scratch: GpuBuffer,
    render_w: Int,
    render_h: Int,
    refract_px_scale: Float32,
    mut push_scratch: List[UInt32],
):
    """Copies `buf_hdr_out` to `buf_post_scratch[AAA_POST_BLOOM_BASE]` and dispatches
    race-free HZB SSR + Snell screen-space refractive glass."""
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
    push_scratch[2] = bitcast[DType.uint32](refract_px_scale)
    push_scratch[3] = UInt32(0xFFFFFFFF)  # Live VisBuffer glass mode
    push_scratch[4] = UInt32(AAA_POST_BLOOM_BASE)
    vk.dispatch_aaa(
        cur_slot,
        pipe_glass_hzb_ssr,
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
    slope_x: Float32 = 0.0,
    slope_z: Float32 = 0.0,
    absorb_scale: Float32 = 1.0,
    scatter_rgb: Vec3 = Vec3(0.03, 0.14, 0.20),
):
    """Records unified Dielectric Beer-Lambert Refracting + Sloped-Plane + Underwater + HZB/RT Water pass."""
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
    push_scratch[4] = bitcast[DType.uint32](slope_x)
    push_scratch[5] = bitcast[DType.uint32](slope_z)
    push_scratch[6] = bitcast[DType.uint32](absorb_scale)
    push_scratch[7] = bitcast[DType.uint32](scatter_rgb.x)
    push_scratch[8] = bitcast[DType.uint32](scatter_rgb.y)
    push_scratch[9] = bitcast[DType.uint32](scatter_rgb.z)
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


def stage_ribbon_control_points_words(ribbon_strips: List[GpuRibbonStripDesc]) -> Tuple[List[UInt32], Int]:
    """Packs `GpuRibbonStripDesc` carriers into dedicated 8-word GPU control-point records
    `[px, py, pz, width, r, g, b, alpha]` consumed directly by `gpu_vfx_ribbon_strip_build_shader`."""
    var out = List[UInt32](capacity=min(AAA_MAX_RIBBON_CTRL_PTS, len(ribbon_strips) * 8) * 8)
    var total_pts = 0
    for ri in range(len(ribbon_strips)):
        ref st = ribbon_strips[ri]
        var segs = max(2, min(16, st.segment_count))
        var inv_s = Float32(1.0) / Float32(segs - 1)
        for si in range(segs):
            if total_pts >= AAA_MAX_RIBBON_CTRL_PTS:
                return (out^, total_pts)
            var t = Float32(si) * inv_s
            var pt = st.origin + st.velocity * (t * Float32(0.35))
            var w = st.width_start + (st.width_end - st.width_start) * t
            var col = st.color_start + (st.color_end - st.color_start) * t
            var a = st.alpha * (Float32(1.0) - t)
            out.append(bitcast[DType.uint32](pt.x))
            out.append(bitcast[DType.uint32](pt.y))
            out.append(bitcast[DType.uint32](pt.z))
            out.append(bitcast[DType.uint32](max(Float32(0.005), w)))
            out.append(bitcast[DType.uint32](col.x))
            out.append(bitcast[DType.uint32](col.y))
            out.append(bitcast[DType.uint32](col.z))
            out.append(bitcast[DType.uint32](max(Float32(0.0), a)))
            total_pts += 1
    return (out^, total_pts)


def stage_mesh_particle_instances_words(mesh_particles: List[GpuMeshParticleInstance]) -> Tuple[List[UInt32], Int]:
    """Packs `GpuMeshParticleInstance` carriers into dedicated 8-word GPU instance records
    `[px, py, pz, age, vx, vy, vz, life]` consumed directly by `gpu_vfx_mesh_instance_sim_shader`."""
    var out = List[UInt32](capacity=min(AAA_MAX_MESH_PARTICLES, len(mesh_particles) * 4) * 8)
    var total_inst = 0
    for mi in range(len(mesh_particles)):
        ref mp = mesh_particles[mi]
        var cnt = max(1, min(32, mp.instance_count))
        var life = max(Float32(0.05), mp.lifetime)
        for k in range(cnt):
            if total_inst >= AAA_MAX_MESH_PARTICLES:
                return (out^, total_inst)
            var frac = Float32(k) / Float32(max(1, cnt))
            var spread_x = (frac - Float32(0.5)) * Float32(0.25)
            var spread_z = (((Float32(k * 7) % Float32(11.0)) / Float32(11.0)) - Float32(0.5)) * Float32(0.25)
            out.append(bitcast[DType.uint32](mp.origin.x + spread_x))
            out.append(bitcast[DType.uint32](mp.origin.y))
            out.append(bitcast[DType.uint32](mp.origin.z + spread_z))
            out.append(bitcast[DType.uint32](Float32(0.0)))
            out.append(bitcast[DType.uint32](mp.velocity.x + spread_x * Float32(2.0)))
            out.append(bitcast[DType.uint32](mp.velocity.y))
            out.append(bitcast[DType.uint32](mp.velocity.z + spread_z * Float32(2.0)))
            out.append(bitcast[DType.uint32](life))
            total_inst += 1
    return (out^, total_inst)


def stage_sub_emitter_ring_words(sub_emitter_ring: GpuSubEmitterRing) -> List[UInt32]:
    """Packs CPU `GpuSubEmitterRing` triggers into `[count, 0, 0, 0, (ox, oy, oz, burst_count)...]`
    for `BIND_AAA_POST_SCRATCH[AAA_VFX_SUB_RING_WORD..]` consumed by `gpu_particle_sim_and_bin_shader`."""
    var n = min(64, len(sub_emitter_ring.items))
    var out = List[UInt32](capacity=4 + n * 4)
    out.append(UInt32(n))
    out.append(UInt32(0))
    out.append(UInt32(0))
    out.append(UInt32(0))
    for i in range(n):
        ref tr = sub_emitter_ring.items[i]
        out.append(bitcast[DType.uint32](tr.spawn_origin.x))
        out.append(bitcast[DType.uint32](tr.spawn_origin.y))
        out.append(bitcast[DType.uint32](tr.spawn_origin.z))
        out.append(UInt32(max(1, tr.burst_count)))
    return out^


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
    frame_ribbon_strips: List[GpuRibbonStripDesc] = List[GpuRibbonStripDesc](),
    frame_mesh_particles: List[GpuMeshParticleInstance] = List[GpuMeshParticleInstance](),
    frame_sub_emitter_ring: GpuSubEmitterRing = GpuSubEmitterRing(),
    pipe_ribbon_build: Int = 0,
    pipe_mesh_sim: Int = 0,
    pipe_flipbook_comp: Int = 0,
    cam_pos: Vec3 = Vec3(),
    buf_post_scratch: GpuBuffer = GpuBuffer(),
    pipe_tile_depth_sort: Int = 0,
    mesh_particle_index_count: Int = 24,
):
    """Records `64K` GPU Compute Particle Simulation, `16x16` Tile Binning, dedicated 8-word Multi-Carrier
    GPU Ribbon/Mesh Indirect Dispatch (`gpu_vfx_ribbon_strip_build_shader`, `gpu_vfx_mesh_instance_sim_shader`),
    GPU sub-emitter ring consumption (`BIND_AAA_POST_SCRATCH[80..]`), Bindless Flipbook Tile Composite
    (`gpu_particle_tile_sorted_flipbook_shader`), and Froxel-Lit Composite."""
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
    var rib_pts_off = gpu_particles_ribbon_pts_word_offset(max_pix, num_tiles)
    var mesh_inst_off = gpu_particles_mesh_insts_word_offset(max_pix, num_tiles)

    var stage_cursor = AAA_MAX_OIT_PRIMS * 16 * 4
    var staged_any = False

    # 1. Stage base sprite emitters into `em_off` (keeping top 768 slots `[64768..65535]` for GPU ribbon & sub-emitter bursts)
    var n_em = min(AAA_MAX_PARTICLE_EMITTERS, len(frame_particle_emitters))
    if n_em > 0 and oit_staging.cpu_address != 0:
        var em_words = List[UInt32](capacity=n_em * AAA_EMITTER_WORDS)
        for e_i in range(n_em):
            var sc_e = max(0, min(4095, frame_particle_emitters[e_i].spawn_count))
            frame_particle_emitters[e_i].append_words(em_words, particle_ring_cursor)
            particle_ring_cursor = (particle_ring_cursor + sc_e) % 64768
        var em_bytes = len(em_words) * 4
        if stage_cursor + em_bytes <= oit_staging.size:
            _ = external_call["memcpy", Int](
                oit_staging.cpu_address + stage_cursor, Int(em_words.unsafe_ptr()), em_bytes
            )
            vk.copy_buffer(cur_slot, oit_staging, stage_cursor, buf_oit_nodes, em_off * 4, em_bytes)
            stage_cursor += em_bytes
            staged_any = True
        _ = len(em_words)

    # 2. Stage dedicated 8-word ribbon control-point slice into `rib_pts_off`
    var rib_staged = stage_ribbon_control_points_words(frame_ribbon_strips)
    var n_rib_pts = rib_staged[1]
    if n_rib_pts > 0 and oit_staging.cpu_address != 0:
        var rib_bytes = len(rib_staged[0]) * 4
        if stage_cursor + rib_bytes <= oit_staging.size and (rib_pts_off * 4 + rib_bytes) <= buf_oit_nodes.size:
            _ = external_call["memcpy", Int](
                oit_staging.cpu_address + stage_cursor, Int(rib_staged[0].unsafe_ptr()), rib_bytes
            )
            vk.copy_buffer(cur_slot, oit_staging, stage_cursor, buf_oit_nodes, rib_pts_off * 4, rib_bytes)
            stage_cursor += rib_bytes
            staged_any = True
        else:
            n_rib_pts = 0

    # 3. Stage dedicated 8-word mesh particle instances into `mesh_inst_off`
    var mesh_staged = stage_mesh_particle_instances_words(frame_mesh_particles)
    var n_mesh_inst = mesh_staged[1]
    if n_mesh_inst > 0 and oit_staging.cpu_address != 0:
        var mp_bytes = len(mesh_staged[0]) * 4
        if stage_cursor + mp_bytes <= oit_staging.size and (mesh_inst_off * 4 + mp_bytes) <= buf_oit_nodes.size:
            _ = external_call["memcpy", Int](
                oit_staging.cpu_address + stage_cursor, Int(mesh_staged[0].unsafe_ptr()), mp_bytes
            )
            vk.copy_buffer(cur_slot, oit_staging, stage_cursor, buf_oit_nodes, mesh_inst_off * 4, mp_bytes)
            stage_cursor += mp_bytes
            staged_any = True
        else:
            n_mesh_inst = 0

    # 4. Initialize indirect draw args (`[64..79]`) & stage CPU sub-emitter ring triggers (`[80..]`) in `buf_post_scratch`
    var has_post_scratch = buf_post_scratch.size >= (AAA_VFX_SUB_RING_WORD + 260) * 4
    if has_post_scratch:
        vk.fill_buffer(cur_slot, buf_post_scratch, AAA_VFX_RIBBON_IND_WORD * 4, 16 * 4, 0)
        var sub_words = stage_sub_emitter_ring_words(frame_sub_emitter_ring)
        var sub_bytes = len(sub_words) * 4
        if oit_staging.cpu_address != 0 and stage_cursor + sub_bytes <= oit_staging.size:
            _ = external_call["memcpy", Int](
                oit_staging.cpu_address + stage_cursor, Int(sub_words.unsafe_ptr()), sub_bytes
            )
            vk.copy_buffer(cur_slot, oit_staging, stage_cursor, buf_post_scratch, AAA_VFX_SUB_RING_WORD * 4, sub_bytes)
            stage_cursor += sub_bytes
            staged_any = True
        else:
            vk.fill_buffer(cur_slot, buf_post_scratch, AAA_VFX_SUB_RING_WORD * 4, 16, 0)
        _ = len(sub_words)

    if staged_any or has_post_scratch:
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_TRANSFER,
            Int(ACCESS_TRANSFER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )

    var tiles_x = (render_w + 15) // 16
    var tiles_y = (render_h + 15) // 16

    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(t_cnt_off)
    push_scratch[1] = UInt32(num_tiles)
    vk.dispatch_aaa(
        cur_slot, pipe_clear, pipe_layout, desc_set, push_scratch, (num_tiles + 63) // 64, 1
    )

    # Live GPU Multi-Carrier Dispatch 1 (BEFORE `pipe_sim`): `gpu_vfx_ribbon_strip_build_shader`
    # Expands dedicated 8-word control points (`rib_pts_off`) into billboard strip vertices + indirect args `[64..67]`
    if pipe_ribbon_build != 0 and n_rib_pts > 0 and has_post_scratch:
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(n_rib_pts)
        push_scratch[1] = bitcast[DType.uint32](cam_pos.x)
        push_scratch[2] = bitcast[DType.uint32](cam_pos.y)
        push_scratch[3] = bitcast[DType.uint32](cam_pos.z)
        push_scratch[4] = UInt32(rib_pts_off)
        push_scratch[5] = UInt32(AAA_VFX_RIBBON_VERTS_WORD)
        push_scratch[6] = UInt32(AAA_VFX_RIBBON_IND_WORD)
        vk.dispatch_aaa(
            cur_slot, pipe_ribbon_build, pipe_layout, desc_set, push_scratch, (n_rib_pts + 63) // 64, 1
        )

    # Live GPU Multi-Carrier Dispatch 2 (BEFORE `pipe_sim`): `gpu_vfx_mesh_instance_sim_shader`
    # Simulates dedicated 8-word mesh particles (`mesh_inst_off`) -> indirect args `[72..76]` + sub-emitter ring `[80..]`
    if pipe_mesh_sim != 0 and n_mesh_inst > 0 and has_post_scratch:
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(n_mesh_inst)
        push_scratch[1] = bitcast[DType.uint32](max(Float32(0.0005), min(Float32(0.1), particle_dt_sec)))
        push_scratch[2] = bitcast[DType.uint32](Float32(-9.81))
        push_scratch[3] = UInt32(64)
        push_scratch[4] = UInt32(mesh_inst_off)
        push_scratch[5] = UInt32(AAA_VFX_MESH_IND_WORD)
        push_scratch[6] = UInt32(AAA_VFX_SUB_RING_WORD)
        push_scratch[7] = UInt32(max(3, mesh_particle_index_count))
        vk.dispatch_aaa(
            cur_slot, pipe_mesh_sim, pipe_layout, desc_set, push_scratch, (n_mesh_inst + 63) // 64, 1
        )

    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )

    # Pass 1: 64K Particle Sim + Binning (consumes sub-emitter ring triggers `[80..]`! Ribbons/meshes draw via `vk.draw_indirect`/`vk.draw_indexed_indirect`)
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = bitcast[DType.uint32](max(Float32(0.0005), min(Float32(0.1), particle_dt_sec)))
    push_scratch[3] = UInt32(n_em)
    push_scratch[4] = UInt32(em_off)
    push_scratch[5] = UInt32(pool_off)
    push_scratch[6] = UInt32(t_cnt_off)
    push_scratch[7] = UInt32(t_bin_off)
    push_scratch[8] = UInt32(AAA_VFX_SUB_RING_WORD) if has_post_scratch else UInt32(0)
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

    # Flint v10: GPU per-tile 16-bit depth 4-bit radix sort (`gpu_tile_sort` semantics) BEFORE composite & `pipe_flipbook_comp`!
    if pipe_tile_depth_sort != 0 and num_tiles > 0:
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(num_tiles)
        push_scratch[1] = UInt32(pool_off)
        push_scratch[2] = UInt32(t_cnt_off)
        push_scratch[3] = UInt32(t_bin_off)
        push_scratch[4] = bitcast[DType.uint32](Float32(200.0))
        vk.dispatch_aaa(cur_slot, pipe_tile_depth_sort, pipe_layout, desc_set, push_scratch, num_tiles, 1)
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

    # Live GPU Multi-Carrier Dispatch 3: `gpu_particle_tile_sorted_flipbook_shader` (bindless flipbook sub-UV composite)
    if pipe_flipbook_comp != 0:
        var has_any_fb = False
        for e_i in range(n_em):
            if (frame_particle_emitters[e_i].flags & PARTICLE_FLAG_FLIPBOOK) != 0:
                has_any_fb = True
                break
        if has_any_fb:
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
            push_scratch[2] = UInt32(tiles_x)
            push_scratch[3] = UInt32(pool_off)
            push_scratch[4] = UInt32(t_cnt_off)
            push_scratch[5] = UInt32(t_bin_off)
            vk.dispatch_aaa(cur_slot, pipe_flipbook_comp, pipe_layout, desc_set, push_scratch, tiles_x, tiles_y)

    if use_prof and q_pt + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_pt + 1, PIPELINE_BOTTOM)
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )


def record_2dgs_blelloch_scan(
    mut vk: VulkanGpu,
    cmd_slot: Int,
    pipe_scan: Int,
    pipe_add: Int,
    pipe_layout: Int,
    desc_set: Int,
    n_elems: Int,
    in_off: Int,
    out_off: Int,
    sums_off: Int,
    mut push_scratch: List[UInt32],
):
    """Multi-level hierarchical Blelloch exclusive prefix scan over `n_elems` u32 words in `BIND_AAA_HISTORY`
    (replaces the retired serial `16x1` `surfel_2dgs_radix_scan_shader`)."""
    if n_elems <= 0 or pipe_scan == 0 or pipe_add == 0:
        return
    var n_l1 = max(1, (n_elems + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE)
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(n_elems)
    push_scratch[1] = UInt32(in_off)
    push_scratch[2] = UInt32(out_off)
    push_scratch[3] = UInt32(sums_off)
    vk.dispatch_aaa(cmd_slot, pipe_scan, pipe_layout, desc_set, push_scratch, n_l1, 1)
    vk.memory_barrier2(
        cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
    )
    if n_l1 <= 1:
        return
    var l2_off = sums_off + n_l1
    if n_l1 <= TILE_SORT_BLOCK_SIZE:
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(n_l1)
        push_scratch[1] = UInt32(sums_off)
        push_scratch[2] = UInt32(sums_off)
        push_scratch[3] = UInt32(l2_off)
        vk.dispatch_aaa(cmd_slot, pipe_scan, pipe_layout, desc_set, push_scratch, 1, 1)
        vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )
    else:
        var n_l2 = max(1, (n_l1 + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE)
        var l3_off = l2_off + n_l2
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(n_l1)
        push_scratch[1] = UInt32(sums_off)
        push_scratch[2] = UInt32(sums_off)
        push_scratch[3] = UInt32(l2_off)
        vk.dispatch_aaa(cmd_slot, pipe_scan, pipe_layout, desc_set, push_scratch, n_l2, 1)
        vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(n_l2)
        push_scratch[1] = UInt32(l2_off)
        push_scratch[2] = UInt32(l2_off)
        push_scratch[3] = UInt32(l3_off)
        vk.dispatch_aaa(cmd_slot, pipe_scan, pipe_layout, desc_set, push_scratch, 1, 1)
        vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(n_l1)
        push_scratch[1] = UInt32(sums_off)
        push_scratch[2] = UInt32(l2_off)
        vk.dispatch_aaa(cmd_slot, pipe_add, pipe_layout, desc_set, push_scratch, n_l2, 1)
        vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(n_elems)
    push_scratch[1] = UInt32(out_off)
    push_scratch[2] = UInt32(sums_off)
    vk.dispatch_aaa(cmd_slot, pipe_add, pipe_layout, desc_set, push_scratch, n_l1, 1)
    vk.memory_barrier2(
        cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
    )


def record_2dgs_blelloch_radix_sort(
    mut vk: VulkanGpu,
    cmd_slot: Int,
    pipe_hist: Int,
    pipe_blelloch_scan: Int,
    pipe_blelloch_add: Int,
    pipe_scatter: Int,
    pipe_tile_ranges: Int,
    pipe_layout: Int,
    desc_set: Int,
    buf_history: GpuBuffer,
    layout_keys_a: Int,
    layout_vals_a: Int,
    layout_keys_b: Int,
    layout_vals_b: Int,
    layout_meta: Int,
    layout_bhist: Int,
    layout_boff: Int,
    layout_bsums: Int,
    layout_ranges: Int,
    num_radix_passes: Int,
    sort_blocks: Int,
    sort_max_keys: Int,
    use_tiled_2dgs: Bool,
    num_tiles: Int,
    mut push_scratch: List[UInt32],
):
    """Records the 2DGS multi-block Blelloch-scanned radix sort + `dispatch_indirect_aaa` tile-range extraction
    (matching the 3DGS tile-binned indirect-dispatch architecture with zero serial `16x1` scan bottleneck)."""
    var hist_n = max(1, sort_blocks) * TILE_SORT_BUCKETS
    var indirect_radix_byte_off = (layout_meta + 1) * 4
    var indirect_ranges_byte_off = (layout_meta + 4) * 4

    for pass_i in range(num_radix_passes):
        var shift = UInt32(pass_i * 4)
        var k_in = UInt32(layout_keys_a if (pass_i % 2 == 0) else layout_keys_b)
        var v_in = UInt32(layout_vals_a if (pass_i % 2 == 0) else layout_vals_b)
        var k_out = UInt32(layout_keys_b if (pass_i % 2 == 0) else layout_keys_a)
        var v_out = UInt32(layout_vals_b if (pass_i % 2 == 0) else layout_vals_a)

        # Zero histogram so un-dispatched trailing blocks beyond active visible count contribute 0
        vk.fill_buffer(cmd_slot, buf_history, layout_bhist * 4, hist_n * 4, 0)
        vk.memory_barrier2(
            cmd_slot,
            PIPELINE_TRANSFER,
            Int(ACCESS_TRANSFER_WRITE),
            PIPELINE_COMPUTE | PIPELINE_DRAW_INDIRECT,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_INDIRECT_READ),
        )

        zero_push_scratch(push_scratch)
        push_scratch[0] = k_in
        push_scratch[1] = UInt32(layout_meta)
        push_scratch[2] = UInt32(layout_bhist)
        push_scratch[3] = shift
        push_scratch[4] = UInt32(sort_max_keys)
        push_scratch[5] = UInt32(sort_blocks)
        vk.dispatch_indirect_aaa(
            cmd_slot, pipe_hist, pipe_layout, desc_set, push_scratch, buf_history, indirect_radix_byte_off
        )
        vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )

        record_2dgs_blelloch_scan(
            vk,
            cmd_slot,
            pipe_blelloch_scan,
            pipe_blelloch_add,
            pipe_layout,
            desc_set,
            hist_n,
            layout_bhist,
            layout_boff,
            layout_bsums,
            push_scratch,
        )

        zero_push_scratch(push_scratch)
        push_scratch[0] = k_in
        push_scratch[1] = v_in
        push_scratch[2] = k_out
        push_scratch[3] = v_out
        push_scratch[4] = UInt32(layout_meta)
        push_scratch[5] = UInt32(layout_boff)
        push_scratch[6] = shift
        push_scratch[7] = UInt32(sort_max_keys)
        push_scratch[8] = UInt32(sort_blocks)
        vk.dispatch_indirect_aaa(
            cmd_slot, pipe_scatter, pipe_layout, desc_set, push_scratch, buf_history, indirect_radix_byte_off
        )
        vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )

    if use_tiled_2dgs and pipe_tile_ranges != 0:
        vk.fill_buffer(cmd_slot, buf_history, layout_ranges * 4, num_tiles * 8, 0)
        vk.memory_barrier2(
            cmd_slot,
            PIPELINE_TRANSFER,
            Int(ACCESS_TRANSFER_WRITE),
            PIPELINE_COMPUTE | PIPELINE_DRAW_INDIRECT,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_INDIRECT_READ),
        )
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(layout_keys_a)
        push_scratch[1] = UInt32(layout_meta)
        push_scratch[2] = UInt32(num_tiles)
        push_scratch[3] = UInt32(layout_ranges)
        push_scratch[4] = UInt32(sort_max_keys)
        vk.dispatch_indirect_aaa(
            cmd_slot, pipe_tile_ranges, pipe_layout, desc_set, push_scratch, buf_history, indirect_ranges_byte_off
        )
        vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )
