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
    AAA_MESH_PARTICLE_WORDS,
    AAA_VFX_MESH_IND_WORD,
    AAA_VFX_RIBBON_IND_WORD,
    AAA_VFX_RIBBON_VERTS_WORDS,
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
    mesh_asset_class_to_id,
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


@fieldwise_init
struct RibbonTrailSample(Copyable, ImplicitlyCopyable, Movable):
    """Single historical control-point sample stored in a per-ribbon ring buffer."""
    var pos: Vec3
    var width: Float32
    var age: Float32


struct RibbonTrailHistory(Copyable, Movable):
    """Per-ribbon persistent ring buffer of historical `(pos, width, age)` samples across frames."""
    var element_id: String
    var capacity: Int
    var samples: List[RibbonTrailSample]  # chronological newest-at-back (index 0 = oldest, len-1 = newest)
    var max_lifetime: Float32
    var last_frame_seen: Int

    def __init__(out self, element_id: String = "", capacity: Int = 32, max_lifetime: Float32 = Float32(0.65)):
        self.element_id = element_id
        self.capacity = max(2, min(128, capacity))
        self.samples = List[RibbonTrailSample]()
        self.max_lifetime = max(Float32(0.05), max_lifetime)
        self.last_frame_seen = 0

    def __init__(out self, *, copy: Self):
        self.element_id = copy.element_id
        self.capacity = copy.capacity
        self.samples = copy.samples.copy()
        self.max_lifetime = copy.max_lifetime
        self.last_frame_seen = copy.last_frame_seen

    def advance_age(mut self, dt_sec: Float32):
        var dt = max(Float32(0.0), dt_sec)
        var kept = List[RibbonTrailSample](capacity=len(self.samples))
        for i in range(len(self.samples)):
            var s = self.samples[i]
            s.age += dt
            if s.age <= self.max_lifetime:
                kept.append(s)
        self.samples = kept^

    def push_sample(mut self, pos: Vec3, width: Float32, age: Float32 = Float32(0.0)):
        self.samples.append(RibbonTrailSample(pos, max(Float32(0.005), width), max(Float32(0.0), age)))
        if len(self.samples) > self.capacity:
            var excess = len(self.samples) - self.capacity
            var trimmed = List[RibbonTrailSample](capacity=self.capacity)
            for i in range(excess, len(self.samples)):
                trimmed.append(self.samples[i])
            self.samples = trimmed^


struct RibbonTrailState(Copyable, Movable):
    """Persistent multi-ribbon trail ring-buffer table owned by `FlintAaaVulkanRenderer`."""
    var trails: List[RibbonTrailHistory]
    var frame_counter: Int

    def __init__(out self):
        self.trails = List[RibbonTrailHistory]()
        self.frame_counter = 0

    def __init__(out self, *, copy: Self):
        self.trails = copy.trails.copy()
        self.frame_counter = copy.frame_counter

    def clear(mut self):
        self.trails.clear()
        self.frame_counter = 0

    def find_trail(self, element_id: String) -> Int:
        for i in range(len(self.trails)):
            if self.trails[i].element_id == element_id:
                return i
        return -1


def stage_ribbon_control_points_persistent(
    mut state: RibbonTrailState,
    ribbon_strips: List[GpuRibbonStripDesc],
    dt_sec: Float32 = Float32(1.0 / 60.0),
) -> Tuple[List[UInt32], Int]:
    """Maintains persistent per-ribbon `(pos, width, age)` ring history across frames and packs
    up to `AAA_MAX_RIBBON_CTRL_PTS` (`2048`) 8-word GPU control-point records `[px, py, pz, width, r, g, b, alpha]`."""
    state.frame_counter += 1
    var dt = max(Float32(0.0001), min(Float32(0.25), dt_sec))
    for ti in range(len(state.trails)):
        state.trails[ti].advance_age(dt)

    var out = List[UInt32](capacity=min(AAA_MAX_RIBBON_CTRL_PTS, max(16, len(ribbon_strips) * 16)) * 8)
    var total_pts = 0
    for ri in range(len(ribbon_strips)):
        ref st = ribbon_strips[ri]
        var key = st.element_id if st.element_id.byte_length() > 0 else ("ribbon_" + String(ri))
        var cap = max(2, min(128, st.segment_count))
        var idx = state.find_trail(key)
        if idx < 0:
            var hist = RibbonTrailHistory(key, cap, max(Float32(0.20), Float32(cap) * Float32(1.0 / 30.0)))
            # Seed a minimal birth segment on frame 0 so the first frame has 2 control points;
            # every subsequent frame appends genuine historical world positions.
            if st.velocity.length() > Float32(1e-4):
                hist.push_sample(st.origin - st.velocity * dt, st.width_end, dt)
            hist.push_sample(st.origin, st.width_start, Float32(0.0))
            hist.last_frame_seen = state.frame_counter
            state.trails.append(hist^)
            idx = len(state.trails) - 1
        else:
            state.trails[idx].capacity = cap
            state.trails[idx].push_sample(st.origin, st.width_start, Float32(0.0))
            state.trails[idx].last_frame_seen = state.frame_counter

        ref trail = state.trails[idx]
        var n_s = len(trail.samples)
        if n_s < 2:
            continue
        var inv_denom = Float32(1.0) / Float32(n_s - 1)
        # Emit from newest (head) -> oldest (tail) so width/color/alpha taper naturally along real path history
        for si in range(n_s):
            if total_pts >= AAA_MAX_RIBBON_CTRL_PTS:
                return (out^, total_pts)
            ref smp = trail.samples[n_s - 1 - si]
            var age_t = min(Float32(1.0), max(Float32(0.0), smp.age / trail.max_lifetime))
            var idx_t = Float32(si) * inv_denom
            var t = max(age_t, idx_t)
            var w = st.width_start + (st.width_end - st.width_start) * t
            var col = st.color_start + (st.color_end - st.color_start) * t
            # Terminal tail point emits alpha=0.0 so `gpu_vfx_ribbon_strip_build_shader` sets break_w=1 between distinct strips
            var a = Float32(0.0) if (si == n_s - 1) else (st.alpha * (Float32(1.0) - t))
            out.append(bitcast[DType.uint32](smp.pos.x))
            out.append(bitcast[DType.uint32](smp.pos.y))
            out.append(bitcast[DType.uint32](smp.pos.z))
            out.append(bitcast[DType.uint32](max(Float32(0.005), w)))
            out.append(bitcast[DType.uint32](col.x))
            out.append(bitcast[DType.uint32](col.y))
            out.append(bitcast[DType.uint32](col.z))
            out.append(bitcast[DType.uint32](max(Float32(0.0), a)))
            total_pts += 1

    # Prune inactive trails not seen for > 4 frames and empty of samples
    var active_trails = List[RibbonTrailHistory]()
    for ti in range(len(state.trails)):
        if (state.frame_counter - state.trails[ti].last_frame_seen) <= 4 and len(state.trails[ti].samples) > 0:
            active_trails.append(state.trails[ti].copy())
    state.trails = active_trails^
    return (out^, total_pts)


def stage_ribbon_control_points_words(ribbon_strips: List[GpuRibbonStripDesc]) -> Tuple[List[UInt32], Int]:
    """Stateless single-frame ribbon packing helper (delegates through a fresh `RibbonTrailState` for callers without history)."""
    var tmp = RibbonTrailState()
    return stage_ribbon_control_points_persistent(tmp, ribbon_strips, Float32(1.0 / 60.0))


@fieldwise_init
struct PersistentMeshParticle(Copyable, Movable):
    """Persistent CPU-tracked mesh particle preserving age, kinematics, color, emissive, scale, and mesh class."""
    var element_id: String
    var pos: Vec3
    var vel: Vec3
    var age: Float32
    var life: Float32
    var color: Vec3
    var emissive_boost: Float32
    var scale_start: Float32
    var scale_end: Float32
    var mesh_class_id: UInt32


struct MeshParticleState(Copyable, Movable):
    """Persistent mesh-particle pool preserving per-instance age/color/emissive/mesh-class across frames."""
    var particles: List[PersistentMeshParticle]

    def __init__(out self):
        self.particles = List[PersistentMeshParticle]()

    def __init__(out self, *, copy: Self):
        self.particles = copy.particles.copy()

    def clear(mut self):
        self.particles.clear()

    def active_count_for(self, element_id: String) -> Int:
        var cnt = 0
        for i in range(len(self.particles)):
            if self.particles[i].element_id == element_id:
                cnt += 1
        return cnt


def _append_mesh_particle_words(mut out: List[UInt32], p: PersistentMeshParticle):
    """Appends 16 words (`AAA_MESH_PARTICLE_WORDS`) matching `gpu_vfx_mesh_instance_sim_shader` & indirect draw shaders."""
    out.append(bitcast[DType.uint32](p.pos.x))
    out.append(bitcast[DType.uint32](p.pos.y))
    out.append(bitcast[DType.uint32](p.pos.z))
    out.append(bitcast[DType.uint32](p.age))
    out.append(bitcast[DType.uint32](p.vel.x))
    out.append(bitcast[DType.uint32](p.vel.y))
    out.append(bitcast[DType.uint32](p.vel.z))
    out.append(bitcast[DType.uint32](max(Float32(0.05), p.life)))
    out.append(bitcast[DType.uint32](p.color.x))
    out.append(bitcast[DType.uint32](p.color.y))
    out.append(bitcast[DType.uint32](p.color.z))
    out.append(bitcast[DType.uint32](max(Float32(0.0), p.emissive_boost)))
    out.append(bitcast[DType.uint32](max(Float32(0.01), p.scale_start)))
    out.append(bitcast[DType.uint32](max(Float32(0.0), p.scale_end)))
    out.append(p.mesh_class_id)
    out.append(UInt32(0))


def stage_mesh_particle_instances_persistent(
    mut state: MeshParticleState,
    mesh_particles: List[GpuMeshParticleInstance],
    dt_sec: Float32 = Float32(1.0 / 60.0),
    gravity_y: Float32 = Float32(-9.81),
) -> Tuple[List[UInt32], Int]:
    """Advances existing mesh particles without resetting `age = 0.0`, spawns new instances only for
    untracked bursts, and packs 16-word GPU records preserving age/color/emissive/scale/mesh-class."""
    var dt = max(Float32(0.0), min(Float32(0.25), dt_sec))
    var survivors = List[PersistentMeshParticle](capacity=len(state.particles))
    for i in range(len(state.particles)):
        var p = state.particles[i].copy()
        p.age += dt
        if p.age < p.life:
            p.vel.y += gravity_y * dt
            p.pos = p.pos + p.vel * dt
            survivors.append(p^)
    state.particles = survivors^

    for mi in range(len(mesh_particles)):
        ref mp = mesh_particles[mi]
        var key = mp.element_id if mp.element_id.byte_length() > 0 else ("mesh_p_" + String(mi))
        var existing_n = state.active_count_for(key)
        var target_cnt = max(1, min(32, mp.instance_count))
        if existing_n >= target_cnt:
            continue
        var to_spawn = target_cnt - existing_n
        var life = max(Float32(0.05), mp.lifetime)
        var cls_id = mesh_asset_class_to_id(mp.mesh_asset_class)
        for k in range(to_spawn):
            if len(state.particles) >= AAA_MAX_MESH_PARTICLES:
                break
            var slot_k = existing_n + k
            var frac = Float32(slot_k) / Float32(max(1, target_cnt))
            var spread_x = (frac - Float32(0.5)) * Float32(0.25)
            var spread_z = (((Float32(slot_k * 7) % Float32(11.0)) / Float32(11.0)) - Float32(0.5)) * Float32(0.25)
            state.particles.append(
                PersistentMeshParticle(
                    element_id=key,
                    pos=Vec3(mp.origin.x + spread_x, mp.origin.y, mp.origin.z + spread_z),
                    vel=Vec3(mp.velocity.x + spread_x * Float32(2.0), mp.velocity.y, mp.velocity.z + spread_z * Float32(2.0)),
                    age=Float32(0.0),
                    life=life,
                    color=mp.color,
                    emissive_boost=mp.emissive_boost,
                    scale_start=mp.scale_start,
                    scale_end=mp.scale_end,
                    mesh_class_id=cls_id,
                )
            )

    var total_inst = min(AAA_MAX_MESH_PARTICLES, len(state.particles))
    var out = List[UInt32](capacity=total_inst * AAA_MESH_PARTICLE_WORDS)
    for i in range(total_inst):
        _append_mesh_particle_words(out, state.particles[i])
    return (out^, total_inst)


def stage_mesh_particle_instances_words(mesh_particles: List[GpuMeshParticleInstance]) -> Tuple[List[UInt32], Int]:
    """Stateless 16-word mesh-particle packing helper (for one-shot tests without persistent state)."""
    var tmp = MeshParticleState()
    return stage_mesh_particle_instances_persistent(tmp, mesh_particles, Float32(0.0))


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
    ribbon_state_addr: Int = 0,
    mesh_state_addr: Int = 0,
    ribbon_verts_base_word: Int = 0,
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

    # 2. Stage persistent 8-word ribbon control-point ring history into `rib_pts_off`
    var rib_staged: Tuple[List[UInt32], Int]
    if ribbon_state_addr != 0:
        ref r_state = Pointer[RibbonTrailState, MutAnyOrigin](unsafe_from_address=ribbon_state_addr)[unsafe_offset=0]
        rib_staged = stage_ribbon_control_points_persistent(r_state, frame_ribbon_strips, particle_dt_sec)
    else:
        rib_staged = stage_ribbon_control_points_words(frame_ribbon_strips)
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

    # 3. Stage persistent 16-word mesh particle instances into `mesh_inst_off` (preserving age/color/emissive/class!)
    var mesh_staged: Tuple[List[UInt32], Int]
    if mesh_state_addr != 0:
        ref m_state = Pointer[MeshParticleState, MutAnyOrigin](unsafe_from_address=mesh_state_addr)[unsafe_offset=0]
        mesh_staged = stage_mesh_particle_instances_persistent(m_state, frame_mesh_particles, particle_dt_sec)
    else:
        mesh_staged = stage_mesh_particle_instances_words(frame_mesh_particles)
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

    # 4. Initialize indirect draw args (`[128..143]`) & stage CPU sub-emitter ring triggers (`[144..]`) in `buf_post_scratch`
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
    # Expands dedicated 8-word control points (`rib_pts_off`) into reserved non-overlapping `vfx_ribbon_verts`
    # slice at `ribbon_verts_base_word` + indirect args `[AAA_VFX_RIBBON_IND_WORD..+3]`
    var need_rib_vert_bytes = (ribbon_verts_base_word + n_rib_pts * 16) * 4
    var max_rib_vert_bytes = (ribbon_verts_base_word + AAA_VFX_RIBBON_VERTS_WORDS) * 4
    var has_rib_vert_room = (
        ribbon_verts_base_word >= AAA_POST_BLOOM_BASE
        and n_rib_pts <= AAA_MAX_RIBBON_CTRL_PTS
        and buf_post_scratch.size >= need_rib_vert_bytes
        and buf_post_scratch.size >= max_rib_vert_bytes
    )
    if pipe_ribbon_build != 0 and n_rib_pts > 0 and has_post_scratch and has_rib_vert_room:
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(n_rib_pts)
        push_scratch[1] = bitcast[DType.uint32](cam_pos.x)
        push_scratch[2] = bitcast[DType.uint32](cam_pos.y)
        push_scratch[3] = bitcast[DType.uint32](cam_pos.z)
        push_scratch[4] = UInt32(rib_pts_off)
        push_scratch[5] = UInt32(ribbon_verts_base_word)
        push_scratch[6] = UInt32(AAA_VFX_RIBBON_IND_WORD)
        vk.dispatch_aaa(
            cur_slot, pipe_ribbon_build, pipe_layout, desc_set, push_scratch, (n_rib_pts + 63) // 64, 1
        )

    # Live GPU Multi-Carrier Dispatch 2 (BEFORE `pipe_sim`): `gpu_vfx_mesh_instance_sim_shader`
    # Evaluates CPU-authoritative 16-word mesh particles (`mesh_inst_off`, no GPU double-integration)
    # -> indirect args `[AAA_VFX_MESH_IND_WORD..+4]` + death-boundary sub-emitter ring `[AAA_VFX_SUB_RING_WORD..]`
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
