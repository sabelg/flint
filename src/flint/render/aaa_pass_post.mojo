"""Modular Post-Processing Passes (`aaa_pass_post.mojo`).

Extracted from `FlintAaaVulkanRenderer.render_frame()` to keep `aaa_renderer.mojo`
compact and eliminate per-frame heap allocations across TSR v3, Bokeh DoF, NPR Post FX,
5-Mip Dual-Kawase Bloom, Tile-Max Motion Blur, and 64-Bin Luminance Auto-Exposure!
"""
from std.math import exp2
from std.memory import bitcast
from std.utils import StaticTuple
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vulkan import (
    ACCESS_HOST_READ,
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    PIPELINE_BOTTOM,
    PIPELINE_COMPUTE,
    PIPELINE_HOST,
    PIPELINE_TOP,
    PIPELINE_TRANSFER,
    VulkanGpu,
)
from flint.render.aaa_pass_staging import zero_push_scratch
from flint.render.aaa_post_tsr import (
    AAA_POST_BLOOM_BASE,
    AAA_POST_BLOOM_MIPS,
    AaaPhysicalCamera,
    bloom_mip_word_offset,
    dof_scratch_word_offset,
)


def record_tsr_resolve_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_tsr: Int,
    pipe_layout: Int,
    desc_set: Int,
    buf_post_scratch: GpuBuffer,
    buf_hdr_out: GpuBuffer,
    render_w: Int,
    render_h: Int,
    output_w: Int,
    output_h: Int,
    max_pix: Int,
    frame_index: Int,
    camera_cut: Bool,
    furnace_white_dome: Bool,
    tsr_history_weight: Float32,
    tsr_sharpness: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
) -> Int:
    """Records `FlintTsrV3Resolve` and copies resolved native-resolution HDR back to `buf_hdr_out`.
    Returns `out_ldr_off` word offset inside `buf_history`."""
    var q_tsr = next_q
    if use_prof and q_tsr + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_tsr, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("FlintTsrV3Resolve"), q_tsr))
    var ping_off = max_pix * 16
    var pong_off = max_pix * 20
    var out_ldr_off = max_pix * 24
    var hist_in = ping_off if (frame_index & 1) == 0 else pong_off
    var hist_out = pong_off if (frame_index & 1) == 0 else ping_off
    var eff_hist_w = Float32(0.0) if (camera_cut or furnace_white_dome) else tsr_history_weight

    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(output_w)
    push_scratch[3] = UInt32(output_h)
    push_scratch[4] = bitcast[DType.uint32](eff_hist_w)
    push_scratch[5] = UInt32(hist_in)
    push_scratch[6] = UInt32(hist_out)
    push_scratch[7] = UInt32(AAA_POST_BLOOM_BASE)
    push_scratch[8] = bitcast[DType.uint32](tsr_sharpness)
    vk.dispatch_aaa(
        cur_slot,
        pipe_tsr,
        pipe_layout,
        desc_set,
        push_scratch,
        (output_w + 7) // 8,
        (output_h + 7) // 8,
    )
    vk.memory_barrier2(
        cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ)
    )
    vk.copy_buffer(
        cur_slot,
        buf_post_scratch,
        AAA_POST_BLOOM_BASE * 4,
        buf_hdr_out,
        0,
        output_w * output_h * 8 * 4,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_TRANSFER,
        Int(ACCESS_TRANSFER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
    if use_prof and q_tsr + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_tsr + 1, PIPELINE_BOTTOM)
    return out_ldr_off


def record_bokeh_dof_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_bokeh_dof: Int,
    pipe_layout: Int,
    desc_set: Int,
    output_w: Int,
    output_h: Int,
    max_pix: Int,
    camera_lens: AaaPhysicalCamera,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records Thin-Lens Polygonal Diaphragm Bokeh Depth-of-Field (2-pass CoC + gather)."""
    var q_dof = next_q
    if use_prof and q_dof + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_dof, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("PolygonalBokehDoF"), q_dof))
    var dof_off = dof_scratch_word_offset(max_pix)
    var coc_sc = camera_lens.compute_coc_scale_px(output_h)
    for dof_mode in range(2):
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(output_w)
        push_scratch[1] = UInt32(output_h)
        push_scratch[2] = UInt32(dof_mode)
        push_scratch[3] = UInt32(dof_off)
        push_scratch[4] = bitcast[DType.uint32](camera_lens.focus_distance_m)
        push_scratch[5] = bitcast[DType.uint32](coc_sc)
        push_scratch[6] = bitcast[DType.uint32](camera_lens.max_coc_px)
        push_scratch[7] = bitcast[DType.uint32](Float32(camera_lens.diaphragm_blades))
        vk.dispatch_aaa(
            cur_slot,
            pipe_bokeh_dof,
            pipe_layout,
            desc_set,
            push_scratch,
            (output_w + 7) // 8,
            (output_h + 7) // 8,
        )
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )
    if use_prof and q_dof + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_dof + 1, PIPELINE_BOTTOM)


def record_npr_post_fx_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_npr_post_fx: Int,
    pipe_layout: Int,
    desc_set: Int,
    buf_hdr_out: GpuBuffer,
    buf_post_scratch: GpuBuffer,
    output_w: Int,
    output_h: Int,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records Screen-Space Chromatic-Dispersion Shockwaves & Manga Impact Frame post pass."""
    var q_npf = next_q
    if use_prof and q_npf + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_npf, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("NprShockwaveAndImpactPostFx"), q_npf))
    vk.memory_barrier2(
        cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ)
    )
    vk.copy_buffer(
        cur_slot,
        buf_hdr_out,
        0,
        buf_post_scratch,
        AAA_POST_BLOOM_BASE * 4,
        output_w * output_h * 8 * 4,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_TRANSFER,
        Int(ACCESS_TRANSFER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(output_w)
    push_scratch[1] = UInt32(output_h)
    push_scratch[2] = UInt32(AAA_POST_BLOOM_BASE)
    vk.dispatch_aaa(
        cur_slot,
        pipe_npr_post_fx,
        pipe_layout,
        desc_set,
        push_scratch,
        (output_w + 7) // 8,
        (output_h + 7) // 8,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
    if use_prof and q_npf + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_npf + 1, PIPELINE_BOTTOM)


def record_bloom_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_bloom_down: Int,
    pipe_bloom_up: Int,
    pipe_layout: Int,
    desc_set: Int,
    buf_post_scratch: GpuBuffer,
    output_w: Int,
    output_h: Int,
    max_pix: Int,
    safe_bloom_mip_off: Int,
    bloom_threshold: Float32,
    bloom_intensity: Float32,
    glare_streak_strength: Float32,
    windshield_rain: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
) -> Tuple[Bool, Int, Int]:
    """Records 5-Mip Energy-Conserving Dual-Kawase + Anamorphic HDR Bloom (zero heap allocations).
    Returns `(has_saved_bloom_mip, saved_bm_w, saved_bm_h)`."""
    var q_bl = next_q
    if use_prof and q_bl + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_bl, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("DualKawaseBloom5Mip"), q_bl))

    var mip_w = StaticTuple[Int, AAA_POST_BLOOM_MIPS](fill=0)
    var mip_h = StaticTuple[Int, AAA_POST_BLOOM_MIPS](fill=0)
    var mip_off = StaticTuple[Int, AAA_POST_BLOOM_MIPS](fill=0)
    for m_i in range(AAA_POST_BLOOM_MIPS):
        mip_w[m_i] = max(2, output_w >> (m_i + 1))
        mip_h[m_i] = max(2, output_h >> (m_i + 1))
        mip_off[m_i] = bloom_mip_word_offset(max_pix, m_i)

    for m_i in range(AAA_POST_BLOOM_MIPS):
        var sw = output_w if m_i == 0 else mip_w[m_i - 1]
        var sh = output_h if m_i == 0 else mip_h[m_i - 1]
        var dw = mip_w[m_i]
        var dh = mip_h[m_i]
        var s_off = 0 if m_i == 0 else mip_off[m_i - 1]
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(sw)
        push_scratch[1] = UInt32(sh)
        push_scratch[2] = UInt32(dw)
        push_scratch[3] = UInt32(dh)
        push_scratch[4] = UInt32(1) if m_i == 0 else UInt32(0)
        push_scratch[5] = UInt32(s_off)
        push_scratch[6] = UInt32(mip_off[m_i])
        push_scratch[7] = bitcast[DType.uint32](max(Float32(0.0), bloom_threshold))
        vk.dispatch_aaa(
            cur_slot, pipe_bloom_down, pipe_layout, desc_set, push_scratch, (dw + 7) // 8, (dh + 7) // 8
        )
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )

    for rev_i in range(AAA_POST_BLOOM_MIPS):
        var m_src = (AAA_POST_BLOOM_MIPS - 1) - rev_i
        var sw = mip_w[m_src]
        var sh = mip_h[m_src]
        var is_final = m_src == 0
        var dw = output_w if is_final else mip_w[m_src - 1]
        var dh = output_h if is_final else mip_h[m_src - 1]
        var d_off = 0 if is_final else mip_off[m_src - 1]
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(sw)
        push_scratch[1] = UInt32(sh)
        push_scratch[2] = UInt32(dw)
        push_scratch[3] = UInt32(dh)
        push_scratch[4] = UInt32(1) if is_final else UInt32(0)
        push_scratch[5] = UInt32(mip_off[m_src])
        push_scratch[6] = UInt32(d_off)
        push_scratch[7] = bitcast[DType.uint32](min(Float32(1.0), bloom_intensity))
        push_scratch[8] = UInt32(1) if bloom_threshold > Float32(0.001) else UInt32(0)
        push_scratch[9] = bitcast[DType.uint32](glare_streak_strength)
        push_scratch[10] = UInt32(m_src)
        vk.dispatch_aaa(
            cur_slot, pipe_bloom_up, pipe_layout, desc_set, push_scratch, (dw + 7) // 8, (dh + 7) // 8
        )
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )

    var has_saved = False
    var saved_w = 0
    var saved_h = 0
    if windshield_rain > Float32(0.001) and AAA_POST_BLOOM_MIPS > 1:
        saved_w = mip_w[1]
        saved_h = mip_h[1]
        var bm_bytes = saved_w * saved_h * 16
        if (safe_bloom_mip_off * 4 + bm_bytes) <= buf_post_scratch.size:
            vk.memory_barrier2(
                cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ)
            )
            vk.copy_buffer(
                cur_slot,
                buf_post_scratch,
                mip_off[1] * 4,
                buf_post_scratch,
                safe_bloom_mip_off * 4,
                bm_bytes,
            )
            vk.memory_barrier2(
                cur_slot,
                PIPELINE_TRANSFER,
                Int(ACCESS_TRANSFER_WRITE),
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
            )
            has_saved = True
    if use_prof and q_bl + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_bl + 1, PIPELINE_BOTTOM)
    return (has_saved, saved_w, saved_h)


def record_motion_blur_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_motion_blur: Int,
    pipe_layout: Int,
    desc_set: Int,
    buf_hdr_out: GpuBuffer,
    buf_post_scratch: GpuBuffer,
    output_w: Int,
    output_h: Int,
    motion_blur_shutter: Float32,
    motion_blur_max_px: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records Tile-Max `180°` Rotary-Shutter Motion Blur (`group = 16 x 16`)."""
    var q_mb = next_q
    if use_prof and q_mb + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_mb, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("TileMaxMotionBlur"), q_mb))
    vk.memory_barrier2(
        cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ)
    )
    vk.copy_buffer(
        cur_slot,
        buf_hdr_out,
        0,
        buf_post_scratch,
        AAA_POST_BLOOM_BASE * 4,
        output_w * output_h * 8 * 4,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_TRANSFER,
        Int(ACCESS_TRANSFER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(output_w)
    push_scratch[1] = UInt32(output_h)
    push_scratch[2] = UInt32(AAA_POST_BLOOM_BASE)
    push_scratch[3] = bitcast[DType.uint32](motion_blur_shutter)
    push_scratch[4] = bitcast[DType.uint32](motion_blur_max_px)
    vk.dispatch_aaa(
        cur_slot,
        pipe_motion_blur,
        pipe_layout,
        desc_set,
        push_scratch,
        (output_w + 15) // 16,
        (output_h + 15) // 16,
    )
    if use_prof and q_mb + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_mb + 1, PIPELINE_BOTTOM)
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )


def record_auto_exposure_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_luma_hist: Int,
    pipe_adapt_exp: Int,
    pipe_layout: Int,
    desc_set: Int,
    output_w: Int,
    output_h: Int,
    auto_exposure_speed: Float32,
    auto_exposure_key: Float32,
    ev_compensation: Float32,
    min_auto_exposure: Float32,
    max_auto_exposure: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records GPU 64-Bin Log-Luminance Histogram & Bounded 95%-Trimmed Auto-Exposure."""
    var q_ae = next_q
    if use_prof and q_ae + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_ae, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("LuminanceAutoExposure"), q_ae))
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(output_w)
    push_scratch[1] = UInt32(output_h)
    vk.dispatch_aaa(
        cur_slot,
        pipe_luma_hist,
        pipe_layout,
        desc_set,
        push_scratch,
        (output_w + 7) // 8,
        (output_h + 7) // 8,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(output_w * output_h)
    push_scratch[1] = bitcast[DType.uint32](auto_exposure_speed)
    push_scratch[2] = bitcast[DType.uint32](auto_exposure_key)
    push_scratch[3] = bitcast[DType.uint32](exp2(ev_compensation))
    push_scratch[4] = bitcast[DType.uint32](min_auto_exposure)
    push_scratch[5] = bitcast[DType.uint32](max_auto_exposure)
    vk.dispatch_aaa(cur_slot, pipe_adapt_exp, pipe_layout, desc_set, push_scratch, 1, 1)
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE | PIPELINE_HOST,
        Int(ACCESS_SHADER_READ | ACCESS_HOST_READ),
    )
    if use_prof and q_ae + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_ae + 1, PIPELINE_BOTTOM)
