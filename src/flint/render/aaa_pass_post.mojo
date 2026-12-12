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
    LUT3D_FLAG_CDL_ENABLE,
    bloom_mip_word_offset,
    dof_scratch_word_offset,
    tsr_v4_mip_bias,
)
from flint.render.sketch_effects import (
    FlookLookdevProfile,
    STYLIZED_FX_CHROMATIC_SHADOW,
    STYLIZED_FX_CREASE_INK,
    STYLIZED_FX_CROSS_HATCH,
    STYLIZED_FX_HALFTONE,
    STYLIZED_FX_KUWAHARA,
    STYLIZED_FX_NONE,
    STYLIZED_FX_OBJECT_ANCHORED_HATCH,
    StylizedLookdevConfig,
)
from flint.core.math import Vec3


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


def compute_live_tsr_mip_bias(render_w: Int, output_w: Int, extra_bias: Float32 = -0.42) -> Float32:
    """Computes `FlintTSR v4` resolution-aware texture LOD bias (`log2(render_w / output_w) + extra_bias`)."""
    return tsr_v4_mip_bias(Float32(max(1, render_w)) / Float32(max(1, output_w)), extra_bias)


def record_tsr_v4_image_resolve_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_tsr_v4: Int,
    pipe_layout: Int,
    desc_set: Int,
    render_w: Int,
    render_h: Int,
    output_w: Int,
    output_h: Int,
    reset_history: Bool,
    base_blend_alpha: Float32,
    normal_lock_thresh: Float32,
    jitter_x_px: Float32,
    jitter_y_px: Float32,
    ycocg_gamma: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records image-backed `FlintTSR v4` resolve with Halton unjittering & 3x3 YCoCg variance clipping."""
    var q_tsr4 = next_q
    if use_prof and q_tsr4 + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_tsr4, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("FlintTsrV4ImageResolve"), q_tsr4))
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(output_w)
    push_scratch[1] = UInt32(output_h)
    push_scratch[2] = UInt32(render_w)
    push_scratch[3] = UInt32(render_h)
    push_scratch[4] = UInt32(1) if reset_history else UInt32(0)
    push_scratch[5] = bitcast[DType.uint32](base_blend_alpha)
    push_scratch[6] = bitcast[DType.uint32](normal_lock_thresh)
    push_scratch[7] = bitcast[DType.uint32](jitter_x_px)
    push_scratch[8] = bitcast[DType.uint32](jitter_y_px)
    push_scratch[9] = bitcast[DType.uint32](ycocg_gamma)
    vk.dispatch_aaa(
        cur_slot,
        pipe_tsr_v4,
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
    if use_prof and q_tsr4 + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_tsr4 + 1, PIPELINE_BOTTOM)


def record_tsr_v4_pack_inputs_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_pack: Int,
    pipe_layout: Int,
    desc_set: Int,
    render_w: Int,
    render_h: Int,
    vel_base_word: Int,
    mut push_scratch: List[UInt32],
):
    """Packs render-res `b_hdr` + `b_post` velocity/reactive into `RGBA16F` `VkImage`s for `FlintTSR v4`."""
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(vel_base_word)
    vk.dispatch_aaa(
        cur_slot, pipe_pack, pipe_layout, desc_set, push_scratch, (render_w + 7) // 8, (render_h + 7) // 8
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )


def record_fxaa_spatial_fallback_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_fxaa: Int,
    pipe_layout: Int,
    desc_set: Int,
    output_w: Int,
    output_h: Int,
    edge_threshold: Float32,
    subpix_blend: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records `aaa_fxaa_spatial_fallback_shader` when `tsr_history_weight <= 0.01`."""
    var q_fx = next_q
    if use_prof and q_fx + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_fx, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("FxaaSpatialFallback"), q_fx))
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(output_w)
    push_scratch[1] = UInt32(output_h)
    push_scratch[2] = bitcast[DType.uint32](edge_threshold)
    push_scratch[3] = bitcast[DType.uint32](subpix_blend)
    vk.dispatch_aaa(
        cur_slot, pipe_fxaa, pipe_layout, desc_set, push_scratch, (output_w + 7) // 8, (output_h + 7) // 8
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
    if use_prof and q_fx + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_fx + 1, PIPELINE_BOTTOM)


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


def record_lut3d_grade_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_lut3d_grade: Int,
    pipe_layout: Int,
    desc_set: Int,
    output_w: Int,
    output_h: Int,
    cdl_flags: UInt32,
    lut_slot: Int,
    lut_intensity: Float32,
    cdl_slope: Vec3,
    cdl_offset: Vec3,
    cdl_power: Vec3,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records opt-in Pre-Tonemap ASC-CDL / HDR LUT Grading Pass (`zero-cost early-out when cdl_flags == 0`)."""
    if cdl_flags == UInt32(0) or pipe_lut3d_grade == 0:
        return
    var q_lg = next_q
    if use_prof and q_lg + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_lg, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("Lut3dCdlGrade"), q_lg))
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(output_w)
    push_scratch[1] = UInt32(output_h)
    push_scratch[2] = cdl_flags
    push_scratch[3] = UInt32(max(0, lut_slot)) if lut_slot >= 0 else UInt32(0xFFFF)
    push_scratch[4] = bitcast[DType.uint32](lut_intensity)
    push_scratch[5] = bitcast[DType.uint32](cdl_slope.x)
    push_scratch[6] = bitcast[DType.uint32](cdl_slope.y)
    push_scratch[7] = bitcast[DType.uint32](cdl_slope.z)
    push_scratch[8] = bitcast[DType.uint32](cdl_offset.x)
    push_scratch[9] = bitcast[DType.uint32](cdl_offset.y)
    push_scratch[10] = bitcast[DType.uint32](cdl_offset.z)
    push_scratch[11] = bitcast[DType.uint32](cdl_power.x)
    push_scratch[12] = bitcast[DType.uint32](cdl_power.y)
    push_scratch[13] = bitcast[DType.uint32](cdl_power.z)
    vk.dispatch_aaa(
        cur_slot,
        pipe_lut3d_grade,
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
    if use_prof and q_lg + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_lg + 1, PIPELINE_BOTTOM)


def record_stylized_pre_tsr_passes(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_object_hatch: Int,
    pipe_layout: Int,
    desc_set: Int,
    buf_hdr_out: GpuBuffer,
    buf_post_scratch: GpuBuffer,
    render_w: Int,
    render_h: Int,
    cfg: StylizedLookdevConfig,
    flook: FlookLookdevProfile,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
) -> Bool:
    """Records Pre-TSR Stylized Lookdev 2.0 (`Object-Anchored Triplanar Hatching + Chromatic Shadow + Rim Tint`)
    at native `render_w x render_h` so depth & signed octahedral normal strides match exactly and FlintTSR v3
    temporally anti-aliases strokes! Zero-cost no-op (returns False) when neither flag bit is set."""
    var pre_mask = STYLIZED_FX_OBJECT_ANCHORED_HATCH | STYLIZED_FX_CHROMATIC_SHADOW
    if (cfg.flags & pre_mask) == STYLIZED_FX_NONE or pipe_object_hatch == 0:
        return False

    var copy_bytes = render_w * render_h * 8 * 4
    var gx = (render_w + 7) // 8
    var gy = (render_h + 7) // 8
    var q_oh = next_q
    if use_prof and q_oh + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_oh, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("StylizedPreTsrObjectHatch"), q_oh))

    vk.memory_barrier2(cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ))
    vk.copy_buffer(cur_slot, buf_hdr_out, 0, buf_post_scratch, AAA_POST_BLOOM_BASE * 4, copy_bytes)
    vk.memory_barrier2(cur_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = cfg.flags
    push_scratch[3] = bitcast[DType.uint32](cfg.hatch_strength if cfg.hatch_strength > Float32(0.001) else Float32(0.45))
    push_scratch[4] = bitcast[DType.uint32](flook.object_hatch_scale)
    push_scratch[5] = bitcast[DType.uint32](flook.shadow_tint.x)
    push_scratch[6] = bitcast[DType.uint32](flook.shadow_tint.y)
    push_scratch[7] = bitcast[DType.uint32](flook.shadow_tint.z)
    push_scratch[8] = bitcast[DType.uint32](flook.shadow_tint_strength if flook.shadow_tint_strength > Float32(0.001) else Float32(0.42))
    push_scratch[9] = bitcast[DType.uint32](cfg.ink_color.x)
    push_scratch[10] = bitcast[DType.uint32](cfg.ink_color.y)
    push_scratch[11] = bitcast[DType.uint32](cfg.ink_color.z)
    push_scratch[12] = bitcast[DType.uint32](flook.rim_tint.x)
    push_scratch[13] = bitcast[DType.uint32](flook.rim_tint.y)
    push_scratch[14] = bitcast[DType.uint32](flook.rim_tint.z)
    var rim_s = Float32(0.18) if cfg.has_flag(STYLIZED_FX_CHROMATIC_SHADOW) else Float32(0.0)
    push_scratch[15] = bitcast[DType.uint32](rim_s)
    vk.dispatch_aaa(cur_slot, pipe_object_hatch, pipe_layout, desc_set, push_scratch, gx, gy)
    vk.memory_barrier2(cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
    if use_prof and q_oh + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_oh + 1, PIPELINE_BOTTOM)
    return True


def record_stylized_lookdev_passes(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_kuwahara: Int,
    pipe_crease_ink: Int,
    pipe_hatch_halftone: Int,
    pipe_layout: Int,
    desc_set: Int,
    buf_hdr_out: GpuBuffer,
    buf_post_scratch: GpuBuffer,
    render_w: Int,
    render_h: Int,
    output_w: Int,
    output_h: Int,
    cfg: StylizedLookdevConfig,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Records opt-in Stylized Lookdev Chain (`Kuwahara -> Crease Ink -> Cross-Hatch/Halftone`)
    ping-ponging `buf_hdr_out <-> buf_post_scratch[AAA_POST_BLOOM_BASE]`.
    Zero-cost early-out when `cfg.flags == 0` so default golden renders stay bit-exact!"""
    var fx_mask = (
        STYLIZED_FX_KUWAHARA
        | STYLIZED_FX_CREASE_INK
        | STYLIZED_FX_CROSS_HATCH
        | STYLIZED_FX_HALFTONE
    )
    if (cfg.flags & fx_mask) == STYLIZED_FX_NONE:
        return
    var copy_bytes = output_w * output_h * 8 * 4
    var gx = (output_w + 7) // 8
    var gy = (output_h + 7) // 8

    # 1. Anisotropic Kuwahara painterly filter
    if cfg.has_flag(STYLIZED_FX_KUWAHARA) and pipe_kuwahara != 0 and cfg.kuwahara_strength > Float32(0.001):
        var q_k = next_q
        if use_prof and q_k + 1 < q_limit:
            vk.write_timestamp(cur_slot, q_k, PIPELINE_TOP)
            next_q += 2
            prof_pairs.append((String("StylizedKuwahara"), q_k))
        vk.memory_barrier2(cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ))
        vk.copy_buffer(cur_slot, buf_hdr_out, 0, buf_post_scratch, AAA_POST_BLOOM_BASE * 4, copy_bytes)
        vk.memory_barrier2(cur_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(output_w)
        push_scratch[1] = UInt32(output_h)
        push_scratch[2] = cfg.flags
        push_scratch[3] = bitcast[DType.uint32](cfg.kuwahara_strength)
        push_scratch[4] = bitcast[DType.uint32](Float32(cfg.kuwahara_radius_px))
        push_scratch[5] = bitcast[DType.uint32](cfg.kuwahara_anisotropy)
        push_scratch[6] = bitcast[DType.uint32](cfg.kuwahara_sharpness)
        vk.dispatch_aaa(cur_slot, pipe_kuwahara, pipe_layout, desc_set, push_scratch, gx, gy)
        vk.memory_barrier2(cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
        if use_prof and q_k + 1 < q_limit:
            vk.write_timestamp(cur_slot, q_k + 1, PIPELINE_BOTTOM)

    # 2. Screen-Space Depth + Normal + VisBuffer-ID Crease & Silhouette Ink
    if cfg.has_flag(STYLIZED_FX_CREASE_INK) and pipe_crease_ink != 0 and cfg.ink_strength > Float32(0.001):
        var q_i = next_q
        if use_prof and q_i + 1 < q_limit:
            vk.write_timestamp(cur_slot, q_i, PIPELINE_TOP)
            next_q += 2
            prof_pairs.append((String("StylizedCreaseInk"), q_i))
        vk.memory_barrier2(cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ))
        vk.copy_buffer(cur_slot, buf_hdr_out, 0, buf_post_scratch, AAA_POST_BLOOM_BASE * 4, copy_bytes)
        vk.memory_barrier2(cur_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(output_w)
        push_scratch[1] = UInt32(output_h)
        push_scratch[2] = cfg.flags
        push_scratch[3] = bitcast[DType.uint32](cfg.ink_strength)
        push_scratch[4] = bitcast[DType.uint32](cfg.ink_depth_thresh)
        push_scratch[5] = bitcast[DType.uint32](cfg.ink_normal_thresh)
        push_scratch[6] = bitcast[DType.uint32](cfg.ink_thickness_px)
        push_scratch[7] = bitcast[DType.uint32](cfg.ink_color.x)
        push_scratch[8] = bitcast[DType.uint32](cfg.ink_color.y)
        push_scratch[9] = bitcast[DType.uint32](cfg.ink_color.z)
        push_scratch[10] = UInt32(1) if cfg.ink_use_visbuffer_id else UInt32(0)
        push_scratch[11] = UInt32(render_w)
        push_scratch[12] = UInt32(render_h)
        vk.dispatch_aaa(cur_slot, pipe_crease_ink, pipe_layout, desc_set, push_scratch, gx, gy)
        vk.memory_barrier2(cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
        if use_prof and q_i + 1 < q_limit:
            vk.write_timestamp(cur_slot, q_i + 1, PIPELINE_BOTTOM)

    # 3. Cross-Hatching & Rotated Ben-Day Halftone
    if (
        (cfg.has_flag(STYLIZED_FX_CROSS_HATCH) or cfg.has_flag(STYLIZED_FX_HALFTONE))
        and pipe_hatch_halftone != 0
    ):
        var q_h = next_q
        if use_prof and q_h + 1 < q_limit:
            vk.write_timestamp(cur_slot, q_h, PIPELINE_TOP)
            next_q += 2
            prof_pairs.append((String("StylizedHatchHalftone"), q_h))
        vk.memory_barrier2(cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ))
        vk.copy_buffer(cur_slot, buf_hdr_out, 0, buf_post_scratch, AAA_POST_BLOOM_BASE * 4, copy_bytes)
        vk.memory_barrier2(cur_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(output_w)
        push_scratch[1] = UInt32(output_h)
        push_scratch[2] = cfg.flags
        push_scratch[3] = bitcast[DType.uint32](cfg.hatch_strength)
        push_scratch[4] = bitcast[DType.uint32](cfg.hatch_density)
        push_scratch[5] = bitcast[DType.uint32](cfg.halftone_strength)
        push_scratch[6] = bitcast[DType.uint32](cfg.halftone_dot_scale)
        push_scratch[7] = bitcast[DType.uint32](cfg.paper_tint.x)
        push_scratch[8] = bitcast[DType.uint32](cfg.paper_tint.y)
        push_scratch[9] = bitcast[DType.uint32](cfg.paper_tint.z)
        vk.dispatch_aaa(cur_slot, pipe_hatch_halftone, pipe_layout, desc_set, push_scratch, gx, gy)
        vk.memory_barrier2(cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
        if use_prof and q_h + 1 < q_limit:
            vk.write_timestamp(cur_slot, q_h + 1, PIPELINE_BOTTOM)
