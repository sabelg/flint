"""Modular Post-Processing Passes (`aaa_pass_post.mojo`).

Extracted from `FlintAaaVulkanRenderer.render_frame()` to keep `aaa_renderer.mojo`
compact and eliminate per-frame heap allocations across TSR v3, Bokeh DoF, NPR Post FX,
5-Mip Dual-Kawase Bloom, Tile-Max Motion Blur, and 64-Bin Luminance Auto-Exposure!
"""
from std.math import exp2
from std.memory import bitcast
from std.utils import StaticTuple
from flint.camera.physical import CameraOpticsPacket
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vulkan import (
    ACCESS_HOST_READ,
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    LAYOUT_GENERAL,
    LAYOUT_SHADER_READ_ONLY,
    LAYOUT_UNDEFINED,
    PIPELINE_BOTTOM,
    PIPELINE_COMPUTE,
    PIPELINE_HOST,
    PIPELINE_TOP,
    PIPELINE_TRANSFER,
    VulkanGpu,
    VulkanImage,
)
from flint.render.aaa_pass_staging import zero_push_scratch
from flint.render.aaa_visbuffer import BIND_AAA_HDR_OUT, BIND_AAA_POST_SCRATCH
from flint.render.aaa_post_tsr import (
    AAA_POST_BLOOM_BASE,
    AAA_POST_BLOOM_MIPS,
    FORMAT_B10G11R11_UFLOAT_PACK32,
    LUT3D_FLAG_CDL_ENABLE,
    bloom_mip_word_offset,
    camera_optics_coc_scale_px,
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


struct PostPingPongDescriptors(Copyable, Movable):
    """Descriptor-binding ping-pong pair eliminating full-screen `vkCmdCopyBuffer` copies (`66-265 MB`/pass)
    across NPR Post FX, Stylized Lookdev (Kuwahara/Crease Ink/Hatch), and Tile-Max Motion Blur.
      - `desc_set_a`: `BIND_AAA_HDR_OUT -> buf_a`, `BIND_AAA_POST_SCRATCH -> buf_b`
      - `desc_set_b`: `BIND_AAA_HDR_OUT -> buf_b`, `BIND_AAA_POST_SCRATCH -> buf_a`
    Each pass reads `BIND_AAA_POST_SCRATCH` and writes `BIND_AAA_HDR_OUT`, then swaps parity with zero copies."""

    var desc_set_a: Int
    var desc_set_b: Int
    var parity: Int

    def __init__(out self, desc_set_a: Int = 0, desc_set_b: Int = 0):
        self.desc_set_a = desc_set_a
        self.desc_set_b = desc_set_b
        self.parity = 0

    def is_valid(self) -> Bool:
        return self.desc_set_a != 0 and self.desc_set_b != 0

    def current_desc_set(self) -> Int:
        return self.desc_set_a if (self.parity & 1) == 0 else self.desc_set_b

    def alternate_desc_set(self) -> Int:
        return self.desc_set_b if (self.parity & 1) == 0 else self.desc_set_a

    def swap(mut self):
        self.parity = (self.parity + 1) & 1

    @staticmethod
    def bind_pair(
        mut vk: VulkanGpu,
        desc_set_a: Int,
        desc_set_b: Int,
        buf_hdr_a: GpuBuffer,
        buf_hdr_b: GpuBuffer,
    ) -> PostPingPongDescriptors:
        """Binds swapped HDR/Post SSBO pairs onto `(desc_set_a, desc_set_b)` for zero-copy ping-pong."""
        if desc_set_a != 0 and buf_hdr_a.size > 0 and buf_hdr_b.size > 0:
            vk.write_descriptor(desc_set_a, BIND_AAA_HDR_OUT, buf_hdr_a)
            vk.write_descriptor(desc_set_a, BIND_AAA_POST_SCRATCH, buf_hdr_b)
        if desc_set_b != 0 and buf_hdr_a.size > 0 and buf_hdr_b.size > 0:
            vk.write_descriptor(desc_set_b, BIND_AAA_HDR_OUT, buf_hdr_b)
            vk.write_descriptor(desc_set_b, BIND_AAA_POST_SCRATCH, buf_hdr_a)
        return PostPingPongDescriptors(desc_set_a, desc_set_b)


def compute_live_tsr_mip_bias(render_w: Int, output_w: Int, extra_bias: Float32 = -0.42) -> Float32:
    """Computes `FlintTSR v4` resolution-aware texture LOD bias (`log2(render_w / output_w) + extra_bias`)."""
    return tsr_v4_mip_bias(Float32(max(1, render_w)) / Float32(max(1, output_w)), extra_bias)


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
    emit_trailing_barrier: Bool = False,
):
    """Packs render-res `b_hdr` + `b_post` velocity/reactive into `B10G11R11`/`RGBA16F` `VkImage`s
    for `FlintTSR v4`. Trailing `COMPUTE -> COMPUTE` barrier is omitted by default because the render
    graph emits the consumer SSA barrier before `TsrV4ImageResolve`."""
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(render_w)
    push_scratch[1] = UInt32(render_h)
    push_scratch[2] = UInt32(vel_base_word)
    vk.dispatch_aaa(
        cur_slot, pipe_pack, pipe_layout, desc_set, push_scratch, (render_w + 7) // 8, (render_h + 7) // 8
    )
    if emit_trailing_barrier:
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )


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
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    emit_trailing_barrier: Bool = False,
):
    """Profiled overload of `record_tsr_v4_pack_inputs_pass` recording `FlintTsrV4PackInputs`
    timestamps (`PIPELINE_COMPUTE` -> `PIPELINE_BOTTOM`)."""
    var q_pk = next_q
    if use_prof and q_pk + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_pk, PIPELINE_COMPUTE)
        next_q += 2
        prof_pairs.append((String("FlintTsrV4PackInputs"), q_pk))
    record_tsr_v4_pack_inputs_pass(
        vk, cur_slot, pipe_pack, pipe_layout, desc_set, render_w, render_h, vel_base_word, push_scratch, emit_trailing_barrier
    )
    if use_prof and q_pk + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_pk + 1, PIPELINE_BOTTOM)


def record_tsr_v4_rcas_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_rcas: Int,
    pipe_layout: Int,
    desc_set: Int,
    output_w: Int,
    output_h: Int,
    rcas_sharpness: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    emit_trailing_barrier: Bool = False,
):
    """Records dedicated output-res post-resolve RCAS pass (`aaa_tsr_v4_rcas_pass_shader`, #007).
    Reads converged unsharpened output-res neighbors from `BIND_TSR4_OUT_IMG` (`tsr4_hist` in
    `LAYOUT_GENERAL`) and writes sharpened RGB into `b_hdr[0..2]` without modifying `tsr4_hist`.
    Trailing `COMPUTE -> COMPUTE` barrier is omitted by default because the render graph emits the
    consumer SSA barrier before `Bloom` (and `record_bokeh_dof_pass` emits its own leading barrier)."""
    if pipe_rcas == 0 or rcas_sharpness <= Float32(0.001):
        return
    var q_rc = next_q
    if use_prof and q_rc + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_rc, PIPELINE_COMPUTE)
        next_q += 2
        prof_pairs.append((String("FlintTsrV4RcasPass"), q_rc))
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(output_w)
    push_scratch[1] = UInt32(output_h)
    push_scratch[2] = bitcast[DType.uint32](max(Float32(0.0), min(Float32(1.0), rcas_sharpness)))
    vk.dispatch_aaa(
        cur_slot, pipe_rcas, pipe_layout, desc_set, push_scratch, (output_w + 7) // 8, (output_h + 7) // 8
    )
    if emit_trailing_barrier:
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )
    if use_prof and q_rc + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_rc + 1, PIPELINE_BOTTOM)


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
    render_w: Int = 0,
    render_h: Int = 0,
):
    """Records `aaa_fxaa_upscale_spatial_fallback_shader` when `tsr_history_weight <= 0.01` (supports `tsr_scale < 1.0`)."""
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
    push_scratch[4] = UInt32(render_w if render_w > 0 else output_w)
    push_scratch[5] = UInt32(render_h if render_h > 0 else output_h)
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
    camera_optics: CameraOpticsPacket,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    aperture_blades: Int = 6,
    blade_curvature: Float32 = Float32(0.0),
    max_coc_px: Float32 = Float32(8.0),
):
    """Records Thin-Lens Polygonal Diaphragm Bokeh Depth-of-Field (2-pass CoC + gather)
    directly from canonical `CameraOpticsPacket` (#096)."""
    var q_dof = next_q
    if use_prof and q_dof + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_dof, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("PolygonalBokehDoF"), q_dof))
    var dof_off = dof_scratch_word_offset(max_pix)
    var coc_sc = camera_optics_coc_scale_px(camera_optics, output_h)
    var eff_blades = Float32(max(5, min(12, aperture_blades)))
    # Leading compute barrier ensures preceding RCAS / TSR writes to `b_hdr` are visible to DoF CoC pass
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ),
    )
    for dof_mode in range(2):
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(output_w)
        push_scratch[1] = UInt32(output_h)
        push_scratch[2] = UInt32(dof_mode)
        push_scratch[3] = UInt32(dof_off)
        push_scratch[4] = bitcast[DType.uint32](camera_optics.focus_distance_m)
        push_scratch[5] = bitcast[DType.uint32](coc_sc)
        push_scratch[6] = bitcast[DType.uint32](max(Float32(1.0), max_coc_px))
        push_scratch[7] = bitcast[DType.uint32](eff_blades)
        push_scratch[8] = bitcast[DType.uint32](max(Float32(0.0), min(Float32(1.0), blade_curvature)))
        vk.dispatch_aaa(
            cur_slot,
            pipe_bokeh_dof,
            pipe_layout,
            desc_set,
            push_scratch,
            (output_w + 7) // 8,
            (output_h + 7) // 8,
        )
        if dof_mode == 0:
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
    desc_set_ping_pong: Int = 0,
    src_word_offset: Int = -1,
):
    """Records Screen-Space Chromatic-Dispersion Shockwaves & Manga Impact Frame post pass.
    When `desc_set_ping_pong != 0`, uses zero-copy descriptor-binding ping-pong (skips the
    full-screen `vkCmdCopyBuffer` completely!)."""
    var q_npf = next_q
    if use_prof and q_npf + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_npf, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("NprShockwaveAndImpactPostFx"), q_npf))
    var eff_desc = desc_set_ping_pong if desc_set_ping_pong != 0 else desc_set
    var eff_src_off = (0 if src_word_offset < 0 else src_word_offset) if desc_set_ping_pong != 0 else AAA_POST_BLOOM_BASE
    if desc_set_ping_pong == 0:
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
    push_scratch[2] = UInt32(eff_src_off)
    vk.dispatch_aaa(
        cur_slot,
        pipe_npr_post_fx,
        pipe_layout,
        eff_desc,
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
    pipe_bloom_down_from_post: Int = 0,
) -> Tuple[Bool, Int, Int]:
    """Records 5-Mip Energy-Conserving Dual-Kawase + Anamorphic HDR Bloom (zero heap allocations).
    Supports specialized `pipe_bloom_down_from_post` for mips 1..4 and omits the redundant trailing
    `COMPUTE -> COMPUTE` barrier on the final upsample (render graph emits the consumer barrier).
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
        var down_pipe = pipe_bloom_down if (m_i == 0 or pipe_bloom_down_from_post == 0) else pipe_bloom_down_from_post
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
            cur_slot, down_pipe, pipe_layout, desc_set, push_scratch, (dw + 7) // 8, (dh + 7) // 8
        )
        # Disjoint mip write -> next mip read (only SHADER_READ needed; avoids false WAW stall)
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ),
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
        # Omit redundant trailing COMPUTE -> COMPUTE barrier after final composite (render graph owns it)
        if not is_final:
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
                Int(ACCESS_SHADER_READ),
            )
            has_saved = True
    if use_prof and q_bl + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_bl + 1, PIPELINE_BOTTOM)
    return (has_saved, saved_w, saved_h)


def record_bloom_image_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_prefilter: Int,
    pipe_down: Int,
    pipe_up_mip: Int,
    pipe_up_hdr: Int,
    pipe_layout: Int,
    desc_sets_down: List[Int],
    desc_sets_up: List[Int],
    bloom_mip_img: VulkanImage,
    output_w: Int,
    output_h: Int,
    bloom_threshold: Float32,
    bloom_intensity: Float32,
    glare_streak_strength: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
) -> Bool:
    """Records Hardware-TMU `B10G11R11_UFLOAT_PACK32` (`4 B/px`) 5-Mip Dual-Kawase Image Bloom!
    Uses `OpImageSampleExplicitLod` (`VK_FILTER_LINEAR`) + per-mip `transition_image_mip_range`
    barriers with ZERO `vkCmdCopyBuffer` copies and ZERO redundant trailing barriers."""
    _ = FORMAT_B10G11R11_UFLOAT_PACK32
    if (
        pipe_prefilter == 0
        or pipe_down == 0
        or pipe_up_mip == 0
        or pipe_up_hdr == 0
        or bloom_mip_img.image == 0
        or len(desc_sets_down) < AAA_POST_BLOOM_MIPS
        or len(desc_sets_up) < AAA_POST_BLOOM_MIPS
    ):
        return False

    var q_bl = next_q
    if use_prof and q_bl + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_bl, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("DualKawaseBloomImageR11G11B10F"), q_bl))

    var mip_w = StaticTuple[Int, AAA_POST_BLOOM_MIPS](fill=0)
    var mip_h = StaticTuple[Int, AAA_POST_BLOOM_MIPS](fill=0)
    for m_i in range(AAA_POST_BLOOM_MIPS):
        mip_w[m_i] = max(2, output_w >> (m_i + 1))
        mip_h[m_i] = max(2, output_h >> (m_i + 1))

    # Transition full mip chain to GENERAL for storage writes
    vk.transition_image_mip_range(
        cur_slot,
        bloom_mip_img,
        0,
        AAA_POST_BLOOM_MIPS,
        LAYOUT_UNDEFINED,
        LAYOUT_GENERAL,
        PIPELINE_COMPUTE,
        0,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
    )

    # Mip 0 prefilter: b_hdr -> bloom_mip_img[0] (Karis + soft-knee)
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(output_w)
    push_scratch[1] = UInt32(output_h)
    push_scratch[2] = UInt32(mip_w[0])
    push_scratch[3] = UInt32(mip_h[0])
    push_scratch[4] = bitcast[DType.uint32](max(Float32(0.0), bloom_threshold))
    vk.dispatch_aaa(
        cur_slot, pipe_prefilter, pipe_layout, desc_sets_down[0], push_scratch, (mip_w[0] + 7) // 8, (mip_h[0] + 7) // 8
    )

    # Mips 1..4 hardware-TMU bilinear downsample
    for m_i in range(1, AAA_POST_BLOOM_MIPS):
        vk.transition_image_mip_range(
            cur_slot,
            bloom_mip_img,
            m_i - 1,
            1,
            LAYOUT_GENERAL,
            LAYOUT_SHADER_READ_ONLY,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ),
        )
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(mip_w[m_i - 1])
        push_scratch[1] = UInt32(mip_h[m_i - 1])
        push_scratch[2] = UInt32(mip_w[m_i])
        push_scratch[3] = UInt32(mip_h[m_i])
        push_scratch[4] = bitcast[DType.uint32](Float32(0.0))
        vk.dispatch_aaa(
            cur_slot, pipe_down, pipe_layout, desc_sets_down[m_i], push_scratch, (mip_w[m_i] + 7) // 8, (mip_h[m_i] + 7) // 8
        )

    # Transition coarsest mip to SHADER_READ_ONLY for upsample chain
    vk.transition_image_mip_range(
        cur_slot,
        bloom_mip_img,
        AAA_POST_BLOOM_MIPS - 1,
        1,
        LAYOUT_GENERAL,
        LAYOUT_SHADER_READ_ONLY,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ),
    )

    # Upsample chain (mip 4 -> 3 -> 2 -> 1 -> 0 -> composite into b_hdr)
    for rev_i in range(AAA_POST_BLOOM_MIPS):
        var m_src = (AAA_POST_BLOOM_MIPS - 1) - rev_i
        var is_final = m_src == 0
        var dw = output_w if is_final else mip_w[m_src - 1]
        var dh = output_h if is_final else mip_h[m_src - 1]
        if not is_final:
            vk.transition_image_mip_range(
                cur_slot,
                bloom_mip_img,
                m_src - 1,
                1,
                LAYOUT_SHADER_READ_ONLY,
                LAYOUT_GENERAL,
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_READ),
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
            )
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(mip_w[m_src])
        push_scratch[1] = UInt32(mip_h[m_src])
        push_scratch[2] = UInt32(dw)
        push_scratch[3] = UInt32(dh)
        push_scratch[4] = bitcast[DType.uint32](Float32(0.0))
        push_scratch[5] = bitcast[DType.uint32](min(Float32(1.0), bloom_intensity))
        push_scratch[6] = UInt32(1) if bloom_threshold > Float32(0.001) else UInt32(0)
        push_scratch[7] = bitcast[DType.uint32](glare_streak_strength)
        push_scratch[8] = UInt32(m_src)
        var up_pipe = pipe_up_hdr if is_final else pipe_up_mip
        vk.dispatch_aaa(
            cur_slot, up_pipe, pipe_layout, desc_sets_up[m_src], push_scratch, (dw + 7) // 8, (dh + 7) // 8
        )
        if not is_final:
            vk.transition_image_mip_range(
                cur_slot,
                bloom_mip_img,
                m_src - 1,
                1,
                LAYOUT_GENERAL,
                LAYOUT_SHADER_READ_ONLY,
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_WRITE),
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_READ),
            )

    if use_prof and q_bl + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_bl + 1, PIPELINE_BOTTOM)
    return True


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
    desc_set_ping_pong: Int = 0,
    src_word_offset: Int = -1,
):
    """Records Tile-Max `180°` Rotary-Shutter Motion Blur (`group = 8 x 8` = 2 Blackwell warps).
    When `desc_set_ping_pong != 0`, uses zero-copy descriptor-binding ping-pong (skips `vkCmdCopyBuffer`!)."""
    var q_mb = next_q
    if use_prof and q_mb + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_mb, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("TileMaxMotionBlur"), q_mb))
    var eff_desc = desc_set_ping_pong if desc_set_ping_pong != 0 else desc_set
    var eff_src_off = (0 if src_word_offset < 0 else src_word_offset) if desc_set_ping_pong != 0 else AAA_POST_BLOOM_BASE
    if desc_set_ping_pong == 0:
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
    push_scratch[2] = UInt32(eff_src_off)
    push_scratch[3] = bitcast[DType.uint32](motion_blur_shutter)
    push_scratch[4] = bitcast[DType.uint32](motion_blur_max_px)
    vk.dispatch_aaa(
        cur_slot,
        pipe_motion_blur,
        pipe_layout,
        eff_desc,
        push_scratch,
        (output_w + 7) // 8,
        (output_h + 7) // 8,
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
    desc_set_ping_pong: Int = 0,
) -> Bool:
    """Records Pre-TSR Stylized Lookdev 2.0 (`Object-Anchored Triplanar Hatching + Chromatic Shadow + Rim Tint`)
    at native `render_w x render_h` so depth & signed octahedral normal strides match exactly and FlintTSR v3
    temporally anti-aliases strokes! Zero-cost no-op (returns False) when neither flag bit is set.
    When `desc_set_ping_pong != 0`, uses zero-copy descriptor-binding ping-pong (skips `vkCmdCopyBuffer`!)."""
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

    var eff_desc = desc_set_ping_pong if desc_set_ping_pong != 0 else desc_set
    if desc_set_ping_pong == 0:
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
    vk.dispatch_aaa(cur_slot, pipe_object_hatch, pipe_layout, eff_desc, push_scratch, gx, gy)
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
    desc_set_ping_pong: Int = 0,
):
    """Records opt-in Stylized Lookdev Chain (`Kuwahara -> Crease Ink -> Cross-Hatch/Halftone`).
    When `desc_set_ping_pong != 0`, uses zero-copy descriptor-binding ping-pong alternating
    `(desc_set_ping_pong <-> desc_set)` across active passes with ZERO `vkCmdCopyBuffer` copies!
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
    var use_pp = desc_set_ping_pong != 0
    var pp = PostPingPongDescriptors(desc_set_ping_pong, desc_set)

    # 1. Anisotropic Kuwahara painterly filter
    if cfg.has_flag(STYLIZED_FX_KUWAHARA) and pipe_kuwahara != 0 and cfg.kuwahara_strength > Float32(0.001):
        var q_k = next_q
        if use_prof and q_k + 1 < q_limit:
            vk.write_timestamp(cur_slot, q_k, PIPELINE_TOP)
            next_q += 2
            prof_pairs.append((String("StylizedKuwahara"), q_k))
        var ds_k = pp.current_desc_set() if use_pp else desc_set
        if not use_pp:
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
        vk.dispatch_aaa(cur_slot, pipe_kuwahara, pipe_layout, ds_k, push_scratch, gx, gy)
        vk.memory_barrier2(cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
        if use_pp:
            pp.swap()
        if use_prof and q_k + 1 < q_limit:
            vk.write_timestamp(cur_slot, q_k + 1, PIPELINE_BOTTOM)

    # 2. Screen-Space Depth + Normal + VisBuffer-ID Crease & Silhouette Ink
    if cfg.has_flag(STYLIZED_FX_CREASE_INK) and pipe_crease_ink != 0 and cfg.ink_strength > Float32(0.001):
        var q_i = next_q
        if use_prof and q_i + 1 < q_limit:
            vk.write_timestamp(cur_slot, q_i, PIPELINE_TOP)
            next_q += 2
            prof_pairs.append((String("StylizedCreaseInk"), q_i))
        var ds_i = pp.current_desc_set() if use_pp else desc_set
        if not use_pp:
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
        vk.dispatch_aaa(cur_slot, pipe_crease_ink, pipe_layout, ds_i, push_scratch, gx, gy)
        vk.memory_barrier2(cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
        if use_pp:
            pp.swap()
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
        var ds_h = pp.current_desc_set() if use_pp else desc_set
        if not use_pp:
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
        vk.dispatch_aaa(cur_slot, pipe_hatch_halftone, pipe_layout, ds_h, push_scratch, gx, gy)
        vk.memory_barrier2(cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
        if use_pp:
            pp.swap()
        if use_prof and q_h + 1 < q_limit:
            vk.write_timestamp(cur_slot, q_h + 1, PIPELINE_BOTTOM)
