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
    PIPELINE_BOTTOM,
    PIPELINE_COMPUTE,
    PIPELINE_HOST,
    PIPELINE_TOP,
    PIPELINE_TRANSFER,
    VulkanGpu,
)
from flint.render.aaa_pass_staging import zero_push_scratch
from flint.render.spirv import AaaSpirvModule, IMAGE_FORMAT_RGBA16F, MODEL_GL_COMPUTE
from flint.render.aaa_post_tsr import (
    AAA_POST_BLOOM_BASE,
    AAA_POST_BLOOM_MIPS,
    BIND_TSR4_CUR_TEX,
    BIND_TSR4_HDR,
    BIND_TSR4_OUT_IMG,
    LUT3D_FLAG_CDL_ENABLE,
    TSR4_PUSH_WORDS,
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


def compute_live_tsr_mip_bias(render_w: Int, output_w: Int, extra_bias: Float32 = -0.42) -> Float32:
    """Computes `FlintTSR v4` resolution-aware texture LOD bias (`log2(render_w / output_w) + extra_bias`)."""
    return tsr_v4_mip_bias(Float32(max(1, render_w)) / Float32(max(1, output_w)), extra_bias)


def aaa_fxaa_upscale_spatial_fallback_shader() -> List[UInt32]:
    """Full 3x3 FXAA 3.11 luma edge-detect spatial AA + bilinear upscale fallback when TSR history is disabled,
    running cleanly even when `tsr_scale < 1.0` (`render_w < output_w`).
    Samples all 9 taps (M, N, S, E, W, NW, NE, SW, SE), computes full 3x3 Sobel orientation + gradient side
    selection + 2-step edge endpoint span blend + FXAA 3.11 cubic smoothstep subpixel anti-aliasing.
    Shares `BIND_TSR4_*` layout (`tex_cur` at 2, `img_out` at 6, `b_hdr` at 0).
    Push[0]=output_w, Push[1]=output_h, Push[2]=edge_threshold_bits, Push[3]=subpix_blend_bits,
    Push[4]=render_w (0 -> output_w), Push[5]=render_h (0 -> output_h)."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=TSR4_PUSH_WORDS)
    var b_hdr = s.buffer(BIND_TSR4_HDR)
    var tex_src = s.sampled_image_2d(BIND_TSR4_CUR_TEX)
    var img_dst = s.storage_image_2d(BIND_TSR4_OUT_IMG, format=IMAGE_FORMAT_RGBA16F)

    var dx = s.invocation_axis(0)
    var dy = s.invocation_axis(1)
    var w = s.push_word(0)
    var h = s.push_word(1)
    var edge_th = s.nmax(s.float(0.02), s.push_float(2))
    var subpix = s.nclamp(s.push_float(3), s.float(0.0), s.float(1.0))
    var rw_in = s.push_word(4)
    var rh_in = s.push_word(5)
    var rw = s.select_u(s.ine(rw_in, s.uint(0)), rw_in, w)
    var rh = s.select_u(s.ine(rh_in, s.uint(0)), rh_in, h)
    s.return_if(s.logical_or(s.uge(dx, w), s.uge(dy, h)))

    var frw = s.float_from_uint(rw)
    var frh = s.float_from_uint(rh)
    var iw_out = s.fdiv(s.float(1.0), s.float_from_uint(w))
    var ih_out = s.fdiv(s.float(1.0), s.float_from_uint(h))
    var u_out = s.fmul(s.fadd(s.float_from_uint(dx), s.float(0.5)), iw_out)
    var v_out = s.fmul(s.fadd(s.float_from_uint(dy), s.float(0.5)), ih_out)
    # Map into active `[0..rw, 0..rh]` subrect of full-capacity `output_w x output_h` `tsr4_cur_img` (#007)
    var u_lo = s.fmul(s.float(0.5), iw_out)
    var v_lo = s.fmul(s.float(0.5), ih_out)
    var u_hi = s.nmax(u_lo, s.fmul(s.fsub(frw, s.float(0.5)), iw_out))
    var v_hi = s.nmax(v_lo, s.fmul(s.fsub(frh, s.float(0.5)), ih_out))
    var u = s.nclamp(s.fmul(u_out, s.fmul(frw, iw_out)), u_lo, u_hi)
    var v = s.nclamp(s.fmul(v_out, s.fmul(frh, ih_out)), v_lo, v_hi)
    var iw_src = iw_out
    var ih_src = ih_out
    var u_w = s.nclamp(s.fsub(u, iw_src), u_lo, u_hi)
    var u_e = s.nclamp(s.fadd(u, iw_src), u_lo, u_hi)
    var v_n = s.nclamp(s.fsub(v, ih_src), v_lo, v_hi)
    var v_s = s.nclamp(s.fadd(v, ih_src), v_lo, v_hi)

    # Full 3x3 neighborhood fetch (M, N, S, E, W, NW, NE, SW, SE)
    var cm = s.sample_2d_lod(tex_src, s.vec2(u, v), s.float(0.0))
    var cn = s.sample_2d_lod(tex_src, s.vec2(u, v_n), s.float(0.0))
    var cs = s.sample_2d_lod(tex_src, s.vec2(u, v_s), s.float(0.0))
    var ce = s.sample_2d_lod(tex_src, s.vec2(u_e, v), s.float(0.0))
    var cw = s.sample_2d_lod(tex_src, s.vec2(u_w, v), s.float(0.0))
    var cnw = s.sample_2d_lod(tex_src, s.vec2(u_w, v_n), s.float(0.0))
    var cne = s.sample_2d_lod(tex_src, s.vec2(u_e, v_n), s.float(0.0))
    var csw = s.sample_2d_lod(tex_src, s.vec2(u_w, v_s), s.float(0.0))
    var cse = s.sample_2d_lod(tex_src, s.vec2(u_e, v_s), s.float(0.0))

    # Perceptual tone-compressed luma `l / (1 + l)` so HDR highlights don't overwhelm edge contrast
    var lm_r = s.fma(s.extract_f(cm, 0), s.float(0.299), s.fma(s.extract_f(cm, 1), s.float(0.587), s.fmul(s.extract_f(cm, 2), s.float(0.114))))
    var ln_r = s.fma(s.extract_f(cn, 0), s.float(0.299), s.fma(s.extract_f(cn, 1), s.float(0.587), s.fmul(s.extract_f(cn, 2), s.float(0.114))))
    var ls_r = s.fma(s.extract_f(cs, 0), s.float(0.299), s.fma(s.extract_f(cs, 1), s.float(0.587), s.fmul(s.extract_f(cs, 2), s.float(0.114))))
    var le_r = s.fma(s.extract_f(ce, 0), s.float(0.299), s.fma(s.extract_f(ce, 1), s.float(0.587), s.fmul(s.extract_f(ce, 2), s.float(0.114))))
    var lw_r = s.fma(s.extract_f(cw, 0), s.float(0.299), s.fma(s.extract_f(cw, 1), s.float(0.587), s.fmul(s.extract_f(cw, 2), s.float(0.114))))
    var lnw_r = s.fma(s.extract_f(cnw, 0), s.float(0.299), s.fma(s.extract_f(cnw, 1), s.float(0.587), s.fmul(s.extract_f(cnw, 2), s.float(0.114))))
    var lne_r = s.fma(s.extract_f(cne, 0), s.float(0.299), s.fma(s.extract_f(cne, 1), s.float(0.587), s.fmul(s.extract_f(cne, 2), s.float(0.114))))
    var lsw_r = s.fma(s.extract_f(csw, 0), s.float(0.299), s.fma(s.extract_f(csw, 1), s.float(0.587), s.fmul(s.extract_f(csw, 2), s.float(0.114))))
    var lse_r = s.fma(s.extract_f(cse, 0), s.float(0.299), s.fma(s.extract_f(cse, 1), s.float(0.587), s.fmul(s.extract_f(cse, 2), s.float(0.114))))

    var lm = s.fdiv(s.nmax(s.float(0.0), lm_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lm_r)))
    var ln = s.fdiv(s.nmax(s.float(0.0), ln_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), ln_r)))
    var ls = s.fdiv(s.nmax(s.float(0.0), ls_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), ls_r)))
    var le = s.fdiv(s.nmax(s.float(0.0), le_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), le_r)))
    var lw = s.fdiv(s.nmax(s.float(0.0), lw_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lw_r)))
    var lnw = s.fdiv(s.nmax(s.float(0.0), lnw_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lnw_r)))
    var lne = s.fdiv(s.nmax(s.float(0.0), lne_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lne_r)))
    var lsw = s.fdiv(s.nmax(s.float(0.0), lsw_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lsw_r)))
    var lse = s.fdiv(s.nmax(s.float(0.0), lse_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lse_r)))

    var lmin = s.nmin(lm, s.nmin(s.nmin(ln, ls), s.nmin(le, lw)))
    var lmax = s.nmax(lm, s.nmax(s.nmax(ln, ls), s.nmax(le, lw)))
    var lrange = s.fsub(lmax, lmin)
    var is_edge = s.fge(lrange, s.nmax(edge_th, s.fmul(lmax, s.float(0.125))))

    # FXAA 3.11 3x3 subpixel low-pass aliasing factor: `(3 - 2*t) * t^2 * subpix`
    var l_ns = s.fadd(ln, ls)
    var l_ew = s.fadd(le, lw)
    var l_corners = s.fadd(s.fadd(lnw, lne), s.fadd(lsw, lse))
    var l_avg3x3 = s.fmul(s.fma(s.fadd(l_ns, l_ew), s.float(2.0), l_corners), s.float(1.0 / 12.0))
    var sp_raw = s.nclamp(s.fdiv(s.fabs(s.fsub(l_avg3x3, lm)), s.nmax(s.float(1e-4), lrange)), s.float(0.0), s.float(1.0))
    var sp_smooth = s.fmul(s.fmul(sp_raw, sp_raw), s.fma(sp_raw, s.float(-2.0), s.float(3.0)))
    var subpix_blend = s.fmul(s.fmul(sp_smooth, sp_smooth), subpix)

    # Full 3x3 Sobel horizontal vs vertical edge orientation
    var two_lm = s.fmul(lm, s.float(2.0))
    var edge_h = s.fma(
        s.fabs(s.fsub(l_ns, two_lm)),
        s.float(2.0),
        s.fadd(
            s.fabs(s.fsub(s.fadd(lnw, lsw), s.fmul(lw, s.float(2.0)))),
            s.fabs(s.fsub(s.fadd(lne, lse), s.fmul(le, s.float(2.0)))),
        ),
    )
    var edge_v = s.fma(
        s.fabs(s.fsub(l_ew, two_lm)),
        s.float(2.0),
        s.fadd(
            s.fabs(s.fsub(s.fadd(lnw, lne), s.fmul(ln, s.float(2.0)))),
            s.fabs(s.fsub(s.fadd(lsw, lse), s.fmul(ls, s.float(2.0)))),
        ),
    )
    var is_horiz = s.fge(edge_h, edge_v)

    # Select perpendicular normal side with stronger local contrast (`grad_pos >= grad_neg`)
    var l_neg = s.select_f(is_horiz, ln, lw)
    var l_pos = s.select_f(is_horiz, ls, le)
    var grad_neg = s.fabs(s.fsub(l_neg, lm))
    var grad_pos = s.fabs(s.fsub(l_pos, lm))
    var step_sign = s.select_f(s.fge(grad_pos, grad_neg), s.float(1.0), s.float(-1.0))
    var grad_max = s.nmax(grad_neg, grad_pos)
    var l_edge_mid = s.fmul(s.fadd(lm, s.select_f(s.fge(grad_pos, grad_neg), l_pos, l_neg)), s.float(0.5))

    # 8-step bilateral edge endpoint search along the edge tangent (FXAA 3.11 High Quality)
    var step_perp_u = s.select_f(is_horiz, s.float(0.0), s.fmul(iw_src, step_sign))
    var step_perp_v = s.select_f(is_horiz, s.fmul(ih_src, step_sign), s.float(0.0))
    var tang_u = s.select_f(is_horiz, iw_src, s.float(0.0))
    var tang_v = s.select_f(is_horiz, s.float(0.0), ih_src)
    var base_u = s.fma(step_perp_u, s.float(0.5), u)
    var base_v = s.fma(step_perp_v, s.float(0.5), v)

    var end_th = s.fmul(grad_max, s.float(0.25))
    var d_pos_v = s.fvar(s.float(8.5))
    var d_neg_v = s.fvar(s.float(8.5))
    var done_p_v = s.uvar(s.uint(0))
    var done_n_v = s.uvar(s.uint(0))
    var step_idx_v = s.uvar(s.uint(1))
    s.begin_loop()
    var step_i = s.load_u(step_idx_v)
    s.break_if(s.uge(step_i, s.uint(9)))
    var both_done = s.logical_and(
        s.ine(s.load_u(done_p_v), s.uint(0)),
        s.ine(s.load_u(done_n_v), s.uint(0)),
    )
    s.break_if(both_done)
    var step_f = s.float_from_uint(step_i)
    s.begin_if(s.ieq(s.load_u(done_p_v), s.uint(0)))
    var sp = s.sample_2d_lod(
        tex_src, s.vec2(s.fma(tang_u, step_f, base_u), s.fma(tang_v, step_f, base_v)), s.float(0.0)
    )
    var lp_r = s.fma(s.extract_f(sp, 0), s.float(0.299), s.fma(s.extract_f(sp, 1), s.float(0.587), s.fmul(s.extract_f(sp, 2), s.float(0.114))))
    var lp = s.fdiv(s.nmax(s.float(0.0), lp_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), lp_r)))
    s.begin_if(s.fge(s.fabs(s.fsub(lp, l_edge_mid)), end_th))
    s.store(d_pos_v, step_f)
    s.store(done_p_v, s.uint(1))
    s.end_if()
    s.end_if()
    s.begin_if(s.ieq(s.load_u(done_n_v), s.uint(0)))
    var sn = s.sample_2d_lod(
        tex_src, s.vec2(s.fsub(base_u, s.fmul(tang_u, step_f)), s.fsub(base_v, s.fmul(tang_v, step_f))), s.float(0.0)
    )
    var ln_st_r = s.fma(s.extract_f(sn, 0), s.float(0.299), s.fma(s.extract_f(sn, 1), s.float(0.587), s.fmul(s.extract_f(sn, 2), s.float(0.114))))
    var ln_st = s.fdiv(s.nmax(s.float(0.0), ln_st_r), s.fadd(s.float(1.0), s.nmax(s.float(0.0), ln_st_r)))
    s.begin_if(s.fge(s.fabs(s.fsub(ln_st, l_edge_mid)), end_th))
    s.store(d_neg_v, step_f)
    s.store(done_n_v, s.uint(1))
    s.end_if()
    s.end_if()
    s.store(step_idx_v, s.iadd(step_i, s.uint(1)))
    s.end_loop()

    var d_pos = s.load_f(d_pos_v)
    var d_neg = s.load_f(d_neg_v)
    var edge_blend = s.nmax(
        s.float(0.0),
        s.fsub(s.float(0.5), s.fdiv(s.nmin(d_pos, d_neg), s.fadd(d_pos, d_neg))),
    )
    var final_blend = s.select_f(is_edge, s.nmax(subpix_blend, edge_blend), s.float(0.0))
    var out_c = s.sample_2d_lod(
        tex_src,
        s.vec2(s.fma(step_perp_u, final_blend, u), s.fma(step_perp_v, final_blend, v)),
        s.float(0.0),
    )
    s.image_write(img_dst, s.uvec2(dx, dy), out_c)
    var out_hb = s.imul(s.iadd(s.imul(dy, w), dx), s.uint(8))
    s.store_float(b_hdr, out_hb, s.extract_f(out_c, 0))
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(1)), s.extract_f(out_c, 1))
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(2)), s.extract_f(out_c, 2))
    s.store_float(b_hdr, s.iadd(out_hb, s.uint(3)), s.extract_f(cm, 3))
    return s.finish()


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
