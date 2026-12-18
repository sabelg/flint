"""Modular Display Tonemap, Direct-to-Swapchain Present, GPU SDF UI & scRGB Pack Passes (`aaa_pass_present.mojo`).

Extracted from `FlintAaaVulkanRenderer.render_frame()` to keep `aaa_renderer.mojo`
compact and reuse `push_scratch` with zero per-frame heap allocations across all
display output paths (direct compute storage-image, direct graphics render pass,
headless/readback tonemap, tile-binned SDF UI overlay, and scRGB RGBA16F output).
"""
from std.memory import bitcast
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vulkan import (
    ACCESS_COLOR_ATTACHMENT_WRITE,
    ACCESS_HOST_READ,
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    LAYOUT_COLOR_ATTACHMENT,
    LAYOUT_GENERAL,
    LAYOUT_PRESENT,
    LAYOUT_SHADER_READ_ONLY,
    LAYOUT_TRANSFER_TARGET,
    LAYOUT_UNDEFINED,
    NO_IMAGE,
    PIPELINE_BOTTOM,
    PIPELINE_COLOR_ATTACHMENT_OUTPUT,
    PIPELINE_COMPUTE,
    PIPELINE_FRAGMENT_SHADER,
    PIPELINE_HOST,
    PIPELINE_TOP,
    PIPELINE_TRANSFER,
    VulkanGpu,
    VulkanImage,
)
from flint.render.aaa_pass_staging import AAA_UI_PRIM_REGION_WORDS, LinearStagingRing, zero_push_scratch
from flint.render.aaa_post_tsr import AAA_POST_BLOOM_BASE
from flint.render.font import SdfFont
from flint.ui.draw_list import UiDrawList


def record_ui_stage_and_upload(
    mut vk: VulkanGpu,
    mut staging_ring: LinearStagingRing,
    cur_slot: Int,
    mut ui_font: SdfFont,
    ui_font_atlas_slot: Int,
    mut bindless_images: List[VulkanImage],
    ui_draw_list: UiDrawList,
    buf_post_scratch: GpuBuffer,
    prims_word_offset: Int,
    cmd_slot: Int = -1,
) -> Int:
    """Uploads dirty SDF font atlas pages and stages GPU UI primitives into `buf_post_scratch`.
    Uses `cur_slot` for per-frame staging ring indexing and `cmd_slot` (defaulting to `cur_slot`)
    for Vulkan command buffer recording so multi-batch RenderGraph async splits never record into
    an already-submitted command buffer.
    Returns the clamped primitive count (`0` when `ui_draw_list` is empty)."""
    var rec_slot = cmd_slot if cmd_slot >= 0 else cur_slot
    if ui_draw_list.count() <= 0:
        return 0
    if (
        ui_font.is_dirty()
        and ui_font_atlas_slot >= 0
        and ui_font_atlas_slot < len(bindless_images)
        and bindless_images[ui_font_atlas_slot].image != 0
    ):
        var atlas_bytes = len(ui_font.atlas)
        if atlas_bytes > 0:
            var sl_font = staging_ring.stage_bytes(
                vk, cur_slot, Int(ui_font.atlas.unsafe_ptr()), atlas_bytes, align=16
            )
            if sl_font.cpu_address != 0:
                var src_st = (
                    PIPELINE_TOP
                    if bindless_images[ui_font_atlas_slot].layout == LAYOUT_UNDEFINED
                    else (PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER)
                )
                var src_ac = (
                    UInt32(0)
                    if bindless_images[ui_font_atlas_slot].layout == LAYOUT_UNDEFINED
                    else ACCESS_SHADER_READ
                )
                vk.transition_image(
                    rec_slot,
                    bindless_images[ui_font_atlas_slot],
                    LAYOUT_TRANSFER_TARGET,
                    src_st,
                    src_ac,
                    PIPELINE_TRANSFER,
                    ACCESS_TRANSFER_WRITE,
                )
                staging_ring.upload_to_image_subregion(
                    vk,
                    rec_slot,
                    cur_slot,
                    sl_font,
                    bindless_images[ui_font_atlas_slot],
                    0,
                    0,
                    ui_font.atlas_width,
                    ui_font.atlas_height,
                )
                vk.transition_image(
                    rec_slot,
                    bindless_images[ui_font_atlas_slot],
                    LAYOUT_SHADER_READ_ONLY,
                    PIPELINE_TRANSFER,
                    ACCESS_TRANSFER_WRITE,
                    PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
                    ACCESS_SHADER_READ,
                )
                ui_font.mark_clean()

    var max_prims_fit = AAA_UI_PRIM_REGION_WORDS // 16
    var prim_cnt = min(ui_draw_list.count(), min(32768, max_prims_fit))
    var prim_bytes = prim_cnt * 64
    if prim_bytes > 0:
        var sl_ui = staging_ring.stage_bytes(
            vk, cur_slot, Int(ui_draw_list.prims.unsafe_ptr()), prim_bytes
        )
        staging_ring.record_copy(vk, rec_slot, cur_slot, sl_ui, buf_post_scratch, prims_word_offset * 4)
    vk.memory_barrier2(
        rec_slot,
        PIPELINE_TRANSFER | PIPELINE_COMPUTE,
        Int(ACCESS_TRANSFER_WRITE | ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
    )
    return prim_cnt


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
    rcas_sharpness: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    emit_trailing_barrier: Bool = True,
):
    """Records image-backed `FlintTSR v4` resolve with `[output_w, output_h, render_w, render_h]`
    push constants, `-jit_y_px` Halton unjittering, and 3x3 YCoCg variance clipping."""
    var q_tsr4 = next_q
    if use_prof and q_tsr4 + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_tsr4, PIPELINE_COMPUTE)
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
    push_scratch[10] = bitcast[DType.uint32](max(Float32(0.0), min(Float32(1.0), rcas_sharpness)))
    vk.dispatch_aaa(
        cur_slot,
        pipe_tsr_v4,
        pipe_layout,
        desc_set,
        push_scratch,
        (output_w + 7) // 8,
        (output_h + 7) // 8,
    )
    if use_prof and q_tsr4 + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_tsr4 + 1, PIPELINE_BOTTOM)
    if emit_trailing_barrier:
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )


def record_tsr_v4_resolve_native1x_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_tsr_native1x: Int,
    pipe_layout: Int,
    desc_set: Int,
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
    emit_trailing_barrier: Bool = True,
):
    """Records `16 x 8` Native-1x Direct-LDS `FlintTSR v4` resolve (`aaa_tsr_v4_resolve_native1x_shader`),
    bypassing `FlintTsrV4PackInputs` (`103 MB` traffic!) completely."""
    var q_tsr1x = next_q
    if use_prof and q_tsr1x + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_tsr1x, PIPELINE_COMPUTE)
        next_q += 2
        prof_pairs.append((String("FlintTsrV4Native1xResolve"), q_tsr1x))
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(output_w)
    push_scratch[1] = UInt32(output_h)
    push_scratch[2] = UInt32(output_w)
    push_scratch[3] = UInt32(output_h)
    push_scratch[4] = UInt32(1) if reset_history else UInt32(0)
    push_scratch[5] = bitcast[DType.uint32](base_blend_alpha)
    push_scratch[6] = bitcast[DType.uint32](normal_lock_thresh)
    push_scratch[7] = bitcast[DType.uint32](jitter_x_px)
    push_scratch[8] = bitcast[DType.uint32](jitter_y_px)
    push_scratch[9] = bitcast[DType.uint32](ycocg_gamma)
    vk.dispatch_aaa(
        cur_slot,
        pipe_tsr_native1x,
        pipe_layout,
        desc_set,
        push_scratch,
        (output_w + 15) // 16,
        (output_h + 7) // 8,
    )
    if use_prof and q_tsr1x + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_tsr1x + 1, PIPELINE_BOTTOM)
    if emit_trailing_barrier:
        vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )


def record_ui_glass_kawase_backdrop_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_kawase: Int,
    pipe_layout: Int,
    desc_set: Int,
    full_w: Int,
    full_h: Int,
    out_ldr_off: Int,
    disp_tonemap_mode: UInt32,
    mut push_scratch: List[UInt32],
) -> Int:
    """Runs 2-mip half/quarter-res Dual-Kawase Liquid Glass backdrop blur into `buf_post_scratch`.
    Returns the word offset of the blurred half-res backdrop (`up_off`), or `0` if skipped."""
    if pipe_kawase == 0 or full_w <= 0 or full_h <= 0:
        return 0
    var hw = max(1, full_w // 2)
    var hh = max(1, full_h // 2)
    var qw = max(1, hw // 2)
    var qh = max(1, hh // 2)
    var mip1_off = AAA_POST_BLOOM_BASE
    var mip2_off = mip1_off + hw * hh * 4
    var up_off = mip2_off + qw * qh * 4

    # Stage 0: Full -> Half-Res Dual-Kawase downsample
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(hw)
    push_scratch[1] = UInt32(hh)
    push_scratch[2] = UInt32(full_w)
    push_scratch[3] = UInt32(full_h)
    push_scratch[4] = UInt32(out_ldr_off)
    push_scratch[5] = UInt32(mip1_off)
    push_scratch[6] = UInt32(0)
    push_scratch[7] = disp_tonemap_mode
    vk.dispatch_aaa(cur_slot, pipe_kawase, pipe_layout, desc_set, push_scratch, (hw + 7) // 8, (hh + 7) // 8)
    vk.memory_barrier2(
        cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
    )

    # Stage 1: Half -> Quarter-Res Dual-Kawase downsample
    push_scratch[0] = UInt32(qw)
    push_scratch[1] = UInt32(qh)
    push_scratch[2] = UInt32(hw)
    push_scratch[3] = UInt32(hh)
    push_scratch[4] = UInt32(mip1_off)
    push_scratch[5] = UInt32(mip2_off)
    push_scratch[6] = UInt32(1)
    vk.dispatch_aaa(cur_slot, pipe_kawase, pipe_layout, desc_set, push_scratch, (qw + 7) // 8, (qh + 7) // 8)
    vk.memory_barrier2(
        cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
    )

    # Stage 2: Quarter -> Half-Res 8-tap Dual-Kawase tent upsample
    push_scratch[0] = UInt32(hw)
    push_scratch[1] = UInt32(hh)
    push_scratch[2] = UInt32(qw)
    push_scratch[3] = UInt32(qh)
    push_scratch[4] = UInt32(mip2_off)
    push_scratch[5] = UInt32(up_off)
    push_scratch[6] = UInt32(2)
    vk.dispatch_aaa(cur_slot, pipe_kawase, pipe_layout, desc_set, push_scratch, (hw + 7) // 8, (hh + 7) // 8)
    vk.memory_barrier2(
        cur_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
    )
    return up_off


def populate_display_tonemap_push(
    mut push_scratch: List[UInt32],
    w: Int,
    h: Int,
    out_ldr_off: Int,
    disp_tonemap_mode: UInt32,
    has_saved_bloom_mip: Bool,
    saved_bm_w: Int,
    saved_bm_h: Int,
    safe_bloom_mip_off: Int,
    grade_saturation: Float32,
    grade_contrast: Float32,
    is_srgb_sw: Bool,
    hdr_peak_nits: Float32,
    hdr_paper_white_nits: Float32,
    tonemap_mode: Int,
    colorblind_mode: Int,
    colorblind_strength: Float32,
):
    """Populates all 16 display-tonemap push-constant words (`push[0..15]`), including
    selectable tonemapper (`[13]`) and linear-light colorblind daltonization (`[14..15]`)."""
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(w)
    push_scratch[1] = UInt32(h)
    push_scratch[2] = UInt32(out_ldr_off)
    push_scratch[3] = disp_tonemap_mode
    push_scratch[4] = UInt32(1) if has_saved_bloom_mip else UInt32(0)
    push_scratch[5] = UInt32(saved_bm_w)
    push_scratch[6] = UInt32(saved_bm_h)
    push_scratch[7] = UInt32(safe_bloom_mip_off)
    push_scratch[8] = bitcast[DType.uint32](grade_saturation - Float32(1.0))
    push_scratch[9] = bitcast[DType.uint32](grade_contrast - Float32(1.0))
    push_scratch[10] = UInt32(1) if is_srgb_sw else UInt32(0)
    push_scratch[11] = bitcast[DType.uint32](hdr_peak_nits)
    push_scratch[12] = bitcast[DType.uint32](hdr_paper_white_nits)
    push_scratch[13] = UInt32(max(0, min(3, tonemap_mode)))
    push_scratch[14] = UInt32(max(0, min(3, colorblind_mode)))
    push_scratch[15] = bitcast[DType.uint32](max(Float32(0.0), min(Float32(1.0), colorblind_strength)))


def record_display_tonemap_and_ui_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_layout: Int,
    desc_set: Int,
    pipe_display_tonemap: Int,
    pipe_display_tonemap_direct: Int,
    pipe_display_present_gfx: Int,
    pipe_ui_overlay: Int,
    pipe_ui_overlay_direct: Int,
    pipe_ui_present_gfx: Int,
    has_direct_gfx: Bool,
    direct_live_in: Bool,
    img_idx: Int,
    copy_w: Int,
    copy_h: Int,
    output_w: Int,
    output_h: Int,
    out_ldr_off: Int,
    disp_tonemap_mode: UInt32,
    has_saved_bloom_mip: Bool,
    saved_bm_w: Int,
    saved_bm_h: Int,
    safe_bloom_mip_off: Int,
    grade_saturation: Float32,
    grade_contrast: Float32,
    is_srgb_sw: Bool,
    ui_count: Int,
    prim_cnt: Int,
    prims_word_offset: Int,
    ui_time_sec: Float32,
    ui_dpi_scale: Float32,
    ui_global_flags: UInt32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    hdr_peak_nits: Float32 = 1000.0,
    hdr_paper_white_nits: Float32 = 203.0,
    pipe_ui_glass_kawase: Int = 0,
    pipe_ui_glass_kawase_direct: Int = 0,
    has_ui_glass: Bool = False,
    tonemap_mode: Int = 0,
    colorblind_mode: Int = 0,
    colorblind_strength: Float32 = Float32(1.0),
) -> Bool:
    """Records Display Tonemap (direct storage-image, direct graphics, or headless compute),
    optional 2-mip Dual-Kawase Liquid Glass backdrop blur, and the tile-binned GPU SDF UI overlay pass
    (with linear-space HDR10 UI blending prior to ST.2084 PQ encoding). Returns final `direct_live` flag."""
    var direct_live = direct_live_in
    var q_dt = next_q
    if use_prof and q_dt + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_dt, PIPELINE_COMPUTE)
        next_q += 2
        prof_pairs.append((String("CinemaDisplayTonemap"), q_dt))

    populate_display_tonemap_push(
        push_scratch,
        copy_w if direct_live else output_w,
        copy_h if direct_live else output_h,
        out_ldr_off,
        disp_tonemap_mode,
        has_saved_bloom_mip,
        saved_bm_w,
        saved_bm_h,
        safe_bloom_mip_off,
        grade_saturation,
        grade_contrast,
        is_srgb_sw,
        hdr_peak_nits,
        hdr_paper_white_nits,
        tonemap_mode,
        colorblind_mode,
        colorblind_strength,
    )

    var direct_used_storage = False
    var direct_used_gfx = False
    var hdr10_gfx_linear_bg = False
    var glass_mip_off_gfx = 0
    if direct_live and img_idx != NO_IMAGE:
        var use_storage_direct = (
            vk.swapchain_has_storage
            and vk.has_storage_write_without_format
            and pipe_display_tonemap_direct != 0
            and img_idx < len(vk.image_views)
            and vk.image_views[img_idx] != 0
        )
        if use_storage_direct:
            direct_used_storage = True
            vk.transition_swapchain_image(
                cur_slot, img_idx, LAYOUT_GENERAL, PIPELINE_TOP, 0, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE
            )
            vk.dispatch_aaa(
                cur_slot,
                pipe_display_tonemap_direct,
                pipe_layout,
                desc_set,
                push_scratch,
                (copy_w + 7) // 8,
                (copy_h + 7) // 8,
            )
        elif (
            img_idx < len(vk.image_views)
            and vk.image_views[img_idx] != 0
            and has_direct_gfx
            and pipe_display_present_gfx != 0
        ):
            direct_used_gfx = True
            if ui_count > 0 and (disp_tonemap_mode == UInt32(1) or has_ui_glass) and pipe_display_tonemap != 0:
                # Populate `b_hist[out_ldr_off]` so `pipe_ui_present_gfx` can blend HDR10 UI in linear Rec.2020 space
                # BEFORE PQ encoding AND/OR run Dual-Kawase Liquid Glass backdrop blur before `begin_rendering`!
                vk.dispatch_aaa(
                    cur_slot,
                    pipe_display_tonemap,
                    pipe_layout,
                    desc_set,
                    push_scratch,
                    (copy_w + 7) // 8,
                    (copy_h + 7) // 8,
                )
                if has_ui_glass and pipe_ui_glass_kawase != 0:
                    var saved_tm_push = push_scratch[13]
                    var saved_cb_mode_push = push_scratch[14]
                    var saved_cb_str_push = push_scratch[15]
                    vk.memory_barrier2(
                        cur_slot,
                        PIPELINE_COMPUTE,
                        Int(ACCESS_SHADER_WRITE),
                        PIPELINE_COMPUTE,
                        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
                    )
                    glass_mip_off_gfx = record_ui_glass_kawase_backdrop_pass(
                        vk,
                        cur_slot,
                        pipe_ui_glass_kawase,
                        pipe_layout,
                        desc_set,
                        copy_w,
                        copy_h,
                        out_ldr_off,
                        disp_tonemap_mode,
                        push_scratch,
                    )
                    # Restore all 16 display-tonemap push constants (`push[0..15]`) overwritten by Kawase
                    # before `pipe_display_present_gfx`!
                    populate_display_tonemap_push(
                        push_scratch,
                        copy_w,
                        copy_h,
                        out_ldr_off,
                        disp_tonemap_mode,
                        has_saved_bloom_mip,
                        saved_bm_w,
                        saved_bm_h,
                        safe_bloom_mip_off,
                        grade_saturation,
                        grade_contrast,
                        is_srgb_sw,
                        hdr_peak_nits,
                        hdr_paper_white_nits,
                        tonemap_mode,
                        colorblind_mode,
                        colorblind_strength,
                    )
                    push_scratch[13] = saved_tm_push
                    push_scratch[14] = saved_cb_mode_push
                    push_scratch[15] = saved_cb_str_push
                vk.memory_barrier2(
                    cur_slot,
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_WRITE),
                    PIPELINE_FRAGMENT_SHADER,
                    Int(ACCESS_SHADER_READ),
                )
                if disp_tonemap_mode == UInt32(1):
                    hdr10_gfx_linear_bg = True
            vk.transition_swapchain_image(
                cur_slot,
                img_idx,
                LAYOUT_COLOR_ATTACHMENT,
                PIPELINE_TOP,
                0,
                PIPELINE_COLOR_ATTACHMENT_OUTPUT,
                ACCESS_COLOR_ATTACHMENT_WRITE,
            )
            vk.begin_rendering(
                cur_slot, 0, 0, copy_w, copy_h, True, vk.image_views[img_idx], False, 0, 0, False, 0, False, 0.0
            )
            vk.set_viewport_and_scissor(cur_slot, 0, 0, copy_w, copy_h, flip_y=False)
            vk.bind_graphics_pipeline(cur_slot, pipe_display_present_gfx, pipe_layout, desc_set, push_scratch)
            vk.draw(cur_slot, 3, 1)
            if ui_count == 0:
                vk.end_rendering(cur_slot)
                vk.transition_swapchain_image(
                    cur_slot,
                    img_idx,
                    LAYOUT_PRESENT,
                    PIPELINE_COLOR_ATTACHMENT_OUTPUT,
                    ACCESS_COLOR_ATTACHMENT_WRITE,
                    PIPELINE_BOTTOM,
                    0,
                )
        else:
            direct_live = False

    if not direct_live:
        vk.dispatch_aaa(
            cur_slot,
            pipe_display_tonemap,
            pipe_layout,
            desc_set,
            push_scratch,
            (output_w + 7) // 8,
            (output_h + 7) // 8,
        )
    if use_prof and q_dt + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_dt + 1, PIPELINE_BOTTOM)

    if ui_count > 0:
        var q_ui = next_q
        if use_prof and q_ui + 1 < q_limit:
            vk.write_timestamp(cur_slot, q_ui, PIPELINE_TOP)
            next_q += 2
            prof_pairs.append((String("UiSdfOverlay"), q_ui))

        var ui_w = copy_w if direct_live else output_w
        var ui_h = copy_h if direct_live else output_h
        var glass_mip_off = glass_mip_off_gfx if direct_used_gfx else 0
        if has_ui_glass and not direct_used_gfx:
            var kawase_pipe = pipe_ui_glass_kawase_direct if (direct_used_storage and pipe_ui_overlay_direct != 0) else pipe_ui_glass_kawase
            if kawase_pipe != 0:
                vk.memory_barrier2(
                    cur_slot,
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_WRITE),
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
                )
                glass_mip_off = record_ui_glass_kawase_backdrop_pass(
                    vk,
                    cur_slot,
                    kawase_pipe,
                    pipe_layout,
                    desc_set,
                    ui_w,
                    ui_h,
                    out_ldr_off,
                    disp_tonemap_mode,
                    push_scratch,
                )

        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(ui_w)
        push_scratch[1] = UInt32(ui_h)
        push_scratch[2] = UInt32(prim_cnt)
        push_scratch[3] = UInt32(prims_word_offset)
        push_scratch[4] = UInt32(out_ldr_off)
        push_scratch[5] = disp_tonemap_mode
        push_scratch[6] = bitcast[DType.uint32](ui_time_sec)
        push_scratch[7] = bitcast[DType.uint32](ui_dpi_scale)
        push_scratch[8] = ui_global_flags
        push_scratch[9] = UInt32(glass_mip_off)
        push_scratch[10] = UInt32(1) if is_srgb_sw else UInt32(0)
        push_scratch[11] = bitcast[DType.uint32](hdr_peak_nits)
        push_scratch[12] = bitcast[DType.uint32](hdr_paper_white_nits)
        push_scratch[13] = UInt32(1) if hdr10_gfx_linear_bg else UInt32(0)

        if direct_used_gfx:
            vk.bind_graphics_pipeline(cur_slot, pipe_ui_present_gfx, pipe_layout, desc_set, push_scratch)
            vk.draw(cur_slot, 3, 1)
            vk.end_rendering(cur_slot)
            vk.transition_swapchain_image(
                cur_slot,
                img_idx,
                LAYOUT_PRESENT,
                PIPELINE_COLOR_ATTACHMENT_OUTPUT,
                ACCESS_COLOR_ATTACHMENT_WRITE,
                PIPELINE_BOTTOM,
                0,
            )
        elif direct_used_storage:
            if pipe_ui_overlay_direct != 0:
                vk.memory_barrier2(
                    cur_slot,
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_WRITE),
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
                )
                vk.dispatch_aaa(
                    cur_slot,
                    pipe_ui_overlay_direct,
                    pipe_layout,
                    desc_set,
                    push_scratch,
                    (copy_w + 15) // 16,
                    (copy_h + 15) // 16,
                )
                vk.transition_swapchain_image(
                    cur_slot, img_idx, LAYOUT_PRESENT, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, PIPELINE_BOTTOM, 0
                )
            elif has_direct_gfx and pipe_ui_present_gfx != 0:
                vk.transition_swapchain_image(
                    cur_slot,
                    img_idx,
                    LAYOUT_COLOR_ATTACHMENT,
                    PIPELINE_COMPUTE,
                    ACCESS_SHADER_WRITE,
                    PIPELINE_COLOR_ATTACHMENT_OUTPUT,
                    UInt32(0x80) | ACCESS_COLOR_ATTACHMENT_WRITE,
                )
                vk.begin_rendering(
                    cur_slot, 0, 0, copy_w, copy_h, True, vk.image_views[img_idx], False, 0, 0, False, 0, False, 0.0
                )
                vk.set_viewport_and_scissor(cur_slot, 0, 0, copy_w, copy_h, flip_y=False)
                vk.bind_graphics_pipeline(cur_slot, pipe_ui_present_gfx, pipe_layout, desc_set, push_scratch)
                vk.draw(cur_slot, 3, 1)
                vk.end_rendering(cur_slot)
                vk.transition_swapchain_image(
                    cur_slot,
                    img_idx,
                    LAYOUT_PRESENT,
                    PIPELINE_COLOR_ATTACHMENT_OUTPUT,
                    ACCESS_COLOR_ATTACHMENT_WRITE,
                    PIPELINE_BOTTOM,
                    0,
                )
            else:
                vk.transition_swapchain_image(
                    cur_slot, img_idx, LAYOUT_PRESENT, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, PIPELINE_BOTTOM, 0
                )
        else:
            vk.memory_barrier2(
                cur_slot,
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_WRITE),
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
            )
            vk.dispatch_aaa(
                cur_slot,
                pipe_ui_overlay,
                pipe_layout,
                desc_set,
                push_scratch,
                (output_w + 15) // 16,
                (output_h + 15) // 16,
            )
            vk.memory_barrier2(
                cur_slot,
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_WRITE),
                PIPELINE_COMPUTE | PIPELINE_TRANSFER,
                Int(ACCESS_SHADER_READ | ACCESS_TRANSFER_READ),
            )
        if use_prof and q_ui + 1 < q_limit:
            vk.write_timestamp(cur_slot, q_ui + 1, PIPELINE_BOTTOM)
    elif direct_used_storage:
        vk.transition_swapchain_image(
            cur_slot, img_idx, LAYOUT_PRESENT, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, PIPELINE_BOTTOM, 0
        )

    return direct_live


def record_fused_rcas_display_tonemap_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_fused: Int,
    pipe_layout: Int,
    desc_set: Int,
    output_w: Int,
    output_h: Int,
    out_ldr_off: Int,
    rcas_sharpness: Float32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    grade_saturation: Float32 = Float32(1.0),
    grade_contrast: Float32 = Float32(1.0),
    tonemap_mode: Int = 0,
    disp_tonemap_mode: UInt32 = UInt32(0),
    do_rcas: Bool = True,
    direct_swapchain: Bool = False,
    img_idx: Int = NO_IMAGE,
    transition_to_present: Bool = True,
):
    """Records the fused `16 x 8` `RCAS + DisplayTonemap + sRGB OETF` single compute pass
    (`aaa_fused_rcas_display_tonemap_shader`), replacing BOTH `FlintTsrV4RcasPass` AND
    `CinemaDisplayTonemap` with one `B10G11R11` LDS-tiled pass (`PIPELINE_COMPUTE` -> `PIPELINE_BOTTOM`)."""
    var q_fr = next_q
    if use_prof and q_fr + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_fr, PIPELINE_COMPUTE)
        next_q += 2
        prof_pairs.append((String("FusedRcasDisplayTonemap"), q_fr))

    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(output_w)
    push_scratch[1] = UInt32(output_h)
    push_scratch[2] = UInt32(out_ldr_off)
    push_scratch[3] = bitcast[DType.uint32](max(Float32(0.0), min(Float32(1.0), rcas_sharpness)))
    push_scratch[4] = bitcast[DType.uint32](grade_saturation - Float32(1.0))
    push_scratch[5] = bitcast[DType.uint32](grade_contrast - Float32(1.0))
    push_scratch[6] = UInt32(max(0, min(3, tonemap_mode)))
    push_scratch[7] = disp_tonemap_mode
    push_scratch[8] = UInt32(0) if do_rcas else UInt32(1)

    if direct_swapchain and img_idx != NO_IMAGE:
        vk.transition_swapchain_image(
            cur_slot, img_idx, LAYOUT_GENERAL, PIPELINE_TOP, 0, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE
        )
    vk.dispatch_aaa(
        cur_slot,
        pipe_fused,
        pipe_layout,
        desc_set,
        push_scratch,
        (output_w + 15) // 16,
        (output_h + 7) // 8,
    )
    if use_prof and q_fr + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_fr + 1, PIPELINE_BOTTOM)
    if direct_swapchain and img_idx != NO_IMAGE and transition_to_present:
        vk.transition_swapchain_image(
            cur_slot, img_idx, LAYOUT_PRESENT, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, PIPELINE_BOTTOM, 0
        )


def record_display_tonemap_fast_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_fast: Int,
    pipe_layout: Int,
    desc_set: Int,
    output_w: Int,
    output_h: Int,
    out_ldr_off: Int,
    disp_tonemap_mode: UInt32,
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
    grade_saturation: Float32 = Float32(1.0),
    grade_contrast: Float32 = Float32(1.0),
    tonemap_mode: Int = 0,
    direct_swapchain: Bool = False,
    img_idx: Int = NO_IMAGE,
    transition_to_present: Bool = True,
):
    """Records the lean `16 x 8` non-TSR / Matched-PBR fast display tonemap pass
    (`aaa_display_tonemap_fast_shader`) with `PIPELINE_COMPUTE` start timestamp."""
    var q_dtf = next_q
    if use_prof and q_dtf + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_dtf, PIPELINE_COMPUTE)
        next_q += 2
        prof_pairs.append((String("CinemaDisplayTonemapFast"), q_dtf))

    populate_display_tonemap_push(
        push_scratch,
        output_w,
        output_h,
        out_ldr_off,
        disp_tonemap_mode,
        False,
        0,
        0,
        0,
        grade_saturation,
        grade_contrast,
        False,
        Float32(1000.0),
        Float32(203.0),
        tonemap_mode,
        0,
        Float32(0.0),
    )

    if direct_swapchain and img_idx != NO_IMAGE:
        vk.transition_swapchain_image(
            cur_slot, img_idx, LAYOUT_GENERAL, PIPELINE_TOP, 0, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE
        )
    vk.dispatch_aaa(
        cur_slot,
        pipe_fast,
        pipe_layout,
        desc_set,
        push_scratch,
        (output_w + 15) // 16,
        (output_h + 7) // 8,
    )
    if use_prof and q_dtf + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_dtf + 1, PIPELINE_BOTTOM)
    if direct_swapchain and img_idx != NO_IMAGE and transition_to_present:
        vk.transition_swapchain_image(
            cur_slot, img_idx, LAYOUT_PRESENT, PIPELINE_COMPUTE, ACCESS_SHADER_WRITE, PIPELINE_BOTTOM, 0
        )


def record_scrgb_pack_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_scrgb_pack: Int,
    pipe_layout: Int,
    desc_set: Int,
    output_w: Int,
    output_h: Int,
    exposure: Float32,
    mut push_scratch: List[UInt32],
    hdr_paper_white_nits: Float32 = 203.0,
):
    """Records Extended Linear scRGB `R16G16B16A16_SFLOAT` (`1.0 = 80 nits`) output pack pass."""
    zero_push_scratch(push_scratch)
    push_scratch[0] = UInt32(output_w)
    push_scratch[1] = UInt32(output_h)
    push_scratch[2] = UInt32(AAA_POST_BLOOM_BASE)
    push_scratch[3] = bitcast[DType.uint32](exposure * (hdr_paper_white_nits / Float32(80.0)))
    vk.dispatch_aaa(
        cur_slot,
        pipe_scrgb_pack,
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
        PIPELINE_TRANSFER | PIPELINE_HOST,
        Int(ACCESS_TRANSFER_READ | ACCESS_HOST_READ),
    )
