"""Modular VSM Tile Raster & VisBuffer Tile-Classify Passes (`aaa_pass_visbuffer.mojo`).

Extracted from `FlintAaaVulkanRenderer.render_frame()` to shrink `aaa_renderer.mojo`
and centralize per-page Virtual Shadow Map rasterization (opaque + 16-bit alpha-masked)
and 8x8 VisBuffer material-class tile classification with zero per-frame allocations.
"""
from std.memory import bitcast
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vulkan import (
    ACCESS_DEPTH_ATTACHMENT_WRITE,
    ACCESS_INDIRECT_READ,
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    LAYOUT_DEPTH_ATTACHMENT,
    LAYOUT_SHADER_READ_ONLY,
    PIPELINE_BOTTOM,
    PIPELINE_COMPUTE,
    PIPELINE_DRAW_INDIRECT,
    PIPELINE_EARLY_FRAGMENT_TESTS,
    PIPELINE_LATE_FRAGMENT_TESTS,
    PIPELINE_TOP,
    PIPELINE_TRANSFER,
    VulkanGpu,
    VulkanImage,
)
from flint.render.aaa_gi_svgf import AAA_SHADE_CLASS_COUNT
from flint.render.aaa_pass_staging import zero_push_scratch
from flint.render.aaa_vsm import (
    VSM_CASCADE_PAGES_DIM,
    VSM_PAGE_TEXELS,
    vsm_cascade_from_virtual_page,
    vsm_cascade_globals_word_offset,
)


def record_vsm_tile_raster_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_vsm_gfx: Int,
    pipe_vsm_alphamask_gfx: Int,
    pipe_layout: Int,
    desc_set: Int,
    mut vsm_img: VulkanImage,
    buf_vsm_indirect: GpuBuffer,
    use_vsm_casc_frame: Bool,
    vsm_allocs: List[Tuple[Int, Int, Int, Int]],
    vsm_page_offsets: List[Int],
    vsm_page_counts: List[Int],
    vsm_page_am_offsets: List[Int],
    vsm_page_am_counts: List[Int],
    mut push_scratch: List[UInt32],
    use_prof: Bool,
    mut next_q: Int,
    q_limit: Int,
    mut prof_pairs: List[Tuple[String, Int]],
):
    """Rasterizes dirty Virtual Shadow Map physical pages (both opaque and 16-bit alpha-masked)."""
    if len(vsm_allocs) == 0:
        return
    var q_vr = next_q
    if use_prof and q_vr + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_vr, PIPELINE_TOP)
        next_q += 2
        prof_pairs.append((String("VsmTileRaster"), q_vr))

    vk.transition_image(
        cur_slot,
        vsm_img,
        LAYOUT_DEPTH_ATTACHMENT,
        PIPELINE_COMPUTE,
        ACCESS_SHADER_READ,
        PIPELINE_EARLY_FRAGMENT_TESTS,
        ACCESS_DEPTH_ATTACHMENT_WRITE,
    )
    for p_idx in range(len(vsm_allocs)):
        var pg = vsm_allocs[p_idx]
        var vx = pg[0]
        var vy = pg[1]
        var px = pg[2]
        var py = pg[3]
        var rx = px * VSM_PAGE_TEXELS
        var ry = py * VSM_PAGE_TEXELS
        var sc_f = Float32(128.0)
        var bx_f = Float32(127 - 2 * vx)
        var by_f = -Float32(127 - 2 * vy)
        var mat_word_off = UInt32(56)
        if use_vsm_casc_frame:
            var casc = vsm_cascade_from_virtual_page(vx, vy)
            var loc_vx = vx & (VSM_CASCADE_PAGES_DIM - 1)
            var loc_vy = vy & (VSM_CASCADE_PAGES_DIM - 1)
            sc_f = Float32(VSM_CASCADE_PAGES_DIM)
            bx_f = Float32((VSM_CASCADE_PAGES_DIM - 1) - 2 * loc_vx)
            by_f = -Float32((VSM_CASCADE_PAGES_DIM - 1) - 2 * loc_vy)
            mat_word_off = UInt32(vsm_cascade_globals_word_offset(casc))
        vk.begin_rendering(
            cur_slot, rx, ry, VSM_PAGE_TEXELS, VSM_PAGE_TEXELS, False, 0, False, 0, 0, True, vsm_img.view, True, 1.0
        )
        var p_cnt = vsm_page_counts[p_idx] if p_idx < len(vsm_page_counts) else 0
        var p_am_cnt = vsm_page_am_counts[p_idx] if p_idx < len(vsm_page_am_counts) else 0
        if p_cnt > 0 or p_am_cnt > 0:
            vk.set_viewport_and_scissor(cur_slot, rx, ry, VSM_PAGE_TEXELS, VSM_PAGE_TEXELS, flip_y=True)
            zero_push_scratch(push_scratch)
            push_scratch[0] = bitcast[DType.uint32](sc_f)
            push_scratch[1] = bitcast[DType.uint32](sc_f)
            push_scratch[2] = bitcast[DType.uint32](bx_f)
            push_scratch[3] = bitcast[DType.uint32](by_f)
            push_scratch[4] = mat_word_off
            if p_cnt > 0:
                var p_off = vsm_page_offsets[p_idx]
                vk.bind_graphics_pipeline(cur_slot, pipe_vsm_gfx, pipe_layout, desc_set, push_scratch)
                vk.draw_indirect(cur_slot, buf_vsm_indirect, p_off * 16, p_cnt, stride=16)
            if p_am_cnt > 0 and pipe_vsm_alphamask_gfx != 0:
                var p_am_off = vsm_page_am_offsets[p_idx]
                vk.bind_graphics_pipeline(cur_slot, pipe_vsm_alphamask_gfx, pipe_layout, desc_set, push_scratch)
                vk.draw_indirect(cur_slot, buf_vsm_indirect, p_am_off * 16, p_am_cnt, stride=16)
        vk.end_rendering(cur_slot)

    vk.transition_image(
        cur_slot,
        vsm_img,
        LAYOUT_SHADER_READ_ONLY,
        PIPELINE_LATE_FRAGMENT_TESTS,
        ACCESS_DEPTH_ATTACHMENT_WRITE,
        PIPELINE_COMPUTE,
        ACCESS_SHADER_READ,
    )
    if use_prof and q_vr + 1 < q_limit:
        vk.write_timestamp(cur_slot, q_vr + 1, PIPELINE_BOTTOM)


def record_tile_classify_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_tile_classify: Int,
    pipe_layout: Int,
    desc_set: Int,
    buf_post_scratch: GpuBuffer,
    buf_ldr_readback: GpuBuffer,
    readback_extra: List[GpuBuffer],
    rb_slot: Int,
    do_readback: Bool,
    render_w: Int,
    render_h: Int,
    mat_count: Int,
    tile_base: Int,
    tiles_x_sh: Int,
    tiles_y_sh: Int,
    num_tiles_sh: Int,
    mut push_scratch: List[UInt32],
):
    """Clears tile indirect counters, runs 8x8 VisBuffer material-class classification, and copies
    per-class tile counts to readback buffer when `do_readback` is active."""
    vk.fill_buffer(cur_slot, buf_post_scratch, tile_base * 4, AAA_SHADE_CLASS_COUNT * 4 * 4, 0)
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
    push_scratch[2] = UInt32(mat_count)
    push_scratch[7] = UInt32(tile_base)
    push_scratch[8] = UInt32(num_tiles_sh)
    vk.dispatch_aaa(
        cur_slot,
        pipe_tile_classify,
        pipe_layout,
        desc_set,
        push_scratch,
        tiles_x_sh,
        tiles_y_sh,
    )
    vk.memory_barrier2(
        cur_slot,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_DRAW_INDIRECT | PIPELINE_COMPUTE | PIPELINE_TRANSFER,
        Int(ACCESS_INDIRECT_READ | ACCESS_SHADER_READ | ACCESS_TRANSFER_READ),
    )
    if do_readback:
        if rb_slot <= 0 or rb_slot - 1 >= len(readback_extra):
            for cls_i in range(AAA_SHADE_CLASS_COUNT):
                vk.copy_buffer(
                    cur_slot,
                    buf_post_scratch,
                    (tile_base + cls_i * 4) * 4,
                    buf_ldr_readback,
                    12 + cls_i * 4,
                    4,
                )
        else:
            for cls_i in range(AAA_SHADE_CLASS_COUNT):
                vk.copy_buffer(
                    cur_slot,
                    buf_post_scratch,
                    (tile_base + cls_i * 4) * 4,
                    readback_extra[rb_slot - 1],
                    12 + cls_i * 4,
                    4,
                )
