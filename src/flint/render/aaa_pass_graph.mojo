"""Modular Render Graph Topology, Direct Storage-Image Hi-Z Pyramid & Material Adapter (`aaa_pass_graph.mojo`).

Extracted from `aaa_renderer.mojo`:
  1. `AaaRenderGraphIds` + `build_default_aaa_render_graph(...)`: compiles the default 7-pass
     `AaaRenderGraph` with transient buffer/image aliasing.
  2. `create_image_mip_view(...)` / `destroy_image_mip_views(...)`: per-mip `VkImageView`
     creation (`baseMipLevel = mip, levelCount = 1`) for direct `R32_SFLOAT` storage-image Hi-Z.
  3. `record_hiz_downsample_pass(...)`: direct per-mip storage-image Reverse-Z Hi-Z reduction
     (eliminates all 11 per-frame `vkCmdCopyBufferToImage` copies and `buf_post_scratch` traffic!).
  4. `material_asset_to_aaa_16bit(...)`: preserves full 16-bit bindless texture IDs (`0..4095`)
     when adapting `MaterialAsset` to `AaaMaterial`.
"""
from flint.platform.vulkan import (
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ASPECT_COLOR,
    FORMAT_R32_SFLOAT,
    IMAGE_VIEW_TYPE_2D,
    LAYOUT_GENERAL,
    LAYOUT_SHADER_READ_ONLY,
    PIPELINE_COMPUTE,
    TYPE_IMAGE_VIEW_CREATE_INFO,
    VkMemReq,
    VulkanGpu,
    VulkanImage,
    call4,
    get64,
    put32,
    put64,
)
from flint.render.aaa_bsdf import AAA_MAT_MAX_TEX_ID, AaaMaterial
from flint.render.aaa_pass_staging import zero_push_scratch
from flint.render.aaa_render_graph import (
    AaaRenderGraph,
    RG_QUEUE_ASYNC_COMPUTE,
    RG_QUEUE_GRAPHICS,
    RG_USAGE_COLOR_ATT_WRITE,
    RG_USAGE_COMPUTE_READ,
    RG_USAGE_COMPUTE_WRITE,
    RG_USAGE_DEPTH_ATT_WRITE,
    RG_USAGE_INDIRECT_ARGS,
    RgResourceAccess,
)
from flint.render.aaa_visbuffer import AAA_HIZ_MAX_MIPS
from flint.render.aaa_vsm import VSM_TABLE_WORDS
from flint.render.material_graph import BINDLESS_SLOT_NONE, MaterialAsset


@fieldwise_init
struct AaaRenderGraphIds(Copyable, ImplicitlyCopyable, Movable):
    var vis: Int
    var depth: Int
    var indirect: Int
    var indirect_p2: Int
    var candidates: Int
    var vsm_req: Int
    var hdr: Int
    var oit: Int
    var post_img: Int
    var svgf: Int
    var tsr: Int


def build_default_aaa_render_graph(
    mut rg: AaaRenderGraph,
    render_w: Int,
    render_h: Int,
    output_w: Int,
    output_h: Int,
    max_draws: Int,
    req_p2: VkMemReq = VkMemReq(),
    req_cand: VkMemReq = VkMemReq(),
    req_hdr: VkMemReq = VkMemReq(),
    req_vis: VkMemReq = VkMemReq(),
    req_depth: VkMemReq = VkMemReq(),
    req_post_img: VkMemReq = VkMemReq(),
) -> AaaRenderGraphIds:
    """Constructs and compiles the default 7-pass AAA `AaaRenderGraph` with transient aliasing."""
    rg = AaaRenderGraph()
    var pix_r = render_w * render_h
    var pix_o = output_w * output_h
    var r_indirect = rg.add_resource("IndirectDrawCmds", 64 + max_draws * 20, transient=False, is_image=False)
    var r_indirect_p2 = rg.add_resource("IndirectDrawCmdsP2", 64 + max_draws * 20, transient=True, is_image=False)
    var r_candidates = rg.add_resource("OccludedCandidates", 64 + max_draws * 8, transient=True, is_image=False)
    var r_hiz = rg.add_resource("ReverseZDepth", pix_r * 4, transient=True, is_image=True)
    var r_vis = rg.add_resource("VisBuffer64", pix_r * 8, transient=True, is_image=True)
    var r_post_img = rg.add_resource("PostTransientImg", max(4096, req_post_img.size), transient=True, is_image=True)
    var r_vsm_req = rg.add_resource("VsmPageRequests", VSM_TABLE_WORDS * 4, transient=False, is_image=False)
    var r_hdr = rg.add_resource("LinearHdrScratch", pix_r * 32, transient=True, is_image=False)
    var r_svgf = rg.add_resource("SvgfPingPong", pix_r * 32, transient=False, is_image=False)
    var r_oit = rg.add_resource("Oit4NodePool", max(4096, pix_r * 32), transient=False, is_image=False)
    var r_tsr = rg.add_resource("TsrUpscaleScratch", pix_o * 16, transient=False, is_image=False)
    if req_p2.size > 0:
        rg.set_resource_requirements(r_indirect_p2, req_p2)
    if req_cand.size > 0:
        rg.set_resource_requirements(r_candidates, req_cand)
    if req_hdr.size > 0:
        rg.set_resource_requirements(r_hdr, req_hdr)
    if req_vis.size > 0:
        rg.set_resource_requirements(r_vis, req_vis)
    if req_depth.size > 0:
        rg.set_resource_requirements(r_hiz, req_depth)
    if req_post_img.size > 0:
        rg.set_resource_requirements(r_post_img, req_post_img)

    var p0 = List[RgResourceAccess]()
    p0.append(RgResourceAccess(r_indirect, RG_USAGE_COMPUTE_WRITE))
    p0.append(RgResourceAccess(r_indirect_p2, RG_USAGE_COMPUTE_WRITE))
    p0.append(RgResourceAccess(r_candidates, RG_USAGE_COMPUTE_WRITE))
    _ = rg.add_pass("MeshletCull", p0, RG_QUEUE_GRAPHICS)

    var p1 = List[RgResourceAccess]()
    p1.append(RgResourceAccess(r_indirect, RG_USAGE_INDIRECT_ARGS))
    p1.append(RgResourceAccess(r_indirect_p2, RG_USAGE_INDIRECT_ARGS))
    p1.append(RgResourceAccess(r_candidates, RG_USAGE_COMPUTE_READ))
    p1.append(RgResourceAccess(r_vis, RG_USAGE_COLOR_ATT_WRITE))
    p1.append(RgResourceAccess(r_hiz, RG_USAGE_DEPTH_ATT_WRITE))
    _ = rg.add_pass("VisBufferHwRaster", p1, RG_QUEUE_GRAPHICS)

    var p2 = List[RgResourceAccess]()
    p2.append(RgResourceAccess(r_vis, RG_USAGE_COMPUTE_READ))
    p2.append(RgResourceAccess(r_hiz, RG_USAGE_COMPUTE_READ))
    p2.append(RgResourceAccess(r_vsm_req, RG_USAGE_COMPUTE_WRITE))
    _ = rg.add_pass("VsmMarkPages", p2, RG_QUEUE_ASYNC_COMPUTE)

    var p3 = List[RgResourceAccess]()
    p3.append(RgResourceAccess(r_vis, RG_USAGE_COMPUTE_READ))
    p3.append(RgResourceAccess(r_hiz, RG_USAGE_COMPUTE_READ))
    p3.append(RgResourceAccess(r_vsm_req, RG_USAGE_COMPUTE_READ))
    p3.append(RgResourceAccess(r_hdr, RG_USAGE_COMPUTE_WRITE))
    _ = rg.add_pass("DeferredMultiLobeRtShade", p3, RG_QUEUE_GRAPHICS)

    var p4 = List[RgResourceAccess]()
    p4.append(RgResourceAccess(r_vis, RG_USAGE_COMPUTE_READ))
    p4.append(RgResourceAccess(r_hiz, RG_USAGE_COMPUTE_READ))
    p4.append(RgResourceAccess(r_hdr, RG_USAGE_COMPUTE_READ))
    p4.append(RgResourceAccess(r_svgf, RG_USAGE_COMPUTE_WRITE))
    _ = rg.add_pass("SvgfAtrousWavelet", p4, RG_QUEUE_GRAPHICS)

    var p5 = List[RgResourceAccess]()
    p5.append(RgResourceAccess(r_hiz, RG_USAGE_COMPUTE_READ))
    p5.append(RgResourceAccess(r_svgf, RG_USAGE_COMPUTE_READ))
    p5.append(RgResourceAccess(r_hdr, RG_USAGE_COMPUTE_WRITE))
    p5.append(RgResourceAccess(r_oit, RG_USAGE_COMPUTE_WRITE))
    p5.append(RgResourceAccess(r_post_img, RG_USAGE_COLOR_ATT_WRITE))
    _ = rg.add_pass("Oit6WayVolumetrics", p5, RG_QUEUE_GRAPHICS)

    var p6 = List[RgResourceAccess]()
    p6.append(RgResourceAccess(r_hiz, RG_USAGE_COMPUTE_READ))
    p6.append(RgResourceAccess(r_svgf, RG_USAGE_COMPUTE_READ))
    p6.append(RgResourceAccess(r_hdr, RG_USAGE_COMPUTE_READ))
    p6.append(RgResourceAccess(r_oit, RG_USAGE_COMPUTE_READ))
    p6.append(RgResourceAccess(r_post_img, RG_USAGE_COMPUTE_READ))
    p6.append(RgResourceAccess(r_tsr, RG_USAGE_COMPUTE_WRITE))
    _ = rg.add_pass("TsrV2AndDisplayOetf", p6, RG_QUEUE_GRAPHICS)

    _ = rg.compile()
    var ids = AaaRenderGraphIds(
        vis=r_vis,
        depth=r_hiz,
        indirect=r_indirect,
        indirect_p2=r_indirect_p2,
        candidates=r_candidates,
        vsm_req=r_vsm_req,
        hdr=r_hdr,
        oit=r_oit,
        post_img=r_post_img,
        svgf=r_svgf,
        tsr=r_tsr,
    )
    return ids


def build_v6_ssa_aaa_render_graph(
    mut rg: AaaRenderGraph,
    render_w: Int,
    render_h: Int,
    output_w: Int,
    output_h: Int,
    max_draws: Int,
    include_debug_dead_pass: Bool = False,
) -> AaaRenderGraphIds:
    """Builds the Flint v6 SSA-versioned DAG with explicit `ResourceVersion` edges,
    dynamic-rendering pass merging, Hi-Z Phase 2 disocclusion, async-compute VSM split,
    4-node K-buffer OIT, and `FlintTSR v4` exported sink."""
    rg = AaaRenderGraph()
    var pix_r = max(1, render_w * render_h)
    var pix_o = max(1, output_w * output_h)

    var r_indirect = rg.add_resource("IndirectDrawCmds", 64 + max_draws * 20, transient=False, is_image=False)
    var r_indirect_p2 = rg.add_resource("IndirectDrawCmdsP2", 64 + max_draws * 20, transient=True, is_image=False)
    var r_candidates = rg.add_resource("OccludedCandidates", 64 + max_draws * 8, transient=True, is_image=False)
    var r_hiz = rg.add_resource("ReverseZDepth", pix_r * 4, transient=True, is_image=True)
    var r_vis = rg.add_resource("VisBuffer64", pix_r * 8, transient=True, is_image=True)
    var r_post_img = rg.add_resource("PostTransientImg", max(4096, pix_r * 8), transient=True, is_image=True)
    var r_vsm_req = rg.add_resource("VsmPageRequests", VSM_TABLE_WORDS * 4, transient=False, is_image=False)
    var r_hdr = rg.add_resource("LinearHdrScratch", pix_r * 32, transient=True, is_image=False)
    var r_svgf = rg.add_resource("SvgfPingPong", pix_r * 32, transient=False, is_image=False)
    var r_oit = rg.add_resource("Oit4NodeKBuffer", max(4096, pix_r * 32), transient=False, is_image=False)
    var r_tsr = rg.add_resource("TsrV4OutputImg", pix_o * 8, transient=False, is_image=True, exported=True)
    var r_dead = rg.add_resource("UnusedDebugScratch", 4096, transient=True, is_image=False)

    var w_ind = rg.ssa_write(r_indirect, RG_USAGE_COMPUTE_WRITE)
    var w_ind2 = rg.ssa_write(r_indirect_p2, RG_USAGE_COMPUTE_WRITE)
    var w_cand = rg.ssa_write(r_candidates, RG_USAGE_COMPUTE_WRITE)
    var p0 = List[RgResourceAccess]()
    p0.append(w_ind[0].copy())
    p0.append(w_ind2[0].copy())
    p0.append(w_cand[0].copy())
    _ = rg.add_pass_ssa("MeshletCullP1", p0, RG_QUEUE_GRAPHICS)

    # Two adjacent graphics raster passes sharing VisBuffer + Depth attachments (eligible for Dynamic Rendering merge!)
    var w_vis1 = rg.ssa_write(r_vis, RG_USAGE_COLOR_ATT_WRITE)
    var w_dep1 = rg.ssa_write(r_hiz, RG_USAGE_DEPTH_ATT_WRITE)
    var p1a = List[RgResourceAccess]()
    p1a.append(rg.ssa_read(w_ind[1], RG_USAGE_INDIRECT_ARGS))
    p1a.append(w_vis1[0].copy())
    p1a.append(w_dep1[0].copy())
    _ = rg.add_pass_ssa("VisBufferOpaqueRaster", p1a, RG_QUEUE_GRAPHICS, can_merge_dynamic_rendering=True)

    var w_vis2 = rg.ssa_write(r_vis, RG_USAGE_COLOR_ATT_WRITE)
    var w_dep2 = rg.ssa_write(r_hiz, RG_USAGE_DEPTH_ATT_WRITE)
    var p1b = List[RgResourceAccess]()
    p1b.append(rg.ssa_read(w_ind2[1], RG_USAGE_INDIRECT_ARGS))
    p1b.append(rg.ssa_read(w_cand[1], RG_USAGE_COMPUTE_READ))
    p1b.append(w_vis2[0].copy())
    p1b.append(w_dep2[0].copy())
    _ = rg.add_pass_ssa("VisBufferAlphaMaskAndP2", p1b, RG_QUEUE_GRAPHICS, can_merge_dynamic_rendering=True)

    var w_vsm = rg.ssa_write(r_vsm_req, RG_USAGE_COMPUTE_WRITE)
    var p2 = List[RgResourceAccess]()
    p2.append(rg.ssa_read(w_vis2[1], RG_USAGE_COMPUTE_READ))
    p2.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
    p2.append(w_vsm[0].copy())
    _ = rg.add_pass_ssa("VsmMarkPagesAsync", p2, RG_QUEUE_ASYNC_COMPUTE)

    var w_hdr1 = rg.ssa_write(r_hdr, RG_USAGE_COMPUTE_WRITE)
    var p3 = List[RgResourceAccess]()
    p3.append(rg.ssa_read(w_vis2[1], RG_USAGE_COMPUTE_READ))
    p3.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
    p3.append(rg.ssa_read(w_vsm[1], RG_USAGE_COMPUTE_READ))
    p3.append(w_hdr1[0].copy())
    _ = rg.add_pass_ssa("DeferredMultiLobeRtShade", p3, RG_QUEUE_GRAPHICS)

    var w_svgf = rg.ssa_write(r_svgf, RG_USAGE_COMPUTE_WRITE)
    var p4 = List[RgResourceAccess]()
    p4.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
    p4.append(rg.ssa_read(w_hdr1[1], RG_USAGE_COMPUTE_READ))
    p4.append(w_svgf[0].copy())
    _ = rg.add_pass_ssa("SvgfAndReblurDenoise", p4, RG_QUEUE_GRAPHICS)

    var w_hdr2 = rg.ssa_write(r_hdr, RG_USAGE_COMPUTE_WRITE)
    var w_oit = rg.ssa_write(r_oit, RG_USAGE_COMPUTE_WRITE)
    var w_post = rg.ssa_write(r_post_img, RG_USAGE_COLOR_ATT_WRITE)
    var p5 = List[RgResourceAccess]()
    p5.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
    p5.append(rg.ssa_read(w_svgf[1], RG_USAGE_COMPUTE_READ))
    p5.append(w_hdr2[0].copy())
    p5.append(w_oit[0].copy())
    p5.append(w_post[0].copy())
    _ = rg.add_pass_ssa("KBufferOitAndGlassWater", p5, RG_QUEUE_GRAPHICS)

    var w_tsr = rg.ssa_write(r_tsr, RG_USAGE_COMPUTE_WRITE)
    var p6 = List[RgResourceAccess]()
    p6.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
    p6.append(rg.ssa_read(w_hdr2[1], RG_USAGE_COMPUTE_READ))
    p6.append(rg.ssa_read(w_oit[1], RG_USAGE_COMPUTE_READ))
    p6.append(rg.ssa_read(w_post[1], RG_USAGE_COMPUTE_READ))
    p6.append(w_tsr[0].copy())
    _ = rg.add_pass_ssa("FlintTsrV4ResolveAndHdr", p6, RG_QUEUE_GRAPHICS)

    if include_debug_dead_pass:
        var w_dead = rg.ssa_write(r_dead, RG_USAGE_COMPUTE_WRITE)
        var pd = List[RgResourceAccess]()
        pd.append(rg.ssa_read(w_vis2[1], RG_USAGE_COMPUTE_READ))
        pd.append(w_dead[0].copy())
        _ = rg.add_pass_ssa("UnreferencedDebugPass", pd, RG_QUEUE_GRAPHICS)

    _ = rg.compile(cull_dead_passes=True)
    return AaaRenderGraphIds(
        vis=r_vis,
        depth=r_hiz,
        indirect=r_indirect,
        indirect_p2=r_indirect_p2,
        candidates=r_candidates,
        vsm_req=r_vsm_req,
        hdr=r_hdr,
        oit=r_oit,
        post_img=r_post_img,
        svgf=r_svgf,
        tsr=r_tsr,
    )


def create_image_mip_view(
    mut vk: VulkanGpu,
    img_handle: Int,
    format: UInt32,
    mip_level: Int,
    aspect: UInt32 = ASPECT_COLOR,
) -> Int:
    """Creates a single-mip `VkImageView` (`baseMipLevel = mip_level, levelCount = 1`) for direct storage-image access."""
    if vk.device == 0 or img_handle == 0:
        return 0
    var saved = vk.mark()
    var view_info = vk.scratch(80)
    put32(view_info, TYPE_IMAGE_VIEW_CREATE_INFO)
    put64(view_info + 24, img_handle)
    put32(view_info + 32, IMAGE_VIEW_TYPE_2D)
    put32(view_info + 36, format)
    put32(view_info + 56, aspect)
    put32(view_info + 60, UInt32(mip_level))
    put32(view_info + 64, UInt32(1))
    put32(view_info + 68, UInt32(0))
    put32(view_info + 72, UInt32(1))
    var slot = vk.scratch(8)
    var res = call4(vk.device_call("vkCreateImageView"), vk.device, view_info, 0, slot)
    var view = get64(slot)
    vk.reset_to(saved)
    if not vk.check(res, "vkCreateImageView(mip)"):
        return 0
    return view


def create_hiz_mip_views(mut vk: VulkanGpu, hiz_img: VulkanImage, mip_levels: Int) -> List[Int]:
    """Creates one `R32_SFLOAT` storage-image `VkImageView` per Hi-Z mip level (`0..mip_levels-1`)."""
    var views = List[Int](capacity=mip_levels)
    if hiz_img.image == 0 or mip_levels <= 0:
        return views^
    var clamped = min(mip_levels, AAA_HIZ_MAX_MIPS)
    for m in range(clamped):
        views.append(create_image_mip_view(vk, hiz_img.image, FORMAT_R32_SFLOAT, m, ASPECT_COLOR))
    return views^


def destroy_image_mip_views(mut vk: VulkanGpu, mut views: List[Int]):
    """Destroys all per-mip `VkImageView` handles cleanly."""
    for i in range(len(views)):
        if views[i] != 0:
            vk.destroy_image_view(views[i])
    views.clear()


def bind_hiz_mip_views_to_sets(
    mut vk: VulkanGpu,
    desc_sets: List[Int],
    hiz_mip_views: List[Int],
    hiz_mip_binding_base: Int,
):
    """Binds per-mip `R32_SFLOAT` Hi-Z storage-image views (`LAYOUT_GENERAL`) into every frame descriptor set."""
    if len(hiz_mip_views) == 0:
        return
    var fallback_v = hiz_mip_views[0]
    for ds_i in range(len(desc_sets)):
        var ds = desc_sets[ds_i]
        for m in range(AAA_HIZ_MAX_MIPS):
            var v = hiz_mip_views[m] if m < len(hiz_mip_views) else fallback_v
            if v != 0:
                vk.write_aaa_storage_image(ds, hiz_mip_binding_base + m, v, LAYOUT_GENERAL)


def record_hiz_downsample_pass(
    mut vk: VulkanGpu,
    cur_slot: Int,
    pipe_hiz_downsample: Int,
    pipe_layout: Int,
    desc_set: Int,
    mut hiz_img: VulkanImage,
    hiz_mip_levels: Int,
    render_w: Int,
    render_h: Int,
    mut push_scratch: List[UInt32],
) -> Bool:
    """Builds the multi-mip conservative Reverse-Z min-reduction Hi-Z pyramid (`hiz_img`) directly via
    per-mip `R32_SFLOAT` storage-image views — zero `vkCmdCopyBufferToImage` copies and zero heap allocations!"""
    if pipe_hiz_downsample == 0 or hiz_img.image == 0 or hiz_mip_levels <= 0:
        return False
    vk.transition_image(
        cur_slot,
        hiz_img,
        LAYOUT_GENERAL,
        PIPELINE_COMPUTE,
        ACCESS_SHADER_READ,
        PIPELINE_COMPUTE,
        ACCESS_SHADER_WRITE | ACCESS_SHADER_READ,
    )
    var mw = render_w
    var mh = render_h
    var prev_w = mw
    var prev_h = mh
    var mips = min(hiz_mip_levels, AAA_HIZ_MAX_MIPS)
    for m in range(mips):
        zero_push_scratch(push_scratch)
        push_scratch[0] = UInt32(mw)
        push_scratch[1] = UInt32(mh)
        push_scratch[2] = UInt32(prev_w)
        push_scratch[3] = UInt32(prev_h)
        push_scratch[6] = UInt32(m)
        vk.dispatch_aaa(
            cur_slot,
            pipe_hiz_downsample,
            pipe_layout,
            desc_set,
            push_scratch,
            (mw + 7) // 8,
            (mh + 7) // 8,
        )
        if m + 1 < mips:
            vk.memory_barrier2(
                cur_slot,
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_WRITE),
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_READ),
            )
        prev_w = mw
        prev_h = mh
        mw = max(1, mw >> 1)
        mh = max(1, mh >> 1)

    vk.transition_image(
        cur_slot,
        hiz_img,
        LAYOUT_SHADER_READ_ONLY,
        PIPELINE_COMPUTE,
        ACCESS_SHADER_WRITE,
        PIPELINE_COMPUTE,
        ACCESS_SHADER_READ,
    )
    return True


def material_asset_to_aaa_16bit(mat: MaterialAsset) -> AaaMaterial:
    """Converts `MaterialAsset` -> `AaaMaterial` while preserving full 16-bit bindless texture IDs (`0..4095`)."""
    var out = mat.to_aaa_material()
    out.albedo_tex = (
        Int(mat.albedo_slot)
        if (mat.albedo_slot != BINDLESS_SLOT_NONE and Int(mat.albedo_slot) < AAA_MAT_MAX_TEX_ID)
        else -1
    )
    out.normal_tex = (
        Int(mat.normal_slot)
        if (mat.normal_slot != BINDLESS_SLOT_NONE and Int(mat.normal_slot) < AAA_MAT_MAX_TEX_ID)
        else -1
    )
    out.orm_tex = (
        Int(mat.orm_slot)
        if (mat.orm_slot != BINDLESS_SLOT_NONE and Int(mat.orm_slot) < AAA_MAT_MAX_TEX_ID)
        else -1
    )
    out.detail_normal_tex = (
        Int(mat.detail_normal_slot)
        if (mat.detail_normal_slot != BINDLESS_SLOT_NONE and Int(mat.detail_normal_slot) < AAA_MAT_MAX_TEX_ID)
        else -1
    )
    return out^
