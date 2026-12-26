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
    CommandRecorder,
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
    var tsr4_cur: Int
    var tsr4_meta: Int
    var vsm_img: Int
    var tsr4_hist_a: Int
    var tsr4_hist_b: Int
    var tsr4_lock_a: Int
    var tsr4_lock_b: Int

    def __init__(out self):
        self.vis = -1
        self.depth = -1
        self.indirect = -1
        self.indirect_p2 = -1
        self.candidates = -1
        self.vsm_req = -1
        self.hdr = -1
        self.oit = -1
        self.post_img = -1
        self.svgf = -1
        self.tsr = -1
        self.tsr4_cur = -1
        self.tsr4_meta = -1
        self.vsm_img = -1
        self.tsr4_hist_a = -1
        self.tsr4_hist_b = -1
        self.tsr4_lock_a = -1
        self.tsr4_lock_b = -1


def build_v6_ssa_aaa_render_graph(
    mut rg: AaaRenderGraph,
    render_w: Int,
    render_h: Int,
    output_w: Int,
    output_h: Int,
    max_draws: Int,
    include_debug_dead_pass: Bool = False,
    req_p2: VkMemReq = VkMemReq(),
    req_cand: VkMemReq = VkMemReq(),
    req_hdr: VkMemReq = VkMemReq(),
    req_vis: VkMemReq = VkMemReq(),
    req_depth: VkMemReq = VkMemReq(),
    req_post_img: VkMemReq = VkMemReq(),
    req_tsr4_cur: VkMemReq = VkMemReq(),
    req_tsr4_meta: VkMemReq = VkMemReq(),
    enable_sota_shadow_gpu: Bool = False,
    enable_sota_atmo: Bool = False,
    enable_froxel: Bool = False,
    enable_rt_sun_shadow: Bool = False,
    enable_cloud_shadow: Bool = False,
    enable_restir_di: Bool = False,
    enable_restir_gi: Bool = False,
    enable_neural_nrc: Bool = False,
    enable_spec_reblur: Bool = False,
    enable_3dgs: Bool = False,
    enable_bloom: Bool = False,
    enable_display_tonemap_ui: Bool = False,
    preserve_vis_depth_for_picking: Bool = True,
    enable_pathtrace: Bool = False,
    tsr4_parity: Int = 0,
    enable_async_blas_refit: Bool = False,
    enable_gpu_particle_sim: Bool = False,
    enable_ocean_fft: Bool = False,
) -> AaaRenderGraphIds:
    """Builds the live Flint v12 SSA-versioned DAG with explicit `ResourceVersion` edges,
    dynamic-rendering pass merging, Hi-Z Phase 2 disocclusion, async-compute VSM/Atmosphere/Cloud split,
    conditional `PathTraceAndDenoise` + feature passes (`SotaShadowGpu`, `SotaAtmosphere`, `Froxel`,
    `RtSunShadow`, `CloudShadowMap`, `ReSTIR` + `MAX_TC_NRC`, `SpecReblur`, `3DGS`, `Bloom`,
    `DisplayTonemapUi`), graph-tracked `vsm_img` / `tsr4_hist_a/b` / `tsr4_lock_a/b` transitions,
    real `OffsetAllocator`-bound transient images, and exported sink."""
    rg = AaaRenderGraph()
    var pix_r = max(1, render_w * render_h)
    var pix_o = max(1, output_w * output_h)

    var eff_tsr4_cur_req = req_tsr4_cur if req_tsr4_cur.size > 0 else req_post_img
    var r_indirect = rg.add_resource("IndirectDrawCmds", 64 + max_draws * 20, transient=False, is_image=False)
    var r_indirect_p2 = rg.add_resource("IndirectDrawCmdsP2", 64 + max_draws * 20, transient=True, is_image=False)
    var r_candidates = rg.add_resource("OccludedCandidates", 64 + max_draws * 8, transient=True, is_image=False)
    var r_hiz = rg.add_resource("ReverseZDepth", pix_r * 4, transient=True, is_image=True)
    var r_vis = rg.add_resource("VisBuffer64", pix_r * 8, transient=True, is_image=True)
    var r_tsr4_cur = rg.add_resource(
        "Tsr4CurTransientImg", max(4096, max(eff_tsr4_cur_req.size, pix_r * 4)), transient=True, is_image=True
    )
    var r_tsr4_meta = rg.add_resource(
        "Tsr4MetaTransientImg", max(4096, max(req_tsr4_meta.size, pix_r * 8)), transient=True, is_image=True
    )
    var r_vsm_img = rg.add_resource("VsmPhysicalAtlasImg", 2048 * 2048 * 4, transient=False, is_image=True)
    var r_tsr4_hist_a = rg.add_resource("Tsr4HistAImg", pix_o * 4, transient=False, is_image=True)
    var r_tsr4_hist_b = rg.add_resource("Tsr4HistBImg", pix_o * 4, transient=False, is_image=True)
    var r_tsr4_lock_a = rg.add_resource("Tsr4LockAImg", pix_o * 4, transient=False, is_image=True)
    var r_tsr4_lock_b = rg.add_resource("Tsr4LockBImg", pix_o * 4, transient=False, is_image=True)
    var r_vsm_req = rg.add_resource("VsmPageRequests", VSM_TABLE_WORDS * 4, transient=False, is_image=False)
    var r_hdr = rg.add_resource("LinearHdrScratch", pix_r * 32, transient=True, is_image=False)
    var r_svgf = rg.add_resource("SvgfPingPong", pix_r * 32, transient=False, is_image=False)
    var r_oit = rg.add_resource("Oit4NodeKBuffer", max(4096, pix_r * 32), transient=False, is_image=False)
    var r_tsr = rg.add_resource(
        "TsrV4OutputImg", pix_o * 8, transient=False, is_image=True, exported=(not enable_display_tonemap_ui)
    )
    var r_dead = rg.add_resource("UnusedDebugScratch", 4096, transient=True, is_image=False)

    # Conditional feature resources
    var r_sota_shadow = rg.add_resource("SotaShadowMask", max(4096, pix_r * 4), transient=False, is_image=False)
    var r_sota_atmo = rg.add_resource("SotaAtmoLuts", 65536, transient=False, is_image=False)
    var r_froxel = rg.add_resource("FroxelPrefixLut", 160 * 90 * 64 * 8, transient=False, is_image=False)
    var r_rt_sun = rg.add_resource("RtSunShadowMask", max(4096, pix_r * 4), transient=False, is_image=False)
    var r_cloud_sh = rg.add_resource("CloudShadowLut", 256 * 256 * 4, transient=False, is_image=False)
    var r_dyn_blas = rg.add_resource("DynamicBlasRefit", 4096, transient=False, is_image=False)
    var r_surfcache = rg.add_resource("SurfaceCacheAndWrc", 4096 * 16, transient=False, is_image=False)
    var r_clusters = rg.add_resource("ClusterLightsGrid", 65536, transient=False, is_image=False)
    var r_tile_classify = rg.add_resource("TileClassifyLists", max(4096, pix_r // 4), transient=False, is_image=False)
    var r_particle_sim = rg.add_resource("GpuParticleSimBuf", 65536, transient=False, is_image=False)
    var r_ocean_fft = rg.add_resource("OceanFftSurfaceBuf", 65536, transient=False, is_image=False)
    var r_nrc_q = rg.add_resource("NrcQueryBuf", max(4096, pix_r * 16), transient=False, is_image=False)
    var r_nrc_r = rg.add_resource("NrcRadianceBuf", max(4096, pix_r * 12), transient=False, is_image=False)
    var r_nrc_t = rg.add_resource("NrcTrainBuf", 65536, transient=False, is_image=False)
    var r_restir_di = rg.add_resource("RestirDiReservoirs", max(4096, pix_r * 16), transient=False, is_image=False)
    var r_restir_gi = rg.add_resource("RestirGiReservoirs", max(4096, pix_r * 32), transient=False, is_image=False)
    var r_display = rg.add_resource(
        "DisplayPresentImg", pix_o * 8, transient=False, is_image=True, exported=enable_display_tonemap_ui
    )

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
    if eff_tsr4_cur_req.size > 0:
        rg.set_resource_requirements(r_tsr4_cur, eff_tsr4_cur_req)
    if req_tsr4_meta.size > 0:
        rg.set_resource_requirements(r_tsr4_meta, req_tsr4_meta)

    if enable_pathtrace:
        var w_pt_hdr = rg.ssa_write(r_hdr, RG_USAGE_COMPUTE_WRITE)
        var w_pt_tsr = rg.ssa_write(r_tsr, RG_USAGE_COMPUTE_WRITE)
        var w_pt_cur = rg.ssa_write(r_tsr4_cur, RG_USAGE_COMPUTE_WRITE)
        var w_pt_meta = rg.ssa_write(r_tsr4_meta, RG_USAGE_COMPUTE_WRITE)
        var p_pt = List[RgResourceAccess]()
        p_pt.append(w_pt_hdr[0].copy())
        p_pt.append(w_pt_tsr[0].copy())
        p_pt.append(w_pt_cur[0].copy())
        p_pt.append(w_pt_meta[0].copy())
        _ = rg.add_pass_ssa("PathTraceAndDenoise", p_pt, RG_QUEUE_GRAPHICS)

        if enable_bloom:
            var w_blm_pt = rg.ssa_write(r_tsr, RG_USAGE_COMPUTE_WRITE)
            var pbl_pt = List[RgResourceAccess]()
            pbl_pt.append(rg.ssa_read(rg.ssa_current_version(r_tsr), RG_USAGE_COMPUTE_READ))
            pbl_pt.append(w_blm_pt[0].copy())
            _ = rg.add_pass_ssa("Bloom", pbl_pt, RG_QUEUE_GRAPHICS)

        if enable_display_tonemap_ui:
            var w_disp1_pt = rg.ssa_write(r_display, RG_USAGE_COMPUTE_WRITE)
            var ptone_pt = List[RgResourceAccess]()
            ptone_pt.append(rg.ssa_read(rg.ssa_current_version(r_tsr), RG_USAGE_COMPUTE_READ))
            ptone_pt.append(rg.ssa_read(w_pt_cur[1], RG_USAGE_COMPUTE_READ))
            ptone_pt.append(rg.ssa_read(w_pt_meta[1], RG_USAGE_COMPUTE_READ))
            ptone_pt.append(w_disp1_pt[0].copy())
            _ = rg.add_pass_ssa("CinemaDisplayTonemap", ptone_pt, RG_QUEUE_GRAPHICS)

            var w_disp_pt = rg.ssa_write(r_display, RG_USAGE_COLOR_ATT_WRITE)
            var pui_pt = List[RgResourceAccess]()
            pui_pt.append(rg.ssa_read(w_disp1_pt[1], RG_USAGE_COMPUTE_READ))
            pui_pt.append(w_disp_pt[0].copy())
            _ = rg.add_pass_ssa("DisplayTonemapUi", pui_pt, RG_QUEUE_GRAPHICS)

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
            post_img=r_tsr4_cur,
            svgf=r_svgf,
            tsr=r_tsr,
            tsr4_cur=r_tsr4_cur,
            tsr4_meta=r_tsr4_meta,
            vsm_img=r_vsm_img,
            tsr4_hist_a=r_tsr4_hist_a,
            tsr4_hist_b=r_tsr4_hist_b,
            tsr4_lock_a=r_tsr4_lock_a,
            tsr4_lock_b=r_tsr4_lock_b,
        )

    # Early independent Async-Compute wave (zero input dependencies -> `overlap_capable = True` Batch 0!):
    # `SotaAtmosphere`, `CloudShadowMap`, and `DynamicBlasRefitAsync` overlap concurrently with Graphics VisBuffer!
    var v_atmo = rg.ssa_current_version(r_sota_atmo)
    if enable_sota_atmo:
        var w_atmo = rg.ssa_write(r_sota_atmo, RG_USAGE_COMPUTE_WRITE)
        var pa = List[RgResourceAccess]()
        pa.append(w_atmo[0].copy())
        _ = rg.add_pass_ssa("SotaAtmosphere", pa, RG_QUEUE_ASYNC_COMPUTE)
        v_atmo = w_atmo[1]

    var v_cloud = rg.ssa_current_version(r_cloud_sh)
    if enable_cloud_shadow:
        var w_cld = rg.ssa_write(r_cloud_sh, RG_USAGE_COMPUTE_WRITE)
        var pc = List[RgResourceAccess]()
        pc.append(w_cld[0].copy())
        _ = rg.add_pass_ssa("CloudShadowMap", pc, RG_QUEUE_ASYNC_COMPUTE)
        v_cloud = w_cld[1]

    var v_dyn_blas = rg.ssa_current_version(r_dyn_blas)
    if enable_async_blas_refit:
        var w_db = rg.ssa_write(r_dyn_blas, RG_USAGE_COMPUTE_WRITE)
        var pdb = List[RgResourceAccess]()
        pdb.append(w_db[0].copy())
        _ = rg.add_pass_ssa("DynamicBlasRefitAsync", pdb, RG_QUEUE_ASYNC_COMPUTE)
        v_dyn_blas = w_db[1]

    var w_ind = rg.ssa_write(r_indirect, RG_USAGE_COMPUTE_WRITE)
    var w_ind2 = rg.ssa_write(r_indirect_p2, RG_USAGE_COMPUTE_WRITE)
    var w_cand = rg.ssa_write(r_candidates, RG_USAGE_COMPUTE_WRITE)
    var p0 = List[RgResourceAccess]()
    p0.append(w_ind[0].copy())
    p0.append(w_ind2[0].copy())
    p0.append(w_cand[0].copy())
    _ = rg.add_pass_ssa("MeshletCullP1", p0, RG_QUEUE_GRAPHICS)

    # Pass 1 & Pass 2: Adjacent graphics raster passes sharing VisBuffer + Depth attachments (Dynamic Rendering merge!)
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

    # VSM page marking stays on `RG_QUEUE_GRAPHICS` (kills 0%-overlap async split & preserves exclusive VisBuffer/Depth DCC/HTILE!)
    var w_vsm = rg.ssa_write(r_vsm_req, RG_USAGE_COMPUTE_WRITE)
    var p2 = List[RgResourceAccess]()
    p2.append(rg.ssa_read(w_vis2[1], RG_USAGE_COMPUTE_READ))
    p2.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
    p2.append(w_vsm[0].copy())
    _ = rg.add_pass_ssa("VsmMarkPagesAsync", p2, RG_QUEUE_GRAPHICS)

    # Real Async Compute Overlap (`RG_QUEUE_ASYNC_COMPUTE`): zero VisBuffer/Depth dependency -> overlaps with VisBuffer/VSM!
    var w_cl = rg.ssa_write(r_clusters, RG_USAGE_COMPUTE_WRITE)
    var p_cl_async = List[RgResourceAccess]()
    p_cl_async.append(w_cl[0].copy())
    _ = rg.add_pass_ssa("ClusterLightAssignAsync", p_cl_async, RG_QUEUE_ASYNC_COMPUTE)

    var v_psim = rg.ssa_current_version(r_particle_sim)
    if enable_gpu_particle_sim:
        var w_psim = rg.ssa_write(r_particle_sim, RG_USAGE_COMPUTE_WRITE)
        var p_psim = List[RgResourceAccess]()
        p_psim.append(w_psim[0].copy())
        _ = rg.add_pass_ssa("GpuParticleSim", p_psim, RG_QUEUE_ASYNC_COMPUTE)
        v_psim = w_psim[1]

    var v_ocean = rg.ssa_current_version(r_ocean_fft)
    if enable_ocean_fft:
        var w_oc = rg.ssa_write(r_ocean_fft, RG_USAGE_COMPUTE_WRITE)
        var p_oc = List[RgResourceAccess]()
        p_oc.append(w_oc[0].copy())
        _ = rg.add_pass_ssa("OceanFft", p_oc, RG_QUEUE_ASYNC_COMPUTE)
        v_ocean = w_oc[1]

    # Pre-shade lighting preparation passes on Graphics queue
    # Only the graphics pass rasterizes the atlas. Async compute writes page requests.
    var v_atlas = rg.ssa_current_version(r_vsm_img)
    var v_sota_sh = rg.ssa_current_version(r_sota_shadow)
    if enable_sota_shadow_gpu:
        var w_sh = rg.ssa_write(r_sota_shadow, RG_USAGE_COMPUTE_WRITE)
        var psh = List[RgResourceAccess]()
        psh.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
        psh.append(rg.ssa_read(w_vsm[1], RG_USAGE_COMPUTE_READ))
        var w_vsm_img = rg.ssa_write(r_vsm_img, RG_USAGE_DEPTH_ATT_WRITE)
        psh.append(w_vsm_img[0].copy())
        v_atlas = w_vsm_img[1]
        psh.append(w_sh[0].copy())
        _ = rg.add_pass_ssa("SotaShadowGpu", psh, RG_QUEUE_GRAPHICS)
        v_sota_sh = w_sh[1]

    var v_frox = rg.ssa_current_version(r_froxel)
    if enable_froxel:
        var w_fx = rg.ssa_write(r_froxel, RG_USAGE_COMPUTE_WRITE)
        var pfx = List[RgResourceAccess]()
        pfx.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
        if enable_sota_shadow_gpu:
            pfx.append(rg.ssa_read(v_sota_sh, RG_USAGE_COMPUTE_READ))
        pfx.append(w_fx[0].copy())
        _ = rg.add_pass_ssa("Froxel", pfx, RG_QUEUE_GRAPHICS)
        v_frox = w_fx[1]

    var v_rt_sun = rg.ssa_current_version(r_rt_sun)
    if enable_rt_sun_shadow:
        var w_rs = rg.ssa_write(r_rt_sun, RG_USAGE_COMPUTE_WRITE)
        var prs = List[RgResourceAccess]()
        prs.append(rg.ssa_read(w_vis2[1], RG_USAGE_COMPUTE_READ))
        prs.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
        if enable_async_blas_refit:
            prs.append(rg.ssa_read(v_dyn_blas, RG_USAGE_COMPUTE_READ))
        prs.append(w_rs[0].copy())
        _ = rg.add_pass_ssa("RtSunShadow", prs, RG_QUEUE_GRAPHICS)
        v_rt_sun = w_rs[1]

    # Fine-grained Deferred Lighting sub-passes:
    #   1. `DeferredTileClassifyAndClusters`: tile material classification + local shadow maps (reads async `ClusterLightAssignAsync`)
    #   2. `DeferredMultiLobeRtShade`: per-class BSDF shading, VSM/RT shadows, reflections & indirect GI
    #   3. `SdfGiAndSurfaceCacheUpdate`: non-RT FLSD 5-cone SDF AO/GI + Lumen surface cache / WRC update
    var w_tc = rg.ssa_write(r_tile_classify, RG_USAGE_COMPUTE_WRITE)
    var p3a = List[RgResourceAccess]()
    p3a.append(rg.ssa_read(w_vis2[1], RG_USAGE_COMPUTE_READ))
    p3a.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
    p3a.append(rg.ssa_read(w_cl[1], RG_USAGE_COMPUTE_READ))
    p3a.append(w_tc[0].copy())
    _ = rg.add_pass_ssa("DeferredTileClassifyAndClusters", p3a, RG_QUEUE_GRAPHICS)

    var w_hdr1 = rg.ssa_write(r_hdr, RG_USAGE_COMPUTE_WRITE)
    var w_sc1 = rg.ssa_write(r_surfcache, RG_USAGE_COMPUTE_WRITE)
    var p3 = List[RgResourceAccess]()
    p3.append(rg.ssa_read(w_vis2[1], RG_USAGE_COMPUTE_READ))
    p3.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
    p3.append(rg.ssa_read(w_vsm[1], RG_USAGE_COMPUTE_READ))
    p3.append(rg.ssa_read(v_atlas, RG_USAGE_COMPUTE_READ))
    p3.append(rg.ssa_read(w_cl[1], RG_USAGE_COMPUTE_READ))
    p3.append(rg.ssa_read(w_tc[1], RG_USAGE_COMPUTE_READ))
    if enable_sota_shadow_gpu:
        p3.append(rg.ssa_read(v_sota_sh, RG_USAGE_COMPUTE_READ))
    if enable_sota_atmo:
        p3.append(rg.ssa_read(v_atmo, RG_USAGE_COMPUTE_READ))
    if enable_cloud_shadow:
        p3.append(rg.ssa_read(v_cloud, RG_USAGE_COMPUTE_READ))
    if enable_froxel:
        p3.append(rg.ssa_read(v_frox, RG_USAGE_COMPUTE_READ))
    if enable_rt_sun_shadow:
        p3.append(rg.ssa_read(v_rt_sun, RG_USAGE_COMPUTE_READ))
    if enable_async_blas_refit:
        p3.append(rg.ssa_read(v_dyn_blas, RG_USAGE_COMPUTE_READ))
    p3.append(w_hdr1[0].copy())
    p3.append(w_sc1[0].copy())
    _ = rg.add_pass_ssa("DeferredMultiLobeRtShade", p3, RG_QUEUE_GRAPHICS)

    var w_hdr_gi = rg.ssa_write(r_hdr, RG_USAGE_COMPUTE_WRITE)
    var w_sc2 = rg.ssa_write(r_surfcache, RG_USAGE_COMPUTE_WRITE)
    var p3b = List[RgResourceAccess]()
    p3b.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
    p3b.append(rg.ssa_read(w_hdr1[1], RG_USAGE_COMPUTE_READ))
    p3b.append(rg.ssa_read(w_sc1[1], RG_USAGE_COMPUTE_READ))
    p3b.append(w_hdr_gi[0].copy())
    p3b.append(w_sc2[0].copy())
    _ = rg.add_pass_ssa("SdfGiAndSurfaceCacheUpdate", p3b, RG_QUEUE_GRAPHICS)

    # Wire opt-in ReSTIR DI/GI & MAX GPU TC-NRC passes directly through `add_opt_in_neural_lighting_passes`!
    _ = rg.add_opt_in_neural_lighting_passes(
        enable_restir_di,
        enable_restir_gi,
        enable_neural_nrc,
        r_hdr,
        r_surfcache,
        r_clusters,
        r_nrc_q,
        r_nrc_r,
        r_nrc_t,
        r_restir_di,
        r_restir_gi,
    )

    var w_svgf = rg.ssa_write(r_svgf, RG_USAGE_COMPUTE_WRITE)
    var p4 = List[RgResourceAccess]()
    p4.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
    p4.append(rg.ssa_read(rg.ssa_current_version(r_hdr), RG_USAGE_COMPUTE_READ))
    # SVGF resolves its final wavelet pass back into the HDR buffer.
    var w_svgf_hdr = rg.ssa_write(r_hdr, RG_USAGE_COMPUTE_WRITE)
    p4.append(w_svgf_hdr[0].copy())
    p4.append(w_svgf[0].copy())
    _ = rg.add_pass_ssa("SvgfAndReblurDenoise", p4, RG_QUEUE_GRAPHICS)

    if enable_spec_reblur:
        var w_sr = rg.ssa_write(r_hdr, RG_USAGE_COMPUTE_WRITE)
        var psr = List[RgResourceAccess]()
        psr.append(rg.ssa_read(w_svgf[1], RG_USAGE_COMPUTE_READ))
        psr.append(rg.ssa_read(w_svgf_hdr[1], RG_USAGE_COMPUTE_READ))
        psr.append(w_sr[0].copy())
        _ = rg.add_pass_ssa("SpecReblur", psr, RG_QUEUE_ASYNC_COMPUTE)

    # Fine-grained Translucency & VFX sub-passes:
    #   1. `KBufferOitAndGlassWater`: refractive glass, shallow-water / HZB water & 4-node K-buffer OIT
    #   2. `GpuParticlesAndVfxComposite`: 64K GPU particles, ribbons, mesh particles & flipbook tile composite
    var hdr_before_oit = rg.ssa_current_version(r_hdr)
    var w_hdr2 = rg.ssa_write(r_hdr, RG_USAGE_COMPUTE_WRITE)
    var w_oit1 = rg.ssa_write(r_oit, RG_USAGE_COMPUTE_WRITE)
    var p5 = List[RgResourceAccess]()
    if preserve_vis_depth_for_picking:
        p5.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
    p5.append(rg.ssa_read(w_svgf[1], RG_USAGE_COMPUTE_READ))
    p5.append(rg.ssa_read(hdr_before_oit, RG_USAGE_COMPUTE_READ))
    if enable_froxel:
        p5.append(rg.ssa_read(v_frox, RG_USAGE_COMPUTE_READ))
    if enable_ocean_fft:
        p5.append(rg.ssa_read(v_ocean, RG_USAGE_COMPUTE_READ))
    p5.append(w_hdr2[0].copy())
    p5.append(w_oit1[0].copy())
    _ = rg.add_pass_ssa("KBufferOitAndGlassWater", p5, RG_QUEUE_GRAPHICS)

    var w_hdr2b = rg.ssa_write(r_hdr, RG_USAGE_COMPUTE_WRITE)
    var w_oit = rg.ssa_write(r_oit, RG_USAGE_COMPUTE_WRITE)
    var p5b = List[RgResourceAccess]()
    p5b.append(rg.ssa_read(w_hdr2[1], RG_USAGE_COMPUTE_READ))
    p5b.append(rg.ssa_read(w_oit1[1], RG_USAGE_COMPUTE_READ))
    if enable_froxel:
        p5b.append(rg.ssa_read(v_frox, RG_USAGE_COMPUTE_READ))
    if enable_gpu_particle_sim:
        p5b.append(rg.ssa_read(v_psim, RG_USAGE_COMPUTE_READ))
    p5b.append(w_hdr2b[0].copy())
    p5b.append(w_oit[0].copy())
    _ = rg.add_pass_ssa("GpuParticlesAndVfxComposite", p5b, RG_QUEUE_GRAPHICS)

    if enable_3dgs:
        var w_gs = rg.ssa_write(r_hdr, RG_USAGE_COMPUTE_WRITE)
        var pgs = List[RgResourceAccess]()
        pgs.append(rg.ssa_read(rg.ssa_current_version(r_hdr), RG_USAGE_COMPUTE_READ))
        pgs.append(w_gs[0].copy())
        _ = rg.add_pass_ssa("3DGS", pgs, RG_QUEUE_GRAPHICS)

    # Split TSR v4 into explicit pack + resolve passes so the SSA render graph automatically manages all
    # `tsr4_cur`/`tsr4_meta` (`GENERAL` -> `SHADER_READ_ONLY`) & ping-pong `tsr4_hist/lock` image transitions!
    var tsr_par = tsr4_parity & 1
    var r_tsr_h_in = r_tsr4_hist_a if tsr_par == 0 else r_tsr4_hist_b
    var r_tsr_h_out = r_tsr4_hist_b if tsr_par == 0 else r_tsr4_hist_a
    var r_tsr_l_in = r_tsr4_lock_a if tsr_par == 0 else r_tsr4_lock_b
    var r_tsr_l_out = r_tsr4_lock_b if tsr_par == 0 else r_tsr4_lock_a
    var w_tsr_cur = rg.ssa_write(r_tsr4_cur, RG_USAGE_COMPUTE_WRITE)
    var w_tsr_meta = rg.ssa_write(r_tsr4_meta, RG_USAGE_COMPUTE_WRITE)
    var p6a = List[RgResourceAccess]()
    if preserve_vis_depth_for_picking:
        p6a.append(rg.ssa_read(w_dep2[1], RG_USAGE_COMPUTE_READ))
    p6a.append(rg.ssa_read(rg.ssa_current_version(r_hdr), RG_USAGE_COMPUTE_READ))
    p6a.append(rg.ssa_read(w_oit[1], RG_USAGE_COMPUTE_READ))
    p6a.append(w_tsr_cur[0].copy())
    p6a.append(w_tsr_meta[0].copy())
    _ = rg.add_pass_ssa("FlintTsrV4PackInputs", p6a, RG_QUEUE_GRAPHICS)

    var w_tsr_h_out = rg.ssa_write(r_tsr_h_out, RG_USAGE_COMPUTE_WRITE)
    var w_tsr_l_out = rg.ssa_write(r_tsr_l_out, RG_USAGE_COMPUTE_WRITE)
    var w_tsr = rg.ssa_write(r_tsr, RG_USAGE_COMPUTE_WRITE)
    var p6 = List[RgResourceAccess]()
    p6.append(rg.ssa_read(w_tsr_cur[1], RG_USAGE_COMPUTE_READ))
    p6.append(rg.ssa_read(w_tsr_meta[1], RG_USAGE_COMPUTE_READ))
    p6.append(rg.ssa_read(rg.ssa_current_version(r_hdr), RG_USAGE_COMPUTE_READ))
    p6.append(rg.ssa_read(rg.ssa_current_version(r_tsr_h_in), RG_USAGE_COMPUTE_READ))
    p6.append(rg.ssa_read(rg.ssa_current_version(r_tsr_l_in), RG_USAGE_COMPUTE_READ))
    p6.append(w_tsr_h_out[0].copy())
    p6.append(w_tsr_l_out[0].copy())
    p6.append(w_tsr[0].copy())
    _ = rg.add_pass_ssa("FlintTsrV4ResolveAndHdr", p6, RG_QUEUE_GRAPHICS)

    if enable_bloom:
        var w_blm = rg.ssa_write(r_tsr, RG_USAGE_COMPUTE_WRITE)
        var pbl = List[RgResourceAccess]()
        pbl.append(rg.ssa_read(rg.ssa_current_version(r_tsr), RG_USAGE_COMPUTE_READ))
        pbl.append(w_blm[0].copy())
        _ = rg.add_pass_ssa("Bloom", pbl, RG_QUEUE_GRAPHICS)

    if enable_display_tonemap_ui:
        # Fine-grained Display & UI sub-passes:
        #   1. `CinemaDisplayTonemap`: AgX/HDR10/scRGB display grading + Dual-Kawase glass backdrop prep
        #   2. `DisplayTonemapUi`: tile-binned GPU SDF / Liquid Glass UI overlay & swapchain present
        var w_disp1 = rg.ssa_write(r_display, RG_USAGE_COMPUTE_WRITE)
        var ptone = List[RgResourceAccess]()
        ptone.append(rg.ssa_read(rg.ssa_current_version(r_tsr), RG_USAGE_COMPUTE_READ))
        ptone.append(rg.ssa_read(w_tsr_cur[1], RG_USAGE_COMPUTE_READ))
        ptone.append(rg.ssa_read(w_tsr_meta[1], RG_USAGE_COMPUTE_READ))
        ptone.append(w_disp1[0].copy())
        _ = rg.add_pass_ssa("CinemaDisplayTonemap", ptone, RG_QUEUE_GRAPHICS)

        var w_disp = rg.ssa_write(r_display, RG_USAGE_COLOR_ATT_WRITE)
        var pui = List[RgResourceAccess]()
        pui.append(rg.ssa_read(w_disp1[1], RG_USAGE_COMPUTE_READ))
        if preserve_vis_depth_for_picking:
            pui.append(rg.ssa_read(w_vis2[1], RG_USAGE_COMPUTE_READ))
        pui.append(w_disp[0].copy())
        _ = rg.add_pass_ssa("DisplayTonemapUi", pui, RG_QUEUE_GRAPHICS)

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
        post_img=r_tsr4_cur,
        svgf=r_svgf,
        tsr=r_tsr,
        tsr4_cur=r_tsr4_cur,
        tsr4_meta=r_tsr4_meta,
        vsm_img=r_vsm_img,
        tsr4_hist_a=r_tsr4_hist_a,
        tsr4_hist_b=r_tsr4_hist_b,
        tsr4_lock_a=r_tsr4_lock_a,
        tsr4_lock_b=r_tsr4_lock_b,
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


def record_hiz_downsample_pass_rec(
    mut rec: CommandRecorder,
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
    an isolated `CommandRecorder` (zero `VulkanGpu` shared-arena touches and zero `vkCmdCopyBufferToImage`)."""
    if pipe_hiz_downsample == 0 or hiz_img.image == 0 or hiz_mip_levels <= 0:
        return False
    if hiz_img.layout != LAYOUT_GENERAL:
        rec.add_image_barrier2(
            hiz_img.image,
            hiz_img.layout,
            LAYOUT_GENERAL,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE | ACCESS_SHADER_READ),
            ASPECT_COLOR,
            0,
            UInt32(hiz_img.mip_levels),
            0,
            UInt32(hiz_img.layers),
        )
        _ = rec.flush_barriers()
        hiz_img.layout = LAYOUT_GENERAL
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
        rec.dispatch_aaa(
            pipe_hiz_downsample,
            pipe_layout,
            desc_set,
            push_scratch,
            (mw + 7) // 8,
            (mh + 7) // 8,
        )
        if m + 1 < mips:
            rec.add_memory_barrier2(
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_WRITE),
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_READ),
            )
            _ = rec.flush_barriers()
        prev_w = mw
        prev_h = mh
        mw = max(1, mw >> 1)
        mh = max(1, mh >> 1)

    rec.add_image_barrier2(
        hiz_img.image,
        hiz_img.layout,
        LAYOUT_SHADER_READ_ONLY,
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_WRITE),
        PIPELINE_COMPUTE,
        Int(ACCESS_SHADER_READ),
        ASPECT_COLOR,
        0,
        UInt32(hiz_img.mip_levels),
        0,
        UInt32(hiz_img.layers),
    )
    _ = rec.flush_barriers()
    hiz_img.layout = LAYOUT_SHADER_READ_ONLY
    return True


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
    per-mip `R32_SFLOAT` storage-image views using a pooled `CommandRecorder`."""
    var rec = vk.pooled_recorder_for_frame(cur_slot)
    return record_hiz_downsample_pass_rec(
        rec[],
        pipe_hiz_downsample,
        pipe_layout,
        desc_set,
        hiz_img,
        hiz_mip_levels,
        render_w,
        render_h,
        push_scratch,
    )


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
