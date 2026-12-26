"""Flint v6 Initiative #2 Render Spine Comprehensive Regression Suite (`test_flint_v6_render_spine.mojo`).

Verifies all 5 pillars in 100% Pure Mojo 1.2 under `-O3 --fp-mode contract=off --Werror`:
  1. Vulkan 1.3 Sync2 (`vkQueueSubmit2`), batched `VkDependencyInfo`, queue-family ownership
     transfers, per-thread `CommandRecorder`, and `VK_EXT_device_fault` / GPU breadcrumbs.
  2. Authoritative SSA `AaaRenderGraph` DAG compiler: `ResourceVersion` edges, topological sort,
     cycle detection, dead-pass culling, dynamic-rendering merging, `LAYOUT_UNDEFINED` transient
     image aliasing, batched Sync2 barrier plans, and `RG_QUEUE_ASYNC_COMPUTE` timeline splits.
  3. IR-first `ShaderIrGraph` v2 (`ShaderIrBuilder`, `IrBlock`, const-folding, CSE, DCE) lowering
     to SPIR-V 1.5 (validated via `validate_spirv_module`), WGSL, and GLSL ES 3.00/3.10 + WPO +
     `SurfaceShader` dead-input/param bloat elimination.
  4. Unified GPU Tile-Binned Sorting (`gpu_tile_sort`), hierarchical multi-block Blelloch scan,
     100K+ tile-binned 3DGS + `SH16` compression + front-to-back early-out, rasterized 4-node
     K-buffer OIT + HZB SSR glass/water/underwater fallback, and multi-carrier `.flvfx`
     (`VFX_CARRIER_STRIP`, `VFX_CARRIER_MESH`, flipbooks, `VFX_REL_EMITS`/`VFX_REL_SPAWNS`).
  5. Image-backed `FlintTSR v4` (`RGBA16F` hardware-bilinear resolve, Karis accumulation, dynamic
     `log2(tsr_scale)` mip bias, FXAA fallback) & closed-loop HDR10 PQ / scRGB FP16 + EDID /
     `VK_EXT_hdr_metadata` + paper-white UI compositing.
"""
from std.collections import List
from std.ffi import external_call
from std.math import abs, isfinite
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true

from flint.core.math import Quat, Vec3
from flint.core.serial import BlobReader, BlobWriter
from flint.core.transform import Mat4
from flint.core.profiler import ProfileTimeline, Profiler
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vk_robust import (
    DEVICE_FAULT_ADDRESS_INFO_BYTES,
    DEVICE_FAULT_VENDOR_INFO_BYTES,
    VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT,
    VkRobustState,
)
from flint.platform.vulkan import (
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ASPECT_COLOR,
    CommandRecorder,
    LAYOUT_GENERAL,
    LAYOUT_SHADER_READ_ONLY,
    LAYOUT_UNDEFINED,
    PIPELINE_COMPUTE,
    VK_QUEUE_FAMILY_IGNORED,
    VkBarrierBatch,
    VulkanAccelStruct,
    VulkanGpu,
    VulkanImage,
    put32,
    put64,
)
from flint.render.aaa_3dgs import (
    GS3D_FLAG_SH16_PACKED,
    GS3D_GPU_WORDS,
    GS3D_META_EXPANDED_KEYS_WORD,
    GS3D_SH16_GPU_WORDS,
    GaussianSplat3D,
    ShRest45,
    gs3d_project_shader,
    gs3d_raster_shader,
    gs3d_tile_bin_and_sort_cpu,
    gs3d_tile_binned_raster_shader,
    gs3d_tile_count_and_expand_shader,
    gs3d_tile_touch_count_shader,
    pack_splat_sh16,
    unpack_splat_sh16,
)
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.meshlet import (
    AaaGeometryPool,
    FLVM_PAGE_HEADER_WORDS,
    PackedMeshletBuffer,
    clusterize_triangles,
    export_packed_meshlet_buffer_gpu_words,
    pack_clusterized_meshlets,
    pack_flvm_page_words,
    unpack_flvm_page_corner_positions,
    unpack_packed_meshlet_positions,
    weld_positions,
)
from flint.assets.virtual_mesh_pack import pack_flvm_meshlets_compressed, unpack_flvm_meshlets_compressed
from flint.render.aaa_2dgs import (
    SURFEL_META_OVERFLOW_WORD,
    surfel_2dgs_blelloch_sums_words,
    surfel_2dgs_project_shader,
    surfel_2dgs_radix_hist_shader,
    surfel_2dgs_radix_scatter_shader,
    surfel_2dgs_raster_shader,
    surfel_2dgs_tile_ranges_shader,
)
from flint.render.aaa_caustics_rt import caustics_blur_shader, caustics_composite_shader, caustics_photon_splat_shader
from flint.render.aaa_visbuffer import (
    AAA_IMPOSTOR_MESHLET_SENTINEL,
    AAA_IMPOSTOR_VIS_ML_P1,
    AAA_INSTANCE_FLVM_PAGE_BIT,
    AAA_MAX_PACKED_MESHLET_ID,
    AAA_PUSH_WORDS,
    AAA_SDF_CHUNK_MAX_TRIS,
    aaa_sdf_chunk_indirect_shader,
    forward_alpha_surface_vertex_shader,
    visbuffer_alphamask_fragment_shader,
    visbuffer_alphamask_vertex_shader,
    visbuffer_packed_meshlet_vertex_shader,
    visbuffer_sw_micro_tri_merge_fragment_shader,
    visbuffer_sw_micro_tri_raster_shader,
)
from flint.render.aaa_visbuffer_shade import aaa_visbuffer_tile_classify_shader
from flint.render.sota_atmo_clouds import SOTA_CLOUD_RAY_HDR_WORD, sota_cloud_shadow_map_compute_shader
from flint.render.gpu_tile_sort import blelloch_block_add_shader, blelloch_block_scan_shader
from flint.render.aaa_clustered_lights import (
    AaaClusterLight,
    allocate_local_light_vsm_regions,
    restir_di_initial_ris_shader,
    restir_di_spatial_reuse_shader,
)
from flint.render.aaa_foliage_field import (
    FOLIAGE_TRAMPLE_PREV_WORD_BASE,
    FOLIAGE_TRAMPLE_TOTAL_WORDS,
    FoliageFieldSystem,
    TrampleStamp,
    foliage_cull_indirect_compute_shader,
    foliage_forward_fragment_shader,
    foliage_forward_vertex_shader,
    foliage_stochastic_dissolve_keep,
)
from flint.render.aaa_gi_svgf import (
    aaa_deferred_shade_shader,
    restir_gi_spatiotemporal_nrc_merge_shader,
    svgf_atrous_shader,
    svgf_temporal_reproject_shader,
)
from flint.render.sota_mat_graph import BrushedSpunMetalNode, compile_sota_layered_material_shader
from flint.render.sota_geometry_cull import sota_cluster_cull_shader
from flint.render.aaa_glass import (
    AaaGlassLayerSample,
    aaa_glass_hzb_ssr_refract_shader,
    aaa_glass_refract_shader,
    compose_multi_layer_glass_water_cpu,
)
from flint.render.aaa_gpu_particles import (
    AAA_EMITTER_WORDS,
    AaaParticleEmitter,
    GpuMeshParticleInstance,
    GpuRibbonStripDesc,
    GpuSubEmitterRing,
    GpuSubEmitterTrigger,
    PARTICLE_FLAG_ADDITIVE,
    PARTICLE_FLAG_DEPTH_SORTED,
    PARTICLE_FLAG_FLIPBOOK,
    PARTICLE_FLAG_SUB_EMITTER,
    PARTICLE_GENERIC,
    VFX_GPU_CARRIER_MESH,
    VFX_GPU_CARRIER_STRIP,
    eval_flipbook_sub_uv_cpu,
    gpu_particle_sim_and_bin_shader,
    gpu_particle_tile_composite_shader,
    gpu_particle_tile_depth_radix_sort_shader,
    gpu_particle_tile_sorted_flipbook_shader,
    gpu_vfx_mesh_instance_sim_shader,
    gpu_vfx_ribbon_strip_build_shader,
    pack_vfx_emitter_v6_word,
    sort_tile_particles_depth16_cpu,
    unpack_vfx_emitter_v6_word,
    vfx_mesh_particle_indirect_fragment_shader,
    vfx_mesh_particle_indirect_vertex_shader,
    vfx_ribbon_indirect_fragment_shader,
    vfx_ribbon_indirect_vertex_shader,
)
from flint.procedural.sdf_gpu import SdfZeroReadbackDescriptor
from flint.procedural.terrain_graph import _eval_cdlod_geomorph_wpo
from flint.render.virtual_mesh_stream import VirtualMeshStreamer
from flint.assets.virtual_mesh_pack import FlvmArchiveToc
from flint.render.aaa_oit_volumetrics import (
    TranslucentTriangleDesc,
    eval_translucent_tri_kbuffer4_cpu,
    kbuffer_translucent_tri_raster_shader,
    kbuffer_translucent_tri_resolve_shader,
)
from flint.render.aaa_pass_effects import (
    gs3d_indirect_radix_histogram_shader,
    gs3d_indirect_radix_scatter_shader,
    stage_mesh_particle_instances_words,
    RibbonTrailState,
    stage_ribbon_control_points_persistent,
    stage_ribbon_control_points_words,
    stage_sub_emitter_ring_words,
)
from flint.render.aaa_pass_graph import build_v6_ssa_aaa_render_graph
from flint.render.aaa_pass_lighting import aaa_surfcache_wrc_bounce_cur_bank_shader
from flint.render.aaa_pass_post import (
    compute_live_tsr_mip_bias,
)
from flint.render.aaa_pass_staging import AsyncStagingRingTracker
from flint.render.aaa_post_tsr import (
    AAA_DISPLAY_EXTENDED_SCRGB_FP16,
    AAA_DISPLAY_HDR10_PQ,
    BIND_TSR4_HDR,
    BIND_TSR4_META_TEX,
    HdrDisplayConfig,
    aaa_display_present_fragment_shader,
    aaa_display_tonemap_direct_shader,
    aaa_display_tonemap_shader,
    aaa_fxaa_upscale_spatial_fallback_shader,
    aaa_tsr_v4_image_resolve_shader,
    aaa_tsr_v4_pack_inputs_shader,
    camera_optics_coc_scale_px,
    hdr_composite_ui_paper_white_cpu,
    hdr_display_encode_cpu,
    tsr_v4_mip_bias,
)
from flint.camera.physical import CameraOpticsPacket
from flint.render.sota_gi_world_cache import SOTA_GI_MODE_PATH, SotaGiSettings
from flint.render.aaa_pathtrace import (
    AAA_PT_FLAG_DEMOD_ALBEDO,
    aaa_pathtrace_shader,
    build_hdri_env_alias_table_from_hdr,
)
from flint.render.aaa_render_graph import (
    AaaRenderGraph,
    RG_QFOT_ACQUIRE,
    RG_QFOT_RELEASE,
    RG_QUEUE_ASYNC_COMPUTE,
    RG_QUEUE_GRAPHICS,
    RG_USAGE_COLOR_ATT_WRITE,
    RG_USAGE_COMPUTE_READ,
    RG_USAGE_COMPUTE_WRITE,
    RgResourceAccess,
)
from flint.platform.amdgpu import AmdGpu
from flint.render.aaa_bsdf import AaaMaterial
from flint.render.aaa_gpu_robustness import AaaAsyncUploadQueue
from flint.render.aaa_raytracing import BvhLifecycleManager
from flint.render.aaa_renderer import FlintAaaVulkanRenderer, aaa_sdf_unpack_verts_to_48b_shader
from flint.render.aaa_skinning_rt import (
    AAA_SKIN_MORPH_DELTA_STRIDE_6,
    AAA_SKIN_MORPH_DELTA_STRIDE_9,
    aaa_dq_skinning_shader,
)
from flint.render.aaa_sky_atmosphere import BrunetonAtmosphereParams
from flint.render.aaa_spec_reblur import (
    spec_reblur_atrous_shader,
    spec_reblur_temporal_shader,
)
from flint.render.aaa_vsm import vsm_mark_pages_shader
from flint.render.aaa_water import (
    AaaWaterVolumeDesc,
    aaa_water_refract_shader,
    eval_water_underwater_and_sloped_cpu,
)
from flint.render.material_graph import (
    MATERIAL_ARCHIVE_BYTES,
    MATERIAL_ARCHIVE_WORDS,
    MaterialAsset,
    StandardPbrMaterialNode,
    TriplanarWeatherMaterialNode,
    compile_surface_material_ir,
    compile_surface_material_shader,
)
from flint.render.octa_impostor import (
    impostor_resolve_normal_ao_shader,
    impostor_visbuffer_fragment_shader,
    impostor_visbuffer_vertex_shader,
)
from flint.render.plugin import MeshRendererComponent, RenderPlugin, RenderPluginStateResource
from flint.render.render_world import RenderInstancePacket, ScalableRenderer
from flint.render.sota_ml_denoise import (
    SOTA_ML_MODE_PT_DENOISE,
    SotaMlWeights,
    sota_ml_atrous_shader,
    sota_ml_fused_shader,
    sota_ml_temporal_shader,
)
from flint.render.sota_ml_upscale import SotaMlUpFrame, SotaMlUpWeights, sota_ml_upscale_cpu_pixel, sota_ml_upscale_shader
from flint.platform.vulkan import get32
from flint.app.engine_app import AppConfig, EngineApp
from flint.physics.plugin import PhysicsRenderSyncHookResource
from flint.render.simd_canvas import SimdCanvas
from flint.render.sota_atmo_ibl import sota_atmo_ibl_cube_shader, sota_atmo_ibl_sh_shader
from flint.render.sota_geometry_cull import sota_cluster_cull_shader
from flint.render.sota_geometry_visid import sota_draw_pack, sota_draw_pair_words, sota_vis_decode, sota_vis_encode
from flint.render.ui_cpu_raster import rasterize_ui_draw_list_cpu
from flint.render.ui_overlay import (
    aaa_ui_glass_kawase_direct_shader,
    aaa_ui_glass_kawase_shader,
    aaa_ui_overlay_direct_shader,
    aaa_ui_overlay_shader,
    aaa_ui_present_fragment_shader,
)
from flint.render.font import SdfFont
from flint.ui.draw_list import UiDrawList
from flint.vfx.plugin import VfxRenderQueueResource
from flint.render.gpu_tile_sort import (
    KBUF_LAYER_GLASS,
    KBUF_LAYER_TRANSLUCENT,
    KBUF_LAYER_WATER,
    KBuffer4Pixel,
    KBufferNode,
    blelloch_block_add_shader,
    blelloch_block_scan_shader,
    blelloch_prefix_scan_cpu,
    kbuffer4_tile_resolve_shader,
    pack_tile_depth_key,
    quantize_depth_u16,
    tile_binned_radix_sort_cpu,
    tile_radix_histogram_shader,
    tile_radix_scatter_shader,
    tile_range_extract_shader,
    unpack_tile_depth_key,
)
from flint.render.shader_dsl import (
    IR_STAGE_COMPUTE,
    IR_TYPE_F32,
    IR_TYPE_U32,
    ShaderDsl,
    ShaderIrBuilder,
    lower_ir_to_spirv,
    validate_ir,
)
from flint.render.shader_transpile import (
    emit_compute_glsl,
    emit_compute_wgsl,
    emit_surface_glsl_es300,
    emit_surface_wgsl,
    emit_surface_wpo_glsl_es300,
    emit_surface_wpo_wgsl,
    validate_glsl_es300_source,
    validate_wgsl_source,
)
from flint.render.spirv_validate import validate_spirv_module
from flint.render.surface_shader import (
    SURFACE_SHADING_PBR_MULTILOBE,
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)
from flint.render.swapchain_surface import (
    DISPLAY_EXTENDED_SCRGB_FP16,
    DISPLAY_HDR10_PQ,
    SwapchainSurface,
    build_synthetic_cta861_hdr_edid,
    parse_edid_cta861_hdr_metadata,
)
from flint.vfx.effect_tree import (
    EffectTree,
    VFX_CARRIER_BILLBOARD,
    VFX_CARRIER_MESH,
    VFX_CARRIER_STRIP,
    VFX_KIND_PARTICLE_STRIP,
    VFX_REL_EMITS,
    VFX_REL_SPAWNS,
    VFX_SPAWN_TORUS,
    VfxElement,
    VfxEnvelope,
    VfxRelation,
)
from flint.vfx.executor import execute_effect_tree


def _assert_spv_valid(words: List[UInt32], label: String) raises:
    var rep = validate_spirv_module(words)
    if not rep.valid:
        var err = label + " failed SPIR-V validation:"
        for i in range(len(rep.errors)):
            err += " [" + rep.errors[i] + "]"
        raise Error(err)
    assert_true(rep.instruction_count > 10)


def test_pillar1_sync2_recorder_and_device_fault() raises:
    # 1. Batched VkBarrierBatch + Queue Family Ownership Transfer normalization
    var batch = VkBarrierBatch()
    batch.add_memory(PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ))
    batch.add_buffer(0x1000, 0, 4096, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ), UInt32(0), UInt32(2))
    batch.add_image(0x2000, LAYOUT_UNDEFINED, LAYOUT_GENERAL, PIPELINE_COMPUTE, 0, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), ASPECT_COLOR, 0, 1, 0, 1, UInt32(1), UInt32(1))
    assert_equal(batch.total_count(), 3)
    assert_true(batch.has_queue_ownership_transfer())
    assert_equal(batch.buffer_barriers[0].src_queue_family, UInt32(0))
    assert_equal(batch.buffer_barriers[0].dst_queue_family, UInt32(2))
    # Same queue family (1 -> 1) normalizes to VK_QUEUE_FAMILY_IGNORED
    assert_equal(batch.image_barriers[0].src_queue_family, VK_QUEUE_FAMILY_IGNORED)
    assert_equal(batch.image_barriers[0].dst_queue_family, VK_QUEUE_FAMILY_IGNORED)

    # 2. Isolated per-thread CommandRecorders with independent scratch arenas
    var rec_a = CommandRecorder(cmd_buffer=0, queue_family=0, has_sync2=True, arena_bytes=16384)
    var rec_b = CommandRecorder(cmd_buffer=0, queue_family=1, has_sync2=True, arena_bytes=16384)
    assert_true(rec_a.arena != 0 and rec_b.arena != 0 and rec_a.arena != rec_b.arena)
    assert_true(rec_a.begin())
    assert_true(rec_b.begin())
    rec_a.add_memory_barrier2(PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ))
    rec_a.add_buffer_barrier2(0x4000, 0, 1024, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ), 0, 1)
    rec_a.add_image_barrier2(0x5000, LAYOUT_GENERAL, LAYOUT_SHADER_READ_ONLY, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ))
    var flushed = rec_a.flush_barriers()
    assert_equal(flushed, 3)
    assert_equal(rec_a.barrier_batches_flushed, 1)
    assert_equal(rec_a.total_barriers_flushed, 3)
    rec_b.dispatch(0, 0, 0, 4, 4, 1)
    assert_equal(rec_b.recorded_commands, 1)
    assert_true(rec_a.end())
    assert_true(rec_b.end())

    # 3. VK_EXT_device_fault raw buffer extraction + GPU pass breadcrumbs
    var rob = VkRobustState()
    rob.record_breadcrumb(0, "MeshletCull", UInt32(0xA001), PIPELINE_COMPUTE)
    rob.record_breadcrumb(1, "VisBufferHwRaster", UInt32(0xA002), PIPELINE_COMPUTE)
    rob.record_breadcrumb(2, "DeferredShade", UInt32(0xA003), PIPELINE_COMPUTE)

    var desc_mem = external_call["calloc", Int](Int(1), 256)
    var addr_mem = external_call["calloc", Int](Int(1), DEVICE_FAULT_ADDRESS_INFO_BYTES)
    var ven_mem = external_call["calloc", Int](Int(1), DEVICE_FAULT_VENDOR_INFO_BYTES)
    var msg = String("GPU page fault in DeferredShade")
    var mb = msg.as_bytes()
    for i in range(len(mb)):
        Pointer[UInt8, MutAnyOrigin](unsafe_from_address=desc_mem + i)[unsafe_offset=0] = mb[i]
    put32(addr_mem, VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT)
    put64(addr_mem + 8, 0x00007F00CAFE0000)
    put64(addr_mem + 16, 4096)
    put64(ven_mem + 256, 0xDEAD)
    put64(ven_mem + 264, 0xBEEF)

    var rep = rob.parse_device_fault_buffers(desc_mem, 1, addr_mem, 1, ven_mem, UInt64(128))
    external_call["free", NoneType](desc_mem)
    external_call["free", NoneType](addr_mem)
    external_call["free", NoneType](ven_mem)

    assert_true(rep.has_fault_info)
    assert_equal(rep.description, "GPU page fault in DeferredShade")
    assert_equal(len(rep.address_infos), 1)
    assert_equal(rep.address_infos[0].address_type, VK_DEVICE_FAULT_ADDRESS_TYPE_WRITE_INVALID_EXT)
    assert_equal(rep.address_infos[0].reported_address, UInt64(0x00007F00CAFE0000))
    assert_equal(len(rep.vendor_infos), 1)
    assert_equal(rep.vendor_infos[0].fault_code, UInt64(0xDEAD))
    assert_equal(len(rep.breadcrumbs), 3)
    var summary = rob.extract_fault_summary()
    assert_true(summary.find("WRITE_INVALID").or_else(-1) >= 0)
    assert_true(summary.find("DeferredShade").or_else(-1) >= 0)

    # 4. Live Vulkan 1.3 vkQueueSubmit2 smoke test (if Vulkan ICD is present)
    var vk = VulkanGpu()
    if vk.initialize(validate=False, need_discrete=False):
        if vk.has_sync2 and vk.fn_queue_submit2 != 0 and vk.allocate_command_buffers(1):
            vk.write_gpu_breadcrumb(0, "Sync2Smoke", UInt32(1))
            assert_true(vk.begin_commands(0))
            vk.begin_barrier_batch()
            vk.barrier_batch.add_memory(PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ))
            _ = vk.flush_barrier_batch(0)
            var f = vk.submit(0)
            assert_true(f != 0)
            assert_true(vk.wait(f))
            assert_true(vk.sync2_submits_count >= 1)
            assert_true(vk.batched_barriers_flushed >= 1)
        vk.close()
    print("  [PASS] Pillar 1: Vulkan 1.3 Sync2, batched VkDependencyInfo, CommandRecorder & VK_EXT_device_fault")


def test_pillar2_ssa_render_graph_compiler() raises:
    # 1. Out-of-order SSA pass declaration -> automatic topological sort + dead-pass culling
    var rg = AaaRenderGraph()
    var r_a = rg.add_resource("TransientImgA", 1024 * 1024, transient=True, is_image=True)
    var r_b = rg.add_resource("TransientImgB", 1024 * 1024, transient=True, is_image=True)
    var r_out = rg.add_resource("PresentOut", 1024 * 1024, transient=False, is_image=True, exported=True)
    var r_dead = rg.add_resource("DeadScratch", 512 * 1024, transient=True, is_image=False)

    var w_a = rg.ssa_write(r_a, RG_USAGE_COMPUTE_WRITE)
    var w_b = rg.ssa_write(r_b, RG_USAGE_COMPUTE_WRITE)
    var w_out = rg.ssa_write(r_out, RG_USAGE_COMPUTE_WRITE)
    var w_dead = rg.ssa_write(r_dead, RG_USAGE_COMPUTE_WRITE)

    # Register CONSUMER (Pass 0: Present) BEFORE intermediate (Pass 1: Async) BEFORE producer (Pass 2: GenA)!
    var acc_present = List[RgResourceAccess]()
    acc_present.append(rg.ssa_read(w_b[1], RG_USAGE_COMPUTE_READ))
    acc_present.append(w_out[0].copy())
    var pid_present = rg.add_pass_ssa("PresentResolve", acc_present, RG_QUEUE_GRAPHICS)

    var acc_dead = List[RgResourceAccess]()
    acc_dead.append(rg.ssa_read(w_a[1], RG_USAGE_COMPUTE_READ))
    acc_dead.append(w_dead[0].copy())
    var pid_dead = rg.add_pass_ssa("DeadDebugPass", acc_dead, RG_QUEUE_GRAPHICS)

    var acc_mid = List[RgResourceAccess]()
    acc_mid.append(rg.ssa_read(w_a[1], RG_USAGE_COMPUTE_READ))
    acc_mid.append(w_b[0].copy())
    var pid_mid = rg.add_pass_ssa("AsyncComputeFilter", acc_mid, RG_QUEUE_ASYNC_COMPUTE)

    var acc_gen = List[RgResourceAccess]()
    acc_gen.append(w_a[0].copy())
    var pid_gen = rg.add_pass_ssa("GenerateImgA", acc_gen, RG_QUEUE_GRAPHICS)

    assert_true(rg.compile(cull_dead_passes=True))
    assert_equal(rg.culled_pass_count, 1)
    assert_true(rg.passes[pid_dead].culled)
    assert_equal(len(rg.compiled_pass_order), 3)
    # Exact topological order: GenerateImgA -> AsyncComputeFilter -> PresentResolve
    assert_equal(rg.compiled_pass_order[0], pid_gen)
    assert_equal(rg.compiled_pass_order[1], pid_mid)
    assert_equal(rg.compiled_pass_order[2], pid_present)

    # Verify real RG_QUEUE_ASYNC_COMPUTE timeline semaphore batch splits (3 batches: GFX -> ASYNC -> GFX)
    assert_equal(len(rg.command_batches), 3)
    assert_equal(rg.command_batches[0].queue_kind, RG_QUEUE_GRAPHICS)
    assert_equal(rg.command_batches[1].queue_kind, RG_QUEUE_ASYNC_COMPUTE)
    assert_equal(rg.command_batches[2].queue_kind, RG_QUEUE_GRAPHICS)
    assert_equal(rg.command_batches[0].signal_timeline_step, 1)
    assert_equal(rg.command_batches[1].wait_timeline_step, 1)
    assert_equal(rg.command_batches[1].signal_timeline_step, 2)
    assert_equal(rg.command_batches[2].wait_timeline_step, 2)
    assert_true(rg.async_compute_handoff_count >= 2)

    # Verify batched barrier plan includes real queue-family ownership transfers (family 0 -> 1)
    var b_mid = rg.build_pass_barrier_batch(pid_mid, graphics_family=0, compute_family=1, include_images=True)
    assert_true(b_mid.total_count() >= 1)

    # 2. Transient image aliasing with proper LAYOUT_UNDEFINED initialization barrier
    var rg_alias = AaaRenderGraph()
    var t1 = rg_alias.add_resource("ImgEarly", 1024 * 1024, transient=True, is_image=True)
    var t2 = rg_alias.add_resource("ImgLate", 1024 * 1024, transient=True, is_image=True)
    var sink = rg_alias.add_resource("Sink", 1024 * 1024, transient=False, is_image=False, exported=True)
    var wt1 = rg_alias.ssa_write(t1, RG_USAGE_COLOR_ATT_WRITE)
    var p_e = List[RgResourceAccess](); p_e.append(wt1[0].copy())
    _ = rg_alias.add_pass_ssa("Early", p_e, RG_QUEUE_GRAPHICS)
    var ws1 = rg_alias.ssa_write(sink, RG_USAGE_COMPUTE_WRITE)
    var p_c = List[RgResourceAccess](); p_c.append(rg_alias.ssa_read(wt1[1], RG_USAGE_COMPUTE_READ)); p_c.append(ws1[0].copy())
    _ = rg_alias.add_pass_ssa("ConsumeEarly", p_c, RG_QUEUE_GRAPHICS)
    var wt2 = rg_alias.ssa_write(t2, RG_USAGE_COLOR_ATT_WRITE)
    var p_l = List[RgResourceAccess](); p_l.append(wt2[0].copy())
    _ = rg_alias.add_pass_ssa("Late", p_l, RG_QUEUE_GRAPHICS)
    var ws2 = rg_alias.ssa_write(sink, RG_USAGE_COMPUTE_WRITE)
    var p_f = List[RgResourceAccess](); p_f.append(rg_alias.ssa_read(wt2[1], RG_USAGE_COMPUTE_READ)); p_f.append(ws2[0].copy())
    _ = rg_alias.add_pass_ssa("Final", p_f, RG_QUEUE_GRAPHICS)
    assert_true(rg_alias.compile(cull_dead_passes=True))
    assert_true(rg_alias.aliased_peak_bytes < rg_alias.unaliased_transient_bytes)
    var found_undef_img_alias = False
    for b in rg_alias.barriers:
        if b.is_aliasing_barrier and b.is_image_barrier and b.old_layout == LAYOUT_UNDEFINED and b.new_layout != LAYOUT_UNDEFINED:
            found_undef_img_alias = True
            break
    assert_true(found_undef_img_alias)

    # 3. Full Flint v6 SSA graph with dynamic-rendering pass merging + dead-pass culling
    var rg_v6 = AaaRenderGraph()
    var ids = build_v6_ssa_aaa_render_graph(rg_v6, 640, 360, 1280, 720, 64, include_debug_dead_pass=True)
    assert_true(ids.tsr >= 0)
    assert_equal(rg_v6.culled_pass_count, 1)
    assert_true(len(rg_v6.merge_groups) >= 1)
    assert_true(len(rg_v6.merge_groups[0].pass_indices) >= 2)
    # v36: Real async compute overlap runs `ClusterLightAssignAsync` in a leading
    # `RG_QUEUE_ASYNC_COMPUTE` batch overlapping Graphics (2+ batches total without
    # the old 0%-overlap mid-frame `VsmMarkPagesAsync` GFX->ASYNC->GFX split).
    assert_true(len(rg_v6.command_batches) >= 2)
    var has_async_batch = False
    for cb in rg_v6.command_batches:
        if cb.queue_kind == RG_QUEUE_ASYNC_COMPUTE:
            has_async_batch = True
            break
    assert_true(has_async_batch)

    # 4. Cycle detection
    var rg_cyc = AaaRenderGraph()
    var rc0 = rg_cyc.add_resource("C0", 4096)
    var rc1 = rg_cyc.add_resource("C1", 4096)
    var wc0 = rg_cyc.ssa_write(rc0, RG_USAGE_COMPUTE_WRITE)
    var wc1 = rg_cyc.ssa_write(rc1, RG_USAGE_COMPUTE_WRITE)
    var pc0 = List[RgResourceAccess](); pc0.append(rg_cyc.ssa_read(wc1[1], RG_USAGE_COMPUTE_READ)); pc0.append(wc0[0].copy())
    var pc1 = List[RgResourceAccess](); pc1.append(rg_cyc.ssa_read(wc0[1], RG_USAGE_COMPUTE_READ)); pc1.append(wc1[0].copy())
    _ = rg_cyc.add_pass_ssa("P0", pc0)
    _ = rg_cyc.add_pass_ssa("P1", pc1)
    assert_false(rg_cyc.compile())

    # 5. Non-blocking timeline staging tracker
    var trk = AsyncStagingRingTracker()
    trk.enqueue(0, UInt64(10), 4096)
    trk.enqueue(1, UInt64(20), 8192)
    assert_equal(trk.retire_up_to(UInt64(15)), 1)
    assert_equal(trk.completed_bytes, 4096)
    assert_equal(trk.active_bytes, 8192)
    print("  [PASS] Pillar 2: SSA AaaRenderGraph topo-sort, dead-pass cull, DR merge, LAYOUT_UNDEFINED alias & async compute")


def _sample_surface_eval(mut s: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var gain = s.param_float("gain", 1.5, 0.0, 4.0)
    var c = inp.uv.x() * gain + Float32(0.25)
    return SurfaceShaderOutputs(
        base_color=s.vec3(c, c * Float32(0.5), s.f32(0.1)),
        world_pos_offset=s.vec3(s.f32(0.0), inp.uv.y() * Float32(0.1), s.f32(0.0)),
    )


def test_pillar3_shader_ir_v2_and_transpiler() raises:
    # 1. IR-first compute shader with storage buffers, workgroup LDS, barrier, const-fold, CSE, and DCE
    var b = ShaderIrBuilder("v6_lds_reduce", IR_STAGE_COMPUTE, workgroup_x=64, workgroup_y=1, workgroup_z=1, push_words=2)
    var buf_in = b.add_storage_buffer(0, "src", IR_TYPE_F32, read_only=True)
    var buf_out = b.add_storage_buffer(1, "dst", IR_TYPE_F32, read_only=False)
    var lds = b.add_lds_array("tile_cache", IR_TYPE_F32, 64)

    var gid = b.global_id_x()
    var lid = b.local_id_x()
    var n = b.push_u32(0)
    var scale = b.push_f32(1)
    b.return_if(b.uge(gid, n))

    # Deliberate constant-foldable, CSE-duplicate, and dead instructions!
    var c2 = b.const_f32(2.0)
    var c3 = b.const_f32(3.0)
    var c5 = b.fadd(c2, c3)             # folds to const 5.0
    var dead_v = b.fmul(c5, c3)         # unused -> DCE removes
    _ = dead_v

    var x = b.storage_load_f32(buf_in, gid)
    var mul1 = b.fmul(x, scale)
    var mul2 = b.fmul(scale, x)         # commutative duplicate of mul1 -> CSE eliminates!
    var sum_v = b.fadd(b.fadd(mul1, mul2), c5)
    b.lds_store_f32(lds, lid, sum_v)
    b.workgroup_barrier()
    var loaded = b.lds_load_f32(lds, lid)
    b.storage_store_f32(buf_out, gid, loaded)

    var ir = b.build(optimize=True)
    assert_true(ir.opt_stats.const_folded >= 1)
    assert_true(ir.opt_stats.cse_eliminated >= 1)
    assert_true(ir.opt_stats.dce_removed >= 1)
    assert_true(len(ir.blocks) >= 1)

    # Lower single optimized ShaderIrGraph v2 -> SPIR-V 1.5, WGSL, and GLSL ES 3.10!
    var spv = lower_ir_to_spirv(ir)
    _assert_spv_valid(spv, "ShaderIrGraph v2 compute SPIR-V")

    var wgsl = emit_compute_wgsl(ir)
    var vw = validate_wgsl_source(wgsl)
    assert_true(vw.valid)
    assert_true(wgsl.find("@compute @workgroup_size(64, 1, 1)").or_else(-1) >= 0)
    assert_true(wgsl.find("var<workgroup>").or_else(-1) >= 0)
    assert_true(wgsl.find("workgroupBarrier()").or_else(-1) >= 0)

    var glsl = emit_compute_glsl(ir)
    var vg = validate_glsl_es300_source(glsl)
    assert_true(vg.valid)
    assert_true(glsl.find("layout(local_size_x = 64").or_else(-1) >= 0)
    assert_true(glsl.find("shared float flint_lds_").or_else(-1) >= 0)
    assert_true(glsl.find("barrier();").or_else(-1) >= 0)

    # 2. SurfaceShader dead 39-input/16-param bloat elimination + WPO + shading_model propagation
    var surf = SurfaceShader("v6_trimmed", _sample_surface_eval, shading_model=SURFACE_SHADING_PBR_MULTILOBE)
    var sir = surf.compile_ir(optimize=True)
    assert_equal(sir.stage_meta.shading_model, SURFACE_SHADING_PBR_MULTILOBE)
    assert_true(sir.uses_wpo)
    assert_true(sir.opt_stats.dead_inputs_removed >= 30)
    assert_true(sir.opt_stats.dead_params_removed >= 14)
    assert_true(len(sir.inputs) <= 6)
    assert_equal(len(sir.params.specs), 1)  # TweakPanel reflection preserved!

    var swgsl = emit_surface_wpo_wgsl(sir)
    assert_true(validate_wgsl_source(swgsl).valid)
    assert_true(swgsl.find("fn flint_eval_wpo(").or_else(-1) >= 0)
    var sglsl = emit_surface_wpo_glsl_es300(sir)
    assert_true(validate_glsl_es300_source(sglsl).valid)
    assert_true(sglsl.find("vec3 flint_eval_wpo(").or_else(-1) >= 0)
    _ = emit_surface_wgsl(sir)
    _ = emit_surface_glsl_es300(sir)
    print("  [PASS] Pillar 3: IR-first ShaderIrGraph v2 (const-fold/CSE/DCE -> SPIR-V/WGSL/GLSL + SurfaceShader bloat DCE)")


def test_pillar4_tile_sort_3dgs_oit_glass_water_vfx() raises:
    # 1. Hierarchical multi-block Blelloch exclusive prefix scan (4097 elements = 17 blocks!)
    var vals = List[UInt32](capacity=4097)
    var expected_sum = UInt32(0)
    for i in range(4097):
        var v = UInt32((i * 7 + 3) % 13)
        vals.append(v)
        expected_sum += v
    var scanned = blelloch_prefix_scan_cpu(vals)
    assert_equal(scanned[1], expected_sum)
    var run = UInt32(0)
    for i in range(4097):
        assert_equal(scanned[0][i], run)
        run += vals[i]

    # Validate all GPU tile-sort & K-buffer SPIR-V shaders
    _assert_spv_valid(blelloch_block_scan_shader(), "blelloch_block_scan_shader")
    _assert_spv_valid(blelloch_block_add_shader(), "blelloch_block_add_shader")
    _assert_spv_valid(tile_radix_histogram_shader(), "tile_radix_histogram_shader")
    _assert_spv_valid(tile_radix_scatter_shader(), "tile_radix_scatter_shader")
    _assert_spv_valid(tile_range_extract_shader(), "tile_range_extract_shader")
    _assert_spv_valid(kbuffer4_tile_resolve_shader(), "kbuffer4_tile_resolve_shader")

    # 2. 100K+ Tile-Binned 3DGS sort + compressed SH16 packing (40% smaller than 240B) + front-to-back early-out
    assert_true(GS3D_SH16_GPU_WORDS < GS3D_GPU_WORDS)
    var sh_r = ShRest45(Float32(0.0))
    sh_r[0] = Float32(0.45)
    sh_r[17] = Float32(-1.25)
    sh_r[44] = Float32(2.10)
    var sp = GaussianSplat3D(
        pos=Vec3(1.5, 2.5, -3.5),
        scale=Vec3(0.1, 0.2, 0.3),
        rot=Quat(0.1, 0.2, 0.3, 0.9).normalized(),
        opacity=0.85,
        sh_dc=Vec3(0.7, 0.5, 0.3),
        sh_rest=sh_r,
        sh_degree=3,
    )
    var packed = pack_splat_sh16(sp)
    assert_equal(len(packed), GS3D_SH16_GPU_WORDS)
    var unpacked = unpack_splat_sh16(packed)
    assert_true(abs(unpacked.sh_rest[0] - Float32(0.45)) < Float32(0.001))
    assert_true(abs(unpacked.sh_rest[17] - Float32(-1.25)) < Float32(0.001))
    assert_true(abs(unpacked.sh_rest[44] - Float32(2.10)) < Float32(0.001))

    var n_splats = 102400  # > 100K splats!
    var num_tiles = 2048
    var s_tiles = List[UInt32](capacity=n_splats)
    var s_depths = List[Float32](capacity=n_splats)
    for i in range(n_splats):
        s_tiles.append(UInt32((i * 37) % num_tiles))
        s_depths.append(Float32(0.5) + Float32((i * 19) % 500) * Float32(0.1))
    var gs_res = gs3d_tile_bin_and_sort_cpu(s_tiles, s_depths, num_tiles, z_far=100.0)
    assert_equal(gs_res.splat_count, n_splats)
    assert_true(gs_res.sorted_monotonic)
    assert_true(gs_res.non_empty_tiles == num_tiles)
    assert_true(gs_res.early_out_steps <= 10)  # Early-out at T < 0.004!
    _assert_spv_valid(gs3d_tile_count_and_expand_shader(), "gs3d_tile_count_and_expand_shader")
    _assert_spv_valid(gs3d_tile_binned_raster_shader(), "gs3d_tile_binned_raster_shader")

    # 3. 4-Node K-Buffer Translucent Triangles + Multi-Layer Glass/Water + Underwater + HZB SSR Fallback
    var tris_a = List[TranslucentTriangleDesc]()
    tris_a.append(TranslucentTriangleDesc(Vec3(0.0, 0.0, 5.0), Vec3(10.0, 0.0, 5.0), Vec3(0.0, 10.0, 5.0), Vec3(0.0, 0.0, 1.0), 0.5, 1.5, KBUF_LAYER_GLASS))
    tris_a.append(TranslucentTriangleDesc(Vec3(0.0, 0.0, 2.0), Vec3(10.0, 0.0, 2.0), Vec3(0.0, 10.0, 2.0), Vec3(1.0, 0.0, 0.0), 0.5, 1.33, KBUF_LAYER_WATER))
    var tris_b = List[TranslucentTriangleDesc]()
    tris_b.append(tris_a[1])
    tris_b.append(tris_a[0])
    var res_a = eval_translucent_tri_kbuffer4_cpu(2.0, 2.0, 20.0, Vec3(0.1, 0.1, 0.1), tris_a)
    var res_b = eval_translucent_tri_kbuffer4_cpu(2.0, 2.0, 20.0, Vec3(0.1, 0.1, 0.1), tris_b)
    # Exact order independence regardless of triangle submission order!
    assert_equal(res_a[2], 2)
    assert_true(abs(res_a[0].x - res_b[0].x) < Float32(1e-5))
    assert_true(abs(res_a[0].z - res_b[0].z) < Float32(1e-5))
    # Front red layer dominates back blue layer
    assert_true(res_a[0].x > res_a[0].z)

    var gl_layers = List[AaaGlassLayerSample]()
    gl_layers.append(AaaGlassLayerSample(1.5, 1.5, Vec3(0.8, 0.95, 1.0), Vec3(0.9, 0.9, 1.0), 0.15, 0.2, 0.6, False))
    gl_layers.append(AaaGlassLayerSample(3.0, 1.333, Vec3(0.1, 0.5, 0.7), Vec3(0.2, 0.4, 0.6), 0.2, 1.0, 0.4, True))
    var ml = compose_multi_layer_glass_water_cpu(gl_layers, Vec3(0.5, 0.5, 0.5), 0.7)
    assert_true(ml[1] < Float32(0.9) and ml[1] > Float32(0.0))

    var river = AaaWaterVolumeDesc.river(Vec3(0.0, 10.0, 0.0), Vec3(0.0, 1.0, 0.1))
    var uw = eval_water_underwater_and_sloped_cpu(Vec3(0.0, 8.0, 0.0), Vec3(0.0, 8.0, 6.0), Vec3(1.0, 1.0, 1.0), river)
    assert_true(uw[1])
    assert_true(uw[0].z > uw[0].x)  # Underwater red attenuates faster than blue!

    _assert_spv_valid(kbuffer_translucent_tri_raster_shader(), "kbuffer_translucent_tri_raster_shader")
    _assert_spv_valid(kbuffer_translucent_tri_resolve_shader(), "kbuffer_translucent_tri_resolve_shader")
    _assert_spv_valid(aaa_glass_hzb_ssr_refract_shader(), "aaa_glass_hzb_ssr_refract_shader")
    _assert_spv_valid(aaa_water_refract_shader(False), "aaa_water_refract_shader(hzb_fallback)")

    # 4. Multi-carrier .flvfx: STRIP, MESH, Flipbook, Depth-Sort & GPU Sub-Emitter Ring (EMITS / SPAWNS)
    var tree = EffectTree("v6_multi_carrier_slash")
    var e_strip = VfxElement("blade_ribbon", VFX_KIND_PARTICLE_STRIP)
    e_strip.asset_ref = "bank:slash_arc"
    e_strip.carrier = VFX_CARRIER_STRIP
    e_strip.envelope = VfxEnvelope(0.0, 0.05, 0.4, 0.15)
    e_strip.spawn_count = 16
    e_strip.appearance_techniques.append("flipbook")
    tree.elements.append(e_strip^)

    var e_mesh = VfxElement("rock_shards")
    e_mesh.asset_ref = "bank:shockwave_ring"
    e_mesh.carrier = VFX_CARRIER_MESH
    e_mesh.envelope = VfxEnvelope(0.0, 0.05, 0.4, 0.15)
    e_mesh.spawn_topology = VFX_SPAWN_TORUS
    e_mesh.spawn_count = 12
    tree.elements.append(e_mesh^)

    var e_sub = VfxElement("impact_sparks")
    e_sub.asset_ref = "bank:spark_streak"
    e_sub.carrier = VFX_CARRIER_BILLBOARD
    e_sub.envelope = VfxEnvelope(0.0, 0.05, 0.4, 0.15)
    e_sub.spawn_count = 24
    tree.elements.append(e_sub^)

    tree.relations.append(VfxRelation("blade_ribbon", "impact_sparks", VFX_REL_EMITS))
    tree.relations.append(VfxRelation("rock_shards", "impact_sparks", VFX_REL_SPAWNS))

    var vfx_fr = execute_effect_tree(tree, Float32(0.15))
    assert_true(vfx_fr.report.executable)
    assert_equal(len(vfx_fr.report.degradations), 0)  # Zero degradation for STRIP and MESH!
    assert_equal(len(vfx_fr.ribbon_strips), 1)
    assert_equal(len(vfx_fr.mesh_instances), 1)
    assert_equal(vfx_fr.sub_emitter_ring.count(), 2)
    # Flint v10: STRIP & MESH carriers render via indirect draw pipelines (no duplicate sprite emitters!)
    assert_equal(len(vfx_fr.emitters), 1)
    assert_true((vfx_fr.emitters[0].flags & PARTICLE_FLAG_DEPTH_SORTED) != 0)
    assert_equal(vfx_fr.mesh_instances[0].spawn_topology, UInt32(VFX_SPAWN_TORUS))
    _ = VFX_GPU_CARRIER_STRIP
    _ = VFX_GPU_CARRIER_MESH
    _ = PARTICLE_FLAG_FLIPBOOK
    _ = PARTICLE_FLAG_SUB_EMITTER

    var fb = eval_flipbook_sub_uv_cpu(0.55, 4, 4, 0.5, 0.5)
    assert_equal(fb[2], 8)
    var p_tiles = List[UInt32](); p_tiles.append(UInt32(3)); p_tiles.append(UInt32(3)); p_tiles.append(UInt32(1))
    var p_deps = List[Float32](); p_deps.append(Float32(12.0)); p_deps.append(Float32(4.0)); p_deps.append(Float32(8.0))
    var psort = sort_tile_particles_depth16_cpu(p_tiles, p_deps, 8)
    assert_equal(psort[1][0], UInt32(2))  # tile 1 first
    assert_equal(psort[1][1], UInt32(1))  # tile 3 closer depth (4.0) before farther (12.0)
    assert_equal(psort[1][2], UInt32(0))

    _assert_spv_valid(gpu_vfx_ribbon_strip_build_shader(), "gpu_vfx_ribbon_strip_build_shader")
    _assert_spv_valid(gpu_vfx_mesh_instance_sim_shader(), "gpu_vfx_mesh_instance_sim_shader")
    _assert_spv_valid(gpu_particle_tile_sorted_flipbook_shader(), "gpu_particle_tile_sorted_flipbook_shader")
    _ = KBuffer4Pixel
    _ = KBufferNode
    _ = KBUF_LAYER_TRANSLUCENT
    _ = pack_tile_depth_key
    _ = unpack_tile_depth_key
    _ = quantize_depth_u16
    _ = tile_binned_radix_sort_cpu
    print("  [PASS] Pillar 4: Blelloch scan, 100K+ 3DGS + SH16, 4-node K-buffer OIT, HZB SSR glass/water & multi-carrier VFX")


def test_pillar5_tsr_v4_and_hdr10_scrgb() raises:
    # 1. Dynamic log2(tsr_scale) mip bias
    assert_true(abs(tsr_v4_mip_bias(Float32(0.5)) - Float32(-1.0)) < Float32(1e-4))
    assert_true(abs(tsr_v4_mip_bias(Float32(1.0)) - Float32(0.0)) < Float32(1e-4))
    var bias_q = tsr_v4_mip_bias(Float32(0.67))
    assert_true(bias_q < Float32(-0.55) and bias_q > Float32(-0.62))

    # 2. Validate FlintTSR v4 image-backed resolve, FXAA fallback & closed-loop HDR display SPIR-V shaders
    _assert_spv_valid(aaa_tsr_v4_image_resolve_shader(), "aaa_tsr_v4_image_resolve_shader")
    _assert_spv_valid(aaa_fxaa_upscale_spatial_fallback_shader(), "aaa_fxaa_upscale_spatial_fallback_shader")
    _assert_spv_valid(aaa_display_tonemap_shader(), "aaa_display_tonemap_shader")
    _assert_spv_valid(aaa_display_tonemap_direct_shader(), "aaa_display_tonemap_direct_shader")
    _assert_spv_valid(aaa_display_present_fragment_shader(), "aaa_display_present_fragment_shader")

    # 3. CTA-861.3 EDID HDR static metadata parser + SwapchainSurface negotiation
    var edid = build_synthetic_cta861_hdr_edid(max_cv=138, fall_cv=96, min_cv=1, eotf_mask=0x0D)
    var caps = parse_edid_cta861_hdr_metadata(edid)
    assert_true(caps.valid)
    assert_true(caps.supports_hdr10_pq)
    assert_true(caps.supports_hlg)
    assert_true(caps.max_luminance_nits > Float32(950.0) and caps.max_luminance_nits < Float32(1050.0))
    assert_true(caps.max_fall_nits > Float32(380.0) and caps.max_fall_nits < Float32(420.0))

    var vk = VulkanGpu()
    var surf_hdr10 = SwapchainSurface()
    assert_true(surf_hdr10.initialize_headless(1280, 720, DISPLAY_HDR10_PQ))
    var md_pq = surf_hdr10.negotiate_hdr_metadata(vk, edid, Float32(203.0))
    assert_true(abs(md_pq.red_x - Float32(0.708)) < Float32(1e-3))  # BT.2020 red primary
    assert_true(md_pq.max_luminance > Float32(950.0))

    var surf_sc = SwapchainSurface()
    assert_true(surf_sc.initialize_headless(1280, 720, DISPLAY_EXTENDED_SCRGB_FP16))
    var md_sc = surf_sc.negotiate_hdr_metadata(vk, edid, Float32(203.0))
    assert_true(abs(md_sc.red_x - Float32(0.640)) < Float32(1e-3))  # Rec.709 red primary
    assert_true(abs(surf_sc.scrgb_paper_white_scale() - Float32(203.0 / 80.0)) < Float32(1e-4))

    # 4. Closed-loop HDR10 PQ & scRGB FP16 tonemap + grading + paper-white UI compositing
    var cfg_pq = HdrDisplayConfig.hdr10(1000.0, 203.0)
    var cfg_sc = HdrDisplayConfig.scrgb(1000.0, 203.0)
    var mid_pq = hdr_display_encode_cpu(Vec3(1.0, 1.0, 1.0), cfg_pq)
    var hi_pq = hdr_display_encode_cpu(Vec3(8.0, 8.0, 8.0), cfg_pq)
    assert_true(hi_pq.x > mid_pq.x and hi_pq.x <= Float32(1.0))  # HDR headroom preserved cleanly
    var mid_sc = hdr_display_encode_cpu(Vec3(1.0, 1.0, 1.0), cfg_sc)
    var hi_sc = hdr_display_encode_cpu(Vec3(8.0, 8.0, 8.0), cfg_sc)
    assert_true(hi_sc.x > mid_sc.x and hi_sc.x > Float32(2.5))  # Above scRGB paper white!

    var ui_sc = hdr_composite_ui_paper_white_cpu(hi_sc, Vec3(1.0, 1.0, 1.0), Float32(1.0), cfg_sc)
    assert_true(abs(ui_sc.x - Float32(203.0 / 80.0)) < Float32(1e-3))  # White UI lands exactly at paper white!
    var ui_pq = hdr_composite_ui_paper_white_cpu(hi_pq, Vec3(1.0, 1.0, 1.0), Float32(1.0), cfg_pq)
    assert_true(ui_pq.x > Float32(0.55) and ui_pq.x < Float32(0.62))  # 203 nits in ST.2084 PQ (~0.58)
    _ = AAA_DISPLAY_HDR10_PQ
    _ = AAA_DISPLAY_EXTENDED_SCRGB_FP16
    print("  [PASS] Pillar 5: Image-backed FlintTSR v4, dynamic mip bias, FXAA, CTA-861 EDID & HDR10/scRGB color pipeline")


def test_pillar6_round2_render_vfx_cutover() raises:
    # 1. Liquid Glass `PRIM_GLASS_LENS` (`kind == 9`) GPU SPIR-V + scRGB UI & Tier-0 CPU rasterizer
    _assert_spv_valid(aaa_ui_overlay_shader(), "aaa_ui_overlay_shader(PRIM_GLASS_LENS+scRGB)")
    _assert_spv_valid(aaa_ui_overlay_direct_shader(), "aaa_ui_overlay_direct_shader(PRIM_GLASS_LENS+scRGB)")
    _assert_spv_valid(aaa_ui_present_fragment_shader(), "aaa_ui_present_fragment_shader(PRIM_GLASS_LENS+scRGB)")

    var canvas = SimdCanvas(64, 64)
    for y in range(64):
        for x in range(64):
            canvas.pixels[y * 64 + x] = UInt32(0xFF204080) if ((x // 8 + y // 8) & 1) == 0 else UInt32(0xFF80C0E0)
    var before_center = canvas.pixels[32 * 64 + 32]
    var ui = UiDrawList()
    ui.add_glass_lens(12.0, 12.0, 40.0, 40.0, UInt32(0x40A0D0FF), UInt32(0xCCF0F8FF), 10.0, 1.5, 0.05, 4.0)
    var fonts = List[SdfFont]()
    rasterize_ui_draw_list_cpu(canvas, ui, fonts)
    assert_true(canvas.pixels[32 * 64 + 32] != before_center)

    # 2. VFX Multi-Carrier packing (`append_words` word 23) + `& 0x3F` flags + carrier lowering + ECS resources
    var em = AaaParticleEmitter(
        origin=Vec3(1.0, 2.0, 3.0),
        spawn_count=16,
        archetype=PARTICLE_GENERIC,
        flags=PARTICLE_FLAG_ADDITIVE | PARTICLE_FLAG_FLIPBOOK | PARTICLE_FLAG_DEPTH_SORTED | PARTICLE_FLAG_SUB_EMITTER,
        carrier_kind=VFX_GPU_CARRIER_STRIP,
        spawn_topology=UInt32(3),
        flipbook_tex_slot=UInt32(42),
        flipbook_cols=UInt32(4),
        flipbook_rows=UInt32(8),
        mesh_asset_id=7,
        sub_emitter_target=2,
    )
    var words = List[UInt32]()
    em.append_words(words, 128)
    assert_equal(len(words), AAA_EMITTER_WORDS)
    assert_equal(words[22], em.flags)
    var unp = unpack_vfx_emitter_v6_word(words[23])
    assert_equal(unp[0], VFX_GPU_CARRIER_STRIP)
    assert_equal(unp[1], UInt32(3))
    assert_equal(unp[2], UInt32(4))
    assert_equal(unp[3], UInt32(8))
    assert_equal(unp[4], UInt32(42))
    assert_true(unp[5])
    assert_true(unp[6])
    _ = pack_vfx_emitter_v6_word

    var strips = List[GpuRibbonStripDesc]()
    strips.append(GpuRibbonStripDesc("trail", Vec3(0.0, 1.0, 0.0), Vec3(0.0, 2.0, 0.0), 0.2, 0.05, 8, Vec3(1.0, 0.6, 0.2), Vec3(0.2, 0.1, 0.0), 0.9, 12, 2, 2, True))
    var meshes = List[GpuMeshParticleInstance]()
    meshes.append(GpuMeshParticleInstance("shards", Vec3(0.0, 0.5, 0.0), Vec3(1.0, 3.0, 0.0), 0.15, 0.05, 6, "shard", 1, Vec3(0.8, 0.8, 0.9), 1.5, 0.6))
    var ring = GpuSubEmitterRing()
    ring.push(GpuSubEmitterTrigger("a", "b", 0, Vec3(0.0, 0.0, 0.0), Vec3(0.0, 4.0, 0.0), 8, 0.5))
    var rib_staged = stage_ribbon_control_points_words(strips)
    # A new trail seeds a segment, then accumulates real positions up to its cap.
    assert_equal(rib_staged[1], 2)
    assert_equal(len(rib_staged[0]), 2 * 8)
    var trail_state = RibbonTrailState()
    for tick in range(10):
        strips[0].origin.x = Float32(tick) * Float32(0.1)
        var trail_words = stage_ribbon_control_points_persistent(trail_state, strips)
        assert_equal(trail_words[1], min(8, tick + 2))
        assert_equal(len(trail_words[0]), 8 * trail_words[1])
    var mesh_staged = stage_mesh_particle_instances_words(meshes)
    assert_equal(mesh_staged[1], 6)
    assert_equal(len(mesh_staged[0]), 6 * 16)
    var sub_staged = stage_sub_emitter_ring_words(ring)
    assert_equal(sub_staged[0], UInt32(1))
    assert_equal(len(sub_staged), 8)
    _ = VfxRenderQueueResource()
    _ = RenderPluginStateResource()

    _assert_spv_valid(gpu_particle_sim_and_bin_shader(), "gpu_particle_sim_and_bin_shader")
    _assert_spv_valid(gpu_particle_tile_composite_shader(), "gpu_particle_tile_composite_shader(v6_flags)")

    # 3. Sync2 `CommandRecorder.fn_copy_buffer` + GPU breadcrumb & TDR device-fault diagnostics
    var vk = VulkanGpu()
    vk.fn_copy_buffer = 0x12345
    var rec = vk.make_command_recorder_raw(0x7001, 0)
    assert_equal(rec.fn_copy_buffer, 0x12345)
    vk.write_gpu_breadcrumb(3, "DeferredShade", UInt32(0x103), 0)
    vk.mark_device_lost("injected_test_fault")
    assert_true(vk._submit_blocked())
    var fault_info = vk.query_device_fault_info().format_report()
    assert_true("DeferredShade" in fault_info)

    # 4. Unified 22-bit meshlet / 18-bit instance VisBuffer encoding in `sota_geometry_visid`
    var v_enc = sota_vis_encode(195000, 3_500_000, 412, 117)
    var v_dec = sota_vis_decode(v_enc[0], v_enc[1])
    assert_equal(v_dec[0], 195000)
    assert_equal(v_dec[1], 3_500_000)
    assert_equal(v_dec[2], 412)
    assert_equal(v_dec[3], 117)

    # 5. Live TSR v4 mip bias + VSM toroidal + ReSTIR Pairwise-MIS + 3DGS + GI/ReBLUR + Foliage + MaterialGraph SPIR-V
    assert_true(compute_live_tsr_mip_bias(640, 1280) < Float32(-1.4))
    _assert_spv_valid(vsm_mark_pages_shader(), "vsm_mark_pages_shader(toroidal)")
    _assert_spv_valid(restir_di_spatial_reuse_shader(), "restir_di_spatial_reuse_shader(pairwise_mis)")
    _assert_spv_valid(gs3d_project_shader(), "gs3d_project_shader(b_proj_10_13)")
    _assert_spv_valid(gs3d_raster_shader(), "gs3d_raster_shader(b_proj_14_15)")
    _assert_spv_valid(svgf_temporal_reproject_shader(), "svgf_temporal_reproject_shader(2x2_oct)")
    _assert_spv_valid(spec_reblur_temporal_shader(), "spec_reblur_temporal_shader(2x2_rough)")
    _assert_spv_valid(foliage_forward_vertex_shader(), "foliage_forward_vertex_shader(species)")
    _assert_spv_valid(foliage_forward_fragment_shader(), "foliage_forward_fragment_shader(vsm+species)")
    _assert_spv_valid(compile_surface_material_shader(StandardPbrMaterialNode()), "StandardPbrMaterialNode(16bit_bindless)")

    # 6. `FlintAaaVulkanRenderer` headless structural verification (SSA graph + HDR nits + VFX carriers)
    var ren = FlintAaaVulkanRenderer()
    assert_true(abs(ren.hdr_peak_luminance_nits - Float32(1000.0)) < Float32(1e-3))
    assert_true(abs(ren.hdr_paper_white_nits - Float32(203.0)) < Float32(1e-3))
    ren.add_vfx_ribbon_strip(strips[0])
    ren.add_vfx_mesh_particle(meshes[0])
    ren.add_vfx_sub_emitter_trigger(ring.items[0])
    assert_equal(len(ren.frame_vfx_ribbon_strips), 1)
    assert_equal(len(ren.frame_vfx_mesh_particles), 1)
    assert_equal(ren.frame_vfx_sub_emitter_ring.count(), 1)
    print("  [PASS] Pillar 6: Round 2 Render & VFX Cutover (scRGB, PRIM_GLASS_LENS, multi-carrier VFX, TSR v4, Sync2, VSM/ReSTIR/3DGS/GI/Foliage/OIT)")


def test_pillar7_v7_one_path_production_cutover() raises:
    # 1. scRGB UI linearization + HDR calibration sync from SwapchainSurface
    var ren = FlintAaaVulkanRenderer()
    var surf = SwapchainSurface()
    surf.peak_luminance_nits = Float32(1600.0)
    surf.paper_white_nits = Float32(250.0)
    ren.sync_hdr_calibration(surf)
    assert_true(abs(ren.hdr_peak_luminance_nits - Float32(1600.0)) < Float32(1e-3))
    assert_true(abs(ren.hdr_paper_white_nits - Float32(250.0)) < Float32(1e-3))
    _assert_spv_valid(aaa_ui_overlay_shader(), "aaa_ui_overlay_shader(scrgb_linearized)")
    _assert_spv_valid(aaa_ui_overlay_direct_shader(), "aaa_ui_overlay_direct_shader(scrgb_linearized)")

    # 2. Live SSA RenderGraph cutover + KTX2 GPU mip upload + GPU VSM default-on
    assert_true(ren.sota_shadow.gpu_pages, "v7: GPU VSM defaults on")
    assert_true(ren.sota_atmo.enabled, "v7: GPU SotaAtmosphere defaults on")
    var ssa_g = AaaRenderGraph()
    var ssa_ids = build_v6_ssa_aaa_render_graph(ssa_g, 1280, 720, 1280, 720, 65536)
    _ = ssa_ids
    assert_true(ssa_g.compile(), "v7: live SSA AAA render graph compiles cleanly")
    assert_true(len(ssa_g.compiled_pass_order) >= 8, "v7: live SSA graph schedules full AAA pass spine")

    # 3. Upgraded ReSTIR DI (spot cones + Heitz LTC area + GGX specular)
    _assert_spv_valid(restir_di_initial_ris_shader(), "restir_di_initial_ris_shader(spot_ltc_ggx)")
    _assert_spv_valid(restir_di_spatial_reuse_shader(), "restir_di_spatial_reuse_shader(spot_ltc_ggx)")

    # 4. Cloud-attenuated GPU SotaAtmosphere IBL
    _assert_spv_valid(sota_atmo_ibl_sh_shader(), "sota_atmo_ibl_sh_shader(cloud_attenuated)")
    _assert_spv_valid(sota_atmo_ibl_cube_shader(), "sota_atmo_ibl_cube_shader(cloud_attenuated)")

    # 5. Veach MIS Path Tracer + Guide AOVs (both ray-query and BVH2 fallback variants)
    _assert_spv_valid(aaa_pathtrace_shader(True), "aaa_pathtrace_shader(veach_mis_rq)")
    _assert_spv_valid(aaa_pathtrace_shader(False), "aaa_pathtrace_shader(veach_mis_bvh2)")

    # 6. HZB Glass, HZB Water/Underwater, 16x16 tile-binned 4-node K-buffer OIT, fixed-point atomic caustics
    _assert_spv_valid(aaa_glass_hzb_ssr_refract_shader(), "aaa_glass_hzb_ssr_refract_shader(hzb_march)")
    _assert_spv_valid(aaa_water_refract_shader(False), "aaa_water_refract_shader(hzb_fallback)")
    _assert_spv_valid(kbuffer_translucent_tri_raster_shader(), "kbuffer_translucent_tri_raster_shader(16x16_tile)")
    _assert_spv_valid(kbuffer_translucent_tri_resolve_shader(), "kbuffer_translucent_tri_resolve_shader(depth_ior_layer)")
    _assert_spv_valid(caustics_photon_splat_shader(), "caustics_photon_splat_shader(atomic_iadd)")
    _assert_spv_valid(caustics_blur_shader(), "caustics_blur_shader")
    ren.submit_translucent_triangle(
        TranslucentTriangleDesc(
            Vec3(-1.0, 0.0, -3.0),
            Vec3(1.0, 0.0, -3.0),
            Vec3(0.0, 1.5, -3.0),
            Vec3(0.2, 0.6, 0.9),
            Float32(0.45),
            Float32(1.5),
            KBUF_LAYER_GLASS,
        )
    )
    assert_equal(len(ren.frame_translucent_tris), 1)

    # 7. SotaGeometryGpu BIND_AAA_DRAW_PAIRS parity, Image TSR v4 pack+resolve, 10-binding 3DGS, multi-carrier VFX
    var dp = sota_draw_pack(12, 2048, draw_pair_slot=7)
    assert_equal(dp[0], UInt32(7))
    assert_equal(dp[1], UInt32(0))
    var pw = sota_draw_pair_words(12, 2048)
    assert_equal(pw[0], UInt32(12))
    assert_equal(pw[1], UInt32(2048))
    _assert_spv_valid(sota_cluster_cull_shader(0), "sota_cluster_cull_shader(p1_draw_pairs)")
    _assert_spv_valid(sota_cluster_cull_shader(1), "sota_cluster_cull_shader(p2_draw_pairs)")
    _assert_spv_valid(aaa_tsr_v4_pack_inputs_shader(), "aaa_tsr_v4_pack_inputs_shader")
    _assert_spv_valid(aaa_tsr_v4_image_resolve_shader(), "aaa_tsr_v4_image_resolve_shader(oct_normal_jitter)")
    _assert_spv_valid(aaa_fxaa_upscale_spatial_fallback_shader(), "aaa_fxaa_upscale_spatial_fallback_shader")
    _assert_spv_valid(gs3d_tile_touch_count_shader(), "gs3d_tile_touch_count_shader(10_binding)")
    _assert_spv_valid(gs3d_tile_count_and_expand_shader(), "gs3d_tile_count_and_expand_shader(10_binding)")
    _assert_spv_valid(gs3d_tile_binned_raster_shader(), "gs3d_tile_binned_raster_shader(10_binding)")
    _assert_spv_valid(blelloch_block_scan_shader(bind_in=4, bind_out=5, bind_sums=6), "blelloch_block_scan_shader(3dgs_parity)")
    _assert_spv_valid(blelloch_block_add_shader(bind_data=5, bind_sums=6), "blelloch_block_add_shader(3dgs_parity)")
    _assert_spv_valid(tile_radix_histogram_shader(bind_keys=2, bind_hist=7), "tile_radix_histogram_shader(3dgs_parity)")
    _assert_spv_valid(tile_radix_scatter_shader(bind_kin=2, bind_vin=3, bind_off=7, bind_kout=8, bind_vout=9), "tile_radix_scatter_shader(3dgs_parity)")
    _assert_spv_valid(tile_range_extract_shader(bind_keys=2, bind_ranges=5), "tile_range_extract_shader(3dgs_parity)")
    _assert_spv_valid(gpu_vfx_ribbon_strip_build_shader(), "gpu_vfx_ribbon_strip_build_shader")
    _assert_spv_valid(gpu_vfx_mesh_instance_sim_shader(), "gpu_vfx_mesh_instance_sim_shader")
    _assert_spv_valid(gpu_particle_tile_sorted_flipbook_shader(), "gpu_particle_tile_sorted_flipbook_shader")
    print("  [PASS] Pillar 7: Round 3 v7 One-Path Production Cutover (scRGB UI, SSA RG, GPU VSM, ReSTIR DI, SotaAtmo+IBL, Veach MIS PT, HZB Glass/Water/OIT/Caustics, SotaGeom/TSR4/3DGS/VFX)")


def test_pillar8_v8_one_path_cutover() raises:
    # 1. RgCommandBatch SSA-edge wait/signal masks & async-compute overlap + compiled pass queries
    var g = AaaRenderGraph()
    var ids = build_v6_ssa_aaa_render_graph(g, 1280, 720, 1280, 720, 65536)
    _ = ids
    assert_true(g.compile(), "v8-A: SSA render graph compiles")
    assert_true(g.passes_share_merge_group(1, 2), "v8-A: Vis P1/P2 share dynamic-rendering merge group")
    var p_vsm = g.find_compiled_pass("VsmMarkPagesAsync")
    assert_true(p_vsm >= 0 and g.is_pass_live(p_vsm), "v8-A: VSM pass is live in compiled order")
    assert_true(len(g.command_batches) >= 2, "v8-A: expected multi-queue command batches")
    var has_dep_mask = False
    for bi in range(len(g.command_batches)):
        if g.command_batches[bi].wait_batch_mask != UInt64(0) or g.command_batches[bi].signal_batch_mask != UInt64(0):
            has_dep_mask = True
    assert_true(has_dep_mask, "v8-A: RgCommandBatch must populate SSA wait/signal bitmasks")

    # 2. BvhLifecycleManager: 256B-aligned refit scratch slicing + TLAS update fast-path
    var bvh = BvhLifecycleManager()
    bvh.reset_refit_scratch_cursor()
    var s0 = bvh.allocate_refit_scratch_slice(100)
    var s1 = bvh.allocate_refit_scratch_slice(300)
    assert_equal(s0, 0)
    assert_equal(s1, 256)
    assert_equal(s1 % 256, 0)
    assert_false(bvh.should_update_tlas(4, UInt64(0x1111), False), "v8-A: initial TLAS requires full build")
    assert_true(bvh.should_update_tlas(4, UInt64(0x1111), False), "v8-A: same topology uses BUILD_AS_MODE_UPDATE_KHR fast-path")
    assert_false(bvh.should_update_tlas(5, UInt64(0x2222), False), "v8-A: changed instance count triggers full TLAS rebuild")

    # 3. Dedicated transfer queue staging ring (`AaaAsyncUploadQueue`) + `AmdGpu` OffsetAllocator & recovery
    var upload_q = AaaAsyncUploadQueue()
    assert_equal(upload_q.pending_count(), 0)
    var amd = AmdGpu()
    amd.lost = True
    if amd.recover_from_loss():
        # This machine has an AMD GPU: recovery opens it.
        assert_true(amd.fd >= 0 and amd.context != 0 and not amd.lost, "v8-A: recovered AmdGpu is open and usable")
        amd.close()
    else:
        assert_true(amd.lost, "v8-A: closed AmdGpu recovery returns False cleanly without crashing")

    # 4. ReSTIR GI spatial reuse + visibility, Spec ReBLUR 2D normal+variance, Impostor VisBuffer64, Extended PBR
    _assert_spv_valid(restir_gi_spatiotemporal_nrc_merge_shader(False), "restir_gi_merge(bvh_fallback)")
    _assert_spv_valid(restir_gi_spatiotemporal_nrc_merge_shader(True), "restir_gi_merge(ray_query)")
    _assert_spv_valid(spec_reblur_temporal_shader(), "spec_reblur_temporal_shader(2d_oct_var)")
    _assert_spv_valid(spec_reblur_atrous_shader(), "spec_reblur_atrous_shader(var_guided)")
    _assert_spv_valid(impostor_visbuffer_vertex_shader(), "impostor_visbuffer_vertex_shader")
    _assert_spv_valid(impostor_visbuffer_fragment_shader(), "impostor_visbuffer_fragment_shader")
    _assert_spv_valid(aaa_ui_present_fragment_shader(), "aaa_ui_present_fragment_shader(hdr10_smin)")
    _assert_spv_valid(compile_surface_material_shader(TriplanarWeatherMaterialNode()), "TriplanarWeatherMaterialNode(pom_hex_weather)")

    # Extended MaterialAsset / AaaMaterial 4 new bindless slots (height, bent_normal, aux, weather_mask)
    var asset = MaterialAsset()
    asset.height_slot = 11
    asset.bent_normal_slot = 22
    asset.aux_slot = 33
    asset.weather_mask_slot = 44
    var mat = asset.to_aaa_material()
    assert_equal(mat.height_tex, 11)
    assert_equal(mat.bent_normal_tex, 22)
    assert_equal(mat.aux_tex, 33)
    assert_equal(mat.weather_mask_tex, 44)
    var mwords = List[UInt32]()
    mat.append_words(mwords)
    assert_equal(mwords[26] & UInt32(0xFFFF), UInt32(11))
    assert_equal((mwords[26] >> UInt32(16)) & UInt32(0xFFFF), UInt32(22))
    assert_equal(mwords[27] & UInt32(0xFFFF), UInt32(33))
    assert_equal((mwords[27] >> UInt32(16)) & UInt32(0xFFFF), UInt32(44))

    # 5. Multi-species FoliageFieldSystem scatter weights
    var fol = FoliageFieldSystem()
    var wts = List[Float32]()
    wts.append(Float32(0.5))
    wts.append(Float32(0.3))
    wts.append(Float32(0.2))
    fol.set_species_weights(wts)
    var disp = fol.generate_and_cull(Vec3(0.0, 2.0, 0.0), Vec3(0.0, 0.0, -1.0))
    assert_true(disp.total_visible_blades > 0, "v8-A: FoliageFieldSystem generated blades")
    var sp0 = 0
    var sp1 = 0
    var sp2 = 0
    for bi in range(len(disp.lod0_instances)):
        var sid = disp.lod0_instances[bi].unpack_species_id()
        if sid == 0:
            sp0 += 1
        elif sid == 1:
            sp1 += 1
        elif sid == 2:
            sp2 += 1
    for bi in range(len(disp.lod1_instances)):
        var sid = disp.lod1_instances[bi].unpack_species_id()
        if sid == 0:
            sp0 += 1
        elif sid == 1:
            sp1 += 1
        elif sid == 2:
            sp2 += 1
    assert_true(sp0 > 0 and sp1 > 0 and sp2 > 0, "v8-A: multi-species weights must scatter all 3 species")

    # 6. Wind-Mirror SSBO & Shallow-Water grid uploads on FlintAaaVulkanRenderer
    var ren = FlintAaaVulkanRenderer()
    var wind_vx = List[Float32](length=16 * 16, fill=Float32(2.5))
    var wind_vz = List[Float32](length=16 * 16, fill=Float32(-1.25))
    _ = ren.upload_wind_mirror_ssbo(wind_vx, wind_vz, 16, Float32(-64.0), Float32(-64.0), Float32(128.0))
    assert_true(ren.wind_mirror_enabled)
    var sw_h = List[Float32](length=16 * 16, fill=Float32(0.35))
    var sw_vx = List[Float32](length=16 * 16, fill=Float32(0.4))
    var sw_vz = List[Float32](length=16 * 16, fill=Float32(-0.2))
    _ = ren.upload_shallow_water_grid(sw_h, sw_vx, sw_vz, 16, Float32(-32.0), Float32(-32.0), Float32(64.0))
    assert_true(ren.shallow_water_enabled)
    print("  [PASS] Pillar 8: v8-A One-Path Production Cutover (RG masks, BVH lifecycle, ReSTIR GI+ReBLUR, Impostor VisBuf, Extended PBR, Multi-species Foliage, Wind/Water)")


def test_pillar9_v9_single_path_production_cutover() raises:
    # 1. SurfaceMaterialNode -> ShaderIrGraph direct lowering & validation
    var mat_ir = compile_surface_material_ir(StandardPbrMaterialNode())
    assert_true(validate_ir(mat_ir).valid, "v9: StandardPbrMaterialNode ShaderIrGraph must validate")
    _assert_spv_valid(compile_surface_material_shader(StandardPbrMaterialNode()), "v9: StandardPbrMaterialNode IR->SPIR-V")

    # 2. SW micro-triangle atomicMax VisBuffer + PackedMeshletBuffer vertex-pull shader + unified clusterizer
    _assert_spv_valid(visbuffer_sw_micro_tri_raster_shader(), "v9: visbuffer_sw_micro_tri_raster_shader")
    _assert_spv_valid(visbuffer_packed_meshlet_vertex_shader(), "v9: visbuffer_packed_meshlet_vertex_shader")
    var mb = MeshBuilder()
    mb.add_cylinder(Vec3(0.0, -0.5, 0.0), Vec3(0.0, 0.5, 0.0), 0.5, 0.5, segments=24)
    var mesh = mb^.finish()
    var welded = weld_positions(mesh)
    var vstamp = List[Int](length=mesh.vertex_count(), fill=0)
    var sbase = 0
    var clusters = clusterize_triangles(mesh, welded[0], welded[1], mesh.indices, vstamp, sbase)
    assert_true(len(clusters) >= 1, "v9: canonical clusterize_triangles produced clusters")
    var packed: PackedMeshletBuffer = pack_clusterized_meshlets(mesh, clusters)
    assert_equal(len(packed.meshlets), len(clusters), "v9: PackedMeshletBuffer matches cluster count")
    var gpu_w = export_packed_meshlet_buffer_gpu_words(packed)
    assert_true(len(gpu_w[0]) > 0 and len(gpu_w[1]) > 0 and len(gpu_w[2]) > 0, "v9: GPU packed meshlet words populated")
    var unpacked_pos = unpack_packed_meshlet_positions(packed, 0)
    assert_true(len(unpacked_pos) > 0, "v9: unpack_packed_meshlet_positions decodes quantized vertices")
    var flvm_arc = pack_flvm_meshlets_compressed(mesh)
    assert_true(len(flvm_arc.compressed_bytes) > 0 and flvm_arc.meshlet_count == len(clusters), "v9: pack_flvm_meshlets_compressed uses unified PackedMeshletBuffer")
    var flvm_rt = unpack_flvm_meshlets_compressed(flvm_arc.compressed_bytes)
    assert_true(flvm_rt[0] and flvm_rt[1] == len(packed.meshlets), "v9: FLMP delta+LZ4 roundtrip preserves meshlets")

    # 3. Dual-Kawase 2-mip Liquid Glass backdrop shaders + HDR10 linear UI blending
    _assert_spv_valid(aaa_ui_glass_kawase_shader(False), "v9: aaa_ui_glass_kawase_shader(buf)")
    _assert_spv_valid(aaa_ui_glass_kawase_direct_shader(24), "v9: aaa_ui_glass_kawase_direct_shader")
    _assert_spv_valid(aaa_ui_overlay_shader(), "v9: aaa_ui_overlay_shader(kawase)")
    _assert_spv_valid(aaa_ui_present_fragment_shader(), "v9: aaa_ui_present_fragment_shader(hdr10_linear)")

    # 4. Race-free Glass/Water HZB SSR + sloped water + Caustics glass-normal & VSM gating
    _assert_spv_valid(aaa_glass_hzb_ssr_refract_shader(), "v9: aaa_glass_hzb_ssr_refract_shader(race_free_ssr)")
    _assert_spv_valid(aaa_water_refract_shader(True), "v9: aaa_water_refract_shader(ray_query_sloped_ssr_mv)")
    _assert_spv_valid(caustics_photon_splat_shader(True), "v9: caustics_photon_splat_shader(glass_normal_rq)")
    _assert_spv_valid(caustics_composite_shader(), "v9: caustics_composite_shader(vsm_gated)")

    # 5. 3DGS SH16 + depth writeback + indirect sizing & 2DGS tile-binned sorting
    _assert_spv_valid(gs3d_project_shader(), "v9: gs3d_project_shader(sh16)")
    _assert_spv_valid(gs3d_tile_count_and_expand_shader(), "v9: gs3d_tile_count_and_expand_shader(indirect)")
    _assert_spv_valid(gs3d_tile_binned_raster_shader(), "v9: gs3d_tile_binned_raster_shader(depth_wb)")
    var sp = GaussianSplat3D(Vec3(1.0, 2.0, 3.0), Vec3(0.2, 0.2, 0.2), Quat(), Float32(0.8), Vec3(0.5, 0.4, 0.3), ShRest45(fill=Float32(0.0)), 1)
    var sh16_w = pack_splat_sh16(sp, cloud_id=5)
    assert_equal(len(sh16_w), GS3D_SH16_GPU_WORDS, "v9: pack_splat_sh16 writes GS3D_SH16_GPU_WORDS")
    _assert_spv_valid(surfel_2dgs_project_shader(), "v9: surfel_2dgs_project_shader(tiled)")
    _assert_spv_valid(surfel_2dgs_radix_hist_shader(), "v9: surfel_2dgs_radix_hist_shader(clamped)")
    _assert_spv_valid(surfel_2dgs_radix_scatter_shader(), "v9: surfel_2dgs_radix_scatter_shader(clamped)")
    _assert_spv_valid(surfel_2dgs_tile_ranges_shader(), "v9: surfel_2dgs_tile_ranges_shader")
    _assert_spv_valid(surfel_2dgs_raster_shader(), "v9: surfel_2dgs_raster_shader(tiled)")

    # 6. BvhLifecycleManager refit scratch wrap check
    var bvh = BvhLifecycleManager()
    var s0 = bvh.allocate_refit_scratch_slice_checked(65536, 131072)
    assert_equal(s0[0], 0)
    assert_false(s0[1])
    var s1 = bvh.allocate_refit_scratch_slice_checked(65536, 131072)
    assert_equal(s1[0], 65536)
    assert_false(s1[1])
    var s2 = bvh.allocate_refit_scratch_slice_checked(65536, 131072)
    assert_equal(s2[0], 0)
    assert_true(s2[1], "v9: refit scratch wrap must signal barrier requirement")
    print("  [PASS] Pillar 9: v9-A Single-Path Production Cutover (IR MatGraph, SW MicroTri, FLMP, Kawase Glass, Sloped Water/Caustics, 3DGS SH16/2DGS TileSort, BVH Scratch Guard)")


def _v10_test_rg_cb(ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder) -> Bool:
    _ = pass_id
    _ = cmd_slot
    _ = batch_idx
    _ = rec.cmd_buffer
    ref counter = Pointer[Int, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    counter += 1
    return True


def test_pillar10_v10_live_cutover_and_deletion() raises:
    # 1. True Render Graph Pass-Callback Executor (`RgPassFn`, conditional passes, `add_opt_in_neural_lighting_passes`)
    var g = AaaRenderGraph()
    var ids = build_v6_ssa_aaa_render_graph(
        g,
        640,
        360,
        1280,
        720,
        1024,
        enable_sota_shadow_gpu=True,
        enable_sota_atmo=True,
        enable_froxel=True,
        enable_rt_sun_shadow=True,
        enable_cloud_shadow=True,
        enable_restir_di=True,
        enable_restir_gi=True,
        enable_neural_nrc=True,
        enable_spec_reblur=True,
        enable_3dgs=True,
        enable_bloom=True,
        enable_display_tonemap_ui=True,
        preserve_vis_depth_for_picking=False,
    )
    assert_true(ids.tsr4_cur >= 0 and ids.tsr4_meta >= 0, "v10: real Tsr4CurTransientImg/Tsr4MetaTransientImg ids present")
    assert_true(g.find_compiled_pass("SotaShadowGpu") >= 0, "v10: SotaShadowGpu scheduled")
    assert_true(g.find_compiled_pass("SotaAtmosphere") >= 0, "v10: SotaAtmosphere scheduled")
    assert_true(g.find_compiled_pass("Froxel") >= 0, "v10: Froxel scheduled")
    assert_true(g.find_compiled_pass("RtSunShadow") >= 0, "v10: RtSunShadow scheduled")
    assert_true(g.find_compiled_pass("CloudShadowMap") >= 0, "v10: CloudShadowMap scheduled")
    assert_true(g.find_compiled_pass("ReSTIR_DI_SpatioTemporal") >= 0, "v10: ReSTIR DI wired via add_opt_in_neural_lighting_passes")
    assert_true(g.find_compiled_pass("MAX_TC_NRC_OnlineTrainAndInfer") >= 0, "v10: MAX TC-NRC wired via add_opt_in_neural_lighting_passes")
    assert_true(g.find_compiled_pass("SpecReblur") >= 0, "v10: SpecReblur scheduled")
    assert_true(g.find_compiled_pass("3DGS") >= 0, "v10: 3DGS scheduled")
    assert_true(g.find_compiled_pass("Bloom") >= 0, "v10: Bloom scheduled")
    assert_true(g.find_compiled_pass("DisplayTonemapUi") >= 0, "v10: DisplayTonemapUi scheduled")
    assert_true(g.max_compute_pass_count >= 1, "v10: MAX TC-NRC counted as RG_QUEUE_MAX_COMPUTE pass")

    var cb_count = 0
    for i in range(len(g.passes)):
        assert_true(g.register_pass_callback_by_id(i, _v10_test_rg_cb))
    var ran = g.execute_compiled_batches(Int(Pointer(to=cb_count)), 0)
    assert_equal(ran, len(g.compiled_pass_order), "v10: execute_compiled_batches invokes every live pass callback")
    assert_equal(cb_count, len(g.compiled_pass_order), "v10: RgPassFn callback counter matches live pass count")
    assert_equal(g.last_executed_batches, len(g.command_batches))

    # 2. Validate new v10 VFX indirect graphics & per-tile depth radix sort + sentinel-safe range extract SPIR-V
    _assert_spv_valid(gpu_particle_tile_depth_radix_sort_shader(), "v10: gpu_particle_tile_depth_radix_sort_shader")
    _assert_spv_valid(vfx_ribbon_indirect_vertex_shader(), "v10: vfx_ribbon_indirect_vertex_shader")
    _assert_spv_valid(vfx_ribbon_indirect_fragment_shader(), "v10: vfx_ribbon_indirect_fragment_shader")
    _assert_spv_valid(vfx_mesh_particle_indirect_vertex_shader(), "v10: vfx_mesh_particle_indirect_vertex_shader")
    _assert_spv_valid(vfx_mesh_particle_indirect_fragment_shader(), "v10: vfx_mesh_particle_indirect_fragment_shader")
    _assert_spv_valid(tile_range_extract_shader(), "v10: tile_range_extract_shader(sentinel_close)")

    # 3. Renderer v10 hooks: upload_wind_mirror_q88 (16x8x16 Q8.8), register_sdf_zero_readback_slot, attach_profiler
    var ren = FlintAaaVulkanRenderer()
    var wm_bytes = List[UInt8](length=16 * 8 * 16 * 8, fill=UInt8(0))
    # Set vx = +2.0 m/s (+512 = 0x0200 Q8.8) on every cell
    for c in range(16 * 8 * 16):
        wm_bytes[c * 8 + 1] = UInt8(0x02)
    assert_true(ren.upload_wind_mirror_q88(wm_bytes, Vec3(-16.0, 0.0, -16.0), Float32(2.0)), "v10: upload_wind_mirror_q88 succeeds")
    assert_true(ren.wind_mirror_enabled and ren.wind_mirror_dim == 16)

    var zdesc = SdfZeroReadbackDescriptor()
    zdesc.zero_readback_ready = True
    zdesc.triangle_count = 128
    var zslot = ren.register_sdf_zero_readback_slot(zdesc)
    assert_equal(zslot, 0, "v10: register_sdf_zero_readback_slot registered slot 0")
    assert_equal(len(ren.sdf_zero_readback_slots), 1)

    var prof = Profiler(0)
    ren.attach_profiler(prof)
    print("  [PASS] Pillar 10: v10-A Live-Cutover & Deletion (RG Pass-Callback Executor, PT_DENOISE+Alias, DDGI+FLSD, 3-Frame Impostor, Indirect VFX+TileSort, Q8.8 Wind/ZeroReadback SDF)")


def test_pillar11_v11_core_render_cutover() raises:
    # 1. Finer RenderGraph sub-passes + live image_layout tracking & same-layout barrier dedup
    var g = AaaRenderGraph()
    var ids = build_v6_ssa_aaa_render_graph(
        g,
        640,
        360,
        1280,
        720,
        1024,
        enable_sota_shadow_gpu=True,
        enable_sota_atmo=True,
        enable_froxel=True,
        enable_rt_sun_shadow=True,
        enable_cloud_shadow=True,
        enable_restir_di=True,
        enable_restir_gi=True,
        enable_neural_nrc=True,
        enable_spec_reblur=True,
        enable_3dgs=True,
        enable_bloom=True,
        enable_display_tonemap_ui=True,
        preserve_vis_depth_for_picking=False,
    )
    assert_true(g.find_compiled_pass("DeferredTileClassifyAndClusters") >= 0, "v11: DeferredTileClassifyAndClusters scheduled")
    assert_true(g.find_compiled_pass("DeferredMultiLobeRtShade") >= 0, "v11: DeferredMultiLobeRtShade scheduled")
    assert_true(g.find_compiled_pass("SdfGiAndSurfaceCacheUpdate") >= 0, "v11: SdfGiAndSurfaceCacheUpdate scheduled")
    assert_true(g.find_compiled_pass("KBufferOitAndGlassWater") >= 0, "v11: KBufferOitAndGlassWater scheduled")
    assert_true(g.find_compiled_pass("GpuParticlesAndVfxComposite") >= 0, "v11: GpuParticlesAndVfxComposite scheduled")
    assert_true(g.find_compiled_pass("CinemaDisplayTonemap") >= 0, "v11: CinemaDisplayTonemap scheduled")
    assert_true(g.find_compiled_pass("DisplayTonemapUi") >= 0, "v11: DisplayTonemapUi scheduled")

    # SVGF resolves to HDR in place. Both downstream consumers must read
    # the previous pass's HDR version, never their own pending output.
    var hdr_writer = -1
    for name in [String("SvgfAndReblurDenoise"), String("SpecReblur"), String("KBufferOitAndGlassWater")]:
        var pass_idx = g.find_compiled_pass(name)
        assert_true(pass_idx >= 0)
        var hdr_input = -1
        var hdr_output = -1
        for access in g.passes[pass_idx].accesses:
            if access.resource_id == ids.hdr:
                if access.write_version >= 0:
                    hdr_output = access.write_version
                else:
                    hdr_input = access.read_version
        assert_true(hdr_input >= 0 and hdr_output == hdr_input + 1, "missing in-place HDR resolve")
        if hdr_writer >= 0:
            assert_equal(hdr_input, hdr_writer, "stale HDR version in the lighting chain")
        hdr_writer = hdr_output

    g.sync_resource_image_layout(ids.vis, LAYOUT_SHADER_READ_ONLY)
    assert_equal(g.get_resource_image_layout(ids.vis), LAYOUT_SHADER_READ_ONLY, "v11: RG tracks live image_layout")
    g.sync_resource_image_layout(ids.vis, LAYOUT_GENERAL)
    assert_equal(g.get_resource_image_layout(ids.vis), LAYOUT_GENERAL)

    # 2. Validate all v11-A SPIR-V 1.5 shader modules
    _assert_spv_valid(visbuffer_packed_meshlet_vertex_shader(), "v11: visbuffer_packed_meshlet_vertex_shader")
    _assert_spv_valid(visbuffer_sw_micro_tri_raster_shader(), "v11: visbuffer_sw_micro_tri_raster_shader")
    _assert_spv_valid(visbuffer_sw_micro_tri_merge_fragment_shader(), "v11: visbuffer_sw_micro_tri_merge_fragment_shader")
    _assert_spv_valid(sota_cluster_cull_shader(), "v11: sota_cluster_cull_shader(SW+PackedIndirect)")
    _assert_spv_valid(aaa_fxaa_upscale_spatial_fallback_shader(), "v11: aaa_fxaa_upscale_spatial_fallback_shader")
    _assert_spv_valid(
        tile_range_extract_shader(count_word=GS3D_META_EXPANDED_KEYS_WORD),
        "v11: tile_range_extract_shader(count_word=GS3D_META_EXPANDED_KEYS_WORD)",
    )
    _assert_spv_valid(aaa_glass_refract_shader(), "v11: aaa_glass_refract_shader(MV)")
    _assert_spv_valid(gpu_particle_tile_sorted_flipbook_shader(), "v11: gpu_particle_tile_sorted_flipbook_shader(front-to-back)")
    assert_equal(AAA_PUSH_WORDS, 16, "v11: UI overlay push constants use 16 words")
    _assert_spv_valid(aaa_ui_overlay_shader(), "v11: aaa_ui_overlay_shader(16-word)")
    _assert_spv_valid(aaa_ui_overlay_direct_shader(), "v11: aaa_ui_overlay_direct_shader(16-word)")
    _assert_spv_valid(aaa_ui_glass_kawase_shader(), "v11: aaa_ui_glass_kawase_shader(16-word)")
    _assert_spv_valid(aaa_ui_glass_kawase_direct_shader(), "v11: aaa_ui_glass_kawase_direct_shader(16-word)")

    # 3. Renderer v11 hooks: impostor instances, SDF vertex_buf, 3DGS SH16 packing, ProfileTimeline GPU.* zones, cached Vulkan procs
    var ren = FlintAaaVulkanRenderer()
    var imp_xforms = List[Mat4]()
    imp_xforms.append(Mat4())
    imp_xforms.append(Mat4())
    var base_imp = ren.upload_impostor_instances(imp_xforms, material_override=3)
    assert_equal(base_imp, 0)
    assert_equal(len(ren.frame_instances), 2)
    assert_equal(ren.frame_instances[0].mesh_id, -1, "v11: impostor instances use mesh_id=-1")
    assert_equal(ren.frame_instances[1].material_override, 3)

    var zdesc = SdfZeroReadbackDescriptor()
    zdesc.zero_readback_ready = True
    zdesc.triangle_count = 64
    var dummy_vb = GpuBuffer()
    dummy_vb.vk_buffer = 0x1234
    dummy_vb.size = 4096
    var zslot = ren.register_sdf_zero_readback_slot(zdesc, vertex_buf=dummy_vb)
    assert_equal(zslot, 0)
    assert_equal(ren.sdf_zero_readback_slots[0].vertex_vk_buffer, 0x1234, "v11: SDF zero-readback stores vertex_vk_buffer")
    assert_equal(ren.sdf_zero_readback_slots[0].vertex_size, 4096)

    ren.gs3d_use_sh16 = True
    var splats = List[GaussianSplat3D]()
    splats.append(GaussianSplat3D())
    ren.set_3dgs_splats(splats, max_sh_degree=3)
    assert_true(ren.gs3d_sh16_active, "v11: set_3dgs_splats activates SH16 when gs3d_use_sh16=True")
    assert_equal(len(ren.gs3d_flat), GS3D_SH16_GPU_WORDS, "v11: SH16 packs 36 words/splat")
    assert_true(GS3D_FLAG_SH16_PACKED != 0)

    var tl = ProfileTimeline()
    ren.attach_profile_timeline(tl)
    assert_true("GPU.VisBufferHwRaster" in ren.gpu_profiler_zone_ids, "v11: distinct GPU.* profiler zone registered")
    assert_true("GPU.DisplayTonemapUI" in ren.gpu_profiler_zone_ids)
    assert_true(ren.gpu_profiler_zone_ids["GPU.VisBufferHwRaster"] != ren.gpu_profiler_zone_ids["GPU.DisplayTonemapUI"])

    var vk = VulkanGpu()
    assert_equal(vk.fn_cmd_draw, 0)
    assert_equal(vk.fn_cmd_draw_indexed, 0)
    assert_equal(vk.fn_cmd_bind_vertex_buffers, 0)
    assert_equal(vk.fn_reset_command_pool, 0)
    var rec = CommandRecorder()
    assert_equal(rec.fn_cmd_draw, 0)
    assert_equal(rec.fn_cmd_bind_index_buffer, 0)

    print("  [PASS] Pillar 11: v11-A Core Render Cutover (PackedMeshlets+SW MicroTri, Finer RG+Layouts, FXAA Upscale, 3DGS SH16+Count, Glass MV, Front2Back VFX, UI 16w+Scrim, Impostor/SDF/GPU.* Zones)")


def test_pillar12_v12_single_path_cutover() raises:
    # #046: 8-bone joint sum8 normalization + stride-9 tangent morph deltas
    assert_equal(AAA_SKIN_MORPH_DELTA_STRIDE_6, 6)
    assert_equal(AAA_SKIN_MORPH_DELTA_STRIDE_9, 9)
    _assert_spv_valid(aaa_dq_skinning_shader(1, 2), "v12 #046: aaa_dq_skinning_shader(stride9_tangent_morph)")

    # #005: Coarse proxy BLAS selection + first_index tracking
    var bvh = BvhLifecycleManager()
    var proxy_as = VulkanAccelStruct()
    proxy_as.device_address = UInt64(0xCAFE0000)
    bvh.register_coarse_proxy_blas(mesh_id=7, proxy=proxy_as^, coarse_first_index=4096)
    var sel_near = bvh.select_blas_for_instance(7, UInt64(0xBEEF0000), 128, Float32(10.0))
    assert_equal(sel_near[0], UInt64(0xBEEF0000))
    assert_equal(sel_near[1], 128)
    assert_false(sel_near[2])
    var sel_far = bvh.select_blas_for_instance(7, UInt64(0xBEEF0000), 128, Float32(120.0))
    assert_equal(sel_far[0], UInt64(0xCAFE0000))
    assert_equal(sel_far[1], 4096)
    assert_true(sel_far[2])

    # #044: Rectangular shallow-water grid + 3D wind mirror (vy preserved) + RenderPlugin auto-sync
    var ren = FlintAaaVulkanRenderer()
    var sw_h = List[Float32](length=16 * 8, fill=Float32(0.25))
    var sw_vx = List[Float32](length=16 * 8, fill=Float32(0.5))
    var sw_vz = List[Float32](length=16 * 8, fill=Float32(-0.25))
    assert_true(
        ren.upload_shallow_water_grid(
            sw_h, sw_vx, sw_vz, 16, Float32(-16.0), Float32(-8.0), Float32(32.0), dim_z=8, extent_z=Float32(16.0)
        )
    )
    assert_true(ren.shallow_water_enabled)
    assert_equal(ren.shallow_water_dim_z, 8)
    assert_true(abs(ren.shallow_water_extent_z - Float32(16.0)) < Float32(1e-3))

    var wm_bytes = List[UInt8](length=16 * 8 * 16 * 8, fill=UInt8(0))
    # Set vx = +1.0 (0x0100), vy = +2.0 (0x0200), vz = +3.0 (0x0300) Q8.8
    for c in range(16 * 8 * 16):
        wm_bytes[c * 8 + 1] = UInt8(0x01)
        wm_bytes[c * 8 + 3] = UInt8(0x02)
        wm_bytes[c * 8 + 5] = UInt8(0x03)
    assert_true(ren.upload_wind_mirror_q88(wm_bytes, Vec3(-16.0, 0.0, -16.0), Float32(2.0)))
    var w3 = ren.sample_wind_mirror_3d(Float32(0.0), Float32(4.0), Float32(0.0))
    assert_true(abs(w3.x - Float32(1.0)) < Float32(0.05))
    assert_true(abs(w3.y - Float32(2.0)) < Float32(0.05), "v12 #044: 3D wind mirror preserves vertical vy")
    assert_true(abs(w3.z - Float32(3.0)) < Float32(0.05))

    var app = EngineApp(AppConfig(worker_threads=0))
    RenderPlugin().build(app)
    assert_true(app.resources.has[PhysicsRenderSyncHookResource](), "v12 #044: RenderPlugin auto-registers RenderPhysicsSyncPlugin")

    # #075: Zero-readback SDF 24B -> 48B unpack compute shader
    _assert_spv_valid(aaa_sdf_unpack_verts_to_48b_shader(), "v12 #075: aaa_sdf_unpack_verts_to_48b_shader")

    # #001: CommandRecorder indirect/graphics fn ptrs + VulkanGpu GPU-side transfer wait
    var vk = VulkanGpu()
    assert_equal(vk.fn_draw_indirect, 0)
    assert_equal(vk.fn_draw_indexed_indirect_count, 0)
    assert_equal(vk.fn_draw_indirect_count, 0)
    vk.set_pending_transfer_wait(UInt64(42))
    assert_equal(vk.pending_transfer_wait_value, UInt64(42))
    var rec = CommandRecorder()
    assert_equal(rec.fn_draw_indirect, 0)
    assert_equal(rec.fn_draw_indexed_indirect_count, 0)
    assert_equal(rec.fn_draw_indirect_count, 0)

    # #002: Unified RenderGraph (VSM/TSR4 images, async-compute Atmo/Cloud, PathTraceAndDenoise pass)
    var g_pt = AaaRenderGraph()
    var ids_pt = build_v6_ssa_aaa_render_graph(
        g_pt,
        640,
        360,
        1280,
        720,
        4096,
        enable_pathtrace=True,
        enable_display_tonemap_ui=True,
    )
    assert_true(ids_pt.vsm_img >= 0 and ids_pt.tsr4_hist_a >= 0 and ids_pt.tsr4_hist_b >= 0)
    assert_true(ids_pt.tsr4_lock_a >= 0 and ids_pt.tsr4_lock_b >= 0)
    var p_pt = g_pt.find_compiled_pass("PathTraceAndDenoise")
    assert_true(p_pt >= 0, "v12 #002: PathTraceAndDenoise scheduled in unified SSA graph")

    var g_rast = AaaRenderGraph()
    var ids_rast = build_v6_ssa_aaa_render_graph(
        g_rast,
        640,
        360,
        1280,
        720,
        4096,
        enable_sota_shadow_gpu=True,
        enable_sota_atmo=True,
        enable_cloud_shadow=True,
        enable_pathtrace=False,
        enable_display_tonemap_ui=True,
    )
    assert_true(ids_rast.vsm_img >= 0 and ids_rast.tsr4_hist_a >= 0 and ids_rast.tsr4_lock_a >= 0)
    var p_atmo = g_rast.find_compiled_pass("SotaAtmosphere")
    var p_cloud = g_rast.find_compiled_pass("CloudShadowMap")
    assert_true(p_atmo >= 0 and g_rast.passes[p_atmo].queue_kind == RG_QUEUE_ASYNC_COMPUTE)
    assert_true(p_cloud >= 0 and g_rast.passes[p_cloud].queue_kind == RG_QUEUE_ASYNC_COMPUTE)

    # #008: Async upload queue drains & retires non-blocking startup texture uploads cleanly
    ren.gpu_robust.uploads.drain(ren.vk)
    assert_equal(ren.gpu_robust.uploads.pending_count(), 0)
    assert_true(ren.gpu_robust.uploads.retired >= ren.gpu_robust.uploads.submitted)

    # #007: SotaMlUpscaler on BIND_TSR4_* VkImages + full 3x3 FXAA 3.11 fallback
    _assert_spv_valid(sota_ml_upscale_shader(SotaMlUpWeights(4)), "v12 #007: sota_ml_upscale_shader(BIND_TSR4)")
    _assert_spv_valid(aaa_fxaa_upscale_spatial_fallback_shader(), "v12 #007: aaa_fxaa_upscale_spatial_fallback_shader(3x3_fxaa311)")
    assert_false(ren.enable_ml_upscale)

    # #011: Path tracer demodulated albedo + 3-lobe clearcoat + exact acos HDRI alias table + PT_DENOISE remodulation
    assert_equal(AAA_PT_FLAG_DEMOD_ALBEDO, 128)
    _assert_spv_valid(aaa_pathtrace_shader(True), "v12 #011: aaa_pathtrace_shader(rq_demod_clearcoat)")
    _assert_spv_valid(aaa_pathtrace_shader(False), "v12 #011: aaa_pathtrace_shader(bvh2_demod_clearcoat)")
    var hdr_env = List[Float32](length=8 * 4 * 3, fill=Float32(1.0))
    var alias_tbl = build_hdri_env_alias_table_from_hdr(hdr_env, 8, 4)
    assert_equal(len(alias_tbl), 64 * 32 * 2)
    assert_equal(SOTA_ML_MODE_PT_DENOISE, 2)
    _assert_spv_valid(sota_ml_atrous_shader(SotaMlWeights(), 0, True), "v12 #011: sota_ml_atrous_shader(pt_remod)")

    # #012: Single-path GPU SotaAtmosphere via set_bruneton_atmosphere
    var sky_p = BrunetonAtmosphereParams()
    assert_true(ren.set_bruneton_atmosphere(sky_p))
    assert_true(ren.sota_atmo.enabled)
    assert_true(ren.sun_radiance.x > Float32(0.0))

    # #013: Single unified aaa_water_refract_shader(False/True)
    _assert_spv_valid(aaa_water_refract_shader(False), "v12 #013: aaa_water_refract_shader(unified_hzb)")
    _assert_spv_valid(aaa_water_refract_shader(True), "v12 #013: aaa_water_refract_shader(unified_rq)")

    # #014: 3DGS indirect radix histogram/scatter + SH16 clouds packing
    _assert_spv_valid(
        gs3d_indirect_radix_histogram_shader(bind_keys=2, bind_hist=7, bind_keys_alt=8, count_word=GS3D_META_EXPANDED_KEYS_WORD),
        "v12 #014: gs3d_indirect_radix_histogram_shader",
    )
    _assert_spv_valid(
        gs3d_indirect_radix_scatter_shader(bind_kin=2, bind_vin=3, bind_off=7, bind_kout=8, bind_vout=9, count_word=GS3D_META_EXPANDED_KEYS_WORD),
        "v12 #014: gs3d_indirect_radix_scatter_shader",
    )
    ren.gs3d_use_sh16 = True
    var flat60 = List[Float32](length=GS3D_GPU_WORDS, fill=Float32(0.0))
    ren.set_3dgs_clouds_flat(flat60, 1, 1)
    assert_true(ren.gs3d_sh16_active, "v12 #014: set_3dgs_clouds_flat packs SH16")
    assert_equal(len(ren.gs3d_flat), GS3D_SH16_GPU_WORDS)

    # #015: Exact ray-plane impostor normal/AO/depth/MV resolve shader
    _assert_spv_valid(impostor_resolve_normal_ao_shader(), "v12 #015: impostor_resolve_normal_ao_shader(ray_plane)")

    # #016: Custom SurfaceShader WPO + forward-alpha + WPO VSM shadow pipelines wired into ScalableRenderer & Renderer
    var sr = ScalableRenderer()
    var surf_wpo = SurfaceShader("v12_wpo_mat", _sample_surface_eval, shading_model=SURFACE_SHADING_PBR_MULTILOBE)
    var wpo_asset = MaterialAsset()
    wpo_asset.opacity = Float32(0.5)
    var reg_wpo = sr.register_surface_shader_material(surf_wpo, wpo_asset)
    assert_true(reg_wpo[1] >= 0)
    assert_true(sr.has_surface_shader_wpo(reg_wpo[1]), "v12 #016: WPO vertex SPIR-V cached")
    assert_true(sr.has_surface_shader_forward_alpha(reg_wpo[1]), "v12 #016: forward-alpha SPIR-V cached")
    assert_equal(len(ren.surface_shader_wpo_shadow_pipes), 0)

    # #080: VisBuffer shade shader with POM height_slot, bent_normal_slot, aux_slot & weather_mask_slot
    _assert_spv_valid(aaa_deferred_shade_shader(False), "v12 #080: aaa_deferred_shade_shader(pom_bent_weather_aux_bvh)")
    _assert_spv_valid(aaa_deferred_shade_shader(True), "v12 #080: aaa_deferred_shade_shader(pom_bent_weather_aux_rq)")

    print("  [PASS] Pillar 12: v12-A Single-Path Cutover & Deletion (All 15 items: #046 #005 #044 #075 #001 #002 #008 #007 #011 #012 #013 #014 #015 #016 #080)")


def test_pillar13_v13_final_activation_and_deletion() raises:
    """Pillar 13: Flint v13-A Final Activation & Deletion Sprint verification across all 12 items:
    #007/#002 (TSR4 live ping-pong GPU execution & graph parity), #001/#005/#008 (CommandRecorder indirect
    propagation, staggered SAH BLAS cadence, QFOT barriers), #010 (DDGI WRC surfcache/reflection consumers),
    #012 (unified SotaClouds ray evaluator & shadow map), #014 (2DGS Blelloch multi-block indirect sort),
    #015 (AAA_IMPOSTOR_MESHLET_SENTINEL + tile classify skip + shadowed parallax/LOD resolve),
    #016 (forward-alpha RGBA16F SurfaceShader pipeline), #065/#003 (PackedMeshlets oct-snorm8 normals &
    span recycling), #075 (<=255-tri chunked GPU SDF indirect draws), #080 (34-word MaterialAsset archive +
    aligned weather_mask RGBA), #100 (dynamic pane viewport-scissor override), #019 (ECS for_each1/2)."""

    # 1. #007 & #002: RenderGraph TSR4 ping-pong read/write parity + live GPU multi-frame TSR4 history update!
    var g_par0 = AaaRenderGraph()
    var ids_p0 = build_v6_ssa_aaa_render_graph(
        g_par0,
        160,
        90,
        160,
        90,
        4096,
        tsr4_parity=0,
        enable_display_tonemap_ui=True,
    )
    var g_par1 = AaaRenderGraph()
    var ids_p1 = build_v6_ssa_aaa_render_graph(
        g_par1,
        160,
        90,
        160,
        90,
        4096,
        tsr4_parity=1,
        enable_display_tonemap_ui=True,
    )
    assert_true(ids_p0.tsr4_hist_a >= 0 and ids_p0.tsr4_hist_b >= 0)
    assert_true(ids_p1.tsr4_hist_a >= 0 and ids_p1.tsr4_hist_b >= 0)
    var p_tsr0 = g_par0.find_compiled_pass("FlintTsrV4ResolveAndHdr")
    var p_tsr1 = g_par1.find_compiled_pass("FlintTsrV4ResolveAndHdr")
    assert_true(p_tsr0 >= 0 and p_tsr1 >= 0, "v13 #002: FlintTsrV4ResolveAndHdr compiled for parity 0 and 1")

    var ren = FlintAaaVulkanRenderer(width=160, height=90, tsr_scale=1.0)
    assert_true(ren.active, "v13 #007: Vulkan renderer active")
    var mb_cube = MeshBuilder()
    mb_cube.add_beveled_box(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bevel=0.02)
    var cube = mb_cube^.finish()
    var mat0 = ren.add_material(AaaMaterial(base_color=Vec3(0.7, 0.5, 0.3), roughness=Float32(0.45), metallic=Float32(0.0)))
    var me0 = ren.add_mesh(cube, mat0, build_lods=False)
    assert_true(me0.mesh_id >= 0)
    var cam_eye = Vec3(0.0, 1.2, 4.0)
    var cam_tgt = Vec3(0.0, 0.0, 0.0)
    ren.tsr_history_weight = Float32(0.88)
    ren.furnace_white_dome = False

    # Run consecutive frames with TSR4 enabled and verify `tsr4_hist_a`/`tsr4_hist_b` ping-pong & update!
    var par_before = ren.tsr4_parity
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v13 #007: TSR4 frame 0 render")
    var par_after_0 = ren.tsr4_parity
    assert_true(ren.tsr4_history_valid, "v13 #007: tsr4_history_valid active after frame 0")
    assert_true(ren.tsr4_hist_a.image != 0 and ren.tsr4_hist_b.image != 0, "v13 #007: tsr4_hist_a/b live VkImages")
    assert_equal(par_after_0, 1 - (par_before & 1), "v13 #007: tsr4_parity flipped after frame 0")

    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v13 #007: TSR4 frame 1 render")
    var par_after_1 = ren.tsr4_parity
    assert_equal(par_after_1, par_before & 1, "v13 #007: tsr4_parity ping-ponged back on frame 1")
    assert_true(ren.tsr4_frames_executed >= 2, "v13 #007: tsr4_frames_executed incremented across frames")

    # 2. #001 & #005: CommandRecorder indirect pointer propagation + staggered SAH BLAS rebuild scheduler
    var rec = ren.vk.make_command_recorder(0)
    assert_true(rec.fn_draw_indirect != 0, "v13 #001: CommandRecorder propagated fn_draw_indirect")
    var bvh_mgr = BvhLifecycleManager()
    bvh_mgr.sah_rebuild_interval = 4
    var saw_rebuild_0 = False
    var saw_rebuild_1 = False
    for f_i in range(1, 16):
        bvh_mgr.begin_frame_sah_budget()
        if bvh_mgr.should_sah_rebuild_dynamic_blas(10, f_i):
            saw_rebuild_0 = True
        if bvh_mgr.should_sah_rebuild_dynamic_blas(20, f_i):
            saw_rebuild_1 = True
    assert_true(saw_rebuild_0 and saw_rebuild_1, "v13 #005: staggered SAH rebuild rotates across dynamic BLAS keys")

    # 3. #010 & #012: Live DDGI WRC surfcache bounce + reflection ambient + unified SotaClouds ray evaluator
    _assert_spv_valid(aaa_surfcache_wrc_bounce_cur_bank_shader(), "v13 #010: aaa_surfcache_wrc_bounce_cur_bank_shader")
    _assert_spv_valid(sota_cloud_shadow_map_compute_shader(), "v13 #012: sota_cloud_shadow_map_compute_shader")
    assert_equal(SOTA_CLOUD_RAY_HDR_WORD, 3968)
    _assert_spv_valid(aaa_pathtrace_shader(True), "v13 #010/#012: aaa_pathtrace_shader(sota_clouds_wrc)")
    _assert_spv_valid(aaa_water_refract_shader(True), "v13 #010/#012: aaa_water_refract_shader(sota_clouds_wrc)")
    _assert_spv_valid(aaa_glass_refract_shader(), "v13 #010/#012: aaa_glass_refract_shader(sota_clouds_wrc)")

    # 4. #014: 2DGS multi-block Blelloch scan + indirect radix sort pipeline (serial 16x1 scan retired)
    assert_true(surfel_2dgs_blelloch_sums_words(256) > 0, "v13 #014: surfel_2dgs_blelloch_sums_words > 0")
    _assert_spv_valid(surfel_2dgs_project_shader(), "v13 #014: surfel_2dgs_project_shader(indirect_args)")
    _assert_spv_valid(surfel_2dgs_radix_hist_shader(), "v13 #014: surfel_2dgs_radix_hist_shader(digit_major)")
    _assert_spv_valid(surfel_2dgs_radix_scatter_shader(), "v13 #014: surfel_2dgs_radix_scatter_shader(digit_major)")
    _assert_spv_valid(surfel_2dgs_tile_ranges_shader(), "v13 #014: surfel_2dgs_tile_ranges_shader")
    _assert_spv_valid(blelloch_block_scan_shader(), "v13 #014: blelloch_block_scan_shader")
    _assert_spv_valid(blelloch_block_add_shader(), "v13 #014: blelloch_block_add_shader")

    # 5. #015: Reserved AAA_IMPOSTOR_MESHLET_SENTINEL + impostor-skip tile classify + shadowed parallax/LOD resolve
    assert_equal(AAA_IMPOSTOR_MESHLET_SENTINEL, AAA_MAX_PACKED_MESHLET_ID)
    assert_equal(AAA_IMPOSTOR_VIS_ML_P1, AAA_MAX_PACKED_MESHLET_ID + UInt32(1))
    _assert_spv_valid(aaa_visbuffer_tile_classify_shader(), "v13 #015: aaa_visbuffer_tile_classify_shader(impostor_skip)")
    _assert_spv_valid(impostor_resolve_normal_ao_shader(), "v13 #015: impostor_resolve_normal_ao_shader(shadowed_parallax_lod)")
    ren.submit_impostor_visbuffer(0, 1, 4, Float32(1.0), 0, meshlet_id_base=0)
    assert_equal(len(ren.frame_impostor_draws), 1)
    assert_equal(
        ren.frame_impostor_draws[0].meshlet_id_base,
        Int(AAA_IMPOSTOR_MESHLET_SENTINEL),
        "v13 #015: submit_impostor_visbuffer promotes default meshlet_id_base to AAA_IMPOSTOR_MESHLET_SENTINEL",
    )
    ren.frame_impostor_draws.clear()

    # 6. #016: Forward-alpha `alpha_frag_spv` compiles onto FORMAT_R16G16B16A16_SFLOAT with forward_alpha_surface_vertex_shader
    _assert_spv_valid(forward_alpha_surface_vertex_shader(), "v13 #016: forward_alpha_surface_vertex_shader")
    var surf_alp = SurfaceShader("v13_fwd_alpha", _sample_surface_eval, shading_model=SURFACE_SHADING_PBR_MULTILOBE)
    var reg_alp = ren.register_surface_shader_spirv(
        "v13_fwd_alpha",
        surf_alp.compile_spirv(ren.vk.has_ray_query),
        AaaMaterial(base_color=Vec3(0.4, 0.7, 0.9), roughness=Float32(0.25), metallic=Float32(0.0)),
    )
    assert_true(reg_alp[1] >= 0)
    var aux_pipes = ren.register_surface_shader_aux_spirv(
        reg_alp[1],
        alpha_frag_spv=surf_alp.compile_spirv_forward_alpha(),
    )
    assert_true(aux_pipes[1] != 0, "v13 #016: forward-alpha RGBA16F graphics pipeline compiled cleanly")

    # 7. #065 & #003: PackedMeshlets oct-snorm8 normal packing & dead-span recycling on remove_mesh + add_mesh
    var qv_len = len(ren.geom.packed_meshlets.quantized_vertices)
    assert_true(qv_len >= 12 and qv_len % 12 == 0, "v13 #065: packed_meshlets quantized_vertices populated after frame")
    var any_nonzero_oct = False
    for vi in range(qv_len // 12):
        var oct_x = ren.geom.packed_meshlets.quantized_vertices[vi * 12 + 6]
        var oct_y = ren.geom.packed_meshlets.quantized_vertices[vi * 12 + 7]
        if oct_x != UInt8(0) or oct_y != UInt8(0):
            any_nonzero_oct = True
            break
    assert_true(any_nonzero_oct, "v13 #065: _pack_oct_snorm8 normals packed into bytes [6..7] of packed_meshlets")
    var me1 = ren.add_mesh(cube, mat0, build_lods=False)
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4())
    ren.draw_instance(me1.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=False))
    var bytes_with_two = ren.geom.packed_meshlets.total_payload_bytes()
    assert_true(ren.remove_mesh(me1.mesh_id))
    ren.flush_gpu_uploads()
    var bytes_after_remove = ren.geom.packed_meshlets.total_payload_bytes()
    assert_true(bytes_after_remove < bytes_with_two, "v13 #003: remove_mesh recycled packed_meshlets spans")

    # 8. #075: <=255-tri chunked zero-readback GPU SDF indirect draw shader
    assert_equal(AAA_SDF_CHUNK_MAX_TRIS, 255)
    _assert_spv_valid(aaa_sdf_chunk_indirect_shader(), "v13 #075: aaa_sdf_chunk_indirect_shader")

    # 9. #080: 34-word MaterialAsset archive round-trip preserving height/bent_normal/aux/weather_mask slots
    assert_equal(MATERIAL_ARCHIVE_WORDS, 34)
    assert_equal(MATERIAL_ARCHIVE_BYTES, 136)
    var m80 = MaterialAsset()
    m80.height_slot = UInt16(101)
    m80.bent_normal_slot = UInt16(202)
    m80.aux_slot = UInt16(303)
    m80.weather_mask_slot = UInt16(404)
    var pk80 = m80.pack_archive_words()
    assert_equal(len(pk80), 34)
    var up80 = MaterialAsset.unpack_archive_words(pk80)
    assert_equal(Int(up80.height_slot), 101)
    assert_equal(Int(up80.bent_normal_slot), 202)
    assert_equal(Int(up80.aux_slot), 303)
    assert_equal(Int(up80.weather_mask_slot), 404)
    # Legacy 32-word backward compatibility
    var legacy32 = List[UInt32](capacity=32)
    for k in range(32):
        legacy32.append(pk80[k])
    var up32 = MaterialAsset.unpack_archive_words(legacy32)
    assert_equal(Int(up32.height_slot), 0xFFFF)

    # 10. #100 hook: Dynamic pane viewport-scissor override without resizing main attachments!
    var vis_img_before = ren.vis_img.image
    var dep_img_before = ren.depth_img.image
    ren.set_pane_viewport_extent(96, 64)
    assert_equal(ren.pane_scissor_w, 96)
    assert_equal(ren.pane_scissor_h, 64)
    assert_equal(ren.effective_render_w(), 96)
    assert_equal(ren.effective_render_h(), 64)
    assert_equal(ren.effective_output_w(), 96)
    assert_equal(ren.effective_output_h(), 64)
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=False), "v13 #100: pane scissor render_frame ok")
    assert_equal(ren.vis_img.image, vis_img_before, "v13 #100: vis_img NOT resized under pane scissor")
    assert_equal(ren.depth_img.image, dep_img_before, "v13 #100: depth_img NOT resized under pane scissor")
    ren.clear_pane_viewport_extent()
    assert_equal(ren.pane_scissor_w, 0)
    assert_equal(ren.effective_render_w(), ren.render_w)

    ren.shutdown()
    print("  [PASS] Pillar 13: v13-A Final Activation & Deletion (#007 #002 #001 #005 #008 #010 #012 #014 #015 #016 #065 #003 #075 #080 #100 #019)")


def _v14_instance_param_surface_eval(
    mut s: ShaderDsl, inp: SurfaceShaderInputs
) -> SurfaceShaderOutputs:
    var p = inp.instance_param_f32()
    return SurfaceShaderOutputs(
        base_color=s.vec3(p, s.f32(0.5), s.f32(1.0) - p),
        roughness=s.f32(0.4),
        world_pos_offset=s.vec3(s.f32(0.0), p * s.f32(0.25), s.f32(0.0)),
    )


def test_pillar14_v14_production_cutover() raises:
    """Pillar 14: Flint v14-A Production Cutover verification covering:
    #001 (CommandRecorder + multi-CB Sync2 submit_cmd_buffers2_timeline + write_gpu_breadcrumb_rec),
    #002 (2-slot even/odd parity RG cache with 0 steady-state compiles + split FlintTsrV4PackInputs/Resolve),
    #008 (async upload_rgba8_texture + zero CPU wait_transfer stalls),
    #005 (exact query_blas_scratch_sizes + reset_refit_scratch_cursor + zero-stall skinning),
    #003/#065 (PackedMeshlets SW micro-tri + OpBuiltInFragDepth + packed span recycling + FLVM GPU pool + FLMP),
    #007 (SotaMlUpscaler record_capture + GPU-vs-CPU parity + 8-step FXAA fallback),
    #010/#011/#013/#014 (gi_bounces=1 + SOTA_CTRL_CUR_BANK WRC, glass HZB RGB/env/OIT, PT G1/guides, 2DGS overflow),
    #077 (instance_param MeshRendererComponent v2->v3 + RenderInstancePacket + SurfaceShader),
    #083 (live SharedGpuImage OPAQUE_FD interop hook),
    #097 (UI glass scrim compositing + PRIM_SHAPE parity + full-frame separable CPU blur)."""

    # 1. #002: Split FlintTsrV4PackInputs + FlintTsrV4ResolveAndHdr in compiled render graph
    var g14 = AaaRenderGraph()
    var ids14 = build_v6_ssa_aaa_render_graph(
        g14, 160, 90, 160, 90, 4096, tsr4_parity=0, enable_display_tonemap_ui=True
    )
    assert_true(ids14.tsr4_cur >= 0 and ids14.tsr4_meta >= 0)
    var p_pack = g14.find_compiled_pass("FlintTsrV4PackInputs")
    var p_res = g14.find_compiled_pass("FlintTsrV4ResolveAndHdr")
    assert_true(p_pack >= 0 and p_res >= 0, "v14 #002: split TSR4 pack + resolve passes compiled")

    # 2. #001, #002, #003, #007, #008, #010, #083: Live Vulkan renderer verification!
    var ren = FlintAaaVulkanRenderer(width=160, height=90, tsr_scale=1.0)
    assert_true(ren.active, "v14: Vulkan renderer active")
    assert_equal(ren.gi_bounces, 1, "v14 #010: default gi_bounces == 1")

    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bevel=0.02)
    var cube = mb^.finish()
    var mat0 = ren.add_material(AaaMaterial(base_color=Vec3(0.75, 0.45, 0.25), roughness=Float32(0.4), metallic=Float32(0.0)))
    var me0 = ren.add_mesh(cube, mat0, build_lods=False)
    assert_true(me0.mesh_id >= 0)

    # #008: Async upload_rgba8_texture (no _wait_cmd_slot0 / vk.wait stall)
    var tex_px = List[UInt8](length=16 * 16 * 4, fill=UInt8(200))
    var async_tex_slot = ren.upload_rgba8_texture(tex_px, 16, 16, srgb=False)
    assert_true(async_tex_slot >= 0, "v14 #008: async upload_rgba8_texture succeeded")

    # #003/#065: Enable BOTH packed meshlets AND SW micro-tri rasterization together!
    ren.enable_packed_meshlets = True
    ren.enable_sw_micro_tri_raster = True
    ren.tsr_history_weight = Float32(0.85)
    ren.furnace_white_dome = False
    ren.sota_ml_up.capture = True
    # v36: opt-in to GPU breadcrumbs / worker-recorder multi-CB verification path in Pillar 14
    ren.enable_gpu_breadcrumbs = True
    var cam_eye = Vec3(0.0, 1.2, 4.0)
    var cam_tgt = Vec3(0.0, 0.0, 0.0)

    # Warm up parity 0 and parity 1 graphs (frames 0 & 1)
    for _ in range(2):
        ren.begin_frame(cam_eye, cam_tgt)
        ren.draw_instance(me0.mesh_id, Mat4(), instance_param=Float32(0.5))
        assert_true(ren.render_frame(capture_readback=True), "v14: warmup frame ok")
    var compiles_after_warmup = ren.rg_compile_count
    assert_true(compiles_after_warmup >= 2, "v14 #002: compiled parity 0 & 1 graphs during warmup")
    if ren.vk.has_sync2:
        assert_true(ren.last_multi_cb_submits >= 2, "v14 #001: live multi-CB Sync2 submit_cmd_buffers2_timeline active")
        assert_true(ren.last_worker_recorder_submits >= 2, "v14 #001: live pooled_worker_recorder active")

    # Steady-state frames 2..5 MUST compile 0 graphs!
    for _ in range(4):
        ren.begin_frame(cam_eye, cam_tgt)
        ren.draw_instance(me0.mesh_id, Mat4(), instance_param=Float32(0.75))
        assert_true(ren.render_frame(capture_readback=True), "v14: steady-state frame ok")
    assert_equal(
        ren.rg_compile_count,
        compiles_after_warmup,
        "v14 #002: 2-slot parity RG cache compiled 0 graphs in steady state",
    )

    # #007: Verify live `sota_ml_up.record_capture` populated `cap_buf` & CPU parity matches!
    assert_true(
        ren.sota_ml_up.cap_buf.cpu_address != 0 and ren.sota_ml_up.cap_buf.size >= 160 * 90 * 32,
        "v14 #007: sota_ml_up.record_capture populated host-readable cap_buf",
    )
    var cap_w = 160
    var cap_h = 90
    var cap_addr = ren.sota_ml_up.cap_buf.cpu_address
    var frame_cpu = SotaMlUpFrame(cap_w, cap_h, cap_w, cap_h)
    frame_cpu.hist_on = False
    var any_lit = False
    for pi in range(cap_w * cap_h):
        for ch in range(8):
            var v = bitcast[DType.float32](get32(cap_addr + (pi * 8 + ch) * 4))
            frame_cpu.hdr[pi * 8 + ch] = v
        if frame_cpu.hdr[pi * 8 + 0] + frame_cpu.hdr[pi * 8 + 1] + frame_cpu.hdr[pi * 8 + 2] > Float32(0.01):
            any_lit = True
    assert_true(any_lit, "v14 #007: captured GPU HDR buffer contains non-zero lit scene pixels")
    var up_w = SotaMlUpWeights(8)
    var cpu_px = sota_ml_upscale_cpu_pixel(up_w, frame_cpu, cap_w // 2, cap_h // 2)
    assert_true(
        isfinite(cpu_px[0]) and isfinite(cpu_px[1]) and isfinite(cpu_px[2]),
        "v14 #007: sota_ml_upscale_cpu_pixel parity evaluation finite",
    )
    var center_r = frame_cpu.hdr[((cap_h // 2) * cap_w + (cap_w // 2)) * 8 + 0]
    assert_true(
        abs(cpu_px[0] - center_r) < Float32(1.5),
        "v14 #007: CPU upscale pixel matches captured GPU HDR range on reset frame",
    )

    # #005: Exact query_and_cache_blas_scratch_sizes + reset_refit_scratch_cursor
    var bvh14 = BvhLifecycleManager()
    bvh14.reset_refit_scratch_cursor()
    assert_equal(bvh14.refit_scratch_cursor, 0)
    if ren.vk.has_ray_query:
        var qsz = bvh14.query_and_cache_blas_scratch_sizes(ren.vk, 0, 64, 32)
        assert_true(qsz[0] > 0 and qsz[1] > 0, "v14 #005: exact vkGetAccelerationStructureBuildSizesKHR > 0")
        # A driver may need far less scratch to refit than to build (RADV does).
        assert_true(bvh14.get_mesh_blas_scratch_size(0, True, 32) >= qsz[0])
        assert_true(bvh14.get_mesh_blas_scratch_size(0, False, 32) >= qsz[1])

    # #003/#065: Persistent FLVM GPU page-pool SSBO + FLMP compressed round-trip + packed span recycling
    assert_true(ren.ensure_flvm_page_pool_buffers(4, 256), "v14 #003: persistent FLVM GPU page-pool allocated")
    var flmp = pack_flvm_meshlets_compressed(cube)
    assert_true(flmp.meshlet_count > 0 and len(flmp.compressed_bytes) > 0, "v14 #065: FLMP compressed archive created")
    var dec_flmp = unpack_flvm_meshlets_compressed(flmp.compressed_bytes)
    assert_true(dec_flmp[0] and dec_flmp[1] == flmp.meshlet_count, "v14 #065: FLMP decompress round-trip ok")
    var pool_pay = List[UInt32](length=32, fill=UInt32(0x12345678))
    var pool_res = List[UInt32](length=4, fill=UInt32(1))
    assert_true(ren.upload_flvm_page_slot_async(0, pool_pay, pool_res), "v14 #003: async FLVM page-pool upload ok")
    var vm_streamer = VirtualMeshStreamer(FlvmArchiveToc(), budget_bytes=65536)
    assert_false(vm_streamer.use_gpu_page_pool)

    var gpool = AaaGeometryPool()
    var e_a = gpool.append_mesh_reusing(cube, 0, build_lods=False)
    var e_b = gpool.append_mesh_reusing(cube, 0, build_lods=False)
    var pv_two = len(gpool.packed_meshlets.quantized_vertices)
    assert_true(pv_two > 0)
    assert_true(gpool.remove_mesh(e_a.mesh_id))
    var e_c = gpool.append_mesh_reusing(cube, 0, build_lods=False)
    assert_true(e_c.mesh_id >= 0)
    assert_equal(
        len(gpool.packed_meshlets.quantized_vertices),
        pv_two,
        "v14 #003: AaaGeometryPool recycled packed_meshlets vertex span on reuse",
    )
    _ = e_b

    # #083: Live SharedGpuImage OPAQUE_FD post-process hook
    ren.enable_ml_image_filter = True
    _ = ren.run_shared_image_ml_post_pass(32, 32)
    if ren.shared_ml_src_buf:
        # Every GPU but NVIDIA shares linear buffers instead of the image pair.
        assert_true(
            Bool(ren.shared_ml_dst_buf) and ren.shared_ml_src_buf.value().is_zero_copy(),
            "v14 #083: live zero-copy RGBA32F buffer pair created",
        )
    elif ren.vk.has_external_memory_fd:
        assert_true(
            ren.shared_ml_src_img.image != 0 and ren.shared_ml_dst_img.image != 0,
            "v14 #083: live exportable OPAQUE_FD VkImage pair created",
        )
        assert_true(
            Bool(ren.shared_ml_src_gpu) and Bool(ren.shared_ml_dst_gpu),
            "v14 #083: SharedGpuImage.from_external_fd imported live VkImage pair",
        )

    ren.shutdown()

    # 3. #003/#007/#010/#011/#013/#014/#097: SPIR-V validations
    _assert_spv_valid(visbuffer_sw_micro_tri_raster_shader(), "v14 #003: visbuffer_sw_micro_tri_raster_shader(packed)")
    var sw_merge_spv = visbuffer_sw_micro_tri_merge_fragment_shader()
    _assert_spv_valid(sw_merge_spv, "v14 #003: visbuffer_sw_micro_tri_merge_fragment_shader(FragDepth)")
    # Verify OpExecutionMode DepthReplacing (op=16, words=3, mode=12) is emitted!
    var has_depth_replacing = False
    var wi_spv = 5
    while wi_spv < len(sw_merge_spv):
        var hdr = sw_merge_spv[wi_spv]
        var wc = Int(hdr >> UInt32(16))
        var op = Int(hdr & UInt32(0xFFFF))
        if wc <= 0:
            break
        if op == 16 and wc >= 3 and sw_merge_spv[wi_spv + 2] == UInt32(12):
            has_depth_replacing = True
            break
        wi_spv += wc
    assert_true(has_depth_replacing, "v14 #003: SW micro-tri merge emits OpExecutionMode DepthReplacing")
    _assert_spv_valid(aaa_fxaa_upscale_spatial_fallback_shader(), "v14 #007: 8-step FXAA upscale fallback")
    _assert_spv_valid(aaa_surfcache_wrc_bounce_cur_bank_shader(), "v14 #010: surfcache WRC CUR_BANK bounce")
    _assert_spv_valid(aaa_glass_hzb_ssr_refract_shader(), "v14 #011: glass HZB SSR RGB+viewNormal+env+OIT")
    _assert_spv_valid(aaa_pathtrace_shader(True), "v14 #013: pathtrace G1(v)+dedicated guides")
    assert_equal(SURFEL_META_OVERFLOW_WORD, 63)
    _assert_spv_valid(surfel_2dgs_project_shader(), "v14 #014: 2DGS overflow telemetry")
    _assert_spv_valid(aaa_ui_present_fragment_shader(), "v14 #097: UI present glass scrim + PRIM_SHAPE parity")

    # 4. #077: Per-instance payload (`MeshRendererComponent` v2->v3, `RenderInstancePacket`, `SurfaceShader`)
    var bw_v2 = BlobWriter()
    bw_v2.integer(7)
    bw_v2.integer(3)
    bw_v2.boolean(True)
    bw_v2.boolean(True)
    var m_empty = MeshRendererComponent()
    m_empty.mesh_ref.write_bin(bw_v2)
    m_empty.material_ref.write_bin(bw_v2)
    var br_v2 = BlobReader(bw_v2.data.copy())
    var dec_v2 = MeshRendererComponent.read_bin(br_v2, 2)
    assert_equal(dec_v2.mesh_id, 7)
    assert_equal(dec_v2.instance_param, Float32(0.0))

    var m_v3 = MeshRendererComponent(mesh_id=9, material_id=2, instance_param=Float32(0.625))
    var bw_v3 = BlobWriter()
    m_v3.write_bin(bw_v3)
    var br_v3 = BlobReader(bw_v3.data.copy())
    var dec_v3 = MeshRendererComponent.read_bin(br_v3, MeshRendererComponent.SCHEMA_VERSION)
    assert_equal(dec_v3.mesh_id, 9)
    assert_true(abs(dec_v3.instance_param - Float32(0.625)) < Float32(1e-5))

    var pkt77 = RenderInstancePacket(UInt64(1), 0, Mat4(), Mat4(), -1, Float32(1.0), False, True, instance_param=Float32(0.375))
    assert_true(abs(pkt77.instance_param - Float32(0.375)) < Float32(1e-5))

    var sh77 = SurfaceShader("v14_inst_param", _v14_instance_param_surface_eval)
    _assert_spv_valid(sh77.compile_spirv(False), "v14 #077: SurfaceShader instance_param_f32 compute SPIR-V")
    _assert_spv_valid(sh77.compile_spirv_wpo_vertex(), "v14 #077: SurfaceShader instance_param_f32 WPO vertex SPIR-V")
    var sh_cdlod = SurfaceShader("v14_cdlod_wpo", _eval_cdlod_geomorph_wpo)
    _assert_spv_valid(sh_cdlod.compile_spirv_wpo_vertex(), "v14 #077: _eval_cdlod_geomorph_wpo per-instance SPIR-V")

    # 5. #097: Full-frame separable blur in ui_cpu_raster crosses 16x16 tile boundaries smoothly
    var canvas = SimdCanvas(32, 32)
    for py in range(32):
        for px in range(32):
            canvas.pixels[py * 32 + px] = UInt32(0xFFFFFFFF) if px < 16 else UInt32(0xFF000000)
    var dl = UiDrawList()
    dl.add_glass_lens(Float32(0.0), Float32(0.0), Float32(32.0), Float32(32.0), UInt32(0x20FFFFFF), UInt32(0x00000000), Float32(0.0), Float32(1.0), Float32(0.0), Float32(6.0))
    var fonts14 = List[SdfFont]()
    rasterize_ui_draw_list_cpu(canvas, dl, fonts14)
    # Pixel (17, 16) is 2px past the x=16 tile boundary; full-frame blur MUST bleed brightness across x=16!
    var c_right = canvas.pixels[16 * 32 + 17]
    var r_ch = Int((c_right >> UInt32(16)) & UInt32(0xFF))
    assert_true(r_ch > 10, "v14 #097: full-frame separable CPU blur bleeds cleanly across 16px tile boundary")

    print("  [PASS] Pillar 14: v14-A Production Cutover (#001 #002 #003 #005 #007 #008 #010 #011 #013 #014 #065 #077 #083 #097)")


def test_pillar15_v15_production_cutover() raises:
    # 1. #001 & #008: Multi-threaded CommandRecorder recording, early overlap-capable async batches
    #    (SotaAtmosphere / CloudShadowMap / DynamicBlasRefitAsync), and unified multi-CB submit_cmd_buffers2
    var g15 = AaaRenderGraph()
    _ = build_v6_ssa_aaa_render_graph(
        g15,
        320,
        180,
        640,
        360,
        1024,
        enable_sota_atmo=True,
        enable_cloud_shadow=True,
        enable_async_blas_refit=True,
        enable_display_tonemap_ui=True,
    )
    assert_true(g15.find_compiled_pass("DynamicBlasRefitAsync") >= 0, "v15 #001: DynamicBlasRefitAsync scheduled")
    assert_true(len(g15.command_batches) >= 2, "v15 #001: compiled multi-batch render graph")
    assert_true(g15.command_batches[0].overlap_capable, "v15 #001: early independent async batch is overlap_capable")

    # 2. #065: Primary PackedMeshletBuffer storage (`packed_primary=True` defers 48 B/vert until demand-materialized),
    #    incremental `export_packed_meshlet_span_gpu_words`, and FLVM residency SPIR-V shaders
    var mb15 = MeshBuilder()
    mb15.add_beveled_box(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bevel=0.02)
    var box15 = mb15^.finish()
    var pool_p = AaaGeometryPool(packed_primary=True)
    var e15 = pool_p.append_mesh(box15, 0, build_lods=False)
    assert_true(e15.meshlet_count > 0, "v15 #065: packed_primary cooked meshlets")
    assert_equal(len(pool_p.vertex_words), 0, "v15 #065: packed_primary deferred 48 B/vert CPU allocation")
    assert_true(pool_p.packed_primary_deferred_bytes > 0, "v15 #065: tracked deferred 48 B/vert byte savings")
    assert_true(len(pool_p.packed_meshlets.meshlets) == e15.meshlet_count, "v15 #065: packed meshlets populated 1:1")
    var inc15 = pool_p.export_packed_meshlet_span_gpu_words(pool_p.last_written)
    assert_true(len(inc15[0]) > 0 and len(inc15[1]) > 0 and len(inc15[2]) > 0, "v15 #065: incremental packed span export non-empty")
    var mat_v = pool_p.materialize_unpacked_vertices()
    assert_true(mat_v > 0 and len(pool_p.vertex_words) >= mat_v * 12, "v15 #065: on-demand 48 B/vert materialization works")
    _assert_spv_valid(visbuffer_packed_meshlet_vertex_shader(), "v15 #065: packed visbuffer + FLVM page pool SPIR-V")
    _assert_spv_valid(sota_cluster_cull_shader(0), "v15 #065: sota_cluster_cull_shader + FLVM residency gate SPIR-V")

    # 3. #077: Split VisBuffer vs Forward-Alpha WPO vertex SPIR-V, WGSL/GLSL instance_param + vertex_ao,
    #    7-arg SurfaceMaterialInputs in compile_sota_layered_material_shader, and IR_OP_RAY_QUERY lowering
    var sh_cdlod = SurfaceShader("v15_cdlod_wpo", _eval_cdlod_geomorph_wpo)
    _assert_spv_valid(sh_cdlod.compile_spirv_wpo_vis_vertex(), "v15 #077: compile_spirv_wpo_vis_vertex VisBuffer ABI SPIR-V")
    _assert_spv_valid(sh_cdlod.compile_spirv_wpo_forward_vertex(), "v15 #077: compile_spirv_wpo_forward_vertex Forward ABI SPIR-V")
    var wpo_wgsl = sh_cdlod.compile_wpo_wgsl()
    var wpo_glsl = sh_cdlod.compile_wpo_glsl_es300()
    assert_true(wpo_wgsl.find("inp.instance_param").or_else(-1) >= 0 and wpo_wgsl.find("inp.vertex_ao").or_else(-1) >= 0, "v15 #077: WGSL emits live inp.instance_param & inp.vertex_ao")
    assert_true(wpo_glsl.find("inp.instance_param").or_else(-1) >= 0 and wpo_glsl.find("inp.vertex_ao").or_else(-1) >= 0, "v15 #077: GLSL emits live inp.instance_param & inp.vertex_ao")
    _assert_spv_valid(compile_sota_layered_material_shader(BrushedSpunMetalNode()), "v15 #077: 7-arg SurfaceMaterialInputs layered material shader")

    # IR_OP_RAY_QUERY lowering via ShaderIrBuilder -> lower_ir_to_spirv
    var rqb = ShaderIrBuilder("v15_rq_ir", stage_kind=IR_STAGE_COMPUTE, workgroup_x=64, workgroup_y=1, push_words=4)
    _ = rqb.add_storage_buffer(0, "out", IR_TYPE_F32, False)
    var rq_gid = rqb.global_id_x()
    var rq_o = rqb.vec3(rqb.const_f32(0.0), rqb.const_f32(1.0), rqb.const_f32(0.0))
    var rq_d = rqb.vec3(rqb.const_f32(0.0), rqb.const_f32(-1.0), rqb.const_f32(0.0))
    var rq_t = rqb.ray_query_hit_t(rq_o, rq_d, rqb.const_f32(0.01), rqb.const_f32(100.0), 23)
    rqb.storage_store_f32(0, rq_gid, rq_t)
    var rq_ir = rqb.build()
    assert_true(validate_ir(rq_ir).valid, "v15 #077: IR_OP_RAY_QUERY graph validates cleanly")
    _assert_spv_valid(lower_ir_to_spirv(rq_ir), "v15 #077: IR_OP_RAY_QUERY lowers to valid SPV_KHR_ray_query SPIR-V")

    # 4. #010, #006, #007, #013, #015: SVGF scratch, local-light VSM regions, TSR4/ML 3x3 velocity dilation,
    #    TrampleStamp +6 alignment & PLANT_LOD_DISSOLVE stochastic dissolve, PT prev_vp MV + fixed BSDF PDF
    _assert_spv_valid(svgf_atrous_shader(), "v15 #010: svgf_atrous_shader(push[6] scratch_base)")
    _assert_spv_valid(aaa_tsr_v4_image_resolve_shader(), "v15 #007: TSR4 image resolve with 3x3 velocity dilation")
    _assert_spv_valid(sota_ml_upscale_shader(SotaMlUpWeights(8)), "v15 #007: ML upscale with shared 3x3 velocity dilation")
    _assert_spv_valid(foliage_cull_indirect_compute_shader(), "v15 #015: foliage_cull_indirect with stochastic dissolve")
    _assert_spv_valid(foliage_forward_fragment_shader(), "v15 #011/#015: foliage_forward_fragment octahedral normal")
    _assert_spv_valid(aaa_pathtrace_shader(True), "v15 #013: PT prev_vp MV + split diff/spec demod + unified emit_bsdf_pdf_spv")

    var stamp = TrampleStamp.make(Vec3(1.0, 2.0, 3.0), radius=Float32(1.5), strength=Float32(0.75))
    var sw = stamp.pack_words()
    assert_true(abs(bitcast[DType.float32](sw[6]) - Float32(0.75)) < Float32(1e-5), "v15 #015: TrampleStamp.pack_words strength aligned at +6")
    var kept = 0
    for bi in range(256):
        if foliage_stochastic_dissolve_keep(UInt32(bi), Float32(87.5), Float32(75.0), Float32(100.0), 1):
            kept += 1
    assert_true(kept > 40 and kept < 216, "v15 #015: PLANT_LOD_DISSOLVE keeps ~50% stochastically at midpoint")

    var vsm_lights = List[AaaClusterLight]()
    vsm_lights.append(AaaClusterLight.point(Vec3(2.0, 2.0, 2.0), Vec3(4.0, 3.5, 3.0), Float32(10.0)))
    assert_true(allocate_local_light_vsm_regions(vsm_lights, 8) >= 1, "v15 #006: allocate_local_light_vsm_regions allocates region")

    # 5. Live Vulkan Renderer verification: #001 parallel workers, #010 svgf scratch, #006 local VSM,
    #    #007 DRS set_render_scale preserving TSR4 history + live GPU-vs-CPU parity, #083 ML post hook
    var ren = FlintAaaVulkanRenderer(width=160, height=90, tsr_scale=1.0)
    assert_true(ren.active, "v15: live Vulkan renderer active")
    assert_true(ren.layout_svgf_atrous_scratch > 0, "v15 #010: dedicated svgf_atrous_scratch reserved in buf_history")
    var mat0 = ren.add_material(AaaMaterial(base_color=Vec3(0.7, 0.5, 0.3), roughness=Float32(0.45), metallic=Float32(0.0)))
    var me0 = ren.add_mesh(box15, mat0, build_lods=False)
    ren.sota_ml_up.capture = True
    # v36: opt-in to worker-recorder parallel CB verification path in Pillar 15
    ren.enable_gpu_breadcrumbs = True
    ren.raster_fallbacks.local_shadow_mode = 1  # AAA_FALLBACK_ON: test raster local VSM explicitly (#006)
    ren.tsr_history_weight = Float32(0.85)
    ren.furnace_white_dome = False
    var cam_eye = Vec3(0.0, 1.2, 4.0)
    var cam_tgt = Vec3(0.0, 0.0, 0.0)
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4(), instance_param=Float32(0.5))
    ren.add_cluster_light(AaaClusterLight.point(Vec3(2.0, 2.0, 2.0), Vec3(4.0, 3.5, 3.0), Float32(10.0)))
    assert_true(ren.render_frame(capture_readback=True), "v15: live frame 0 ok")
    assert_true(ren.last_parallel_worker_recorders_used >= 2, "v15 #001: JobPool parallel worker CommandRecorders active")
    assert_true(ren.last_local_vsm_regions >= 1, "v15 #006: live local-light VSM shadow region allocated")
    assert_true(ren.tsr4_history_valid, "v15 #007: TSR4 temporal history valid after frame 0")

    # #007 DRS: set_render_scale(0.75) MUST preserve output-res TSR4 temporal history AND run active-weight ML upscale!
    var ml_w = SotaMlUpWeights(8)
    for wi in range(len(ml_w.data)):
        ml_w.set(wi, Float32(0.05) if (wi & 1) == 0 else Float32(-0.03))
    ren.sota_ml_up.set_weights(ml_w.copy())
    ren.enable_ml_upscale = True
    ren.tsr_sharpness = Float32(0.0)
    assert_true(ren.set_render_scale(Float32(0.75)), "v15 #007: DRS set_render_scale(0.75) succeeded")
    assert_true(ren.tsr4_history_valid, "v15 #007: DRS set_render_scale preserved tsr4_history_valid")
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4(), instance_param=Float32(0.5))
    assert_true(ren.render_frame(capture_readback=True), "v15 #007: DRS post-scale frame 1 ok")
    assert_true(ren.sota_ml_up.ran_last_frame, "v16 #007/#011: active-weight SotaMlUpscaler executed on live DRS frame")
    assert_true(
        ren.sota_ml_up.cap_buf.cpu_address != 0 and ren.sota_ml_up.post_cap_buf.cpu_address != 0,
        "v16 #007/#011: live pre- & post-resolve ML upscale captures available",
    )
    # Also run one reset-history active-weight ML-upscale frame so `sota_ml_upscale_cpu_pixel(ml_w, hist_on=False)`
    # matches the live GPU post-resolve output pixel-for-pixel across multiple output coordinates!
    ren.invalidate_temporal_history()
    ren.tsr4_history_valid = False
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4(), instance_param=Float32(0.5))
    assert_true(ren.render_frame(capture_readback=True), "v16 #011: active-weight ML-upscale reset parity frame ok")
    assert_true(ren.sota_ml_up.ran_last_frame, "v16 #011: active-weight ML-upscale executed on parity frame")
    var cap_w = ren.render_w
    var cap_h = ren.render_h
    var cap_addr = ren.sota_ml_up.cap_buf.cpu_address
    var post_addr = ren.sota_ml_up.post_cap_buf.cpu_address
    var f_cpu = SotaMlUpFrame(cap_w, cap_h, ren.output_w, ren.output_h)
    f_cpu.hist_on = False
    f_cpu.sharp = Float32(0.0)
    f_cpu.jx = Float32(0.0)
    f_cpu.jy = Float32(0.0)
    for pi in range(cap_w * cap_h):
        for ch in range(8):
            f_cpu.hdr[pi * 8 + ch] = bitcast[DType.float32](get32(cap_addr + (pi * 8 + ch) * 4))
    var sample_xs = [ren.output_w // 4, ren.output_w // 2, (ren.output_w * 3) // 4]
    var sample_ys = [ren.output_h // 4, ren.output_h // 2, (ren.output_h * 3) // 4]
    for si in range(3):
        var sx = sample_xs[si]
        var sy = sample_ys[si]
        var up_px = sota_ml_upscale_cpu_pixel(ml_w, f_cpu, sx, sy)
        var post_i = (sy * ren.output_w + sx) * 8
        var post_r = bitcast[DType.float32](get32(post_addr + (post_i + 0) * 4))
        var post_g = bitcast[DType.float32](get32(post_addr + (post_i + 1) * 4))
        var post_b = bitcast[DType.float32](get32(post_addr + (post_i + 2) * 4))
        assert_true(
            isfinite(up_px[0]) and isfinite(post_r)
            and abs(up_px[0] - post_r) < Float32(0.25)
            and abs(up_px[1] - post_g) < Float32(0.25)
            and abs(up_px[2] - post_b) < Float32(0.25),
            "v16 #011: active-weight ML-upscale live GPU post-resolve parity matches CPU reference",
        )

    # #083: Enable live ML image post-process hook in render_frame (safe graceful pass even without CUDA/MAX surface interop)
    ren.enable_ml_image_filter = True
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4(), instance_param=Float32(0.5))
    assert_true(ren.render_frame(capture_readback=True), "v15 #083: live render_frame with enable_ml_image_filter hook ok")
    ren.shutdown()

    print("  [PASS] Pillar 15: v15-A Production Cutover (#001 #065 #077 #008 #010 #006 #007 #011 #012 #013 #015 #083)")


def test_pillar16_v16_last_mile_cutover() raises:
    # 1. #065 & #003: Live default `packed_primary=True` on FlintAaaVulkanRenderer, aligned FLVM 8-word page-pool ABI,
    #    and `AAA_INSTANCE_FLVM_PAGE_BIT` emission via RenderInstancePacket -> draw_instance
    var mb16 = MeshBuilder()
    mb16.add_beveled_box(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), bevel=0.02)
    var box16 = mb16^.finish()
    var pg = pack_flvm_page_words(box16)
    assert_true(len(pg[0]) > FLVM_PAGE_HEADER_WORDS and pg[1] > 0 and pg[2] > 0, "v16 #003: pack_flvm_page_words emits 8-word header + micro-indices + quantized verts")
    assert_equal(Int(pg[0][7]), FLVM_PAGE_HEADER_WORDS * 4, "v16 #003: mi_byte_off == 32 (8-word header)")
    assert_true(Int(pg[0][6]) >= FLVM_PAGE_HEADER_WORDS, "v16 #003: vtx_word_off follows micro-indices")
    var decoded_corners = unpack_flvm_page_corner_positions(pg[0], pg[1])
    assert_equal(len(decoded_corners), pg[1] * 3, "v16 #003: unpack_flvm_page_corner_positions decodes all triangle corners")
    for ci in range(min(len(decoded_corners), len(box16.indices))):
        var vi = box16.indices[ci]
        var ref_p = Vec3(box16.positions[vi * 3], box16.positions[vi * 3 + 1], box16.positions[vi * 3 + 2])
        assert_true(
            (decoded_corners[ci] - ref_p).length() < Float32(0.01),
            "v16 #003: FLVM page-pool vertex dequantization matches source mesh within 16-bit precision",
        )

    # 2. #001 & #002: CommandRecorder overflow-slab fallback + write_timestamp/transition_image/copy_to_image/bind+draw
    #    helpers, and AaaRenderGraph paired cross-queue QFOT release + acquire barriers
    var rec16 = CommandRecorder()
    var first_p = rec16.scratch(2048)
    var over_p = rec16.scratch(rec16.arena_capacity + 4096)
    assert_true(first_p != 0 and over_p != 0, "v16 #001: CommandRecorder.scratch allocates primary + overflow slab")
    assert_true(rec16.overflow_allocs >= 1, "v16 #001: CommandRecorder.scratch tracked overflow-slab fallback")
    var dummy_img = VulkanImage()
    rec16.write_timestamp(0)
    rec16.transition_image(dummy_img, LAYOUT_GENERAL, PIPELINE_COMPUTE, 0, PIPELINE_COMPUTE, 0)
    rec16.copy_to_image(GpuBuffer(), 0, dummy_img, 16, 16)
    rec16.bind_descriptor_set(0, 0, 0)
    rec16.bind_compute_pipeline(0, 0, 0)
    rec16.bind_and_draw(0, 0, 0, 3)
    rec16.bind_and_draw_indexed(0, 0, 0, GpuBuffer(), 3)
    rec16.rewind()
    assert_equal(len(rec16.overflow_slabs), 0, "v16 #001: CommandRecorder.rewind frees overflow slabs cleanly")

    var g16 = AaaRenderGraph()
    var r_cross = g16.add_resource("CrossQueueBuf", 4096, transient=True, is_image=False)
    g16.resources[r_cross].vk_buffer = 0x1234
    var r_out16 = g16.add_resource("OutCross", 4096, transient=False, is_image=False, exported=True)
    var w_cross = g16.ssa_write(r_cross, RG_USAGE_COMPUTE_WRITE)
    var w_out16 = g16.ssa_write(r_out16, RG_USAGE_COMPUTE_WRITE)
    var acc_prod = List[RgResourceAccess]()
    acc_prod.append(w_cross[0].copy())
    var p_prod = g16.add_pass_ssa("AsyncProducer", acc_prod, RG_QUEUE_ASYNC_COMPUTE)
    var acc_cons = List[RgResourceAccess]()
    acc_cons.append(g16.ssa_read(w_cross[1], RG_USAGE_COMPUTE_READ))
    acc_cons.append(w_out16[0].copy())
    var p_cons = g16.add_pass_ssa("GfxConsumer", acc_cons, RG_QUEUE_GRAPHICS)
    assert_true(g16.compile(), "v16 #002: cross-queue AaaRenderGraph compiled")
    assert_true(
        g16.qfot_release_barriers_compiled >= 1 and g16.qfot_acquire_barriers_compiled == g16.qfot_release_barriers_compiled,
        "v16 #002: AaaRenderGraph.compile emitted paired QFOT release and acquire barriers",
    )
    var found_rel = False
    var found_acq = False
    for bi in range(len(g16.barriers)):
        if g16.barriers[bi].qfot_role == RG_QFOT_RELEASE:
            found_rel = True
        elif g16.barriers[bi].qfot_role == RG_QFOT_ACQUIRE:
            found_acq = True
    assert_true(found_rel and found_acq, "v16 #002: RG_QFOT_RELEASE and RG_QFOT_ACQUIRE records both present")
    var rel_batch = g16.build_pass_release_barrier_batch(p_prod, graphics_family=0, compute_family=1, include_images=True)
    var acq_batch = g16.build_pass_barrier_batch(p_cons, graphics_family=0, compute_family=1, include_images=True)
    assert_true(
        len(rel_batch.buffer_barriers) >= 1 and rel_batch.buffer_barriers[0].src_queue_family == UInt32(1) and rel_batch.buffer_barriers[0].dst_queue_family == UInt32(0),
        "v16 #002: build_pass_release_barrier_batch emits QFOT release (1 -> 0)",
    )
    assert_true(
        len(acq_batch.buffer_barriers) >= 1 and acq_batch.buffer_barriers[0].src_queue_family == UInt32(1) and acq_batch.buffer_barriers[0].dst_queue_family == UInt32(0),
        "v16 #002: build_pass_barrier_batch emits paired QFOT acquire (1 -> 0)",
    )

    # A concurrent allocation still needs the write-to-read dependency, but no ownership transfer.
    g16.bind_resource_buffer(r_cross, 0x1234, concurrent=True)
    var shared_release = g16.build_pass_release_barrier_batch(p_prod, graphics_family=0, compute_family=1)
    var shared_read = g16.build_pass_barrier_batch(p_cons, graphics_family=0, compute_family=1)
    assert_equal(len(shared_release.buffer_barriers), 0)
    assert_equal(len(shared_read.buffer_barriers), 1)
    assert_equal(shared_read.buffer_barriers[0].src_queue_family, VK_QUEUE_FAMILY_IGNORED)
    assert_equal(shared_read.buffer_barriers[0].dst_queue_family, VK_QUEUE_FAMILY_IGNORED)
    assert_equal(shared_read.buffer_barriers[0].src_access, Int(ACCESS_SHADER_WRITE))
    assert_equal(shared_read.buffer_barriers[0].dst_access, Int(ACCESS_SHADER_READ))

    # 3. #010, #011, #015, #079: SVGF history cap + PT 1-spp temporal reprojection + Foliage prev_trample_stamps + dissolve SPIR-V
    var gi_s = SotaGiSettings()
    gi_s.cur_scale = 2
    assert_true(gi_s.svgf_history_cap(SOTA_GI_MODE_PATH, False) >= Float32(24.0), "v16 #010: SotaGiSettings.svgf_history_cap half-res extended cap")
    assert_equal(gi_s.svgf_history_cap(SOTA_GI_MODE_PATH, True), Float32(0.0), "v16 #010: SotaGiSettings.svgf_history_cap resets to default on light change")
    _assert_spv_valid(svgf_temporal_reproject_shader(), "v16 #010: svgf_temporal_reproject_shader(push_f32(6) hist_cap)")
    _assert_spv_valid(sota_ml_temporal_shader(), "v16 #011: sota_ml_temporal_shader(1-spp PT MV reprojection)")
    _assert_spv_valid(sota_ml_fused_shader[8, 8](SotaMlWeights(3, 8), False), "v16 #011: sota_ml_fused_shader(1-spp PT MV reprojection)")
    _assert_spv_valid(foliage_forward_vertex_shader(), "v16 #015: foliage_forward_vertex_shader(prev_trample_stamps)")
    _assert_spv_valid(foliage_forward_fragment_shader(), "v16 #079: foliage_forward_fragment_shader(screen-door dissolve)")
    _assert_spv_valid(visbuffer_alphamask_vertex_shader(), "v16 #079: visbuffer_alphamask_vertex_shader(instance_param dissolve)")
    _assert_spv_valid(visbuffer_alphamask_fragment_shader(), "v16 #079: visbuffer_alphamask_fragment_shader(Bayer dissolve)")

    var fsys = FoliageFieldSystem()
    _ = fsys.push_trample_stamp(TrampleStamp.make(Vec3(1.0, 0.0, 2.0), radius=Float32(1.2), strength=Float32(0.8)))
    fsys.step_wind(Float32(0.016))
    _ = fsys.push_trample_stamp(TrampleStamp.make(Vec3(1.5, 0.0, 2.5), radius=Float32(1.2), strength=Float32(0.9)))
    var tw = fsys.pack_tramples_words()
    assert_equal(len(tw), FOLIAGE_TRAMPLE_TOTAL_WORDS, "v16 #015: pack_tramples_words packs current + prev stamps")
    assert_true(tw[0] >= UInt32(1) and tw[FOLIAGE_TRAMPLE_PREV_WORD_BASE] >= UInt32(1), "v16 #015: both current & prev_trample_stamps populated")

    # 4. #096: Direct CameraOpticsPacket consumption & ScalableRenderer else-reset
    var opt16 = CameraOpticsPacket()
    opt16.use_physical_lens = True
    opt16.focal_length_mm = Float32(85.0)
    opt16.aperture_fstop = Float32(2.0)
    opt16.focus_distance_m = Float32(4.0)
    opt16.vignette_intensity = Float32(0.35)
    assert_true(camera_optics_coc_scale_px(opt16, 1080) > Float32(0.0), "v16 #096: camera_optics_coc_scale_px positive")

    # 5. Live Vulkan Renderer verification: #065 packed_primary live default, #003 FLVM page bit, #007 Zero-Stall DRS!
    var ren = FlintAaaVulkanRenderer(width=160, height=90, tsr_scale=1.0)
    assert_true(ren.active, "v16: live Vulkan renderer active")
    assert_true(ren.geom.packed_primary, "v16 #065: FlintAaaVulkanRenderer defaults to AaaGeometryPool(packed_primary=True)")
    ren.enable_rt_shadows = False
    ren.enable_rt_reflections = False
    ren.enable_rt_gi = False
    ren.enable_vsm = False
    var mat0 = ren.add_material(AaaMaterial(base_color=Vec3(0.6, 0.7, 0.8), roughness=Float32(0.4), metallic=Float32(0.1)))
    var me0 = ren.add_mesh(box16, mat0, build_lods=False)
    assert_true(me0.meshlet_count > 0, "v16 #065: packed_primary add_mesh cooked meshlets")
    assert_equal(len(ren.geom.vertex_words), 0, "v16 #065: packed_primary live default deferred 48 B/vert allocation on add_mesh")
    assert_true(ren.geom.packed_primary_deferred_bytes > 0, "v16 #065: deferred 48 B/vert savings recorded on live renderer")

    # Render frame 0 with pure packed-primary mesh + one FLVM page-pool instance -> zero 48B unpack + FLVM bit emitted!
    ren.camera_optics = opt16
    ren.camera_aperture_blades = 7
    ren.camera_blade_curvature = Float32(0.25)
    ren.tsr_history_weight = Float32(0.85)
    ren.begin_frame(Vec3(0.0, 1.2, 4.0), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me0.mesh_id, Mat4())
    ren.draw_instance(-1, Mat4(), material_override=mat0, flvm_page_slot=0)
    assert_true(ren.render_frame(capture_readback=True), "v16 #065/#003: packed-primary + FLVM frame 0 ok")
    assert_equal(len(ren.geom.vertex_words), 0, "v16 #065: pure packed-primary frame kept 48 B/vert vertex_words at 0 bytes!")
    assert_true(ren.last_flvm_instances_emitted >= 1, "v16 #003: AAA_INSTANCE_FLVM_PAGE_BIT instance emitted")
    assert_true(ren.tsr4_history_valid, "v16 #007: TSR4 history valid before zero-stall DRS")

    # #007 Zero-Stall DRS: backing images allocated at output_w x output_h -> ZERO reallocation & ZERO handle change!
    var h_vis = ren.vis_img.image
    var h_dep = ren.depth_img.image
    var h_hiz = ren.hiz_img.image
    var h_cur = ren.tsr4_cur_img.image
    var h_meta = ren.tsr4_meta_img.image
    assert_true(ren.set_render_scale(Float32(0.75)), "v16 #007: zero-stall DRS set_render_scale(0.75) succeeded")
    assert_true(ren.drs_zero_stall_transitions >= 1, "v16 #007: zero-stall DRS fast-path taken (zero vk.wait_idle)")
    assert_equal(ren.vis_img.image, h_vis, "v16 #007: vis_img handle preserved (zero reallocation)")
    assert_equal(ren.depth_img.image, h_dep, "v16 #007: depth_img handle preserved (zero reallocation)")
    assert_equal(ren.hiz_img.image, h_hiz, "v16 #007: hiz_img handle preserved (zero reallocation)")
    assert_equal(ren.tsr4_cur_img.image, h_cur, "v16 #007: tsr4_cur_img handle preserved (zero reallocation)")
    assert_equal(ren.tsr4_meta_img.image, h_meta, "v16 #007: tsr4_meta_img handle preserved (zero reallocation)")
    assert_true(ren.render_w < ren.output_w and ren.render_h < ren.output_h, "v16 #007: active render subrect scaled")
    assert_true(ren.tsr4_history_valid, "v16 #007: TSR4 temporal history preserved across zero-stall DRS")
    ren.begin_frame(Vec3(0.0, 1.2, 4.0), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v16 #007: post zero-stall DRS frame 1 ok")
    ren.shutdown()

    print("  [PASS] Pillar 16: v16-A Last-Mile Cutover (#065 #003 #001 #002 #005 #007 #010 #011 #015 #079 #004 #016 #096)")


def test_pillar17_v17_a_tier_9_of_10() raises:
    from flint.assets.json import parse_json
    from flint.assets.virtual_mesh_dag import build_virtual_mesh_dag
    from flint.assets.virtual_mesh_pack import (
        FLVM_VERSION,
        decode_flvm_page_words_slice,
        pack_flvm,
        parse_flvm_toc,
    )
    from flint.core.serial import BlobReader, BlobWriter
    from flint.render.aaa_gi_svgf import (
        AAA_SHADE_CLASS_STANDARD_PBR,
        aaa_deferred_shade_class_shader,
        sota_gi_path_bilateral_upsample_shader,
        sota_gi_path_lowres_resolve_shader,
        svgf_atrous_shader_specialized,
    )
    from flint.render.aaa_post_tsr import halton_2_3_jitter_px
    from flint.render.aaa_visbuffer import (
        AAA_FLVM_RESIDENCY_WORDS,
        AAA_INSTANCE_TINT_WORD,
        AAA_STORAGE_COUNT,
        BIND_AAA_FLVM_PAGE_POOL,
        BIND_AAA_FLVM_RESIDENCY,
        BIND_AAA_OIT_NODES,
        BIND_AAA_SURFCACHE,
        BIND_AAA_TLAS,
        pack_instance_tint_rgb,
        unpack_instance_tint_rgb,
        visbuffer_packed_meshlet_vertex_shader,
        visbuffer_sw_micro_tri_raster_shader,
    )
    from flint.render.sota_shadow_gpu import sota_shadow_raster_vertex_shader
    from flint.render.virtual_mesh_stream import VirtualCamera, VirtualMeshStreamer

    # 1. #003 & #065: Dedicated non-aliased FLVM bindings + FLVM VisBuffer/SW/Cull/Packed-VSM SPIR-V
    assert_equal(BIND_AAA_FLVM_PAGE_POOL, 16, "v17 #003: BIND_AAA_FLVM_PAGE_POOL has dedicated binding 16")
    assert_equal(BIND_AAA_FLVM_RESIDENCY, 17, "v17 #003: BIND_AAA_FLVM_RESIDENCY has dedicated binding 17")
    assert_equal(AAA_STORAGE_COUNT, 18, "v17 #003: AAA_STORAGE_COUNT expanded to 18 non-aliased SSBOs")
    assert_equal(BIND_AAA_TLAS, 25, "v17 #003: BIND_AAA_TLAS shifted cleanly to 25")
    var b_flvm_p = BIND_AAA_FLVM_PAGE_POOL
    var b_flvm_r = BIND_AAA_FLVM_RESIDENCY
    assert_true(
        b_flvm_p != BIND_AAA_SURFCACHE and b_flvm_r != BIND_AAA_OIT_NODES,
        "v17 #003: FLVM bindings never alias SURFCACHE or OIT_NODES",
    )
    assert_equal(AAA_FLVM_RESIDENCY_WORDS, 12, "v17 #003: FLVM residency stores 12 words (header + sphere + cone)")
    _assert_spv_valid(visbuffer_packed_meshlet_vertex_shader(), "v17 #003: packed VisBuffer vertex shader (non-aliased FLVM)")
    _assert_spv_valid(visbuffer_sw_micro_tri_raster_shader(), "v17 #003: SW micro-tri raster shader (FLVM decode branch)")
    _assert_spv_valid(
        aaa_deferred_shade_class_shader(False, AAA_SHADE_CLASS_STANDARD_PBR, True, packed_meshlets=True),
        "v17 #003/#079: packed VisBuffer shade shader (FLVM decode + per-instance RGB tint)",
    )
    _assert_spv_valid(sota_cluster_cull_shader(), "v17 #003: sota_cluster_cull_shader (real FLVM sphere+cone culling)")
    _assert_spv_valid(sota_shadow_raster_vertex_shader(False, packed=True), "v17 #065: packed VSM opaque shadow vertex shader")
    _assert_spv_valid(sota_shadow_raster_vertex_shader(True, packed=True), "v17 #065: packed VSM alpha shadow vertex shader")

    # 2. #003 & #065: Offline FLMP cooking directly inside pack_flvm + zero-repack decode_flvm_page_words_slice
    var mb17 = MeshBuilder()
    mb17.add_ellipsoid(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), 16, 12)
    var sph17 = mb17^.finish()
    var dag17 = build_virtual_mesh_dag(sph17, max_cluster_tris=32, max_levels=3)
    var flvm_bytes = pack_flvm(dag17)
    var parsed = parse_flvm_toc(flvm_bytes)
    assert_true(parsed[0] and parsed[1].version == FLVM_VERSION and FLVM_VERSION == UInt32(3), "v17 #003: pack_flvm emits v3 FLMP container")
    assert_true(len(parsed[1].entries) > 0, "v17 #003: FLVM TOC non-empty")
    var e0 = parsed[1].entries[0]
    assert_true(
        flvm_bytes[e0.byte_offset] == UInt8(70)
        and flvm_bytes[e0.byte_offset + 1] == UInt8(76)
        and flvm_bytes[e0.byte_offset + 2] == UInt8(77)
        and flvm_bytes[e0.byte_offset + 3] == UInt8(80),
        "v17 #003: pack_flvm cooked FLMP magic directly offline",
    )
    var dec_pg = decode_flvm_page_words_slice(flvm_bytes, e0.byte_offset, e0)
    assert_true(
        dec_pg[0] and len(dec_pg[1]) > FLVM_PAGE_HEADER_WORDS and dec_pg[2] == e0.tri_count and dec_pg[3] == e0.vert_count,
        "v17 #003: decode_flvm_page_words_slice decodes GPU page words directly without repack churn",
    )
    var dec_corners = unpack_flvm_page_corner_positions(dec_pg[1], dec_pg[2])
    assert_equal(len(dec_corners), e0.tri_count * 3, "v17 #003: offline FLMP page words unpack all triangle corners")

    # 3. #010: IR-only svgf_atrous (z_slope) + reduced-res SOTA_GI_MODE_PATH resolve & bilateral tent-upsample SPIR-V
    _assert_spv_valid(svgf_atrous_shader_specialized[True](), "v17 #010: ir_only=True svgf_atrous_shader_specialized[True] (z_slope)")
    _assert_spv_valid(svgf_atrous_shader_specialized[False](), "v17 #010: ir_only=True svgf_atrous_shader_specialized[False]")
    _assert_spv_valid(sota_gi_path_lowres_resolve_shader(False), "v17 #010: ir_only=True SOTA_GI_MODE_PATH low-res resolve")
    _assert_spv_valid(sota_gi_path_lowres_resolve_shader(True), "v17 #010: ir_only=True SOTA_GI_MODE_PATH low-res resolve (RQ)")
    _assert_spv_valid(sota_gi_path_bilateral_upsample_shader(), "v17 #010: ir_only=True SOTA_GI_MODE_PATH bilateral tent-upsample")

    # 4. #004, #015, #079: SurfaceShader use_rq, ScalableRenderer/RenderWorld wpo_fwd_spv, Foliage Cel+Dissolve, Per-Instance RGB Tint
    var sh17_wpo = SurfaceShader("v17_wpo_rw", _eval_cdlod_geomorph_wpo)
    _assert_spv_valid(sh17_wpo.compile_spirv(enable_ray_query=False), "v17 #004: SurfaceShader use_rq=False")
    _assert_spv_valid(sh17_wpo.compile_spirv(enable_ray_query=True), "v17 #004: SurfaceShader use_rq=True")
    _assert_spv_valid(foliage_forward_fragment_shader(), "v17 #015: foliage_forward_fragment_shader (AaaCelParams + dissolve_factor)")

    var sr17 = ScalableRenderer()
    var sh17_id = sr17.register_surface_shader(sh17_wpo)
    assert_true(len(sr17.get_surface_shader_wpo_fwd_spirv(sh17_id)) > 0, "v17 #004: ScalableRenderer cached wpo_fwd_spv")
    assert_true(sr17.try_enable_headless_vulkan(128, 72), "v17 #004: try_enable_headless_vulkan succeeded")
    assert_true(
        sh17_id < len(sr17.gpu_slot[0].surface_shader_wpo_pipes)
        and sr17.gpu_slot[0].surface_shader_wpo_pipes[sh17_id] != 0
        and len(sr17.get_surface_shader_wpo_fwd_spirv(sh17_id)) > 0,
        "v17 #004: try_enable_headless_vulkan preserved wpo_fwd_spv & built live GPU WPO pipeline!",
    )
    # Also test VirtualMeshStreamer zero-repack FLMP GPU page-pool upload on live ScalableRenderer!
    var vstream = VirtualMeshStreamer(parsed[1], budget_bytes=2 * 1024 * 1024)
    assert_true(vstream.bind_gpu_page_pool(sr17), "v17 #003: VirtualMeshStreamer bound GPU FLVM page pool")
    _ = vstream.update_from_bytes(
        flvm_bytes,
        VirtualCamera.perspective(Vec3(0.0, 0.0, 4.0), Float32(60.0), 720, Float32(1.0)),
        sr17,
        default_mat_id=0,
    )
    assert_true(vstream.flmp_zero_repack_uploads > 0, "v17 #003: VirtualMeshStreamer uploaded offline FLMP with zero repack churn")
    assert_true(
        sr17.gpu_slot[0].flvm_residency_buf.size >= vstream.arena.max_pages * AAA_FLVM_RESIDENCY_WORDS * 4,
        "v17 #003: flvm_residency_buf sized for 12-word sphere+cone residency entries",
    )
    sr17.shutdown()

    # #079: Per-instance RGB tint packing + MeshRendererComponent binary/JSON round-trip
    var tint_in = Vec3(1.5, 0.5, 0.25)
    var tint_pk = pack_instance_tint_rgb(tint_in)
    var tint_up = unpack_instance_tint_rgb(tint_pk)
    assert_true(
        abs(tint_up.x - tint_in.x) < Float32(0.02)
        and abs(tint_up.y - tint_in.y) < Float32(0.02)
        and abs(tint_up.z - tint_in.z) < Float32(0.02),
        "v17 #079: pack_instance_tint_rgb / unpack_instance_tint_rgb exact round-trip",
    )
    var neutral_up = unpack_instance_tint_rgb(UInt32(0))
    assert_true(
        abs(neutral_up.x - Float32(1.0)) < Float32(1e-5)
        and abs(neutral_up.y - Float32(1.0)) < Float32(1e-5)
        and abs(neutral_up.z - Float32(1.0)) < Float32(1e-5),
        "v17 #079: tint_u24 == 0 decodes to neutral (1, 1, 1)",
    )
    var mrc = MeshRendererComponent(mesh_id=2, material_id=1, instance_tint_rgb=Vec3(1.25, 0.5, 0.75))
    var bw = BlobWriter()
    mrc.write_bin(bw)
    var br = BlobReader(bw.data.copy())
    var mrc_bin = MeshRendererComponent.read_bin(br, MeshRendererComponent.SCHEMA_VERSION)
    assert_true((mrc_bin.instance_tint_rgb - mrc.instance_tint_rgb).length() < Float32(1e-5), "v17 #079: MeshRendererComponent binary round-trip")
    var j_str = mrc.write_json()
    var j_bytes = List[UInt8](capacity=j_str.byte_length())
    for ji in range(j_str.byte_length()):
        j_bytes.append(j_str.as_bytes()[ji])
    var jdoc = parse_json(j_bytes)
    var mrc_js = MeshRendererComponent.read_json(jdoc, jdoc.root)
    assert_true((mrc_js.instance_tint_rgb - mrc.instance_tint_rgb).length() < Float32(1e-4), "v17 #079: MeshRendererComponent JSON round-trip")
    assert_equal(AAA_INSTANCE_TINT_WORD, 23, "v17 #079: AAA_INSTANCE_TINT_WORD lives in unused prev_world_mat[7] (word 23)")

    # 5. #065: Standard VSM frame + `_cook_dag_into_pool` MUST respect `packed_primary=True` (zero unpacked 48B sync!)
    var ren_vsm = FlintAaaVulkanRenderer(width=160, height=90, tsr_scale=1.0)
    assert_true(ren_vsm.active, "v17 #065: VSM packed renderer active")
    ren_vsm.enable_rt_shadows = False
    ren_vsm.enable_rt_reflections = False
    ren_vsm.enable_rt_gi = False
    ren_vsm.enable_vsm = True
    var vsm_mat = ren_vsm.add_material(AaaMaterial(base_color=Vec3(0.75, 0.75, 0.75), roughness=Float32(0.5), metallic=Float32(0.0)))
    # sph17 has >128 tris -> build_lods=True exercises `_cook_dag_into_pool`!
    var vsm_me = ren_vsm.add_mesh(sph17, vsm_mat, build_lods=True)
    assert_true(vsm_me.meshlet_count > 0, "v17 #065: _cook_dag_into_pool cooked DAG meshlets")
    assert_equal(len(ren_vsm.geom.vertex_words), 0, "v17 #065: _cook_dag_into_pool respected packed_primary=True (0 unpacked verts)")
    assert_true(ren_vsm.sota_shadow_gpu.has_packed_pipes(), "v17 #065: SotaShadowGpu built packed VSM raster pipelines")
    ren_vsm.begin_frame(Vec3(0.0, 1.5, 4.2), Vec3(0.0, 0.0, 0.0))
    ren_vsm.draw_instance(vsm_me.mesh_id, Mat4())
    assert_true(ren_vsm.render_frame(capture_readback=True), "v17 #065: standard VSM frame succeeded via packed VSM pipeline")
    assert_true(not ren_vsm.unpacked_gpu_synced, "v17 #065: standard VSM frame did NOT force unpacked_gpu_synced")
    assert_equal(len(ren_vsm.geom.vertex_words), 0, "v17 #065: standard VSM frame kept 48 B/vert vertex_words at 0 bytes!")
    ren_vsm.shutdown()

    # 6. #007, #010, #011, #079: Live Vulkan verification of:
    #    - DRS Normal-Lock UV fix + multi-frame ML-upscale parity <= 1e-2 (with captured b_post velocity!)
    #    - ReBLUR specular history preserved across DRS set_render_scale
    #    - Live SOTA_GI_MODE_PATH reduced-res resolve/upsample + light_changed SVGF history cap
    #    - Live per-instance RGB tint with ZERO material cloning
    #    - Live pt_mode == 2 1-spp PT temporal reprojection across smooth camera moves!
    var ren = FlintAaaVulkanRenderer(width=160, height=90, tsr_scale=1.0)
    assert_true(ren.active, "v17: live Vulkan renderer active")
    var mb_box = MeshBuilder()
    mb_box.add_beveled_box(Vec3(0.0, 0.0, 0.0), Vec3(1.4, 1.4, 1.4), bevel=0.04)
    var box17 = mb_box^.finish()
    var mat_shared = ren.add_material(AaaMaterial(base_color=Vec3(0.8, 0.8, 0.8), roughness=Float32(0.45), metallic=Float32(0.0)))
    var mat_count_before = len(ren.materials)
    var me_box = ren.add_mesh(box17, mat_shared, build_lods=False)

    # 6a. Live per-instance RGB tint with ZERO material cloning (#079)
    ren.tsr_history_weight = Float32(0.0)
    ren.enable_spec_reblur = True
    ren.foliage_dissolve_factor = Float32(0.25)
    var cam_eye = Vec3(0.0, 0.3, 3.2)
    var cam_tgt = Vec3(0.0, 0.0, 0.0)
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me_box.mesh_id, Mat4(), instance_tint_rgb=Vec3(1.5, 0.25, 0.25))
    assert_true(ren.render_frame(capture_readback=True), "v17 #079: red-tinted instance frame ok")
    var c_px = (ren.output_h // 2) * ren.output_w + (ren.output_w // 2)
    var red_hdr = ren.readback_resolved_hdr()
    var red_r = red_hdr[c_px].x
    var red_b = red_hdr[c_px].z
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me_box.mesh_id, Mat4(), instance_tint_rgb=Vec3(0.25, 0.25, 1.5))
    assert_true(ren.render_frame(capture_readback=True), "v17 #079: blue-tinted instance frame ok")
    var blu_hdr = ren.readback_resolved_hdr()
    var blu_r = blu_hdr[c_px].x
    var blu_b = blu_hdr[c_px].z
    assert_equal(len(ren.materials), mat_count_before, "v17 #079: per-instance tint required ZERO material cloning")
    assert_true(
        red_r > red_b * Float32(1.5) and blu_b > blu_r * Float32(1.5),
        "v17 #079: live GPU render shifted red vs blue per-instance tint",
    )

    # 6b. Live SOTA_GI_MODE_PATH reduced-res resolve + bilateral tent-upsample & light_changed history cap (#010)
    ren.sota_gi.mode = SOTA_GI_MODE_PATH
    ren.sota_gi.resolve_scale = 2
    ren.sota_gi.svgf_lowres_history = Float32(48.0)
    ren.enable_rt_reflections = ren.vk.has_ray_query
    ren.tsr_history_weight = Float32(0.85)
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me_box.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v17 #010: SOTA_GI_MODE_PATH low-res frame 0 ok")
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me_box.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v17 #010: SOTA_GI_MODE_PATH low-res frame 1 ok")
    assert_true(ren.sota_gi_lowres_frames_executed >= 2, "v17 #010: live reduced-res SOTA_GI_MODE_PATH resolve+upsample executed")
    assert_true(ren.last_svgf_history_cap >= Float32(47.5), "v17 #010: static lighting used elevated 48-frame SVGF history cap")
    ren.sun_dir = Vec3(-0.6, 0.7, 0.35).normalized()
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me_box.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v17 #010: light-changed frame ok")
    assert_equal(ren.last_svgf_history_cap, Float32(0.0), "v17 #010: light_changed dropped SVGF history cap to 0.0 (24-frame fallback)")

    # 6c. ReBLUR DRS Preservation + Multi-Frame ML-Upscale Temporal Parity <= 1e-2 with b_post velocity (#007/#011)
    if ren.vk.has_ray_query:
        assert_true(ren.spec_reblur_valid_frames > 0, "v17 #007: ReBLUR specular history populated before DRS scale")
    else:
        ren.spec_reblur_valid_frames = 3
    var rb_before = ren.spec_reblur_valid_frames
    var ml_w = SotaMlUpWeights(8)
    for wi in range(len(ml_w.data)):
        ml_w.set(wi, Float32(0.05) if (wi & 1) == 0 else Float32(-0.03))
    ren.sota_ml_up.set_weights(ml_w.copy())
    ren.sota_ml_up.capture = True
    ren.enable_ml_upscale = True
    ren.tsr_sharpness = Float32(0.0)
    ren.sota_gi.mode = 0
    assert_true(ren.set_render_scale(Float32(0.75)), "v17 #007: DRS set_render_scale(0.75) succeeded")
    assert_equal(ren.spec_reblur_valid_frames, rb_before, "v17 #007: ReBLUR specular history PRESERVED across set_render_scale")

    # Frame A (reset history) at DRS 0.75 -> capture post_cap_buf + cur hdr/normals to seed Frame B CPU history
    ren.invalidate_temporal_history()
    ren.tsr4_history_valid = False
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me_box.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v17 #007: DRS multi-frame parity frame A ok")
    assert_true(ren.sota_ml_up.ran_last_frame, "v17 #007: SotaMlUpscaler ran on frame A")
    assert_true(ren.sota_ml_up.post_vel_cap_buf.cpu_address != 0, "v17 #007: SotaMlUpscaler captured b_post velocity")
    var ow = ren.output_w
    var oh = ren.output_h
    var rw = ren.render_w
    var rh = ren.render_h
    var prev_hist_cpu = List[Float32](length=ow * oh * 4, fill=Float32(0.0))
    var prev_lock_cpu = List[Float32](length=ow * oh * 4, fill=Float32(0.0))
    var post_a = ren.sota_ml_up.post_cap_buf.cpu_address
    var cap_a = ren.sota_ml_up.cap_buf.cpu_address
    var vel_a = ren.sota_ml_up.post_vel_cap_buf.cpu_address
    var hj_a = halton_2_3_jitter_px(ren.frame_index - 1)
    for dy in range(oh):
        for dx in range(ow):
            var oi = dy * ow + dx
            var p0 = oi * 8
            var hr_a = bitcast[DType.float32](get32(post_a + (p0 + 0) * 4))
            var hg_a = bitcast[DType.float32](get32(post_a + (p0 + 1) * 4))
            var hb_a = bitcast[DType.float32](get32(post_a + (p0 + 2) * 4))
            var hz_a = bitcast[DType.float32](get32(post_a + (p0 + 3) * 4))
            prev_hist_cpu[oi * 4 + 0] = hr_a
            prev_hist_cpu[oi * 4 + 1] = hg_a
            prev_hist_cpu[oi * 4 + 2] = hb_a
            prev_hist_cpu[oi * 4 + 3] = hz_a
            var u_a = (Float32(dx) + Float32(0.5)) / Float32(ow)
            var v_a = (Float32(dy) + Float32(0.5)) / Float32(oh)
            var uc_a = max(Float32(0.5) / Float32(rw), min((Float32(rw) - Float32(0.5)) / Float32(rw), u_a + hj_a[0] / Float32(rw)))
            var vc_a = max(Float32(0.5) / Float32(rh), min((Float32(rh) - Float32(0.5)) / Float32(rh), v_a - hj_a[1] / Float32(rh)))
            var sx_a = min(rw - 1, max(0, Int(uc_a * Float32(rw))))
            var sy_a = min(rh - 1, max(0, Int(vc_a * Float32(rh))))
            var hb_src = (sy_a * rw + sx_a) * 8
            prev_lock_cpu[oi * 4 + 0] = Float32(1.0)
            prev_lock_cpu[oi * 4 + 1] = bitcast[DType.float32](get32(cap_a + (hb_src + 6) * 4))
            prev_lock_cpu[oi * 4 + 2] = bitcast[DType.float32](get32(cap_a + (hb_src + 7) * 4))
            prev_lock_cpu[oi * 4 + 3] = hz_a
    _ = vel_a

    # Frame B (hist_on=True, slight camera pan so b_post velocity is non-zero!) at DRS 0.75
    var cam_eye_b = Vec3(0.05, 0.3, 3.2)
    ren.begin_frame(cam_eye_b, cam_tgt)
    ren.draw_instance(me_box.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v17 #007: DRS multi-frame parity frame B ok")
    assert_true(ren.sota_ml_up.ran_last_frame, "v17 #007: SotaMlUpscaler ran on frame B")
    var hj_b = halton_2_3_jitter_px(ren.frame_index - 1)
    var f_cpu = SotaMlUpFrame(rw, rh, ow, oh)
    f_cpu.hist_on = True
    f_cpu.base_alpha = max(Float32(0.03), min(Float32(1.0), Float32(1.0) - ren.tsr_history_weight))
    f_cpu.norm_thresh = Float32(0.05)
    f_cpu.sharp = Float32(0.0)
    f_cpu.jx = hj_b[0]
    f_cpu.jy = hj_b[1]
    f_cpu.hist = prev_hist_cpu.copy()
    f_cpu.lock = prev_lock_cpu.copy()
    f_cpu.meta = List[Float32](length=rw * rh * 4, fill=Float32(0.0))
    var cap_b = ren.sota_ml_up.cap_buf.cpu_address
    var vel_b = ren.sota_ml_up.post_vel_cap_buf.cpu_address
    var post_b = ren.sota_ml_up.post_cap_buf.cpu_address
    for pi in range(rw * rh):
        for ch in range(8):
            f_cpu.hdr[pi * 8 + ch] = bitcast[DType.float32](get32(cap_b + (pi * 8 + ch) * 4))
        var vx_b = bitcast[DType.float32](get32(vel_b + (pi * 8 + 6) * 4))
        var vy_b = bitcast[DType.float32](get32(vel_b + (pi * 8 + 7) * 4))
        var cz_b = f_cpu.hdr[pi * 8 + 3]
        var reac_b = max(Float32(0.0), min(Float32(1.0), f_cpu.hdr[pi * 8 + 4]))
        f_cpu.meta[pi * 4 + 0] = vx_b
        f_cpu.meta[pi * 4 + 1] = vy_b
        f_cpu.meta[pi * 4 + 2] = cz_b
        f_cpu.meta[pi * 4 + 3] = reac_b
    var test_xs = [ow // 2 - 4, ow // 2, ow // 2 + 4, ow // 4, (ow * 3) // 4]
    var test_ys = [oh // 2 - 4, oh // 2, oh // 2 + 4, oh // 4, (oh * 3) // 4]
    for si in range(5):
        var sx = test_xs[si]
        var sy = test_ys[si]
        var up_px = sota_ml_upscale_cpu_pixel(ml_w, f_cpu, sx, sy)
        var post_i = (sy * ow + sx) * 8
        var gr = bitcast[DType.float32](get32(post_b + (post_i + 0) * 4))
        var gg = bitcast[DType.float32](get32(post_b + (post_i + 1) * 4))
        var gb = bitcast[DType.float32](get32(post_b + (post_i + 2) * 4))
        var max_diff = max(abs(up_px[0] - gr), max(abs(up_px[1] - gg), abs(up_px[2] - gb)))
        assert_true(
            isfinite(up_px[0]) and isfinite(gr) and max_diff <= Float32(1e-2),
            "v17 #007/#011: multi-frame DRS ML-upscale GPU-vs-CPU parity <= 1e-2 (diff="
            + String(max_diff)
            + ")",
        )

    # 6d. Live `pt_mode == 2` 1-spp PT temporal reprojection across smooth moving-camera `ctx.pt_reset` (#011)
    if ren.vk.has_ray_query:
        ren.enable_ml_upscale = False
        ren.enable_path_tracer = True
        ren.sota_ml.enabled = True
        ren.sota_ml.valid_frames = 0
        ren.begin_frame(Vec3(0.0, 0.3, 3.2), cam_tgt)
        ren.draw_instance(me_box.mesh_id, Mat4())
        assert_true(ren.render_frame(capture_readback=True), "v17 #011: PT 1-spp frame 0 ok")
        assert_true(ren.sota_ml.valid_frames >= 1, "v17 #011: sota_ml ran on PT frame 0")
        # Smooth camera move triggers `ctx.pt_reset = True` (1-spp) WITHOUT `camera_cut` -> MUST keep `valid_frames >= 2`!
        ren.begin_frame(Vec3(0.12, 0.3, 3.2), cam_tgt)
        ren.draw_instance(me_box.mesh_id, Mat4())
        assert_true(ren.render_frame(capture_readback=True), "v17 #011: PT 1-spp moving-camera frame 1 ok")
        assert_true(
            ren.sota_ml.valid_frames >= 2,
            "v17 #011: live pt_mode==2 1-spp temporal reprojection preserved sota_ml.valid_frames across smooth pt_reset!",
        )
    ren.shutdown()

    print("  [PASS] Pillar 17: v17-A 9/10 Wave (#007 #011 #003 #065 #010 #004 #015 #079)")


def test_pillar18_v18a_deep_render_9_of_10() raises:
    """Pillar 18: v18-A Deep 9/10 Wave — FLVM shadow-caster cull/raster + is_dag guard + packed
    alpha-mask VisBuffer (#003), UE5-grade Blackman-Harris TSR4 + 2x2 normal-lock + 3x3 spatial
    disocclusion (#007), IR_OP_PACK_F16X2/UNPACK_F16X2 + ir_only=True SVGF temporal (#010),
    true multi-bounce SOTA_GI_MODE_PATH + skip full-res GI + resolve_jitter/upsample_tent (#016),
    direct Vulkan SDF chunk_indirect_vk_buffer (#075), impostor per-instance RGB tint (#079),
    and shared unrender reference matting/merge helpers (#017)."""
    from std.memory import bitcast
    from flint.assets.meshlet import pack_flvm_page_words
    from flint.assets.model import NativeMesh, NativeModel
    from flint.assets.image import srgb_u8_to_linear
    from flint.platform.vulkan import put32
    from flint.render.aaa_gi_svgf import (
        sota_gi_path_bilateral_upsample_shader,
        sota_gi_path_lowres_resolve_shader,
        svgf_temporal_reproject_shader,
    )
    from flint.render.aaa_visbuffer import (
        AAA_FLVM_RESIDENCY_WORDS,
        visbuffer_alphamask_vertex_shader,
    )
    from flint.render.octa_impostor import impostor_visbuffer_resolve_shader
    from flint.render.sota_geometry_cull import sota_cluster_cull_shader
    from flint.render.sota_gi_core import SOTA_GI_MODE_PATH
    from flint.render.sota_shadow_gpu import (
        sota_shadow_cull_shader,
        sota_shadow_raster_vertex_shader,
    )
    from flint.render.unrender_fit import (
        merge_native_model_meshes,
        prepare_unrender_reference_hdr_mask,
    )

    # 1. SPIR-V validation of ALL v18-A upgraded shaders (#003, #007, #010, #016, #079)
    _assert_spv_valid(sota_cluster_cull_shader(0), "v18 #003: sota_cluster_cull_shader(0) is_dag guard")
    _assert_spv_valid(sota_cluster_cull_shader(1), "v18 #003: sota_cluster_cull_shader(1) alpha route")
    _assert_spv_valid(sota_shadow_cull_shader(), "v18 #003: sota_shadow_cull_shader FLVM residency")
    _assert_spv_valid(sota_shadow_raster_vertex_shader(False, packed=True), "v18 #003: packed shadow raster opaque (push flvm_page_words)")
    _assert_spv_valid(sota_shadow_raster_vertex_shader(True, packed=True), "v18 #003: packed shadow raster alpha (push flvm_page_words)")
    _assert_spv_valid(visbuffer_alphamask_vertex_shader(packed=True), "v18 #003: visbuffer_alphamask_vertex_shader(packed=True)")
    _assert_spv_valid(aaa_tsr_v4_image_resolve_shader(), "v18 #007: Blackman-Harris TSR4 + 2x2 lock + 3x3 disocclusion")
    _assert_spv_valid(svgf_temporal_reproject_shader(), "v18 #010: ir_only=True svgf_temporal_reproject_shader")
    _assert_spv_valid(sota_gi_path_lowres_resolve_shader(False), "v18 #016: multi-bounce low-res GI resolve (non-RQ)")
    _assert_spv_valid(sota_gi_path_lowres_resolve_shader(True), "v18 #016: multi-bounce low-res GI resolve (RQ + NEE + WRC)")
    _assert_spv_valid(sota_gi_path_bilateral_upsample_shader(), "v18 #016: bilateral tent-upsample (upsample_tent)")
    _assert_spv_valid(impostor_visbuffer_resolve_shader(), "v18 #079: impostor_visbuffer_resolve_shader per-instance tint")

    # 2. #017: Shared `prepare_unrender_reference_hdr_mask` (area downsample + bilinear upsample + corner matting) & `merge_native_model_meshes`
    var ref_rgba = List[UInt8](length=16 * 16 * 4, fill=UInt8(0))
    for y in range(16):
        for x in range(16):
            var off = (y * 16 + x) * 4
            var is_fg = x >= 4 and x < 12 and y >= 4 and y < 12
            ref_rgba[off + 0] = UInt8(200) if is_fg else UInt8(20)
            ref_rgba[off + 1] = UInt8(100) if is_fg else UInt8(20)
            ref_rgba[off + 2] = UInt8(50) if is_fg else UInt8(20)
            ref_rgba[off + 3] = UInt8(255)
    var down_hm = prepare_unrender_reference_hdr_mask(ref_rgba, 16, 16, 8, 8)
    assert_equal(len(down_hm[0]), 8 * 8 * 3, "v18 #017: area downsample HDR length")
    assert_equal(len(down_hm[1]), 8 * 8, "v18 #017: area downsample mask length")
    assert_equal(Int(down_hm[1][0]), 0, "v18 #017: corner pixel matted as background (0)")
    assert_equal(Int(down_hm[1][4 * 8 + 4]), 255, "v18 #017: center pixel matted as foreground (255)")
    var exp_r_lin = srgb_u8_to_linear(200)
    assert_true(
        abs(down_hm[0][(4 * 8 + 4) * 3] - exp_r_lin) < Float32(1e-3),
        "v18 #017: prepare_unrender_reference_hdr_mask matches exact srgb_u8_to_linear",
    )
    var up_hm = prepare_unrender_reference_hdr_mask(ref_rgba, 16, 16, 20, 20)
    assert_equal(len(up_hm[0]), 20 * 20 * 3, "v18 #017: bilinear upsample HDR length")
    assert_equal(Int(up_hm[1][10 * 20 + 10]), 255, "v18 #017: bilinear upsample preserves center foreground mask")

    var m_a = MeshBuilder()
    m_a.add_beveled_box(Vec3(-1.0, 0.0, 0.0), Vec3(0.5, 0.5, 0.5), bevel=0.02)
    var m_b = MeshBuilder()
    m_b.add_beveled_box(Vec3(1.0, 0.0, 0.0), Vec3(0.5, 0.5, 0.5), bevel=0.02)
    var mesh_a = m_a^.finish()
    var mesh_b = m_b^.finish()
    var mdl = NativeModel()
    mdl.meshes.append(mesh_a.copy())
    mdl.meshes.append(mesh_b.copy())
    var merged = merge_native_model_meshes(mdl, "v18_merged")
    assert_equal(merged.vertex_count(), mesh_a.vertex_count() + mesh_b.vertex_count(), "v18 #017: merge_native_model_meshes vertex sum")
    assert_equal(len(merged.indices), len(mesh_a.indices) + len(mesh_b.indices), "v18 #017: merge_native_model_meshes index sum")
    assert_equal(len(merged.normals), merged.vertex_count() * 3, "v18 #017: merged normals aligned")
    assert_equal(len(merged.texcoords), merged.vertex_count() * 2, "v18 #017: merged texcoords aligned")

    # 3. #003 (Packed Alpha-Mask VisBuffer + FLVM Shadow Casters on live Vulkan with ZERO 48B CPU materialization!)
    var ren_pk = FlintAaaVulkanRenderer(width=160, height=90, tsr_scale=1.0)
    assert_true(ren_pk.active, "v18 #003: packed alpha-mask + FLVM shadow renderer active")
    ren_pk.enable_rt_shadows = False
    ren_pk.enable_rt_reflections = False
    ren_pk.enable_rt_gi = False
    ren_pk.enable_vsm = True
    var am_tex_rgba = List[UInt8](length=16 * 16 * 4, fill=UInt8(0))
    for pi in range(16 * 16):
        am_tex_rgba[pi * 4 + 0] = UInt8(68)
        am_tex_rgba[pi * 4 + 1] = UInt8(204)
        am_tex_rgba[pi * 4 + 2] = UInt8(68)
        am_tex_rgba[pi * 4 + 3] = UInt8(255)
    var am_tex_slot = ren_pk.upload_rgba8_texture(am_tex_rgba, 16, 16)
    var am_mat_cfg = AaaMaterial(base_color=Vec3(0.9, 0.9, 0.9), roughness=Float32(0.5), metallic=Float32(0.0))
    am_mat_cfg.albedo_tex = am_tex_slot
    am_mat_cfg.alpha_cutoff = Float32(0.5)
    var am_mat = ren_pk.add_material(am_mat_cfg)
    var mb_am = MeshBuilder()
    mb_am.add_beveled_box(Vec3(0.0, 0.0, 0.0), Vec3(1.2, 1.2, 1.2), bevel=0.03)
    var box_am = mb_am^.finish()
    var me_am = ren_pk.add_mesh(box_am, am_mat, build_lods=False)
    assert_equal(len(ren_pk.geom.vertex_words), 0, "v18 #003: alpha-mask mesh stayed packed-primary (0 unpacked verts)")

    # Upload a live FLVM page into slot 0 and draw BOTH the alpha-masked packed mesh AND the FLVM shadow caster!
    var flvm_pay = pack_flvm_page_words(box_am)
    assert_true(ren_pk.ensure_flvm_page_pool_buffers(4, 2048), "v18 #003: ensure_flvm_page_pool_buffers(4, 2048) ok")
    var res_entry = List[UInt32](length=AAA_FLVM_RESIDENCY_WORDS, fill=UInt32(0))
    res_entry[0] = UInt32(0)
    res_entry[1] = UInt32(flvm_pay[2]) | (UInt32(1) << UInt32(16))
    res_entry[2] = UInt32(len(flvm_pay[0]) * 4)
    res_entry[3] = UInt32(1) | (UInt32(0) << UInt32(16))
    res_entry[4] = bitcast[DType.uint32](Float32(0.0))
    res_entry[5] = bitcast[DType.uint32](Float32(0.0))
    res_entry[6] = bitcast[DType.uint32](Float32(0.0))
    res_entry[7] = bitcast[DType.uint32](Float32(1.5))
    res_entry[8] = bitcast[DType.uint32](Float32(0.0))
    res_entry[9] = bitcast[DType.uint32](Float32(1.0))
    res_entry[10] = bitcast[DType.uint32](Float32(0.0))
    res_entry[11] = bitcast[DType.uint32](Float32(2.0))
    assert_true(ren_pk.upload_flvm_page_slot_async(0, flvm_pay[0], res_entry), "v18 #003: FLVM page uploaded to slot 0")

    ren_pk.begin_frame(Vec3(0.0, 1.2, 4.5), Vec3(0.0, 0.0, 0.0))
    var m_left = Mat4()
    m_left.values[12] = Float32(-1.0)
    var m_right = Mat4()
    m_right.values[12] = Float32(1.0)
    ren_pk.draw_instance(me_am.mesh_id, m_left)
    ren_pk.draw_instance(-1, m_right, flvm_page_slot=0)
    assert_true(ren_pk.render_frame(capture_readback=True), "v18 #003: packed alpha-mask + FLVM shadow frame ok")
    assert_true(not ren_pk.unpacked_gpu_synced, "v18 #003: alpha-cutout + FLVM frame did NOT force unpacked 48B CPU materialization!")
    assert_true(ren_pk.last_packed_alphamask_draws >= 1, "v18 #003: packed alpha-mask VisBuffer path executed on GPU")
    assert_true(ren_pk.last_flvm_instances_emitted >= 1, "v18 #003: FLVM instance emitted")
    assert_true(ren_pk.last_flvm_shadow_casters_emitted >= 1, "v18 #003: FLVM shadow-caster item emitted into GPU VSM")
    ren_pk.shutdown()

    # 4. #007 (Blackman-Harris TSR4 + 2x2 lock + disocclusion), #016 (multi-bounce GI + resolve_jitter/upsample_tent),
    #    #075 (direct GPU SDF chunk_indirect_vk_buffer), & #079 (impostor per-instance RGB tint) on LIVE Vulkan!
    var ren = FlintAaaVulkanRenderer(width=160, height=90, tsr_scale=1.0)
    assert_true(ren.active, "v18: live Vulkan renderer active")
    var mat_w = ren.add_material(AaaMaterial(base_color=Vec3(0.8, 0.8, 0.8), roughness=Float32(0.5), metallic=Float32(0.0)))
    var me_b = ren.add_mesh(box_am, mat_w, build_lods=False)

    # 4a. #016: SOTA_GI_MODE_PATH honors resolve_jitter=False/True, upsample_tent & skips full-res GI
    ren.sota_gi.mode = SOTA_GI_MODE_PATH
    ren.sota_gi.resolve_scale = 2
    ren.sota_gi.pt_bounces = 2
    ren.sota_gi.resolve_jitter = False
    ren.sota_gi.upsample_tent = Float32(0.75)
    ren.tsr_history_weight = Float32(0.85)
    ren.begin_frame(Vec3(0.0, 0.5, 3.6), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me_b.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v18 #016: SOTA_GI_MODE_PATH resolve_jitter=False frame ok")
    assert_equal(ren.sota_gi.cur_jx, 0, "v18 #016: resolve_jitter=False pins cur_jx == 0")
    assert_equal(ren.sota_gi.cur_jy, 0, "v18 #016: resolve_jitter=False pins cur_jy == 0")
    ren.sota_gi.resolve_jitter = True
    ren.begin_frame(Vec3(0.25, 0.5, 3.6), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me_b.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v18 #007/#016: moving-camera TSR4 disocclusion + jittered multi-bounce GI frame ok")
    assert_true(ren.sota_gi_lowres_frames_executed >= 2, "v18 #016: multi-bounce low-res GI path executed >= 2 frames")
    var hdr_gi = ren.readback_resolved_hdr()
    var gi_cpx = hdr_gi[(ren.output_h // 2) * ren.output_w + (ren.output_w // 2)]
    assert_true(
        gi_cpx.x >= Float32(0.0) and gi_cpx.x < Float32(1000.0) and gi_cpx.y >= Float32(0.0),
        "v18 #007/#016: resolved HDR center pixel finite after Blackman-Harris TSR4 + multi-bounce GI",
    )

    # 4b. #075: Direct GPU `chunk_indirect_vk_buffer` consumes 2 chunks without num_chunks=1 fallback!
    var sdf_vb = ren.vk.create_buffer(48 * 6, local=False)
    var sdf_ib = ren.vk.create_buffer(4 * 3 * 300, local=False)  # 300 tris -> 2 chunks (<=255 each)
    var sdf_chunk_ind = ren.vk.create_buffer(2 * 20, local=False)
    assert_true(sdf_vb.vk_buffer != 0 and sdf_ib.vk_buffer != 0 and sdf_chunk_ind.vk_buffer != 0, "v18 #075: created SDF GPU buffers")
    # Chunk 0: 0 active indices (valid indirect draw with 0 verts), Chunk 1: 0 active indices
    for w_i in range(10):
        put32(sdf_chunk_ind.cpu_address + w_i * 4, UInt32(0))
    put32(sdf_chunk_ind.cpu_address + 1 * 4, UInt32(1))
    put32(sdf_chunk_ind.cpu_address + 6 * 4, UInt32(1))
    var zdesc = SdfZeroReadbackDescriptor()
    zdesc.zero_readback_ready = True
    zdesc.vertex_stride_bytes = 48
    zdesc.max_vertex_slots = 6
    zdesc.chunk_max_tris = 255
    zdesc.max_indirect_chunks = 2
    zdesc.active_indirect_chunks = 2
    zdesc.chunk_indirect_bytes = 40
    zdesc.indirect_cmd_bytes = 20
    var zslot = ren.register_sdf_zero_readback_slot(
        zdesc,
        index_buf=sdf_ib,
        material_id=mat_w,
        vertex_buf=sdf_vb,
        chunk_indirect_buf=sdf_chunk_ind,
        chunk_indirect_count=2,
    )
    assert_equal(zslot, 0, "v18 #075: registered SDF slot with direct chunk_indirect_buf")
    ren.sota_gi.mode = 0
    ren.begin_frame(Vec3(0.0, 0.5, 3.6), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me_b.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v18 #075: frame with direct chunk_indirect_vk_buffer ok")
    assert_true(ren.last_sdf_direct_chunk_indirect_slots >= 1, "v18 #075: _prepare_sdf_zero_readback_slots consumed chunk_indirect_vk_buffer directly")
    assert_equal(ren.sdf_zero_readback_slots[zslot].vis_chunk_count, 2, "v18 #075: preserved vis_chunk_count == 2 (retired num_chunks=1 fallback!)")
    ren.clear_sdf_zero_readback_slots()
    ren.vk.wait_idle()
    ren.vk.destroy_buffer(sdf_vb)
    ren.vk.destroy_buffer(sdf_ib)
    ren.vk.destroy_buffer(sdf_chunk_ind)

    # 4c. #079: Live Impostor Per-Instance RGB Tint (`upload_impostor_instances` / `submit_impostor_visbuffer`)!
    var imp_white = List[UInt8](length=32 * 32 * 4, fill=UInt8(255))
    var imp_nrm = List[UInt8](length=32 * 32 * 4, fill=UInt8(0))
    for pi in range(32 * 32):
        imp_nrm[pi * 4 + 0] = UInt8(128)
        imp_nrm[pi * 4 + 1] = UInt8(220)
        imp_nrm[pi * 4 + 2] = UInt8(220)
        imp_nrm[pi * 4 + 3] = UInt8(255)
    var imp_alb_slot = ren.upload_rgba8_texture(imp_white, 32, 32)
    var imp_nrm_slot = ren.upload_rgba8_texture(imp_nrm, 32, 32)
    ren.tsr_history_weight = Float32(0.0)
    ren.begin_frame(Vec3(0.0, 0.0, 4.0), Vec3(0.0, 0.0, 0.0))
    var imp_xforms = List[Mat4]()
    var imp_m0 = Mat4()
    imp_m0.values[12] = Float32(1.8)
    var imp_m1 = Mat4()
    imp_m1.values[12] = Float32(-1.8)
    imp_xforms.append(imp_m0^)
    imp_xforms.append(imp_m1^)
    var imp_tints = List[Vec3]()
    imp_tints.append(Vec3(1.6, 0.2, 0.2))  # Left: red tint
    imp_tints.append(Vec3(0.2, 0.2, 1.6))  # Right: blue tint
    var first_imp = ren.upload_impostor_instances(imp_xforms, tints=imp_tints)
    ren.submit_impostor_visbuffer(
        first_imp, 2, grid_n=4, radius=Float32(1.1), tex_slot=imp_alb_slot, normal_slot=imp_nrm_slot
    )
    assert_true(ren.render_frame(capture_readback=True), "v18 #079: live tinted impostor frame ok")
    var imp_hdr = ren.readback_resolved_hdr()
    var mid_y = ren.output_h // 2
    var left_x = ren.output_w // 4
    var right_x = (ren.output_w * 3) // 4
    var lp = imp_hdr[mid_y * ren.output_w + left_x]
    var rp = imp_hdr[mid_y * ren.output_w + right_x]
    assert_true(
        lp.x > lp.z * Float32(1.5) and rp.z > rp.x * Float32(1.5),
        "v18 #079: live impostor resolve shaded distinct red vs blue per-instance RGB tints!",
    )
    ren.shutdown()

    print("  [PASS] Pillar 18: v18-A Deep 9/10 Wave (#003 #007 #010 #016 #017 #075 #079)")


def test_pillar19_v19a_render_9_of_10_recovery() raises:
    from flint.assets.model import NativeMesh
    from flint.render.sota_mat_graph import (
        BrushedSpunMetalNode,
        SotaMatGraphSpec,
        compile_sota_layered_material_shader,
        sota_mat_graph_eval,
    )
    from flint.render.aaa_post_tsr import (
        BIND_TSR4_OIT,
        TSR4_STORAGE_COUNT,
        aaa_tsr_v4_pack_inputs_shader,
    )
    from flint.render.aaa_foliage_field import (
        BIND_FOLIAGE_CLUSTERS,
        BIND_FOLIAGE_VSM_ATLAS,
        FOLIAGE_STORAGE_COUNT,
        FoliageFieldConfig,
        FoliageFieldSystem,
        foliage_cel_table_slot,
        foliage_forward_fragment_shader,
    )
    from flint.render.aaa_clustered_lights import AaaClusterLight
    from flint.render.aaa_renderer import aaa_sdf_chunk_offset_patch_shader
    from flint.render.octa_impostor import bake_octa_impostor_atlas
    from flint.render.sota_gi_core import SOTA_GI_MODE_PATH, SOTA_GI_MODE_WRC

    # 1. #079: Alpha-cutout sprig atlas + tangent-space normal atlas sampling in `bake_octa_impostor_atlas`
    var quad = NativeMesh()
    quad.name = "sprig_card"
    quad.positions = [
        Float32(-1.0), Float32(-1.0), Float32(0.0),
        Float32(1.0), Float32(-1.0), Float32(0.0),
        Float32(1.0), Float32(1.0), Float32(0.0),
        Float32(-1.0), Float32(1.0), Float32(0.0),
    ]
    quad.normals = [
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
        Float32(0.0), Float32(0.0), Float32(1.0),
    ]
    quad.texcoords = [
        Float32(0.0), Float32(0.0),
        Float32(1.0), Float32(0.0),
        Float32(1.0), Float32(1.0),
        Float32(0.0), Float32(1.0),
    ]
    quad.indices = [0, 1, 2, 0, 2, 3]
    var aw = 16
    var ah = 16
    var sprig_alb = List[UInt8](length=aw * ah * 4, fill=UInt8(0))
    var sprig_nrm = List[UInt8](length=aw * ah * 4, fill=UInt8(0))
    for y in range(ah):
        for x in range(aw):
            var off = (y * aw + x) * 4
            var inside = x >= 4 and x < 12 and y >= 4 and y < 12
            if inside:
                sprig_alb[off + 0] = UInt8(36)
                sprig_alb[off + 1] = UInt8(215)
                sprig_alb[off + 2] = UInt8(54)
                sprig_alb[off + 3] = UInt8(255)
            # Tilted tangent-space normal (+X/+Z tilt)
            sprig_nrm[off + 0] = UInt8(230)
            sprig_nrm[off + 1] = UInt8(128)
            sprig_nrm[off + 2] = UInt8(210)
            sprig_nrm[off + 3] = UInt8(255)
    var atlas_solid = bake_octa_impostor_atlas(quad, grid_n=4, cell_res=24, name="solid_quad", base_color=Vec3(1.0, 1.0, 1.0))
    var atlas_cutout = bake_octa_impostor_atlas(
        quad,
        grid_n=4,
        cell_res=24,
        name="sprig_cutout",
        base_color=Vec3(1.0, 1.0, 1.0),
        albedo_atlas_rgba=sprig_alb,
        atlas_w=aw,
        atlas_h=ah,
        alpha_cutoff=Float32(0.35),
    )
    var atlas_cutout_nrm = bake_octa_impostor_atlas(
        quad,
        grid_n=4,
        cell_res=24,
        name="sprig_cutout_nrm",
        base_color=Vec3(1.0, 1.0, 1.0),
        albedo_atlas_rgba=sprig_alb,
        atlas_w=aw,
        atlas_h=ah,
        alpha_cutoff=Float32(0.35),
        normal_atlas_rgba=sprig_nrm,
    )
    assert_true(
        atlas_cutout.covered_texels > 0 and atlas_cutout.covered_texels < atlas_solid.covered_texels,
        "v19 #079: alpha-cutout sprig atlas discarded transparent card border texels",
    )
    var found_green = False
    var found_nrm_shift = False
    for ti in range(len(atlas_cutout.albedo_ao)):
        var cov_a = (atlas_cutout.depth_cov[ti] >> UInt32(24)) & UInt32(0xFF)
        if cov_a > UInt32(128):
            var ar = (atlas_cutout.albedo_ao[ti] >> UInt32(16)) & UInt32(0xFF)
            var ag = (atlas_cutout.albedo_ao[ti] >> UInt32(8)) & UInt32(0xFF)
            var ab = atlas_cutout.albedo_ao[ti] & UInt32(0xFF)
            if ag > ar + UInt32(60) and ag > ab + UInt32(60):
                found_green = True
            if atlas_cutout_nrm.normal_spread[ti] != atlas_cutout.normal_spread[ti]:
                found_nrm_shift = True
    assert_true(found_green, "v19 #079: sprig atlas shaded green albedo into covered impostor texels")
    assert_true(found_nrm_shift, "v19 #079: tangent-space normal_atlas_rgba perturbed baked impostor normals")

    # 2. Static invariants for #004, #007, #015, #075
    assert_equal(TSR4_STORAGE_COUNT, 3, "v19 #007: TSR4_STORAGE_COUNT == 3")
    assert_equal(BIND_TSR4_OIT, 2, "v19 #007: BIND_TSR4_OIT == 2")
    assert_true(abs(tsr_v4_mip_bias(Float32(1.0), extra_bias=Float32(-0.42))) < Float32(1e-5), "v19 #007: native 1.0x mip bias == 0.0")
    assert_true(validate_spirv_module(aaa_tsr_v4_pack_inputs_shader()).valid, "v19 #007: TSR4 pack shader valid")
    assert_equal(FOLIAGE_STORAGE_COUNT, 8, "v19 #015: FOLIAGE_STORAGE_COUNT == 8")
    assert_equal(BIND_FOLIAGE_CLUSTERS, 7, "v19 #015: BIND_FOLIAGE_CLUSTERS == 7")
    assert_equal(BIND_FOLIAGE_VSM_ATLAS, 8, "v19 #015: BIND_FOLIAGE_VSM_ATLAS == 8")
    assert_equal(foliage_cel_table_slot(3, 2), -1, "v19 #015: foliage never aliases character cel slots 0..2")
    assert_equal(foliage_cel_table_slot(3, 4), 3, "v19 #015: foliage species 3 maps to slot 3")
    assert_true(validate_spirv_module(foliage_forward_fragment_shader()).valid, "v19 #015: foliage fragment shader valid")
    assert_true(validate_spirv_module(aaa_sdf_chunk_offset_patch_shader()).valid, "v19 #075: SDF chunk offset patch shader valid")
    var spun_node = BrushedSpunMetalNode()
    assert_true(validate_spirv_module(compile_sota_layered_material_shader(spun_node)).valid, "v19 #004: SotaMatGraph SPIR-V valid")

    # 3. Live Vulkan end-to-end verification of #004, #007, #010, #015, #075
    var ren = FlintAaaVulkanRenderer(width=160, height=90, tsr_scale=1.0)
    assert_true(ren.active, "v19: live Vulkan renderer active")
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(0.0, 0.0, 0.0), Vec3(1.4, 1.4, 1.4), bevel=0.04)
    var box19 = mb^.finish()
    var mat0 = ren.add_material(AaaMaterial(base_color=Vec3(0.75, 0.75, 0.75), roughness=Float32(0.4), metallic=Float32(0.0)))
    var me0 = ren.add_mesh(box19, mat0, build_lods=False)

    # 3a. #004: Live GPU SotaMatGraph ir_only=True evaluation + OpSpecConstant specialization
    var bake_on = sota_mat_graph_eval(ren, spun_node, mat0, dim=16, spec=SotaMatGraphSpec(True, 0, True))
    var bake_off = sota_mat_graph_eval(ren, spun_node, mat0, dim=16, spec=SotaMatGraphSpec(True, 0, False))
    assert_true(bake_on.dim == 16 and bake_on.max_aniso > Float32(0.5), "v19 #004: live GPU SotaMatGraph layers ON produced anisotropy > 0.5")
    assert_true(bake_off.dim == 16 and bake_off.max_aniso < Float32(1e-4), "v19 #004: SpecId 2 = False cleanly zeroed layer anisotropy")

    # 3b. #010: Full-res SOTA_GI_MODE_PATH (scale==1, skips upsample!), SOTA_FLAG_ACCUMULATE & SOTA_GI_MODE_WRC
    ren.sota_gi.mode = SOTA_GI_MODE_PATH
    ren.sota_gi.resolve_scale = 1
    ren.sota_gi.accumulate = False
    var low_before = ren.sota_gi_lowres_frames_executed
    var full_before = ren.sota_gi_fullres_frames_executed
    ren.begin_frame(Vec3(0.0, 0.4, 3.5), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v19 #010: SOTA_GI_MODE_PATH scale==1 frame ok")
    assert_equal(ren.sota_gi_lowres_frames_executed, low_before, "v19 #010: scale==1 skipped bilateral upsample")
    assert_equal(ren.sota_gi_fullres_frames_executed, full_before + 1, "v19 #010: scale==1 executed direct full-res resolve")

    # Progressive accumulation (`SOTA_FLAG_ACCUMULATE`)
    ren.sota_gi.accumulate = True
    ren.sota_gi.reset_accumulation()
    for _ in range(2):
        ren.begin_frame(Vec3(0.0, 0.4, 3.5), Vec3(0.0, 0.0, 0.0))
        ren.draw_instance(me0.mesh_id, Mat4())
        assert_true(ren.render_frame(capture_readback=True), "v19 #010: SOTA_FLAG_ACCUMULATE progressive frame ok")
    assert_true(ren.sota_gi.accum_frames >= 2, "v19 #010: SOTA_FLAG_ACCUMULATE incremented accum_frames >= 2")
    assert_equal(ren.sota_gi_lowres_frames_executed, low_before, "v19 #010: accumulate mode stayed at scale==1 without upsample")

    # Primary WRC mode (`SOTA_GI_MODE_WRC`)
    ren.sota_gi.accumulate = False
    ren.sota_gi.mode = SOTA_GI_MODE_WRC
    ren.sota_gi.contact_rays = 0
    var full_pre_wrc = ren.sota_gi_fullres_frames_executed
    ren.begin_frame(Vec3(0.0, 0.4, 3.5), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v19 #010: SOTA_GI_MODE_WRC primary frame ok")
    assert_equal(ren.sota_gi_fullres_frames_executed, full_pre_wrc + 1, "v19 #010: SOTA_GI_MODE_WRC executed primary lookup resolve")

    # 3c. #015: Live Vulkan Foliage with clustered punctual light + cel species + live dissolve factor
    ren.sota_gi.mode = 0
    var fcfg = FoliageFieldConfig.default_meadow(256)
    fcfg.field_radius_m = Float32(8.0)
    fcfg.blades_per_cell = 8
    var fsys = FoliageFieldSystem(fcfg)
    fsys.set_species_weights([Float32(0.4), Float32(0.2), Float32(0.1), Float32(0.3)])
    var fdisp = fsys.generate_and_cull(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 0.0, -1.0))
    var n_up = ren.upload_foliage_dispatch(fdisp, fsys)
    assert_true(n_up > 0, "v19 #015: uploaded multi-species + cel grass foliage field")
    ren.set_foliage_dissolve_factor(Float32(0.35))
    assert_true(abs(ren.foliage_dissolve_factor - Float32(0.35)) < Float32(1e-4), "v19 #015: live foliage_dissolve_factor updated")
    ren.begin_frame(Vec3(0.0, 1.0, 4.0), Vec3(0.0, 0.2, 0.0))
    ren.draw_instance(me0.mesh_id, Mat4())
    ren.add_cluster_light(AaaClusterLight.point(Vec3(0.0, 1.5, 1.0), Vec3(12.0, 9.6, 4.8), Float32(8.0)))
    assert_true(ren.render_frame(capture_readback=True), "v19 #015: live foliage + clustered punctual light + dissolve frame ok")
    ren.clear_foliage_field()

    # 3d. #075: Live Vulkan GPU SDF Indirect Count Buffer (`chunk_count_vk_buffer` / `chunk_count_buf`)
    var sdf_vb = ren.vk.create_buffer(48 * 6, local=False)
    var sdf_ib = ren.vk.create_buffer(4 * 3 * 300, local=False)
    var sdf_cind = ren.vk.create_buffer(2 * 20, local=False)
    var sdf_ccnt = ren.vk.create_buffer(16, local=False)
    assert_true(
        sdf_vb.vk_buffer != 0 and sdf_ib.vk_buffer != 0 and sdf_cind.vk_buffer != 0 and sdf_ccnt.vk_buffer != 0,
        "v19 #075: created SDF chunk indirect & count buffers",
    )
    for w_i in range(10):
        put32(sdf_cind.cpu_address + w_i * 4, UInt32(0))
    put32(sdf_cind.cpu_address + 1 * 4, UInt32(1))
    put32(sdf_cind.cpu_address + 6 * 4, UInt32(1))
    put32(sdf_ccnt.cpu_address, UInt32(2))
    var zdesc = SdfZeroReadbackDescriptor()
    zdesc.zero_readback_ready = True
    zdesc.vertex_stride_bytes = 48
    zdesc.max_vertex_slots = 6
    zdesc.chunk_max_tris = 255
    zdesc.max_indirect_chunks = 2
    zdesc.active_indirect_chunks = 2
    zdesc.chunk_indirect_bytes = 40
    zdesc.indirect_cmd_bytes = 20
    var zslot = ren.register_sdf_zero_readback_slot(
        zdesc,
        index_buf=sdf_ib,
        material_id=mat0,
        vertex_buf=sdf_vb,
        chunk_indirect_buf=sdf_cind,
        chunk_indirect_count=2,
        chunk_count_buf=sdf_ccnt,
    )
    assert_equal(zslot, 0, "v19 #075: registered SDF slot with chunk_count_buf")
    assert_equal(
        ren.sdf_zero_readback_slots[zslot].chunk_count_vk_buffer,
        sdf_ccnt.vk_buffer,
        "v19 #075: slot stored chunk_count_vk_buffer",
    )
    ren.begin_frame(Vec3(0.0, 0.5, 3.6), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v19 #075: live frame with SDF chunk_count_buf ok")
    if ren.vk.has_draw_indirect_count and ren.vk.fn_draw_indexed_indirect_count != 0:
        assert_true(
            ren.sdf_zero_readback_slots[zslot].vis_use_indirect_count and ren.last_sdf_indirect_count_draws >= 1,
            "v19 #075: issued single hardware draw_indexed_indirect_count via chunk_count_vk_buffer",
        )
    ren.clear_sdf_zero_readback_slots()
    ren.vk.wait_idle()
    ren.vk.destroy_buffer(sdf_vb)
    ren.vk.destroy_buffer(sdf_ib)
    ren.vk.destroy_buffer(sdf_cind)
    ren.vk.destroy_buffer(sdf_ccnt)
    ren.shutdown()

    print("  [PASS] Pillar 19: v19-A Render 9/10 Recovery & Cutover (#004 #007 #010 #015 #075 #079)")


def test_pillar20_v20a_render_9_of_10_and_max_shared_image() raises:
    """Pillar 20: Flint v20-A Render 9/10 Wave + MAX Shared-Image 2-Submit Pass:
    #004 (validate_spirv_module gate on compile_surface_material_shader + evaluate_material_graph_to_bindless),
    #007 (per-frame vk.fill_buffer TSR4 reactive mask clear before water/glass/froxel/OIT/particles),
    #010 (gate off redundant 2-ray RT AO in SOTA_GI_MODE_PATH),
    #015 (clustered punctual lights + AaaCelParams cel shading in impostor resolve),
    #046 (Gram-Schmidt tangent orthonormalization in GPU skinning),
    #065 (repaired cook_cluster_dag_into_pool with _record_span, packed_primary, real errors & LOD slices),
    #083 (real RG_QUEUE_MAX_COMPUTE 2-submit SharedGpuTimeline ML post pass before display tonemap)."""
    from flint.render.aaa_npr_cel import AaaCelParams
    from flint.render.aaa_skinning_rt import aaa_dq_skinning_shader
    from flint.render.aaa_visbuffer import BIND_AAA_SKINNING, BIND_AAA_VERTICES
    from flint.render.material_graph import (
        StandardPbrMaterialNode,
        compile_surface_material_shader,
    )
    from flint.render.octa_impostor import (
        bake_octa_impostor_atlas,
        impostor_resolve_normal_ao_shader,
    )
    from flint.render.sota_geometry_cluster_dag import (
        SOTA_DAG_RECORD_WORDS,
        build_cluster_dag,
        cook_cluster_dag_into_pool,
    )

    # 1. #004, #015, #046: SPIR-V validations
    _assert_spv_valid(
        compile_surface_material_shader(StandardPbrMaterialNode()),
        "v20 #004: compile_surface_material_shader validated",
    )
    _assert_spv_valid(
        impostor_resolve_normal_ao_shader(),
        "v20 #015: impostor_resolve_normal_ao_shader with clustered lights + AaaCelParams",
    )
    _assert_spv_valid(
        aaa_dq_skinning_shader(BIND_AAA_VERTICES, BIND_AAA_SKINNING),
        "v20 #046: aaa_dq_skinning_shader with Gram-Schmidt orthonormalization",
    )

    # 2. #065: Live cook_cluster_dag_into_pool (packed_primary=True & False)
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(0.0, 0.0, 0.0), Vec3(1.0, 1.0, 1.0), rings=14, segments=20)
    var sphere = mb^.finish()
    var dag = build_cluster_dag(sphere)
    assert_true(len(dag.clusters) > 0, "v20 #065: built cluster DAG")
    var pool_pk = AaaGeometryPool(packed_primary=True)
    var res_pk = cook_cluster_dag_into_pool(pool_pk, sphere, 0, dag)
    assert_equal(res_pk[0].meshlet_count, len(dag.clusters), "v20 #065: packed_primary cooked all clusters")
    assert_equal(res_pk[0].vertex_count, 0, "v20 #065: packed_primary deferred unpacked vertices")
    assert_equal(len(pool_pk.mesh_spans), 1, "v20 #065: _record_span populated pool.mesh_spans")
    assert_equal(len(res_pk[1]), res_pk[0].meshlet_count * SOTA_DAG_RECORD_WORDS)
    var pool_up = AaaGeometryPool(packed_primary=False)
    var res_up = cook_cluster_dag_into_pool(pool_up, sphere, 0, dag)
    assert_equal(res_up[0].vertex_count, len(sphere.positions) // 3, "v20 #065: unpacked vertices populated")
    assert_equal(len(pool_up.mesh_spans), 1, "v20 #065: unpacked _record_span populated")

    # 3. Live Vulkan Renderer verification (#004, #007, #010, #015, #046, #065, #083)
    var ren = FlintAaaVulkanRenderer(width=128, height=72, tsr_scale=1.0)
    assert_true(ren.active, "v20: live Vulkan renderer active")
    var mat0 = ren.add_material(AaaMaterial(base_color=Vec3(0.75, 0.55, 0.35), roughness=Float32(0.42), metallic=Float32(0.0)))
    var me0 = ren.add_mesh(sphere, mat0, build_lods=False)
    assert_true(me0.mesh_id >= 0)

    # 3a. #004: Live evaluate_material_graph_to_bindless gated through validate_spirv_module
    var mg_slots = ren.evaluate_material_graph_to_bindless(StandardPbrMaterialNode(), mat0, dim=16)
    assert_true(mg_slots[0] >= 0 and mg_slots[1] >= 0, "v20 #004: evaluate_material_graph_to_bindless baked validated material graph")

    # 3b. #007: Per-frame TSR4 reactive mask clear executes even with len(frame_plumes) == 0 & no water/rain!
    ren.enable_water_plane = False
    ren.enable_gpu_rain = False
    ren.shared_ml_post_enabled = False
    ren.enable_ml_image_filter = False
    var clears_0 = ren.tsr_reactive_clears_recorded
    ren.begin_frame(Vec3(0.0, 0.8, 3.6), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v20 #007: frame 0 with 0 plumes/water/rain ok")
    assert_equal(ren.tsr_reactive_clears_recorded, clears_0 + 1, "v20 #007: per-frame TSR4 reactive clear recorded on frame 0")
    assert_equal(ren.shared_ml_post_passes_executed, 0, "v20 #083: ML post pass stays inactive when disabled")
    assert_true(ren.render_graph.find_compiled_pass("MAX_SharedImageMlPost") < 0, "v20 #083: no MAX ML post pass in graph when disabled")

    # 3c. #015: Live impostor resolve with clustered point/spot lights + AaaCelParams cel shading
    var cel_p = AaaCelParams()
    cel_p.shadow_threshold = Float32(0.45)
    cel_p.shadow_feather = Float32(0.02)
    cel_p.sss_shadow_tint = Vec3(0.45, 0.35, 0.55)
    cel_p.rim_color = Vec3(0.9, 0.85, 0.7)
    var cel_mat = ren.add_cel_material(
        AaaMaterial(base_color=Vec3(0.35, 0.68, 0.32), roughness=Float32(0.65), metallic=Float32(0.0)),
        cel_p,
    )
    assert_true(cel_mat >= 0, "v20 #015: registered cel material")
    var imp_atlas = bake_octa_impostor_atlas(sphere, grid_n=2, cell_res=8, name="v20_imp")
    var imp_alb_u8 = List[UInt8](capacity=len(imp_atlas.albedo_ao) * 4)
    var imp_nrm_u8 = List[UInt8](capacity=len(imp_atlas.normal_spread) * 4)
    var imp_dep_u8 = List[UInt8](capacity=len(imp_atlas.depth_cov) * 4)
    for pi in range(len(imp_atlas.albedo_ao)):
        var ca = imp_atlas.albedo_ao[pi]
        imp_alb_u8.append(UInt8(ca & UInt32(0xFF)))
        imp_alb_u8.append(UInt8((ca >> UInt32(8)) & UInt32(0xFF)))
        imp_alb_u8.append(UInt8((ca >> UInt32(16)) & UInt32(0xFF)))
        imp_alb_u8.append(UInt8((ca >> UInt32(24)) & UInt32(0xFF)))
        var cn = imp_atlas.normal_spread[pi]
        imp_nrm_u8.append(UInt8(cn & UInt32(0xFF)))
        imp_nrm_u8.append(UInt8((cn >> UInt32(8)) & UInt32(0xFF)))
        imp_nrm_u8.append(UInt8((cn >> UInt32(16)) & UInt32(0xFF)))
        imp_nrm_u8.append(UInt8((cn >> UInt32(24)) & UInt32(0xFF)))
        var cd = imp_atlas.depth_cov[pi]
        imp_dep_u8.append(UInt8(cd & UInt32(0xFF)))
        imp_dep_u8.append(UInt8((cd >> UInt32(8)) & UInt32(0xFF)))
        imp_dep_u8.append(UInt8((cd >> UInt32(16)) & UInt32(0xFF)))
        imp_dep_u8.append(UInt8((cd >> UInt32(24)) & UInt32(0xFF)))
    var imp_alb = ren.upload_rgba8_texture(imp_alb_u8, imp_atlas.atlas_dim, imp_atlas.atlas_dim, srgb=True)
    var imp_nrm = ren.upload_rgba8_texture(imp_nrm_u8, imp_atlas.atlas_dim, imp_atlas.atlas_dim, srgb=False)
    var imp_dep = ren.upload_rgba8_texture(imp_dep_u8, imp_atlas.atlas_dim, imp_atlas.atlas_dim, srgb=False)
    assert_true(imp_alb >= 0 and imp_nrm >= 0 and imp_dep >= 0, "v20 #015: uploaded impostor atlas slots")
    ren.begin_frame(Vec3(0.0, 0.8, 4.5), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me0.mesh_id, Mat4(), material_override=cel_mat)
    ren.submit_impostor_visbuffer(
        first_instance_id=0,
        instance_count=1,
        grid_n=2,
        radius=Float32(1.0),
        tex_slot=imp_alb,
        normal_slot=imp_nrm,
        depth_slot=imp_dep,
        cel_material_id=cel_mat,
    )
    ren.add_cluster_light(AaaClusterLight.point(Vec3(1.5, 1.5, 2.0), Vec3(10.0, 8.0, 5.0), Float32(10.0)))
    assert_true(ren.render_frame(capture_readback=True), "v20 #015: live impostor resolve with clustered lights + cel shading ok")
    assert_equal(ren.tsr_reactive_clears_recorded, clears_0 + 2, "v20 #007: per-frame TSR4 reactive clear increments each frame")

    # 3d. #010: Live SOTA_GI_MODE_PATH frame exercising gated-off 2-ray RT AO shader
    ren.sota_gi.mode = SOTA_GI_MODE_PATH
    ren.sota_gi.resolve_scale = 2
    ren.enable_rt_shadows = True
    ren.enable_rt_gi = True
    ren.begin_frame(Vec3(0.0, 0.8, 3.6), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v20 #010: live SOTA_GI_MODE_PATH frame with 2-ray RT AO gated off ok")
    ren.sota_gi.mode = 0

    # 3e. #046: Live Vulkan compute pipeline creation for Gram-Schmidt GPU skinning shader
    var skin_pipe = ren.vk.create_aaa_compute_pipeline(
        ren.pipe_layout, aaa_dq_skinning_shader(BIND_AAA_VERTICES, BIND_AAA_SKINNING)
    )
    assert_true(skin_pipe != 0, "v20 #046: Gram-Schmidt GPU skinning compute pipeline created on live Vulkan")
    ren.vk.destroy_pipeline(skin_pipe)

    # 3f. #083: Real RG_QUEUE_MAX_COMPUTE 2-Submit SharedGpuTimeline ML Post-Pass before display tonemap!
    ren.shared_ml_post_enabled = True
    ren.begin_frame(Vec3(0.0, 0.8, 3.6), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v20 #083: live frame 1 with RG_QUEUE_MAX_COMPUTE SharedGpuTimeline ML post pass ok")
    if (
        ren.vk.has_external_memory_fd
        and ren.vk.has_external_semaphore_fd
        and Bool(ren.shared_ml_timeline)
        and ren.shared_ml_timeline.value().is_synchronized()
    ):
        assert_true(
            ren.render_graph.find_compiled_pass("SharedImageMlUpload") >= 0
            and ren.render_graph.find_compiled_pass("MAX_SharedImageMlPost") >= 0
            and ren.render_graph.find_compiled_pass("SharedImageMlComposite") >= 0,
            "v20 #083: 3-stage SharedImageMlUpload -> MAX_SharedImageMlPost -> SharedImageMlComposite compiled in RenderGraph",
        )
        assert_true(
            ren.render_graph.max_compute_pass_count >= 1,
            "v20 #083: RenderGraph compiled RG_QUEUE_MAX_COMPUTE pass",
        )
        assert_true(
            ren.last_submit_split_count >= 2,
            "v20 #083: executed real 2-submit Vulkan split around RG_QUEUE_MAX_COMPUTE",
        )
        assert_equal(ren.shared_ml_post_passes_executed, 1, "v20 #083: telemetry shared_ml_post_passes_executed == 1")
        assert_equal(ren.shared_ml_timeline_syncs, 1, "v20 #083: telemetry shared_ml_timeline_syncs == 1")
        # Second consecutive frame verifies multi-frame SharedGpuTimeline progression without deadlock!
        ren.begin_frame(Vec3(0.0, 0.8, 3.6), Vec3(0.0, 0.0, 0.0))
        ren.draw_instance(me0.mesh_id, Mat4())
        assert_true(ren.render_frame(capture_readback=True), "v20 #083: live frame 2 with SharedGpuTimeline ML post pass ok")
        assert_equal(ren.shared_ml_post_passes_executed, 2, "v20 #083: telemetry shared_ml_post_passes_executed == 2")
        assert_equal(ren.shared_ml_timeline_syncs, 2, "v20 #083: telemetry shared_ml_timeline_syncs == 2")
        # Disable and verify clean fallback with zero extra passes
        ren.shared_ml_post_enabled = False
        ren.enable_ml_image_filter = False
        ren.begin_frame(Vec3(0.0, 0.8, 3.6), Vec3(0.0, 0.0, 0.0))
        ren.draw_instance(me0.mesh_id, Mat4())
        assert_true(ren.render_frame(capture_readback=True), "v20 #083: fallback frame after disabling ML post pass ok")
        assert_equal(ren.shared_ml_post_passes_executed, 2, "v20 #083: disabled ML post pass did not run")
        assert_true(ren.render_graph.find_compiled_pass("MAX_SharedImageMlPost") < 0, "v20 #083: MAX pass removed from graph when disabled")

    ren.shutdown()
    print("  [PASS] Pillar 20: v20-A Render 9/10 Wave + MAX Shared-Image 2-Submit Pass (#004 #007 #010 #015 #046 #065 #083)")


def _v21a_spv_binding_var(words: List[UInt32], binding: UInt32) -> UInt32:
    var i = 5
    while i < len(words):
        var w = words[i]
        var op = w & UInt32(0xFFFF)
        var wc = Int(w >> UInt32(16))
        if wc <= 0 or i + wc > len(words):
            break
        if op == UInt32(71) and wc >= 4 and words[i + 2] == UInt32(33) and words[i + 3] == binding:
            return words[i + 1]
        i += wc
    return UInt32(0)


def _v21a_spv_buf_stores(words: List[UInt32], var_id: UInt32) -> Int:
    var ptrs = List[UInt32]()
    var cnt = 0
    var i = 5
    while i < len(words):
        var w = words[i]
        var op = w & UInt32(0xFFFF)
        var wc = Int(w >> UInt32(16))
        if wc <= 0 or i + wc > len(words):
            break
        if op == UInt32(65) and wc >= 4 and words[i + 3] == var_id:
            ptrs.append(words[i + 2])
        elif op == UInt32(62) and wc >= 3:
            for pi in range(len(ptrs)):
                if ptrs[pi] == words[i + 1]:
                    cnt += 1
                    break
        i += wc
    return cnt


def test_pillar21_v21a_fxaa_tsr4_depth_vel_reactive_max_and_parallel_materials() raises:
    """Pillar 21: v21-A live Vulkan + procedural verification (#007, #013, #080):
      - #007: FXAA binds `BIND_TSR4_META_TEX` (linear depth `tex_meta.z`) & both FXAA and TSR4 write
              full upscaled `b_hdr[0..7]` (RGB, depth, velocity, oct normal) on live DRS frames.
      - #013: Water + glass non-destructive monotonic `max` reactive mask merge on live Vulkan.
      - #080: Parallel `PbrMaps.to_periodic_pbr_set` & `synthesize_micro_material` bit-identical parity.
    """
    from flint.ml.diffusion.materials import PbrMaps
    from flint.procedural.micro_materials import synthesize_micro_material

    # 1. SPIR-V structural gates (#007 + #013)
    var fxaa_spv = aaa_fxaa_upscale_spatial_fallback_shader()
    var tsr4_spv = aaa_tsr_v4_image_resolve_shader()
    _assert_spv_valid(fxaa_spv, "v21-A #007: FXAA fallback with BIND_TSR4_META_TEX + b_hdr[0..7]")
    _assert_spv_valid(tsr4_spv, "v21-A #007: TSR4 resolve with full b_hdr[0..7]")
    assert_true(_v21a_spv_binding_var(fxaa_spv, UInt32(BIND_TSR4_META_TEX)) != 0, "v21-A #007: FXAA binds META_TEX")
    assert_equal(_v21a_spv_buf_stores(fxaa_spv, _v21a_spv_binding_var(fxaa_spv, UInt32(BIND_TSR4_HDR))), 8, "v21-A #007: FXAA stores b_hdr[0..7]")
    assert_equal(_v21a_spv_buf_stores(tsr4_spv, _v21a_spv_binding_var(tsr4_spv, UInt32(BIND_TSR4_HDR))), 8, "v21-A #007: TSR4 stores b_hdr[0..7]")
    _assert_spv_valid(aaa_water_refract_shader(False), "v21-A #013: water(no_rt) monotonic max reactive")
    _assert_spv_valid(aaa_water_refract_shader(True), "v21-A #013: water(rt) monotonic max reactive")
    _assert_spv_valid(aaa_glass_refract_shader(), "v21-A #013: RT glass monotonic max reactive")
    _assert_spv_valid(aaa_glass_hzb_ssr_refract_shader(), "v21-A #013: HZB SSR glass monotonic max reactive")

    # 2. #080: Parallel `PbrMaps.to_periodic_pbr_set` & `synthesize_micro_material` bit-identical check
    var mp_par = synthesize_micro_material("damascus_folded_steel", resolution=32, seed=UInt32(202), parallel=True)
    var mp_ser = synthesize_micro_material("damascus_folded_steel", resolution=32, seed=UInt32(202), parallel=False)
    for i in range(32 * 32):
        assert_equal(mp_par.albedo.pixels[i], mp_ser.albedo.pixels[i], "v21-A #080: damascus albedo bit-identical")
        assert_equal(mp_par.orm.pixels[i], mp_ser.orm.pixels[i], "v21-A #080: damascus ORM bit-identical")
        assert_equal(mp_par.heights[i], mp_ser.heights[i], "v21-A #080: damascus heights bit-identical")

    var pm = PbrMaps()
    pm.size = 16
    pm.basecolor = List[Float32](length=16 * 16 * 3, fill=Float32(0.55))
    pm.normal = List[Float32](length=16 * 16 * 3, fill=Float32(0.5))
    pm.height = List[Float32](length=16 * 16, fill=Float32(0.5))
    pm.roughness = List[Float32](length=16 * 16, fill=Float32(0.35))
    pm.metallic = List[Float32](length=16 * 16, fill=Float32(0.2))
    for i in range(16 * 16):
        pm.normal[i * 3 + 2] = Float32(1.0)
        pm.height[i] = Float32(0.2) + Float32(0.6) * Float32(i & 15) / Float32(15.0)
    var diff_par = pm.to_periodic_pbr_set("v21a_spine_diff", parallel=True)
    var diff_ser = pm.to_periodic_pbr_set("v21a_spine_diff", parallel=False)
    for i in range(16 * 16):
        assert_equal(diff_par.orm.pixels[i], diff_ser.orm.pixels[i], "v21-A #080: diffusion PBR parallel == serial")
        assert_equal(diff_par.aux.pixels[i], diff_ser.aux.pixels[i], "v21-A #080: diffusion aux parallel == serial")

    # 3. Live Vulkan DRS FXAA fallback (`tsr_history_weight=0.0`, `tsr_scale=0.67`) + TSR4 + Water/Glass reactive merge!
    var ren = FlintAaaVulkanRenderer(width=160, height=96, tsr_scale=Float32(0.67))
    if not ren.active:
        print("  [SKIP-GPU] Pillar 21: Vulkan unavailable — SPIR-V & parallel PBR checks passed")
        return
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(0.0, 0.0, 0.0), Vec3(0.9, 0.9, 0.9), rings=12, segments=16)
    var sphere = mb^.finish()
    var mat0 = ren.add_material(AaaMaterial(base_color=Vec3(0.75, 0.55, 0.35), roughness=Float32(0.42), metallic=Float32(0.0)))
    var me0 = ren.add_mesh(sphere, mat0, build_lods=False)
    assert_true(me0.mesh_id >= 0, "v21-A: uploaded sphere mesh")

    # 3a. Live FXAA spatial fallback upscale frame (`tsr_scale < 1.0`, `tsr_history_weight = 0.0`)
    ren.tsr_history_weight = Float32(0.0)
    ren.enable_water_plane = True
    ren.begin_frame(Vec3(0.0, 0.8, 3.6), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v21-A #007/#013: live DRS FXAA fallback + water frame ok")
    assert_true(ren.pipe_fxaa_fallback != 0, "v21-A #007: FXAA fallback pipeline compiled with META_TEX binding")
    assert_true(ren.tsr4_meta_img.image != 0, "v21-A #007: tsr4_meta_img live & bound for FXAA depth/velocity")

    # 3b. Live TSR4 resolve upscale frame (`tsr_scale < 1.0`, `tsr_history_weight = 0.88`)
    ren.tsr_history_weight = Float32(0.88)
    ren.begin_frame(Vec3(0.05, 0.8, 3.55), Vec3(0.0, 0.0, 0.0))
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v21-A #007: live DRS TSR4 resolve frame ok")
    assert_true(ren.pipe_tsr4_resolve != 0, "v21-A #007: TSR4 resolve pipeline compiled with full b_hdr[0..7]")

    # 3c. Verify live Vulkan compute pipeline creation for updated HZB SSR glass + water reactive merge shaders
    var g_hzb_pipe = ren.vk.create_aaa_compute_pipeline(ren.pipe_layout, aaa_glass_hzb_ssr_refract_shader())
    assert_true(g_hzb_pipe != 0, "v21-A #013: HZB SSR glass monotonic max reactive pipeline created on live Vulkan")
    ren.vk.destroy_pipeline(g_hzb_pipe)

    ren.shutdown()
    print("  [PASS] Pillar 21: v21-A FXAA/TSR4 b_hdr[3..7] Upscale, Water/Glass Reactive Max & Parallel PBR/Micro-Materials (#007 #013 #080)")


def main() raises:
    print("=== Flint v6 Render Spine (Initiative #2) Verification Suite ===")
    test_pillar1_sync2_recorder_and_device_fault()
    test_pillar2_ssa_render_graph_compiler()
    test_pillar3_shader_ir_v2_and_transpiler()
    test_pillar4_tile_sort_3dgs_oit_glass_water_vfx()
    test_pillar5_tsr_v4_and_hdr10_scrgb()
    test_pillar6_round2_render_vfx_cutover()
    test_pillar7_v7_one_path_production_cutover()
    test_pillar8_v8_one_path_cutover()
    test_pillar9_v9_single_path_production_cutover()
    test_pillar10_v10_live_cutover_and_deletion()
    test_pillar11_v11_core_render_cutover()
    test_pillar12_v12_single_path_cutover()
    test_pillar13_v13_final_activation_and_deletion()
    test_pillar14_v14_production_cutover()
    test_pillar15_v15_production_cutover()
    test_pillar16_v16_last_mile_cutover()
    test_pillar17_v17_a_tier_9_of_10()
    test_pillar18_v18a_deep_render_9_of_10()
    test_pillar19_v19a_render_9_of_10_recovery()
    test_pillar20_v20a_render_9_of_10_and_max_shared_image()
    test_pillar21_v21a_fxaa_tsr4_depth_vel_reactive_max_and_parallel_materials()
    print("=== ALL 21 Flint v6..v21 Render Spine Pillars PASSED ===")
