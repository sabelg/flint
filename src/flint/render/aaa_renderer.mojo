"""Unified Vulkan 1.3/1.4 Hardware AAA Renderer (`FlintAaaVulkanRenderer`, `aaa_renderer.mojo`).

Integrates all 4 Milestones of the Flint Vulkan-Only 100% AAA Plan:
  - Milestone 1 (`V12`): `VK_KHR_dynamic_rendering` 64-Bit Visibility Buffer (`R32G32_UINT` +
    Reverse-Z `D32_SFLOAT`), 64v/124t GPU Meshlet `Hi-Z` + Normal-Cone Culling (`vkCmdDrawIndirectCount`),
    Analytic 3-Ray Differential `ddx/ddy` Barycentrics & Bindless `16x` Aniso `BC7 / BC5 / BC6H` TMU Sampling.
  - Milestone 2 (`V13`): Enterprise Multi-Lobe BSDF (Fdez-Aguera / Kulla-Conty Multi-Scatter GGX,
    Clearcoat, Dual-UV `RNM` Micro-Detail, Thin-Film Iridescence, Charlie Sheen, Burley SSS) &
    `16,384 x 16,384` Demand-Paged Virtual Shadow Maps (`VSM`) + Blocker-Search `PCSS`.
  - Milestone 3 (`V14`): Hardware `VK_KHR_acceleration_structure` (`BLAS`/`TLAS`) & `SPV_KHR_ray_query`
    Contact Shadows, Reflections, Split-Sum `BC6H` Cubemaps, 2-Bounce Lumen Surface-Cache GI & `SVGF`.
  - Milestone 4 (`V15`): Disocclusion-Reactive `FlintTSR v2` (`50% -> 100%/4K`), Per-Pixel 4-Node
    Exact `OIT` + 6-Way Lightmapped Beer-Powder Smoke, Declarative `VK_KHR_synchronization2` `AaaRenderGraph`
    with `OffsetAllocator` Aliasing, Async Compute Side-Queue Support & `AgX / HDR10 PQ / Metrology` Output.
"""
from std.collections import Dict
from std.ffi import external_call
from std.math import cos, exp2, floor, isfinite, log2, max, min, sin, sqrt, tan
from std.memory import bitcast
from flint.core.jobs import JobPool, run_parallel_ctx
from flint.core.math import Vec3
from flint.core.transform import Mat4
from flint.platform.os import env_flag, get_time
from flint.assets.hdr_image import HdrImage
from flint.assets.model import NativeMesh, NativeModel, NativeTexture
from flint.render.swapchain_surface import SwapchainSurface
from flint.assets.bc_compress import (
    bake_toksvig_normal_orm_pyramid,
    downsample_argb_2x,
    downsample_normals_2x,
    encode_bc5_normals,
    encode_bc6h_hdr,
    encode_bc7_rgba,
)
from flint.assets.meshlet import (
    AAA_VERTEX_BYTES,
    AAA_VERTEX_WORDS,
    AAA_MESHLET_WORDS,
    AaaGeometryPool,
    CookedMeshEntry,
    GeomMeshSpan,
    MeshLodSlice,
    MeshletCluster,
    PackedMeshlet,
    f32_to_uf16_bits,
)
from flint.render.aaa_gpu_robustness import (
    AaaDynamicResolution,
    AaaGpuRobustness,
    Bc7MipChain,
    encode_bc7_mip_chain,
)
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vulkan import (
    ACCESS_AS_READ_KHR,
    ACCESS_AS_WRITE_KHR,
    ACCESS_COLOR_ATTACHMENT_WRITE,
    ACCESS_DEPTH_ATTACHMENT_READ,
    ACCESS_DEPTH_ATTACHMENT_WRITE,
    ACCESS_HOST_READ,
    ACCESS_INDIRECT_READ,
    ACCESS_MEMORY_READ,
    ACCESS_MEMORY_WRITE,
    ACCESS_SHADER_READ,
    ACCESS_SHADER_WRITE,
    ACCESS_TRANSFER_READ,
    ACCESS_TRANSFER_WRITE,
    BUFFER_USAGE,
    BUFFER_USAGE_AS_BUILD_INPUT_KHR,
    BUFFER_USAGE_DEVICE_ADDRESS,
    BUFFER_USAGE_INDEX,
    COMPARE_GREATER_OR_EQUAL,
    COMPARE_LESS_OR_EQUAL,
    CommandRecorder,
    CULL_MODE_NONE,
    CULL_MODE_FRONT,
    CULL_MODE_BACK,
    FRONT_FACE_CW,
    FRONT_FACE_CCW,
    INDEX_TYPE_UINT32,
    NO_IMAGE,
    FORMAT_B8G8R8A8_SRGB,
    FORMAT_R8_UNORM,
    FORMAT_R8G8B8A8_UNORM,
    FORMAT_R8G8B8A8_SRGB,
    FORMAT_BC5_UNORM,
    FORMAT_BC6H_UFLOAT,
    FORMAT_BC7_SRGB,
    FORMAT_BC7_UNORM,
    FORMAT_D32_SFLOAT,
    FORMAT_R32_SFLOAT,
    FORMAT_R16G16_SFLOAT,
    FORMAT_R16G16B16A16_SFLOAT,
    FORMAT_R32G32_UINT,
    IMAGE_USAGE_COLOR_ATTACHMENT,
    IMAGE_USAGE_DEPTH_ATTACHMENT,
    IMAGE_USAGE_SAMPLED,
    IMAGE_USAGE_STORAGE,
    IMAGE_USAGE_TRANSFER_SRC,
    IMAGE_USAGE_TRANSFER_TARGET,
    LAYOUT_COLOR_ATTACHMENT,
    LAYOUT_DEPTH_ATTACHMENT,
    LAYOUT_GENERAL,
    LAYOUT_PRESENT,
    LAYOUT_SHADER_READ_ONLY,
    LAYOUT_TRANSFER_SRC,
    LAYOUT_TRANSFER_TARGET,
    LAYOUT_UNDEFINED,
    PIPELINE_ALL_COMMANDS,
    PIPELINE_AS_BUILD_KHR,
    PIPELINE_BOTTOM,
    PIPELINE_COLOR_ATTACHMENT_OUTPUT,
    PIPELINE_COMPUTE,
    PIPELINE_DRAW_INDIRECT,
    PIPELINE_EARLY_FRAGMENT_TESTS,
    PIPELINE_FRAGMENT_SHADER,
    PIPELINE_HOST,
    PIPELINE_LATE_FRAGMENT_TESTS,
    PIPELINE_TOP,
    PIPELINE_TRANSFER,
    PIPELINE_VERTEX_SHADER,
    SwapchainHandle,
    VkMemReq,
    VkSubmit2SemaphoreDesc,
    VulkanAccelStruct,
    VulkanGpu,
    VulkanImage,
    get32,
    get64,
    put32,
    put_float,
)
from flint.render.font import SdfFont
from flint.ui.draw_list import UiDrawList, GpuUiPrim
from flint.render.ui_overlay import (
    aaa_ui_glass_kawase_direct_shader,
    aaa_ui_glass_kawase_shader,
    aaa_ui_overlay_direct_shader,
    aaa_ui_overlay_shader,
    aaa_ui_present_fragment_shader,
    AAA_POST_UI_PRIMS_BASE_OFFSET,
)
from flint.camera.physical import CameraOpticsPacket
from flint.render.aaa_visbuffer import (
    AAA_FLVM_RESIDENCY_WORDS,
    AAA_HIZ_MAX_MIPS,
    AAA_IMPOSTOR_MESHLET_SENTINEL,
    AAA_INSTANCE_FLVM_PAGE_BIT,
    AAA_ORTHO_HEIGHT_WORD, AAA_CAMERA_FAR_WORD, AAA_BACKGROUND_WORD,
    AAA_SDF_CHUNK_MAX_TRIS,
    aaa_sdf_chunk_indirect_shader,
    forward_alpha_surface_vertex_shader,
    pack_instance_alpha_cutoff,
    pack_instance_tint_rgb,
    AAA_INSTANCE_PARAM_WORD,
    AAA_INSTANCE_TINT_WORD,
    AAA_INSTANCE_WORDS,
    AAA_MAX_BINDLESS,
    AAA_MAX_PACKED_INSTANCES,
    AAA_MAX_PACKED_MESHLET_ID,
    AAA_PUSH_BYTES,
    AAA_PUSH_WORDS,
    AAA_SINGLE_SAMPLERS,
    AAA_STORAGE_COUNT,
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_BRDF_LUT,
    BIND_AAA_CANDIDATES,
    BIND_AAA_CLUSTERS,
    BIND_AAA_DEPTH_TEX,
    BIND_AAA_DRAW_PAIRS,
    BIND_AAA_ENV_CUBE,
    BIND_AAA_FLVM_PAGE_POOL,
    BIND_AAA_FLVM_RESIDENCY,
    BIND_AAA_GLOBALS,
    BIND_AAA_HDR_OUT,
    BIND_AAA_HISTORY,
    BIND_AAA_INDICES,
    BIND_AAA_INDIRECT,
    BIND_AAA_INSTANCES,
    BIND_AAA_LTC_LUT,
    BIND_AAA_MATERIALS,
    BIND_AAA_MESHLETS,
    BIND_AAA_OIT_NODES,
    BIND_AAA_POST_SCRATCH,
    BIND_AAA_SKINNING,
    BIND_AAA_SURFCACHE,
    BIND_AAA_SWAPCHAIN_IMG,
    BIND_AAA_TLAS,
    BIND_AAA_VERTICES,
    BIND_AAA_VIS_TEX,
    BIND_AAA_VSM_TABLE,
    BIND_AAA_VSM_TEX,
    compute_hiz_mip_levels,
    make_reverse_z_perspective,
    visbuffer_alphamask_vertex_shader,
    visbuffer_fragment_shader,
    visbuffer_packed_meshlet_vertex_shader,
    visbuffer_sw_micro_tri_merge_fragment_shader,
    visbuffer_sw_micro_tri_raster_shader,
    visbuffer_vertex_shader,
)
from flint.render.aaa_bsdf import AAA_MATERIAL_WORDS, AaaMaterial
from flint.render.material_graph import (
    AAA_GLOBALS_DECAL_COUNT_WORD,
    AAA_GLOBALS_DECAL_TABLE_WORD,
    AAA_GLOBALS_TERRAIN_CLIPMAP_WORD,
    AAA_GLOBALS_TERRAIN_META_WORD,
    AAA_GLOBALS_TERRAIN_ORIGINS_WORD,
    AAA_GLOBALS_TOTAL_WORDS,
    AAA_MAX_DECALS,
    MAT_FLAG_ALPHA_BLEND,
    BakedVatCrowdClip,
    GPU_DECAL_VOLUME_WORDS,
    GpuDecalVolume,
    MaterialAsset,
    SurfaceMaterialNode,
    TerrainClipmapDesc,
    VatCrowdClipDesc,
    compile_surface_material_shader,
    f32_to_f16_bits,
    terrain_clipmap_eval_shader,
    vat_crowd_eval_shader,
)
from flint.render.aaa_vsm import (
    SOTA_SHADOW_GLOBALS_CONTACT_WORD,
    SOTA_SHADOW_GLOBALS_FLAGS_WORD,
    SOTA_SHADOW_GLOBALS_FOG_WORD,
    SOTA_SHADOW_GLOBALS_TOROIDAL_OFFSETS_WORD,
    SOTA_SHADOW_GLOBALS_TOROIDAL_WORD,
    VSM_CASCADE_COUNT,
    VSM_CASCADE_PAGES_DIM,
    VSM_GLOBALS_CASCADE_FLAG_WORD,
    VSM_GLOBALS_CASCADE_1_WORD,
    VSM_GLOBALS_CASCADE_2_WORD,
    VSM_GLOBALS_CASCADE_3_WORD,
    VSM_PAGE_TEXELS,
    VSM_PHYS_ATLAS_RES,
    VSM_TABLE_WORDS,
    VsmPageManager,
    compute_vsm_cascade_matrices,
    compute_vsm_cascade_page_origins,
    make_ortho_directional_light_vp,
    vsm_cascade_from_virtual_page,
    vsm_cascade_globals_word_offset,
    vsm_cascade_quadrant_origin,
    vsm_mark_pages_shader,
    vsm_page_vertex_shader,
)
from flint.render.sota_shadow_vsm import SotaShadowState, sota_shadow_depth_snap_index
from flint.render.sota_shadow_gpu import (
    SOTA_SHADOW_ITEM_WORDS,
    SotaShadowGpu,
    sota_shadow_append_items,
)
from flint.render.sota_atmo_core import (
    RGB,
    SotaAtmoParams,
    optical_depth,
    ray_top_dist,
    rgb,
    rgb_exp,
    sota_atmo_densities,
    sota_atmo_extinction,
)
from flint.render.sota_atmo_gpu import (
    SotaAtmosphere,
    sota_atmo_record_apply,
    sota_atmo_record_clouds,
    sota_atmo_record_ibl,
    sota_atmo_record_luts,
    sota_atmo_region_words,
)
from flint.core.profiler import (
    Profiler,
    ProfileTimeline,
    ZONE_GPU_BACKDROP,
    ZONE_GPU_BLOOM,
    ZONE_GPU_COMPOSE,
    ZONE_GPU_FRAME,
    ZONE_GPU_PARTICLES,
    ZONE_GPU_RASTER,
    ZONE_GPU_SMOOTH,
    profile_ticks,
)
from flint.procedural.sdf_gpu import SdfZeroReadbackDescriptor
from flint.render.sota_ml_denoise import (
    SOTA_ML_MODE_ANALYTIC,
    SOTA_ML_MODE_PT_DENOISE,
    SOTA_ML_SCRATCH_WORDS_PER_PIXEL,
    SotaMlDenoiser,
)
from flint.render.sota_ml_upscale import SotaMlUpscaler
from flint.render.sota_gi_core import (
    SOTA_GI_BASE,
    SOTA_GI_CTRL_WORDS,
    SOTA_GI_MAX_PROBES,
    SOTA_GI_MODE_HYBRID,
    SOTA_GI_MODE_LEGACY,
    SOTA_GI_MODE_PATH,
    SOTA_GI_MODE_WRC,
    SOTA_GI_PROBE_WORDS,
    sota_gi_bayer_offset,
)
from flint.render.sota_gi_world_cache import (
    SotaGiSettings,
    sota_gi_probe_update_shader,
)
from flint.render.sdf_gi_volume import (
    SdfGiVolume,
    export_fp16_sdf_volume,
    parse_fp16_sdf_volume_to_gpu_words,
    sdf_gi_volume_cone_ao_gi_shader,
)
from flint.render.sota_geometry_cull import (
    SOTA_BIND_DEPTH,
    SOTA_BIND_DRAW_PAIRS,
    SOTA_BIND_INSTANCES,
    SOTA_BIND_MESHLETS,
    SOTA_PUSH_WORDS,
    SotaGeometryGpu,
)
from flint.render.sota_e_gpu_driven import (
    SOTA_E_INSTANCE_OUTLINE_BIT,
    SOTA_E_ROUTE_MAX_DRAWS,
    SotaEGpuDriven,
)
from flint.render.sota_geometry_cluster_dag import ClusterDag, dag_emit_order, dag_pack_records
from flint.render.octa_impostor import (
    impostor_resolve_normal_ao_shader,
    impostor_visbuffer_fragment_shader,
    impostor_visbuffer_vertex_shader,
    impostor_vsm_shadow_fragment_shader,
    impostor_vsm_shadow_vertex_shader,
)
from flint.render.aaa_ibl import (
    AAA_GLOBALS_HDRI_WORD,
    AAA_HDRI_FLAG_ACTIVE,
    AAA_HDRI_FLAG_SHOW_BACKGROUND,
    BakedIblEnvironment,
    SkyDomeParams,
    bake_bc6h_ibl_cubemap_and_sh9,
    bake_hdr_image_ibl_cubemap_and_sh9,
    bake_split_sum_brdf_lut_rg16f,
    pack_hdri_equirect_rgba16f,
)
from flint.render.aaa_raytracing import (
    AAA_GLOBALS_GLASS_SHADOW_WORD,
    AAA_GLOBALS_SHADOW_CONE_WORD,
    BvhLifecycleManager,
    build_blas_triangles_ex,
    ensure_tlas_capacity_mixed_opaque,
    record_build_tlas_mixed_opaque,
    write_vk_as_instance_64b,
)
from flint.render.aaa_gi_svgf import (
    AAA_FLAG_AERIAL_PERSPECTIVE,
    AAA_FLAG_CLUSTERED_LIGHTS,
    AAA_FLAG_FURNACE_WHITE_DOME,
    AAA_FLAG_GLASS,
    AAA_FLAG_NEURAL_NRC,
    AAA_FLAG_RESTIR_DI,
    AAA_FLAG_RESTIR_GI,
    AAA_FLAG_RT_REFLECTIONS,
    AAA_FLAG_RT_SHADOWS,
    AAA_FLAG_RT_SURFACE_GI,
    AAA_FLAG_VSM,
    AAA_SHADE_CLASS_COMPLEX,
    AAA_SHADE_CLASS_COUNT,
    AAA_SHADE_CLASS_CUSTOM,
    AAA_SHADE_CLASS_FOLIAGE_SSS,
    AAA_SHADE_CLASS_SKY,
    AAA_SHADE_CLASS_STANDARD_PBR,
    AAA_SHADE_CLASS_UNLIT,
    BIND_AAA_NRC_QUERIES,
    BIND_AAA_NRC_RADIANCE,
    BIND_AAA_NRC_TRAIN,
    NRC_EXPORT_QUERY_WORDS,
    NRC_EXPORT_SUFFIX_WORDS,
    RESTIR_GI_RESERVOIR_WORDS,
    aaa_deferred_shade_class_shader,
    aaa_shade_sky_shader,
    aaa_shade_unlit_shader,
    restir_gi_sample_and_nrc_export_shader,
    restir_gi_spatiotemporal_nrc_merge_shader,
    sota_gi_path_bilateral_upsample_shader,
    sota_gi_path_lowres_resolve_shader,
    surface_cache_update_shader,
    svgf_atrous_shader,
    svgf_temporal_reproject_shader,
    tile_classify_word_offset,
)
from flint.render.aaa_visbuffer_shade import AAA_GLOBALS_SHORE_WET_WORD, aaa_visbuffer_tile_classify_shader
from flint.render.spirv import AaaSpirvModule, MODEL_GL_COMPUTE
from flint.render.spirv_validate import validate_spirv_module
from flint.render.sketch_effects import CameraFeed, camera_feed_shader, camera_raster_vertex_shader, camera_raster_fragment_shader
from flint.render.aaa_clustered_lights import (
    AAA_CLUSTER_BUFFER_WORDS,
    AAA_CLUSTER_LIGHTS_BASE,
    AAA_CLUSTER_Z,
    AAA_GLOBALS_RESTIR_WORD,
    AAA_MAX_CLUSTERED_LIGHTS,
    RESTIR_RESERVOIR_WORDS,
    AaaClusterLight,
    aaa_cluster_cull_shader,
    allocate_local_light_vsm_regions,
    bake_ltc_lut_rg16f,
    restir_di_initial_ris_shader,
    restir_di_spatial_reuse_shader,
    restir_di_temporal_reuse_shader,
)
from flint.render.aaa_skinning_rt import (
    AAA_MAX_SKIN_BONES,
    AAA_SKIN_BIND_STRIDE_WORDS,
    AAA_SKIN_BIND_VERTS_BASE,
    AAA_SKIN_BUFFER_WORDS,
    AAA_SKIN_CUR_BONES_BASE,
    AAA_SKIN_CUR_MORPH_WEIGHTS_BASE,
    AAA_SKIN_CUR_SMEAR_BASE,
    AAA_SKIN_MAX_MORPH_DELTAS,
    AAA_SKIN_MAX_MORPH_SLOTS,
    AAA_SKIN_MAX_VERTS,
    AAA_SKIN_MORPH_DELTAS_BASE,
    AAA_SKIN_MORPH_DELTA_STRIDE_6,
    AAA_SKIN_MORPH_DELTA_STRIDE_9,
    AAA_SKIN_PREV_BONES_BASE,
    AAA_SKIN_PREV_MORPH_WEIGHTS_BASE,
    AAA_SKIN_PREV_POS_BASE,
    AAA_SKIN_PREV_SMEAR_BASE,
    BoneSmear,
    DualQuat,
    FlintAaaSkinningArena,
    aaa_dq_skinning_shader,
    normalize_and_sort_skin_weights_4,
)
from flint.render.aaa_sky_atmosphere import (
    AAA_GLOBALS_CLOUD_ALTITUDE_WORD,
    AAA_GLOBALS_CLOUD_SHADOW_META_WORD,
    AAA_GLOBALS_CLOUD_SHADOW_WORD,
    AAA_GLOBALS_CLOUD_THICKNESS_WORD,
    CLOUD_SHADOW_DEFAULT_DIM,
    BrunetonAtmosphereParams,
)
from flint.render.sota_atmo_clouds import (
    SOTA_CLOUD_RAY_FLAG_SKY_LUT,
    SOTA_CLOUD_RAY_FLAG_VOLUMES,
    SOTA_CLOUD_RAY_HDR_WORD,
    sota_cloud_shadow_map_compute_shader,
)
from flint.render.aaa_oit_volumetrics import (
    AAA_MAX_OIT_PRIMS,
    AAA_TRANSLUCENT_TRI_WORDS,
    AaaVolumetricPlume,
    KBUF_PIXEL_WORDS,
    TranslucentTriangleDesc,
    kbuffer_translucent_tri_raster_shader,
    kbuffer_translucent_tri_resolve_shader,
    oit_and_6way_volumetric_shader,
)
from flint.render.aaa_spec_reblur import (
    spec_reblur_atrous_shader,
    spec_reblur_hist_ping_offset,
    spec_reblur_hist_pong_offset,
    spec_reblur_raw_offset,
    spec_reblur_scratch_offset,
    spec_reblur_temporal_shader,
)
from flint.render.aaa_froxel_volumetrics import (
    AAA_FROXEL_GRID_WORDS,
    AAA_FROXEL_X,
    AAA_FROXEL_Y,
    AAA_FROXEL_Z,
    froxel_inject_and_reproject_shader,
    froxel_ping_word_offset,
    froxel_pong_word_offset,
    froxel_prefix_integrate_shader,
    froxel_prefix_lut_word_offset,
    froxel_raymarch_integrate_shader,
)
from flint.render.aaa_gpu_particles import (
    AAA_MAX_PARTICLES,
    AAA_EMITTER_WORDS,
    AAA_MAX_PARTICLE_EMITTERS,
    AaaParticleEmitter,
    GpuMeshParticleInstance,
    GpuRibbonStripDesc,
    GpuSubEmitterRing,
    GpuSubEmitterTrigger,
    AAA_MAX_MESH_PARTICLES,
    AAA_MAX_RIBBON_CTRL_PTS,
    AAA_VFX_MESH_IND_WORD,
    AAA_VFX_RIBBON_IND_WORD,
    AAA_VFX_RIBBON_VERTS_WORD,
    gpu_particle_clear_tiles_shader,
    gpu_particle_sim_and_bin_shader,
    gpu_particle_tile_composite_shader,
    gpu_particle_tile_depth_radix_sort_shader,
    gpu_particle_tile_sorted_flipbook_shader,
    gpu_particles_emitters_word_offset,
    gpu_particles_mesh_insts_word_offset,
    gpu_particles_pool_word_offset,
    gpu_particles_tile_bins_word_offset,
    gpu_particles_tile_count,
    gpu_particles_tile_counts_word_offset,
    gpu_particles_total_oit_words,
    gpu_vfx_mesh_instance_sim_shader,
    gpu_vfx_ribbon_strip_build_shader,
    vfx_mesh_particle_indirect_fragment_shader,
    vfx_mesh_particle_indirect_vertex_shader,
    vfx_ribbon_indirect_fragment_shader,
    vfx_ribbon_indirect_vertex_shader,
)
from flint.render.aaa_water import (
    AAA_GLOBALS_FFT_OCEAN_WORD,
    AAA_GLOBALS_SHALLOW_WATER_WORD,
    AAA_GLOBALS_WATER_SHAPE_WORD,
    AAA_SHALLOW_WATER_MAX_DIM,
    AaaWaterVolumeDesc,
    FftOceanConfig,
    MultiCascadeFftOcean,
    aaa_water_refract_shader,
    ocean_fft_butterfly_1d_shader,
    ocean_fft_pack_surface_shader,
    ocean_fft_spectrum_time_shader,
)
from flint.render.aaa_glass import (
    AAA_GLASS_ENTRY_WORDS,
    AAA_GLOBALS_GLASS_COUNT_WORD,
    AAA_GLOBALS_GLASS_TABLE_WORD,
    AAA_INSTANCE_GLASS_BIT,
    AAA_MAX_GLASS_MATERIALS,
    AaaGlassParams,
    aaa_glass_hzb_ssr_refract_shader,
    aaa_glass_refract_shader,
)
from flint.render.aaa_npr_cel import (
    AAA_CEL_ENTRY_WORDS,
    AAA_CEL_NO_OUTLINE_MAT,
    AAA_GLOBALS_CEL_COUNT_WORD,
    AAA_GLOBALS_CEL_TABLE_WORD,
    AAA_MAX_CEL_MATERIALS,
    AaaCelParams,
    aaa_npr_cel_shade_shader,
    npr_outline_fragment_shader,
    npr_outline_vertex_shader,
)
from flint.render.aaa_npr_vfx import (
    AAA_GLOBALS_IMPACT_FRAME_WORD,
    AAA_GLOBALS_IMPACT_PAPER_GAIN_WORD,
    AAA_GLOBALS_SHOCKWAVE_COUNT_WORD,
    AAA_GLOBALS_SHOCKWAVE_TABLE_WORD,
    AAA_GLOBALS_VFX_COUNT_WORD,
    AAA_GLOBALS_VFX_TABLE_WORD,
    AAA_MAX_SHOCKWAVES,
    AAA_MAX_VFX_MATERIALS,
    AAA_SHOCKWAVE_WORDS,
    AAA_VFX_ENTRY_WORDS,
    AaaImpactFrameParams,
    AaaShockwaveRing,
    AaaStylizedVfxParams,
    aaa_npr_post_fx_shader,
    visbuffer_alphamask_vfx_fragment_shader,
)
from flint.render.aaa_raster_fallbacks import (
    AaaRasterFallbacks,
    blend_accum_offset,
    blend_composite_shader,
    raster_fallback_history_words,
)
from flint.render.aaa_rt_shadow import (
    rt_shadow_filtered_offset,
    rt_shadow_raw_offset,
    rt_shadow_total_words,
    rt_sun_shadow_filter_shader,
    rt_sun_shadow_trace_shader,
)
from flint.render.aaa_post_tsr import (
    AAA_DISPLAY_AGX_REC709,
    AAA_POST_ADAPTED_EXP_WORD,
    AAA_POST_AVG_LUMA_WORD,
    AAA_POST_BLOOM_BASE,
    AAA_POST_BLOOM_MIPS,
    AaaPhysicalCamera,
    camera_optics_coc_scale_px,
    aaa_adapt_exposure_shader,
    aaa_bloom_downsample_shader,
    aaa_bloom_upsample_shader,
    aaa_bokeh_dof_shader,
    aaa_display_present_fragment_shader,
    aaa_display_present_vertex_shader,
    aaa_display_tonemap_direct_shader,
    aaa_display_tonemap_shader,
    aaa_luminance_histogram_shader,
    aaa_lut3d_grade_shader,
    aaa_motion_blur_shader,
    AAA_GLOBALS_LUT3D_FLAGS_WORD,
    AAA_GLOBALS_LUT3D_INTENSITY_WORD,
    AAA_GLOBALS_LUT3D_SLOT_WORD,
    BIND_TSR4_CUR_TEX,
    BIND_TSR4_HDR,
    BIND_TSR4_HIST_TEX,
    BIND_TSR4_LOCK_IMG,
    BIND_TSR4_LOCK_TEX,
    BIND_TSR4_META_TEX,
    BIND_TSR4_OUT_IMG,
    BIND_TSR4_POST,
    CubeLut3D,
    LUT3D_FLAG_CDL_ENABLE,
    LUT3D_FLAG_ENABLE,
    TSR4_SAMPLER_COUNT,
    TSR4_STORAGE_COUNT,
    TSR4_STORAGE_IMG_COUNT,
    aaa_tsr_v4_image_resolve_shader,
    aaa_tsr_v4_pack_inputs_shader,
    bloom_mip_word_offset,
    dof_scratch_word_offset,
    halton_2_3_jitter_px,
    make_lut3d_preset,
    srgb_u8_to_linear,
    tsr_v4_mip_bias,
)
from flint.audio.server import AudioReactiveTelemetry
from flint.render.aaa_pathtrace import (
    AAA_GLOBALS_PT_ACCUM_OFF_WORD,
    AAA_GLOBALS_PT_ADAPTIVE_TOL_WORD,
    AAA_GLOBALS_PT_APERTURE_FSTOP_WORD,
    AAA_GLOBALS_PT_ENV_ALIAS_OFF_WORD,
    AAA_GLOBALS_PT_FIREFLY_CLAMP_WORD,
    AAA_GLOBALS_PT_FLAGS_WORD,
    AAA_GLOBALS_PT_FOCAL_LEN_M_WORD,
    AAA_GLOBALS_PT_FOCUS_DIST_WORD,
    AAA_GLOBALS_PT_HIST_OUT_OFF_WORD,
    AAA_GLOBALS_PT_LENS_RADIUS_WORD,
    AAA_GLOBALS_PT_MAX_BOUNCES_WORD,
    AAA_GLOBALS_PT_N_INSTANCES_WORD,
    AAA_GLOBALS_PT_N_LIGHTS_WORD,
    AAA_GLOBALS_PT_N_MATERIALS_WORD,
    AAA_GLOBALS_PT_OUTPUT_H_WORD,
    AAA_GLOBALS_PT_OUTPUT_W_WORD,
    AAA_GLOBALS_PT_PREV_CAM_WORD,
    AAA_GLOBALS_PT_SAMPLE_IDX_WORD,
    AAA_GLOBALS_PT_SHUTTER_FRAC_WORD,
    AAA_GLOBALS_PT_SHUTTER_SEC_WORD,
    AAA_GLOBALS_PT_SPP_WORD,
    AAA_PT_ACCUM_WORDS,
    AAA_PT_FLAG_ACTIVE,
    AAA_PT_FLAG_ADAPTIVE_SEM,
    AAA_PT_FLAG_CAM_SHUTTER_INTERP,
    AAA_PT_FLAG_DEMOD_ALBEDO,
    AAA_PT_FLAG_DOF_ENABLED,
    AAA_PT_FLAG_HAS_TLAS,
    AAA_PT_FLAG_ORTHO,
    AAA_PT_FLAG_RESET_ACCUM,
    PT_ENV_ALIAS_WORDS,
    aaa_pathtrace_shader,
    build_hdri_env_alias_table_from_hdr,
    build_hdri_env_alias_table_from_sh9,
)
from flint.render.aaa_3dgs import (
    BIND_3DGS_CLOUDS,
    BIND_3DGS_GLOBALS,
    BIND_3DGS_HDR_OUT,
    BIND_3DGS_KEYS_A,
    BIND_3DGS_KEYS_B,
    BIND_3DGS_META,
    BIND_3DGS_PROJ,
    BIND_3DGS_SPLATS,
    BIND_3DGS_VALS_A,
    BIND_3DGS_VALS_B,
    GS3D_CLOUD_WORDS,
    GS3D_DEFAULT_MAX_COUNT,
    GS3D_FLAG_SH16_PACKED,
    GS3D_GPU_WORDS,
    GS3D_META_EXPANDED_KEYS_WORD,
    GS3D_META_INDIRECT_DISPATCH_WORD,
    GS3D_META_WORDS,
    GS3D_PROJ_WORDS,
    GS3D_RADIX_BUCKETS,
    GS3D_SH16_GPU_WORDS,
    GS3D_STORAGE_COUNT,
    GaussianSplat3D,
    gs3d_num_radix_blocks,
    gs3d_project_shader,
    gs3d_radix_hist_shader,
    gs3d_radix_scan_shader,
    gs3d_radix_scatter_shader,
    gs3d_raster_shader,
    gs3d_tile_binned_raster_shader,
    gs3d_tile_count_and_expand_shader,
    gs3d_tile_touch_count_shader,
    pack_3dgs_splats_flat,
    pack_sh_q16_pair,
    pack_splat_sh16,
)
from flint.render.gpu_tile_sort import (
    TILE_SORT_BLOCK_SIZE,
    blelloch_block_add_shader,
    blelloch_block_scan_shader,
    tile_range_extract_shader,
)
from flint.render.shader_dsl import (
    AAA_GLOBALS_AUDIO_TELEMETRY_WORD,
    AAA_GLOBALS_SHADER_PARAMS_MASK_WORD,
    AAA_GLOBALS_SHADER_PARAMS_WORD,
    SHADER_PARAM_MAX_FLOATS,
    SHADER_PARAM_MAX_SLOTS,
    ShaderParamBlock,
)
from flint.render.aaa_foliage_field import (
    AAA_GLOBALS_WIND_MIRROR_DATA_WORD,
    AAA_GLOBALS_WIND_MIRROR_WORD,
    AAA_WIND_MIRROR_MAX_DIM,
    BIND_FOLIAGE_BLADES,
    BIND_FOLIAGE_GLOBALS,
    BIND_FOLIAGE_HDR_OUT,
    BIND_FOLIAGE_INDIRECT,
    BIND_FOLIAGE_TRAMPLES,
    BIND_FOLIAGE_VISIBLE,
    BIND_FOLIAGE_VSM_ATLAS,
    BIND_FOLIAGE_VSM_TABLE,
    FOLIAGE_INDIRECT_CMD_WORDS,
    FOLIAGE_INSTANCE_WORDS,
    FOLIAGE_LOD0_INDICES,
    FOLIAGE_LOD1_INDICES,
    FOLIAGE_MAX_BLADES,
    FOLIAGE_MAX_TRAMPLE_STAMPS,
    FOLIAGE_SAMPLER_COUNT,
    FOLIAGE_STORAGE_COUNT,
    FOLIAGE_TRAMPLE_TOTAL_WORDS,
    FOLIAGE_TRAMPLE_WORDS,
    DecalClusterTable,
    DecalNormalBlendDesc,
    FoliageFieldDispatch,
    FoliageFieldSystem,
    WindFieldState,
    build_decal_cluster_table,
    build_lod0_blade_indices,
    build_lod1_blade_indices,
    foliage_cull_indirect_compute_shader,
    foliage_forward_fragment_shader,
    foliage_forward_vertex_shader,
)
from flint.render.aaa_2dgs import (
    SURFEL_DEFAULT_MAX_COUNT,
    SURFEL_GPU_WORDS,
    SURFEL_META_WORDS,
    SURFEL_RADIX_BLOCK,
    SURFEL_RADIX_BUCKETS,
    SURFEL_TILE_MAX_KEYS_MULT,
    SURFEL_TILE_MAX_TILES,
    SurfelGpu,
    pack_surfels_flat,
    surfel_2dgs_blelloch_sums_words,
    surfel_2dgs_num_radix_blocks,
    surfel_2dgs_project_shader,
    surfel_2dgs_radix_hist_shader,
    surfel_2dgs_radix_scatter_shader,
    surfel_2dgs_raster_shader,
    surfel_2dgs_tile_ranges_shader,
)
from flint.render.aaa_caustics_rt import (
    CausticsRtConfig,
    caustics_blur_shader,
    caustics_composite_shader,
    caustics_photon_splat_shader,
)
from flint.render.aaa_weather_surface import (
    WeatherSurfaceConfig,
    weather_surface_apply_shader,
    weather_surface_sim_shader,
)
from flint.render.aaa_render_graph import (
    AaaGpuPassTiming,
    AaaRenderGraph,
    AaaResidencyStreamer,
    GpuBufferLayout,
    RG_QUEUE_ASYNC_COMPUTE,
    RG_QUEUE_GRAPHICS,
    RG_QUEUE_MAX_COMPUTE,
    RgAliasingMetrics,
    RgPassFn,
)
from max.gpu.host import DeviceContext
from flint.ml.gpu import GpuMatmul, SHARED_IMG_FILTER_BILATERAL_DENOISE
from flint.ml.tensor import DT_F16
from flint.ml.neural_nrc import NeuralRadianceCache
from flint.ml.vk_interop import SharedGpuBuffer, SharedGpuImage, SharedGpuTimeline
from flint.render.aaa_pass_staging import (
    AAA_QUERY_FRAME_PAIR,
    AAA_QUERY_SLOT_STRIDE,
    AAA_SURFCACHE_DEFAULT_TRIS,
    AAA_SURFCACHE_MAX_INSTANCES,
    AAA_SURFCACHE_MAX_MESH_TRIS,
    AAA_UI_PRIM_REGION_WORDS,
    FRAMES_IN_FLIGHT,
    AaaDrawInstance,
    AaaSkinnedMeshEntry,
    AaaSurfaceShaderEntry,
    AaaUploadedModel,
    LinearStagingRing,
    StagingSlice,
    UploadedModelSlots,
    _AAA_ACCESS_MEMORY_READ_WRITE,
    _AAA_STAGE_ALL_COMMANDS,
    _InstancedVisDraw,
    _VatDrawRequest,
    _VatEvalDispatch,
    _VatRegisteredClip,
    _build_camera_view_col_major,
    _mat4_mul_col_major,
    aaa_camera_basis,
    aaa_pack_scrgb_rgba16f_shader,
    ensure_parent_dir_for_file,
    resolve_pso_cache_path,
    zero_push_scratch,
)
from flint.render.aaa_pass_vsm import (
    build_terrain_clipmap_ring_mesh,
    pack_alphamask_visbuffer_commands,
    pack_outline_visbuffer_commands,
    vsm_alphamask_fragment_shader_16bit,
    vsm_alphamask_vertex_shader_16bit,
)
from flint.render.aaa_pass_graph import (
    AaaRenderGraphIds,
    bind_hiz_mip_views_to_sets,
    build_v6_ssa_aaa_render_graph,
    create_hiz_mip_views,
    destroy_image_mip_views,
    material_asset_to_aaa_16bit,
)
from flint.render.aaa_pass_lighting import (
    aaa_surfcache_wrc_bounce_cur_bank_shader,
    record_froxel_volumetrics_pass,
    record_restir_di_passes,
    record_restir_gi_nrc_merge_pass,
    record_restir_gi_sample_nrc_export_pass,
    record_rt_sun_shadow_pass,
    record_sdf_gi_volume_cone_pass,
    record_sota_gi_path_lowres_passes,
    record_spec_reblur_pass,
    record_surface_cache_pass,
    record_surfcache_wrc_bounce_pass,
    record_svgf_denoise_pass,
    record_wrc_probe_update_pass,
)
from flint.render.aaa_pass_effects import (
    gs3d_indirect_radix_histogram_shader,
    gs3d_indirect_radix_scatter_shader,
    record_2dgs_blelloch_radix_sort,
    record_froxel_march_pass,
    record_glass_hzb_ssr_pass,
    record_gpu_particles_pass,
    record_npr_cel_pass,
    record_oit_volumetrics_pass,
    record_rt_glass_pass,
    record_water_refract_pass,
)
from flint.render.aaa_pass_post import (
    aaa_fxaa_upscale_spatial_fallback_shader,
    record_auto_exposure_pass,
    record_bloom_pass,
    record_bokeh_dof_pass,
    record_fxaa_spatial_fallback_pass,
    record_lut3d_grade_pass,
    record_motion_blur_pass,
    record_npr_post_fx_pass,
    record_stylized_lookdev_passes,
    record_stylized_pre_tsr_passes,
    record_tsr_v4_pack_inputs_pass,
)
from flint.render.sketch_effects import (
    FlookLookdevProfile,
    STYLIZED_FX_CHROMATIC_SHADOW,
    STYLIZED_FX_CREASE_INK,
    STYLIZED_FX_CROSS_HATCH,
    STYLIZED_FX_HALFTONE,
    STYLIZED_FX_KUWAHARA,
    STYLIZED_FX_LUT3D,
    STYLIZED_FX_NONE,
    STYLIZED_FX_OBJECT_ANCHORED_HATCH,
    StylizedLookdevConfig,
    stylized_crease_ink_shader,
    stylized_hatch_halftone_shader,
    stylized_kuwahara_painterly_shader,
    stylized_object_anchored_hatch_shader,
)
from flint.render.aaa_pass_present import (
    record_display_tonemap_and_ui_pass,
    record_scrgb_pack_pass,
    record_tsr_v4_image_resolve_pass,
    record_ui_stage_and_upload,
)
from flint.render.aaa_pass_visbuffer import (
    record_tile_classify_pass,
)
from flint.ui.draw_list import PRIM_GLASS_LENS, PRIM_SHAPE, UI_FLAG_GLASS_SCRIM

comptime AAA_DISPLAY_SCRGB_FP16: UInt32 = 3  # Extended Linear scRGB (`VK_FORMAT_R16G16B16A16_SFLOAT`, `1.0 = 80 nits`, `8` bytes/px)
comptime _AAA_ACCESS_COLOR_ATTACHMENT_READ: UInt32 = 0x80  # VK_ACCESS_COLOR_ATTACHMENT_READ_BIT (for LOAD_OP_LOAD on color attachments)


@fieldwise_init
struct _RecoveryTextureRecord(Copyable, Movable):
    var slot: Int
    var width: Int
    var height: Int
    var rgba8: List[UInt8]
    var srgb: Bool
    var color_attachment: Bool
    var vk_format: UInt32
    var mip_offsets: List[Int]
    var mip_widths: List[Int]
    var mip_heights: List[Int]


@fieldwise_init
struct _RecoverySkinnedRecord(Copyable, Movable):
    var mesh_id: Int
    var first_slot: Int
    var v_cnt: Int
    var pal_off: Int
    var bone_count: Int
    var eff_morph_cnt: Int
    var m_w_first: Int
    var m_d_first: Int
    var morph_stride: Int
    var bind_verts_words: List[UInt32]
    var prev_pos_words: List[UInt32]
    var morph_deltas_words: List[UInt32]


@fieldwise_init
struct _ImpostorVisDraw(Copyable, ImplicitlyCopyable, Movable):
    var first_instance_id: Int
    var instance_count: Int
    var grid_n: Int
    var radius: Float32
    var tex_slot: Int
    var meshlet_id_base: Int
    var lod_start: Float32
    var lod_end: Float32
    var normal_slot: Int
    var depth_slot: Int
    var parallax_scale: Float32


struct _SdfZeroReadbackSlot(Copyable, Movable):
    """Registered zero-readback GPU Dual-Contouring SDF mesh slot (`SdfZeroReadbackDescriptor`)
    drawn via `vk.draw_indexed_indirect` without CPU readback."""
    var desc: SdfZeroReadbackDescriptor
    var vertex_vk_buffer: Int
    var vertex_size: Int
    var index_vk_buffer: Int
    var index_size: Int
    var indirect_vk_buffer: Int
    var indirect_size: Int
    var indirect_offset: Int
    var material_id: Int
    var active: Bool
    var vis_first_vertex: Int
    var vis_first_index: Int
    var vis_meshlet_id: Int
    var vis_inst_id: Int
    var vis_indirect_off: Int
    var vis_chunk_count: Int
    var vis_prepared: Bool

    def __init__(
        out self,
        desc: SdfZeroReadbackDescriptor,
        index_buf: GpuBuffer = GpuBuffer(),
        indirect_buf: GpuBuffer = GpuBuffer(),
        indirect_offset: Int = 0,
        material_id: Int = 0,
        vertex_buf: GpuBuffer = GpuBuffer(),
    ):
        self.desc = desc
        self.vertex_vk_buffer = vertex_buf.vk_buffer
        self.vertex_size = vertex_buf.size
        self.index_vk_buffer = index_buf.vk_buffer
        self.index_size = index_buf.size
        self.indirect_vk_buffer = indirect_buf.vk_buffer
        self.indirect_size = indirect_buf.size
        self.indirect_offset = indirect_offset
        self.material_id = material_id
        self.active = desc.zero_readback_ready and desc.indirect_cmd_bytes >= 20
        self.vis_first_vertex = 0
        self.vis_first_index = 0
        self.vis_meshlet_id = 0
        self.vis_inst_id = 0
        self.vis_indirect_off = 0
        self.vis_chunk_count = 1
        self.vis_prepared = False


def aaa_sdf_unpack_verts_to_48b_shader() -> List[UInt32]:
    """Compute shader expanding 24-byte `SDF_GPU_VERT_FLOATS=6` `(px, py, pz, nx, ny, nz)` records
    from `BIND_AAA_POST_SCRATCH[src_word_off..]` into 48-byte (`12`-word) `BIND_AAA_VERTICES`
    layout `(pos, nrm, orthogonal tangent, triplanar uv, meta=0)` for live VisBuffer rendering.
    Push[0]=vertex_count, Push[1]=src_word_off_in_post_scratch, Push[2]=dst_first_vertex."""
    var s = AaaSpirvModule(MODEL_GL_COMPUTE, group_width=64, group_height=1, push_words=AAA_PUSH_WORDS)
    var b_verts = s.buffer(BIND_AAA_VERTICES)
    var b_post = s.buffer(BIND_AAA_POST_SCRATCH)

    var gid = s.invocation_axis(0)
    var v_cnt = s.push_word(0)
    var src_base = s.push_word(1)
    var dst_first = s.push_word(2)
    s.return_if(s.uge(gid, v_cnt))

    var s_off = s.iadd(src_base, s.imul(gid, s.uint(6)))
    var px = s.load_float(b_post, s_off)
    var py = s.load_float(b_post, s.iadd(s_off, s.uint(1)))
    var pz = s.load_float(b_post, s.iadd(s_off, s.uint(2)))
    var rnx = s.load_float(b_post, s.iadd(s_off, s.uint(3)))
    var rny = s.load_float(b_post, s.iadd(s_off, s.uint(4)))
    var rnz = s.load_float(b_post, s.iadd(s_off, s.uint(5)))
    var n_l2 = s.nmax(s.float(1e-12), s.fma(rnx, rnx, s.fma(rny, rny, s.fmul(rnz, rnz))))
    var inv_nl = s.inverse_sqrt(n_l2)
    var nx = s.fmul(rnx, inv_nl)
    var ny = s.fmul(rny, inv_nl)
    var nz = s.fmul(rnz, inv_nl)

    # Orthonormal tangent `T` perpendicular to `N`
    var use_y = s.flt(s.fabs(ny), s.float(0.9))
    var ux = s.select_f(use_y, s.float(0.0), s.float(1.0))
    var uy = s.select_f(use_y, s.float(1.0), s.float(0.0))
    var uz = s.float(0.0)
    var tx0 = s.fsub(s.fmul(uy, nz), s.fmul(uz, ny))
    var ty0 = s.fsub(s.fmul(uz, nx), s.fmul(ux, nz))
    var tz0 = s.fsub(s.fmul(ux, ny), s.fmul(uy, nx))
    var t_inv = s.inverse_sqrt(s.nmax(s.float(1e-12), s.fma(tx0, tx0, s.fma(ty0, ty0, s.fmul(tz0, tz0)))))
    var tx = s.fmul(tx0, t_inv)
    var ty = s.fmul(ty0, t_inv)
    var tz = s.fmul(tz0, t_inv)

    # World-space triplanar UV derived from dominant normal axis
    var ax = s.fabs(nx)
    var ay = s.fabs(ny)
    var az = s.fabs(nz)
    var dom_y = s.logical_and(s.fge(ay, ax), s.fge(ay, az))
    var dom_x = s.logical_and(s.logical_not(dom_y), s.fge(ax, az))
    var uv_u = s.select_f(dom_y, px, s.select_f(dom_x, pz, px))
    var uv_v = s.select_f(dom_y, pz, py)

    var d_off = s.imul(s.iadd(dst_first, gid), s.uint(12))
    s.store_float(b_verts, d_off, px)
    s.store_float(b_verts, s.iadd(d_off, s.uint(1)), py)
    s.store_float(b_verts, s.iadd(d_off, s.uint(2)), pz)
    s.store_float(b_verts, s.iadd(d_off, s.uint(3)), nx)
    s.store_float(b_verts, s.iadd(d_off, s.uint(4)), ny)
    s.store_float(b_verts, s.iadd(d_off, s.uint(5)), nz)
    s.store_float(b_verts, s.iadd(d_off, s.uint(6)), tx)
    s.store_float(b_verts, s.iadd(d_off, s.uint(7)), ty)
    s.store_float(b_verts, s.iadd(d_off, s.uint(8)), tz)
    s.store_float(b_verts, s.iadd(d_off, s.uint(9)), uv_u)
    s.store_float(b_verts, s.iadd(d_off, s.uint(10)), uv_v)
    s.store_word(b_verts, s.iadd(d_off, s.uint(11)), s.uint(0))
    return s.finish()


struct _PendingSkinMeta(Copyable, ImplicitlyCopyable, Movable):
    """Per-queued-skin-update metadata for zero-stall LBS/CoR/wide-joint/extra4/CPU-exact uploads (#005)."""
    var skin_mode: Int
    var wide_joints_word_off: Int
    var cor_word_off: Int
    var extra4_word_off: Int
    var cpu_upload_only: Bool

    def __init__(
        out self,
        skin_mode: Int = 0,
        wide_joints_word_off: Int = 0,
        cor_word_off: Int = 0,
        extra4_word_off: Int = 0,
        cpu_upload_only: Bool = False,
    ):
        self.skin_mode = skin_mode
        self.wide_joints_word_off = wide_joints_word_off
        self.cor_word_off = cor_word_off
        self.extra4_word_off = extra4_word_off
        self.cpu_upload_only = cpu_upload_only


struct _RgFrameExecCtx(Copyable, Movable):
    """Per-frame state passed by pointer into `AaaRenderGraph` `RgPassFn` callbacks during `render_frame()`."""
    var ren_addr: Int
    var prof_pairs_addr: Int
    var rec_addr: Int
    var cur_slot: Int
    var vis_slot: Int
    var cmd_b: Int
    var max_pix: Int
    var n_inst: Int
    var n_cl_lights: Int
    var sc_inst_count: Int
    var worklist_count: Int
    var max_ml_per_inst: Int
    var sota_e_max_draws: Int
    var am_vis_draws: Int
    var outline_vis_draws: Int
    var ds_alpha: Int
    var ds_outline: Int
    var rb_slot: Int
    var img_idx: Int
    var r_flags: UInt32
    var disp_tonemap_mode: UInt32
    var jx_clip: Float32
    var jy_clip: Float32
    var eff_time: Float32
    var use_rt_frame: Bool
    var has_async_queue: Bool
    var vsm_active: Bool
    var use_sota_shadow_gpu: Bool
    var run_sota_atmo: Bool
    var run_froxel: Bool
    var run_rain: Bool
    var run_svgf: Bool
    var run_spec_reblur: Bool
    var run_water: Bool
    var run_3dgs: Bool
    var run_bloom: Bool
    var want_restir_di_live: Bool
    var want_restir_gi_live: Bool
    var want_neural_nrc_live: Bool
    var want_cloud_shadow_live: Bool
    var want_fft_ocean_live: Bool
    var want_2dgs_live: Bool
    var want_caustics_rt_live: Bool
    var want_weather_surface_live: Bool
    var want_am_draw: Bool
    var want_outline_draw: Bool
    var want_impostor_draw: Bool
    var do_sota_e_alpha: Bool
    var do_sota_e_outline: Bool
    var run_phase2_hiz: Bool
    var merged_into_p1: Bool
    var do_readback: Bool
    var camera_cut: Bool
    var use_prof: Bool
    var next_q: Int
    var q_limit: Int
    var q_vb: Int
    var rt_sun_flt_off: Int
    var frox_in: Int
    var frox_out: Int
    var frox_prefix: Int
    var prim_cnt: Int
    var prims_word_offset: Int
    var out_ldr_off: Int
    var f_side: UInt64
    var did_gi_ex: Bool
    var nrc_wait_sem: Int
    var nrc_wait_val: UInt64
    var nrc_vk_done_val: UInt64
    var nrc_max_done_val: UInt64
    var want_direct_live: Bool
    var has_direct_gfx: Bool
    var copy_w: Int
    var copy_h: Int
    var has_ui_glass: Bool
    var use_packed_visbuffer: Bool
    var use_sw_micro_tri: Bool
    var cam_teleported: Bool
    var use_sota_e: Bool
    var use_sota_cull: Bool
    var merge_vis_passes: Bool
    var run_rt_sun_shadow: Bool
    var n_cel: Int
    var n_vfx: Int
    var n_sw: Int
    var imp_blend: Float32
    var frame_has_glass: Bool
    var need_bet_f_hist: Bool
    var oit_plume_copy_bytes: Int
    var jx_px_cur: Float32
    var jy_px_cur: Float32
    var spec_in_off: Int
    var has_saved_bloom_mip: Bool
    var saved_bm_w: Int
    var saved_bm_h: Int
    var safe_bloom_mip_off: Int
    var direct_live: Bool
    var scrgb_swapchain: Bool
    var is_srgb_sw: Bool
    var run_pathtrace: Bool
    var pt_sample_idx: Int
    var pt_accum_off: Int
    var pt_hist_out_off: Int
    var pt_reset: Bool
    var pt_flags: UInt32
    var eff_w: Int
    var eff_h: Int
    var eff_out_w: Int
    var eff_out_h: Int
    var light_changed: Bool
    var exec_ok: Bool

    def __init__(out self, ren_addr: Int, prof_pairs_addr: Int):
        self.ren_addr = ren_addr
        self.prof_pairs_addr = prof_pairs_addr
        self.rec_addr = 0
        self.cur_slot = 0
        self.vis_slot = 0
        self.cmd_b = 0
        self.max_pix = 0
        self.n_inst = 0
        self.n_cl_lights = 0
        self.sc_inst_count = 0
        self.worklist_count = 0
        self.max_ml_per_inst = 1
        self.sota_e_max_draws = 0
        self.am_vis_draws = 0
        self.outline_vis_draws = 0
        self.ds_alpha = 0
        self.ds_outline = 0
        self.rb_slot = 0
        self.img_idx = 0
        self.r_flags = 0
        self.disp_tonemap_mode = 0
        self.jx_clip = 0.0
        self.jy_clip = 0.0
        self.eff_time = 0.0
        self.use_rt_frame = False
        self.has_async_queue = False
        self.vsm_active = False
        self.use_sota_shadow_gpu = False
        self.run_sota_atmo = False
        self.run_froxel = False
        self.run_rain = False
        self.run_svgf = False
        self.run_spec_reblur = False
        self.run_water = False
        self.run_3dgs = False
        self.run_bloom = False
        self.want_restir_di_live = False
        self.want_restir_gi_live = False
        self.want_neural_nrc_live = False
        self.want_cloud_shadow_live = False
        self.want_fft_ocean_live = False
        self.want_2dgs_live = False
        self.want_caustics_rt_live = False
        self.want_weather_surface_live = False
        self.want_am_draw = False
        self.want_outline_draw = False
        self.want_impostor_draw = False
        self.do_sota_e_alpha = False
        self.do_sota_e_outline = False
        self.run_phase2_hiz = False
        self.merged_into_p1 = False
        self.do_readback = False
        self.camera_cut = False
        self.use_prof = False
        self.next_q = 0
        self.q_limit = 0
        self.q_vb = 0
        self.rt_sun_flt_off = 0
        self.frox_in = 0
        self.frox_out = 0
        self.frox_prefix = 0
        self.prim_cnt = 0
        self.prims_word_offset = 0
        self.out_ldr_off = 0
        self.f_side = 0
        self.did_gi_ex = False
        self.nrc_wait_sem = 0
        self.nrc_wait_val = 0
        self.nrc_vk_done_val = 0
        self.nrc_max_done_val = 0
        self.want_direct_live = False
        self.has_direct_gfx = False
        self.copy_w = 0
        self.copy_h = 0
        self.has_ui_glass = False
        self.use_packed_visbuffer = False
        self.use_sw_micro_tri = False
        self.cam_teleported = False
        self.use_sota_e = False
        self.use_sota_cull = False
        self.merge_vis_passes = False
        self.run_rt_sun_shadow = False
        self.n_cel = 0
        self.n_vfx = 0
        self.n_sw = 0
        self.imp_blend = 0.0
        self.frame_has_glass = False
        self.need_bet_f_hist = False
        self.oit_plume_copy_bytes = 0
        self.jx_px_cur = 0.0
        self.jy_px_cur = 0.0
        self.spec_in_off = 0
        self.has_saved_bloom_mip = False
        self.saved_bm_w = 0
        self.saved_bm_h = 0
        self.safe_bloom_mip_off = 0
        self.direct_live = False
        self.scrgb_swapchain = False
        self.is_srgb_sw = False
        self.run_pathtrace = False
        self.pt_sample_idx = 0
        self.pt_accum_off = 0
        self.pt_hist_out_off = 0
        self.pt_reset = False
        self.pt_flags = 0
        self.eff_w = 0
        self.eff_h = 0
        self.eff_out_w = 0
        self.eff_out_h = 0
        self.light_changed = False
        self.exec_ok = True


struct _ParallelWorkerRecordCtx(Movable):
    """Lock-free context for multi-threaded `JobPool` `CommandRecorder` recording (#001).
    Each task writes exclusively to its own disjoint `CommandRecorder` (isolated `VkCommandPool`
    and scratch arena), never mutating `VulkanGpu`'s shared scratch `arena`."""
    var rec_addrs: List[Int]
    var breadcrumb_buf_addr: Int
    var pass_ids: List[Int]
    var marker_values: List[UInt32]
    var ok_flags: List[UInt8]
    var cmd_buffers_out: List[Int]

    def __init__(out self, n_tasks: Int, breadcrumb_buf_addr: Int):
        self.rec_addrs = List[Int](length=n_tasks, fill=0)
        self.breadcrumb_buf_addr = breadcrumb_buf_addr
        self.pass_ids = List[Int](length=n_tasks, fill=0)
        self.marker_values = List[UInt32](length=n_tasks, fill=UInt32(0))
        self.ok_flags = List[UInt8](length=n_tasks, fill=UInt8(0))
        self.cmd_buffers_out = List[Int](length=n_tasks, fill=0)


def _parallel_worker_record_fn(ctx_addr: Int, task_idx: Int):
    ref pctx = Pointer[_ParallelWorkerRecordCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    if task_idx < 0 or task_idx >= len(pctx.rec_addrs):
        return
    var r_addr = pctx.rec_addrs[task_idx]
    if r_addr == 0:
        return
    ref rec = Pointer[CommandRecorder, MutAnyOrigin](unsafe_from_address=r_addr)[unsafe_offset=0]
    if not rec.begin():
        return
    if pctx.breadcrumb_buf_addr != 0:
        ref bbuf = Pointer[GpuBuffer, MutAnyOrigin](unsafe_from_address=pctx.breadcrumb_buf_addr)[unsafe_offset=0]
        rec.write_breadcrumb(bbuf, pctx.pass_ids[task_idx], pctx.marker_values[task_idx])
    rec.memory_barrier2(
        PIPELINE_COMPUTE | PIPELINE_TRANSFER,
        Int(ACCESS_SHADER_WRITE | ACCESS_TRANSFER_WRITE),
        PIPELINE_ALL_COMMANDS,
        Int(ACCESS_SHADER_READ | ACCESS_MEMORY_READ),
    )
    if rec.end():
        pctx.ok_flags[task_idx] = UInt8(1)
        pctx.cmd_buffers_out[task_idx] = rec.cmd_buffer


def _rg_cb_meshlet_cull_p1(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_meshlet_cull_p1(ctx, pass_id, cmd_slot)


def _rg_cb_visbuffer_opaque(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_visbuffer_opaque(ctx, pass_id, cmd_slot)


def _rg_cb_visbuffer_alphamask_p2(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_visbuffer_alphamask_p2(ctx, pass_id, cmd_slot)


def _rg_cb_vsm_mark_async(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_vsm_mark_async(ctx, pass_id, cmd_slot)


def _rg_cb_sota_shadow_gpu(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_sota_shadow_gpu(ctx, pass_id, cmd_slot)


def _rg_cb_sota_atmosphere(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_sota_atmosphere(ctx, pass_id, cmd_slot)


def _rg_cb_dynamic_blas_refit(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = ren.emit_ssa_pass_barriers_rec(rec, pass_id, "DynamicBlasRefitAsync", include_images=False)
    _ = cmd_slot
    return True


def _rg_cb_froxel(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_froxel(ctx, pass_id, cmd_slot)


def _rg_cb_rt_sun_shadow(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_rt_sun_shadow(ctx, pass_id, cmd_slot)


def _rg_cb_cloud_shadow(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_cloud_shadow(ctx, pass_id, cmd_slot)


def _rg_cb_deferred_tile_clusters(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_deferred_tile_clusters(ctx, pass_id, cmd_slot)


def _rg_cb_deferred_shade(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_deferred_shade(ctx, pass_id, cmd_slot)


def _rg_cb_sdf_gi_surfcache(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_sdf_gi_surfcache(ctx, pass_id, cmd_slot)


def _rg_cb_gpu_particles_vfx(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_gpu_particles_vfx(ctx, pass_id, cmd_slot)


def _rg_cb_cinema_display_tonemap(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_cinema_display_tonemap(ctx, pass_id, cmd_slot)


def _rg_cb_restir_di(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_restir_di(ctx, pass_id, cmd_slot)


def _rg_cb_restir_gi_export(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_restir_gi_export(ctx, pass_id, cmd_slot)


def _rg_cb_max_tc_nrc(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_max_tc_nrc(ctx, pass_id, cmd_slot)


def _rg_cb_restir_gi_nrc_merge(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_restir_gi_nrc_merge(ctx, pass_id, cmd_slot)


def _rg_cb_svgf_denoise(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_svgf_denoise(ctx, pass_id, cmd_slot)


def _rg_cb_spec_reblur(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_spec_reblur(ctx, pass_id, cmd_slot)


def _rg_cb_kbuffer_oit_glass_water(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_kbuffer_oit_glass_water(ctx, pass_id, cmd_slot)


def _rg_cb_3dgs(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_3dgs(ctx, pass_id, cmd_slot)


def _rg_cb_tsr4_pack(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_tsr4_pack(ctx, pass_id, cmd_slot)


def _rg_cb_tsr4_resolve(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_tsr4_resolve(ctx, pass_id, cmd_slot)


def _rg_cb_bloom(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_bloom(ctx, pass_id, cmd_slot)


def _rg_cb_display_tonemap_ui(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_display_tonemap_ui(ctx, pass_id, cmd_slot)


def _rg_cb_pathtrace_and_denoise(
    ctx_addr: Int, pass_id: Int, cmd_slot: Int, batch_idx: Int, mut rec: CommandRecorder
) -> Bool:
    _ = batch_idx
    ref ctx = Pointer[_RgFrameExecCtx, MutAnyOrigin](unsafe_from_address=ctx_addr)[unsafe_offset=0]
    ref ren = Pointer[FlintAaaVulkanRenderer, MutAnyOrigin](unsafe_from_address=ctx.ren_addr)[unsafe_offset=0]
    _ = rec.cmd_buffer
    return ren._rg_exec_pathtrace_and_denoise(ctx, pass_id, cmd_slot)


struct FlintAaaVulkanRenderer(Movable):
    """100% Pure-Mojo Vulkan 1.3/1.4 Hardware AAA Renderer (`V12 -> V15`)."""
    var vk: VulkanGpu
    var active: Bool
    var output_w: Int
    var output_h: Int
    var render_w: Int
    var render_h: Int
    var tsr_scale: Float32
    var max_draws: Int
    var max_instances: Int
    var max_surfcache_tris: Int

    # Ring-Buffered CPU/GPU Multi-Buffering (Feature 14)
    var ring_globals: List[GpuBuffer]
    var ring_instances: List[GpuBuffer]
    var ring_as_instances: List[GpuBuffer]
    var ring_indirect: List[GpuBuffer]
    var ring_alphamask_indirect: List[GpuBuffer]
    var ring_outline_indirect: List[GpuBuffer]
    var ring_clusters: List[GpuBuffer]
    var ring_surfcache: List[GpuBuffer]
    var ring_oit_staging: List[GpuBuffer]
    var ring_draw_pairs: List[GpuBuffer]
    var ring_draw_pairs_alpha: List[GpuBuffer]
    var ring_draw_pairs_outline: List[GpuBuffer]
    var draw_pairs_cap: Int
    var staging_ring: LinearStagingRing
    var last_instanced_vis_draws: Int
    var last_instanced_vis_instances: Int
    var last_worklist_meshlets: Int
    var side_cmd_base: Int
    var last_async_compute_submits: Int
    var prev_submitted_fence: UInt64
    var swapchain_img_binding: Int
    var ring_tlas: List[VulkanAccelStruct]
    var ring_tlas_cap: List[Int]  # instance capacity each slot's TLAS + shared scratch were sized for
    var desc_sets: List[Int]
    var desc_sets_alpha: List[Int]
    var desc_sets_outline: List[Int]
    var frame_fences: List[UInt64]
    var slot_prof_pairs: List[List[Tuple[String, Int]]]
    var slot_frame_q: List[Int]
    var slot_has_pending_queries: List[Bool]
    var slot_query_frame_index: List[Int]
    var slot_query_cpu_ticks: List[UInt64]
    var swapchain_out_of_date: Bool
    var last_multi_cb_submits: Int
    var last_worker_recorder_submits: Int
    var last_parallel_worker_recorders_used: Int
    var rg_job_pool: JobPool
    var rg_job_pool_started: Bool

    # Frame-time instrumentation (refreshed by every `render_frame`; read-only for callers)
    var last_cpu_prev_wait_ms: Float64  # deferred mode: wait on the previous frame's fence
    var last_cpu_pack_ms: Float64  # instance / globals / cluster / TLAS-capacity packing
    var last_cpu_vsm_ms: Float64  # VSM request processing + indirect page packing
    var last_cpu_record_ms: Float64  # command-buffer recording
    var last_cpu_submit_wait_ms: Float64  # vkQueueSubmit (+ fence wait in synchronous mode)
    var last_frame_gpu_ms: Float64  # whole-frame TOP->BOTTOM timestamp pair (incl. TLAS, skin, readback copy)
    var last_vsm_dirty_pages: Int
    var last_cpu_vsm_table_ms: Float64  # part of `last_cpu_vsm_ms`: VSM table alloc + host read/write copies
    var last_cpu_vsm_requests_ms: Float64  # part of `last_cpu_vsm_ms`: `vsm.process_requests`

    # Opt-in deferred readback (default False = unchanged synchronous behaviour). When True and no swapchain
    # is attached, `render_frame()` submits without waiting; the next `render_frame()` waits on that fence,
    # so `readback_pixels_into()` returns the previous frame. `capture_readback=True` stays synchronous.
    var deferred_readback: Bool
    var force_readback: Bool
    var enable_vsm_clipmap_cascades: Bool
    var vsm_cascade_matrices: List[List[Float32]]
    var vsm_cascade_page_origins: List[Tuple[Int, Int]]
    var readback_extra: List[GpuBuffer]  # per-slot readback buffers for slots >= 1 (slot 0 = `buf_ldr_readback`)
    var readback_ready_slot: Int  # slot whose readback buffer holds the latest completed frame
    var pending_slot: Int  # slot of a submitted-but-not-yet-waited deferred frame (-1 = none)
    var pending_prof_pairs: List[Tuple[String, Int]]
    var pending_frame_q: Int
    var pending_query_frame_index: Int
    var pending_query_cpu_ticks: UInt64
    var pending_n_inst: Int

    # UI Overlay Pass (Feature 15)
    var pipe_ui_overlay: Int
    var pipe_ui_glass_kawase: Int
    var pipe_ui_glass_kawase_direct: Int
    var pipe_scrgb_pack: Int
    var ui_draw_list: UiDrawList
    var ui_font: SdfFont
    var ui_font_img: VulkanImage
    var ui_font_atlas_slot: Int
    var ui_time_sec: Float32
    var ui_dpi_scale: Float32
    var ui_global_flags: UInt32

    # Descriptor & Pipeline handles
    var dsl: Int
    var pipe_layout: Int
    var desc_pool: Int
    var desc_set: Int
    var pipe_visbuffer_gfx: Int
    var pipe_visbuffer_alphamask_gfx: Int
    var pipe_vsm_mark: Int
    var pipe_vsm_gfx: Int
    var pipe_vsm_alphamask_gfx: Int
    var pipe_surfcache: Int
    var pipe_surfcache_wrc_bounce: Int
    var pipe_cluster_cull: Int
    var pipe_dq_skinning: Int
    var pipe_tile_classify: Int
    var pipe_shade_sky: Int
    var pipe_shade_unlit: Int
    var pipe_shade_pbr: Int
    var pipe_shade_foliage_sss: Int
    var pipe_shade_complex: Int
    var pipe_shade_pbr_packed: Int
    var pipe_shade_foliage_sss_packed: Int
    var pipe_shade_complex_packed: Int
    var pipe_vat_crowd_eval: Int
    var pipe_terrain_clipmap_eval: Int
    var pipe_svgf_reproject: Int
    var pipe_svgf_atrous: Int
    var pipe_oit_vol: Int
    var pipe_luma_hist: Int
    var pipe_adapt_exp: Int
    var pipe_bloom_down: Int
    var pipe_bloom_up: Int
    var pipe_bokeh_dof: Int
    var pipe_spec_reblur_temp: Int
    var pipe_spec_reblur_atrous: Int
    var pipe_froxel_inject: Int
    var pipe_froxel_prefix: Int
    var pipe_froxel_march: Int
    var pipe_particle_clear: Int
    var pipe_particle_sim: Int
    var pipe_particle_comp: Int
    var pipe_particle_ribbon_build: Int
    var pipe_particle_mesh_sim: Int
    var pipe_particle_flipbook: Int
    var pipe_water_refract: Int
    var pipe_rt_shadow_trace: Int
    var pipe_rt_shadow_filter: Int
    var pipe_glass_refract: Int
    var pipe_glass_hzb_ssr: Int
    var pipe_kbuf_tri_raster: Int
    var pipe_kbuf_tri_resolve: Int
    var pipe_pathtrace: Int
    var pipe_impostor_visbuffer: Int
    # Flint v7 Image-Backed TSR v4 + FXAA Fallback (`BIND_TSR4_*` 8-binding layout)
    var tsr4_dsl: Int
    var tsr4_pipe_layout: Int
    var tsr4_desc_pool: Int
    var tsr4_desc_sets: List[Int]
    var tsr4_cur_img: VulkanImage
    var tsr4_meta_img: VulkanImage
    var tsr4_hist_a: VulkanImage
    var tsr4_hist_b: VulkanImage
    var tsr4_lock_a: VulkanImage
    var tsr4_lock_b: VulkanImage
    var pipe_tsr4_pack: Int
    var pipe_tsr4_resolve: Int
    var pipe_fxaa_fallback: Int
    var tsr4_parity: Int
    var tsr4_history_valid: Bool
    var tsr4_frames_executed: Int
    var pipe_motion_blur: Int
    var pipe_display_tonemap: Int
    var pipe_display_tonemap_direct: Int
    var pipe_ui_overlay_direct: Int
    var pipe_display_present_gfx: Int
    var pipe_ui_present_gfx: Int
    var present_gfx_format: UInt32
    var pipe_npr_outline_gfx: Int
    var pipe_npr_cel_shade: Int
    var pipe_npr_post_fx: Int

    # Samplers & Images
    var samp_aniso16: Int
    var samp_aniso16_min_lod: List[Int]
    var samp_linear_clamp: Int
    var samp_linear_repeat: Int
    var samp_nearest: Int
    var pending_bindless_desc_writes: List[List[Tuple[Int, Int, Int]]]
    var deferred_destroy_images: List[List[VulkanImage]]
    var bindless_free_slots: List[Int]
    var bindless_resident_min_mip: List[Int]
    var bindless_vram_bytes: List[Int]
    var bindless_layouts_init: List[Bool]
    var bindless_slot_generations: List[UInt64]
    var _next_bindless_gen: UInt64
    var fallback_white_slot: Int
    var vis_img: VulkanImage
    var depth_img: VulkanImage
    var post_alias_img: VulkanImage
    var aliased_buf_heap: Int
    var aliased_img_heap: Int
    var hiz_img: VulkanImage
    var hiz_mip_views: List[Int]
    var hiz_mip_binding_base: Int
    var hiz_mip_levels: Int
    var hiz_valid: Bool
    var pso_cache_path: String
    var push_scratch: List[UInt32]
    var scratch_sc_tri_counts: List[Int]
    var scratch_instanced_draws: List[_InstancedVisDraw]
    var scratch_vsm_tbl: List[UInt32]
    var scratch_q_buf: List[UInt64]
    var last_suboptimal_recreate_sec: Float64
    var vsm_img: VulkanImage
    var brdf_lut_img: VulkanImage
    var ltc_lut_img: VulkanImage
    var env_cube_img: VulkanImage
    var bindless_images: List[VulkanImage]

    # Storage & Staging Buffers
    var buf_vertices: GpuBuffer
    var buf_indices: GpuBuffer
    var buf_meshlets: GpuBuffer
    var buf_instances: GpuBuffer
    var buf_materials: GpuBuffer
    var buf_indirect: GpuBuffer
    var buf_globals: GpuBuffer
    var buf_hdr_out: GpuBuffer
    var buf_history: GpuBuffer
    var buf_surfcache: GpuBuffer
    var buf_oit_nodes: GpuBuffer
    var buf_clusters: GpuBuffer
    var buf_skinning: GpuBuffer
    var buf_post_scratch: GpuBuffer
    var buf_staging: GpuBuffer

    # Ray-Tracing Acceleration Structures
    var mesh_blas: List[VulkanAccelStruct]
    var frame_tlas: VulkanAccelStruct
    var buf_as_instances: GpuBuffer
    var dynamic_blas_scratch_bytes: Int
    var buf_as_scratch: GpuBuffer
    var buf_ldr_readback: GpuBuffer
    var buf_indirect_phase2: GpuBuffer
    var buf_alphamask_indirect: GpuBuffer
    var buf_outline_indirect: GpuBuffer
    var buf_occluded_candidates: GpuBuffer
    var pending_skin_updates: List[AaaSkinnedMeshEntry]
    var pending_skin_meta: List[_PendingSkinMeta]
    var pending_skin_copies: List[Tuple[Int, List[UInt32]]]
    var pending_vertex_copies: List[Tuple[Int, List[UInt32]]]
    var pending_material_copies: List[Tuple[Int, List[UInt32]]]
    var frame_instance_params: List[Float32]
    var skin_bones_initialized: List[Bool]

    # CPU Scene & Subsystems
    var geom: AaaGeometryPool
    var materials: List[AaaMaterial]
    var material_live: List[Bool]
    var free_material_ids: List[Int]
    var glass_materials: List[AaaGlassParams]  # optics of the transparent materials (`aaa_glass.mojo`)
    var cel_materials: List[AaaCelParams]
    var free_outline_mat_ids: List[Int]
    var vfx_materials: List[AaaStylizedVfxParams]
    var surface_shaders: List[AaaSurfaceShaderEntry]
    var surface_shader_params: List[ShaderParamBlock]
    var surface_shader_params_live: List[Bool]
    var surface_shader_name_to_id: Dict[String, Int]
    # Live Audio-Reactive Telemetry (`BIND_AAA_GLOBALS[3816..3831]` -> `u_audio[4]`)
    var audio_telemetry_words: List[Float32]
    # Opt-in Post-OETF 32^3 `.cube` 3D LUT, Pre-Tonemap ASC-CDL & Stylized Lookdev Passes
    var stylized_lookdev: StylizedLookdevConfig
    var flook_profile: FlookLookdevProfile
    var lut3d_slot: Int
    var lut3d_intensity: Float32
    var lut3d_flags: UInt32
    var lut3d_cdl_slope: Vec3
    var lut3d_cdl_offset: Vec3
    var lut3d_cdl_power: Vec3
    var pipe_lut3d_grade: Int
    var pipe_stylized_kuwahara: Int
    var pipe_stylized_crease_ink: Int
    var pipe_stylized_hatch_halftone: Int
    var pipe_stylized_object_hatch: Int
    # Bounds-Checked `GpuBufferLayout` & Live Bet F / MAX GPU Pipeline State (all opt-in, default OFF!)
    var post_scratch_layout: GpuBufferLayout
    var history_layout: GpuBufferLayout
    var layout_restir_di_ping: Int
    var layout_restir_di_pong: Int
    var layout_restir_gi_ping: Int
    var layout_restir_gi_pong: Int
    var layout_cloud_shadow_off: Int
    var layout_fft_c0_h0: Int
    var layout_fft_c1_h0: Int
    var layout_fft_tmp_a: Int
    var layout_fft_tmp_b: Int
    var layout_fft_h_out: Int
    var layout_fft_dx_out: Int
    var layout_fft_dz_out: Int
    var layout_fft_c0_surf: Int
    var layout_fft_c1_surf: Int
    var enable_restir_gi: Bool
    var enable_neural_nrc: Bool
    var nrc_blend: Float32
    var nrc_train_lr: Float32
    var nrc_train_iters: Int
    var cloud_shadow_strength: Float32
    var cloud_shadow_extent_m: Float32
    var cloud_shadow_dim: Int
    var enable_fft_ocean: Bool
    var fft_ocean_cfg: FftOceanConfig
    var fft_ocean_n: Int
    var fft_ocean_h0_uploaded: Bool
    var shoreline_wet_band_m: Float32
    var pipe_restir_di_init: Int
    var pipe_restir_di_temporal: Int
    var pipe_restir_di_spatial: Int
    var pipe_restir_gi_sample: Int
    var pipe_restir_gi_merge: Int
    var pipe_cloud_shadow: Int
    var pipe_ocean_fft_spec: Int
    var pipe_ocean_fft_butterfly: Int
    var pipe_ocean_fft_pack: Int
    var nrc_desc_pool: Int
    var nrc_desc_sets: List[Int]
    var nrc_max_ctx: Optional[DeviceContext]
    var nrc_queries_buf: Optional[SharedGpuBuffer]
    var nrc_train_buf: Optional[SharedGpuBuffer]
    var nrc_radiance_buf: Optional[SharedGpuBuffer]
    var nrc_timeline: Optional[SharedGpuTimeline]
    var nrc_cache: Optional[NeuralRadianceCache]
    var nrc_allocated_pix: Int
    var ext_instances_vk_buffer: Int
    var ext_instances_size: Int
    var ext_instances_count: Int
    var ext_instances_mesh_id: Int
    var ext_instances_wait_sem: Int
    var ext_instances_wait_val: UInt64
    var last_submit_split_count: Int
    var restir_di_frames_executed: Int
    var restir_gi_frames_executed: Int
    var nrc_frames_executed: Int
    var cloud_shadow_frames_executed: Int
    var fft_ocean_frames_executed: Int
    var flook_pre_tsr_frames_executed: Int
    # Opt-in Wave 3B (Bet J): Relightable 2DGS Surfels, Optical RT Caustics & Toroidal Weather Surface (all OFF by default!)
    var enable_2dgs_surfels: Bool
    var enable_rt_caustics: Bool
    var enable_weather_surface: Bool
    var surfel_2dgs_max_count: Int
    var surfel_2dgs_count: Int
    var surfel_2dgs_flat: List[Float32]
    var surfel_2dgs_dirty: Bool
    var surfel_2dgs_ext_vk_buf: Int
    var surfel_2dgs_ext_count: Int
    var caustics_cfg: CausticsRtConfig
    var weather_surface_cfg: WeatherSurfaceConfig
    var weather_surface_ping: Int
    var layout_2dgs_surfels: Int
    var layout_2dgs_keys_a: Int
    var layout_2dgs_vals_a: Int
    var layout_2dgs_keys_b: Int
    var layout_2dgs_vals_b: Int
    var layout_2dgs_meta: Int
    var layout_2dgs_bhist: Int
    var layout_2dgs_boff: Int
    var layout_2dgs_bsums: Int
    var layout_2dgs_ranges: Int
    var layout_caustics_a: Int
    var layout_caustics_b: Int
    var layout_weather_a: Int
    var layout_weather_b: Int
    var pipe_2dgs_project: Int
    var pipe_2dgs_radix_hist: Int
    var pipe_2dgs_blelloch_scan: Int
    var pipe_2dgs_blelloch_add: Int
    var pipe_2dgs_radix_scatter: Int
    var pipe_2dgs_tile_ranges: Int
    var pipe_2dgs_raster: Int
    var pipe_caustics_splat: Int
    var pipe_caustics_blur: Int
    var pipe_caustics_composite: Int
    var pipe_weather_sim: Int
    var pipe_weather_apply: Int
    var surfel_2dgs_frames_executed: Int
    var caustics_rt_frames_executed: Int
    var weather_surface_frames_executed: Int
    # Dedicated Non-Colliding 3D Gaussian Splatting (`3DGS`, `aaa_3dgs.mojo`)
    var enable_3dgs_splats: Bool
    var gs3d_direct_mode: Bool
    var gs3d_max_sh_degree: Int
    var gs3d_count: Int
    var gs3d_cap: Int
    var gs3d_cloud_count: Int
    var gs3d_cloud_cap: Int
    var gs3d_flat: List[Float32]
    var gs3d_dirty: Bool
    var gs3d_frame_draws: List[Tuple[Int, Mat4, Int]]
    var gs3d_dsl: Int
    var gs3d_pipe_layout: Int
    var gs3d_desc_pool: Int
    var gs3d_desc_sets: List[Int]
    var pipe_3dgs_project: Int
    var pipe_3dgs_radix_hist: Int
    var pipe_3dgs_radix_scan: Int
    var pipe_3dgs_radix_scatter: Int
    var pipe_3dgs_raster: Int
    var pipe_3dgs_tile_count: Int
    var pipe_3dgs_tile_expand: Int
    var pipe_3dgs_tile_scan: Int
    var pipe_3dgs_tile_add: Int
    var pipe_3dgs_tile_hist: Int
    var pipe_3dgs_tile_scatter: Int
    var pipe_3dgs_tile_ranges: Int
    var pipe_3dgs_tile_raster: Int
    var gs3d_keys_cap: Int
    var buf_3dgs_splats: GpuBuffer
    var buf_3dgs_clouds: GpuBuffer
    var buf_3dgs_proj: GpuBuffer
    var buf_3dgs_keys_a: GpuBuffer
    var buf_3dgs_vals_a: GpuBuffer
    var buf_3dgs_keys_b: GpuBuffer
    var buf_3dgs_vals_b: GpuBuffer
    var buf_3dgs_meta: GpuBuffer
    var gs3d_frames_executed: Int
    # Dedicated 500K Indirect GPU Foliage Field (zero Set 0 collision!) & Clustered RNM Decals
    var foliage_dsl: Int
    var foliage_pipe_layout: Int
    var foliage_desc_pool: Int
    var foliage_desc_sets: List[Int]
    var pipe_foliage_cull: Int
    var pipe_foliage_fwd_gfx: Int
    var buf_foliage_blades: GpuBuffer
    var buf_foliage_indirect: GpuBuffer
    var buf_foliage_visible: GpuBuffer
    var buf_foliage_tramples: GpuBuffer
    var buf_foliage_idx_lod0: GpuBuffer
    var buf_foliage_idx_lod1: GpuBuffer
    var foliage_blade_count: Int
    var foliage_blade_cap: Int
    var foliage_lod0_dist_sq: Float32
    var foliage_fade_end_sq: Float32
    var foliage_wind: WindFieldState
    var foliage_prev_time_s: Float32
    var foliage_trample_words: List[UInt32]
    var foliage_tramples_dirty: Bool
    var decal_cluster_table: DecalClusterTable
    var camera_feeds: List[CameraFeed]
    var pipe_camera_feed: Int
    var pipe_camera_raster: Int
    var force_raster_camera_feeds: Bool
    var camera_depth: VulkanImage
    var image_effects: List[Int]
    var image_history_valid: Bool
    var commit_image_history: Bool
    var image_frame_dt: Float32
    var external_scene_time_sec: Float32
    var frame_shockwaves: List[AaaShockwaveRing]
    var impact_frame: AaaImpactFrameParams
    var frame_instances: List[AaaDrawInstance]
    var frame_decals: List[GpuDecalVolume]
    var frame_plumes: List[AaaVolumetricPlume]
    var frame_particle_emitters: List[AaaParticleEmitter]
    var frame_vfx_ribbon_strips: List[GpuRibbonStripDesc]
    var frame_vfx_mesh_particles: List[GpuMeshParticleInstance]
    var frame_vfx_sub_emitter_ring: GpuSubEmitterRing
    var particle_ring_cursor: Int
    var particles_ever_active: Bool
    var particle_dt_sec: Float32  # GPU particle simulation step per frame (set it to the game's frame time)
    var frame_cluster_lights: List[AaaClusterLight]
    var cluster_far_z: Float32
    var skinned_mesh_flags: List[Bool]
    var skinned_mesh_bind_slots: List[Int]
    var mesh_double_sided_flags: List[Bool]
    var mesh_alpha_masked_flags: List[Bool]
    var skin_bind_cursor: Int
    var skin_bone_cursor: Int
    var skin_morph_weight_cursor: Int
    var skin_morph_delta_cursor: Int
    var skin_arena: FlintAaaSkinningArena
    var enable_aerial_perspective: Bool
    var aerial_sigma_ext: Vec3
    var aerial_r_term: Vec3
    var aerial_m_term: Vec3
    var aerial_mie_g: Float32
    var vsm: VsmPageManager
    var sota_shadow: SotaShadowState
    var sota_shadow_gpu: SotaShadowGpu
    var sota_shadow_sun_hash: UInt64
    var sota_shadow_prev_casters: List[Tuple[Int, Vec3, Float32]]
    var sota_atmo: SotaAtmosphere
    var layout_sota_atmo: Int
    var sota_ml: SotaMlDenoiser
    var sota_ml_up: SotaMlUpscaler
    var enable_ml_upscale: Bool
    var layout_sota_ml: Int
    var sota_geom: SotaGeometryGpu
    var sota_e: SotaEGpuDriven
    var layout_kbuf_oit: Int
    var frame_translucent_tris: List[TranslucentTriangleDesc]
    var water_volume: AaaWaterVolumeDesc
    var last_device_fault_summary: String
    var render_graph: AaaRenderGraph
    var rg_res_vis: Int
    var rg_res_depth: Int
    var rg_res_indirect: Int
    var rg_res_indirect_p2: Int
    var rg_res_candidates: Int
    var rg_res_vsm_req: Int
    var rg_res_hdr: Int
    var rg_res_oit: Int
    var rg_res_post_img: Int
    var rg_res_svgf: Int
    var rg_res_tsr: Int
    var streamer: AaaResidencyStreamer
    var sh9_irradiance: List[Vec3]
    var env_cube_dim: Int
    var env_mip_levels: Int
    var hdri_active: Bool
    var hdri_show_background: Bool
    var hdri_rotation_deg: Float32
    var hdri_equirect_slot: Int
    var hdri_equirect_width: Int
    var hdri_equirect_height: Int
    var last_tile_classify_counts: List[Int]

    # F18 VAT Crowd & Terrain Clipmap Runtime State
    var vat_clips: List[_VatRegisteredClip]
    var frame_vat_draws: List[_VatDrawRequest]
    var terrain_clipmap_active: Bool
    var terrain_clipmap_desc: TerrainClipmapDesc
    var terrain_material_id: Int
    var terrain_ring_meshes: List[CookedMeshEntry]
    var terrain_ring_origins: List[Tuple[Float32, Float32]]
    var terrain_clipmap_dirty: Bool

    # Camera, Light & Frame State
    var cam_pos: Vec3
    var cam_fwd: Vec3
    var cam_right: Vec3
    var cam_up: Vec3
    var fov_y_deg: Float32
    var ortho_height: Float32
    var far_z: Float32
    var solid_background: Vec3
    var near_z: Float32
    var prev_view_proj: List[Float32]
    var has_prev_vp: Bool
    var sun_dir: Vec3
    var sun_radiance: Vec3
    var sun_angular_radius: Float32
    var sun_shadow_softness: Float32  # angular radius (rad) of the RT sun-shadow cone; < 0 = use `sun_angular_radius`
    var vsm_scene_center: Vec3
    var vsm_ortho_half_extent: Float32
    var ibl_intensity: Float32
    var exposure: Float32
    var enable_cone_cull: Bool
    var enable_hiz_cull: Bool
    var enable_vsm: Bool
    var enable_rt_shadows: Bool
    var enable_restir_di: Bool
    var enable_rt_reflections: Bool
    var enable_rt_gi: Bool
    var furnace_white_dome: Bool
    var gi_rays_per_pixel: Int
    var svgf_passes: Int
    var svgf_sigma_luma: Float32
    var display_mode: UInt32
    var hdr_peak_luminance_nits: Float32
    var hdr_paper_white_nits: Float32
    var svgf_jitter_depth: Bool
    var tsr_history_weight: Float32
    var tsr_sharpness: Float32
    var max_lod_error_px: Float32
    var camera_lens: AaaPhysicalCamera  # Legacy compatibility field (vignette_strength override for unowned callers)
    var camera_optics: CameraOpticsPacket  # Canonical optical state consumed directly by PT/DoF/post (#096)
    var camera_aperture_blades: Int
    var camera_blade_curvature: Float32
    var camera_max_coc_px: Float32
    var unpacked_gpu_synced: Bool
    var drs_zero_stall_transitions: Int
    var last_flvm_instances_emitted: Int
    var enable_auto_exposure: Bool
    var auto_exposure_speed: Float32
    var auto_exposure_key: Float32
    var ev_compensation: Float32
    var bloom_intensity: Float32
    var bloom_threshold: Float32
    var grade_saturation: Float32  # display grade after tone mapping: 1.0 = unchanged, >1 more vivid
    var grade_contrast: Float32  # 1.0 = unchanged, >1 punchier around mid-grey
    var enable_bokeh_dof: Bool
    var enable_gpu_profiler: Bool
    var enable_async_vsm: Bool
    var vsm_warmed_up: Bool
    var gi_bounces: Int
    var frame_index: Int
    var last_culled_meshlet_draws: Int
    var prev_cam_pos: Vec3
    var has_prev_cam: Bool
    var scene_time_sec: Float32
    var enable_spec_reblur: Bool
    var spec_reblur_passes: Int
    var spec_reblur_valid_frames: Int
    var spec_reblur_prev_w: Int
    var spec_reblur_prev_h: Int
    var pipe_sota_gi_path_resolve: Int
    var pipe_sota_gi_path_upsample: Int
    var layout_sota_gi_lowres: Int
    var sota_gi_lowres_frames_executed: Int
    var last_svgf_history_cap: Float32
    var gi_light_state_valid: Bool
    var gi_prev_sun_dir: Vec3
    var gi_prev_sun_col: Vec3
    var gi_prev_sun_int: Float32
    var gi_prev_ibl_int: Float32
    var gi_prev_cl_hash: UInt64
    var gi_light_change_boost_frames: Int
    var foliage_dissolve_factor: Float32
    var enable_froxel_fog: Bool
    var froxel_valid_frames: Int
    var fog_density: Float32
    var fog_height_falloff: Float32
    var fog_anisotropy_g: Float32
    var fog_base_height_y: Float32
    var fog_albedo: Vec3
    var froxel_far_z: Float32
    var enable_gpu_rain: Bool
    var rain_intensity: Float32
    var weather_wetness: Float32
    var windshield_rain: Float32
    var wind_velocity: Vec3
    var enable_water_plane: Bool
    var water_level_y: Float32
    var water_absorption_rgb: Vec3
    var water_bounds_min_xz: Tuple[Float32, Float32]
    var water_bounds_max_xz: Tuple[Float32, Float32]
    var water_elliptical: Bool  # True: the water is the ellipse inscribed in its bounds (a round pond)
    var water_wave_scale: Float32  # wave amplitude (1 = open-water swell, ~0.3 = calm pond, 0 = mirror)
    var water_foam_band: Float32  # depth (m) below which shoreline foam forms
    var water_foam: Float32  # foam amount (0 = none, 1 = default)
    var enable_motion_blur: Bool
    var motion_blur_shutter: Float32
    var motion_blur_max_px: Float32
    var glare_streak_strength: Float32
    var min_auto_exposure: Float32
    var max_auto_exposure: Float32
    var cloud_coverage: Float32
    var cloud_wind_offset: Vec3
    var cloud_wind_velocity: Vec3
    var cloud_altitude_km: Float32
    var cloud_thickness_km: Float32
    var star_intensity: Float32
    var sky_zenith_clear: Vec3
    var sky_horizon_clear: Vec3
    var layout_pathtrace_accum: Int
    var layout_svgf_atrous_scratch: Int
    var last_local_vsm_regions: Int
    var enable_path_tracer: Bool
    var pt_samples_per_pixel: Int
    var pt_max_bounces: Int
    var pt_aperture_fstop: Float32
    var pt_focus_distance_m: Float32
    var pt_shutter_seconds: Float32
    var pt_sample_index: Int
    var pt_total_samples: Int
    var pt_freeze_accum_reset: Bool
    var pt_accum_state_hash: UInt64
    var pt_material_epoch: Int
    var pt_prev_cam_pos: Vec3
    var pt_prev_cam_fwd: Vec3
    var pt_prev_cam_right: Vec3
    var pt_prev_cam_up: Vec3
    var pt_prev_tan_x: Float32
    var pt_prev_tan_y: Float32
    var pt_prev_fov_y_deg: Float32
    var pt_prev_near_z: Float32
    var pt_has_prev_cam: Bool
    var pt_frames_executed: Int
    var gpu_robust: AaaGpuRobustness  # device loss, async uploads, deferred mesh removal (aaa_gpu_robustness.mojo)
    var bvh_mgr: BvhLifecycleManager  # BLAS compaction, LOD proxy selection, 256B refit scratch, TLAS UPDATE fast-path
    var recovery_textures: List[_RecoveryTextureRecord]
    var recovery_skinned: List[_RecoverySkinnedRecord]
    var frame_impostor_draws: List[_ImpostorVisDraw]
    # Live Wind-Mirror SSBO (`ring_globals[3040..3295]` 2D + `[3296..3555]` vy/3D) & Shallow-Water Height/Velocity Grid (`buf_history`)
    var wind_mirror_enabled: Bool
    var wind_mirror_origin_x: Float32
    var wind_mirror_origin_y: Float32
    var wind_mirror_origin_z: Float32
    var wind_mirror_extent_m: Float32
    var wind_mirror_extent_y_m: Float32
    var wind_mirror_dim: Int
    var wind_mirror_dim_y: Int
    var wind_mirror_packed: List[UInt32]
    var wind_mirror_vy_packed: List[UInt32]
    var wind_mirror_3d_packed: List[UInt32]
    var shallow_water_enabled: Bool
    var shallow_water_origin_x: Float32
    var shallow_water_origin_z: Float32
    var shallow_water_extent_m: Float32
    var shallow_water_extent_z: Float32
    var shallow_water_dim: Int
    var shallow_water_dim_z: Int
    var shallow_water_packed: List[UInt32]
    var shallow_water_dirty: Bool
    var layout_shallow_water: Int
    var skinned_mesh_morph_strides: List[Int]
    var pipe_sdf_unpack_48b: Int
    var pipe_sdf_chunk_indirect: Int
    var buf_sdf_indirect_scratch: GpuBuffer
    # GTAO / SSR / local-light shadow maps / alpha-blended meshes without ray tracing (`aaa_raster_fallbacks.mojo`)
    var raster_fallbacks: AaaRasterFallbacks
    # Flint v10 Live-Cutover State: RG Callback Executor, PT_DENOISE + HDRI Alias, DDGI WRC, SdfGiVolume, Indirect VFX, Impostor VSM/AO, Profiler & Zero-Readback SDF
    var rg_res_tsr4_cur: Int
    var rg_res_tsr4_meta: Int
    var rg_res_vsm_img: Int
    var rg_res_tsr4_hist_a: Int
    var rg_res_tsr4_hist_b: Int
    var rg_res_tsr4_lock_a: Int
    var rg_res_tsr4_lock_b: Int
    var rg_feature_sig: UInt64
    var render_graph_alt: AaaRenderGraph
    var rg_alt_valid: Bool
    var rg_alt_sig: UInt64
    var rg_alt_ids: AaaRenderGraphIds
    var rg_compile_count: Int
    var layout_pathtrace_guides: Int
    var flvm_page_pool_buf: GpuBuffer
    var flvm_residency_buf: GpuBuffer
    var flvm_page_pool_pages: Int
    var flvm_page_words: Int
    var packed_meshlets_full_resync: Bool
    var packed_meshlet_incremental_uploads: Int
    var enable_ml_image_filter: Bool
    var ml_image_filter_mode: Int
    var ml_image_filter_strength: Float32
    var shared_ml_src_img: VulkanImage
    var shared_ml_dst_img: VulkanImage
    var shared_ml_src_gpu: Optional[SharedGpuImage]
    var shared_ml_dst_gpu: Optional[SharedGpuImage]
    var shared_ml_timeline: Optional[SharedGpuTimeline]
    var shared_ml_max_ctx: Optional[GpuMatmul]
    var shared_ml_src_slot: Int
    var shared_ml_dst_slot: Int
    var shared_ml_filter_frames: Int
    var preserve_vis_depth_for_picking: Bool
    var cached_req_p2: VkMemReq
    var cached_req_cand: VkMemReq
    var cached_req_hdr: VkMemReq
    var cached_req_vis: VkMemReq
    var cached_req_depth: VkMemReq
    var cached_req_tsr4_cur: VkMemReq
    var cached_req_tsr4_meta: VkMemReq
    var pt_adaptive_sem_tol: Float32
    var layout_pt_env_alias: Int
    var pt_env_alias_words: List[UInt32]
    var pt_env_alias_dirty: Bool
    var sota_gi: SotaGiSettings
    var pipe_sota_gi_wrc: Int
    var ring_wrc_ctrl_staging: List[GpuBuffer]
    var pipe_sdf_gi_cone: Int
    var layout_sdf_gi_vol: Int
    var sdf_gi_vol_words: List[UInt32]
    var sdf_gi_vol_dirty: Bool
    var sdf_gi_vol_enabled: Bool
    var sdf_gi_ao_weight: Float32
    var sdf_gi_bounce_weight: Float32
    var pipe_impostor_vsm_shadow: Int
    var pipe_impostor_resolve_normal_ao: Int
    var pipe_particle_tile_depth_sort: Int
    var pipe_vfx_ribbon_indirect_gfx: Int
    var pipe_vfx_mesh_indirect_gfx: Int
    var buf_vfx_mesh_indices: GpuBuffer
    var gpu_profiler: Profiler
    var gpu_profiler_zone_ids: Dict[String, Int]
    var sdf_zero_readback_slots: List[_SdfZeroReadbackSlot]
    var deferred_destroy_buffers: List[List[GpuBuffer]]
    # v11: PackedMeshlets (12 B/vert + 3 B/tri) & SW Micro-Tri Rasterizer (`<2 px` clusters)
    var enable_packed_meshlets: Bool
    var enable_sw_micro_tri_raster: Bool
    var pipe_visbuffer_packed_gfx: Int
    var pipe_visbuffer_sw_micro_tri: Int
    var pipe_visbuffer_sw_merge_gfx: Int
    var buf_packed_meta: GpuBuffer
    var buf_packed_verts: GpuBuffer
    var buf_packed_micro_idx: GpuBuffer
    var desc_sets_packed: List[Int]
    var packed_meshlets_dirty: Bool
    var packed_meshlets_count: Int
    # v11: 3DGS SH16 36-word packed upload mode & custom surface shader WPO/forward-alpha pipelines
    var gs3d_use_sh16: Bool
    var gs3d_sh16_active: Bool
    var gs3d_keys_per_splat: Int
    var surface_shader_wpo_pipes: List[Int]
    var surface_shader_alpha_pipes: List[Int]
    var surface_shader_wpo_shadow_pipes: List[Int]
    # v13 (#100): Dynamic pane viewport-scissor override (0 = full attachment extent)
    var pane_scissor_w: Int
    var pane_scissor_h: Int

    def __init__(
        out self,
        width: Int = 640,
        height: Int = 360,
        tsr_scale: Float32 = 1.0,
        max_draws: Int = 131072,
        max_instances: Int = 32768,
        env_cube_dim: Int = 64,
    ):
        self.vk = VulkanGpu()
        self.active = False
        self.output_w = max(16, width)
        self.output_h = max(16, height)
        self.tsr_scale = max(Float32(0.50), min(Float32(1.0), tsr_scale))
        self.render_w = max(8, Int(Float32(self.output_w) * self.tsr_scale + Float32(0.5)))
        self.render_h = max(8, Int(Float32(self.output_h) * self.tsr_scale + Float32(0.5)))
        self.max_draws = max(256, max_draws)
        self.max_instances = min(Int(AAA_MAX_PACKED_INSTANCES), max(256, max_instances))
        self.max_surfcache_tris = AAA_SURFCACHE_DEFAULT_TRIS

        self.dsl = 0
        self.pipe_layout = 0
        self.desc_pool = 0
        self.desc_set = 0
        self.pipe_visbuffer_gfx = 0
        self.pipe_visbuffer_alphamask_gfx = 0
        self.pipe_vsm_mark = 0
        self.pipe_vsm_gfx = 0
        self.pipe_vsm_alphamask_gfx = 0
        self.pipe_surfcache = 0
        self.pipe_surfcache_wrc_bounce = 0
        self.pipe_cluster_cull = 0
        self.pipe_dq_skinning = 0
        self.pipe_tile_classify = 0
        self.pipe_shade_sky = 0
        self.pipe_shade_unlit = 0
        self.pipe_shade_pbr = 0
        self.pipe_shade_foliage_sss = 0
        self.pipe_shade_complex = 0
        self.pipe_shade_pbr_packed = 0
        self.pipe_shade_foliage_sss_packed = 0
        self.pipe_shade_complex_packed = 0
        self.pipe_vat_crowd_eval = 0
        self.pipe_terrain_clipmap_eval = 0
        self.pipe_svgf_reproject = 0
        self.pipe_svgf_atrous = 0
        self.pipe_oit_vol = 0
        self.pipe_luma_hist = 0
        self.pipe_adapt_exp = 0
        self.pipe_bloom_down = 0
        self.pipe_bloom_up = 0
        self.pipe_bokeh_dof = 0
        self.pipe_spec_reblur_temp = 0
        self.pipe_spec_reblur_atrous = 0
        self.pipe_froxel_inject = 0
        self.pipe_froxel_prefix = 0
        self.pipe_froxel_march = 0
        self.pipe_particle_clear = 0
        self.pipe_particle_sim = 0
        self.pipe_particle_comp = 0
        self.pipe_particle_ribbon_build = 0
        self.pipe_particle_mesh_sim = 0
        self.pipe_particle_flipbook = 0
        self.pipe_water_refract = 0
        self.pipe_rt_shadow_trace = 0
        self.pipe_rt_shadow_filter = 0
        self.pipe_glass_refract = 0
        self.pipe_glass_hzb_ssr = 0
        self.pipe_kbuf_tri_raster = 0
        self.pipe_kbuf_tri_resolve = 0
        self.pipe_pathtrace = 0
        self.pipe_impostor_visbuffer = 0
        self.tsr4_dsl = 0
        self.tsr4_pipe_layout = 0
        self.tsr4_desc_pool = 0
        self.tsr4_desc_sets = List[Int]()
        self.tsr4_cur_img = VulkanImage()
        self.tsr4_meta_img = VulkanImage()
        self.tsr4_hist_a = VulkanImage()
        self.tsr4_hist_b = VulkanImage()
        self.tsr4_lock_a = VulkanImage()
        self.tsr4_lock_b = VulkanImage()
        self.pipe_tsr4_pack = 0
        self.pipe_tsr4_resolve = 0
        self.pipe_fxaa_fallback = 0
        self.tsr4_parity = 0
        self.tsr4_history_valid = False
        self.tsr4_frames_executed = 0
        self.pipe_motion_blur = 0
        self.pipe_display_tonemap = 0
        self.pipe_display_tonemap_direct = 0
        self.pipe_ui_overlay_direct = 0
        self.pipe_display_present_gfx = 0
        self.pipe_ui_present_gfx = 0
        self.present_gfx_format = 0
        self.pipe_npr_outline_gfx = 0
        self.pipe_npr_cel_shade = 0
        self.pipe_npr_post_fx = 0

        self.samp_aniso16 = 0
        self.samp_aniso16_min_lod = List[Int]()
        self.samp_linear_clamp = 0
        self.samp_linear_repeat = 0
        self.samp_nearest = 0
        self.pending_bindless_desc_writes = List[List[Tuple[Int, Int, Int]]]()
        self.deferred_destroy_images = List[List[VulkanImage]]()
        for _ in range(FRAMES_IN_FLIGHT):
            self.pending_bindless_desc_writes.append(List[Tuple[Int, Int, Int]]())
            self.deferred_destroy_images.append(List[VulkanImage]())
        self.bindless_free_slots = List[Int]()
        self.bindless_resident_min_mip = List[Int]()
        self.bindless_vram_bytes = List[Int]()
        self.bindless_layouts_init = List[Bool]()
        self.bindless_slot_generations = List[UInt64]()
        self._next_bindless_gen = UInt64(1)
        self.fallback_white_slot = -1
        self.vis_img = VulkanImage()
        self.depth_img = VulkanImage()
        self.post_alias_img = VulkanImage()
        self.aliased_buf_heap = 0
        self.aliased_img_heap = 0
        self.hiz_img = VulkanImage()
        self.hiz_mip_views = List[Int]()
        self.hiz_mip_binding_base = BIND_AAA_SWAPCHAIN_IMG + 1
        self.hiz_mip_levels = 1
        self.hiz_valid = False
        self.pso_cache_path = resolve_pso_cache_path()
        self.push_scratch = List[UInt32](length=AAA_PUSH_WORDS, fill=0)
        self.scratch_sc_tri_counts = List[Int]()
        self.scratch_instanced_draws = List[_InstancedVisDraw]()
        self.scratch_vsm_tbl = List[UInt32](length=VSM_TABLE_WORDS, fill=0)
        self.scratch_q_buf = List[UInt64](length=2, fill=0)
        self.last_suboptimal_recreate_sec = Float64(-10.0)
        self.vsm_img = VulkanImage()
        self.brdf_lut_img = VulkanImage()
        self.ltc_lut_img = VulkanImage()
        self.env_cube_img = VulkanImage()
        self.bindless_images = List[VulkanImage]()

        self.buf_vertices = GpuBuffer()
        self.buf_indices = GpuBuffer()
        self.buf_meshlets = GpuBuffer()
        self.buf_instances = GpuBuffer()
        self.buf_materials = GpuBuffer()
        self.buf_indirect = GpuBuffer()
        self.buf_globals = GpuBuffer()
        self.buf_hdr_out = GpuBuffer()
        self.buf_history = GpuBuffer()
        self.buf_surfcache = GpuBuffer()
        self.buf_oit_nodes = GpuBuffer()
        self.buf_clusters = GpuBuffer()
        self.buf_skinning = GpuBuffer()
        self.buf_post_scratch = GpuBuffer()
        self.buf_staging = GpuBuffer()
        self.buf_indirect_phase2 = GpuBuffer()
        self.buf_alphamask_indirect = GpuBuffer()
        self.buf_outline_indirect = GpuBuffer()
        self.buf_occluded_candidates = GpuBuffer()

        self.ring_globals = List[GpuBuffer]()
        self.ring_instances = List[GpuBuffer]()
        self.ring_as_instances = List[GpuBuffer]()
        self.ring_indirect = List[GpuBuffer]()
        self.ring_alphamask_indirect = List[GpuBuffer]()
        self.ring_outline_indirect = List[GpuBuffer]()
        self.ring_clusters = List[GpuBuffer]()
        self.raster_fallbacks = AaaRasterFallbacks()
        self.ring_surfcache = List[GpuBuffer]()
        self.ring_oit_staging = List[GpuBuffer]()
        self.ring_draw_pairs = List[GpuBuffer]()
        self.ring_draw_pairs_alpha = List[GpuBuffer]()
        self.ring_draw_pairs_outline = List[GpuBuffer]()
        self.draw_pairs_cap = max(16384, self.max_draws) * 5
        self.staging_ring = LinearStagingRing()
        self.last_instanced_vis_draws = 0
        self.last_instanced_vis_instances = 0
        self.last_worklist_meshlets = 0
        self.side_cmd_base = -1
        self.last_async_compute_submits = 0
        self.prev_submitted_fence = 0
        self.swapchain_img_binding = BIND_AAA_SWAPCHAIN_IMG
        self.ring_tlas = List[VulkanAccelStruct]()
        self.ring_tlas_cap = List[Int]()
        self.desc_sets = List[Int]()
        self.desc_sets_alpha = List[Int]()
        self.desc_sets_outline = List[Int]()
        self.frame_fences = List[UInt64]()
        self.slot_prof_pairs = List[List[Tuple[String, Int]]]()
        self.slot_frame_q = List[Int]()
        self.slot_has_pending_queries = List[Bool]()
        self.slot_query_frame_index = List[Int]()
        self.slot_query_cpu_ticks = List[UInt64]()
        self.swapchain_out_of_date = False
        self.last_multi_cb_submits = 0
        self.last_worker_recorder_submits = 0
        self.last_parallel_worker_recorders_used = 0
        self.rg_job_pool = JobPool()
        self.rg_job_pool_started = False

        self.last_cpu_prev_wait_ms = 0.0
        self.last_cpu_pack_ms = 0.0
        self.last_cpu_vsm_ms = 0.0
        self.last_cpu_record_ms = 0.0
        self.last_cpu_submit_wait_ms = 0.0
        self.last_frame_gpu_ms = 0.0
        self.last_vsm_dirty_pages = 0
        self.last_cpu_vsm_table_ms = 0.0
        self.last_cpu_vsm_requests_ms = 0.0
        self.deferred_readback = False
        self.force_readback = False
        self.enable_vsm_clipmap_cascades = True
        self.vsm_cascade_matrices = List[List[Float32]]()
        self.vsm_cascade_page_origins = List[Tuple[Int, Int]]()
        self.readback_extra = List[GpuBuffer]()
        self.readback_ready_slot = 0
        self.pending_slot = -1
        self.pending_prof_pairs = List[Tuple[String, Int]]()
        self.pending_frame_q = -1
        self.pending_query_frame_index = 0
        self.pending_query_cpu_ticks = UInt64(0)
        self.pending_n_inst = 0

        self.pipe_ui_overlay = 0
        self.pipe_ui_glass_kawase = 0
        self.pipe_ui_glass_kawase_direct = 0
        self.pipe_scrgb_pack = 0
        self.ui_draw_list = UiDrawList()
        self.ui_font = SdfFont()
        self.ui_font_img = VulkanImage()
        self.ui_font_atlas_slot = -1
        self.ui_time_sec = 0.0
        self.ui_dpi_scale = 1.0
        self.ui_global_flags = 0

        self.mesh_blas = List[VulkanAccelStruct]()
        self.frame_tlas = VulkanAccelStruct()
        self.buf_as_instances = GpuBuffer()
        self.dynamic_blas_scratch_bytes = 0
        self.buf_as_scratch = GpuBuffer()
        self.buf_ldr_readback = GpuBuffer()
        self.pending_skin_updates = List[AaaSkinnedMeshEntry]()
        self.pending_skin_meta = List[_PendingSkinMeta]()
        self.pending_skin_copies = List[Tuple[Int, List[UInt32]]]()
        self.pending_vertex_copies = List[Tuple[Int, List[UInt32]]]()
        self.pending_material_copies = List[Tuple[Int, List[UInt32]]]()
        self.frame_instance_params = List[Float32]()
        self.skin_bones_initialized = List[Bool](length=AAA_MAX_SKIN_BONES, fill=False)

        self.geom = AaaGeometryPool(packed_primary=True)
        self.materials = List[AaaMaterial]()
        self.material_live = List[Bool]()
        self.free_material_ids = List[Int]()
        self.frame_instances = List[AaaDrawInstance]()
        self.frame_decals = List[GpuDecalVolume]()
        self.frame_plumes = List[AaaVolumetricPlume]()
        self.frame_particle_emitters = List[AaaParticleEmitter]()
        self.frame_vfx_ribbon_strips = List[GpuRibbonStripDesc]()
        self.frame_vfx_mesh_particles = List[GpuMeshParticleInstance]()
        self.frame_vfx_sub_emitter_ring = GpuSubEmitterRing()
        self.particle_ring_cursor = 0
        self.particles_ever_active = False
        self.particle_dt_sec = Float32(1.0 / 60.0)
        self.frame_cluster_lights = List[AaaClusterLight]()
        self.cluster_far_z = Float32(250.0)
        self.skinned_mesh_flags = List[Bool]()
        self.skinned_mesh_bind_slots = List[Int]()
        self.mesh_double_sided_flags = List[Bool]()
        self.mesh_alpha_masked_flags = List[Bool]()
        self.skin_bind_cursor = 0
        self.skin_bone_cursor = 0
        self.skin_morph_weight_cursor = 0
        self.skin_morph_delta_cursor = 0
        self.skin_arena = FlintAaaSkinningArena()
        self.enable_aerial_perspective = False
        self.aerial_sigma_ext = Vec3()
        self.aerial_r_term = Vec3()
        self.aerial_m_term = Vec3()
        self.aerial_mie_g = Float32(0.80)
        self.vsm = VsmPageManager()
        self.sota_shadow = SotaShadowState()
        self.sota_shadow.toroidal = True
        self.sota_shadow.gpu_pages = True
        self.sota_shadow_gpu = SotaShadowGpu()
        self.sota_shadow_sun_hash = UInt64(0)
        self.sota_shadow_prev_casters = List[Tuple[Int, Vec3, Float32]]()
        self.sota_atmo = SotaAtmosphere()
        self.sota_atmo.enabled = True
        self.sota_atmo.drive_renderer_light = False
        self.layout_sota_atmo = 0
        self.sota_ml = SotaMlDenoiser()
        self.sota_ml_up = SotaMlUpscaler()
        self.enable_ml_upscale = self.sota_ml_up.enabled
        self.sota_ml.enabled = True
        self.sota_ml.mode = SOTA_ML_MODE_ANALYTIC
        self.layout_sota_ml = 0
        self.sota_geom = SotaGeometryGpu()
        self.sota_e = SotaEGpuDriven()
        self.layout_kbuf_oit = 0
        self.frame_translucent_tris = List[TranslucentTriangleDesc]()
        self.water_volume = AaaWaterVolumeDesc(
            Vec3(0.0, 0.0, 0.0),
            Vec3(0.0, 1.0, 0.0),
            Vec3(0.35, 0.08, 0.04),
            Vec3(0.03, 0.14, 0.20),
            Float32(1.333),
        )
        self.last_device_fault_summary = String("")
        self.render_graph = AaaRenderGraph()
        self.rg_res_vis = -1
        self.rg_res_depth = -1
        self.rg_res_indirect = -1
        self.rg_res_indirect_p2 = -1
        self.rg_res_candidates = -1
        self.rg_res_vsm_req = -1
        self.rg_res_hdr = -1
        self.rg_res_oit = -1
        self.rg_res_post_img = -1
        self.rg_res_svgf = -1
        self.rg_res_tsr = -1
        self.streamer = AaaResidencyStreamer()
        self.sh9_irradiance = List[Vec3](length=9, fill=Vec3(0.0, 0.0, 0.0))
        self.env_cube_dim = max(16, env_cube_dim)
        var m_cnt = 1
        var tmp_d = self.env_cube_dim
        while tmp_d > 4 and m_cnt < 7:
            tmp_d >>= 1
            m_cnt += 1
        self.env_mip_levels = m_cnt
        self.hdri_active = False
        self.hdri_show_background = True
        self.hdri_rotation_deg = Float32(0.0)
        self.hdri_equirect_slot = -1
        self.hdri_equirect_width = 0
        self.hdri_equirect_height = 0
        self.layout_pathtrace_accum = 0
        self.layout_svgf_atrous_scratch = 0
        self.last_local_vsm_regions = 0
        self.enable_path_tracer = False
        self.pt_samples_per_pixel = 16
        self.pt_max_bounces = 4
        self.pt_aperture_fstop = Float32(2.8)
        self.pt_focus_distance_m = Float32(10.0)
        self.pt_shutter_seconds = Float32(0.02)
        self.pt_sample_index = 0
        self.pt_total_samples = 16
        self.pt_freeze_accum_reset = False
        self.pt_accum_state_hash = UInt64(0)
        self.pt_material_epoch = 0
        self.pt_prev_cam_pos = Vec3(0.0, 1.5, -5.0)
        self.pt_prev_cam_fwd = Vec3(0.0, 0.0, 1.0)
        self.pt_prev_cam_right = Vec3(1.0, 0.0, 0.0)
        self.pt_prev_cam_up = Vec3(0.0, 1.0, 0.0)
        self.pt_prev_tan_x = Float32(0.5)
        self.pt_prev_tan_y = Float32(0.5)
        self.pt_prev_fov_y_deg = Float32(55.0)
        self.pt_prev_near_z = Float32(0.10)
        self.pt_has_prev_cam = False
        self.pt_frames_executed = 0
        self.last_tile_classify_counts = List[Int](length=AAA_SHADE_CLASS_COUNT, fill=0)

        self.vat_clips = List[_VatRegisteredClip]()
        self.frame_vat_draws = List[_VatDrawRequest]()
        self.terrain_clipmap_active = False
        self.terrain_clipmap_desc = TerrainClipmapDesc()
        self.terrain_material_id = 0
        self.terrain_ring_meshes = List[CookedMeshEntry]()
        self.terrain_ring_origins = List[Tuple[Float32, Float32]]()
        self.terrain_clipmap_dirty = False

        self.cam_pos = Vec3(0.0, 1.5, -5.0)
        self.cam_fwd = Vec3(0.0, 0.0, 1.0)
        self.cam_right = Vec3(1.0, 0.0, 0.0)
        self.cam_up = Vec3(0.0, 1.0, 0.0)
        self.ortho_height = 0.0
        self.far_z = 1000.0
        self.solid_background = Vec3(-1.0, -1.0, -1.0)
        self.fov_y_deg = Float32(55.0)
        self.near_z = Float32(0.10)
        self.prev_view_proj = List[Float32](length=16, fill=0.0)
        self.has_prev_vp = False
        self.sun_dir = Vec3(0.38, 0.80, -0.46).normalized()
        self.sun_radiance = Vec3(3.2, 3.0, 2.75)
        self.sun_angular_radius = Float32(0.0035)
        self.sun_shadow_softness = Float32(0.005)
        self.glass_materials = List[AaaGlassParams]()
        self.cel_materials = List[AaaCelParams]()
        self.free_outline_mat_ids = List[Int]()
        self.vfx_materials = List[AaaStylizedVfxParams]()
        self.surface_shaders = List[AaaSurfaceShaderEntry]()
        self.surface_shader_params = List[ShaderParamBlock]()
        self.surface_shader_params_live = List[Bool]()
        self.surface_shader_name_to_id = Dict[String, Int]()
        self.audio_telemetry_words = List[Float32](length=16, fill=Float32(0.0))
        self.stylized_lookdev = StylizedLookdevConfig()
        self.flook_profile = FlookLookdevProfile()
        self.lut3d_slot = -1
        self.lut3d_intensity = Float32(0.0)
        self.lut3d_flags = UInt32(0)
        self.lut3d_cdl_slope = Vec3(1.0, 1.0, 1.0)
        self.lut3d_cdl_offset = Vec3(0.0, 0.0, 0.0)
        self.lut3d_cdl_power = Vec3(1.0, 1.0, 1.0)
        self.pipe_lut3d_grade = 0
        self.pipe_stylized_kuwahara = 0
        self.pipe_stylized_crease_ink = 0
        self.pipe_stylized_hatch_halftone = 0
        self.pipe_stylized_object_hatch = 0
        self.post_scratch_layout = GpuBufferLayout("buf_post_scratch")
        self.history_layout = GpuBufferLayout("buf_history")
        self.layout_restir_di_ping = 0
        self.layout_restir_di_pong = 0
        self.layout_restir_gi_ping = 0
        self.layout_restir_gi_pong = 0
        self.layout_cloud_shadow_off = 0
        self.layout_fft_c0_h0 = 0
        self.layout_fft_c1_h0 = 0
        self.layout_fft_tmp_a = 0
        self.layout_fft_tmp_b = 0
        self.layout_fft_h_out = 0
        self.layout_fft_dx_out = 0
        self.layout_fft_dz_out = 0
        self.layout_fft_c0_surf = 0
        self.layout_fft_c1_surf = 0
        self.enable_restir_gi = False
        self.enable_neural_nrc = False
        self.nrc_blend = Float32(0.45)
        self.nrc_train_lr = Float32(8.0e-3)
        self.nrc_train_iters = 1
        self.cloud_shadow_strength = Float32(0.0)
        self.cloud_shadow_extent_m = Float32(1024.0)
        self.cloud_shadow_dim = CLOUD_SHADOW_DEFAULT_DIM
        self.enable_fft_ocean = False
        self.fft_ocean_cfg = FftOceanConfig.default_swell()
        self.fft_ocean_n = 64
        self.fft_ocean_h0_uploaded = False
        self.shoreline_wet_band_m = Float32(0.0)
        self.pipe_restir_di_init = 0
        self.pipe_restir_di_temporal = 0
        self.pipe_restir_di_spatial = 0
        self.pipe_restir_gi_sample = 0
        self.pipe_restir_gi_merge = 0
        self.pipe_cloud_shadow = 0
        self.pipe_ocean_fft_spec = 0
        self.pipe_ocean_fft_butterfly = 0
        self.pipe_ocean_fft_pack = 0
        self.nrc_desc_pool = 0
        self.nrc_desc_sets = List[Int]()
        self.nrc_max_ctx = None
        self.nrc_queries_buf = None
        self.nrc_train_buf = None
        self.nrc_radiance_buf = None
        self.nrc_timeline = None
        self.nrc_cache = None
        self.nrc_allocated_pix = 0
        self.ext_instances_vk_buffer = 0
        self.ext_instances_size = 0
        self.ext_instances_count = 0
        self.ext_instances_mesh_id = -1
        self.ext_instances_wait_sem = 0
        self.ext_instances_wait_val = UInt64(0)
        self.last_submit_split_count = 0
        self.restir_di_frames_executed = 0
        self.restir_gi_frames_executed = 0
        self.nrc_frames_executed = 0
        self.cloud_shadow_frames_executed = 0
        self.fft_ocean_frames_executed = 0
        self.flook_pre_tsr_frames_executed = 0
        self.enable_2dgs_surfels = False
        self.enable_rt_caustics = False
        self.enable_weather_surface = False
        self.surfel_2dgs_max_count = SURFEL_DEFAULT_MAX_COUNT
        self.surfel_2dgs_count = 0
        self.surfel_2dgs_flat = List[Float32]()
        self.surfel_2dgs_dirty = False
        self.surfel_2dgs_ext_vk_buf = 0
        self.surfel_2dgs_ext_count = 0
        self.caustics_cfg = CausticsRtConfig()
        self.weather_surface_cfg = WeatherSurfaceConfig()
        self.weather_surface_ping = 0
        self.layout_2dgs_surfels = 0
        self.layout_2dgs_keys_a = 0
        self.layout_2dgs_vals_a = 0
        self.layout_2dgs_keys_b = 0
        self.layout_2dgs_vals_b = 0
        self.layout_2dgs_meta = 0
        self.layout_2dgs_bhist = 0
        self.layout_2dgs_boff = 0
        self.layout_2dgs_bsums = 0
        self.layout_2dgs_ranges = 0
        self.layout_caustics_a = 0
        self.layout_caustics_b = 0
        self.layout_weather_a = 0
        self.layout_weather_b = 0
        self.pipe_2dgs_project = 0
        self.pipe_2dgs_radix_hist = 0
        self.pipe_2dgs_blelloch_scan = 0
        self.pipe_2dgs_blelloch_add = 0
        self.pipe_2dgs_radix_scatter = 0
        self.pipe_2dgs_tile_ranges = 0
        self.pipe_2dgs_raster = 0
        self.pipe_caustics_splat = 0
        self.pipe_caustics_blur = 0
        self.pipe_caustics_composite = 0
        self.pipe_weather_sim = 0
        self.pipe_weather_apply = 0
        self.surfel_2dgs_frames_executed = 0
        self.caustics_rt_frames_executed = 0
        self.weather_surface_frames_executed = 0
        self.enable_3dgs_splats = False
        self.gs3d_direct_mode = False
        self.gs3d_max_sh_degree = 3
        self.gs3d_count = 0
        self.gs3d_cap = 0
        self.gs3d_cloud_count = 0
        self.gs3d_cloud_cap = 0
        self.gs3d_flat = List[Float32]()
        self.gs3d_dirty = False
        self.gs3d_frame_draws = List[Tuple[Int, Mat4, Int]]()
        self.gs3d_dsl = 0
        self.gs3d_pipe_layout = 0
        self.gs3d_desc_pool = 0
        self.gs3d_desc_sets = List[Int]()
        self.pipe_3dgs_project = 0
        self.pipe_3dgs_radix_hist = 0
        self.pipe_3dgs_radix_scan = 0
        self.pipe_3dgs_radix_scatter = 0
        self.pipe_3dgs_raster = 0
        self.pipe_3dgs_tile_count = 0
        self.pipe_3dgs_tile_expand = 0
        self.pipe_3dgs_tile_scan = 0
        self.pipe_3dgs_tile_add = 0
        self.pipe_3dgs_tile_hist = 0
        self.pipe_3dgs_tile_scatter = 0
        self.pipe_3dgs_tile_ranges = 0
        self.pipe_3dgs_tile_raster = 0
        self.gs3d_keys_cap = 0
        self.buf_3dgs_splats = GpuBuffer()
        self.buf_3dgs_clouds = GpuBuffer()
        self.buf_3dgs_proj = GpuBuffer()
        self.buf_3dgs_keys_a = GpuBuffer()
        self.buf_3dgs_vals_a = GpuBuffer()
        self.buf_3dgs_keys_b = GpuBuffer()
        self.buf_3dgs_vals_b = GpuBuffer()
        self.buf_3dgs_meta = GpuBuffer()
        self.gs3d_frames_executed = 0
        self.foliage_dsl = 0
        self.foliage_pipe_layout = 0
        self.foliage_desc_pool = 0
        self.foliage_desc_sets = List[Int]()
        self.pipe_foliage_cull = 0
        self.pipe_foliage_fwd_gfx = 0
        self.buf_foliage_blades = GpuBuffer()
        self.buf_foliage_indirect = GpuBuffer()
        self.buf_foliage_visible = GpuBuffer()
        self.buf_foliage_tramples = GpuBuffer()
        self.buf_foliage_idx_lod0 = GpuBuffer()
        self.buf_foliage_idx_lod1 = GpuBuffer()
        self.foliage_blade_count = 0
        self.foliage_blade_cap = 0
        self.foliage_lod0_dist_sq = Float32(18.0 * 18.0)
        self.foliage_fade_end_sq = Float32(60.0 * 60.0)
        self.foliage_wind = WindFieldState.breezy()
        self.foliage_prev_time_s = Float32(0.0)
        self.foliage_trample_words = List[UInt32](
            length=1 + FOLIAGE_MAX_TRAMPLE_STAMPS * FOLIAGE_TRAMPLE_WORDS, fill=UInt32(0)
        )
        self.foliage_tramples_dirty = False
        self.decal_cluster_table = DecalClusterTable()
        self.camera_feeds = List[CameraFeed]()
        self.pipe_camera_feed = 0
        self.pipe_camera_raster = 0
        self.force_raster_camera_feeds = env_flag("FLINT_FORCE_RASTER_CAMERA")
        self.camera_depth = VulkanImage()
        self.image_effects = List[Int]()
        self.image_history_valid = False
        self.commit_image_history = True
        self.image_frame_dt = 0
        self.external_scene_time_sec = Float32(-1.0)
        self.frame_shockwaves = List[AaaShockwaveRing]()
        self.impact_frame = AaaImpactFrameParams()
        self.vsm_scene_center = Vec3(0.0, 0.0, 0.0)
        self.vsm_ortho_half_extent = Float32(16.0)
        self.ibl_intensity = Float32(1.0)
        self.exposure = Float32(1.0)
        self.enable_cone_cull = True
        self.enable_hiz_cull = True
        self.enable_vsm = True
        self.enable_rt_shadows = False
        self.enable_restir_di = False
        self.enable_rt_reflections = False
        self.enable_rt_gi = False
        self.furnace_white_dome = False
        self.gi_rays_per_pixel = 12
        self.svgf_passes = 2
        self.svgf_sigma_luma = Float32(0.65)
        self.display_mode = AAA_DISPLAY_AGX_REC709
        self.hdr_peak_luminance_nits = Float32(1000.0)
        self.hdr_paper_white_nits = Float32(203.0)
        self.svgf_jitter_depth = False
        self.tsr_history_weight = Float32(0.82)
        self.tsr_sharpness = Float32(0.22)
        self.max_lod_error_px = Float32(1.0)
        self.camera_lens = AaaPhysicalCamera()
        self.camera_optics = CameraOpticsPacket()
        self.camera_aperture_blades = 6
        self.camera_blade_curvature = Float32(0.0)
        self.camera_max_coc_px = Float32(8.0)
        self.unpacked_gpu_synced = False
        self.drs_zero_stall_transitions = 0
        self.last_flvm_instances_emitted = 0
        self.enable_auto_exposure = False
        self.auto_exposure_speed = Float32(0.45)
        self.auto_exposure_key = Float32(0.18)
        self.ev_compensation = Float32(0.0)
        self.bloom_intensity = Float32(0.0)
        self.bloom_threshold = Float32(0.0)
        self.grade_saturation = Float32(1.0)
        self.grade_contrast = Float32(1.0)
        self.enable_bokeh_dof = False
        self.enable_gpu_profiler = True
        self.enable_async_vsm = True
        self.vsm_warmed_up = False
        self.gi_bounces = 1
        self.frame_index = 0
        self.last_culled_meshlet_draws = 0
        self.prev_cam_pos = self.cam_pos
        self.has_prev_cam = False
        self.scene_time_sec = Float32(0.0)
        self.enable_spec_reblur = True
        self.spec_reblur_passes = 3
        self.spec_reblur_valid_frames = 0
        self.spec_reblur_prev_w = 0
        self.spec_reblur_prev_h = 0
        self.pipe_sota_gi_path_resolve = 0
        self.pipe_sota_gi_path_upsample = 0
        self.layout_sota_gi_lowres = 0
        self.sota_gi_lowres_frames_executed = 0
        self.last_svgf_history_cap = Float32(0.0)
        self.gi_light_state_valid = False
        self.gi_prev_sun_dir = Vec3(0.0, 0.0, 0.0)
        self.gi_prev_sun_col = Vec3(0.0, 0.0, 0.0)
        self.gi_prev_sun_int = Float32(0.0)
        self.gi_prev_ibl_int = Float32(0.0)
        self.gi_prev_cl_hash = UInt64(0)
        self.gi_light_change_boost_frames = 0
        self.foliage_dissolve_factor = Float32(0.0)
        self.enable_froxel_fog = False
        self.froxel_valid_frames = 0
        self.fog_density = Float32(0.008)
        self.fog_height_falloff = Float32(0.08)
        self.fog_anisotropy_g = Float32(0.72)
        self.fog_base_height_y = Float32(0.0)
        self.fog_albedo = Vec3(0.88, 0.91, 0.96)
        self.froxel_far_z = Float32(180.0)
        self.enable_gpu_rain = False
        self.rain_intensity = Float32(0.0)
        self.weather_wetness = Float32(0.0)
        self.windshield_rain = Float32(0.0)
        self.wind_velocity = Vec3(2.2, -0.4, 1.3)
        self.enable_water_plane = False
        self.water_level_y = Float32(0.0)
        self.water_absorption_rgb = Vec3(0.32, 0.075, 0.035)
        self.water_bounds_min_xz = (Float32(-1.0e5), Float32(-1.0e5))
        self.water_bounds_max_xz = (Float32(1.0e5), Float32(1.0e5))
        self.water_elliptical = False
        self.water_wave_scale = Float32(1.0)
        self.water_foam_band = Float32(0.48)
        self.water_foam = Float32(1.0)
        self.enable_motion_blur = False
        self.motion_blur_shutter = Float32(0.5)
        self.motion_blur_max_px = Float32(24.0)
        self.glare_streak_strength = Float32(0.0)
        self.min_auto_exposure = Float32(0.15)
        self.max_auto_exposure = Float32(3.20)
        self.cloud_coverage = Float32(0.0)
        self.cloud_wind_offset = Vec3(0.0, 0.0, 0.0)
        self.cloud_wind_velocity = Vec3(0.0, 0.0, 0.0)
        self.cloud_altitude_km = Float32(1.65)
        self.cloud_thickness_km = Float32(2.50)
        self.star_intensity = Float32(0.0)
        self.sky_zenith_clear = Vec3(0.0, 0.0, 0.0)
        self.sky_horizon_clear = Vec3(0.0, 0.0, 0.0)
        self.gpu_robust = AaaGpuRobustness()
        self.bvh_mgr = BvhLifecycleManager()
        self.recovery_textures = List[_RecoveryTextureRecord]()
        self.recovery_skinned = List[_RecoverySkinnedRecord]()
        self.frame_impostor_draws = List[_ImpostorVisDraw]()
        self.wind_mirror_enabled = False
        self.wind_mirror_origin_x = Float32(-32.0)
        self.wind_mirror_origin_y = Float32(0.0)
        self.wind_mirror_origin_z = Float32(-32.0)
        self.wind_mirror_extent_m = Float32(64.0)
        self.wind_mirror_extent_y_m = Float32(32.0)
        self.wind_mirror_dim = 0
        self.wind_mirror_dim_y = 0
        self.wind_mirror_packed = List[UInt32]()
        self.wind_mirror_vy_packed = List[UInt32]()
        self.wind_mirror_3d_packed = List[UInt32]()
        self.shallow_water_enabled = False
        self.shallow_water_origin_x = Float32(-32.0)
        self.shallow_water_origin_z = Float32(-32.0)
        self.shallow_water_extent_m = Float32(64.0)
        self.shallow_water_extent_z = Float32(64.0)
        self.shallow_water_dim = 0
        self.shallow_water_dim_z = 0
        self.shallow_water_packed = List[UInt32]()
        self.shallow_water_dirty = False
        self.layout_shallow_water = 0
        self.skinned_mesh_morph_strides = List[Int]()
        self.pipe_sdf_unpack_48b = 0
        self.pipe_sdf_chunk_indirect = 0
        self.buf_sdf_indirect_scratch = GpuBuffer()
        self.rg_res_tsr4_cur = -1
        self.rg_res_tsr4_meta = -1
        self.rg_res_vsm_img = -1
        self.rg_res_tsr4_hist_a = -1
        self.rg_res_tsr4_hist_b = -1
        self.rg_res_tsr4_lock_a = -1
        self.rg_res_tsr4_lock_b = -1
        self.rg_feature_sig = UInt64(0)
        self.render_graph_alt = AaaRenderGraph()
        self.rg_alt_valid = False
        self.rg_alt_sig = UInt64(0)
        self.rg_alt_ids = AaaRenderGraphIds()
        self.rg_compile_count = 0
        self.layout_pathtrace_guides = 0
        self.flvm_page_pool_buf = GpuBuffer()
        self.flvm_residency_buf = GpuBuffer()
        self.flvm_page_pool_pages = 0
        self.flvm_page_words = 0
        self.packed_meshlets_full_resync = True
        self.packed_meshlet_incremental_uploads = 0
        self.enable_ml_image_filter = False
        self.ml_image_filter_mode = SHARED_IMG_FILTER_BILATERAL_DENOISE
        self.ml_image_filter_strength = Float32(1.0)
        self.shared_ml_src_img = VulkanImage()
        self.shared_ml_dst_img = VulkanImage()
        self.shared_ml_src_gpu = None
        self.shared_ml_dst_gpu = None
        self.shared_ml_timeline = None
        self.shared_ml_max_ctx = None
        self.shared_ml_src_slot = 0
        self.shared_ml_dst_slot = 0
        self.shared_ml_filter_frames = 0
        self.preserve_vis_depth_for_picking = True
        self.cached_req_p2 = VkMemReq()
        self.cached_req_cand = VkMemReq()
        self.cached_req_hdr = VkMemReq()
        self.cached_req_vis = VkMemReq()
        self.cached_req_depth = VkMemReq()
        self.cached_req_tsr4_cur = VkMemReq()
        self.cached_req_tsr4_meta = VkMemReq()
        self.pt_adaptive_sem_tol = Float32(0.015)
        self.layout_pt_env_alias = 0
        self.pt_env_alias_words = List[UInt32]()
        self.pt_env_alias_dirty = False
        self.sota_gi = SotaGiSettings()
        self.pipe_sota_gi_wrc = 0
        self.ring_wrc_ctrl_staging = List[GpuBuffer]()
        self.pipe_sdf_gi_cone = 0
        self.layout_sdf_gi_vol = 0
        self.sdf_gi_vol_words = List[UInt32]()
        self.sdf_gi_vol_dirty = False
        self.sdf_gi_vol_enabled = False
        self.sdf_gi_ao_weight = Float32(0.55)
        self.sdf_gi_bounce_weight = Float32(0.45)
        self.pipe_impostor_vsm_shadow = 0
        self.pipe_impostor_resolve_normal_ao = 0
        self.pipe_particle_tile_depth_sort = 0
        self.pipe_vfx_ribbon_indirect_gfx = 0
        self.pipe_vfx_mesh_indirect_gfx = 0
        self.buf_vfx_mesh_indices = GpuBuffer()
        self.gpu_profiler = Profiler(0)
        self.gpu_profiler_zone_ids = Dict[String, Int]()
        self.sdf_zero_readback_slots = List[_SdfZeroReadbackSlot]()
        self.deferred_destroy_buffers = List[List[GpuBuffer]]()
        for _ in range(FRAMES_IN_FLIGHT):
            self.deferred_destroy_buffers.append(List[GpuBuffer]())
        self.enable_packed_meshlets = True
        self.enable_sw_micro_tri_raster = True
        self.pipe_visbuffer_packed_gfx = 0
        self.pipe_visbuffer_sw_micro_tri = 0
        self.pipe_visbuffer_sw_merge_gfx = 0
        self.buf_packed_meta = GpuBuffer()
        self.buf_packed_verts = GpuBuffer()
        self.buf_packed_micro_idx = GpuBuffer()
        self.desc_sets_packed = List[Int]()
        self.packed_meshlets_dirty = False
        self.packed_meshlets_count = 0
        self.gs3d_use_sh16 = True
        self.gs3d_sh16_active = False
        self.gs3d_keys_per_splat = 8
        self.surface_shader_wpo_pipes = List[Int]()
        self.surface_shader_alpha_pipes = List[Int]()
        self.surface_shader_wpo_shadow_pipes = List[Int]()
        self.pane_scissor_w = 0
        self.pane_scissor_h = 0

        self.active = self._init_vulkan_pipeline()

    def _free_aliased_targets(mut self):
        if self.vis_img.image != 0:
            self.vk.destroy_image(self.vis_img)
        if self.depth_img.image != 0:
            self.vk.destroy_image(self.depth_img)
        if self.tsr4_cur_img.image != 0:
            self.vk.destroy_image(self.tsr4_cur_img)
        if self.tsr4_meta_img.image != 0:
            self.vk.destroy_image(self.tsr4_meta_img)
        if self.post_alias_img.image != 0:
            self.vk.destroy_image(self.post_alias_img)
        self.post_alias_img = VulkanImage()
        self.post_alias_img.suballoc_block = -2
        self.post_alias_img.layout = LAYOUT_UNDEFINED
        if self.aliased_img_heap != 0:
            self.vk.destroy_aliased_heap(self.aliased_img_heap)
            self.aliased_img_heap = 0
        if self.buf_indirect_phase2.vk_buffer != 0:
            self.vk.destroy_buffer(self.buf_indirect_phase2)
            self.buf_indirect_phase2 = GpuBuffer()
        if self.buf_occluded_candidates.vk_buffer != 0:
            self.vk.destroy_buffer(self.buf_occluded_candidates)
            self.buf_occluded_candidates = GpuBuffer()
        if self.buf_hdr_out.vk_buffer != 0:
            self.vk.destroy_buffer(self.buf_hdr_out)
            self.buf_hdr_out = GpuBuffer()
        if self.aliased_buf_heap != 0:
            self.vk.destroy_aliased_heap(self.aliased_buf_heap)
            self.aliased_buf_heap = 0

    def _build_default_render_graph(
        mut self,
        req_p2: VkMemReq = VkMemReq(),
        req_cand: VkMemReq = VkMemReq(),
        req_hdr: VkMemReq = VkMemReq(),
        req_vis: VkMemReq = VkMemReq(),
        req_depth: VkMemReq = VkMemReq(),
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
        enable_display_tonemap_ui: Bool = True,
        enable_pathtrace: Bool = False,
        tsr4_parity: Int = 0,
        enable_async_blas_refit: Bool = False,
    ):
        """Flint v15 Unified Pass-Callback SSA Render Graph: builds conditional passes (including
        `PathTraceAndDenoise`, early overlap-capable async-compute `SotaAtmosphere`/`CloudShadowMap`/
        `DynamicBlasRefitAsync`, `VsmMarkPagesAsync`, `SotaShadowGpu`, `Froxel`, `RtSunShadow`,
        `ReSTIR` + `MAX_TC_NRC`, `SpecReblur`, `3DGS`, `Bloom`, `DisplayTonemapUi`) with graph-tracked
        `vsm_img`/`tsr4_hist_a/b`/`tsr4_lock_a/b` ping-pong parity and registers all `RgPassFn` callbacks!"""
        var ids = build_v6_ssa_aaa_render_graph(
            self.render_graph,
            self.render_w,
            self.render_h,
            self.output_w,
            self.output_h,
            self.max_draws,
            include_debug_dead_pass=False,
            req_p2=req_p2,
            req_cand=req_cand,
            req_hdr=req_hdr,
            req_vis=req_vis,
            req_depth=req_depth,
            req_tsr4_cur=req_tsr4_cur,
            req_tsr4_meta=req_tsr4_meta,
            enable_sota_shadow_gpu=enable_sota_shadow_gpu,
            enable_sota_atmo=enable_sota_atmo,
            enable_froxel=enable_froxel,
            enable_rt_sun_shadow=enable_rt_sun_shadow,
            enable_cloud_shadow=enable_cloud_shadow,
            enable_restir_di=enable_restir_di,
            enable_restir_gi=enable_restir_gi,
            enable_neural_nrc=enable_neural_nrc,
            enable_spec_reblur=enable_spec_reblur,
            enable_3dgs=enable_3dgs,
            enable_bloom=enable_bloom,
            enable_display_tonemap_ui=enable_display_tonemap_ui,
            preserve_vis_depth_for_picking=self.preserve_vis_depth_for_picking,
            enable_pathtrace=enable_pathtrace,
            tsr4_parity=tsr4_parity,
            enable_async_blas_refit=enable_async_blas_refit,
        )
        self.rg_res_vis = ids.vis
        self.rg_res_depth = ids.depth
        self.rg_res_indirect = ids.indirect
        self.rg_res_indirect_p2 = ids.indirect_p2
        self.rg_res_candidates = ids.candidates
        self.rg_res_vsm_req = ids.vsm_req
        self.rg_res_hdr = ids.hdr
        self.rg_res_oit = ids.oit
        self.rg_res_post_img = ids.post_img
        self.rg_res_svgf = ids.svgf
        self.rg_res_tsr = ids.tsr
        self.rg_res_tsr4_cur = ids.tsr4_cur
        self.rg_res_tsr4_meta = ids.tsr4_meta
        self.rg_res_vsm_img = ids.vsm_img
        self.rg_res_tsr4_hist_a = ids.tsr4_hist_a
        self.rg_res_tsr4_hist_b = ids.tsr4_hist_b
        self.rg_res_tsr4_lock_a = ids.tsr4_lock_a
        self.rg_res_tsr4_lock_b = ids.tsr4_lock_b
        self._register_render_graph_callbacks()

    def _register_render_graph_callbacks(mut self):
        """Registers all `RgPassFn` execution callbacks on `self.render_graph`."""
        _ = self.render_graph.register_pass_callback("MeshletCullP1", _rg_cb_meshlet_cull_p1)
        _ = self.render_graph.register_pass_callback("VisBufferOpaqueRaster", _rg_cb_visbuffer_opaque)
        _ = self.render_graph.register_pass_callback("VisBufferAlphaMaskAndP2", _rg_cb_visbuffer_alphamask_p2)
        _ = self.render_graph.register_pass_callback("VsmMarkPagesAsync", _rg_cb_vsm_mark_async)
        _ = self.render_graph.register_pass_callback("SotaShadowGpu", _rg_cb_sota_shadow_gpu)
        _ = self.render_graph.register_pass_callback("SotaAtmosphere", _rg_cb_sota_atmosphere)
        _ = self.render_graph.register_pass_callback("DynamicBlasRefitAsync", _rg_cb_dynamic_blas_refit)
        _ = self.render_graph.register_pass_callback("Froxel", _rg_cb_froxel)
        _ = self.render_graph.register_pass_callback("RtSunShadow", _rg_cb_rt_sun_shadow)
        _ = self.render_graph.register_pass_callback("CloudShadowMap", _rg_cb_cloud_shadow)
        _ = self.render_graph.register_pass_callback("DeferredTileClassifyAndClusters", _rg_cb_deferred_tile_clusters)
        _ = self.render_graph.register_pass_callback("DeferredMultiLobeRtShade", _rg_cb_deferred_shade)
        _ = self.render_graph.register_pass_callback("SdfGiAndSurfaceCacheUpdate", _rg_cb_sdf_gi_surfcache)
        _ = self.render_graph.register_pass_callback("ReSTIR_DI_SpatioTemporal", _rg_cb_restir_di)
        _ = self.render_graph.register_pass_callback("ReSTIR_GI_And_NRC_Export", _rg_cb_restir_gi_export)
        _ = self.render_graph.register_pass_callback("MAX_TC_NRC_OnlineTrainAndInfer", _rg_cb_max_tc_nrc)
        _ = self.render_graph.register_pass_callback("ReSTIR_GI_NRC_Merge", _rg_cb_restir_gi_nrc_merge)
        _ = self.render_graph.register_pass_callback("SvgfAndReblurDenoise", _rg_cb_svgf_denoise)
        _ = self.render_graph.register_pass_callback("SpecReblur", _rg_cb_spec_reblur)
        _ = self.render_graph.register_pass_callback("KBufferOitAndGlassWater", _rg_cb_kbuffer_oit_glass_water)
        _ = self.render_graph.register_pass_callback("GpuParticlesAndVfxComposite", _rg_cb_gpu_particles_vfx)
        _ = self.render_graph.register_pass_callback("3DGS", _rg_cb_3dgs)
        _ = self.render_graph.register_pass_callback("FlintTsrV4PackInputs", _rg_cb_tsr4_pack)
        _ = self.render_graph.register_pass_callback("FlintTsrV4ResolveAndHdr", _rg_cb_tsr4_resolve)
        _ = self.render_graph.register_pass_callback("PathTraceAndDenoise", _rg_cb_pathtrace_and_denoise)
        _ = self.render_graph.register_pass_callback("Bloom", _rg_cb_bloom)
        _ = self.render_graph.register_pass_callback("CinemaDisplayTonemap", _rg_cb_cinema_display_tonemap)
        _ = self.render_graph.register_pass_callback("DisplayTonemapUi", _rg_cb_display_tonemap_ui)

    def _current_rg_ids(self) -> AaaRenderGraphIds:
        var ids = AaaRenderGraphIds()
        ids.vis = self.rg_res_vis
        ids.depth = self.rg_res_depth
        ids.indirect = self.rg_res_indirect
        ids.indirect_p2 = self.rg_res_indirect_p2
        ids.candidates = self.rg_res_candidates
        ids.vsm_req = self.rg_res_vsm_req
        ids.hdr = self.rg_res_hdr
        ids.oit = self.rg_res_oit
        ids.post_img = self.rg_res_post_img
        ids.svgf = self.rg_res_svgf
        ids.tsr = self.rg_res_tsr
        ids.tsr4_cur = self.rg_res_tsr4_cur
        ids.tsr4_meta = self.rg_res_tsr4_meta
        ids.vsm_img = self.rg_res_vsm_img
        ids.tsr4_hist_a = self.rg_res_tsr4_hist_a
        ids.tsr4_hist_b = self.rg_res_tsr4_hist_b
        ids.tsr4_lock_a = self.rg_res_tsr4_lock_a
        ids.tsr4_lock_b = self.rg_res_tsr4_lock_b
        return ids

    def _apply_rg_ids(mut self, ids: AaaRenderGraphIds):
        self.rg_res_vis = ids.vis
        self.rg_res_depth = ids.depth
        self.rg_res_indirect = ids.indirect
        self.rg_res_indirect_p2 = ids.indirect_p2
        self.rg_res_candidates = ids.candidates
        self.rg_res_vsm_req = ids.vsm_req
        self.rg_res_hdr = ids.hdr
        self.rg_res_oit = ids.oit
        self.rg_res_post_img = ids.post_img
        self.rg_res_svgf = ids.svgf
        self.rg_res_tsr = ids.tsr
        self.rg_res_tsr4_cur = ids.tsr4_cur
        self.rg_res_tsr4_meta = ids.tsr4_meta
        self.rg_res_vsm_img = ids.vsm_img
        self.rg_res_tsr4_hist_a = ids.tsr4_hist_a
        self.rg_res_tsr4_hist_b = ids.tsr4_hist_b
        self.rg_res_tsr4_lock_a = ids.tsr4_lock_a
        self.rg_res_tsr4_lock_b = ids.tsr4_lock_b

    def _bind_render_graph_all_resources(mut self, cur_slot: Int):
        if self.vis_img.image != 0:
            self.render_graph.bind_resource_image(self.rg_res_vis, self.vis_img)
        if self.depth_img.image != 0:
            self.render_graph.bind_resource_image(self.rg_res_depth, self.depth_img)
        if self.vsm_img.image != 0 and self.rg_res_vsm_img >= 0:
            self.render_graph.bind_resource_image(self.rg_res_vsm_img, self.vsm_img)
        if self.tsr4_cur_img.image != 0:
            self.render_graph.bind_resource_image(self.rg_res_tsr4_cur, self.tsr4_cur_img)
        if self.tsr4_meta_img.image != 0:
            self.render_graph.bind_resource_image(self.rg_res_tsr4_meta, self.tsr4_meta_img)
        if self.tsr4_hist_a.image != 0 and self.rg_res_tsr4_hist_a >= 0:
            self.render_graph.bind_resource_image(self.rg_res_tsr4_hist_a, self.tsr4_hist_a)
        if self.tsr4_hist_b.image != 0 and self.rg_res_tsr4_hist_b >= 0:
            self.render_graph.bind_resource_image(self.rg_res_tsr4_hist_b, self.tsr4_hist_b)
        if self.tsr4_lock_a.image != 0 and self.rg_res_tsr4_lock_a >= 0:
            self.render_graph.bind_resource_image(self.rg_res_tsr4_lock_a, self.tsr4_lock_a)
        if self.tsr4_lock_b.image != 0 and self.rg_res_tsr4_lock_b >= 0:
            self.render_graph.bind_resource_image(self.rg_res_tsr4_lock_b, self.tsr4_lock_b)
        if self.buf_indirect_phase2.vk_buffer != 0:
            self.render_graph.bind_resource_buffer(self.rg_res_indirect_p2, self.buf_indirect_phase2.vk_buffer, 0, self.buf_indirect_phase2.size)
        if self.buf_occluded_candidates.vk_buffer != 0:
            self.render_graph.bind_resource_buffer(self.rg_res_candidates, self.buf_occluded_candidates.vk_buffer, 0, self.buf_occluded_candidates.size)
        if self.buf_hdr_out.vk_buffer != 0:
            self.render_graph.bind_resource_buffer(self.rg_res_hdr, self.buf_hdr_out.vk_buffer, 0, self.buf_hdr_out.size)
        self._bind_render_graph_persistent_buffers(cur_slot)

    def _ensure_frame_render_graph(
        mut self,
        cur_slot: Int,
        enable_sota_shadow_gpu: Bool,
        enable_sota_atmo: Bool,
        enable_froxel: Bool,
        enable_rt_sun_shadow: Bool,
        enable_cloud_shadow: Bool,
        enable_restir_di: Bool,
        enable_restir_gi: Bool,
        enable_neural_nrc: Bool,
        enable_spec_reblur: Bool,
        enable_3dgs: Bool,
        enable_bloom: Bool,
        enable_display_tonemap_ui: Bool,
        enable_pathtrace: Bool = False,
        enable_async_blas_refit: Bool = False,
    ):
        """2-slot even/odd parity compiled SSA render-graph cache (#002): steady-state frames alternating
        `tsr4_parity` swap pre-compiled graphs in O(1) with 0 compilations per frame!"""
        var sig = UInt64(1)
        if enable_sota_shadow_gpu:
            sig |= UInt64(1) << UInt64(1)
        if enable_sota_atmo:
            sig |= UInt64(1) << UInt64(2)
        if enable_froxel:
            sig |= UInt64(1) << UInt64(3)
        if enable_rt_sun_shadow:
            sig |= UInt64(1) << UInt64(4)
        if enable_cloud_shadow:
            sig |= UInt64(1) << UInt64(5)
        if enable_restir_di:
            sig |= UInt64(1) << UInt64(6)
        if enable_restir_gi:
            sig |= UInt64(1) << UInt64(7)
        if enable_neural_nrc:
            sig |= UInt64(1) << UInt64(8)
        if enable_spec_reblur:
            sig |= UInt64(1) << UInt64(9)
        if enable_3dgs:
            sig |= UInt64(1) << UInt64(10)
        if enable_bloom:
            sig |= UInt64(1) << UInt64(11)
        if enable_display_tonemap_ui:
            sig |= UInt64(1) << UInt64(12)
        if self.preserve_vis_depth_for_picking:
            sig |= UInt64(1) << UInt64(13)
        if enable_pathtrace:
            sig |= UInt64(1) << UInt64(14)
        var tsr_par = self.tsr4_parity & 1
        if tsr_par != 0:
            sig |= UInt64(1) << UInt64(15)
        if enable_async_blas_refit:
            sig |= UInt64(1) << UInt64(16)
        if sig == self.rg_feature_sig and len(self.render_graph.compiled_pass_order) > 0:
            self._bind_render_graph_persistent_buffers(cur_slot)
            return
        if (
            self.rg_alt_valid
            and sig == self.rg_alt_sig
            and len(self.render_graph_alt.compiled_pass_order) > 0
        ):
            # O(1) parity-cache hit: swap compiled graphs & resource IDs with ZERO recompilation!
            var cur_ids = self._current_rg_ids()
            var cur_sig = self.rg_feature_sig
            var alt_ids = self.rg_alt_ids
            var alt_sig = self.rg_alt_sig
            var tmp_rg = self.render_graph^
            self.render_graph = self.render_graph_alt^
            self.render_graph_alt = tmp_rg^
            self._apply_rg_ids(alt_ids)
            self.rg_feature_sig = alt_sig
            self.rg_alt_ids = cur_ids
            self.rg_alt_sig = cur_sig
            self.rg_alt_valid = cur_sig != UInt64(0) and len(self.render_graph_alt.compiled_pass_order) > 0
            self._bind_render_graph_all_resources(cur_slot)
            return
        # Cache miss: preserve current compiled graph into the alternate parity slot before rebuilding
        if self.rg_feature_sig != UInt64(0) and len(self.render_graph.compiled_pass_order) > 0:
            self.rg_alt_ids = self._current_rg_ids()
            self.rg_alt_sig = self.rg_feature_sig
            self.render_graph_alt = self.render_graph^
            self.render_graph = AaaRenderGraph()
            self.rg_alt_valid = True
        var r_p2 = self.cached_req_p2
        var r_cand = self.cached_req_cand
        var r_hdr = self.cached_req_hdr
        var r_vis = self.cached_req_vis
        var r_depth = self.cached_req_depth
        var r_tcur = self.cached_req_tsr4_cur
        var r_tmeta = self.cached_req_tsr4_meta
        self._build_default_render_graph(
            r_p2,
            r_cand,
            r_hdr,
            r_vis,
            r_depth,
            r_tcur,
            r_tmeta,
            enable_sota_shadow_gpu=enable_sota_shadow_gpu,
            enable_sota_atmo=enable_sota_atmo,
            enable_froxel=enable_froxel,
            enable_rt_sun_shadow=enable_rt_sun_shadow,
            enable_cloud_shadow=enable_cloud_shadow,
            enable_restir_di=enable_restir_di,
            enable_restir_gi=enable_restir_gi,
            enable_neural_nrc=enable_neural_nrc,
            enable_spec_reblur=enable_spec_reblur,
            enable_3dgs=enable_3dgs,
            enable_bloom=enable_bloom,
            enable_display_tonemap_ui=enable_display_tonemap_ui,
            enable_pathtrace=enable_pathtrace,
            tsr4_parity=tsr_par,
            enable_async_blas_refit=enable_async_blas_refit,
        )
        self.rg_feature_sig = sig
        self.rg_compile_count += 1
        self._bind_render_graph_all_resources(cur_slot)

    def _has_surface_shader_aux_pipes(self, check_wpo: Bool, check_alpha: Bool, check_shadow: Bool = False) -> Bool:
        if check_wpo:
            for p in self.surface_shader_wpo_pipes:
                if p != 0:
                    return True
        if check_alpha:
            for p in self.surface_shader_alpha_pipes:
                if p != 0:
                    return True
        if check_shadow:
            for p in self.surface_shader_wpo_shadow_pipes:
                if p != 0:
                    return True
        return False

    def _draw_surface_shader_aux_vis_batches(
        mut self, cmd_slot: Int, jx_clip: Float32, jy_clip: Float32, draw_wpo: Bool, draw_alpha: Bool
    ):
        """Binds registered custom `surface_shader_wpo_pipes` inside `R32G32_UINT` VisBuffer passes.
        (`surface_shader_alpha_pipes` target `FORMAT_R16G16B16A16_SFLOAT` and dispatch via
        `_draw_surface_shader_forward_alpha_pass`, Flint v13 #016.)"""
        _ = draw_alpha
        if not draw_wpo or not self._has_surface_shader_aux_pipes(True, False):
            return
        var n_inst = len(self.frame_instances)
        if n_inst <= 0:
            return
        var bound_pipe = 0
        var idx_bound = False
        for inst_i in range(n_inst):
            ref di = self.frame_instances[inst_i]
            if di.mesh_id < 0 or di.mesh_id >= len(self.geom.meshes):
                continue
            ref mesh = self.geom.meshes[di.mesh_id]
            if mesh.lod_count <= 0:
                continue
            var mat_id = di.material_override if di.material_override >= 0 else mesh.material_id
            if mat_id < 0 or mat_id >= len(self.materials):
                continue
            var sid = self.materials[mat_id].custom_shader_id
            if sid < 0 or sid >= len(self.surface_shader_wpo_pipes):
                continue
            var pipe = self.surface_shader_wpo_pipes[sid]
            if pipe == 0:
                continue
            var first_ml = mesh.first_meshlet
            var ml_cnt = mesh.lod0_meshlet_count if mesh.lod0_meshlet_count > 0 else mesh.meshlet_count
            if ml_cnt <= 0 or first_ml < 0 or first_ml + ml_cnt > len(self.geom.meshlets):
                continue
            if pipe != bound_pipe:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(0)
                self.push_scratch[1] = bitcast[DType.uint32](jx_clip)
                self.push_scratch[2] = bitcast[DType.uint32](jy_clip)
                self.push_scratch[3] = UInt32(first_ml + 1)
                self.push_scratch[9] = UInt32(sid)
                self.vk.bind_graphics_pipeline(cmd_slot, pipe, self.pipe_layout, self.desc_set, self.push_scratch)
                bound_pipe = pipe
                if not idx_bound:
                    self.vk.bind_index_buffer(cmd_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
                    idx_bound = True
            for ml_id in range(first_ml, first_ml + ml_cnt):
                self.vk.set_push_word(cmd_slot, self.pipe_layout, 3, UInt32(ml_id + 1))
                ref ml = self.geom.meshlets[ml_id]
                self.vk.draw_indexed(cmd_slot, ml.tri_count * 3, 1, ml.first_tri * 3, inst_i)

    def _draw_surface_shader_forward_alpha_pass(
        mut self, cmd_slot: Int, max_pix: Int, time_sec: Float32, w: Int, h: Int
    ):
        """Dispatches registered custom `surface_shader_alpha_pipes` (`FORMAT_R16G16B16A16_SFLOAT`,
        `alpha_blend=True`) with `push_word(0)=time`, `push_word(2)=mat_id`, `push_word(9)=shader_slot`
        and composites the blended RGBA16F result into `buf_hdr_out` (Flint v13 #016)."""
        if not self._has_surface_shader_aux_pipes(False, True) or self.depth_img.image == 0 or w <= 0 or h <= 0:
            return
        var n_inst = len(self.frame_instances)
        if n_inst <= 0:
            return
        var has_any_draw = False
        for inst_i in range(n_inst):
            ref di = self.frame_instances[inst_i]
            if di.mesh_id < 0 or di.mesh_id >= len(self.geom.meshes):
                continue
            ref mesh = self.geom.meshes[di.mesh_id]
            if mesh.lod_count <= 0:
                continue
            var mat_id = di.material_override if di.material_override >= 0 else mesh.material_id
            if mat_id < 0 or mat_id >= len(self.materials):
                continue
            var sid = self.materials[mat_id].custom_shader_id
            if sid >= 0 and sid < len(self.surface_shader_alpha_pipes) and self.surface_shader_alpha_pipes[sid] != 0:
                has_any_draw = True
                break
        if not has_any_draw:
            return
        if self.raster_fallbacks.pipe_blend_composite == 0:
            self.raster_fallbacks.pipe_blend_composite = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, blend_composite_shader()
            )
        if self.raster_fallbacks.blend_img.image != 0 and (
            self.raster_fallbacks.blend_img.width != self.render_w
            or self.raster_fallbacks.blend_img.height != self.render_h
        ):
            self.vk.destroy_image(self.raster_fallbacks.blend_img)
        if self.raster_fallbacks.blend_img.image == 0:
            self.raster_fallbacks.blend_img = self.vk.create_image_2d(
                self.render_w,
                self.render_h,
                FORMAT_R16G16B16A16_SFLOAT,
                IMAGE_USAGE_COLOR_ATTACHMENT | IMAGE_USAGE_TRANSFER_SRC,
            )
        if self.raster_fallbacks.blend_img.image == 0 or self.raster_fallbacks.pipe_blend_composite == 0:
            return
        self.vk.transition_image(
            cmd_slot,
            self.raster_fallbacks.blend_img,
            LAYOUT_COLOR_ATTACHMENT,
            PIPELINE_TOP,
            0,
            PIPELINE_COLOR_ATTACHMENT_OUTPUT,
            ACCESS_COLOR_ATTACHMENT_WRITE,
        )
        self.vk.transition_image(
            cmd_slot,
            self.depth_img,
            LAYOUT_DEPTH_ATTACHMENT,
            PIPELINE_COMPUTE,
            ACCESS_SHADER_READ,
            PIPELINE_EARLY_FRAGMENT_TESTS,
            ACCESS_DEPTH_ATTACHMENT_READ,
        )
        self.vk.begin_rendering(
            cmd_slot, 0, 0, w, h, True, self.raster_fallbacks.blend_img.view, True, 0, 0, True, self.depth_img.view, False, 0.0
        )
        self.vk.set_viewport_and_scissor(cmd_slot, 0, 0, w, h, flip_y=True)
        var idx_bound = False
        for inst_i in range(n_inst):
            ref di = self.frame_instances[inst_i]
            if di.mesh_id < 0 or di.mesh_id >= len(self.geom.meshes):
                continue
            ref mesh = self.geom.meshes[di.mesh_id]
            if mesh.lod_count <= 0:
                continue
            var mat_id = di.material_override if di.material_override >= 0 else mesh.material_id
            if mat_id < 0 or mat_id >= len(self.materials):
                continue
            var sid = self.materials[mat_id].custom_shader_id
            if sid < 0 or sid >= len(self.surface_shader_alpha_pipes):
                continue
            var pipe = self.surface_shader_alpha_pipes[sid]
            if pipe == 0:
                continue
            var first_ml = mesh.first_meshlet
            var ml_cnt = mesh.lod0_meshlet_count if mesh.lod0_meshlet_count > 0 else mesh.meshlet_count
            if ml_cnt <= 0 or first_ml < 0 or first_ml + ml_cnt > len(self.geom.meshlets):
                continue
            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = bitcast[DType.uint32](time_sec)
            self.push_scratch[1] = UInt32(0)
            self.push_scratch[2] = UInt32(mat_id)
            self.push_scratch[9] = UInt32(sid)
            self.vk.bind_graphics_pipeline(cmd_slot, pipe, self.pipe_layout, self.desc_set, self.push_scratch)
            if not idx_bound:
                self.vk.bind_index_buffer(cmd_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
                idx_bound = True
            for ml_id in range(first_ml, first_ml + ml_cnt):
                ref ml = self.geom.meshlets[ml_id]
                self.vk.draw_indexed(cmd_slot, ml.tri_count * 3, 1, ml.first_tri * 3, inst_i)
        self.vk.end_rendering(cmd_slot)
        self.vk.transition_image(
            cmd_slot,
            self.depth_img,
            LAYOUT_SHADER_READ_ONLY,
            PIPELINE_LATE_FRAGMENT_TESTS,
            ACCESS_DEPTH_ATTACHMENT_READ,
            PIPELINE_COMPUTE,
            ACCESS_SHADER_READ,
        )
        self.vk.transition_image(
            cmd_slot,
            self.raster_fallbacks.blend_img,
            LAYOUT_TRANSFER_SRC,
            PIPELINE_COLOR_ATTACHMENT_OUTPUT,
            ACCESS_COLOR_ATTACHMENT_WRITE,
            PIPELINE_TRANSFER,
            ACCESS_TRANSFER_READ,
        )
        self.vk.memory_barrier2(
            cmd_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
            PIPELINE_TRANSFER,
            Int(ACCESS_TRANSFER_WRITE),
        )
        self.vk.copy_image_to_buffer(
            cmd_slot,
            self.raster_fallbacks.blend_img,
            self.buf_history,
            self.render_w,
            self.render_h,
            dst_offset=blend_accum_offset(max_pix) * 4,
        )
        self.vk.memory_barrier2(
            cmd_slot,
            PIPELINE_TRANSFER,
            Int(ACCESS_TRANSFER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(w)
        self.push_scratch[1] = UInt32(h)
        self.push_scratch[2] = UInt32(blend_accum_offset(max_pix))
        self.vk.dispatch_aaa(
            cmd_slot,
            self.raster_fallbacks.pipe_blend_composite,
            self.pipe_layout,
            self.desc_set,
            self.push_scratch,
            (w + 7) // 8,
            (h + 7) // 8,
        )
        self.vk.memory_barrier2(
            cmd_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )

    def _draw_surface_shader_aux_vsm_shadow_batches(mut self, cmd_slot: Int):
        """Renders custom WPO surface-shader shadow casters into `vsm_img` depth atlas using
        `surface_shader_wpo_shadow_pipes`."""
        if not self._has_surface_shader_aux_pipes(False, False, check_shadow=True):
            return
        if self.vsm_img.view == 0 or len(self.frame_instances) == 0:
            return
        self.vk.transition_image(
            cmd_slot,
            self.vsm_img,
            LAYOUT_DEPTH_ATTACHMENT,
            PIPELINE_COMPUTE,
            ACCESS_SHADER_READ,
            PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
            ACCESS_DEPTH_ATTACHMENT_READ | ACCESS_DEPTH_ATTACHMENT_WRITE,
        )
        self.vk.begin_rendering(
            cmd_slot, 0, 0, VSM_PHYS_ATLAS_RES, VSM_PHYS_ATLAS_RES, False, 0, False, 0, 0, True, self.vsm_img.view, False, 1.0
        )
        self.vk.set_viewport_and_scissor(cmd_slot, 0, 0, VSM_PHYS_ATLAS_RES, VSM_PHYS_ATLAS_RES, flip_y=False)
        var bound_pipe = 0
        var idx_bound = False
        for inst_i in range(len(self.frame_instances)):
            ref di = self.frame_instances[inst_i]
            if di.mesh_id < 0 or di.mesh_id >= len(self.geom.meshes):
                continue
            ref mesh = self.geom.meshes[di.mesh_id]
            if mesh.lod_count <= 0:
                continue
            var mat_id = di.material_override if di.material_override >= 0 else mesh.material_id
            if mat_id < 0 or mat_id >= len(self.materials):
                continue
            var sid = self.materials[mat_id].custom_shader_id
            if sid < 0 or sid >= len(self.surface_shader_wpo_shadow_pipes):
                continue
            var sh_pipe = self.surface_shader_wpo_shadow_pipes[sid]
            if sh_pipe == 0:
                continue
            var first_ml = mesh.first_meshlet
            var ml_cnt = mesh.lod0_meshlet_count if mesh.lod0_meshlet_count > 0 else mesh.meshlet_count
            if ml_cnt <= 0 or first_ml < 0 or first_ml + ml_cnt > len(self.geom.meshlets):
                continue
            if sh_pipe != bound_pipe:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(vsm_cascade_globals_word_offset(0))
                self.push_scratch[3] = UInt32(first_ml + 1)
                self.push_scratch[9] = UInt32(sid)
                self.vk.bind_graphics_pipeline(cmd_slot, sh_pipe, self.pipe_layout, self.desc_set, self.push_scratch)
                bound_pipe = sh_pipe
                if not idx_bound:
                    self.vk.bind_index_buffer(cmd_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
                    idx_bound = True
            for ml_id in range(first_ml, first_ml + ml_cnt):
                self.vk.set_push_word(cmd_slot, self.pipe_layout, 3, UInt32(ml_id + 1))
                ref ml = self.geom.meshlets[ml_id]
                self.vk.draw_indexed(cmd_slot, ml.tri_count * 3, 1, ml.first_tri * 3, inst_i)
        self.vk.end_rendering(cmd_slot)
        self.vk.transition_image(
            cmd_slot,
            self.vsm_img,
            LAYOUT_SHADER_READ_ONLY,
            PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
            ACCESS_DEPTH_ATTACHMENT_WRITE,
            PIPELINE_COMPUTE,
            ACCESS_SHADER_READ,
        )

    def _draw_impostor_vis_batches(mut self, vis_slot: Int):
        for imp in self.frame_impostor_draws:
            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = UInt32(imp.first_instance_id)
            self.push_scratch[1] = UInt32(imp.grid_n)
            self.push_scratch[2] = bitcast[DType.uint32](imp.radius)
            self.push_scratch[3] = UInt32(imp.tex_slot) if imp.tex_slot >= 0 else UInt32(0xFFFF)
            self.push_scratch[4] = UInt32(imp.meshlet_id_base)
            self.push_scratch[5] = bitcast[DType.uint32](imp.lod_start)
            self.push_scratch[6] = bitcast[DType.uint32](imp.lod_end)
            self.push_scratch[7] = UInt32(imp.normal_slot) if imp.normal_slot >= 0 else UInt32(0xFFFF)
            self.push_scratch[8] = UInt32(imp.depth_slot) if imp.depth_slot >= 0 else UInt32(0xFFFF)
            self.push_scratch[9] = bitcast[DType.uint32](imp.parallax_scale)
            self.vk.bind_graphics_pipeline(vis_slot, self.pipe_impostor_visbuffer, self.pipe_layout, self.desc_set, self.push_scratch)
            self.vk.draw(vis_slot, 6, imp.instance_count, 0, 0)

    def _ensure_sdf_unpack_48b_pipeline(mut self) -> Int:
        if self.pipe_sdf_unpack_48b == 0 and self.vk.device != 0 and self.pipe_layout != 0:
            self.pipe_sdf_unpack_48b = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_sdf_unpack_verts_to_48b_shader()
            )
        return self.pipe_sdf_unpack_48b

    def _ensure_sdf_chunk_indirect_pipeline(mut self) -> Int:
        if self.pipe_sdf_chunk_indirect == 0 and self.vk.device != 0 and self.pipe_layout != 0:
            self.pipe_sdf_chunk_indirect = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_sdf_chunk_indirect_shader()
            )
        return self.pipe_sdf_chunk_indirect

    def _prepare_sdf_zero_readback_slots(mut self, cmd_slot: Int, cur_slot: Int, base_inst: Int):
        """Copies/unpacks live GPU Dual-Contouring SDF vertex & index buffers into 48-byte `BIND_AAA_VERTICES`
        + `BIND_AAA_INDICES`, chunks each sculpt into `<=255`-triangle synthetic meshlets (`AAA_SDF_CHUNK_MAX_TRIS`)
        and GPU-generated `VkDrawIndexedIndirectCommand` entries with ZERO CPU readback so
        `visbuffer_fragment_shader`'s `gl_PrimitiveID & 0xFF` never wraps on >256-tri sculpts (Flint v13 #075)."""
        if len(self.sdf_zero_readback_slots) == 0 or not self.active or self.vk.device == 0:
            return
        var n_slots = len(self.sdf_zero_readback_slots)
        # Pre-calculate total 20-byte indirect command bytes needed across all <=255-tri chunks
        var total_chunks_all = 0
        for si in range(n_slots):
            var sl_isz = self.sdf_zero_readback_slots[si].index_size
            var max_tris = max(1, (sl_isz // 4) // 3)
            total_chunks_all += max(1, (max_tris + AAA_SDF_CHUNK_MAX_TRIS - 1) // AAA_SDF_CHUNK_MAX_TRIS)
        var need_ind_bytes = max(64, total_chunks_all * 20 + 64)
        if self.buf_sdf_indirect_scratch.vk_buffer == 0 or self.buf_sdf_indirect_scratch.size < need_ind_bytes:
            var new_ind = self.vk.create_buffer_device_local(
                need_ind_bytes,
                usage=BUFFER_USAGE,
            )
            if self.buf_sdf_indirect_scratch.vk_buffer != 0:
                var old_ind = self.buf_sdf_indirect_scratch^
                self.buf_sdf_indirect_scratch = new_ind^
                self._retire_buffer_deferred(old_ind^)
            else:
                self.buf_sdf_indirect_scratch = new_ind^
        if self.buf_sdf_indirect_scratch.vk_buffer == 0:
            return

        var v_cursor = len(self.geom.vertex_words) // AAA_VERTEX_WORDS
        var i_cursor = len(self.geom.index_words)
        var m_cursor = len(self.geom.meshlet_words) // AAA_MESHLET_WORDS
        var inst_cursor = base_inst
        var ind_byte_cursor = 0
        var any_prepared = False
        var any_unpacked = False

        for si in range(n_slots):
            self.sdf_zero_readback_slots[si].vis_prepared = False
            self.sdf_zero_readback_slots[si].vis_chunk_count = 1
            var sl_active = self.sdf_zero_readback_slots[si].active
            var sl_vb = self.sdf_zero_readback_slots[si].vertex_vk_buffer
            var sl_vsz = self.sdf_zero_readback_slots[si].vertex_size
            var sl_ib = self.sdf_zero_readback_slots[si].index_vk_buffer
            var sl_isz = self.sdf_zero_readback_slots[si].index_size
            var sl_ind = self.sdf_zero_readback_slots[si].indirect_vk_buffer
            var sl_ind_sz = self.sdf_zero_readback_slots[si].indirect_size
            var sl_ind_off = self.sdf_zero_readback_slots[si].indirect_offset
            var sl_mat = self.sdf_zero_readback_slots[si].material_id
            var sl_stride = max(24, self.sdf_zero_readback_slots[si].desc.vertex_stride_bytes)
            if not (sl_active and sl_vb != 0 and sl_ib != 0 and sl_ind != 0 and sl_vsz >= sl_stride and sl_isz >= 12):
                continue
            var v_cnt = min(
                sl_vsz // sl_stride,
                max(1, self.sdf_zero_readback_slots[si].desc.max_vertex_slots)
                if self.sdf_zero_readback_slots[si].desc.max_vertex_slots > 0
                else (sl_vsz // sl_stride),
            )
            var idx_cnt = sl_isz // 4
            var max_tris = idx_cnt // 3
            if v_cnt <= 0 or max_tris <= 0 or inst_cursor >= self.max_instances:
                continue
            var num_chunks = max(1, (max_tris + AAA_SDF_CHUNK_MAX_TRIS - 1) // AAA_SDF_CHUNK_MAX_TRIS)
            var dst_v_bytes = (v_cursor + v_cnt) * AAA_VERTEX_BYTES
            var dst_i_bytes = (i_cursor + idx_cnt) * 4
            var dst_m_bytes = (m_cursor + num_chunks) * AAA_MESHLET_WORDS * 4
            if not self._grow_storage_buffer(dst_v_bytes, BIND_AAA_VERTICES, BUFFER_USAGE_AS_BUILD_INPUT_KHR, True, True):
                continue
            if not self._grow_storage_buffer(dst_i_bytes, BIND_AAA_INDICES, BUFFER_USAGE_INDEX | BUFFER_USAGE_AS_BUILD_INPUT_KHR, True, True):
                continue
            if not self._grow_storage_buffer(dst_m_bytes, BIND_AAA_MESHLETS, 0, False, True):
                continue

            var vb_view = GpuBuffer(0, sl_vsz, 0, 0)
            vb_view.vk_buffer = sl_vb
            var ib_view = GpuBuffer(0, sl_isz, 0, 0)
            ib_view.vk_buffer = sl_ib
            var ind_view = GpuBuffer(0, max(20, sl_ind_sz), 0, 0)
            ind_view.vk_buffer = sl_ind

            if sl_stride == AAA_VERTEX_BYTES:
                self.vk.copy_buffer(cmd_slot, vb_view, 0, self.buf_vertices, v_cursor * AAA_VERTEX_BYTES, v_cnt * AAA_VERTEX_BYTES)
            else:
                var raw_bytes = v_cnt * 24
                var p_off_bytes = 1024 * 4
                if (
                    self.buf_post_scratch.size >= p_off_bytes + raw_bytes
                    and self._ensure_sdf_unpack_48b_pipeline() != 0
                ):
                    self.vk.copy_buffer(cmd_slot, vb_view, 0, self.buf_post_scratch, p_off_bytes, raw_bytes)
                    self.vk.memory_barrier2(
                        cmd_slot,
                        PIPELINE_TRANSFER,
                        Int(ACCESS_TRANSFER_WRITE),
                        PIPELINE_COMPUTE,
                        Int(ACCESS_SHADER_READ),
                    )
                    zero_push_scratch(self.push_scratch)
                    self.push_scratch[0] = UInt32(v_cnt)
                    self.push_scratch[1] = UInt32(p_off_bytes // 4)
                    self.push_scratch[2] = UInt32(v_cursor)
                    self.vk.dispatch_aaa(
                        cmd_slot,
                        self.pipe_sdf_unpack_48b,
                        self.pipe_layout,
                        self.desc_set,
                        self.push_scratch,
                        (v_cnt + 63) // 64,
                        1,
                    )
                    any_unpacked = True
                else:
                    continue

            self.vk.copy_buffer(cmd_slot, ib_view, 0, self.buf_indices, i_cursor * 4, idx_cnt * 4)

            # Upload `num_chunks` synthetic <=255-tri meshlet records (`first_tri = i_cursor // 3 + ci * 255`)
            var ml_bytes = num_chunks * AAA_MESHLET_WORDS * 4
            var ml_sl = self.staging_ring.alloc(self.vk, cur_slot, ml_bytes, 16)
            if ml_sl.cpu_address != 0 and ml_sl.size >= ml_bytes:
                var base_tri = i_cursor // 3
                for ci in range(num_chunks):
                    var c_addr = ml_sl.cpu_address + ci * AAA_MESHLET_WORDS * 4
                    for kw in range(AAA_MESHLET_WORDS):
                        put32(c_addr + kw * 4, UInt32(0))
                    var c_tris = min(AAA_SDF_CHUNK_MAX_TRIS, max_tris - ci * AAA_SDF_CHUNK_MAX_TRIS)
                    put_float(c_addr + 3 * 4, Float32(1000.0))
                    put_float(c_addr + 7 * 4, Float32(2.0))
                    put32(c_addr + 8 * 4, UInt32(base_tri + ci * AAA_SDF_CHUNK_MAX_TRIS))
                    put32(c_addr + 9 * 4, UInt32(c_tris))
                    put32(c_addr + 11 * 4, UInt32(max(0, sl_mat)))
                self.vk.copy_buffer(
                    cmd_slot,
                    self.staging_ring.slot_buffers[cur_slot],
                    ml_sl.offset,
                    self.buf_meshlets,
                    m_cursor * AAA_MESHLET_WORDS * 4,
                    ml_bytes,
                )

            var inst_sl = self.staging_ring.alloc(self.vk, cur_slot, AAA_INSTANCE_WORDS * 4, 16)
            if inst_sl.cpu_address != 0 and inst_sl.size >= AAA_INSTANCE_WORDS * 4:
                var id_m = Mat4()
                for k in range(16):
                    put_float(inst_sl.cpu_address + k * 4, id_m.values[k])
                    put_float(inst_sl.cpu_address + (16 + k) * 4, id_m.values[k])
                put32(inst_sl.cpu_address + 32 * 4, UInt32(m_cursor))
                put32(inst_sl.cpu_address + 33 * 4, UInt32(0))
                put32(inst_sl.cpu_address + 34 * 4, UInt32(max(0, sl_mat) & 0xFFFF))
                put_float(inst_sl.cpu_address + 35 * 4, Float32(1.0))
                put32(inst_sl.cpu_address + 36 * 4, UInt32(0))
                put32(inst_sl.cpu_address + 37 * 4, UInt32(v_cursor))
                put32(inst_sl.cpu_address + 38 * 4, UInt32(i_cursor))
                put32(inst_sl.cpu_address + 39 * 4, UInt32(max(0, sl_mat) & 0xFFFF))
                self.vk.copy_buffer(
                    cmd_slot,
                    self.staging_ring.slot_buffers[cur_slot],
                    inst_sl.offset,
                    self.ring_instances[cur_slot],
                    inst_cursor * AAA_INSTANCE_WORDS * 4,
                    AAA_INSTANCE_WORDS * 4,
                )

            # Split GPU-written `[total_index_count, instance_count]` into `num_chunks` <=255-tri indirect draws on GPU!
            var dst_ind_off = ind_byte_cursor
            var post_src_w = 1024
            var post_dst_w = 1032
            var chunk_bytes = num_chunks * 20
            if (
                num_chunks > 1
                and self._ensure_sdf_chunk_indirect_pipeline() != 0
                and self.buf_post_scratch.size >= (post_dst_w + num_chunks * 5) * 4
            ):
                self.vk.copy_buffer(cmd_slot, ind_view, sl_ind_off, self.buf_post_scratch, post_src_w * 4, 20)
                self.vk.memory_barrier2(
                    cmd_slot,
                    PIPELINE_TRANSFER,
                    Int(ACCESS_TRANSFER_WRITE),
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_READ),
                )
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(num_chunks)
                self.push_scratch[1] = UInt32(post_src_w)
                self.push_scratch[2] = UInt32(post_dst_w)
                self.push_scratch[3] = UInt32(i_cursor)
                self.push_scratch[4] = UInt32(v_cursor)
                self.push_scratch[5] = UInt32(inst_cursor)
                self.push_scratch[6] = UInt32(AAA_SDF_CHUNK_MAX_TRIS * 3)
                self.vk.dispatch_aaa(
                    cmd_slot,
                    self.pipe_sdf_chunk_indirect,
                    self.pipe_layout,
                    self.desc_set,
                    self.push_scratch,
                    (num_chunks + 63) // 64,
                    1,
                )
                self.vk.memory_barrier2(
                    cmd_slot,
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_WRITE),
                    PIPELINE_TRANSFER,
                    Int(ACCESS_TRANSFER_READ),
                )
                self.vk.copy_buffer(
                    cmd_slot,
                    self.buf_post_scratch,
                    post_dst_w * 4,
                    self.buf_sdf_indirect_scratch,
                    dst_ind_off,
                    chunk_bytes,
                )
                any_unpacked = True
            else:
                num_chunks = 1
                chunk_bytes = 20
                self.vk.copy_buffer(cmd_slot, ind_view, sl_ind_off, self.buf_sdf_indirect_scratch, dst_ind_off, 20)
                self.vk.memory_barrier2(
                    cmd_slot,
                    PIPELINE_TRANSFER,
                    Int(ACCESS_TRANSFER_WRITE),
                    PIPELINE_TRANSFER,
                    Int(ACCESS_TRANSFER_WRITE),
                )
                self.vk.fill_buffer(cmd_slot, self.buf_sdf_indirect_scratch, dst_ind_off + 8, 4, UInt32(i_cursor))
                self.vk.fill_buffer(cmd_slot, self.buf_sdf_indirect_scratch, dst_ind_off + 12, 4, UInt32(v_cursor))
                self.vk.fill_buffer(cmd_slot, self.buf_sdf_indirect_scratch, dst_ind_off + 16, 4, UInt32(inst_cursor))

            self.sdf_zero_readback_slots[si].vis_first_vertex = v_cursor
            self.sdf_zero_readback_slots[si].vis_first_index = i_cursor
            self.sdf_zero_readback_slots[si].vis_meshlet_id = m_cursor
            self.sdf_zero_readback_slots[si].vis_inst_id = inst_cursor
            self.sdf_zero_readback_slots[si].vis_indirect_off = dst_ind_off
            self.sdf_zero_readback_slots[si].vis_chunk_count = num_chunks
            self.sdf_zero_readback_slots[si].vis_prepared = True

            v_cursor += v_cnt
            i_cursor += (idx_cnt + 2) // 3 * 3
            m_cursor += num_chunks
            inst_cursor += 1
            ind_byte_cursor += chunk_bytes
            any_prepared = True

        if any_prepared:
            var src_stage = (PIPELINE_TRANSFER | PIPELINE_COMPUTE) if any_unpacked else PIPELINE_TRANSFER
            var src_acc = Int(ACCESS_TRANSFER_WRITE | ACCESS_SHADER_WRITE) if any_unpacked else Int(ACCESS_TRANSFER_WRITE)
            self.vk.memory_barrier2(
                cmd_slot,
                src_stage,
                src_acc,
                PIPELINE_DRAW_INDIRECT | PIPELINE_VERTEX_SHADER | PIPELINE_COMPUTE,
                Int(ACCESS_INDIRECT_READ | ACCESS_SHADER_READ | 0x04),
            )

    def _draw_sdf_zero_readback_slots(mut self, vis_slot: Int, jx_clip: Float32, jy_clip: Float32):
        """Dispatches registered zero-readback GPU Dual-Contouring SDF slots via `vk.draw_indexed_indirect`
        across chunked `<=255`-triangle meshlets (`AAA_SDF_CHUNK_MAX_TRIS`) so `gl_PrimitiveID & 0xFF`
        never wraps (Flint v13 #075)."""
        for si in range(len(self.sdf_zero_readback_slots)):
            ref sl = self.sdf_zero_readback_slots[si]
            if sl.active and sl.indirect_vk_buffer != 0 and sl.index_vk_buffer != 0:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(0)
                self.push_scratch[1] = bitcast[DType.uint32](jx_clip)
                self.push_scratch[2] = bitcast[DType.uint32](jy_clip)
                if sl.vis_prepared and self.buf_sdf_indirect_scratch.vk_buffer != 0:
                    self.push_scratch[3] = UInt32(sl.vis_meshlet_id + 1)
                    self.vk.bind_graphics_pipeline(vis_slot, self.pipe_visbuffer_gfx, self.pipe_layout, self.desc_set, self.push_scratch)
                    self.vk.bind_index_buffer(vis_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
                    var n_ch = max(1, sl.vis_chunk_count)
                    for ci in range(n_ch):
                        if ci > 0:
                            self.vk.set_push_word(vis_slot, self.pipe_layout, 3, UInt32(sl.vis_meshlet_id + ci + 1))
                        self.vk.draw_indexed_indirect(
                            vis_slot, self.buf_sdf_indirect_scratch, sl.vis_indirect_off + ci * 20, 1, stride=20
                        )
                else:
                    var ib_view = GpuBuffer(0, sl.index_size, 0, 0)
                    ib_view.vk_buffer = sl.index_vk_buffer
                    var ind_view = GpuBuffer(0, sl.indirect_size, 0, 0)
                    ind_view.vk_buffer = sl.indirect_vk_buffer
                    self.vk.bind_graphics_pipeline(vis_slot, self.pipe_visbuffer_gfx, self.pipe_layout, self.desc_set, self.push_scratch)
                    if sl.vertex_vk_buffer != 0:
                        var vb_view = GpuBuffer(0, sl.vertex_size, 0, 0)
                        vb_view.vk_buffer = sl.vertex_vk_buffer
                        self.vk.bind_vertex_buffer(vis_slot, vb_view, 0, binding=0)
                    self.vk.bind_index_buffer(vis_slot, ib_view, 0, INDEX_TYPE_UINT32)
                    self.vk.draw_indexed_indirect(vis_slot, ind_view, sl.indirect_offset, 1, stride=20)

    def _rg_exec_meshlet_cull_p1(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "MeshletCullP1")
        var max_ml_per_inst = 0
        var has_any_skinned = False
        var has_any_flvm = False
        for i in range(ctx.n_inst):
            if self.frame_instances[i].flvm_page_slot >= 0:
                has_any_flvm = True
                if max_ml_per_inst < 1:
                    max_ml_per_inst = 1
                continue
            var mid = self.frame_instances[i].mesh_id
            if mid >= 0 and mid < len(self.geom.meshes):
                var mc = self.geom.meshes[mid].meshlet_count
                if mc > max_ml_per_inst:
                    max_ml_per_inst = mc
                if mid < len(self.skinned_mesh_flags) and self.skinned_mesh_flags[mid]:
                    has_any_skinned = True
        ctx.max_ml_per_inst = max_ml_per_inst
        ctx.use_sota_cull = (
            self.sota_geom.use_cull() and ctx.worklist_count > 0 and ctx.n_inst > 0 and max_ml_per_inst > 0
        )
        ctx.use_packed_visbuffer = (
            ctx.use_sota_cull
            and self.enable_packed_meshlets
            and not has_any_skinned
            and len(self.frame_vat_draws) == 0
            and not self.terrain_clipmap_active
            and (self._sync_packed_meshlets_gpu(cmd_slot, ctx.cur_slot) or (has_any_flvm and self._ensure_packed_meshlet_pipelines()))
        )
        ctx.use_sw_micro_tri = (
            ctx.use_sota_cull
            and self.enable_sw_micro_tri_raster
            and self.buf_post_scratch.size >= self.render_w * self.render_h * 12
            and self._ensure_sw_micro_tri_pipelines()
        )
        ctx.do_sota_e_alpha = ctx.use_sota_e and self.sota_e.frame_alpha_instances > 0 and ctx.n_inst > 0 and max_ml_per_inst > 0
        ctx.do_sota_e_outline = (
            ctx.use_sota_e
            and not self.furnace_white_dome
            and self.sota_e.frame_outline_instances > 0
            and ctx.n_inst > 0
            and max_ml_per_inst > 0
        )
        if ctx.use_sota_cull or ctx.do_sota_e_alpha or ctx.do_sota_e_outline:
            var q_mc = ctx.next_q
            if ctx.use_prof and q_mc + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_mc, PIPELINE_TOP)
                ctx.next_q += 2
                prof_pairs.append((String("MeshletCull"), q_mc))
            if ctx.use_sota_cull:
                if ctx.use_sw_micro_tri:
                    self.vk.fill_buffer(cmd_slot, self.buf_post_scratch, 0, self.render_w * self.render_h * 12, 0)
                    self.vk.memory_barrier2(
                        cmd_slot,
                        PIPELINE_TRANSFER,
                        Int(ACCESS_TRANSFER_WRITE),
                        PIPELINE_COMPUTE,
                        Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
                    )
                self.sota_geom.begin_slot(ctx.cur_slot)
                self.sota_geom.record_cull(
                    self.vk,
                    cmd_slot,
                    0,
                    ctx.n_inst,
                    self.max_draws,
                    max_ml_per_inst,
                    self.enable_cone_cull,
                    self.enable_hiz_cull and self.frame_index > 0 and not ctx.cam_teleported,
                    self.render_w,
                    self.render_h,
                    self.max_lod_error_px,
                    rt_active=ctx.use_rt_frame,
                    ring_slot=ctx.cur_slot,
                    sw_dp_base=(self.max_draws * 4) if ctx.use_sw_micro_tri else 0,
                    packed_indirect_mode=ctx.use_packed_visbuffer,
                )
            if ctx.do_sota_e_alpha or ctx.do_sota_e_outline:
                var route_cap = min(self.max_draws, SOTA_E_ROUTE_MAX_DRAWS)
                if cmd_slot == ctx.cur_slot:
                    self.sota_e.record(
                        self.vk,
                        self.sota_geom,
                        ctx.cur_slot,
                        ctx.n_inst,
                        max_ml_per_inst,
                        self.render_w,
                        self.render_h,
                        self.max_lod_error_px,
                        ctx.do_sota_e_alpha,
                        ctx.do_sota_e_outline,
                        max_draws=route_cap,
                    )
                else:
                    var e_push = List[UInt32](length=SOTA_PUSH_WORDS, fill=0)
                    e_push[0] = UInt32(ctx.n_inst)
                    e_push[1] = UInt32(route_cap)
                    e_push[4] = UInt32(self.render_w)
                    e_push[5] = UInt32(self.render_h)
                    e_push[6] = bitcast[DType.uint32](self.max_lod_error_px)
                    var egx = (ctx.n_inst + 7) // 8
                    var egy = (max_ml_per_inst + 7) // 8
                    if ctx.do_sota_e_alpha:
                        self.vk.dispatch_aaa(
                            cmd_slot, self.sota_e.pipe_alpha, self.sota_geom.layout, self.sota_e.sets_alpha[ctx.cur_slot], e_push, egx, egy
                        )
                    if ctx.do_sota_e_outline:
                        self.vk.dispatch_aaa(
                            cmd_slot, self.sota_e.pipe_outline, self.sota_geom.layout, self.sota_e.sets_outline[ctx.cur_slot], e_push, egx, egy
                        )
            if ctx.use_prof and q_mc + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_mc + 1, PIPELINE_BOTTOM)
            self.vk.memory_barrier2(
                cmd_slot,
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_WRITE),
                PIPELINE_TRANSFER | PIPELINE_DRAW_INDIRECT | PIPELINE_VERTEX_SHADER,
                Int(ACCESS_TRANSFER_READ | ACCESS_INDIRECT_READ | ACCESS_SHADER_READ),
            )
            if ctx.use_sota_cull:
                if ctx.rb_slot <= 0 or ctx.rb_slot - 1 >= len(self.readback_extra):
                    self.vk.copy_buffer(cmd_slot, self.ring_indirect[ctx.cur_slot], 0, self.buf_ldr_readback, 0, 4)
                else:
                    self.vk.copy_buffer(cmd_slot, self.ring_indirect[ctx.cur_slot], 0, self.readback_extra[ctx.rb_slot - 1], 0, 4)
            else:
                if ctx.rb_slot <= 0 or ctx.rb_slot - 1 >= len(self.readback_extra):
                    self.vk.fill_buffer(cmd_slot, self.buf_ldr_readback, 0, 4, 0)
                else:
                    self.vk.fill_buffer(cmd_slot, self.readback_extra[ctx.rb_slot - 1], 0, 4, 0)
        else:
            if ctx.rb_slot <= 0 or ctx.rb_slot - 1 >= len(self.readback_extra):
                self.vk.fill_buffer(cmd_slot, self.buf_ldr_readback, 0, 4, 0)
            else:
                self.vk.fill_buffer(cmd_slot, self.readback_extra[ctx.rb_slot - 1], 0, 4, 0)
        return True

    def _rg_exec_visbuffer_opaque(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "VisBufferOpaqueRaster", include_images=True)
        ctx.q_vb = ctx.next_q
        if ctx.use_prof and ctx.q_vb + 1 < ctx.q_limit:
            self.vk.write_timestamp(cmd_slot, ctx.q_vb, PIPELINE_TOP)
            ctx.next_q += 2
            prof_pairs.append((String("VisBufferHwRaster"), ctx.q_vb))
        if not self.render_graph.emit_pass_image_transition(self.vk, cmd_slot, pass_id, self.rg_res_vis, self.vis_img):
            self.vk.transition_image(
                cmd_slot, self.vis_img, LAYOUT_COLOR_ATTACHMENT, PIPELINE_COMPUTE, ACCESS_SHADER_READ, PIPELINE_COLOR_ATTACHMENT_OUTPUT, ACCESS_COLOR_ATTACHMENT_WRITE
            )
        if not self.render_graph.emit_pass_image_transition(self.vk, cmd_slot, pass_id, self.rg_res_depth, self.depth_img):
            self.vk.transition_image(
                cmd_slot,
                self.depth_img,
                LAYOUT_DEPTH_ATTACHMENT,
                PIPELINE_COMPUTE,
                ACCESS_SHADER_READ,
                PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
                ACCESS_DEPTH_ATTACHMENT_READ | ACCESS_DEPTH_ATTACHMENT_WRITE,
            )
        ctx.run_phase2_hiz = (
            ctx.use_sota_cull and self.enable_hiz_cull and self.hiz_valid and self.frame_index > 0 and not ctx.cam_teleported
        )
        ctx.want_am_draw = (ctx.do_sota_e_alpha or ctx.am_vis_draws > 0) and self._ensure_visbuffer_alphamask_pipeline() != 0
        ctx.want_outline_draw = (ctx.do_sota_e_outline or ctx.outline_vis_draws > 0) and self._ensure_npr_outline_pipeline() != 0
        ctx.want_impostor_draw = len(self.frame_impostor_draws) > 0 and self._ensure_impostor_visbuffer_pipeline() != 0
        ctx.ds_alpha = self.desc_sets_alpha[ctx.cur_slot] if (ctx.do_sota_e_alpha and ctx.cur_slot < len(self.desc_sets_alpha)) else self.desc_set
        ctx.ds_outline = self.desc_sets_outline[ctx.cur_slot] if (ctx.do_sota_e_outline and ctx.cur_slot < len(self.desc_sets_outline)) else self.desc_set
        ctx.sota_e_max_draws = min(self.max_draws, SOTA_E_ROUTE_MAX_DRAWS)
        self._prepare_sdf_zero_readback_slots(cmd_slot, ctx.cur_slot, ctx.n_inst)

        var vp_w = ctx.eff_w if ctx.eff_w > 0 else self.render_w
        var vp_h = ctx.eff_h if ctx.eff_h > 0 else self.render_h
        self.vk.begin_rendering(
            cmd_slot, 0, 0, vp_w, vp_h, True, self.vis_img.view, True, 0, 0, True, self.depth_img.view, True, 0.0
        )
        self.vk.set_viewport_and_scissor(cmd_slot, 0, 0, vp_w, vp_h, flip_y=True)
        if ctx.use_sota_cull:
            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = 0
            self.push_scratch[1] = bitcast[DType.uint32](ctx.jx_clip)
            self.push_scratch[2] = bitcast[DType.uint32](ctx.jy_clip)
            var rec_p1 = self.vk.pooled_recorder_for_frame(cmd_slot)
            if ctx.use_packed_visbuffer and ctx.cur_slot < len(self.desc_sets_packed):
                self.push_scratch[5] = UInt32(self.flvm_page_words)
                self.vk.bind_graphics_pipeline(
                    cmd_slot,
                    self.pipe_visbuffer_packed_gfx,
                    self.pipe_layout,
                    self.desc_sets_packed[ctx.cur_slot],
                    self.push_scratch,
                )
                rec_p1[].draw_indirect_count(
                    self.ring_indirect[ctx.cur_slot],
                    16,
                    self.ring_indirect[ctx.cur_slot],
                    0,
                    min(self.max_draws, ctx.worklist_count),
                    stride=20,
                )
            else:
                self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_visbuffer_gfx, self.pipe_layout, self.desc_set, self.push_scratch)
                self.vk.bind_index_buffer(cmd_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
                rec_p1[].draw_indexed_indirect_count(
                    self.ring_indirect[ctx.cur_slot],
                    16,
                    self.ring_indirect[ctx.cur_slot],
                    0,
                    min(self.max_draws, ctx.worklist_count),
                    stride=20,
                )
        self._draw_sdf_zero_readback_slots(cmd_slot, ctx.jx_clip, ctx.jy_clip)
        self.last_instanced_vis_draws = 0
        self.last_instanced_vis_instances = 0
        if self.scratch_instanced_draws:
            zero_push_scratch(self.push_scratch)
            self.push_scratch[1] = bitcast[DType.uint32](ctx.jx_clip)
            self.push_scratch[2] = bitcast[DType.uint32](ctx.jy_clip)
            self.push_scratch[3] = UInt32(self.scratch_instanced_draws[0].first_meshlet + 1)
            self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_visbuffer_gfx, self.pipe_layout, self.desc_set, self.push_scratch)
            self.vk.bind_index_buffer(cmd_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
            var bound_meshlet = self.scratch_instanced_draws[0].first_meshlet
            for run in self.scratch_instanced_draws:
                for ml_id in range(run.first_meshlet, run.first_meshlet + run.meshlet_count):
                    if bound_meshlet != ml_id:
                        self.vk.set_push_word(cmd_slot, self.pipe_layout, 3, UInt32(ml_id + 1))
                        bound_meshlet = ml_id
                    ref ml = self.geom.meshlets[ml_id]
                    self.vk.draw_indexed(cmd_slot, ml.tri_count * 3, run.instance_count, ml.first_tri * 3, run.first_instance)
                    self.last_instanced_vis_draws += 1
                self.last_instanced_vis_instances += run.instance_count

        ctx.merged_into_p1 = ctx.merge_vis_passes and not ctx.run_phase2_hiz and not ctx.use_sw_micro_tri
        if ctx.merged_into_p1:
            if ctx.want_am_draw:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = 0
                self.push_scratch[1] = bitcast[DType.uint32](ctx.jx_clip)
                self.push_scratch[2] = bitcast[DType.uint32](ctx.jy_clip)
                self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_visbuffer_alphamask_gfx, self.pipe_layout, ctx.ds_alpha, self.push_scratch)
                self.vk.bind_index_buffer(cmd_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
                if ctx.do_sota_e_alpha:
                    self.vk.draw_indexed_indirect_count(
                        cmd_slot, self.ring_alphamask_indirect[ctx.cur_slot], 16, self.ring_alphamask_indirect[ctx.cur_slot], 0, ctx.sota_e_max_draws, stride=20
                    )
                else:
                    self.vk.draw_indexed_indirect(cmd_slot, self.ring_alphamask_indirect[ctx.cur_slot], 16, ctx.am_vis_draws, stride=20)
            if ctx.want_outline_draw:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = 0
                self.push_scratch[1] = bitcast[DType.uint32](ctx.jx_clip)
                self.push_scratch[2] = bitcast[DType.uint32](ctx.jy_clip)
                self.push_scratch[3] = UInt32(self.render_w)
                self.push_scratch[4] = UInt32(self.render_h)
                self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_npr_outline_gfx, self.pipe_layout, ctx.ds_outline, self.push_scratch)
                self.vk.bind_index_buffer(cmd_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
                if ctx.do_sota_e_outline:
                    self.vk.draw_indexed_indirect_count(
                        cmd_slot, self.ring_outline_indirect[ctx.cur_slot], 16, self.ring_outline_indirect[ctx.cur_slot], 0, ctx.sota_e_max_draws, stride=20
                    )
                else:
                    self.vk.draw_indexed_indirect(cmd_slot, self.ring_outline_indirect[ctx.cur_slot], 16, ctx.outline_vis_draws, stride=20)
            if ctx.want_impostor_draw:
                self._draw_impostor_vis_batches(cmd_slot)
        self._draw_surface_shader_aux_vis_batches(cmd_slot, ctx.jx_clip, ctx.jy_clip, draw_wpo=True, draw_alpha=ctx.merged_into_p1)
        self.vk.end_rendering(cmd_slot)
        return True

    def _rg_exec_visbuffer_alphamask_p2(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        if ctx.run_phase2_hiz:
            self.vk.transition_image(
                cmd_slot,
                self.depth_img,
                LAYOUT_SHADER_READ_ONLY,
                PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
                ACCESS_DEPTH_ATTACHMENT_WRITE,
                PIPELINE_COMPUTE,
                ACCESS_SHADER_READ,
            )
            self.sota_geom.record_hiz_build(self.vk, cmd_slot, ring_slot=ctx.cur_slot)
            self.hiz_valid = self.sota_geom.hiz_valid
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_DRAW_INDIRECT | PIPELINE_COMPUTE, Int(ACCESS_INDIRECT_READ | ACCESS_SHADER_READ)
            )
            self.sota_geom.record_cull(
                self.vk,
                cmd_slot,
                1,
                ctx.n_inst,
                self.max_draws,
                ctx.max_ml_per_inst,
                self.enable_cone_cull,
                True,
                self.render_w,
                self.render_h,
                self.max_lod_error_px,
                rt_active=ctx.use_rt_frame,
                ring_slot=ctx.cur_slot,
                sw_dp_base=0,
                packed_indirect_mode=ctx.use_packed_visbuffer,
            )
            if ctx.use_sw_micro_tri:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(self.render_w)
                self.push_scratch[1] = UInt32(self.render_h)
                self.push_scratch[2] = UInt32(self.max_draws)
                self.push_scratch[3] = UInt32(self.max_draws * 4)
                self.push_scratch[4] = bitcast[DType.uint32](ctx.jx_clip)
                self.push_scratch[5] = bitcast[DType.uint32](ctx.jy_clip)
                self.push_scratch[6] = UInt32(0)
                self.push_scratch[7] = UInt32(1)
                var sw_packed = ctx.use_packed_visbuffer and ctx.cur_slot < len(self.desc_sets_packed)
                self.push_scratch[8] = UInt32(1) if sw_packed else UInt32(0)
                self.push_scratch[9] = UInt32(self.flvm_page_words)
                var sw_ds = self.desc_sets_packed[ctx.cur_slot] if sw_packed else self.desc_set
                var rec_sw = self.vk.pooled_recorder_for_frame(cmd_slot)
                rec_sw[].push_constants(self.pipe_layout, UInt32(0x31), 0, self.push_scratch)
                rec_sw[].dispatch_indirect(
                    self.pipe_visbuffer_sw_micro_tri,
                    self.pipe_layout,
                    sw_ds,
                    self.ring_indirect[ctx.cur_slot],
                    4,
                )
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_DRAW_INDIRECT | PIPELINE_VERTEX_SHADER | PIPELINE_FRAGMENT_SHADER, Int(ACCESS_INDIRECT_READ | ACCESS_SHADER_READ)
            )
            self.vk.memory_barrier2(
                cmd_slot,
                PIPELINE_COLOR_ATTACHMENT_OUTPUT,
                Int(ACCESS_COLOR_ATTACHMENT_WRITE),
                PIPELINE_COLOR_ATTACHMENT_OUTPUT,
                Int(_AAA_ACCESS_COLOR_ATTACHMENT_READ | ACCESS_COLOR_ATTACHMENT_WRITE),
            )
            self.vk.transition_image(
                cmd_slot,
                self.depth_img,
                LAYOUT_DEPTH_ATTACHMENT,
                PIPELINE_COMPUTE,
                ACCESS_SHADER_READ,
                PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
                ACCESS_DEPTH_ATTACHMENT_READ | ACCESS_DEPTH_ATTACHMENT_WRITE,
            )
            var p2_w = ctx.eff_w if ctx.eff_w > 0 else self.render_w
            var p2_h = ctx.eff_h if ctx.eff_h > 0 else self.render_h
            self.vk.begin_rendering(
                cmd_slot, 0, 0, p2_w, p2_h, True, self.vis_img.view, False, 0, 0, True, self.depth_img.view, False, 0.0
            )
            self.vk.set_viewport_and_scissor(cmd_slot, 0, 0, p2_w, p2_h, flip_y=True)
            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = 0
            self.push_scratch[1] = bitcast[DType.uint32](ctx.jx_clip)
            self.push_scratch[2] = bitcast[DType.uint32](ctx.jy_clip)
            var rec_p2 = self.vk.pooled_recorder_for_frame(cmd_slot)
            if ctx.use_packed_visbuffer and ctx.cur_slot < len(self.desc_sets_packed):
                self.push_scratch[5] = UInt32(self.flvm_page_words)
                self.vk.bind_graphics_pipeline(
                    cmd_slot,
                    self.pipe_visbuffer_packed_gfx,
                    self.pipe_layout,
                    self.desc_sets_packed[ctx.cur_slot],
                    self.push_scratch,
                )
                rec_p2[].draw_indirect_count(
                    self.buf_indirect_phase2, 16, self.buf_indirect_phase2, 0, min(self.max_draws, ctx.worklist_count), stride=20
                )
            else:
                self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_visbuffer_gfx, self.pipe_layout, self.desc_set, self.push_scratch)
                self.vk.bind_index_buffer(cmd_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
                rec_p2[].draw_indexed_indirect_count(
                    self.buf_indirect_phase2, 16, self.buf_indirect_phase2, 0, min(self.max_draws, ctx.worklist_count), stride=20
                )
            if ctx.use_sw_micro_tri:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(self.render_w)
                self.push_scratch[1] = UInt32(self.render_h)
                self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_visbuffer_sw_merge_gfx, self.pipe_layout, self.desc_set, self.push_scratch)
                self.vk.draw(cmd_slot, 3)
            if ctx.want_am_draw:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = 0
                self.push_scratch[1] = bitcast[DType.uint32](ctx.jx_clip)
                self.push_scratch[2] = bitcast[DType.uint32](ctx.jy_clip)
                self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_visbuffer_alphamask_gfx, self.pipe_layout, ctx.ds_alpha, self.push_scratch)
                self.vk.bind_index_buffer(cmd_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
                if ctx.do_sota_e_alpha:
                    self.vk.draw_indexed_indirect_count(
                        cmd_slot, self.ring_alphamask_indirect[ctx.cur_slot], 16, self.ring_alphamask_indirect[ctx.cur_slot], 0, ctx.sota_e_max_draws, stride=20
                    )
                else:
                    self.vk.draw_indexed_indirect(cmd_slot, self.ring_alphamask_indirect[ctx.cur_slot], 16, ctx.am_vis_draws, stride=20)
            if ctx.want_outline_draw:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = 0
                self.push_scratch[1] = bitcast[DType.uint32](ctx.jx_clip)
                self.push_scratch[2] = bitcast[DType.uint32](ctx.jy_clip)
                self.push_scratch[3] = UInt32(self.render_w)
                self.push_scratch[4] = UInt32(self.render_h)
                self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_npr_outline_gfx, self.pipe_layout, ctx.ds_outline, self.push_scratch)
                self.vk.bind_index_buffer(cmd_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
                if ctx.do_sota_e_outline:
                    self.vk.draw_indexed_indirect_count(
                        cmd_slot, self.ring_outline_indirect[ctx.cur_slot], 16, self.ring_outline_indirect[ctx.cur_slot], 0, ctx.sota_e_max_draws, stride=20
                    )
                else:
                    self.vk.draw_indexed_indirect(cmd_slot, self.ring_outline_indirect[ctx.cur_slot], 16, ctx.outline_vis_draws, stride=20)
            if ctx.want_impostor_draw:
                self._draw_impostor_vis_batches(cmd_slot)
            self._draw_surface_shader_aux_vis_batches(cmd_slot, ctx.jx_clip, ctx.jy_clip, draw_wpo=False, draw_alpha=True)
            self.vk.end_rendering(cmd_slot)
        elif not ctx.merged_into_p1 and (ctx.want_am_draw or ctx.want_outline_draw or ctx.want_impostor_draw or ctx.use_sw_micro_tri or self._has_surface_shader_aux_pipes(False, True)):
            if ctx.use_sw_micro_tri:
                self.vk.transition_image(
                    cmd_slot,
                    self.depth_img,
                    LAYOUT_SHADER_READ_ONLY,
                    PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
                    ACCESS_DEPTH_ATTACHMENT_WRITE,
                    PIPELINE_COMPUTE,
                    ACCESS_SHADER_READ,
                )
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(self.render_w)
                self.push_scratch[1] = UInt32(self.render_h)
                self.push_scratch[2] = UInt32(self.max_draws)
                self.push_scratch[3] = UInt32(self.max_draws * 4)
                self.push_scratch[4] = bitcast[DType.uint32](ctx.jx_clip)
                self.push_scratch[5] = bitcast[DType.uint32](ctx.jy_clip)
                self.push_scratch[6] = UInt32(0)
                self.push_scratch[7] = UInt32(1)
                var sw_packed = ctx.use_packed_visbuffer and ctx.cur_slot < len(self.desc_sets_packed)
                self.push_scratch[8] = UInt32(1) if sw_packed else UInt32(0)
                self.push_scratch[9] = UInt32(self.flvm_page_words)
                var sw_ds = self.desc_sets_packed[ctx.cur_slot] if sw_packed else self.desc_set
                self.vk.dispatch_indirect_aaa(
                    cmd_slot,
                    self.pipe_visbuffer_sw_micro_tri,
                    self.pipe_layout,
                    sw_ds,
                    self.push_scratch,
                    self.ring_indirect[ctx.cur_slot],
                    4,
                )
                self.vk.memory_barrier2(
                    cmd_slot,
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_WRITE),
                    PIPELINE_FRAGMENT_SHADER,
                    Int(ACCESS_SHADER_READ),
                )
                self.vk.transition_image(
                    cmd_slot,
                    self.depth_img,
                    LAYOUT_DEPTH_ATTACHMENT,
                    PIPELINE_COMPUTE,
                    ACCESS_SHADER_READ,
                    PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
                    ACCESS_DEPTH_ATTACHMENT_READ | ACCESS_DEPTH_ATTACHMENT_WRITE,
                )
            self.vk.memory_barrier2(
                cmd_slot,
                PIPELINE_COLOR_ATTACHMENT_OUTPUT | PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
                Int(ACCESS_COLOR_ATTACHMENT_WRITE | ACCESS_DEPTH_ATTACHMENT_WRITE),
                PIPELINE_COLOR_ATTACHMENT_OUTPUT | PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
                Int(_AAA_ACCESS_COLOR_ATTACHMENT_READ | ACCESS_COLOR_ATTACHMENT_WRITE | ACCESS_DEPTH_ATTACHMENT_READ | ACCESS_DEPTH_ATTACHMENT_WRITE),
            )
            var p2_w = ctx.eff_w if ctx.eff_w > 0 else self.render_w
            var p2_h = ctx.eff_h if ctx.eff_h > 0 else self.render_h
            self.vk.begin_rendering(
                cmd_slot, 0, 0, p2_w, p2_h, True, self.vis_img.view, False, 0, 0, True, self.depth_img.view, False, 0.0
            )
            self.vk.set_viewport_and_scissor(cmd_slot, 0, 0, p2_w, p2_h, flip_y=True)
            if ctx.use_sw_micro_tri:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(self.render_w)
                self.push_scratch[1] = UInt32(self.render_h)
                self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_visbuffer_sw_merge_gfx, self.pipe_layout, self.desc_set, self.push_scratch)
                self.vk.draw(cmd_slot, 3)
            if ctx.want_am_draw:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = 0
                self.push_scratch[1] = bitcast[DType.uint32](ctx.jx_clip)
                self.push_scratch[2] = bitcast[DType.uint32](ctx.jy_clip)
                self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_visbuffer_alphamask_gfx, self.pipe_layout, ctx.ds_alpha, self.push_scratch)
                self.vk.bind_index_buffer(cmd_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
                if ctx.do_sota_e_alpha:
                    self.vk.draw_indexed_indirect_count(
                        cmd_slot, self.ring_alphamask_indirect[ctx.cur_slot], 16, self.ring_alphamask_indirect[ctx.cur_slot], 0, ctx.sota_e_max_draws, stride=20
                    )
                else:
                    self.vk.draw_indexed_indirect(cmd_slot, self.ring_alphamask_indirect[ctx.cur_slot], 16, ctx.am_vis_draws, stride=20)
            if ctx.want_outline_draw:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = 0
                self.push_scratch[1] = bitcast[DType.uint32](ctx.jx_clip)
                self.push_scratch[2] = bitcast[DType.uint32](ctx.jy_clip)
                self.push_scratch[3] = UInt32(self.render_w)
                self.push_scratch[4] = UInt32(self.render_h)
                self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_npr_outline_gfx, self.pipe_layout, ctx.ds_outline, self.push_scratch)
                self.vk.bind_index_buffer(cmd_slot, self.buf_indices, 0, INDEX_TYPE_UINT32)
                if ctx.do_sota_e_outline:
                    self.vk.draw_indexed_indirect_count(
                        cmd_slot, self.ring_outline_indirect[ctx.cur_slot], 16, self.ring_outline_indirect[ctx.cur_slot], 0, ctx.sota_e_max_draws, stride=20
                    )
                else:
                    self.vk.draw_indexed_indirect(cmd_slot, self.ring_outline_indirect[ctx.cur_slot], 16, ctx.outline_vis_draws, stride=20)
            if ctx.want_impostor_draw:
                self._draw_impostor_vis_batches(cmd_slot)
            self._draw_surface_shader_aux_vis_batches(cmd_slot, ctx.jx_clip, ctx.jy_clip, draw_wpo=False, draw_alpha=True)
            self.vk.end_rendering(cmd_slot)

        # Transition VisBuffer & Depth to SHADER_READ_ONLY + refresh Hi-Z pyramid before lighting/async VSM
        var p_vsm = self.render_graph.find_compiled_pass("VsmMarkPagesAsync")
        var trans_pid = p_vsm if p_vsm >= 0 else pass_id
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, trans_pid, "VsmMarkAndHiZ", include_images=True)
        if not self.render_graph.emit_pass_image_transition(self.vk, cmd_slot, trans_pid, self.rg_res_vis, self.vis_img):
            self.vk.transition_image(
                cmd_slot, self.vis_img, LAYOUT_SHADER_READ_ONLY, PIPELINE_COLOR_ATTACHMENT_OUTPUT, ACCESS_COLOR_ATTACHMENT_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ
            )
        if not self.render_graph.emit_pass_image_transition(self.vk, cmd_slot, trans_pid, self.rg_res_depth, self.depth_img):
            self.vk.transition_image(
                cmd_slot,
                self.depth_img,
                LAYOUT_SHADER_READ_ONLY,
                PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
                ACCESS_DEPTH_ATTACHMENT_WRITE,
                PIPELINE_COMPUTE,
                ACCESS_SHADER_READ,
            )
        if ctx.n_inst > 0 and self.enable_hiz_cull and self.sota_geom.use_cull():
            self.sota_geom.record_hiz_build(self.vk, cmd_slot, ring_slot=ctx.cur_slot)
            self.hiz_valid = self.sota_geom.hiz_valid
        if ctx.use_prof and ctx.q_vb + 1 < ctx.q_limit:
            self.vk.write_timestamp(cmd_slot, ctx.q_vb + 1, PIPELINE_BOTTOM)
        return True

    def _rg_exec_vsm_mark_async(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        _ = pass_id
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        var on_side_q = self.side_cmd_base >= 0 and cmd_slot >= self.side_cmd_base
        if on_side_q:
            if ctx.vsm_active:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(self.render_w)
                self.push_scratch[1] = UInt32(self.render_h)
                self.vk.dispatch_aaa(
                    cmd_slot, self.pipe_vsm_mark, self.pipe_layout, self.desc_set, self.push_scratch, (self.render_w + 7) // 8, (self.render_h + 7) // 8
                )
                self.vk.memory_barrier2(cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_HOST | PIPELINE_COMPUTE, Int(ACCESS_HOST_READ | ACCESS_SHADER_READ))
            return True
        if ctx.vsm_active:
            var q_vm = ctx.next_q
            if ctx.use_prof and q_vm + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_vm, PIPELINE_TOP)
                ctx.next_q += 2
                prof_pairs.append((String("VsmMarkPages"), q_vm))
            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = UInt32(self.render_w)
            self.push_scratch[1] = UInt32(self.render_h)
            self.vk.dispatch_aaa(
                cmd_slot, self.pipe_vsm_mark, self.pipe_layout, self.desc_set, self.push_scratch, (self.render_w + 7) // 8, (self.render_h + 7) // 8
            )
            if ctx.use_prof and q_vm + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_vm + 1, PIPELINE_BOTTOM)
            self.vk.memory_barrier2(cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
        return True

    def _rg_exec_sota_shadow_gpu(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "SotaShadowGpu", include_images=True)
        if self.sota_shadow.gpu_active:
            var vsm_pk_ds = (
                self.desc_sets_packed[ctx.cur_slot]
                if (
                    ctx.use_packed_visbuffer
                    and (not self.unpacked_gpu_synced)
                    and ctx.cur_slot < len(self.desc_sets_packed)
                )
                else 0
            )
            self.sota_shadow_gpu.record(
                self.vk,
                cmd_slot,
                ctx.cur_slot,
                self.pipe_layout,
                self.desc_set,
                self.vsm_img,
                VSM_PHYS_ATLAS_RES,
                packed_desc_set=vsm_pk_ds,
            )
            self.last_vsm_dirty_pages = self.sota_shadow_gpu.dirty_last
        else:
            self.last_vsm_dirty_pages = 0
        # Flint v10: Matching 3-frame hemi-octahedral impostor VSM shadow caster into `vsm_img`
        if ctx.want_impostor_draw and ctx.vsm_active and self._ensure_impostor_vsm_shadow_pipeline() != 0 and self.vsm_img.view != 0:
            self.vk.transition_image(
                cmd_slot,
                self.vsm_img,
                LAYOUT_DEPTH_ATTACHMENT,
                PIPELINE_COMPUTE,
                ACCESS_SHADER_READ,
                PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
                ACCESS_DEPTH_ATTACHMENT_READ | ACCESS_DEPTH_ATTACHMENT_WRITE,
            )
            self.vk.begin_rendering(
                cmd_slot, 0, 0, VSM_PHYS_ATLAS_RES, VSM_PHYS_ATLAS_RES, False, 0, False, 0, 0, True, self.vsm_img.view, False, 1.0
            )
            self.vk.set_viewport_and_scissor(cmd_slot, 0, 0, VSM_PHYS_ATLAS_RES, VSM_PHYS_ATLAS_RES, flip_y=False)
            for imp in self.frame_impostor_draws:
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(imp.first_instance_id)
                self.push_scratch[1] = UInt32(imp.grid_n)
                self.push_scratch[2] = bitcast[DType.uint32](imp.radius)
                self.push_scratch[3] = UInt32(imp.tex_slot) if imp.tex_slot >= 0 else UInt32(0xFFFF)
                self.push_scratch[4] = UInt32(0)
                self.push_scratch[5] = UInt32(imp.depth_slot) if imp.depth_slot >= 0 else UInt32(0xFFFF)
                self.push_scratch[6] = bitcast[DType.uint32](imp.parallax_scale)
                self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_impostor_vsm_shadow, self.pipe_layout, self.desc_set, self.push_scratch)
                self.vk.draw(cmd_slot, 6, imp.instance_count, 0, 0)
            self.vk.end_rendering(cmd_slot)
            self.vk.transition_image(
                cmd_slot,
                self.vsm_img,
                LAYOUT_SHADER_READ_ONLY,
                PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
                ACCESS_DEPTH_ATTACHMENT_WRITE,
                PIPELINE_COMPUTE,
                ACCESS_SHADER_READ,
            )
        if ctx.vsm_active and self._has_surface_shader_aux_pipes(False, False, check_shadow=True):
            self._draw_surface_shader_aux_vsm_shadow_batches(cmd_slot)
        if self.vsm_img.image != 0 and self.rg_res_vsm_img >= 0:
            self.render_graph.sync_resource_image_layout(self.rg_res_vsm_img, self.vsm_img.layout)
        return True

    def _rg_exec_sota_atmosphere(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        var on_side_q = self.side_cmd_base >= 0 and cmd_slot >= self.side_cmd_base
        var use_prof_pass = ctx.use_prof and not on_side_q
        if not on_side_q:
            _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "SotaAtmosphere", include_images=True)
        if ctx.run_sota_atmo:
            sota_atmo_record_luts(
                self.sota_atmo, self.vk, cmd_slot, self.pipe_layout, self.desc_set, use_prof_pass, ctx.next_q, ctx.q_limit, prof_pairs
            )
            sota_atmo_record_ibl(
                self.sota_atmo,
                self.vk,
                cmd_slot,
                self.pipe_layout,
                self.desc_set,
                self.ring_globals[ctx.cur_slot],
                self.buf_history,
                self.env_cube_img,
                use_prof_pass,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )
        return True

    def _rg_exec_froxel(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "Froxel", include_images=True)
        if ctx.run_froxel or ctx.run_rain:
            self._ensure_froxel_pipelines()
            var eff_frox_fr = 0 if (self.froxel_valid_frames == 0 or self.tsr_history_weight <= Float32(0.01)) else self.froxel_valid_frames
            record_froxel_volumetrics_pass(
                self.vk,
                cmd_slot,
                self.pipe_froxel_inject,
                self.pipe_froxel_prefix,
                self.pipe_layout,
                self.desc_set,
                ctx.frox_in,
                ctx.frox_out,
                ctx.frox_prefix,
                eff_frox_fr,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )
            self.froxel_valid_frames += 1
        else:
            self.froxel_valid_frames = 0
        return True

    def _rg_exec_rt_sun_shadow(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "RtSunShadow", include_images=True)
        if ctx.run_rt_sun_shadow:
            self._ensure_rt_shadow_pipelines()
            if self.pipe_rt_shadow_trace != 0 and self.pipe_rt_shadow_filter != 0:
                ctx.rt_sun_flt_off = record_rt_sun_shadow_pass(
                    self.vk,
                    cmd_slot,
                    self.pipe_rt_shadow_trace,
                    self.pipe_rt_shadow_filter,
                    self.pipe_layout,
                    self.desc_set,
                    self.render_w,
                    self.render_h,
                    ctx.max_pix,
                    self.push_scratch,
                    ctx.use_prof,
                    ctx.next_q,
                    ctx.q_limit,
                    prof_pairs,
                )
        return True

    def _rg_exec_cloud_shadow(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        var on_side_q = self.side_cmd_base >= 0 and cmd_slot >= self.side_cmd_base
        var use_prof_pass = ctx.use_prof and not on_side_q
        if not on_side_q:
            _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "CloudShadowMap", include_images=True)
        if ctx.want_cloud_shadow_live and self.pipe_cloud_shadow != 0:
            var cs_dim = max(8, self.cloud_shadow_dim)
            var cs_ext = max(Float32(16.0), self.cloud_shadow_extent_m)
            var q_cs = ctx.next_q
            if use_prof_pass and q_cs + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_cs, PIPELINE_TOP)
                ctx.next_q += 2
                prof_pairs.append((String("CloudShadowMap"), q_cs))
            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = UInt32(cs_dim)
            self.push_scratch[1] = UInt32(self.layout_cloud_shadow_off)
            self.push_scratch[2] = bitcast[DType.uint32](self.cam_pos.x - cs_ext * Float32(0.5))
            self.push_scratch[3] = bitcast[DType.uint32](self.cam_pos.z - cs_ext * Float32(0.5))
            self.push_scratch[4] = bitcast[DType.uint32](cs_ext)
            self.vk.dispatch_aaa(
                cmd_slot, self.pipe_cloud_shadow, self.pipe_layout, self.desc_set, self.push_scratch, (cs_dim + 7) // 8, (cs_dim + 7) // 8
            )
            self.vk.memory_barrier2(cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ))
            if use_prof_pass and q_cs + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_cs + 1, PIPELINE_BOTTOM)
            self.cloud_shadow_frames_executed += 1
        return True

    def _rg_exec_deferred_tile_clusters(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "DeferredTileClassifyAndClusters", include_images=True)
        # 1. Lumen Direct + Multi-Bounce Mesh Surface Cache update (1 direct bounce when DDGI WRC supplies bounce #010)
        var wrc_mode = self.sota_gi.mode
        if wrc_mode == SOTA_GI_MODE_LEGACY and (ctx.want_restir_gi_live or ctx.want_neural_nrc_live):
            wrc_mode = SOTA_GI_MODE_HYBRID
        var will_run_wrc = (
            ctx.use_rt_frame
            and self.sota_gi.uses_wrc(wrc_mode)
            and ctx.cur_slot < len(self.ring_wrc_ctrl_staging)
            and ctx.cur_slot < len(self.ring_surfcache)
            and self._ensure_wrc_probe_pipeline() != 0
        )
        if ctx.use_rt_frame and (self.enable_rt_gi or ctx.want_restir_gi_live or ctx.want_neural_nrc_live) and ctx.sc_inst_count > 0:
            _ = self._ensure_surfcache_pipeline()
            record_surface_cache_pass(
                self.vk,
                cmd_slot,
                self.pipe_surfcache,
                self.pipe_layout,
                self.desc_set,
                ctx.sc_inst_count,
                self.scratch_sc_tri_counts,
                self.gi_bounces,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
                wrc_active=will_run_wrc,
            )

        # 2. Flint v10/v14 Live DDGI World Radiance Cache (`SotaGiSettings` + `sota_gi_probe_update_shader`)
        if will_run_wrc:
            var prev_sc_slot = (ctx.cur_slot + len(self.ring_surfcache) - 1) % len(self.ring_surfcache)
            var did_wrc = record_wrc_probe_update_pass(
                self.vk,
                cmd_slot,
                self.sota_gi,
                wrc_mode,
                self.frame_index,
                self.cam_pos,
                self.cam_fwd,
                self.render_w,
                self.render_h,
                ctx.max_pix,
                ctx.n_inst,
                ctx.want_restir_di_live,
                self.ring_wrc_ctrl_staging[ctx.cur_slot],
                self.ring_surfcache[prev_sc_slot],
                self.ring_surfcache[ctx.cur_slot],
                self.pipe_sota_gi_wrc,
                self.pipe_layout,
                self.desc_set,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )
            if did_wrc:
                if ctx.sc_inst_count > 0 and self._ensure_surfcache_wrc_bounce_pipeline() != 0:
                    _ = record_surfcache_wrc_bounce_pass(
                        self.vk,
                        cmd_slot,
                        self.pipe_surfcache_wrc_bounce,
                        self.pipe_layout,
                        self.desc_set,
                        ctx.sc_inst_count,
                        self.scratch_sc_tri_counts,
                        self.push_scratch,
                    )
                self.sota_gi.end_frame(wrc_mode)

        # 3. Clustered light culling + local raster shadow maps
        if ctx.n_cl_lights > 0 and not self.furnace_white_dome:
            _ = self._ensure_cluster_cull_pipeline()
            var q_cl = ctx.next_q
            if ctx.use_prof and q_cl + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_cl, PIPELINE_TOP)
                ctx.next_q += 2
                prof_pairs.append((String("ClusterLightCull"), q_cl))
            zero_push_scratch(self.push_scratch)
            self.vk.dispatch_aaa(
                cmd_slot, self.pipe_cluster_cull, self.pipe_layout, self.desc_set, self.push_scratch, 1, 1, AAA_CLUSTER_Z
            )
            if ctx.use_prof and q_cl + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_cl + 1, PIPELINE_BOTTOM)
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
            )
            self.raster_fallbacks.record_local_shadows(self.vk, cmd_slot, self.pipe_layout, self.desc_set, self.ring_clusters[ctx.cur_slot])

        # 4. Tile material classification (`record_tile_classify_pass`, honoring pane viewport override)
        var sh_w = ctx.eff_w if ctx.eff_w > 0 else self.render_w
        var sh_h = ctx.eff_h if ctx.eff_h > 0 else self.render_h
        var tile_base = tile_classify_word_offset(ctx.max_pix)
        var tiles_x_sh = (sh_w + 7) // 8
        var tiles_y_sh = (sh_h + 7) // 8
        var num_tiles_sh = max(1, tiles_x_sh * tiles_y_sh)
        record_tile_classify_pass(
            self.vk,
            cmd_slot,
            self.pipe_tile_classify,
            self.pipe_layout,
            self.desc_set,
            self.buf_post_scratch,
            self.buf_ldr_readback,
            self.readback_extra,
            ctx.rb_slot,
            ctx.do_readback,
            sh_w,
            sh_h,
            len(self.materials),
            tile_base,
            tiles_x_sh,
            tiles_y_sh,
            num_tiles_sh,
            self.push_scratch,
        )
        return True

    def _rg_exec_deferred_shade(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        # Full Deferred VisBuffer Multi-Lobe + VSM + Ray-Query Shading
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "DeferredShade", include_images=True)
        if self.camera_feeds:
            self._render_camera_feeds(cmd_slot, ctx.use_rt_frame)
        var sh_w = ctx.eff_w if ctx.eff_w > 0 else self.render_w
        var sh_h = ctx.eff_h if ctx.eff_h > 0 else self.render_h
        var tile_base = tile_classify_word_offset(ctx.max_pix)
        var tiles_x_sh = (sh_w + 7) // 8
        var tiles_y_sh = (sh_h + 7) // 8
        var num_tiles_sh = max(1, tiles_x_sh * tiles_y_sh)
        var q_sh = ctx.next_q
        if ctx.use_prof and q_sh + 1 < ctx.q_limit:
            self.vk.write_timestamp(cmd_slot, q_sh, PIPELINE_TOP)
            ctx.next_q += 2
            prof_pairs.append((String("DeferredMultiLobeRtShade"), q_sh))

        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(sh_w)
        self.push_scratch[1] = UInt32(sh_h)
        self.push_scratch[2] = UInt32(max(1, self.gi_rays_per_pixel))
        self.push_scratch[3] = UInt32(1) if ctx.run_svgf else UInt32(0)
        self.push_scratch[4] = UInt32(1) if ctx.run_spec_reblur else UInt32(0)
        self.push_scratch[5] = UInt32(ctx.spec_in_off)
        self.push_scratch[6] = UInt32(ctx.rt_sun_flt_off)
        self.push_scratch[8] = UInt32(len(self.materials))
        for cls_i in range(AAA_SHADE_CLASS_COUNT):
            if self._has_material_class(cls_i):
                if cls_i == AAA_SHADE_CLASS_CUSTOM:
                    self.push_scratch[7] = UInt32(tile_base + AAA_SHADE_CLASS_COUNT * 4 + cls_i * num_tiles_sh)
                    for sh_id in range(len(self.surface_shaders)):
                        var c_pipe = self.surface_shaders[sh_id].pipe
                        if c_pipe != 0:
                            self.push_scratch[9] = UInt32(sh_id)
                            self.vk.dispatch_indirect_aaa(
                                cmd_slot, c_pipe, self.pipe_layout, self.desc_set, self.push_scratch, self.buf_post_scratch, (tile_base + cls_i * 4) * 4
                            )
                else:
                    var use_pk_shade = (
                        ctx.use_packed_visbuffer
                        and ((not self.unpacked_gpu_synced) or self.last_flvm_instances_emitted > 0)
                        and ctx.cur_slot < len(self.desc_sets_packed)
                        and (
                            cls_i == AAA_SHADE_CLASS_STANDARD_PBR
                            or cls_i == AAA_SHADE_CLASS_FOLIAGE_SSS
                            or cls_i == AAA_SHADE_CLASS_COMPLEX
                        )
                    )
                    var c_pipe = (
                        self._ensure_shade_class_pipeline_packed(cls_i)
                        if use_pk_shade
                        else self._ensure_shade_class_pipeline(cls_i)
                    )
                    var c_ds = self.desc_sets_packed[ctx.cur_slot] if use_pk_shade else self.desc_set
                    if c_pipe != 0:
                        self.push_scratch[7] = UInt32(tile_base + AAA_SHADE_CLASS_COUNT * 4 + cls_i * num_tiles_sh)
                        self.push_scratch[9] = UInt32(0)
                        self.push_scratch[10] = UInt32(self.flvm_page_words) if use_pk_shade else UInt32(0)
                        self.vk.dispatch_indirect_aaa(
                            cmd_slot, c_pipe, self.pipe_layout, c_ds, self.push_scratch, self.buf_post_scratch, (tile_base + cls_i * 4) * 4
                        )
        if ctx.use_prof and q_sh + 1 < ctx.q_limit:
            self.vk.write_timestamp(cmd_slot, q_sh + 1, PIPELINE_BOTTOM)
        return True

    def _rg_exec_sdf_gi_surfcache(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "SdfGiAndSurfaceCacheUpdate", include_images=True)

        # 5. Flint v13 #015: 3-frame shadowed parallax + LOD dissolve impostor normal/AO resolve
        if ctx.want_impostor_draw and self._ensure_impostor_resolve_normal_ao_pipeline() != 0:
            var imp_w = ctx.eff_w if ctx.eff_w > 0 else self.render_w
            var imp_h = ctx.eff_h if ctx.eff_h > 0 else self.render_h
            for imp in self.frame_impostor_draws:
                if imp.normal_slot >= 0 or imp.tex_slot >= 0 or imp.depth_slot >= 0:
                    zero_push_scratch(self.push_scratch)
                    self.push_scratch[0] = UInt32(imp_w)
                    self.push_scratch[1] = UInt32(imp_h)
                    self.push_scratch[2] = UInt32(imp.grid_n)
                    self.push_scratch[3] = UInt32(imp.tex_slot) if imp.tex_slot >= 0 else UInt32(0xFFFF)
                    self.push_scratch[4] = UInt32(imp.normal_slot) if imp.normal_slot >= 0 else UInt32(0xFFFF)
                    self.push_scratch[5] = UInt32(imp.meshlet_id_base)
                    self.push_scratch[6] = bitcast[DType.uint32](Float32(0.65))
                    self.push_scratch[7] = bitcast[DType.uint32](imp.radius)
                    self.push_scratch[8] = UInt32(imp.first_instance_id)
                    self.push_scratch[9] = UInt32(imp.instance_count)
                    self.push_scratch[10] = UInt32(imp.depth_slot) if imp.depth_slot >= 0 else UInt32(0xFFFF)
                    self.push_scratch[11] = bitcast[DType.uint32](imp.parallax_scale)
                    self.push_scratch[12] = bitcast[DType.uint32](imp.lod_start)
                    self.push_scratch[13] = bitcast[DType.uint32](imp.lod_end)
                    self.push_scratch[14] = UInt32(1) if ctx.run_svgf else UInt32(0)
                    self.vk.dispatch_aaa(
                        cmd_slot,
                        self.pipe_impostor_resolve_normal_ao,
                        self.pipe_layout,
                        self.desc_set,
                        self.push_scratch,
                        (imp_w + 7) // 8,
                        (imp_h + 7) // 8,
                    )
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
            )

        # 6. Flint v10 Live Non-RT `SdfGiVolume` (`FLSD`) 5-Cone AO + 1-Bounce GI Pass
        if (not ctx.use_rt_frame) and self.sdf_gi_vol_enabled and len(self.sdf_gi_vol_words) > 0 and not self.furnace_white_dome:
            if self.layout_sdf_gi_vol < 0:
                _ = self._build_buffer_layouts(ctx.max_pix, ctx.need_bet_f_hist, self.enable_path_tracer)
            var need_hb = self.history_layout.total_bytes()
            if self.layout_sdf_gi_vol >= 0 and self.buf_history.size < need_hb:
                _ = self._grow_storage_buffer(need_hb, BIND_AAA_HISTORY, 0, False, True)
            if self.layout_sdf_gi_vol >= 0 and self.buf_history.size >= (self.layout_sdf_gi_vol + len(self.sdf_gi_vol_words)) * 4:
                if self.sdf_gi_vol_dirty:
                    var sl_sdf = self.staging_ring.stage_bytes(
                        self.vk, ctx.cur_slot, Int(self.sdf_gi_vol_words.unsafe_ptr()), len(self.sdf_gi_vol_words) * 4
                    )
                    if sl_sdf.size > 0:
                        self.staging_ring.record_copy(self.vk, cmd_slot, ctx.cur_slot, sl_sdf, self.buf_history, self.layout_sdf_gi_vol * 4)
                        self.vk.memory_barrier2(
                            cmd_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
                        )
                        self.sdf_gi_vol_dirty = False
                if self._ensure_sdf_gi_cone_pipeline() != 0:
                    _ = record_sdf_gi_volume_cone_pass(
                        self.vk,
                        cmd_slot,
                        self.pipe_sdf_gi_cone,
                        self.pipe_layout,
                        self.desc_set,
                        self.render_w,
                        self.render_h,
                        self.layout_sdf_gi_vol,
                        self.sdf_gi_ao_weight,
                        self.sdf_gi_bounce_weight,
                        ctx.run_svgf,
                        self.push_scratch,
                        ctx.use_prof,
                        ctx.next_q,
                        ctx.q_limit,
                        prof_pairs,
                    )

        # 7. Opt-in 2DGS surfels + hoisted UI staging (ahead of optional 2-submit NRC split)
        if ctx.want_2dgs_live:
            var q_2dgs = ctx.next_q
            if ctx.use_prof and q_2dgs + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_2dgs, PIPELINE_TOP)
                ctx.next_q += 2
                prof_pairs.append((String("Surfel2DgsRelight"), q_2dgs))
            self._record_2dgs_surfels_pass(cmd_slot, ctx.cur_slot)
            if ctx.use_prof and q_2dgs + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_2dgs + 1, PIPELINE_BOTTOM)

        ctx.prims_word_offset = self.ui_prims_word_offset(ctx.cur_slot)
        ctx.prim_cnt = record_ui_stage_and_upload(
            self.vk,
            self.staging_ring,
            ctx.cur_slot,
            self.ui_font,
            self.ui_font_atlas_slot,
            self.bindless_images,
            self.ui_draw_list,
            self.buf_post_scratch,
            ctx.prims_word_offset,
            cmd_slot=cmd_slot,
        )
        return True

    def _rg_exec_restir_di(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "ReSTIR_DI_SpatioTemporal", include_images=True)
        if ctx.want_restir_di_live:
            var di_did = record_restir_di_passes(
                self.vk,
                cmd_slot,
                ctx.r_flags,
                self.pipe_restir_di_init,
                self.pipe_restir_di_temporal,
                self.pipe_restir_di_spatial,
                self.pipe_layout,
                self.desc_set,
                self.render_w,
                self.render_h,
                ctx.max_pix,
                self.frame_index,
                ctx.camera_cut,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
                ping_off=self.layout_restir_di_ping,
                pong_off=self.layout_restir_di_pong,
                shade_mode=2 if ctx.run_svgf else 1,
            )
            if di_did:
                self.restir_di_frames_executed += 1
        return True

    def _rg_exec_restir_gi_export(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "ReSTIR_GI_And_NRC_Export", include_images=True)
        if (ctx.want_restir_gi_live or ctx.want_neural_nrc_live) and ctx.cur_slot < len(self.nrc_desc_sets):
            var nrc_ds = self.nrc_desc_sets[ctx.cur_slot]
            ctx.did_gi_ex = record_restir_gi_sample_nrc_export_pass(
                self.vk,
                cmd_slot,
                ctx.r_flags,
                self.pipe_restir_gi_sample,
                self.pipe_layout,
                nrc_ds,
                self.render_w,
                self.render_h,
                ctx.max_pix,
                self.frame_index,
                ctx.camera_cut,
                0,
                0,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
                ping_off=self.layout_restir_gi_ping,
                pong_off=self.layout_restir_gi_pong,
            )
        return True

    def _rg_exec_max_tc_nrc(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        """Executes MAX Tensor-Core NRC zero-copy online training & inference on the `RG_QUEUE_MAX_COMPUTE`
        timeline step already flushed & signaled by `render_frame()`'s `RgCommandBatch` loop (#002)."""
        _ = pass_id
        _ = cmd_slot
        if (
            ctx.did_gi_ex
            and ctx.want_neural_nrc_live
            and self.nrc_timeline
            and self.nrc_queries_buf
            and self.nrc_train_buf
            and self.nrc_radiance_buf
            and self.nrc_cache
            and ctx.nrc_vk_done_val > 0
        ):
            var n_pix_nrc = self.render_w * self.render_h
            var n_tr_nrc = max(1, (n_pix_nrc + 49) // 50)
            var ok_nrc: Bool
            try:
                ok_nrc = self.nrc_cache.value().execute_frame_zero_copy(
                    self.nrc_timeline.value(),
                    ctx.nrc_vk_done_val,
                    ctx.nrc_max_done_val,
                    self.nrc_queries_buf.value(),
                    n_pix_nrc,
                    self.nrc_radiance_buf.value(),
                    self.nrc_train_buf.value(),
                    n_tr_nrc,
                    lr=self.nrc_train_lr,
                    train_iters=self.nrc_train_iters,
                )
            except:
                ok_nrc = False
            ctx.nrc_wait_sem = self.nrc_timeline.value().vk_semaphore
            ctx.nrc_wait_val = ctx.nrc_max_done_val if ok_nrc else ctx.nrc_vk_done_val
            if ok_nrc:
                self.nrc_frames_executed += 1
        return True

    def _rg_exec_restir_gi_nrc_merge(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "ReSTIR_GI_NRC_Merge", include_images=True)
        if ctx.did_gi_ex and ctx.cur_slot < len(self.nrc_desc_sets):
            var nrc_ds = self.nrc_desc_sets[ctx.cur_slot]
            var did_mg = record_restir_gi_nrc_merge_pass(
                self.vk,
                cmd_slot,
                ctx.r_flags,
                self.pipe_restir_gi_merge,
                self.pipe_layout,
                nrc_ds,
                self.render_w,
                self.render_h,
                ctx.max_pix,
                self.frame_index,
                ctx.camera_cut,
                0,
                self.nrc_blend,
                ctx.run_svgf,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
                ping_off=self.layout_restir_gi_ping,
                pong_off=self.layout_restir_gi_pong,
            )
            if did_mg:
                self.restir_gi_frames_executed += 1
        return True

    def _rg_exec_svgf_denoise(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "SvgfAndReblur", include_images=True)
        # Live ShaderDsl(ir_only=True) reduced-res `SOTA_GI_MODE_PATH` resolve + bilateral tent-upsample (#010)
        var eff_gi_scale = self.sota_gi.effective_resolve_scale(self.sota_gi.mode)
        self.sota_gi.cur_scale = eff_gi_scale
        var gi_bayer = sota_gi_bayer_offset(eff_gi_scale, self.frame_index)
        self.sota_gi.cur_jx = gi_bayer[0]
        self.sota_gi.cur_jy = gi_bayer[1]
        if (
            ctx.run_svgf
            and self.sota_gi.mode == SOTA_GI_MODE_PATH
            and eff_gi_scale > 1
            and not self.furnace_white_dome
            and self.layout_sota_gi_lowres > 0
        ):
            self._ensure_sota_gi_path_lowres_pipelines()
            var did_lowres = record_sota_gi_path_lowres_passes(
                self.vk,
                cmd_slot,
                self.pipe_sota_gi_path_resolve,
                self.pipe_sota_gi_path_upsample,
                self.pipe_layout,
                self.desc_set,
                self.render_w,
                self.render_h,
                eff_gi_scale,
                gi_bayer[0],
                gi_bayer[1],
                self.layout_sota_gi_lowres,
                self.frame_index,
                Float32(32.0),
                Float32(0.45),
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )
            if did_lowres:
                self.sota_gi_lowres_frames_executed += 1
        if ctx.run_svgf:
            self._ensure_svgf_pipelines()
            var has_tsr_jitter = abs(ctx.jx_clip) > Float32(1.0e-7) or abs(ctx.jy_clip) > Float32(1.0e-7)
            self.svgf_jitter_depth = self.sota_gi.svgf_jitter_tol and has_tsr_jitter
            var svgf_hist_cap = self.sota_gi.svgf_history_cap(self.sota_gi.mode, light_changed=ctx.light_changed)
            self.last_svgf_history_cap = svgf_hist_cap
            var svgf_scratch_off = self.layout_svgf_atrous_scratch if self.sota_gi.svgf_history_fix else 0
            record_svgf_denoise_pass(
                self.vk,
                cmd_slot,
                self.pipe_svgf_reproject,
                self.pipe_svgf_atrous,
                self.pipe_layout,
                self.desc_set,
                self.render_w,
                self.render_h,
                ctx.max_pix,
                self.frame_index,
                ctx.camera_cut,
                self.svgf_jitter_depth,
                self.svgf_passes,
                self.svgf_sigma_luma,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
                svgf_atrous_scratch=svgf_scratch_off,
                svgf_history_cap=svgf_hist_cap,
            )
        # Flint v15 #011: Render forward foliage POST-SVGF so crisp foliage normals/edges aren't smeared by GI a-trous!
        if self.foliage_blade_count > 0 and not self.furnace_white_dome:
            self._record_foliage_field_pass(
                cmd_slot, ctx.eff_time, ctx.jx_clip, ctx.jy_clip, ctx.use_prof, ctx.next_q, ctx.q_limit, prof_pairs
            )
        if not ctx.run_spec_reblur:
            self.spec_reblur_valid_frames = 0
        return True

    def _rg_exec_spec_reblur(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "SpecReblur", include_images=True)
        if ctx.run_spec_reblur:
            self._ensure_spec_reblur_pipelines()
            var eff_rb_frame = 0 if self.tsr_history_weight <= Float32(0.01) else self.spec_reblur_valid_frames
            record_spec_reblur_pass(
                self.vk,
                cmd_slot,
                self.pipe_spec_reblur_temp,
                self.pipe_spec_reblur_atrous,
                self.pipe_layout,
                self.desc_set,
                self.render_w,
                self.render_h,
                ctx.max_pix,
                self.frame_index,
                ctx.spec_in_off,
                eff_rb_frame,
                self.spec_reblur_passes,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
                prev_render_w=self.spec_reblur_prev_w,
                prev_render_h=self.spec_reblur_prev_h,
            )
            self.spec_reblur_prev_w = self.render_w
            self.spec_reblur_prev_h = self.render_h
            self.spec_reblur_valid_frames += 1
        return True

    def _rg_exec_kbuffer_oit_glass_water(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        if not self.furnace_white_dome:
            self.raster_fallbacks.record_gtao_ssr(
                self.vk, cmd_slot, self.pipe_layout, self.desc_set, self.buf_history, ctx.max_pix, self.render_w, self.render_h, self.vk.has_ray_query
            )
        if (ctx.n_cel > 0 or ctx.n_vfx > 0) and self._ensure_npr_cel_pipeline() != 0:
            record_npr_cel_pass(
                self.vk,
                cmd_slot,
                self.pipe_npr_cel_shade,
                self.pipe_layout,
                self.desc_set,
                self.render_w,
                self.render_h,
                ctx.rt_sun_flt_off,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )
        if ctx.run_water or ctx.run_rain:
            _ = self._ensure_oit_vol_pipeline()
            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = UInt32(self.render_w)
            self.push_scratch[1] = UInt32(self.render_h)
            self.vk.dispatch_aaa(
                cmd_slot, self.pipe_oit_vol, self.pipe_layout, self.desc_set, self.push_scratch, (self.render_w + 7) // 8, (self.render_h + 7) // 8
            )
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
            )
        if ctx.run_water and ctx.want_fft_ocean_live:
            var q_fft = ctx.next_q
            if ctx.use_prof and q_fft + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_fft, PIPELINE_TOP)
                ctx.next_q += 2
                prof_pairs.append((String("FftOcean2Cascade"), q_fft))
            if not self.fft_ocean_h0_uploaded:
                self._upload_fft_ocean_h0(cmd_slot, ctx.cur_slot)
            var n_fft = max(16, self.fft_ocean_n)
            self._record_fft_ocean_cascade(
                cmd_slot, n_fft, self.layout_fft_c0_h0, self.layout_fft_c0_surf, self.fft_ocean_cfg.cascade0_length_m,
                self.fft_ocean_cfg.choppiness, self.fft_ocean_cfg.foam_jacobian_thresh, ctx.eff_time,
            )
            self._record_fft_ocean_cascade(
                cmd_slot, n_fft, self.layout_fft_c1_h0, self.layout_fft_c1_surf, self.fft_ocean_cfg.cascade1_length_m,
                self.fft_ocean_cfg.choppiness * Float32(0.8), self.fft_ocean_cfg.foam_jacobian_thresh, ctx.eff_time,
            )
            if ctx.use_prof and q_fft + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_fft + 1, PIPELINE_BOTTOM)
            self.fft_ocean_frames_executed += 1

        # Optical RT Spectral Caustics run BEFORE Water Refraction (#011) so `record_water_refract_pass`
        # sees fresh refracted riverbed caustics in `buf_hdr_out`!
        if ctx.want_caustics_rt_live:
            var q_cau = ctx.next_q
            if ctx.use_prof and q_cau + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_cau, PIPELINE_TOP)
                ctx.next_q += 2
                prof_pairs.append((String("CausticsRtSpectral"), q_cau))
            self._record_caustics_rt_pass(cmd_slot, ctx.eff_time)
            if ctx.use_prof and q_cau + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_cau + 1, PIPELINE_BOTTOM)
            self.vk.memory_barrier2(
                cmd_slot,
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_WRITE),
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
            )

        # Flint v12 Single-Path Unified Water: sloped plane, underwater Beer-Lambert + Snell's window,
        # HZB fallback refraction/SSR, FFT ocean, shallow-water grid & RT reflections in one shader!
        if ctx.run_water:
            var sn = self.water_volume.plane_normal
            var sn_y = max(Float32(0.1), sn.y)
            var slope_x = -sn.x / sn_y
            var slope_z = -sn.z / sn_y
            _ = self._ensure_water_refract_pipeline()
            record_water_refract_pass(
                self.vk,
                cmd_slot,
                self.pipe_water_refract,
                self.pipe_layout,
                self.desc_set,
                self.buf_hdr_out,
                self.buf_post_scratch,
                self.render_w,
                self.render_h,
                ctx.use_rt_frame,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
                slope_x=slope_x,
                slope_z=slope_z,
                absorb_scale=Float32(1.0),
                scatter_rgb=self.water_volume.scatter_rgb,
            )

        # Flint v15 #011: Order Glass refraction POST-Water so refractive panes see rendered water surfaces!
        if ctx.frame_has_glass and not self.furnace_white_dome:
            if ctx.use_rt_frame and self._ensure_glass_refract_pipeline() != 0:
                record_rt_glass_pass(
                    self.vk,
                    cmd_slot,
                    self.pipe_glass_refract,
                    self.pipe_layout,
                    self.desc_set,
                    self.render_w,
                    self.render_h,
                    self.push_scratch,
                    ctx.use_prof,
                    ctx.next_q,
                    ctx.q_limit,
                    prof_pairs,
                )
            elif self._ensure_glass_hzb_ssr_pipeline() != 0:
                record_glass_hzb_ssr_pass(
                    self.vk,
                    cmd_slot,
                    self.pipe_glass_hzb_ssr,
                    self.pipe_layout,
                    self.desc_set,
                    self.buf_hdr_out,
                    self.buf_post_scratch,
                    self.render_w,
                    self.render_h,
                    Float32(24.0),
                    self.push_scratch,
                )

        if ctx.want_weather_surface_live:
            var q_wth = ctx.next_q
            if ctx.use_prof and q_wth + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_wth, PIPELINE_TOP)
                ctx.next_q += 2
                prof_pairs.append((String("WeatherSurfaceClipmap"), q_wth))
            self._record_weather_surface_pass(cmd_slot)
            if ctx.use_prof and q_wth + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_wth + 1, PIPELINE_BOTTOM)

        if len(self.raster_fallbacks.frame_blend_draws) > 0:
            self.raster_fallbacks.record_blend(
                self.vk, cmd_slot, self.pipe_layout, self.desc_set, self.depth_img, self.buf_history, ctx.max_pix, ctx.eff_w if ctx.eff_w > 0 else self.render_w, ctx.eff_h if ctx.eff_h > 0 else self.render_h
            )
        if self._has_surface_shader_aux_pipes(False, True):
            self._draw_surface_shader_forward_alpha_pass(
                cmd_slot, ctx.max_pix, ctx.eff_time, ctx.eff_w if ctx.eff_w > 0 else self.render_w, ctx.eff_h if ctx.eff_h > 0 else self.render_h
            )

        if ctx.run_sota_atmo:
            sota_atmo_record_clouds(
                self.sota_atmo, self.vk, cmd_slot, self.pipe_layout, self.desc_set, self.render_w, self.render_h, ctx.use_prof, ctx.next_q, ctx.q_limit, prof_pairs
            )
            sota_atmo_record_apply(
                self.sota_atmo, self.vk, cmd_slot, self.pipe_layout, self.desc_set, self.render_w, self.render_h, ctx.use_prof, ctx.next_q, ctx.q_limit, prof_pairs
            )

        if ctx.run_froxel or ctx.run_rain:
            self._ensure_froxel_pipelines()
            record_froxel_march_pass(
                self.vk,
                cmd_slot,
                self.pipe_froxel_march,
                self.pipe_layout,
                self.desc_set,
                self.render_w,
                self.render_h,
                ctx.frox_prefix,
                ctx.frox_out,
                ctx.run_rain,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )

        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "OitAndParticles", include_images=True)
        if len(self.frame_plumes) > 0 or not (ctx.run_water or ctx.run_rain):
            _ = self._ensure_oit_vol_pipeline()
            record_oit_volumetrics_pass(
                self.vk,
                cmd_slot,
                self.pipe_oit_vol,
                self.pipe_layout,
                self.desc_set,
                self.ring_oit_staging[ctx.cur_slot],
                self.buf_oit_nodes,
                ctx.oit_plume_copy_bytes,
                self.render_w,
                self.render_h,
                len(self.frame_plumes),
                ctx.run_water or ctx.run_rain,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )

        if len(self.frame_translucent_tris) > 0 and not self.furnace_white_dome and self._ensure_kbuf_tri_pipelines():
            if self.layout_kbuf_oit == 0:
                _ = self._build_buffer_layouts(ctx.max_pix, ctx.need_bet_f_hist, self.enable_path_tracer)
            var need_ps_bytes = self.post_scratch_layout.total_bytes()
            if self.layout_kbuf_oit > 0 and self.buf_post_scratch.size < need_ps_bytes:
                var nb_ps = self.vk.create_buffer_device_local(need_ps_bytes)
                if nb_ps.vk_buffer != 0:
                    self.vk.destroy_buffer(self.buf_post_scratch)
                    self.buf_post_scratch = nb_ps^
                    for s_i in range(len(self.desc_sets)):
                        self.vk.write_descriptor(self.desc_sets[s_i], BIND_AAA_POST_SCRATCH, self.buf_post_scratch)
                    for s_i in range(len(self.desc_sets_packed)):
                        self.vk.write_descriptor(self.desc_sets_packed[s_i], BIND_AAA_POST_SCRATCH, self.buf_post_scratch)
                    if len(self.tsr4_desc_sets) >= 3:
                        for s_i in range(3):
                            self.vk.write_descriptor(self.tsr4_desc_sets[s_i], BIND_TSR4_POST, self.buf_post_scratch)
            if self.layout_kbuf_oit > 0 and self.buf_post_scratch.size >= need_ps_bytes:
                var n_tris = min(256, len(self.frame_translucent_tris))
                var tri_words = List[UInt32](capacity=n_tris * AAA_TRANSLUCENT_TRI_WORDS)
                for ti in range(n_tris):
                    self.frame_translucent_tris[ti].append_words(tri_words)
                var t_bytes = len(tri_words) * 4
                var sl_tri = self.staging_ring.stage_bytes(self.vk, ctx.cur_slot, Int(tri_words.unsafe_ptr()), t_bytes)
                _ = len(tri_words)
                if sl_tri.size > 0:
                    self.staging_ring.record_copy(self.vk, cmd_slot, ctx.cur_slot, sl_tri, self.buf_oit_nodes, 0)
                    self.vk.memory_barrier2(
                        cmd_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
                    )
                    zero_push_scratch(self.push_scratch)
                    self.push_scratch[0] = UInt32(self.render_w)
                    self.push_scratch[1] = UInt32(self.render_h)
                    self.push_scratch[2] = UInt32(n_tris)
                    self.push_scratch[3] = UInt32(0)
                    self.push_scratch[4] = UInt32(self.layout_kbuf_oit)
                    self.vk.dispatch_aaa(
                        cmd_slot, self.pipe_kbuf_tri_raster, self.pipe_layout, self.desc_set, self.push_scratch, (self.render_w + 15) // 16, (self.render_h + 15) // 16
                    )
                    self.vk.memory_barrier2(
                        cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
                    )
                    zero_push_scratch(self.push_scratch)
                    self.push_scratch[0] = UInt32(self.render_w)
                    self.push_scratch[1] = UInt32(self.render_h)
                    self.push_scratch[2] = UInt32(self.layout_kbuf_oit)
                    self.vk.dispatch_aaa(
                        cmd_slot, self.pipe_kbuf_tri_resolve, self.pipe_layout, self.desc_set, self.push_scratch, (self.render_w + 7) // 8, (self.render_h + 7) // 8
                    )
                    self.vk.memory_barrier2(
                        cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
                    )

        return True

    def _rg_exec_gpu_particles_vfx(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "GpuParticlesAndVfxComposite", include_images=True)
        # 64K GPU Compute Particles + GPU Per-Tile Depth Radix Sort + Real Indirect Ribbon/Mesh Graphics Draws!
        if self.particles_ever_active and not self.furnace_white_dome:
            self._ensure_particle_pipelines()
            record_gpu_particles_pass(
                self.vk,
                cmd_slot,
                self.pipe_particle_clear,
                self.pipe_particle_sim,
                self.pipe_particle_comp,
                self.pipe_layout,
                self.desc_set,
                self.ring_oit_staging[ctx.cur_slot],
                self.buf_oit_nodes,
                self.render_w,
                self.render_h,
                ctx.max_pix,
                self.particle_dt_sec,
                ctx.frox_prefix,
                ctx.run_froxel or ctx.run_rain,
                self.frame_particle_emitters,
                self.particle_ring_cursor,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
                self.frame_vfx_ribbon_strips,
                self.frame_vfx_mesh_particles,
                self.frame_vfx_sub_emitter_ring,
                pipe_ribbon_build=self.pipe_particle_ribbon_build,
                pipe_mesh_sim=self.pipe_particle_mesh_sim,
                pipe_flipbook_comp=self.pipe_particle_flipbook,
                cam_pos=self.cam_pos,
                buf_post_scratch=self.buf_post_scratch,
                pipe_tile_depth_sort=self.pipe_particle_tile_depth_sort,
                mesh_particle_index_count=24,
            )
            # Flint v10: Real indirect Vulkan graphics pipelines (`vk.draw_indirect` ribbons & `vk.draw_indexed_indirect` mesh shards)
            var has_ind_ribbons = len(self.frame_vfx_ribbon_strips) > 0 and self.pipe_vfx_ribbon_indirect_gfx != 0
            var has_ind_meshes = (
                len(self.frame_vfx_mesh_particles) > 0
                and self.pipe_vfx_mesh_indirect_gfx != 0
                and self.buf_vfx_mesh_indices.vk_buffer != 0
            )
            if (has_ind_ribbons or has_ind_meshes) and self.depth_img.view != 0:
                self.vk.memory_barrier2(
                    cmd_slot,
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_WRITE),
                    PIPELINE_DRAW_INDIRECT | PIPELINE_VERTEX_SHADER | PIPELINE_FRAGMENT_SHADER,
                    Int(ACCESS_INDIRECT_READ | ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
                )
                self.vk.transition_image(
                    cmd_slot,
                    self.depth_img,
                    LAYOUT_DEPTH_ATTACHMENT,
                    PIPELINE_COMPUTE,
                    ACCESS_SHADER_READ,
                    PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
                    ACCESS_DEPTH_ATTACHMENT_READ,
                )
                self.vk.begin_rendering(
                    cmd_slot, 0, 0, self.render_w, self.render_h, False, 0, False, 0, 0, True, self.depth_img.view, False, 0.0
                )
                self.vk.set_viewport_and_scissor(cmd_slot, 0, 0, self.render_w, self.render_h, flip_y=True)
                if has_ind_ribbons:
                    zero_push_scratch(self.push_scratch)
                    self.push_scratch[0] = UInt32(AAA_VFX_RIBBON_VERTS_WORD)
                    self.push_scratch[1] = UInt32(self.render_w)
                    self.push_scratch[2] = UInt32(self.render_h)
                    self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_vfx_ribbon_indirect_gfx, self.pipe_layout, self.desc_set, self.push_scratch)
                    self.vk.draw_indirect(cmd_slot, self.buf_post_scratch, AAA_VFX_RIBBON_IND_WORD * 4, 1, stride=16)
                if has_ind_meshes:
                    var num_t = gpu_particles_tile_count(self.render_w, self.render_h)
                    var mesh_inst_off = gpu_particles_mesh_insts_word_offset(ctx.max_pix, num_t)
                    zero_push_scratch(self.push_scratch)
                    self.push_scratch[0] = UInt32(mesh_inst_off)
                    self.push_scratch[1] = UInt32(self.render_w)
                    self.push_scratch[2] = UInt32(self.render_h)
                    self.push_scratch[3] = bitcast[DType.uint32](self.frame_vfx_mesh_particles[0].scale_start)
                    self.vk.bind_graphics_pipeline(cmd_slot, self.pipe_vfx_mesh_indirect_gfx, self.pipe_layout, self.desc_set, self.push_scratch)
                    self.vk.bind_index_buffer(cmd_slot, self.buf_vfx_mesh_indices, 0, INDEX_TYPE_UINT32)
                    self.vk.draw_indexed_indirect(cmd_slot, self.buf_post_scratch, AAA_VFX_MESH_IND_WORD * 4, 1, stride=20)
                self.vk.end_rendering(cmd_slot)
                self.vk.transition_image(
                    cmd_slot,
                    self.depth_img,
                    LAYOUT_SHADER_READ_ONLY,
                    PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS,
                    ACCESS_DEPTH_ATTACHMENT_READ,
                    PIPELINE_COMPUTE,
                    ACCESS_SHADER_READ,
                )
                self.vk.memory_barrier2(
                    cmd_slot,
                    PIPELINE_FRAGMENT_SHADER,
                    Int(ACCESS_SHADER_WRITE),
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
                )
        return True

    def _rg_exec_3dgs(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "Gaussian3DGS", include_images=True)
        if ctx.run_3dgs:
            var q_3dgs = ctx.next_q
            if ctx.use_prof and q_3dgs + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_3dgs, PIPELINE_TOP)
                ctx.next_q += 2
                prof_pairs.append((String("Gaussian3DGS"), q_3dgs))
            self._record_3dgs_pass(cmd_slot, ctx.cur_slot)
            if ctx.use_prof and q_3dgs + 1 < ctx.q_limit:
                self.vk.write_timestamp(cmd_slot, q_3dgs + 1, PIPELINE_BOTTOM)
        return True

    def _rg_exec_tsr4_pack(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        """Flint v14 split render-graph pack pass (`FlintTsrV4PackInputs`, #002 & #007): runs pre-TSR
        stylized passes, records `sota_ml_up.record_capture`, and packs `tsr4_cur_img` + `tsr4_meta_img`
        using graph-emitted SSA barriers (zero manual `vk.transition_image` calls!)."""
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        if (
            (self.stylized_lookdev.flags & (STYLIZED_FX_OBJECT_ANCHORED_HATCH | STYLIZED_FX_CHROMATIC_SHADOW)) != STYLIZED_FX_NONE
            and not self.furnace_white_dome
        ):
            self._ensure_stylized_lookdev_pipelines()
            var did_pre_flook = record_stylized_pre_tsr_passes(
                self.vk,
                cmd_slot,
                self.pipe_stylized_object_hatch,
                self.pipe_layout,
                self.desc_set,
                self.buf_hdr_out,
                self.buf_post_scratch,
                self.render_w,
                self.render_h,
                self.stylized_lookdev,
                self.flook_profile,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )
            if did_pre_flook:
                self.flook_pre_tsr_frames_executed += 1

        var tsr_rw = ctx.eff_w if ctx.eff_w > 0 else self.render_w
        var tsr_rh = ctx.eff_h if ctx.eff_h > 0 else self.render_h
        var have_tsr4 = self._ensure_tsr4_resources()
        if have_tsr4:
            if self.rg_res_tsr4_cur >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_cur, self.tsr4_cur_img)
            if self.rg_res_tsr4_meta >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_meta, self.tsr4_meta_img)
            if self.rg_res_tsr4_hist_a >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_hist_a, self.tsr4_hist_a)
            if self.rg_res_tsr4_hist_b >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_hist_b, self.tsr4_hist_b)
            if self.rg_res_tsr4_lock_a >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_lock_a, self.tsr4_lock_a)
            if self.rg_res_tsr4_lock_b >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_lock_b, self.tsr4_lock_b)
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "FlintTsrV4PackInputs", include_images=True)
        if have_tsr4:
            self.sota_ml_up.record_capture(
                self.vk,
                cmd_slot,
                self.buf_hdr_out,
                ctx.max_pix,
                tsr_rw,
                tsr_rh,
                post_scratch=self.buf_post_scratch,
                vel_base_words=AAA_POST_BLOOM_BASE,
            )
            record_tsr_v4_pack_inputs_pass(
                self.vk, cmd_slot, self.pipe_tsr4_pack, self.tsr4_pipe_layout, self.tsr4_desc_sets[0], tsr_rw, tsr_rh, AAA_POST_BLOOM_BASE, self.push_scratch
            )
        return True

    def _rg_exec_tsr4_resolve(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        """Flint v14 graph-synchronized TSR v4 / ML-Upscale / FXAA resolve pass (#002 & #007):
        relies strictly on render-graph SSA barriers (zero manual `vk.transition_image` calls!)."""
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        var tsr_rw = ctx.eff_w if ctx.eff_w > 0 else self.render_w
        var tsr_rh = ctx.eff_h if ctx.eff_h > 0 else self.render_h
        var tsr_ow = ctx.eff_out_w if ctx.eff_out_w > 0 else self.output_w
        var tsr_oh = ctx.eff_out_h if ctx.eff_out_h > 0 else self.output_h
        var have_tsr4 = self._ensure_tsr4_resources()
        if have_tsr4:
            if self.rg_res_tsr4_cur >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_cur, self.tsr4_cur_img)
            if self.rg_res_tsr4_meta >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_meta, self.tsr4_meta_img)
            if self.rg_res_tsr4_hist_a >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_hist_a, self.tsr4_hist_a)
            if self.rg_res_tsr4_hist_b >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_hist_b, self.tsr4_hist_b)
            if self.rg_res_tsr4_lock_a >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_lock_a, self.tsr4_lock_a)
            if self.rg_res_tsr4_lock_b >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_lock_b, self.tsr4_lock_b)
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "TsrV4ImageResolve", include_images=True)
        if have_tsr4:
            var par = self.tsr4_parity & 1
            var use_fxaa_only = self.tsr_history_weight <= Float32(0.01) or self.furnace_white_dome
            if use_fxaa_only:
                record_fxaa_spatial_fallback_pass(
                    self.vk,
                    cmd_slot,
                    self.pipe_fxaa_fallback,
                    self.tsr4_pipe_layout,
                    self.tsr4_desc_sets[1 + par],
                    tsr_ow,
                    tsr_oh,
                    Float32(0.06),
                    Float32(0.0) if self.furnace_white_dome else Float32(0.75),
                    self.push_scratch,
                    ctx.use_prof,
                    ctx.next_q,
                    ctx.q_limit,
                    prof_pairs,
                    render_w=tsr_rw,
                    render_h=tsr_rh,
                )
                self.tsr4_history_valid = False
            else:
                var reset_tsr4 = ctx.camera_cut or not self.tsr4_history_valid or self.tsr_history_weight <= Float32(0.01) or self.furnace_white_dome
                var alpha_tsr4 = Float32(1.0) if reset_tsr4 else max(Float32(0.04), Float32(1.0) - self.tsr_history_weight)
                var rcas_val = Float32(0.0) if self.furnace_white_dome else max(Float32(0.0), min(Float32(1.0), self.tsr_sharpness))
                self.sota_ml_up.enabled = self.enable_ml_upscale or self.sota_ml_up.enabled
                var upscaling_now = tsr_rw < tsr_ow or tsr_rh < tsr_oh
                var use_ml_up = self.sota_ml_up.ready(self.vk, self.tsr4_pipe_layout, upscaling_now)
                var resolve_pipe = self.sota_ml_up.pipe if use_ml_up else self.pipe_tsr4_resolve
                record_tsr_v4_image_resolve_pass(
                    self.vk,
                    cmd_slot,
                    resolve_pipe,
                    self.tsr4_pipe_layout,
                    self.tsr4_desc_sets[1 + par],
                    tsr_rw,
                    tsr_rh,
                    tsr_ow,
                    tsr_oh,
                    reset_tsr4,
                    alpha_tsr4,
                    Float32(0.05),
                    ctx.jx_px_cur,
                    ctx.jy_px_cur,
                    Float32(1.25),
                    rcas_val,
                    self.push_scratch,
                    ctx.use_prof,
                    ctx.next_q,
                    ctx.q_limit,
                    prof_pairs,
                )
                if self.sota_ml_up.capture:
                    self.sota_ml_up.record_post_capture(
                        self.vk, cmd_slot, self.buf_hdr_out, ctx.max_pix, tsr_ow, tsr_oh
                    )
                self.tsr4_parity = 1 - par
                self.tsr4_history_valid = self.tsr_history_weight > Float32(0.01) and not self.furnace_white_dome
            self.tsr4_frames_executed += 1
            ctx.out_ldr_off = ctx.max_pix * 24

        if self.enable_bokeh_dof and not self.furnace_white_dome:
            _ = self._ensure_bokeh_dof_pipeline()
            record_bokeh_dof_pass(
                self.vk,
                cmd_slot,
                self.pipe_bokeh_dof,
                self.pipe_layout,
                self.desc_set,
                self.output_w,
                self.output_h,
                ctx.max_pix,
                self.camera_optics,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
                aperture_blades=self.camera_aperture_blades,
                blade_curvature=self.camera_blade_curvature,
                max_coc_px=self.camera_max_coc_px,
            )
        return True

    def _rg_exec_bloom(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "Bloom", include_images=True)
        var post_ow = ctx.eff_out_w if ctx.eff_out_w > 0 else self.output_w
        var post_oh = ctx.eff_out_h if ctx.eff_out_h > 0 else self.output_h
        if ctx.run_bloom:
            self._ensure_bloom_pipelines()
            var bl_res = record_bloom_pass(
                self.vk,
                cmd_slot,
                self.pipe_bloom_down,
                self.pipe_bloom_up,
                self.pipe_layout,
                self.desc_set,
                self.buf_post_scratch,
                post_ow,
                post_oh,
                ctx.max_pix,
                ctx.safe_bloom_mip_off,
                self.bloom_threshold,
                self.bloom_intensity,
                self.glare_streak_strength,
                self.windshield_rain,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )
            ctx.has_saved_bloom_mip = bl_res[0]
            ctx.saved_bm_w = bl_res[1]
            ctx.saved_bm_h = bl_res[2]
        return True

    def _rg_exec_cinema_display_tonemap(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "CinemaDisplayTonemap", include_images=True)
        if (ctx.n_sw > 0 or ctx.imp_blend > Float32(0.001)) and self._ensure_npr_post_fx_pipeline() != 0:
            record_npr_post_fx_pass(
                self.vk,
                cmd_slot,
                self.pipe_npr_post_fx,
                self.pipe_layout,
                self.desc_set,
                self.buf_hdr_out,
                self.buf_post_scratch,
                self.output_w,
                self.output_h,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )
        if self.stylized_lookdev.is_active() and not self.furnace_white_dome:
            self._ensure_stylized_lookdev_pipelines()
            record_stylized_lookdev_passes(
                self.vk,
                cmd_slot,
                self.pipe_stylized_kuwahara,
                self.pipe_stylized_crease_ink,
                self.pipe_stylized_hatch_halftone,
                self.pipe_layout,
                self.desc_set,
                self.buf_hdr_out,
                self.buf_post_scratch,
                self.render_w,
                self.render_h,
                self.output_w,
                self.output_h,
                self.stylized_lookdev,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )
        var cdl_only_flags = self.lut3d_flags & LUT3D_FLAG_CDL_ENABLE
        if cdl_only_flags != UInt32(0) and not self.furnace_white_dome:
            if self._ensure_lut3d_pipeline() != 0:
                record_lut3d_grade_pass(
                    self.vk,
                    cmd_slot,
                    self.pipe_lut3d_grade,
                    self.pipe_layout,
                    self.desc_set,
                    self.output_w,
                    self.output_h,
                    cdl_only_flags,
                    self.lut3d_slot,
                    Float32(0.0),
                    self.lut3d_cdl_slope,
                    self.lut3d_cdl_offset,
                    self.lut3d_cdl_power,
                    self.push_scratch,
                    ctx.use_prof,
                    ctx.next_q,
                    ctx.q_limit,
                    prof_pairs,
                )
        if self.image_effects:
            self._render_image_effects(cmd_slot, ctx.max_pix, ctx.eff_time)
        if (
            self.enable_motion_blur
            and self.motion_blur_shutter > Float32(0.001)
            and not self.furnace_white_dome
            and not ctx.run_pathtrace
        ):
            _ = self._ensure_motion_blur_pipeline()
            record_motion_blur_pass(
                self.vk,
                cmd_slot,
                self.pipe_motion_blur,
                self.pipe_layout,
                self.desc_set,
                self.buf_hdr_out,
                self.buf_post_scratch,
                self.output_w,
                self.output_h,
                self.motion_blur_shutter,
                self.motion_blur_max_px,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )
        if self.enable_auto_exposure and not self.furnace_white_dome:
            self._ensure_auto_exposure_pipelines()
            record_auto_exposure_pass(
                self.vk,
                cmd_slot,
                self.pipe_luma_hist,
                self.pipe_adapt_exp,
                self.pipe_layout,
                self.desc_set,
                self.output_w,
                self.output_h,
                self.auto_exposure_speed,
                self.auto_exposure_key,
                self.ev_compensation,
                self.min_auto_exposure,
                self.max_auto_exposure,
                self.push_scratch,
                ctx.use_prof,
                ctx.next_q,
                ctx.q_limit,
                prof_pairs,
            )
        return True

    def _rg_exec_display_tonemap_ui(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "DisplayTonemapUi", include_images=True)
        var disp_ow = ctx.eff_out_w if ctx.eff_out_w > 0 else self.output_w
        var disp_oh = ctx.eff_out_h if ctx.eff_out_h > 0 else self.output_h
        if self.enable_ml_image_filter:
            _ = self.run_shared_image_ml_post_pass(disp_ow, disp_oh)
        ctx.direct_live = record_display_tonemap_and_ui_pass(
            self.vk,
            cmd_slot,
            self.pipe_layout,
            self.desc_set,
            self.pipe_display_tonemap,
            self.pipe_display_tonemap_direct,
            self.pipe_display_present_gfx,
            self.pipe_ui_overlay,
            self.pipe_ui_overlay_direct,
            self.pipe_ui_present_gfx,
            ctx.has_direct_gfx,
            ctx.want_direct_live,
            ctx.img_idx,
            min(ctx.copy_w, disp_ow),
            min(ctx.copy_h, disp_oh),
            disp_ow,
            disp_oh,
            ctx.out_ldr_off,
            ctx.disp_tonemap_mode,
            ctx.has_saved_bloom_mip,
            ctx.saved_bm_w,
            ctx.saved_bm_h,
            ctx.safe_bloom_mip_off,
            self.grade_saturation,
            self.grade_contrast,
            ctx.is_srgb_sw,
            self.ui_draw_list.count(),
            ctx.prim_cnt,
            ctx.prims_word_offset,
            self.ui_time_sec,
            self.ui_dpi_scale,
            self.ui_global_flags,
            self.push_scratch,
            ctx.use_prof,
            ctx.next_q,
            ctx.q_limit,
            prof_pairs,
            self.hdr_peak_luminance_nits,
            self.hdr_paper_white_nits,
            self.pipe_ui_glass_kawase,
            self.pipe_ui_glass_kawase_direct,
            ctx.has_ui_glass,
        )
        return True

    def _rg_exec_pathtrace_and_denoise(mut self, mut ctx: _RgFrameExecCtx, pass_id: Int, cmd_slot: Int) -> Bool:
        ref prof_pairs = Pointer[List[Tuple[String, Int]], MutAnyOrigin](unsafe_from_address=ctx.prof_pairs_addr)[unsafe_offset=0]
        _ = self.emit_ssa_pass_barriers_via_recorder(cmd_slot, pass_id, "PathTraceAndDenoise", include_images=True)
        if ctx.rb_slot <= 0 or ctx.rb_slot - 1 >= len(self.readback_extra):
            self.vk.fill_buffer(cmd_slot, self.buf_ldr_readback, 0, 4, 0)
        else:
            self.vk.fill_buffer(cmd_slot, self.readback_extra[ctx.rb_slot - 1], 0, 4, 0)
        ctx.prim_cnt = record_ui_stage_and_upload(
            self.vk,
            self.staging_ring,
            ctx.cur_slot,
            self.ui_font,
            self.ui_font_atlas_slot,
            self.bindless_images,
            self.ui_draw_list,
            self.buf_post_scratch,
            ctx.prims_word_offset,
            cmd_slot=cmd_slot,
        )
        # Upload precomputed 64x32 HDRI Vose Alias Table to `buf_history[layout_pt_env_alias * 4]`
        if (
            self.pt_env_alias_dirty
            and self.layout_pt_env_alias > 0
            and len(self.pt_env_alias_words) >= PT_ENV_ALIAS_WORDS
            and self.buf_history.size >= (self.layout_pt_env_alias + PT_ENV_ALIAS_WORDS) * 4
        ):
            var sl_al = self.staging_ring.stage_bytes(
                self.vk, ctx.cur_slot, Int(self.pt_env_alias_words.unsafe_ptr()), PT_ENV_ALIAS_WORDS * 4
            )
            if sl_al.size > 0:
                self.staging_ring.record_copy(self.vk, cmd_slot, ctx.cur_slot, sl_al, self.buf_history, self.layout_pt_env_alias * 4)
                self.vk.memory_barrier2(
                    cmd_slot,
                    PIPELINE_TRANSFER,
                    Int(ACCESS_TRANSFER_WRITE),
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_READ),
                )
                self.pt_env_alias_dirty = False
        # Keep `sota_ml` temporal history alive across smooth `ctx.pt_reset` camera moves so live `pt_mode == 2`
        # 1-spp temporal reprojection runs cleanly (#011); only reset on explicit hard `camera_cut`.
        if ctx.camera_cut:
            self.sota_ml.skipped()
        var will_pt_denoise = self.sota_ml.ready(self.vk, self.pipe_layout, gi_mode=3, pt_denoise=True)
        var eff_pt_flags = ctx.pt_flags | (AAA_PT_FLAG_DEMOD_ALBEDO if will_pt_denoise else UInt32(0))
        var q_pt = ctx.next_q
        if ctx.use_prof and q_pt + 1 < ctx.q_limit:
            self.vk.write_timestamp(cmd_slot, q_pt, PIPELINE_TOP)
            ctx.next_q += 2
            prof_pairs.append((String("PathTrace"), q_pt))
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(self.output_w)
        self.push_scratch[1] = UInt32(self.output_h)
        self.push_scratch[2] = UInt32(ctx.pt_sample_idx)
        self.push_scratch[3] = UInt32(self.pt_max_bounces)
        self.push_scratch[4] = UInt32(ctx.pt_accum_off)
        self.push_scratch[5] = UInt32(ctx.pt_hist_out_off)
        self.push_scratch[6] = UInt32(1) if ctx.pt_reset else UInt32(0)
        self.push_scratch[7] = eff_pt_flags
        self.push_scratch[8] = UInt32(self.layout_pathtrace_guides)
        self.vk.dispatch_aaa(
            cmd_slot,
            self.pipe_pathtrace,
            self.pipe_layout,
            self.desc_set,
            self.push_scratch,
            (self.output_w + 7) // 8,
            (self.output_h + 7) // 8,
        )
        if ctx.use_prof and q_pt + 1 < ctx.q_limit:
            self.vk.write_timestamp(cmd_slot, q_pt + 1, PIPELINE_BOTTOM)
        self.vk.memory_barrier2(
            cmd_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE | PIPELINE_TRANSFER,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_TRANSFER_READ),
        )
        # Dedicated `PT_DENOISE` mode on `SotaMlDenoiser` (bypasses vel reprojection, ingests Welford variance, remodulates albedo)
        if will_pt_denoise:
            self.sota_ml.record(
                self.vk,
                cmd_slot,
                self.pipe_layout,
                self.desc_set,
                self.output_w,
                self.output_h,
                pt_denoise=True,
                sample_count=Float32(ctx.pt_sample_idx + 1),
            )
        else:
            self.sota_ml.skipped()
        self.pt_frames_executed += 1
        self.pt_total_samples += 1
        if not self.pt_freeze_accum_reset:
            self.pt_sample_index += 1
        return True

    def emit_ssa_pass_barriers_rec(
        mut self, mut rec: CommandRecorder, pass_index: Int, pass_name: String = "", include_images: Bool = True
    ) -> Int:
        """Emits coalesced SSA render-graph Sync2 barriers directly into `rec: CommandRecorder` and stamps
        a GPU-side pass breadcrumb via `VulkanGpu.write_gpu_breadcrumb_rec` (#001)."""
        if pass_index < 0 or pass_index >= len(self.render_graph.passes):
            return 0
        var label = pass_name
        if label.byte_length() == 0:
            label = self.render_graph.passes[pass_index].name
        self.vk.write_gpu_breadcrumb_rec(
            rec,
            pass_index,
            label,
            UInt32(((self.frame_index & 0xFFFF) << 8) | (pass_index & 0xFF)),
            0,
        )
        if include_images:
            if self.vis_img.image != 0:
                self.render_graph.sync_resource_image_layout(self.rg_res_vis, self.vis_img.layout)
            if self.depth_img.image != 0:
                self.render_graph.sync_resource_image_layout(self.rg_res_depth, self.depth_img.layout)
            if self.vsm_img.image != 0 and self.rg_res_vsm_img >= 0:
                self.render_graph.sync_resource_image_layout(self.rg_res_vsm_img, self.vsm_img.layout)
            if self.tsr4_cur_img.image != 0:
                self.render_graph.sync_resource_image_layout(self.rg_res_tsr4_cur, self.tsr4_cur_img.layout)
            if self.tsr4_meta_img.image != 0:
                self.render_graph.sync_resource_image_layout(self.rg_res_tsr4_meta, self.tsr4_meta_img.layout)
            if self.tsr4_hist_a.image != 0 and self.rg_res_tsr4_hist_a >= 0:
                self.render_graph.sync_resource_image_layout(self.rg_res_tsr4_hist_a, self.tsr4_hist_a.layout)
            if self.tsr4_hist_b.image != 0 and self.rg_res_tsr4_hist_b >= 0:
                self.render_graph.sync_resource_image_layout(self.rg_res_tsr4_hist_b, self.tsr4_hist_b.layout)
            if self.tsr4_lock_a.image != 0 and self.rg_res_tsr4_lock_a >= 0:
                self.render_graph.sync_resource_image_layout(self.rg_res_tsr4_lock_a, self.tsr4_lock_a.layout)
            if self.tsr4_lock_b.image != 0 and self.rg_res_tsr4_lock_b >= 0:
                self.render_graph.sync_resource_image_layout(self.rg_res_tsr4_lock_b, self.tsr4_lock_b.layout)
        var cmp_fam = self.vk.side_family if self.vk.has_side_queue() else self.vk.family
        var n_emitted = self.render_graph.emit_pass_barriers_to_recorder(
            rec, pass_index, self.vk.family, cmp_fam, include_images=include_images
        )
        if include_images:
            if self.vis_img.image != 0:
                self.vis_img.layout = self.render_graph.get_resource_image_layout(self.rg_res_vis)
            if self.depth_img.image != 0:
                self.depth_img.layout = self.render_graph.get_resource_image_layout(self.rg_res_depth)
            if self.vsm_img.image != 0 and self.rg_res_vsm_img >= 0:
                self.vsm_img.layout = self.render_graph.get_resource_image_layout(self.rg_res_vsm_img)
            if self.tsr4_cur_img.image != 0:
                self.tsr4_cur_img.layout = self.render_graph.get_resource_image_layout(self.rg_res_tsr4_cur)
            if self.tsr4_meta_img.image != 0:
                self.tsr4_meta_img.layout = self.render_graph.get_resource_image_layout(self.rg_res_tsr4_meta)
            if self.tsr4_hist_a.image != 0 and self.rg_res_tsr4_hist_a >= 0:
                self.tsr4_hist_a.layout = self.render_graph.get_resource_image_layout(self.rg_res_tsr4_hist_a)
            if self.tsr4_hist_b.image != 0 and self.rg_res_tsr4_hist_b >= 0:
                self.tsr4_hist_b.layout = self.render_graph.get_resource_image_layout(self.rg_res_tsr4_hist_b)
            if self.tsr4_lock_a.image != 0 and self.rg_res_tsr4_lock_a >= 0:
                self.tsr4_lock_a.layout = self.render_graph.get_resource_image_layout(self.rg_res_tsr4_lock_a)
            if self.tsr4_lock_b.image != 0 and self.rg_res_tsr4_lock_b >= 0:
                self.tsr4_lock_b.layout = self.render_graph.get_resource_image_layout(self.rg_res_tsr4_lock_b)
        return n_emitted

    def _record_parallel_worker_recorders(mut self, cur_slot: Int, n_workers: Int = 2) -> List[Int]:
        """Dispatches `n_workers` disjoint `CommandRecorder` slices across `self.rg_job_pool` via
        `run_parallel_ctx` without mutating `VulkanGpu`'s shared scratch `arena` (#001)."""
        var out = List[Int]()
        if self.vk.device == 0 or n_workers <= 0:
            return out^
        var nw = min(2, max(1, n_workers))
        var base_slot = max(0, cur_slot) * 4 + 2
        _ = self.vk.ensure_worker_command_pools(base_slot + nw)
        if self.vk.breadcrumb_buf.vk_buffer == 0:
            self.vk.breadcrumb_buf = self.vk.create_buffer(256, local=False)
            if self.vk.breadcrumb_buf.cpu_address != 0:
                _ = external_call["memset", Int](self.vk.breadcrumb_buf.cpu_address, Int32(0), 256)
        var pctx = _ParallelWorkerRecordCtx(nw, Int(Pointer(to=self.vk.breadcrumb_buf)))
        for i in range(nw):
            var w_rec = self.vk.pooled_worker_recorder(base_slot + i)
            pctx.rec_addrs[i] = Int(w_rec)
            pctx.pass_ids[i] = 0xFD + i
            pctx.marker_values[i] = UInt32(((self.frame_index & 0xFFFF) << 8) | ((0xFD + i) & 0xFF))
        if not self.rg_job_pool_started:
            self.rg_job_pool_started = self.rg_job_pool.start(2)
        if self.rg_job_pool_started:
            run_parallel_ctx(self.rg_job_pool, nw, pctx, _parallel_worker_record_fn)
        else:
            for i in range(nw):
                _parallel_worker_record_fn(Int(Pointer(to=pctx)), i)
        for i in range(nw):
            if pctx.ok_flags[i] != 0 and pctx.cmd_buffers_out[i] != 0:
                out.append(pctx.cmd_buffers_out[i])
        self.last_parallel_worker_recorders_used = len(out)
        if len(out) > 0:
            self.vk.gpu_breadcrumbs_recorded += len(out)
        return out^

    def emit_ssa_pass_barriers_via_recorder(
        mut self, cmd_slot: Int, pass_index: Int, pass_name: String = "", include_images: Bool = True
    ) -> Int:
        """Emits coalesced SSA render-graph Sync2 barriers via pooled `CommandRecorder` and stamps a GPU breadcrumb."""
        var rec = self.vk.pooled_recorder_for_frame(cmd_slot)
        return self.emit_ssa_pass_barriers_rec(rec[], pass_index, pass_name, include_images=include_images)

    def set_hdr_calibration(mut self, peak_luminance_nits: Float32, paper_white_nits: Float32):
        """Updates HDR display peak luminance and UI paper white nits (clamped to valid display ranges)."""
        self.hdr_peak_luminance_nits = max(Float32(100.0), min(Float32(10000.0), peak_luminance_nits))
        self.hdr_paper_white_nits = max(Float32(80.0), min(self.hdr_peak_luminance_nits, paper_white_nits))

    def sync_hdr_calibration(mut self, surface: SwapchainSurface):
        """Synchronizes negotiated swapchain HDR peak luminance and paper-white nits from `SwapchainSurface`."""
        if surface.peak_luminance_nits > Float32(1.0) or surface.paper_white_nits > Float32(1.0):
            var pk = surface.peak_luminance_nits if surface.peak_luminance_nits > Float32(1.0) else self.hdr_peak_luminance_nits
            var pw = surface.paper_white_nits if surface.paper_white_nits > Float32(1.0) else self.hdr_paper_white_nits
            self.set_hdr_calibration(pk, pw)

    def submit_translucent_triangle(mut self, tri: TranslucentTriangleDesc):
        """Queues a double-sided translucent triangle for the 16x16 tile-binned 4-node K-buffer OIT pass."""
        self.frame_translucent_tris.append(tri)

    def set_water_volume(mut self, vol: AaaWaterVolumeDesc):
        """Configures sloped river / underwater volume parameters for HZB refraction + underwater shading."""
        self.water_volume = vol
        self.water_level_y = vol.plane_point.y
        self.water_absorption_rgb = vol.absorption_rgb

    def _ensure_impostor_visbuffer_pipeline(mut self) -> Int:
        """Lazily compiles Pure-Mojo `ShaderDsl` hemi-octahedral impostor VisBuffer64 pipeline."""
        if self.pipe_impostor_visbuffer == 0 and self.vk.device != 0:
            self.pipe_impostor_visbuffer = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                impostor_visbuffer_vertex_shader(),
                impostor_visbuffer_fragment_shader(),
                has_color=True,
                color_format=FORMAT_R32G32_UINT,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=True,
                depth_compare=COMPARE_GREATER_OR_EQUAL,
                cull_mode=CULL_MODE_NONE,
                front_face=FRONT_FACE_CW,
            )
        return self.pipe_impostor_visbuffer

    def _ensure_impostor_vsm_shadow_pipeline(mut self) -> Int:
        """Lazily compiles Pure-Mojo 3-frame hemi-octahedral impostor VSM shadow-caster pipeline."""
        if self.pipe_impostor_vsm_shadow == 0 and self.vk.device != 0:
            self.pipe_impostor_vsm_shadow = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                impostor_vsm_shadow_vertex_shader(),
                impostor_vsm_shadow_fragment_shader(),
                has_color=False,
                color_format=0,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=True,
                depth_compare=COMPARE_LESS_OR_EQUAL,
                cull_mode=CULL_MODE_NONE,
                front_face=FRONT_FACE_CW,
            )
        return self.pipe_impostor_vsm_shadow

    def _ensure_impostor_resolve_normal_ao_pipeline(mut self) -> Int:
        """Lazily compiles Pure-Mojo 3-frame impostor normal + baked AO compute resolve pipeline."""
        if self.pipe_impostor_resolve_normal_ao == 0 and self.vk.device != 0:
            self.pipe_impostor_resolve_normal_ao = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, impostor_resolve_normal_ao_shader()
            )
        return self.pipe_impostor_resolve_normal_ao

    def submit_impostor_visbuffer(
        mut self,
        first_instance_id: Int,
        instance_count: Int,
        grid_n: Int,
        radius: Float32,
        tex_slot: Int,
        meshlet_id_base: Int = Int(AAA_IMPOSTOR_MESHLET_SENTINEL),
        lod_start: Float32 = 0.0,
        lod_end: Float32 = 0.0,
        normal_slot: Int = -1,
        depth_slot: Int = -1,
        parallax_scale: Float32 = 0.18,
    ):
        """Queues a batch of 3-frame parallax hemi-octahedral impostors into VisBuffer64 + VSM shadow caster
        using the reserved `AAA_IMPOSTOR_MESHLET_SENTINEL` (`0x3FFFFE` -> `ml_p1 = 0x3FFFFF`) so mesh
        VisBuffer shade/classify passes cleanly skip impostor pixels (Flint v13 #015)."""
        if instance_count <= 0 or grid_n < 2:
            return
        var eff_ml_base = meshlet_id_base if meshlet_id_base > 0 else Int(AAA_IMPOSTOR_MESHLET_SENTINEL)
        self.frame_impostor_draws.append(
            _ImpostorVisDraw(
                first_instance_id,
                instance_count,
                grid_n,
                radius,
                tex_slot,
                eff_ml_base,
                lod_start,
                lod_end,
                normal_slot,
                depth_slot,
                parallax_scale,
            )
        )

    def upload_wind_mirror_q88(
        mut self,
        staging_bytes: List[UInt8],
        origin: Vec3,
        cell_size: Float32,
    ) -> Bool:
        """Uploads a 16x8x16 Q8.8 `WindMirrorBuffer.staging_bytes` (16,384 bytes: 4 little-endian signed
        `Int16` `(vx, vy, vz, speed)` in `1/256 m/s` per cell, `idx = (iy * 16 + iz) * 16 + ix`) into the
        live `ring_globals` wind-mirror SSBO preserving vertical `vy` velocity via 3D packing!"""
        comptime _WM_X: Int = 16
        comptime _WM_Y: Int = 8
        comptime _WM_Z: Int = 16
        comptime _WM_BYTES: Int = _WM_X * _WM_Y * _WM_Z * 8
        if len(staging_bytes) < _WM_BYTES or cell_size <= Float32(1e-4):
            self.wind_mirror_enabled = False
            return False
        var vx_2d = List[Float32](length=_WM_X * _WM_Z, fill=Float32(0.0))
        var vy_2d = List[Float32](length=_WM_X * _WM_Z, fill=Float32(0.0))
        var vz_2d = List[Float32](length=_WM_X * _WM_Z, fill=Float32(0.0))
        var sp_2d = List[Float32](length=_WM_X * _WM_Z, fill=Float32(0.0))
        var packed_3d = List[UInt32](length=_WM_X * _WM_Y * _WM_Z * 2, fill=UInt32(0))
        var inv_q88 = Float32(1.0 / 256.0)
        var inv_q88_y = Float32(1.0) / (Float32(256.0) * Float32(_WM_Y))
        for iz in range(_WM_Z):
            for ix in range(_WM_X):
                var sum_x = Float32(0.0)
                var sum_y = Float32(0.0)
                var sum_z = Float32(0.0)
                var sum_s = Float32(0.0)
                for iy in range(_WM_Y):
                    var cell_idx = (iy * _WM_Z + iz) * _WM_X + ix
                    var off = cell_idx * 8
                    var u_vx = Int(staging_bytes[off + 0]) | (Int(staging_bytes[off + 1]) << 8)
                    var u_vy = Int(staging_bytes[off + 2]) | (Int(staging_bytes[off + 3]) << 8)
                    var u_vz = Int(staging_bytes[off + 4]) | (Int(staging_bytes[off + 5]) << 8)
                    var u_sp = Int(staging_bytes[off + 6]) | (Int(staging_bytes[off + 7]) << 8)
                    var s_vx = u_vx - 65536 if u_vx >= 32768 else u_vx
                    var s_vy = u_vy - 65536 if u_vy >= 32768 else u_vy
                    var s_vz = u_vz - 65536 if u_vz >= 32768 else u_vz
                    var s_sp = u_sp - 65536 if u_sp >= 32768 else u_sp
                    var f_vx = Float32(s_vx) * inv_q88
                    var f_vy = Float32(s_vy) * inv_q88
                    var f_vz = Float32(s_vz) * inv_q88
                    var f_sp = Float32(s_sp) * inv_q88
                    packed_3d[cell_idx * 2 + 0] = UInt32(f32_to_f16_bits(f_vx)) | (UInt32(f32_to_f16_bits(f_vy)) << UInt32(16))
                    packed_3d[cell_idx * 2 + 1] = UInt32(f32_to_f16_bits(f_vz)) | (UInt32(f32_to_f16_bits(f_sp)) << UInt32(16))
                    sum_x += Float32(s_vx)
                    sum_y += Float32(s_vy)
                    sum_z += Float32(s_vz)
                    sum_s += Float32(s_sp)
                vx_2d[iz * _WM_X + ix] = sum_x * inv_q88_y
                vy_2d[iz * _WM_X + ix] = sum_y * inv_q88_y
                vz_2d[iz * _WM_X + ix] = sum_z * inv_q88_y
                sp_2d[iz * _WM_X + ix] = sum_s * inv_q88_y
        if not self.upload_wind_mirror_ssbo(
            vx_2d, vz_2d, _WM_X, origin.x, origin.z, cell_size * Float32(_WM_X)
        ):
            return False
        var vy_pk = List[UInt32](capacity=_WM_X * _WM_Z)
        for k in range(_WM_X * _WM_Z):
            vy_pk.append(UInt32(f32_to_f16_bits(vy_2d[k])) | (UInt32(f32_to_f16_bits(sp_2d[k])) << UInt32(16)))
        self.wind_mirror_origin_y = origin.y
        self.wind_mirror_extent_y_m = cell_size * Float32(_WM_Y)
        self.wind_mirror_dim_y = _WM_Y
        self.wind_mirror_vy_packed = vy_pk^
        self.wind_mirror_3d_packed = packed_3d^
        return True

    def sample_wind_mirror_3d(self, wx: Float32, wy: Float32, wz: Float32) -> Vec3:
        """Samples the full 3D `(vx, vy, vz)` wind-mirror grid uploaded by `upload_wind_mirror_q88`."""
        if not self.wind_mirror_enabled or self.wind_mirror_dim <= 0:
            return Vec3(0.0, 0.0, 0.0)
        var n = self.wind_mirror_dim
        var u = max(Float32(0.0), min(Float32(0.9999), (wx - self.wind_mirror_origin_x) / max(Float32(1e-3), self.wind_mirror_extent_m)))
        var v = max(Float32(0.0), min(Float32(0.9999), (wz - self.wind_mirror_origin_z) / max(Float32(1e-3), self.wind_mirror_extent_m)))
        var ix = min(n - 1, Int(u * Float32(n)))
        var iz = min(n - 1, Int(v * Float32(n)))
        var ny = self.wind_mirror_dim_y
        if ny > 0 and len(self.wind_mirror_3d_packed) >= n * ny * n * 2:
            var w_y = max(Float32(0.0), min(Float32(0.9999), (wy - self.wind_mirror_origin_y) / max(Float32(1e-3), self.wind_mirror_extent_y_m)))
            var iy = min(ny - 1, Int(w_y * Float32(ny)))
            var ci = ((iy * n + iz) * n + ix) * 2
            var w0 = self.wind_mirror_3d_packed[ci]
            var w1 = self.wind_mirror_3d_packed[ci + 1]
            var vx = Float32(bitcast[DType.float16](UInt16(w0 & UInt32(0xFFFF))))
            var vy = Float32(bitcast[DType.float16](UInt16((w0 >> UInt32(16)) & UInt32(0xFFFF))))
            var vz = Float32(bitcast[DType.float16](UInt16(w1 & UInt32(0xFFFF))))
            return Vec3(vx, vy, vz)
        if iz * n + ix < len(self.wind_mirror_packed):
            var pk = self.wind_mirror_packed[iz * n + ix]
            var vx = Float32(bitcast[DType.float16](UInt16(pk & UInt32(0xFFFF))))
            var vz = Float32(bitcast[DType.float16](UInt16((pk >> UInt32(16)) & UInt32(0xFFFF))))
            return Vec3(vx, Float32(0.0), vz)
        return Vec3(0.0, 0.0, 0.0)

    def upload_sdf_gi_volume_flsd(
        mut self,
        flsd_bytes: List[UInt8],
        max_dist: Float32 = 2.5,
        gi_strength: Float32 = 0.55,
    ) -> Bool:
        """Uploads an `export_fp16_sdf_volume` (`FLSD`) payload for live non-RT 5-cone SDF AO + 1-bounce GI."""
        var words = parse_fp16_sdf_volume_to_gpu_words(flsd_bytes, max_dist, gi_strength)
        if len(words) == 0:
            self.sdf_gi_vol_enabled = False
            return False
        self.sdf_gi_vol_words = words^
        self.sdf_gi_vol_enabled = True
        self.sdf_gi_vol_dirty = True
        return True

    def upload_sdf_gi_volume(
        mut self,
        vol: SdfGiVolume,
        max_dist: Float32 = 2.5,
        gi_strength: Float32 = 0.55,
    ) -> Bool:
        """Serializes `SdfGiVolume` via `export_fp16_sdf_volume` (`FLSD`) and queues it for GPU cone-AO+GI."""
        var flsd = export_fp16_sdf_volume(vol)
        return self.upload_sdf_gi_volume_flsd(flsd, max_dist, gi_strength)

    def register_sdf_zero_readback_slot(
        mut self,
        desc: SdfZeroReadbackDescriptor,
        index_buf: GpuBuffer = GpuBuffer(),
        indirect_buf: GpuBuffer = GpuBuffer(),
        indirect_offset: Int = 0,
        material_id: Int = 0,
        vertex_buf: GpuBuffer = GpuBuffer(),
    ) -> Int:
        """Registers a zero-readback GPU Dual-Contouring SDF mesh (`SdfZeroReadbackDescriptor`)
        for direct `vk.draw_indexed_indirect` submission with zero CPU readback."""
        if not desc.zero_readback_ready or desc.indirect_cmd_bytes < 20:
            return -1
        var slot_id = len(self.sdf_zero_readback_slots)
        self.sdf_zero_readback_slots.append(
            _SdfZeroReadbackSlot(desc, index_buf, indirect_buf, indirect_offset, material_id, vertex_buf)
        )
        return slot_id

    def upload_impostor_instances(mut self, transforms: List[Mat4], material_override: Int = -1) -> Int:
        """Appends impostor-only `Mat4` transforms into `frame_instances` (`mesh_id = -1`, skipped by
        meshlet/RT passes) and returns the base instance index (`first_instance`) for `draw_impostor_batch`."""
        var first_idx = len(self.frame_instances)
        var cap_rem = max(0, self.max_instances - first_idx)
        var n_add = min(len(transforms), cap_rem)
        for i in range(n_add):
            var m = transforms[i].copy()
            self.frame_instances.append(AaaDrawInstance(-1, m, m, material_override, Float32(1.0), True, False))
        return first_idx

    def clear_sdf_zero_readback_slots(mut self):
        self.sdf_zero_readback_slots.clear()

    def attach_profiler(mut self, prof: Profiler):
        """Attaches a `flint.core.profiler.Profiler` so `_read_gpu_timings` pipes pass durations into `Profiler.record_gpu_ns`."""
        self.gpu_profiler = prof.copy()

    def attach_profile_timeline(mut self, mut timeline: ProfileTimeline):
        """Attaches a `ProfileTimeline` and registers distinct `GPU.<pass>` custom zone IDs for all AAA passes."""
        self.gpu_profiler = timeline.handle.copy()
        var pass_names = [
            String("MeshletCull"),
            String("VisBufferHwRaster"),
            String("VsmMarkPages"),
            String("VsmRaster"),
            String("DeferredTileClassify"),
            String("DeferredMultiLobeShade"),
            String("SdfGiSurfaceCache"),
            String("ReSTIR_DI"),
            String("ReSTIR_GI"),
            String("SpecularReBLUR"),
            String("SkyAtmosphere"),
            String("FroxelVolumetrics"),
            String("KBufferOITGlassWater"),
            String("GpuParticlesVfx"),
            String("Gaussian3DGS"),
            String("FlintTSR_v4"),
            String("FXAA_Fallback"),
            String("Bloom"),
            String("CinemaTonemap"),
            String("DisplayTonemapUI"),
            String("PathTrace"),
        ]
        for i in range(len(pass_names)):
            var zname = String("GPU.") + pass_names[i]
            self.gpu_profiler_zone_ids[zname] = timeline.register_zone(zname)

    def upload_wind_mirror_ssbo(
        mut self,
        vel_x: List[Float32],
        vel_z: List[Float32],
        dim: Int,
        origin_x: Float32,
        origin_z: Float32,
        extent_m: Float32,
    ) -> Bool:
        """Uploads a 2D world-space wind-mirror velocity field (`vx, vz`) into the `ring_globals` SSBO mirror
        (`[3040..3295]`, packed `f16x2` up to `16x16`) consumed by BOTH foliage vertex shaders and `aaa_water`!"""
        var n = max(1, min(AAA_WIND_MIRROR_MAX_DIM, dim))
        if len(vel_x) < dim * dim or len(vel_z) < dim * dim or dim <= 0 or extent_m <= Float32(1e-3):
            self.wind_mirror_enabled = False
            return False
        var packed = List[UInt32](capacity=n * n)
        for z in range(n):
            var sz = min(dim - 1, (z * dim) // n)
            for x in range(n):
                var sx = min(dim - 1, (x * dim) // n)
                var idx = sz * dim + sx
                var lo = UInt32(f32_to_f16_bits(vel_x[idx]))
                var hi = UInt32(f32_to_f16_bits(vel_z[idx]))
                packed.append(lo | (hi << UInt32(16)))
        self.wind_mirror_enabled = True
        self.wind_mirror_origin_x = origin_x
        self.wind_mirror_origin_z = origin_z
        self.wind_mirror_extent_m = extent_m
        self.wind_mirror_dim = n
        self.wind_mirror_packed = packed^
        return True

    def upload_shallow_water_grid(
        mut self,
        heights_m: List[Float32],
        vel_x: List[Float32],
        vel_z: List[Float32],
        dim: Int,
        origin_x: Float32,
        origin_z: Float32,
        extent_m: Float32,
        foam: List[Float32] = List[Float32](),
        dim_z: Int = -1,
        extent_z: Float32 = -1.0,
    ) -> Bool:
        """Uploads a 2D shallow-water height/velocity/foam simulation grid (square or rectangular up to `64x64`,
        2 packed `f16x2` words/cell) to `BIND_AAA_HISTORY` consumed by `aaa_water.mojo` for live ripples, wakes, and flow-driven foam!"""
        var dz_in = dim if dim_z <= 0 else dim_z
        var ext_z = extent_m if extent_z <= Float32(0.0) else extent_z
        var nx = max(2, min(AAA_SHALLOW_WATER_MAX_DIM, dim))
        var nz = max(2, min(AAA_SHALLOW_WATER_MAX_DIM, dz_in))
        var total_in = dim * dz_in
        if (
            dim < 2
            or dz_in < 2
            or len(heights_m) < total_in
            or len(vel_x) < total_in
            or len(vel_z) < total_in
            or extent_m <= Float32(1e-3)
            or ext_z <= Float32(1e-3)
        ):
            self.shallow_water_enabled = False
            return False
        var has_foam = len(foam) >= total_in
        var packed = List[UInt32](capacity=nx * nz * 2)
        for z in range(nz):
            var sz = min(dz_in - 1, (z * dz_in) // nz)
            for x in range(nx):
                var sx = min(dim - 1, (x * dim) // nx)
                var idx = sz * dim + sx
                var fm = foam[idx] if has_foam else Float32(0.0)
                var w0 = UInt32(f32_to_f16_bits(heights_m[idx])) | (UInt32(f32_to_f16_bits(fm)) << UInt32(16))
                var w1 = UInt32(f32_to_f16_bits(vel_x[idx])) | (UInt32(f32_to_f16_bits(vel_z[idx])) << UInt32(16))
                packed.append(w0)
                packed.append(w1)
        self.shallow_water_enabled = True
        self.shallow_water_origin_x = origin_x
        self.shallow_water_origin_z = origin_z
        self.shallow_water_extent_m = extent_m
        self.shallow_water_extent_z = ext_z
        self.shallow_water_dim = nx
        self.shallow_water_dim_z = nz
        self.shallow_water_packed = packed^
        self.shallow_water_dirty = True
        return True

    def _allocate_and_bind_aliased_targets(mut self) -> Bool:
        self._free_aliased_targets()
        var max_pix = max(self.output_w * self.output_h, self.render_w * self.render_h)
        var img_conc = self.vk.has_side_queue()
        var vis_req = VkMemReq()
        var dep_req = VkMemReq()
        var tsr4_cur_req = VkMemReq()
        var tsr4_meta_req = VkMemReq()
        var p2_req = VkMemReq()
        var cand_req = VkMemReq()
        var hdr_req = VkMemReq()

        # Allocate resolution-dependent render targets at FULL `output_w x output_h` capacity so DRS
        # `set_render_scale` / `apply_dynamic_resolution` updates `render_w x render_h` with ZERO
        # `vk.wait_idle()` or image reallocation (#007)!
        var cap_w = max(self.output_w, self.render_w)
        var cap_h = max(self.output_h, self.render_h)
        self.vis_img = self.vk.create_image_2d_unbound(
            cap_w,
            cap_h,
            FORMAT_R32G32_UINT,
            IMAGE_USAGE_COLOR_ATTACHMENT | IMAGE_USAGE_SAMPLED | IMAGE_USAGE_TRANSFER_SRC,
            vis_req,
            concurrent=img_conc,
        )
        self.depth_img = self.vk.create_image_2d_unbound(
            cap_w,
            cap_h,
            FORMAT_D32_SFLOAT,
            IMAGE_USAGE_DEPTH_ATTACHMENT | IMAGE_USAGE_SAMPLED,
            dep_req,
            concurrent=img_conc,
        )
        # Flint v10/v16: Real `OffsetAllocator`-bound transient TSR v4 input/meta images at full capacity (#007)!
        var tsr4_usage = IMAGE_USAGE_SAMPLED | IMAGE_USAGE_STORAGE
        self.tsr4_cur_img = self.vk.create_image_2d_unbound(
            cap_w,
            cap_h,
            FORMAT_R16G16B16A16_SFLOAT,
            tsr4_usage,
            tsr4_cur_req,
            concurrent=False,
        )
        self.tsr4_meta_img = self.vk.create_image_2d_unbound(
            cap_w,
            cap_h,
            FORMAT_R16G16B16A16_SFLOAT,
            tsr4_usage,
            tsr4_meta_req,
            concurrent=False,
        )
        # Zero-VRAM compatibility stub for legacy `post_alias_img` field inspection
        self.post_alias_img = VulkanImage()
        self.post_alias_img.suballoc_block = -2
        self.post_alias_img.layout = LAYOUT_UNDEFINED

        self.buf_indirect_phase2 = self.vk.create_buffer_unbound(64 + self.max_draws * 20, p2_req, concurrent=False)
        self.buf_occluded_candidates = self.vk.create_buffer_unbound(64 + self.max_draws * 8, cand_req, concurrent=False)
        self.buf_hdr_out = self.vk.create_buffer_unbound(max_pix * 8 * 4, hdr_req, concurrent=False)

        if (
            self.vis_img.image == 0
            or self.depth_img.image == 0
            or self.tsr4_cur_img.image == 0
            or self.tsr4_meta_img.image == 0
            or self.buf_indirect_phase2.vk_buffer == 0
            or self.buf_occluded_candidates.vk_buffer == 0
            or self.buf_hdr_out.vk_buffer == 0
        ):
            self._free_aliased_targets()
            return False

        self.cached_req_p2 = p2_req
        self.cached_req_cand = cand_req
        self.cached_req_hdr = hdr_req
        self.cached_req_vis = vis_req
        self.cached_req_depth = dep_req
        self.cached_req_tsr4_cur = tsr4_cur_req
        self.cached_req_tsr4_meta = tsr4_meta_req

        self._build_default_render_graph(
            p2_req, cand_req, hdr_req, vis_req, dep_req, tsr4_cur_req, tsr4_meta_req
        )
        self.rg_feature_sig = UInt64(0)
        self.rg_alt_valid = False
        self.rg_alt_sig = UInt64(0)

        self.aliased_img_heap = self.vk.create_aliased_heap(
            max(4096, self.render_graph.aliased_img_peak_bytes),
            self.render_graph.image_memory_type_bits,
            local=True,
        )
        self.aliased_buf_heap = self.vk.create_aliased_heap(
            max(4096, self.render_graph.aliased_buf_peak_bytes),
            self.render_graph.buffer_memory_type_bits,
            local=True,
        )
        if self.aliased_img_heap == 0 or self.aliased_buf_heap == 0:
            self._free_aliased_targets()
            return False

        var ok_bind = (
            self.vk.bind_image_aliased(
                self.vis_img, self.aliased_img_heap, self.render_graph.resources[self.rg_res_vis].aliased_offset_bytes
            )
            and self.vk.bind_image_aliased(
                self.depth_img, self.aliased_img_heap, self.render_graph.resources[self.rg_res_depth].aliased_offset_bytes
            )
            and self.vk.bind_image_aliased(
                self.tsr4_cur_img,
                self.aliased_img_heap,
                self.render_graph.resources[self.rg_res_tsr4_cur].aliased_offset_bytes,
            )
            and self.vk.bind_image_aliased(
                self.tsr4_meta_img,
                self.aliased_img_heap,
                self.render_graph.resources[self.rg_res_tsr4_meta].aliased_offset_bytes,
            )
            and self.vk.bind_buffer_aliased(
                self.buf_indirect_phase2,
                self.aliased_buf_heap,
                self.render_graph.resources[self.rg_res_indirect_p2].aliased_offset_bytes,
            )
            and self.vk.bind_buffer_aliased(
                self.buf_occluded_candidates,
                self.aliased_buf_heap,
                self.render_graph.resources[self.rg_res_candidates].aliased_offset_bytes,
            )
            and self.vk.bind_buffer_aliased(
                self.buf_hdr_out,
                self.aliased_buf_heap,
                self.render_graph.resources[self.rg_res_hdr].aliased_offset_bytes,
            )
        )
        if not ok_bind:
            self._free_aliased_targets()
            return False

        self.render_graph.bind_resource_image(self.rg_res_vis, self.vis_img)
        self.render_graph.bind_resource_image(self.rg_res_depth, self.depth_img)
        self.render_graph.bind_resource_image(self.rg_res_tsr4_cur, self.tsr4_cur_img)
        self.render_graph.bind_resource_image(self.rg_res_tsr4_meta, self.tsr4_meta_img)
        self.render_graph.bind_resource_buffer(self.rg_res_indirect_p2, self.buf_indirect_phase2.vk_buffer, 0, self.buf_indirect_phase2.size)
        self.render_graph.bind_resource_buffer(self.rg_res_candidates, self.buf_occluded_candidates.vk_buffer, 0, self.buf_occluded_candidates.size)
        self.render_graph.bind_resource_buffer(self.rg_res_hdr, self.buf_hdr_out.vk_buffer, 0, self.buf_hdr_out.size)
        return True

    def _bind_render_graph_persistent_buffers(mut self, slot: Int):
        if slot < len(self.ring_indirect):
            self.render_graph.bind_resource_buffer(self.rg_res_indirect, self.ring_indirect[slot].vk_buffer, 0, self.ring_indirect[slot].size)
        if self.sota_shadow_gpu.buf.vk_buffer != 0:
            self.render_graph.bind_resource_buffer(self.rg_res_vsm_req, self.sota_shadow_gpu.buf.vk_buffer, 0, self.sota_shadow_gpu.buf.size)
        if self.buf_oit_nodes.vk_buffer != 0:
            self.render_graph.bind_resource_buffer(self.rg_res_oit, self.buf_oit_nodes.vk_buffer, 0, self.buf_oit_nodes.size)
        if self.buf_post_scratch.vk_buffer != 0:
            self.render_graph.bind_resource_buffer(self.rg_res_svgf, self.buf_post_scratch.vk_buffer, 0, self.buf_post_scratch.size)
        if self.buf_history.vk_buffer != 0:
            self.render_graph.bind_resource_buffer(self.rg_res_tsr, self.buf_history.vk_buffer, 0, self.buf_history.size)

    def _wait_cmd_slot0(mut self):
        """Waits on `frame_fences[0]` if still in flight, resets its staging slice, and flushes retirements."""
        if len(self.frame_fences) > 0 and self.frame_fences[0] != 0:
            _ = self.vk.wait(self.frame_fences[0])
            if self.prev_submitted_fence <= self.frame_fences[0]:
                self.prev_submitted_fence = 0
            self.frame_fences[0] = 0
            self.staging_ring.reset_slot(self.vk, 0)
            self._flush_slot_retirements(0)

    def _wait_all_in_flight(mut self):
        """Waits for all in-flight frame slots, resets staging ring slices, and flushes retirements."""
        var any_in_flight = False
        for i in range(len(self.frame_fences)):
            if self.frame_fences[i] != 0:
                any_in_flight = True
                break
        if not any_in_flight:
            return
        self.vk.wait_idle()
        self.prev_submitted_fence = 0
        for i in range(len(self.frame_fences)):
            self.frame_fences[i] = 0
        for i in range(len(self.staging_ring.slot_buffers)):
            self.staging_ring.reset_slot(self.vk, i)
        var max_retire = max(len(self.pending_bindless_desc_writes), len(self.deferred_destroy_images))
        for i in range(max_retire):
            self._flush_slot_retirements(i)

    def _upload_to_device_local_sync(mut self, src_ptr: Int, byte_len: Int, dst_binding: Int, dst_offset: Int = 0):
        if byte_len <= 0 or src_ptr == 0:
            return
        var dst_ok = (
            (dst_binding == BIND_AAA_MATERIALS and self.buf_materials.vk_buffer != 0)
            or (dst_binding == BIND_AAA_SKINNING and self.buf_skinning.vk_buffer != 0)
        )
        if not dst_ok:
            return
        self._wait_cmd_slot0()
        self.ensure_staging_capacity(byte_len)
        if self.buf_staging.cpu_address == 0:
            return
        _ = external_call["memcpy", Int](self.buf_staging.cpu_address, src_ptr, byte_len)
        if not self.vk.begin_commands(0):
            return
        if dst_binding == BIND_AAA_MATERIALS:
            self.vk.copy_buffer(0, self.buf_staging, 0, self.buf_materials, dst_offset, byte_len)
        elif dst_binding == BIND_AAA_SKINNING:
            self.vk.copy_buffer(0, self.buf_staging, 0, self.buf_skinning, dst_offset, byte_len)
        self.vk.memory_barrier2(
            0,
            PIPELINE_TRANSFER,
            Int(ACCESS_TRANSFER_WRITE),
            PIPELINE_ALL_COMMANDS,
            Int(ACCESS_MEMORY_READ | ACCESS_SHADER_READ | ACCESS_INDIRECT_READ | ACCESS_AS_READ_KHR),
        )
        var f = self.vk.submit(0)
        if f != 0:
            _ = self.vk.wait(f)

    def _grow_storage_buffer(
        mut self,
        needed_bytes: Int,
        binding: Int,
        extra_usage: UInt32,
        bda: Bool,
        update_cull_sets: Bool,
    ) -> Bool:
        var old_size: Int
        var old_valid: Bool
        if binding == BIND_AAA_VERTICES:
            old_size = self.buf_vertices.size
            old_valid = self.buf_vertices.vk_buffer != 0
        elif binding == BIND_AAA_INDICES:
            old_size = self.buf_indices.size
            old_valid = self.buf_indices.vk_buffer != 0
        elif binding == BIND_AAA_MESHLETS:
            old_size = self.buf_meshlets.size
            old_valid = self.buf_meshlets.vk_buffer != 0
        elif binding == BIND_AAA_HISTORY:
            old_size = self.buf_history.size
            old_valid = self.buf_history.vk_buffer != 0
        elif binding == BIND_AAA_MATERIALS:
            old_size = self.buf_materials.size
            old_valid = self.buf_materials.vk_buffer != 0
        else:
            return False
        if needed_bytes <= old_size:
            return True
        self._retire_pending_frame()
        self.vk.wait_idle()
        for i in range(len(self.frame_fences)):
            self.frame_fences[i] = 0
            self._flush_slot_retirements(i)
        for i in range(len(self.staging_ring.slot_buffers)):
            self.staging_ring.reset_slot(self.vk, i)
        self.prev_submitted_fence = 0
        self.pending_slot = -1
        self.pending_prof_pairs.clear()
        self.pending_frame_q = -1
        var new_cap = max(max(65536, old_size * 2), needed_bytes)
        if binding == BIND_AAA_HISTORY:
            new_cap = needed_bytes
        new_cap = (new_cap + 65535) & ~65535
        var new_buf = self.vk.create_buffer_device_local(new_cap, usage=BUFFER_USAGE | extra_usage, bda=bda)
        if new_buf.vk_buffer == 0:
            return False
        if old_valid and old_size > 0:
            if not self.vk.begin_commands(0):
                self.vk.destroy_buffer(new_buf)
                return False
            if binding == BIND_AAA_VERTICES:
                self.vk.copy_buffer(0, self.buf_vertices, 0, new_buf, 0, old_size)
            elif binding == BIND_AAA_INDICES:
                self.vk.copy_buffer(0, self.buf_indices, 0, new_buf, 0, old_size)
            elif binding == BIND_AAA_MESHLETS:
                self.vk.copy_buffer(0, self.buf_meshlets, 0, new_buf, 0, old_size)
            elif binding == BIND_AAA_HISTORY:
                self.vk.copy_buffer(0, self.buf_history, 0, new_buf, 0, old_size)
            elif binding == BIND_AAA_MATERIALS:
                self.vk.copy_buffer(0, self.buf_materials, 0, new_buf, 0, old_size)
            self.vk.memory_barrier2(
                0,
                PIPELINE_TRANSFER,
                Int(ACCESS_TRANSFER_WRITE),
                PIPELINE_ALL_COMMANDS,
                Int(ACCESS_MEMORY_READ | ACCESS_SHADER_READ | ACCESS_INDIRECT_READ | ACCESS_AS_READ_KHR),
            )
            var f = self.vk.submit(0)
            if f == 0 or not self.vk.wait(f):
                self.vk.destroy_buffer(new_buf)
                return False
            if binding == BIND_AAA_VERTICES:
                self.vk.destroy_buffer(self.buf_vertices)
            elif binding == BIND_AAA_INDICES:
                self.vk.destroy_buffer(self.buf_indices)
            elif binding == BIND_AAA_MESHLETS:
                self.vk.destroy_buffer(self.buf_meshlets)
            elif binding == BIND_AAA_HISTORY:
                self.vk.destroy_buffer(self.buf_history)
            elif binding == BIND_AAA_MATERIALS:
                self.vk.destroy_buffer(self.buf_materials)
        for slot in range(len(self.desc_sets)):
            self.vk.write_descriptor(self.desc_sets[slot], binding, new_buf)
            if update_cull_sets:
                if slot < len(self.desc_sets_alpha):
                    self.vk.write_descriptor(self.desc_sets_alpha[slot], binding, new_buf)
                if slot < len(self.desc_sets_outline):
                    self.vk.write_descriptor(self.desc_sets_outline[slot], binding, new_buf)
        if binding == BIND_AAA_VERTICES:
            self.buf_vertices = new_buf^
        elif binding == BIND_AAA_INDICES:
            self.buf_indices = new_buf^
        elif binding == BIND_AAA_MESHLETS:
            self.buf_meshlets = new_buf^
            if self.sota_geom.active:
                var ml_cap = max(1024, self.buf_meshlets.size // (AAA_MESHLET_WORDS * 4))
                _ = self.sota_geom.rebind_meshlets(self.vk, self.buf_meshlets, ml_cap)
            if self.sota_e.active:
                for slot in range(len(self.sota_e.sets_alpha)):
                    self.vk.write_descriptor(self.sota_e.sets_alpha[slot], SOTA_BIND_MESHLETS, self.buf_meshlets)
                    self.vk.write_descriptor(self.sota_e.sets_outline[slot], SOTA_BIND_MESHLETS, self.buf_meshlets)
        elif binding == BIND_AAA_HISTORY:
            self.buf_history = new_buf^
        elif binding == BIND_AAA_MATERIALS:
            self.buf_materials = new_buf^
        return True

    def _init_vulkan_pipeline(mut self) -> Bool:
        var want_validate = env_flag("FLINT_VK_VALIDATE") or env_flag("FLINT_VULKAN_VALIDATION")
        if not self.vk.initialize(validate=want_validate, need_discrete=False):
            return False
        if not self.vk.has_dynamic_rendering or not self.vk.has_descriptor_indexing:
            return False
        if not self.vk.allocate_command_buffers(FRAMES_IN_FLIGHT * 5):
            return False
        if self.vk.timestamps and self.vk.query_pool == 0:
            self.enable_gpu_profiler = self.vk.create_query_pool(FRAMES_IN_FLIGHT * AAA_QUERY_SLOT_STRIDE)
        if self.vk.has_side_queue():
            self.side_cmd_base = self.vk.allocate_side_command_buffers(FRAMES_IN_FLIGHT * 2)

        var use_rt = self.vk.has_ray_query
        self.swapchain_img_binding = AAA_STORAGE_COUNT + AAA_SINGLE_SAMPLERS + 1 + (1 if use_rt else 0)
        self.hiz_mip_binding_base = self.swapchain_img_binding + 1
        var total_storage_imgs = 1 + AAA_HIZ_MAX_MIPS
        var layouts = self.vk.create_aaa_layouts(
            AAA_STORAGE_COUNT,
            AAA_SINGLE_SAMPLERS,
            AAA_MAX_BINDLESS,
            use_rt,
            AAA_PUSH_BYTES,
            storage_image_count=total_storage_imgs,
        )
        self.dsl = layouts[0]
        self.pipe_layout = layouts[1]
        if self.dsl == 0 or self.pipe_layout == 0:
            return False

        var pool_sets = self.vk.allocate_aaa_descriptor_sets(
            self.dsl,
            FRAMES_IN_FLIGHT * 4,
            AAA_STORAGE_COUNT,
            AAA_SINGLE_SAMPLERS,
            AAA_MAX_BINDLESS,
            use_rt,
            storage_image_count=total_storage_imgs,
        )
        self.desc_pool = pool_sets[0]
        var all_sets = pool_sets[1].copy()
        if len(all_sets) < FRAMES_IN_FLIGHT * 4:
            return False
        self.desc_sets = List[Int]()
        self.desc_sets_alpha = List[Int]()
        self.desc_sets_outline = List[Int]()
        self.desc_sets_packed = List[Int]()
        for i in range(FRAMES_IN_FLIGHT):
            self.desc_sets.append(all_sets[i])
            self.desc_sets_alpha.append(all_sets[FRAMES_IN_FLIGHT + i])
            self.desc_sets_outline.append(all_sets[FRAMES_IN_FLIGHT * 2 + i])
            self.desc_sets_packed.append(all_sets[FRAMES_IN_FLIGHT * 3 + i])
        self.desc_set = self.desc_sets[0]

        self.pso_cache_path = resolve_pso_cache_path(self.pso_cache_path)
        _ = self.vk.init_pipeline_cache(self.pso_cache_path)

        # Compile core hardware Graphics & Compute SPIR-V 1.5 Pipelines eagerly;
        # optional feature pipelines & specialized shade classes compile lazily on first use.
        self.pipe_visbuffer_gfx = self.vk.create_graphics_pipeline(
            self.pipe_layout,
            visbuffer_vertex_shader(),
            visbuffer_fragment_shader(),
            has_color=True,
            color_format=FORMAT_R32G32_UINT,
            depth_format=FORMAT_D32_SFLOAT,
            depth_test=True,
            depth_write=True,
            depth_compare=COMPARE_GREATER_OR_EQUAL,
            cull_mode=CULL_MODE_BACK,
            front_face=FRONT_FACE_CW,
        )
        self.pipe_vsm_mark = self.vk.create_aaa_compute_pipeline(self.pipe_layout, vsm_mark_pages_shader())
        self.pipe_vsm_gfx = self.vk.create_graphics_pipeline(
            self.pipe_layout,
            vsm_page_vertex_shader(),
            List[UInt32](),
            has_color=False,
            color_format=0,
            depth_format=FORMAT_D32_SFLOAT,
            depth_test=True,
            depth_write=True,
            depth_compare=COMPARE_LESS_OR_EQUAL,
            cull_mode=CULL_MODE_BACK,
            front_face=FRONT_FACE_CW,
        )
        self.pipe_tile_classify = self.vk.create_aaa_compute_pipeline(self.pipe_layout, aaa_visbuffer_tile_classify_shader())
        self.pipe_shade_sky = self.vk.create_aaa_compute_pipeline(self.pipe_layout, aaa_shade_sky_shader(True))
        self.pipe_shade_pbr = self.vk.create_aaa_compute_pipeline(
            self.pipe_layout, aaa_deferred_shade_class_shader(use_rt, AAA_SHADE_CLASS_STANDARD_PBR, True)
        )
        self.pipe_display_tonemap = self.vk.create_aaa_compute_pipeline(self.pipe_layout, aaa_display_tonemap_shader())
        self.pipe_ui_overlay = self.vk.create_aaa_compute_pipeline(self.pipe_layout, aaa_ui_overlay_shader())

        if (
            self.pipe_visbuffer_gfx == 0
            or self.pipe_vsm_mark == 0
            or self.pipe_vsm_gfx == 0
            or self.pipe_tile_classify == 0
            or self.pipe_shade_sky == 0
            or self.pipe_shade_pbr == 0
            or self.pipe_display_tonemap == 0
            or self.pipe_ui_overlay == 0
        ):
            return False

        if not self.staging_ring.init(self.vk, 8 * 1024 * 1024):
            return False

        # Aliased transient Render Targets & Buffers (`aliased_img_heap` + `aliased_buf_heap`)
        if not self._allocate_and_bind_aliased_targets():
            return False

        var hiz_cap_w = max(self.output_w, self.render_w)
        var hiz_cap_h = max(self.output_h, self.render_h)
        self.hiz_mip_levels = compute_hiz_mip_levels(hiz_cap_w, hiz_cap_h)
        self.hiz_img = self.vk.create_image_2d(
            hiz_cap_w,
            hiz_cap_h,
            FORMAT_R32_SFLOAT,
            IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED | IMAGE_USAGE_STORAGE,
            mip_levels=self.hiz_mip_levels,
        )
        self.hiz_mip_views = create_hiz_mip_views(self.vk, self.hiz_img, self.hiz_mip_levels)
        self.vsm_img = self.vk.create_image_2d(
            VSM_PHYS_ATLAS_RES, VSM_PHYS_ATLAS_RES, FORMAT_D32_SFLOAT, IMAGE_USAGE_DEPTH_ATTACHMENT | IMAGE_USAGE_SAMPLED
        )
        self.brdf_lut_img = self.vk.create_image_2d(
            64, 64, FORMAT_R16G16_SFLOAT, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED
        )
        self.ltc_lut_img = self.vk.create_image_2d(
            64, 64, FORMAT_R16G16_SFLOAT, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED
        )
        self.env_cube_img = self.vk.create_image_2d(
            self.env_cube_dim,
            self.env_cube_dim,
            FORMAT_BC6H_UFLOAT,
            IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED,
            mip_levels=self.env_mip_levels,
            cube=True,
        )
        if (
            self.vis_img.image == 0
            or self.depth_img.image == 0
            or self.hiz_img.image == 0
            or self.vsm_img.image == 0
            or self.brdf_lut_img.image == 0
            or self.ltc_lut_img.image == 0
            or self.env_cube_img.image == 0
        ):
            return False

        self.samp_aniso16 = self.vk.create_sampler(linear=True, max_anisotropy=16.0, clamp_to_edge=False, max_lod=16.0)
        self.samp_aniso16_min_lod.clear()
        for m_lod in range(16):
            var ms = self.vk.create_sampler(
                linear=True,
                max_anisotropy=16.0,
                clamp_to_edge=False,
                max_lod=16.0,
                min_lod=Float32(m_lod),
            )
            self.samp_aniso16_min_lod.append(ms)
        self.samp_linear_clamp = self.vk.create_sampler(linear=True, max_anisotropy=1.0, clamp_to_edge=True, max_lod=16.0)
        self.samp_linear_repeat = self.vk.create_sampler(linear=True, max_anisotropy=1.0, clamp_to_edge=False, max_lod=16.0)
        self.samp_nearest = self.vk.create_sampler(linear=False, max_anisotropy=1.0, clamp_to_edge=True, max_lod=16.0)
        if self.samp_aniso16 == 0 or self.samp_linear_clamp == 0 or self.samp_linear_repeat == 0 or self.samp_nearest == 0:
            return False

        # UI Font atlas (Feature 15, owned directly in bindless_images without .copy())
        _ = self.ui_font.load_ttf("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 36, 5)
        var fw = self.ui_font.atlas_width if self.ui_font.atlas_width > 0 else 512
        var fh = self.ui_font.atlas_height if self.ui_font.atlas_height > 0 else 512
        var font_img = self.vk.create_image_2d(
            fw, fh, FORMAT_R8_UNORM, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED
        )
        self.ui_font_atlas_slot = len(self.bindless_images)
        self.bindless_images.append(font_img^)
        self._ensure_bindless_meta(self.ui_font_atlas_slot)
        if self.bindless_images[self.ui_font_atlas_slot].image != 0:
            self.bindless_slot_generations[self.ui_font_atlas_slot] = self._alloc_next_bindless_gen()

        # Allocate true DEVICE_LOCAL Storage Buffers (`cpu_address == 0` where VRAM-only exists)
        var max_pix = max(self.output_w * self.output_h, self.render_w * self.render_h)
        var bda_flags = BUFFER_USAGE_DEVICE_ADDRESS | BUFFER_USAGE_AS_BUILD_INPUT_KHR
        self.buf_vertices = self.vk.create_buffer_device_local(2 * 1024 * 1024, usage=BUFFER_USAGE | BUFFER_USAGE_AS_BUILD_INPUT_KHR, bda=True)
        self.buf_indices = self.vk.create_buffer_device_local(2 * 1024 * 1024, usage=BUFFER_USAGE | BUFFER_USAGE_INDEX | BUFFER_USAGE_AS_BUILD_INPUT_KHR, bda=True)
        self.buf_meshlets = self.vk.create_buffer_device_local(1 * 1024 * 1024)
        self.buf_materials = self.vk.create_buffer_device_local(256 * AAA_MATERIAL_WORDS * 4)
        self.image_history_valid = False
        if not self._build_buffer_layouts(max_pix, False):
            return False
        self.buf_history = self.vk.create_buffer_device_local(self.history_layout.total_bytes())
        self.buf_oit_nodes = self.vk.create_buffer_device_local(gpu_particles_total_oit_words(max_pix, gpu_particles_tile_count(self.render_w, self.render_h)) * 4)
        self.buf_skinning = self.vk.create_buffer_device_local(AAA_SKIN_BUFFER_WORDS * 4)
        self.buf_post_scratch = self.vk.create_buffer_device_local(self.post_scratch_layout.total_bytes())
        self.buf_ldr_readback = self.vk.create_buffer(64 + self.output_w * self.output_h * 4, local=False, cpu_reads=True)
        self.buf_staging = self.vk.create_buffer(8 * 1024 * 1024, local=False)
        self.buf_globals = self.vk.create_buffer(4096, local=False)
        if self.buf_globals.cpu_address != 0:
            _ = external_call["memset", Int](self.buf_globals.cpu_address, Int32(0), self.buf_globals.size)

        # Single-path GPU VSM page table + indirect slab buffer (`SotaShadowGpu`, replaces legacy `ring_vsm_table`)
        if not self.sota_shadow_gpu.init(self.vk, self.pipe_layout):
            self.sota_shadow.gpu_pages = False
            self.sota_shadow.toroidal = False
        _ = self.sota_shadow_gpu.ensure_buffer(self.vk, 64, 1, 1)

        # Ring-Buffered CPU-to-GPU Dynamic Buffers (DEVICE_LOCAL, staged through LinearStagingRing)
        var oit_stage_bytes = (
            AAA_MAX_OIT_PRIMS * 16
            + AAA_MAX_PARTICLE_EMITTERS * AAA_EMITTER_WORDS
            + AAA_MAX_RIBBON_CTRL_PTS * 8
            + AAA_MAX_MESH_PARTICLES * 8
            + 320
        ) * 4
        var vsm_conc = self.vk.has_side_queue()
        for _ in range(FRAMES_IN_FLIGHT):
            var b_glob = self.vk.create_buffer_device_local(AAA_GLOBALS_TOTAL_WORDS * 4, concurrent=vsm_conc)
            var b_inst = self.vk.create_buffer_device_local(self.max_instances * AAA_INSTANCE_WORDS * 4)
            var b_ind = self.vk.create_buffer_device_local(64 + self.max_draws * 20)
            var b_am_ind = self.vk.create_buffer_device_local(64 + SOTA_E_ROUTE_MAX_DRAWS * 20)
            var b_out_ind = self.vk.create_buffer_device_local(64 + SOTA_E_ROUTE_MAX_DRAWS * 20)
            var b_clust = self.vk.create_buffer_device_local(AAA_CLUSTER_BUFFER_WORDS * 4)
            var sc_min_bytes = (AAA_SURFCACHE_MAX_INSTANCES + self.max_surfcache_tris) * 16
            var wrc_min_bytes = (SOTA_GI_BASE + SOTA_GI_CTRL_WORDS + 2 * SOTA_GI_MAX_PROBES * SOTA_GI_PROBE_WORDS) * 4
            var b_sc = self.vk.create_buffer_device_local(max(sc_min_bytes, wrc_min_bytes))
            var b_wrc_ctrl = self.vk.create_buffer(SOTA_GI_CTRL_WORDS * 4, local=False)
            if b_wrc_ctrl.cpu_address != 0:
                _ = external_call["memset", Int](b_wrc_ctrl.cpu_address, Int32(0), b_wrc_ctrl.size)
            var b_oit_st = self.vk.create_buffer(oit_stage_bytes, local=False)
            if b_oit_st.cpu_address != 0:
                _ = external_call["memset", Int](b_oit_st.cpu_address, Int32(0), b_oit_st.size)
            var b_dp = self.vk.create_buffer_device_local(self.draw_pairs_cap * 8)
            var b_dp_a = self.vk.create_buffer_device_local(SOTA_E_ROUTE_MAX_DRAWS * 8)
            var b_dp_o = self.vk.create_buffer_device_local(SOTA_E_ROUTE_MAX_DRAWS * 8)
            self.ring_globals.append(b_glob^)
            self.ring_instances.append(b_inst^)
            self.ring_indirect.append(b_ind^)
            self.ring_alphamask_indirect.append(b_am_ind^)
            self.ring_outline_indirect.append(b_out_ind^)
            self.ring_clusters.append(b_clust^)
            self.ring_surfcache.append(b_sc^)
            self.ring_wrc_ctrl_staging.append(b_wrc_ctrl^)
            self.ring_oit_staging.append(b_oit_st^)
            self.ring_draw_pairs.append(b_dp^)
            self.ring_draw_pairs_alpha.append(b_dp_a^)
            self.ring_draw_pairs_outline.append(b_dp_o^)
            if self.vk.has_ray_query:
                var b_as = self.vk.create_buffer_device_local(self.max_instances * 64, usage=BUFFER_USAGE | bda_flags, bda=True)
                var tlas = VulkanAccelStruct()
                var init_inst_da = self.vk.buffer_device_address(b_as)
                _ = ensure_tlas_capacity_mixed_opaque(self.vk, tlas, init_inst_da, self.max_instances, self.buf_as_scratch)
                self.ring_as_instances.append(b_as^)
                self.ring_tlas.append(tlas^)
            self.frame_fences.append(0)
            self.slot_prof_pairs.append(List[Tuple[String, Int]]())
            self.slot_frame_q.append(-1)
            self.slot_has_pending_queries.append(False)
            self.slot_query_frame_index.append(0)
            self.slot_query_cpu_ticks.append(UInt64(0))

        self.buf_instances = GpuBuffer(0, self.ring_instances[0].size, 0, 0)
        self.buf_indirect = GpuBuffer(0, self.ring_indirect[0].size, 0, 0)
        self.buf_alphamask_indirect = GpuBuffer(0, self.ring_alphamask_indirect[0].size, 0, 0)
        self.buf_outline_indirect = GpuBuffer(0, self.ring_outline_indirect[0].size, 0, 0)
        self.buf_clusters = GpuBuffer(0, self.ring_clusters[0].size, 0, 0)
        self.buf_surfcache = GpuBuffer(0, self.ring_surfcache[0].size, 0, 0)
        if self.vk.has_ray_query and len(self.ring_tlas) > 0:
            self.frame_tlas.handle = self.ring_tlas[0].handle

        if self.buf_ldr_readback.cpu_address != 0:
            _ = external_call["memset", Int](self.buf_ldr_readback.cpu_address, Int32(0), self.buf_ldr_readback.size)

        # Bind Storage Buffers and Samplers across all descriptor sets (`desc_sets`, `desc_sets_alpha`, `desc_sets_outline`)
        for slot in range(FRAMES_IN_FLIGHT):
            var ds = self.desc_sets[slot]
            self.vk.write_descriptor(ds, BIND_AAA_VERTICES, self.buf_vertices)
            self.vk.write_descriptor(ds, BIND_AAA_INDICES, self.buf_indices)
            self.vk.write_descriptor(ds, BIND_AAA_MESHLETS, self.buf_meshlets)
            self.vk.write_descriptor(ds, BIND_AAA_INSTANCES, self.ring_instances[slot])
            self.vk.write_descriptor(ds, BIND_AAA_MATERIALS, self.buf_materials)
            self.vk.write_descriptor(ds, BIND_AAA_INDIRECT, self.ring_indirect[slot])
            self.vk.write_descriptor(ds, BIND_AAA_GLOBALS, self.ring_globals[slot])
            self.vk.write_descriptor(ds, BIND_AAA_HDR_OUT, self.buf_hdr_out)
            self.vk.write_descriptor(ds, BIND_AAA_HISTORY, self.buf_history)
            if self.sota_shadow_gpu.buf.size > 0:
                self.vk.write_descriptor(ds, BIND_AAA_VSM_TABLE, self.sota_shadow_gpu.buf)
            self.vk.write_descriptor(ds, BIND_AAA_SURFCACHE, self.ring_surfcache[slot])
            self.vk.write_descriptor(ds, BIND_AAA_OIT_NODES, self.buf_oit_nodes)
            self.vk.write_descriptor(ds, BIND_AAA_CLUSTERS, self.ring_clusters[slot])
            self.vk.write_descriptor(ds, BIND_AAA_SKINNING, self.buf_skinning)
            self.vk.write_descriptor(ds, BIND_AAA_POST_SCRATCH, self.buf_post_scratch)
            self.vk.write_descriptor(ds, BIND_AAA_DRAW_PAIRS, self.ring_draw_pairs[slot])
            self.vk.write_descriptor(ds, BIND_AAA_FLVM_PAGE_POOL, self.buf_post_scratch)
            self.vk.write_descriptor(ds, BIND_AAA_FLVM_RESIDENCY, self.buf_oit_nodes)

            self.vk.write_aaa_texture(ds, BIND_AAA_VIS_TEX, 0, self.samp_nearest, self.vis_img.view)
            self.vk.write_aaa_texture(ds, BIND_AAA_DEPTH_TEX, 0, self.samp_linear_clamp, self.depth_img.view)
            self.vk.write_aaa_texture(ds, BIND_AAA_VSM_TEX, 0, self.samp_linear_clamp, self.vsm_img.view)
            self.vk.write_aaa_texture(ds, BIND_AAA_ENV_CUBE, 0, self.samp_linear_clamp, self.env_cube_img.view)
            self.vk.write_aaa_texture(ds, BIND_AAA_BRDF_LUT, 0, self.samp_linear_clamp, self.brdf_lut_img.view)
            self.vk.write_aaa_texture(ds, BIND_AAA_LTC_LUT, 0, self.samp_linear_clamp, self.ltc_lut_img.view)

            var ds_a = self.desc_sets_alpha[slot]
            self.vk.write_descriptor(ds_a, BIND_AAA_VERTICES, self.buf_vertices)
            self.vk.write_descriptor(ds_a, BIND_AAA_INDICES, self.buf_indices)
            self.vk.write_descriptor(ds_a, BIND_AAA_MESHLETS, self.buf_meshlets)
            self.vk.write_descriptor(ds_a, BIND_AAA_INSTANCES, self.ring_instances[slot])
            self.vk.write_descriptor(ds_a, BIND_AAA_MATERIALS, self.buf_materials)
            self.vk.write_descriptor(ds_a, BIND_AAA_INDIRECT, self.ring_alphamask_indirect[slot])
            self.vk.write_descriptor(ds_a, BIND_AAA_GLOBALS, self.ring_globals[slot])
            self.vk.write_descriptor(ds_a, BIND_AAA_SKINNING, self.buf_skinning)
            self.vk.write_descriptor(ds_a, BIND_AAA_DRAW_PAIRS, self.ring_draw_pairs_alpha[slot])

            var ds_o = self.desc_sets_outline[slot]
            self.vk.write_descriptor(ds_o, BIND_AAA_VERTICES, self.buf_vertices)
            self.vk.write_descriptor(ds_o, BIND_AAA_INDICES, self.buf_indices)
            self.vk.write_descriptor(ds_o, BIND_AAA_MESHLETS, self.buf_meshlets)
            self.vk.write_descriptor(ds_o, BIND_AAA_INSTANCES, self.ring_instances[slot])
            self.vk.write_descriptor(ds_o, BIND_AAA_MATERIALS, self.buf_materials)
            self.vk.write_descriptor(ds_o, BIND_AAA_INDIRECT, self.ring_outline_indirect[slot])
            self.vk.write_descriptor(ds_o, BIND_AAA_GLOBALS, self.ring_globals[slot])
            self.vk.write_descriptor(ds_o, BIND_AAA_SKINNING, self.buf_skinning)
            self.vk.write_descriptor(ds_o, BIND_AAA_DRAW_PAIRS, self.ring_draw_pairs_outline[slot])

            if slot < len(self.desc_sets_packed):
                var ds_p = self.desc_sets_packed[slot]
                self.vk.write_descriptor(ds_p, BIND_AAA_VERTICES, self.buf_vertices)
                self.vk.write_descriptor(ds_p, BIND_AAA_INDICES, self.buf_indices)
                self.vk.write_descriptor(ds_p, BIND_AAA_MESHLETS, self.buf_meshlets)
                self.vk.write_descriptor(ds_p, BIND_AAA_INSTANCES, self.ring_instances[slot])
                self.vk.write_descriptor(ds_p, BIND_AAA_MATERIALS, self.buf_materials)
                self.vk.write_descriptor(ds_p, BIND_AAA_INDIRECT, self.ring_indirect[slot])
                self.vk.write_descriptor(ds_p, BIND_AAA_GLOBALS, self.ring_globals[slot])
                self.vk.write_descriptor(ds_p, BIND_AAA_HDR_OUT, self.buf_hdr_out)
                self.vk.write_descriptor(ds_p, BIND_AAA_HISTORY, self.buf_history)
                if self.sota_shadow_gpu.buf.size > 0:
                    self.vk.write_descriptor(ds_p, BIND_AAA_VSM_TABLE, self.sota_shadow_gpu.buf)
                self.vk.write_descriptor(ds_p, BIND_AAA_SURFCACHE, self.ring_surfcache[slot])
                self.vk.write_descriptor(ds_p, BIND_AAA_OIT_NODES, self.buf_oit_nodes)
                self.vk.write_descriptor(ds_p, BIND_AAA_CLUSTERS, self.ring_clusters[slot])
                self.vk.write_descriptor(ds_p, BIND_AAA_SKINNING, self.buf_skinning)
                self.vk.write_descriptor(ds_p, BIND_AAA_POST_SCRATCH, self.buf_post_scratch)
                self.vk.write_descriptor(ds_p, BIND_AAA_DRAW_PAIRS, self.ring_draw_pairs[slot])
                self.vk.write_descriptor(ds_p, BIND_AAA_FLVM_PAGE_POOL, self.buf_post_scratch)
                self.vk.write_descriptor(ds_p, BIND_AAA_FLVM_RESIDENCY, self.buf_oit_nodes)
                self.vk.write_aaa_texture(ds_p, BIND_AAA_VIS_TEX, 0, self.samp_nearest, self.vis_img.view)
                self.vk.write_aaa_texture(ds_p, BIND_AAA_DEPTH_TEX, 0, self.samp_linear_clamp, self.depth_img.view)
                self.vk.write_aaa_texture(ds_p, BIND_AAA_VSM_TEX, 0, self.samp_linear_clamp, self.vsm_img.view)
                self.vk.write_aaa_texture(ds_p, BIND_AAA_ENV_CUBE, 0, self.samp_linear_clamp, self.env_cube_img.view)
                self.vk.write_aaa_texture(ds_p, BIND_AAA_BRDF_LUT, 0, self.samp_linear_clamp, self.brdf_lut_img.view)
                self.vk.write_aaa_texture(ds_p, BIND_AAA_LTC_LUT, 0, self.samp_linear_clamp, self.ltc_lut_img.view)
        self.vk.write_aaa_texture(self.desc_set, BIND_AAA_ENV_CUBE, 0, self.samp_linear_clamp, self.env_cube_img.view)
        self.vk.write_aaa_texture(self.desc_set, BIND_AAA_BRDF_LUT, 0, self.samp_linear_clamp, self.brdf_lut_img.view)
        self.vk.write_aaa_texture(self.desc_set, BIND_AAA_LTC_LUT, 0, self.samp_linear_clamp, self.ltc_lut_img.view)
        bind_hiz_mip_views_to_sets(self.vk, self.desc_sets, self.hiz_mip_views, self.hiz_mip_binding_base)

        # Bake & Upload 64x64 RG16F Split-Sum BRDF LUT + 64x64 RG16F Heitz LTC LUT!
        var lut_bytes = bake_split_sum_brdf_lut_rg16f(64, 128)
        var ltc_bytes = bake_ltc_lut_rg16f(64)
        var ltc_st_off = (len(lut_bytes) + 63) & ~63
        _ = external_call["memcpy", Int](self.buf_staging.cpu_address, Int(lut_bytes.unsafe_ptr()), len(lut_bytes))
        _ = external_call["memcpy", Int](self.buf_staging.cpu_address + ltc_st_off, Int(ltc_bytes.unsafe_ptr()), len(ltc_bytes))
        _ = len(lut_bytes)
        _ = len(ltc_bytes)

        self._wait_cmd_slot0()
        if not self.vk.begin_commands(0):
            return False
        # Zero-initialize DEVICE_LOCAL persistent SSBOs on GPU timeline
        self.vk.fill_buffer(0, self.buf_history, 0, self.buf_history.size, 0)
        self.vk.fill_buffer(0, self.buf_oit_nodes, 0, self.buf_oit_nodes.size, 0)
        self.vk.fill_buffer(0, self.buf_skinning, 0, self.buf_skinning.size, 0)
        self.vk.fill_buffer(0, self.buf_post_scratch, 0, self.buf_post_scratch.size, 0)
        for slot in range(FRAMES_IN_FLIGHT):
            self.vk.fill_buffer(0, self.ring_globals[slot], 0, self.ring_globals[slot].size, 0)
            self.vk.fill_buffer(0, self.ring_clusters[slot], 0, self.ring_clusters[slot].size, 0)
            self.vk.fill_buffer(0, self.ring_surfcache[slot], 0, self.ring_surfcache[slot].size, 0)
        self.vk.memory_barrier2(
            0, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_TRANSFER | PIPELINE_COMPUTE, Int(ACCESS_TRANSFER_READ | ACCESS_SHADER_READ)
        )

        self.vk.transition_image(0, self.brdf_lut_img, LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
        self.vk.upload_image_mip(0, self.brdf_lut_img, self.buf_staging, 0, 0, 64, 64)
        self.vk.transition_image(0, self.brdf_lut_img, LAYOUT_SHADER_READ_ONLY, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ)

        self.vk.transition_image(0, self.ltc_lut_img, LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
        self.vk.upload_image_mip(0, self.ltc_lut_img, self.buf_staging, ltc_st_off, 0, 64, 64)
        self.vk.transition_image(0, self.ltc_lut_img, LAYOUT_SHADER_READ_ONLY, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ)

        # Initialize Depth & VSM Atlas to valid `SHADER_READ_ONLY` layouts
        self.vk.transition_image(0, self.vis_img, LAYOUT_COLOR_ATTACHMENT, PIPELINE_TOP, 0, PIPELINE_COLOR_ATTACHMENT_OUTPUT, ACCESS_COLOR_ATTACHMENT_WRITE)
        self.vk.transition_image(0, self.depth_img, LAYOUT_DEPTH_ATTACHMENT, PIPELINE_TOP, 0, PIPELINE_EARLY_FRAGMENT_TESTS, ACCESS_DEPTH_ATTACHMENT_WRITE)
        self.vk.begin_rendering(0, 0, 0, self.vis_img.width, self.vis_img.height, True, self.vis_img.view, True, 0, 0, True, self.depth_img.view, True, 0.0)
        self.vk.end_rendering(0)
        self.vk.transition_image(0, self.vis_img, LAYOUT_SHADER_READ_ONLY, PIPELINE_COLOR_ATTACHMENT_OUTPUT, ACCESS_COLOR_ATTACHMENT_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ)
        self.vk.transition_image(0, self.depth_img, LAYOUT_SHADER_READ_ONLY, PIPELINE_LATE_FRAGMENT_TESTS, ACCESS_DEPTH_ATTACHMENT_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ)
        self.vk.transition_image(0, self.hiz_img, LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
        var hz_w = self.hiz_img.width
        var hz_h = self.hiz_img.height
        for m in range(self.hiz_mip_levels):
            self.vk.upload_image_mip(0, self.hiz_img, self.buf_post_scratch, AAA_POST_BLOOM_BASE * 4, m, hz_w, hz_h)
            hz_w = max(1, hz_w >> 1)
            hz_h = max(1, hz_h >> 1)
        self.vk.transition_image(0, self.hiz_img, LAYOUT_SHADER_READ_ONLY, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ)
        self.hiz_valid = False

        self.vk.transition_image(0, self.vsm_img, LAYOUT_DEPTH_ATTACHMENT, PIPELINE_TOP, 0, PIPELINE_EARLY_FRAGMENT_TESTS, ACCESS_DEPTH_ATTACHMENT_WRITE)
        self.vk.begin_rendering(0, 0, 0, VSM_PHYS_ATLAS_RES, VSM_PHYS_ATLAS_RES, False, 0, False, 0, 0, True, self.vsm_img.view, True, 1.0)
        self.vk.end_rendering(0)
        self.vk.transition_image(0, self.vsm_img, LAYOUT_SHADER_READ_ONLY, PIPELINE_LATE_FRAGMENT_TESTS, ACCESS_DEPTH_ATTACHMENT_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ)

        # Upload initial UI font atlas if valid
        if self.ui_font.valid and self.ui_font_atlas_slot >= 0 and self.bindless_images[self.ui_font_atlas_slot].image != 0:
            var atlas_bytes = len(self.ui_font.atlas)
            var font_st_off = (ltc_st_off + len(ltc_bytes) + 63) & ~63
            self.ensure_staging_capacity(font_st_off + atlas_bytes)
            _ = external_call["memcpy", Int](self.buf_staging.cpu_address + font_st_off, Int(self.ui_font.atlas.unsafe_ptr()), atlas_bytes)
            self.vk.transition_image(0, self.bindless_images[self.ui_font_atlas_slot], LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
            self.vk.upload_image_subregion(0, self.bindless_images[self.ui_font_atlas_slot], self.buf_staging, font_st_off, 0, 0, self.ui_font.atlas_width, self.ui_font.atlas_height)
            self.vk.transition_image(0, self.bindless_images[self.ui_font_atlas_slot], LAYOUT_SHADER_READ_ONLY, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ)
            self.ui_font.mark_clean()

        if self.vk.has_ray_query and len(self.ring_tlas) > 0:
            for slot in range(FRAMES_IN_FLIGHT):
                if self.ring_tlas[slot].handle != 0:
                    var inst_da = self.vk.buffer_device_address(self.ring_as_instances[slot])
                    record_build_tlas_mixed_opaque(self.vk, 0, self.ring_tlas[slot], inst_da, 0, self.buf_as_scratch)
                    self.vk.memory_barrier2(
                        0,
                        PIPELINE_AS_BUILD_KHR,
                        Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                        PIPELINE_AS_BUILD_KHR | PIPELINE_COMPUTE,
                        Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
                    )

        var init_fence = self.vk.submit(0)
        if init_fence == 0 or not self.vk.wait(init_fence):
            return False

        if self.vk.has_ray_query and len(self.ring_tlas) > 0:
            for slot in range(FRAMES_IN_FLIGHT):
                if self.ring_tlas[slot].handle != 0:
                    self.vk.write_aaa_tlas(self.desc_sets[slot], BIND_AAA_TLAS, self.ring_tlas[slot].handle)
                    if slot < len(self.desc_sets_packed):
                        self.vk.write_aaa_tlas(self.desc_sets_packed[slot], BIND_AAA_TLAS, self.ring_tlas[slot].handle)

        # Upload default BC6H Golden-Hour / Sky IBL + White dummy BC7 texture at bindless[1]
        self.upload_ibl_environment(
            bake_bc6h_ibl_cubemap_and_sh9(
                SkyDomeParams(uniform_furnace=False),
                base_dim=self.env_cube_dim,
                mip_levels=self.env_mip_levels,
            )
        )
        var font_view = self.bindless_images[self.ui_font_atlas_slot].view if self.ui_font_atlas_slot >= 0 else 0
        if font_view != 0:
            for ds_i in range(len(self.desc_sets)):
                self.vk.write_aaa_texture(
                    self.desc_sets[ds_i],
                    BIND_AAA_BINDLESS_TEX,
                    self.ui_font_atlas_slot,
                    self.samp_linear_clamp,
                    font_view,
                )
        var white_px = List[UInt32](length=16, fill=0xFFFFFFFF)
        var white_slot = self.upload_bc7_texture(white_px, 4, 4, srgb=False, generate_mips=False)
        self.fallback_white_slot = white_slot
        if white_slot >= 0 and white_slot < len(self.bindless_images):
            var fallback_view = self.bindless_images[white_slot].view
            if font_view == 0 and self.ui_font_atlas_slot >= 0:
                for ds_i in range(len(self.desc_sets)):
                    self.vk.write_aaa_texture(
                        self.desc_sets[ds_i],
                        BIND_AAA_BINDLESS_TEX,
                        self.ui_font_atlas_slot,
                        self.samp_aniso16,
                        fallback_view,
                    )
            var prefill_end = min(256, AAA_MAX_BINDLESS)
            for s_idx in range(len(self.bindless_images), prefill_end):
                for ds_i in range(len(self.desc_sets)):
                    self.vk.write_aaa_texture(self.desc_sets[ds_i], BIND_AAA_BINDLESS_TEX, s_idx, self.samp_aniso16, fallback_view)
                    if ds_i < len(self.desc_sets_alpha):
                        self.vk.write_aaa_texture(self.desc_sets_alpha[ds_i], BIND_AAA_BINDLESS_TEX, s_idx, self.samp_aniso16, fallback_view)
                    if ds_i < len(self.desc_sets_packed):
                        self.vk.write_aaa_texture(self.desc_sets_packed[ds_i], BIND_AAA_BINDLESS_TEX, s_idx, self.samp_aniso16, fallback_view)

        # Flint v9 single-path SOTA GPU subsystems: GPU SotaAtmosphere, SotaGeometryGpu, SotaEGpuDriven
        _ = self.sota_atmo.create_pipelines(self.vk, self.pipe_layout)
        var init_ml_cap = max(1024, self.buf_meshlets.size // (AAA_MESHLET_WORDS * 4))
        _ = self.sota_geom.init(
            self.vk,
            FRAMES_IN_FLIGHT,
            max(self.output_w, self.render_w),
            max(self.output_h, self.render_h),
            init_ml_cap,
            self.buf_meshlets,
            self.ring_instances,
            self.ring_indirect,
            self.ring_globals,
            self.buf_occluded_candidates,
            self.buf_indirect_phase2,
            self.ring_draw_pairs,
            self.depth_img.view,
            self.samp_nearest,
        )
        if self.render_w != self.output_w or self.render_h != self.output_h:
            _ = self.sota_geom.update_hiz_viewport(self.render_w, self.render_h)
        if self.sota_e.init(
            self.vk,
            self.sota_geom,
            FRAMES_IN_FLIGHT,
            self.buf_meshlets,
            self.ring_instances,
            self.ring_alphamask_indirect,
            self.ring_outline_indirect,
            self.ring_globals,
            self.buf_occluded_candidates,
            self.depth_img.view,
            self.samp_nearest,
        ):
            for f in range(FRAMES_IN_FLIGHT):
                self.vk.write_descriptor(self.sota_e.sets_alpha[f], SOTA_BIND_DRAW_PAIRS, self.ring_draw_pairs_alpha[f])
                self.vk.write_descriptor(self.sota_e.sets_outline[f], SOTA_BIND_DRAW_PAIRS, self.ring_draw_pairs_outline[f])

        self._bind_render_graph_persistent_buffers(0)
        return True

    def set_pane_viewport_extent(mut self, w: Int, h: Int):
        """Sets dynamic pane viewport-scissor override `(w, h)` (Flint v13 #100) so secondary Studio
        panes rasterize, shade, and post-process at actual pane resolution without resizing main attachments."""
        if w <= 0 or h <= 0:
            self.pane_scissor_w = 0
            self.pane_scissor_h = 0
            return
        self.pane_scissor_w = min(w, self.output_w) if self.output_w > 0 else w
        self.pane_scissor_h = min(h, self.output_h) if self.output_h > 0 else h

    def clear_pane_viewport_extent(mut self):
        """Restores full-attachment rendering extent after a secondary pane render (Flint v13 #100)."""
        self.pane_scissor_w = 0
        self.pane_scissor_h = 0

    def effective_render_w(self) -> Int:
        if self.pane_scissor_w > 0 and self.render_w > 0:
            return max(1, min(self.pane_scissor_w, self.render_w))
        return self.render_w

    def effective_render_h(self) -> Int:
        if self.pane_scissor_h > 0 and self.render_h > 0:
            return max(1, min(self.pane_scissor_h, self.render_h))
        return self.render_h

    def effective_output_w(self) -> Int:
        if self.pane_scissor_w > 0 and self.output_w > 0:
            return max(1, min(self.pane_scissor_w, self.output_w))
        return self.output_w

    def effective_output_h(self) -> Int:
        if self.pane_scissor_h > 0 and self.output_h > 0:
            return max(1, min(self.pane_scissor_h, self.output_h))
        return self.output_h

    def resize(mut self, width: Int, height: Int, preserve_tsr4_history: Bool = False) -> Bool:
        """Recreates all resolution-dependent render targets, aliased heaps, Hi-Z pyramid, and storage buffers cleanly."""
        if not self.active or self.vk.device == 0:
            return False
        var new_out_w = max(16, width)
        var new_out_h = max(16, height)
        var new_ren_w = max(8, Int(Float32(new_out_w) * self.tsr_scale + Float32(0.5)))
        var new_ren_h = max(8, Int(Float32(new_out_h) * self.tsr_scale + Float32(0.5)))
        if (
            new_out_w == self.output_w
            and new_out_h == self.output_h
            and new_ren_w == self.render_w
            and new_ren_h == self.render_h
        ):
            self.swapchain_out_of_date = False
            return True

        self._retire_pending_frame()
        self.vk.wait_idle()
        for i in range(len(self.frame_fences)):
            self.frame_fences[i] = 0
            self._flush_slot_retirements(i)
        for i in range(len(self.staging_ring.slot_buffers)):
            self.staging_ring.reset_slot(self.vk, i)
        self.prev_submitted_fence = 0
        for i in range(len(self.slot_has_pending_queries)):
            self.slot_has_pending_queries[i] = False
            self.slot_prof_pairs[i].clear()
            self.slot_frame_q[i] = -1
            if i < len(self.slot_query_frame_index):
                self.slot_query_frame_index[i] = 0
            if i < len(self.slot_query_cpu_ticks):
                self.slot_query_cpu_ticks[i] = UInt64(0)
        self.pending_slot = -1
        self.pending_prof_pairs.clear()
        self.pending_frame_q = -1
        self.pending_query_frame_index = 0
        self.pending_query_cpu_ticks = UInt64(0)
        self.readback_ready_slot = 0

        self._free_aliased_targets()
        destroy_image_mip_views(self.vk, self.hiz_mip_views)
        self.vk.destroy_image(self.hiz_img)
        self.vk.destroy_buffer(self.buf_history)
        self.vk.destroy_buffer(self.buf_oit_nodes)
        self.vk.destroy_buffer(self.buf_post_scratch)
        self.vk.destroy_buffer(self.buf_ldr_readback)
        self.buf_ldr_readback.cpu_address = 0
        for i in range(len(self.readback_extra)):
            self.vk.destroy_buffer(self.readback_extra[i])
        self.readback_extra.clear()

        self.output_w = new_out_w
        self.output_h = new_out_h
        self.render_w = new_ren_w
        self.render_h = new_ren_h
        var max_pix = max(self.output_w * self.output_h, self.render_w * self.render_h)

        if not self._allocate_and_bind_aliased_targets():
            return False
        var hiz_cap_w = max(self.output_w, self.render_w)
        var hiz_cap_h = max(self.output_h, self.render_h)
        self.hiz_mip_levels = compute_hiz_mip_levels(hiz_cap_w, hiz_cap_h)
        self.hiz_img = self.vk.create_image_2d(
            hiz_cap_w,
            hiz_cap_h,
            FORMAT_R32_SFLOAT,
            IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED | IMAGE_USAGE_STORAGE,
            mip_levels=self.hiz_mip_levels,
        )
        self.hiz_mip_views = create_hiz_mip_views(self.vk, self.hiz_img, self.hiz_mip_levels)
        if self.vis_img.image == 0 or self.depth_img.image == 0 or self.hiz_img.image == 0:
            return False

        self.image_history_valid = False
        self.fft_ocean_h0_uploaded = False
        self.pt_sample_index = 0
        self.pt_accum_state_hash = UInt64(0)
        var need_bf_resize = (
            self.enable_restir_di
            or self.enable_restir_gi
            or self.enable_neural_nrc
            or self.cloud_shadow_strength > Float32(0.001)
            or self.enable_fft_ocean
            or self.enable_2dgs_surfels
            or self.enable_rt_caustics
            or self.enable_weather_surface
        )
        if not self._build_buffer_layouts(max_pix, need_bf_resize, self.enable_path_tracer):
            return False
        self.buf_history = self.vk.create_buffer_device_local(self.history_layout.total_bytes())
        self.buf_oit_nodes = self.vk.create_buffer_device_local(gpu_particles_total_oit_words(max_pix, gpu_particles_tile_count(self.render_w, self.render_h)) * 4)
        self.buf_post_scratch = self.vk.create_buffer_device_local(self.post_scratch_layout.total_bytes())
        self.buf_ldr_readback = self.vk.create_buffer(64 + self.output_w * self.output_h * 4, local=False, cpu_reads=True)

        if self.buf_ldr_readback.cpu_address != 0:
            _ = external_call["memset", Int](self.buf_ldr_readback.cpu_address, Int32(0), self.buf_ldr_readback.size)

        for slot in range(FRAMES_IN_FLIGHT):
            var ds = self.desc_sets[slot]
            self.vk.write_descriptor(ds, BIND_AAA_HDR_OUT, self.buf_hdr_out)
            self.vk.write_descriptor(ds, BIND_AAA_HISTORY, self.buf_history)
            self.vk.write_descriptor(ds, BIND_AAA_OIT_NODES, self.buf_oit_nodes)
            self.vk.write_descriptor(ds, BIND_AAA_POST_SCRATCH, self.buf_post_scratch)
            if slot < len(self.desc_sets_packed):
                self.vk.write_descriptor(self.desc_sets_packed[slot], BIND_AAA_HDR_OUT, self.buf_hdr_out)
                self.vk.write_descriptor(self.desc_sets_packed[slot], BIND_AAA_HISTORY, self.buf_history)
                self.vk.write_descriptor(self.desc_sets_packed[slot], BIND_AAA_POST_SCRATCH, self.buf_post_scratch)
                self.vk.write_aaa_texture(self.desc_sets_packed[slot], BIND_AAA_VIS_TEX, 0, self.samp_nearest, self.vis_img.view)
                self.vk.write_aaa_texture(self.desc_sets_packed[slot], BIND_AAA_DEPTH_TEX, 0, self.samp_linear_clamp, self.depth_img.view)
            self.vk.write_aaa_texture(ds, BIND_AAA_VIS_TEX, 0, self.samp_nearest, self.vis_img.view)
            self.vk.write_aaa_texture(ds, BIND_AAA_DEPTH_TEX, 0, self.samp_linear_clamp, self.depth_img.view)
            if slot < len(self.nrc_desc_sets):
                self._sync_nrc_desc_set(slot)
        bind_hiz_mip_views_to_sets(self.vk, self.desc_sets, self.hiz_mip_views, self.hiz_mip_binding_base)

        self._wait_cmd_slot0()
        if not self.vk.begin_commands(0):
            return False
        self.vk.fill_buffer(0, self.buf_history, 0, self.buf_history.size, 0)
        self.vk.fill_buffer(0, self.buf_oit_nodes, 0, self.buf_oit_nodes.size, 0)
        self.vk.fill_buffer(0, self.buf_post_scratch, 0, self.buf_post_scratch.size, 0)
        self.vk.memory_barrier2(
            0, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_TRANSFER | PIPELINE_COMPUTE, Int(ACCESS_TRANSFER_READ | ACCESS_SHADER_READ)
        )
        self.vk.transition_image(0, self.vis_img, LAYOUT_COLOR_ATTACHMENT, PIPELINE_TOP, 0, PIPELINE_COLOR_ATTACHMENT_OUTPUT, ACCESS_COLOR_ATTACHMENT_WRITE)
        self.vk.transition_image(0, self.depth_img, LAYOUT_DEPTH_ATTACHMENT, PIPELINE_TOP, 0, PIPELINE_EARLY_FRAGMENT_TESTS, ACCESS_DEPTH_ATTACHMENT_WRITE)
        self.vk.begin_rendering(0, 0, 0, self.vis_img.width, self.vis_img.height, True, self.vis_img.view, True, 0, 0, True, self.depth_img.view, True, 0.0)
        self.vk.end_rendering(0)
        self.vk.transition_image(0, self.vis_img, LAYOUT_SHADER_READ_ONLY, PIPELINE_COLOR_ATTACHMENT_OUTPUT, ACCESS_COLOR_ATTACHMENT_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ)
        self.vk.transition_image(0, self.depth_img, LAYOUT_SHADER_READ_ONLY, PIPELINE_LATE_FRAGMENT_TESTS, ACCESS_DEPTH_ATTACHMENT_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ)
        self.vk.transition_image(0, self.hiz_img, LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
        var hz_w = self.hiz_img.width
        var hz_h = self.hiz_img.height
        for m in range(self.hiz_mip_levels):
            self.vk.upload_image_mip(0, self.hiz_img, self.buf_post_scratch, AAA_POST_BLOOM_BASE * 4, m, hz_w, hz_h)
            hz_w = max(1, hz_w >> 1)
            hz_h = max(1, hz_h >> 1)
        self.vk.transition_image(0, self.hiz_img, LAYOUT_SHADER_READ_ONLY, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ)
        var rf = self.vk.submit(0)
        if rf == 0 or not self.vk.wait(rf):
            return False

        self.has_prev_vp = False if not preserve_tsr4_history else self.has_prev_vp
        self.spec_reblur_valid_frames = 0
        self.froxel_valid_frames = 0
        self.hiz_valid = False
        var keep_tsr4_hist = (
            preserve_tsr4_history
            and self.tsr4_hist_a.image != 0
            and self.tsr4_hist_a.width == self.output_w
            and self.tsr4_hist_a.height == self.output_h
        )
        if not keep_tsr4_hist:
            self.tsr4_history_valid = False
            self._destroy_tsr4_images()
        else:
            if self.tsr4_cur_img.image != 0 and self.tsr4_cur_img.suballoc_block != -2:
                self.vk.destroy_image(self.tsr4_cur_img)
            self.tsr4_cur_img = VulkanImage()
            if self.tsr4_meta_img.image != 0 and self.tsr4_meta_img.suballoc_block != -2:
                self.vk.destroy_image(self.tsr4_meta_img)
            self.tsr4_meta_img = VulkanImage()
        self.sota_ml.skipped()
        if self.sota_geom.active:
            self.sota_geom.invalidate_hiz()
            self.sota_geom.rebind_draws(
                self.vk,
                self.ring_indirect,
                self.buf_indirect_phase2,
                self.buf_occluded_candidates,
                self.ring_draw_pairs,
                self.depth_img.view,
                self.samp_nearest,
            )
            if self.sota_e.active:
                for slot in range(len(self.sota_e.sets_alpha)):
                    self.vk.write_aaa_texture(self.sota_e.sets_alpha[slot], SOTA_BIND_DEPTH, 0, self.samp_nearest, self.depth_img.view)
                    self.vk.write_aaa_texture(self.sota_e.sets_outline[slot], SOTA_BIND_DEPTH, 0, self.samp_nearest, self.depth_img.view)
        self.swapchain_out_of_date = False
        self._bind_render_graph_persistent_buffers(0)
        return True

    # ========================================================================
    # Asset Registration: Bindless BC7 / BC5 / BC6H Textures, Meshes & BLAS
    # ========================================================================

    def ensure_staging_capacity(mut self, required_bytes: Int):
        """Ensures buf_staging has at least required_bytes, growing dynamically."""
        if required_bytes <= self.buf_staging.size:
            return
        var old_size = self.buf_staging.size
        var new_cap = max(old_size * 2, required_bytes)
        new_cap = (new_cap + 65535) & (~65535)
        var new_buf = self.vk.create_buffer(new_cap, local=False)
        if self.buf_staging.cpu_address != 0 and new_buf.cpu_address != 0 and old_size > 0:
            _ = external_call["memcpy", Int](new_buf.cpu_address, self.buf_staging.cpu_address, old_size)
        self.vk.destroy_buffer(self.buf_staging)
        self.buf_staging = new_buf^

    def upload_ibl_environment(mut self, ibl: BakedIblEnvironment, clear_sky_anchors: Bool = True):
        if (
            self.vk.device == 0
            or self.env_cube_img.image == 0
            or ibl.base_dim <= 0
            or ibl.base_dim != self.env_cube_dim
            or ibl.mip_levels <= 0
            or ibl.mip_levels > self.env_mip_levels
            or len(ibl.mip_face_bytes) < ibl.mip_levels * 6
            or len(ibl.sh9) < 9
        ):
            return
        var total_staging = 0
        var face_count = ibl.mip_levels * 6
        for idx in range(face_count):
            var n_b = len(ibl.mip_face_bytes[idx])
            if n_b <= 0:
                return
            total_staging += (n_b + 15) & ~15
        if total_staging <= 0:
            return
        self._wait_all_in_flight()
        self.ensure_staging_capacity(total_staging)
        if self.buf_staging.cpu_address == 0 or self.buf_staging.size < total_staging:
            return
        var staging_off = 0
        for idx in range(face_count):
            ref b_arr = ibl.mip_face_bytes[idx]
            _ = external_call["memcpy", Int](self.buf_staging.cpu_address + staging_off, Int(b_arr.unsafe_ptr()), len(b_arr))
            staging_off += (len(b_arr) + 15) & ~15

        if not self.vk.begin_commands(0):
            return
        self.sh9_irradiance = ibl.sh9.copy()
        if clear_sky_anchors and not (self.hdri_active and not self.hdri_show_background):
            self.sky_zenith_clear = Vec3(0.0, 0.0, 0.0)
            self.sky_horizon_clear = Vec3(0.0, 0.0, 0.0)
        self.vk.transition_image(0, self.env_cube_img, LAYOUT_TRANSFER_TARGET, PIPELINE_COMPUTE, ACCESS_SHADER_READ, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
        var cur_off = 0
        for mip in range(ibl.mip_levels):
            var m_dim = max(4, ibl.base_dim >> mip)
            for face in range(6):
                var idx = mip * 6 + face
                self.vk.upload_image_mip(0, self.env_cube_img, self.buf_staging, cur_off, mip, m_dim, m_dim, base_layer=face, layer_count=1)
                cur_off += (len(ibl.mip_face_bytes[idx]) + 15) & ~15
        self.vk.transition_image(0, self.env_cube_img, LAYOUT_SHADER_READ_ONLY, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE, PIPELINE_COMPUTE, ACCESS_SHADER_READ)
        var f = self.vk.submit(0)
        if f != 0:
            _ = self.vk.wait(f)
        # Flint v10: Precompute 64x32 HDRI Vose Alias Table whenever `BIND_AAA_ENV_CUBE` is updated (unless set_hdri_environment built an exact HDR one)
        if not self.hdri_active or len(self.pt_env_alias_words) < PT_ENV_ALIAS_WORDS:
            self.pt_env_alias_words = build_hdri_env_alias_table_from_sh9(
                self.sh9_irradiance, self.sun_dir, self.sun_radiance
            )
            self.pt_env_alias_dirty = True

    def _ensure_bindless_meta(mut self, slot: Int):
        while len(self.bindless_resident_min_mip) <= slot:
            self.bindless_resident_min_mip.append(16)
            self.bindless_vram_bytes.append(0)
            self.bindless_layouts_init.append(False)
        while len(self.bindless_slot_generations) <= slot:
            self.bindless_slot_generations.append(UInt64(0))

    def _alloc_next_bindless_gen(mut self) -> UInt64:
        var gen = self._next_bindless_gen
        if gen == 0:
            gen = UInt64(1)
        self._next_bindless_gen = gen + UInt64(1)
        if self._next_bindless_gen == 0:
            self._next_bindless_gen = UInt64(1)
        return gen

    def _retire_buffer_deferred(mut self, var buf: GpuBuffer):
        """Retires a superseded GPU buffer into the active frame slot's fence-guarded retirement ring."""
        if buf.vk_buffer == 0 and buf.size <= 0:
            return
        var slot = self.frame_index % FRAMES_IN_FLIGHT
        while len(self.deferred_destroy_buffers) <= slot:
            self.deferred_destroy_buffers.append(List[GpuBuffer]())
        self.deferred_destroy_buffers[slot].append(buf^)

    def _ensure_packed_meshlet_pipelines(mut self) -> Bool:
        if not self.active or self.vk.device == 0 or self.pipe_layout == 0:
            return False
        if self.pipe_visbuffer_packed_gfx == 0:
            self.pipe_visbuffer_packed_gfx = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                visbuffer_packed_meshlet_vertex_shader(),
                visbuffer_fragment_shader(),
                has_color=True,
                color_format=FORMAT_R32G32_UINT,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=True,
                depth_compare=COMPARE_GREATER_OR_EQUAL,
                cull_mode=CULL_MODE_BACK,
                front_face=FRONT_FACE_CW,
            )
        return self.pipe_visbuffer_packed_gfx != 0 and len(self.desc_sets_packed) >= FRAMES_IN_FLIGHT

    def _pack_oct_snorm8_f32(self, nx_in: Float32, ny_in: Float32, nz_in: Float32) -> Tuple[UInt8, UInt8]:
        """Octahedral `snorm8 x 2` normal encoder matching `flint.assets.meshlet._pack_oct_snorm8` (Flint v13 #065)."""
        var ln = sqrt(nx_in * nx_in + ny_in * ny_in + nz_in * nz_in)
        var nx = nx_in / ln if ln > Float32(1.0e-7) else Float32(0.0)
        var ny = ny_in / ln if ln > Float32(1.0e-7) else Float32(1.0)
        var nz = nz_in / ln if ln > Float32(1.0e-7) else Float32(0.0)
        var inv_l1 = Float32(1.0) / max(Float32(1.0e-7), abs(nx) + abs(ny) + abs(nz))
        var ox = nx * inv_l1
        var oy = ny * inv_l1
        if nz < Float32(0.0):
            var tx = (Float32(1.0) - abs(oy)) * (Float32(1.0) if ox >= Float32(0.0) else Float32(-1.0))
            var ty = (Float32(1.0) - abs(ox)) * (Float32(1.0) if oy >= Float32(0.0) else Float32(-1.0))
            ox = tx
            oy = ty
        var qx = max(-127, min(127, Int(ox * Float32(127.0))))
        var qy = max(-127, min(127, Int(oy * Float32(127.0))))
        return (UInt8(qx & 0xFF), UInt8(qy & 0xFF))

    def _rebuild_packed_meshlets_cpu(
        mut self,
        mut meta_w: List[UInt32],
        mut vtx_w: List[UInt32],
        mut micro_bytes: List[UInt8],
    ) -> Bool:
        """Packs live meshlets from `self.geom` into `12 B/vert` (quant16 pos + `_pack_oct_snorm8` normal + f16 UV)
        + `3 B/tri` micro-indices, updating `self.geom.packed_meshlets` while skipping freed/removed meshlet spans
        so `remove_mesh` + `append_mesh_reusing` cycles recycle packed storage with zero growth (Flint v13 #065/#003)."""
        var nm = len(self.geom.meshlets)
        var total_verts = len(self.geom.vertex_words) // AAA_VERTEX_WORDS
        var total_idxs = len(self.geom.index_words)
        meta_w.clear()
        vtx_w.clear()
        micro_bytes.clear()
        self.geom.packed_meshlets.meshlets.clear()
        self.geom.packed_meshlets.local_vertex_remap.clear()
        self.geom.packed_meshlets.micro_indices.clear()
        self.geom.packed_meshlets.quantized_vertices.clear()
        if nm <= 0 or total_idxs <= 0 or total_verts <= 0:
            return False

        # Build live-meshlet bitmap so removed meshes reclaim their packed vertex/micro-index spans!
        var live_ml = List[UInt8](length=nm, fill=UInt8(0))
        var any_mesh_recorded = len(self.geom.meshes) > 0
        for mesh_i in range(len(self.geom.meshes)):
            if not self.geom.is_mesh_live(mesh_i):
                continue
            ref me = self.geom.meshes[mesh_i]
            if me.lod_count <= 0 or me.meshlet_count <= 0:
                continue
            var m0 = max(0, me.first_meshlet)
            var m1 = min(nm, me.first_meshlet + me.meshlet_count)
            for mi in range(m0, m1):
                live_ml[mi] = UInt8(1)
        if not any_mesh_recorded:
            for mi in range(nm):
                live_ml[mi] = UInt8(1)

        var local_v_list = List[Int](capacity=256)
        var local_mi_list = List[UInt8](capacity=512)
        var cur_vtx_off = 0
        for mi in range(nm):
            ref ml = self.geom.meshlets[mi]
            var tri_cnt = ml.tri_count
            var first_idx = ml.first_tri * 3
            var mi_byte_off = len(micro_bytes)
            if (
                live_ml[mi] == UInt8(0)
                or tri_cnt <= 0
                or tri_cnt > 255
                or first_idx < 0
                or first_idx + tri_cnt * 3 > total_idxs
            ):
                for _ in range(8):
                    meta_w.append(UInt32(0))
                continue
            local_v_list.clear()
            local_mi_list.clear()
            var min_x = Float32(1e30); var min_y = Float32(1e30); var min_z = Float32(1e30)
            var max_x = Float32(-1e30); var max_y = Float32(-1e30); var max_z = Float32(-1e30)
            for c_i in range(tri_cnt * 3):
                var gv = Int(self.geom.index_words[first_idx + c_i])
                if gv < 0 or gv >= total_verts:
                    gv = 0
                var lv = -1
                for k in range(len(local_v_list)):
                    if local_v_list[k] == gv:
                        lv = k
                        break
                if lv < 0:
                    lv = len(local_v_list)
                    if lv >= 256:
                        return False
                    local_v_list.append(gv)
                    var vw = gv * AAA_VERTEX_WORDS
                    var px = bitcast[DType.float32](self.geom.vertex_words[vw + 0])
                    var py = bitcast[DType.float32](self.geom.vertex_words[vw + 1])
                    var pz = bitcast[DType.float32](self.geom.vertex_words[vw + 2])
                    min_x = min(min_x, px); min_y = min(min_y, py); min_z = min(min_z, pz)
                    max_x = max(max_x, px); max_y = max(max_y, py); max_z = max(max_z, pz)
                local_mi_list.append(UInt8(lv))
            var ext_x = max_x - min_x
            var ext_y = max_y - min_y
            var ext_z = max_z - min_z
            var inv_x = Float32(65535.0) / ext_x if ext_x > Float32(1e-7) else Float32(0.0)
            var inv_y = Float32(65535.0) / ext_y if ext_y > Float32(1e-7) else Float32(0.0)
            var inv_z = Float32(65535.0) / ext_z if ext_z > Float32(1e-7) else Float32(0.0)
            meta_w.append(bitcast[DType.uint32](min_x))
            meta_w.append(bitcast[DType.uint32](min_y))
            meta_w.append(bitcast[DType.uint32](min_z))
            meta_w.append(bitcast[DType.uint32](ext_x))
            meta_w.append(bitcast[DType.uint32](ext_y))
            meta_w.append(bitcast[DType.uint32](ext_z))
            meta_w.append(UInt32(cur_vtx_off))
            meta_w.append((UInt32(mi_byte_off) << UInt32(8)) | UInt32(tri_cnt & 0xFF))

            var pml = PackedMeshlet()
            pml.vertex_offset = cur_vtx_off
            pml.vertex_count = len(local_v_list)
            pml.micro_index_offset = mi_byte_off
            pml.tri_count = tri_cnt
            pml.aabb_min = Vec3(min_x, min_y, min_z)
            pml.aabb_max = Vec3(max_x, max_y, max_z)
            pml.center = ml.center
            pml.radius = ml.radius
            pml.cone_axis = ml.cone_axis
            pml.cone_sin = ml.cone_sin
            self.geom.packed_meshlets.meshlets.append(pml^)

            for k in range(len(local_v_list)):
                var gv = local_v_list[k]
                self.geom.packed_meshlets.local_vertex_remap.append(UInt32(gv))
                var vw = gv * AAA_VERTEX_WORDS
                var px = bitcast[DType.float32](self.geom.vertex_words[vw + 0])
                var py = bitcast[DType.float32](self.geom.vertex_words[vw + 1])
                var pz = bitcast[DType.float32](self.geom.vertex_words[vw + 2])
                var nx = bitcast[DType.float32](self.geom.vertex_words[vw + 3])
                var ny = bitcast[DType.float32](self.geom.vertex_words[vw + 4])
                var nz = bitcast[DType.float32](self.geom.vertex_words[vw + 5])
                var qx = UInt32(max(0, min(65535, Int((px - min_x) * inv_x + Float32(0.5)))))
                var qy = UInt32(max(0, min(65535, Int((py - min_y) * inv_y + Float32(0.5)))))
                var qz = UInt32(max(0, min(65535, Int((pz - min_z) * inv_z + Float32(0.5)))))
                var oct = self._pack_oct_snorm8_f32(nx, ny, nz)
                var uv_u = bitcast[DType.float32](self.geom.vertex_words[vw + 9])
                var uv_v = bitcast[DType.float32](self.geom.vertex_words[vw + 10])
                var hu = UInt32(f32_to_f16_bits(uv_u))
                var hv = UInt32(f32_to_f16_bits(uv_v))
                vtx_w.append((qy << UInt32(16)) | qx)
                vtx_w.append(qz | (UInt32(oct[0]) << UInt32(16)) | (UInt32(oct[1]) << UInt32(24)))
                vtx_w.append((hv << UInt32(16)) | hu)
                # Mirror canonical 12 B/vert payload into `self.geom.packed_meshlets.quantized_vertices`
                self.geom.packed_meshlets.quantized_vertices.append(UInt8(qx & UInt32(0xFF)))
                self.geom.packed_meshlets.quantized_vertices.append(UInt8((qx >> UInt32(8)) & UInt32(0xFF)))
                self.geom.packed_meshlets.quantized_vertices.append(UInt8(qy & UInt32(0xFF)))
                self.geom.packed_meshlets.quantized_vertices.append(UInt8((qy >> UInt32(8)) & UInt32(0xFF)))
                self.geom.packed_meshlets.quantized_vertices.append(UInt8(qz & UInt32(0xFF)))
                self.geom.packed_meshlets.quantized_vertices.append(UInt8((qz >> UInt32(8)) & UInt32(0xFF)))
                self.geom.packed_meshlets.quantized_vertices.append(oct[0])
                self.geom.packed_meshlets.quantized_vertices.append(oct[1])
                self.geom.packed_meshlets.quantized_vertices.append(UInt8(hu & UInt32(0xFF)))
                self.geom.packed_meshlets.quantized_vertices.append(UInt8((hu >> UInt32(8)) & UInt32(0xFF)))
                self.geom.packed_meshlets.quantized_vertices.append(UInt8(hv & UInt32(0xFF)))
                self.geom.packed_meshlets.quantized_vertices.append(UInt8((hv >> UInt32(8)) & UInt32(0xFF)))
            cur_vtx_off += len(local_v_list)
            for k in range(len(local_mi_list)):
                var mi_b = local_mi_list[k]
                micro_bytes.append(mi_b)
                self.geom.packed_meshlets.micro_indices.append(mi_b)
        return len(vtx_w) > 0 and len(micro_bytes) > 0

    def _sync_packed_meshlets_gpu(mut self, cmd_slot: Int, cur_slot: Int) -> Bool:
        if not self._ensure_packed_meshlet_pipelines():
            return False
        var nm = len(self.geom.meshlets)
        var pm_cnt = len(self.geom.packed_meshlets.meshlets)
        if nm <= 0 or (pm_cnt <= 0 and (len(self.geom.index_words) <= 0 or len(self.geom.vertex_words) < AAA_VERTEX_WORDS)):
            return False
        if not self.packed_meshlets_dirty and self.packed_meshlets_count == nm and self.buf_packed_meta.size > 0:
            return True

        # Incremental `last_written` upload driven directly by `AaaGeometryPool.export_packed_meshlet_span_gpu_words` /
        # `export_packed_meshlet_gpu_words` (zero full CPU repack when `packed_meshlets` is already populated, #065)!
        var can_incremental = (
            (not self.packed_meshlets_full_resync)
            and self.buf_packed_meta.size > 0
            and self.buf_packed_verts.size > 0
            and self.buf_packed_micro_idx.size > 0
            and pm_cnt == nm
            and self.geom.last_written.packed_meshlet_count > 0
            and self.geom.last_written.packed_vert_count > 0
            and self.geom.last_written.packed_mi_count > 0
        )
        if can_incremental:
            var sp = self.geom.last_written
            var total_meta_bytes = pm_cnt * 8 * 4
            var total_vtx_bytes = max(4, (len(self.geom.packed_meshlets.quantized_vertices) + 3) // 4 * 4)
            var total_idx_bytes = max(4, (len(self.geom.packed_meshlets.micro_indices) + 3) // 4 * 4)
            if (
                self.buf_packed_meta.size >= total_meta_bytes
                and self.buf_packed_verts.size >= total_vtx_bytes
                and self.buf_packed_micro_idx.size >= total_idx_bytes
            ):
                var inc = self.geom.export_packed_meshlet_span_gpu_words(sp)
                var im_bytes = len(inc[0]) * 4
                var iv_bytes = len(inc[1]) * 4
                var ii_bytes = len(inc[2]) * 4
                if im_bytes > 0 and iv_bytes > 0 and ii_bytes > 0:
                    var sl_m = self.staging_ring.stage_bytes(self.vk, cur_slot, Int(inc[0].unsafe_ptr()), im_bytes)
                    var sl_v = self.staging_ring.stage_bytes(self.vk, cur_slot, Int(inc[1].unsafe_ptr()), iv_bytes)
                    var sl_i = self.staging_ring.stage_bytes(self.vk, cur_slot, Int(inc[2].unsafe_ptr()), ii_bytes)
                    _ = len(inc[0]) + len(inc[1]) + len(inc[2])
                    if sl_m.size > 0 and sl_v.size > 0 and sl_i.size > 0:
                        self.staging_ring.record_copy(self.vk, cmd_slot, cur_slot, sl_m, self.buf_packed_meta, inc[3] * 4)
                        self.staging_ring.record_copy(self.vk, cmd_slot, cur_slot, sl_v, self.buf_packed_verts, inc[4] * 4)
                        self.staging_ring.record_copy(self.vk, cmd_slot, cur_slot, sl_i, self.buf_packed_micro_idx, inc[5] * 4)
                        self.vk.memory_barrier2(
                            cmd_slot,
                            PIPELINE_TRANSFER,
                            Int(ACCESS_TRANSFER_WRITE),
                            PIPELINE_VERTEX_SHADER | PIPELINE_COMPUTE,
                            Int(ACCESS_SHADER_READ),
                        )
                        self.packed_meshlets_count = nm
                        self.packed_meshlets_dirty = False
                        self.packed_meshlet_incremental_uploads += 1
                        return True

        var meta_w = List[UInt32]()
        var vtx_w = List[UInt32]()
        var idx_w: List[UInt32]
        if pm_cnt == nm and len(self.geom.packed_meshlets.quantized_vertices) > 0 and len(self.geom.packed_meshlets.micro_indices) > 0:
            var exported = self.geom.export_packed_meshlet_gpu_words()
            meta_w = exported[0].copy()
            vtx_w = exported[1].copy()
            idx_w = exported[2].copy()
        else:
            var micro_bytes = List[UInt8](capacity=nm * 124 * 3)
            if not self._rebuild_packed_meshlets_cpu(meta_w, vtx_w, micro_bytes):
                return False
            var nb_i = len(micro_bytes)
            var ni_words = (nb_i + 3) // 4
            idx_w = List[UInt32](capacity=max(1, ni_words))
            for wi in range(ni_words):
                var o = wi * 4
                var b0 = UInt32(micro_bytes[o]) if o < nb_i else UInt32(0)
                var b1 = UInt32(micro_bytes[o + 1]) if o + 1 < nb_i else UInt32(0)
                var b2 = UInt32(micro_bytes[o + 2]) if o + 2 < nb_i else UInt32(0)
                var b3 = UInt32(micro_bytes[o + 3]) if o + 3 < nb_i else UInt32(0)
                idx_w.append(b0 | (b1 << UInt32(8)) | (b2 << UInt32(16)) | (b3 << UInt32(24)))
        var meta_bytes = len(meta_w) * 4
        var vtx_bytes = len(vtx_w) * 4
        var idx_bytes = len(idx_w) * 4
        if meta_bytes <= 0 or vtx_bytes <= 0 or idx_bytes <= 0:
            return False
        var grew = False
        if self.buf_packed_meta.size < meta_bytes:
            var nb = self.vk.create_buffer_device_local(max(meta_bytes, max(4096, self.buf_packed_meta.size * 2)))
            if nb.vk_buffer == 0:
                return False
            var old_b = self.buf_packed_meta^
            self.buf_packed_meta = nb^
            self._retire_buffer_deferred(old_b^)
            grew = True
        if self.buf_packed_verts.size < vtx_bytes:
            var nb = self.vk.create_buffer_device_local(max(vtx_bytes, max(4096, self.buf_packed_verts.size * 2)))
            if nb.vk_buffer == 0:
                return False
            var old_b = self.buf_packed_verts^
            self.buf_packed_verts = nb^
            self._retire_buffer_deferred(old_b^)
            grew = True
        if self.buf_packed_micro_idx.size < idx_bytes:
            var nb = self.vk.create_buffer_device_local(max(idx_bytes, max(4096, self.buf_packed_micro_idx.size * 2)))
            if nb.vk_buffer == 0:
                return False
            var old_b = self.buf_packed_micro_idx^
            self.buf_packed_micro_idx = nb^
            self._retire_buffer_deferred(old_b^)
            grew = True
        if grew:
            for s in range(len(self.desc_sets_packed)):
                var ds_p = self.desc_sets_packed[s]
                self.vk.write_descriptor(ds_p, BIND_AAA_MESHLETS, self.buf_packed_meta)
                self.vk.write_descriptor(ds_p, BIND_AAA_VERTICES, self.buf_packed_verts)
                self.vk.write_descriptor(ds_p, BIND_AAA_INDICES, self.buf_packed_micro_idx)
        var sl_m = self.staging_ring.stage_bytes(self.vk, cur_slot, Int(meta_w.unsafe_ptr()), meta_bytes)
        var sl_v = self.staging_ring.stage_bytes(self.vk, cur_slot, Int(vtx_w.unsafe_ptr()), vtx_bytes)
        var sl_i = self.staging_ring.stage_bytes(self.vk, cur_slot, Int(idx_w.unsafe_ptr()), idx_bytes)
        _ = len(meta_w) + len(vtx_w) + len(idx_w)
        if sl_m.size == 0 or sl_v.size == 0 or sl_i.size == 0:
            return False
        self.staging_ring.record_copy(self.vk, cmd_slot, cur_slot, sl_m, self.buf_packed_meta, 0)
        self.staging_ring.record_copy(self.vk, cmd_slot, cur_slot, sl_v, self.buf_packed_verts, 0)
        self.staging_ring.record_copy(self.vk, cmd_slot, cur_slot, sl_i, self.buf_packed_micro_idx, 0)
        self.vk.memory_barrier2(
            cmd_slot,
            PIPELINE_TRANSFER,
            Int(ACCESS_TRANSFER_WRITE),
            PIPELINE_VERTEX_SHADER | PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ),
        )
        self.packed_meshlets_count = nm
        self.packed_meshlets_dirty = False
        self.packed_meshlets_full_resync = False
        return True

    def _ensure_sw_micro_tri_pipelines(mut self) -> Bool:
        if not self.active or self.vk.device == 0 or self.pipe_layout == 0:
            return False
        if self.pipe_visbuffer_sw_micro_tri == 0:
            self.pipe_visbuffer_sw_micro_tri = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, visbuffer_sw_micro_tri_raster_shader()
            )
        if self.pipe_visbuffer_sw_merge_gfx == 0:
            self.pipe_visbuffer_sw_merge_gfx = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                aaa_display_present_vertex_shader(),
                visbuffer_sw_micro_tri_merge_fragment_shader(),
                has_color=True,
                color_format=FORMAT_R32G32_UINT,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=True,
                depth_compare=COMPARE_GREATER_OR_EQUAL,
                cull_mode=CULL_MODE_NONE,
                front_face=FRONT_FACE_CW,
            )
        return self.pipe_visbuffer_sw_micro_tri != 0 and self.pipe_visbuffer_sw_merge_gfx != 0

    def _flush_slot_retirements(mut self, slot: Int):
        if slot < 0:
            return
        if slot < len(self.pending_bindless_desc_writes) and slot < len(self.desc_sets):
            for wi in range(len(self.pending_bindless_desc_writes[slot])):
                var w = self.pending_bindless_desc_writes[slot][wi]
                if w[1] != 0 and w[2] != 0:
                    self.vk.write_aaa_texture(self.desc_sets[slot], BIND_AAA_BINDLESS_TEX, w[0], w[1], w[2])
                    if slot < len(self.desc_sets_alpha):
                        self.vk.write_aaa_texture(self.desc_sets_alpha[slot], BIND_AAA_BINDLESS_TEX, w[0], w[1], w[2])
            self.pending_bindless_desc_writes[slot].clear()
        if slot < len(self.deferred_destroy_images):
            for di in range(len(self.deferred_destroy_images[slot])):
                self.vk.destroy_image(self.deferred_destroy_images[slot][di])
            self.deferred_destroy_images[slot].clear()
        if slot < len(self.deferred_destroy_buffers):
            for bi in range(len(self.deferred_destroy_buffers[slot])):
                self.vk.destroy_buffer(self.deferred_destroy_buffers[slot][bi])
            self.deferred_destroy_buffers[slot].clear()

    def _write_or_queue_bindless(mut self, bindless_slot: Int, sampler: Int, view: Int, cur_slot: Int = -1):
        _ = cur_slot
        if view == 0 or sampler == 0:
            return
        for ds_i in range(len(self.desc_sets)):
            var in_flight = ds_i < len(self.frame_fences) and self.frame_fences[ds_i] != 0
            if in_flight and ds_i < len(self.pending_bindless_desc_writes):
                var replaced = False
                for wi in range(len(self.pending_bindless_desc_writes[ds_i])):
                    if self.pending_bindless_desc_writes[ds_i][wi][0] == bindless_slot:
                        self.pending_bindless_desc_writes[ds_i][wi] = (bindless_slot, sampler, view)
                        replaced = True
                        break
                if not replaced:
                    self.pending_bindless_desc_writes[ds_i].append((bindless_slot, sampler, view))
            else:
                if ds_i < len(self.pending_bindless_desc_writes):
                    var wi = len(self.pending_bindless_desc_writes[ds_i]) - 1
                    while wi >= 0:
                        if self.pending_bindless_desc_writes[ds_i][wi][0] == bindless_slot:
                            var last = self.pending_bindless_desc_writes[ds_i].pop()
                            if wi < len(self.pending_bindless_desc_writes[ds_i]):
                                self.pending_bindless_desc_writes[ds_i][wi] = last
                        wi -= 1
                self.vk.write_aaa_texture(self.desc_sets[ds_i], BIND_AAA_BINDLESS_TEX, bindless_slot, sampler, view)
                if ds_i < len(self.desc_sets_alpha):
                    self.vk.write_aaa_texture(self.desc_sets_alpha[ds_i], BIND_AAA_BINDLESS_TEX, bindless_slot, sampler, view)

    def allocate_bindless_texture_slot(
        mut self,
        width: Int,
        height: Int,
        mip_count: Int,
        vk_format: UInt32,
    ) -> Int:
        """Allocates a `VulkanImage` in `bindless_images` (reusing `bindless_free_slots`) for staged mip streaming."""
        if self.vk.device == 0:
            return -1
        var eff_w = max(1, width)
        var eff_h = max(1, height)
        var eff_mips = max(1, min(16, mip_count))
        # Streamed textures are optional: refused over the VRAM budget instead of pushing other memory out.
        self.vk.begin_soft_allocations()
        var img = self.vk.create_image_2d(
            eff_w,
            eff_h,
            vk_format,
            IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED,
            mip_levels=eff_mips,
        )
        self.vk.end_soft_allocations()
        if img.image == 0:
            self.gpu_robust.oom_fallbacks += 1
            return -1
        var vram_sz = img.memory_bytes
        var slot: Int
        if len(self.bindless_free_slots) > 0:
            slot = self.bindless_free_slots.pop()
            self.bindless_images[slot] = img^
        else:
            if len(self.bindless_images) >= AAA_MAX_BINDLESS:
                self.vk.destroy_image(img)
                return -1
            slot = len(self.bindless_images)
            self.bindless_images.append(img^)
        self._ensure_bindless_meta(slot)
        self.bindless_resident_min_mip[slot] = eff_mips
        self.bindless_vram_bytes[slot] = vram_sz
        self.bindless_layouts_init[slot] = False
        self.bindless_slot_generations[slot] = self._alloc_next_bindless_gen()
        self.gpu_robust.streamed_slots.append(slot)
        return slot

    def upload_bindless_mip_staged(
        mut self,
        bindless_slot: Int,
        mip_level: Int,
        mip_w: Int,
        mip_h: Int,
        data_ptr: Int,
        data_bytes: Int,
        cur_slot: Int = -1,
        cmd_slot: Int = -1,
    ) -> Int:
        """Stages a single mip into `bindless_images[bindless_slot]` via `LinearStagingRing`, updates `minLod` sampler & descriptors."""
        if self.vk.device == 0 or bindless_slot < 0 or bindless_slot >= len(self.bindless_images):
            return 0
        if self.bindless_images[bindless_slot].image == 0:
            return 0
        self._ensure_bindless_meta(bindless_slot)

        var eff_slot = cur_slot if (cur_slot >= 0 and cur_slot < FRAMES_IN_FLIGHT) else (self.frame_index % FRAMES_IN_FLIGHT)
        var sync_submit = cmd_slot < 0
        if sync_submit and len(self.vk.command_buffers) == 0:
            if not self.vk.allocate_command_buffers(FRAMES_IN_FLIGHT):
                return 0
        var eff_cmd = (eff_slot if eff_slot < len(self.vk.command_buffers) else 0) if sync_submit else cmd_slot
        if sync_submit:
            if eff_slot < len(self.frame_fences) and self.frame_fences[eff_slot] != 0:
                _ = self.vk.wait(self.frame_fences[eff_slot])
                if self.prev_submitted_fence <= self.frame_fences[eff_slot]:
                    self.prev_submitted_fence = 0
                self.frame_fences[eff_slot] = 0
                self.staging_ring.reset_slot(self.vk, eff_slot)
                self._flush_slot_retirements(eff_slot)
            if eff_cmd == 0 and eff_slot != 0:
                self._wait_cmd_slot0()
            if not self.vk.begin_commands(eff_cmd):
                return 0

        var eff_mips = max(1, self.bindless_images[bindless_slot].mip_levels)
        var eff_mip = max(0, min(eff_mips - 1, mip_level))
        var stage_bytes = max(16, data_bytes)
        var sl = self.staging_ring.alloc(self.vk, eff_slot, stage_bytes, 256)
        if sl.size <= 0 or sl.cpu_address == 0:
            if sync_submit:
                var f_abort = self.vk.submit(eff_cmd)
                if f_abort != 0:
                    _ = self.vk.wait(f_abort)
            return 0
        if data_ptr != 0 and data_bytes > 0:
            var copy_len = min(stage_bytes, data_bytes)
            _ = external_call["memcpy", Int](sl.cpu_address, data_ptr, copy_len)
            if copy_len < stage_bytes:
                _ = external_call["memset", Int](sl.cpu_address + copy_len, Int32(0), stage_bytes - copy_len)
        else:
            _ = external_call["memset", Int](sl.cpu_address, Int32(0x7F), stage_bytes)

        if not self.bindless_layouts_init[bindless_slot]:
            self.vk.transition_image_mip_range(
                eff_cmd,
                self.bindless_images[bindless_slot],
                0,
                eff_mips,
                LAYOUT_UNDEFINED,
                LAYOUT_SHADER_READ_ONLY,
                PIPELINE_TOP,
                0,
                PIPELINE_COMPUTE,
                ACCESS_SHADER_READ,
            )
            self.bindless_layouts_init[bindless_slot] = True
            self.bindless_images[bindless_slot].layout = LAYOUT_SHADER_READ_ONLY

        self.vk.transition_image_mip_range(
            eff_cmd,
            self.bindless_images[bindless_slot],
            eff_mip,
            1,
            LAYOUT_SHADER_READ_ONLY,
            LAYOUT_TRANSFER_TARGET,
            PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
            ACCESS_SHADER_READ,
            PIPELINE_TRANSFER,
            ACCESS_TRANSFER_WRITE,
        )
        self.staging_ring.upload_to_image_mip(
            self.vk,
            eff_cmd,
            eff_slot,
            sl,
            self.bindless_images[bindless_slot],
            eff_mip,
            max(1, mip_w),
            max(1, mip_h),
        )
        self.vk.transition_image_mip_range(
            eff_cmd,
            self.bindless_images[bindless_slot],
            eff_mip,
            1,
            LAYOUT_TRANSFER_TARGET,
            LAYOUT_SHADER_READ_ONLY,
            PIPELINE_TRANSFER,
            ACCESS_TRANSFER_WRITE,
            PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
            ACCESS_SHADER_READ,
        )

        if sync_submit:
            var f = self.vk.submit(eff_cmd)
            if f != 0:
                _ = self.vk.wait(f)

        if eff_mip < self.bindless_resident_min_mip[bindless_slot]:
            self.bindless_resident_min_mip[bindless_slot] = eff_mip
        var min_mip = max(0, min(15, self.bindless_resident_min_mip[bindless_slot]))
        var samp = self.samp_aniso16
        if min_mip < len(self.samp_aniso16_min_lod) and self.samp_aniso16_min_lod[min_mip] != 0:
            samp = self.samp_aniso16_min_lod[min_mip]
        var view = self.bindless_images[bindless_slot].view
        self._write_or_queue_bindless(bindless_slot, samp, view, eff_slot)

        var vram_sz = max(stage_bytes, self.bindless_images[bindless_slot].memory_bytes)
        self.bindless_vram_bytes[bindless_slot] = vram_sz
        return vram_sz

    def evict_bindless_texture_slot(mut self, bindless_slot: Int):
        """Rebinds `bindless_slot` to fallback white and destroys/retires the `VulkanImage` safely across frames in flight."""
        if bindless_slot < 0 or bindless_slot >= len(self.bindless_images):
            return
        if bindless_slot == self.fallback_white_slot or bindless_slot == self.ui_font_atlas_slot:
            return
        if self.bindless_images[bindless_slot].image == 0:
            return
        for si in range(len(self.gpu_robust.streamed_slots) - 1, -1, -1):
            if self.gpu_robust.streamed_slots[si] == bindless_slot:
                _ = self.gpu_robust.streamed_slots.pop(si)
        for ri in range(len(self.recovery_textures) - 1, -1, -1):
            if self.recovery_textures[ri].slot == bindless_slot:
                _ = self.recovery_textures.pop(ri)
        self._ensure_bindless_meta(bindless_slot)
        var cur_slot = self.frame_index % FRAMES_IN_FLIGHT
        var fb_view = 0
        if self.fallback_white_slot >= 0 and self.fallback_white_slot < len(self.bindless_images):
            fb_view = self.bindless_images[self.fallback_white_slot].view
        if fb_view != 0 and self.samp_aniso16 != 0:
            self._write_or_queue_bindless(bindless_slot, self.samp_aniso16, fb_view, cur_slot)

        var retire_slot = -1
        var max_f: UInt64 = 0
        for i in range(len(self.frame_fences)):
            if self.frame_fences[i] != 0 and self.frame_fences[i] >= max_f:
                max_f = self.frame_fences[i]
                retire_slot = i
        if retire_slot >= 0 and retire_slot < len(self.deferred_destroy_images):
            var retired = VulkanImage()
            swap(retired, self.bindless_images[bindless_slot])
            self.deferred_destroy_images[retire_slot].append(retired^)
        elif self.vk.device != 0:
            self.vk.destroy_image(self.bindless_images[bindless_slot])
        else:
            self.bindless_images[bindless_slot] = VulkanImage()

        self.bindless_resident_min_mip[bindless_slot] = 16
        self.bindless_vram_bytes[bindless_slot] = 0
        self.bindless_layouts_init[bindless_slot] = False
        self.bindless_slot_generations[bindless_slot] = UInt64(0)
        self.bindless_free_slots.append(bindless_slot)

    def _find_free_bindless_slot(self, max_slot: Int) -> Int:
        for i in range(len(self.bindless_free_slots) - 1, -1, -1):
            if self.bindless_free_slots[i] < max_slot:
                return i
        return -1

    def _has_bindless_capacity(self, count: Int, max_slot: Int = AAA_MAX_BINDLESS) -> Bool:
        var free_ok = 0
        for i in range(len(self.bindless_free_slots)):
            if self.bindless_free_slots[i] < max_slot:
                free_ok += 1
                if free_ok >= count:
                    return True
        var remaining = max_slot - len(self.bindless_images)
        return free_ok + max(0, remaining) >= count

    def _acquire_bindless_slot(
        mut self,
        var img: VulkanImage,
        sampler: Int,
        max_slot: Int = AAA_MAX_BINDLESS,
    ) -> Int:
        var view = img.view
        var vram_sz = img.memory_bytes
        var free_idx = self._find_free_bindless_slot(max_slot)
        var slot: Int
        if free_idx >= 0:
            slot = self.bindless_free_slots[free_idx]
            var last = self.bindless_free_slots.pop()
            if free_idx < len(self.bindless_free_slots):
                self.bindless_free_slots[free_idx] = last
            self.bindless_images[slot] = img^
        else:
            if len(self.bindless_images) >= max_slot:
                self.vk.destroy_image(img)
                return -1
            slot = len(self.bindless_images)
            self.bindless_images.append(img^)
        self._ensure_bindless_meta(slot)
        self.bindless_resident_min_mip[slot] = 0
        self.bindless_vram_bytes[slot] = vram_sz
        self.bindless_layouts_init[slot] = True
        self.bindless_slot_generations[slot] = (
            self._alloc_next_bindless_gen() if self.bindless_images[slot].image != 0 else UInt64(0)
        )
        self._write_or_queue_bindless(slot, sampler, view)
        return slot

    def upload_bc7_texture(
        mut self,
        pixels_argb: List[UInt32],
        width: Int,
        height: Int,
        srgb: Bool = True,
        generate_mips: Bool = True,
        max_slot: Int = AAA_MAX_BINDLESS,
    ) -> Int:
        """Compresses `0xAARRGGBB` pixels into a `BC7` mipmap pyramid and binds to `BIND_AAA_BINDLESS_TEX`!
        To keep the encode off the frame thread, call `encode_bc7_mip_chain[_parallel]` on a loader
        thread and hand the result to `upload_bc7_mip_chain`."""
        if not self._has_bindless_capacity(1, max_slot):
            return -1
        var chain = encode_bc7_mip_chain(pixels_argb, width, height, generate_mips)
        return self.upload_bc7_mip_chain(chain, srgb, max_slot=max_slot)

    def upload_bc7_mip_chain(
        mut self,
        chain: Bc7MipChain,
        srgb: Bool = True,
        max_slot: Int = AAA_MAX_BINDLESS,
    ) -> Int:
        """Uploads a pre-encoded BC7 pyramid through the async upload queue (no fence wait) and binds it
        to the next bindless slot (reusing `bindless_free_slots` `< max_slot`). On out-of-memory it evicts streamed textures once and retries."""
        if not self._has_bindless_capacity(1, max_slot) or not chain.valid() or self.vk.device == 0:
            return -1
        var mips = chain.mip_count()
        var fmt = FORMAT_BC7_SRGB if srgb else FORMAT_BC7_UNORM
        var img = self.vk.create_image_2d(chain.width, chain.height, fmt, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=mips)
        if img.image == 0 and self._evict_streamed_for_memory():
            img = self.vk.create_image_2d(chain.width, chain.height, fmt, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=mips)
        if img.image == 0:
            self.gpu_robust.oom_fallbacks += 1
            return -1
        var total_bc7_bytes = len(chain.data)
        var used_xfer = False
        if self.gpu_robust.uploads.has_transfer_ring() and total_bc7_bytes <= 1536 * 1024:
            var tx = self.gpu_robust.uploads.begin_transfer(self.vk)
            var t_cmd = tx[0]
            var t_slot = tx[1]
            if t_cmd >= 0 and t_slot >= 0:
                var sl = self.gpu_robust.uploads.stage_transfer_bytes(
                    self.vk, t_slot, Int(chain.data.unsafe_ptr()), total_bc7_bytes
                )
                if sl.size >= total_bc7_bytes and sl.slab_idx < 0 and t_slot < len(self.gpu_robust.uploads.transfer_ring.slot_buffers):
                    self.vk.transition_image(t_cmd, img, LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
                    for m in range(mips):
                        self.vk.upload_image_mip(
                            t_cmd,
                            img,
                            self.gpu_robust.uploads.transfer_ring.slot_buffers[t_slot],
                            sl.offset + chain.offsets[m],
                            m,
                            chain.widths[m],
                            chain.heights[m],
                        )
                    var need_qfot = self.vk.transfer_family != self.vk.family
                    if need_qfot:
                        self.vk.transition_image(
                            t_cmd,
                            img,
                            LAYOUT_SHADER_READ_ONLY,
                            PIPELINE_TRANSFER,
                            ACCESS_TRANSFER_WRITE,
                            PIPELINE_BOTTOM,
                            0,
                            src_queue_family=self.vk.transfer_family,
                            dst_queue_family=self.vk.family,
                        )
                        img.layout = LAYOUT_TRANSFER_TARGET
                    var f_t = self.gpu_robust.uploads.submit_transfer(self.vk, t_cmd, t_slot)
                    if f_t != 0:
                        var cmd_tr = self.gpu_robust.uploads.begin(self.vk)
                        if cmd_tr >= 0:
                            if need_qfot:
                                self.vk.transition_image(
                                    cmd_tr,
                                    img,
                                    LAYOUT_SHADER_READ_ONLY,
                                    PIPELINE_TOP,
                                    0,
                                    PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
                                    ACCESS_SHADER_READ,
                                    src_queue_family=self.vk.transfer_family,
                                    dst_queue_family=self.vk.family,
                                )
                            else:
                                self.vk.transition_image(
                                    cmd_tr,
                                    img,
                                    LAYOUT_SHADER_READ_ONLY,
                                    PIPELINE_TRANSFER,
                                    ACCESS_TRANSFER_WRITE,
                                    PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
                                    ACCESS_SHADER_READ,
                                )
                            self.vk.set_pending_transfer_wait(f_t)
                            var empty_ret = List[GpuBuffer]()
                            if self.gpu_robust.uploads.submit(self.vk, cmd_tr, empty_ret^) != 0:
                                used_xfer = True
                else:
                    _ = self.gpu_robust.uploads.submit_transfer(self.vk, t_cmd, t_slot)
        if not used_xfer:
            var staging = self.vk.create_buffer(total_bc7_bytes, local=False)
            if staging.cpu_address == 0:
                if staging.size > 0:
                    self.vk.destroy_buffer(staging)
                self.vk.destroy_image(img)
                self.gpu_robust.oom_fallbacks += 1
                return -1
            _ = external_call["memcpy", Int](staging.cpu_address, Int(chain.data.unsafe_ptr()), total_bc7_bytes)
            var cmd = self.gpu_robust.uploads.begin(self.vk)
            if cmd < 0:
                self.vk.destroy_buffer(staging)
                self.vk.destroy_image(img)
                return -1
            self.vk.transition_image(cmd, img, LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
            for m in range(mips):
                self.vk.upload_image_mip(cmd, img, staging, chain.offsets[m], m, chain.widths[m], chain.heights[m])
            self.vk.transition_image(
                cmd,
                img,
                LAYOUT_SHADER_READ_ONLY,
                PIPELINE_TRANSFER,
                ACCESS_TRANSFER_WRITE,
                PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
                ACCESS_SHADER_READ,
            )
            var retire = List[GpuBuffer]()
            retire.append(staging^)
            if self.gpu_robust.uploads.submit(self.vk, cmd, retire^) == 0:
                self.vk.destroy_image(img)
                return -1

        var out_slot = self._acquire_bindless_slot(img^, self.samp_aniso16, max_slot=max_slot)
        if out_slot >= 0:
            for ri in range(len(self.recovery_textures) - 1, -1, -1):
                if self.recovery_textures[ri].slot == out_slot:
                    _ = self.recovery_textures.pop(ri)
            self.recovery_textures.append(
                _RecoveryTextureRecord(
                    out_slot,
                    chain.width,
                    chain.height,
                    chain.data.copy(),
                    srgb,
                    False,
                    fmt,
                    chain.offsets.copy(),
                    chain.widths.copy(),
                    chain.heights.copy(),
                )
            )
        return out_slot

    def upload_gpu_mip_chain(
        mut self,
        tex: NativeTexture,
        srgb: Bool = True,
        max_slot: Int = AAA_MAX_BINDLESS,
    ) -> Int:
        """Uploads a pre-compressed KTX2 / BCn GPU mip chain (`NativeTexture.has_gpu_mips()`) directly to
        a Vulkan image through the async upload queue with zero CPU decode or BC7 re-encoding."""
        if not tex.has_gpu_mips() or not self._has_bindless_capacity(1, max_slot) or self.vk.device == 0:
            return -1
        var mips = len(tex.gpu_mips)
        var fmt = UInt32(tex.gpu_vk_format) if tex.gpu_vk_format > 0 else (FORMAT_BC7_SRGB if srgb else FORMAT_BC7_UNORM)
        if fmt == FORMAT_BC7_UNORM and srgb:
            fmt = FORMAT_BC7_SRGB
        elif fmt == FORMAT_BC7_SRGB and not srgb:
            fmt = FORMAT_BC7_UNORM
        var total_bytes = 0
        var offsets = List[Int](capacity=mips)
        var widths = List[Int](capacity=mips)
        var heights = List[Int](capacity=mips)
        var mw = tex.width
        var mh = tex.height
        for m in range(mips):
            offsets.append(total_bytes)
            widths.append(mw)
            heights.append(mh)
            var sz = len(tex.gpu_mips[m])
            if sz <= 0:
                return -1
            total_bytes += (sz + 15) & ~15
            mw = max(1, mw >> 1)
            mh = max(1, mh >> 1)
        var img = self.vk.create_image_2d(
            tex.width, tex.height, fmt, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=mips
        )
        if img.image == 0 and self._evict_streamed_for_memory():
            img = self.vk.create_image_2d(
                tex.width, tex.height, fmt, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=mips
            )
        if img.image == 0:
            self.gpu_robust.oom_fallbacks += 1
            return -1
        var used_xfer = False
        if self.gpu_robust.uploads.has_transfer_ring() and total_bytes <= 1536 * 1024:
            var tx = self.gpu_robust.uploads.begin_transfer(self.vk)
            var t_cmd = tx[0]
            var t_slot = tx[1]
            if t_cmd >= 0 and t_slot >= 0:
                var sl = self.gpu_robust.uploads.transfer_ring.alloc(self.vk, t_slot, total_bytes, align=256)
                if sl.size >= total_bytes and sl.cpu_address != 0 and sl.slab_idx < 0 and t_slot < len(self.gpu_robust.uploads.transfer_ring.slot_buffers):
                    for m in range(mips):
                        var sz = len(tex.gpu_mips[m])
                        _ = external_call["memcpy", Int](
                            sl.cpu_address + offsets[m], Int(tex.gpu_mips[m].unsafe_ptr()), sz
                        )
                    self.vk.transition_image(t_cmd, img, LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
                    for m in range(mips):
                        self.vk.upload_image_mip(
                            t_cmd,
                            img,
                            self.gpu_robust.uploads.transfer_ring.slot_buffers[t_slot],
                            sl.offset + offsets[m],
                            m,
                            widths[m],
                            heights[m],
                        )
                    var need_qfot = self.vk.transfer_family != self.vk.family
                    if need_qfot:
                        self.vk.transition_image(
                            t_cmd,
                            img,
                            LAYOUT_SHADER_READ_ONLY,
                            PIPELINE_TRANSFER,
                            ACCESS_TRANSFER_WRITE,
                            PIPELINE_BOTTOM,
                            0,
                            src_queue_family=self.vk.transfer_family,
                            dst_queue_family=self.vk.family,
                        )
                        img.layout = LAYOUT_TRANSFER_TARGET
                    var f_t = self.gpu_robust.uploads.submit_transfer(self.vk, t_cmd, t_slot)
                    if f_t != 0:
                        var cmd_tr = self.gpu_robust.uploads.begin(self.vk)
                        if cmd_tr >= 0:
                            if need_qfot:
                                self.vk.transition_image(
                                    cmd_tr,
                                    img,
                                    LAYOUT_SHADER_READ_ONLY,
                                    PIPELINE_TOP,
                                    0,
                                    PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
                                    ACCESS_SHADER_READ,
                                    src_queue_family=self.vk.transfer_family,
                                    dst_queue_family=self.vk.family,
                                )
                            else:
                                self.vk.transition_image(
                                    cmd_tr,
                                    img,
                                    LAYOUT_SHADER_READ_ONLY,
                                    PIPELINE_TRANSFER,
                                    ACCESS_TRANSFER_WRITE,
                                    PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
                                    ACCESS_SHADER_READ,
                                )
                            self.vk.set_pending_transfer_wait(f_t)
                            var empty_ret = List[GpuBuffer]()
                            if self.gpu_robust.uploads.submit(self.vk, cmd_tr, empty_ret^) != 0:
                                used_xfer = True
                else:
                    _ = self.gpu_robust.uploads.submit_transfer(self.vk, t_cmd, t_slot)
        if not used_xfer:
            var staging = self.vk.create_buffer(total_bytes, local=False)
            if staging.cpu_address == 0:
                if staging.size > 0:
                    self.vk.destroy_buffer(staging)
                self.vk.destroy_image(img)
                self.gpu_robust.oom_fallbacks += 1
                return -1
            for m in range(mips):
                var sz = len(tex.gpu_mips[m])
                _ = external_call["memcpy", Int](
                    staging.cpu_address + offsets[m], Int(tex.gpu_mips[m].unsafe_ptr()), sz
                )
            var cmd = self.gpu_robust.uploads.begin(self.vk)
            if cmd < 0:
                self.vk.destroy_buffer(staging)
                self.vk.destroy_image(img)
                return -1
            self.vk.transition_image(cmd, img, LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
            for m in range(mips):
                self.vk.upload_image_mip(cmd, img, staging, offsets[m], m, widths[m], heights[m])
            self.vk.transition_image(
                cmd,
                img,
                LAYOUT_SHADER_READ_ONLY,
                PIPELINE_TRANSFER,
                ACCESS_TRANSFER_WRITE,
                PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
                ACCESS_SHADER_READ,
            )
            var retire = List[GpuBuffer]()
            retire.append(staging^)
            if self.gpu_robust.uploads.submit(self.vk, cmd, retire^) == 0:
                self.vk.destroy_image(img)
                return -1
        var out_slot = self._acquire_bindless_slot(img^, self.samp_aniso16, max_slot=max_slot)
        if out_slot >= 0:
            for ri in range(len(self.recovery_textures) - 1, -1, -1):
                if self.recovery_textures[ri].slot == out_slot:
                    _ = self.recovery_textures.pop(ri)
            var packed_mips = List[UInt8](length=total_bytes, fill=0)
            for m in range(mips):
                var sz = len(tex.gpu_mips[m])
                _ = external_call["memcpy", Int](
                    Int(packed_mips.unsafe_ptr()) + offsets[m], Int(tex.gpu_mips[m].unsafe_ptr()), sz
                )
            self.recovery_textures.append(
                _RecoveryTextureRecord(
                    out_slot,
                    tex.width,
                    tex.height,
                    packed_mips^,
                    srgb,
                    False,
                    fmt,
                    offsets^,
                    widths^,
                    heights^,
                )
            )
        return out_slot

    def _upload_raw_image_async(
        mut self,
        mut img: VulkanImage,
        data: List[UInt8],
        mip_offsets: List[Int],
        mip_widths: List[Int],
        mip_heights: List[Int],
    ) -> Bool:
        """Uploads raw/compressed image mip bytes through `gpu_robust.uploads` (async DMA transfer ring
        with GPU-side `transfer_timeline` wait when small enough, or async upload staging buffer with
        deferred retirement). Zero blocking `vk.wait()` on the main graphics queue!"""
        var total_bytes = len(data)
        var mips = len(mip_offsets)
        if total_bytes <= 0 or mips <= 0:
            return False
        var used_xfer = False
        if self.gpu_robust.uploads.has_transfer_ring() and total_bytes <= 1536 * 1024:
            var tx = self.gpu_robust.uploads.begin_transfer(self.vk)
            var t_cmd = tx[0]
            var t_slot = tx[1]
            if t_cmd >= 0 and t_slot >= 0:
                var sl = self.gpu_robust.uploads.stage_transfer_bytes(
                    self.vk, t_slot, Int(data.unsafe_ptr()), total_bytes
                )
                if sl.size >= total_bytes and sl.slab_idx < 0 and t_slot < len(self.gpu_robust.uploads.transfer_ring.slot_buffers):
                    self.vk.transition_image(t_cmd, img, LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
                    for m in range(mips):
                        self.vk.upload_image_mip(
                            t_cmd,
                            img,
                            self.gpu_robust.uploads.transfer_ring.slot_buffers[t_slot],
                            sl.offset + mip_offsets[m],
                            m,
                            mip_widths[m],
                            mip_heights[m],
                        )
                    var need_qfot = self.vk.transfer_family != self.vk.family
                    if need_qfot:
                        self.vk.transition_image(
                            t_cmd,
                            img,
                            LAYOUT_SHADER_READ_ONLY,
                            PIPELINE_TRANSFER,
                            ACCESS_TRANSFER_WRITE,
                            PIPELINE_BOTTOM,
                            0,
                            src_queue_family=self.vk.transfer_family,
                            dst_queue_family=self.vk.family,
                        )
                        img.layout = LAYOUT_TRANSFER_TARGET
                    var f_t = self.gpu_robust.uploads.submit_transfer(self.vk, t_cmd, t_slot)
                    if f_t != 0:
                        var cmd_tr = self.gpu_robust.uploads.begin(self.vk)
                        if cmd_tr >= 0:
                            if need_qfot:
                                self.vk.transition_image(
                                    cmd_tr,
                                    img,
                                    LAYOUT_SHADER_READ_ONLY,
                                    PIPELINE_TOP,
                                    0,
                                    PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
                                    ACCESS_SHADER_READ,
                                    src_queue_family=self.vk.transfer_family,
                                    dst_queue_family=self.vk.family,
                                )
                            else:
                                self.vk.transition_image(
                                    cmd_tr,
                                    img,
                                    LAYOUT_SHADER_READ_ONLY,
                                    PIPELINE_TRANSFER,
                                    ACCESS_TRANSFER_WRITE,
                                    PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
                                    ACCESS_SHADER_READ,
                                )
                            self.vk.set_pending_transfer_wait(f_t)
                            var empty_ret = List[GpuBuffer]()
                            if self.gpu_robust.uploads.submit(self.vk, cmd_tr, empty_ret^) != 0:
                                used_xfer = True
                else:
                    _ = self.gpu_robust.uploads.submit_transfer(self.vk, t_cmd, t_slot)
        if used_xfer:
            return True
        var staging = self.vk.create_buffer(total_bytes, local=False)
        if staging.cpu_address == 0:
            if staging.size > 0:
                self.vk.destroy_buffer(staging)
            self.gpu_robust.oom_fallbacks += 1
            return False
        _ = external_call["memcpy", Int](staging.cpu_address, Int(data.unsafe_ptr()), total_bytes)
        _ = len(data)
        var cmd = self.gpu_robust.uploads.begin(self.vk)
        if cmd < 0:
            self.vk.destroy_buffer(staging)
            return False
        self.vk.transition_image(cmd, img, LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
        for m in range(mips):
            self.vk.upload_image_mip(cmd, img, staging, mip_offsets[m], m, mip_widths[m], mip_heights[m])
        self.vk.transition_image(
            cmd,
            img,
            LAYOUT_SHADER_READ_ONLY,
            PIPELINE_TRANSFER,
            ACCESS_TRANSFER_WRITE,
            PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
            ACCESS_SHADER_READ,
        )
        var retire = List[GpuBuffer]()
        retire.append(staging^)
        return self.gpu_robust.uploads.submit(self.vk, cmd, retire^) != 0

    def upload_bc5_normal_texture(
        mut self,
        normals: List[Vec3],
        width: Int,
        height: Int,
        generate_mips: Bool = True,
        max_slot: Int = AAA_MAX_BINDLESS,
    ) -> Int:
        """Compresses unit tangent normals into a `BC5_UNORM` mipmap pyramid and uploads asynchronously
        via `gpu_robust.uploads` (with OOM eviction retry and TDR `_RecoveryTextureRecord` retention)."""
        if self.vk.device == 0 or not self._has_bindless_capacity(1, max_slot):
            return -1
        if width <= 0 or height <= 0 or width > 16384 or height > 16384 or width > 40_000_000 // height:
            return -1
        if len(normals) < width * height:
            return -1
        var mips = 1
        if generate_mips:
            var d = min(width, height)
            while d > 4 and mips < 8:
                d >>= 1
                mips += 1

        var cur_n = normals.copy()
        var cw = width
        var ch = height
        var mip_bytes = List[List[UInt8]]()
        var mip_widths = List[Int](capacity=mips)
        var mip_heights = List[Int](capacity=mips)
        var total_st = 0
        for m in range(mips):
            var bc5 = encode_bc5_normals(cur_n, cw, ch)
            if len(bc5) == 0:
                return -1
            total_st += (len(bc5) + 15) & ~15
            mip_bytes.append(bc5^)
            mip_widths.append(cw)
            mip_heights.append(ch)
            if m + 1 < mips:
                var ds = downsample_normals_2x(cur_n, cw, ch)
                cur_n = ds[0].copy()
                cw = ds[1]
                ch = ds[2]

        var img = self.vk.create_image_2d(width, height, FORMAT_BC5_UNORM, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=mips)
        if img.image == 0 and self._evict_streamed_for_memory():
            img = self.vk.create_image_2d(width, height, FORMAT_BC5_UNORM, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=mips)
        if img.image == 0:
            self.gpu_robust.oom_fallbacks += 1
            return -1

        var packed = List[UInt8](length=total_st, fill=0)
        var mip_offsets = List[Int](capacity=mips)
        var st_off = 0
        for m in range(mips):
            var n_b = len(mip_bytes[m])
            _ = external_call["memcpy", Int](Int(packed.unsafe_ptr()) + st_off, Int(mip_bytes[m].unsafe_ptr()), n_b)
            mip_offsets.append(st_off)
            st_off += (n_b + 15) & ~15
        _ = len(mip_bytes)

        if not self._upload_raw_image_async(img, packed, mip_offsets, mip_widths, mip_heights):
            self.vk.destroy_image(img)
            return -1

        var out_slot = self._acquire_bindless_slot(img^, self.samp_aniso16, max_slot=max_slot)
        if out_slot >= 0:
            for ri in range(len(self.recovery_textures) - 1, -1, -1):
                if self.recovery_textures[ri].slot == out_slot:
                    _ = self.recovery_textures.pop(ri)
            self.recovery_textures.append(
                _RecoveryTextureRecord(
                    out_slot,
                    width,
                    height,
                    packed^,
                    False,
                    False,
                    FORMAT_BC5_UNORM,
                    mip_offsets^,
                    mip_widths^,
                    mip_heights^,
                )
            )
        return out_slot

    def upload_bc6h_texture(
        mut self,
        hdr_pixels: List[Vec3],
        width: Int,
        height: Int,
        max_slot: Int = AAA_MAX_BINDLESS,
    ) -> Int:
        if self.vk.device == 0 or not self._has_bindless_capacity(1, max_slot):
            return -1
        if width <= 0 or height <= 0 or width > 16384 or height > 16384 or width > 40_000_000 // height:
            return -1
        if len(hdr_pixels) < width * height:
            return -1
        var bc6 = encode_bc6h_hdr(hdr_pixels, width, height)
        if len(bc6) == 0:
            return -1
        var img = self.vk.create_image_2d(width, height, FORMAT_BC6H_UFLOAT, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=1)
        if img.image == 0 and self._evict_streamed_for_memory():
            img = self.vk.create_image_2d(width, height, FORMAT_BC6H_UFLOAT, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=1)
        if img.image == 0:
            self.gpu_robust.oom_fallbacks += 1
            return -1
        var mip_offsets = List[Int]()
        mip_offsets.append(0)
        var mip_widths = List[Int]()
        mip_widths.append(width)
        var mip_heights = List[Int]()
        mip_heights.append(height)
        if not self._upload_raw_image_async(img, bc6, mip_offsets, mip_widths, mip_heights):
            self.vk.destroy_image(img)
            return -1
        var out_slot = self._acquire_bindless_slot(img^, self.samp_linear_clamp, max_slot=max_slot)
        if out_slot >= 0:
            for ri in range(len(self.recovery_textures) - 1, -1, -1):
                if self.recovery_textures[ri].slot == out_slot:
                    _ = self.recovery_textures.pop(ri)
            self.recovery_textures.append(
                _RecoveryTextureRecord(
                    out_slot,
                    width,
                    height,
                    bc6^,
                    False,
                    False,
                    FORMAT_BC6H_UFLOAT,
                    mip_offsets^,
                    mip_widths^,
                    mip_heights^,
                )
            )
        return out_slot

    def upload_rgba16f_texture(
        mut self,
        rgba16f: List[UInt16],
        width: Int,
        height: Int,
        max_slot: Int = AAA_MAX_BINDLESS,
        linear_repeat: Bool = False,
    ) -> Int:
        """Uploads raw packed `RGBA16F` texels (`len >= width * height * 4` `UInt16` half-floats)
        asynchronously via `gpu_robust.uploads` into `BIND_AAA_BINDLESS_TEX` (`FORMAT_R16G16B16A16_SFLOAT`),
        with OOM eviction retry and TDR `_RecoveryTextureRecord` retention."""
        if (
            self.vk.device == 0
            or not self._has_bindless_capacity(1, max_slot)
            or width <= 0
            or height <= 0
            or width > 16384
            or height > 16384
            or width > 40_000_000 // height
        ):
            return -1
        var need_u16 = width * height * 4
        if len(rgba16f) < need_u16:
            return -1
        var img = self.vk.create_image_2d(
            width, height, FORMAT_R16G16B16A16_SFLOAT, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=1
        )
        if img.image == 0 and self._evict_streamed_for_memory():
            img = self.vk.create_image_2d(
                width, height, FORMAT_R16G16B16A16_SFLOAT, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=1
            )
        if img.image == 0:
            self.gpu_robust.oom_fallbacks += 1
            return -1
        var byte_sz = need_u16 * 2
        var raw_bytes = List[UInt8](length=byte_sz, fill=0)
        _ = external_call["memcpy", Int](Int(raw_bytes.unsafe_ptr()), Int(rgba16f.unsafe_ptr()), byte_sz)
        _ = len(rgba16f)
        var mip_offsets = List[Int]()
        mip_offsets.append(0)
        var mip_widths = List[Int]()
        mip_widths.append(width)
        var mip_heights = List[Int]()
        mip_heights.append(height)
        if not self._upload_raw_image_async(img, raw_bytes, mip_offsets, mip_widths, mip_heights):
            self.vk.destroy_image(img)
            return -1
        var samp = self.samp_linear_repeat if (linear_repeat and self.samp_linear_repeat != 0) else self.samp_linear_clamp
        var out_slot = self._acquire_bindless_slot(img^, samp, max_slot=max_slot)
        if out_slot >= 0:
            for ri in range(len(self.recovery_textures) - 1, -1, -1):
                if self.recovery_textures[ri].slot == out_slot:
                    _ = self.recovery_textures.pop(ri)
            self.recovery_textures.append(
                _RecoveryTextureRecord(
                    out_slot,
                    width,
                    height,
                    raw_bytes^,
                    linear_repeat,
                    False,
                    FORMAT_R16G16B16A16_SFLOAT,
                    mip_offsets^,
                    mip_widths^,
                    mip_heights^,
                )
            )
        return out_slot

    def upload_rgba8_texture(
        mut self,
        rgba8: List[UInt8],
        width: Int,
        height: Int,
        max_slot: Int = AAA_MAX_BINDLESS,
        srgb: Bool = False,
        color_attachment: Bool = False,
    ) -> Int:
        """Uploads raw `RGBA8_UNORM` texels (`len >= width * height * 4`) into `BIND_AAA_BINDLESS_TEX`."""
        if (
            self.vk.device == 0
            or not self._has_bindless_capacity(1, max_slot)
            or width <= 0
            or height <= 0
            or width > 16384
            or height > 16384
            or width > 40_000_000 // height
        ):
            return -1
        var need_u8 = width * height * 4
        if len(rgba8) < need_u8:
            return -1
        var usage = IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED
        if color_attachment:
            usage |= IMAGE_USAGE_COLOR_ATTACHMENT
        var fmt = FORMAT_R8G8B8A8_SRGB if srgb else FORMAT_R8G8B8A8_UNORM
        var img = self.vk.create_image_2d(width, height, fmt, usage, mip_levels=1)
        if img.image == 0 and self._evict_streamed_for_memory():
            img = self.vk.create_image_2d(width, height, fmt, usage, mip_levels=1)
        if img.image == 0:
            return -1
        var mip_offsets = List[Int](capacity=1)
        var mip_widths = List[Int](capacity=1)
        var mip_heights = List[Int](capacity=1)
        mip_offsets.append(0)
        mip_widths.append(width)
        mip_heights.append(height)
        if not self._upload_raw_image_async(img, rgba8, mip_offsets, mip_widths, mip_heights):
            self.vk.destroy_image(img)
            return -1
        var out_slot = self._acquire_bindless_slot(img^, self.samp_linear_clamp, max_slot=max_slot)
        if out_slot >= 0:
            # Retain CPU pixel payload for lossless `recover_from_device_loss()` re-hydration
            for ri in range(len(self.recovery_textures) - 1, -1, -1):
                if self.recovery_textures[ri].slot == out_slot:
                    _ = self.recovery_textures.pop(ri)
            var saved_px = List[UInt8](capacity=need_u8)
            for bi in range(need_u8):
                saved_px.append(rgba8[bi])
            self.recovery_textures.append(
                _RecoveryTextureRecord(
                    out_slot,
                    width,
                    height,
                    saved_px^,
                    srgb,
                    color_attachment,
                    UInt32(0),
                    List[Int](),
                    List[Int](),
                    List[Int](),
                )
            )
        return out_slot

    def update_rgba8_region(mut self, slot: Int, x: Int, y: Int, w: Int, h: Int, rgba: List[UInt8]) -> Bool:
        """Replace texels of a single-level RGBA8 image, preserving its allocation and descriptors."""
        if slot < 0 or slot >= len(self.bindless_images) or x < 0 or y < 0 or w <= 0 or h <= 0:
            return False
        ref current = self.bindless_images[slot]
        if (current.image == 0 or current.mip_levels != 1 or current.layers != 1
            or (current.format != FORMAT_R8G8B8A8_UNORM and current.format != FORMAT_R8G8B8A8_SRGB)
            or x > current.width - w or y > current.height - h or len(rgba) != w*h*4):
            return False
        self._wait_cmd_slot0()
        self.ensure_staging_capacity(len(rgba))
        if self.buf_staging.cpu_address == 0 or self.buf_staging.size < len(rgba) or not self.vk.begin_commands(0):
            return False
        _ = external_call["memcpy", Int](self.buf_staging.cpu_address, Int(rgba.unsafe_ptr()), len(rgba))
        _ = len(rgba)
        ref img = self.bindless_images[slot]
        self.vk.transition_image(0, img, LAYOUT_TRANSFER_TARGET, PIPELINE_ALL_COMMANDS, ACCESS_SHADER_READ,
                                 PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
        self.vk.upload_image_subregion(0, img, self.buf_staging, 0, x, y, w, h)
        self.vk.transition_image(0, img, LAYOUT_SHADER_READ_ONLY, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE,
                                 PIPELINE_ALL_COMMANDS, ACCESS_SHADER_READ)
        var fence = self.vk.submit(0)
        return fence != 0 and self.vk.wait(fence)

    def upload_ui_font_atlas(mut self, font: SdfFont) -> Int:
        """Uploads a 1-channel SDF (`R8_UNORM`) or 3/4-channel MSDF/MTSDF (`RGBA8_UNORM`)
        `SdfFont` atlas into a bindless texture slot for `PRIM_GLYPH` multi-font rendering."""
        if (
            self.vk.device == 0
            or not font.valid
            or font.atlas_width <= 0
            or font.atlas_height <= 0
            or font.atlas_width > 16384
            or font.atlas_height > 16384
            or font.atlas_width > 40_000_000 // font.atlas_height
        ):
            return -1
        if len(self.bindless_images) >= AAA_MAX_BINDLESS:
            return -1
        var fw = font.atlas_width
        var fh = font.atlas_height
        var ch = max(1, font.channels)
        if ch >= 3:
            var pix_cnt = fw * fh
            var rgba = List[UInt8](length=pix_cnt * 4, fill=255)
            if ch == 4 and len(font.atlas) >= pix_cnt * 4:
                for i in range(pix_cnt * 4):
                    rgba[i] = font.atlas[i]
            elif ch == 3 and len(font.atlas) >= pix_cnt * 3:
                for p in range(pix_cnt):
                    rgba[p * 4 + 0] = font.atlas[p * 3 + 0]
                    rgba[p * 4 + 1] = font.atlas[p * 3 + 1]
                    rgba[p * 4 + 2] = font.atlas[p * 3 + 2]
                    rgba[p * 4 + 3] = 255
            else:
                return -1
            return self.upload_rgba8_texture(rgba, fw, fh)

        var need_u8 = fw * fh
        if len(font.atlas) < need_u8:
            return -1
        var img = self.vk.create_image_2d(
            fw, fh, FORMAT_R8_UNORM, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=1
        )
        if img.image == 0:
            return -1
        # Async DMA upload via `gpu_robust.uploads` (zero blocking `_wait_cmd_slot0` / `vk.wait`, #001)!
        var u8_data = List[UInt8](length=need_u8, fill=UInt8(0))
        _ = external_call["memcpy", Int](Int(u8_data.unsafe_ptr()), Int(font.atlas.unsafe_ptr()), need_u8)
        _ = len(font.atlas)
        var m_offs = List[Int](capacity=1)
        m_offs.append(0)
        var m_ws = List[Int](capacity=1)
        m_ws.append(fw)
        var m_hs = List[Int](capacity=1)
        m_hs.append(fh)
        if not self._upload_raw_image_async(img, u8_data, m_offs, m_ws, m_hs):
            self.vk.destroy_image(img)
            return -1
        var slot = len(self.bindless_images)
        var view = img.view
        var vram_sz = img.memory_bytes
        self.bindless_images.append(img^)
        self._ensure_bindless_meta(slot)
        self.bindless_resident_min_mip[slot] = 0
        self.bindless_vram_bytes[slot] = vram_sz
        self.bindless_layouts_init[slot] = True
        self.bindless_slot_generations[slot] = self._alloc_next_bindless_gen()
        self._write_or_queue_bindless(slot, self.samp_linear_clamp, view)
        return slot

    def update_ui_font_atlas_slot(mut self, slot: Int, font: SdfFont) -> Bool:
        """Re-uploads an already-registered UI font atlas slot (supports R8 SDF and RGBA8 MSDF/MTSDF)."""
        if (
            not font.valid
            or slot < 0
            or slot >= len(self.bindless_images)
            or self.bindless_images[slot].image == 0
            or font.atlas_width <= 0
            or font.atlas_height <= 0
        ):
            return False
        var fw = font.atlas_width
        var fh = font.atlas_height
        var ch = max(1, font.channels)
        var pix_cnt = fw * fh
        var upload_bytes = pix_cnt * (4 if ch >= 3 else 1)
        self._wait_cmd_slot0()
        self.ensure_staging_capacity(upload_bytes)
        if ch >= 3:
            var rgba = List[UInt8](length=upload_bytes, fill=255)
            if ch == 4 and len(font.atlas) >= upload_bytes:
                for i in range(upload_bytes):
                    rgba[i] = font.atlas[i]
            elif ch == 3 and len(font.atlas) >= pix_cnt * 3:
                for p in range(pix_cnt):
                    rgba[p * 4 + 0] = font.atlas[p * 3 + 0]
                    rgba[p * 4 + 1] = font.atlas[p * 3 + 1]
                    rgba[p * 4 + 2] = font.atlas[p * 3 + 2]
                    rgba[p * 4 + 3] = 255
            else:
                return False
            _ = external_call["memcpy", Int](self.buf_staging.cpu_address, Int(rgba.unsafe_ptr()), upload_bytes)
            _ = len(rgba)
        else:
            if len(font.atlas) < upload_bytes:
                return False
            _ = external_call["memcpy", Int](self.buf_staging.cpu_address, Int(font.atlas.unsafe_ptr()), upload_bytes)
            _ = len(font.atlas)
        if not self.vk.begin_commands(0):
            return False
        self.vk.transition_image(
            0,
            self.bindless_images[slot],
            LAYOUT_TRANSFER_TARGET,
            PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
            ACCESS_SHADER_READ,
            PIPELINE_TRANSFER,
            ACCESS_TRANSFER_WRITE,
        )
        self.vk.upload_image_mip(0, self.bindless_images[slot], self.buf_staging, 0, 0, fw, fh)
        self.vk.transition_image(
            0,
            self.bindless_images[slot],
            LAYOUT_SHADER_READ_ONLY,
            PIPELINE_TRANSFER,
            ACCESS_TRANSFER_WRITE,
            PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
            ACCESS_SHADER_READ,
        )
        var f = self.vk.submit(0)
        if f != 0:
            _ = self.vk.wait(f)
        return True

    def upload_terrain_heightmap_rgba16f(mut self, heights: List[Float32], width: Int, height: Int) -> Int:
        """Packs scalar `[0..1]` (or normalized) terrain height samples into `RGBA16F` `(h, 0.5, 0.5, 1.0)`
        and uploads to `BIND_AAA_BINDLESS_TEX` (`samp_linear_clamp`)."""
        if width <= 0 or height <= 0 or len(heights) < width * height:
            return -1
        var texels = width * height
        var packed = List[UInt16](length=texels * 4, fill=0)
        var half_h = f32_to_f16_bits(Float32(0.5))
        var one_h = f32_to_f16_bits(Float32(1.0))
        for i in range(texels):
            packed[i * 4 + 0] = f32_to_f16_bits(heights[i])
            packed[i * 4 + 1] = half_h
            packed[i * 4 + 2] = half_h
            packed[i * 4 + 3] = one_h
        return self.upload_rgba16f_texture(packed, width, height)

    def add_material(mut self, mat: AaaMaterial) -> Int:
        while len(self.free_material_ids) > 0:
            var cand = self.free_material_ids.pop()
            if cand < 0 or cand >= len(self.materials):
                continue
            if cand < len(self.material_live) and self.material_live[cand]:
                continue
            while len(self.material_live) <= cand:
                self.material_live.append(False)
            self.materials[cand] = mat.copy()
            self.material_live[cand] = True
            var words = List[UInt32]()
            mat.append_words(words)
            self._wait_all_in_flight()
            self._upload_to_device_local_sync(
                Int(words.unsafe_ptr()), len(words) * 4, BIND_AAA_MATERIALS, cand * AAA_MATERIAL_WORDS * 4
            )
            _ = len(words)
            return cand
        var id = len(self.materials)
        var needed_bytes = (id + 1) * AAA_MATERIAL_WORDS * 4
        if not self._grow_storage_buffer(needed_bytes, BIND_AAA_MATERIALS, 0, False, True):
            return -1
        self.materials.append(mat.copy())
        while len(self.material_live) < id:
            self.material_live.append(True)
        self.material_live.append(True)
        var words = List[UInt32]()
        mat.append_words(words)
        self._upload_to_device_local_sync(Int(words.unsafe_ptr()), len(words) * 4, BIND_AAA_MATERIALS, id * AAA_MATERIAL_WORDS * 4)
        _ = len(words)
        return id

    def remove_material(mut self, mat_id: Int) -> Bool:
        """Retires `mat_id` and returns its slot to `free_material_ids` for reuse."""
        if mat_id < 0 or mat_id >= len(self.materials):
            return False
        while len(self.material_live) <= mat_id:
            self.material_live.append(True)
        if not self.material_live[mat_id]:
            return False
        self.material_live[mat_id] = False
        self.materials[mat_id] = AaaMaterial()
        self.raster_fallbacks.set_material_alpha_blend(mat_id, Float32(-1.0))
        for i in range(len(self.glass_materials) - 1, -1, -1):
            if self.glass_materials[i].material_id == mat_id:
                _ = self.glass_materials.pop(i)
        for i in range(len(self.cel_materials) - 1, -1, -1):
            if self.cel_materials[i].material_id == mat_id:
                var prev_out = self.cel_materials[i].outline_material_id
                _ = self.cel_materials.pop(i)
                if prev_out != mat_id:
                    self._push_free_outline_mat(prev_out)
            elif self.cel_materials[i].outline_material_id == mat_id:
                self.cel_materials[i].outline_material_id = AAA_CEL_NO_OUTLINE_MAT
        for i in range(len(self.vfx_materials) - 1, -1, -1):
            if self.vfx_materials[i].material_id == mat_id:
                _ = self.vfx_materials.pop(i)
        for i in range(len(self.free_outline_mat_ids) - 1, -1, -1):
            if self.free_outline_mat_ids[i] == mat_id:
                _ = self.free_outline_mat_ids.pop(i)
        self.free_material_ids.append(mat_id)
        return True

    def add_glass_material(mut self, glass: AaaGlassParams, surface: AaaMaterial = AaaMaterial()) -> Int:
        """Adds a transparent, refractive material (`aaa_glass.mojo`): a smooth dielectric surface of base
        color `tint * opacity` that the glass pass makes see-through. `glass.material_id` is ignored.
        Returns the material id, or -1 when the material or glass table is full."""
        if len(self.glass_materials) >= AAA_MAX_GLASS_MATERIALS:
            return -1
        var id = self.add_material(glass.surface_material(surface.copy()))
        if id < 0:
            return -1
        var g = glass.copy()
        g.material_id = id
        self.glass_materials.append(g^)
        return id

    def update_glass_material(mut self, mat_id: Int, glass: AaaGlassParams) -> Bool:
        """Changes a glass material's optics (and its surface to match); False if `mat_id` is not glass."""
        for i in range(len(self.glass_materials)):
            if self.glass_materials[i].material_id == mat_id:
                var g = glass.copy()
                g.material_id = mat_id
                var mat = self.materials[mat_id].copy()
                mat.base_color = Vec3(g.tint.x * g.opacity, g.tint.y * g.opacity, g.tint.z * g.opacity)
                mat.roughness = g.roughness
                mat.metallic = Float32(0.0)
                self.update_material(mat_id, mat)
                self.glass_materials[i] = g^
                return True
        return False

    def is_glass_material(self, mat_id: Int) -> Bool:
        for g in self.glass_materials:
            if g.material_id == mat_id:
                return True
        return False

    def _push_free_outline_mat(mut self, out_id: Int):
        if out_id < 0 or out_id >= AAA_CEL_NO_OUTLINE_MAT or out_id >= len(self.materials):
            return
        if out_id < len(self.material_live) and not self.material_live[out_id]:
            return
        for i in range(len(self.free_outline_mat_ids)):
            if self.free_outline_mat_ids[i] == out_id:
                return
        self.free_outline_mat_ids.append(out_id)

    def _alloc_or_reuse_outline_mat(mut self, outline_color: Vec3) -> Int:
        var om = AaaMaterial(
            base_color=outline_color,
            roughness=1.0,
            metallic=0.0,
        )
        om.specular_factor = Float32(0.0)
        while len(self.free_outline_mat_ids) > 0:
            var cand = self.free_outline_mat_ids.pop()
            if (
                cand >= 0
                and cand < AAA_CEL_NO_OUTLINE_MAT
                and cand < len(self.materials)
                and (cand >= len(self.material_live) or self.material_live[cand])
            ):
                self.queue_material_update(cand, om)
                return cand
        return self.add_material(om)

    def add_cel_material(mut self, mat: AaaMaterial, cel: AaaCelParams) -> Int:
        """Registers an `AaaMaterial` paired with `AaaCelParams` (`ILM`, `SSS`, `Inner-Ink`, `Hair-Halo`, `Rim`,
        and automatic hardware `CULL_MODE_FRONT` clip-space outline material allocation when `outline_width_px > 0`)."""
        if len(self.cel_materials) >= AAA_MAX_CEL_MATERIALS:
            return -1
        var id = self.add_material(mat)
        if id < 0:
            return -1
        var c = cel.copy()
        c.material_id = id
        if c.outline_width_px > Float32(0.001):
            var out_id = self._alloc_or_reuse_outline_mat(c.outline_color)
            c.outline_material_id = (
                out_id if (out_id >= 0 and out_id < AAA_CEL_NO_OUTLINE_MAT) else AAA_CEL_NO_OUTLINE_MAT
            )
        else:
            c.outline_material_id = AAA_CEL_NO_OUTLINE_MAT
        self.cel_materials.append(c^)
        return id

    def update_cel_material(mut self, mat_id: Int, cel: AaaCelParams) -> Bool:
        """Updates an existing `AaaCelParams` entry in-place (preserving or allocating its `outline_material_id`)."""
        for i in range(len(self.cel_materials)):
            if self.cel_materials[i].material_id == mat_id:
                var c = cel.copy()
                c.material_id = mat_id
                var prev_out = self.cel_materials[i].outline_material_id
                if c.outline_width_px > Float32(0.001):
                    if (
                        prev_out >= 0
                        and prev_out < AAA_CEL_NO_OUTLINE_MAT
                        and prev_out < len(self.materials)
                        and (prev_out >= len(self.material_live) or self.material_live[prev_out])
                    ):
                        var om = self.materials[prev_out].copy()
                        om.base_color = c.outline_color
                        self.queue_material_update(prev_out, om)
                        c.outline_material_id = prev_out
                    else:
                        var out_id = self._alloc_or_reuse_outline_mat(c.outline_color)
                        c.outline_material_id = (
                            out_id if (out_id >= 0 and out_id < AAA_CEL_NO_OUTLINE_MAT) else AAA_CEL_NO_OUTLINE_MAT
                        )
                else:
                    self._push_free_outline_mat(prev_out)
                    c.outline_material_id = AAA_CEL_NO_OUTLINE_MAT
                self.cel_materials[i] = c^
                return True
        return False

    def is_cel_outlined_material(self, mat_id: Int) -> Bool:
        for i in range(len(self.cel_materials)):
            ref c = self.cel_materials[i]
            if c.material_id == mat_id and c.outline_width_px > Float32(0.001) and c.outline_material_id < AAA_CEL_NO_OUTLINE_MAT:
                return True
        return False

    def add_vfx_material(mut self, mat: AaaMaterial, vfx: AaaStylizedVfxParams) -> Int:
        """Registers an eroding, UV-scrolling 3D anime VFX material (`AaaStylizedVfxParams`).
        Automatically enables Bucket-2 hardware alpha-cutout (`alpha_cutoff = 0.48`) so eroded holes
        cut out geometry silhouettes cleanly in `VisBuffer`!"""
        if len(self.vfx_materials) >= AAA_MAX_VFX_MATERIALS:
            return -1
        var m = mat.copy()
        if m.alpha_cutoff <= Float32(0.001):
            m.alpha_cutoff = Float32(0.48)
        var id = self.add_material(m)
        if id < 0:
            return -1
        var v = vfx.copy()
        v.material_id = id
        self.vfx_materials.append(v^)
        return id

    def update_vfx_material(mut self, mat_id: Int, vfx: AaaStylizedVfxParams) -> Bool:
        for i in range(len(self.vfx_materials)):
            if self.vfx_materials[i].material_id == mat_id:
                var v = vfx.copy()
                v.material_id = mat_id
                self.vfx_materials[i] = v^
                return True
        return False

    def submit_shockwave(mut self, ring: AaaShockwaveRing):
        """Submits a screen-space R/G/B chromatic-dispersion radial shockwave ring for this frame (`<= 4`)."""
        if len(self.frame_shockwaves) < AAA_MAX_SHOCKWAVES:
            self.frame_shockwaves.append(ring.copy())

    def set_impact_frame(mut self, params: AaaImpactFrameParams):
        """Configures high-contrast radial-streak anime **Manga Impact Frame** post-processing (`blend = 0` disables)."""
        self.impact_frame = params.copy()

    def clear_impact_frame(mut self):
        self.impact_frame = AaaImpactFrameParams()

    def update_material(mut self, mat_id: Int, mat: AaaMaterial):
        if mat_id < 0 or mat_id >= len(self.materials):
            return
        self.materials[mat_id] = mat.copy()
        var words = List[UInt32]()
        mat.append_words(words)
        self._wait_all_in_flight()
        self._upload_to_device_local_sync(Int(words.unsafe_ptr()), len(words) * 4, BIND_AAA_MATERIALS, mat_id * AAA_MATERIAL_WORDS * 4)
        _ = len(words)

    def add_material_asset(mut self, mat: MaterialAsset) -> Int:
        """Uploads a unified `28`-word (`AAA_MATERIAL_WORDS`) `MaterialAsset` directly into `buf_materials` (`Binding 4`).
        `MAT_FLAG_ALPHA_BLEND` materials render in the sorted forward blended pass with their `opacity`."""
        var aaa = material_asset_to_aaa_16bit(mat)
        var opacity = aaa.opacity
        var mat_id = self.add_material(aaa)
        if (mat.flags & MAT_FLAG_ALPHA_BLEND) != 0:
            self.raster_fallbacks.set_material_alpha_blend(mat_id, opacity)
        return mat_id

    def add_transparent_material(mut self, mat: AaaMaterial, opacity: Float32) -> Int:
        """Adds a material drawn by the sorted, depth-tested forward blended pass with `opacity` (times albedo alpha)."""
        var mat_id = self.add_material(mat)
        self.raster_fallbacks.set_material_alpha_blend(mat_id, opacity)
        return mat_id

    def set_material_alpha_blend(mut self, mat_id: Int, opacity: Float32):
        """Moves `mat_id` into (`opacity >= 0`) or out of (`opacity < 0`) the forward blended pass."""
        self.raster_fallbacks.set_material_alpha_blend(mat_id, opacity)

    def update_material_asset(mut self, mat_id: Int, mat: MaterialAsset):
        """Updates an existing material slot in `buf_materials` (`Binding 4`) from a `MaterialAsset`."""
        self.update_material(mat_id, material_asset_to_aaa_16bit(mat))

    def queue_material_update(mut self, mat_id: Int, mat: AaaMaterial):
        """Updates CPU `materials[mat_id]` immediately and stages a non-stalling `buf_materials` copy for `render_frame()`."""
        if mat_id < 0 or mat_id >= len(self.materials):
            return
        self.materials[mat_id] = mat.copy()
        var words = List[UInt32](capacity=AAA_MATERIAL_WORDS)
        mat.append_words(words)
        self.pending_material_copies.append((mat_id * AAA_MATERIAL_WORDS * 4, words^))

    def queue_material_asset_update(mut self, mat_id: Int, mat: MaterialAsset):
        """Queues a non-stalling `MaterialAsset` update into `buf_materials` (`Binding 4`)."""
        self.queue_material_update(mat_id, material_asset_to_aaa_16bit(mat))

    def register_surface_shader_spirv(
        mut self,
        name: String,
        spv: List[UInt32],
        mat: AaaMaterial = AaaMaterial(),
        params: ShaderParamBlock = ShaderParamBlock(),
    ) -> Tuple[Int, Int]:
        """Registers a custom `SurfaceShader` SPIR-V pipeline and creates a material bound to it.
        Returns `(mat_id, shader_id)` or `(-1, -1)` on invalid SPIR-V / inactive renderer."""
        if not self.active or self.vk.device == 0:
            return (-1, -1)
        if not validate_spirv_module(spv).valid:
            return (-1, -1)
        var pipe = self.vk.create_aaa_compute_pipeline(self.pipe_layout, spv)
        if pipe == 0:
            return (-1, -1)
        var shader_id = len(self.surface_shaders)
        var m = mat.copy()
        m.custom_shader_id = shader_id
        var mat_id = self.add_material(m)
        if mat_id < 0:
            self.vk.destroy_pipeline(pipe)
            return (-1, -1)
        self.surface_shaders.append(AaaSurfaceShaderEntry(name, pipe, spv.copy()))
        self.surface_shader_params.append(params.copy())
        self.surface_shader_params_live.append(params.used_floats > 0)
        self.surface_shader_wpo_pipes.append(0)
        self.surface_shader_alpha_pipes.append(0)
        self.surface_shader_wpo_shadow_pipes.append(0)
        if name.byte_length() > 0:
            self.surface_shader_name_to_id[name] = shader_id
        return (mat_id, shader_id)

    def register_surface_shader_aux_spirv(
        mut self,
        shader_id: Int,
        wpo_vertex_spv: List[UInt32] = List[UInt32](),
        alpha_frag_spv: List[UInt32] = List[UInt32](),
        wpo_fwd_vertex_spv: List[UInt32] = List[UInt32](),
    ) -> Tuple[Int, Int]:
        """Compiles optional custom World-Position-Offset (vertex + depth-only shadow) and/or custom
        Alpha-Test (fragment) VisBuffer graphics pipelines for a registered custom `SurfaceShader` (`shader_id`).
        Returns `(wpo_pipe, alpha_pipe)` (0 for any stage omitted or invalid)."""
        if not self.active or self.vk.device == 0 or shader_id < 0 or shader_id >= len(self.surface_shaders):
            return (0, 0)
        while len(self.surface_shader_wpo_pipes) <= shader_id:
            self.surface_shader_wpo_pipes.append(0)
        while len(self.surface_shader_alpha_pipes) <= shader_id:
            self.surface_shader_alpha_pipes.append(0)
        while len(self.surface_shader_wpo_shadow_pipes) <= shader_id:
            self.surface_shader_wpo_shadow_pipes.append(0)
        var wpo_pipe = self.surface_shader_wpo_pipes[shader_id]
        var alpha_pipe = self.surface_shader_alpha_pipes[shader_id]
        if len(wpo_vertex_spv) > 0 and validate_spirv_module(wpo_vertex_spv).valid:
            var new_wpo = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                wpo_vertex_spv,
                visbuffer_fragment_shader(),
                has_color=True,
                color_format=FORMAT_R32G32_UINT,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=True,
                depth_compare=COMPARE_GREATER_OR_EQUAL,
                cull_mode=CULL_MODE_BACK,
                front_face=FRONT_FACE_CW,
            )
            if new_wpo != 0:
                if wpo_pipe != 0:
                    self.vk.destroy_pipeline(wpo_pipe)
                wpo_pipe = new_wpo
                self.surface_shader_wpo_pipes[shader_id] = wpo_pipe
            var new_sh = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                wpo_vertex_spv,
                List[UInt32](),
                has_color=False,
                color_format=0,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=True,
                depth_compare=COMPARE_LESS_OR_EQUAL,
                cull_mode=CULL_MODE_NONE,
                front_face=FRONT_FACE_CW,
            )
            if new_sh != 0:
                if self.surface_shader_wpo_shadow_pipes[shader_id] != 0:
                    self.vk.destroy_pipeline(self.surface_shader_wpo_shadow_pipes[shader_id])
                self.surface_shader_wpo_shadow_pipes[shader_id] = new_sh
        if len(alpha_frag_spv) > 0 and validate_spirv_module(alpha_frag_spv).valid:
            # Flint v13 #016 / v15 #077: `alpha_frag_spv` (`SurfaceShader.compile_spirv_forward_alpha`) outputs `vec4 RGBA`
            # into a `FORMAT_R16G16B16A16_SFLOAT` forward-alpha attachment with `alpha_blend=True`, NEVER into
            # `R32G32_UINT` VisBuffer64! Pair with `compile_spirv_wpo_forward_vertex()` (NEVER the VisBuffer WPO vertex ABI).
            var vs_alpha = wpo_fwd_vertex_spv.copy() if (len(wpo_fwd_vertex_spv) > 0 and validate_spirv_module(wpo_fwd_vertex_spv).valid) else forward_alpha_surface_vertex_shader()
            var new_alpha = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                vs_alpha,
                alpha_frag_spv,
                has_color=True,
                color_format=FORMAT_R16G16B16A16_SFLOAT,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=False,
                depth_compare=COMPARE_GREATER_OR_EQUAL,
                cull_mode=CULL_MODE_NONE,
                front_face=FRONT_FACE_CW,
                alpha_blend=True,
            )
            if new_alpha != 0:
                if alpha_pipe != 0:
                    self.vk.destroy_pipeline(alpha_pipe)
                alpha_pipe = new_alpha
                self.surface_shader_alpha_pipes[shader_id] = alpha_pipe
        return (wpo_pipe, alpha_pipe)

    def set_surface_shader_params(mut self, shader_id: Int, params: ShaderParamBlock) -> Bool:
        """Updates live 16-float `ShaderParamBlock` UBO values streamed into `ring_globals[3839..4095]`."""
        if shader_id < 0 or shader_id >= len(self.surface_shaders):
            return False
        while len(self.surface_shader_params) <= shader_id:
            self.surface_shader_params.append(ShaderParamBlock())
        while len(self.surface_shader_params_live) <= shader_id:
            self.surface_shader_params_live.append(False)
        self.surface_shader_params[shader_id] = params.copy()
        self.surface_shader_params_live[shader_id] = True
        return True

    def set_audio_telemetry(mut self, telem: AudioReactiveTelemetry):
        """Packs live `AudioReactiveTelemetry` into `BIND_AAA_GLOBALS[3816..3831]` (`u_audio[4]`)."""
        if len(self.audio_telemetry_words) < 16:
            self.audio_telemetry_words = List[Float32](length=16, fill=Float32(0.0))
        self.audio_telemetry_words[0] = telem.bpm_phase
        self.audio_telemetry_words[1] = telem.cycle_phase
        self.audio_telemetry_words[2] = telem.beat_pulse
        self.audio_telemetry_words[3] = Float32(telem.bar_index)
        self.audio_telemetry_words[4] = telem.kick_env
        self.audio_telemetry_words[5] = telem.snare_env
        self.audio_telemetry_words[6] = telem.hat_env
        self.audio_telemetry_words[7] = telem.rms_level
        self.audio_telemetry_words[8] = telem.sub_band
        self.audio_telemetry_words[9] = telem.mid_band
        self.audio_telemetry_words[10] = telem.high_band
        self.audio_telemetry_words[11] = telem.peak_level
        self.audio_telemetry_words[12] = telem.momentary_lufs
        self.audio_telemetry_words[13] = telem.integrated_lufs
        self.audio_telemetry_words[14] = telem.active_rt60_sec
        self.audio_telemetry_words[15] = Float32(1.0)

    def set_audio_telemetry_raw(mut self, words: List[Float32]):
        """Sets raw 16-float `u_audio[4]` telemetry words for `BIND_AAA_GLOBALS[3816..3831]`."""
        if len(self.audio_telemetry_words) < 16:
            self.audio_telemetry_words = List[Float32](length=16, fill=Float32(0.0))
        var n = min(16, len(words))
        for i in range(n):
            self.audio_telemetry_words[i] = words[i]

    def set_lut3d(mut self, lut: CubeLut3D, intensity: Float32 = 1.0) -> Int:
        """Uploads a `32^3` `.cube` 3D LUT as a `1024x32` linear-clamp bindless strip and enables post-OETF display grading."""
        if not self.active or self.vk.device == 0 or not lut.valid:
            return -1
        var desc = lut.build_upload_desc_32()
        var slot = self.upload_rgba8_texture(
            desc.rgba8_pixels,
            desc.atlas_width,
            desc.atlas_height,
            max_slot=AAA_MAX_BINDLESS,
            srgb=False,
        )
        if slot < 0:
            return -1
        self.lut3d_slot = slot
        self.lut3d_intensity = max(Float32(0.0), min(Float32(1.0), intensity))
        self.lut3d_flags |= LUT3D_FLAG_ENABLE
        return slot

    def clear_lut3d(mut self):
        """Disables post-OETF `.cube` 3D LUT grading (restoring bit-exact default display output)."""
        self.lut3d_flags &= ~LUT3D_FLAG_ENABLE
        self.lut3d_intensity = Float32(0.0)
        self.lut3d_slot = -1

    def set_cdl_grade(
        mut self,
        slope: Vec3 = Vec3(1.0, 1.0, 1.0),
        offset: Vec3 = Vec3(0.0, 0.0, 0.0),
        power: Vec3 = Vec3(1.0, 1.0, 1.0),
        enabled: Bool = True,
    ):
        """Configures opt-in pre-tonemap ASC-CDL primary grading (`LUT3D_FLAG_CDL_ENABLE`)."""
        self.lut3d_cdl_slope = slope
        self.lut3d_cdl_offset = offset
        self.lut3d_cdl_power = power
        if enabled:
            self.lut3d_flags |= LUT3D_FLAG_CDL_ENABLE
        else:
            self.lut3d_flags &= ~LUT3D_FLAG_CDL_ENABLE

    def set_stylized_lookdev(mut self, cfg: StylizedLookdevConfig):
        """Applies opt-in stylized lookdev configuration (`flags=0` keeps golden renders bit-exact)."""
        self.stylized_lookdev = cfg.copy()
        if cfg.has_flag(STYLIZED_FX_LUT3D) and cfg.lut_intensity > Float32(0.001):
            if cfg.lut_slot >= 0 and cfg.lut_slot < AAA_MAX_BINDLESS:
                self.lut3d_slot = cfg.lut_slot
                self.lut3d_intensity = max(Float32(0.0), min(Float32(1.0), cfg.lut_intensity))
                self.lut3d_flags |= LUT3D_FLAG_ENABLE
            elif cfg.lut_preset.byte_length() > 0 and cfg.lut_preset != "identity":
                var preset_lut = make_lut3d_preset(cfg.lut_preset)
                var slot = self.set_lut3d(preset_lut, cfg.lut_intensity)
                if slot >= 0:
                    self.stylized_lookdev.lut_slot = slot
        elif not cfg.has_flag(STYLIZED_FX_LUT3D) and self.lut3d_slot < 0:
            self.lut3d_flags &= ~LUT3D_FLAG_ENABLE

    def add_normal_decal(mut self, desc: DecalNormalBlendDesc):
        """Queues a normal-blended (RNM) and/or emissive OBB deferred decal for the current frame."""
        if len(self.frame_decals) < AAA_MAX_DECALS:
            self.frame_decals.append(desc.to_gpu_decal_volume())

    def rebuild_decal_clusters(
        mut self,
        decals: List[DecalNormalBlendDesc],
        world_min: Vec3 = Vec3(-64.0, -16.0, -64.0),
        world_max: Vec3 = Vec3(64.0, 48.0, 64.0),
    ):
        """Rebuilds the 3D `DecalClusterTable` and queues all normal/emissive decals into `frame_decals`."""
        self.decal_cluster_table = build_decal_cluster_table(decals, world_min, world_max)
        for i in range(len(decals)):
            self.add_normal_decal(decals[i])

    def hotswap_surface_shader_spirv(mut self, shader_id: Int, spv: List[UInt32]) -> Bool:
        """Compiles and swaps a live `SurfaceShader` pipeline without disturbing other scene resources."""
        if not self.active or self.vk.device == 0:
            return False
        if shader_id < 0 or shader_id >= len(self.surface_shaders):
            return False
        if not validate_spirv_module(spv).valid:
            return False
        var new_pipe = self.vk.create_aaa_compute_pipeline(self.pipe_layout, spv)
        if new_pipe == 0:
            return False
        self._wait_all_in_flight()
        var old_pipe = self.surface_shaders[shader_id].pipe
        if old_pipe != 0:
            self.vk.destroy_pipeline(old_pipe)
        self.surface_shaders[shader_id].pipe = new_pipe
        self.surface_shaders[shader_id].spv = spv.copy()
        self.invalidate_temporal_history()
        return True

    def evaluate_material_graph_to_bindless[
        NodeT: SurfaceMaterialNode
    ](
        mut self,
        node: NodeT,
        mat_id: Int,
        dim: Int = 32,
        time_sec: Float32 = 0.0,
        world_y_scale: Float32 = 24.0,
    ) -> Tuple[Int, Int]:
        """Compiles & dispatches `node` (`SurfaceMaterialNode`) on Vulkan against live `buf_materials` (`Binding 4`, stride `24`)
        and `BIND_AAA_BINDLESS_TEX`, bakes the GPU-evaluated surface response into bindless `BC7` Albedo + ORM textures,
        and binds them onto `mat_id` for 3D VisBuffer + Hardware RT shading! Returns `(albedo_slot, orm_slot)`."""
        if not self.active or mat_id < 0 or mat_id >= len(self.materials):
            return (-1, -1)
        if not self._has_bindless_capacity(2, AAA_MAX_BINDLESS):
            return (-1, -1)
        var tex_dim = max(8, min(256, (dim + 3) & ~3))
        var spv = compile_surface_material_shader(node)
        var pipe = self.vk.create_aaa_compute_pipeline(self.pipe_layout, spv)
        if pipe == 0:
            return (-1, -1)

        var out_word_off = AAA_POST_BLOOM_BASE
        var out_words = tex_dim * tex_dim * 8
        if (out_word_off + out_words) * 4 > self.buf_post_scratch.size:
            self.vk.destroy_pipeline(pipe)
            return (-1, -1)

        var rb_mg = self.vk.create_buffer(out_words * 4, local=False, cpu_reads=True)
        if rb_mg.vk_buffer == 0 or rb_mg.cpu_address == 0:
            if rb_mg.size > 0:
                self.vk.destroy_buffer(rb_mg)
            self.vk.destroy_pipeline(pipe)
            return (-1, -1)

        self._wait_all_in_flight()
        if not self.vk.begin_commands(0):
            self.vk.destroy_buffer(rb_mg)
            self.vk.destroy_pipeline(pipe)
            return (-1, -1)
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(tex_dim)
        self.push_scratch[1] = UInt32(tex_dim)
        self.push_scratch[2] = UInt32(mat_id)
        self.push_scratch[3] = bitcast[DType.uint32](time_sec)
        self.push_scratch[4] = UInt32(out_word_off)
        self.push_scratch[5] = bitcast[DType.uint32](world_y_scale)
        self.vk.dispatch_aaa(
            0,
            pipe,
            self.pipe_layout,
            self.desc_sets[0],
            self.push_scratch,
            (tex_dim + 7) // 8,
            (tex_dim + 7) // 8,
        )
        self.vk.memory_barrier2(
            0, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ)
        )
        self.vk.copy_buffer(0, self.buf_post_scratch, out_word_off * 4, rb_mg, 0, out_words * 4)
        self.vk.memory_barrier2(
            0, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_HOST, Int(ACCESS_HOST_READ)
        )
        var f_mg = self.vk.submit(0)
        if f_mg != 0:
            _ = self.vk.wait(f_mg)
        self.vk.destroy_pipeline(pipe)
        if f_mg == 0:
            self.vk.destroy_buffer(rb_mg)
            return (-1, -1)

        var eval_f = List[Float32](length=out_words, fill=0.0)
        _ = external_call[
            "memcpy", Int
        ](Int(eval_f.unsafe_ptr()), rb_mg.cpu_address, out_words * 4)
        self.vk.destroy_buffer(rb_mg)

        var alb_argb = List[UInt32](length=tex_dim * tex_dim, fill=0xFFFFFFFF)
        var orm_argb = List[UInt32](length=tex_dim * tex_dim, fill=0xFFFFFFFF)
        for p_i in range(tex_dim * tex_dim):
            var b_off = p_i * 8
            var rl = max(Float32(0.0), min(Float32(1.0), eval_f[b_off + 0]))
            var gl = max(Float32(0.0), min(Float32(1.0), eval_f[b_off + 1]))
            var bl = max(Float32(0.0), min(Float32(1.0), eval_f[b_off + 2]))
            var rgh = max(Float32(0.04), min(Float32(1.0), eval_f[b_off + 3]))
            var met = max(Float32(0.0), min(Float32(1.0), eval_f[b_off + 4]))
            var opa = max(Float32(0.0), min(Float32(1.0), eval_f[b_off + 6]))

            # Encode linear RGB -> sRGB 8-bit (`BC7_SRGB` hardware decode restores exact linear RGB!)
            var rs = UInt32(min(255, max(0, Int(sqrt(rl) * Float32(255.0) + Float32(0.5)))))
            var gs = UInt32(min(255, max(0, Int(sqrt(gl) * Float32(255.0) + Float32(0.5)))))
            var bs = UInt32(min(255, max(0, Int(sqrt(bl) * Float32(255.0) + Float32(0.5)))))
            var a8 = UInt32(min(255, max(0, Int(opa * Float32(255.0) + Float32(0.5)))))
            alb_argb[p_i] = (a8 << 24) | (rs << 16) | (gs << 8) | bs

            var rgh8 = UInt32(min(255, max(10, Int(rgh * Float32(255.0) + Float32(0.5)))))
            var met8 = UInt32(min(255, max(0, Int(met * Float32(255.0) + Float32(0.5)))))
            orm_argb[p_i] = UInt32(0xFF000000) | (UInt32(255) << 16) | (rgh8 << 8) | met8
        _ = len(eval_f)

        var alb_slot = self.upload_bc7_texture(alb_argb, tex_dim, tex_dim, srgb=True, generate_mips=True)
        var orm_slot = self.upload_bc7_texture(orm_argb, tex_dim, tex_dim, srgb=False, generate_mips=True)
        if (
            alb_slot >= 0
            and alb_slot < AAA_MAX_BINDLESS
            and orm_slot >= 0
            and orm_slot < AAA_MAX_BINDLESS
        ):
            var upd = self.materials[mat_id].copy()
            upd.base_color = Vec3(1.0, 1.0, 1.0)
            upd.roughness = Float32(1.0)
            upd.metallic = Float32(1.0)
            upd.albedo_tex = alb_slot
            upd.orm_tex = orm_slot
            self.update_material(mat_id, upd)
        return (alb_slot, orm_slot)

    def _ensure_unpacked_geometry_materialized(mut self, build_missing_blas: Bool = False) -> Bool:
        """Lazily materializes deferred `48 B/vert` `vertex_words` + `index_words` from `PackedMeshletBuffer`
        and uploads them to GPU (plus optional missing RT BLAS builds) ONLY when RT BLAS / skinned / VAT /
        unpacked passes demand them (#065)."""
        var had_unmaterialized = not self.geom.unpacked_materialized
        if had_unmaterialized:
            _ = self.geom.materialize_unpacked_vertices()
            self.unpacked_gpu_synced = False
        if self.unpacked_gpu_synced and not build_missing_blas:
            return True
        if not self.active or self.vk.device == 0:
            return False
        if not self.unpacked_gpu_synced:
            var v_cnt = self.geom.total_vertices()
            var i_cnt = len(self.geom.index_words)
            var m_cnt = len(self.geom.meshlets)
            if v_cnt > 0 or i_cnt > 0 or m_cnt > 0:
                var full_sp = GeomMeshSpan()
                full_sp.first_vertex = 0
                full_sp.vertex_count = v_cnt
                full_sp.first_index = 0
                full_sp.index_count = i_cnt
                full_sp.first_meshlet = 0
                full_sp.meshlet_count = m_cnt
                full_sp.live = True
                _ = self._upload_mesh_ranges(full_sp, CookedMeshEntry(), False, False, True)
            self.unpacked_gpu_synced = True
        if build_missing_blas and self.vk.has_ray_query:
            var n_m = len(self.geom.meshes)
            while len(self.mesh_blas) < n_m:
                self.mesh_blas.append(VulkanAccelStruct())
            for mid in range(n_m):
                if (
                    mid < len(self.geom.mesh_spans)
                    and self.geom.mesh_spans[mid].live
                    and self.mesh_blas[mid].handle == 0
                    and self.geom.meshes[mid].triangle_count > 0
                    and self.geom.meshes[mid].vertex_count > 0
                ):
                    var e_m = self.geom.meshes[mid].copy()
                    var empty_sp = GeomMeshSpan()
                    var is_am = mid < len(self.mesh_alpha_masked_flags) and self.mesh_alpha_masked_flags[mid]
                    var is_sk = mid < len(self.skinned_mesh_flags) and self.skinned_mesh_flags[mid]
                    var new_blas = self._upload_mesh_ranges(empty_sp, e_m, True, is_sk, not is_am)
                    self.mesh_blas[mid] = new_blas^
        return True

    def _cook_dag_into_pool(
        mut self, mesh: NativeMesh, material_id: Int, dag: ClusterDag
    ) -> Tuple[CookedMeshEntry, List[UInt32]]:
        """Appends `mesh`'s Nanite DAG clusters as meshlets (LOD0 first) and records pool span,
        respecting `self.geom.packed_primary=True` to defer 48 B/vert unpacked vertices (#065)."""
        var entry = CookedMeshEntry()
        var records = List[UInt32]()
        if len(dag.clusters) == 0:
            return (entry^, records^)
        var mesh_id = len(self.geom.meshes)
        var slot_v = self.geom.total_vertices()
        var slot_i = len(self.geom.index_words)
        var slot_m = len(self.geom.meshlets)
        var slot_pm = len(self.geom.packed_meshlets.meshlets)
        var slot_pv = len(self.geom.packed_meshlets.local_vertex_remap)
        var slot_pi = len(self.geom.packed_meshlets.micro_indices)

        var v_count = len(mesh.positions) // 3
        var base_v = slot_v
        var mesh_c = Vec3(0.0, 0.0, 0.0)
        var mesh_r = Float32(0.01)
        var defer_48b = self.geom.packed_primary
        if defer_48b:
            var bmin = Vec3(1e9, 1e9, 1e9)
            var bmax = Vec3(-1e9, -1e9, -1e9)
            for vi in range(v_count):
                var vp = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
                bmin = Vec3(min(bmin.x, vp.x), min(bmin.y, vp.y), min(bmin.z, vp.z))
                bmax = Vec3(max(bmax.x, vp.x), max(bmax.y, vp.y), max(bmax.z, vp.z))
            if v_count > 0:
                mesh_c = (bmin + bmax) * Float32(0.5)
                var max_r2 = Float32(0.0001)
                for vi in range(v_count):
                    var vp = Vec3(mesh.positions[vi * 3], mesh.positions[vi * 3 + 1], mesh.positions[vi * 3 + 2])
                    var d2 = (vp - mesh_c).length_squared()
                    if d2 > max_r2:
                        max_r2 = d2
                mesh_r = sqrt(max_r2)
            self.geom.packed_primary_deferred_bytes += v_count * AAA_VERTEX_BYTES
            self.geom.unpacked_materialized = False
        else:
            var empty_splat = List[UInt32]()
            var v_info = self.geom.append_vertices_only(mesh, False, empty_splat)
            base_v = v_info[0]
            v_count = v_info[1]
            mesh_c = v_info[2]
            mesh_r = v_info[3]

        var order = dag_emit_order(dag)
        var all_tris = List[Int]()
        var ranges = List[Int]()
        var dag_clusters = List[List[Int]](capacity=len(order))
        for ci in order:
            ranges.append(len(all_tris) // 3)
            var cl_tris = List[Int](capacity=len(dag.clusters[ci].tris))
            for v in dag.clusters[ci].tris:
                all_tris.append(v)
                cl_tris.append(v)
            dag_clusters.append(cl_tris^)
        ranges.append(len(all_tris) // 3)
        self.geom.append_packed_clusters(mesh, dag_clusters)
        var lod0_tris = 0
        for oi in range(len(order)):
            ref c = dag.clusters[order[oi]]
            var se = Float32(0.0) if c.level == 0 else Float32(65504.0)
            var pe = Float32(65504.0)
            var cnt = ranges[oi + 1] - ranges[oi]
            if defer_48b:
                var pm_idx = slot_pm + oi
                var c_center = mesh_c
                var c_rad = mesh_r
                var c_axis = Vec3(0.0, 1.0, 0.0)
                var c_sin = Float32(2.0)
                if pm_idx < len(self.geom.packed_meshlets.meshlets):
                    c_center = self.geom.packed_meshlets.meshlets[pm_idx].center
                    c_rad = self.geom.packed_meshlets.meshlets[pm_idx].radius
                    c_axis = self.geom.packed_meshlets.meshlets[pm_idx].cone_axis
                    c_sin = Float32(2.0) if mesh.double_sided else self.geom.packed_meshlets.meshlets[pm_idx].cone_sin
                var ml_c = MeshletCluster()
                ml_c.center = c_center
                ml_c.radius = c_rad
                ml_c.cone_axis = c_axis
                ml_c.cone_sin = c_sin
                ml_c.first_tri = 0
                ml_c.tri_count = cnt
                ml_c.mesh_id = mesh_id
                ml_c.material_id = material_id
                ml_c.lod_level = min(c.level, 3)
                ml_c.self_error = se
                ml_c.parent_error = pe
                self.geom.meshlets.append(ml_c^)
                var s_u16 = UInt32(f32_to_uf16_bits(se)) & 0xFFFF
                var p_u16 = UInt32(f32_to_uf16_bits(pe)) & 0xFFFF
                self.geom.meshlet_words.append(bitcast[DType.uint32](c_center.x))
                self.geom.meshlet_words.append(bitcast[DType.uint32](c_center.y))
                self.geom.meshlet_words.append(bitcast[DType.uint32](c_center.z))
                self.geom.meshlet_words.append(bitcast[DType.uint32](c_rad))
                self.geom.meshlet_words.append(bitcast[DType.uint32](c_axis.x))
                self.geom.meshlet_words.append(bitcast[DType.uint32](c_axis.y))
                self.geom.meshlet_words.append(bitcast[DType.uint32](c_axis.z))
                self.geom.meshlet_words.append(bitcast[DType.uint32](c_sin))
                self.geom.meshlet_words.append(UInt32(0))
                self.geom.meshlet_words.append(UInt32(cnt))
                self.geom.meshlet_words.append(s_u16 | (p_u16 << UInt32(16)))
                self.geom.meshlet_words.append(UInt32(material_id))
            else:
                var tl = List[Int]()
                for t in range(ranges[oi], ranges[oi + 1]):
                    tl.append(t)
                self.geom._emit_meshlet(
                    mesh, all_tris, base_v, mesh_id, material_id, mesh.double_sided, min(c.level, 3), se, pe, tl
                )
            if c.level == 0:
                lod0_tris += c.tri_count()
        entry.mesh_id = mesh_id
        entry.material_id = material_id
        entry.first_vertex = base_v
        entry.vertex_count = 0 if defer_48b else v_count
        entry.first_index = slot_i
        entry.triangle_count = lod0_tris
        entry.first_meshlet = slot_m
        entry.meshlet_count = len(self.geom.meshlets) - slot_m
        entry.lod0_meshlet_count = dag.lod0_clusters
        entry.lod_count = 1
        entry.lods[0] = MeshLodSlice(slot_m, dag.lod0_clusters, lod0_tris, Float32(0.0))
        entry.bounds_center = mesh_c
        entry.bounds_radius = mesh_r
        self.geom.meshes.append(entry.copy())
        self.geom._record_span(mesh_id, slot_v, slot_i, slot_m, slot_pm, slot_pv, slot_pi)
        records = dag_pack_records(dag, order)
        return (entry^, records^)

    def add_mesh(
        mut self,
        mesh: NativeMesh,
        material_id: Int,
        build_lods: Bool = False,
        allow_update: Bool = False,
        expand_bounds: Float32 = 0.0,
    ) -> CookedMeshEntry:
        """Partitions `mesh` into 64v/124t GPU Meshlets (and optional `QEM` `LOD 0..3` DAG), uploads SSBOs, and builds `BLAS`!
        With live default `packed_primary=True` (#065), `48 B/vert` unpacked vertices are deferred until RT BLAS /
        skinned / VAT / `allow_update` demand requires them; pure packed-primary adds upload only meshlet headers."""
        var entry = CookedMeshEntry()
        var dag_records = List[UInt32]()
        var used_dag = False
        if self.sota_geom.active and build_lods and mesh.triangle_count() >= 128:
            var dag = self.sota_geom.build_dag(mesh)
            if len(dag.clusters) > 0:
                var cooked = self._cook_dag_into_pool(mesh, material_id, dag)
                entry = cooked[0].copy()
                dag_records = cooked[1].copy()
                used_dag = entry.meshlet_count > 0
        if not used_dag:
            if allow_update and self.geom.packed_primary:
                _ = self._ensure_unpacked_geometry_materialized(build_missing_blas=False)
                self.geom.packed_primary = False
                entry = self.geom.append_mesh_reusing(mesh, material_id, build_lods=build_lods)
                self.geom.packed_primary = True
            else:
                entry = self.geom.append_mesh_reusing(mesh, material_id, build_lods=build_lods)
        if expand_bounds > Float32(0.0):
            for m_idx in range(entry.first_meshlet, entry.first_meshlet + entry.meshlet_count):
                var w_rad = self.geom.meshlets[m_idx].radius + expand_bounds
                self.geom.meshlets[m_idx].radius = w_rad
                self.geom.meshlets[m_idx].cone_sin = Float32(2.0)
                self.geom.meshlet_words[m_idx * 12 + 3] = bitcast[DType.uint32](w_rad)
                self.geom.meshlet_words[m_idx * 12 + 7] = bitcast[DType.uint32](Float32(2.0))

        var is_am_mesh = (mesh.alpha_mode == 1) or (
            material_id >= 0 and material_id < len(self.materials) and self.materials[material_id].is_alpha_masked()
        )
        var rt_enabled = (
            self.enable_rt_shadows
            or self.enable_rt_reflections
            or self.enable_rt_gi
            or self.enable_path_tracer
        )
        var need_unpacked_now = (
            allow_update
            or (self.vk.has_ray_query and rt_enabled and entry.triangle_count > 0)
        )
        if need_unpacked_now and entry.vertex_count == 0 and entry.meshlet_count > 0:
            _ = self.geom.materialize_unpacked_vertices()
            entry = self.geom.meshes[entry.mesh_id].copy()
        var need_blas = self.vk.has_ray_query and entry.triangle_count > 0 and entry.vertex_count > 0
        if entry.vertex_count > 0:
            var sp = self.geom.mesh_spans[entry.mesh_id] if entry.mesh_id < len(self.geom.mesh_spans) else self.geom.last_written
            self.mesh_blas.append(self._upload_mesh_ranges(sp, entry, need_blas, allow_update, not is_am_mesh))
            if self.geom.unpacked_materialized:
                self.unpacked_gpu_synced = True
            if self.sota_geom.active:
                if used_dag and len(dag_records) > 0:
                    self.sota_geom.write_dag_records(entry.first_meshlet, dag_records)
                else:
                    self.sota_geom.clear_dag_range(entry.first_meshlet, entry.meshlet_count)
        elif entry.meshlet_count > 0:
            # Packed-primary deferred mesh (#065): upload ONLY 48B meshlet headers (`vb_len=0, ib_len=0`),
            # deferring 48 B/vert `vertex_words` + `index_words` until RT BLAS / skin / VAT demand!
            var sp = self.geom.mesh_spans[entry.mesh_id] if entry.mesh_id < len(self.geom.mesh_spans) else self.geom.last_written
            self.mesh_blas.append(self._upload_mesh_ranges(sp, entry, False, False, not is_am_mesh))
            self.unpacked_gpu_synced = False
            if self.sota_geom.active:
                if used_dag and len(dag_records) > 0:
                    self.sota_geom.write_dag_records(entry.first_meshlet, dag_records)
                else:
                    self.sota_geom.clear_dag_range(entry.first_meshlet, entry.meshlet_count)
        else:
            self.mesh_blas.append(VulkanAccelStruct())

        self.skinned_mesh_flags.append(False)
        self.skinned_mesh_bind_slots.append(0)
        self.mesh_double_sided_flags.append(mesh.double_sided or is_am_mesh)
        self.mesh_alpha_masked_flags.append(is_am_mesh)
        self.packed_meshlets_dirty = True
        self.vsm.invalidate_all()
        if self.gpu_robust.last_upload_failed and (entry.vertex_count > 0 or entry.meshlet_count > 0):
            # Out of memory: the mesh never reached the GPU. Hide it and give its ranges back;
            # `entry.lod_count == 0` tells the caller (retry later, or use a lower LOD).
            self._retire_mesh(entry.mesh_id)
            entry.lod_count = 0
            entry.meshlet_count = 0
        return entry^

    def update_sketch_vertices(mut self, mesh_id: Int, mesh: NativeMesh, center: Vec3, radius: Float32) -> Bool:
        """Replace positions and normals in an existing single-LOD mesh without reallocating its device geometry."""
        if not self.geom.is_mesh_live(mesh_id):
            return False
        if self.geom.meshes[mesh_id].vertex_count == 0 and self.geom.meshes[mesh_id].meshlet_count > 0:
            _ = self._ensure_unpacked_geometry_materialized()
        var entry = self.geom.meshes[mesh_id].copy()
        if entry.lod_count != 1 or mesh.vertex_count() != entry.vertex_count:
            return False
        var vb_len = entry.vertex_count * AAA_VERTEX_BYTES
        var mb_len = entry.meshlet_count * AAA_MESHLET_WORDS * 4
        self._wait_all_in_flight()
        self.gpu_robust.uploads.drain(self.vk)
        self.ensure_staging_capacity(vb_len + mb_len)
        if self.buf_staging.cpu_address == 0 or self.buf_staging.size < vb_len + mb_len:
            return False
        var has_blas = mesh_id < len(self.mesh_blas) and self.mesh_blas[mesh_id].handle != 0
        if has_blas and self.buf_as_scratch.size < self.dynamic_blas_scratch_bytes:
            var bigger = self.vk.create_buffer_bda(
                self.dynamic_blas_scratch_bytes, extra_usage=BUFFER_USAGE_DEVICE_ADDRESS, host_visible=False
            )
            if bigger.size < self.dynamic_blas_scratch_bytes:
                return False
            self.buf_as_scratch = bigger^
        if not self.vk.begin_commands(0):
            return False
        var vb_start = entry.first_vertex * AAA_VERTEX_BYTES
        var mb_start = entry.first_meshlet * AAA_MESHLET_WORDS * 4
        for i in range(entry.vertex_count):
            var off = (entry.first_vertex + i) * AAA_VERTEX_WORDS
            for axis in range(3):
                self.geom.vertex_words[off + axis] = bitcast[DType.uint32](mesh.positions[i * 3 + axis])
                if len(mesh.normals) == len(mesh.positions):
                    self.geom.vertex_words[off + 3 + axis] = bitcast[DType.uint32](mesh.normals[i * 3 + axis])
        # A moving vertex can cross a meshlet boundary. A whole-mesh sphere is conservative
        # for every cluster; the original normal cone is no longer a valid culling test.
        self.geom.meshes[mesh_id].bounds_center = center
        self.geom.meshes[mesh_id].bounds_radius = radius
        for i in range(entry.first_meshlet, entry.first_meshlet + entry.meshlet_count):
            self.geom.meshlets[i].center = center
            self.geom.meshlets[i].radius = radius
            self.geom.meshlets[i].cone_sin = 2.0
            var off = i * AAA_MESHLET_WORDS
            self.geom.meshlet_words[off] = bitcast[DType.uint32](center.x)
            self.geom.meshlet_words[off + 1] = bitcast[DType.uint32](center.y)
            self.geom.meshlet_words[off + 2] = bitcast[DType.uint32](center.z)
            self.geom.meshlet_words[off + 3] = bitcast[DType.uint32](radius)
            self.geom.meshlet_words[off + 7] = bitcast[DType.uint32](Float32(2.0))
        _ = external_call["memcpy", Int](
            self.buf_staging.cpu_address, Int(self.geom.vertex_words.unsafe_ptr()) + vb_start, vb_len
        )
        _ = external_call["memcpy", Int](
            self.buf_staging.cpu_address + vb_len, Int(self.geom.meshlet_words.unsafe_ptr()) + mb_start, mb_len
        )
        self.vk.copy_buffer(0, self.buf_staging, 0, self.buf_vertices, vb_start, vb_len)
        self.vk.copy_buffer(0, self.buf_staging, vb_len, self.buf_meshlets, mb_start, mb_len)
        self.vk.memory_barrier2(
            0, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_ALL_COMMANDS,
            Int(ACCESS_SHADER_READ | ACCESS_AS_READ_KHR),
        )
        if has_blas:
            var v_addr = self.vk.buffer_device_address(self.buf_vertices)
            var i_addr = self.vk.buffer_device_address(self.buf_indices) + UInt64(entry.first_index * 4)
            self.vk.refit_blas_triangles(
                0, self.mesh_blas[mesh_id], v_addr, AAA_VERTEX_BYTES, entry.first_vertex + entry.vertex_count - 1,
                i_addr, entry.triangle_count, self.buf_as_scratch, rebuild_static=True,
                opaque=not self.mesh_alpha_masked_flags[mesh_id],
                keep_updatable=True,
            )
            self.vk.memory_barrier2(
                0, PIPELINE_AS_BUILD_KHR, Int(ACCESS_AS_WRITE_KHR), PIPELINE_ALL_COMMANDS,
                Int(ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
            )
        var fence = self.vk.submit(0)
        self.vsm.invalidate_all()
        return fence != 0 and self.vk.wait(fence)

    def add_splat_mesh(
        mut self,
        mesh: NativeMesh,
        material_id: Int,
        splat_weights_u24: List[UInt32] = List[UInt32](),
        build_lods: Bool = False,
        allow_update: Bool = False,
        expand_bounds: Float32 = 0.0,
    ) -> CookedMeshEntry:
        """Cooks a 4-layer height-modulated PBR terrain splat mesh (`vertex_words[11]` bit 1 = 1 + 24-bit weights),
        uploads GPU Meshlet/Vertex/Index SSBOs, and builds its hardware `BLAS`!"""
        var v_words_before = len(self.geom.vertex_words)
        var i_words_before = len(self.geom.index_words)
        var m_words_before = len(self.geom.meshlet_words)

        var entry = self.geom.append_splat_mesh(mesh, material_id, splat_weights_u24, build_lods=build_lods)
        if expand_bounds > Float32(0.0):
            for m_idx in range(entry.first_meshlet, entry.first_meshlet + entry.meshlet_count):
                var w_rad = self.geom.meshlets[m_idx].radius + expand_bounds
                self.geom.meshlets[m_idx].radius = w_rad
                self.geom.meshlets[m_idx].cone_sin = Float32(2.0)
                self.geom.meshlet_words[m_idx * 12 + 3] = bitcast[DType.uint32](w_rad)
                self.geom.meshlet_words[m_idx * 12 + 7] = bitcast[DType.uint32](Float32(2.0))

        var vb_start = v_words_before * 4
        var vb_len = (len(self.geom.vertex_words) - v_words_before) * 4
        var ib_start = i_words_before * 4
        var ib_len = (len(self.geom.index_words) - i_words_before) * 4
        var mb_start = m_words_before * 4
        var mb_len = (len(self.geom.meshlet_words) - m_words_before) * 4
        var ok_vb = self._grow_storage_buffer(vb_start + vb_len, BIND_AAA_VERTICES, BUFFER_USAGE_AS_BUILD_INPUT_KHR, True, True)
        var ok_ib = self._grow_storage_buffer(ib_start + ib_len, BIND_AAA_INDICES, BUFFER_USAGE_INDEX | BUFFER_USAGE_AS_BUILD_INPUT_KHR, True, True)
        var ok_mb = self._grow_storage_buffer(mb_start + mb_len, BIND_AAA_MESHLETS, 0, False, True)
        var grow_ok = ok_vb and ok_ib and ok_mb

        var st_vb = 0
        var st_ib = (vb_len + 15) & ~15
        var st_mb = st_ib + ((ib_len + 15) & ~15)
        var total_st = st_mb + ((mb_len + 15) & ~15)
        var is_am_mesh = (mesh.alpha_mode == 1) or (
            material_id >= 0 and material_id < len(self.materials) and self.materials[material_id].is_alpha_masked()
        )
        var need_blas = self.vk.has_ray_query and entry.triangle_count > 0 and entry.vertex_count > 0
        if grow_ok and (total_st > 0 or need_blas):
            if need_blas:
                self._wait_all_in_flight()
            else:
                self._wait_cmd_slot0()
        if grow_ok and total_st > 0:
            self.ensure_staging_capacity(total_st)
            if vb_len > 0:
                _ = external_call["memcpy", Int](self.buf_staging.cpu_address + st_vb, Int(self.geom.vertex_words.unsafe_ptr()) + vb_start, vb_len)
            if ib_len > 0:
                _ = external_call["memcpy", Int](self.buf_staging.cpu_address + st_ib, Int(self.geom.index_words.unsafe_ptr()) + ib_start, ib_len)
            if mb_len > 0:
                _ = external_call["memcpy", Int](self.buf_staging.cpu_address + st_mb, Int(self.geom.meshlet_words.unsafe_ptr()) + mb_start, mb_len)

        if grow_ok and (total_st > 0 or need_blas) and self.vk.begin_commands(0):
            if vb_len > 0:
                self.vk.copy_buffer(0, self.buf_staging, st_vb, self.buf_vertices, vb_start, vb_len)
            if ib_len > 0:
                self.vk.copy_buffer(0, self.buf_staging, st_ib, self.buf_indices, ib_start, ib_len)
            if mb_len > 0:
                self.vk.copy_buffer(0, self.buf_staging, st_mb, self.buf_meshlets, mb_start, mb_len)
            if total_st > 0:
                self.vk.memory_barrier2(
                    0,
                    PIPELINE_TRANSFER,
                    Int(ACCESS_TRANSFER_WRITE),
                    PIPELINE_ALL_COMMANDS,
                    Int(ACCESS_MEMORY_READ | ACCESS_SHADER_READ | ACCESS_INDIRECT_READ | ACCESS_AS_READ_KHR),
                )
            if need_blas:
                var v_addr = self.vk.buffer_device_address(self.buf_vertices)
                var i_addr = self.vk.buffer_device_address(self.buf_indices) + UInt64(entry.first_index * 4)
                var max_v = max(0, entry.first_vertex + entry.vertex_count - 1)
                var blas = build_blas_triangles_ex(
                    self.vk,
                    0,
                    v_addr,
                    AAA_VERTEX_BYTES,
                    max_v,
                    i_addr,
                    entry.triangle_count,
                    self.buf_as_scratch,
                    allow_update=allow_update,
                    opaque=not is_am_mesh,
                )
                self.vk.memory_barrier2(
                    0,
                    PIPELINE_AS_BUILD_KHR,
                    Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                    PIPELINE_AS_BUILD_KHR | PIPELINE_COMPUTE,
                    Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
                )
                self.mesh_blas.append(blas^)
            else:
                self.mesh_blas.append(VulkanAccelStruct())
            var f = self.vk.submit(0)
            if f != 0:
                _ = self.vk.wait(f)
        else:
            self.mesh_blas.append(VulkanAccelStruct())

        self.skinned_mesh_flags.append(False)
        self.skinned_mesh_bind_slots.append(0)
        self.mesh_double_sided_flags.append(mesh.double_sided or is_am_mesh)
        self.mesh_alpha_masked_flags.append(is_am_mesh)
        self.packed_meshlets_dirty = True
        self.vsm.invalidate_all()
        return entry^

    def upload_splat_mesh(
        mut self,
        mesh: NativeMesh,
        material_id: Int,
        splat_weights_u24: List[UInt32] = List[UInt32](),
        build_lods: Bool = False,
    ) -> CookedMeshEntry:
        return self.add_splat_mesh(mesh, material_id, splat_weights_u24, build_lods)

    def upload_toksvig_normal_orm(
        mut self,
        normals: List[Vec3],
        orm_argb: List[UInt32],
        width: Int,
        height: Int,
        toksvig_scale: Float32 = 1.0,
        max_slot: Int = AAA_MAX_BINDLESS,
    ) -> Tuple[Int, Int]:
        """Bakes coupled `BC5` tangent-normal + Toksvig normal-variance `BC7_UNORM` ORM mip pyramids
        and uploads both to `BIND_AAA_BINDLESS_TEX`, returning `(normal_slot, orm_slot)`!"""
        if (
            self.vk.device == 0
            or not self._has_bindless_capacity(2, max_slot)
            or width <= 0
            or height <= 0
            or width > 16384
            or height > 16384
            or width > 40_000_000 // height
        ):
            return (-1, -1)
        if len(normals) < width * height or len(orm_argb) < width * height:
            return (-1, -1)
        var pyr = bake_toksvig_normal_orm_pyramid(normals, orm_argb, width, height, toksvig_scale, min_dim=4)
        var mips = min(8, len(pyr[0]))
        if mips <= 0:
            return (-1, -1)

        var nrm_mips = List[List[UInt8]]()
        var orm_mips = List[List[UInt8]]()
        var total_st = 0
        for m in range(mips):
            var mw = pyr[2][m]
            var mh = pyr[3][m]
            var bc5 = encode_bc5_normals(pyr[0][m], mw, mh)
            var bc7 = encode_bc7_rgba(pyr[1][m], mw, mh)
            if len(bc5) == 0 or len(bc7) == 0:
                return (-1, -1)
            total_st += ((len(bc5) + 15) & ~15) + ((len(bc7) + 15) & ~15)
            nrm_mips.append(bc5^)
            orm_mips.append(bc7^)

        var nrm_img = self.vk.create_image_2d(
            width, height, FORMAT_BC5_UNORM, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=mips
        )
        var orm_img = self.vk.create_image_2d(
            width, height, FORMAT_BC7_UNORM, IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED, mip_levels=mips
        )
        if nrm_img.image == 0 or orm_img.image == 0:
            if nrm_img.image != 0:
                self.vk.destroy_image(nrm_img)
            if orm_img.image != 0:
                self.vk.destroy_image(orm_img)
            return (-1, -1)

        var nrm_offs = List[Int](capacity=mips)
        var orm_offs = List[Int](capacity=mips)
        var mip_ws = List[Int](capacity=mips)
        var mip_hs = List[Int](capacity=mips)
        var nrm_total = 0
        var orm_total = 0
        for m in range(mips):
            nrm_offs.append(nrm_total)
            nrm_total += (len(nrm_mips[m]) + 15) & ~15
            orm_offs.append(orm_total)
            orm_total += (len(orm_mips[m]) + 15) & ~15
            mip_ws.append(pyr[2][m])
            mip_hs.append(pyr[3][m])
        var nrm_flat = List[UInt8](length=max(1, nrm_total), fill=UInt8(0))
        var orm_flat = List[UInt8](length=max(1, orm_total), fill=UInt8(0))
        for m in range(mips):
            var n_bc5 = len(nrm_mips[m])
            _ = external_call["memcpy", Int](Int(nrm_flat.unsafe_ptr()) + nrm_offs[m], Int(nrm_mips[m].unsafe_ptr()), n_bc5)
            var n_bc7 = len(orm_mips[m])
            _ = external_call["memcpy", Int](Int(orm_flat.unsafe_ptr()) + orm_offs[m], Int(orm_mips[m].unsafe_ptr()), n_bc7)
        _ = len(nrm_mips)
        _ = len(orm_mips)
        _ = total_st

        # Async DMA upload via `gpu_robust.uploads` (zero blocking `_wait_cmd_slot0` / `vk.wait`, #001)!
        if not self._upload_raw_image_async(nrm_img, nrm_flat, nrm_offs, mip_ws, mip_hs) or not self._upload_raw_image_async(
            orm_img, orm_flat, orm_offs, mip_ws, mip_hs
        ):
            self.vk.destroy_image(nrm_img)
            self.vk.destroy_image(orm_img)
            return (-1, -1)

        var nrm_slot = self._acquire_bindless_slot(nrm_img^, self.samp_aniso16, max_slot=max_slot)
        var orm_slot = self._acquire_bindless_slot(orm_img^, self.samp_aniso16, max_slot=max_slot)
        if nrm_slot < 0 or orm_slot < 0:
            if nrm_slot >= 0:
                self.evict_bindless_texture_slot(nrm_slot)
            if orm_slot >= 0:
                self.evict_bindless_texture_slot(orm_slot)
            return (-1, -1)
        return (nrm_slot, orm_slot)

    def add_skinned_mesh(
        mut self,
        mesh: NativeMesh,
        joint_indices_packed: List[UInt32],
        joint_weights_w012: List[Vec3],
        material_id: Int,
        bone_count: Int = 64,
        bone_palette_offset: Int = -1,
    ) -> AaaSkinnedMeshEntry:
        """Uploads a 4-bone Dual-Quaternion skinned mesh into `BIND_AAA_SKINNING` (sorting each vertex's
        4 bone weights descending so `j0` is always the dominant hemisphere pivot and normalizing to `1.0`),
        auto-allocates a disjoint `bone_palette_offset` slice, widens meshlet culling spheres, and builds
        an updatable `ALLOW_UPDATE_KHR` hardware `BLAS`!"""
        if mesh.triangle_count() == 0:
            return AaaSkinnedMeshEntry()
        self.skin_arena.vertex_cursor = self.skin_bind_cursor
        self.skin_arena.bone_cursor = self.skin_bone_cursor
        var v_alloc = self.skin_arena.alloc_vertices(mesh.vertex_count())
        var first_slot = v_alloc[0]
        var v_cnt = v_alloc[1]
        if v_cnt == 0:
            return AaaSkinnedMeshEntry()
        var pal_off = self.skin_arena.alloc_bone_palette(bone_count, bone_palette_offset)
        if pal_off < 0:
            self.skin_arena.free_vertices_range(first_slot, v_cnt)
            return AaaSkinnedMeshEntry()
        self.skin_bind_cursor = self.skin_arena.vertex_cursor
        self.skin_bone_cursor = self.skin_arena.bone_cursor

        # Skinned meshes require exact 0..v_cnt-1 mutable 48 B/vert unpacked vertices in `buf_vertices` (#065)
        if self.geom.packed_primary:
            _ = self._ensure_unpacked_geometry_materialized(build_missing_blas=False)
        var saved_packed_primary = self.geom.packed_primary
        self.geom.packed_primary = False
        var entry = self.geom.append_mesh_reusing(mesh, material_id, build_lods=False)
        self.geom.packed_primary = saved_packed_primary
        var span = self.geom.mesh_spans[entry.mesh_id] if entry.mesh_id < len(self.geom.mesh_spans) else self.geom.last_written
        var v_words_before = span.first_vertex * AAA_VERTEX_WORDS
        var i_words_before = span.first_index
        var m_words_before = span.first_meshlet * AAA_MESHLET_WORDS
        # Expand meshlet culling spheres & disable backface cone culling so articulated skeletal poses never false-cull
        for m_idx in range(entry.first_meshlet, entry.first_meshlet + entry.meshlet_count):
            var w_rad = self.geom.meshlets[m_idx].radius * Float32(4.0) + Float32(4.0)
            self.geom.meshlets[m_idx].radius = w_rad
            self.geom.meshlets[m_idx].cone_sin = Float32(2.0)
            self.geom.meshlet_words[m_idx * 12 + 3] = bitcast[DType.uint32](w_rad)
            self.geom.meshlet_words[m_idx * 12 + 7] = bitcast[DType.uint32](Float32(2.0))

        var vb_start = v_words_before * 4
        var vb_len = span.vertex_count * AAA_VERTEX_WORDS * 4
        var ib_start = i_words_before * 4
        var ib_len = span.index_count * 4
        var mb_start = m_words_before * 4
        var mb_len = span.meshlet_count * AAA_MESHLET_WORDS * 4
        var ok_vb = self._grow_storage_buffer(vb_start + vb_len, BIND_AAA_VERTICES, BUFFER_USAGE_AS_BUILD_INPUT_KHR, True, True)
        var ok_ib = self._grow_storage_buffer(ib_start + ib_len, BIND_AAA_INDICES, BUFFER_USAGE_INDEX | BUFFER_USAGE_AS_BUILD_INPUT_KHR, True, True)
        var ok_mb = self._grow_storage_buffer(mb_start + mb_len, BIND_AAA_MESHLETS, 0, False, True)
        var grow_ok = ok_vb and ok_ib and ok_mb

        # Initialize unpopulated bone slots in `CUR_BONES` & `PREV_BONES` to identity DualQuat
        var eff_bones_init = min(max(1, bone_count), max(0, AAA_MAX_SKIN_BONES - (pal_off // 8)))
        var pal_slot_base = pal_off // 8
        var id_dq_words = List[UInt32](length=8, fill=0)
        id_dq_words[3] = bitcast[DType.uint32](Float32(1.0))
        var bone_copy_offsets = List[Int]()
        var bone_copy_words = List[UInt32]()
        for b in range(eff_bones_init):
            var bs = pal_slot_base + b
            if bs >= 0 and bs < len(self.skin_bones_initialized) and not self.skin_bones_initialized[bs]:
                self.skin_bones_initialized[bs] = True
                bone_copy_offsets.append(AAA_SKIN_CUR_BONES_BASE + pal_off + b * 8)
                for k in range(8):
                    bone_copy_words.append(id_dq_words[k])
                bone_copy_offsets.append(AAA_SKIN_PREV_BONES_BASE + pal_off + b * 8)
                for k in range(8):
                    bone_copy_words.append(id_dq_words[k])

        var m_w_first = 0
        var m_d_first = 0
        var eff_morph_cnt = 0
        var morph_stride = AAA_SKIN_MORPH_DELTA_STRIDE_6
        var mesh_v_cnt = max(v_cnt, mesh.vertex_count())
        var morph_deltas_words = List[UInt32]()
        if v_cnt > 0 and mesh.morph_count > 0 and len(mesh.morph_positions) >= mesh.morph_count * v_cnt * 3:
            var src_stride_v = mesh_v_cnt if len(mesh.morph_positions) >= mesh.morph_count * mesh_v_cnt * 3 else v_cnt
            var has_morph_nrm = len(mesh.morph_normals) >= mesh.morph_count * src_stride_v * 3
            var has_morph_tan = len(mesh.morph_tangents) >= mesh.morph_count * src_stride_v * 3
            morph_stride = AAA_SKIN_MORPH_DELTA_STRIDE_9 if has_morph_tan else AAA_SKIN_MORPH_DELTA_STRIDE_6
            var alloc_v_units = ((v_cnt * morph_stride) + 5) // 6
            self.skin_arena.morph_weight_cursor = self.skin_morph_weight_cursor
            self.skin_arena.morph_delta_cursor = self.skin_morph_delta_cursor
            var m_alloc = self.skin_arena.alloc_morph_targets(mesh.morph_count, alloc_v_units)
            m_w_first = m_alloc[0]
            m_d_first = m_alloc[1]
            eff_morph_cnt = m_alloc[2]
            self.skin_morph_weight_cursor = self.skin_arena.morph_weight_cursor
            self.skin_morph_delta_cursor = self.skin_arena.morph_delta_cursor

            if eff_morph_cnt > 0:
                morph_deltas_words.resize(eff_morph_cnt * v_cnt * morph_stride, 0)
                for m_i in range(eff_morph_cnt):
                    for v in range(v_cnt):
                        var src_m3 = (m_i * src_stride_v + v) * 3
                        var dst_dw = (m_i * v_cnt + v) * morph_stride
                        morph_deltas_words[dst_dw + 0] = bitcast[DType.uint32](mesh.morph_positions[src_m3 + 0])
                        morph_deltas_words[dst_dw + 1] = bitcast[DType.uint32](mesh.morph_positions[src_m3 + 1])
                        morph_deltas_words[dst_dw + 2] = bitcast[DType.uint32](mesh.morph_positions[src_m3 + 2])
                        var dnx = mesh.morph_normals[src_m3 + 0] if has_morph_nrm else Float32(0.0)
                        var dny = mesh.morph_normals[src_m3 + 1] if has_morph_nrm else Float32(0.0)
                        var dnz = mesh.morph_normals[src_m3 + 2] if has_morph_nrm else Float32(0.0)
                        morph_deltas_words[dst_dw + 3] = bitcast[DType.uint32](dnx)
                        morph_deltas_words[dst_dw + 4] = bitcast[DType.uint32](dny)
                        morph_deltas_words[dst_dw + 5] = bitcast[DType.uint32](dnz)
                        if has_morph_tan:
                            morph_deltas_words[dst_dw + 6] = bitcast[DType.uint32](mesh.morph_tangents[src_m3 + 0])
                            morph_deltas_words[dst_dw + 7] = bitcast[DType.uint32](mesh.morph_tangents[src_m3 + 1])
                            morph_deltas_words[dst_dw + 8] = bitcast[DType.uint32](mesh.morph_tangents[src_m3 + 2])

        var has_mesh_jw = len(mesh.joints) >= v_cnt * 4 and len(mesh.weights) >= v_cnt * 4
        var has_extra_jw = mesh.has_extra_influences()
        var bind_verts_words = List[UInt32](length=v_cnt * AAA_SKIN_BIND_STRIDE_WORDS, fill=0)
        var prev_pos_words = List[UInt32](length=v_cnt * 3, fill=0)

        for v in range(v_cnt):
            var gv = entry.first_vertex + v
            var src_vw = gv * 12
            var dst_sw = v * AAA_SKIN_BIND_STRIDE_WORDS
            for k in range(12):
                bind_verts_words[dst_sw + k] = self.geom.vertex_words[src_vw + k]

            var j0_r = 0; var j1_r = 0; var j2_r = 0; var j3_r = 0
            var w0_r = Float32(1.0); var w1_r = Float32(0.0); var w2_r = Float32(0.0); var w3_r = Float32(0.0)
            if v < len(joint_indices_packed) and v < len(joint_weights_w012):
                var jp_in = joint_indices_packed[v]
                j0_r = Int(jp_in & UInt32(0xFF))
                j1_r = Int((jp_in >> UInt32(8)) & UInt32(0xFF))
                j2_r = Int((jp_in >> UInt32(16)) & UInt32(0xFF))
                j3_r = Int((jp_in >> UInt32(24)) & UInt32(0xFF))
                var wv = joint_weights_w012[v]
                w0_r = max(Float32(0.0), wv.x)
                w1_r = max(Float32(0.0), wv.y)
                w2_r = max(Float32(0.0), wv.z)
                if has_mesh_jw and Int(mesh.joints[v * 4 + 3]) == j3_r and Int(mesh.joints[v * 4 + 0]) == j0_r:
                    w3_r = max(Float32(0.0), mesh.weights[v * 4 + 3])
                elif w0_r > Float32(0.0) and w1_r > Float32(0.0) and w2_r > Float32(0.0) and j3_r != 0 and (w0_r + w1_r + w2_r) < Float32(1.0):
                    w3_r = Float32(1.0) - (w0_r + w1_r + w2_r)
            elif has_mesh_jw:
                j0_r = Int(mesh.joints[v * 4 + 0]) & 0xFF
                j1_r = Int(mesh.joints[v * 4 + 1]) & 0xFF
                j2_r = Int(mesh.joints[v * 4 + 2]) & 0xFF
                j3_r = Int(mesh.joints[v * 4 + 3]) & 0xFF
                w0_r = max(Float32(0.0), mesh.weights[v * 4 + 0])
                w1_r = max(Float32(0.0), mesh.weights[v * 4 + 1])
                w2_r = max(Float32(0.0), mesh.weights[v * 4 + 2])
                w3_r = max(Float32(0.0), mesh.weights[v * 4 + 3])
            if has_extra_jw and (v * 4 + 3) < len(mesh.weights_extra) and (v * 4 + 3) < len(mesh.joints_extra):
                # v12 (#046): Normalize primary4 + extra4 jointly across all 8 weights WITHOUT renormalizing
                # primary4 to 1.0 alone, so `w0 + w1 + w2 + w3 + ew4 + ew5 + ew6 + ew7 == 1.0` matches
                # `w3 = max(0, 1 - (w0 + w1 + w2 + ew4 + ew5 + ew6 + ew7))` in `aaa_skinning_rt.mojo`!
                var ew4 = max(Float32(0.0), mesh.weights_extra[v * 4 + 0])
                var ew5 = max(Float32(0.0), mesh.weights_extra[v * 4 + 1])
                var ew6 = max(Float32(0.0), mesh.weights_extra[v * 4 + 2])
                var ew7 = max(Float32(0.0), mesh.weights_extra[v * 4 + 3])
                var sum8 = w0_r + w1_r + w2_r + w3_r + ew4 + ew5 + ew6 + ew7
                if sum8 > Float32(1e-6):
                    var inv8 = Float32(1.0) / sum8
                    w0_r *= inv8
                    w1_r *= inv8
                    w2_r *= inv8
                    w3_r *= inv8
                else:
                    w0_r = Float32(1.0); w1_r = Float32(0.0); w2_r = Float32(0.0); w3_r = Float32(0.0)
                # Sort primary4 descending by weight so j0 is dominant hemisphere pivot (matching `_pack_mesh_wide_joints_u16`)
                var p4_j: Array[Int, 4] = [j0_r, j1_r, j2_r, j3_r]
                var p4_w: Array[Float32, 4] = [w0_r, w1_r, w2_r, w3_r]
                for a_i in range(3):
                    var best = a_i
                    for b_i in range(a_i + 1, 4):
                        if p4_w[b_i] > p4_w[best]:
                            best = b_i
                    if best != a_i:
                        var tj = p4_j[a_i]; p4_j[a_i] = p4_j[best]; p4_j[best] = tj
                        var tw = p4_w[a_i]; p4_w[a_i] = p4_w[best]; p4_w[best] = tw
                var jp_packed = (
                    UInt32(p4_j[0] & 0xFF)
                    | (UInt32(p4_j[1] & 0xFF) << UInt32(8))
                    | (UInt32(p4_j[2] & 0xFF) << UInt32(16))
                    | (UInt32(p4_j[3] & 0xFF) << UInt32(24))
                )
                bind_verts_words[dst_sw + 12] = jp_packed
                bind_verts_words[dst_sw + 13] = bitcast[DType.uint32](p4_w[0])
                bind_verts_words[dst_sw + 14] = bitcast[DType.uint32](p4_w[1])
                bind_verts_words[dst_sw + 15] = bitcast[DType.uint32](p4_w[2])
            else:
                var ns = normalize_and_sort_skin_weights_4(j0_r, j1_r, j2_r, j3_r, w0_r, w1_r, w2_r, w3_r)
                bind_verts_words[dst_sw + 12] = ns[0]
                bind_verts_words[dst_sw + 13] = bitcast[DType.uint32](ns[1])
                bind_verts_words[dst_sw + 14] = bitcast[DType.uint32](ns[2])
                bind_verts_words[dst_sw + 15] = bitcast[DType.uint32](ns[3])

            var prev_off = v * 3
            prev_pos_words[prev_off + 0] = self.geom.vertex_words[src_vw + 0]
            prev_pos_words[prev_off + 1] = self.geom.vertex_words[src_vw + 1]
            prev_pos_words[prev_off + 2] = self.geom.vertex_words[src_vw + 2]

        var st_vb = 0
        var st_ib = (vb_len + 15) & ~15
        var st_mb = st_ib + ((ib_len + 15) & ~15)
        var st_bones = st_mb + ((mb_len + 15) & ~15)
        var bone_bytes = len(bone_copy_words) * 4
        var st_md = st_bones + ((bone_bytes + 15) & ~15)
        var md_bytes = len(morph_deltas_words) * 4
        var st_bv = st_md + ((md_bytes + 15) & ~15)
        var bv_bytes = len(bind_verts_words) * 4
        var st_pp = st_bv + ((bv_bytes + 15) & ~15)
        var pp_bytes = len(prev_pos_words) * 4
        var total_st = st_pp + ((pp_bytes + 15) & ~15)
        var need_blas = self.vk.has_ray_query and entry.triangle_count > 0 and entry.vertex_count > 0
        # Non-blocking async upload + updatable BLAS build via `gpu_robust.uploads` + cached
        # `query_and_cache_blas_scratch_sizes` (zero `_wait_all_in_flight()` / `vk.wait(f)`, #001)!
        var staging = GpuBuffer()
        if grow_ok and total_st > 0:
            staging = self.vk.create_buffer(total_st, local=False)
            if staging.cpu_address == 0:
                if staging.size > 0:
                    self.vk.destroy_buffer(staging)
                staging = GpuBuffer()
                grow_ok = False
            else:
                if vb_len > 0:
                    _ = external_call["memcpy", Int](staging.cpu_address + st_vb, Int(self.geom.vertex_words.unsafe_ptr()) + vb_start, vb_len)
                if ib_len > 0:
                    _ = external_call["memcpy", Int](staging.cpu_address + st_ib, Int(self.geom.index_words.unsafe_ptr()) + ib_start, ib_len)
                if mb_len > 0:
                    _ = external_call["memcpy", Int](staging.cpu_address + st_mb, Int(self.geom.meshlet_words.unsafe_ptr()) + mb_start, mb_len)
                if bone_bytes > 0:
                    _ = external_call["memcpy", Int](staging.cpu_address + st_bones, Int(bone_copy_words.unsafe_ptr()), bone_bytes)
                if md_bytes > 0:
                    _ = external_call["memcpy", Int](staging.cpu_address + st_md, Int(morph_deltas_words.unsafe_ptr()), md_bytes)
                if bv_bytes > 0:
                    _ = external_call["memcpy", Int](staging.cpu_address + st_bv, Int(bind_verts_words.unsafe_ptr()), bv_bytes)
                if pp_bytes > 0:
                    _ = external_call["memcpy", Int](staging.cpu_address + st_pp, Int(prev_pos_words.unsafe_ptr()), pp_bytes)
        _ = len(bone_copy_words) + len(morph_deltas_words) + len(bind_verts_words) + len(prev_pos_words)

        var blas_scratch = GpuBuffer()
        var cmd = self.gpu_robust.uploads.begin(self.vk) if (grow_ok and (total_st > 0 or eff_morph_cnt > 0 or need_blas)) else -1
        if cmd >= 0:
            if vb_len > 0:
                self.vk.copy_buffer(cmd, staging, st_vb, self.buf_vertices, vb_start, vb_len)
            if ib_len > 0:
                self.vk.copy_buffer(cmd, staging, st_ib, self.buf_indices, ib_start, ib_len)
            if mb_len > 0:
                self.vk.copy_buffer(cmd, staging, st_mb, self.buf_meshlets, mb_start, mb_len)
            for bi in range(len(bone_copy_offsets)):
                self.vk.copy_buffer(cmd, staging, st_bones + bi * 32, self.buf_skinning, bone_copy_offsets[bi] * 4, 32)
            if eff_morph_cnt > 0:
                self.vk.fill_buffer(cmd, self.buf_skinning, (AAA_SKIN_CUR_MORPH_WEIGHTS_BASE + m_w_first) * 4, eff_morph_cnt * 4, 0)
                self.vk.fill_buffer(cmd, self.buf_skinning, (AAA_SKIN_PREV_MORPH_WEIGHTS_BASE + m_w_first) * 4, eff_morph_cnt * 4, 0)
            if md_bytes > 0:
                self.vk.copy_buffer(cmd, staging, st_md, self.buf_skinning, (AAA_SKIN_MORPH_DELTAS_BASE + m_d_first * 6) * 4, md_bytes)
            if bv_bytes > 0:
                self.vk.copy_buffer(cmd, staging, st_bv, self.buf_skinning, (AAA_SKIN_BIND_VERTS_BASE + first_slot * AAA_SKIN_BIND_STRIDE_WORDS) * 4, bv_bytes)
            if pp_bytes > 0:
                self.vk.copy_buffer(cmd, staging, st_pp, self.buf_skinning, (AAA_SKIN_PREV_POS_BASE + first_slot * 3) * 4, pp_bytes)
            self.vk.memory_barrier2(
                cmd,
                PIPELINE_TRANSFER,
                Int(ACCESS_TRANSFER_WRITE),
                PIPELINE_ALL_COMMANDS,
                Int(ACCESS_MEMORY_READ | ACCESS_SHADER_READ | ACCESS_INDIRECT_READ | ACCESS_AS_READ_KHR),
            )
            if need_blas:
                var v_addr = self.vk.buffer_device_address(self.buf_vertices)
                var i_addr = self.vk.buffer_device_address(self.buf_indices) + UInt64(entry.first_index * 4)
                var max_v = max(0, entry.first_vertex + entry.vertex_count - 1)
                _ = self.bvh_mgr.query_and_cache_blas_scratch_sizes(
                    self.vk, entry.mesh_id, max_v, entry.triangle_count, vertex_stride=AAA_VERTEX_BYTES, opaque=True
                )
                var blas = build_blas_triangles_ex(
                    self.vk,
                    cmd,
                    v_addr,
                    AAA_VERTEX_BYTES,
                    max_v,
                    i_addr,
                    entry.triangle_count,
                    blas_scratch,
                    allow_update=True,
                    opaque=True,
                    allow_compaction=False,
                )
                self.dynamic_blas_scratch_bytes = max(self.dynamic_blas_scratch_bytes, blas_scratch.size)
                self.vk.memory_barrier2(
                    cmd,
                    PIPELINE_AS_BUILD_KHR,
                    Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                    PIPELINE_AS_BUILD_KHR | PIPELINE_COMPUTE,
                    Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
                )
                self.mesh_blas.append(blas^)
            else:
                self.mesh_blas.append(VulkanAccelStruct())
            var retire = List[GpuBuffer]()
            if staging.size > 0:
                retire.append(staging^)
            if blas_scratch.size > 0:
                retire.append(blas_scratch^)
            _ = self.gpu_robust.uploads.submit(self.vk, cmd, retire^)
        else:
            if staging.size > 0:
                self.vk.destroy_buffer(staging)
            self.mesh_blas.append(VulkanAccelStruct())

        self.skinned_mesh_flags.append(v_cnt > 0)
        self.skinned_mesh_bind_slots.append(first_slot)
        while len(self.skinned_mesh_morph_strides) <= entry.mesh_id:
            self.skinned_mesh_morph_strides.append(AAA_SKIN_MORPH_DELTA_STRIDE_6)
        self.skinned_mesh_morph_strides[entry.mesh_id] = morph_stride
        self.mesh_double_sided_flags.append(mesh.double_sided)
        self.mesh_alpha_masked_flags.append(False)
        if v_cnt > 0:
            # Retain CPU-side skinned bind-pose, prev-pos & morph deltas for lossless `recover_from_device_loss()`
            self.recovery_skinned.append(
                _RecoverySkinnedRecord(
                    entry.mesh_id,
                    first_slot,
                    v_cnt,
                    pal_off,
                    max(1, bone_count),
                    eff_morph_cnt,
                    m_w_first,
                    m_d_first,
                    morph_stride,
                    bind_verts_words.copy(),
                    prev_pos_words.copy(),
                    morph_deltas_words.copy(),
                )
            )
        self.vsm.invalidate_all()

        var res = AaaSkinnedMeshEntry()
        res.mesh_entry = entry^
        res.skin_bind_first_slot = first_slot
        res.vertex_count = v_cnt
        res.bone_count = max(1, bone_count)
        res.bone_palette_offset = pal_off
        res.morph_count = eff_morph_cnt
        res.morph_weight_first_slot = m_w_first
        res.morph_delta_first_slot = m_d_first
        return res^

    def _enqueue_pending_skin_update_ex(
        mut self,
        skin_entry: AaaSkinnedMeshEntry,
        skin_mode: Int = 0,
        wide_joints_word_off: Int = 0,
        cor_word_off: Int = 0,
        extra4_word_off: Int = 0,
        cpu_upload_only: Bool = False,
    ):
        """Queues a skinned mesh update (DQ/LBS/CoR/wide-joint/extra4/CPU-exact) for zero-stall
        frame-graph dispatch and batched BLAS refit/SAH-rebuild (#005)."""
        var meta = _PendingSkinMeta(
            skin_mode, wide_joints_word_off, cor_word_off, extra4_word_off, cpu_upload_only
        )
        while len(self.pending_skin_meta) < len(self.pending_skin_updates):
            self.pending_skin_meta.append(_PendingSkinMeta())
        for k in range(len(self.pending_skin_updates)):
            if (
                self.pending_skin_updates[k].mesh_entry.mesh_id == skin_entry.mesh_entry.mesh_id
                and self.pending_skin_updates[k].skin_bind_first_slot == skin_entry.skin_bind_first_slot
            ):
                self.pending_skin_updates[k] = skin_entry.copy()
                self.pending_skin_meta[k] = meta
                return
        self.pending_skin_updates.append(skin_entry.copy())
        self.pending_skin_meta.append(meta)

    def _enqueue_pending_skin_update(mut self, skin_entry: AaaSkinnedMeshEntry):
        self._enqueue_pending_skin_update_ex(skin_entry)

    def _remove_pending_skin_update(mut self, skin_entry: AaaSkinnedMeshEntry):
        var i = 0
        while i < len(self.pending_skin_updates):
            if (
                self.pending_skin_updates[i].mesh_entry.mesh_id == skin_entry.mesh_entry.mesh_id
                and self.pending_skin_updates[i].skin_bind_first_slot == skin_entry.skin_bind_first_slot
            ):
                _ = self.pending_skin_updates.pop(i)
                if i < len(self.pending_skin_meta):
                    _ = self.pending_skin_meta.pop(i)
            else:
                i += 1

    def skinned_mesh_morph_stride(self, mesh_id: Int) -> Int:
        if mesh_id >= 0 and mesh_id < len(self.skinned_mesh_morph_strides):
            return self.skinned_mesh_morph_strides[mesh_id]
        return AAA_SKIN_MORPH_DELTA_STRIDE_6

    def _record_skin_dispatch_only(
        mut self, frame: Int, skin_entry: AaaSkinnedMeshEntry, meta: _PendingSkinMeta = _PendingSkinMeta()
    ):
        if meta.cpu_upload_only:
            return
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(skin_entry.vertex_count)
        self.push_scratch[1] = UInt32(skin_entry.skin_bind_first_slot)
        self.push_scratch[2] = UInt32(skin_entry.mesh_entry.first_vertex)
        self.push_scratch[3] = UInt32(AAA_SKIN_CUR_BONES_BASE + skin_entry.bone_palette_offset)
        self.push_scratch[4] = UInt32(AAA_SKIN_PREV_BONES_BASE + skin_entry.bone_palette_offset)
        self.push_scratch[5] = UInt32(AAA_SKIN_CUR_SMEAR_BASE + skin_entry.bone_palette_offset)
        self.push_scratch[6] = UInt32(AAA_SKIN_PREV_SMEAR_BASE + skin_entry.bone_palette_offset)
        self.push_scratch[7] = UInt32(max(0, skin_entry.morph_count))
        self.push_scratch[8] = UInt32(max(0, skin_entry.morph_weight_first_slot))
        self.push_scratch[9] = UInt32(max(0, skin_entry.morph_delta_first_slot))
        self.push_scratch[10] = UInt32(max(0, meta.skin_mode))
        self.push_scratch[11] = UInt32(max(0, meta.wide_joints_word_off))
        self.push_scratch[12] = UInt32(max(0, meta.cor_word_off))
        self.push_scratch[13] = UInt32(max(0, meta.extra4_word_off))
        self.push_scratch[14] = UInt32(self.skinned_mesh_morph_stride(skin_entry.mesh_entry.mesh_id))
        _ = self._ensure_dq_skinning_pipeline()
        var ds_skin = self.desc_sets[frame] if (frame >= 0 and frame < len(self.desc_sets)) else self.desc_set
        self.vk.dispatch_aaa(
            frame,
            self.pipe_dq_skinning,
            self.pipe_layout,
            ds_skin,
            self.push_scratch,
            (skin_entry.vertex_count + 63) // 64,
            1,
        )

    def _record_skin_blas_refit_only(
        mut self, frame: Int, skin_entry: AaaSkinnedMeshEntry, active_dynamic_count: Int = 1, slot_index: Int = -1
    ) -> Bool:
        var me = skin_entry.mesh_entry.copy()
        if not (self.vk.has_ray_query and me.mesh_id < len(self.mesh_blas) and self.mesh_blas[me.mesh_id].handle != 0):
            return False
        var do_sah = self.bvh_mgr.should_sah_rebuild_dynamic_blas(
            me.mesh_id, active_dynamic_count=active_dynamic_count, slot_index=slot_index
        )
        var v_addr = self.vk.buffer_device_address(self.buf_vertices)
        var i_addr = self.vk.buffer_device_address(self.buf_indices) + UInt64(me.first_index * 4)
        var max_v = max(0, me.first_vertex + me.vertex_count - 1)
        var is_opaque = not (me.mesh_id < len(self.mesh_alpha_masked_flags) and self.mesh_alpha_masked_flags[me.mesh_id])
        if (
            me.mesh_id >= len(self.bvh_mgr.mesh_update_scratch_bytes)
            or self.bvh_mgr.mesh_update_scratch_bytes[me.mesh_id] <= 0
        ):
            _ = self.bvh_mgr.query_and_cache_blas_scratch_sizes(
                self.vk, me.mesh_id, max_v, me.triangle_count, vertex_stride=AAA_VERTEX_BYTES, opaque=is_opaque
            )
        var refit_req = self.bvh_mgr.get_mesh_blas_scratch_size(me.mesh_id, do_sah, me.triangle_count)
        if refit_req > self.buf_as_scratch.size:
            var grow_sz = max(refit_req * 2, self.buf_as_scratch.size * 2)
            var bigger_sc = self.vk.create_buffer_device_local(
                grow_sz, usage=BUFFER_USAGE | BUFFER_USAGE_DEVICE_ADDRESS, bda=True
            )
            if bigger_sc.vk_buffer != 0:
                var old_sc = self.buf_as_scratch^
                self.buf_as_scratch = bigger_sc^
                self._retire_buffer_deferred(old_sc^)
                self.bvh_mgr.reset_refit_scratch_cursor()
        var slice_res = self.bvh_mgr.allocate_refit_scratch_slice_checked(refit_req, self.buf_as_scratch.size)
        var refit_off = slice_res[0]
        if slice_res[1]:
            # Scratch cursor wrapped to 0: synchronize prior concurrent BLAS refits before reusing offset 0!
            self.vk.memory_barrier2(
                frame,
                PIPELINE_AS_BUILD_KHR,
                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                PIPELINE_AS_BUILD_KHR,
                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
            )
        self.vk.refit_blas_triangles(
            frame,
            self.mesh_blas[me.mesh_id],
            v_addr,
            AAA_VERTEX_BYTES,
            max_v,
            i_addr,
            me.triangle_count,
            self.buf_as_scratch,
            rebuild_static=do_sah,
            opaque=is_opaque,
            scratch_offset=refit_off,
            keep_updatable=True,
        )
        return True

    def _record_skin_dispatch_and_blas_refit(mut self, frame: Int, skin_entry: AaaSkinnedMeshEntry):
        self._record_skin_dispatch_only(frame, skin_entry)
        self.vk.memory_barrier2(
            frame,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_AS_BUILD_KHR | PIPELINE_VERTEX_SHADER | PIPELINE_COMPUTE,
            Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
        )
        if self._record_skin_blas_refit_only(frame, skin_entry):
            self.vk.memory_barrier2(
                frame,
                PIPELINE_AS_BUILD_KHR,
                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                PIPELINE_AS_BUILD_KHR | PIPELINE_COMPUTE,
                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
            )

    def update_skinned_mesh_bones(
        mut self,
        skin_entry: AaaSkinnedMeshEntry,
        cur_bones: List[DualQuat],
        prev_bones: List[DualQuat],
        invalidate_vsm: Bool = False,
        defer_to_frame: Bool = False,
        reset_smears: Bool = True,
    ) -> Float64:
        """Dispatches 4-bone GPU Dual-Quaternion compute skinning into `buf_vertices` + `buf_skinning`
        and performs a zero-allocation in-place `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` `BLAS` refit!
        When `defer_to_frame=True`, records inline inside `render_frame()`'s single command buffer (`0` extra submit!)."""
        if not self.active or skin_entry.vertex_count <= 0:
            return 0.0

        var pal_off = max(0, skin_entry.bone_palette_offset)
        var max_avail = min(skin_entry.bone_count, max(0, AAA_MAX_SKIN_BONES - (pal_off // 8)))
        var cur_base = AAA_SKIN_CUR_BONES_BASE + pal_off
        var prev_base = AAA_SKIN_PREV_BONES_BASE + pal_off
        var n_cur = min(max_avail, len(cur_bones))
        var cur_w = List[UInt32](length=n_cur * 8, fill=0)
        for b in range(n_cur):
            var dq = cur_bones[b]
            var off = b * 8
            cur_w[off + 0] = bitcast[DType.uint32](dq.rx)
            cur_w[off + 1] = bitcast[DType.uint32](dq.ry)
            cur_w[off + 2] = bitcast[DType.uint32](dq.rz)
            cur_w[off + 3] = bitcast[DType.uint32](dq.rw)
            cur_w[off + 4] = bitcast[DType.uint32](dq.dx)
            cur_w[off + 5] = bitcast[DType.uint32](dq.dy)
            cur_w[off + 6] = bitcast[DType.uint32](dq.dz)
            cur_w[off + 7] = bitcast[DType.uint32](dq.dw)

        var n_prev = min(max_avail, len(prev_bones))
        var prev_w = List[UInt32](length=n_prev * 8, fill=0)
        for b in range(n_prev):
            var dq = prev_bones[b]
            var off = b * 8
            prev_w[off + 0] = bitcast[DType.uint32](dq.rx)
            prev_w[off + 1] = bitcast[DType.uint32](dq.ry)
            prev_w[off + 2] = bitcast[DType.uint32](dq.rz)
            prev_w[off + 3] = bitcast[DType.uint32](dq.rw)
            prev_w[off + 4] = bitcast[DType.uint32](dq.dx)
            prev_w[off + 5] = bitcast[DType.uint32](dq.dy)
            prev_w[off + 6] = bitcast[DType.uint32](dq.dz)
            prev_w[off + 7] = bitcast[DType.uint32](dq.dw)

        var n_clr = max(n_cur, n_prev) if reset_smears else 0

        if invalidate_vsm:
            var mid = skin_entry.mesh_entry.mesh_id
            var localized = False
            if len(self.vsm_cascade_matrices) > 0 and mid >= 0 and mid < len(self.geom.meshes):
                for fi in range(len(self.frame_instances)):
                    if self.frame_instances[fi].mesh_id == mid:
                        ref inst = self.frame_instances[fi]
                        var wx = inst.world_mat.values[12]
                        var wy = inst.world_mat.values[13]
                        var wz = inst.world_mat.values[14]
                        var rad = max(Float32(2.5), inst.uniform_scale * Float32(3.0))
                        var ext = Vec3(rad, rad, rad)
                        var tor_off = self.sota_shadow.offsets.copy() if self.sota_shadow.toroidal else List[Tuple[Int, Int]]()
                        _ = self.vsm.invalidate_world_aabb(
                            Vec3(wx, wy, wz) - ext,
                            Vec3(wx, wy, wz) + ext,
                            self.vsm_cascade_matrices,
                            self.enable_vsm_clipmap_cascades,
                            toroidal_offsets=tor_off,
                        )
                        localized = True
            if not localized:
                self.vsm.invalidate_all()

        if defer_to_frame:
            if n_cur > 0:
                self.pending_skin_copies.append((cur_base, cur_w^))
            if n_prev > 0:
                self.pending_skin_copies.append((prev_base, prev_w^))
            if n_clr > 0:
                self.pending_skin_copies.append((AAA_SKIN_CUR_SMEAR_BASE + pal_off, List[UInt32](length=n_clr * 8, fill=0)))
                self.pending_skin_copies.append((AAA_SKIN_PREV_SMEAR_BASE + pal_off, List[UInt32](length=n_clr * 8, fill=0)))
            self._enqueue_pending_skin_update(skin_entry)
            return 0.0

        self._remove_pending_skin_update(skin_entry)
        var t0 = get_time()
        var cur_bytes = len(cur_w) * 4
        var prev_bytes = len(prev_w) * 4
        var st_p = (cur_bytes + 15) & ~15
        var total_b = st_p + ((prev_bytes + 15) & ~15)
        self._wait_all_in_flight()
        if total_b > 0:
            self.ensure_staging_capacity(total_b)
            if cur_bytes > 0:
                _ = external_call["memcpy", Int](self.buf_staging.cpu_address, Int(cur_w.unsafe_ptr()), cur_bytes)
            if prev_bytes > 0:
                _ = external_call["memcpy", Int](self.buf_staging.cpu_address + st_p, Int(prev_w.unsafe_ptr()), prev_bytes)
        _ = len(cur_w) + len(prev_w)
        if not self.vk.begin_commands(0):
            return 0.0
        if cur_bytes > 0:
            self.vk.copy_buffer(0, self.buf_staging, 0, self.buf_skinning, cur_base * 4, cur_bytes)
        if prev_bytes > 0:
            self.vk.copy_buffer(0, self.buf_staging, st_p, self.buf_skinning, prev_base * 4, prev_bytes)
        if n_clr > 0:
            self.vk.fill_buffer(0, self.buf_skinning, (AAA_SKIN_CUR_SMEAR_BASE + pal_off) * 4, n_clr * 32, 0)
            self.vk.fill_buffer(0, self.buf_skinning, (AAA_SKIN_PREV_SMEAR_BASE + pal_off) * 4, n_clr * 32, 0)
        if total_b > 0 or n_clr > 0:
            self.vk.memory_barrier2(
                0, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ)
            )
        self._record_skin_dispatch_and_blas_refit(0, skin_entry)
        var f = self.vk.submit(0)
        if f != 0:
            _ = self.vk.wait(f)
        return (get_time() - t0) * 1000.0

    def update_skinned_mesh_morphs(
        mut self,
        skin_entry: AaaSkinnedMeshEntry,
        cur_weights: List[Float32],
        prev_weights: List[Float32] = List[Float32](),
    ):
        """Uploads `BlendShape` morph-target weights (`cur_weights` and `prev_weights`, defaulting `prev_weights`
        to `cur_weights` when empty) into `buf_skinning` and queues an inline GPU skinning + `BLAS` refit pass!"""
        if not self.active or skin_entry.vertex_count <= 0 or skin_entry.morph_count <= 0:
            return
        var m_first = max(0, skin_entry.morph_weight_first_slot)
        var max_m = min(skin_entry.morph_count, max(0, AAA_SKIN_MAX_MORPH_SLOTS - m_first))
        if max_m <= 0:
            return
        var has_prev = len(prev_weights) > 0
        var cw_words = List[UInt32](length=max_m, fill=0)
        var pw_words = List[UInt32](length=max_m, fill=0)
        for m in range(max_m):
            var cw = cur_weights[m] if m < len(cur_weights) else Float32(0.0)
            var pw = (prev_weights[m] if m < len(prev_weights) else Float32(0.0)) if has_prev else cw
            cw_words[m] = bitcast[DType.uint32](cw)
            pw_words[m] = bitcast[DType.uint32](pw)
        self.pending_skin_copies.append((AAA_SKIN_CUR_MORPH_WEIGHTS_BASE + m_first, cw_words^))
        self.pending_skin_copies.append((AAA_SKIN_PREV_MORPH_WEIGHTS_BASE + m_first, pw_words^))
        self._enqueue_pending_skin_update(skin_entry)

    def update_skinned_mesh_weights(mut self, skin_entry: AaaSkinnedMeshEntry, mesh: NativeMesh) -> Int:
        """Rewrites the 4 joint indices + weights of every vertex of an uploaded skinned mesh from
        `mesh.joints` / `mesh.weights` and queues the inline GPU re-skin. Returns vertices written."""
        if not self.active or skin_entry.vertex_count <= 0:
            return 0
        var v_cnt = skin_entry.vertex_count
        if len(mesh.joints) < v_cnt * 4 or len(mesh.weights) < v_cnt * 4:
            return 0
        var first_v = skin_entry.mesh_entry.first_vertex
        if first_v < 0 or (first_v + v_cnt) * 12 > len(self.geom.vertex_words):
            return 0
        var bind_verts_words = List[UInt32](length=v_cnt * AAA_SKIN_BIND_STRIDE_WORDS, fill=0)
        for v in range(v_cnt):
            var src_vw = (first_v + v) * 12
            var dst_sw = v * AAA_SKIN_BIND_STRIDE_WORDS
            for k in range(12):
                bind_verts_words[dst_sw + k] = self.geom.vertex_words[src_vw + k]
            var ns = normalize_and_sort_skin_weights_4(
                Int(mesh.joints[v * 4 + 0]) & 0xFF,
                Int(mesh.joints[v * 4 + 1]) & 0xFF,
                Int(mesh.joints[v * 4 + 2]) & 0xFF,
                Int(mesh.joints[v * 4 + 3]) & 0xFF,
                max(Float32(0.0), mesh.weights[v * 4 + 0]),
                max(Float32(0.0), mesh.weights[v * 4 + 1]),
                max(Float32(0.0), mesh.weights[v * 4 + 2]),
                max(Float32(0.0), mesh.weights[v * 4 + 3]),
            )
            bind_verts_words[dst_sw + 12] = ns[0]
            bind_verts_words[dst_sw + 13] = bitcast[DType.uint32](ns[1])
            bind_verts_words[dst_sw + 14] = bitcast[DType.uint32](ns[2])
            bind_verts_words[dst_sw + 15] = bitcast[DType.uint32](ns[3])
        self.pending_skin_copies.append(
            (AAA_SKIN_BIND_VERTS_BASE + skin_entry.skin_bind_first_slot * AAA_SKIN_BIND_STRIDE_WORDS, bind_verts_words^)
        )
        self._enqueue_pending_skin_update(skin_entry)
        return v_cnt

    def update_skinned_mesh_smear(
        mut self,
        skin_entry: AaaSkinnedMeshEntry,
        cur_bones: List[DualQuat],
        prev_bones: List[DualQuat],
        cur_smears: List[BoneSmear],
        prev_smears: List[BoneSmear] = List[BoneSmear](),
        invalidate_vsm: Bool = False,
        defer_to_frame: Bool = False,
    ) -> Float64:
        """Uploads Dual-Quaternion bones + non-uniform 3D affine `BoneSmear` stretch/squash/shear frames,
        deforms `buf_vertices` in-place with `J^{-T}` normals, and refits the mesh's hardware `BLAS`!"""
        if not self.active or skin_entry.vertex_count <= 0:
            return 0.0
        var pal_off = max(0, skin_entry.bone_palette_offset)
        var max_avail = min(skin_entry.bone_count, max(0, AAA_MAX_SKIN_BONES - (pal_off // 8)))
        var cur_sm_base = AAA_SKIN_CUR_SMEAR_BASE + pal_off
        var prev_sm_base = AAA_SKIN_PREV_SMEAR_BASE + pal_off
        var n_clear = min(max_avail, max(len(cur_bones), max(len(cur_smears), len(prev_smears))))
        var n_cs = min(max_avail, len(cur_smears))
        var has_ps = len(prev_smears) > 0
        var n_ps = min(max_avail, len(prev_smears) if has_ps else len(cur_smears))
        var nw_sm = max(n_clear, max(n_cs, n_ps)) * 8
        var cur_sm_w = List[UInt32](length=max(1, nw_sm), fill=0)
        var prev_sm_w = List[UInt32](length=max(1, nw_sm), fill=0)

        for b in range(n_cs):
            var sm = cur_smears[b]
            var off = b * 8
            cur_sm_w[off + 0] = bitcast[DType.uint32](sm.scale.x - Float32(1.0))
            cur_sm_w[off + 1] = bitcast[DType.uint32](sm.scale.y - Float32(1.0))
            cur_sm_w[off + 2] = bitcast[DType.uint32](sm.scale.z - Float32(1.0))
            cur_sm_w[off + 3] = bitcast[DType.uint32](sm.shear_xy)
            cur_sm_w[off + 4] = bitcast[DType.uint32](sm.pivot_bind.x)
            cur_sm_w[off + 5] = bitcast[DType.uint32](sm.pivot_bind.y)
            cur_sm_w[off + 6] = bitcast[DType.uint32](sm.pivot_bind.z)
            cur_sm_w[off + 7] = bitcast[DType.uint32](sm.shear_xz)

        for b in range(n_ps):
            var sm = prev_smears[b] if has_ps else cur_smears[b]
            var off = b * 8
            prev_sm_w[off + 0] = bitcast[DType.uint32](sm.scale.x - Float32(1.0))
            prev_sm_w[off + 1] = bitcast[DType.uint32](sm.scale.y - Float32(1.0))
            prev_sm_w[off + 2] = bitcast[DType.uint32](sm.scale.z - Float32(1.0))
            prev_sm_w[off + 3] = bitcast[DType.uint32](sm.shear_xy)
            prev_sm_w[off + 4] = bitcast[DType.uint32](sm.pivot_bind.x)
            prev_sm_w[off + 5] = bitcast[DType.uint32](sm.pivot_bind.y)
            prev_sm_w[off + 6] = bitcast[DType.uint32](sm.pivot_bind.z)
            prev_sm_w[off + 7] = bitcast[DType.uint32](sm.shear_xz)

        if nw_sm > 0:
            if defer_to_frame:
                self.pending_skin_copies.append((cur_sm_base, cur_sm_w^))
                self.pending_skin_copies.append((prev_sm_base, prev_sm_w^))
            else:
                self._upload_to_device_local_sync(Int(cur_sm_w.unsafe_ptr()), nw_sm * 4, BIND_AAA_SKINNING, cur_sm_base * 4)
                self._upload_to_device_local_sync(Int(prev_sm_w.unsafe_ptr()), nw_sm * 4, BIND_AAA_SKINNING, prev_sm_base * 4)
                _ = len(cur_sm_w) + len(prev_sm_w)

        return self.update_skinned_mesh_bones(
            skin_entry, cur_bones, prev_bones, invalidate_vsm=invalidate_vsm, defer_to_frame=defer_to_frame, reset_smears=False
        )

    def set_hdri_environment(
        mut self,
        hdr_img: HdrImage,
        rotation_deg: Float32 = 0.0,
        intensity: Float32 = 1.0,
        show_background: Bool = True,
    ) -> Bool:
        """Bakes rotated `SH9` + `BC6H` GGX cubemap and uploads a sanitized `RGBA16F` equirectangular skydome."""
        if (
            self.vk.device == 0
            or not hdr_img.valid
            or hdr_img.width <= 0
            or hdr_img.height <= 0
            or len(hdr_img.pixels) < hdr_img.width * hdr_img.height
        ):
            return False
        var safe_rot = rotation_deg if isfinite(rotation_deg) else Float32(0.0)
        var safe_int = max(Float32(0.0), intensity) if isfinite(intensity) else Float32(1.0)
        var ibl = bake_hdr_image_ibl_cubemap_and_sh9(
            hdr_img,
            base_dim=self.env_cube_dim,
            mip_levels=self.env_mip_levels,
            ggx_samples=32,
            rotation_deg=safe_rot,
        )
        var packed = pack_hdri_equirect_rgba16f(hdr_img, 2048, 1024)
        if not packed.valid:
            return False

        var old_slot = self.hdri_equirect_slot
        var new_slot = self.upload_rgba16f_texture(
            packed.rgba16f, packed.width, packed.height, max_slot=AAA_MAX_BINDLESS, linear_repeat=True
        )
        _ = len(packed.rgba16f)
        if new_slot < 0:
            return False

        if old_slot >= 0:
            self.evict_bindless_texture_slot(old_slot)

        self.hdri_active = True
        self.hdri_show_background = show_background
        self.hdri_rotation_deg = safe_rot
        self.hdri_equirect_slot = new_slot
        self.hdri_equirect_width = packed.width
        self.hdri_equirect_height = packed.height
        self.ibl_intensity = safe_int
        # Flint v10: Precompute exact 64x32 HDRI Vose Alias Table directly from equirectangular HDR pixels
        var hdr_rgb_flat = List[Float32](capacity=hdr_img.width * hdr_img.height * 3)
        for p_i in range(hdr_img.width * hdr_img.height):
            var px_v = hdr_img.pixels[p_i]
            hdr_rgb_flat.append(px_v.x * safe_int)
            hdr_rgb_flat.append(px_v.y * safe_int)
            hdr_rgb_flat.append(px_v.z * safe_int)
        self.pt_env_alias_words = build_hdri_env_alias_table_from_hdr(
            hdr_rgb_flat, hdr_img.width, hdr_img.height
        )
        self.pt_env_alias_dirty = True
        self.upload_ibl_environment(ibl, clear_sky_anchors=show_background)
        return True

    def clear_hdri_environment(mut self):
        """Disables active HDRI skydome state and evicts its bindless `RGBA16F` equirectangular texture."""
        if self.hdri_equirect_slot >= 0 and self.vk.device != 0:
            self.evict_bindless_texture_slot(self.hdri_equirect_slot)
        self.hdri_active = False
        self.hdri_show_background = True
        self.hdri_rotation_deg = Float32(0.0)
        self.hdri_equirect_slot = -1
        self.hdri_equirect_width = 0
        self.hdri_equirect_height = 0

    def set_clouds(
        mut self,
        coverage: Float32,
        wind_velocity: Vec3 = Vec3(12.0, 0.0, 4.0),
        altitude_km: Float32 = 1.8,
    ) -> Bool:
        """Configures 3D Nubis volumetric clouds (`coverage` in `[0, 1]`, `wind_velocity` m/s, `altitude_km` in `[0.3, 12.0]`)."""
        if (
            not isfinite(coverage)
            or not isfinite(altitude_km)
            or not isfinite(wind_velocity.x)
            or not isfinite(wind_velocity.y)
            or not isfinite(wind_velocity.z)
        ):
            return False
        self.cloud_coverage = max(Float32(0.0), min(Float32(1.0), coverage))
        self.cloud_wind_velocity = wind_velocity
        self.cloud_altitude_km = max(Float32(0.3), min(Float32(12.0), altitude_km))
        return True

    def set_path_tracer(
        mut self,
        enabled: Bool,
        samples_per_pixel: Int = 16,
        max_bounces: Int = 4,
        aperture_fstop: Float32 = 2.8,
        focus_distance_m: Float32 = 10.0,
        shutter_seconds: Float32 = 0.02,
    ) -> Bool:
        """Configures the offline multi-bounce Monte Carlo path tracer (with thin-lens DOF & shutter)."""
        if (
            samples_per_pixel <= 0
            or max_bounces <= 0
            or not isfinite(aperture_fstop)
            or aperture_fstop < Float32(0.0)
            or not isfinite(focus_distance_m)
            or focus_distance_m <= Float32(0.0)
            or not isfinite(shutter_seconds)
            or shutter_seconds < Float32(0.0)
        ):
            return False
        var safe_spp = max(1, min(4096, samples_per_pixel))
        var safe_bounces = max(1, min(16, max_bounces))
        var safe_fstop = (
            Float32(64.0)
            if aperture_fstop == Float32(0.0)
            else max(Float32(0.7), min(Float32(64.0), aperture_fstop))
        )
        var safe_focus = max(Float32(0.1), min(Float32(10000.0), focus_distance_m))
        var safe_shutter = max(Float32(0.0), min(Float32(10.0), shutter_seconds))
        self.enable_path_tracer = enabled
        self.pt_samples_per_pixel = safe_spp
        self.pt_max_bounces = safe_bounces
        self.pt_aperture_fstop = safe_fstop
        self.pt_focus_distance_m = safe_focus
        self.pt_shutter_seconds = safe_shutter
        self.pt_sample_index = 0
        self.pt_total_samples = safe_spp
        self.pt_accum_state_hash = UInt64(0)
        return True

    def set_bruneton_atmosphere(
        mut self,
        params: BrunetonAtmosphereParams,
        enable_aerial: Bool = True,
        preserve_hdri: Bool = False,
    ) -> Bool:
        """Flint v12 Single-Path GPU Atmosphere: maps `BrunetonAtmosphereParams` directly onto
        `self.sota_atmo.params` (GPU async-compute Transmittance/MS/SkyView/Aerial LUTs + GPU SH9/GGX IBL),
        retiring dual CPU `BrunetonSkyLuts` & `bake_bruneton_sky_ibl` bakes!"""
        if not preserve_hdri:
            self.clear_hdri_environment()
        var turb = max(Float32(0.2), params.turbidity)
        var sp = SotaAtmoParams(turbidity=turb)
        sp.r_bottom_km = params.r_bottom_km
        sp.r_top_km = params.r_top_km
        sp.rayleigh_scat = rgb(params.rayleigh_scat.x, params.rayleigh_scat.y, params.rayleigh_scat.z)
        sp.rayleigh_h_km = max(Float32(0.1), params.rayleigh_scale_h)
        sp.mie_scat = rgb(params.mie_scat_base.x * turb, params.mie_scat_base.y * turb, params.mie_scat_base.z * turb)
        sp.mie_ext = rgb(params.mie_ext_base.x * turb, params.mie_ext_base.y * turb, params.mie_ext_base.z * turb)
        sp.mie_h_km = max(Float32(0.05), params.mie_scale_h)
        sp.mie_g = max(Float32(-0.99), min(Float32(0.99), params.mie_g))
        sp.ozone_abs = rgb(params.ozone_abs.x, params.ozone_abs.y, params.ozone_abs.z)
        sp.ground_albedo = rgb(params.ground_albedo.x, params.ground_albedo.y, params.ground_albedo.z)
        sp.solar_irradiance = rgb(params.solar_irradiance.x, params.solar_irradiance.y, params.solar_irradiance.z)
        sp.sun_angular_radius = max(Float32(1e-4), params.sun_angular_radius)

        self.sota_atmo.params = sp
        self.sota_atmo.enabled = True
        self.sota_atmo.use_time_of_day = False
        self.sota_atmo.sun_dir = params.sun_dir.normalized()
        self.sota_atmo.origin_altitude_km = max(Float32(0.0), params.observer_alt_km)
        self.sota_atmo.km_per_unit = max(Float32(1e-4), params.aerial_km_per_unit)
        self.sota_atmo.aerial_perspective = enable_aerial
        self.sota_atmo.ibl_gpu = True
        self.sota_atmo.ibl_valid = False
        self.sota_atmo.ibl_cube_pending = True
        self.sota_atmo.gpu_lut_signature = -1.0

        self.sun_dir = params.sun_dir.normalized()
        self.sun_angular_radius = params.sun_angular_radius
        var h_obs = max(Float32(0.01), params.observer_alt_km)
        var r_obs = sp.r_bottom_km + h_obs
        var mu_sun = max(Float32(-0.999), min(Float32(0.999), self.sun_dir.y))
        var t_top = ray_top_dist(r_obs, mu_sun, sp.r_top_km)
        var tau_sun = optical_depth(r_obs, mu_sun, t_top, 16, sp)
        var t_sun = rgb_exp(tau_sun * Float32(-1.0))
        self.sun_radiance = Vec3(
            params.solar_irradiance.x * t_sun[0],
            params.solar_irradiance.y * t_sun[1],
            params.solar_irradiance.z * t_sun[2],
        )
        var dens = sota_atmo_densities(h_obs, sp)
        var km_u = max(Float32(1e-4), params.aerial_km_per_unit)
        var ext_u = sota_atmo_extinction(h_obs, sp) * km_u
        var rs_u = sp.rayleigh_scat * (dens[0] * km_u)
        var ms_u = sp.mie_scat * (dens[1] * km_u)
        self.aerial_sigma_ext = Vec3(ext_u[0], ext_u[1], ext_u[2])
        self.aerial_r_term = Vec3(rs_u[0], rs_u[1], rs_u[2])
        self.aerial_m_term = Vec3(ms_u[0], ms_u[1], ms_u[2])
        self.aerial_mie_g = sp.mie_g
        self.enable_aerial_perspective = enable_aerial
        self.cloud_coverage = params.cloud_coverage
        self.cloud_wind_offset = params.cloud_wind_offset
        self.cloud_wind_velocity = Vec3(0.0, 0.0, 0.0)
        self.cloud_altitude_km = Float32(1.65)
        self.cloud_thickness_km = Float32(2.50)
        self.star_intensity = params.star_intensity

        # Lightweight analytic zenith/horizon clear-sky estimate (no CPU LUT bake)
        var day_f = max(Float32(0.0), min(Float32(1.0), self.sun_dir.y * Float32(3.0) + Float32(0.15)))
        var zen_tau = optical_depth(r_obs, Float32(1.0), ray_top_dist(r_obs, Float32(1.0), sp.r_top_km), 8, sp)
        var zen_att = RGB(Float32(1.0)) - rgb_exp(zen_tau * Float32(-1.0))
        var zen_c = sp.solar_irradiance * t_sun * zen_att * (Float32(0.35) * day_f + Float32(0.008))
        var hor_tau = optical_depth(r_obs, Float32(0.06), ray_top_dist(r_obs, Float32(0.06), sp.r_top_km), 8, sp)
        var hor_att = RGB(Float32(1.0)) - rgb_exp(hor_tau * Float32(-1.0))
        var hor_c = sp.solar_irradiance * t_sun * hor_att * (Float32(0.55) * day_f + Float32(0.015))
        self.sky_zenith_clear = Vec3(max(Float32(0.0), zen_c[0]), max(Float32(0.0), zen_c[1]), max(Float32(0.0), zen_c[2]))
        self.sky_horizon_clear = Vec3(max(Float32(0.0), hor_c[0]), max(Float32(0.0), hor_c[1]), max(Float32(0.0), hor_c[2]))
        return True

    def upload_native_model(
        mut self,
        model: NativeModel,
        build_lods: Bool = True,
        max_tex_dim: Int = 2048,
        upload_skinned: Bool = False,
    ) -> AaaUploadedModel:
        """Turnkey glTF 2.0 / `.glb` `NativeModel` -> GPU AAA Asset Uploader (`V19`):
        - Deduplicates & block-compresses embedded textures (`sRGB BC7` for `baseColorTexture`,
          `BC5` tangent normals for `normalTexture`, `UNORM BC7` linear ORM for `metallicRoughnessTexture`).
        - Registers `AaaMaterial` descriptors with exact IEC sRGB -> linear `baseColorFactor` & HDR emissive.
        - Partitions every `NativeMesh` into Forsyth-optimized `64v/124t` Meshlets + `QEM` `LOD 0..3` DAG + `BLAS`!
        """
        var out = AaaUploadedModel()
        var n_tex = len(model.textures)
        var cap_dim = max(16, max_tex_dim)
        out.albedo_bindless_slots = List[Int](length=n_tex, fill=-1)
        out.normal_bindless_slots = List[Int](length=n_tex, fill=-1)
        out.orm_bindless_slots = List[Int](length=n_tex, fill=-1)
        out.emissive_bindless_slots = List[Int](length=n_tex, fill=-1)

        for m_idx in range(len(model.meshes)):
            ref m = model.meshes[m_idx]
            var alb_slot = -1
            if m.texture >= 0 and m.texture < n_tex:
                if out.albedo_bindless_slots[m.texture] < 0 and self._has_bindless_capacity(1, AAA_MAX_BINDLESS):
                    ref tx = model.textures[m.texture]
                    if tx.has_gpu_mips():
                        out.albedo_bindless_slots[m.texture] = self.upload_gpu_mip_chain(tx, srgb=True)
                    elif tx.width > 0 and tx.height > 0 and len(tx.pixels) >= tx.width * tx.height:
                        var cur_px = tx.pixels.copy()
                        var cw = tx.width
                        var ch = tx.height
                        while (cw > cap_dim or ch > cap_dim) and cw >= 8 and ch >= 8:
                            var ds = downsample_argb_2x(cur_px, cw, ch)
                            cur_px = ds[0].copy(); cw = ds[1]; ch = ds[2]
                        out.albedo_bindless_slots[m.texture] = self.upload_bc7_texture(
                            cur_px, cw, ch, srgb=True, generate_mips=True
                        )
                if out.albedo_bindless_slots[m.texture] >= 0 and out.albedo_bindless_slots[m.texture] < AAA_MAX_BINDLESS:
                    alb_slot = out.albedo_bindless_slots[m.texture]

            var nrm_slot = -1
            if m.normal_orm_texture >= 0 and m.normal_orm_texture < n_tex:
                if out.normal_bindless_slots[m.normal_orm_texture] < 0 and self._has_bindless_capacity(1, AAA_MAX_BINDLESS):
                    ref ntx = model.textures[m.normal_orm_texture]
                    if ntx.has_gpu_mips():
                        out.normal_bindless_slots[m.normal_orm_texture] = self.upload_gpu_mip_chain(ntx, srgb=False)
                    elif ntx.width > 0 and ntx.height > 0 and len(ntx.pixels) >= ntx.width * ntx.height:
                        var cur_np = ntx.pixels.copy()
                        var nw = ntx.width
                        var nh = ntx.height
                        while (nw > cap_dim or nh > cap_dim) and nw >= 8 and nh >= 8:
                            var ds = downsample_argb_2x(cur_np, nw, nh)
                            cur_np = ds[0].copy(); nw = ds[1]; nh = ds[2]
                        var n_vecs = List[Vec3](capacity=nw * nh)
                        for p in cur_np:
                            var nx = (Float32((p >> 16) & 0xFF) / Float32(255.0)) * Float32(2.0) - Float32(1.0)
                            var ny = (Float32((p >> 8) & 0xFF) / Float32(255.0)) * Float32(2.0) - Float32(1.0)
                            var nz = (Float32(p & 0xFF) / Float32(255.0)) * Float32(2.0) - Float32(1.0)
                            n_vecs.append(Vec3(nx, ny, max(Float32(0.05), nz)).normalized())
                        out.normal_bindless_slots[m.normal_orm_texture] = self.upload_bc5_normal_texture(
                            n_vecs, nw, nh, generate_mips=True
                        )
                if out.normal_bindless_slots[m.normal_orm_texture] >= 0 and out.normal_bindless_slots[m.normal_orm_texture] < AAA_MAX_BINDLESS:
                    nrm_slot = out.normal_bindless_slots[m.normal_orm_texture]

            var orm_slot = -1
            if m.orm_texture >= 0 and m.orm_texture < n_tex:
                var has_sep_occ = (
                    m.occlusion_texture >= 0
                    and m.occlusion_texture < n_tex
                    and m.occlusion_texture != m.orm_texture
                    and model.textures[m.occlusion_texture].width > 0
                    and model.textures[m.occlusion_texture].height > 0
                    and len(model.textures[m.occlusion_texture].pixels)
                    >= model.textures[m.occlusion_texture].width * model.textures[m.occlusion_texture].height
                )
                if has_sep_occ:
                    if self._has_bindless_capacity(1, AAA_MAX_BINDLESS):
                        ref otx = model.textures[m.orm_texture]
                        ref octx = model.textures[m.occlusion_texture]
                        if otx.width > 0 and otx.height > 0 and len(otx.pixels) >= otx.width * otx.height:
                            var cur_op = otx.pixels.copy()
                            var ow = otx.width
                            var oh = otx.height
                            while (ow > cap_dim or oh > cap_dim) and ow >= 8 and oh >= 8:
                                var ds = downsample_argb_2x(cur_op, ow, oh)
                                cur_op = ds[0].copy(); ow = ds[1]; oh = ds[2]
                            var orm_px = List[UInt32](capacity=ow * oh)
                            for py in range(oh):
                                var sy = min(octx.height - 1, (py * octx.height) // oh)
                                for px in range(ow):
                                    var p = cur_op[py * ow + px]
                                    var sx = min(octx.width - 1, (px * octx.width) // ow)
                                    var r_ao = Float32((octx.pixels[sy * octx.width + sx] >> 16) & 0xFF)
                                    var scaled_ao = UInt32(max(0, min(255, Int(Float32(255.0) * (Float32(1.0) - m.occlusion_strength) + r_ao * m.occlusion_strength + Float32(0.5)))))
                                    orm_px.append(UInt32(0xFF000000) | (scaled_ao << 16) | (p & 0x0000FFFF))
                            var cand_orm = self.upload_bc7_texture(orm_px, ow, oh, srgb=False, generate_mips=True)
                            if cand_orm >= 0 and cand_orm < AAA_MAX_BINDLESS:
                                orm_slot = cand_orm
                else:
                    if out.orm_bindless_slots[m.orm_texture] < 0 and self._has_bindless_capacity(1, AAA_MAX_BINDLESS):
                        ref otx = model.textures[m.orm_texture]
                        if otx.has_gpu_mips():
                            out.orm_bindless_slots[m.orm_texture] = self.upload_gpu_mip_chain(otx, srgb=False)
                        elif otx.width > 0 and otx.height > 0 and len(otx.pixels) >= otx.width * otx.height:
                            var cur_op = otx.pixels.copy()
                            var ow = otx.width
                            var oh = otx.height
                            while (ow > cap_dim or oh > cap_dim) and ow >= 8 and oh >= 8:
                                var ds = downsample_argb_2x(cur_op, ow, oh)
                                cur_op = ds[0].copy(); ow = ds[1]; oh = ds[2]
                            # Ensure AO defaults to 255 (R channel) if glTF only populated G=Roughness, B=Metallic
                            var orm_px = List[UInt32](capacity=ow * oh)
                            for p in cur_op:
                                var r_ao = (p >> 16) & 0xFF
                                var use_ao: UInt32
                                if m.occlusion_texture == m.orm_texture:
                                    use_ao = UInt32(max(0, min(255, Int(Float32(255.0) * (Float32(1.0) - m.occlusion_strength) + Float32(r_ao) * m.occlusion_strength + Float32(0.5)))))
                                else:
                                    use_ao = UInt32(255) if r_ao == 0 else r_ao
                                orm_px.append(UInt32(0xFF000000) | (use_ao << 16) | (p & 0x0000FFFF))
                            out.orm_bindless_slots[m.orm_texture] = self.upload_bc7_texture(
                                orm_px, ow, oh, srgb=False, generate_mips=True
                            )
                    if out.orm_bindless_slots[m.orm_texture] >= 0 and out.orm_bindless_slots[m.orm_texture] < AAA_MAX_BINDLESS:
                        orm_slot = out.orm_bindless_slots[m.orm_texture]
            elif m.occlusion_texture >= 0 and m.occlusion_texture < n_tex:
                if out.orm_bindless_slots[m.occlusion_texture] < 0 and self._has_bindless_capacity(1, AAA_MAX_BINDLESS):
                    ref octx = model.textures[m.occlusion_texture]
                    if octx.width > 0 and octx.height > 0 and len(octx.pixels) >= octx.width * octx.height:
                        var cur_op = octx.pixels.copy()
                        var ow = octx.width
                        var oh = octx.height
                        while (ow > cap_dim or oh > cap_dim) and ow >= 8 and oh >= 8:
                            var ds = downsample_argb_2x(cur_op, ow, oh)
                            cur_op = ds[0].copy(); ow = ds[1]; oh = ds[2]
                        var rough_u8 = UInt32(max(12, min(255, Int(m.roughness * Float32(255.0) + Float32(0.5)))))
                        var metal_u8 = UInt32(max(0, min(255, Int(m.metallic * Float32(255.0) + Float32(0.5)))))
                        var orm_px = List[UInt32](capacity=ow * oh)
                        for p in cur_op:
                            var r_ao = Float32((p >> 16) & 0xFF)
                            var scaled_ao = UInt32(max(0, min(255, Int(Float32(255.0) * (Float32(1.0) - m.occlusion_strength) + r_ao * m.occlusion_strength + Float32(0.5)))))
                            orm_px.append(UInt32(0xFF000000) | (scaled_ao << 16) | (rough_u8 << 8) | metal_u8)
                        out.orm_bindless_slots[m.occlusion_texture] = self.upload_bc7_texture(
                            orm_px, ow, oh, srgb=False, generate_mips=True
                        )
                if out.orm_bindless_slots[m.occlusion_texture] >= 0 and out.orm_bindless_slots[m.occlusion_texture] < AAA_MAX_BINDLESS:
                    orm_slot = out.orm_bindless_slots[m.occlusion_texture]

            if m.emissive_texture >= 0 and m.emissive_texture < n_tex:
                if out.emissive_bindless_slots[m.emissive_texture] < 0 and self._has_bindless_capacity(1, AAA_MAX_BINDLESS):
                    ref etx = model.textures[m.emissive_texture]
                    if etx.has_gpu_mips():
                        out.emissive_bindless_slots[m.emissive_texture] = self.upload_gpu_mip_chain(etx, srgb=True)
                    elif etx.width > 0 and etx.height > 0 and len(etx.pixels) >= etx.width * etx.height:
                        var cur_ep = etx.pixels.copy()
                        var ew = etx.width
                        var eh = etx.height
                        while (ew > cap_dim or eh > cap_dim) and ew >= 8 and eh >= 8:
                            var ds = downsample_argb_2x(cur_ep, ew, eh)
                            cur_ep = ds[0].copy(); ew = ds[1]; eh = ds[2]
                        out.emissive_bindless_slots[m.emissive_texture] = self.upload_bc7_texture(
                            cur_ep, ew, eh, srgb=True, generate_mips=True
                        )

            var bc = m.base_color
            var lin_bc = Vec3(
                srgb_u8_to_linear(Int((bc >> 16) & 0xFF)),
                srgb_u8_to_linear(Int((bc >> 8) & 0xFF)),
                srgb_u8_to_linear(Int(bc & 0xFF)),
            )
            var mat = AaaMaterial(
                base_color=lin_bc,
                roughness=m.roughness,
                metallic=m.metallic,
            )
            mat.albedo_tex = alb_slot if (alb_slot >= 0 and alb_slot < AAA_MAX_BINDLESS) else -1
            mat.normal_tex = nrm_slot if (nrm_slot >= 0 and nrm_slot < AAA_MAX_BINDLESS) else -1
            mat.orm_tex = orm_slot if (orm_slot >= 0 and orm_slot < AAA_MAX_BINDLESS) else -1
            if m.emissive_strength > Float32(1e-4):
                mat.emissive = m.emissive_color * m.emissive_strength
            mat.clearcoat = m.clearcoat
            mat.clearcoat_roughness = m.clearcoat_roughness
            mat.specular_factor = m.specular_factor
            mat.iridescence = m.iridescence
            mat.iridescence_thickness_nm = m.iridescence_thickness_nm
            mat.iridescence_ior = m.iridescence_ior
            mat.sheen_color = m.sheen_color
            mat.sheen_roughness = m.sheen_roughness
            if m.alpha_mode == 1:
                mat.opacity = Float32((bc >> 24) & 255) / 255
                mat.alpha_cutoff = m.alpha_cutoff
            var mat_id = self.add_material(mat)
            var mv_cnt = m.vertex_count()
            if upload_skinned and mv_cnt > 0 and len(m.joints) >= mv_cnt * 4 and len(m.weights) >= mv_cnt * 4:
                var b_cnt = 64
                if m.skin >= 0 and m.skin < len(model.skins) and len(model.skins[m.skin].joints) > 0:
                    b_cnt = len(model.skins[m.skin].joints)
                var empty_jp = List[UInt32]()
                var empty_jw = List[Vec3]()
                var sk_entry = self.add_skinned_mesh(m, empty_jp, empty_jw, mat_id, bone_count=b_cnt)
                out.material_ids.append(mat_id)
                out.mesh_entries.append(sk_entry.mesh_entry.copy())
                out.skinned_entries.append(sk_entry^)
            else:
                var entry = self.add_mesh(m, mat_id, build_lods=build_lods)
                out.material_ids.append(mat_id)
                out.mesh_entries.append(entry^)

        return out^

    def draw_native_model(
        mut self,
        mut model: NativeModel,
        uploaded: AaaUploadedModel,
        root_world: Mat4 = Mat4(),
        prev_root_world: Mat4 = Mat4(),
        has_prev: Bool = False,
        prev_node_globals: List[Mat4] = List[Mat4](),
    ):
        """Traverses a hierarchical `NativeModel` scene graph (`nodes`, `mesh_indices`, `global_transforms()`)
        and submits every primitive with its exact world transform & bounding-sphere scale!"""
        var n_meshes = len(uploaded.mesh_entries)
        if n_meshes == 0:
            return
        if len(model.nodes) == 0:
            var sx = Vec3(root_world.values[0], root_world.values[1], root_world.values[2]).length()
            var sy = Vec3(root_world.values[4], root_world.values[5], root_world.values[6]).length()
            var sz = Vec3(root_world.values[8], root_world.values[9], root_world.values[10]).length()
            var u_sc = max(sx, max(sy, sz))
            for m_i in range(n_meshes):
                self.draw_instance(uploaded.mesh_entries[m_i].mesh_id, root_world, prev_root_world, -1, u_sc, has_prev)
            return

        var globals = model.global_transforms()
        var use_prev = prev_root_world.copy() if has_prev else root_world.copy()
        var has_prev_nodes = has_prev and len(prev_node_globals) == len(model.nodes)
        for n_i in range(len(model.nodes)):
            var node_m = root_world.multiply(globals[n_i])
            var prev_m = use_prev.multiply(prev_node_globals[n_i].copy() if has_prev_nodes else globals[n_i].copy())
            var sx = Vec3(node_m.values[0], node_m.values[1], node_m.values[2]).length()
            var sy = Vec3(node_m.values[4], node_m.values[5], node_m.values[6]).length()
            var sz = Vec3(node_m.values[8], node_m.values[9], node_m.values[10]).length()
            var u_sc = max(sx, max(sy, sz))

            if len(model.nodes[n_i].mesh_indices) > 0:
                for pm in model.nodes[n_i].mesh_indices:
                    if pm >= 0 and pm < n_meshes:
                        self.draw_instance(uploaded.mesh_entries[pm].mesh_id, node_m, prev_m, -1, u_sc, has_prev)
            elif model.nodes[n_i].mesh >= 0 and model.nodes[n_i].mesh < n_meshes:
                self.draw_instance(uploaded.mesh_entries[model.nodes[n_i].mesh].mesh_id, node_m, prev_m, -1, u_sc, has_prev)

    def draw_native_model_articulated(
        mut self,
        model: NativeModel,
        uploaded: UploadedModelSlots,
        cur_globals: List[Mat4],
        prev_globals: List[Mat4],
        root_world: Mat4 = Mat4(),
        prev_root_world: Mat4 = Mat4(),
        has_prev: Bool = True,
        material_override: Int = -1,
    ):
        """Submits an articulated multi-node `NativeModel` using independent `cur_globals` and `prev_globals`
        node hierarchies (`cur_m = root_world * cur_globals[n_i]`, `prev_m = prev_root_world * prev_globals[n_i]`)
        so transforming sub-nodes (wings, arms, legs, turrets) emit exact 3D motion vectors!"""
        var n_meshes = len(uploaded.mesh_entries)
        if n_meshes == 0:
            return
        var use_prev_root = prev_root_world.copy() if has_prev else root_world.copy()
        if len(model.nodes) == 0:
            var sx = Vec3(root_world.values[0], root_world.values[1], root_world.values[2]).length()
            var sy = Vec3(root_world.values[4], root_world.values[5], root_world.values[6]).length()
            var sz = Vec3(root_world.values[8], root_world.values[9], root_world.values[10]).length()
            var u_sc = max(sx, max(sy, sz))
            for m_i in range(n_meshes):
                self.draw_instance(
                    uploaded.mesh_entries[m_i].mesh_id,
                    root_world,
                    use_prev_root,
                    material_override,
                    u_sc,
                    has_prev,
                )
            return

        for n_i in range(len(model.nodes)):
            var cg = cur_globals[n_i].copy() if n_i < len(cur_globals) else model.nodes[n_i].local_transform()
            var pg = prev_globals[n_i].copy() if (has_prev and n_i < len(prev_globals)) else cg.copy()
            var cur_m = root_world.multiply(cg)
            var prev_m = use_prev_root.multiply(pg)
            var sx = Vec3(cur_m.values[0], cur_m.values[1], cur_m.values[2]).length()
            var sy = Vec3(cur_m.values[4], cur_m.values[5], cur_m.values[6]).length()
            var sz = Vec3(cur_m.values[8], cur_m.values[9], cur_m.values[10]).length()
            var u_sc = max(sx, max(sy, sz))

            if len(model.nodes[n_i].mesh_indices) > 0:
                for pm in model.nodes[n_i].mesh_indices:
                    if pm >= 0 and pm < n_meshes:
                        self.draw_instance(
                            uploaded.mesh_entries[pm].mesh_id, cur_m, prev_m, material_override, u_sc, has_prev
                        )
            elif model.nodes[n_i].mesh >= 0 and model.nodes[n_i].mesh < n_meshes:
                self.draw_instance(
                    uploaded.mesh_entries[model.nodes[n_i].mesh].mesh_id,
                    cur_m,
                    prev_m,
                    material_override,
                    u_sc,
                    has_prev,
                )

    def _material_shade_class(self, mat: AaaMaterial) -> Int:
        if mat.custom_shader_id >= 0:
            return AAA_SHADE_CLASS_CUSTOM
        if mat.unlit:
            return AAA_SHADE_CLASS_UNLIT
        var has_sheen = max(mat.sheen_color.x, max(mat.sheen_color.y, mat.sheen_color.z)) > Float32(0.001)
        if (
            mat.clearcoat > Float32(0.001)
            or mat.iridescence > Float32(0.001)
            or has_sheen
            or mat.road_wetness_mode
            or mat.interior_parallax_enabled
        ):
            return AAA_SHADE_CLASS_COMPLEX
        if mat.two_sided_foliage or mat.subsurface_amount > Float32(0.001) or mat.is_alpha_masked():
            return AAA_SHADE_CLASS_FOLIAGE_SSS
        return AAA_SHADE_CLASS_STANDARD_PBR

    def _has_material_class(self, cls: Int) -> Bool:
        if cls == AAA_SHADE_CLASS_SKY or cls == AAA_SHADE_CLASS_STANDARD_PBR:
            return True
        if cls == AAA_SHADE_CLASS_CUSTOM and len(self.surface_shaders) == 0:
            return False
        if cls == AAA_SHADE_CLASS_UNLIT and self.pipe_shade_unlit != 0:
            return True
        if cls == AAA_SHADE_CLASS_FOLIAGE_SSS and self.pipe_shade_foliage_sss != 0:
            return True
        if cls == AAA_SHADE_CLASS_COMPLEX and self.pipe_shade_complex != 0:
            return True
        for i in range(len(self.materials)):
            if self._material_shade_class(self.materials[i]) == cls:
                return True
        return False

    def _ensure_shade_class_pipeline(mut self, cls: Int) -> Int:
        var use_rt = self.vk.has_ray_query
        if cls == AAA_SHADE_CLASS_SKY:
            if self.pipe_shade_sky == 0:
                self.pipe_shade_sky = self.vk.create_aaa_compute_pipeline(self.pipe_layout, aaa_shade_sky_shader(True))
            return self.pipe_shade_sky
        if cls == AAA_SHADE_CLASS_UNLIT:
            if self.pipe_shade_unlit == 0:
                self.pipe_shade_unlit = self.vk.create_aaa_compute_pipeline(self.pipe_layout, aaa_shade_unlit_shader(True))
            return self.pipe_shade_unlit
        if cls == AAA_SHADE_CLASS_STANDARD_PBR:
            if self.pipe_shade_pbr == 0:
                self.pipe_shade_pbr = self.vk.create_aaa_compute_pipeline(
                    self.pipe_layout, aaa_deferred_shade_class_shader(use_rt, AAA_SHADE_CLASS_STANDARD_PBR, True)
                )
            return self.pipe_shade_pbr
        if cls == AAA_SHADE_CLASS_FOLIAGE_SSS:
            if self.pipe_shade_foliage_sss == 0:
                self.pipe_shade_foliage_sss = self.vk.create_aaa_compute_pipeline(
                    self.pipe_layout, aaa_deferred_shade_class_shader(use_rt, AAA_SHADE_CLASS_FOLIAGE_SSS, True)
                )
            return self.pipe_shade_foliage_sss
        if cls == AAA_SHADE_CLASS_COMPLEX:
            if self.pipe_shade_complex == 0:
                self.pipe_shade_complex = self.vk.create_aaa_compute_pipeline(
                    self.pipe_layout, aaa_deferred_shade_class_shader(use_rt, AAA_SHADE_CLASS_COMPLEX, True)
                )
            return self.pipe_shade_complex
        return 0

    def _ensure_shade_class_pipeline_packed(mut self, cls: Int) -> Int:
        var use_rt = self.vk.has_ray_query
        if cls == AAA_SHADE_CLASS_STANDARD_PBR:
            if self.pipe_shade_pbr_packed == 0:
                self.pipe_shade_pbr_packed = self.vk.create_aaa_compute_pipeline(
                    self.pipe_layout,
                    aaa_deferred_shade_class_shader(use_rt, AAA_SHADE_CLASS_STANDARD_PBR, True, packed_meshlets=True),
                )
            return self.pipe_shade_pbr_packed
        if cls == AAA_SHADE_CLASS_FOLIAGE_SSS:
            if self.pipe_shade_foliage_sss_packed == 0:
                self.pipe_shade_foliage_sss_packed = self.vk.create_aaa_compute_pipeline(
                    self.pipe_layout,
                    aaa_deferred_shade_class_shader(use_rt, AAA_SHADE_CLASS_FOLIAGE_SSS, True, packed_meshlets=True),
                )
            return self.pipe_shade_foliage_sss_packed
        if cls == AAA_SHADE_CLASS_COMPLEX:
            if self.pipe_shade_complex_packed == 0:
                self.pipe_shade_complex_packed = self.vk.create_aaa_compute_pipeline(
                    self.pipe_layout,
                    aaa_deferred_shade_class_shader(use_rt, AAA_SHADE_CLASS_COMPLEX, True, packed_meshlets=True),
                )
            return self.pipe_shade_complex_packed
        return self._ensure_shade_class_pipeline(cls)

    def _ensure_vat_crowd_eval_pipeline(mut self) -> Int:
        if self.pipe_vat_crowd_eval == 0:
            self.pipe_vat_crowd_eval = self.vk.create_aaa_compute_pipeline(self.pipe_layout, vat_crowd_eval_shader())
        return self.pipe_vat_crowd_eval

    def _ensure_terrain_clipmap_eval_pipeline(mut self) -> Int:
        if self.pipe_terrain_clipmap_eval == 0:
            self.pipe_terrain_clipmap_eval = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, terrain_clipmap_eval_shader()
            )
        return self.pipe_terrain_clipmap_eval

    def _ensure_ui_glass_kawase_pipelines(mut self):
        if self.pipe_ui_glass_kawase == 0:
            self.pipe_ui_glass_kawase = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_ui_glass_kawase_shader(False)
            )
        if (
            self.pipe_ui_glass_kawase_direct == 0
            and self.vk.swapchain_has_storage
            and self.vk.has_storage_write_without_format
            and self.swapchain_img_binding > 0
        ):
            self.pipe_ui_glass_kawase_direct = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_ui_glass_kawase_direct_shader(self.swapchain_img_binding)
            )

    def _ensure_visbuffer_alphamask_pipeline(mut self) -> Int:
        if self.pipe_visbuffer_alphamask_gfx == 0:
            self.pipe_visbuffer_alphamask_gfx = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                visbuffer_alphamask_vertex_shader(),
                visbuffer_alphamask_vfx_fragment_shader(),
                has_color=True,
                color_format=FORMAT_R32G32_UINT,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=True,
                depth_compare=COMPARE_GREATER_OR_EQUAL,
                cull_mode=CULL_MODE_NONE,
                front_face=FRONT_FACE_CW,
            )
        return self.pipe_visbuffer_alphamask_gfx

    def _ensure_vsm_alphamask_pipeline(mut self) -> Int:
        if self.pipe_vsm_alphamask_gfx == 0:
            self.pipe_vsm_alphamask_gfx = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                vsm_alphamask_vertex_shader_16bit(),
                vsm_alphamask_fragment_shader_16bit(),
                has_color=False,
                color_format=0,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=True,
                depth_compare=COMPARE_LESS_OR_EQUAL,
                cull_mode=CULL_MODE_NONE,
                front_face=FRONT_FACE_CW,
            )
        return self.pipe_vsm_alphamask_gfx

    def _ensure_oit_vol_pipeline(mut self) -> Int:
        if self.pipe_oit_vol == 0:
            self.pipe_oit_vol = self.vk.create_aaa_compute_pipeline(self.pipe_layout, oit_and_6way_volumetric_shader())
        return self.pipe_oit_vol

    def _ensure_npr_outline_pipeline(mut self) -> Int:
        if self.pipe_npr_outline_gfx == 0:
            self.pipe_npr_outline_gfx = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                npr_outline_vertex_shader(),
                npr_outline_fragment_shader(),
                has_color=True,
                color_format=FORMAT_R32G32_UINT,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=True,
                depth_compare=COMPARE_GREATER_OR_EQUAL,
                cull_mode=CULL_MODE_FRONT,
                front_face=FRONT_FACE_CW,
            )
        return self.pipe_npr_outline_gfx

    def _ensure_surfcache_pipeline(mut self) -> Int:
        if self.pipe_surfcache == 0:
            self.pipe_surfcache = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, surface_cache_update_shader(self.vk.has_ray_query)
            )
        return self.pipe_surfcache

    def _ensure_surfcache_wrc_bounce_pipeline(mut self) -> Int:
        if self.pipe_surfcache_wrc_bounce == 0:
            self.pipe_surfcache_wrc_bounce = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_surfcache_wrc_bounce_cur_bank_shader()
            )
        return self.pipe_surfcache_wrc_bounce

    def _ensure_cluster_cull_pipeline(mut self) -> Int:
        if self.pipe_cluster_cull == 0:
            self.pipe_cluster_cull = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_cluster_cull_shader(BIND_AAA_CLUSTERS, BIND_AAA_GLOBALS)
            )
        return self.pipe_cluster_cull

    def _ensure_dq_skinning_pipeline(mut self) -> Int:
        if self.pipe_dq_skinning == 0:
            self.pipe_dq_skinning = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_dq_skinning_shader(BIND_AAA_VERTICES, BIND_AAA_SKINNING)
            )
        return self.pipe_dq_skinning

    def _ensure_svgf_pipelines(mut self):
        if self.pipe_svgf_reproject == 0:
            self.pipe_svgf_reproject = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, svgf_temporal_reproject_shader()
            )
        if self.pipe_svgf_atrous == 0:
            self.pipe_svgf_atrous = self.vk.create_aaa_compute_pipeline(self.pipe_layout, svgf_atrous_shader())

    def _ensure_sota_gi_path_lowres_pipelines(mut self):
        if self.pipe_sota_gi_path_resolve == 0:
            self.pipe_sota_gi_path_resolve = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, sota_gi_path_lowres_resolve_shader(enable_ray_query=self.vk.has_ray_query)
            )
        if self.pipe_sota_gi_path_upsample == 0:
            self.pipe_sota_gi_path_upsample = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, sota_gi_path_bilateral_upsample_shader()
            )

    def _ensure_spec_reblur_pipelines(mut self):
        if self.pipe_spec_reblur_temp == 0:
            self.pipe_spec_reblur_temp = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, spec_reblur_temporal_shader()
            )
        if self.pipe_spec_reblur_atrous == 0:
            self.pipe_spec_reblur_atrous = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, spec_reblur_atrous_shader()
            )

    def _ensure_rt_shadow_pipelines(mut self):
        if self.vk.has_ray_query:
            if self.pipe_rt_shadow_trace == 0:
                self.pipe_rt_shadow_trace = self.vk.create_aaa_compute_pipeline(
                    self.pipe_layout, rt_sun_shadow_trace_shader()
                )
            if self.pipe_rt_shadow_filter == 0:
                self.pipe_rt_shadow_filter = self.vk.create_aaa_compute_pipeline(
                    self.pipe_layout, rt_sun_shadow_filter_shader()
                )

    def _ensure_glass_refract_pipeline(mut self) -> Int:
        if self.vk.has_ray_query and self.pipe_glass_refract == 0:
            self.pipe_glass_refract = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_glass_refract_shader()
            )
        return self.pipe_glass_refract

    def _ensure_glass_hzb_ssr_pipeline(mut self) -> Int:
        if self.pipe_glass_hzb_ssr == 0:
            self.pipe_glass_hzb_ssr = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_glass_hzb_ssr_refract_shader()
            )
        return self.pipe_glass_hzb_ssr

    def _ensure_kbuf_tri_pipelines(mut self) -> Bool:
        if self.pipe_kbuf_tri_raster == 0:
            self.pipe_kbuf_tri_raster = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, kbuffer_translucent_tri_raster_shader()
            )
        if self.pipe_kbuf_tri_resolve == 0:
            self.pipe_kbuf_tri_resolve = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, kbuffer_translucent_tri_resolve_shader()
            )
        return self.pipe_kbuf_tri_raster != 0 and self.pipe_kbuf_tri_resolve != 0

    def _destroy_tsr4_images(mut self):
        # Note: `tsr4_cur_img` and `tsr4_meta_img` are owned by `aliased_img_heap` (`_free_aliased_targets`)
        if self.tsr4_hist_a.image != 0:
            self.vk.destroy_image(self.tsr4_hist_a)
        if self.tsr4_hist_b.image != 0:
            self.vk.destroy_image(self.tsr4_hist_b)
        if self.tsr4_lock_a.image != 0:
            self.vk.destroy_image(self.tsr4_lock_a)
        if self.tsr4_lock_b.image != 0:
            self.vk.destroy_image(self.tsr4_lock_b)

    def _ensure_tsr4_resources(mut self) -> Bool:
        """Lazily initializes the dedicated 8-binding `BIND_TSR4_*` image-backed TSR v4 + FXAA pipeline."""
        if not self.active or self.vk.device == 0:
            return False
        if self.tsr4_pipe_layout == 0:
            var tl = self.vk.create_aaa_layouts(
                TSR4_STORAGE_COUNT,
                TSR4_SAMPLER_COUNT,
                0,
                False,
                AAA_PUSH_BYTES,
                storage_image_count=TSR4_STORAGE_IMG_COUNT,
            )
            self.tsr4_dsl = tl[0]
            self.tsr4_pipe_layout = tl[1]
            if self.tsr4_dsl == 0 or self.tsr4_pipe_layout == 0:
                return False
            var ps = self.vk.allocate_aaa_descriptor_sets(
                self.tsr4_dsl,
                3,
                TSR4_STORAGE_COUNT,
                TSR4_SAMPLER_COUNT,
                0,
                False,
                storage_image_count=TSR4_STORAGE_IMG_COUNT,
            )
            self.tsr4_desc_pool = ps[0]
            self.tsr4_desc_sets = ps[1].copy()
            if len(self.tsr4_desc_sets) < 3:
                return False
        if self.pipe_tsr4_pack == 0:
            self.pipe_tsr4_pack = self.vk.create_aaa_compute_pipeline(
                self.tsr4_pipe_layout, aaa_tsr_v4_pack_inputs_shader()
            )
        if self.pipe_tsr4_resolve == 0:
            self.pipe_tsr4_resolve = self.vk.create_aaa_compute_pipeline(
                self.tsr4_pipe_layout, aaa_tsr_v4_image_resolve_shader()
            )
        if self.pipe_fxaa_fallback == 0:
            self.pipe_fxaa_fallback = self.vk.create_aaa_compute_pipeline(
                self.tsr4_pipe_layout, aaa_fxaa_upscale_spatial_fallback_shader()
            )
        if self.pipe_tsr4_pack == 0 or self.pipe_tsr4_resolve == 0 or self.pipe_fxaa_fallback == 0:
            return False

        var cap_w = max(self.output_w, self.render_w)
        var cap_h = max(self.output_h, self.render_h)
        var need_cur = (
            self.tsr4_cur_img.image == 0
            or self.tsr4_cur_img.width < cap_w
            or self.tsr4_cur_img.height < cap_h
            or self.tsr4_meta_img.image == 0
            or self.tsr4_meta_img.width < cap_w
            or self.tsr4_meta_img.height < cap_h
        )
        var need_hist = (
            self.tsr4_hist_a.image == 0
            or self.tsr4_hist_a.width != self.output_w
            or self.tsr4_hist_a.height != self.output_h
            or self.tsr4_hist_b.image == 0
            or self.tsr4_lock_a.image == 0
            or self.tsr4_lock_b.image == 0
        )
        if need_cur or need_hist:
            var u_img = IMAGE_USAGE_SAMPLED | IMAGE_USAGE_STORAGE
            if need_hist:
                self._destroy_tsr4_images()
                if need_cur or self.tsr4_cur_img.image == 0:
                    self.tsr4_cur_img = self.vk.create_image_2d(cap_w, cap_h, FORMAT_R16G16B16A16_SFLOAT, u_img)
                if need_cur or self.tsr4_meta_img.image == 0:
                    self.tsr4_meta_img = self.vk.create_image_2d(cap_w, cap_h, FORMAT_R16G16B16A16_SFLOAT, u_img)
                self.tsr4_hist_a = self.vk.create_image_2d(self.output_w, self.output_h, FORMAT_R16G16B16A16_SFLOAT, u_img)
                self.tsr4_hist_b = self.vk.create_image_2d(self.output_w, self.output_h, FORMAT_R16G16B16A16_SFLOAT, u_img)
                self.tsr4_lock_a = self.vk.create_image_2d(self.output_w, self.output_h, FORMAT_R16G16B16A16_SFLOAT, u_img)
                self.tsr4_lock_b = self.vk.create_image_2d(self.output_w, self.output_h, FORMAT_R16G16B16A16_SFLOAT, u_img)
                self.tsr4_history_valid = False
            else:
                if self.tsr4_cur_img.image != 0 and self.tsr4_cur_img.suballoc_block != -2:
                    self.vk.destroy_image(self.tsr4_cur_img)
                self.tsr4_cur_img = self.vk.create_image_2d(cap_w, cap_h, FORMAT_R16G16B16A16_SFLOAT, u_img)
                if self.tsr4_meta_img.image != 0 and self.tsr4_meta_img.suballoc_block != -2:
                    self.vk.destroy_image(self.tsr4_meta_img)
                self.tsr4_meta_img = self.vk.create_image_2d(cap_w, cap_h, FORMAT_R16G16B16A16_SFLOAT, u_img)
            if (
                self.tsr4_cur_img.image == 0
                or self.tsr4_meta_img.image == 0
                or self.tsr4_hist_a.image == 0
                or self.tsr4_hist_b.image == 0
                or self.tsr4_lock_a.image == 0
                or self.tsr4_lock_b.image == 0
            ):
                return False
            if self.rg_res_tsr4_cur >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_cur, self.tsr4_cur_img)
            if self.rg_res_tsr4_meta >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_meta, self.tsr4_meta_img)
            if self.rg_res_tsr4_hist_a >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_hist_a, self.tsr4_hist_a)
            if self.rg_res_tsr4_hist_b >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_hist_b, self.tsr4_hist_b)
            if self.rg_res_tsr4_lock_a >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_lock_a, self.tsr4_lock_a)
            if self.rg_res_tsr4_lock_b >= 0:
                self.render_graph.bind_resource_image(self.rg_res_tsr4_lock_b, self.tsr4_lock_b)

        # Sync descriptors for set 0 (pack), set 1 (parity 0: read A -> write B), set 2 (parity 1: read B -> write A)
        var ds_pack = self.tsr4_desc_sets[0]
        var ds_p0 = self.tsr4_desc_sets[1]
        var ds_p1 = self.tsr4_desc_sets[2]
        for ds_t in [ds_pack, ds_p0, ds_p1]:
            self.vk.write_descriptor(ds_t, BIND_TSR4_HDR, self.buf_hdr_out)
            self.vk.write_descriptor(ds_t, BIND_TSR4_POST, self.buf_post_scratch)
            self.vk.write_aaa_texture(ds_t, BIND_TSR4_CUR_TEX, 0, self.samp_linear_clamp, self.tsr4_cur_img.view)
            self.vk.write_aaa_texture(ds_t, BIND_TSR4_META_TEX, 0, self.samp_nearest, self.tsr4_meta_img.view)
        # Pack writes `cur_img` (OUT_IMG) and `meta_img` (LOCK_IMG)
        self.vk.write_aaa_texture(ds_pack, BIND_TSR4_HIST_TEX, 0, self.samp_linear_clamp, self.tsr4_hist_a.view)
        self.vk.write_aaa_texture(ds_pack, BIND_TSR4_LOCK_TEX, 0, self.samp_linear_clamp, self.tsr4_lock_a.view)
        self.vk.write_aaa_storage_image(ds_pack, BIND_TSR4_OUT_IMG, self.tsr4_cur_img.view, LAYOUT_GENERAL)
        self.vk.write_aaa_storage_image(ds_pack, BIND_TSR4_LOCK_IMG, self.tsr4_meta_img.view, LAYOUT_GENERAL)
        # Parity 0: read hist_a / lock_a -> write hist_b / lock_b
        self.vk.write_aaa_texture(ds_p0, BIND_TSR4_HIST_TEX, 0, self.samp_linear_clamp, self.tsr4_hist_a.view)
        self.vk.write_aaa_texture(ds_p0, BIND_TSR4_LOCK_TEX, 0, self.samp_linear_clamp, self.tsr4_lock_a.view)
        self.vk.write_aaa_storage_image(ds_p0, BIND_TSR4_OUT_IMG, self.tsr4_hist_b.view, LAYOUT_GENERAL)
        self.vk.write_aaa_storage_image(ds_p0, BIND_TSR4_LOCK_IMG, self.tsr4_lock_b.view, LAYOUT_GENERAL)
        # Parity 1: read hist_b / lock_b -> write hist_a / lock_a
        self.vk.write_aaa_texture(ds_p1, BIND_TSR4_HIST_TEX, 0, self.samp_linear_clamp, self.tsr4_hist_b.view)
        self.vk.write_aaa_texture(ds_p1, BIND_TSR4_LOCK_TEX, 0, self.samp_linear_clamp, self.tsr4_lock_b.view)
        self.vk.write_aaa_storage_image(ds_p1, BIND_TSR4_OUT_IMG, self.tsr4_hist_a.view, LAYOUT_GENERAL)
        self.vk.write_aaa_storage_image(ds_p1, BIND_TSR4_LOCK_IMG, self.tsr4_lock_a.view, LAYOUT_GENERAL)
        return True

    def _ensure_froxel_pipelines(mut self):
        if self.pipe_froxel_inject == 0:
            self.pipe_froxel_inject = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, froxel_inject_and_reproject_shader()
            )
        if self.pipe_froxel_prefix == 0:
            self.pipe_froxel_prefix = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, froxel_prefix_integrate_shader()
            )
        if self.pipe_froxel_march == 0:
            self.pipe_froxel_march = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, froxel_raymarch_integrate_shader()
            )

    def _ensure_particle_pipelines(mut self):
        if self.pipe_particle_clear == 0:
            self.pipe_particle_clear = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, gpu_particle_clear_tiles_shader()
            )
        if self.pipe_particle_sim == 0:
            self.pipe_particle_sim = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, gpu_particle_sim_and_bin_shader()
            )
        if self.pipe_particle_comp == 0:
            self.pipe_particle_comp = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, gpu_particle_tile_composite_shader()
            )
        if self.pipe_particle_ribbon_build == 0:
            self.pipe_particle_ribbon_build = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, gpu_vfx_ribbon_strip_build_shader()
            )
        if self.pipe_particle_mesh_sim == 0:
            self.pipe_particle_mesh_sim = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, gpu_vfx_mesh_instance_sim_shader()
            )
        if self.pipe_particle_flipbook == 0:
            self.pipe_particle_flipbook = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, gpu_particle_tile_sorted_flipbook_shader()
            )
        if self.pipe_particle_tile_depth_sort == 0:
            self.pipe_particle_tile_depth_sort = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, gpu_particle_tile_depth_radix_sort_shader()
            )
        if self.pipe_vfx_ribbon_indirect_gfx == 0 and self.vk.device != 0:
            self.pipe_vfx_ribbon_indirect_gfx = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                vfx_ribbon_indirect_vertex_shader(),
                vfx_ribbon_indirect_fragment_shader(),
                has_color=False,
                color_format=0,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=False,
                depth_compare=COMPARE_GREATER_OR_EQUAL,
                cull_mode=CULL_MODE_NONE,
                front_face=FRONT_FACE_CW,
            )
        if self.pipe_vfx_mesh_indirect_gfx == 0 and self.vk.device != 0:
            self.pipe_vfx_mesh_indirect_gfx = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                vfx_mesh_particle_indirect_vertex_shader(),
                vfx_mesh_particle_indirect_fragment_shader(),
                has_color=False,
                color_format=0,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=False,
                depth_compare=COMPARE_GREATER_OR_EQUAL,
                cull_mode=CULL_MODE_NONE,
                front_face=FRONT_FACE_CW,
            )
        if self.buf_vfx_mesh_indices.vk_buffer == 0 and self.vk.device != 0:
            # 24-index unit octahedron shard index buffer for `vk.draw_indexed_indirect` (`AAA_VFX_MESH_IND_WORD`)
            var oct_idx: List[UInt32] = [
                UInt32(2), UInt32(0), UInt32(4), UInt32(2), UInt32(4), UInt32(1),
                UInt32(2), UInt32(1), UInt32(5), UInt32(2), UInt32(5), UInt32(0),
                UInt32(3), UInt32(4), UInt32(0), UInt32(3), UInt32(1), UInt32(4),
                UInt32(3), UInt32(5), UInt32(1), UInt32(3), UInt32(0), UInt32(5),
            ]
            var ibuf = self.vk.create_buffer_bda(24 * 4, extra_usage=BUFFER_USAGE_INDEX, host_visible=True)
            if ibuf.cpu_address != 0:
                _ = external_call["memcpy", Int](ibuf.cpu_address, Int(oct_idx.unsafe_ptr()), 24 * 4)
            _ = len(oct_idx)
            self.buf_vfx_mesh_indices = ibuf^

    def _ensure_wrc_probe_pipeline(mut self) -> Int:
        if self.pipe_sota_gi_wrc == 0 and self.vk.device != 0 and self.vk.has_ray_query:
            self.pipe_sota_gi_wrc = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, sota_gi_probe_update_shader()
            )
        return self.pipe_sota_gi_wrc

    def _ensure_sdf_gi_cone_pipeline(mut self) -> Int:
        if self.pipe_sdf_gi_cone == 0 and self.vk.device != 0:
            self.pipe_sdf_gi_cone = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, sdf_gi_volume_cone_ao_gi_shader()
            )
        return self.pipe_sdf_gi_cone

    def _ensure_water_refract_pipeline(mut self) -> Int:
        if self.pipe_water_refract == 0:
            self.pipe_water_refract = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_water_refract_shader(self.vk.has_ray_query)
            )
        return self.pipe_water_refract

    def _ensure_npr_cel_pipeline(mut self) -> Int:
        if self.pipe_npr_cel_shade == 0:
            self.pipe_npr_cel_shade = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_npr_cel_shade_shader()
            )
        return self.pipe_npr_cel_shade

    def _ensure_npr_post_fx_pipeline(mut self) -> Int:
        if self.pipe_npr_post_fx == 0:
            self.pipe_npr_post_fx = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_npr_post_fx_shader()
            )
        return self.pipe_npr_post_fx

    def _ensure_lut3d_pipeline(mut self) -> Int:
        if self.pipe_lut3d_grade == 0:
            self.pipe_lut3d_grade = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_lut3d_grade_shader()
            )
        return self.pipe_lut3d_grade

    def _ensure_stylized_lookdev_pipelines(mut self):
        if self.stylized_lookdev.has_flag(STYLIZED_FX_KUWAHARA) and self.pipe_stylized_kuwahara == 0:
            self.pipe_stylized_kuwahara = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, stylized_kuwahara_painterly_shader()
            )
        if self.stylized_lookdev.has_flag(STYLIZED_FX_CREASE_INK) and self.pipe_stylized_crease_ink == 0:
            self.pipe_stylized_crease_ink = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, stylized_crease_ink_shader()
            )
        if (
            (self.stylized_lookdev.has_flag(STYLIZED_FX_CROSS_HATCH) or self.stylized_lookdev.has_flag(STYLIZED_FX_HALFTONE))
            and self.pipe_stylized_hatch_halftone == 0
        ):
            self.pipe_stylized_hatch_halftone = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, stylized_hatch_halftone_shader()
            )
        if (
            (
                self.stylized_lookdev.has_flag(STYLIZED_FX_OBJECT_ANCHORED_HATCH)
                or self.stylized_lookdev.has_flag(STYLIZED_FX_CHROMATIC_SHADOW)
            )
            and self.pipe_stylized_object_hatch == 0
        ):
            self.pipe_stylized_object_hatch = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, stylized_object_anchored_hatch_shader()
            )

    def _build_buffer_layouts(mut self, max_pix: Int, include_bet_f: Bool, include_pt: Bool = False) -> Bool:
        """Build and bounds-check centralized `GpuBufferLayout` maps for `buf_post_scratch` and `buf_history`."""
        var ps = GpuBufferLayout("buf_post_scratch")
        var hi = GpuBufferLayout("buf_history")
        try:
            _ = ps.reserve_fixed("exposure_hist", 0, AAA_POST_BLOOM_BASE)
            _ = ps.reserve_fixed("hdr_ping_pong", AAA_POST_BLOOM_BASE, max_pix * 8)
            _ = ps.reserve_fixed("bloom_mips", AAA_POST_BLOOM_BASE + max_pix * 8, max_pix * 2)
            _ = ps.reserve_fixed(
                "ui_prims",
                AAA_POST_UI_PRIMS_BASE_OFFSET + max_pix * 10,
                FRAMES_IN_FLIGHT * AAA_UI_PRIM_REGION_WORDS,
            )
            if len(self.frame_translucent_tris) > 0:
                self.layout_kbuf_oit = ps.reserve("kbuf_oit", max_pix * KBUF_PIXEL_WORDS)
            else:
                self.layout_kbuf_oit = 0
            ps.assert_no_overlaps()

            var core_hist = rt_shadow_raw_offset(max_pix) + rt_shadow_total_words(max_pix) + raster_fallback_history_words(max_pix)
            _ = hi.reserve_fixed("core_history", 0, core_hist)
            self.layout_svgf_atrous_scratch = hi.reserve("svgf_atrous_scratch", max_pix * 8)
            self.layout_sota_gi_lowres = hi.reserve("sota_gi_lowres", max(4096, ((max_pix + 3) // 4 + 16384) * 8))
            var img_fx_words = 3 * max_pix if len(self.image_effects) > 0 else 0
            if img_fx_words > 0:
                _ = hi.reserve("image_effects_history", img_fx_words)

            if include_bet_f:
                self.layout_restir_di_ping = hi.reserve("restir_di_ping", max_pix * RESTIR_RESERVOIR_WORDS)
                self.layout_restir_di_pong = hi.reserve("restir_di_pong", max_pix * RESTIR_RESERVOIR_WORDS)
                self.layout_restir_gi_ping = hi.reserve("restir_gi_ping", max_pix * RESTIR_GI_RESERVOIR_WORDS)
                self.layout_restir_gi_pong = hi.reserve("restir_gi_pong", max_pix * RESTIR_GI_RESERVOIR_WORDS)
                var cs_dim = max(8, self.cloud_shadow_dim)
                self.layout_cloud_shadow_off = hi.reserve("cloud_shadow_map", cs_dim * cs_dim)
                var fn_eff = max(16, self.fft_ocean_n)
                var fn2 = fn_eff * fn_eff
                self.layout_fft_c0_h0 = hi.reserve("fft_c0_h0", fn2 * 4)
                self.layout_fft_c1_h0 = hi.reserve("fft_c1_h0", fn2 * 4)
                self.layout_fft_tmp_a = hi.reserve("fft_tmp_a", fn2 * 2)
                self.layout_fft_tmp_b = hi.reserve("fft_tmp_b", fn2 * 2)
                self.layout_fft_h_out = hi.reserve("fft_h_out", fn2 * 2)
                self.layout_fft_dx_out = hi.reserve("fft_dx_out", fn2 * 2)
                self.layout_fft_dz_out = hi.reserve("fft_dz_out", fn2 * 2)
                self.layout_fft_c0_surf = hi.reserve("fft_c0_surface", fn2 * 4)
                self.layout_fft_c1_surf = hi.reserve("fft_c1_surface", fn2 * 4)
                var s_cap = max(64, max(self.surfel_2dgs_max_count, self.surfel_2dgs_count))
                var s_keys = s_cap * SURFEL_TILE_MAX_KEYS_MULT
                var s_blk = surfel_2dgs_num_radix_blocks(s_keys)
                self.layout_2dgs_surfels = hi.reserve("2dgs_surfels", s_cap * SURFEL_GPU_WORDS)
                self.layout_2dgs_keys_a = hi.reserve("2dgs_keys_a", s_keys)
                self.layout_2dgs_vals_a = hi.reserve("2dgs_vals_a", s_keys)
                self.layout_2dgs_keys_b = hi.reserve("2dgs_keys_b", s_keys)
                self.layout_2dgs_vals_b = hi.reserve("2dgs_vals_b", s_keys)
                self.layout_2dgs_meta = hi.reserve("2dgs_meta", SURFEL_META_WORDS)
                self.layout_2dgs_bhist = hi.reserve("2dgs_bhist", s_blk * SURFEL_RADIX_BUCKETS)
                self.layout_2dgs_boff = hi.reserve("2dgs_boff", s_blk * SURFEL_RADIX_BUCKETS)
                self.layout_2dgs_bsums = hi.reserve("2dgs_bsums", surfel_2dgs_blelloch_sums_words(s_blk))
                self.layout_2dgs_ranges = hi.reserve("2dgs_ranges", SURFEL_TILE_MAX_TILES * 2)
                var c_dim = max(16, self.caustics_cfg.map_dim)
                self.layout_caustics_a = hi.reserve("caustics_map_a", c_dim * c_dim * 4)
                self.layout_caustics_b = hi.reserve("caustics_map_b", c_dim * c_dim * 4)
                var w_dim = max(16, self.weather_surface_cfg.clipmap_dim)
                self.layout_weather_a = hi.reserve("weather_clip_a", w_dim * w_dim * 4)
                self.layout_weather_b = hi.reserve("weather_clip_b", w_dim * w_dim * 4)
            else:
                self.layout_restir_di_ping = 0
                self.layout_restir_di_pong = 0
                self.layout_restir_gi_ping = 0
                self.layout_restir_gi_pong = 0
                self.layout_cloud_shadow_off = 0
                self.layout_fft_c0_h0 = 0
                self.layout_fft_c1_h0 = 0
                self.layout_fft_tmp_a = 0
                self.layout_fft_tmp_b = 0
                self.layout_fft_h_out = 0
                self.layout_fft_dx_out = 0
                self.layout_fft_dz_out = 0
                self.layout_fft_c0_surf = 0
                self.layout_fft_c1_surf = 0
                self.layout_2dgs_surfels = 0
                self.layout_2dgs_keys_a = 0
                self.layout_2dgs_vals_a = 0
                self.layout_2dgs_keys_b = 0
                self.layout_2dgs_vals_b = 0
                self.layout_2dgs_meta = 0
                self.layout_2dgs_bhist = 0
                self.layout_2dgs_boff = 0
                self.layout_2dgs_bsums = 0
                self.layout_2dgs_ranges = 0
                self.layout_caustics_a = 0
                self.layout_caustics_b = 0
                self.layout_weather_a = 0
                self.layout_weather_b = 0
            if include_pt or self.enable_path_tracer:
                self.layout_pathtrace_accum = hi.reserve("pathtrace_accum_welford", max_pix * AAA_PT_ACCUM_WORDS)
                self.layout_pathtrace_guides = hi.reserve("pathtrace_guides", max_pix * 6)
                self.layout_pt_env_alias = hi.reserve("pt_env_alias_64x32", PT_ENV_ALIAS_WORDS)
            else:
                self.layout_pathtrace_accum = 0
                self.layout_pathtrace_guides = 0
                self.layout_pt_env_alias = 0
            self.layout_shallow_water = hi.reserve(
                "shallow_water_grid", AAA_SHALLOW_WATER_MAX_DIM * AAA_SHALLOW_WATER_MAX_DIM * 2
            )
            if self.sdf_gi_vol_enabled and len(self.sdf_gi_vol_words) > 0:
                self.layout_sdf_gi_vol = hi.reserve("sdf_gi_volume_flsd", len(self.sdf_gi_vol_words))
            else:
                self.layout_sdf_gi_vol = -1
            # Flint v7 live GPU SotaAtmosphere LUTs/Clouds/IBL region + SotaMlDenoiser scratch region
            self.layout_sota_atmo = hi.reserve(
                "sota_atmo", sota_atmo_region_words(max_pix, self.env_cube_dim, self.env_mip_levels)
            )
            _ = self.sota_atmo.configure_region(
                self.layout_sota_atmo, max_pix, self.env_cube_dim, self.env_mip_levels
            )
            if include_pt or self.enable_path_tracer or self.sota_ml.enabled:
                self.layout_sota_ml = hi.reserve("sota_ml_denoise", SotaMlDenoiser.scratch_words(max_pix))
                self.sota_ml.scratch_base = self.layout_sota_ml
                self.sota_ml.scratch_max_pix = max_pix
            else:
                self.layout_sota_ml = 0
                self.sota_ml.scratch_base = -1
                self.sota_ml.scratch_max_pix = 0
            hi.assert_no_overlaps()
        except:
            return False
        self.post_scratch_layout = ps^
        self.history_layout = hi^
        return True

    def _ensure_bet_f_history_capacity(mut self, max_pix: Int) -> Bool:
        """Ensure `buf_history` fits all bounds-checked Bet F regions (ReSTIR DI/GI, CloudShadowMap, FFT Ocean)."""
        if not self._build_buffer_layouts(max_pix, True, self.enable_path_tracer):
            return False
        var need_bytes = self.history_layout.total_bytes()
        if self.buf_history.size < need_bytes:
            if not self._grow_storage_buffer(need_bytes, BIND_AAA_HISTORY, 0, False, True):
                return False
            self.fft_ocean_h0_uploaded = False
            for s_i in range(len(self.nrc_desc_sets)):
                self.vk.write_descriptor(self.nrc_desc_sets[s_i], BIND_AAA_HISTORY, self.buf_history)
        return self.buf_history.size >= need_bytes and self.buf_post_scratch.size >= self.post_scratch_layout.total_bytes()

    def _ensure_pathtrace_resources(mut self, max_pix: Int) -> Bool:
        """Lazily compiles `pipe_pathtrace` and ensures `buf_history` accommodates `pathtrace_accum_rgba32f`."""
        if not self.active or self.vk.device == 0:
            return False
        if self.pipe_pathtrace == 0:
            self.pipe_pathtrace = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_pathtrace_shader(self.vk.has_ray_query)
            )
        if self.pipe_pathtrace == 0:
            return False
        var need_bet_f = (
            self.enable_restir_di
            or self.enable_restir_gi
            or self.enable_neural_nrc
            or self.cloud_shadow_strength > Float32(0.001)
            or self.enable_fft_ocean
            or self.enable_2dgs_surfels
            or self.enable_rt_caustics
            or self.enable_weather_surface
        )
        if self.layout_pathtrace_accum == 0 or not self._build_buffer_layouts(max_pix, need_bet_f, True):
            if not self._build_buffer_layouts(max_pix, need_bet_f, True):
                return False
        var need_bytes = self.history_layout.total_bytes()
        if self.buf_history.size < need_bytes:
            if not self._grow_storage_buffer(need_bytes, BIND_AAA_HISTORY, 0, False, True):
                return False
            self.fft_ocean_h0_uploaded = False
            self.pt_sample_index = 0
            self.pt_accum_state_hash = UInt64(0)
            for s_i in range(len(self.nrc_desc_sets)):
                self.vk.write_descriptor(self.nrc_desc_sets[s_i], BIND_AAA_HISTORY, self.buf_history)
        return self.layout_pathtrace_accum > 0 and self.buf_history.size >= need_bytes

    def _ensure_restir_di_pipelines(mut self):
        if self.pipe_restir_di_init == 0:
            self.pipe_restir_di_init = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, restir_di_initial_ris_shader(self.vk.has_ray_query)
            )
        if self.pipe_restir_di_temporal == 0:
            self.pipe_restir_di_temporal = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, restir_di_temporal_reuse_shader()
            )
        if self.pipe_restir_di_spatial == 0:
            self.pipe_restir_di_spatial = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, restir_di_spatial_reuse_shader()
            )

    def _destroy_nrc_shared_buffers(mut self):
        if self.nrc_queries_buf:
            self.nrc_queries_buf.value().destroy_vulkan(self.vk)
            self.nrc_queries_buf = None
        if self.nrc_train_buf:
            self.nrc_train_buf.value().destroy_vulkan(self.vk)
            self.nrc_train_buf = None
        if self.nrc_radiance_buf:
            self.nrc_radiance_buf.value().destroy_vulkan(self.vk)
            self.nrc_radiance_buf = None
        self.nrc_allocated_pix = 0

    def _sync_nrc_desc_set(mut self, slot: Int):
        if slot < 0 or slot >= len(self.nrc_desc_sets):
            return
        var ds = self.nrc_desc_sets[slot]
        self.vk.write_descriptor(ds, BIND_AAA_GLOBALS, self.ring_globals[slot])
        self.vk.write_descriptor(ds, BIND_AAA_HDR_OUT, self.buf_hdr_out)
        self.vk.write_descriptor(ds, BIND_AAA_HISTORY, self.buf_history)
        self.vk.write_descriptor(ds, BIND_AAA_SURFCACHE, self.ring_surfcache[slot])
        if self.nrc_queries_buf:
            ref qb = self.nrc_queries_buf.value()
            self.vk.write_descriptor(ds, BIND_AAA_NRC_QUERIES, qb.vk_buffer)
        if self.nrc_train_buf:
            ref tb = self.nrc_train_buf.value()
            self.vk.write_descriptor(ds, BIND_AAA_NRC_TRAIN, tb.vk_buffer)
        if self.nrc_radiance_buf:
            ref rb = self.nrc_radiance_buf.value()
            self.vk.write_descriptor(ds, BIND_AAA_NRC_RADIANCE, rb.vk_buffer)
        if self.vk.has_ray_query and slot < len(self.ring_tlas) and self.ring_tlas[slot].handle != 0:
            self.vk.write_aaa_tlas(ds, BIND_AAA_TLAS, self.ring_tlas[slot].handle)

    def _ensure_restir_gi_nrc_resources(mut self, max_pix: Int, need_max_nrc: Bool) -> Bool:
        """Lazily allocate ReSTIR GI/NRC pipelines, `nrc_desc_sets`, dedicated OPAQUE_FD `SharedGpuBuffer`s & `SharedGpuTimeline`."""
        if not self.active or self.vk.device == 0:
            return False
        if self.pipe_restir_gi_sample == 0:
            self.pipe_restir_gi_sample = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, restir_gi_sample_and_nrc_export_shader(self.vk.has_ray_query)
            )
        if self.pipe_restir_gi_merge == 0:
            self.pipe_restir_gi_merge = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, restir_gi_spatiotemporal_nrc_merge_shader(self.vk.has_ray_query)
            )
        if self.pipe_restir_gi_sample == 0 or self.pipe_restir_gi_merge == 0:
            return False

        if len(self.nrc_desc_sets) < FRAMES_IN_FLIGHT:
            var total_storage_imgs = 1 + AAA_HIZ_MAX_MIPS
            var ps = self.vk.allocate_aaa_descriptor_sets(
                self.dsl,
                FRAMES_IN_FLIGHT,
                AAA_STORAGE_COUNT,
                AAA_SINGLE_SAMPLERS,
                AAA_MAX_BINDLESS,
                self.vk.has_ray_query,
                storage_image_count=total_storage_imgs,
            )
            self.nrc_desc_pool = ps[0]
            self.nrc_desc_sets = ps[1].copy()
            if len(self.nrc_desc_sets) < FRAMES_IN_FLIGHT:
                return False

        if need_max_nrc:
            try:
                if not self.nrc_max_ctx:
                    var ctx = DeviceContext()
                    ctx.synchronize()
                    self.nrc_max_ctx = ctx
                var ctx_ref = self.nrc_max_ctx.value()
                if self.nrc_allocated_pix < max_pix or not self.nrc_queries_buf or not self.nrc_train_buf or not self.nrc_radiance_buf:
                    self._wait_all_in_flight()
                    self._destroy_nrc_shared_buffers()
                    var n_train_cap = (max_pix + 49) // 50 + 2
                    var q_buf = SharedGpuBuffer.from_vulkan(
                        self.vk, max_pix * NRC_EXPORT_QUERY_WORDS, shared_ctx=ctx_ref
                    )
                    var tr_buf = SharedGpuBuffer.from_vulkan(
                        self.vk, n_train_cap * NRC_EXPORT_SUFFIX_WORDS, shared_ctx=ctx_ref
                    )
                    var rad_buf = SharedGpuBuffer.from_vulkan(
                        self.vk, max_pix * 3, shared_ctx=ctx_ref
                    )
                    if not q_buf.has_vk_buffer or not tr_buf.has_vk_buffer or not rad_buf.has_vk_buffer:
                        q_buf.destroy_vulkan(self.vk)
                        tr_buf.destroy_vulkan(self.vk)
                        rad_buf.destroy_vulkan(self.vk)
                        return False
                    self.nrc_queries_buf = q_buf^
                    self.nrc_train_buf = tr_buf^
                    self.nrc_radiance_buf = rad_buf^
                    self.nrc_allocated_pix = max_pix
                if not self.nrc_timeline:
                    var tl = SharedGpuTimeline.from_vulkan(self.vk, initial_value=0, shared_ctx=ctx_ref)
                    if tl.vk_semaphore == 0:
                        return False
                    self.nrc_timeline = tl^
                if not self.nrc_cache:
                    var nrc = NeuralRadianceCache(
                        hash_size=2048,
                        bbox_min=Vec3(-64.0, -16.0, -64.0),
                        bbox_max=Vec3(64.0, 48.0, 64.0),
                        base_res=Float32(4.0),
                        max_res=Float32(256.0),
                        ema_decay=Float32(0.90),
                    )
                    nrc.attach_gpu_context(ctx_ref)
                    self.nrc_cache = nrc^
            except:
                return False

        for s_i in range(FRAMES_IN_FLIGHT):
            self._sync_nrc_desc_set(s_i)
        return True

    def _ensure_cloud_shadow_pipeline(mut self) -> Int:
        if self.pipe_cloud_shadow == 0:
            self.pipe_cloud_shadow = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, sota_cloud_shadow_map_compute_shader()
            )
        return self.pipe_cloud_shadow

    def _ensure_fft_ocean_pipelines(mut self) -> Bool:
        if self.pipe_ocean_fft_spec == 0:
            self.pipe_ocean_fft_spec = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, ocean_fft_spectrum_time_shader()
            )
        if self.pipe_ocean_fft_butterfly == 0:
            self.pipe_ocean_fft_butterfly = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, ocean_fft_butterfly_1d_shader()
            )
        if self.pipe_ocean_fft_pack == 0:
            self.pipe_ocean_fft_pack = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, ocean_fft_pack_surface_shader()
            )
        return self.pipe_ocean_fft_spec != 0 and self.pipe_ocean_fft_butterfly != 0 and self.pipe_ocean_fft_pack != 0

    def _upload_fft_ocean_h0(mut self, cmd_slot: Int, cur_slot: Int):
        """Stage and copy Cascade 0 & Cascade 1 Phillips/JONSWAP initial spectra `h0` into `buf_history`."""
        var n_eff = max(16, self.fft_ocean_n)
        var ocean = MultiCascadeFftOcean(self.fft_ocean_cfg, grid_n=n_eff)
        var tot = n_eff * n_eff
        var c0_words = List[Float32](capacity=tot * 4)
        var c1_words = List[Float32](capacity=tot * 4)
        for i in range(tot):
            c0_words.append(ocean.cascade0.h0_re[i])
            c0_words.append(ocean.cascade0.h0_im[i])
            c0_words.append(ocean.cascade0.omega[i])
            c0_words.append(Float32(0.0))
            c1_words.append(ocean.cascade1.h0_re[i])
            c1_words.append(ocean.cascade1.h0_im[i])
            c1_words.append(ocean.cascade1.omega[i])
            c1_words.append(Float32(0.0))
        var sl0 = self.staging_ring.stage_bytes(self.vk, cur_slot, Int(c0_words.unsafe_ptr()), len(c0_words) * 4)
        var sl1 = self.staging_ring.stage_bytes(self.vk, cur_slot, Int(c1_words.unsafe_ptr()), len(c1_words) * 4)
        _ = len(c0_words)
        _ = len(c1_words)
        if sl0.size > 0 and sl1.size > 0:
            self.staging_ring.record_copy(self.vk, cmd_slot, cur_slot, sl0, self.buf_history, self.layout_fft_c0_h0 * 4)
            self.staging_ring.record_copy(self.vk, cmd_slot, cur_slot, sl1, self.buf_history, self.layout_fft_c1_h0 * 4)
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ)
            )
            self.fft_ocean_h0_uploaded = True

    def _record_fft_ocean_cascade(
        mut self,
        cmd_slot: Int,
        n_eff: Int,
        h0_off: Int,
        dst_surf_off: Int,
        patch_len: Float32,
        choppiness: Float32,
        foam_thresh: Float32,
        time_s: Float32,
    ):
        """Run 3 Stockham 2D IFFTs (`H`, `Dx`, `Dz`) and pack `(height, dHdx, dHdz, jacobian_foam)` into `buf_history`."""
        var gx = (n_eff + 7) // 8
        var gy = (n_eff + 7) // 8
        var dst_channels = [self.layout_fft_h_out, self.layout_fft_dx_out, self.layout_fft_dz_out]
        var stages = 0
        var tmp_n = n_eff
        while tmp_n > 1:
            stages += 1
            tmp_n >>= 1

        for mode_i in range(3):
            # 1. Time-advance spectrum into `layout_fft_tmp_a`
            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = UInt32(n_eff)
            self.push_scratch[1] = UInt32(h0_off)
            self.push_scratch[2] = UInt32(self.layout_fft_tmp_a)
            self.push_scratch[3] = bitcast[DType.uint32](time_s)
            self.push_scratch[4] = bitcast[DType.uint32](patch_len)
            self.push_scratch[5] = UInt32(mode_i)
            self.vk.dispatch_aaa(cmd_slot, self.pipe_ocean_fft_spec, self.pipe_layout, self.desc_set, self.push_scratch, gx, gy)
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
            )

            # 2. Horizontal + Vertical Stockham Radix-2 IFFT ping-pong
            var cur_src = self.layout_fft_tmp_a
            var cur_dst = self.layout_fft_tmp_b
            for axis_v in range(2):
                var stride = 1
                for st_i in range(stages):
                    var is_very_last = (axis_v == 1) and (st_i == stages - 1)
                    var write_off = dst_channels[mode_i] if is_very_last else cur_dst
                    zero_push_scratch(self.push_scratch)
                    self.push_scratch[0] = UInt32(n_eff)
                    self.push_scratch[1] = UInt32(cur_src)
                    self.push_scratch[2] = UInt32(write_off)
                    self.push_scratch[3] = UInt32(stride)
                    self.push_scratch[4] = UInt32(axis_v)
                    self.vk.dispatch_aaa(
                        cmd_slot, self.pipe_ocean_fft_butterfly, self.pipe_layout, self.desc_set, self.push_scratch, gx, gy
                    )
                    self.vk.memory_barrier2(
                        cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
                    )
                    var sw_t = cur_src
                    cur_src = cur_dst
                    cur_dst = sw_t
                    stride <<= 1

        # 3. Pack spatial `(height, slope_x, slope_z, jacobian_foam)`
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(n_eff)
        self.push_scratch[1] = UInt32(self.layout_fft_h_out)
        self.push_scratch[2] = UInt32(self.layout_fft_dx_out)
        self.push_scratch[3] = UInt32(self.layout_fft_dz_out)
        self.push_scratch[4] = UInt32(dst_surf_off)
        self.push_scratch[5] = bitcast[DType.uint32](patch_len)
        self.push_scratch[6] = bitcast[DType.uint32](choppiness)
        self.push_scratch[7] = bitcast[DType.uint32](foam_thresh)
        self.vk.dispatch_aaa(cmd_slot, self.pipe_ocean_fft_pack, self.pipe_layout, self.desc_set, self.push_scratch, gx, gy)
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )

    def set_2dgs_surfels(mut self, surfels: List[SurfelGpu]):
        """Upload a host list of relightable 2DGS surfels for opt-in GPU radix-sorted VisBuffer rendering."""
        self.surfel_2dgs_flat = pack_surfels_flat(surfels)
        self.surfel_2dgs_count = len(surfels)
        if self.surfel_2dgs_count > self.surfel_2dgs_max_count:
            self.surfel_2dgs_max_count = self.surfel_2dgs_count
        self.surfel_2dgs_ext_vk_buf = 0
        self.surfel_2dgs_ext_count = 0
        self.surfel_2dgs_dirty = True

    def bind_2dgs_shared_buffer(mut self, ref buf: SharedGpuBuffer, count: Int):
        """Bind a zero-copy `SharedGpuBuffer` (`OPAQUE_FD`) containing packed `SurfelGpu` records."""
        if buf.vk_buffer.vk_buffer != 0 and count > 0:
            self.surfel_2dgs_ext_vk_buf = buf.vk_buffer.vk_buffer
            self.surfel_2dgs_ext_count = count
            self.surfel_2dgs_count = count
            if count > self.surfel_2dgs_max_count:
                self.surfel_2dgs_max_count = count
            self.surfel_2dgs_dirty = False
        else:
            self.surfel_2dgs_ext_vk_buf = 0
            self.surfel_2dgs_ext_count = 0

    def _ensure_2dgs_pipelines(mut self) -> Bool:
        if self.pipe_2dgs_project == 0:
            self.pipe_2dgs_project = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, surfel_2dgs_project_shader()
            )
        if self.pipe_2dgs_radix_hist == 0:
            self.pipe_2dgs_radix_hist = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, surfel_2dgs_radix_hist_shader()
            )
        if self.pipe_2dgs_blelloch_scan == 0:
            self.pipe_2dgs_blelloch_scan = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout,
                blelloch_block_scan_shader(
                    bind_in=BIND_AAA_HISTORY,
                    bind_out=BIND_AAA_HISTORY,
                    bind_sums=BIND_AAA_HISTORY,
                    push_words=AAA_PUSH_WORDS,
                ),
            )
        if self.pipe_2dgs_blelloch_add == 0:
            self.pipe_2dgs_blelloch_add = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout,
                blelloch_block_add_shader(
                    bind_data=BIND_AAA_HISTORY,
                    bind_sums=BIND_AAA_HISTORY,
                    push_words=AAA_PUSH_WORDS,
                ),
            )
        if self.pipe_2dgs_radix_scatter == 0:
            self.pipe_2dgs_radix_scatter = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, surfel_2dgs_radix_scatter_shader()
            )
        if self.pipe_2dgs_tile_ranges == 0:
            self.pipe_2dgs_tile_ranges = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, surfel_2dgs_tile_ranges_shader()
            )
        if self.pipe_2dgs_raster == 0:
            self.pipe_2dgs_raster = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, surfel_2dgs_raster_shader()
            )
        return (
            self.pipe_2dgs_project != 0
            and self.pipe_2dgs_radix_hist != 0
            and self.pipe_2dgs_blelloch_scan != 0
            and self.pipe_2dgs_blelloch_add != 0
            and self.pipe_2dgs_radix_scatter != 0
            and self.pipe_2dgs_tile_ranges != 0
            and self.pipe_2dgs_raster != 0
        )

    def _ensure_caustics_rt_pipelines(mut self) -> Bool:
        if self.pipe_caustics_splat == 0:
            self.pipe_caustics_splat = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, caustics_photon_splat_shader(self.vk.has_ray_query)
            )
        if self.pipe_caustics_blur == 0:
            self.pipe_caustics_blur = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, caustics_blur_shader()
            )
        if self.pipe_caustics_composite == 0:
            self.pipe_caustics_composite = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, caustics_composite_shader()
            )
        return (
            self.pipe_caustics_splat != 0
            and self.pipe_caustics_blur != 0
            and self.pipe_caustics_composite != 0
        )

    def _ensure_weather_surface_pipelines(mut self) -> Bool:
        if self.pipe_weather_sim == 0:
            self.pipe_weather_sim = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, weather_surface_sim_shader()
            )
        if self.pipe_weather_apply == 0:
            self.pipe_weather_apply = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, weather_surface_apply_shader()
            )
        return self.pipe_weather_sim != 0 and self.pipe_weather_apply != 0

    def _record_2dgs_surfels_pass(mut self, cmd_slot: Int, cur_slot: Int):
        """Run GPU frustum cull + stable 4-pass subgroup radix sort + depth-interleaved 2DGS VisBuffer raster."""
        var n_sf = self.surfel_2dgs_count
        if n_sf <= 0:
            return
        if self.surfel_2dgs_ext_vk_buf != 0 and self.surfel_2dgs_ext_count > 0:
            var ext_buf = GpuBuffer()
            ext_buf.vk_buffer = self.surfel_2dgs_ext_vk_buf
            ext_buf.size = self.surfel_2dgs_ext_count * SURFEL_GPU_WORDS * 4
            self.vk.copy_buffer(
                cmd_slot, ext_buf, 0, self.buf_history, self.layout_2dgs_surfels * 4, ext_buf.size
            )
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ)
            )
        elif self.surfel_2dgs_dirty and len(self.surfel_2dgs_flat) >= n_sf * SURFEL_GPU_WORDS:
            var byte_len = n_sf * SURFEL_GPU_WORDS * 4
            var sl = self.staging_ring.stage_bytes(self.vk, cur_slot, Int(self.surfel_2dgs_flat.unsafe_ptr()), byte_len)
            _ = len(self.surfel_2dgs_flat)
            if sl.size > 0:
                self.staging_ring.record_copy(self.vk, cmd_slot, cur_slot, sl, self.buf_history, self.layout_2dgs_surfels * 4)
                self.vk.memory_barrier2(
                    cmd_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ)
                )
                self.surfel_2dgs_dirty = False

        # 1. Clear 2DGS meta counters (`vis_count = 0`)
        self.vk.fill_buffer(cmd_slot, self.buf_history, self.layout_2dgs_meta * 4, SURFEL_META_WORDS * 4, 0)
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )

        # 2. Project, frustum-cull & expand surfels -> 16x16 screen-tile `(tile_id << 16 | depth16)` keys
        var n_blk = surfel_2dgs_num_radix_blocks(n_sf)
        var s_cap = max(64, max(self.surfel_2dgs_max_count, self.surfel_2dgs_count))
        var max_keys = s_cap * SURFEL_TILE_MAX_KEYS_MULT
        var n_kblk = surfel_2dgs_num_radix_blocks(max_keys)
        var tiles_x = (self.render_w + 15) // 16
        var tiles_y = (self.render_h + 15) // 16
        var num_tiles = min(SURFEL_TILE_MAX_TILES, max(1, tiles_x * tiles_y))
        var use_tiled_2dgs = self.layout_2dgs_ranges > 0 and self.pipe_2dgs_tile_ranges != 0 and tiles_x * tiles_y <= SURFEL_TILE_MAX_TILES

        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(n_sf)
        self.push_scratch[1] = UInt32(self.layout_2dgs_surfels)
        self.push_scratch[2] = UInt32(self.layout_2dgs_keys_a)
        self.push_scratch[3] = UInt32(self.layout_2dgs_vals_a)
        self.push_scratch[4] = UInt32(self.layout_2dgs_meta)
        if use_tiled_2dgs:
            self.push_scratch[5] = UInt32(self.render_w)
            self.push_scratch[6] = UInt32(self.render_h)
            self.push_scratch[7] = UInt32(tiles_x)
            self.push_scratch[8] = UInt32(max_keys)
        self.vk.dispatch_aaa(cmd_slot, self.pipe_2dgs_project, self.pipe_layout, self.desc_set, self.push_scratch, n_blk, 1)
        self.vk.memory_barrier2(
            cmd_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE | PIPELINE_DRAW_INDIRECT,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_INDIRECT_READ),
        )

        # 3. Multi-block Blelloch-scanned 4-bit radix sort + `dispatch_indirect_aaa` tile-range extraction
        var num_radix_passes = 8 if use_tiled_2dgs else 4
        var sort_blocks = n_kblk if use_tiled_2dgs else n_blk
        var sort_max_keys = max_keys if use_tiled_2dgs else n_sf
        record_2dgs_blelloch_radix_sort(
            self.vk,
            cmd_slot,
            self.pipe_2dgs_radix_hist,
            self.pipe_2dgs_blelloch_scan,
            self.pipe_2dgs_blelloch_add,
            self.pipe_2dgs_radix_scatter,
            self.pipe_2dgs_tile_ranges,
            self.pipe_layout,
            self.desc_set,
            self.buf_history,
            self.layout_2dgs_keys_a,
            self.layout_2dgs_vals_a,
            self.layout_2dgs_keys_b,
            self.layout_2dgs_vals_b,
            self.layout_2dgs_meta,
            self.layout_2dgs_bhist,
            self.layout_2dgs_boff,
            self.layout_2dgs_bsums,
            self.layout_2dgs_ranges,
            num_radix_passes,
            sort_blocks,
            sort_max_keys,
            use_tiled_2dgs,
            num_tiles,
            self.push_scratch,
        )

        # 4. Depth-interleaved relightable 2DGS VisBuffer rasterizer into `buf_hdr_out`
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(self.render_w)
        self.push_scratch[1] = UInt32(self.render_h)
        self.push_scratch[2] = UInt32(self.layout_2dgs_surfels)
        self.push_scratch[3] = UInt32(self.layout_2dgs_vals_a)
        self.push_scratch[4] = UInt32(self.layout_2dgs_meta)
        if use_tiled_2dgs:
            self.push_scratch[5] = UInt32(tiles_x)
            self.push_scratch[6] = UInt32(self.layout_2dgs_ranges)
        self.vk.dispatch_aaa(
            cmd_slot, self.pipe_2dgs_raster, self.pipe_layout, self.desc_set, self.push_scratch,
            (self.render_w + 7) // 8, (self.render_h + 7) // 8,
        )
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )
        self.surfel_2dgs_frames_executed += 1

    def set_3dgs_splats(mut self, splats: List[GaussianSplat3D], max_sh_degree: Int = 3):
        """Upload a single 3D Gaussian Splat cloud for native GPU radix-sorted rendering."""
        self.gs3d_direct_mode = True
        self.gs3d_max_sh_degree = max(0, min(3, max_sh_degree))
        if self.gs3d_use_sh16:
            var flat16 = List[Float32](capacity=len(splats) * GS3D_SH16_GPU_WORDS)
            for si in range(len(splats)):
                var pw = pack_splat_sh16(splats[si], cloud_id=0)
                for k in range(GS3D_SH16_GPU_WORDS):
                    flat16.append(bitcast[DType.float32](pw[k]))
            self.gs3d_flat = flat16^
            self.gs3d_sh16_active = True
        else:
            self.gs3d_flat = pack_3dgs_splats_flat(splats, cloud_id=0)
            self.gs3d_sh16_active = False
        self.gs3d_keys_per_splat = 8
        self.gs3d_count = len(splats)
        self.gs3d_cloud_count = 1 if self.gs3d_count > 0 else 0
        self.enable_3dgs_splats = self.gs3d_count > 0
        self.gs3d_dirty = self.gs3d_count > 0
        self.gs3d_frame_draws.clear()
        if self.gs3d_count > 0:
            self.gs3d_frame_draws.append((0, Mat4(), self.gs3d_max_sh_degree))

    def set_3dgs_clouds_flat(mut self, flat_words: List[Float32], total_splats: Int, cloud_count: Int):
        """Sync packed multi-cloud 3DGS splat records (`GS3D_GPU_WORDS` or pre-packed `GS3D_SH16_GPU_WORDS`)
        from `ScalableRenderer`, automatically compressing to 144-byte `SH16` when `gs3d_use_sh16` is True."""
        self.gs3d_direct_mode = False
        var n_sp = max(0, total_splats)
        if self.gs3d_use_sh16 and n_sp > 0 and len(flat_words) >= n_sp * GS3D_GPU_WORDS:
            var flat16 = List[Float32](capacity=n_sp * GS3D_SH16_GPU_WORDS)
            for si in range(n_sp):
                var base = si * GS3D_GPU_WORDS
                flat16.append(flat_words[base + 0])
                flat16.append(flat_words[base + 1])
                flat16.append(flat_words[base + 2])
                flat16.append(flat_words[base + 3])
                flat16.append(bitcast[DType.float32](pack_sh_q16_pair(flat_words[base + 4], flat_words[base + 5])))
                flat16.append(bitcast[DType.float32](pack_sh_q16_pair(flat_words[base + 6], flat_words[base + 7])))
                flat16.append(flat_words[base + 8])
                flat16.append(flat_words[base + 9])
                flat16.append(flat_words[base + 10])
                flat16.append(flat_words[base + 11])
                flat16.append(flat_words[base + 12])
                flat16.append(flat_words[base + 13])
                flat16.append(flat_words[base + 14])
                for p in range(23):
                    var i0 = base + 15 + p * 2
                    var i1 = i0 + 1
                    var v0 = flat_words[i0] if (p * 2 < 45) else Float32(0.0)
                    var v1 = flat_words[i1] if (p * 2 + 1 < 45) else Float32(0.0)
                    flat16.append(bitcast[DType.float32](pack_sh_q16_pair(v0, v1)))
            self.gs3d_flat = flat16^
            self.gs3d_sh16_active = True
        elif self.gs3d_use_sh16 and n_sp > 0 and len(flat_words) >= n_sp * GS3D_SH16_GPU_WORDS:
            self.gs3d_flat = flat_words.copy()
            self.gs3d_sh16_active = True
        else:
            self.gs3d_flat = flat_words.copy()
            self.gs3d_sh16_active = False
        self.gs3d_count = n_sp
        self.gs3d_cloud_count = max(0, cloud_count)
        self.enable_3dgs_splats = self.gs3d_count > 0
        self.gs3d_dirty = self.gs3d_count > 0

    def draw_3dgs_cloud(mut self, cloud_id: Int, world_mat: Mat4, max_sh_degree: Int = 3):
        """Queue a registered 3DGS cloud with per-frame `Mat4` world transform."""
        if cloud_id < 0:
            return
        self.gs3d_frame_draws.append((cloud_id, world_mat.copy(), max(0, min(3, max_sh_degree))))

    def clear_3dgs_splats(mut self):
        """Clear active 3DGS clouds and per-frame draws."""
        self.enable_3dgs_splats = False
        self.gs3d_direct_mode = False
        self.gs3d_count = 0
        self.gs3d_cloud_count = 0
        self.gs3d_flat.clear()
        self.gs3d_frame_draws.clear()
        self.gs3d_dirty = False

    def _sync_3dgs_descriptors(mut self):
        if len(self.gs3d_desc_sets) < FRAMES_IN_FLIGHT:
            return
        for s in range(FRAMES_IN_FLIGHT):
            var ds = self.gs3d_desc_sets[s]
            if self.buf_3dgs_splats.size > 0:
                self.vk.write_descriptor(ds, BIND_3DGS_SPLATS, self.buf_3dgs_splats)
            if self.buf_3dgs_clouds.size > 0:
                self.vk.write_descriptor(ds, BIND_3DGS_CLOUDS, self.buf_3dgs_clouds)
            if self.buf_3dgs_proj.size > 0:
                self.vk.write_descriptor(ds, BIND_3DGS_PROJ, self.buf_3dgs_proj)
            if self.buf_3dgs_keys_a.size > 0:
                self.vk.write_descriptor(ds, BIND_3DGS_KEYS_A, self.buf_3dgs_keys_a)
            if self.buf_3dgs_vals_a.size > 0:
                self.vk.write_descriptor(ds, BIND_3DGS_VALS_A, self.buf_3dgs_vals_a)
            if self.buf_3dgs_keys_b.size > 0:
                self.vk.write_descriptor(ds, BIND_3DGS_KEYS_B, self.buf_3dgs_keys_b)
            if self.buf_3dgs_vals_b.size > 0:
                self.vk.write_descriptor(ds, BIND_3DGS_VALS_B, self.buf_3dgs_vals_b)
            if self.buf_3dgs_meta.size > 0:
                self.vk.write_descriptor(ds, BIND_3DGS_META, self.buf_3dgs_meta)
            if s < len(self.ring_globals) and self.ring_globals[s].size > 0:
                self.vk.write_descriptor(ds, BIND_3DGS_GLOBALS, self.ring_globals[s])
            if self.buf_hdr_out.size > 0:
                self.vk.write_descriptor(ds, BIND_3DGS_HDR_OUT, self.buf_hdr_out)

    def _ensure_3dgs_resources(mut self, min_splats: Int, min_clouds: Int) -> Bool:
        if not self.active or self.vk.device == 0:
            return False
        if self.gs3d_pipe_layout == 0:
            var gl = self.vk.create_aaa_layouts(
                GS3D_STORAGE_COUNT, 0, 0, False, AAA_PUSH_BYTES, storage_image_count=0
            )
            self.gs3d_dsl = gl[0]
            self.gs3d_pipe_layout = gl[1]
            if self.gs3d_dsl == 0 or self.gs3d_pipe_layout == 0:
                return False
            var ps = self.vk.allocate_aaa_descriptor_sets(
                self.gs3d_dsl, FRAMES_IN_FLIGHT, GS3D_STORAGE_COUNT, 0, 0, False, storage_image_count=0
            )
            self.gs3d_desc_pool = ps[0]
            self.gs3d_desc_sets = ps[1].copy()
            if len(self.gs3d_desc_sets) < FRAMES_IN_FLIGHT:
                return False
        if self.pipe_3dgs_project == 0:
            self.pipe_3dgs_project = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout, gs3d_project_shader()
            )
        if self.pipe_3dgs_radix_hist == 0:
            self.pipe_3dgs_radix_hist = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout, gs3d_radix_hist_shader()
            )
        if self.pipe_3dgs_radix_scan == 0:
            self.pipe_3dgs_radix_scan = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout, gs3d_radix_scan_shader()
            )
        if self.pipe_3dgs_radix_scatter == 0:
            self.pipe_3dgs_radix_scatter = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout, gs3d_radix_scatter_shader()
            )
        if self.pipe_3dgs_raster == 0:
            self.pipe_3dgs_raster = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout, gs3d_raster_shader()
            )
        if self.pipe_3dgs_tile_count == 0:
            self.pipe_3dgs_tile_count = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout, gs3d_tile_touch_count_shader()
            )
        if self.pipe_3dgs_tile_expand == 0:
            self.pipe_3dgs_tile_expand = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout, gs3d_tile_count_and_expand_shader()
            )
        if self.pipe_3dgs_tile_scan == 0:
            self.pipe_3dgs_tile_scan = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout,
                blelloch_block_scan_shader(
                    bind_in=BIND_3DGS_META,
                    bind_out=BIND_3DGS_META,
                    bind_sums=BIND_3DGS_META,
                    push_words=AAA_PUSH_WORDS,
                ),
            )
        if self.pipe_3dgs_tile_add == 0:
            self.pipe_3dgs_tile_add = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout,
                blelloch_block_add_shader(
                    bind_data=BIND_3DGS_META,
                    bind_sums=BIND_3DGS_META,
                    push_words=AAA_PUSH_WORDS,
                ),
            )
        if self.pipe_3dgs_tile_hist == 0:
            self.pipe_3dgs_tile_hist = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout,
                gs3d_indirect_radix_histogram_shader(
                    bind_keys=BIND_3DGS_KEYS_A,
                    bind_hist=BIND_3DGS_META,
                    push_words=AAA_PUSH_WORDS,
                    bind_keys_alt=BIND_3DGS_KEYS_B,
                    count_word=GS3D_META_EXPANDED_KEYS_WORD,
                ),
            )
        if self.pipe_3dgs_tile_scatter == 0:
            self.pipe_3dgs_tile_scatter = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout,
                gs3d_indirect_radix_scatter_shader(
                    bind_kin=BIND_3DGS_KEYS_A,
                    bind_vin=BIND_3DGS_VALS_A,
                    bind_off=BIND_3DGS_META,
                    bind_kout=BIND_3DGS_KEYS_B,
                    bind_vout=BIND_3DGS_VALS_B,
                    push_words=AAA_PUSH_WORDS,
                    count_word=GS3D_META_EXPANDED_KEYS_WORD,
                ),
            )
        if self.pipe_3dgs_tile_ranges == 0:
            self.pipe_3dgs_tile_ranges = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout,
                tile_range_extract_shader(
                    bind_keys=BIND_3DGS_KEYS_A,
                    bind_ranges=BIND_3DGS_META,
                    push_words=AAA_PUSH_WORDS,
                    count_word=GS3D_META_EXPANDED_KEYS_WORD,
                ),
            )
        if self.pipe_3dgs_tile_raster == 0:
            self.pipe_3dgs_tile_raster = self.vk.create_aaa_compute_pipeline(
                self.gs3d_pipe_layout, gs3d_tile_binned_raster_shader()
            )
        if (
            self.pipe_3dgs_project == 0
            or self.pipe_3dgs_radix_hist == 0
            or self.pipe_3dgs_radix_scan == 0
            or self.pipe_3dgs_radix_scatter == 0
            or self.pipe_3dgs_raster == 0
        ):
            return False

        var need_splats = max(GS3D_DEFAULT_MAX_COUNT, min_splats)
        var kps = max(4, min(16, self.gs3d_keys_per_splat))
        var need_keys = need_splats * kps
        if need_splats > self.gs3d_cap or need_keys > self.gs3d_keys_cap:
            self._wait_all_in_flight()
            if self.buf_3dgs_splats.size > 0:
                self.vk.destroy_buffer(self.buf_3dgs_splats)
            if self.buf_3dgs_proj.size > 0:
                self.vk.destroy_buffer(self.buf_3dgs_proj)
            if self.buf_3dgs_keys_a.size > 0:
                self.vk.destroy_buffer(self.buf_3dgs_keys_a)
            if self.buf_3dgs_vals_a.size > 0:
                self.vk.destroy_buffer(self.buf_3dgs_vals_a)
            if self.buf_3dgs_keys_b.size > 0:
                self.vk.destroy_buffer(self.buf_3dgs_keys_b)
            if self.buf_3dgs_vals_b.size > 0:
                self.vk.destroy_buffer(self.buf_3dgs_vals_b)
            if self.buf_3dgs_meta.size > 0:
                self.vk.destroy_buffer(self.buf_3dgs_meta)

            var grown = max(need_splats, max(self.gs3d_cap, self.gs3d_cap * 2 if need_splats > self.gs3d_cap else self.gs3d_cap))
            var keys_cap = max(need_keys, max(grown * kps, self.gs3d_keys_cap * 2 if need_keys > self.gs3d_keys_cap else grown * kps))
            var n_blk = gs3d_num_radix_blocks(grown)
            var n_kblk = max(1, (keys_cap + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE)
            var s_blk = max(256, (grown + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE)
            var h_blk = max(256, (n_kblk * 16 + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE)
            # Recursive Blelloch block-sum scratch (supports arbitrary >65K splat/key counts!)
            var s_scratch = s_blk + (s_blk + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE + 32
            var h_scratch = h_blk + (h_blk + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE + 32
            var tile_meta_words = (
                GS3D_META_WORDS
                + grown * 2
                + s_scratch
                + n_kblk * 16 * 2
                + h_scratch
                + 65536 * 2
            )
            var legacy_meta_words = GS3D_META_WORDS + n_blk * GS3D_RADIX_BUCKETS * 2
            var meta_words = max(tile_meta_words, legacy_meta_words)
            self.buf_3dgs_splats = self.vk.create_buffer_device_local(grown * GS3D_GPU_WORDS * 4)
            self.buf_3dgs_proj = self.vk.create_buffer_device_local(grown * GS3D_PROJ_WORDS * 4)
            self.buf_3dgs_keys_a = self.vk.create_buffer_device_local(keys_cap * 4)
            self.buf_3dgs_vals_a = self.vk.create_buffer_device_local(keys_cap * 4)
            self.buf_3dgs_keys_b = self.vk.create_buffer_device_local(keys_cap * 4)
            self.buf_3dgs_vals_b = self.vk.create_buffer_device_local(keys_cap * 4)
            self.buf_3dgs_meta = self.vk.create_buffer_device_local(meta_words * 4)
            if (
                self.buf_3dgs_splats.size == 0
                or self.buf_3dgs_proj.size == 0
                or self.buf_3dgs_keys_a.size == 0
                or self.buf_3dgs_vals_a.size == 0
                or self.buf_3dgs_keys_b.size == 0
                or self.buf_3dgs_vals_b.size == 0
                or self.buf_3dgs_meta.size == 0
            ):
                return False
            self.gs3d_cap = grown
            self.gs3d_keys_cap = keys_cap
            if self.gs3d_count > 0:
                self.gs3d_dirty = True

        var need_clouds = max(16, min_clouds)
        if need_clouds > self.gs3d_cloud_cap:
            self._wait_all_in_flight()
            if self.buf_3dgs_clouds.size > 0:
                self.vk.destroy_buffer(self.buf_3dgs_clouds)
            var cg = max(need_clouds, self.gs3d_cloud_cap * 2)
            self.buf_3dgs_clouds = self.vk.create_buffer_device_local(cg * GS3D_CLOUD_WORDS * 4)
            if self.buf_3dgs_clouds.size == 0:
                return False
            self.gs3d_cloud_cap = cg

        self._sync_3dgs_descriptors()
        return True

    def _record_3dgs_blelloch_scan(
        mut self, cmd_slot: Int, ds: Int, n_elems: Int, src_off: Int, dst_off: Int, scratch_off: Int
    ):
        """Recursive multi-level Blelloch exclusive prefix scan in `buf_3dgs_meta` (lifts 65K cap!)."""
        if n_elems <= 0:
            return
        var n_blk = max(1, (n_elems + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE)
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(n_elems)
        self.push_scratch[1] = UInt32(src_off)
        self.push_scratch[2] = UInt32(dst_off)
        self.push_scratch[3] = UInt32(scratch_off)
        self.vk.dispatch_aaa(cmd_slot, self.pipe_3dgs_tile_scan, self.gs3d_pipe_layout, ds, self.push_scratch, n_blk, 1)
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )
        if n_blk > 1:
            self._record_3dgs_blelloch_scan(cmd_slot, ds, n_blk, scratch_off, scratch_off, scratch_off + n_blk)
            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = UInt32(n_elems)
            self.push_scratch[1] = UInt32(dst_off)
            self.push_scratch[2] = UInt32(scratch_off)
            self.vk.dispatch_aaa(cmd_slot, self.pipe_3dgs_tile_add, self.gs3d_pipe_layout, ds, self.push_scratch, n_blk, 1)
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
            )

    def _record_3dgs_pass(mut self, cmd_slot: Int, cur_slot: Int):
        """Run GPU per-cloud projection, 32-bit 8-pass subgroup radix sort & 16x16 tile raster."""
        var n_sp = self.gs3d_count
        if n_sp <= 0 or len(self.gs3d_frame_draws) == 0:
            return
        var frame_slot = cur_slot % FRAMES_IN_FLIGHT
        if frame_slot >= len(self.gs3d_desc_sets):
            return
        var ds = self.gs3d_desc_sets[frame_slot]
        if self.buf_hdr_out.size > 0:
            self.vk.write_descriptor(ds, BIND_3DGS_HDR_OUT, self.buf_hdr_out)

        var splat_stride_words = GS3D_SH16_GPU_WORDS if self.gs3d_sh16_active else GS3D_GPU_WORDS
        if self.gs3d_dirty and len(self.gs3d_flat) >= n_sp * splat_stride_words:
            var byte_len = n_sp * splat_stride_words * 4
            var sl = self.staging_ring.stage_bytes(self.vk, frame_slot, Int(self.gs3d_flat.unsafe_ptr()), byte_len)
            _ = len(self.gs3d_flat)
            if sl.size > 0:
                self.staging_ring.record_copy(self.vk, cmd_slot, frame_slot, sl, self.buf_3dgs_splats, 0)
                self.gs3d_dirty = False

        # Upload per-frame cloud transforms & visibility table
        var n_clouds = max(1, self.gs3d_cloud_count)
        for di in range(len(self.gs3d_frame_draws)):
            if self.gs3d_frame_draws[di][0] + 1 > n_clouds:
                n_clouds = self.gs3d_frame_draws[di][0] + 1
        var cloud_words = List[Float32](length=n_clouds * GS3D_CLOUD_WORDS, fill=Float32(0.0))
        for di in range(len(self.gs3d_frame_draws)):
            var cid = self.gs3d_frame_draws[di][0]
            if cid < 0 or cid >= n_clouds:
                continue
            var base = cid * GS3D_CLOUD_WORDS
            for k in range(16):
                cloud_words[base + k] = self.gs3d_frame_draws[di][1].values[k]
            cloud_words[base + 16] = Float32(1.0)
            cloud_words[base + 17] = bitcast[DType.float32](UInt32(max(0, min(3, self.gs3d_frame_draws[di][2]))))
        var c_bytes = len(cloud_words) * 4
        var c_sl = self.staging_ring.stage_bytes(self.vk, frame_slot, Int(cloud_words.unsafe_ptr()), c_bytes)
        _ = len(cloud_words)
        if c_sl.size > 0:
            self.staging_ring.record_copy(self.vk, cmd_slot, frame_slot, c_sl, self.buf_3dgs_clouds, 0)

        # Clear visible counter in meta buffer
        self.vk.fill_buffer(cmd_slot, self.buf_3dgs_meta, 0, GS3D_META_WORDS * 4, 0)
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )

        # 1. Project & emit 32-bit back-to-front depth sort keys
        var n_blk = gs3d_num_radix_blocks(n_sp)
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(n_sp)
        self.push_scratch[1] = UInt32(self.render_w)
        self.push_scratch[2] = UInt32(self.render_h)
        self.push_scratch[3] = UInt32(self.gs3d_max_sh_degree)
        self.push_scratch[4] = UInt32(1) | (GS3D_FLAG_SH16_PACKED if self.gs3d_sh16_active else UInt32(0))
        self.push_scratch[5] = UInt32(n_clouds)
        self.push_scratch[6] = bitcast[DType.uint32](self.near_z)
        self.vk.dispatch_aaa(cmd_slot, self.pipe_3dgs_project, self.gs3d_pipe_layout, ds, self.push_scratch, n_blk, 1)
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )

        # 2. Live Flint v12 16x16 Tile-Binned O(tile_splats) Indirect-Dispatch Pipeline on `gs3d_pipe_layout`!
        var tiles_x = (self.render_w + 15) // 16
        var tiles_y = (self.render_h + 15) // 16
        var num_tiles = max(1, tiles_x * tiles_y)
        var max_keys = min(self.gs3d_keys_cap, n_sp * max(4, min(16, self.gs3d_keys_per_splat)))
        var n_sblk = max(1, (n_sp + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE)
        var n_kblk = max(1, (max_keys + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE)
        var use_tile_binned = (
            self.pipe_3dgs_tile_count != 0
            and self.pipe_3dgs_tile_scan != 0
            and self.pipe_3dgs_tile_add != 0
            and self.pipe_3dgs_tile_expand != 0
            and self.pipe_3dgs_tile_hist != 0
            and self.pipe_3dgs_tile_scatter != 0
            and self.pipe_3dgs_tile_ranges != 0
            and self.pipe_3dgs_tile_raster != 0
            and num_tiles <= 65535
            and max_keys > 0
        )
        if use_tile_binned:
            var grown = self.gs3d_cap
            var cap_sblk = max(256, (grown + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE)
            var cap_kblk = max(1, (self.gs3d_keys_cap + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE)
            var cap_hblk = max(256, (cap_kblk * 16 + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE)
            var cap_s_scratch = cap_sblk + (cap_sblk + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE + 32
            var cap_h_scratch = cap_hblk + (cap_hblk + TILE_SORT_BLOCK_SIZE - 1) // TILE_SORT_BLOCK_SIZE + 32
            var off_counts = GS3D_META_WORDS
            var off_offsets = off_counts + grown
            var off_s_sums = off_offsets + grown
            var off_hist = off_s_sums + cap_s_scratch
            var off_h_scan = off_hist + cap_kblk * 16
            var off_h_sums = off_h_scan + cap_kblk * 16
            var off_ranges = off_h_sums + cap_h_scratch

            # Sentinel-fill keys_a (`0xFFFFFFFF` -> tile 65535 ignored by range extract) & clear ranges
            self.vk.fill_buffer(cmd_slot, self.buf_3dgs_keys_a, 0, max_keys * 4, 0xFFFFFFFF)
            self.vk.fill_buffer(cmd_slot, self.buf_3dgs_meta, off_ranges * 4, num_tiles * 8, 0)
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
            )

            # 2a. Per-splat tile touch count -> Recursive multi-level Blelloch exclusive prefix scan (arbitrary >65K splats!)
            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = UInt32(n_sp)
            self.push_scratch[1] = UInt32(off_counts)
            self.vk.dispatch_aaa(cmd_slot, self.pipe_3dgs_tile_count, self.gs3d_pipe_layout, ds, self.push_scratch, n_sblk, 1)
            self.vk.memory_barrier2(cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))

            self._record_3dgs_blelloch_scan(cmd_slot, ds, n_sp, off_counts, off_offsets, off_s_sums)

            # 2b. Expand splats into `(tile_id << 16 | depth16)` keys in `KEYS_A` / `VALS_A` + indirect dispatch count
            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = UInt32(n_sp)
            self.push_scratch[1] = UInt32(tiles_x)
            self.push_scratch[2] = UInt32(max_keys)
            self.push_scratch[3] = bitcast[DType.uint32](max(Float32(10.0), self.far_z))
            self.push_scratch[4] = UInt32(off_offsets)
            self.vk.dispatch_aaa(cmd_slot, self.pipe_3dgs_tile_expand, self.gs3d_pipe_layout, ds, self.push_scratch, n_sblk, 1)
            self.vk.memory_barrier2(
                cmd_slot,
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_WRITE),
                PIPELINE_COMPUTE | PIPELINE_DRAW_INDIRECT,
                Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_INDIRECT_READ),
            )

            # 2c. 8-pass indirect-dispatch 4-bit radix sort over live `GS3D_META_EXPANDED_KEYS_WORD` keys (A <-> B -> A!)
            var hist_n = n_kblk * 16
            for pass_i in range(8):
                var swap_ab = UInt32(pass_i & 1)
                var shift = UInt32(pass_i * 4)

                # Clear trailing histogram slots so un-dispatched workgroups beyond `expanded_keys` contribute 0
                self.vk.fill_buffer(cmd_slot, self.buf_3dgs_meta, off_hist * 4, hist_n * 4, 0)
                self.vk.memory_barrier2(
                    cmd_slot,
                    PIPELINE_TRANSFER,
                    Int(ACCESS_TRANSFER_WRITE),
                    PIPELINE_COMPUTE | PIPELINE_DRAW_INDIRECT,
                    Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_INDIRECT_READ),
                )

                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(max_keys)
                self.push_scratch[1] = shift
                self.push_scratch[2] = UInt32(n_kblk)
                self.push_scratch[3] = UInt32(off_hist)
                self.push_scratch[4] = swap_ab
                self.vk.dispatch_indirect_aaa(
                    cmd_slot,
                    self.pipe_3dgs_tile_hist,
                    self.gs3d_pipe_layout,
                    ds,
                    self.push_scratch,
                    self.buf_3dgs_meta,
                    GS3D_META_INDIRECT_DISPATCH_WORD * 4,
                )
                self.vk.memory_barrier2(cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))

                self._record_3dgs_blelloch_scan(cmd_slot, ds, hist_n, off_hist, off_h_scan, off_h_sums)

                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(max_keys)
                self.push_scratch[1] = shift
                self.push_scratch[2] = UInt32(n_kblk)
                self.push_scratch[3] = UInt32(off_h_scan)
                self.push_scratch[4] = swap_ab
                self.vk.dispatch_indirect_aaa(
                    cmd_slot,
                    self.pipe_3dgs_tile_scatter,
                    self.gs3d_pipe_layout,
                    ds,
                    self.push_scratch,
                    self.buf_3dgs_meta,
                    GS3D_META_INDIRECT_DISPATCH_WORD * 4,
                )
                self.vk.memory_barrier2(
                    cmd_slot,
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_WRITE),
                    PIPELINE_COMPUTE | PIPELINE_DRAW_INDIRECT,
                    Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE | ACCESS_INDIRECT_READ),
                )

            # 2d. Extract per-tile `[start, end)` ranges via GPU indirect dispatch & rasterize each 16x16 tile in O(tile_splats)
            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = UInt32(max_keys)
            self.push_scratch[1] = UInt32(num_tiles)
            self.push_scratch[2] = UInt32(off_ranges)
            self.vk.dispatch_indirect_aaa(
                cmd_slot,
                self.pipe_3dgs_tile_ranges,
                self.gs3d_pipe_layout,
                ds,
                self.push_scratch,
                self.buf_3dgs_meta,
                GS3D_META_INDIRECT_DISPATCH_WORD * 4,
            )
            self.vk.memory_barrier2(cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))

            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = UInt32(self.render_w)
            self.push_scratch[1] = UInt32(self.render_h)
            self.push_scratch[2] = UInt32(tiles_x)
            self.push_scratch[3] = UInt32(off_ranges)
            self.vk.dispatch_aaa(
                cmd_slot, self.pipe_3dgs_tile_raster, self.gs3d_pipe_layout, ds, self.push_scratch, tiles_x, tiles_y
            )
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
            )
            self.gs3d_frames_executed += 1
            return

        # Fallback: 8-pass 32-bit GPU subgroup 4-bit radix sort (output lands in VALS_A!)
        for pass_i in range(8):
            var dir_flag = UInt32(pass_i & 1)
            var shift = UInt32(pass_i * 4)

            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = dir_flag
            self.push_scratch[1] = shift
            self.vk.dispatch_aaa(cmd_slot, self.pipe_3dgs_radix_hist, self.gs3d_pipe_layout, ds, self.push_scratch, n_blk, 1)
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
            )

            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = UInt32(n_blk)
            self.vk.dispatch_aaa(cmd_slot, self.pipe_3dgs_radix_scan, self.gs3d_pipe_layout, ds, self.push_scratch, 1, 1)
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
            )

            zero_push_scratch(self.push_scratch)
            self.push_scratch[0] = dir_flag
            self.push_scratch[1] = shift
            self.push_scratch[2] = UInt32(n_blk)
            self.vk.dispatch_aaa(cmd_slot, self.pipe_3dgs_radix_scatter, self.gs3d_pipe_layout, ds, self.push_scratch, n_blk, 1)
            self.vk.memory_barrier2(
                cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
            )

        # 3. 16x16 cooperative shared-memory tile-filtered depth-interleaved rasterizer
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(self.render_w)
        self.push_scratch[1] = UInt32(self.render_h)
        self.vk.dispatch_aaa(
            cmd_slot,
            self.pipe_3dgs_raster,
            self.gs3d_pipe_layout,
            ds,
            self.push_scratch,
            (self.render_w + 15) // 16,
            (self.render_h + 15) // 16,
        )
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )
        self.gs3d_frames_executed += 1

    def _record_weather_surface_pass(mut self, cmd_slot: Int):
        """Advance toroidal rain-puddle ripples & snow clipmap and apply pre-TSR to `buf_hdr_out`."""
        var dim = max(16, self.weather_surface_cfg.clipmap_dim)
        var src_off = self.layout_weather_a if (self.weather_surface_ping == 0) else self.layout_weather_b
        var dst_off = self.layout_weather_b if (self.weather_surface_ping == 0) else self.layout_weather_a
        self.weather_surface_ping = 1 - self.weather_surface_ping

        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(dim)
        self.push_scratch[1] = UInt32(src_off)
        self.push_scratch[2] = UInt32(dst_off)
        self.push_scratch[3] = UInt32(self.frame_index + 1)
        self.push_scratch[4] = bitcast[DType.uint32](self.weather_surface_cfg.rain_intensity)
        self.push_scratch[5] = bitcast[DType.uint32](self.weather_surface_cfg.snow_accumulation)
        self.push_scratch[6] = bitcast[DType.uint32](self.weather_surface_cfg.puddle_level)
        self.push_scratch[7] = bitcast[DType.uint32](self.weather_surface_cfg.ripple_damping)
        self.vk.dispatch_aaa(
            cmd_slot, self.pipe_weather_sim, self.pipe_layout, self.desc_set, self.push_scratch,
            (dim + 7) // 8, (dim + 7) // 8,
        )
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )

        var inv_ext = Float32(1.0) / max(Float32(2.0), self.weather_surface_cfg.world_extent_m)
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(self.render_w)
        self.push_scratch[1] = UInt32(self.render_h)
        self.push_scratch[2] = UInt32(dst_off)
        self.push_scratch[3] = UInt32(dim)
        self.push_scratch[4] = bitcast[DType.uint32](inv_ext)
        self.push_scratch[5] = bitcast[DType.uint32](self.weather_surface_cfg.ripple_strength)
        self.push_scratch[6] = bitcast[DType.uint32](self.weather_surface_cfg.wetness_darken)
        self.push_scratch[7] = bitcast[DType.uint32](Float32(1.0))
        self.vk.dispatch_aaa(
            cmd_slot, self.pipe_weather_apply, self.pipe_layout, self.desc_set, self.push_scratch,
            (self.render_w + 7) // 8, (self.render_h + 7) // 8,
        )
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )
        self.weather_surface_frames_executed += 1

    def _record_caustics_rt_pass(mut self, cmd_slot: Int, eff_time: Float32):
        """Splat RGB Cauchy-dispersed water/glass RT caustics, separable Gaussian blur, and composite onto `buf_hdr_out`."""
        var dim = max(16, self.caustics_cfg.map_dim)
        var ext = max(Float32(2.0), self.caustics_cfg.world_extent_m)
        var ox = self.cam_pos.x - ext * Float32(0.5)
        var oz = self.cam_pos.z - ext * Float32(0.5)

        # Clear fixed-point atomic caustics splat buffer (`layout_caustics_a`) before `OpAtomicIAdd` splatting
        self.vk.fill_buffer(cmd_slot, self.buf_history, self.layout_caustics_a * 4, dim * dim * 16, 0)
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )

        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(dim)
        self.push_scratch[1] = UInt32(self.layout_caustics_a)
        self.push_scratch[2] = bitcast[DType.uint32](ox)
        self.push_scratch[3] = bitcast[DType.uint32](oz)
        self.push_scratch[4] = bitcast[DType.uint32](ext)
        self.push_scratch[5] = bitcast[DType.uint32](eff_time)
        self.push_scratch[6] = bitcast[DType.uint32](self.caustics_cfg.dispersion)
        self.push_scratch[7] = bitcast[DType.uint32](self.caustics_cfg.intensity)
        self.push_scratch[8] = bitcast[DType.uint32](self.caustics_cfg.water_y)
        self.push_scratch[9] = bitcast[DType.uint32](self.caustics_cfg.glass_ior)
        self.push_scratch[10] = bitcast[DType.uint32](self.caustics_cfg.wave_freq)
        self.push_scratch[11] = bitcast[DType.uint32](self.caustics_cfg.wave_amp)
        self.vk.dispatch_aaa(
            cmd_slot, self.pipe_caustics_splat, self.pipe_layout, self.desc_set, self.push_scratch,
            (dim + 7) // 8, (dim + 7) // 8,
        )
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )

        # Horizontal blur (A -> B)
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(dim)
        self.push_scratch[1] = UInt32(self.layout_caustics_a)
        self.push_scratch[2] = UInt32(self.layout_caustics_b)
        self.push_scratch[3] = UInt32(0)
        self.vk.dispatch_aaa(
            cmd_slot, self.pipe_caustics_blur, self.pipe_layout, self.desc_set, self.push_scratch,
            (dim + 7) // 8, (dim + 7) // 8,
        )
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )

        # Vertical blur (B -> A)
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(dim)
        self.push_scratch[1] = UInt32(self.layout_caustics_b)
        self.push_scratch[2] = UInt32(self.layout_caustics_a)
        self.push_scratch[3] = UInt32(1)
        self.vk.dispatch_aaa(
            cmd_slot, self.pipe_caustics_blur, self.pipe_layout, self.desc_set, self.push_scratch,
            (dim + 7) // 8, (dim + 7) // 8,
        )
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )

        # Composite spectral RGB caustics onto `buf_hdr_out`
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(self.render_w)
        self.push_scratch[1] = UInt32(self.render_h)
        self.push_scratch[2] = UInt32(self.layout_caustics_a)
        self.push_scratch[3] = UInt32(dim)
        self.push_scratch[4] = bitcast[DType.uint32](ox)
        self.push_scratch[5] = bitcast[DType.uint32](oz)
        self.push_scratch[6] = bitcast[DType.uint32](Float32(1.0) / ext)
        self.push_scratch[7] = bitcast[DType.uint32](self.caustics_cfg.water_y)
        self.vk.dispatch_aaa(
            cmd_slot, self.pipe_caustics_composite, self.pipe_layout, self.desc_set, self.push_scratch,
            (self.render_w + 7) // 8, (self.render_h + 7) // 8,
        )
        self.vk.memory_barrier2(
            cmd_slot, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE)
        )
        self.caustics_rt_frames_executed += 1

    def attach_max_context(mut self, ctx: DeviceContext):
        """Attach an existing persistent MAX GPU `DeviceContext` for zero-copy TC-NRC execution."""
        self.nrc_max_ctx = ctx
        if self.nrc_cache:
            self.nrc_cache.value().attach_gpu_context(ctx)

    def set_flook_profile(mut self, profile: FlookLookdevProfile):
        """Apply a `.flook` Stylized Lookdev 2.0 profile (syncs both pre-TSR and post-TSR lookdev flags)."""
        self.flook_profile = profile.copy()
        self.stylized_lookdev = profile.config.copy()

    def load_flook_file(mut self, path: String) raises:
        """Load and apply a `.flook` JSON lookdev profile from disk."""
        var prof = FlookLookdevProfile.load_flook(path)
        self.set_flook_profile(prof)

    def bind_external_instances_buffer(
        mut self,
        buf: SharedGpuBuffer,
        instance_count: Int,
        mesh_id: Int,
        wait_timeline_sem: Int = 0,
        wait_value: UInt64 = 0,
    ) -> Bool:
        """Bind a zero-copy `OPAQUE_FD` `SharedGpuBuffer` directly to `BIND_AAA_INSTANCES` (e.g. FlintGym v2 61,440 limbs)."""
        if not self.active or not buf.has_vk_buffer or instance_count <= 0 or mesh_id < 0 or mesh_id >= len(self.geom.meshes):
            return False
        self._wait_all_in_flight()
        for slot in range(FRAMES_IN_FLIGHT):
            self.vk.write_descriptor(self.desc_sets[slot], BIND_AAA_INSTANCES, buf.vk_buffer)
            if slot < len(self.desc_sets_alpha):
                self.vk.write_descriptor(self.desc_sets_alpha[slot], BIND_AAA_INSTANCES, buf.vk_buffer)
            if slot < len(self.desc_sets_outline):
                self.vk.write_descriptor(self.desc_sets_outline[slot], BIND_AAA_INSTANCES, buf.vk_buffer)
            if slot < len(self.sota_e.sets_alpha):
                self.vk.write_descriptor(self.sota_e.sets_alpha[slot], SOTA_BIND_INSTANCES, buf.vk_buffer)
            if slot < len(self.sota_e.sets_outline):
                self.vk.write_descriptor(self.sota_e.sets_outline[slot], SOTA_BIND_INSTANCES, buf.vk_buffer)
        self.ext_instances_vk_buffer = Int(buf.vk_buffer.gpu_address) if buf.vk_buffer.gpu_address != 0 else (
            Int(buf.vk_buffer.handle) if buf.vk_buffer.handle != 0 else 1
        )
        self.ext_instances_size = buf.byte_size
        self.ext_instances_count = instance_count
        self.ext_instances_mesh_id = mesh_id
        self.ext_instances_wait_sem = wait_timeline_sem
        self.ext_instances_wait_val = wait_value
        return True

    def clear_external_instances_buffer(mut self):
        """Restore internal `ring_instances` on `BIND_AAA_INSTANCES` after external zero-copy rendering."""
        if self.ext_instances_vk_buffer == 0:
            return
        self._wait_all_in_flight()
        for slot in range(FRAMES_IN_FLIGHT):
            self.vk.write_descriptor(self.desc_sets[slot], BIND_AAA_INSTANCES, self.ring_instances[slot])
            if slot < len(self.desc_sets_alpha):
                self.vk.write_descriptor(self.desc_sets_alpha[slot], BIND_AAA_INSTANCES, self.ring_instances[slot])
            if slot < len(self.desc_sets_outline):
                self.vk.write_descriptor(self.desc_sets_outline[slot], BIND_AAA_INSTANCES, self.ring_instances[slot])
            if slot < len(self.sota_e.sets_alpha):
                self.vk.write_descriptor(self.sota_e.sets_alpha[slot], SOTA_BIND_INSTANCES, self.ring_instances[slot])
            if slot < len(self.sota_e.sets_outline):
                self.vk.write_descriptor(self.sota_e.sets_outline[slot], SOTA_BIND_INSTANCES, self.ring_instances[slot])
        self.ext_instances_vk_buffer = 0
        self.ext_instances_size = 0
        self.ext_instances_count = 0
        self.ext_instances_mesh_id = -1
        self.ext_instances_wait_sem = 0
        self.ext_instances_wait_val = UInt64(0)

    def _ensure_foliage_resources(mut self, min_blades: Int) -> Bool:
        """Lazily initializes dedicated non-colliding foliage descriptor sets, pipelines, and GPU buffers."""
        if not self.active or self.vk.device == 0:
            return False
        if self.foliage_pipe_layout == 0:
            var fl = self.vk.create_aaa_layouts(
                FOLIAGE_STORAGE_COUNT, FOLIAGE_SAMPLER_COUNT, 0, False, AAA_PUSH_BYTES, storage_image_count=0
            )
            self.foliage_dsl = fl[0]
            self.foliage_pipe_layout = fl[1]
            if self.foliage_dsl == 0 or self.foliage_pipe_layout == 0:
                return False
            var ps = self.vk.allocate_aaa_descriptor_sets(
                self.foliage_dsl,
                FRAMES_IN_FLIGHT,
                FOLIAGE_STORAGE_COUNT,
                FOLIAGE_SAMPLER_COUNT,
                0,
                False,
                storage_image_count=0,
            )
            self.foliage_desc_pool = ps[0]
            self.foliage_desc_sets = ps[1].copy()
            if len(self.foliage_desc_sets) < FRAMES_IN_FLIGHT:
                return False
        if self.pipe_foliage_cull == 0:
            self.pipe_foliage_cull = self.vk.create_aaa_compute_pipeline(
                self.foliage_pipe_layout, foliage_cull_indirect_compute_shader()
            )
        if self.pipe_foliage_fwd_gfx == 0:
            self.pipe_foliage_fwd_gfx = self.vk.create_graphics_pipeline(
                self.foliage_pipe_layout,
                foliage_forward_vertex_shader(),
                foliage_forward_fragment_shader(),
                has_color=False,
                color_format=0,
                depth_format=FORMAT_D32_SFLOAT,
                depth_test=True,
                depth_write=True,
                depth_compare=COMPARE_GREATER_OR_EQUAL,
                cull_mode=CULL_MODE_NONE,
                front_face=FRONT_FACE_CW,
            )
        if self.pipe_foliage_cull == 0 or self.pipe_foliage_fwd_gfx == 0:
            return False

        # Allocate static LOD0 (15 indices) & LOD1 (3 indices) index buffers once
        if self.buf_foliage_idx_lod0.size == 0:
            var idx0 = build_lod0_blade_indices()
            self.buf_foliage_idx_lod0 = self.vk.create_buffer_bda(
                len(idx0) * 4, extra_usage=BUFFER_USAGE_INDEX, host_visible=True
            )
            if self.buf_foliage_idx_lod0.cpu_address != 0:
                var dst0 = Pointer[UInt32, origin=MutAnyOrigin](unsafe_from_address=self.buf_foliage_idx_lod0.cpu_address)
                for ii in range(len(idx0)):
                    dst0[unsafe_offset=ii] = idx0[ii]
        if self.buf_foliage_idx_lod1.size == 0:
            var idx1 = build_lod1_blade_indices()
            self.buf_foliage_idx_lod1 = self.vk.create_buffer_bda(
                len(idx1) * 4, extra_usage=BUFFER_USAGE_INDEX, host_visible=True
            )
            if self.buf_foliage_idx_lod1.cpu_address != 0:
                var dst1 = Pointer[UInt32, origin=MutAnyOrigin](unsafe_from_address=self.buf_foliage_idx_lod1.cpu_address)
                for ii in range(len(idx1)):
                    dst1[unsafe_offset=ii] = idx1[ii]
        if self.buf_foliage_indirect.size == 0:
            self.buf_foliage_indirect = self.vk.create_buffer(FOLIAGE_INDIRECT_CMD_WORDS * 2 * 4, local=True)
        if self.buf_foliage_tramples.size == 0:
            var t_words = FOLIAGE_TRAMPLE_TOTAL_WORDS
            var t_bytes = t_words * 4
            self.buf_foliage_tramples = self.vk.create_buffer(t_bytes, local=True)
            if self.buf_foliage_tramples.cpu_address != 0:
                var tp = Pointer[UInt32, origin=MutAnyOrigin](unsafe_from_address=self.buf_foliage_tramples.cpu_address)
                for ti in range(t_words):
                    tp[unsafe_offset=ti] = UInt32(0)

        var need_cap = max(1024, min(FOLIAGE_MAX_BLADES, min_blades))
        if need_cap > self.foliage_blade_cap:
            self._wait_all_in_flight()
            if self.buf_foliage_blades.size > 0:
                self.vk.destroy_buffer(self.buf_foliage_blades)
            if self.buf_foliage_visible.size > 0:
                self.vk.destroy_buffer(self.buf_foliage_visible)
            var grown = min(FOLIAGE_MAX_BLADES, max(need_cap, self.foliage_blade_cap * 2))
            self.buf_foliage_blades = self.vk.create_buffer(grown * FOLIAGE_INSTANCE_WORDS * 4, local=True)
            self.buf_foliage_visible = self.vk.create_buffer_device_local(grown * 2 * 4)
            if self.buf_foliage_blades.size == 0 or self.buf_foliage_visible.size == 0:
                return False
            self.foliage_blade_cap = grown

        self._sync_foliage_descriptors()
        return True

    def _sync_foliage_descriptors(mut self):
        if len(self.foliage_desc_sets) < FRAMES_IN_FLIGHT:
            return
        for s in range(FRAMES_IN_FLIGHT):
            var ds = self.foliage_desc_sets[s]
            if self.buf_foliage_blades.size > 0:
                self.vk.write_descriptor(ds, BIND_FOLIAGE_BLADES, self.buf_foliage_blades)
            if self.buf_foliage_indirect.size > 0:
                self.vk.write_descriptor(ds, BIND_FOLIAGE_INDIRECT, self.buf_foliage_indirect)
            if self.buf_foliage_visible.size > 0:
                self.vk.write_descriptor(ds, BIND_FOLIAGE_VISIBLE, self.buf_foliage_visible)
            if self.buf_foliage_tramples.size > 0:
                self.vk.write_descriptor(ds, BIND_FOLIAGE_TRAMPLES, self.buf_foliage_tramples)
            if s < len(self.ring_globals) and self.ring_globals[s].size > 0:
                self.vk.write_descriptor(ds, BIND_FOLIAGE_GLOBALS, self.ring_globals[s])
            if self.buf_hdr_out.size > 0:
                self.vk.write_descriptor(ds, BIND_FOLIAGE_HDR_OUT, self.buf_hdr_out)
            if self.sota_shadow_gpu.buf.size > 0:
                self.vk.write_descriptor(ds, BIND_FOLIAGE_VSM_TABLE, self.sota_shadow_gpu.buf)
            if self.vsm_img.view != 0 and self.samp_linear_clamp != 0:
                self.vk.write_aaa_texture(ds, BIND_FOLIAGE_VSM_ATLAS, 0, self.samp_linear_clamp, self.vsm_img.view)

    def upload_foliage_dispatch(mut self, disp: FoliageFieldDispatch, sys: FoliageFieldSystem) -> Int:
        """Uploads up to 500K grass blades from `FoliageFieldDispatch` + wind/trample state to GPU."""
        var total = min(FOLIAGE_MAX_BLADES, len(disp.lod0_instances) + len(disp.lod1_instances))
        if total <= 0:
            self.foliage_blade_count = 0
            return 0
        if not self._ensure_foliage_resources(total):
            return 0
        var words = disp.pack_instance_words()
        var upload_words = min(len(words), self.foliage_blade_cap * FOLIAGE_INSTANCE_WORDS)
        if upload_words > 0 and self.buf_foliage_blades.cpu_address != 0:
            self._wait_all_in_flight()
            _ = external_call["memcpy", Int](
                self.buf_foliage_blades.cpu_address, Int(words.unsafe_ptr()), upload_words * 4
            )
            _ = len(words)
        self.foliage_blade_count = upload_words // FOLIAGE_INSTANCE_WORDS
        var lod0_d = max(Float32(2.0), sys.config.lod0_dist_m)
        var fade_d = max(lod0_d, sys.config.fade_end_m)
        self.foliage_lod0_dist_sq = lod0_d * lod0_d
        self.foliage_fade_end_sq = fade_d * fade_d
        self.foliage_wind = sys.wind.copy()
        self.update_foliage_tramples(sys)
        return self.foliage_blade_count

    def update_foliage_tramples(mut self, sys: FoliageFieldSystem):
        """Updates live GPU wind & dynamic entity `TrampleStamp` SSBO for the active foliage field."""
        self.foliage_wind = sys.wind.copy()
        self.foliage_trample_words = sys.pack_tramples_words()
        self.foliage_tramples_dirty = True

    def clear_foliage_field(mut self):
        self.foliage_blade_count = 0

    def _record_foliage_field_pass(
        mut self,
        cur_slot: Int,
        eff_time: Float32,
        jx: Float32,
        jy: Float32,
        use_prof: Bool,
        mut next_q: Int,
        q_limit: Int,
        mut prof_pairs: List[Tuple[String, Int]],
    ):
        """Records GPU indirect 500K grass culling + forward-deferred HDR+Depth+Velocity draw."""
        if self.foliage_blade_count <= 0 or self.pipe_foliage_cull == 0 or self.pipe_foliage_fwd_gfx == 0:
            return
        var frame_slot = cur_slot % FRAMES_IN_FLIGHT
        if frame_slot >= len(self.foliage_desc_sets):
            return
        # Ensure BIND_FOLIAGE_HDR_OUT stays synced if buf_hdr_out was resized
        if self.buf_hdr_out.size > 0:
            self.vk.write_descriptor(self.foliage_desc_sets[frame_slot], BIND_FOLIAGE_HDR_OUT, self.buf_hdr_out)

        var q_fol = next_q
        if use_prof and q_fol + 1 < q_limit:
            self.vk.write_timestamp(cur_slot, q_fol, PIPELINE_TOP)
            next_q += 2
            prof_pairs.append((String("FoliageField500K"), q_fol))

        # Refresh trample stamps if dirty
        if self.foliage_tramples_dirty and self.buf_foliage_tramples.cpu_address != 0:
            var tb = min(len(self.foliage_trample_words) * 4, self.buf_foliage_tramples.size)
            _ = external_call["memcpy", Int](
                self.buf_foliage_tramples.cpu_address, Int(self.foliage_trample_words.unsafe_ptr()), tb
            )
            self.foliage_tramples_dirty = False

        # Reset indirect command instance counts directly into staging ring (zero ASAP-destructor risk)
        var sl_cmd = self.staging_ring.alloc(self.vk, frame_slot, 40, 16)
        if sl_cmd.size == 40 and sl_cmd.cpu_address != 0:
            var cp = Pointer[UInt32, origin=MutAnyOrigin](unsafe_from_address=sl_cmd.cpu_address)
            cp[unsafe_offset=0] = UInt32(FOLIAGE_LOD0_INDICES)
            cp[unsafe_offset=1] = UInt32(0)
            cp[unsafe_offset=2] = UInt32(0)
            cp[unsafe_offset=3] = UInt32(0)
            cp[unsafe_offset=4] = UInt32(0)
            cp[unsafe_offset=5] = UInt32(FOLIAGE_LOD1_INDICES)
            cp[unsafe_offset=6] = UInt32(0)
            cp[unsafe_offset=7] = UInt32(0)
            cp[unsafe_offset=8] = UInt32(0)
            cp[unsafe_offset=9] = UInt32(0)
            self.staging_ring.record_copy(self.vk, cur_slot, frame_slot, sl_cmd, self.buf_foliage_indirect, 0, 40)
            self.vk.memory_barrier2(
                cur_slot,
                PIPELINE_TRANSFER,
                Int(ACCESS_TRANSFER_WRITE),
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
            )

        var f_ds = self.foliage_desc_sets[frame_slot]
        var lod1_base = self.foliage_blade_cap
        # 1. GPU Compute Frustum + Distance LOD Cull
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(self.foliage_blade_count)
        self.push_scratch[1] = bitcast[DType.uint32](self.foliage_lod0_dist_sq)
        self.push_scratch[2] = bitcast[DType.uint32](self.foliage_fade_end_sq)
        self.push_scratch[3] = UInt32(lod1_base)
        self.push_scratch[4] = UInt32(1)  # enable clip-space frustum culling
        self.vk.dispatch_aaa(
            cur_slot,
            self.pipe_foliage_cull,
            self.foliage_pipe_layout,
            f_ds,
            self.push_scratch,
            (self.foliage_blade_count + 63) // 64,
            1,
        )

        # Barrier: Cull write -> Indirect draw & vertex shader read; Depth image -> Depth attachment
        self.vk.memory_barrier2(
            cur_slot,
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_DRAW_INDIRECT | PIPELINE_VERTEX_SHADER | PIPELINE_FRAGMENT_SHADER,
            Int(ACCESS_INDIRECT_READ | ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )
        self.vk.transition_image(
            cur_slot,
            self.depth_img,
            LAYOUT_DEPTH_ATTACHMENT,
            PIPELINE_COMPUTE,
            ACCESS_SHADER_READ,
            PIPELINE_EARLY_FRAGMENT_TESTS,
            ACCESS_DEPTH_ATTACHMENT_READ | ACCESS_DEPTH_ATTACHMENT_WRITE,
        )

        # 2. Forward-Deferred HDR+Depth+Velocity Indirect Grass Rasterization (LOD0 + LOD1)
        self.vk.begin_rendering(
            cur_slot,
            0,
            0,
            self.render_w,
            self.render_h,
            False,
            0,
            False,
            0,
            0,
            True,
            self.depth_img.view,
            False,
            0.0,
        )
        self.vk.set_viewport_and_scissor(cur_slot, 0, 0, self.render_w, self.render_h, flip_y=True)
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(0)  # main view_proj offset in globals
        self.push_scratch[1] = bitcast[DType.uint32](jx)
        self.push_scratch[2] = bitcast[DType.uint32](jy)
        self.push_scratch[3] = UInt32(0)  # LOD0 (7-vert arched blade)
        self.push_scratch[4] = bitcast[DType.uint32](self.foliage_prev_time_s)
        self.push_scratch[5] = bitcast[DType.uint32](self.foliage_wind.gust_strength)
        self.push_scratch[6] = bitcast[DType.uint32](self.foliage_wind.gust_frequency_hz)
        self.push_scratch[7] = bitcast[DType.uint32](self.foliage_wind.gust_wavelength_m)
        self.push_scratch[8] = UInt32(self.render_w)
        self.push_scratch[9] = UInt32(self.render_h)
        self.push_scratch[10] = UInt32(0)  # LOD0 visible offset
        self.push_scratch[11] = bitcast[DType.uint32](max(Float32(0.0), min(Float32(1.0), self.foliage_dissolve_factor)))
        self.vk.bind_graphics_pipeline(
            cur_slot, self.pipe_foliage_fwd_gfx, self.foliage_pipe_layout, f_ds, self.push_scratch
        )
        self.vk.bind_index_buffer(cur_slot, self.buf_foliage_idx_lod0, 0, INDEX_TYPE_UINT32)
        self.vk.draw_indexed_indirect(cur_slot, self.buf_foliage_indirect, 0, 1, 20)

        # LOD1 distant triangle blades
        self.vk.set_push_word(cur_slot, self.foliage_pipe_layout, 3, UInt32(1))
        self.vk.set_push_word(cur_slot, self.foliage_pipe_layout, 10, UInt32(lod1_base))
        self.vk.bind_index_buffer(cur_slot, self.buf_foliage_idx_lod1, 0, INDEX_TYPE_UINT32)
        self.vk.draw_indexed_indirect(cur_slot, self.buf_foliage_indirect, 20, 1, 20)

        self.vk.end_rendering(cur_slot)

        # Transition depth back to SHADER_READ_ONLY + sync buf_hdr_out for SVGF/TSR
        self.vk.transition_image(
            cur_slot,
            self.depth_img,
            LAYOUT_SHADER_READ_ONLY,
            PIPELINE_LATE_FRAGMENT_TESTS,
            ACCESS_DEPTH_ATTACHMENT_WRITE,
            PIPELINE_COMPUTE,
            ACCESS_SHADER_READ,
        )
        self.vk.memory_barrier2(
            cur_slot,
            PIPELINE_FRAGMENT_SHADER,
            Int(ACCESS_SHADER_WRITE),
            PIPELINE_COMPUTE,
            Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE),
        )
        self.foliage_prev_time_s = eff_time
        if use_prof and q_fol + 1 < q_limit:
            self.vk.write_timestamp(cur_slot, q_fol + 1, PIPELINE_BOTTOM)

    def _ensure_bokeh_dof_pipeline(mut self) -> Int:
        if self.pipe_bokeh_dof == 0:
            self.pipe_bokeh_dof = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_bokeh_dof_shader(BIND_AAA_HDR_OUT, BIND_AAA_POST_SCRATCH)
            )
        return self.pipe_bokeh_dof

    def _ensure_bloom_pipelines(mut self):
        if self.pipe_bloom_down == 0:
            self.pipe_bloom_down = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_bloom_downsample_shader(BIND_AAA_HDR_OUT, BIND_AAA_POST_SCRATCH)
            )
        if self.pipe_bloom_up == 0:
            self.pipe_bloom_up = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_bloom_upsample_shader(BIND_AAA_HDR_OUT, BIND_AAA_POST_SCRATCH)
            )

    def _ensure_motion_blur_pipeline(mut self) -> Int:
        if self.pipe_motion_blur == 0:
            self.pipe_motion_blur = self.vk.create_aaa_compute_pipeline(self.pipe_layout, aaa_motion_blur_shader())
        return self.pipe_motion_blur

    def _ensure_auto_exposure_pipelines(mut self):
        if self.pipe_luma_hist == 0:
            self.pipe_luma_hist = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_luminance_histogram_shader(BIND_AAA_HDR_OUT, BIND_AAA_POST_SCRATCH)
            )
        if self.pipe_adapt_exp == 0:
            self.pipe_adapt_exp = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_adapt_exposure_shader(BIND_AAA_POST_SCRATCH)
            )

    def _ensure_direct_present_compute_pipelines(mut self):
        if self.vk.has_storage_write_without_format and self.pipe_display_tonemap_direct == 0:
            self.pipe_display_tonemap_direct = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_display_tonemap_direct_shader(self.swapchain_img_binding)
            )
        if (
            self.vk.has_storage_write_without_format
            and self.vk.has_storage_read_without_format
            and self.pipe_ui_overlay_direct == 0
        ):
            self.pipe_ui_overlay_direct = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_ui_overlay_direct_shader(self.swapchain_img_binding)
            )

    def _ensure_scrgb_pack_pipeline(mut self) -> Int:
        if self.pipe_scrgb_pack == 0:
            self.pipe_scrgb_pack = self.vk.create_aaa_compute_pipeline(
                self.pipe_layout, aaa_pack_scrgb_rgba16f_shader()
            )
        return self.pipe_scrgb_pack

    def prewarm_pso_cache(mut self, include_optional: Bool = True) -> Int:
        """Eagerly compiles lazy compute & graphics PSOs ahead of gameplay and persists the
        `VkPipelineCache` to `self.pso_cache_path` (configurable via `FLINT_PSO_CACHE_PATH`).
        Returns the number of active warmed pipelines."""
        if not self.active or self.vk.device == 0 or self.pipe_layout == 0:
            return 0
        var warmed = 0
        if self._ensure_hiz_pipeline() != 0:
            warmed += 1
        if self._ensure_visbuffer_alphamask_pipeline() != 0:
            warmed += 1
        if self._ensure_vsm_alphamask_pipeline() != 0:
            warmed += 1
        if self._ensure_surfcache_pipeline() != 0:
            warmed += 1
        if self._ensure_cluster_cull_pipeline() != 0:
            warmed += 1
        self._ensure_svgf_pipelines()
        if self.pipe_svgf_reproject != 0:
            warmed += 1
        if self.pipe_svgf_atrous != 0:
            warmed += 1
        self._ensure_spec_reblur_pipelines()
        if self.pipe_spec_reblur_temp != 0:
            warmed += 1
        if self.pipe_spec_reblur_atrous != 0:
            warmed += 1
        self._ensure_rt_shadow_pipelines()
        if self.pipe_rt_shadow_trace != 0:
            warmed += 1
        if self.pipe_rt_shadow_filter != 0:
            warmed += 1
        self._ensure_bloom_pipelines()
        if self.pipe_bloom_down != 0:
            warmed += 1
        if self.pipe_bloom_up != 0:
            warmed += 1
        self._ensure_auto_exposure_pipelines()
        if self.pipe_luma_hist != 0:
            warmed += 1
        if self.pipe_adapt_exp != 0:
            warmed += 1
        self._ensure_direct_present_compute_pipelines()
        if self.pipe_display_tonemap_direct != 0:
            warmed += 1
        if self.pipe_ui_overlay_direct != 0:
            warmed += 1
        if include_optional:
            if self._ensure_shade_class_pipeline(AAA_SHADE_CLASS_UNLIT) != 0:
                warmed += 1
            if self._ensure_shade_class_pipeline(AAA_SHADE_CLASS_FOLIAGE_SSS) != 0:
                warmed += 1
            if self._ensure_shade_class_pipeline(AAA_SHADE_CLASS_COMPLEX) != 0:
                warmed += 1
            if self._ensure_dq_skinning_pipeline() != 0:
                warmed += 1
            if self._ensure_vat_crowd_eval_pipeline() != 0:
                warmed += 1
            if self._ensure_terrain_clipmap_eval_pipeline() != 0:
                warmed += 1
            if self._ensure_oit_vol_pipeline() != 0:
                warmed += 1
            if self._ensure_npr_outline_pipeline() != 0:
                warmed += 1
            if self._ensure_npr_cel_pipeline() != 0:
                warmed += 1
            if self._ensure_npr_post_fx_pipeline() != 0:
                warmed += 1
            if self._ensure_glass_refract_pipeline() != 0:
                warmed += 1
            self._ensure_froxel_pipelines()
            if self.pipe_froxel_inject != 0:
                warmed += 1
            if self.pipe_froxel_prefix != 0:
                warmed += 1
            if self.pipe_froxel_march != 0:
                warmed += 1
            self._ensure_particle_pipelines()
            if self.pipe_particle_clear != 0:
                warmed += 1
            if self.pipe_particle_sim != 0:
                warmed += 1
            if self.pipe_particle_comp != 0:
                warmed += 1
            if self._ensure_water_refract_pipeline() != 0:
                warmed += 1
            if self._ensure_bokeh_dof_pipeline() != 0:
                warmed += 1
            if self._ensure_motion_blur_pipeline() != 0:
                warmed += 1
            if self._ensure_scrgb_pack_pipeline() != 0:
                warmed += 1
        if self.vk.pipeline_cache != 0 and self.pso_cache_path.byte_length() > 0:
            ensure_parent_dir_for_file(self.pso_cache_path)
            _ = self.vk.save_pipeline_cache(self.pso_cache_path)
        return warmed

    def readback_tile_classify_counts(self) -> List[Int]:
        """Returns the 5 per-class 8x8 tile counts (`[SKY, UNLIT, STANDARD_PBR, FOLIAGE_SSS, COMPLEX]`)
        populated on GPU by `aaa_tile_classify_shader` during the last readback frame."""
        var out = List[Int](length=AAA_SHADE_CLASS_COUNT, fill=0)
        for i in range(min(AAA_SHADE_CLASS_COUNT, len(self.last_tile_classify_counts))):
            out[i] = self.last_tile_classify_counts[i]
        return out^

    def register_vat_crowd_clip(
        mut self,
        clip: BakedVatCrowdClip,
        template_mesh: NativeMesh,
        material_id: Int,
        max_phase_slots: Int = 8,
    ) -> Int:
        """Uploads a `BakedVatCrowdClip` (`pos_rgba16f` + `nrm_rgba16f`) and pre-allocates `max_phase_slots`
        disjoint deformable vertex/BLAS slots for GPU `vat_crowd_eval_shader` crowd evaluation."""
        if not self.active or clip.desc.vertex_count <= 0 or clip.desc.frame_count <= 0:
            return -1
        var v_need = template_mesh.vertex_count()
        if v_need <= 0 or self.skin_bind_cursor + v_need > AAA_SKIN_MAX_VERTS:
            return -1

        var pos_slot = self.upload_rgba16f_texture(
            clip.pos_rgba16f, clip.desc.vertex_count, clip.desc.frame_count
        )
        var nrm_slot = self.upload_rgba16f_texture(
            clip.nrm_rgba16f, clip.desc.vertex_count, clip.desc.frame_count
        )
        if pos_slot < 0 or nrm_slot < 0:
            return -1

        var reg = _VatRegisteredClip()
        reg.desc = clip.desc
        reg.desc.pos_tex_slot = UInt16(pos_slot)
        reg.desc.nrm_tex_slot = UInt16(nrm_slot)
        reg.material_id = max(0, material_id)
        var n_slots = max(1, min(32, max_phase_slots))
        var bmin = clip.bounds_min
        var bmax = clip.bounds_max
        var ext_r = max(Float32(4.0), (bmax - bmin).length() * Float32(1.5))
        for _ in range(n_slots):
            self.skin_arena.vertex_cursor = self.skin_bind_cursor
            var v_alloc = self.skin_arena.alloc_vertices(v_need)
            var first_slot = v_alloc[0]
            if v_alloc[1] != v_need or first_slot + v_need > AAA_SKIN_MAX_VERTS:
                self.skin_arena.vertex_cursor = self.skin_bind_cursor
                break
            self.skin_bind_cursor = self.skin_arena.vertex_cursor
            var entry = self.add_mesh(
                template_mesh, reg.material_id, build_lods=False, allow_update=True, expand_bounds=ext_r
            )
            if entry.mesh_id >= 0 and entry.mesh_id < len(self.skinned_mesh_flags):
                self.skinned_mesh_flags[entry.mesh_id] = True
                self.skinned_mesh_bind_slots[entry.mesh_id] = first_slot
            reg.slot_mesh_entries.append(entry^)
            reg.slot_skin_bases.append(first_slot)
            reg.slot_last_norm_phase.append(Float32(0.0))

        if len(reg.slot_mesh_entries) == 0:
            return -1

        var cid = len(self.vat_clips)
        self.vat_clips.append(reg^)
        return cid

    def draw_vat_crowd_instance(
        mut self,
        clip_id: Int,
        phase_sec: Float32,
        prev_phase_sec: Float32,
        world_mat: Mat4,
        prev_world_mat: Mat4 = Mat4(),
        material_override: Int = -1,
        uniform_scale: Float32 = 1.0,
        has_prev: Bool = False,
    ):
        """Queues a GPU VAT-deformed crowd instance for the current frame."""
        if clip_id < 0 or clip_id >= len(self.vat_clips):
            return
        self.frame_vat_draws.append(
            _VatDrawRequest(
                clip_id,
                phase_sec,
                prev_phase_sec,
                world_mat.copy(),
                prev_world_mat.copy(),
                material_override,
                uniform_scale,
                has_prev,
            )
        )

    def _build_terrain_clipmap_ring_mesh(self, ring_idx: Int, desc: TerrainClipmapDesc) -> NativeMesh:
        return build_terrain_clipmap_ring_mesh(ring_idx, desc)

    def set_terrain_clipmap(mut self, desc: TerrainClipmapDesc, material_id: Int = -1):
        """Activates concentric GPU terrain clipmap rings evaluated per-frame by `terrain_clipmap_eval_shader`."""
        var mat_id = material_id
        if mat_id < 0 or mat_id >= len(self.materials):
            var tm = AaaMaterial(Vec3(1.0, 1.0, 1.0), Float32(0.75), Float32(0.0))
            mat_id = self.add_material(tm)
            if mat_id < 0:
                mat_id = 0
        self.terrain_clipmap_desc = desc.copy()
        self.terrain_clipmap_desc.ring_count = max(1, min(8, desc.ring_count))
        self.terrain_material_id = mat_id
        self.terrain_ring_meshes.clear()
        self.terrain_ring_origins.clear()
        var expand_h = abs(desc.height_scale_m) + abs(desc.height_offset_m) + Float32(32.0)
        for r in range(self.terrain_clipmap_desc.ring_count):
            var ring_mesh = self._build_terrain_clipmap_ring_mesh(r, self.terrain_clipmap_desc)
            var splat_w = List[UInt32](length=ring_mesh.vertex_count(), fill=0)
            var entry = self.add_splat_mesh(
                ring_mesh, mat_id, splat_w, build_lods=False, allow_update=True, expand_bounds=expand_h
            )
            self.terrain_ring_meshes.append(entry^)
            var orig = self.terrain_clipmap_desc.snapped_ring_origin_xz(self.cam_pos, r)
            self.terrain_ring_origins.append(orig)
        self.terrain_clipmap_active = True
        self.terrain_clipmap_dirty = True
        self.vsm.invalidate_all()

    def clear_terrain_clipmap(mut self):
        self.terrain_clipmap_active = False
        self.terrain_ring_meshes.clear()
        self.terrain_ring_origins.clear()
        self.terrain_clipmap_dirty = False
        self.vsm.invalidate_all()

    # ========================================================================
    # Frame Submission & Execution
    # ========================================================================

    def invalidate_temporal_history(mut self):
        """Call before rendering a camera cut or a discontinuous animation seek."""
        self.has_prev_vp = False
        self.has_prev_cam = False
        self.hiz_valid = False
        self.froxel_valid_frames = 0
        self.spec_reblur_valid_frames = 0
        self.pt_sample_index = 0
        self.pt_accum_state_hash = UInt64(0)
        self.pt_has_prev_cam = False

    def begin_frame(
        mut self,
        cam_pos: Vec3 = Vec3(0.0, 1.5, -5.0),
        cam_target: Vec3 = Vec3(0.0, 0.0, 0.0),
        fov_y_deg: Float32 = 55.0,
        near_z: Float32 = 0.10,
        cam_roll: Float32 = 0.0,
        slot: Int = -1,
        ortho_height: Float32 = 0.0,
        far_z: Float32 = 1000.0,
    ):
        if not self.active or len(self.desc_sets) == 0:
            return  # no Vulkan device (init failed or none present): nothing to set up, `render_frame` is a no-op too
        var cur_slot = slot if (slot >= 0 and slot < len(self.ring_globals)) else (self.frame_index % FRAMES_IN_FLIGHT)
        if cur_slot < len(self.frame_fences) and self.frame_fences[cur_slot] != 0:
            _ = self.vk.wait(self.frame_fences[cur_slot])
            if self.prev_submitted_fence <= self.frame_fences[cur_slot]:
                self.prev_submitted_fence = 0
            self.frame_fences[cur_slot] = 0
        self.staging_ring.reset_slot(self.vk, cur_slot)
        self._flush_slot_retirements(cur_slot)
        if cur_slot < len(self.slot_has_pending_queries) and self.slot_has_pending_queries[cur_slot]:
            self.slot_has_pending_queries[cur_slot] = False
            var q_pairs = self.slot_prof_pairs[cur_slot].copy()
            var q_frame = self.slot_frame_q[cur_slot]
            var q_fidx = self.slot_query_frame_index[cur_slot] if cur_slot < len(self.slot_query_frame_index) else self.frame_index
            var q_ticks = self.slot_query_cpu_ticks[cur_slot] if cur_slot < len(self.slot_query_cpu_ticks) else UInt64(0)
            self.slot_prof_pairs[cur_slot].clear()
            self.slot_frame_q[cur_slot] = -1
            self._read_gpu_timings(q_pairs, q_frame, q_fidx, q_ticks)

        self.desc_set = self.desc_sets[cur_slot]
        for w_i in range(4):
            self.vk.reset_worker_command_pool_slot(cur_slot * 4 + w_i)
        if self.vk.has_transfer_queue() and self.gpu_robust.uploads.transfer_submitted > 0:
            self.gpu_robust.uploads.poll(self.vk)
            var max_xfer = UInt64(0)
            for xf_i in range(len(self.gpu_robust.uploads.transfer_slot_fences)):
                if self.gpu_robust.uploads.transfer_slot_fences[xf_i] > max_xfer:
                    max_xfer = self.gpu_robust.uploads.transfer_slot_fences[xf_i]
            if max_xfer > self.vk.transfer_timeline_value():
                self.vk.set_pending_transfer_wait(max_xfer)
        if self.vk.has_ray_query and len(self.ring_tlas) > cur_slot:
            self.frame_tlas.handle = self.ring_tlas[cur_slot].handle

        self.cam_pos = cam_pos
        var fwd = (cam_target - cam_pos).normalized()
        var basis = aaa_camera_basis(fwd)
        var r0 = basis[0]
        var u0 = basis[1]
        var right = r0
        var up = u0
        if abs(cam_roll) > Float32(0.0001):
            var cr = cos(cam_roll)
            var sr = sin(cam_roll)
            right = (r0 * cr + u0 * sr).normalized()
            up = (u0 * cr - r0 * sr).normalized()
        self.cam_fwd = fwd
        self.cam_right = right
        self.cam_up = up
        if self.ortho_height != ortho_height or (ortho_height > 0 and self.far_z != far_z):
            self.invalidate_temporal_history()
        self.ortho_height = ortho_height
        self.far_z = max(near_z + Float32(0.01), far_z)
        self.fov_y_deg = fov_y_deg
        self.near_z = near_z
        self.frame_instances.clear()
        self.frame_instance_params.clear()
        self.frame_vat_draws.clear()
        if not self.gs3d_direct_mode:
            self.gs3d_frame_draws.clear()
        self.frame_decals.clear()
        self.frame_plumes.clear()
        self.frame_translucent_tris.clear()
        self.frame_particle_emitters.clear()
        self.frame_impostor_draws.clear()
        self.frame_vfx_ribbon_strips.clear()
        self.frame_vfx_mesh_particles.clear()
        self.frame_vfx_sub_emitter_ring = GpuSubEmitterRing()
        self.frame_cluster_lights.clear()
        self.frame_shockwaves.clear()
        self.ui_draw_list.clear()

    def begin_frame(mut self, slot: Int):
        self.begin_frame(Vec3(0.0, 1.5, -5.0), Vec3(0.0, 0.0, 0.0), slot=slot)

    def add_cluster_light(mut self, light: AaaClusterLight):
        if len(self.frame_cluster_lights) < AAA_MAX_CLUSTERED_LIGHTS:
            self.frame_cluster_lights.append(light.copy())

    def draw_instance(
        mut self,
        mesh_id: Int,
        world_mat: Mat4,
        prev_world_mat: Mat4 = Mat4(),
        material_override: Int = -1,
        uniform_scale: Float32 = 1.0,
        has_prev: Bool = False,
        instance_param: Float32 = Float32(0.0),
        flvm_page_slot: Int = -1,
        instance_tint_rgb: Vec3 = Vec3(1.0, 1.0, 1.0),
    ):
        var valid_mesh = (
            mesh_id >= 0
            and mesh_id < len(self.geom.meshes)
            and self.geom.meshes[mesh_id].lod_count > 0  # 0 = removed (`remove_mesh`)
        )
        if len(self.frame_instances) < self.max_instances and (flvm_page_slot >= 0 or valid_mesh):
            var inst = AaaDrawInstance(mesh_id, world_mat, prev_world_mat, material_override, uniform_scale, has_prev)
            inst.flvm_page_slot = flvm_page_slot
            var is_neutral = (
                abs(instance_tint_rgb.x - Float32(1.0)) < Float32(1e-4)
                and abs(instance_tint_rgb.y - Float32(1.0)) < Float32(1e-4)
                and abs(instance_tint_rgb.z - Float32(1.0)) < Float32(1e-4)
            )
            inst.tint_rgb_u24 = UInt32(0) if is_neutral else pack_instance_tint_rgb(instance_tint_rgb)
            self.frame_instances.append(inst^)
            self.frame_instance_params.append(instance_param)

    def draw_batch(mut self, members: List[AaaDrawInstance], start: Int, count: Int):
        if start < 0 or count <= 0 or start > len(members) - count:
            return
        var mesh = members[start].mesh_id
        if mesh < 0 or mesh >= len(self.geom.meshes) or self.geom.meshes[mesh].lod_count == 0:
            return
        var end = start + min(count, self.max_instances - len(self.frame_instances))
        for i in range(start, end):
            self.frame_instances.append(members[i].copy())
            self.frame_instance_params.append(Float32(0.0))

    def draw_volumetric_plume(mut self, plume: AaaVolumetricPlume):
        if len(self.frame_plumes) < AAA_MAX_OIT_PRIMS:
            self.frame_plumes.append(plume.copy())

    def add_decal(mut self, decal: GpuDecalVolume):
        """Queues a 96-byte (`24`-word) projected OBB deferred decal volume for this frame (up to `AAA_MAX_DECALS`)."""
        if len(self.frame_decals) < AAA_MAX_DECALS:
            self.frame_decals.append(decal.copy())

    def get_render_graph_aliasing_metrics(self) -> RgAliasingMetrics:
        """Returns compiled `AaaRenderGraph` transient VRAM aliasing savings and barrier statistics."""
        return self.render_graph.aliasing_metrics()

    def submit_particle_emitter(mut self, emitter: AaaParticleEmitter):
        """Queues a GPU compute particle emitter burst/stream (`PARTICLE_SPARK_STREAK`, `WATER_SPRAY`, `DRIFT_SMOKE`,
        `EXHAUST_PLASMA`, `GENERIC`) for this frame: it spawns `spawn_count` particles, which then live on their own."""
        if len(self.frame_particle_emitters) < AAA_MAX_PARTICLE_EMITTERS and emitter.spawn_count > 0:
            self.frame_particle_emitters.append(emitter.copy())
            self.particles_ever_active = True

    def add_particle_emitter(mut self, emitter: AaaParticleEmitter):
        self.submit_particle_emitter(emitter)

    def add_vfx_ribbon_strip(mut self, strip: GpuRibbonStripDesc):
        """Queues a v6 multi-carrier connected ribbon strip (`VFX_CARRIER_STRIP`) for this frame."""
        if len(self.frame_vfx_ribbon_strips) < AAA_MAX_PARTICLE_EMITTERS:
            self.frame_vfx_ribbon_strips.append(strip.copy())
            self.particles_ever_active = True

    def add_vfx_mesh_particle(mut self, inst: GpuMeshParticleInstance):
        """Queues a v6 instanced mesh particle carrier (`VFX_CARRIER_MESH`) for this frame."""
        if len(self.frame_vfx_mesh_particles) < AAA_MAX_PARTICLE_EMITTERS:
            self.frame_vfx_mesh_particles.append(inst.copy())
            self.particles_ever_active = True

    def add_vfx_sub_emitter_trigger(mut self, trig: GpuSubEmitterTrigger):
        """Queues a v6 GPU sub-emitter ring trigger (`VFX_REL_EMITS` / `VFX_REL_SPAWNS`) for this frame."""
        self.frame_vfx_sub_emitter_ring.push(trig)
        self.particles_ever_active = True

    def _is_instance_alpha_masked(self, di: AaaDrawInstance, mat_final: Int) -> Bool:
        if di.mesh_id >= 0 and di.mesh_id < len(self.mesh_alpha_masked_flags) and self.mesh_alpha_masked_flags[di.mesh_id]:
            return True
        if mat_final >= 0 and mat_final < len(self.materials) and self.materials[mat_final].is_alpha_masked():
            return True
        return False

    def _pack_alphamask_visbuffer_commands(
        mut self, cur_slot: Int, n_inst: Int, tan_x: Float32, tan_y: Float32
    ) -> Tuple[Int, StagingSlice, StagingSlice]:
        return pack_alphamask_visbuffer_commands(
            self.vk,
            self.staging_ring,
            cur_slot,
            n_inst,
            self.max_draws,
            self.render_h,
            self.near_z,
            self.ortho_height,
            self.max_lod_error_px,
            self.cam_pos,
            self.cam_fwd,
            self.cam_right,
            self.cam_up,
            tan_x,
            tan_y,
            self.frame_instances,
            self.geom,
            self.mesh_alpha_masked_flags,
            self.materials,
        )

    def _pack_outline_visbuffer_commands(
        mut self, cur_slot: Int, n_inst: Int, tan_x: Float32, tan_y: Float32
    ) -> Tuple[Int, StagingSlice, StagingSlice]:
        return pack_outline_visbuffer_commands(
            self.vk,
            self.staging_ring,
            cur_slot,
            n_inst,
            self.max_draws,
            self.render_h,
            self.near_z,
            self.ortho_height,
            self.max_lod_error_px,
            self.cam_pos,
            self.cam_fwd,
            self.cam_right,
            self.cam_up,
            tan_x,
            tan_y,
            self.frame_instances,
            self.geom,
            self.skinned_mesh_flags,
            self.cel_materials,
        )

    def ui_prims_word_offset(self, slot: Int) -> Int:
        """Where a frame slot's GPU UI prims live in `buf_post_scratch`: past every per-pixel post
        region (RT shade, water and motion blur stage 8 floats per pixel from word 1024, bloom and
        DoF sit below 1024 + max_pix * 10), so no pass of the frame overwrites them before
        `UiSdfOverlayPass` reads them, and one region per frame in flight, so recording the next
        frame never rewrites prims the GPU is still drawing."""
        var max_pix = max(self.output_w * self.output_h, self.render_w * self.render_h)
        return AAA_POST_UI_PRIMS_BASE_OFFSET + max_pix * 10 + (slot % FRAMES_IN_FLIGHT) * AAA_UI_PRIM_REGION_WORDS

    def _ensure_direct_present_pipelines(mut self, color_fmt: UInt32) -> Bool:
        if color_fmt == 0:
            return False
        if self.present_gfx_format != color_fmt:
            if self.pipe_display_present_gfx != 0:
                self.vk.destroy_pipeline(self.pipe_display_present_gfx)
                self.pipe_display_present_gfx = 0
            if self.pipe_ui_present_gfx != 0:
                self.vk.destroy_pipeline(self.pipe_ui_present_gfx)
                self.pipe_ui_present_gfx = 0
            self.present_gfx_format = color_fmt
        if self.pipe_display_present_gfx == 0:
            self.pipe_display_present_gfx = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                aaa_display_present_vertex_shader(),
                aaa_display_present_fragment_shader(),
                has_color=True,
                color_format=color_fmt,
                depth_format=0,
                depth_test=False,
                depth_write=False,
                cull_mode=CULL_MODE_NONE,
                front_face=FRONT_FACE_CW,
                alpha_blend=False,
            )
        if self.pipe_ui_present_gfx == 0:
            self.pipe_ui_present_gfx = self.vk.create_graphics_pipeline(
                self.pipe_layout,
                aaa_display_present_vertex_shader(),
                aaa_ui_present_fragment_shader(),
                has_color=True,
                color_format=color_fmt,
                depth_format=0,
                depth_test=False,
                depth_write=False,
                cull_mode=CULL_MODE_NONE,
                front_face=FRONT_FACE_CW,
                alpha_blend=True,
            )
        return self.pipe_display_present_gfx != 0 and self.pipe_ui_present_gfx != 0

    @staticmethod
    def _pt_mix_u64(h: UInt64, v: UInt64) -> UInt64:
        var x = h ^ (v + UInt64(0x9E3779B97F4A7C15) + (h << 6) + (h >> 2))
        x ^= x >> 30
        x *= UInt64(0xBF58476D1CE4E5B9)
        x ^= x >> 27
        x *= UInt64(0x94D049BB133111EB)
        x ^= x >> 31
        return x

    @staticmethod
    def _pt_mix_f32(h: UInt64, v: Float32) -> UInt64:
        var b = bitcast[DType.uint32](v)
        if (b & UInt32(0x7FFFFFFF)) == UInt32(0):
            b = UInt32(0)
        return FlintAaaVulkanRenderer._pt_mix_u64(h, UInt64(b))

    @staticmethod
    def _pt_mix_vec3(h: UInt64, v: Vec3) -> UInt64:
        var out = FlintAaaVulkanRenderer._pt_mix_f32(h, v.x)
        out = FlintAaaVulkanRenderer._pt_mix_f32(out, v.y)
        out = FlintAaaVulkanRenderer._pt_mix_f32(out, v.z)
        return out

    def _compute_pt_state_hash(
        self,
        n_inst: Int,
        n_cl_lights: Int,
        cl_hash: UInt64,
        tan_x: Float32,
        tan_y: Float32,
    ) -> UInt64:
        var h = UInt64(0x50545F5354415445)
        h = Self._pt_mix_u64(h, UInt64(self.output_w))
        h = Self._pt_mix_u64(h, UInt64(self.output_h))
        h = Self._pt_mix_u64(h, UInt64(n_inst))
        h = Self._pt_mix_u64(h, UInt64(n_cl_lights))
        h = Self._pt_mix_u64(h, cl_hash)
        h = Self._pt_mix_u64(h, UInt64(len(self.materials)))
        h = Self._pt_mix_u64(h, UInt64(self.pt_material_epoch))

        h = Self._pt_mix_vec3(h, self.cam_pos)
        h = Self._pt_mix_vec3(h, self.cam_fwd)
        h = Self._pt_mix_vec3(h, self.cam_right)
        h = Self._pt_mix_vec3(h, self.cam_up)
        h = Self._pt_mix_f32(h, self.fov_y_deg)
        h = Self._pt_mix_f32(h, self.ortho_height)
        h = Self._pt_mix_f32(h, self.near_z)
        h = Self._pt_mix_f32(h, self.far_z)
        h = Self._pt_mix_f32(h, tan_x)
        h = Self._pt_mix_f32(h, tan_y)

        h = Self._pt_mix_vec3(h, self.sun_dir)
        h = Self._pt_mix_vec3(h, self.sun_radiance)
        h = Self._pt_mix_f32(h, self.sun_angular_radius)
        h = Self._pt_mix_f32(h, self.ibl_intensity)
        h = Self._pt_mix_f32(h, self.exposure)
        h = Self._pt_mix_vec3(h, self.solid_background)
        h = Self._pt_mix_u64(h, UInt64(1) if self.hdri_active else UInt64(0))
        h = Self._pt_mix_u64(h, UInt64(1) if self.hdri_show_background else UInt64(0))
        h = Self._pt_mix_u64(h, UInt64(self.hdri_equirect_slot + 1))
        h = Self._pt_mix_f32(h, self.hdri_rotation_deg)

        h = Self._pt_mix_f32(h, self.cloud_coverage)
        h = Self._pt_mix_vec3(h, self.cloud_wind_offset)
        h = Self._pt_mix_f32(h, self.cloud_altitude_km)
        h = Self._pt_mix_f32(h, self.cloud_thickness_km)
        h = Self._pt_mix_f32(h, self.star_intensity)
        h = Self._pt_mix_vec3(h, self.sky_zenith_clear)
        h = Self._pt_mix_vec3(h, self.sky_horizon_clear)

        h = Self._pt_mix_u64(h, UInt64(self.pt_max_bounces))
        h = Self._pt_mix_f32(h, self.pt_aperture_fstop)
        h = Self._pt_mix_f32(h, self.pt_focus_distance_m)
        h = Self._pt_mix_f32(h, self.pt_shutter_seconds)
        h = Self._pt_mix_u64(h, UInt64(self.pt_samples_per_pixel))

        var check_inst = min(n_inst, len(self.frame_instances))
        for i in range(check_inst):
            ref di = self.frame_instances[i]
            h = Self._pt_mix_u64(h, UInt64(di.mesh_id + 1))
            h = Self._pt_mix_u64(h, UInt64(di.material_override + 2))
            for k in range(16):
                h = Self._pt_mix_f32(h, di.world_mat.values[k])
        for m_i in range(len(self.materials)):
            ref mat = self.materials[m_i]
            h = Self._pt_mix_vec3(h, mat.base_color)
            h = Self._pt_mix_f32(h, mat.roughness)
            h = Self._pt_mix_f32(h, mat.metallic)
            h = Self._pt_mix_vec3(h, mat.emissive)
            h = Self._pt_mix_f32(h, mat.opacity)
            h = Self._pt_mix_f32(h, mat.alpha_cutoff)
        return h

    def render_frame(mut self, capture_readback: Bool = False, force_readback: Bool = False) -> Bool:
        if not self.active:
            return False
        if not self._robust_frame_tick():
            return False

        # Deferred readback: retire the previous frame first (no-op in the default synchronous mode). Waiting here,
        # before any host write, keeps every single-instance HOST_VISIBLE buffer race-free (Phase A).
        var t_wait0 = get_time()
        self._retire_pending_frame()
        var t_pack0 = get_time()
        self.last_cpu_prev_wait_ms = (t_pack0 - t_wait0) * 1000.0

        _ = self.streamer.tick_streaming_budget()

        var cur_slot = self.frame_index % FRAMES_IN_FLIGHT
        if cur_slot < len(self.frame_fences) and self.frame_fences[cur_slot] != 0:
            _ = self.vk.wait(self.frame_fences[cur_slot])
            if self.prev_submitted_fence <= self.frame_fences[cur_slot]:
                self.prev_submitted_fence = 0
            self.frame_fences[cur_slot] = 0
        self.staging_ring.reset_slot(self.vk, cur_slot)
        self._flush_slot_retirements(cur_slot)
        self.last_async_compute_submits = 0
        if cur_slot < len(self.slot_has_pending_queries) and self.slot_has_pending_queries[cur_slot]:
            self.slot_has_pending_queries[cur_slot] = False
            var q_pairs = self.slot_prof_pairs[cur_slot].copy()
            var q_frame = self.slot_frame_q[cur_slot]
            var q_fidx = self.slot_query_frame_index[cur_slot] if cur_slot < len(self.slot_query_frame_index) else self.frame_index
            var q_ticks = self.slot_query_cpu_ticks[cur_slot] if cur_slot < len(self.slot_query_cpu_ticks) else UInt64(0)
            self.slot_prof_pairs[cur_slot].clear()
            self.slot_frame_q[cur_slot] = -1
            self._read_gpu_timings(q_pairs, q_frame, q_fidx, q_ticks)

        var do_readback = capture_readback or force_readback or self.force_readback or (self.vk.swapchain == 0)

        # Acquire swapchain image BEFORE staging or `vkBeginCommandBuffer` so `OUT_OF_DATE`/`SUBOPTIMAL`
        # triggers swapchain recreation and target resize before recording any GPU work.
        # Soft `VK_SUBOPTIMAL_KHR` at unchanged dimensions is rate-limited to avoid 58-66 ms per-frame stalls
        # on Wayland fractional-scaling compositors; hard `OUT_OF_DATE` / dimension changes recreate immediately.
        var skipped_before = self.vk.skipped
        var img_idx = NO_IMAGE
        if self.vk.swapchain != 0:
            if self.swapchain_out_of_date:
                self.vk.wait_idle()
                if not self.vk.robust.device_lost:
                    _ = self.vk.create_swapchain(
                        self.vk.swapchain_width,
                        self.vk.swapchain_height,
                        prefer_mailbox=self.vk.robust.prefer_mailbox,
                        prefer_hdr10=self.vk.robust.prefer_hdr10,
                        old_swapchain=UInt64(self.vk.swapchain),
                        prefer_immediate=self.vk.robust.prefer_immediate,
                    )
                    self.last_suboptimal_recreate_sec = get_time()
                    if (
                        self.vk.swapchain_width > 0
                        and self.vk.swapchain_height > 0
                        and (self.vk.swapchain_width != self.output_w or self.vk.swapchain_height != self.output_h)
                    ):
                        _ = self.resize(self.vk.swapchain_width, self.vk.swapchain_height)
                    self.swapchain_out_of_date = False
                    self.vk.swapchain_out_of_date = False
            var sc_before = self.vk.swapchain
            img_idx = self.vk.acquire_image(cur_slot)
            if img_idx == NO_IMAGE:
                self.swapchain_out_of_date = True
                if (
                    self.vk.swapchain != 0
                    and not self.vk.robust.device_lost
                    and self.vk.swapchain_width > 0
                    and self.vk.swapchain_height > 0
                ):
                    if self.vk.swapchain_width != self.output_w or self.vk.swapchain_height != self.output_h:
                        _ = self.resize(self.vk.swapchain_width, self.vk.swapchain_height)
                    if self.vk.swapchain != sc_before:
                        img_idx = self.vk.acquire_image(cur_slot)
                        if img_idx != NO_IMAGE:
                            self.swapchain_out_of_date = False
                            self.vk.swapchain_out_of_date = False
                if img_idx == NO_IMAGE and not do_readback:
                    return True
            elif self.vk.swapchain_out_of_date:
                var dim_changed = (
                    self.vk.swapchain_width != self.output_w or self.vk.swapchain_height != self.output_h
                )
                if dim_changed or self.vk.skipped > skipped_before or (get_time() - self.last_suboptimal_recreate_sec >= 0.5):
                    self.swapchain_out_of_date = True
                else:
                    self.vk.swapchain_out_of_date = False

        self._bind_render_graph_persistent_buffers(cur_slot)
        var defer_this = self.deferred_readback and (not capture_readback) and self.vk.swapchain == 0
        if defer_this and cur_slot > 0 and len(self.readback_extra) < cur_slot:
            while len(self.readback_extra) < FRAMES_IN_FLIGHT - 1:
                var rb = self.vk.create_buffer(self.buf_ldr_readback.size, local=False, cpu_reads=True)
                if rb.cpu_address == 0:
                    break
                _ = external_call["memset", Int](rb.cpu_address, Int32(0), rb.size)
                self.readback_extra.append(rb^)
            if len(self.readback_extra) < cur_slot:
                defer_this = False
        var rb_slot = cur_slot if defer_this else 0
        self.desc_set = self.desc_sets[cur_slot]
        for w_i in range(4):
            self.vk.reset_worker_command_pool_slot(cur_slot * 4 + w_i)
        if self.vk.has_transfer_queue() and self.gpu_robust.uploads.transfer_submitted > 0:
            self.gpu_robust.uploads.poll(self.vk)
            var max_xfer = UInt64(0)
            for xf_i in range(len(self.gpu_robust.uploads.transfer_slot_fences)):
                if self.gpu_robust.uploads.transfer_slot_fences[xf_i] > max_xfer:
                    max_xfer = self.gpu_robust.uploads.transfer_slot_fences[xf_i]
            if max_xfer > self.vk.transfer_timeline_value():
                self.vk.set_pending_transfer_wait(max_xfer)
        if self.vk.has_ray_query and len(self.ring_tlas) > cur_slot:
            self.frame_tlas.handle = self.ring_tlas[cur_slot].handle

        # F18 Pre-Resolve: VAT Crowd phase quantization + Terrain Clipmap ring origin snapping
        var vat_eval_tasks = List[_VatEvalDispatch]()
        if len(self.frame_vat_draws) > 0:
            var vat_slot_used = List[List[Int]]()
            var vat_slot_phase = List[List[Float32]]()
            var vat_slot_prev_phase = List[List[Float32]]()
            for c_i in range(len(self.vat_clips)):
                var ns = len(self.vat_clips[c_i].slot_mesh_entries)
                vat_slot_used.append(List[Int](length=ns, fill=0))
                vat_slot_phase.append(List[Float32](length=ns, fill=Float32(-1.0)))
                vat_slot_prev_phase.append(List[Float32](length=ns, fill=Float32(-1.0)))

            for v_i in range(len(self.frame_vat_draws)):
                ref vd = self.frame_vat_draws[v_i]
                var cid = vd.clip_id
                if cid < 0 or cid >= len(self.vat_clips):
                    continue
                ref vc = self.vat_clips[cid]
                var n_slots = len(vc.slot_mesh_entries)
                if n_slots <= 0:
                    continue
                var dur = max(Float32(1e-4), vc.desc.duration_sec)
                var norm_c: Float32
                var norm_p: Float32
                if vc.desc.looping:
                    var tc = vd.phase_sec - floor(vd.phase_sec / dur) * dur
                    var tp = vd.prev_phase_sec - floor(vd.prev_phase_sec / dur) * dur
                    norm_c = min(Float32(1.0), max(Float32(0.0), tc / dur))
                    norm_p = min(Float32(1.0), max(Float32(0.0), tp / dur))
                else:
                    norm_c = min(Float32(1.0), max(Float32(0.0), vd.phase_sec / dur))
                    norm_p = min(Float32(1.0), max(Float32(0.0), vd.prev_phase_sec / dur))
                var base_slot = min(n_slots - 1, Int(floor(norm_c * Float32(n_slots))))
                var chosen = base_slot
                for probe in range(n_slots):
                    var cand = (base_slot + probe) % n_slots
                    if (
                        vat_slot_used[cid][cand] == 0
                        or (
                            abs(vat_slot_phase[cid][cand] - norm_c) < Float32(1e-4)
                            and abs(vat_slot_prev_phase[cid][cand] - norm_p) < Float32(1e-4)
                        )
                    ):
                        chosen = cand
                        break
                if vat_slot_used[cid][chosen] == 0:
                    vat_slot_used[cid][chosen] = 1
                    vat_slot_phase[cid][chosen] = norm_c
                    vat_slot_prev_phase[cid][chosen] = norm_p
                    var me_v = vc.slot_mesh_entries[chosen].copy()
                    var prev_b = AAA_SKIN_PREV_POS_BASE + vc.slot_skin_bases[chosen] * 3
                    vat_eval_tasks.append(
                        _VatEvalDispatch(
                            cid,
                            me_v.mesh_id,
                            me_v.first_vertex,
                            min(vc.desc.vertex_count, me_v.vertex_count),
                            prev_b,
                            norm_c,
                            norm_p,
                        )
                    )
                var draw_mid = vc.slot_mesh_entries[chosen].mesh_id
                var vd_wm = vd.world_mat.copy()
                var vd_pwm = vd.prev_world_mat.copy()
                var vd_mo = vd.material_override
                var vd_us = vd.uniform_scale
                var vd_hp = vd.has_prev
                self.draw_instance(
                    draw_mid,
                    vd_wm,
                    vd_pwm,
                    vd_mo,
                    vd_us,
                    vd_hp,
                )

        var terrain_eval_rings = List[Tuple[Int, Int, Int, Int, Float32, Float32, Float32]]()
        if self.terrain_clipmap_active and len(self.terrain_ring_meshes) > 0:
            var r_lim = min(len(self.terrain_ring_meshes), self.terrain_clipmap_desc.ring_count)
            var any_ring_shifted = False
            for r in range(r_lim):
                var orig = self.terrain_clipmap_desc.snapped_ring_origin_xz(self.cam_pos, r)
                var prev_orig = orig
                if r < len(self.terrain_ring_origins):
                    prev_orig = self.terrain_ring_origins[r]
                else:
                    while len(self.terrain_ring_origins) <= r:
                        self.terrain_ring_origins.append(orig)
                var shifted = (
                    abs(orig[0] - prev_orig[0]) > Float32(1e-4)
                    or abs(orig[1] - prev_orig[1]) > Float32(1e-4)
                    or self.terrain_clipmap_dirty
                )
                if shifted:
                    self.terrain_ring_origins[r] = orig
                    any_ring_shifted = True
                ref re = self.terrain_ring_meshes[r]
                if shifted:
                    terrain_eval_rings.append(
                        (r, re.mesh_id, re.first_vertex, re.vertex_count, self.terrain_clipmap_desc.ring_cell_size(r), orig[0], orig[1])
                    )
                var cur_m = Mat4()
                cur_m.values[12] = orig[0]
                cur_m.values[14] = orig[1]
                var prv_m = cur_m.copy()
                self.draw_instance(
                    re.mesh_id, cur_m, prv_m, self.terrain_material_id, Float32(1.0), True
                )
            if any_ring_shifted:
                self.vsm.invalidate_all()
            self.terrain_clipmap_dirty = False

        var use_ext_instances = (
            self.ext_instances_vk_buffer != 0
            and self.ext_instances_count > 0
            and self.ext_instances_mesh_id >= 0
            and self.ext_instances_mesh_id < len(self.geom.meshes)
        )
        var n_inst = 0 if use_ext_instances else len(self.frame_instances)
        if not self.unpacked_gpu_synced and (n_inst > 0 or use_ext_instances):
            var want_rt_unpacked = (
                self.vk.has_ray_query
                and (
                    self.enable_rt_shadows
                    or self.enable_rt_reflections
                    or self.enable_rt_gi
                    or self.enable_restir_di
                    or self.enable_restir_gi
                    or self.enable_neural_nrc
                    or (self.enable_water_plane and not self.furnace_white_dome)
                    or self.enable_path_tracer
                    or len(self.glass_materials) > 0
                )
            )
            var can_packed_vsm = (
                self.sota_shadow.gpu_pages
                and self.sota_shadow_gpu.ready
                and self.sota_shadow_gpu.has_packed_pipes()
                and self.enable_packed_meshlets
                and self._ensure_packed_meshlet_pipelines()
            )
            var want_vsm_unpacked = (
                self.enable_vsm
                and (not can_packed_vsm)
                and not self.furnace_white_dome
                and not self.enable_path_tracer
            )
            var want_unpacked_frame = (
                want_rt_unpacked
                or want_vsm_unpacked
                or (not self.enable_packed_meshlets)
                or (not self.sota_geom.use_cull())
                or use_ext_instances
                or len(self.frame_vat_draws) > 0
                or self.terrain_clipmap_active
                or len(self.surface_shaders) > 0
            )
            if not want_unpacked_frame:
                for ui_i in range(n_inst):
                    ref udi = self.frame_instances[ui_i]
                    if udi.flvm_page_slot >= 0 or udi.mesh_id < 0 or udi.mesh_id >= len(self.geom.meshes):
                        continue
                    var um = self.geom.meshes[udi.mesh_id].material_id if udi.material_override < 0 else udi.material_override
                    if (
                        udi.batched
                        or (udi.mesh_id < len(self.skinned_mesh_flags) and self.skinned_mesh_flags[udi.mesh_id])
                        or self._is_instance_alpha_masked(udi, um)
                        or self.raster_fallbacks.is_alpha_blend_material(um)
                        or (len(self.cel_materials) > 0 and self.is_cel_outlined_material(um))
                    ):
                        want_unpacked_frame = True
                        break
            if want_unpacked_frame:
                _ = self._ensure_unpacked_geometry_materialized(build_missing_blas=want_rt_unpacked)
        self.scratch_sc_tri_counts.clear()
        var sc_cursor = AAA_SURFCACHE_MAX_INSTANCES  # Reserve entries `[0..4095]` for up to 4,096 instance headers
        var sc_inst_count = min(AAA_SURFCACHE_MAX_INSTANCES, n_inst)
        var sc_total_cap = AAA_SURFCACHE_MAX_INSTANCES + self.max_surfcache_tris

        # 1. Stage Instance SSBO + 1D 2-Word Meshlet Worklist + Surface-Cache Headers + TLAS Instance Records
        var sl_inst = StagingSlice()
        if n_inst > 0:
            sl_inst = self.staging_ring.alloc(self.vk, cur_slot, n_inst * AAA_INSTANCE_WORDS * 4)
        var sl_sc = StagingSlice()
        var sc_hdr_cnt = sc_inst_count
        if sc_hdr_cnt > 0:
            sl_sc = self.staging_ring.alloc(self.vk, cur_slot, sc_hdr_cnt * 16)
        var sl_as = StagingSlice()
        if self.vk.has_ray_query and n_inst > 0:
            sl_as = self.staging_ring.alloc(self.vk, cur_slot, n_inst * 64)

        self.sota_e.begin_frame()
        var worklist_count = 0
        self.scratch_instanced_draws.clear()
        if use_ext_instances:
            ref ext_me = self.geom.meshes[self.ext_instances_mesh_id]
            if ext_me.meshlet_count > 0:
                self.scratch_instanced_draws.append(
                    _InstancedVisDraw(
                        0,
                        min(self.ext_instances_count, Int(AAA_MAX_PACKED_INSTANCES)),
                        ext_me.first_meshlet,
                        ext_me.meshlet_count,
                    )
                )
        var frame_has_glass = False
        var tlas_topo_hash = UInt64(14695981039346656037) ^ UInt64(n_inst) ^ (UInt64(len(self.mesh_blas)) << UInt64(24))
        self.raster_fallbacks.clear_frame()
        self.last_flvm_instances_emitted = 0
        var rf_cam = self.cam_pos
        for i in range(n_inst):
            ref di = self.frame_instances[i]
            if di.flvm_page_slot >= 0:
                # Streamed FLVM page-pool instance (#003/#065): tag `AAA_INSTANCE_FLVM_PAGE_BIT` in `w39`,
                # encode resident page slot in `w32`, and emit 1 FLVM page work-item for `sota_cluster_cull_shader`.
                var mat_flvm = di.material_override if di.material_override >= 0 else 0
                if sl_inst.cpu_address != 0:
                    var dst = sl_inst.cpu_address + i * AAA_INSTANCE_WORDS * 4
                    for k in range(16):
                        put_float(dst + k * 4, di.world_mat.values[k])
                        put_float(dst + (16 + k) * 4, di.prev_world_mat.values[k])
                    var inst_param_flvm = self.frame_instance_params[i] if i < len(self.frame_instance_params) else Float32(0.0)
                    put_float(dst + AAA_INSTANCE_PARAM_WORD * 4, inst_param_flvm)
                    put32(dst + AAA_INSTANCE_TINT_WORD * 4, di.tint_rgb_u24)
                    put32(dst + 32 * 4, UInt32(di.flvm_page_slot))
                    put32(dst + 33 * 4, UInt32(1))
                    put32(dst + 34 * 4, UInt32(mat_flvm & 0xFFFF))
                    put_float(dst + 35 * 4, di.uniform_scale)
                    put32(dst + 36 * 4, UInt32(0))
                    put32(dst + 37 * 4, UInt32(0))
                    put32(dst + 38 * 4, UInt32(0))
                    put32(dst + 39 * 4, UInt32(mat_flvm & 0xFFFF) | AAA_INSTANCE_FLVM_PAGE_BIT)
                worklist_count += 1
                self.last_flvm_instances_emitted += 1
                if i < AAA_SURFCACHE_MAX_INSTANCES:
                    self.scratch_sc_tri_counts.append(0)
                    if sl_sc.cpu_address != 0:
                        var sc_hdr = sl_sc.cpu_address + i * 16
                        put32(sc_hdr + 0, UInt32(0xFFFFFF))
                        put32(sc_hdr + 4, UInt32(0))
                        put32(sc_hdr + 8, UInt32(0))
                        put32(sc_hdr + 12, UInt32(0))
                if self.vk.has_ray_query and sl_as.cpu_address != 0:
                    _ = external_call["memset", Int](sl_as.cpu_address + i * 64, Int32(0), 64)
                continue
            if di.mesh_id < 0 or di.mesh_id >= len(self.geom.meshes):
                # Impostor-only or placeholder instance: populate world/prev matrices in `ring_instances`
                # with `gpu_cull_ml_count = 0`, invalid surface-cache header, and zeroed RT instance record.
                if sl_inst.cpu_address != 0:
                    var dst = sl_inst.cpu_address + i * AAA_INSTANCE_WORDS * 4
                    for k in range(16):
                        put_float(dst + k * 4, di.world_mat.values[k])
                        put_float(dst + (16 + k) * 4, di.prev_world_mat.values[k])
                    var inst_param_p = self.frame_instance_params[i] if i < len(self.frame_instance_params) else Float32(0.0)
                    put_float(dst + AAA_INSTANCE_PARAM_WORD * 4, inst_param_p)
                    put32(dst + AAA_INSTANCE_TINT_WORD * 4, di.tint_rgb_u24)
                    put32(dst + 32 * 4, UInt32(0))
                    put32(dst + 33 * 4, UInt32(0))
                    var mat_ov_imp = UInt32(0xFFFF) if di.material_override < 0 else UInt32(di.material_override & 0xFFFF)
                    put32(dst + 34 * 4, mat_ov_imp)
                    put_float(dst + 35 * 4, di.uniform_scale)
                    put32(dst + 36 * 4, UInt32(0))
                    put32(dst + 37 * 4, UInt32(0))
                    put32(dst + 38 * 4, UInt32(0))
                    put32(dst + 39 * 4, mat_ov_imp & UInt32(0xFFFF))
                if i < AAA_SURFCACHE_MAX_INSTANCES:
                    self.scratch_sc_tri_counts.append(0)
                    if sl_sc.cpu_address != 0:
                        var sc_hdr = sl_sc.cpu_address + i * 16
                        put32(sc_hdr + 0, UInt32(0xFFFFFF))
                        put32(sc_hdr + 4, UInt32(0))
                        put32(sc_hdr + 8, UInt32(0))
                        put32(sc_hdr + 12, UInt32(0))
                if self.vk.has_ray_query and sl_as.cpu_address != 0:
                    _ = external_call["memset", Int](sl_as.cpu_address + i * 64, Int32(0), 64)
                continue
            ref me = self.geom.meshes[di.mesh_id]
            var mat_final = me.material_id if di.material_override < 0 else di.material_override
            var is_am_inst = self._is_instance_alpha_masked(di, mat_final)
            var is_sk_rf = di.mesh_id < len(self.skinned_mesh_flags) and self.skinned_mesh_flags[di.mesh_id]
            var is_blend_inst = not is_am_inst and not is_sk_rf and self.raster_fallbacks.is_alpha_blend_material(mat_final)
            var is_outline_inst = (
                not self.furnace_white_dome
                and not is_am_inst
                and not is_blend_inst
                and len(self.cel_materials) > 0
                and self.is_cel_outlined_material(mat_final)
            )
            if is_am_inst:
                self.sota_e.frame_alpha_instances += 1
            if is_outline_inst:
                self.sota_e.frame_outline_instances += 1
            if is_blend_inst:
                self.raster_fallbacks.add_blend_draw(i, me.first_index, me.triangle_count, mat_final, di.world_mat, rf_cam)
            elif not is_sk_rf:
                self.raster_fallbacks.add_shadow_caster(i, me.first_index, me.triangle_count)
            var is_glass_inst = len(self.glass_materials) > 0 and self.is_glass_material(mat_final)
            if is_glass_inst:
                frame_has_glass = True
            var is_ds = (di.mesh_id < len(self.mesh_double_sided_flags) and self.mesh_double_sided_flags[di.mesh_id]) or is_am_inst
            var opaque = not is_am_inst and not is_blend_inst and i <= Int(AAA_MAX_PACKED_INSTANCES)
            var is_batched_inst = (
                opaque
                and di.batched
                and me.lod_count == 1
                and me.meshlet_count > 0
                and me.first_meshlet + me.meshlet_count - 1 < Int(AAA_MAX_PACKED_MESHLET_ID)
            )
            # Zero GPU-cull meshlet_count (word 33) for batched/blended instances so single-path `SotaGeometryGpu`
            # skips them cleanly without double-drawing!
            var gpu_cull_ml_count = 0 if (is_batched_inst or is_blend_inst) else me.meshlet_count
            var rt_first_index = me.first_index
            var rt_blas_da = UInt64(0)
            var rt_used_proxy = False
            if self.vk.has_ray_query and sl_as.cpu_address != 0 and di.mesh_id < len(self.mesh_blas):
                var d_cam_inst = (
                    Vec3(di.world_mat.values[12], di.world_mat.values[13], di.world_mat.values[14]) - self.cam_pos
                ).length()
                var sel = self.bvh_mgr.select_blas_for_instance(
                    di.mesh_id, self.mesh_blas[di.mesh_id].device_address, me.first_index, d_cam_inst
                )
                rt_blas_da = sel[0]
                rt_first_index = sel[1]
                rt_used_proxy = sel[2]
            if sl_inst.cpu_address != 0:
                var dst = sl_inst.cpu_address + i * AAA_INSTANCE_WORDS * 4
                for k in range(16):
                    put_float(dst + k * 4, di.world_mat.values[k])
                    put_float(dst + (16 + k) * 4, di.prev_world_mat.values[k])
                var inst_param_i = self.frame_instance_params[i] if i < len(self.frame_instance_params) else Float32(0.0)
                put_float(dst + AAA_INSTANCE_PARAM_WORD * 4, inst_param_i)
                put32(dst + AAA_INSTANCE_TINT_WORD * 4, di.tint_rgb_u24)
                put32(dst + 32 * 4, UInt32(me.first_meshlet))
                put32(dst + 33 * 4, UInt32(gpu_cull_ml_count))
                var is_sk = di.mesh_id < len(self.skinned_mesh_flags) and self.skinned_mesh_flags[di.mesh_id]
                var inst_fl = UInt32(0x00010000) if is_sk else UInt32(0)
                var mat_ov = UInt32(0xFFFF) if di.material_override < 0 else UInt32(di.material_override & 0xFFFF)
                put32(dst + 34 * 4, inst_fl | mat_ov)
                put_float(dst + 35 * 4, di.uniform_scale)
                var sk_slot = self.skinned_mesh_bind_slots[di.mesh_id] if (is_sk and di.mesh_id < len(self.skinned_mesh_bind_slots)) else 0
                put32(dst + 36 * 4, UInt32(sk_slot))
                put32(dst + 37 * 4, UInt32(me.first_vertex))
                put32(dst + 38 * 4, UInt32(rt_first_index))
                var cutoff = Float32(0.5)
                var opacity = Float32(1)
                if mat_final >= 0 and mat_final < len(self.materials):
                    cutoff = self.materials[mat_final].alpha_cutoff
                    opacity = self.materials[mat_final].opacity
                var cutoff_bits = (pack_instance_alpha_cutoff(cutoff, opacity) & ~SOTA_E_INSTANCE_OUTLINE_BIT) if is_am_inst else UInt32(0)
                put32(
                    dst + 39 * 4,
                    UInt32(mat_final & 0xFFFF)
                    | ((UInt32(1) if is_ds else UInt32(0)) << 16)
                    | ((UInt32(1) if is_am_inst else UInt32(0)) << 17)
                    | (AAA_INSTANCE_GLASS_BIT if is_glass_inst else UInt32(0))
                    | (SOTA_E_INSTANCE_OUTLINE_BIT if is_outline_inst else UInt32(0))
                    | cutoff_bits,
                )
            if is_batched_inst:
                # Hardware clips and depth-tests the fixed-resolution meshlets. Palette changes
                # stay in the instance buffer; only a break in mesh or instance IDs splits a draw.
                var append_run = True
                if self.scratch_instanced_draws:
                    ref last = self.scratch_instanced_draws[len(self.scratch_instanced_draws) - 1]
                    if last.first_meshlet == me.first_meshlet and last.first_instance + last.instance_count == i:
                        last.instance_count += 1
                        append_run = False
                if append_run:
                    self.scratch_instanced_draws.append(_InstancedVisDraw(i, 1, me.first_meshlet, me.meshlet_count))
            elif opaque and me.meshlet_count > 0:
                worklist_count += me.meshlet_count
            var my_sc_base = 0xFFFFFF
            if i < AAA_SURFCACHE_MAX_INSTANCES:
                var sc_tris = min(me.triangle_count, AAA_SURFCACHE_MAX_MESH_TRIS)
                if sc_tris > 0 and sc_cursor + sc_tris <= sc_total_cap:
                    my_sc_base = sc_cursor
                    sc_cursor += sc_tris
                    self.scratch_sc_tri_counts.append(sc_tris)
                    if sl_sc.cpu_address != 0:
                        var sc_hdr = sl_sc.cpu_address + i * 16
                        put32(sc_hdr + 0, UInt32(my_sc_base))
                        put32(sc_hdr + 4, UInt32(me.first_index))
                        put32(sc_hdr + 8, UInt32(sc_tris))
                        put32(sc_hdr + 12, UInt32(mat_final))
                else:
                    self.scratch_sc_tri_counts.append(0)
                    if sl_sc.cpu_address != 0:
                        var sc_hdr = sl_sc.cpu_address + i * 16
                        put32(sc_hdr + 0, UInt32(0xFFFFFF))
                        put32(sc_hdr + 4, UInt32(0))
                        put32(sc_hdr + 8, UInt32(0))
                        put32(sc_hdr + 12, UInt32(0))

            if self.vk.has_ray_query and sl_as.cpu_address != 0 and di.mesh_id < len(self.mesh_blas):
                var proxy_b = UInt64(1) if rt_used_proxy else UInt64(0)
                var inst_flags = (UInt64(1) if is_am_inst else UInt64(0)) | (UInt64(2) if is_glass_inst else UInt64(0))
                var inst_mix = (UInt64(di.mesh_id & 0xFFFFF) << UInt64(20)) ^ (inst_flags << UInt64(1)) ^ proxy_b
                tlas_topo_hash = (tlas_topo_hash ^ inst_mix) * UInt64(1099511628211)
                write_vk_as_instance_64b(
                    sl_as.cpu_address + i * 64,
                    di.world_mat,
                    0xFFFFFF if rt_used_proxy else my_sc_base,
                    rt_blas_da,
                    cull_disable=True,
                    alpha_masked=is_am_inst,
                    glass=is_glass_inst,
                )

        # Stage 6-Way OIT Volumetric Plumes into per-frame staging buffer (copied on GPU timeline to avoid CPU-GPU race!)
        var oit_plume_copy_bytes = 0
        if len(self.frame_plumes) > 0:
            var oit_w = List[UInt32]()
            for pl in self.frame_plumes:
                pl.append_words(oit_w)
            oit_plume_copy_bytes = min(len(oit_w) * 4, AAA_MAX_OIT_PRIMS * 16 * 4)
            if oit_plume_copy_bytes > 0:
                _ = external_call["memcpy", Int](
                    self.ring_oit_staging[cur_slot].cpu_address, Int(oit_w.unsafe_ptr()), oit_plume_copy_bytes
                )
            _ = len(oit_w)

        # 2. Upload Camera + Light + VSM + SH9 Globals SSBO
        var aspect = Float32(self.render_w) / Float32(max(1, self.render_h))
        var fov_rad = self.fov_y_deg * Float32(3.14159265 / 180.0)
        var tan_y = self.ortho_height * Float32(0.5) if self.ortho_height > 0 else tan(fov_rad * Float32(0.5))
        var tan_x = tan_y * aspect
        var view_m = _build_camera_view_col_major(self.cam_pos, self.cam_fwd, self.cam_right, self.cam_up)
        var proj_m = make_reverse_z_perspective(fov_rad, aspect, self.near_z)
        if self.ortho_height > 0:
            proj_m[0] = Float32(1.0) / tan_x
            proj_m[5] = Float32(1.0) / tan_y
            proj_m[10] = -Float32(1.0) / (self.far_z - self.near_z)
            proj_m[11] = 0.0
            proj_m[14] = self.far_z / (self.far_z - self.near_z)
            proj_m[15] = 1.0
        var vp_m = _mat4_mul_col_major(proj_m, view_m)
        var camera_cut = not self.has_prev_vp
        if camera_cut:
            self.prev_view_proj = vp_m.copy()
            self.has_prev_vp = True

        var base_vsm_ext = max(Float32(1.0), self.vsm_ortho_half_extent)
        var light_vp = make_ortho_directional_light_vp(
            self.sun_dir, self.vsm_scene_center, base_vsm_ext
        )
        self.vsm_cascade_matrices = compute_vsm_cascade_matrices(
            self.sun_dir, self.cam_pos, base_vsm_ext
        )
        var use_vsm_casc_frame = (
            self.enable_vsm_clipmap_cascades and len(self.vsm_cascade_matrices) >= VSM_CASCADE_COUNT
        )
        if use_vsm_casc_frame:
            light_vp = self.vsm_cascade_matrices[0].copy()

        # True 16-phase radical-inverse Halton (2, 3) sub-pixel TSR jitter across ALL `tsr_scale` values (including native 1.0x!)
        var jx_px_cur = Float32(0.0)
        var jy_px_cur = Float32(0.0)
        var jx_clip = Float32(0.0)
        var jy_clip = Float32(0.0)
        var mip_bias = Float32(0.0)
        if (
            self.tsr_history_weight > Float32(0.01)
            and not self.furnace_white_dome
            and not (self.enable_path_tracer and self.vk.has_ray_query)
        ):
            var hj = halton_2_3_jitter_px(self.frame_index)
            jx_px_cur = hj[0]
            jy_px_cur = hj[1]
            jx_clip = (jx_px_cur * Float32(2.0)) / Float32(self.render_w)
            jy_clip = (jy_px_cur * Float32(2.0)) / Float32(self.render_h)
            mip_bias = tsr_v4_mip_bias(
                Float32(self.render_w) / Float32(max(1, self.output_w)),
                extra_bias=Float32(-0.42),
            )

        var sl_glob = self.staging_ring.alloc(self.vk, cur_slot, AAA_GLOBALS_TOTAL_WORDS * 4)
        var g_addr = sl_glob.cpu_address
        if g_addr == 0:
            return False
        _ = external_call["memset", Int](g_addr, Int32(0), sl_glob.size)
        for k in range(16):
            put_float(g_addr + k * 4, vp_m[k])
            put_float(g_addr + (16 + k) * 4, self.prev_view_proj[k])
            put_float(g_addr + (56 + k) * 4, light_vp[k])
        put_float(g_addr + AAA_ORTHO_HEIGHT_WORD * 4, self.ortho_height)
        put_float(g_addr + AAA_CAMERA_FAR_WORD * 4, self.far_z)
        put_float(g_addr + AAA_BACKGROUND_WORD * 4, -(1 + self.solid_background.x) if self.solid_background.x >= 0 else Float32(0))
        put_float(g_addr + (AAA_BACKGROUND_WORD + 1) * 4, self.solid_background.y)
        put_float(g_addr + (AAA_BACKGROUND_WORD + 2) * 4, self.solid_background.z)
        put_float(g_addr + 32 * 4, self.cam_pos.x)
        put_float(g_addr + 33 * 4, self.cam_pos.y)
        put_float(g_addr + 34 * 4, self.cam_pos.z)
        put_float(g_addr + 35 * 4, self.near_z)
        put_float(g_addr + 36 * 4, self.cam_fwd.x)
        put_float(g_addr + 37 * 4, self.cam_fwd.y)
        put_float(g_addr + 38 * 4, self.cam_fwd.z)
        put_float(g_addr + 39 * 4, tan_x)
        put_float(g_addr + 40 * 4, self.cam_right.x)
        put_float(g_addr + 41 * 4, self.cam_right.y)
        put_float(g_addr + 42 * 4, self.cam_right.z)
        put_float(g_addr + 43 * 4, tan_y)
        put_float(g_addr + 44 * 4, self.cam_up.x)
        put_float(g_addr + 45 * 4, self.cam_up.y)
        put_float(g_addr + 46 * 4, self.cam_up.z)
        put_float(g_addr + 47 * 4, self.exposure)
        put_float(g_addr + 48 * 4, self.sun_dir.x)
        put_float(g_addr + 49 * 4, self.sun_dir.y)
        put_float(g_addr + 50 * 4, self.sun_dir.z)
        put_float(g_addr + 51 * 4, self.sun_angular_radius)
        var shadow_cone = self.sun_shadow_softness if self.sun_shadow_softness >= Float32(0.0) else self.sun_angular_radius
        put_float(g_addr + AAA_GLOBALS_SHADOW_CONE_WORD * 4, tan(min(Float32(0.2), shadow_cone)))
        var n_glass = min(AAA_MAX_GLASS_MATERIALS, len(self.glass_materials))
        put32(g_addr + AAA_GLOBALS_GLASS_COUNT_WORD * 4, UInt32(n_glass))
        var glass_tr_sum = Float32(0.0)
        for g_i in range(n_glass):
            var g_words = List[UInt32](capacity=AAA_GLASS_ENTRY_WORDS)
            self.glass_materials[g_i].append_words(g_words)
            for g_w in range(AAA_GLASS_ENTRY_WORDS):
                put32(g_addr + (AAA_GLOBALS_GLASS_TABLE_WORD + g_i * AAA_GLASS_ENTRY_WORDS + g_w) * 4, g_words[g_w])
            glass_tr_sum += self.glass_materials[g_i].shadow_transmittance()
        put_float(g_addr + AAA_GLOBALS_GLASS_SHADOW_WORD * 4, glass_tr_sum / Float32(max(1, n_glass)))
        put_float(g_addr + 52 * 4, Float32(0.0) if self.furnace_white_dome else self.sun_radiance.x)
        put_float(g_addr + 53 * 4, Float32(0.0) if self.furnace_white_dome else self.sun_radiance.y)
        put_float(g_addr + 54 * 4, Float32(0.0) if self.furnace_white_dome else self.sun_radiance.z)
        put_float(g_addr + 55 * 4, self.ibl_intensity)
        for k in range(9):
            put_float(g_addr + (72 + k * 3 + 0) * 4, self.sh9_irradiance[k].x)
            put_float(g_addr + (72 + k * 3 + 1) * 4, self.sh9_irradiance[k].y)
            put_float(g_addr + (72 + k * 3 + 2) * 4, self.sh9_irradiance[k].z)

        self.raster_fallbacks.plan_local_shadows(
            self.frame_cluster_lights, self.cam_pos, self.vk.has_ray_query, not self.furnace_white_dome and n_inst > 0
        )
        self.last_local_vsm_regions = len(self.raster_fallbacks.shadow_regions)
        if (
            self.last_local_vsm_regions == 0
            and len(self.frame_cluster_lights) > 0
            and not self.furnace_white_dome
            and n_inst > 0
        ):
            self.last_local_vsm_regions = allocate_local_light_vsm_regions(self.frame_cluster_lights, 8)
        var n_cl_lights = len(self.frame_cluster_lights)
        var cl_hash = UInt64(0)
        var sl_clust = StagingSlice()
        if n_cl_lights > 0:
            var cl_words = List[UInt32](capacity=n_cl_lights * 16)
            for cl_i in range(n_cl_lights):
                self.frame_cluster_lights[cl_i].append_words(cl_words)
            for cw_i in range(len(cl_words)):
                cl_hash = Self._pt_mix_u64(cl_hash, UInt64(cl_words[cw_i]))
            var cl_bytes = (AAA_CLUSTER_LIGHTS_BASE + len(cl_words)) * 4
            sl_clust = self.staging_ring.alloc(self.vk, cur_slot, cl_bytes)
            if sl_clust.cpu_address != 0:
                var cl_addr = sl_clust.cpu_address
                var far_z_cl = max(self.near_z + Float32(1.0), self.cluster_far_z)
                put32(cl_addr + 0 * 4, UInt32(n_cl_lights))
                put_float(cl_addr + 1 * 4, self.near_z)
                put_float(cl_addr + 2 * 4, far_z_cl)
                put_float(cl_addr + 3 * 4, log2(far_z_cl / max(Float32(1e-4), self.near_z)))
                put_float(cl_addr + 4 * 4, tan_x)
                put_float(cl_addr + 5 * 4, tan_y)
                put_float(cl_addr + 6 * 4, self.ortho_height)
                _ = external_call[
                    "memcpy", Int
                ](cl_addr + AAA_CLUSTER_LIGHTS_BASE * 4, Int(cl_words.unsafe_ptr()), len(cl_words) * 4)
            _ = len(cl_words)

        var max_pix_frame = max(self.output_w * self.output_h, self.render_w * self.render_h)
        var run_pathtrace = (
            self.enable_path_tracer
            and not self.furnace_white_dome
            and self.vk.has_ray_query
            and self._ensure_pathtrace_resources(max_pix_frame)
        )
        var pt_reset = False
        var pt_sample_idx = 0
        var pt_accum_off = self.layout_pathtrace_accum
        var pt_hist_out_off = (max_pix_frame * 20) if (self.frame_index & 1) == 0 else (max_pix_frame * 16)
        var pt_flags = UInt32(0)
        var pt_focal_len_m = max(Float32(0.01), self.camera_optics.focal_length_mm * Float32(0.001))
        var pt_lens_radius_m = Float32(0.0)
        var pt_shutter_frac = Float32(0.0)
        if run_pathtrace:
            var pt_state_h = self._compute_pt_state_hash(n_inst, n_cl_lights, cl_hash, tan_x, tan_y)
            if not self.pt_freeze_accum_reset:
                if self.pt_frames_executed == 0 or pt_state_h != self.pt_accum_state_hash:
                    self.pt_sample_index = 0
                    pt_reset = True
                self.pt_accum_state_hash = pt_state_h
            else:
                pt_reset = self.pt_sample_index == 0
            pt_sample_idx = max(0, self.pt_sample_index)
            pt_flags |= AAA_PT_FLAG_ACTIVE
            if n_inst > 0:
                pt_flags |= AAA_PT_FLAG_HAS_TLAS
            if (
                self.ortho_height <= Float32(0.0)
                and self.pt_aperture_fstop > Float32(0.0)
                and self.pt_aperture_fstop < Float32(64.0)
                and self.pt_focus_distance_m > Float32(0.05)
            ):
                pt_lens_radius_m = (Float32(0.5) * pt_focal_len_m) / max(Float32(0.7), self.pt_aperture_fstop)
            if pt_lens_radius_m > Float32(1e-6):
                pt_flags |= AAA_PT_FLAG_DOF_ENABLED
            if self.ortho_height > Float32(0.0):
                pt_flags |= AAA_PT_FLAG_ORTHO
            if pt_reset:
                pt_flags |= AAA_PT_FLAG_RESET_ACCUM
            if (not self.pt_freeze_accum_reset) and self.pt_shutter_seconds > Float32(1e-5) and self.pt_has_prev_cam:
                pt_flags |= AAA_PT_FLAG_CAM_SHUTTER_INTERP
                pt_shutter_frac = min(Float32(1.0), self.pt_shutter_seconds * Float32(60.0))
            if self.pt_adaptive_sem_tol > Float32(0.0):
                pt_flags |= AAA_PT_FLAG_ADAPTIVE_SEM

        var want_restir_di_live = (
            self.enable_restir_di
            and n_cl_lights > 0
            and not self.furnace_white_dome
            and not run_pathtrace
            and n_inst > 0
        )
        var want_restir_gi_live = (
            self.enable_restir_gi and not self.furnace_white_dome and not run_pathtrace and n_inst > 0
        )
        var want_neural_nrc_live = (
            self.enable_neural_nrc and not self.furnace_white_dome and not run_pathtrace and n_inst > 0
        )
        var want_cloud_shadow_live = (
            self.cloud_coverage > Float32(0.01)
            and self.cloud_shadow_strength > Float32(0.001)
            and not self.furnace_white_dome
            and not run_pathtrace
        )
        var want_fft_ocean_live = (
            self.enable_water_plane
            and self.enable_fft_ocean
            and not self.furnace_white_dome
            and not run_pathtrace
        )
        var want_2dgs_live = (
            self.enable_2dgs_surfels
            and self.surfel_2dgs_count > 0
            and not self.furnace_white_dome
            and not run_pathtrace
        )
        var want_caustics_rt_live = (
            self.enable_rt_caustics and not self.furnace_white_dome and not run_pathtrace
        )
        var want_weather_surface_live = (
            self.enable_weather_surface and not self.furnace_white_dome and not run_pathtrace
        )
        var need_bet_f_hist = (
            want_restir_di_live
            or want_restir_gi_live
            or want_neural_nrc_live
            or want_cloud_shadow_live
            or want_fft_ocean_live
            or want_2dgs_live
            or want_caustics_rt_live
            or want_weather_surface_live
        )
        if need_bet_f_hist:
            if not self._ensure_bet_f_history_capacity(max_pix_frame):
                want_restir_di_live = False
                want_restir_gi_live = False
                want_neural_nrc_live = False
                want_cloud_shadow_live = False
                want_fft_ocean_live = False
                want_2dgs_live = False
                want_caustics_rt_live = False
                want_weather_surface_live = False
        if want_restir_gi_live or want_neural_nrc_live:
            if not self._ensure_restir_gi_nrc_resources(max_pix_frame, want_neural_nrc_live):
                want_restir_gi_live = False
                want_neural_nrc_live = False
        if want_restir_di_live:
            self._ensure_restir_di_pipelines()
            if self.pipe_restir_di_init == 0:
                want_restir_di_live = False
        if want_cloud_shadow_live:
            if self._ensure_cloud_shadow_pipeline() == 0:
                want_cloud_shadow_live = False
        if want_fft_ocean_live:
            if not self._ensure_fft_ocean_pipelines():
                want_fft_ocean_live = False
        if want_2dgs_live:
            if not self._ensure_2dgs_pipelines():
                want_2dgs_live = False
        var want_3dgs_live = (
            self.enable_3dgs_splats
            and self.gs3d_count > 0
            and len(self.gs3d_frame_draws) > 0
            and not self.furnace_white_dome
            and not run_pathtrace
        )
        if want_3dgs_live:
            var need_c = max(1, self.gs3d_cloud_count)
            for di in range(len(self.gs3d_frame_draws)):
                if self.gs3d_frame_draws[di][0] + 1 > need_c:
                    need_c = self.gs3d_frame_draws[di][0] + 1
            if not self._ensure_3dgs_resources(self.gs3d_count, need_c):
                want_3dgs_live = False
        if want_caustics_rt_live:
            if not self._ensure_caustics_rt_pipelines():
                want_caustics_rt_live = False
        if want_weather_surface_live:
            if not self._ensure_weather_surface_pipelines():
                want_weather_surface_live = False

        var r_flags: UInt32 = 0
        if self.enable_vsm and not self.furnace_white_dome and not run_pathtrace:
            r_flags |= AAA_FLAG_VSM
        if self.vk.has_ray_query and not self.furnace_white_dome and n_inst > 0:
            if self.enable_rt_shadows:
                r_flags |= AAA_FLAG_RT_SHADOWS
                if self.enable_restir_di:
                    r_flags |= AAA_FLAG_RESTIR_DI
            if self.enable_rt_reflections:
                r_flags |= AAA_FLAG_RT_REFLECTIONS
            if self.enable_rt_gi:
                r_flags |= AAA_FLAG_RT_SURFACE_GI
        if want_restir_di_live:
            r_flags |= AAA_FLAG_RESTIR_DI
        if want_restir_gi_live:
            r_flags |= AAA_FLAG_RESTIR_GI
        if want_neural_nrc_live:
            r_flags |= AAA_FLAG_NEURAL_NRC
        if self.furnace_white_dome:
            r_flags |= AAA_FLAG_FURNACE_WHITE_DOME
        if frame_has_glass:
            r_flags |= AAA_FLAG_GLASS
        if n_cl_lights > 0 and not self.furnace_white_dome:
            r_flags |= AAA_FLAG_CLUSTERED_LIGHTS
        if self.enable_aerial_perspective and not self.furnace_white_dome:
            r_flags |= AAA_FLAG_AERIAL_PERSPECTIVE
        put32(g_addr + 99 * 4, r_flags)
        put32(g_addr + 100 * 4, UInt32(self.frame_index))
        put_float(g_addr + 101 * 4, jx_clip)
        put_float(g_addr + 102 * 4, jy_clip)
        put_float(g_addr + 103 * 4, Float32(self.env_mip_levels - 1))
        put_float(g_addr + 104 * 4, self.aerial_sigma_ext.x)
        put_float(g_addr + 105 * 4, self.aerial_sigma_ext.y)
        put_float(g_addr + 106 * 4, self.aerial_sigma_ext.z)
        put_float(g_addr + 107 * 4, self.aerial_mie_g)
        put_float(g_addr + 108 * 4, self.aerial_r_term.x)
        put_float(g_addr + 109 * 4, self.aerial_r_term.y)
        put_float(g_addr + 110 * 4, self.aerial_r_term.z)
        put_float(g_addr + 111 * 4, Float32(1.0))
        put_float(g_addr + 112 * 4, self.aerial_m_term.x)
        put_float(g_addr + 113 * 4, self.aerial_m_term.y)
        put_float(g_addr + 114 * 4, self.aerial_m_term.z)
        var eff_vig = (
            Float32(0.0)
            if self.furnace_white_dome
            else (
                self.camera_optics.vignette_intensity
                if self.camera_optics.use_physical_lens
                else self.camera_lens.vignette_strength
            )
        )
        put_float(g_addr + 115 * 4, eff_vig)
        put_float(g_addr + 116 * 4, self.bloom_intensity)
        put_float(g_addr + 117 * 4, self.camera_optics.focus_distance_m)
        put_float(g_addr + 118 * 4, camera_optics_coc_scale_px(self.camera_optics, self.output_h))
        put32(g_addr + 119 * 4, UInt32(1) if (self.enable_auto_exposure and not self.furnace_white_dome) else UInt32(0))

        # Extended v2 AAA Globals (`b_globals[120..155]`): Froxel Volumetrics, Weather, Water, TSR v3 & Grading
        var prev_c = self.prev_cam_pos if self.has_prev_cam else self.cam_pos
        var cam_vel = (self.cam_pos - prev_c) * Float32(60.0)
        put_float(g_addr + 120 * 4, prev_c.x)
        put_float(g_addr + 121 * 4, prev_c.y)
        put_float(g_addr + 122 * 4, prev_c.z)
        var eff_time = self.external_scene_time_sec if self.external_scene_time_sec >= Float32(0.0) else self.scene_time_sec
        put_float(g_addr + 123 * 4, eff_time)
        put_float(g_addr + 124 * 4, Float32(0.0) if self.furnace_white_dome else self.weather_wetness)
        put_float(g_addr + 125 * 4, Float32(0.0) if self.furnace_white_dome else self.rain_intensity)
        put_float(g_addr + 126 * 4, Float32(0.0) if self.furnace_white_dome else self.windshield_rain)
        put_float(g_addr + 127 * 4, mip_bias)
        put_float(g_addr + 128 * 4, self.wind_velocity.x)
        put_float(g_addr + 129 * 4, self.wind_velocity.y)
        put_float(g_addr + 130 * 4, self.wind_velocity.z)
        put_float(g_addr + 131 * 4, max(self.near_z + Float32(2.0), self.froxel_far_z))
        put_float(
            g_addr + 132 * 4,
            Float32(0.0) if (self.furnace_white_dome or not self.enable_froxel_fog) else max(Float32(0.0), self.fog_density),
        )
        put_float(g_addr + 133 * 4, max(Float32(0.001), self.fog_height_falloff))
        put_float(g_addr + 134 * 4, max(Float32(-0.90), min(Float32(0.95), self.fog_anisotropy_g)))
        put_float(g_addr + 135 * 4, self.fog_base_height_y)
        put_float(g_addr + 136 * 4, self.fog_albedo.x)
        put_float(g_addr + 137 * 4, self.fog_albedo.y)
        put_float(g_addr + 138 * 4, self.fog_albedo.z)
        put_float(g_addr + 139 * 4, Float32(0.0) if self.furnace_white_dome else self.glare_streak_strength)
        put_float(g_addr + 140 * 4, self.water_level_y)
        put_float(g_addr + 141 * 4, self.water_absorption_rgb.x)
        put_float(g_addr + 142 * 4, self.water_absorption_rgb.y)
        put_float(g_addr + 143 * 4, self.water_absorption_rgb.z)
        put_float(g_addr + 144 * 4, self.water_bounds_min_xz[0])
        put_float(g_addr + 145 * 4, self.water_bounds_min_xz[1])
        put_float(g_addr + 146 * 4, self.water_bounds_max_xz[0])
        put_float(g_addr + 147 * 4, self.water_bounds_max_xz[1])
        put32(g_addr + AAA_GLOBALS_WATER_SHAPE_WORD * 4, UInt32(1) if self.water_elliptical else UInt32(0))
        put_float(g_addr + (AAA_GLOBALS_WATER_SHAPE_WORD + 1) * 4, self.water_wave_scale)
        put_float(g_addr + (AAA_GLOBALS_WATER_SHAPE_WORD + 2) * 4, self.water_foam_band)
        put_float(g_addr + (AAA_GLOBALS_WATER_SHAPE_WORD + 3) * 4, self.water_foam)
        put_float(g_addr + 148 * 4, self.min_auto_exposure)
        put_float(g_addr + 149 * 4, self.max_auto_exposure)
        put_float(g_addr + 150 * 4, self.motion_blur_shutter)
        put_float(g_addr + 151 * 4, jx_px_cur)
        put_float(g_addr + 152 * 4, jy_px_cur)
        put_float(g_addr + 153 * 4, cam_vel.x)
        put_float(g_addr + 154 * 4, cam_vel.y)
        put_float(g_addr + 155 * 4, cam_vel.z)

        # Extended v3 Flagship Sky Globals (`b_globals[156..166]` & `[224..225]`): Nubis 3D Clouds + Blackbody Starfield/Moon
        put_float(g_addr + 156 * 4, Float32(0.0) if self.furnace_white_dome else max(Float32(0.0), min(Float32(1.0), self.cloud_coverage)))
        put_float(g_addr + 157 * 4, self.cloud_wind_offset.x)
        put_float(g_addr + 158 * 4, self.cloud_wind_offset.y)
        put_float(g_addr + 159 * 4, self.cloud_wind_offset.z)
        put_float(g_addr + AAA_GLOBALS_CLOUD_ALTITUDE_WORD * 4, self.cloud_altitude_km)
        put_float(g_addr + AAA_GLOBALS_CLOUD_THICKNESS_WORD * 4, self.cloud_thickness_km)
        put_float(g_addr + 160 * 4, Float32(0.0) if self.furnace_white_dome else max(Float32(0.0), self.star_intensity))
        put_float(g_addr + 161 * 4, self.sky_zenith_clear.x)
        put_float(g_addr + 162 * 4, self.sky_zenith_clear.y)
        put_float(g_addr + 163 * 4, self.sky_zenith_clear.z)
        put_float(g_addr + 164 * 4, self.sky_horizon_clear.x)
        put_float(g_addr + 165 * 4, self.sky_horizon_clear.y)
        put_float(g_addr + 166 * 4, self.sky_horizon_clear.z)

        # Equirectangular HDRI Skydome Globals (`b_globals[216..223]`)
        if self.hdri_active and not self.furnace_white_dome:
            var hdri_flags: UInt32 = AAA_HDRI_FLAG_ACTIVE
            if self.hdri_show_background:
                hdri_flags |= AAA_HDRI_FLAG_SHOW_BACKGROUND
            var safe_rot = self.hdri_rotation_deg if isfinite(self.hdri_rotation_deg) else Float32(0.0)
            var rot_rad = Float64(safe_rot) * (3.141592653589793 / 180.0)
            var slot_u32 = (
                UInt32(self.hdri_equirect_slot)
                if (self.hdri_equirect_slot >= 0 and self.hdri_equirect_slot < AAA_MAX_BINDLESS)
                else UInt32(0xFFFFFFFF)
            )
            put32(g_addr + (AAA_GLOBALS_HDRI_WORD + 0) * 4, hdri_flags)
            put32(g_addr + (AAA_GLOBALS_HDRI_WORD + 1) * 4, slot_u32)
            put_float(g_addr + (AAA_GLOBALS_HDRI_WORD + 2) * 4, safe_rot / Float32(360.0))
            put_float(g_addr + (AAA_GLOBALS_HDRI_WORD + 3) * 4, Float32(1.0) / Float32(max(1, self.hdri_equirect_width)))
            put_float(g_addr + (AAA_GLOBALS_HDRI_WORD + 4) * 4, Float32(1.0) / Float32(max(1, self.hdri_equirect_height)))
            put_float(g_addr + (AAA_GLOBALS_HDRI_WORD + 5) * 4, Float32(cos(rot_rad)))
            put_float(g_addr + (AAA_GLOBALS_HDRI_WORD + 6) * 4, Float32(sin(rot_rad)))
            put32(g_addr + (AAA_GLOBALS_HDRI_WORD + 7) * 4, UInt32(0))
        else:
            for hw in range(8):
                put32(g_addr + (AAA_GLOBALS_HDRI_WORD + hw) * 4, UInt32(0))

        # Coupled Volumetric CloudShadowMap, 2-Cascade Choppy FFT Ocean, Shoreline Wetness & ReSTIR DI/GI Globals
        if want_cloud_shadow_live:
            var cs_ext = max(Float32(16.0), self.cloud_shadow_extent_m)
            put_float(g_addr + (AAA_GLOBALS_CLOUD_SHADOW_WORD + 0) * 4, self.cam_pos.x - cs_ext * Float32(0.5))
            put_float(g_addr + (AAA_GLOBALS_CLOUD_SHADOW_WORD + 1) * 4, self.cam_pos.z - cs_ext * Float32(0.5))
            put_float(g_addr + (AAA_GLOBALS_CLOUD_SHADOW_WORD + 2) * 4, Float32(1.0) / cs_ext)
            put_float(g_addr + (AAA_GLOBALS_CLOUD_SHADOW_WORD + 3) * 4, max(Float32(0.0), min(Float32(1.0), self.cloud_shadow_strength)))
            put32(g_addr + (AAA_GLOBALS_CLOUD_SHADOW_META_WORD + 0) * 4, UInt32(self.layout_cloud_shadow_off))
            put32(g_addr + (AAA_GLOBALS_CLOUD_SHADOW_META_WORD + 1) * 4, UInt32(max(8, self.cloud_shadow_dim)))
        else:
            put_float(g_addr + (AAA_GLOBALS_CLOUD_SHADOW_WORD + 3) * 4, Float32(0.0))
            put32(g_addr + (AAA_GLOBALS_CLOUD_SHADOW_META_WORD + 0) * 4, UInt32(0))
            put32(g_addr + (AAA_GLOBALS_CLOUD_SHADOW_META_WORD + 1) * 4, UInt32(0))

        if want_fft_ocean_live:
            put32(g_addr + (AAA_GLOBALS_FFT_OCEAN_WORD + 0) * 4, UInt32(1))
            put32(g_addr + (AAA_GLOBALS_FFT_OCEAN_WORD + 1) * 4, UInt32(self.layout_fft_c0_surf))
            put32(g_addr + (AAA_GLOBALS_FFT_OCEAN_WORD + 2) * 4, UInt32(self.layout_fft_c1_surf))
            put32(g_addr + (AAA_GLOBALS_FFT_OCEAN_WORD + 3) * 4, UInt32(max(16, self.fft_ocean_n)))
            put_float(g_addr + (AAA_GLOBALS_FFT_OCEAN_WORD + 4) * 4, Float32(1.0) / max(Float32(1.0), self.fft_ocean_cfg.cascade0_length_m))
            put_float(g_addr + (AAA_GLOBALS_FFT_OCEAN_WORD + 5) * 4, Float32(1.0) / max(Float32(1.0), self.fft_ocean_cfg.cascade1_length_m))
            put_float(g_addr + (AAA_GLOBALS_FFT_OCEAN_WORD + 6) * 4, self.fft_ocean_cfg.choppiness)
        else:
            put32(g_addr + (AAA_GLOBALS_FFT_OCEAN_WORD + 0) * 4, UInt32(0))
        put_float(g_addr + AAA_GLOBALS_SHORE_WET_WORD * 4, Float32(0.0) if self.furnace_white_dome else max(Float32(0.0), self.shoreline_wet_band_m))
        put32(g_addr + (AAA_GLOBALS_RESTIR_WORD + 0) * 4, UInt32(1) if want_restir_di_live else UInt32(0))
        put32(g_addr + (AAA_GLOBALS_RESTIR_WORD + 1) * 4, UInt32(1) if (want_restir_gi_live or want_neural_nrc_live) else UInt32(0))

        # Extended v5 4-Cascade VSM Globals (`b_globals[167..215]` — `0..166` untouched!):
        put32(g_addr + VSM_GLOBALS_CASCADE_FLAG_WORD * 4, UInt32(1) if use_vsm_casc_frame else UInt32(0))
        if use_vsm_casc_frame:
            for k in range(16):
                put_float(g_addr + (VSM_GLOBALS_CASCADE_1_WORD + k) * 4, self.vsm_cascade_matrices[1][k])
                put_float(g_addr + (VSM_GLOBALS_CASCADE_2_WORD + k) * 4, self.vsm_cascade_matrices[2][k])
                put_float(g_addr + (VSM_GLOBALS_CASCADE_3_WORD + k) * 4, self.vsm_cascade_matrices[3][k])

        # Extended v5.1 Anime NPR Cel, Stylized 3D Mesh VFX, Chromatic Shockwaves & Manga Impact Frame Globals
        var n_cel = 0 if self.furnace_white_dome else min(AAA_MAX_CEL_MATERIALS, len(self.cel_materials))
        put32(g_addr + AAA_GLOBALS_CEL_COUNT_WORD * 4, UInt32(n_cel))
        for c_i in range(n_cel):
            var c_words = List[UInt32](capacity=AAA_CEL_ENTRY_WORDS)
            self.cel_materials[c_i].append_words(c_words)
            for c_w in range(AAA_CEL_ENTRY_WORDS):
                put32(g_addr + (AAA_GLOBALS_CEL_TABLE_WORD + c_i * AAA_CEL_ENTRY_WORDS + c_w) * 4, c_words[c_w])

        var n_vfx = 0 if self.furnace_white_dome else min(AAA_MAX_VFX_MATERIALS, len(self.vfx_materials))
        put32(g_addr + AAA_GLOBALS_VFX_COUNT_WORD * 4, UInt32(n_vfx))
        for v_i in range(n_vfx):
            var v_words = List[UInt32](capacity=AAA_VFX_ENTRY_WORDS)
            self.vfx_materials[v_i].append_words(v_words)
            for v_w in range(AAA_VFX_ENTRY_WORDS):
                put32(g_addr + (AAA_GLOBALS_VFX_TABLE_WORD + v_i * AAA_VFX_ENTRY_WORDS + v_w) * 4, v_words[v_w])

        var n_sw = 0 if self.furnace_white_dome else min(AAA_MAX_SHOCKWAVES, len(self.frame_shockwaves))
        put32(g_addr + AAA_GLOBALS_SHOCKWAVE_COUNT_WORD * 4, UInt32(n_sw))
        for s_i in range(n_sw):
            var s_words = List[UInt32](capacity=AAA_SHOCKWAVE_WORDS)
            self.frame_shockwaves[s_i].append_words(s_words)
            for s_w in range(AAA_SHOCKWAVE_WORDS):
                put32(g_addr + (AAA_GLOBALS_SHOCKWAVE_TABLE_WORD + s_i * AAA_SHOCKWAVE_WORDS + s_w) * 4, s_words[s_w])

        var imp_blend = Float32(0.0) if self.furnace_white_dome else self.impact_frame.blend
        put_float(g_addr + AAA_GLOBALS_IMPACT_PAPER_GAIN_WORD * 4, self.impact_frame.paper_gain)
        put_float(g_addr + (AAA_GLOBALS_IMPACT_FRAME_WORD + 0) * 4, imp_blend)
        put_float(g_addr + (AAA_GLOBALS_IMPACT_FRAME_WORD + 1) * 4, self.impact_frame.center_u)
        put_float(g_addr + (AAA_GLOBALS_IMPACT_FRAME_WORD + 2) * 4, self.impact_frame.center_v)
        put_float(g_addr + (AAA_GLOBALS_IMPACT_FRAME_WORD + 3) * 4, self.impact_frame.luma_threshold)
        put_float(g_addr + (AAA_GLOBALS_IMPACT_FRAME_WORD + 4) * 4, self.impact_frame.streak_strength)
        var signed_acc = -self.impact_frame.accent_width if self.impact_frame.invert_polarity else self.impact_frame.accent_width
        put_float(g_addr + (AAA_GLOBALS_IMPACT_FRAME_WORD + 5) * 4, signed_acc)
        put_float(g_addr + (AAA_GLOBALS_IMPACT_FRAME_WORD + 6) * 4, self.impact_frame.ink_color.x)
        put_float(g_addr + (AAA_GLOBALS_IMPACT_FRAME_WORD + 7) * 4, self.impact_frame.ink_color.y)
        put_float(g_addr + (AAA_GLOBALS_IMPACT_FRAME_WORD + 8) * 4, self.impact_frame.ink_color.z)
        put_float(g_addr + (AAA_GLOBALS_IMPACT_FRAME_WORD + 9) * 4, self.impact_frame.accent_color.x)
        put_float(g_addr + (AAA_GLOBALS_IMPACT_FRAME_WORD + 10) * 4, self.impact_frame.accent_color.y)
        put_float(g_addr + (AAA_GLOBALS_IMPACT_FRAME_WORD + 11) * 4, self.impact_frame.accent_color.z)

        # Projected OBB Deferred Decals (`GpuDecalVolume`, ring-buffered in `buf_globals[3008..3783]`)
        var n_dec = min(AAA_MAX_DECALS, len(self.frame_decals))
        put32(g_addr + AAA_GLOBALS_DECAL_COUNT_WORD * 4, UInt32(n_dec))
        for d_i in range(n_dec):
            var d_words = self.frame_decals[d_i].pack_words()
            var d_base = AAA_GLOBALS_DECAL_TABLE_WORD + d_i * GPU_DECAL_VOLUME_WORDS
            for d_w in range(GPU_DECAL_VOLUME_WORDS):
                put32(g_addr + (d_base + d_w) * 4, d_words[d_w])

        # F18 Terrain Clipmap Globals (`b_globals[3784..3815]`)
        if self.terrain_clipmap_active:
            var tc_words = self.terrain_clipmap_desc.pack_words()
            for tw in range(len(tc_words)):
                put32(g_addr + (AAA_GLOBALS_TERRAIN_CLIPMAP_WORD + tw) * 4, tc_words[tw])
            put32(g_addr + AAA_GLOBALS_TERRAIN_META_WORD * 4, UInt32(1))
            for r in range(min(8, len(self.terrain_ring_origins))):
                put_float(g_addr + (AAA_GLOBALS_TERRAIN_ORIGINS_WORD + r * 2 + 0) * 4, self.terrain_ring_origins[r][0])
                put_float(g_addr + (AAA_GLOBALS_TERRAIN_ORIGINS_WORD + r * 2 + 1) * 4, self.terrain_ring_origins[r][1])
        else:
            put32(g_addr + AAA_GLOBALS_TERRAIN_META_WORD * 4, UInt32(0))

        # Live Audio-Reactive Telemetry (`BIND_AAA_GLOBALS[3816..3831]` -> `u_audio[4]`)
        for ai in range(min(16, len(self.audio_telemetry_words))):
            put_float(g_addr + (AAA_GLOBALS_AUDIO_TELEMETRY_WORD + ai) * 4, self.audio_telemetry_words[ai])

        # Opt-in Post-OETF 32^3 `.cube` 3D LUT (`BIND_AAA_GLOBALS[3832..3834]`, 0 by default -> bit-exact goldens)
        var eff_lut_flags = UInt32(0) if self.furnace_white_dome else (self.lut3d_flags & LUT3D_FLAG_ENABLE)
        put32(g_addr + AAA_GLOBALS_LUT3D_FLAGS_WORD * 4, eff_lut_flags)
        put32(
            g_addr + AAA_GLOBALS_LUT3D_SLOT_WORD * 4,
            UInt32(self.lut3d_slot) if self.lut3d_slot >= 0 else UInt32(0xFFFF),
        )
        put_float(g_addr + AAA_GLOBALS_LUT3D_INTENSITY_WORD * 4, self.lut3d_intensity)

        # Live `ShaderParamBlock` UBOs (`BIND_AAA_GLOBALS[3839..4095]` — NEVER zeroed when active!)
        var param_mask: UInt32 = UInt32(0)
        var n_sh_slots = min(SHADER_PARAM_MAX_SLOTS, min(len(self.surface_shader_params), len(self.surface_shader_params_live)))
        for sh_i in range(n_sh_slots):
            if self.surface_shader_params_live[sh_i]:
                param_mask |= UInt32(1) << UInt32(sh_i)
                var p_words = self.surface_shader_params[sh_i].pack_words()
                var base_p = AAA_GLOBALS_SHADER_PARAMS_WORD + sh_i * SHADER_PARAM_MAX_FLOATS
                for pw in range(min(SHADER_PARAM_MAX_FLOATS, len(p_words))):
                    put32(g_addr + (base_p + pw) * 4, p_words[pw])
        put32(g_addr + AAA_GLOBALS_SHADER_PARAMS_MASK_WORD * 4, param_mask)

        # Live `SotaAtmosphere` GPU Sky / Clouds / Aerial Perspective / Cloud-Attenuated IBL (`#12`)
        var run_sota_atmo = (
            self.sota_atmo.active()
            and not run_pathtrace
            and not self.furnace_white_dome
            and not (self.hdri_active and self.hdri_show_background)
            and self.solid_background.x < Float32(0.0)
        )
        if run_sota_atmo:
            # Gate off legacy single-extinction aerial perspective (`AAA_FLAG_AERIAL_PERSPECTIVE`) while
            # keeping live cloud coverage in `b_globals[156]` so `cloud_shadow_map_compute_shader` stays live!
            r_flags &= ~AAA_FLAG_AERIAL_PERSPECTIVE
            put32(g_addr + 99 * 4, r_flags)
            if not self.sota_atmo.use_time_of_day:
                self.sota_atmo.sun_dir = self.sun_dir
            if self.cloud_coverage > Float32(0.01):
                self.sota_atmo.clouds.enabled = True
                self.sota_atmo.clouds.params.coverage = self.cloud_coverage
                self.sota_atmo.clouds.wind_mps = self.cloud_wind_velocity
            else:
                self.sota_atmo.clouds.enabled = False
            if self.sota_atmo.clouds.enabled:
                put_float(g_addr + 156 * 4, max(self.cloud_coverage, self.sota_atmo.clouds.params.coverage))
            self.sota_atmo.update_lights()
            if self.sota_atmo.drive_renderer_light:
                var pl_atmo = self.sota_atmo.primary_light(self.cam_pos.y)
                self.sun_dir = pl_atmo[0]
                self.sun_radiance = pl_atmo[1]
                self.sun_angular_radius = pl_atmo[2]
                put_float(g_addr + 48 * 4, self.sun_dir.x)
                put_float(g_addr + 49 * 4, self.sun_dir.y)
                put_float(g_addr + 50 * 4, self.sun_dir.z)
                put_float(g_addr + 51 * 4, self.sun_angular_radius)
                put_float(g_addr + 52 * 4, self.sun_radiance.x)
                put_float(g_addr + 53 * 4, self.sun_radiance.y)
                put_float(g_addr + 54 * 4, self.sun_radiance.z)
            var frox_on_atmo = self.enable_froxel_fog and self.fog_density > Float32(1e-6)
            self.sota_atmo.write_globals_r3(
                g_addr,
                self.cam_pos,
                self.cam_fwd,
                self.cam_right,
                self.cam_up,
                tan_x,
                tan_y,
                self.render_w,
                self.render_h,
                eff_time,
                self.cloud_coverage,
                self.star_intensity,
                frox_on_atmo,
                self.fog_density,
                self.froxel_far_z,
                self.fog_height_falloff,
                self.fog_base_height_y,
                self.fog_albedo,
                self.fog_anisotropy_g,
            )
            if self.sota_atmo.needs_ibl_refresh() and self.sota_atmo.gpu_ibl_active():
                self.sota_atmo.ibl_cube_pending = True
                self.sota_atmo.ibl_sun = self.sota_atmo.lights.sun_dir
                self.sota_atmo.ibl_moon = self.sota_atmo.lights.moon_dir
                self.sota_atmo.ibl_valid = True
            var ray_hdr_flags = UInt32(0)
            if self.sota_atmo.region_base >= 0:
                ray_hdr_flags |= SOTA_CLOUD_RAY_FLAG_SKY_LUT
                if self.sota_atmo.clouds.enabled and self.sota_atmo.clouds.noise_ready and self.sota_atmo.clouds.weather_ready:
                    ray_hdr_flags |= SOTA_CLOUD_RAY_FLAG_VOLUMES
            put32(g_addr + (SOTA_CLOUD_RAY_HDR_WORD + 0) * 4, ray_hdr_flags)
            put32(g_addr + (SOTA_CLOUD_RAY_HDR_WORD + 1) * 4, UInt32(max(0, self.sota_atmo.sky_off())))
            put32(g_addr + (SOTA_CLOUD_RAY_HDR_WORD + 2) * 4, UInt32(max(0, self.sota_atmo.trans_off())))
            put32(g_addr + (SOTA_CLOUD_RAY_HDR_WORD + 3) * 4, UInt32(max(0, self.sota_atmo.cloud_base_off())))
            put32(g_addr + (SOTA_CLOUD_RAY_HDR_WORD + 4) * 4, UInt32(max(0, self.sota_atmo.cloud_detail_off())))
            put32(g_addr + (SOTA_CLOUD_RAY_HDR_WORD + 5) * 4, UInt32(max(0, self.sota_atmo.cloud_weather_off())))
            put_float(g_addr + (SOTA_CLOUD_RAY_HDR_WORD + 6) * 4, self.sota_atmo.origin_altitude_km)
            put_float(g_addr + (SOTA_CLOUD_RAY_HDR_WORD + 7) * 4, self.sota_atmo.km_per_unit)
        else:
            put32(g_addr + (SOTA_CLOUD_RAY_HDR_WORD + 0) * 4, UInt32(0))

        # Live `SotaShadowState` globals (`b_globals[234..243]`, mutually exclusive with PathTrace `[226..243]`)
        if not run_pathtrace:
            var next_vsm_orig = compute_vsm_cascade_page_origins(self.sun_dir, self.cam_pos, base_vsm_ext) if use_vsm_casc_frame else List[Tuple[Int, Int]]()
            var d_snap = sota_shadow_depth_snap_index(self.sun_dir, self.cam_pos)
            self.sota_shadow.update_cascades(
                self.vsm, self.vsm_cascade_page_origins, next_vsm_orig, d_snap, use_vsm_casc_frame
            )
            if use_vsm_casc_frame:
                self.vsm_cascade_page_origins = next_vsm_orig^
            put32(g_addr + SOTA_SHADOW_GLOBALS_FLAGS_WORD * 4, self.sota_shadow.globals_flags())
            put_float(g_addr + SOTA_SHADOW_GLOBALS_FOG_WORD * 4, self.sota_shadow.fog_footprint_scale)
            put32(
                g_addr + SOTA_SHADOW_GLOBALS_TOROIDAL_WORD * 4,
                UInt32(1) if self.sota_shadow.toroidal_active else UInt32(0),
            )
            for c_i in range(VSM_CASCADE_COUNT):
                var ox_c = self.sota_shadow.offsets[c_i][0] & 63
                var oy_c = self.sota_shadow.offsets[c_i][1] & 63
                put32(
                    g_addr + (SOTA_SHADOW_GLOBALS_TOROIDAL_OFFSETS_WORD + c_i) * 4,
                    UInt32(ox_c | (oy_c << 8)),
                )
            put_float(g_addr + (SOTA_SHADOW_GLOBALS_CONTACT_WORD + 0) * 4, self.sota_shadow.contact_length_m)
            put_float(g_addr + (SOTA_SHADOW_GLOBALS_CONTACT_WORD + 1) * 4, self.sota_shadow.contact_thickness_m)
            put32(
                g_addr + (SOTA_SHADOW_GLOBALS_CONTACT_WORD + 2) * 4,
                UInt32(8) if self.sota_shadow.contact else UInt32(0),
            )

        # Live Wind-Mirror SSBO (`ring_globals[626..631]` + `[3040..3295]` vx/vz + `[3296..3555]` vy/3D) & Shallow-Water metadata (`[632..639]`)
        if self.wind_mirror_enabled and self.wind_mirror_dim > 0 and len(self.wind_mirror_packed) >= self.wind_mirror_dim * self.wind_mirror_dim:
            var has_wm_vy = len(self.wind_mirror_vy_packed) >= self.wind_mirror_dim * self.wind_mirror_dim
            put32(g_addr + (AAA_GLOBALS_WIND_MIRROR_WORD + 0) * 4, UInt32(2) if has_wm_vy else UInt32(1))
            put_float(g_addr + (AAA_GLOBALS_WIND_MIRROR_WORD + 1) * 4, self.wind_mirror_origin_x)
            put_float(g_addr + (AAA_GLOBALS_WIND_MIRROR_WORD + 2) * 4, self.wind_mirror_origin_z)
            put_float(g_addr + (AAA_GLOBALS_WIND_MIRROR_WORD + 3) * 4, Float32(1.0) / max(Float32(1e-3), self.wind_mirror_extent_m))
            put32(g_addr + (AAA_GLOBALS_WIND_MIRROR_WORD + 4) * 4, UInt32(self.wind_mirror_dim))
            put32(g_addr + (AAA_GLOBALS_WIND_MIRROR_WORD + 5) * 4, UInt32(AAA_GLOBALS_WIND_MIRROR_DATA_WORD))
            var wm_words = min(256, len(self.wind_mirror_packed))
            for wi in range(wm_words):
                put32(g_addr + (AAA_GLOBALS_WIND_MIRROR_DATA_WORD + wi) * 4, self.wind_mirror_packed[wi])
            if has_wm_vy:
                var vy_base = AAA_GLOBALS_WIND_MIRROR_DATA_WORD + 256  # 3296..3551
                var vy_words = min(256, len(self.wind_mirror_vy_packed))
                for wi in range(vy_words):
                    put32(g_addr + (vy_base + wi) * 4, self.wind_mirror_vy_packed[wi])
                put_float(g_addr + (vy_base + 256) * 4, self.wind_mirror_origin_y)
                put_float(g_addr + (vy_base + 257) * 4, Float32(1.0) / max(Float32(1e-3), self.wind_mirror_extent_y_m))
                put32(g_addr + (vy_base + 258) * 4, UInt32(max(1, self.wind_mirror_dim_y)))
                put32(g_addr + (vy_base + 259) * 4, UInt32(vy_base))
        else:
            put32(g_addr + (AAA_GLOBALS_WIND_MIRROR_WORD + 0) * 4, UInt32(0))

        var sl_sw_grid = StagingSlice()
        var sw_dz = self.shallow_water_dim_z if self.shallow_water_dim_z >= 2 else self.shallow_water_dim
        var sw_ez = self.shallow_water_extent_z if self.shallow_water_extent_z > Float32(1e-3) else self.shallow_water_extent_m
        if (
            self.shallow_water_enabled
            and self.shallow_water_dim >= 2
            and sw_dz >= 2
            and self.layout_shallow_water > 0
            and len(self.shallow_water_packed) >= self.shallow_water_dim * sw_dz * 2
        ):
            put32(g_addr + (AAA_GLOBALS_SHALLOW_WATER_WORD + 0) * 4, UInt32(1))
            put_float(g_addr + (AAA_GLOBALS_SHALLOW_WATER_WORD + 1) * 4, self.shallow_water_origin_x)
            put_float(g_addr + (AAA_GLOBALS_SHALLOW_WATER_WORD + 2) * 4, self.shallow_water_origin_z)
            put_float(g_addr + (AAA_GLOBALS_SHALLOW_WATER_WORD + 3) * 4, Float32(1.0) / max(Float32(1e-3), self.shallow_water_extent_m))
            put32(g_addr + (AAA_GLOBALS_SHALLOW_WATER_WORD + 4) * 4, UInt32(self.shallow_water_dim))
            put32(g_addr + (AAA_GLOBALS_SHALLOW_WATER_WORD + 5) * 4, UInt32(self.layout_shallow_water))
            put_float(g_addr + (AAA_GLOBALS_SHALLOW_WATER_WORD + 6) * 4, Float32(1.0) / max(Float32(1e-3), sw_ez))
            put32(g_addr + (AAA_GLOBALS_SHALLOW_WATER_WORD + 7) * 4, UInt32(sw_dz))
            if self.shallow_water_dirty:
                var sw_bytes = len(self.shallow_water_packed) * 4
                sl_sw_grid = self.staging_ring.alloc(self.vk, cur_slot, sw_bytes, 16)
                if sl_sw_grid.cpu_address != 0 and sl_sw_grid.size >= sw_bytes:
                    _ = external_call["memcpy", Int](
                        sl_sw_grid.cpu_address, Int(self.shallow_water_packed.unsafe_ptr()), sw_bytes
                    )
                    self.shallow_water_dirty = False
        else:
            put32(g_addr + (AAA_GLOBALS_SHALLOW_WATER_WORD + 0) * 4, UInt32(0))

        # Offline Path Tracer Globals (`b_globals[226..243]` & prev camera `[520..535]`)
        if run_pathtrace:
            put32(g_addr + AAA_GLOBALS_PT_FLAGS_WORD * 4, pt_flags)
            put32(g_addr + AAA_GLOBALS_PT_SAMPLE_IDX_WORD * 4, UInt32(pt_sample_idx))
            put32(g_addr + AAA_GLOBALS_PT_SPP_WORD * 4, UInt32(self.pt_samples_per_pixel))
            put32(g_addr + AAA_GLOBALS_PT_MAX_BOUNCES_WORD * 4, UInt32(self.pt_max_bounces))
            put32(g_addr + AAA_GLOBALS_PT_ACCUM_OFF_WORD * 4, UInt32(pt_accum_off))
            put32(g_addr + AAA_GLOBALS_PT_HIST_OUT_OFF_WORD * 4, UInt32(pt_hist_out_off))
            put32(g_addr + AAA_GLOBALS_PT_OUTPUT_W_WORD * 4, UInt32(self.output_w))
            put32(g_addr + AAA_GLOBALS_PT_OUTPUT_H_WORD * 4, UInt32(self.output_h))
            put_float(g_addr + AAA_GLOBALS_PT_APERTURE_FSTOP_WORD * 4, self.pt_aperture_fstop)
            put_float(g_addr + AAA_GLOBALS_PT_FOCUS_DIST_WORD * 4, self.pt_focus_distance_m)
            put_float(g_addr + AAA_GLOBALS_PT_LENS_RADIUS_WORD * 4, pt_lens_radius_m)
            put_float(g_addr + AAA_GLOBALS_PT_FOCAL_LEN_M_WORD * 4, pt_focal_len_m)
            put_float(g_addr + AAA_GLOBALS_PT_SHUTTER_SEC_WORD * 4, self.pt_shutter_seconds)
            put_float(g_addr + AAA_GLOBALS_PT_SHUTTER_FRAC_WORD * 4, pt_shutter_frac)
            put32(g_addr + AAA_GLOBALS_PT_N_INSTANCES_WORD * 4, UInt32(n_inst))
            put32(g_addr + AAA_GLOBALS_PT_N_MATERIALS_WORD * 4, UInt32(len(self.materials)))
            put32(g_addr + AAA_GLOBALS_PT_N_LIGHTS_WORD * 4, UInt32(n_cl_lights))
            put_float(g_addr + AAA_GLOBALS_PT_FIREFLY_CLAMP_WORD * 4, Float32(100.0))
            put_float(g_addr + AAA_GLOBALS_PT_ADAPTIVE_TOL_WORD * 4, self.pt_adaptive_sem_tol)
            if len(self.pt_env_alias_words) < PT_ENV_ALIAS_WORDS:
                self.pt_env_alias_words = build_hdri_env_alias_table_from_sh9(
                    self.sh9_irradiance, self.sun_dir, self.sun_radiance
                )
                self.pt_env_alias_dirty = True
            var has_pt_alias = (
                self.layout_pt_env_alias > 0
                and len(self.pt_env_alias_words) >= PT_ENV_ALIAS_WORDS
                and self.buf_history.size >= (self.layout_pt_env_alias + PT_ENV_ALIAS_WORDS) * 4
            )
            put32(g_addr + AAA_GLOBALS_PT_ENV_ALIAS_OFF_WORD * 4, UInt32(self.layout_pt_env_alias) if has_pt_alias else UInt32(0))

            var p_pos = self.pt_prev_cam_pos if self.pt_has_prev_cam else self.cam_pos
            var p_fwd = self.pt_prev_cam_fwd if self.pt_has_prev_cam else self.cam_fwd
            var p_rgt = self.pt_prev_cam_right if self.pt_has_prev_cam else self.cam_right
            var p_up = self.pt_prev_cam_up if self.pt_has_prev_cam else self.cam_up
            var p_nz = self.pt_prev_near_z if self.pt_has_prev_cam else self.near_z
            var p_tx = self.pt_prev_tan_x if self.pt_has_prev_cam else tan_x
            var p_ty = self.pt_prev_tan_y if self.pt_has_prev_cam else tan_y
            var p_fv = self.pt_prev_fov_y_deg if self.pt_has_prev_cam else self.fov_y_deg
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 0) * 4, p_pos.x)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 1) * 4, p_pos.y)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 2) * 4, p_pos.z)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 3) * 4, p_nz)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 4) * 4, p_fwd.x)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 5) * 4, p_fwd.y)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 6) * 4, p_fwd.z)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 7) * 4, p_tx)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 8) * 4, p_rgt.x)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 9) * 4, p_rgt.y)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 10) * 4, p_rgt.z)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 11) * 4, p_ty)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 12) * 4, p_up.x)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 13) * 4, p_up.y)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 14) * 4, p_up.z)
            put_float(g_addr + (AAA_GLOBALS_PT_PREV_CAM_WORD + 15) * 4, p_fv)

        # Mirror first 4096 bytes into host-visible shadow `self.buf_globals` for `studio/picking.mojo`
        if self.buf_globals.cpu_address != 0 and g_addr != 0:
            _ = external_call["memcpy", Int](
                self.buf_globals.cpu_address, g_addr, min(4096, sl_glob.size)
            )

        # GPU-driven Bucket 2 alpha-masked & cel-outline packing via `SotaEGpuDriven` (CPU fallback only if disabled)
        var use_sota_e = self.sota_e.use(self.sota_geom)
        var am_res = (0, StagingSlice(), StagingSlice()) if use_sota_e else self._pack_alphamask_visbuffer_commands(cur_slot, n_inst, tan_x, tan_y)
        var am_vis_draws = am_res[0]
        var out_res = (0, StagingSlice(), StagingSlice()) if (self.furnace_white_dome or use_sota_e) else self._pack_outline_visbuffer_commands(cur_slot, n_inst, tan_x, tan_y)
        var outline_vis_draws = out_res[0]

        # Stage deferred skinning uniforms/morphs & CPU-skinned vertex copies before recording (#005)
        var skin_stage_copies = List[Tuple[Int, StagingSlice]]()
        if len(self.pending_skin_copies) > 0:
            for sc_i in range(len(self.pending_skin_copies)):
                var w_off = self.pending_skin_copies[sc_i][0]
                ref w_arr = self.pending_skin_copies[sc_i][1]
                if len(w_arr) > 0:
                    var sl_sk = self.staging_ring.stage_bytes(
                        self.vk, cur_slot, Int(w_arr.unsafe_ptr()), len(w_arr) * 4
                    )
                    skin_stage_copies.append((w_off * 4, sl_sk))
            self.pending_skin_copies.clear()

        var vertex_stage_copies = List[Tuple[Int, StagingSlice]]()
        if len(self.pending_vertex_copies) > 0:
            for vc_i in range(len(self.pending_vertex_copies)):
                var v_byte_off = self.pending_vertex_copies[vc_i][0]
                ref v_arr = self.pending_vertex_copies[vc_i][1]
                if len(v_arr) > 0:
                    var sl_vc = self.staging_ring.stage_bytes(
                        self.vk, cur_slot, Int(v_arr.unsafe_ptr()), len(v_arr) * 4
                    )
                    if sl_vc.size > 0:
                        vertex_stage_copies.append((v_byte_off, sl_vc))
            self.pending_vertex_copies.clear()

        var mat_stage_copies = List[Tuple[Int, StagingSlice]]()
        if len(self.pending_material_copies) > 0:
            for mc_i in range(len(self.pending_material_copies)):
                var byte_off = self.pending_material_copies[mc_i][0]
                ref w_arr = self.pending_material_copies[mc_i][1]
                if len(w_arr) > 0:
                    var sl_mt = self.staging_ring.stage_bytes(
                        self.vk, cur_slot, Int(w_arr.unsafe_ptr()), len(w_arr) * 4
                    )
                    mat_stage_copies.append((byte_off, sl_mt))
            self.pending_material_copies.clear()

        # 3. Ensure TLAS Capacity Before Recording (Zero per-frame `vkAllocateMemory` / `vkDestroyAccelerationStructureKHR`!)
        var use_rt_frame = self.vk.has_ray_query and n_inst > 0 and (
            self.enable_rt_shadows
            or self.enable_rt_reflections
            or self.enable_rt_gi
            or want_restir_di_live
            or want_restir_gi_live
            or want_neural_nrc_live
            or (self.enable_water_plane and not self.furnace_white_dome)
            or frame_has_glass
            or (len(self.camera_feeds) > 0 and self.pipe_camera_feed != 0)
            or run_pathtrace
        )
        var inst_da: UInt64 = 0
        if use_rt_frame and cur_slot < len(self.ring_as_instances):
            inst_da = self.vk.buffer_device_address(self.ring_as_instances[cur_slot])
            # Build sizes depend only on the instance count, so skip `vkGetAccelerationStructureBuildSizesKHR`
            # (16k instances) once this slot's TLAS is known to be large enough.
            var tlas_cap = max(self.max_instances, n_inst)
            while len(self.ring_tlas_cap) < len(self.ring_tlas):
                self.ring_tlas_cap.append(0)
            var tlas_known_ok = (
                cur_slot < len(self.ring_tlas_cap)
                and cur_slot < len(self.ring_tlas)
                and self.ring_tlas[cur_slot].handle != 0
                and self.buf_as_scratch.size > 0
                and self.ring_tlas_cap[cur_slot] >= tlas_cap
            )
            if not tlas_known_ok and cur_slot < len(self.ring_tlas):
                if ensure_tlas_capacity_mixed_opaque(self.vk, self.ring_tlas[cur_slot], inst_da, tlas_cap, self.buf_as_scratch):
                    self.vk.write_aaa_tlas(self.desc_set, BIND_AAA_TLAS, self.ring_tlas[cur_slot].handle)
                    if cur_slot < len(self.nrc_desc_sets):
                        self.vk.write_aaa_tlas(self.nrc_desc_sets[cur_slot], BIND_AAA_TLAS, self.ring_tlas[cur_slot].handle)
                if cur_slot < len(self.ring_tlas_cap) and self.ring_tlas[cur_slot].handle != 0:
                    self.ring_tlas_cap[cur_slot] = max(self.ring_tlas_cap[cur_slot], tlas_cap)
            if cur_slot < len(self.ring_tlas):
                self.frame_tlas.handle = self.ring_tlas[cur_slot].handle
                if (want_restir_gi_live or want_neural_nrc_live) and cur_slot < len(self.nrc_desc_sets):
                    self.vk.write_aaa_tlas(self.nrc_desc_sets[cur_slot], BIND_AAA_TLAS, self.ring_tlas[cur_slot].handle)

        # Single-path GPU-driven Virtual Shadow Maps (`SotaShadowGpu`, per-moved-instance AABB invalidation!)
        var vsm_active = (r_flags & AAA_FLAG_VSM) != 0 and n_inst > 0
        var cam_teleported = self.has_prev_cam and (self.cam_pos - self.prev_cam_pos).length() > Float32(4.0)
        var single_cmd_buf = True

        var t_vsm0 = get_time()
        self.last_cpu_pack_ms = (t_vsm0 - t_pack0) * 1000.0
        var use_sota_shadow_gpu = (
            vsm_active and self.sota_shadow.gpu_pages and self.sota_shadow_gpu.ready and not run_pathtrace
        )
        self.sota_shadow.gpu_active = False
        if use_sota_shadow_gpu:
            self.sota_shadow_gpu.read_stats()
            self.sota_shadow.update_pressure(self.sota_shadow_gpu.unmapped_last, True)
            var s_items = List[UInt32]()
            var op_ml_cnt = 0
            var al_ml_cnt = 0
            var sun_h = Self._pt_mix_f32(UInt64(0x5A0D0001), self.sun_dir.x)
            sun_h = Self._pt_mix_f32(sun_h, self.sun_dir.y)
            sun_h = Self._pt_mix_f32(sun_h, self.sun_dir.z)
            sun_h = Self._pt_mix_f32(sun_h, base_vsm_ext)
            var sun_changed = self.sota_shadow_sun_hash != UInt64(0) and sun_h != self.sota_shadow_sun_hash
            self.sota_shadow_sun_hash = sun_h
            var cur_casters = List[Tuple[Int, Vec3, Float32]](capacity=n_inst)
            for i in range(n_inst):
                ref di = self.frame_instances[i]
                if di.mesh_id < 0 or di.mesh_id >= len(self.geom.meshes):
                    continue
                ref me = self.geom.meshes[di.mesh_id]
                var is_am_i = di.mesh_id < len(self.mesh_alpha_masked_flags) and self.mesh_alpha_masked_flags[di.mesh_id]
                var inst_word = UInt32(i) | (UInt32(0x80000000) if is_am_i else UInt32(0))
                var wc = di.world_mat.transform_point(me.bounds_center)
                var sx = sqrt(
                    di.world_mat.values[0] * di.world_mat.values[0]
                    + di.world_mat.values[1] * di.world_mat.values[1]
                    + di.world_mat.values[2] * di.world_mat.values[2]
                )
                var sy = sqrt(
                    di.world_mat.values[4] * di.world_mat.values[4]
                    + di.world_mat.values[5] * di.world_mat.values[5]
                    + di.world_mat.values[6] * di.world_mat.values[6]
                )
                var sz = sqrt(
                    di.world_mat.values[8] * di.world_mat.values[8]
                    + di.world_mat.values[9] * di.world_mat.values[9]
                    + di.world_mat.values[10] * di.world_mat.values[10]
                )
                var sc_m = max(sx, max(sy, sz))
                var wr = max(Float32(0.5), me.bounds_radius * sc_m)
                cur_casters.append((di.mesh_id, wc, wr))
                var added_ml = sota_shadow_append_items(
                    s_items, inst_word, me.lods[0], me.first_meshlet, me.lod0_meshlet_count, 0xF, wc, wr
                )
                if is_am_i:
                    al_ml_cnt += added_ml
                else:
                    op_ml_cnt += added_ml
            if sun_changed:
                self.vsm.invalidate_all()
            elif len(self.sota_shadow_prev_casters) > 0:
                var n_prev_c = len(self.sota_shadow_prev_casters)
                var n_cur_c = len(cur_casters)
                var n_common = min(n_prev_c, n_cur_c)
                var vsm_mats = self.vsm_cascade_matrices.copy()
                if len(vsm_mats) == 0:
                    vsm_mats.append(light_vp.copy())
                var tor_off = self.sota_shadow.offsets.copy() if self.sota_shadow.toroidal else List[Tuple[Int, Int]]()
                for ci in range(n_common):
                    var prev_c = self.sota_shadow_prev_casters[ci]
                    var cur_c = cur_casters[ci]
                    var moved = (
                        prev_c[0] != cur_c[0]
                        or (prev_c[1] - cur_c[1]).length() > Float32(1e-3)
                        or abs(prev_c[2] - cur_c[2]) > Float32(1e-3)
                    )
                    if moved:
                        var pr = Vec3(prev_c[2], prev_c[2], prev_c[2])
                        var cr = Vec3(cur_c[2], cur_c[2], cur_c[2])
                        _ = self.vsm.invalidate_world_aabb(prev_c[1] - pr, prev_c[1] + pr, vsm_mats, use_vsm_casc_frame, toroidal_offsets=tor_off)
                        _ = self.vsm.invalidate_world_aabb(cur_c[1] - cr, cur_c[1] + cr, vsm_mats, use_vsm_casc_frame, toroidal_offsets=tor_off)
                for ci in range(n_common, n_cur_c):
                    var cur_c = cur_casters[ci]
                    var cr = Vec3(cur_c[2], cur_c[2], cur_c[2])
                    _ = self.vsm.invalidate_world_aabb(cur_c[1] - cr, cur_c[1] + cr, vsm_mats, use_vsm_casc_frame, toroidal_offsets=tor_off)
                for ci in range(n_common, n_prev_c):
                    var prev_c = self.sota_shadow_prev_casters[ci]
                    var pr = Vec3(prev_c[2], prev_c[2], prev_c[2])
                    _ = self.vsm.invalidate_world_aabb(prev_c[1] - pr, prev_c[1] + pr, vsm_mats, use_vsm_casc_frame, toroidal_offsets=tor_off)
            self.sota_shadow_prev_casters = cur_casters^
            self.sota_shadow_gpu.meshlets_opaque_last = op_ml_cnt
            self.sota_shadow_gpu.meshlets_alpha_last = al_ml_cnt
            var item_need = max(64, len(s_items) // SOTA_SHADOW_ITEM_WORDS)
            var list_n = self.sota_shadow_gpu.list_needs()
            var buf_changed = self.sota_shadow_gpu.ensure_buffer(self.vk, item_need, list_n[0], list_n[1])
            if self.sota_shadow_gpu.buf.size > 0:
                if buf_changed or not self.sota_shadow.gpu_was_active:
                    for ds_i in range(len(self.desc_sets)):
                        self.vk.write_descriptor(self.desc_sets[ds_i], BIND_AAA_VSM_TABLE, self.sota_shadow_gpu.buf)
                    for ds_i in range(len(self.desc_sets_packed)):
                        self.vk.write_descriptor(self.desc_sets_packed[ds_i], BIND_AAA_VSM_TABLE, self.sota_shadow_gpu.buf)
                    if self.foliage_desc_pool != 0:
                        self._sync_foliage_descriptors()
                self.sota_shadow_gpu.upload(cur_slot, s_items, self.vsm.virtual_valid)
                self.sota_shadow.gpu_active = True
                self.sota_shadow.gpu_was_active = True
                self.vsm_warmed_up = True

        # ====================================================================
        # PASS GROUP A: Deferred Skinning + Inline TLAS + GPU Meshlet Cull + VisBuffer + VSM
        # ====================================================================
        var use_prof = self.enable_gpu_profiler and self.vk.timestamps and self.vk.query_pool != 0
        var prof_pairs = List[Tuple[String, Int]]()
        var q_base = cur_slot * AAA_QUERY_SLOT_STRIDE
        var q_limit = q_base + 64
        var next_q = q_base
        var frame_q = (q_base + AAA_QUERY_FRAME_PAIR) if (use_prof and single_cmd_buf) else -1
        var t_record0 = get_time()
        self.last_cpu_vsm_ms = (t_record0 - t_vsm0) * 1000.0

        # Bind swapchain storage-image view BEFORE `vkBeginCommandBuffer` so `self.desc_set` is never mutated
        # mid-recording (safe even when `descriptorBindingStorageImageUpdateAfterBind` is unsupported).
        if (
            self.vk.swapchain != 0
            and img_idx != NO_IMAGE
            and self.vk.swapchain_has_storage
            and self.vk.has_storage_write_without_format
            and img_idx < len(self.vk.image_views)
            and self.vk.image_views[img_idx] != 0
        ):
            self.vk.write_aaa_storage_image(
                self.desc_set, self.swapchain_img_binding, self.vk.image_views[img_idx], LAYOUT_GENERAL
            )

        self.last_worklist_meshlets = worklist_count
        self.render_graph.begin_frame()
        var has_async_queue = self.vk.has_side_queue() and self.side_cmd_base >= 0
        var vis_slot = cur_slot
        if not self.vk.begin_commands(vis_slot):
            return False
        if use_prof:
            self.vk.reset_queries(vis_slot, q_base, AAA_QUERY_SLOT_STRIDE)
        if defer_this:
            # The CPU no longer waits between frames, so serialise this frame's GPU work behind the previous one
            # (single-instance buffers/images: history, post scratch, VSM atlas, surface cache, TLAS scratch...).
            self.vk.memory_barrier2(
                vis_slot, _AAA_STAGE_ALL_COMMANDS, _AAA_ACCESS_MEMORY_READ_WRITE, _AAA_STAGE_ALL_COMMANDS, _AAA_ACCESS_MEMORY_READ_WRITE
            )
        if frame_q >= 0:
            self.vk.write_timestamp(vis_slot, frame_q, PIPELINE_TOP)

        # Batched host->DEVICE_LOCAL staging copies + indirect zero fills + single transfer barrier
        if sl_inst.size > 0:
            self.staging_ring.record_copy(self.vk, vis_slot, cur_slot, sl_inst, self.ring_instances[cur_slot], 0)
        if sl_sc.size > 0:
            self.staging_ring.record_copy(self.vk, vis_slot, cur_slot, sl_sc, self.ring_surfcache[cur_slot], 0)
        if self.vk.has_ray_query and sl_as.size > 0 and cur_slot < len(self.ring_as_instances):
            self.staging_ring.record_copy(self.vk, vis_slot, cur_slot, sl_as, self.ring_as_instances[cur_slot], 0)
        self.staging_ring.record_copy(self.vk, vis_slot, cur_slot, sl_glob, self.ring_globals[cur_slot], 0)
        if sl_sw_grid.size > 0 and self.layout_shallow_water > 0:
            self.staging_ring.record_copy(
                self.vk, vis_slot, cur_slot, sl_sw_grid, self.buf_history, self.layout_shallow_water * 4
            )
        if n_cl_lights > 0 and sl_clust.size > 0:
            self.staging_ring.record_copy(self.vk, vis_slot, cur_slot, sl_clust, self.ring_clusters[cur_slot], 0)
        else:
            self.vk.fill_buffer(vis_slot, self.ring_clusters[cur_slot], 0, 16, 0)
        if use_sota_e:
            if self.sota_e.frame_alpha_instances > 0:
                self.vk.fill_buffer(vis_slot, self.ring_alphamask_indirect[cur_slot], 0, 16, 0)
            if self.sota_e.frame_outline_instances > 0:
                self.vk.fill_buffer(vis_slot, self.ring_outline_indirect[cur_slot], 0, 16, 0)
        else:
            if am_vis_draws > 0:
                self.staging_ring.record_copy(self.vk, vis_slot, cur_slot, am_res[1], self.ring_alphamask_indirect[cur_slot], 0)
                self.staging_ring.record_copy(self.vk, vis_slot, cur_slot, am_res[2], self.ring_draw_pairs[cur_slot], (2 * self.max_draws) * 8)
            if outline_vis_draws > 0:
                self.staging_ring.record_copy(self.vk, vis_slot, cur_slot, out_res[1], self.ring_outline_indirect[cur_slot], 0)
                self.staging_ring.record_copy(self.vk, vis_slot, cur_slot, out_res[2], self.ring_draw_pairs[cur_slot], (3 * self.max_draws) * 8)
        for sc_i in range(len(skin_stage_copies)):
            self.staging_ring.record_copy(
                self.vk, vis_slot, cur_slot, skin_stage_copies[sc_i][1], self.buf_skinning, skin_stage_copies[sc_i][0]
            )
        for vc_i in range(len(vertex_stage_copies)):
            self.staging_ring.record_copy(
                self.vk, vis_slot, cur_slot, vertex_stage_copies[vc_i][1], self.buf_vertices, vertex_stage_copies[vc_i][0]
            )
        if len(mat_stage_copies) > 0 and not defer_this:
            self.vk.memory_barrier2(
                vis_slot,
                _AAA_STAGE_ALL_COMMANDS,
                Int(ACCESS_SHADER_READ),
                PIPELINE_TRANSFER,
                Int(ACCESS_TRANSFER_WRITE),
            )
        for mc_i in range(len(mat_stage_copies)):
            self.staging_ring.record_copy(
                self.vk, vis_slot, cur_slot, mat_stage_copies[mc_i][1], self.buf_materials, mat_stage_copies[mc_i][0]
            )
        self.vk.fill_buffer(vis_slot, self.ring_indirect[cur_slot], 0, 16, 0)
        self.vk.fill_buffer(vis_slot, self.buf_indirect_phase2, 0, 16, 0)
        self.vk.fill_buffer(vis_slot, self.buf_occluded_candidates, 0, 16, 0)
        self.vk.memory_barrier2(
            vis_slot,
            PIPELINE_TRANSFER,
            Int(ACCESS_TRANSFER_WRITE),
            PIPELINE_AS_BUILD_KHR | PIPELINE_DRAW_INDIRECT | PIPELINE_VERTEX_SHADER | PIPELINE_FRAGMENT_SHADER | PIPELINE_COMPUTE,
            Int(ACCESS_TRANSFER_READ | ACCESS_INDIRECT_READ | ACCESS_SHADER_READ | ACCESS_AS_READ_KHR),
        )

        # Execute any deferred DQ/LBS/CoR/wide-joint/extra4/CPU-exact skinning + BLAS refits inline with ONE batched barrier (#005)!
        self.bvh_mgr.reset_refit_scratch_cursor()
        self.bvh_mgr.begin_frame_sah_budget()
        var total_dyn_blas = len(self.pending_skin_updates) + len(vat_eval_tasks) + len(terrain_eval_rings)
        if len(self.pending_skin_updates) > 0:
            var any_gpu_skin = False
            for sk_i in range(len(self.pending_skin_updates)):
                var sk_e = self.pending_skin_updates[sk_i].copy()
                var sk_meta = self.pending_skin_meta[sk_i] if sk_i < len(self.pending_skin_meta) else _PendingSkinMeta()
                if not sk_meta.cpu_upload_only:
                    self._record_skin_dispatch_only(vis_slot, sk_e, sk_meta)
                    any_gpu_skin = True
            if any_gpu_skin:
                self.vk.memory_barrier2(
                    vis_slot,
                    PIPELINE_COMPUTE,
                    Int(ACCESS_SHADER_WRITE),
                    PIPELINE_AS_BUILD_KHR | PIPELINE_VERTEX_SHADER | PIPELINE_COMPUTE,
                    Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
                )
            var any_skin_refit = False
            for sk_i in range(len(self.pending_skin_updates)):
                var sk_e = self.pending_skin_updates[sk_i].copy()
                if self._record_skin_blas_refit_only(
                    vis_slot, sk_e, active_dynamic_count=total_dyn_blas, slot_index=sk_i
                ):
                    any_skin_refit = True
            if any_skin_refit:
                self.vk.memory_barrier2(
                    vis_slot,
                    PIPELINE_AS_BUILD_KHR,
                    Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                    PIPELINE_AS_BUILD_KHR | PIPELINE_COMPUTE,
                    Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
                )
            self.pending_skin_updates.clear()
            self.pending_skin_meta.clear()

        # F18 GPU Compute Pre-Pass: VAT Crowd & Terrain Clipmap vertex generation BEFORE MeshletCull & TLAS!
        var did_geom_eval = False
        if len(vat_eval_tasks) > 0 and self._ensure_vat_crowd_eval_pipeline() != 0:
            did_geom_eval = True
            for vt_i in range(len(vat_eval_tasks)):
                ref vt = vat_eval_tasks[vt_i]
                ref vclip = self.vat_clips[vt.clip_id]
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(vt.vertex_count)
                self.push_scratch[1] = UInt32(vclip.desc.frame_count)
                self.push_scratch[2] = UInt32(vclip.desc.pos_tex_slot)
                self.push_scratch[3] = UInt32(vclip.desc.nrm_tex_slot)
                self.push_scratch[4] = UInt32(vt.first_vertex)
                self.push_scratch[5] = UInt32(vt.prev_pos_base_word)
                self.push_scratch[6] = bitcast[DType.uint32](vt.cur_norm_time)
                self.push_scratch[7] = bitcast[DType.uint32](vt.prev_norm_time)
                self.vk.dispatch_aaa(
                    vis_slot,
                    self.pipe_vat_crowd_eval,
                    self.pipe_layout,
                    self.desc_set,
                    self.push_scratch,
                    (vt.vertex_count + 63) // 64,
                    1,
                )

        if len(terrain_eval_rings) > 0 and self._ensure_terrain_clipmap_eval_pipeline() != 0:
            did_geom_eval = True
            var world_sz_m = max(
                Float32(64.0),
                self.terrain_clipmap_desc.ring_half_extent(self.terrain_clipmap_desc.ring_count - 1) * Float32(2.0),
            )
            var world_ox = -world_sz_m * Float32(0.5)
            var world_oz = -world_sz_m * Float32(0.5)
            for tr_i in range(len(terrain_eval_rings)):
                var tr = terrain_eval_rings[tr_i]
                var r_idx = tr[0]
                var v_cnt = tr[3]
                var cell_sz = tr[4]
                var ox = tr[5]
                var oz = tr[6]
                var half_ext = self.terrain_clipmap_desc.ring_half_extent(r_idx)
                var skirt_drop = max(Float32(2.0), cell_sz * Float32(2.0))
                zero_push_scratch(self.push_scratch)
                self.push_scratch[0] = UInt32(v_cnt)
                self.push_scratch[1] = UInt32(tr[2])
                self.push_scratch[2] = UInt32(self.terrain_clipmap_desc.heightmap_slot)
                self.push_scratch[3] = UInt32(self.terrain_clipmap_desc.splat_control_slot)
                self.push_scratch[4] = bitcast[DType.uint32](ox)
                self.push_scratch[5] = bitcast[DType.uint32](oz)
                self.push_scratch[6] = bitcast[DType.uint32](cell_sz)
                self.push_scratch[7] = bitcast[DType.uint32](half_ext)
                self.push_scratch[8] = bitcast[DType.uint32](self.terrain_clipmap_desc.height_scale_m)
                self.push_scratch[9] = bitcast[DType.uint32](self.terrain_clipmap_desc.height_offset_m)
                self.push_scratch[10] = bitcast[DType.uint32](self.terrain_clipmap_desc.morph_start_ratio)
                self.push_scratch[11] = bitcast[DType.uint32](world_sz_m)
                self.push_scratch[12] = bitcast[DType.uint32](world_ox)
                self.push_scratch[13] = bitcast[DType.uint32](world_oz)
                self.push_scratch[14] = bitcast[DType.uint32](skirt_drop)
                self.push_scratch[15] = UInt32(self.terrain_clipmap_desc.grid_dim_per_ring)
                self.vk.dispatch_aaa(
                    vis_slot,
                    self.pipe_terrain_clipmap_eval,
                    self.pipe_layout,
                    self.desc_set,
                    self.push_scratch,
                    (v_cnt + 63) // 64,
                    1,
                )

        if did_geom_eval:
            self.vk.memory_barrier2(
                vis_slot,
                PIPELINE_COMPUTE,
                Int(ACCESS_SHADER_WRITE),
                PIPELINE_AS_BUILD_KHR | PIPELINE_VERTEX_SHADER | PIPELINE_COMPUTE,
                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
            )
            if use_rt_frame:
                self.bvh_mgr.reset_refit_scratch_cursor()
                self.bvh_mgr.retire_finished_blas(self.vk, self.vk.timeline_value())
                var v_addr = self.vk.buffer_device_address(self.buf_vertices)
                var any_refit = False
                var dyn_slot_base = max(0, total_dyn_blas - len(vat_eval_tasks) - len(terrain_eval_rings))
                for vt_i in range(len(vat_eval_tasks)):
                    var mid = vat_eval_tasks[vt_i].mesh_id
                    if mid >= 0 and mid < len(self.mesh_blas) and self.mesh_blas[mid].handle != 0:
                        var do_sah = self.bvh_mgr.should_sah_rebuild_dynamic_blas(
                            mid, active_dynamic_count=total_dyn_blas, slot_index=dyn_slot_base + vt_i
                        )
                        var me_first_index = self.geom.meshes[mid].first_index
                        var me_first_vertex = self.geom.meshes[mid].first_vertex
                        var me_vertex_count = self.geom.meshes[mid].vertex_count
                        var me_tri_count = self.geom.meshes[mid].triangle_count
                        var i_addr = self.vk.buffer_device_address(self.buf_indices) + UInt64(me_first_index * 4)
                        var max_v = max(0, me_first_vertex + me_vertex_count - 1)
                        _ = self.bvh_mgr.query_and_cache_blas_scratch_sizes(self.vk, mid, max_v, me_tri_count)
                        var r_req = self.bvh_mgr.get_mesh_blas_scratch_size(mid, do_sah, me_tri_count)
                        if self.buf_as_scratch.size < r_req:
                            var grow_sz = max(self.buf_as_scratch.size * 2, r_req)
                            var bda_as = BUFFER_USAGE_DEVICE_ADDRESS | BUFFER_USAGE
                            var new_sc = self.vk.create_buffer_device_local(grow_sz, usage=bda_as, bda=True)
                            if new_sc.vk_buffer != 0:
                                var old_sc = self.buf_as_scratch^
                                self.buf_as_scratch = new_sc^
                                self._retire_buffer_deferred(old_sc^)
                                self.bvh_mgr.reset_refit_scratch_cursor()
                        var r_sl = self.bvh_mgr.allocate_refit_scratch_slice_checked(r_req, self.buf_as_scratch.size)
                        if r_sl[1]:
                            self.vk.memory_barrier2(
                                vis_slot,
                                PIPELINE_AS_BUILD_KHR,
                                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                                PIPELINE_AS_BUILD_KHR,
                                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                            )
                        var is_opaque_vt = not (mid < len(self.mesh_alpha_masked_flags) and self.mesh_alpha_masked_flags[mid])
                        self.vk.refit_blas_triangles(
                            vis_slot,
                            self.mesh_blas[mid],
                            v_addr,
                            AAA_VERTEX_BYTES,
                            max_v,
                            i_addr,
                            me_tri_count,
                            self.buf_as_scratch,
                            rebuild_static=do_sah,
                            opaque=is_opaque_vt,
                            scratch_offset=r_sl[0],
                            keep_updatable=True,
                        )
                        any_refit = True
                for tr_i in range(len(terrain_eval_rings)):
                    var mid = terrain_eval_rings[tr_i][1]
                    if mid >= 0 and mid < len(self.mesh_blas) and self.mesh_blas[mid].handle != 0:
                        var do_sah = self.bvh_mgr.should_sah_rebuild_dynamic_blas(
                            mid,
                            active_dynamic_count=total_dyn_blas,
                            slot_index=dyn_slot_base + len(vat_eval_tasks) + tr_i,
                        )
                        var me_first_index = self.geom.meshes[mid].first_index
                        var me_first_vertex = self.geom.meshes[mid].first_vertex
                        var me_vertex_count = self.geom.meshes[mid].vertex_count
                        var me_tri_count = self.geom.meshes[mid].triangle_count
                        var i_addr = self.vk.buffer_device_address(self.buf_indices) + UInt64(me_first_index * 4)
                        var max_v = max(0, me_first_vertex + me_vertex_count - 1)
                        _ = self.bvh_mgr.query_and_cache_blas_scratch_sizes(self.vk, mid, max_v, me_tri_count)
                        var r_req = self.bvh_mgr.get_mesh_blas_scratch_size(mid, do_sah, me_tri_count)
                        if self.buf_as_scratch.size < r_req:
                            var grow_sz = max(self.buf_as_scratch.size * 2, r_req)
                            var bda_as = BUFFER_USAGE_DEVICE_ADDRESS | BUFFER_USAGE
                            var new_sc = self.vk.create_buffer_device_local(grow_sz, usage=bda_as, bda=True)
                            if new_sc.vk_buffer != 0:
                                var old_sc = self.buf_as_scratch^
                                self.buf_as_scratch = new_sc^
                                self._retire_buffer_deferred(old_sc^)
                                self.bvh_mgr.reset_refit_scratch_cursor()
                        var r_sl = self.bvh_mgr.allocate_refit_scratch_slice_checked(r_req, self.buf_as_scratch.size)
                        if r_sl[1]:
                            self.vk.memory_barrier2(
                                vis_slot,
                                PIPELINE_AS_BUILD_KHR,
                                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                                PIPELINE_AS_BUILD_KHR,
                                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                            )
                        var is_opaque_tr = not (mid < len(self.mesh_alpha_masked_flags) and self.mesh_alpha_masked_flags[mid])
                        self.vk.refit_blas_triangles(
                            vis_slot,
                            self.mesh_blas[mid],
                            v_addr,
                            AAA_VERTEX_BYTES,
                            max_v,
                            i_addr,
                            me_tri_count,
                            self.buf_as_scratch,
                            rebuild_static=do_sah,
                            opaque=is_opaque_tr,
                            scratch_offset=r_sl[0],
                            keep_updatable=True,
                        )
                        any_refit = True
                if any_refit:
                    self.vk.memory_barrier2(
                        vis_slot,
                        PIPELINE_AS_BUILD_KHR,
                        Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                        PIPELINE_AS_BUILD_KHR | PIPELINE_COMPUTE,
                        Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
                    )

        # Drain pending static BLAS compactions + inline TLAS Build/Update (`BUILD_AS_MODE_UPDATE_KHR` fast-path!)
        if use_rt_frame and cur_slot < len(self.ring_tlas) and self.ring_tlas[cur_slot].handle != 0:
            var done_tl = self.vk.timeline_value()
            var n_compacted = self.bvh_mgr.poll_and_compact_ready(
                self.vk, vis_slot, self.mesh_blas, done_tl, self.vk.next_signal
            )
            if n_compacted > 0:
                self.bvh_mgr.invalidate_tlas_topology()
                self.vk.memory_barrier2(
                    vis_slot,
                    PIPELINE_AS_BUILD_KHR,
                    Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                    PIPELINE_AS_BUILD_KHR,
                    Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                )
            var tlas_upd = self.bvh_mgr.should_update_tlas(n_inst, tlas_topo_hash, n_compacted > 0, slot=cur_slot)
            record_build_tlas_mixed_opaque(
                self.vk, vis_slot, self.ring_tlas[cur_slot], inst_da, n_inst, self.buf_as_scratch, update_in_place=tlas_upd
            )
            self.vk.memory_barrier2(
                vis_slot,
                PIPELINE_AS_BUILD_KHR,
                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                PIPELINE_AS_BUILD_KHR | PIPELINE_COMPUTE,
                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
            )

        var max_pix = max_pix_frame
        var prims_word_offset = self.ui_prims_word_offset(cur_slot)
        var out_ldr_off = max_pix * 24

        # Prepare shared display & post-processing parameters for the unified SSA RenderGraph (PathTrace & Raster)
        var scrgb_swapchain = self.vk.swapchain != 0 and self.vk.swapchain_format == FORMAT_R16G16B16A16_SFLOAT
        var copy_w = min(self.output_w, self.vk.swapchain_width) if self.vk.swapchain != 0 else self.output_w
        var copy_h = min(self.output_h, self.vk.swapchain_height) if self.vk.swapchain != 0 else self.output_h
        var want_direct_live = (
            self.vk.swapchain != 0
            and (not do_readback)
            and img_idx != NO_IMAGE
            and copy_w > 0
            and copy_h > 0
        )
        var disp_tonemap_mode = (
            AAA_DISPLAY_SCRGB_FP16
            if (scrgb_swapchain and want_direct_live)
            else (UInt32(2) if self.display_mode == AAA_DISPLAY_SCRGB_FP16 else self.display_mode)
        )
        var has_direct_gfx = False
        if want_direct_live:
            self._ensure_direct_present_compute_pipelines()
            var need_gfx_fallback = (
                not (
                    self.vk.swapchain_has_storage
                    and self.vk.has_storage_write_without_format
                    and self.pipe_display_tonemap_direct != 0
                )
                or (self.ui_draw_list.count() > 0 and self.pipe_ui_overlay_direct == 0)
            )
            if need_gfx_fallback:
                has_direct_gfx = self._ensure_direct_present_pipelines(self.vk.swapchain_format)
        var has_ui_glass = False
        for ui_i in range(len(self.ui_draw_list.prims)):
            var ui_hdr = self.ui_draw_list.prims[ui_i].header
            var ui_kind = ui_hdr & UInt32(0xF)
            if (
                ui_kind == UInt32(PRIM_GLASS_LENS)
                or (ui_kind == UInt32(PRIM_SHAPE) and (((ui_hdr >> UInt32(16)) & UI_FLAG_GLASS_SCRIM) != 0))
            ):
                has_ui_glass = True
                break
        if has_ui_glass:
            self._ensure_ui_glass_kawase_pipelines()
        var is_srgb_sw = (self.vk.swapchain_format == 50) or (self.vk.swapchain_format == 43)
        var run_bloom = self.bloom_intensity > Float32(1e-4) and not self.furnace_white_dome

        # Flint v12: Unified Single-Path SSA RenderGraph (`PathTraceAndDenoise` & Raster in one `RgCommandBatch` loop)
        var run_froxel = (not run_pathtrace) and self.enable_froxel_fog and self.fog_density > Float32(1e-6) and not self.furnace_white_dome
        var run_rain = (not run_pathtrace) and self.enable_gpu_rain and self.rain_intensity > Float32(0.001) and not self.furnace_white_dome
        var run_rt_sun = (not run_pathtrace) and self.enable_rt_shadows and self.vk.has_ray_query and n_inst > 0 and not self.furnace_white_dome
        var run_svgf = (
            (not run_pathtrace)
            and (
                self.enable_rt_gi
                or want_restir_gi_live
                or want_neural_nrc_live
                or self.sota_gi.mode == SOTA_GI_MODE_PATH
            )
            and self.svgf_passes > 0
            and not self.furnace_white_dome
        )
        var run_spec_reblur = (
            (not run_pathtrace)
            and self.enable_rt_reflections
            and self.enable_spec_reblur
            and self.spec_reblur_passes > 0
            and not self.furnace_white_dome
            and self.vk.has_ray_query
            and n_inst > 0
        )
        var run_water = (not run_pathtrace) and self.enable_water_plane and not self.furnace_white_dome

        self._ensure_frame_render_graph(
            cur_slot,
            enable_sota_shadow_gpu=(not run_pathtrace) and (self.sota_shadow.gpu_active or (len(self.frame_impostor_draws) > 0 and vsm_active)),
            enable_sota_atmo=(not run_pathtrace) and run_sota_atmo,
            enable_froxel=run_froxel or run_rain,
            enable_rt_sun_shadow=run_rt_sun,
            enable_cloud_shadow=(not run_pathtrace) and want_cloud_shadow_live and self.pipe_cloud_shadow != 0,
            enable_restir_di=(not run_pathtrace) and want_restir_di_live,
            enable_restir_gi=(not run_pathtrace) and want_restir_gi_live,
            enable_neural_nrc=(not run_pathtrace) and want_neural_nrc_live,
            enable_spec_reblur=run_spec_reblur,
            enable_3dgs=(not run_pathtrace) and want_3dgs_live,
            enable_bloom=run_bloom,
            enable_display_tonemap_ui=True,
            enable_pathtrace=run_pathtrace,
            enable_async_blas_refit=(not run_pathtrace)
            and self.vk.has_ray_query
            and (len(self.pending_skin_updates) > 0 or len(self.frame_vat_draws) > 0),
        )

        var ctx = _RgFrameExecCtx(Int(Pointer(to=self)), Int(Pointer(to=prof_pairs)))
        ctx.cur_slot = cur_slot
        ctx.vis_slot = vis_slot
        ctx.cmd_b = cur_slot
        ctx.max_pix = max_pix
        ctx.n_inst = n_inst
        ctx.n_cl_lights = n_cl_lights
        ctx.sc_inst_count = sc_inst_count
        ctx.worklist_count = worklist_count
        ctx.am_vis_draws = am_vis_draws
        ctx.outline_vis_draws = outline_vis_draws
        ctx.rb_slot = rb_slot
        ctx.img_idx = img_idx
        ctx.r_flags = r_flags
        ctx.disp_tonemap_mode = disp_tonemap_mode
        ctx.jx_clip = jx_clip
        ctx.jy_clip = jy_clip
        ctx.jx_px_cur = jx_px_cur
        ctx.jy_px_cur = jy_px_cur
        ctx.eff_time = eff_time
        ctx.use_rt_frame = use_rt_frame
        ctx.has_async_queue = has_async_queue
        ctx.vsm_active = vsm_active
        ctx.use_sota_shadow_gpu = use_sota_shadow_gpu
        ctx.run_sota_atmo = run_sota_atmo
        ctx.run_froxel = run_froxel
        ctx.run_rain = run_rain
        ctx.run_rt_sun_shadow = run_rt_sun
        ctx.run_svgf = run_svgf
        ctx.run_spec_reblur = run_spec_reblur
        ctx.run_water = run_water
        ctx.run_3dgs = want_3dgs_live
        ctx.run_bloom = run_bloom
        ctx.want_restir_di_live = want_restir_di_live
        ctx.want_restir_gi_live = want_restir_gi_live
        ctx.want_neural_nrc_live = want_neural_nrc_live
        ctx.want_cloud_shadow_live = want_cloud_shadow_live
        ctx.want_fft_ocean_live = want_fft_ocean_live
        ctx.want_2dgs_live = want_2dgs_live
        ctx.want_caustics_rt_live = want_caustics_rt_live
        ctx.want_weather_surface_live = want_weather_surface_live
        ctx.do_readback = do_readback
        ctx.camera_cut = camera_cut
        ctx.use_prof = use_prof
        ctx.next_q = next_q
        ctx.q_limit = q_limit
        ctx.frox_in = froxel_ping_word_offset(max_pix) if (self.frame_index & 1) == 0 else froxel_pong_word_offset(max_pix)
        ctx.frox_out = froxel_pong_word_offset(max_pix) if (self.frame_index & 1) == 0 else froxel_ping_word_offset(max_pix)
        ctx.frox_prefix = froxel_prefix_lut_word_offset(max_pix)
        ctx.spec_in_off = spec_reblur_raw_offset(max_pix)
        ctx.safe_bloom_mip_off = AAA_POST_BLOOM_BASE + max_pix * 8
        ctx.prims_word_offset = prims_word_offset
        ctx.out_ldr_off = out_ldr_off
        ctx.cam_teleported = cam_teleported
        ctx.use_sota_e = use_sota_e
        ctx.n_cel = n_cel
        ctx.n_vfx = n_vfx
        ctx.n_sw = n_sw
        ctx.imp_blend = imp_blend
        ctx.frame_has_glass = frame_has_glass
        ctx.need_bet_f_hist = need_bet_f_hist
        ctx.oit_plume_copy_bytes = oit_plume_copy_bytes
        ctx.want_direct_live = want_direct_live
        ctx.has_direct_gfx = has_direct_gfx
        ctx.copy_w = copy_w
        ctx.copy_h = copy_h
        ctx.has_ui_glass = has_ui_glass
        ctx.scrgb_swapchain = scrgb_swapchain
        ctx.is_srgb_sw = is_srgb_sw
        ctx.run_pathtrace = run_pathtrace
        ctx.pt_sample_idx = pt_sample_idx
        ctx.pt_accum_off = pt_accum_off
        ctx.pt_hist_out_off = pt_hist_out_off
        ctx.pt_reset = pt_reset
        ctx.pt_flags = pt_flags
        ctx.eff_w = self.effective_render_w()
        ctx.eff_h = self.effective_render_h()
        ctx.eff_out_w = self.effective_output_w()
        ctx.eff_out_h = self.effective_output_h()
        # Detect dynamic lighting changes (sun / IBL / clustered lights) for SVGF history cap fallback (#010)
        var gi_cl_hash = cl_hash ^ (UInt64(n_cl_lights) * UInt64(0x9E3779B97F4A7C15))
        var light_delta = self.gi_light_state_valid and (
            (self.sun_dir - self.gi_prev_sun_dir).length_squared() > Float32(1e-5)
            or (self.sun_radiance - self.gi_prev_sun_col).length_squared() > Float32(1e-5)
            or abs(self.ibl_intensity - self.gi_prev_ibl_int) > Float32(1e-3)
            or gi_cl_hash != self.gi_prev_cl_hash
        )
        self.gi_prev_sun_dir = self.sun_dir
        self.gi_prev_sun_col = self.sun_radiance
        self.gi_prev_sun_int = self.sun_radiance.length()
        self.gi_prev_ibl_int = self.ibl_intensity
        self.gi_prev_cl_hash = gi_cl_hash
        self.gi_light_state_valid = True
        if light_delta:
            self.gi_light_change_boost_frames = 8
        ctx.light_changed = self.gi_light_change_boost_frames > 0
        if self.gi_light_change_boost_frames > 0:
            self.gi_light_change_boost_frames -= 1
        var p_vis_a = self.render_graph.find_compiled_pass("VisBufferOpaqueRaster")
        var p_vis_b = self.render_graph.find_compiled_pass("VisBufferAlphaMaskAndP2")
        ctx.merge_vis_passes = p_vis_a >= 0 and p_vis_b >= 0 and self.render_graph.passes_share_merge_group(p_vis_a, p_vis_b)
        self.last_submit_split_count = 1

        var ctx_addr = Int(Pointer(to=ctx))
        var active_slot = vis_slot
        var async_split_idx = 0
        var did_max_split = False
        var n_batches = len(self.render_graph.command_batches)
        for bi in range(n_batches):
            var batch = self.render_graph.command_batches[bi]
            var is_async_batch = batch.queue_kind == RG_QUEUE_ASYNC_COMPUTE
            var is_max_batch = batch.queue_kind == RG_QUEUE_MAX_COMPUTE
            if is_max_batch:
                if (
                    ctx.did_gi_ex
                    and ctx.want_neural_nrc_live
                    and self.nrc_timeline
                    and self.nrc_queries_buf
                    and self.nrc_train_buf
                    and self.nrc_radiance_buf
                    and self.nrc_cache
                ):
                    var pre_w_sem = self.vk.side_timeline if ctx.f_side > 0 else (
                        self.ext_instances_wait_sem if self.ext_instances_wait_sem != 0 else (
                            self.vk.timeline if self.prev_submitted_fence > 0 else 0
                        )
                    )
                    var pre_w_val = ctx.f_side if ctx.f_side > 0 else (
                        self.ext_instances_wait_val if self.ext_instances_wait_sem != 0 else self.prev_submitted_fence
                    )
                    var v_vk_done = self.nrc_timeline.value().next_value()
                    var f_a = self.vk.submit_with_external_sync(
                        active_slot,
                        wait_semaphore=pre_w_sem,
                        wait_value=pre_w_val,
                        wait_stage=PIPELINE_TOP,
                        signal_semaphore=self.nrc_timeline.value().vk_semaphore,
                        signal_value=v_vk_done,
                    )
                    if f_a == 0:
                        return False
                    self.prev_submitted_fence = 0
                    ctx.f_side = 0
                    ctx.nrc_vk_done_val = v_vk_done
                    ctx.nrc_max_done_val = self.nrc_timeline.value().next_value()
                    var rec_max = self.vk.pooled_recorder_for_frame(active_slot, cur_slot * 4)
                    for r_i in range(batch.first_pass, batch.last_pass + 1):
                        if r_i >= 0 and r_i < len(self.render_graph.compiled_pass_order):
                            var pid = self.render_graph.compiled_pass_order[r_i]
                            _ = self.render_graph.invoke_pass(pid, ctx_addr, active_slot, bi, rec_max[])
                            if not ctx.exec_ok:
                                return False
                    var next_gfx_slot = FRAMES_IN_FLIGHT * 2 + cur_slot
                    if not self.vk.begin_commands(next_gfx_slot):
                        return False
                    active_slot = next_gfx_slot
                    ctx.cmd_b = next_gfx_slot
                    did_max_split = True
                    self.last_submit_split_count += 1
                else:
                    var rec_max2 = self.vk.pooled_recorder_for_frame(active_slot, cur_slot * 4)
                    for r_i in range(batch.first_pass, batch.last_pass + 1):
                        if r_i >= 0 and r_i < len(self.render_graph.compiled_pass_order):
                            var pid = self.render_graph.compiled_pass_order[r_i]
                            _ = self.render_graph.invoke_pass(pid, ctx_addr, active_slot, bi, rec_max2[])
                            if not ctx.exec_ok:
                                return False
            elif is_async_batch and has_async_queue and async_split_idx < 2 and (batch.overlap_capable or batch.wait_timeline_step > 0):
                var side_slot = self.side_cmd_base + async_split_idx * FRAMES_IN_FLIGHT + cur_slot
                if batch.overlap_capable and batch.wait_timeline_step == 0:
                    # Independent overlap-capable async compute batch (#001/#002): if `bi == 0`, flush the
                    # staging-upload preamble (`ring_globals`/`ring_instances`) first so `side_queue` sees live
                    # globals, then launch `side_slot` waiting only on `f_up` so Batch 0 (`SotaAtmosphere`/
                    # `CloudShadowMap`/`DynamicBlasRefitAsync`) overlaps concurrently with Batch 1 VisBuffer!
                    var up_wait_sem = 0
                    var up_wait_val = UInt64(0)
                    if bi == 0:
                        var pre_w_sem0 = self.vk.side_timeline if ctx.f_side > 0 else (self.vk.timeline if self.prev_submitted_fence > 0 else 0)
                        var pre_w_val0 = ctx.f_side if ctx.f_side > 0 else self.prev_submitted_fence
                        var f_up = self.vk.submit_with_wait(active_slot, pre_w_sem0, pre_w_val0, PIPELINE_TOP)
                        if f_up == 0:
                            return False
                        self.prev_submitted_fence = 0
                        ctx.f_side = 0
                        self.last_submit_split_count += 1
                        up_wait_sem = self.vk.timeline
                        up_wait_val = f_up
                        var next_gfx0 = FRAMES_IN_FLIGHT * 4 + cur_slot
                        if not self.vk.begin_commands(next_gfx0):
                            return False
                        active_slot = next_gfx0
                        ctx.cmd_b = next_gfx0
                    if not self.vk.begin_commands(side_slot):
                        return False
                    var rec_side = self.vk.pooled_recorder_for_frame(side_slot, cur_slot * 4 + 1)
                    for r_i in range(batch.first_pass, batch.last_pass + 1):
                        if r_i >= 0 and r_i < len(self.render_graph.compiled_pass_order):
                            var pid = self.render_graph.compiled_pass_order[r_i]
                            _ = self.render_graph.invoke_pass(pid, ctx_addr, side_slot, bi, rec_side[])
                            if not ctx.exec_ok:
                                return False
                    var f_side_val = self.vk.submit_side(side_slot, up_wait_sem, up_wait_val, PIPELINE_COMPUTE)
                    if f_side_val == 0:
                        return False
                    ctx.f_side = f_side_val
                    self.last_async_compute_submits += 1
                    self.render_graph.last_overlap_batches_submitted += 1
                    async_split_idx += 1
                else:
                    # Dependent multi-queue `RgCommandBatch` split: flush open graphics batch (`f_gfx`),
                    # submit `side_slot` waiting on `f_gfx`, and open a fresh graphics CB for subsequent batches.
                    var pre_w_sem = self.vk.side_timeline if ctx.f_side > 0 else (self.vk.timeline if self.prev_submitted_fence > 0 else 0)
                    var pre_w_val = ctx.f_side if ctx.f_side > 0 else self.prev_submitted_fence
                    var pre_w_stg = PIPELINE_TOP
                    var f_gfx = self.vk.submit_with_wait(active_slot, pre_w_sem, pre_w_val, pre_w_stg)
                    if f_gfx == 0:
                        return False
                    self.prev_submitted_fence = 0
                    ctx.f_side = 0
                    self.last_submit_split_count += 1
                    if not self.vk.begin_commands(side_slot):
                        return False
                    var rec_side2 = self.vk.pooled_recorder_for_frame(side_slot, cur_slot * 4 + 1)
                    for r_i in range(batch.first_pass, batch.last_pass + 1):
                        if r_i >= 0 and r_i < len(self.render_graph.compiled_pass_order):
                            var pid = self.render_graph.compiled_pass_order[r_i]
                            _ = self.render_graph.invoke_pass(pid, ctx_addr, side_slot, bi, rec_side2[])
                            if not ctx.exec_ok:
                                return False
                    var f_side_val = self.vk.submit_side(side_slot, self.vk.timeline, f_gfx, PIPELINE_COMPUTE)
                    if f_side_val == 0:
                        return False
                    ctx.f_side = f_side_val
                    self.last_async_compute_submits += 1
                    self.render_graph.last_overlap_batches_submitted += 1
                    async_split_idx += 1
                    var next_gfx_slot = (FRAMES_IN_FLIGHT + cur_slot) if async_split_idx == 1 else (FRAMES_IN_FLIGHT * 3 + cur_slot)
                    if not self.vk.begin_commands(next_gfx_slot):
                        return False
                    active_slot = next_gfx_slot
                    ctx.cmd_b = next_gfx_slot
            else:
                var rec_gfx = self.vk.pooled_recorder_for_frame(active_slot, cur_slot * 4)
                for r_i in range(batch.first_pass, batch.last_pass + 1):
                    if r_i >= 0 and r_i < len(self.render_graph.compiled_pass_order):
                        var pid = self.render_graph.compiled_pass_order[r_i]
                        _ = self.render_graph.invoke_pass(pid, ctx_addr, active_slot, bi, rec_gfx[])
                        if not ctx.exec_ok:
                            return False
            self.render_graph.last_executed_batches += 1

        var cmd_b = ctx.cmd_b
        var nrc_wait_sem = ctx.nrc_wait_sem
        var nrc_wait_val = ctx.nrc_wait_val
        var f_side = ctx.f_side
        out_ldr_off = ctx.out_ldr_off
        var direct_live = ctx.direct_live

        # Extended Linear scRGB `R16G16B16A16_SFLOAT` (`8` bytes/pixel `RGBA16F`, `1.0 = 80 nits`) Output Pack
        # Fallback: only needed for headless readback or when direct swapchain present fell back to copy.
        var want_scrgb_fp16 = ((self.display_mode == AAA_DISPLAY_SCRGB_FP16) or scrgb_swapchain) and (not direct_live)
        if want_scrgb_fp16:
            _ = self._ensure_scrgb_pack_pipeline()
            record_scrgb_pack_pass(
                self.vk,
                cmd_b,
                self.pipe_scrgb_pack,
                self.pipe_layout,
                self.desc_set,
                self.output_w,
                self.output_h,
                self.exposure,
                self.push_scratch,
                self.hdr_paper_white_nits,
            )

        # Feature 13 & 14: Presentation & Ring Synchronization (skip PCIe DMA readback on live swapchain unless forced!)
        if do_readback:
            # DMA-copy final LDR frame + adapted exposure from `DEVICE_LOCAL` VRAM into `HOST_CACHED` readback memory
            self.vk.memory_barrier2(
                cmd_b, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ)
            )
            if rb_slot <= 0 or rb_slot - 1 >= len(self.readback_extra):
                self.vk.copy_buffer(cmd_b, self.buf_post_scratch, AAA_POST_ADAPTED_EXP_WORD * 4, self.buf_ldr_readback, 4, 8)
                self.vk.copy_buffer(cmd_b, self.buf_history, out_ldr_off * 4, self.buf_ldr_readback, 64, self.output_w * self.output_h * 4)
            else:
                self.vk.copy_buffer(cmd_b, self.buf_post_scratch, AAA_POST_ADAPTED_EXP_WORD * 4, self.readback_extra[rb_slot - 1], 4, 8)
                self.vk.copy_buffer(cmd_b, self.buf_history, out_ldr_off * 4, self.readback_extra[rb_slot - 1], 64, self.output_w * self.output_h * 4)
            self.vk.memory_barrier2(cmd_b, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_HOST, Int(ACCESS_HOST_READ))
        if frame_q >= 0:
            self.vk.write_timestamp(cmd_b, frame_q + 1, PIPELINE_BOTTOM)

        var t_submit0 = get_time()
        var submit_cpu_ticks = profile_ticks() if self.gpu_profiler.address != 0 else UInt64(0)
        self.last_cpu_record_ms = (t_submit0 - t_record0) * 1000.0
        var async_swapchain_submit = False
        var wait_sem = nrc_wait_sem if did_max_split else (
            self.vk.side_timeline if f_side > 0 else (
                self.ext_instances_wait_sem if self.ext_instances_wait_sem != 0 else (
                    self.vk.timeline if self.prev_submitted_fence > 0 else 0
                )
            )
        )
        var wait_val = nrc_wait_val if did_max_split else (
            f_side if f_side > 0 else (
                self.ext_instances_wait_val if self.ext_instances_wait_sem != 0 else self.prev_submitted_fence
            )
        )
        var wait_stg = PIPELINE_COMPUTE if did_max_split else PIPELINE_TOP
        # Multi-threaded `JobPool` `CommandRecorder` worker-slice recording (#001):
        # Record 2 disjoint worker command buffers (`cur_slot * 4 + 2`, `cur_slot * 4 + 3`) in parallel
        # via `run_parallel_ctx` with isolated per-worker `VkCommandPool`s & arenas (zero `vk.arena` mutation!),
        # then submit `[cmd_b] + worker_cbs` through the UNIFIED multi-CB `submit_cmd_buffers2*` path on
        # BOTH swapchain AND headless!
        var worker_cbs = self._record_parallel_worker_recorders(cur_slot, 2)
        if self.vk.swapchain != 0:
            if img_idx != NO_IMAGE:
                if (not direct_live) and copy_w > 0 and copy_h > 0:
                    if scrgb_swapchain:
                        # Copy 8-byte/pixel `R16G16B16A16_SFLOAT` Extended Linear scRGB buffer (NEVER 4-byte PQ words!)
                        self.vk.copy_to_image(
                            cmd_b,
                            self.buf_post_scratch,
                            self.output_w,
                            img_idx,
                            UInt64(AAA_POST_BLOOM_BASE * 4),
                            copy_w,
                            copy_h,
                        )
                    else:
                        self.vk.copy_to_image(
                            cmd_b,
                            self.buf_history,
                            self.output_w,
                            img_idx,
                            UInt64(out_ldr_off * 4),
                            copy_w,
                            copy_h,
                        )
                var f: UInt64
                if cmd_b >= 0 and cmd_b < len(self.vk.command_buffers) and self.vk.end_commands(cmd_b):
                    var cbs = List[Int](capacity=1 + len(worker_cbs))
                    cbs.append(self.vk.command_buffers[cmd_b])
                    for wi in range(len(worker_cbs)):
                        cbs.append(worker_cbs[wi])
                    f = self.vk.submit_cmd_buffers2_and_present(
                        cur_slot,
                        img_idx,
                        cbs,
                        extra_wait_sem=wait_sem,
                        extra_wait_val=wait_val,
                        extra_wait_stage=wait_stg,
                    )
                    if f != 0 and len(cbs) > 1:
                        self.last_multi_cb_submits += 1
                        self.last_worker_recorder_submits += len(worker_cbs)
                else:
                    if cmd_b != cur_slot:
                        var saved_cmd_a = self.vk.command_buffers[cur_slot]
                        self.vk.command_buffers[cur_slot] = self.vk.command_buffers[cmd_b]
                        self.vk.command_buffers[cmd_b] = saved_cmd_a
                        f = self.vk.submit_and_present(
                            cur_slot,
                            img_idx,
                            extra_wait_sem=wait_sem,
                            extra_wait_val=wait_val,
                            extra_wait_stage=wait_stg,
                        )
                        self.vk.command_buffers[cmd_b] = self.vk.command_buffers[cur_slot]
                        self.vk.command_buffers[cur_slot] = saved_cmd_a
                    else:
                        f = self.vk.submit_and_present(
                            cur_slot,
                            img_idx,
                            extra_wait_sem=wait_sem,
                            extra_wait_val=wait_val,
                            extra_wait_stage=wait_stg,
                        )
                self.frame_fences[cur_slot] = f
                self.prev_submitted_fence = f
                if self.vk.skipped > skipped_before:
                    # Hard `VK_ERROR_OUT_OF_DATE_KHR`: recreate swapchain immediately on next frame.
                    self.swapchain_out_of_date = True
                elif self.vk.swapchain_out_of_date:
                    var dim_changed_p = (
                        self.vk.swapchain_width != self.output_w or self.vk.swapchain_height != self.output_h
                    )
                    if dim_changed_p or (get_time() - self.last_suboptimal_recreate_sec >= 0.5):
                        self.swapchain_out_of_date = True
                    else:
                        self.vk.swapchain_out_of_date = False
                if do_readback and f != 0:
                    var ok_w = self.vk.wait(f)
                    self.frame_fences[cur_slot] = 0
                    self.prev_submitted_fence = 0
                    self._flush_slot_retirements(cur_slot)
                    if not ok_w:
                        return False
                elif f != 0:
                    async_swapchain_submit = True
            else:
                # `NO_IMAGE` / `VK_ERROR_OUT_OF_DATE_KHR`: finish command buffer, flag swapchain resize, and sync targets!
                var f = self.vk.submit_with_wait(cmd_b, wait_sem, wait_val, wait_stg)
                self.frame_fences[cur_slot] = f
                if f != 0:
                    var ok_w = self.vk.wait(f)
                    self.frame_fences[cur_slot] = 0
                    self.prev_submitted_fence = 0
                    self._flush_slot_retirements(cur_slot)
                    if not ok_w:
                        return False
                self.prev_submitted_fence = 0
                self.swapchain_out_of_date = True
                if (
                    self.vk.swapchain_width > 0
                    and self.vk.swapchain_height > 0
                    and (self.vk.swapchain_width != self.output_w or self.vk.swapchain_height != self.output_h)
                ):
                    _ = self.resize(self.vk.swapchain_width, self.vk.swapchain_height)
        else:
            var f: UInt64
            if cmd_b >= 0 and cmd_b < len(self.vk.command_buffers) and len(worker_cbs) > 0 and self.vk.end_commands(cmd_b):
                var cbs = List[Int](capacity=1 + len(worker_cbs))
                cbs.append(self.vk.command_buffers[cmd_b])
                for wi in range(len(worker_cbs)):
                    cbs.append(worker_cbs[wi])
                var waits = List[VkSubmit2SemaphoreDesc]()
                if wait_sem != 0 and wait_val > 0:
                    waits.append(VkSubmit2SemaphoreDesc(wait_sem, wait_val, wait_stg, UInt32(0)))
                var extra_sigs = List[VkSubmit2SemaphoreDesc]()
                f = self.vk.submit_cmd_buffers2_timeline(cbs, waits, extra_sigs)
                if f != 0:
                    self.last_multi_cb_submits += 1
                    self.last_worker_recorder_submits += len(worker_cbs)
            else:
                f = self.vk.submit_with_wait(cmd_b, wait_sem, wait_val, wait_stg)
            self.frame_fences[cur_slot] = f
            self.prev_submitted_fence = f
            if f == 0:
                return False
            if defer_this:
                # Phase A: do not wait; the next `render_frame()` (or `flush_deferred_frame()`) retires it.
                self.pending_slot = cur_slot
                self.pending_prof_pairs = prof_pairs.copy()
                self.pending_frame_q = frame_q
                self.pending_query_frame_index = self.frame_index
                self.pending_query_cpu_ticks = submit_cpu_ticks
                self.pending_n_inst = n_inst
            elif do_readback:
                var ok_w = self.vk.wait(f)
                self.frame_fences[cur_slot] = 0
                self.prev_submitted_fence = 0
                self._flush_slot_retirements(cur_slot)
                if not ok_w:
                    return False
        self.last_cpu_submit_wait_ms = (get_time() - t_submit0) * 1000.0

        if async_swapchain_submit:
            # Defer `VkQueryPool` timestamp readback by `FRAMES_IN_FLIGHT` frames until `vk.wait(frame_fences[cur_slot])`
            # completes in `begin_frame()` — capture submission-time `frame_index` & `profile_ticks()` (#024)!
            if cur_slot < len(self.slot_has_pending_queries):
                self.slot_prof_pairs[cur_slot] = prof_pairs^
                self.slot_frame_q[cur_slot] = frame_q
                if cur_slot < len(self.slot_query_frame_index):
                    self.slot_query_frame_index[cur_slot] = self.frame_index
                if cur_slot < len(self.slot_query_cpu_ticks):
                    self.slot_query_cpu_ticks[cur_slot] = submit_cpu_ticks
                self.slot_has_pending_queries[cur_slot] = True
        elif self.pending_slot < 0:
            if do_readback:
                self.last_culled_meshlet_draws = Int(get32(self.buf_ldr_readback.cpu_address)) if (n_inst > 0 and self.buf_ldr_readback.cpu_address != 0) else 0
                self.readback_ready_slot = 0
                var tc_rb = self._readback_address()
                if tc_rb != 0:
                    for cls_i in range(AAA_SHADE_CLASS_COUNT):
                        self.last_tile_classify_counts[cls_i] = Int(get32(tc_rb + 12 + cls_i * 4))
                if use_sota_shadow_gpu:
                    self.sota_shadow_gpu.read_stats()
                    self.vsm.newly_rendered_pages_last_frame = self.sota_shadow_gpu.dirty_last
                    self.vsm.cached_hits_last_frame = self.sota_shadow_gpu.cached_hits_last
                    self.last_vsm_dirty_pages = self.sota_shadow_gpu.dirty_last

            # Read hardware `VkQueryPool` 64-bit GPU timestamps and convert delta ticks -> nanoseconds/milliseconds!
            self._read_gpu_timings(prof_pairs, frame_q, self.frame_index, submit_cpu_ticks)

        self.prev_view_proj = vp_m^
        self.prev_cam_pos = self.cam_pos
        self.has_prev_cam = True
        self.pt_prev_cam_pos = self.cam_pos
        self.pt_prev_cam_fwd = self.cam_fwd
        self.pt_prev_cam_right = self.cam_right
        self.pt_prev_cam_up = self.cam_up
        self.pt_prev_near_z = self.near_z
        self.pt_prev_tan_x = tan_x
        self.pt_prev_tan_y = tan_y
        self.pt_prev_fov_y_deg = self.fov_y_deg
        self.pt_has_prev_cam = True
        if self.external_scene_time_sec < Float32(0.0):
            self.scene_time_sec += Float32(1.0 / 60.0)
            if not (run_pathtrace and not self.pt_freeze_accum_reset):
                self.cloud_wind_offset = self.cloud_wind_offset + self.cloud_wind_velocity * Float32(1.0 / 60.0)
        self.frame_index += 1
        return True

    def _read_gpu_timings(
        mut self,
        prof_pairs: List[Tuple[String, Int]],
        frame_q: Int,
        recorded_frame_index: Int = -1,
        recorded_cpu_ticks: UInt64 = UInt64(0),
    ):
        self.render_graph.pass_timings.clear()
        self.render_graph.total_gpu_ms = 0.0
        var eff_frame_idx = recorded_frame_index if recorded_frame_index >= 0 else self.frame_index
        var cpu_ref_t = recorded_cpu_ticks if recorded_cpu_ticks != UInt64(0) else (
            profile_ticks() if self.gpu_profiler.address != 0 else UInt64(0)
        )
        if len(self.scratch_q_buf) < 2:
            self.scratch_q_buf.resize(2, 0)
        if len(prof_pairs) > 0:
            var base_gpu_ns = UInt64(0)
            var has_base_gpu = False
            for pp_i in range(len(prof_pairs)):
                ref pp = prof_pairs[pp_i]
                self.scratch_q_buf[0] = 0
                self.scratch_q_buf[1] = 0
                if self.vk.read_queries(pp[1], 2, Int(self.scratch_q_buf.unsafe_ptr())):
                    var t0_q = self.scratch_q_buf[0]
                    var t1_q = self.scratch_q_buf[1]
                    var start_ns = UInt64(Float64(t0_q) * self.vk.timestamp_period)
                    var end_ns = UInt64(Float64(t1_q) * self.vk.timestamp_period) if t1_q >= t0_q else start_ns
                    if not has_base_gpu:
                        base_gpu_ns = start_ns
                        has_base_gpu = True
                    var delta_ticks = (t1_q - t0_q) if t1_q >= t0_q else UInt64(0)
                    var ns_f = Float64(delta_ticks) * self.vk.timestamp_period
                    var ms_f = ns_f * 1.0e-6
                    self.render_graph.pass_timings.append(AaaGpuPassTiming(pp[0], UInt64(ns_f), ms_f))
                    self.render_graph.total_gpu_ms += ms_f
                    if self.gpu_profiler.address != 0:
                        var zname = String("GPU.") + pp[0]
                        var zid = ZONE_GPU_RASTER
                        if zname in self.gpu_profiler_zone_ids:
                            try:
                                zid = self.gpu_profiler_zone_ids[zname]
                            except:
                                zid = ZONE_GPU_RASTER
                        elif pp[0].find("Bloom") >= 0:
                            zid = ZONE_GPU_BLOOM
                        elif pp[0].find("Particle") >= 0 or pp[0].find("Vfx") >= 0 or pp[0].find("3DGS") >= 0:
                            zid = ZONE_GPU_PARTICLES
                        elif pp[0].find("TSR") >= 0 or pp[0].find("FXAA") >= 0 or pp[0].find("ReBLUR") >= 0 or pp[0].find("SVGF") >= 0:
                            zid = ZONE_GPU_SMOOTH
                        elif pp[0].find("Sky") >= 0 or pp[0].find("Atmosphere") >= 0 or pp[0].find("Froxel") >= 0 or pp[0].find("Cloud") >= 0:
                            zid = ZONE_GPU_BACKDROP
                        elif pp[0].find("Tonemap") >= 0 or pp[0].find("Display") >= 0 or pp[0].find("UI") >= 0 or pp[0].find("OIT") >= 0:
                            zid = ZONE_GPU_COMPOSE
                        self.gpu_profiler.record_gpu_ns(
                            zid, eff_frame_idx, start_ns, end_ns, cpu_ref_t, base_gpu_ns
                        )
        if frame_q >= 0:
            self.scratch_q_buf[0] = 0
            self.scratch_q_buf[1] = 0
            if self.vk.read_queries(frame_q, 2, Int(self.scratch_q_buf.unsafe_ptr())) and self.scratch_q_buf[1] >= self.scratch_q_buf[0]:
                var f_t0 = UInt64(Float64(self.scratch_q_buf[0]) * self.vk.timestamp_period)
                var f_t1 = UInt64(Float64(self.scratch_q_buf[1]) * self.vk.timestamp_period)
                self.last_frame_gpu_ms = Float64(self.scratch_q_buf[1] - self.scratch_q_buf[0]) * self.vk.timestamp_period * 1.0e-6
                if self.gpu_profiler.address != 0:
                    self.gpu_profiler.record_gpu_ns(
                        ZONE_GPU_FRAME, eff_frame_idx, f_t0, f_t1, cpu_ref_t, f_t0
                    )

    def _readback_address(self) -> Int:
        """`cpu_address` of the readback buffer holding the latest completed frame."""
        if self.readback_ready_slot <= 0 or self.readback_ready_slot - 1 >= len(self.readback_extra):
            return self.buf_ldr_readback.cpu_address
        return self.readback_extra[self.readback_ready_slot - 1].cpu_address

    def _retire_pending_frame(mut self):
        """Deferred readback: waits on the in-flight frame's fence, then publishes its readback buffer,
        meshlet counter and GPU timestamps. No-op when nothing is pending (default synchronous mode)."""
        if self.pending_slot < 0:
            return
        var slot = self.pending_slot
        self.pending_slot = -1
        if slot < len(self.frame_fences) and self.frame_fences[slot] != 0:
            _ = self.vk.wait(self.frame_fences[slot])
            if self.prev_submitted_fence <= self.frame_fences[slot]:
                self.prev_submitted_fence = 0
            self.frame_fences[slot] = 0
        self._flush_slot_retirements(slot)
        self.readback_ready_slot = slot
        var tc_rb = self._readback_address()
        self.last_culled_meshlet_draws = Int(get32(tc_rb)) if (self.pending_n_inst > 0 and tc_rb != 0) else 0
        if tc_rb != 0:
            for cls_i in range(AAA_SHADE_CLASS_COUNT):
                self.last_tile_classify_counts[cls_i] = Int(get32(tc_rb + 12 + cls_i * 4))
        var pairs = self.pending_prof_pairs^
        self.pending_prof_pairs = List[Tuple[String, Int]]()
        self._read_gpu_timings(
            pairs, self.pending_frame_q, self.pending_query_frame_index, self.pending_query_cpu_ticks
        )
        self.pending_frame_q = -1
        self.pending_query_frame_index = 0
        self.pending_query_cpu_ticks = UInt64(0)
        if self.sota_shadow.gpu_pages and self.sota_shadow_gpu.ready and self.sota_shadow_gpu.buf.size > 0:
            self.sota_shadow_gpu.read_stats()
            self.vsm.newly_rendered_pages_last_frame = self.sota_shadow_gpu.dirty_last
            self.vsm.cached_hits_last_frame = self.sota_shadow_gpu.cached_hits_last
            self.last_vsm_dirty_pages = self.sota_shadow_gpu.dirty_last

    def flush_deferred_frame(mut self):
        """Deferred readback: block until the last submitted frame is done so `readback_pixels_into()`
        returns it (e.g. before a screenshot or when leaving deferred mode)."""
        self._retire_pending_frame()
        for s_i in range(len(self.frame_fences)):
            if self.frame_fences[s_i] == 0:
                self._flush_slot_retirements(s_i)

    def get_adapted_exposure(self) -> Tuple[Float32, Float32]:
        """Returns `(adapted_exposure, avg_scene_luminance)` computed on GPU by `aaa_adapt_exposure_shader`."""
        var rb_addr = self._readback_address()
        if not self.active or rb_addr == 0:
            return (Float32(1.0), Float32(0.0))
        var exp_u = get32(rb_addr + 4)
        var lum_u = get32(rb_addr + 8)
        return (bitcast[DType.float32](exp_u), bitcast[DType.float32](lum_u))

    def get_gpu_pass_timings(self) -> List[AaaGpuPassTiming]:
        return self.render_graph.pass_timings.copy()

    def readback_pixels_into(self, mut dst: List[UInt32]):
        """Zero-allocation `HOST_CACHED` frame readback straight into `dst` (`SimdCanvas.pixels`)!"""
        var n = self.output_w * self.output_h
        if n <= 0:
            return
        if len(dst) < n:
            dst.resize(n, 0)
        var rb_addr = self._readback_address()
        if not self.active or rb_addr == 0:
            for i in range(n):
                dst[i] = 0
            return
        _ = external_call[
            "memcpy", Int
        ](Int(dst.unsafe_ptr()), rb_addr + 64, n * 4)

    def readback_pixels(self) -> List[UInt32]:
        var n = self.output_w * self.output_h
        if n <= 0:
            return List[UInt32]()
        var out = List[UInt32](length=n, fill=0)
        self.readback_pixels_into(out)
        return out^

    def readback_resolved_hdr(mut self) -> List[Vec3]:
        """Reads back linear HDR `(R, G, B)` resolved by `FlintTSR v4` / path tracer before display OETF."""
        var n = self.output_w * self.output_h
        var max_pix = max(n, self.render_w * self.render_h)
        var out = List[Vec3](length=n, fill=Vec3())
        if not self.active or n <= 0:
            return out^
        if self.tsr4_frames_executed > 0 and self.buf_hdr_out.vk_buffer != 0 and self.buf_hdr_out.size >= n * 32:
            var rb8 = self.vk.create_buffer(n * 32, local=False, cpu_reads=True)
            if rb8.vk_buffer == 0 or rb8.cpu_address == 0:
                self.vk.destroy_buffer(rb8)
                return out^
            self.vk.wait_idle()
            if self.vk.begin_commands(0):
                self.vk.copy_buffer(0, self.buf_hdr_out, 0, rb8, 0, n * 32)
                self.vk.memory_barrier2(0, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_HOST, Int(ACCESS_HOST_READ))
                var f = self.vk.submit(0)
                if f != 0 and self.vk.wait(f):
                    var raw_f = List[Float32](length=n * 8, fill=0.0)
                    _ = external_call["memcpy", Int](Int(raw_f.unsafe_ptr()), rb8.cpu_address, n * 32)
                    for i in range(n):
                        out[i] = Vec3(raw_f[i * 8 + 0], raw_f[i * 8 + 1], raw_f[i * 8 + 2])
                    _ = len(raw_f)
            self.vk.destroy_buffer(rb8)
            return out^
        var last_written_hist = (max_pix * 20) if ((self.frame_index - 1) & 1) == 0 else (max_pix * 16)
        if self.buf_history.vk_buffer == 0:
            return out^
        var rb = self.vk.create_buffer(n * 16, local=False, cpu_reads=True)
        if rb.vk_buffer == 0 or rb.cpu_address == 0:
            self.vk.destroy_buffer(rb)
            return out^
        self.vk.wait_idle()
        if self.vk.begin_commands(0):
            self.vk.copy_buffer(0, self.buf_history, last_written_hist * 4, rb, 0, n * 16)
            self.vk.memory_barrier2(0, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_HOST, Int(ACCESS_HOST_READ))
            var f = self.vk.submit(0)
            if f != 0 and self.vk.wait(f):
                var raw_f = List[Float32](length=n * 4, fill=0.0)
                _ = external_call[
                    "memcpy", Int
                ](Int(raw_f.unsafe_ptr()), rb.cpu_address, n * 16)
                for i in range(n):
                    out[i] = Vec3(raw_f[i * 4 + 0], raw_f[i * 4 + 1], raw_f[i * 4 + 2])
                _ = len(raw_f)
        self.vk.destroy_buffer(rb)
        return out^

    def readback_scrgb_rgba16f_words(mut self) -> List[UInt32]:
        """Reads back `8`-byte/pixel `R16G16B16A16_SFLOAT` (`2 x UInt32` per pixel) Extended Linear scRGB words (`1.0 = 80 nits`)."""
        var n_words = self.output_w * self.output_h * 2
        var out = List[UInt32](length=n_words, fill=0)
        if not self.active or self.buf_post_scratch.vk_buffer == 0 or n_words <= 0:
            return out^
        if (AAA_POST_BLOOM_BASE + n_words) * 4 <= self.buf_post_scratch.size:
            var rb = self.vk.create_buffer(n_words * 4, local=False, cpu_reads=True)
            if rb.vk_buffer != 0 and rb.cpu_address != 0:
                self.vk.wait_idle()
                if self.vk.begin_commands(0):
                    self.vk.copy_buffer(0, self.buf_post_scratch, AAA_POST_BLOOM_BASE * 4, rb, 0, n_words * 4)
                    self.vk.memory_barrier2(
                        0, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_WRITE), PIPELINE_HOST, Int(ACCESS_HOST_READ)
                    )
                    var f = self.vk.submit(0)
                    if f != 0 and self.vk.wait(f):
                        _ = external_call[
                            "memcpy", Int
                        ](Int(out.unsafe_ptr()), rb.cpu_address, n_words * 4)
            self.vk.destroy_buffer(rb)
        return out^

    # ------------------------------------------------------------------------------------------
    # GPU robustness: device loss + recovery, deferred mesh removal, async geometry upload,
    # OOM fallbacks and runtime render scale. State lives in `self.gpu_robust`.
    # ------------------------------------------------------------------------------------------

    def is_device_lost(self) -> Bool:
        """True after a submit, wait, acquire or present reported VK_ERROR_DEVICE_LOST (or the fault hook
        simulated it). `render_frame` then returns False until `recover_from_device_loss` succeeds."""
        return self.vk.is_device_lost()

    def device_generation(self) -> Int:
        """Bumps on every successful recovery: textures, IBL, VAT clips and skinned meshes must be
        uploaded again by their owners (geometry and materials are restored automatically)."""
        return self.gpu_robust.device_generation

    def _robust_frame_tick(mut self) -> Bool:
        """Per-frame upkeep: retire finished uploads and apply mesh removals whose frames retired."""
        if self.vk.is_device_lost():
            return False
        self.gpu_robust.uploads.poll(self.vk)
        if self.gpu_robust.removals.pending_count() > 0 or len(self.gpu_robust.removals.blas) > 0:
            var done = self.vk.timeline_value()
            var ready = self.gpu_robust.removals.take_ready(self.vk, done, False)
            var removed_any = False
            for mid in ready:
                if self.geom.remove_mesh(mid):
                    removed_any = True
            if removed_any:
                self.packed_meshlets_dirty = True
                self.packed_meshlets_full_resync = True
        return True

    def flush_gpu_uploads(mut self):
        """Waits for every async upload (mesh, BLAS, texture) and applies pending removals now."""
        self.gpu_robust.uploads.drain(self.vk)
        if self.vk.device != 0 and not self.vk.is_device_lost():
            self.vk.wait_idle()
        var ready = self.gpu_robust.removals.take_ready(self.vk, 0, True)
        var removed_any = False
        for mid in ready:
            if self.geom.remove_mesh(mid):
                removed_any = True
        if removed_any:
            self.packed_meshlets_dirty = True
            self.packed_meshlets_full_resync = True

    def _upload_mesh_ranges(
        mut self, sp: GeomMeshSpan, entry: CookedMeshEntry, need_blas: Bool, allow_update: Bool, opaque: Bool
    ) -> VulkanAccelStruct:
        """Copies the pool ranges in `sp` to the GPU geometry buffers and optionally builds the mesh's BLAS,
        all in one async upload (own staging + scratch, retired by timeline value). An allocation failure
        degrades (no BLAS / no upload) and is counted in `gpu_robust.oom_fallbacks`."""
        var vb_start = sp.first_vertex * AAA_VERTEX_BYTES
        var vb_len = sp.vertex_count * AAA_VERTEX_BYTES
        var ib_start = sp.first_index * 4
        var ib_len = sp.index_count * 4
        var mb_start = sp.first_meshlet * AAA_MESHLET_WORDS * 4
        var mb_len = sp.meshlet_count * AAA_MESHLET_WORDS * 4
        var ok_vb = self._grow_storage_buffer(vb_start + vb_len, BIND_AAA_VERTICES, BUFFER_USAGE_AS_BUILD_INPUT_KHR, True, True)
        var ok_ib = self._grow_storage_buffer(ib_start + ib_len, BIND_AAA_INDICES, BUFFER_USAGE_INDEX | BUFFER_USAGE_AS_BUILD_INPUT_KHR, True, True)
        var ok_mb = self._grow_storage_buffer(mb_start + mb_len, BIND_AAA_MESHLETS, 0, False, True)
        self.gpu_robust.last_upload_failed = True
        if not (ok_vb and ok_ib and ok_mb):
            self.gpu_robust.oom_fallbacks += 1
            return VulkanAccelStruct()
        var st_ib = (vb_len + 15) & ~15
        var st_mb = st_ib + ((ib_len + 15) & ~15)
        var total_st = st_mb + ((mb_len + 15) & ~15)
        if total_st == 0 and not need_blas:
            self.gpu_robust.last_upload_failed = False
            return VulkanAccelStruct()
        # Dedicated async DMA transfer queue fast-path for pure geometry uploads (zero staging buffer allocation!)
        if not need_blas and total_st > 0 and total_st <= 1536 * 1024 and self.gpu_robust.uploads.has_transfer_ring():
            var tx = self.gpu_robust.uploads.begin_transfer(self.vk)
            var t_cmd = tx[0]
            var t_slot = tx[1]
            if t_cmd >= 0 and t_slot >= 0:
                var ok_stage = True
                var sl_v = StagingSlice()
                var sl_i = StagingSlice()
                var sl_m = StagingSlice()
                if vb_len > 0:
                    sl_v = self.gpu_robust.uploads.stage_transfer_bytes(
                        self.vk, t_slot, Int(self.geom.vertex_words.unsafe_ptr()) + vb_start, vb_len
                    )
                    if sl_v.size < vb_len:
                        ok_stage = False
                if ok_stage and ib_len > 0:
                    sl_i = self.gpu_robust.uploads.stage_transfer_bytes(
                        self.vk, t_slot, Int(self.geom.index_words.unsafe_ptr()) + ib_start, ib_len
                    )
                    if sl_i.size < ib_len:
                        ok_stage = False
                if ok_stage and mb_len > 0:
                    sl_m = self.gpu_robust.uploads.stage_transfer_bytes(
                        self.vk, t_slot, Int(self.geom.meshlet_words.unsafe_ptr()) + mb_start, mb_len
                    )
                    if sl_m.size < mb_len:
                        ok_stage = False
                if ok_stage:
                    if vb_len > 0:
                        self.gpu_robust.uploads.transfer_ring.record_copy(self.vk, t_cmd, t_slot, sl_v, self.buf_vertices, vb_start)
                    if ib_len > 0:
                        self.gpu_robust.uploads.transfer_ring.record_copy(self.vk, t_cmd, t_slot, sl_i, self.buf_indices, ib_start)
                    if mb_len > 0:
                        self.gpu_robust.uploads.transfer_ring.record_copy(self.vk, t_cmd, t_slot, sl_m, self.buf_meshlets, mb_start)
                    if self.gpu_robust.uploads.submit_transfer(self.vk, t_cmd, t_slot) != 0:
                        self.gpu_robust.last_upload_failed = False
                        return VulkanAccelStruct()
                else:
                    _ = self.gpu_robust.uploads.submit_transfer(self.vk, t_cmd, t_slot)
        var staging = GpuBuffer()
        if total_st > 0:
            staging = self.vk.create_buffer(total_st, local=False)
            if staging.cpu_address == 0:
                if staging.size > 0:
                    self.vk.destroy_buffer(staging)
                self.gpu_robust.oom_fallbacks += 1
                return VulkanAccelStruct()
            if vb_len > 0:
                _ = external_call["memcpy", Int](staging.cpu_address, Int(self.geom.vertex_words.unsafe_ptr()) + vb_start, vb_len)
            if ib_len > 0:
                _ = external_call["memcpy", Int](staging.cpu_address + st_ib, Int(self.geom.index_words.unsafe_ptr()) + ib_start, ib_len)
            if mb_len > 0:
                _ = external_call["memcpy", Int](staging.cpu_address + st_mb, Int(self.geom.meshlet_words.unsafe_ptr()) + mb_start, mb_len)
        var cmd = self.gpu_robust.uploads.begin(self.vk)
        if cmd < 0:
            if staging.size > 0:
                self.vk.destroy_buffer(staging)
            return VulkanAccelStruct()
        if vb_len > 0:
            self.vk.copy_buffer(cmd, staging, 0, self.buf_vertices, vb_start, vb_len)
        if ib_len > 0:
            self.vk.copy_buffer(cmd, staging, st_ib, self.buf_indices, ib_start, ib_len)
        if mb_len > 0:
            self.vk.copy_buffer(cmd, staging, st_mb, self.buf_meshlets, mb_start, mb_len)
        if total_st > 0:
            self.vk.memory_barrier2(
                cmd,
                PIPELINE_TRANSFER,
                Int(ACCESS_TRANSFER_WRITE),
                PIPELINE_ALL_COMMANDS,
                Int(ACCESS_MEMORY_READ | ACCESS_SHADER_READ | ACCESS_INDIRECT_READ | ACCESS_AS_READ_KHR),
            )
        var blas = VulkanAccelStruct()
        var scratch = GpuBuffer()
        var scratch_proxy = GpuBuffer()
        if need_blas:
            var v_addr = self.vk.buffer_device_address(self.buf_vertices)
            var i_addr = self.vk.buffer_device_address(self.buf_indices) + UInt64(entry.first_index * 4)
            var max_v = max(0, entry.first_vertex + entry.vertex_count - 1)
            var do_compact = not allow_update
            blas = build_blas_triangles_ex(
                self.vk,
                cmd,
                v_addr,
                AAA_VERTEX_BYTES,
                max_v,
                i_addr,
                entry.triangle_count,
                scratch,
                allow_update=allow_update,
                opaque=opaque,
                allow_compaction=do_compact,
            )
            self.dynamic_blas_scratch_bytes = max(self.dynamic_blas_scratch_bytes, scratch.size)
            if blas.handle == 0:
                self.gpu_robust.oom_fallbacks += 1  # the mesh renders, it just casts no ray-traced shadows
            self.vk.memory_barrier2(
                cmd,
                PIPELINE_AS_BUILD_KHR,
                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                PIPELINE_AS_BUILD_KHR | PIPELINE_COMPUTE,
                Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
            )
            if blas.handle != 0 and do_compact and entry.mesh_id >= 0:
                _ = self.bvh_mgr.record_compaction_size_query(
                    self.vk, cmd, entry.mesh_id, blas, self.vk.next_signal
                )
            # Build & register coarse LOD proxy BLAS for distant RT instances (`select_blas_address_for_distance`)
            if blas.handle != 0 and entry.lod_count > 1 and not allow_update and entry.mesh_id >= 0:
                var coarse_idx = min(3, entry.lod_count - 1)
                var coarse_lod = entry.lods[coarse_idx]
                if (
                    coarse_lod.triangle_count > 0
                    and coarse_lod.triangle_count < entry.triangle_count
                    and coarse_lod.first_meshlet >= 0
                    and coarse_lod.first_meshlet < len(self.geom.meshlets)
                ):
                    var c_first_idx = self.geom.meshlets[coarse_lod.first_meshlet].first_tri * 3
                    var c_i_addr = self.vk.buffer_device_address(self.buf_indices) + UInt64(c_first_idx * 4)
                    var c_max_v = max(max_v, sp.first_vertex + sp.vertex_count - 1)
                    var proxy_blas = build_blas_triangles_ex(
                        self.vk,
                        cmd,
                        v_addr,
                        AAA_VERTEX_BYTES,
                        c_max_v,
                        c_i_addr,
                        coarse_lod.triangle_count,
                        scratch_proxy,
                        allow_update=False,
                        opaque=opaque,
                        allow_compaction=False,
                    )
                    if proxy_blas.handle != 0:
                        self.vk.memory_barrier2(
                            cmd,
                            PIPELINE_AS_BUILD_KHR,
                            Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR),
                            PIPELINE_AS_BUILD_KHR | PIPELINE_COMPUTE,
                            Int(ACCESS_AS_WRITE_KHR | ACCESS_AS_READ_KHR | ACCESS_SHADER_READ),
                        )
                        self.bvh_mgr.register_coarse_proxy_blas(entry.mesh_id, proxy_blas^, c_first_idx)
        var retire = List[GpuBuffer]()
        if staging.size > 0:
            retire.append(staging^)
        if scratch.size > 0:
            retire.append(scratch^)
        if scratch_proxy.size > 0:
            retire.append(scratch_proxy^)
        self.gpu_robust.last_upload_failed = self.gpu_robust.uploads.submit(self.vk, cmd, retire^) == 0
        return blas^

    def _retire_mesh(mut self, mesh_id: Int):
        """Stops drawing `mesh_id` now; its ranges and BLAS are released once every submitted frame retires."""
        var fence: UInt64 = 0
        if self.vk.next_signal > 1:
            fence = self.vk.next_signal - 1
        var blas = VulkanAccelStruct()
        if mesh_id < len(self.mesh_blas):
            swap(blas, self.mesh_blas[mesh_id])
        var hidden = CookedMeshEntry()
        hidden.mesh_id = mesh_id
        hidden.material_id = self.geom.meshes[mesh_id].material_id
        hidden.lod_count = 0
        self.geom.meshes[mesh_id] = hidden^
        var kept = List[AaaDrawInstance]()
        for i in range(len(self.frame_instances)):
            if self.frame_instances[i].mesh_id != mesh_id:
                kept.append(self.frame_instances[i].copy())
        self.frame_instances = kept^
        self.gpu_robust.removals.push(mesh_id, fence, blas^)
        self.vsm.invalidate_all()

    def free_mesh(mut self, mesh_id: Int) -> Bool:
        """v5 compatibility alias for `remove_mesh`."""
        return self.remove_mesh(mesh_id)

    def remove_mesh(mut self, mesh_id: Int) -> Bool:
        """Unloads a mesh added with `add_mesh`: it stops drawing at once, and its vertex/index/meshlet ranges
        return to the pool (for later `add_mesh` calls) when the frames in flight retire. Skinned meshes go
        through `remove_skinned_mesh`. False if the id is unknown, already removed, or skinned."""
        if mesh_id < 0 or mesh_id >= len(self.geom.mesh_spans) or not self.geom.mesh_spans[mesh_id].live:
            return False
        if self.geom.meshes[mesh_id].lod_count == 0:
            return False
        if mesh_id < len(self.skinned_mesh_flags) and self.skinned_mesh_flags[mesh_id]:
            return False
        self._retire_mesh(mesh_id)
        return True

    def remove_skinned_mesh(mut self, skin: AaaSkinnedMeshEntry) -> Bool:
        """Unloads a skinned mesh and frees its bind vertices, bone palette and morph slots for reuse."""
        var mid = skin.mesh_entry.mesh_id
        if mid < 0 or mid >= len(self.geom.mesh_spans) or not self.geom.mesh_spans[mid].live:
            return False
        if self.geom.meshes[mid].lod_count == 0:
            return False
        self._remove_pending_skin_update(skin)
        self.skin_arena.vertex_cursor = self.skin_bind_cursor
        self.skin_arena.bone_cursor = self.skin_bone_cursor
        self.skin_arena.morph_weight_cursor = self.skin_morph_weight_cursor
        self.skin_arena.morph_delta_cursor = self.skin_morph_delta_cursor
        self.skin_arena.free_vertices_range(skin.skin_bind_first_slot, skin.vertex_count)
        self.skin_arena.free_bone_palette(skin.bone_palette_offset, skin.bone_count)
        self.skin_arena.free_morph_targets(
            skin.morph_weight_first_slot, skin.morph_delta_first_slot, skin.morph_count, skin.vertex_count
        )
        self.skin_bind_cursor = self.skin_arena.vertex_cursor
        self.skin_bone_cursor = self.skin_arena.bone_cursor
        self.skin_morph_weight_cursor = self.skin_arena.morph_weight_cursor
        self.skin_morph_delta_cursor = self.skin_arena.morph_delta_cursor
        var first_bone = skin.bone_palette_offset // 8
        for b in range(first_bone, first_bone + max(1, skin.bone_count)):
            if b >= 0 and b < len(self.skin_bones_initialized):
                self.skin_bones_initialized[b] = False
        if mid < len(self.skinned_mesh_flags):
            self.skinned_mesh_flags[mid] = False
        self._retire_mesh(mid)
        return True

    def _evict_streamed_for_memory(mut self) -> Bool:
        """Out-of-memory fallback: evicts the largest streamed texture (it shows the fallback white until the
        streamer brings it back), waits for the frames in flight so its memory is really freed. False if
        there was nothing to evict."""
        var best = -1
        var best_bytes = 0
        var best_i = -1
        for i in range(len(self.gpu_robust.streamed_slots)):
            var s = self.gpu_robust.streamed_slots[i]
            if s >= 0 and s < len(self.bindless_vram_bytes) and s != self.fallback_white_slot:
                if self.bindless_vram_bytes[s] > best_bytes and self.bindless_images[s].image != 0:
                    best_bytes = self.bindless_vram_bytes[s]
                    best = s
                    best_i = i
        if best < 0:
            return False
        _ = self.gpu_robust.streamed_slots.pop(best_i)
        self.evict_bindless_texture_slot(best)
        self._wait_all_in_flight()
        self.gpu_robust.oom_fallbacks += 1
        return True

    def set_render_scale(mut self, scale: Float32) -> Bool:
        """Zero-Stall Dynamic Resolution Scaling (0.5 .. 1.0, #007): updates active `render_w`/`render_h` subrect
        within full `output_w x output_h` capacity images with ZERO `vk.wait_idle()` and ZERO image reallocation!
        Falls back to `resize(...)` only if backing images were not allocated at full output capacity."""
        var s = max(Float32(0.5), min(Float32(1.0), scale))
        if abs(s - self.tsr_scale) < Float32(1e-4):
            return True
        if not self.active or self.vk.device == 0 or self.vk.is_device_lost():
            return False
        var new_ren_w = max(8, Int(Float32(self.output_w) * s + Float32(0.5)))
        var new_ren_h = max(8, Int(Float32(self.output_h) * s + Float32(0.5)))
        var has_full_cap = (
            self.vis_img.image != 0
            and self.vis_img.width >= new_ren_w
            and self.vis_img.height >= new_ren_h
            and self.depth_img.image != 0
            and self.depth_img.width >= new_ren_w
            and self.depth_img.height >= new_ren_h
            and self.hiz_img.image != 0
            and self.hiz_img.width >= new_ren_w
            and self.hiz_img.height >= new_ren_h
            and (self.tsr4_cur_img.image == 0 or (self.tsr4_cur_img.width >= new_ren_w and self.tsr4_cur_img.height >= new_ren_h))
            and (self.tsr4_meta_img.image == 0 or (self.tsr4_meta_img.width >= new_ren_w and self.tsr4_meta_img.height >= new_ren_h))
        )
        if has_full_cap:
            self.tsr_scale = s
            self.render_w = new_ren_w
            self.render_h = new_ren_h
            self.hiz_valid = False
            # Preserve `spec_reblur_valid_frames` across DRS transitions: `spec_reblur_temporal_shader`
            # UV-rescales history via `prev_render_w`/`prev_render_h` (#007)!
            _ = self.sota_geom.update_hiz_viewport(self.render_w, self.render_h)
            self.drs_zero_stall_transitions += 1
            return True
        var old = self.tsr_scale
        self.tsr_scale = s
        if self.resize(self.output_w, self.output_h, preserve_tsr4_history=True):
            return True
        self.tsr_scale = old
        _ = self.resize(self.output_w, self.output_h, preserve_tsr4_history=True)
        return False

    def apply_dynamic_resolution(mut self, mut controller: AaaDynamicResolution) -> Bool:
        """Feeds the last GPU frame time to `controller` and applies the scale it picks. True if it changed."""
        var want = controller.update(self.last_frame_gpu_ms)
        if abs(want - self.tsr_scale) < Float32(1e-4):
            return False
        return self.set_render_scale(want)

    def _copy_settings_from(mut self, other: Self):
        """Scene/camera/post settings a recreated renderer inherits (no GPU handles)."""
        # Raster fallback toggles/tuning and per-material blend opacity (materials are restored, so is their
        # transparency); its GPU pipelines and images are rebuilt by the fresh renderer.
        ref rf = self.raster_fallbacks
        ref orf = other.raster_fallbacks
        rf.gtao_mode = orf.gtao_mode
        rf.gtao_radius_m = orf.gtao_radius_m
        rf.gtao_strength = orf.gtao_strength
        rf.gtao_max_radius_px = orf.gtao_max_radius_px
        rf.ssr_mode = orf.ssr_mode
        rf.ssr_intensity = orf.ssr_intensity
        rf.ssr_max_roughness = orf.ssr_max_roughness
        rf.ssr_thickness_m = orf.ssr_thickness_m
        rf.ssr_max_distance_m = orf.ssr_max_distance_m
        rf.local_shadow_mode = orf.local_shadow_mode
        rf.local_shadow_max_lights = orf.local_shadow_max_lights
        rf.local_shadow_near_m = orf.local_shadow_near_m
        rf.enable_alpha_blend = orf.enable_alpha_blend
        rf.material_blend_opacity = orf.material_blend_opacity.copy()
        self.deferred_readback = other.deferred_readback
        self.force_readback = other.force_readback
        self.enable_vsm_clipmap_cascades = other.enable_vsm_clipmap_cascades
        self.ui_dpi_scale = other.ui_dpi_scale
        self.ui_global_flags = other.ui_global_flags
        self.ui_time_sec = other.ui_time_sec
        self.particle_dt_sec = other.particle_dt_sec
        self.cluster_far_z = other.cluster_far_z
        self.enable_aerial_perspective = other.enable_aerial_perspective
        self.aerial_sigma_ext = other.aerial_sigma_ext
        self.aerial_r_term = other.aerial_r_term
        self.aerial_m_term = other.aerial_m_term
        self.aerial_mie_g = other.aerial_mie_g
        self.cam_pos = other.cam_pos
        self.cam_fwd = other.cam_fwd
        self.cam_right = other.cam_right
        self.cam_up = other.cam_up
        self.ortho_height = other.ortho_height
        self.far_z = other.far_z
        self.solid_background = other.solid_background
        self.fov_y_deg = other.fov_y_deg
        self.near_z = other.near_z
        self.sun_dir = other.sun_dir
        self.sun_radiance = other.sun_radiance
        self.sun_angular_radius = other.sun_angular_radius
        self.sun_shadow_softness = other.sun_shadow_softness
        self.vsm_scene_center = other.vsm_scene_center
        self.vsm_ortho_half_extent = other.vsm_ortho_half_extent
        self.ibl_intensity = other.ibl_intensity
        self.exposure = other.exposure
        self.enable_cone_cull = other.enable_cone_cull
        self.enable_hiz_cull = other.enable_hiz_cull
        self.enable_vsm = other.enable_vsm
        self.enable_rt_shadows = other.enable_rt_shadows
        self.enable_restir_di = other.enable_restir_di
        self.enable_rt_reflections = other.enable_rt_reflections
        self.enable_rt_gi = other.enable_rt_gi
        self.furnace_white_dome = other.furnace_white_dome
        self.gi_rays_per_pixel = other.gi_rays_per_pixel
        self.svgf_passes = other.svgf_passes
        self.svgf_sigma_luma = other.svgf_sigma_luma
        self.display_mode = other.display_mode
        self.hdr_peak_luminance_nits = other.hdr_peak_luminance_nits
        self.hdr_paper_white_nits = other.hdr_paper_white_nits
        self.svgf_jitter_depth = other.svgf_jitter_depth
        self.tsr_history_weight = other.tsr_history_weight
        self.tsr_sharpness = other.tsr_sharpness
        self.max_lod_error_px = other.max_lod_error_px
        self.camera_lens = other.camera_lens.copy()
        self.camera_optics = other.camera_optics
        self.camera_aperture_blades = other.camera_aperture_blades
        self.camera_blade_curvature = other.camera_blade_curvature
        self.camera_max_coc_px = other.camera_max_coc_px
        self.enable_auto_exposure = other.enable_auto_exposure
        self.auto_exposure_speed = other.auto_exposure_speed
        self.auto_exposure_key = other.auto_exposure_key
        self.ev_compensation = other.ev_compensation
        self.bloom_intensity = other.bloom_intensity
        self.bloom_threshold = other.bloom_threshold
        self.grade_saturation = other.grade_saturation
        self.grade_contrast = other.grade_contrast
        self.enable_bokeh_dof = other.enable_bokeh_dof
        self.enable_async_vsm = other.enable_async_vsm
        self.gi_bounces = other.gi_bounces
        self.frame_index = other.frame_index
        self.scene_time_sec = other.scene_time_sec
        self.external_scene_time_sec = other.external_scene_time_sec
        self.enable_spec_reblur = other.enable_spec_reblur
        self.spec_reblur_passes = other.spec_reblur_passes
        self.enable_froxel_fog = other.enable_froxel_fog
        self.fog_density = other.fog_density
        self.fog_height_falloff = other.fog_height_falloff
        self.fog_anisotropy_g = other.fog_anisotropy_g
        self.fog_base_height_y = other.fog_base_height_y
        self.fog_albedo = other.fog_albedo
        self.froxel_far_z = other.froxel_far_z
        self.enable_gpu_rain = other.enable_gpu_rain
        self.rain_intensity = other.rain_intensity
        self.weather_wetness = other.weather_wetness
        self.windshield_rain = other.windshield_rain
        self.wind_velocity = other.wind_velocity
        self.enable_water_plane = other.enable_water_plane
        self.water_level_y = other.water_level_y
        self.water_absorption_rgb = other.water_absorption_rgb
        self.water_bounds_min_xz = other.water_bounds_min_xz
        self.water_bounds_max_xz = other.water_bounds_max_xz
        self.water_elliptical = other.water_elliptical
        self.water_wave_scale = other.water_wave_scale
        self.water_foam_band = other.water_foam_band
        self.water_foam = other.water_foam
        self.enable_motion_blur = other.enable_motion_blur
        self.motion_blur_shutter = other.motion_blur_shutter
        self.motion_blur_max_px = other.motion_blur_max_px
        self.glare_streak_strength = other.glare_streak_strength
        self.min_auto_exposure = other.min_auto_exposure
        self.max_auto_exposure = other.max_auto_exposure
        self.cloud_coverage = other.cloud_coverage
        self.cloud_wind_offset = other.cloud_wind_offset
        self.cloud_wind_velocity = other.cloud_wind_velocity
        self.cloud_altitude_km = other.cloud_altitude_km
        self.cloud_thickness_km = other.cloud_thickness_km
        self.star_intensity = other.star_intensity
        self.sky_zenith_clear = other.sky_zenith_clear
        self.sky_horizon_clear = other.sky_horizon_clear
        self.hdri_active = other.hdri_active
        self.hdri_show_background = other.hdri_show_background
        self.hdri_rotation_deg = other.hdri_rotation_deg
        self.hdri_equirect_slot = -1
        self.hdri_equirect_width = other.hdri_equirect_width
        self.hdri_equirect_height = other.hdri_equirect_height
        self.enable_path_tracer = other.enable_path_tracer
        self.pt_samples_per_pixel = other.pt_samples_per_pixel
        self.pt_max_bounces = other.pt_max_bounces
        self.pt_aperture_fstop = other.pt_aperture_fstop
        self.pt_focus_distance_m = other.pt_focus_distance_m
        self.pt_shutter_seconds = other.pt_shutter_seconds
        self.pt_sample_index = 0
        self.pt_total_samples = other.pt_total_samples
        self.pt_freeze_accum_reset = False
        self.pt_accum_state_hash = UInt64(0)
        self.pt_has_prev_cam = False
        self.pso_cache_path = other.pso_cache_path
        self.enable_restir_gi = other.enable_restir_gi
        self.enable_neural_nrc = other.enable_neural_nrc
        self.nrc_blend = other.nrc_blend
        self.nrc_train_lr = other.nrc_train_lr
        self.nrc_train_iters = other.nrc_train_iters
        self.cloud_shadow_strength = other.cloud_shadow_strength
        self.cloud_shadow_extent_m = other.cloud_shadow_extent_m
        self.cloud_shadow_dim = other.cloud_shadow_dim
        self.enable_fft_ocean = other.enable_fft_ocean
        self.fft_ocean_cfg = other.fft_ocean_cfg.copy()
        self.fft_ocean_n = other.fft_ocean_n
        self.shoreline_wet_band_m = other.shoreline_wet_band_m
        self.flook_profile = other.flook_profile.copy()

    def recover_from_device_loss(mut self) -> Bool:
        """Tears down the lost device and every GPU resource this renderer owns, creates a new device (and
        swapchain, on the window the old one presented to), then restores what it keeps on the CPU:
        settings, materials, and all `add_mesh` geometry with its BLAS. What it cannot rebuild is dropped
        cleanly and counted: skinned meshes (`meshes_lost_on_recovery`) and textures, whose bindless slots
        are pointed at the fallback white (`textures_lost_on_recovery`); `device_generation()` bumps so their
        owners re-upload. False (renderer inactive, `gpu_robust.last_recovery_error` set) when no device can
        be created; calling it again later retries."""
        # 1. Capture GPU fault breadcrumbs / VK_EXT_device_fault diagnostics before teardown, then keep CPU state.
        self.last_device_fault_summary = self.vk.query_device_fault_info().format_report()
        var ready = self.gpu_robust.removals.take_ready(self.vk, 0, True)
        for mid in ready:
            _ = self.geom.remove_mesh(mid)
        var geom = AaaGeometryPool()
        swap(geom, self.geom)
        var materials = self.materials.copy()
        var material_live = self.material_live.copy()
        var free_mats = self.free_material_ids.copy()
        var glass = self.glass_materials.copy()
        var cel = self.cel_materials.copy()
        var vfx = self.vfx_materials.copy()
        var free_outline = self.free_outline_mat_ids.copy()
        var saved_shaders = List[Tuple[String, List[UInt32]]]()
        var saved_shader_params = self.surface_shader_params.copy()
        var saved_shader_params_live = self.surface_shader_params_live.copy()
        for sh_i in range(len(self.surface_shaders)):
            saved_shaders.append((self.surface_shaders[sh_i].name, self.surface_shaders[sh_i].spv.copy()))
        var saved_skinned_recs = self.recovery_skinned.copy()
        var saved_tex_recs = self.recovery_textures.copy()
        var saved_skin_bind_cursor = self.skin_bind_cursor
        var saved_skin_bone_cursor = self.skin_bone_cursor
        var saved_skin_morph_w_cursor = self.skin_morph_weight_cursor
        var saved_skin_morph_d_cursor = self.skin_morph_delta_cursor
        var saved_wind_en = self.wind_mirror_enabled
        var saved_wind_ox = self.wind_mirror_origin_x
        var saved_wind_oy = self.wind_mirror_origin_y
        var saved_wind_oz = self.wind_mirror_origin_z
        var saved_wind_ext = self.wind_mirror_extent_m
        var saved_wind_ext_y = self.wind_mirror_extent_y_m
        var saved_wind_dim = self.wind_mirror_dim
        var saved_wind_dim_y = self.wind_mirror_dim_y
        var saved_wind_pk = self.wind_mirror_packed.copy()
        var saved_wind_vy_pk = self.wind_mirror_vy_packed.copy()
        var saved_wind_3d_pk = self.wind_mirror_3d_packed.copy()
        var saved_sw_en = self.shallow_water_enabled
        var saved_sw_ox = self.shallow_water_origin_x
        var saved_sw_oz = self.shallow_water_origin_z
        var saved_sw_ext = self.shallow_water_extent_m
        var saved_sw_ext_z = self.shallow_water_extent_z
        var saved_sw_dim = self.shallow_water_dim
        var saved_sw_dim_z = self.shallow_water_dim_z
        var saved_sw_pk = self.shallow_water_packed.copy()
        var skinned = self.skinned_mesh_flags.copy()
        var double_sided = self.mesh_double_sided_flags.copy()
        var alpha_masked = self.mesh_alpha_masked_flags.copy()
        var old_textures = len(self.bindless_images)
        var old_next_bindless_gen = self._next_bindless_gen
        var surface_rec = self.vk.robust.copy()
        var had_surface = self.vk.surface != 0 or surface_rec.surface_kind != 0
        var generation = self.gpu_robust.device_generation
        var recoveries = self.gpu_robust.recoveries
        var failures = self.gpu_robust.recovery_failures
        var oom_fallbacks = self.gpu_robust.oom_fallbacks

        # 2. Tear the old device down (destroy calls are valid on a lost device).
        self.gpu_robust.uploads.release_all(self.vk)
        self.shutdown()

        # 3. A new device with the same construction parameters and settings.
        var fresh = FlintAaaVulkanRenderer(
            self.output_w, self.output_h, self.tsr_scale, self.max_draws, self.max_instances, self.env_cube_dim
        )
        if not fresh.active:
            swap(geom, self.geom)
            self.gpu_robust.recovery_failures = failures + 1
            self.gpu_robust.last_recovery_error = "device recreation failed: " + fresh.vk.error
            return False
        fresh._copy_settings_from(self)
        fresh.gpu_robust.device_generation = generation + 1
        fresh.gpu_robust.recoveries = recoveries + 1
        fresh.gpu_robust.recovery_failures = failures
        fresh.gpu_robust.oom_fallbacks = oom_fallbacks
        if had_surface and surface_rec.surface_kind != 0:
            fresh.vk.robust.surface_kind = surface_rec.surface_kind
            fresh.vk.robust.surf_a = surface_rec.surf_a
            fresh.vk.robust.surf_b = surface_rec.surf_b
            fresh.vk.robust.surf_refresh_mhz = surface_rec.surf_refresh_mhz
            fresh.vk.robust.surf_exact = surface_rec.surf_exact
            fresh.vk.robust.prefer_mailbox = surface_rec.prefer_mailbox
            fresh.vk.robust.prefer_hdr10 = surface_rec.prefer_hdr10
            fresh.vk.robust.prefer_immediate = surface_rec.prefer_immediate
            if not fresh.vk.reattach_recorded_surface(surface_rec.surf_width, surface_rec.surf_height):
                fresh.gpu_robust.last_recovery_error = "device recreated, window re-attach failed: " + fresh.vk.error

        # 4. Materials (one upload of the whole table).
        if len(materials) > 0:
            var words = List[UInt32]()
            for m in materials:
                m.append_words(words)
            if fresh._grow_storage_buffer(len(words) * 4, BIND_AAA_MATERIALS, 0, False, True):
                fresh._upload_to_device_local_sync(Int(words.unsafe_ptr()), len(words) * 4, BIND_AAA_MATERIALS, 0)
            _ = len(words)
        fresh.materials = materials^
        fresh.material_live = material_live^
        fresh.free_material_ids = free_mats^
        fresh.glass_materials = glass^
        fresh.cel_materials = cel^
        fresh.vfx_materials = vfx^
        fresh.free_outline_mat_ids = free_outline^
        for sh_i in range(len(saved_shaders)):
            var sh_name = saved_shaders[sh_i][0]
            var sh_spv = saved_shaders[sh_i][1].copy()
            var rec_pipe = fresh.vk.create_aaa_compute_pipeline(fresh.pipe_layout, sh_spv)
            fresh.surface_shaders.append(AaaSurfaceShaderEntry(sh_name, rec_pipe, sh_spv^))
            fresh.surface_shader_params.append(
                saved_shader_params[sh_i].copy() if sh_i < len(saved_shader_params) else ShaderParamBlock()
            )
            fresh.surface_shader_params_live.append(
                saved_shader_params_live[sh_i] if sh_i < len(saved_shader_params_live) else False
            )
            if sh_name.byte_length() > 0:
                fresh.surface_shader_name_to_id[sh_name] = sh_i

        # 5. Geometry: re-hydrate ALL retained CPU-side skinned meshes (bind pose + morphs + updatable BLAS) & static meshes!
        var lost_meshes = 0
        for mid in range(len(geom.meshes)):
            if mid < len(skinned) and skinned[mid] and geom.is_mesh_live(mid):
                var has_rec = False
                for sr_i in range(len(saved_skinned_recs)):
                    if saved_skinned_recs[sr_i].mesh_id == mid:
                        has_rec = True
                        break
                if not has_rec:
                    if not geom.remove_mesh(mid):
                        var hidden = CookedMeshEntry()
                        hidden.mesh_id = mid
                        hidden.lod_count = 0
                        geom.meshes[mid] = hidden^
                    lost_meshes += 1
        swap(fresh.geom, geom)
        var all = GeomMeshSpan()
        all.vertex_count = fresh.geom.total_vertices()
        all.index_count = len(fresh.geom.index_words)
        all.meshlet_count = len(fresh.geom.meshlets)
        var no_entry = CookedMeshEntry()
        _ = fresh._upload_mesh_ranges(all, no_entry, False, False, True)
        fresh.gpu_robust.uploads.drain(fresh.vk)
        fresh.packed_meshlets_dirty = True

        # Re-upload retained skinned bind-pose vertices, previous positions, morph deltas, and identity bone palettes!
        fresh.skin_bind_cursor = saved_skin_bind_cursor
        fresh.skin_bone_cursor = saved_skin_bone_cursor
        fresh.skin_morph_weight_cursor = saved_skin_morph_w_cursor
        fresh.skin_morph_delta_cursor = saved_skin_morph_d_cursor
        for sr_i in range(len(saved_skinned_recs)):
            ref sr = saved_skinned_recs[sr_i]
            if len(sr.bind_verts_words) > 0:
                fresh._upload_to_device_local_sync(
                    Int(sr.bind_verts_words.unsafe_ptr()),
                    len(sr.bind_verts_words) * 4,
                    BIND_AAA_SKINNING,
                    (AAA_SKIN_BIND_VERTS_BASE + sr.first_slot * AAA_SKIN_BIND_STRIDE_WORDS) * 4,
                )
            if len(sr.prev_pos_words) > 0:
                fresh._upload_to_device_local_sync(
                    Int(sr.prev_pos_words.unsafe_ptr()),
                    len(sr.prev_pos_words) * 4,
                    BIND_AAA_SKINNING,
                    (AAA_SKIN_PREV_POS_BASE + sr.first_slot * 3) * 4,
                )
            if len(sr.morph_deltas_words) > 0:
                fresh._upload_to_device_local_sync(
                    Int(sr.morph_deltas_words.unsafe_ptr()),
                    len(sr.morph_deltas_words) * 4,
                    BIND_AAA_SKINNING,
                    (AAA_SKIN_MORPH_DELTAS_BASE + sr.m_d_first * 6) * 4,
                )
            var id_bones = List[UInt32](length=sr.bone_count * 8, fill=UInt32(0))
            for b_i in range(sr.bone_count):
                id_bones[b_i * 8 + 3] = bitcast[DType.uint32](Float32(1.0))
            fresh._upload_to_device_local_sync(
                Int(id_bones.unsafe_ptr()),
                len(id_bones) * 4,
                BIND_AAA_SKINNING,
                (AAA_SKIN_CUR_BONES_BASE + sr.pal_off) * 4,
            )
            fresh._upload_to_device_local_sync(
                Int(id_bones.unsafe_ptr()),
                len(id_bones) * 4,
                BIND_AAA_SKINNING,
                (AAA_SKIN_PREV_BONES_BASE + sr.pal_off) * 4,
            )
            _ = len(id_bones)
            while len(fresh.skinned_mesh_morph_strides) <= sr.mesh_id:
                fresh.skinned_mesh_morph_strides.append(AAA_SKIN_MORPH_DELTA_STRIDE_6)
            if sr.mesh_id >= 0:
                fresh.skinned_mesh_morph_strides[sr.mesh_id] = sr.morph_stride
        fresh.recovery_skinned = saved_skinned_recs^

        var empty_span = GeomMeshSpan()
        for mid in range(len(fresh.geom.meshes)):
            var live = fresh.geom.meshes[mid].lod_count > 0 and fresh.geom.meshes[mid].vertex_count > 0
            var am = mid < len(alpha_masked) and alpha_masked[mid]
            var is_sk = False
            var sk_slot = 0
            for sr_i in range(len(fresh.recovery_skinned)):
                if fresh.recovery_skinned[sr_i].mesh_id == mid:
                    is_sk = True
                    sk_slot = fresh.recovery_skinned[sr_i].first_slot
                    break
            if live and fresh.vk.has_ray_query and fresh.geom.meshes[mid].triangle_count > 0:
                var e = fresh.geom.meshes[mid].copy()
                fresh.mesh_blas.append(fresh._upload_mesh_ranges(empty_span, e, True, is_sk, not am))
            else:
                fresh.mesh_blas.append(VulkanAccelStruct())
            fresh.skinned_mesh_flags.append(is_sk)
            fresh.skinned_mesh_bind_slots.append(sk_slot)
            fresh.mesh_double_sided_flags.append(double_sided[mid] if mid < len(double_sided) else False)
            fresh.mesh_alpha_masked_flags.append(am)
        fresh.gpu_robust.meshes_lost_on_recovery = lost_meshes

        # 6. Textures: re-hydrate ALL retained CPU texture payloads into their exact original bindless slots!
        if old_next_bindless_gen > fresh._next_bindless_gen:
            fresh._next_bindless_gen = old_next_bindless_gen
        var lost_tex = 0
        var fb_view = 0
        if fresh.fallback_white_slot >= 0 and fresh.fallback_white_slot < len(fresh.bindless_images):
            fb_view = fresh.bindless_images[fresh.fallback_white_slot].view
        while len(fresh.bindless_images) < old_textures:
            var slot = len(fresh.bindless_images)
            fresh.bindless_images.append(VulkanImage())
            fresh._ensure_bindless_meta(slot)
            var rec_idx = -1
            for ti in range(len(saved_tex_recs)):
                if saved_tex_recs[ti].slot == slot:
                    rec_idx = ti
                    break
            var rehydrated = False
            if rec_idx >= 0:
                ref tr = saved_tex_recs[rec_idx]
                var is_compressed = tr.vk_format != 0 and len(tr.mip_offsets) > 0 and len(tr.rgba8) > 0
                var need_u8 = len(tr.rgba8) if is_compressed else (tr.width * tr.height * 4)
                var usage = IMAGE_USAGE_TRANSFER_TARGET | IMAGE_USAGE_SAMPLED
                if tr.color_attachment and not is_compressed:
                    usage |= IMAGE_USAGE_COLOR_ATTACHMENT
                var fmt_rec = tr.vk_format if is_compressed else (FORMAT_R8G8B8A8_SRGB if tr.srgb else FORMAT_R8G8B8A8_UNORM)
                var mips_rec = len(tr.mip_offsets) if is_compressed else 1
                var rimg = fresh.vk.create_image_2d(tr.width, tr.height, fmt_rec, usage, mip_levels=mips_rec)
                if rimg.image != 0 and len(tr.rgba8) >= need_u8 and need_u8 > 0:
                    fresh._wait_cmd_slot0()
                    fresh.ensure_staging_capacity(need_u8)
                    if fresh.buf_staging.cpu_address != 0 and fresh.buf_staging.size >= need_u8 and fresh.vk.begin_commands(0):
                        _ = external_call["memcpy", Int](fresh.buf_staging.cpu_address, Int(tr.rgba8.unsafe_ptr()), need_u8)
                        fresh.vk.transition_image(0, rimg, LAYOUT_TRANSFER_TARGET, PIPELINE_TOP, 0, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
                        if is_compressed:
                            for rm in range(mips_rec):
                                fresh.vk.upload_image_mip(0, rimg, fresh.buf_staging, tr.mip_offsets[rm], rm, tr.mip_widths[rm], tr.mip_heights[rm])
                        else:
                            fresh.vk.upload_image_mip(0, rimg, fresh.buf_staging, 0, 0, tr.width, tr.height)
                        fresh.vk.transition_image(
                            0,
                            rimg,
                            LAYOUT_SHADER_READ_ONLY,
                            PIPELINE_TRANSFER,
                            ACCESS_TRANSFER_WRITE,
                            PIPELINE_COMPUTE | PIPELINE_FRAGMENT_SHADER,
                            ACCESS_SHADER_READ,
                        )
                        var f_r = fresh.vk.submit(0)
                        if f_r != 0 and fresh.vk.wait(f_r):
                            var rview = rimg.view
                            var rmem = rimg.memory_bytes
                            fresh.bindless_images[slot] = rimg^
                            fresh.bindless_resident_min_mip[slot] = 0
                            fresh.bindless_vram_bytes[slot] = max(need_u8, rmem)
                            fresh.bindless_layouts_init[slot] = True
                            fresh.bindless_slot_generations[slot] = fresh._alloc_next_bindless_gen()
                            var samp_rec = fresh.samp_aniso16 if is_compressed else fresh.samp_linear_clamp
                            fresh._write_or_queue_bindless(slot, samp_rec, rview)
                            rehydrated = True
                        else:
                            fresh.vk.destroy_image(rimg)
                    else:
                        fresh.vk.destroy_image(rimg)
            if not rehydrated:
                fresh.bindless_resident_min_mip[slot] = 16
                fresh.bindless_vram_bytes[slot] = 0
                fresh.bindless_layouts_init[slot] = False
                fresh.bindless_slot_generations[slot] = UInt64(0)
                if fb_view != 0 and fresh.samp_aniso16 != 0:
                    fresh._write_or_queue_bindless(slot, fresh.samp_aniso16, fb_view)
                fresh.bindless_free_slots.append(slot)
                lost_tex += 1
        fresh.recovery_textures = saved_tex_recs^
        fresh.wind_mirror_enabled = saved_wind_en
        fresh.wind_mirror_origin_x = saved_wind_ox
        fresh.wind_mirror_origin_y = saved_wind_oy
        fresh.wind_mirror_origin_z = saved_wind_oz
        fresh.wind_mirror_extent_m = saved_wind_ext
        fresh.wind_mirror_extent_y_m = saved_wind_ext_y
        fresh.wind_mirror_dim = saved_wind_dim
        fresh.wind_mirror_dim_y = saved_wind_dim_y
        fresh.wind_mirror_packed = saved_wind_pk^
        fresh.wind_mirror_vy_packed = saved_wind_vy_pk^
        fresh.wind_mirror_3d_packed = saved_wind_3d_pk^
        fresh.shallow_water_enabled = saved_sw_en
        fresh.shallow_water_origin_x = saved_sw_ox
        fresh.shallow_water_origin_z = saved_sw_oz
        fresh.shallow_water_extent_m = saved_sw_ext
        fresh.shallow_water_extent_z = saved_sw_ext_z
        fresh.shallow_water_dim = saved_sw_dim
        fresh.shallow_water_dim_z = saved_sw_dim_z
        fresh.shallow_water_packed = saved_sw_pk^
        fresh.shallow_water_dirty = saved_sw_en
        fresh.gpu_robust.textures_lost_on_recovery = lost_tex
        fresh.vsm.invalidate_all()
        fresh.invalidate_temporal_history()
        self = fresh^
        return True

    def add_image_effect(mut self, spv: List[UInt32]) -> Bool:
        if not self.active or not validate_spirv_module(spv).valid:
            return False
        var pipe = self.vk.create_aaa_compute_pipeline(self.pipe_layout, spv)
        if pipe == 0:
            return False
        var n = max(self.output_w * self.output_h, self.render_w * self.render_h)
        var base = rt_shadow_raw_offset(n) + rt_shadow_total_words(n) + raster_fallback_history_words(n)
        if not self._grow_storage_buffer((base + 3*n)*4, BIND_AAA_HISTORY, 0, False, True):
            self.vk.destroy_pipeline(pipe)
            return False
        self.image_effects.append(pipe)
        self.image_history_valid = False
        return True

    def clear_image_effects(mut self):
        if self.image_effects and self.vk.device != 0:
            self._wait_all_in_flight()
            for pipe in self.image_effects:
                self.vk.destroy_pipeline(pipe)
        self.image_effects.clear()
        self.image_history_valid = False

    def _render_image_effects(mut self, cmd: Int, n: Int, time: Float32):
        zero_push_scratch(self.push_scratch)
        self.push_scratch[0] = UInt32(self.output_w)
        self.push_scratch[1] = UInt32(self.output_h)
        self.push_scratch[2] = UInt32(rt_shadow_raw_offset(n) + rt_shadow_total_words(n) + raster_fallback_history_words(n))
        self.push_scratch[3] = UInt32(self.image_history_valid)
        self.push_scratch[5] = bitcast[DType.uint32](time)
        self.push_scratch[6] = bitcast[DType.uint32](self.image_frame_dt)
        for i in range(len(self.image_effects)):
            self.push_scratch[4] = UInt32(self.commit_image_history and i == len(self.image_effects)-1)
            self.vk.dispatch_aaa(cmd, self.image_effects[i], self.pipe_layout, self.desc_set, self.push_scratch,
                                 (self.output_w+7)//8, (self.output_h+7)//8)
            self.vk.memory_barrier2(cmd, PIPELINE_COMPUTE, Int(ACCESS_SHADER_WRITE),
                PIPELINE_COMPUTE, Int(ACCESS_SHADER_READ | ACCESS_SHADER_WRITE))
        if self.commit_image_history:
            self.image_history_valid = True

    def configure_camera_feed(mut self, slot: Int, view: CameraFeed, w: Int, h: Int) -> Int:
        if not self.active:
            return -1
        var index = -1
        if slot >= 0:
            for i in range(len(self.camera_feeds)):
                if self.camera_feeds[i].slot == slot:
                    index = i
                    break
            if index < 0:
                return -1
        if self.pipe_camera_feed == 0 and self.pipe_camera_raster == 0:
            if self.vk.has_ray_query and not self.force_raster_camera_feeds:
                self.pipe_camera_feed = self.vk.create_aaa_compute_pipeline(self.pipe_layout, camera_feed_shader())
            if self.pipe_camera_feed == 0:
                self.pipe_camera_raster = self.vk.create_graphics_pipeline(
                    self.pipe_layout, camera_raster_vertex_shader(), camera_raster_fragment_shader(),
                    has_color=True, color_format=FORMAT_R8G8B8A8_UNORM, depth_format=FORMAT_D32_SFLOAT)
                if self.pipe_camera_raster == 0:
                    return -1
        var result = slot
        if index < 0 or w != 0 or h != 0:
            if w <= 0 or h <= 0 or w > 8192 or h > 8192 or w*h > 40_000_000:
                return -1
            if index < 0 or self.bindless_images[slot].width != w or self.bindless_images[slot].height != h:
                if self.pipe_camera_raster != 0 and (self.camera_depth.image == 0 or
                        self.camera_depth.width < w or self.camera_depth.height < h):
                    var depth = self.vk.create_image_2d(max(w, self.camera_depth.width), max(h, self.camera_depth.height),
                                                        FORMAT_D32_SFLOAT, IMAGE_USAGE_DEPTH_ATTACHMENT)
                    if depth.image == 0:
                        return -1
                    if self.camera_depth.image != 0:
                        self._wait_all_in_flight()
                        self.vk.destroy_image(self.camera_depth)
                    self.camera_depth = depth^
                var blank = List[UInt8](length=w*h*4, fill=0)
                var fresh = self.upload_rgba8_texture(blank, w, h, max_slot=AAA_MAX_BINDLESS,
                                                      color_attachment=self.pipe_camera_raster != 0)
                if fresh < 0:
                    return -1
                if index >= 0:
                    self._wait_all_in_flight()
                    var old = VulkanImage()
                    swap(old, self.bindless_images[slot])
                    swap(old, self.bindless_images[fresh])
                    self.bindless_images[slot] = old^
                    self.bindless_vram_bytes[slot] = self.bindless_images[slot].memory_bytes
                    self.bindless_vram_bytes[fresh] = self.bindless_images[fresh].memory_bytes
                    self._write_or_queue_bindless(slot, self.samp_linear_clamp, self.bindless_images[slot].view)
                    self.evict_bindless_texture_slot(fresh)
                else:
                    result = fresh
        var next_view = view
        next_view.slot = result
        if index < 0:
            self.camera_feeds.append(next_view)
        else:
            self.camera_feeds[index] = next_view
        return result

    def _render_camera_feeds(mut self, cmd: Int, trace: Bool):
        if self.pipe_camera_raster != 0:
            self._render_raster_camera_feeds(cmd)
            return
        for camera in self.camera_feeds:
            ref image = self.bindless_images[camera.slot]
            var w = image.width
            var h = image.height
            var fwd = (camera.target - camera.eye).normalized()
            var basis = aaa_camera_basis(fwd)
            var span = camera.ortho if camera.ortho > 0 else 2*tan(camera.fov * Float32(0.00872664626))
            var vectors = [camera.eye, fwd, basis[0] * (span * Float32(w)/Float32(h)), basis[1] * span]
            zero_push_scratch(self.push_scratch)
            for i in range(4):
                self.push_scratch[2+3*i] = bitcast[DType.uint32](vectors[i].x)
                self.push_scratch[3+3*i] = bitcast[DType.uint32](vectors[i].y)
                self.push_scratch[4+3*i] = bitcast[DType.uint32](vectors[i].z)
            self.push_scratch[14] = bitcast[DType.uint32](camera.ortho)
            # Batch only what fits in the transient scratch region (also after viewport resize).
            var scratch_pixels = 8 * max(self.output_w*self.output_h, self.render_w*self.render_h)
            var tile_width = min(w, scratch_pixels)
            var tile_height = max(1, scratch_pixels // tile_width)
            var offset = AAA_POST_BLOOM_BASE * 4
            var background = UInt32(0xFF000000)
            if not trace and self.solid_background.x >= 0:
                var bg = self.solid_background
                background |= UInt32(min(Float32(1), max(Float32(0), bg.x)) * 255 + 0.5)
                background |= UInt32(min(Float32(1), max(Float32(0), bg.y)) * 255 + 0.5) << 8
                background |= UInt32(min(Float32(1), max(Float32(0), bg.z)) * 255 + 0.5) << 16
            for y in range(0, h, tile_height):
                var height = min(tile_height, h - y)
                for x in range(0, w, tile_width):
                    var width = min(tile_width, w - x)
                    self.push_scratch[0] = UInt32(w | (width << 16))
                    self.push_scratch[1] = UInt32(h | (height << 16))
                    self.push_scratch[15] = UInt32(x | (y << 16))
                    if trace:
                        self.vk.dispatch_aaa(cmd, self.pipe_camera_feed, self.pipe_layout, self.desc_set,
                                             self.push_scratch, (width+7)//8, (height+7)//8)
                    else:
                        self.vk.fill_buffer(cmd, self.buf_post_scratch, offset, width*height*4, background)
                    self.vk.memory_barrier2(cmd, PIPELINE_COMPUTE | PIPELINE_TRANSFER,
                        Int(ACCESS_SHADER_WRITE | ACCESS_TRANSFER_WRITE), PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ))
                    self.vk.transition_image(cmd, image, LAYOUT_TRANSFER_TARGET, PIPELINE_ALL_COMMANDS, ACCESS_SHADER_READ,
                                             PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE)
                    self.vk.upload_image_subregion(cmd, image, self.buf_post_scratch, offset, x, y, width, height)
                    self.vk.transition_image(cmd, image, LAYOUT_SHADER_READ_ONLY, PIPELINE_TRANSFER, ACCESS_TRANSFER_WRITE,
                                             PIPELINE_ALL_COMMANDS, ACCESS_SHADER_READ)
                    self.vk.memory_barrier2(cmd, PIPELINE_TRANSFER, Int(ACCESS_TRANSFER_READ),
                        PIPELINE_COMPUTE | PIPELINE_TRANSFER, Int(ACCESS_SHADER_WRITE | ACCESS_TRANSFER_WRITE))

    def _render_raster_camera_feeds(mut self, cmd: Int):
        for camera in self.camera_feeds:
            ref image = self.bindless_images[camera.slot]
            var w = image.width
            var h = image.height
            var fwd = (camera.target-camera.eye).normalized()
            var basis = aaa_camera_basis(fwd)
            var half_span = camera.ortho * Float32(0.5) if camera.ortho > 0 else tan(camera.fov * Float32(0.00872664626))
            var vectors = [camera.eye, basis[0] * (Float32(h)/Float32(w)/half_span), basis[1] * (1/half_span), fwd]
            zero_push_scratch(self.push_scratch)
            for i in range(4):
                self.push_scratch[3*i] = bitcast[DType.uint32](vectors[i].x)
                self.push_scratch[3*i+1] = bitcast[DType.uint32](vectors[i].y)
                self.push_scratch[3*i+2] = bitcast[DType.uint32](vectors[i].z)
            self.push_scratch[12] = UInt32(camera.ortho > 0)
            self.push_scratch[14] = UInt32(camera.slot)
            self.vk.transition_image(cmd, image, LAYOUT_COLOR_ATTACHMENT, PIPELINE_ALL_COMMANDS, ACCESS_SHADER_READ,
                                     PIPELINE_COLOR_ATTACHMENT_OUTPUT, ACCESS_COLOR_ATTACHMENT_WRITE)
            self.vk.transition_image(cmd, self.camera_depth, LAYOUT_DEPTH_ATTACHMENT,
                PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS, ACCESS_DEPTH_ATTACHMENT_WRITE,
                PIPELINE_EARLY_FRAGMENT_TESTS | PIPELINE_LATE_FRAGMENT_TESTS, ACCESS_DEPTH_ATTACHMENT_READ | ACCESS_DEPTH_ATTACHMENT_WRITE)
            var bg = self.solid_background if self.solid_background.x >= 0 else Vec3()
            self.vk.begin_rendering(cmd, 0, 0, w, h, True, image.view, True,
                bitcast[DType.uint32](bg.x), bitcast[DType.uint32](bg.y), True, self.camera_depth.view, True, 0,
                clear_u2=bitcast[DType.uint32](bg.z), clear_u3=bitcast[DType.uint32](Float32(1)))
            self.vk.set_viewport_and_scissor(cmd, 0, 0, w, h)
            if self.solid_background.x < 0:
                self.push_scratch[13] = UInt32.MAX
                self.vk.bind_graphics_pipeline(cmd, self.pipe_camera_raster, self.pipe_layout, self.desc_set, self.push_scratch)
                self.vk.draw(cmd, 3)
            var previous_mat = -1
            for i in range(len(self.frame_instances)):
                ref instance = self.frame_instances[i]
                if instance.mesh_id < 0 or instance.mesh_id >= len(self.geom.meshes):
                    continue
                ref mesh = self.geom.meshes[instance.mesh_id]
                var mat = instance.material_override if instance.material_override >= 0 else mesh.material_id
                if mat < 0 or mat >= len(self.materials):
                    continue
                if mat != previous_mat:
                    self.push_scratch[13] = UInt32(mat)
                    self.push_scratch[15] = bitcast[DType.uint32](self.materials[mat].alpha_cutoff)
                    self.vk.bind_graphics_pipeline(cmd, self.pipe_camera_raster, self.pipe_layout, self.desc_set, self.push_scratch)
                    previous_mat = mat
                self.vk.draw(cmd, mesh.triangle_count*3, first_vertex=mesh.first_index, first_instance=i)
            self.vk.end_rendering(cmd)
            self.vk.transition_image(cmd, image, LAYOUT_SHADER_READ_ONLY, PIPELINE_COLOR_ATTACHMENT_OUTPUT,
                                     ACCESS_COLOR_ATTACHMENT_WRITE, PIPELINE_ALL_COMMANDS, ACCESS_SHADER_READ)

    def reset_surface_shaders(mut self):
        """Destroys all registered `SurfaceShader` Vulkan pipelines and clears shader ID tables."""
        if len(self.surface_shaders) > 0 and self.vk.device != 0:
            if self.active:
                self._wait_all_in_flight()
            for i in range(len(self.surface_shaders)):
                var p = self.surface_shaders[i].pipe
                if p != 0:
                    self.vk.destroy_pipeline(p)
        self.surface_shaders.clear()
        self.surface_shader_name_to_id.clear()

    def reset_for_sketch_reload(
        mut self,
        base_mesh_count: Int = 0,
        base_material_count: Int = 0,
        base_glass_count: Int = 0,
        base_cel_count: Int = 0,
        base_vfx_count: Int = 0,
        base_bindless_min: Int = 1,
    ):
        """Synchronously reclaims sketch-owned bindless textures (`< AAA_MAX_BINDLESS`), meshes/BLAS, materials,
        particles, volumetrics, decals, VSM pages, and temporal history for sub-second hot-reload."""
        if not self.active or self.vk.device == 0:
            return
        self._wait_all_in_flight()
        self.vk.wait_idle()

        self.clear_image_effects()
        self.clear_3dgs_splats()
        self.hdri_active = False
        self.hdri_show_background = True
        self.hdri_rotation_deg = Float32(0.0)
        self.hdri_equirect_slot = -1
        self.hdri_equirect_width = 0
        self.hdri_equirect_height = 0
        self.cloud_coverage = Float32(0.0)
        self.cloud_wind_offset = Vec3(0.0, 0.0, 0.0)
        self.cloud_wind_velocity = Vec3(0.0, 0.0, 0.0)
        self.cloud_altitude_km = Float32(1.65)
        self.cloud_thickness_km = Float32(2.50)
        self.enable_path_tracer = False
        self.pt_samples_per_pixel = 16
        self.pt_max_bounces = 4
        self.pt_aperture_fstop = Float32(2.8)
        self.pt_focus_distance_m = Float32(10.0)
        self.pt_shutter_seconds = Float32(0.02)
        self.pt_sample_index = 0
        self.pt_total_samples = 16
        self.pt_freeze_accum_reset = False
        self.pt_accum_state_hash = UInt64(0)
        self.pt_material_epoch = 0
        self.pt_has_prev_cam = False
        self.camera_feeds.clear()
        self.vk.destroy_image(self.camera_depth)
        var start_slot = max(1, base_bindless_min)
        for slot in range(start_slot, len(self.bindless_images)):
            if slot == self.fallback_white_slot or slot == self.ui_font_atlas_slot:
                continue
            if self.bindless_images[slot].image != 0:
                self.evict_bindless_texture_slot(slot)
        var max_ret = max(len(self.pending_bindless_desc_writes), len(self.deferred_destroy_images))
        for s_i in range(max_ret):
            self._flush_slot_retirements(s_i)

        self.frame_instances.clear()
        self.frame_instance_params.clear()
        self.frame_vat_draws.clear()
        if not self.gs3d_direct_mode:
            self.gs3d_frame_draws.clear()
        var m_cap = max(0, base_mesh_count)
        if m_cap == 0:
            _ = self.gpu_robust.removals.take_ready(self.vk, 0, True)
            for i in range(len(self.mesh_blas)):
                self.vk.destroy_accel_struct(self.mesh_blas[i])
            self.mesh_blas.clear()
            self.geom = AaaGeometryPool(packed_primary=True)
            self.skinned_mesh_flags.clear()
            self.skinned_mesh_bind_slots.clear()
            self.mesh_double_sided_flags.clear()
            self.mesh_alpha_masked_flags.clear()
        else:
            for mid in range(m_cap, len(self.geom.meshes)):
                _ = self.remove_mesh(mid)
            var ready = self.gpu_robust.removals.take_ready(self.vk, 0, True)
            for mid in ready:
                _ = self.geom.remove_mesh(mid)
            var target_m = min(m_cap, len(self.geom.meshes))
            while len(self.geom.meshes) > target_m:
                _ = self.geom.meshes.pop()
            while len(self.geom.mesh_spans) > target_m:
                _ = self.geom.mesh_spans.pop()
            while len(self.mesh_blas) > target_m:
                var b = self.mesh_blas.pop()
                self.vk.destroy_accel_struct(b)
            while len(self.skinned_mesh_flags) > target_m:
                _ = self.skinned_mesh_flags.pop()
            while len(self.skinned_mesh_bind_slots) > target_m:
                _ = self.skinned_mesh_bind_slots.pop()
            while len(self.mesh_double_sided_flags) > target_m:
                _ = self.mesh_double_sided_flags.pop()
            while len(self.mesh_alpha_masked_flags) > target_m:
                _ = self.mesh_alpha_masked_flags.pop()

        var mat_cap = max(0, base_material_count)
        while len(self.materials) > mat_cap:
            _ = self.materials.pop()
        while len(self.material_live) > mat_cap:
            _ = self.material_live.pop()
        for fi in range(len(self.free_material_ids) - 1, -1, -1):
            if self.free_material_ids[fi] >= mat_cap:
                _ = self.free_material_ids.pop(fi)
        while len(self.glass_materials) > max(0, base_glass_count):
            _ = self.glass_materials.pop()
        while len(self.cel_materials) > max(0, base_cel_count):
            _ = self.cel_materials.pop()
        while len(self.vfx_materials) > max(0, base_vfx_count):
            _ = self.vfx_materials.pop()
        self.free_outline_mat_ids.clear()
        self.pending_material_copies.clear()
        while len(self.raster_fallbacks.material_blend_opacity) > mat_cap:
            _ = self.raster_fallbacks.material_blend_opacity.pop()
        self.raster_fallbacks.clear_frame()

        self.frame_particle_emitters.clear()
        self.frame_impostor_draws.clear()
        self.frame_vfx_ribbon_strips.clear()
        self.frame_vfx_mesh_particles.clear()
        self.frame_vfx_sub_emitter_ring = GpuSubEmitterRing()
        self.particles_ever_active = False
        self.particle_ring_cursor = 0
        self.frame_plumes.clear()
        self.frame_translucent_tris.clear()
        self.frame_decals.clear()
        self.frame_shockwaves.clear()
        self.frame_cluster_lights.clear()
        self.clear_impact_frame()
        self.vsm.invalidate_all()
        self.invalidate_temporal_history()
        self.reset_surface_shaders()

    def ensure_flvm_page_pool_buffers(mut self, max_pages: Int, page_words: Int = 4096) -> Bool:
        """Allocates persistent `DEVICE_LOCAL` GPU `FLVM` page-pool SSBO + 12-word residency table (#003/#065)."""
        if not self.active or self.vk.device == 0:
            return False
        var n_pages = max(1, max_pages)
        var p_words = max(64, page_words)
        var pool_bytes = n_pages * p_words * 4
        var res_stride = AAA_FLVM_RESIDENCY_WORDS * 4
        var res_bytes = n_pages * res_stride
        if (
            self.flvm_page_pool_buf.vk_buffer != 0
            and self.flvm_residency_buf.vk_buffer != 0
            and self.flvm_page_pool_buf.size >= pool_bytes
            and self.flvm_residency_buf.size >= res_bytes
        ):
            self.flvm_page_pool_pages = n_pages
            self.flvm_page_words = p_words
            return True
        if self.flvm_page_pool_buf.size > 0:
            var old_p = self.flvm_page_pool_buf^
            self.flvm_page_pool_buf = GpuBuffer()
            self._retire_buffer_deferred(old_p^)
        if self.flvm_residency_buf.size > 0:
            var old_r = self.flvm_residency_buf^
            self.flvm_residency_buf = GpuBuffer()
            self._retire_buffer_deferred(old_r^)
        self.flvm_page_pool_buf = self.vk.create_buffer_device_local(pool_bytes)
        self.flvm_residency_buf = self.vk.create_buffer_device_local(res_bytes)
        if self.flvm_page_pool_buf.vk_buffer == 0 or self.flvm_residency_buf.vk_buffer == 0:
            return False
        self.flvm_page_pool_pages = n_pages
        self.flvm_page_words = p_words
        # Bind `flvm_page_pool_buf` & `flvm_residency_buf` to dedicated non-aliased bindings on BOTH
        # `desc_sets` and `desc_sets_packed` AND `sota_geom` (#003/#065)!
        for s_i in range(len(self.desc_sets)):
            var ds = self.desc_sets[s_i]
            self.vk.write_descriptor(ds, BIND_AAA_FLVM_PAGE_POOL, self.flvm_page_pool_buf)
            self.vk.write_descriptor(ds, BIND_AAA_FLVM_RESIDENCY, self.flvm_residency_buf)
        for s_i in range(len(self.desc_sets_packed)):
            var ds_p = self.desc_sets_packed[s_i]
            self.vk.write_descriptor(ds_p, BIND_AAA_FLVM_PAGE_POOL, self.flvm_page_pool_buf)
            self.vk.write_descriptor(ds_p, BIND_AAA_FLVM_RESIDENCY, self.flvm_residency_buf)
        self.sota_geom.bind_flvm_residency(self.vk, self.flvm_residency_buf)
        return True

    def upload_flvm_page_slot_async(
        mut self,
        page_slot: Int,
        payload_words: List[UInt32],
        residency_entry: List[UInt32],
    ) -> Bool:
        """Streams a resident `FLVM` cluster page directly into `flvm_page_pool_buf` + `flvm_residency_buf`
        via `gpu_robust.uploads` (async transfer queue / non-blocking ring) with zero `register_mesh` churn (#003)."""
        if (
            not self.active
            or self.flvm_page_pool_buf.vk_buffer == 0
            or self.flvm_residency_buf.vk_buffer == 0
            or page_slot < 0
            or page_slot >= self.flvm_page_pool_pages
        ):
            return False
        var res_stride = AAA_FLVM_RESIDENCY_WORDS * 4
        var pay_bytes = min(len(payload_words) * 4, self.flvm_page_words * 4)
        var res_bytes = min(len(residency_entry) * 4, res_stride)
        var total_bytes = ((pay_bytes + 15) & ~15) + res_bytes
        if total_bytes <= 0:
            return True
        var pay_off = page_slot * self.flvm_page_words * 4
        var res_off = page_slot * res_stride
        var st_res_off = (pay_bytes + 15) & ~15
        if self.gpu_robust.uploads.has_transfer_ring() and total_bytes <= 1536 * 1024:
            var tx = self.gpu_robust.uploads.begin_transfer(self.vk)
            var t_cmd = tx[0]
            var t_slot = tx[1]
            if t_cmd >= 0 and t_slot >= 0:
                var sl = self.gpu_robust.uploads.transfer_ring.alloc(self.vk, t_slot, total_bytes, align=16)
                if (
                    sl.size >= total_bytes
                    and sl.cpu_address != 0
                    and sl.slab_idx < 0
                    and t_slot < len(self.gpu_robust.uploads.transfer_ring.slot_buffers)
                ):
                    if pay_bytes > 0:
                        _ = external_call["memcpy", Int](sl.cpu_address, Int(payload_words.unsafe_ptr()), pay_bytes)
                        self.vk.copy_buffer(
                            t_cmd,
                            self.gpu_robust.uploads.transfer_ring.slot_buffers[t_slot],
                            sl.offset,
                            self.flvm_page_pool_buf,
                            pay_off,
                            pay_bytes,
                        )
                    if res_bytes > 0:
                        _ = external_call["memcpy", Int](
                            sl.cpu_address + st_res_off, Int(residency_entry.unsafe_ptr()), res_bytes
                        )
                        self.vk.copy_buffer(
                            t_cmd,
                            self.gpu_robust.uploads.transfer_ring.slot_buffers[t_slot],
                            sl.offset + st_res_off,
                            self.flvm_residency_buf,
                            res_off,
                            res_bytes,
                        )
                    _ = len(payload_words) + len(residency_entry)
                    var f_t = self.gpu_robust.uploads.submit_transfer(self.vk, t_cmd, t_slot)
                    if f_t != 0:
                        self.vk.set_pending_transfer_wait(f_t)
                        return True
                else:
                    _ = self.gpu_robust.uploads.submit_transfer(self.vk, t_cmd, t_slot)
        var staging = self.vk.create_buffer(total_bytes, local=False)
        if staging.cpu_address == 0:
            if staging.size > 0:
                self.vk.destroy_buffer(staging)
            return False
        if pay_bytes > 0:
            _ = external_call["memcpy", Int](staging.cpu_address, Int(payload_words.unsafe_ptr()), pay_bytes)
        if res_bytes > 0:
            _ = external_call["memcpy", Int](
                staging.cpu_address + st_res_off, Int(residency_entry.unsafe_ptr()), res_bytes
            )
        _ = len(payload_words) + len(residency_entry)
        var cmd = self.gpu_robust.uploads.begin(self.vk)
        if cmd < 0:
            self.vk.destroy_buffer(staging)
            return False
        if pay_bytes > 0:
            self.vk.copy_buffer(cmd, staging, 0, self.flvm_page_pool_buf, pay_off, pay_bytes)
        if res_bytes > 0:
            self.vk.copy_buffer(cmd, staging, st_res_off, self.flvm_residency_buf, res_off, res_bytes)
        self.vk.memory_barrier2(
            cmd,
            PIPELINE_TRANSFER,
            Int(ACCESS_TRANSFER_WRITE),
            PIPELINE_COMPUTE | PIPELINE_VERTEX_SHADER,
            Int(ACCESS_SHADER_READ),
        )
        var retire = List[GpuBuffer]()
        retire.append(staging^)
        return self.gpu_robust.uploads.submit(self.vk, cmd, retire^) != 0

    def _destroy_shared_ml_images(mut self):
        if self.shared_ml_max_ctx:
            if self.shared_ml_src_slot != 0:
                self.shared_ml_max_ctx.value().unbind_external_image(self.shared_ml_src_slot)
            if self.shared_ml_dst_slot != 0:
                self.shared_ml_max_ctx.value().unbind_external_image(self.shared_ml_dst_slot)
        self.shared_ml_src_slot = 0
        self.shared_ml_dst_slot = 0
        self.shared_ml_src_gpu = None
        self.shared_ml_dst_gpu = None
        if self.shared_ml_timeline:
            self.shared_ml_timeline.value().destroy_vulkan(self.vk)
            self.shared_ml_timeline = None
        self.shared_ml_max_ctx = None
        if self.shared_ml_src_img.image != 0:
            self.vk.destroy_image(self.shared_ml_src_img)
            self.shared_ml_src_img = VulkanImage()
        if self.shared_ml_dst_img.image != 0:
            self.vk.destroy_image(self.shared_ml_dst_img)
            self.shared_ml_dst_img = VulkanImage()

    def run_shared_image_ml_post_pass(mut self, width: Int = 0, height: Int = 0) -> Bool:
        """Flint v14 live Vulkan <-> MAX `SharedGpuImage` external-memory post-process filter hook (#083):
        creates exportable `OPAQUE_FD` `VkImage` pair (`RGBA16F`), imports into `SharedGpuImage.from_external_fd`,
        binds `SharedGpuTimeline`, and executes `GpuMatmul.run_shared_image_filter_dev` when hardware
        external-memory & surface interop are available."""
        if not self.active or not self.enable_ml_image_filter or not self.vk.has_external_memory_fd:
            return False
        var w = width if width > 0 else max(1, self.output_w)
        var h = height if height > 0 else max(1, self.output_h)
        var need_alloc = (
            self.shared_ml_src_img.image == 0
            or self.shared_ml_dst_img.image == 0
            or self.shared_ml_src_img.width != w
            or self.shared_ml_src_img.height != h
            or not self.shared_ml_src_gpu
            or not self.shared_ml_dst_gpu
        )
        if need_alloc:
            self._destroy_shared_ml_images()
            var usage = IMAGE_USAGE_SAMPLED | IMAGE_USAGE_STORAGE | IMAGE_USAGE_TRANSFER_SRC | IMAGE_USAGE_TRANSFER_TARGET
            self.shared_ml_src_img = self.vk.create_image_exportable_opaque_fd(
                w, h, FORMAT_R16G16B16A16_SFLOAT, usage
            )
            self.shared_ml_dst_img = self.vk.create_image_exportable_opaque_fd(
                w, h, FORMAT_R16G16B16A16_SFLOAT, usage
            )
            if self.shared_ml_src_img.image == 0 or self.shared_ml_dst_img.image == 0:
                self._destroy_shared_ml_images()
                return False
            var src_fd = self.vk.export_image_opaque_fd(self.shared_ml_src_img)
            var dst_fd = self.vk.export_image_opaque_fd(self.shared_ml_dst_img)
            if src_fd < 0 or dst_fd < 0:
                self._destroy_shared_ml_images()
                return False
            var src_gpu = SharedGpuImage.from_external_fd(
                src_fd, self.shared_ml_src_img.memory_bytes, w, h, channels=4, dtype=DT_F16, num_levels=1, dedicated=True
            )
            var dst_gpu = SharedGpuImage.from_external_fd(
                dst_fd, self.shared_ml_dst_img.memory_bytes, w, h, channels=4, dtype=DT_F16, num_levels=1, dedicated=True
            )
            self.shared_ml_src_gpu = src_gpu^
            self.shared_ml_dst_gpu = dst_gpu^
            try:
                var mctx = GpuMatmul()
                var tl = SharedGpuTimeline.from_vulkan(self.vk, initial_value=0, shared_ctx=mctx.ctx)
                if tl.vk_semaphore != 0:
                    self.shared_ml_timeline = tl^
                self.shared_ml_src_slot = mctx.alloc_external_image_slot(
                    self.shared_ml_src_gpu.value().ext_mem_handle,
                    self.shared_ml_src_gpu.value().mipmapped_array_handle,
                    self.shared_ml_src_gpu.value().level0_array_handle,
                    w,
                    h,
                    DT_F16,
                    self.shared_ml_src_gpu.value().surface_object_handle,
                )
                self.shared_ml_dst_slot = mctx.alloc_external_image_slot(
                    self.shared_ml_dst_gpu.value().ext_mem_handle,
                    self.shared_ml_dst_gpu.value().mipmapped_array_handle,
                    self.shared_ml_dst_gpu.value().level0_array_handle,
                    w,
                    h,
                    DT_F16,
                    self.shared_ml_dst_gpu.value().surface_object_handle,
                )
                self.shared_ml_max_ctx = mctx^
            except:
                self.shared_ml_max_ctx = None
        if self.shared_ml_max_ctx and self.shared_ml_src_slot != 0 and self.shared_ml_dst_slot != 0:
            try:
                var has_tl = Bool(self.shared_ml_timeline) and self.shared_ml_timeline.value().vk_semaphore != 0
                if has_tl:
                    _ = self.shared_ml_timeline.value().next_value()
                var ran = self.shared_ml_max_ctx.value().run_shared_image_filter_dev(
                    self.shared_ml_src_slot,
                    self.shared_ml_dst_slot,
                    mode=self.ml_image_filter_mode,
                    strength=self.ml_image_filter_strength,
                    sync=not has_tl,
                )
                if ran:
                    self.shared_ml_filter_frames += 1
                return ran
            except:
                return False
        return False

    def shutdown(mut self):
        if not self.active and self.vk.instance == 0:
            self.vk._free_host_scratch()
            return
        if self.vk.device == 0:
            self.vk.close()
            self.active = False
            return
        if self.rg_job_pool_started:
            self.rg_job_pool.stop()
            self.rg_job_pool_started = False
        self.vk.wait_idle()
        self.clear_image_effects()
        self.clear_3dgs_splats()
        if self.pipe_camera_feed != 0:
            self.vk.destroy_pipeline(self.pipe_camera_feed)
            self.pipe_camera_feed = 0
        if self.pipe_camera_raster != 0:
            self.vk.destroy_pipeline(self.pipe_camera_raster)
            self.pipe_camera_raster = 0
        self.vk.destroy_image(self.camera_depth)
        self.camera_feeds.clear()
        self.gpu_robust.uploads.release_all(self.vk)
        _ = self.gpu_robust.removals.take_ready(self.vk, 0, True)
        self.raster_fallbacks.shutdown(self.vk)
        self.sota_shadow_gpu.destroy(self.vk)
        self.sota_atmo.destroy_pipelines(self.vk)
        self.sota_ml.destroy(self.vk)
        self.sota_ml_up.destroy(self.vk)
        self.sota_geom.shutdown(self.vk)
        self._destroy_tsr4_images()
        if self.pipe_tsr4_pack != 0:
            self.vk.destroy_pipeline(self.pipe_tsr4_pack)
            self.pipe_tsr4_pack = 0
        if self.pipe_tsr4_resolve != 0:
            self.vk.destroy_pipeline(self.pipe_tsr4_resolve)
            self.pipe_tsr4_resolve = 0
        if self.pipe_fxaa_fallback != 0:
            self.vk.destroy_pipeline(self.pipe_fxaa_fallback)
            self.pipe_fxaa_fallback = 0
        if self.tsr4_desc_pool != 0 or self.tsr4_dsl != 0 or self.tsr4_pipe_layout != 0:
            self.vk.destroy_aaa_descriptors(self.tsr4_desc_pool, self.tsr4_dsl, self.tsr4_pipe_layout)
            self.tsr4_desc_pool = 0
            self.tsr4_dsl = 0
            self.tsr4_pipe_layout = 0
            self.tsr4_desc_sets.clear()
        if self.pipe_particle_ribbon_build != 0:
            self.vk.destroy_pipeline(self.pipe_particle_ribbon_build)
            self.pipe_particle_ribbon_build = 0
        if self.pipe_particle_mesh_sim != 0:
            self.vk.destroy_pipeline(self.pipe_particle_mesh_sim)
            self.pipe_particle_mesh_sim = 0
        if self.pipe_particle_flipbook != 0:
            self.vk.destroy_pipeline(self.pipe_particle_flipbook)
            self.pipe_particle_flipbook = 0
        if self.pipe_glass_hzb_ssr != 0:
            self.vk.destroy_pipeline(self.pipe_glass_hzb_ssr)
            self.pipe_glass_hzb_ssr = 0
        if self.pipe_kbuf_tri_raster != 0:
            self.vk.destroy_pipeline(self.pipe_kbuf_tri_raster)
            self.pipe_kbuf_tri_raster = 0
        if self.pipe_kbuf_tri_resolve != 0:
            self.vk.destroy_pipeline(self.pipe_kbuf_tri_resolve)
            self.pipe_kbuf_tri_resolve = 0
        if self.pipe_3dgs_tile_count != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_tile_count)
            self.pipe_3dgs_tile_count = 0
        if self.pipe_3dgs_tile_add != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_tile_add)
            self.pipe_3dgs_tile_add = 0
        for fi in range(len(self.frame_fences)):
            self.frame_fences[fi] = 0
        self.prev_submitted_fence = 0
        for i in range(len(self.mesh_blas)):
            self.vk.destroy_accel_struct(self.mesh_blas[i])
        self.mesh_blas.clear()
        for i in range(len(self.ring_tlas)):
            if self.ring_tlas[i].handle != 0:
                self.vk.destroy_accel_struct(self.ring_tlas[i])
        self.ring_tlas.clear()
        self.frame_tlas.handle = 0
        self.frame_tlas.buffer = GpuBuffer()
        self.frame_tlas.ctrl_ptr = 0

        for i in range(len(self.ring_as_instances)):
            if self.ring_as_instances[i].size > 0:
                self.vk.destroy_buffer(self.ring_as_instances[i])
        self.ring_as_instances.clear()
        self.buf_as_instances = GpuBuffer()

        if self.buf_as_scratch.size > 0:
            self.vk.destroy_buffer(self.buf_as_scratch)
            self.buf_as_scratch = GpuBuffer()

        self.ui_font_img.image = 0
        self.ui_font_img.view = 0
        self.ui_font_img.ctrl_ptr = 0
        for i in range(len(self.bindless_images)):
            self.vk.destroy_image(self.bindless_images[i])
        self.bindless_images.clear()
        for s_i in range(len(self.deferred_destroy_images)):
            for d_i in range(len(self.deferred_destroy_images[s_i])):
                self.vk.destroy_image(self.deferred_destroy_images[s_i][d_i])
            self.deferred_destroy_images[s_i].clear()
        for s_i in range(len(self.pending_bindless_desc_writes)):
            self.pending_bindless_desc_writes[s_i].clear()
        self.bindless_free_slots.clear()
        self.bindless_resident_min_mip.clear()
        self.bindless_vram_bytes.clear()
        self.bindless_layouts_init.clear()
        self.bindless_slot_generations.clear()
        self._next_bindless_gen = UInt64(1)
        self._free_aliased_targets()
        destroy_image_mip_views(self.vk, self.hiz_mip_views)
        self.vk.destroy_image(self.hiz_img)
        self.vk.destroy_image(self.vsm_img)
        self.vk.destroy_image(self.brdf_lut_img)
        self.vk.destroy_image(self.ltc_lut_img)
        self.vk.destroy_image(self.env_cube_img)

        self.vk.destroy_sampler(self.samp_aniso16)
        for m_i in range(len(self.samp_aniso16_min_lod)):
            self.vk.destroy_sampler(self.samp_aniso16_min_lod[m_i])
        self.samp_aniso16_min_lod.clear()
        self.vk.destroy_sampler(self.samp_linear_clamp)
        self.vk.destroy_sampler(self.samp_linear_repeat)
        self.samp_linear_repeat = 0
        self.vk.destroy_sampler(self.samp_nearest)
        self.hdri_active = False
        self.hdri_show_background = True
        self.hdri_rotation_deg = Float32(0.0)
        self.hdri_equirect_slot = -1
        self.hdri_equirect_width = 0
        self.hdri_equirect_height = 0
        self.cloud_coverage = Float32(0.0)
        self.cloud_wind_offset = Vec3(0.0, 0.0, 0.0)
        self.cloud_wind_velocity = Vec3(0.0, 0.0, 0.0)
        self.cloud_altitude_km = Float32(1.65)
        self.cloud_thickness_km = Float32(2.50)

        self.sota_e.shutdown(self.vk)
        if self.pipe_visbuffer_gfx != 0:
            self.vk.destroy_pipeline(self.pipe_visbuffer_gfx)
            self.pipe_visbuffer_gfx = 0
        if self.pipe_sdf_unpack_48b != 0:
            self.vk.destroy_pipeline(self.pipe_sdf_unpack_48b)
            self.pipe_sdf_unpack_48b = 0
        if self.pipe_sdf_chunk_indirect != 0:
            self.vk.destroy_pipeline(self.pipe_sdf_chunk_indirect)
            self.pipe_sdf_chunk_indirect = 0
        self.vk.destroy_buffer(self.buf_sdf_indirect_scratch)
        self.buf_sdf_indirect_scratch = GpuBuffer()
        if self.pipe_visbuffer_alphamask_gfx != 0:
            self.vk.destroy_pipeline(self.pipe_visbuffer_alphamask_gfx)
            self.pipe_visbuffer_alphamask_gfx = 0
        if self.pipe_npr_outline_gfx != 0:
            self.vk.destroy_pipeline(self.pipe_npr_outline_gfx)
            self.pipe_npr_outline_gfx = 0
        if self.pipe_vsm_mark != 0:
            self.vk.destroy_pipeline(self.pipe_vsm_mark)
            self.pipe_vsm_mark = 0
        if self.pipe_vsm_gfx != 0:
            self.vk.destroy_pipeline(self.pipe_vsm_gfx)
            self.pipe_vsm_gfx = 0
        if self.pipe_vsm_alphamask_gfx != 0:
            self.vk.destroy_pipeline(self.pipe_vsm_alphamask_gfx)
            self.pipe_vsm_alphamask_gfx = 0
        if self.pipe_surfcache != 0:
            self.vk.destroy_pipeline(self.pipe_surfcache)
            self.pipe_surfcache = 0
        if self.pipe_surfcache_wrc_bounce != 0:
            self.vk.destroy_pipeline(self.pipe_surfcache_wrc_bounce)
            self.pipe_surfcache_wrc_bounce = 0
        if self.pipe_cluster_cull != 0:
            self.vk.destroy_pipeline(self.pipe_cluster_cull)
            self.pipe_cluster_cull = 0
        if self.pipe_dq_skinning != 0:
            self.vk.destroy_pipeline(self.pipe_dq_skinning)
            self.pipe_dq_skinning = 0
        if self.pipe_tile_classify != 0:
            self.vk.destroy_pipeline(self.pipe_tile_classify)
            self.pipe_tile_classify = 0
        if self.pipe_shade_sky != 0:
            self.vk.destroy_pipeline(self.pipe_shade_sky)
            self.pipe_shade_sky = 0
        if self.pipe_shade_unlit != 0:
            self.vk.destroy_pipeline(self.pipe_shade_unlit)
            self.pipe_shade_unlit = 0
        if self.pipe_shade_pbr != 0:
            self.vk.destroy_pipeline(self.pipe_shade_pbr)
            self.pipe_shade_pbr = 0
        if self.pipe_shade_foliage_sss != 0:
            self.vk.destroy_pipeline(self.pipe_shade_foliage_sss)
            self.pipe_shade_foliage_sss = 0
        if self.pipe_shade_complex != 0:
            self.vk.destroy_pipeline(self.pipe_shade_complex)
            self.pipe_shade_complex = 0
        if self.pipe_shade_pbr_packed != 0:
            self.vk.destroy_pipeline(self.pipe_shade_pbr_packed)
            self.pipe_shade_pbr_packed = 0
        if self.pipe_shade_foliage_sss_packed != 0:
            self.vk.destroy_pipeline(self.pipe_shade_foliage_sss_packed)
            self.pipe_shade_foliage_sss_packed = 0
        if self.pipe_shade_complex_packed != 0:
            self.vk.destroy_pipeline(self.pipe_shade_complex_packed)
            self.pipe_shade_complex_packed = 0
        self.reset_surface_shaders()
        if self.pipe_vat_crowd_eval != 0:
            self.vk.destroy_pipeline(self.pipe_vat_crowd_eval)
            self.pipe_vat_crowd_eval = 0
        if self.pipe_terrain_clipmap_eval != 0:
            self.vk.destroy_pipeline(self.pipe_terrain_clipmap_eval)
            self.pipe_terrain_clipmap_eval = 0
        if self.pipe_svgf_reproject != 0:
            self.vk.destroy_pipeline(self.pipe_svgf_reproject)
            self.pipe_svgf_reproject = 0
        if self.pipe_svgf_atrous != 0:
            self.vk.destroy_pipeline(self.pipe_svgf_atrous)
            self.pipe_svgf_atrous = 0
        if self.pipe_sota_gi_path_resolve != 0:
            self.vk.destroy_pipeline(self.pipe_sota_gi_path_resolve)
            self.pipe_sota_gi_path_resolve = 0
        if self.pipe_sota_gi_path_upsample != 0:
            self.vk.destroy_pipeline(self.pipe_sota_gi_path_upsample)
            self.pipe_sota_gi_path_upsample = 0
        if self.pipe_oit_vol != 0:
            self.vk.destroy_pipeline(self.pipe_oit_vol)
            self.pipe_oit_vol = 0
        if self.pipe_luma_hist != 0:
            self.vk.destroy_pipeline(self.pipe_luma_hist)
            self.pipe_luma_hist = 0
        if self.pipe_adapt_exp != 0:
            self.vk.destroy_pipeline(self.pipe_adapt_exp)
            self.pipe_adapt_exp = 0
        if self.pipe_bloom_down != 0:
            self.vk.destroy_pipeline(self.pipe_bloom_down)
            self.pipe_bloom_down = 0
        if self.pipe_bloom_up != 0:
            self.vk.destroy_pipeline(self.pipe_bloom_up)
            self.pipe_bloom_up = 0
        if self.pipe_bokeh_dof != 0:
            self.vk.destroy_pipeline(self.pipe_bokeh_dof)
            self.pipe_bokeh_dof = 0
        if self.pipe_visbuffer_packed_gfx != 0:
            self.vk.destroy_pipeline(self.pipe_visbuffer_packed_gfx)
            self.pipe_visbuffer_packed_gfx = 0
        if self.pipe_visbuffer_sw_micro_tri != 0:
            self.vk.destroy_pipeline(self.pipe_visbuffer_sw_micro_tri)
            self.pipe_visbuffer_sw_micro_tri = 0
        if self.pipe_visbuffer_sw_merge_gfx != 0:
            self.vk.destroy_pipeline(self.pipe_visbuffer_sw_merge_gfx)
            self.pipe_visbuffer_sw_merge_gfx = 0
        for p_wpo in self.surface_shader_wpo_pipes:
            if p_wpo != 0:
                self.vk.destroy_pipeline(p_wpo)
        self.surface_shader_wpo_pipes.clear()
        for p_alp in self.surface_shader_alpha_pipes:
            if p_alp != 0:
                self.vk.destroy_pipeline(p_alp)
        self.surface_shader_alpha_pipes.clear()
        for p_sh in self.surface_shader_wpo_shadow_pipes:
            if p_sh != 0:
                self.vk.destroy_pipeline(p_sh)
        self.surface_shader_wpo_shadow_pipes.clear()
        if self.buf_packed_meta.vk_buffer != 0:
            self.vk.destroy_buffer(self.buf_packed_meta)
            self.buf_packed_meta = GpuBuffer()
        if self.buf_packed_verts.vk_buffer != 0:
            self.vk.destroy_buffer(self.buf_packed_verts)
            self.buf_packed_verts = GpuBuffer()
        if self.buf_packed_micro_idx.vk_buffer != 0:
            self.vk.destroy_buffer(self.buf_packed_micro_idx)
            self.buf_packed_micro_idx = GpuBuffer()
        for s_i in range(len(self.deferred_destroy_buffers)):
            for b_i in range(len(self.deferred_destroy_buffers[s_i])):
                self.vk.destroy_buffer(self.deferred_destroy_buffers[s_i][b_i])
            self.deferred_destroy_buffers[s_i].clear()
        if self.pipe_spec_reblur_temp != 0:
            self.vk.destroy_pipeline(self.pipe_spec_reblur_temp)
            self.pipe_spec_reblur_temp = 0
        if self.pipe_spec_reblur_atrous != 0:
            self.vk.destroy_pipeline(self.pipe_spec_reblur_atrous)
            self.pipe_spec_reblur_atrous = 0
        if self.pipe_froxel_inject != 0:
            self.vk.destroy_pipeline(self.pipe_froxel_inject)
            self.pipe_froxel_inject = 0
        if self.pipe_froxel_prefix != 0:
            self.vk.destroy_pipeline(self.pipe_froxel_prefix)
            self.pipe_froxel_prefix = 0
        if self.pipe_froxel_march != 0:
            self.vk.destroy_pipeline(self.pipe_froxel_march)
            self.pipe_froxel_march = 0
        if self.pipe_particle_clear != 0:
            self.vk.destroy_pipeline(self.pipe_particle_clear)
            self.pipe_particle_clear = 0
        if self.pipe_particle_sim != 0:
            self.vk.destroy_pipeline(self.pipe_particle_sim)
            self.pipe_particle_sim = 0
        if self.pipe_particle_comp != 0:
            self.vk.destroy_pipeline(self.pipe_particle_comp)
            self.pipe_particle_comp = 0
        if self.pipe_water_refract != 0:
            self.vk.destroy_pipeline(self.pipe_water_refract)
            self.pipe_water_refract = 0
        if self.pipe_rt_shadow_trace != 0:
            self.vk.destroy_pipeline(self.pipe_rt_shadow_trace)
            self.pipe_rt_shadow_trace = 0
        if self.pipe_rt_shadow_filter != 0:
            self.vk.destroy_pipeline(self.pipe_rt_shadow_filter)
            self.pipe_rt_shadow_filter = 0
        if self.pipe_glass_refract != 0:
            self.vk.destroy_pipeline(self.pipe_glass_refract)
            self.pipe_glass_refract = 0
        if self.pipe_pathtrace != 0:
            self.vk.destroy_pipeline(self.pipe_pathtrace)
            self.pipe_pathtrace = 0
        if self.pipe_impostor_visbuffer != 0:
            self.vk.destroy_pipeline(self.pipe_impostor_visbuffer)
            self.pipe_impostor_visbuffer = 0
        if self.pipe_impostor_vsm_shadow != 0:
            self.vk.destroy_pipeline(self.pipe_impostor_vsm_shadow)
            self.pipe_impostor_vsm_shadow = 0
        if self.pipe_impostor_resolve_normal_ao != 0:
            self.vk.destroy_pipeline(self.pipe_impostor_resolve_normal_ao)
            self.pipe_impostor_resolve_normal_ao = 0
        if self.pipe_sota_gi_wrc != 0:
            self.vk.destroy_pipeline(self.pipe_sota_gi_wrc)
            self.pipe_sota_gi_wrc = 0
        if self.pipe_sdf_gi_cone != 0:
            self.vk.destroy_pipeline(self.pipe_sdf_gi_cone)
            self.pipe_sdf_gi_cone = 0
        if self.pipe_particle_tile_depth_sort != 0:
            self.vk.destroy_pipeline(self.pipe_particle_tile_depth_sort)
            self.pipe_particle_tile_depth_sort = 0
        if self.pipe_vfx_ribbon_indirect_gfx != 0:
            self.vk.destroy_pipeline(self.pipe_vfx_ribbon_indirect_gfx)
            self.pipe_vfx_ribbon_indirect_gfx = 0
        if self.pipe_vfx_mesh_indirect_gfx != 0:
            self.vk.destroy_pipeline(self.pipe_vfx_mesh_indirect_gfx)
            self.pipe_vfx_mesh_indirect_gfx = 0
        if self.buf_vfx_mesh_indices.vk_buffer != 0:
            self.vk.destroy_buffer(self.buf_vfx_mesh_indices)
            self.buf_vfx_mesh_indices = GpuBuffer()
        for w_i in range(len(self.ring_wrc_ctrl_staging)):
            if self.ring_wrc_ctrl_staging[w_i].vk_buffer != 0:
                self.vk.destroy_buffer(self.ring_wrc_ctrl_staging[w_i])
        self.ring_wrc_ctrl_staging.clear()
        self.bvh_mgr.shutdown(self.vk)
        if self.pipe_motion_blur != 0:
            self.vk.destroy_pipeline(self.pipe_motion_blur)
            self.pipe_motion_blur = 0
        if self.pipe_display_tonemap != 0:
            self.vk.destroy_pipeline(self.pipe_display_tonemap)
            self.pipe_display_tonemap = 0
        if self.pipe_display_tonemap_direct != 0:
            self.vk.destroy_pipeline(self.pipe_display_tonemap_direct)
            self.pipe_display_tonemap_direct = 0
        if self.pipe_ui_overlay_direct != 0:
            self.vk.destroy_pipeline(self.pipe_ui_overlay_direct)
            self.pipe_ui_overlay_direct = 0
        if self.pipe_ui_glass_kawase != 0:
            self.vk.destroy_pipeline(self.pipe_ui_glass_kawase)
            self.pipe_ui_glass_kawase = 0
        if self.pipe_ui_glass_kawase_direct != 0:
            self.vk.destroy_pipeline(self.pipe_ui_glass_kawase_direct)
            self.pipe_ui_glass_kawase_direct = 0
        if self.pipe_display_present_gfx != 0:
            self.vk.destroy_pipeline(self.pipe_display_present_gfx)
            self.pipe_display_present_gfx = 0
        if self.pipe_ui_present_gfx != 0:
            self.vk.destroy_pipeline(self.pipe_ui_present_gfx)
            self.pipe_ui_present_gfx = 0
        self.present_gfx_format = 0
        if self.pipe_npr_cel_shade != 0:
            self.vk.destroy_pipeline(self.pipe_npr_cel_shade)
            self.pipe_npr_cel_shade = 0
        if self.pipe_npr_post_fx != 0:
            self.vk.destroy_pipeline(self.pipe_npr_post_fx)
            self.pipe_npr_post_fx = 0
        if self.pipe_lut3d_grade != 0:
            self.vk.destroy_pipeline(self.pipe_lut3d_grade)
            self.pipe_lut3d_grade = 0
        if self.pipe_stylized_kuwahara != 0:
            self.vk.destroy_pipeline(self.pipe_stylized_kuwahara)
            self.pipe_stylized_kuwahara = 0
        if self.pipe_stylized_crease_ink != 0:
            self.vk.destroy_pipeline(self.pipe_stylized_crease_ink)
            self.pipe_stylized_crease_ink = 0
        if self.pipe_stylized_hatch_halftone != 0:
            self.vk.destroy_pipeline(self.pipe_stylized_hatch_halftone)
            self.pipe_stylized_hatch_halftone = 0
        if self.pipe_stylized_object_hatch != 0:
            self.vk.destroy_pipeline(self.pipe_stylized_object_hatch)
            self.pipe_stylized_object_hatch = 0
        if self.pipe_restir_di_init != 0:
            self.vk.destroy_pipeline(self.pipe_restir_di_init)
            self.pipe_restir_di_init = 0
        if self.pipe_restir_di_temporal != 0:
            self.vk.destroy_pipeline(self.pipe_restir_di_temporal)
            self.pipe_restir_di_temporal = 0
        if self.pipe_restir_di_spatial != 0:
            self.vk.destroy_pipeline(self.pipe_restir_di_spatial)
            self.pipe_restir_di_spatial = 0
        if self.pipe_restir_gi_sample != 0:
            self.vk.destroy_pipeline(self.pipe_restir_gi_sample)
            self.pipe_restir_gi_sample = 0
        if self.pipe_restir_gi_merge != 0:
            self.vk.destroy_pipeline(self.pipe_restir_gi_merge)
            self.pipe_restir_gi_merge = 0
        if self.pipe_cloud_shadow != 0:
            self.vk.destroy_pipeline(self.pipe_cloud_shadow)
            self.pipe_cloud_shadow = 0
        if self.pipe_ocean_fft_spec != 0:
            self.vk.destroy_pipeline(self.pipe_ocean_fft_spec)
            self.pipe_ocean_fft_spec = 0
        if self.pipe_ocean_fft_butterfly != 0:
            self.vk.destroy_pipeline(self.pipe_ocean_fft_butterfly)
            self.pipe_ocean_fft_butterfly = 0
        if self.pipe_ocean_fft_pack != 0:
            self.vk.destroy_pipeline(self.pipe_ocean_fft_pack)
            self.pipe_ocean_fft_pack = 0
        if self.pipe_2dgs_project != 0:
            self.vk.destroy_pipeline(self.pipe_2dgs_project)
            self.pipe_2dgs_project = 0
        if self.pipe_2dgs_radix_hist != 0:
            self.vk.destroy_pipeline(self.pipe_2dgs_radix_hist)
            self.pipe_2dgs_radix_hist = 0
        if self.pipe_2dgs_blelloch_scan != 0:
            self.vk.destroy_pipeline(self.pipe_2dgs_blelloch_scan)
            self.pipe_2dgs_blelloch_scan = 0
        if self.pipe_2dgs_blelloch_add != 0:
            self.vk.destroy_pipeline(self.pipe_2dgs_blelloch_add)
            self.pipe_2dgs_blelloch_add = 0
        if self.pipe_2dgs_radix_scatter != 0:
            self.vk.destroy_pipeline(self.pipe_2dgs_radix_scatter)
            self.pipe_2dgs_radix_scatter = 0
        if self.pipe_2dgs_tile_ranges != 0:
            self.vk.destroy_pipeline(self.pipe_2dgs_tile_ranges)
            self.pipe_2dgs_tile_ranges = 0
        if self.pipe_2dgs_raster != 0:
            self.vk.destroy_pipeline(self.pipe_2dgs_raster)
            self.pipe_2dgs_raster = 0
        if self.pipe_3dgs_project != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_project)
            self.pipe_3dgs_project = 0
        if self.pipe_3dgs_radix_hist != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_radix_hist)
            self.pipe_3dgs_radix_hist = 0
        if self.pipe_3dgs_radix_scan != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_radix_scan)
            self.pipe_3dgs_radix_scan = 0
        if self.pipe_3dgs_radix_scatter != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_radix_scatter)
            self.pipe_3dgs_radix_scatter = 0
        if self.pipe_3dgs_raster != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_raster)
            self.pipe_3dgs_raster = 0
        if self.pipe_3dgs_tile_expand != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_tile_expand)
            self.pipe_3dgs_tile_expand = 0
        if self.pipe_3dgs_tile_scan != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_tile_scan)
            self.pipe_3dgs_tile_scan = 0
        if self.pipe_3dgs_tile_hist != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_tile_hist)
            self.pipe_3dgs_tile_hist = 0
        if self.pipe_3dgs_tile_scatter != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_tile_scatter)
            self.pipe_3dgs_tile_scatter = 0
        if self.pipe_3dgs_tile_ranges != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_tile_ranges)
            self.pipe_3dgs_tile_ranges = 0
        if self.pipe_3dgs_tile_raster != 0:
            self.vk.destroy_pipeline(self.pipe_3dgs_tile_raster)
            self.pipe_3dgs_tile_raster = 0
        if self.gs3d_desc_pool != 0 or self.gs3d_dsl != 0 or self.gs3d_pipe_layout != 0:
            self.vk.destroy_aaa_descriptors(self.gs3d_desc_pool, self.gs3d_dsl, self.gs3d_pipe_layout)
            self.gs3d_desc_pool = 0
            self.gs3d_dsl = 0
            self.gs3d_pipe_layout = 0
            self.gs3d_desc_sets.clear()
        if self.buf_3dgs_splats.size > 0:
            self.vk.destroy_buffer(self.buf_3dgs_splats)
            self.buf_3dgs_splats = GpuBuffer()
        if self.buf_3dgs_clouds.size > 0:
            self.vk.destroy_buffer(self.buf_3dgs_clouds)
            self.buf_3dgs_clouds = GpuBuffer()
        if self.buf_3dgs_proj.size > 0:
            self.vk.destroy_buffer(self.buf_3dgs_proj)
            self.buf_3dgs_proj = GpuBuffer()
        if self.buf_3dgs_keys_a.size > 0:
            self.vk.destroy_buffer(self.buf_3dgs_keys_a)
            self.buf_3dgs_keys_a = GpuBuffer()
        if self.buf_3dgs_vals_a.size > 0:
            self.vk.destroy_buffer(self.buf_3dgs_vals_a)
            self.buf_3dgs_vals_a = GpuBuffer()
        if self.buf_3dgs_keys_b.size > 0:
            self.vk.destroy_buffer(self.buf_3dgs_keys_b)
            self.buf_3dgs_keys_b = GpuBuffer()
        if self.buf_3dgs_vals_b.size > 0:
            self.vk.destroy_buffer(self.buf_3dgs_vals_b)
            self.buf_3dgs_vals_b = GpuBuffer()
        if self.buf_3dgs_meta.size > 0:
            self.vk.destroy_buffer(self.buf_3dgs_meta)
            self.buf_3dgs_meta = GpuBuffer()
        self.gs3d_cap = 0
        self.gs3d_cloud_cap = 0
        if self.pipe_caustics_splat != 0:
            self.vk.destroy_pipeline(self.pipe_caustics_splat)
            self.pipe_caustics_splat = 0
        if self.pipe_caustics_blur != 0:
            self.vk.destroy_pipeline(self.pipe_caustics_blur)
            self.pipe_caustics_blur = 0
        if self.pipe_caustics_composite != 0:
            self.vk.destroy_pipeline(self.pipe_caustics_composite)
            self.pipe_caustics_composite = 0
        if self.pipe_weather_sim != 0:
            self.vk.destroy_pipeline(self.pipe_weather_sim)
            self.pipe_weather_sim = 0
        if self.pipe_weather_apply != 0:
            self.vk.destroy_pipeline(self.pipe_weather_apply)
            self.pipe_weather_apply = 0
        if self.nrc_desc_pool != 0:
            self.vk.destroy_aaa_descriptors(self.nrc_desc_pool, 0, 0)
            self.nrc_desc_pool = 0
            self.nrc_desc_sets.clear()
        self._destroy_nrc_shared_buffers()
        if self.nrc_timeline:
            self.nrc_timeline.value().destroy_vulkan(self.vk)
            self.nrc_timeline = None
        self.nrc_cache = None
        self.nrc_max_ctx = None
        if self.pipe_foliage_cull != 0:
            self.vk.destroy_pipeline(self.pipe_foliage_cull)
            self.pipe_foliage_cull = 0
        if self.pipe_foliage_fwd_gfx != 0:
            self.vk.destroy_pipeline(self.pipe_foliage_fwd_gfx)
            self.pipe_foliage_fwd_gfx = 0
        if self.foliage_desc_pool != 0 or self.foliage_dsl != 0 or self.foliage_pipe_layout != 0:
            self.vk.destroy_aaa_descriptors(self.foliage_desc_pool, self.foliage_dsl, self.foliage_pipe_layout)
            self.foliage_desc_pool = 0
            self.foliage_dsl = 0
            self.foliage_pipe_layout = 0
            self.foliage_desc_sets.clear()
        if self.buf_foliage_blades.size > 0:
            self.vk.destroy_buffer(self.buf_foliage_blades)
            self.buf_foliage_blades = GpuBuffer()
        if self.buf_foliage_indirect.size > 0:
            self.vk.destroy_buffer(self.buf_foliage_indirect)
            self.buf_foliage_indirect = GpuBuffer()
        if self.buf_foliage_visible.size > 0:
            self.vk.destroy_buffer(self.buf_foliage_visible)
            self.buf_foliage_visible = GpuBuffer()
        if self.buf_foliage_tramples.size > 0:
            self.vk.destroy_buffer(self.buf_foliage_tramples)
            self.buf_foliage_tramples = GpuBuffer()
        if self.buf_foliage_idx_lod0.size > 0:
            self.vk.destroy_buffer(self.buf_foliage_idx_lod0)
            self.buf_foliage_idx_lod0 = GpuBuffer()
        if self.buf_foliage_idx_lod1.size > 0:
            self.vk.destroy_buffer(self.buf_foliage_idx_lod1)
            self.buf_foliage_idx_lod1 = GpuBuffer()
        self.foliage_blade_count = 0
        self.foliage_blade_cap = 0
        if self.pipe_ui_overlay != 0:
            self.vk.destroy_pipeline(self.pipe_ui_overlay)
            self.pipe_ui_overlay = 0
        if self.pipe_scrgb_pack != 0:
            self.vk.destroy_pipeline(self.pipe_scrgb_pack)
            self.pipe_scrgb_pack = 0
        self.vk.destroy_aaa_descriptors(self.desc_pool, self.dsl, self.pipe_layout)

        for i in range(len(self.ring_globals)):
            if self.ring_globals[i].size > 0:
                self.vk.destroy_buffer(self.ring_globals[i])
        self.ring_globals.clear()

        for i in range(len(self.ring_instances)):
            if self.ring_instances[i].size > 0:
                self.vk.destroy_buffer(self.ring_instances[i])
        self.ring_instances.clear()
        self.buf_instances = GpuBuffer()

        for i in range(len(self.ring_indirect)):
            if self.ring_indirect[i].size > 0:
                self.vk.destroy_buffer(self.ring_indirect[i])
        self.ring_indirect.clear()
        self.buf_indirect = GpuBuffer()

        for i in range(len(self.ring_alphamask_indirect)):
            if self.ring_alphamask_indirect[i].size > 0:
                self.vk.destroy_buffer(self.ring_alphamask_indirect[i])
        self.ring_alphamask_indirect.clear()
        self.buf_alphamask_indirect = GpuBuffer()

        for i in range(len(self.ring_outline_indirect)):
            if self.ring_outline_indirect[i].size > 0:
                self.vk.destroy_buffer(self.ring_outline_indirect[i])
        self.ring_outline_indirect.clear()
        self.buf_outline_indirect = GpuBuffer()

        for i in range(len(self.ring_clusters)):
            if self.ring_clusters[i].size > 0:
                self.vk.destroy_buffer(self.ring_clusters[i])
        self.ring_clusters.clear()
        self.buf_clusters = GpuBuffer()

        for i in range(len(self.ring_surfcache)):
            if self.ring_surfcache[i].size > 0:
                self.vk.destroy_buffer(self.ring_surfcache[i])
        self.ring_surfcache.clear()
        self.buf_surfcache = GpuBuffer()

        for i in range(len(self.ring_oit_staging)):
            if self.ring_oit_staging[i].size > 0:
                self.vk.destroy_buffer(self.ring_oit_staging[i])
        self.ring_oit_staging.clear()

        for i in range(len(self.ring_draw_pairs)):
            if self.ring_draw_pairs[i].size > 0:
                self.vk.destroy_buffer(self.ring_draw_pairs[i])
        self.ring_draw_pairs.clear()
        for i in range(len(self.ring_draw_pairs_alpha)):
            if self.ring_draw_pairs_alpha[i].size > 0:
                self.vk.destroy_buffer(self.ring_draw_pairs_alpha[i])
        self.ring_draw_pairs_alpha.clear()
        for i in range(len(self.ring_draw_pairs_outline)):
            if self.ring_draw_pairs_outline[i].size > 0:
                self.vk.destroy_buffer(self.ring_draw_pairs_outline[i])
        self.ring_draw_pairs_outline.clear()

        self.staging_ring.shutdown(self.vk)

        self.slot_prof_pairs.clear()
        self.slot_frame_q.clear()
        self.slot_has_pending_queries.clear()
        self.slot_query_frame_index.clear()
        self.slot_query_cpu_ticks.clear()
        self._destroy_shared_ml_images()
        if self.flvm_page_pool_buf.size > 0:
            self.vk.destroy_buffer(self.flvm_page_pool_buf)
            self.flvm_page_pool_buf = GpuBuffer()
        if self.flvm_residency_buf.size > 0:
            self.vk.destroy_buffer(self.flvm_residency_buf)
            self.flvm_residency_buf = GpuBuffer()

        self.vk.destroy_buffer(self.buf_vertices)
        self.vk.destroy_buffer(self.buf_indices)
        self.vk.destroy_buffer(self.buf_meshlets)
        self.vk.destroy_buffer(self.buf_materials)
        self.vk.destroy_buffer(self.buf_globals)
        self.vk.destroy_buffer(self.buf_history)
        self.vk.destroy_buffer(self.buf_oit_nodes)
        self.vk.destroy_buffer(self.buf_skinning)
        self.vk.destroy_buffer(self.buf_post_scratch)
        self.vk.destroy_buffer(self.buf_ldr_readback)
        self.buf_ldr_readback.cpu_address = 0
        for i in range(len(self.readback_extra)):
            self.vk.destroy_buffer(self.readback_extra[i])
        self.readback_extra.clear()
        self.pending_slot = -1
        self.readback_ready_slot = 0
        self.vk.destroy_buffer(self.buf_staging)

        if self.vk.pipeline_cache != 0 and self.pso_cache_path.byte_length() > 0:
            ensure_parent_dir_for_file(self.pso_cache_path)
            _ = self.vk.save_pipeline_cache(self.pso_cache_path)
        self.vk.close()
        self.active = False

    def __deinit__(deinit self):
        self.shutdown()
