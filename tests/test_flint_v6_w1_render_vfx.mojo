"""Sprint v22 Stream A (`v22-A`) Regression Suite (`test_flint_v6_w1_render_vfx.mojo`).

Covers all 5 R18 expert gaps closed in Stream A:
  1. #004: Shared `ShaderDsl(ir_only=True)` material-bake harness (`material_graph.mojo` + `sota_mat_graph.mojo`),
           `validate_spirv_module` gate on all four `SurfaceShader.compile_spirv*` entry points, and
           IR-native `SurfaceShader.compile_spirv` (zero `ir_only=False` / `raw_module()` escapes).
  2. #007: Non-overlapping `b_post` render-res `(oct_nx, oct_ny)` staging in `aaa_tsr_v4_pack_inputs_shader`
           so `aaa_tsr_v4_image_resolve_shader`, `aaa_fxaa_upscale_spatial_fallback_shader`, and
           `sota_ml_upscale_shader` NEVER read `b_hdr` while writing `b_hdr[0..7]`; plus `(vel_u, vel_v)`
           forwarded to `emit_tsr4_karis_rcas_store_spv` in `sota_ml_upscale_shader`.
  3. #006: Removal of unbacked `allocate_local_light_vsm_regions` fallback in `aaa_renderer.mojo` so lights
           keep `vsm_region_id = -1` when `plan_local_shadows` skips raster local shadows.
  4. #015: `FoliageFieldConfig.material_id` wired via `push[12]` for `AAA_GLOBALS_CEL_TABLE_WORD` scan in
           `foliage_forward_fragment_shader`, and non-zero cell-clamped mip LOD (`OpDPdx`/`OpDPdy` in
           fragment shaders, analytical footprint in compute resolve) across all 3 `octa_impostor.mojo` shaders.
  5. #080: Spatially varying thin-film iridescence thickness from `height_slot` (`mat_w26[0..15]`) in
           `aaa_visbuffer_shade.mojo::emit_visbuffer_shade_lighting_and_output`.
"""
from std.collections import Dict, List
from std.math import abs, isfinite
from std.memory import bitcast
from std.sys.info import size_of
from std.testing import assert_equal, assert_false, assert_true

from flint.core.math import Vec3
from flint.core.transform import Mat4
from flint.ecs.world import World
from flint.platform.os import write_bytes
from flint.platform.amdgpu import GpuBuffer
from flint.platform.vulkan import (
    API_VERSION_1_2,
    API_VERSION_1_3,
    COMMAND_BUFFER_INHERITANCE_RENDERING_INFO_BYTES,
    CommandBufferInheritanceInfo,
    CommandBufferInheritanceRenderingInfo,
    CommandRecorder,
    FORMAT_BC7_SRGB,
    TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
    TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR,
    TYPE_PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR,
    TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY,
    VK_COMMAND_BUFFER_LEVEL_SECONDARY,
    VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR,
    VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME,
    VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME,
    VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME,
    VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME,
    VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
    VulkanGpu,
    VulkanImage,
    moltenvk_instance_create_flags,
    moltenvk_plan_device_extensions,
    moltenvk_should_enable_portability_subset,
)
from flint.procedural.botany import SPECIES_FOLIAGE_SHRUB
from flint.procedural.foliage import (
    ECO_AGE_BIN_MATURE,
    SpeciesAssetCache,
    bake_oak_leaf_sprig_512,
    bake_shrub_sprig_512,
)
from flint.procedural.pbr_atlas import (
    make_stage_material_from_pbr,
    make_stage_material_from_weathered_pbr,
    synthesize_atlas_material,
)
from flint.procedural.pbr_weather import PbrWeatherParams, apply_pbr_weathering
from flint.procedural.shapes import box as make_box_mesh
from flint.render.aaa_bsdf import AaaMaterial
from flint.render.aaa_clustered_lights import (
    AAA_DECAL_CLUSTER_HEADER_BASE,
    AAA_DECAL_CLUSTER_TOTAL_WORDS,
    AAA_MAX_LOCAL_RT_SHADOW_LIGHTS,
    AAA_TOTAL_CLUSTERS,
    AaaClusterLight,
    select_topk_hero_light_indices,
)
from flint.render.aaa_foliage_field import (
    DECAL_BLEND_EMISSIVE,
    DecalClusterTable,
    FoliageFieldConfig,
    FoliageFieldSystem,
    build_decal_cluster_table_from_volumes,
    foliage_forward_fragment_shader,
    foliage_forward_vertex_shader,
)
from flint.render.aaa_ibl import (
    AAA_LOCAL_PROBE_WORDS,
    AAA_MAX_LOCAL_REFLECTION_PROBES,
    LocalReflectionProbe,
    blend_local_reflection_probes_cpu,
    eval_local_probe_blend_weight,
    parallax_correct_ray_box,
)
from flint.render.aaa_skinning_rt import (
    AAA_SKIN_BUFFER_WORDS,
    AAA_SKIN_DEFAULT_MAX_BONES,
    AAA_SKIN_DEFAULT_MAX_VERTS,
    FlintAaaSkinningArena,
    SkinningArenaLayout,
    aaa_dq_skinning_shader,
)
from flint.render.sota_camera_exposure import SotaAutoExposure
from flint.render.aaa_gi_svgf import aaa_deferred_shade_class_shader
from flint.render.aaa_post_tsr import (
    AAA_COLORBLIND_DEUTERANOPIA,
    AAA_COLORBLIND_OFF,
    AAA_COLORBLIND_PROTANOPIA,
    AAA_COLORBLIND_TRITANOPIA,
    AAA_HDR_TONEMAP_MAX,
    AAA_POST_ADAPTED_EXP_WORD,
    AAA_POST_BLOOM_BASE,
    AAA_TONEMAP_ACES,
    AAA_TONEMAP_AGX,
    AAA_TONEMAP_KHRONOS_PBR_NEUTRAL,
    AAA_TONEMAP_LINEAR,
    BIND_TSR4_HDR,
    BIND_TSR4_POST,
    VfxPostFxParams,
    aaa_display_present_fragment_shader,
    aaa_display_tonemap_direct_shader,
    aaa_display_tonemap_shader,
    aaa_fxaa_upscale_spatial_fallback_shader,
    aaa_tsr_v4_image_resolve_shader,
    aaa_tsr_v4_pack_inputs_shader,
    aaa_tsr_v4_rcas_pass_shader,
    eval_aces_tonemap_cpu,
    eval_agx_tonemap_cpu,
    eval_colorblind_daltonize_cpu,
    eval_khronos_pbr_neutral_tonemap_cpu,
    eval_physical_ev100_exposure_cpu,
)
from flint.render.aaa_gpu_particles import (
    AAA_MAX_RIBBON_CTRL_PTS,
    AAA_MESH_PARTICLE_WORDS,
    AAA_VFX_MESH_IND_WORD,
    AAA_VFX_RIBBON_IND_WORD,
    AAA_VFX_RIBBON_VERTS_WORDS,
    AAA_VFX_SUB_RING_WORD,
    GpuMeshParticleInstance,
    GpuRibbonStripDesc,
    VFX_FLIPBOOK_SLOT_NONE,
    gpu_particle_sim_and_bin_shader,
    gpu_vfx_mesh_instance_sim_shader,
    gpu_vfx_ribbon_strip_build_shader,
    reflect_particle_velocity_cpu,
    vfx_mesh_particle_indirect_fragment_shader,
    vfx_mesh_particle_indirect_vertex_shader,
    vfx_ribbon_indirect_fragment_shader,
    vfx_ribbon_indirect_vertex_shader,
)
from flint.render.aaa_pass_effects import (
    MeshParticleState,
    RibbonTrailState,
    stage_mesh_particle_instances_persistent,
    stage_ribbon_control_points_persistent,
)
from flint.render.aaa_pass_present import populate_display_tonemap_push
from flint.render.aaa_visbuffer import BIND_AAA_HDR_OUT, BIND_AAA_OIT_NODES
from flint.render.stage_material import TextureUploadTarget
from flint.render.aaa_raster_fallbacks import (
    AAA_FALLBACK_ON,
    AAA_OIT_DEFAULT_MAX_TRIS,
    AaaBlendDraw,
    AaaRasterFallbacks,
    sort_blend_draws_back_to_front,
    ssr_trace_shader,
)
from flint.vfx.effect_tree import EffectTree, VfxElement
from flint.vfx.plugin import (
    VfxPlayerComponent,
    VfxPlugin,
    VfxScreenStateResource,
    apply_vfx_screen_fx_to_post,
    register_vfx_components,
)
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.aaa_visbuffer_shade import (
    AAA_SHADE_CLASS_ALL,
    AAA_SHADE_CLASS_COMPLEX,
    AAA_SHADE_CLASS_STANDARD_PBR,
)
from flint.render.material_graph import (
    DECAL_BLEND_ALBEDO,
    DECAL_BLEND_METALLIC,
    DECAL_BLEND_ROUGHNESS,
    GpuDecalVolume,
    StandardPbrMaterialNode,
    TriplanarWeatherMaterialNode,
    compile_surface_material_ir,
    compile_surface_material_shader,
)
from flint.render.octa_impostor import (
    impostor_resolve_normal_ao_shader,
    impostor_visbuffer_fragment_shader,
    impostor_visbuffer_vertex_shader,
    impostor_vsm_shadow_fragment_shader,
    impostor_vsm_shadow_vertex_shader,
)
from flint.render.shader_dsl import (
    ShaderDsl,
    ShaderParamBlock,
    sin_f,
    validate_ir,
)
from flint.render.sota_mat_graph import (
    BrushedSpunMetalNode,
    compile_sota_layered_material_ir,
    compile_sota_layered_material_shader,
    sota_mat_graph_eval,
)
from flint.render.sota_ml_upscale import SotaMlUpWeights, sota_ml_upscale_shader
from flint.render.spirv import (
    DECORATION_BINDING,
    IMAGE_OPERANDS_GRAD,
    IMAGE_OPERANDS_LOD,
    MODE_EARLY_FRAGMENT_TESTS,
    OP_ACCESS_CHAIN,
    OP_ATOMIC_COMPARE_EXCHANGE,
    OP_CONSTANT,
    OP_DECORATE,
    OP_DPDX,
    OP_DPDY,
    OP_EXECUTION_MODE,
    OP_IMAGE_FETCH,
    OP_IMAGE_READ,
    OP_IMAGE_SAMPLE_EXPLICIT_LOD,
    OP_IMAGE_WRITE,
    OP_KILL,
    OP_LOAD,
    OP_LOOP_MERGE,
    OP_SPEC_CONSTANT,
    OP_SPEC_CONSTANT_FALSE,
    OP_SPEC_CONSTANT_TRUE,
    OP_STORE,
    OP_VARIABLE,
    STORAGE_PUSH_CONSTANT,
    SpirvModule,
)
from flint.render.spirv_validate import validate_spirv_module
from flint.render.surface_shader import (
    SURFACE_SHADING_PBR_MULTILOBE,
    SURFACE_SHADING_PBR_STANDARD,
    SURFACE_SHADING_UNLIT,
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)


def _assert_valid_spv(spv: List[UInt32], label: String) raises:
    assert_true(len(spv) >= 20, label + ": non-empty SPIR-V")
    var rep = validate_spirv_module(spv)
    if not rep.valid:
        var detail = label + " SPIR-V invalid: "
        for i in range(len(rep.errors)):
            if i > 0:
                detail += " | "
            detail += rep.errors[i]
        assert_true(False, detail)


def _count_opcode(spv: List[UInt32], target_op: UInt32) -> Int:
    var count = 0
    var pc = 5
    var n = len(spv)
    while pc < n:
        var w0 = spv[pc]
        var wc = Int(w0 >> UInt32(16))
        var op = w0 & UInt32(0xFFFF)
        if wc <= 0 or pc + wc > n:
            break
        if op == target_op:
            count += 1
        pc += wc
    return count


def _has_float_constant(spv: List[UInt32], val: Float32) -> Bool:
    var bits = bitcast[DType.uint32](val)
    var pc = 5
    var n = len(spv)
    while pc < n:
        var w0 = spv[pc]
        var wc = Int(w0 >> UInt32(16))
        var op = w0 & UInt32(0xFFFF)
        if wc <= 0 or pc + wc > n:
            break
        if op == OP_CONSTANT and wc == 4 and spv[pc + 3] == bits:
            return True
        pc += wc
    return False


def _inspect_binding_access(spv: List[UInt32], target_binding: Int) -> Tuple[Int, Int, Int]:
    """Counts `(loads, stores, non_zero_const_stores)` on storage buffer variable decorated with `target_binding`."""
    var var_to_binding = Dict[Int, Int]()
    var ptr_to_binding = Dict[Int, Int]()
    var const_f32_zero_ids = Dict[Int, Bool]()
    var loads = 0
    var stores = 0
    var non_zero_stores = 0

    var pc = 5
    var n = len(spv)
    while pc < n:
        var w0 = spv[pc]
        var wc = Int(w0 >> UInt32(16))
        var op = w0 & UInt32(0xFFFF)
        if wc <= 0 or pc + wc > n:
            break
        if op == OP_DECORATE and wc >= 4 and spv[pc + 2] == DECORATION_BINDING:
            var_to_binding[Int(spv[pc + 1])] = Int(spv[pc + 3])
        elif op == OP_CONSTANT and wc == 4 and spv[pc + 3] == UInt32(0):
            const_f32_zero_ids[Int(spv[pc + 2])] = True
        elif op == OP_ACCESS_CHAIN and wc >= 4:
            var res_id = Int(spv[pc + 2])
            var base_id = Int(spv[pc + 3])
            var b = var_to_binding.get(base_id)
            if b:
                ptr_to_binding[res_id] = b.value()
            else:
                var pb = ptr_to_binding.get(base_id)
                if pb:
                    ptr_to_binding[res_id] = pb.value()
        elif op == OP_LOAD and wc >= 4:
            var ptr_id = Int(spv[pc + 3])
            var b = ptr_to_binding.get(ptr_id)
            if b and b.value() == target_binding:
                loads += 1
        elif op == OP_STORE and wc >= 3:
            var ptr_id = Int(spv[pc + 1])
            var val_id = Int(spv[pc + 2])
            var b = ptr_to_binding.get(ptr_id)
            if b and b.value() == target_binding:
                stores += 1
                if not const_f32_zero_ids.get(val_id):
                    non_zero_stores += 1
        pc += wc
    return (loads, stores, non_zero_stores)


def _count_sample_lod_zero_vs_dynamic(spv: List[UInt32]) -> Tuple[Int, Int]:
    """Counts `(zero_const_lod_samples, dynamic_lod_samples)` across `OpImageSampleExplicitLod(..., Lod, ...)`."""
    var zero_const_ids = Dict[Int, Bool]()
    var zero_samples = 0
    var dyn_samples = 0
    var pc = 5
    var n = len(spv)
    while pc < n:
        var w0 = spv[pc]
        var wc = Int(w0 >> UInt32(16))
        var op = w0 & UInt32(0xFFFF)
        if wc <= 0 or pc + wc > n:
            break
        if op == OP_CONSTANT and wc == 4 and spv[pc + 3] == UInt32(0):
            zero_const_ids[Int(spv[pc + 2])] = True
        elif op == OP_IMAGE_SAMPLE_EXPLICIT_LOD and wc >= 7:
            var img_op_mask = spv[pc + 5]
            if (img_op_mask & IMAGE_OPERANDS_LOD) != UInt32(0):
                var lod_id = Int(spv[pc + 6])
                if zero_const_ids.get(lod_id):
                    zero_samples += 1
                else:
                    dyn_samples += 1
        pc += wc
    return (zero_samples, dyn_samples)


def _uses_push_word_index(spv: List[UInt32], word_index: Int) -> Bool:
    """Checks whether `spv` performs an `OpAccessChain` into a `PushConstant` block at `word_index`."""
    var push_vars = Dict[Int, Bool]()
    var const_u32 = Dict[Int, UInt32]()
    var pc = 5
    var n = len(spv)
    while pc < n:
        var w0 = spv[pc]
        var wc = Int(w0 >> UInt32(16))
        var op = w0 & UInt32(0xFFFF)
        if wc <= 0 or pc + wc > n:
            break
        if op == OP_CONSTANT and wc == 4:
            const_u32[Int(spv[pc + 2])] = spv[pc + 3]
        elif op == OP_VARIABLE and wc >= 4 and spv[pc + 3] == STORAGE_PUSH_CONSTANT:
            push_vars[Int(spv[pc + 2])] = True
        elif op == OP_ACCESS_CHAIN and wc >= 6:
            var base_id = Int(spv[pc + 3])
            if push_vars.get(base_id):
                var idx_id = Int(spv[pc + 5])
                var c = const_u32.get(idx_id)
                if c and Int(c.value()) == word_index:
                    return True
        pc += wc
    return False


def _test_surface_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var freq = inp.param_f32(0)
    var wave = sin_f(inp.world_pos.x() * freq + inp.time) * Float32(0.08)
    var tex_rgb = inp.sample_grad(inp.uv)
    var bc = inp.color * tex_rgb
    return SurfaceShaderOutputs(
        base_color=bc,
        normal_ts=dsl.vec3_const(0.0, 0.0, 1.0),
        roughness=dsl.f32(0.35),
        metallic=dsl.f32(0.15),
        emissive=dsl.vec3_const(0.05, 0.02, 0.0),
        opacity=dsl.f32(0.85),
        clearcoat=dsl.f32(0.25),
        clearcoat_roughness=dsl.f32(0.12),
        world_pos_offset=dsl.vec3(dsl.f32(0.0), wave, dsl.f32(0.0)),
    )


def test_task1_004_ir_consolidation_and_surface_shader_gates() raises:
    # 1a. Shared `ShaderDsl(ir_only=True)` material-bake harness in both `material_graph` and `sota_mat_graph`
    var std_ir = compile_surface_material_ir(StandardPbrMaterialNode(), optimize=True)
    var tri_ir = compile_surface_material_ir(TriplanarWeatherMaterialNode(), optimize=True)
    var lay_ir = compile_sota_layered_material_ir(BrushedSpunMetalNode(), optimize=True)
    assert_true(validate_ir(std_ir).valid, "#004: StandardPbrMaterialNode IR valid")
    assert_true(validate_ir(tri_ir).valid, "#004: TriplanarWeatherMaterialNode IR valid")
    assert_true(validate_ir(lay_ir).valid, "#004: BrushedSpunMetalNode IR valid")
    assert_true(std_ir.is_portable and std_ir.non_portable_reason == "", "#004: material_graph zero raw escape")
    assert_true(lay_ir.is_portable and lay_ir.non_portable_reason == "", "#004: sota_mat_graph zero raw escape")

    var std_spv = compile_surface_material_shader(StandardPbrMaterialNode())
    var tri_spv = compile_surface_material_shader(TriplanarWeatherMaterialNode())
    var lay_spv = compile_sota_layered_material_shader(BrushedSpunMetalNode())
    _assert_valid_spv(std_spv, "#004 StandardPbrMaterialNode SPIR-V")
    _assert_valid_spv(tri_spv, "#004 TriplanarWeatherMaterialNode SPIR-V")
    _assert_valid_spv(lay_spv, "#004 BrushedSpunMetalNode SPIR-V")

    var std_specs = (
        _count_opcode(std_spv, OP_SPEC_CONSTANT)
        + _count_opcode(std_spv, OP_SPEC_CONSTANT_TRUE)
        + _count_opcode(std_spv, OP_SPEC_CONSTANT_FALSE)
    )
    var lay_specs = (
        _count_opcode(lay_spv, OP_SPEC_CONSTANT)
        + _count_opcode(lay_spv, OP_SPEC_CONSTANT_TRUE)
        + _count_opcode(lay_spv, OP_SPEC_CONSTANT_FALSE)
    )
    assert_true(std_specs >= 2, "#004: material_graph emits OpSpecConstant (SpecId 0 & 1)")
    assert_true(lay_specs >= 3, "#004: sota_mat_graph emits OpSpecConstant (SpecId 0, 1 & 2)")

    # 1b. All four `SurfaceShader.compile_spirv*` entry points validated & IR-native (zero ir_only=False escapes)
    var params = ShaderParamBlock()
    params.values[0] = Float32(2.5)
    var sh_std = SurfaceShader("v22a_std", _test_surface_eval, SURFACE_SHADING_PBR_STANDARD).with_params(params)
    var sh_ml = SurfaceShader("v22a_ml", _test_surface_eval, SURFACE_SHADING_PBR_MULTILOBE).with_params(params)
    var sh_unlit = SurfaceShader("v22a_unlit", _test_surface_eval, SURFACE_SHADING_UNLIT).with_params(params)

    _assert_valid_spv(sh_std.compile_spirv(enable_ray_query=False, use_tile_list=True), "#004 compile_spirv(std, raster)")
    _assert_valid_spv(sh_std.compile_spirv(enable_ray_query=True, use_tile_list=True), "#004 compile_spirv(std, rt)")
    _assert_valid_spv(sh_ml.compile_spirv(enable_ray_query=False, use_tile_list=True), "#004 compile_spirv(multilobe)")
    _assert_valid_spv(sh_unlit.compile_spirv(enable_ray_query=False, use_tile_list=True), "#004 compile_spirv(unlit)")
    _assert_valid_spv(sh_std.compile_spirv_wpo_vis_vertex(), "#004 compile_spirv_wpo_vis_vertex")
    _assert_valid_spv(sh_std.compile_spirv_wpo_forward_vertex(), "#004 compile_spirv_wpo_forward_vertex")
    _assert_valid_spv(sh_std.compile_spirv_forward_alpha(), "#004 compile_spirv_forward_alpha")


def test_task2_007_tsr4_fxaa_ml_non_racing_b_post_and_ml_vel() raises:
    var pack_spv = aaa_tsr_v4_pack_inputs_shader()
    var tsr4_spv = aaa_tsr_v4_image_resolve_shader()
    var fxaa_spv = aaa_fxaa_upscale_spatial_fallback_shader()
    var ml_spv = sota_ml_upscale_shader(SotaMlUpWeights(8))

    _assert_valid_spv(pack_spv, "#007 aaa_tsr_v4_pack_inputs_shader")
    _assert_valid_spv(tsr4_spv, "#007 aaa_tsr_v4_image_resolve_shader")
    _assert_valid_spv(fxaa_spv, "#007 aaa_fxaa_upscale_spatial_fallback_shader")
    _assert_valid_spv(ml_spv, "#007 sota_ml_upscale_shader")

    # Pack shader stages `(oct_nx, oct_ny)` into `b_post` (`BIND_TSR4_POST`)
    var pack_post = _inspect_binding_access(pack_spv, BIND_TSR4_POST)
    assert_true(pack_post[1] >= 2, "#007: pack shader stages (oct_nx, oct_ny) into b_post")

    # ALL THREE resolve shaders must NEVER read `b_hdr` while writing `b_hdr[0..7]`!
    var tsr4_hdr = _inspect_binding_access(tsr4_spv, BIND_TSR4_HDR)
    var tsr4_post = _inspect_binding_access(tsr4_spv, BIND_TSR4_POST)
    assert_equal(tsr4_hdr[0], 0, "#007: TSR4 resolve has ZERO b_hdr reads (no in-place data race)")
    assert_equal(tsr4_hdr[1], 8, "#007: TSR4 resolve writes all 8 b_hdr words")
    assert_true(tsr4_post[0] >= 2, "#007: TSR4 resolve reads staged normals from immutable b_post")

    var fxaa_hdr = _inspect_binding_access(fxaa_spv, BIND_TSR4_HDR)
    var fxaa_post = _inspect_binding_access(fxaa_spv, BIND_TSR4_POST)
    assert_equal(fxaa_hdr[0], 0, "#007: FXAA fallback has ZERO b_hdr reads (no in-place data race)")
    assert_equal(fxaa_hdr[1], 8, "#007: FXAA fallback writes all 8 b_hdr words")
    assert_true(fxaa_post[0] >= 2, "#007: FXAA fallback reads staged normals from immutable b_post")

    var ml_hdr = _inspect_binding_access(ml_spv, BIND_TSR4_HDR)
    var ml_post = _inspect_binding_access(ml_spv, BIND_TSR4_POST)
    assert_equal(ml_hdr[0], 0, "#007: ML upscale has ZERO b_hdr reads (no in-place data race)")
    assert_equal(ml_hdr[1], 8, "#007: ML upscale writes all 8 b_hdr words")
    assert_equal(ml_hdr[2], 8, "#007: ML upscale writes real non-constant (vel_u, vel_v) into b_hdr[4..5]")
    assert_true(ml_post[0] >= 2, "#007: ML upscale reads staged normals from immutable b_post")


def test_task3_006_local_light_vsm_region_id_when_skipped() raises:
    var rf = AaaRasterFallbacks()
    var lights = List[AaaClusterLight]()
    var p0 = AaaClusterLight.point(Vec3(0.0, 2.0, 0.0), Vec3(5.0, 4.5, 4.0), Float32(10.0))
    p0.vsm_region_id = 3  # stale pre-frame ID must be reset to -1 when skipped!
    var s0 = AaaClusterLight.spot(
        Vec3(2.0, 3.0, 1.0),
        Vec3(0.0, -1.0, 0.0),
        Vec3(8.0, 8.0, 8.0),
        Float32(12.0),
        Float32(20.0),
        Float32(35.0),
    )
    s0.vsm_region_id = 5
    lights.append(p0^)
    lights.append(s0^)

    # When RT ray-query is active (`has_ray_query=True`), auto mode skips raster local shadows:
    # every light MUST keep `vsm_region_id == -1` (never stamped with unbacked 0..7!).
    rf.plan_local_shadows(lights, Vec3(0.0, 1.5, 4.0), has_ray_query=True, allowed=True)
    assert_equal(len(rf.shadow_regions), 0, "#006: no raster shadow regions planned when RT is active")
    assert_equal(lights[0].vsm_region_id, -1, "#006: point light keeps vsm_region_id = -1 when skipped")
    assert_equal(lights[1].vsm_region_id, -1, "#006: spot light keeps vsm_region_id = -1 when skipped")

    # When raster fallback is active (`has_ray_query=False`), regions are backed and stamped 0..N-1.
    rf.plan_local_shadows(lights, Vec3(0.0, 1.5, 4.0), has_ray_query=False, allowed=True)
    assert_equal(len(rf.shadow_regions), 2, "#006: raster fallback plans 2 backed local shadow regions")
    assert_true(lights[0].vsm_region_id >= 0 and lights[1].vsm_region_id >= 0, "#006: backed lights stamped >= 0")


def test_task4_015_foliage_material_id_cel_and_impostor_mip_lod() raises:
    # 4a. Foliage forward shaders validate & scan cel table using `push[12]` (`FoliageFieldConfig.material_id`)
    var cfg = FoliageFieldConfig.default_meadow(1024)
    cfg.material_id = UInt32(7)
    var ren = FlintAaaVulkanRenderer()
    assert_equal(ren.foliage_material_id, UInt32(0), "#015: renderer foliage_material_id defaults to 0")
    ren.set_foliage_material_id(cfg.material_id)
    assert_equal(ren.foliage_material_id, UInt32(7), "#015: renderer stores FoliageFieldConfig.material_id")

    var fol_vs = foliage_forward_vertex_shader()
    var fol_fs = foliage_forward_fragment_shader()
    _assert_valid_spv(fol_vs, "#015 foliage_forward_vertex_shader")
    _assert_valid_spv(fol_fs, "#015 foliage_forward_fragment_shader")
    assert_true(_uses_push_word_index(fol_fs, 12), "#015: foliage_forward_fragment_shader reads push[12] material_id")
    assert_true(_count_opcode(fol_fs, OP_LOOP_MERGE) >= 2, "#015: foliage_forward_fragment_shader has cel scan + cluster loops")

    # 4b. All 5 impostor shaders validate & ALL 3 sampling shaders use non-zero cell-clamped mip LOD
    _assert_valid_spv(impostor_visbuffer_vertex_shader(), "#015 impostor_visbuffer_vertex_shader")
    _assert_valid_spv(impostor_vsm_shadow_vertex_shader(), "#015 impostor_vsm_shadow_vertex_shader")

    var imp_vis_fs = impostor_visbuffer_fragment_shader()
    var imp_vsm_fs = impostor_vsm_shadow_fragment_shader()
    var imp_res_cs = impostor_resolve_normal_ao_shader()
    _assert_valid_spv(imp_vis_fs, "#015 impostor_visbuffer_fragment_shader")
    _assert_valid_spv(imp_vsm_fs, "#015 impostor_vsm_shadow_fragment_shader")
    _assert_valid_spv(imp_res_cs, "#015 impostor_resolve_normal_ao_shader")

    assert_true(_count_opcode(imp_vis_fs, OP_DPDX) >= 2 and _count_opcode(imp_vis_fs, OP_DPDY) >= 2, "#015: impostor vis frag emits dpdx/dpdy")
    assert_true(_count_opcode(imp_vsm_fs, OP_DPDX) >= 2 and _count_opcode(imp_vsm_fs, OP_DPDY) >= 2, "#015: impostor vsm frag emits dpdx/dpdy")

    var vis_lods = _count_sample_lod_zero_vs_dynamic(imp_vis_fs)
    var vsm_lods = _count_sample_lod_zero_vs_dynamic(imp_vsm_fs)
    assert_equal(vis_lods[0], 0, "#015: impostor_visbuffer_fragment_shader has zero hardcoded lod=0.0")
    assert_equal(vis_lods[1], 6, "#015: impostor_visbuffer_fragment_shader uses dynamic cell_mip_lod on all 6 taps")
    assert_equal(vsm_lods[0], 0, "#015: impostor_vsm_shadow_fragment_shader has zero hardcoded lod=0.0")
    assert_equal(vsm_lods[1], 3, "#015: impostor_vsm_shadow_fragment_shader uses dynamic cell_mip_lod on all 3 taps")

    # `impostor_resolve_normal_ao_shader` also calls `emit_vsm_pcss_shadow` (which samples VSM atlas at lod 0.0),
    # so assert all 9 bindless impostor atlas taps use dynamic analytical footprint LOD (`dyn >= 9`)!
    var res_lods = _count_sample_lod_zero_vs_dynamic(imp_res_cs)
    assert_true(res_lods[1] >= 9, "#015: impostor_resolve_normal_ao_shader uses analytical cell_mip_lod on all 9 atlas taps")


def test_task5_080_visbuffer_iridescence_height_sampling() raises:
    var spv_std = aaa_deferred_shade_class_shader(False, AAA_SHADE_CLASS_STANDARD_PBR)
    var spv_ml = aaa_deferred_shade_class_shader(False, AAA_SHADE_CLASS_COMPLEX)
    var spv_all = aaa_deferred_shade_class_shader(False, AAA_SHADE_CLASS_ALL)

    _assert_valid_spv(spv_std, "#080 aaa_deferred_shade(STANDARD_PBR)")
    _assert_valid_spv(spv_ml, "#080 aaa_deferred_shade(COMPLEX)")
    _assert_valid_spv(spv_all, "#080 aaa_deferred_shade(ALL)")

    # Verify height-map thin-film remap constants `[140.0, 1010.0]` nm (span `870.0`) are emitted
    # strictly when `emit_iridescence` is enabled (`COMPLEX` and `ALL`), and absent in `STANDARD_PBR`!
    assert_false(_has_float_constant(spv_std, Float32(870.0)), "#080: STANDARD_PBR class skips iridescence height remap")
    assert_true(_has_float_constant(spv_ml, Float32(870.0)), "#080: COMPLEX class emits 870.0 nm height remap span")
    assert_true(_has_float_constant(spv_ml, Float32(140.0)), "#080: COMPLEX class emits 140.0 nm height remap base")
    assert_true(_has_float_constant(spv_all, Float32(870.0)), "#080: ALL class emits 870.0 nm height remap span")
    assert_true(_has_float_constant(spv_all, Float32(140.0)), "#080: ALL class emits 140.0 nm height remap base")

    # Confirm explicit gradient sampling (`IMAGE_OPERANDS_GRAD`) is present in COMPLEX & ALL
    var ml_grads = 0
    var pc = 5
    var n = len(spv_ml)
    while pc < n:
        var w0 = spv_ml[pc]
        var wc = Int(w0 >> UInt32(16))
        var op = w0 & UInt32(0xFFFF)
        if wc <= 0 or pc + wc > n:
            break
        if op == OP_IMAGE_SAMPLE_EXPLICIT_LOD and wc >= 6 and (spv_ml[pc + 5] & IMAGE_OPERANDS_GRAD) != UInt32(0):
            ml_grads += 1
        pc += wc
    assert_true(ml_grads >= 1, "#080: COMPLEX visbuffer shade samples height_slot with explicit gradients")


def test_task6_live_vulkan_gpu_end_to_end() raises:
    var ren = FlintAaaVulkanRenderer(width=160, height=90, tsr_scale=1.0)
    if not ren.active:
        print("  [SKIP] Live Vulkan GPU not available")
        return

    var box = make_box_mesh(Float32(1.0), Float32(1.0), Float32(1.0))
    var mat0 = ren.add_material(
        AaaMaterial(base_color=Vec3(0.65, 0.50, 0.35), roughness=Float32(0.40), metallic=Float32(0.1))
    )
    var me0 = ren.add_mesh(box, mat0, build_lods=False)

    # #004: Live GPU SotaMatGraph bake using shared ir_only=True harness
    var bake = sota_mat_graph_eval(ren, BrushedSpunMetalNode(), mat0, dim=32)
    assert_equal(bake.dim, 32, "#004 live GPU: shared harness SotaMatGraph bake dim=32")
    assert_true(bake.max_aniso > Float32(0.5), "#004 live GPU: BrushedSpunMetalNode anisotropy baked > 0.5")

    # #006: Live local shadow planning on RT GPU keeps `last_local_vsm_regions == 0` under AUTO,
    # and allocates backed region (`>= 1`) when raster local shadows are explicitly forced ON!
    var cam_eye = Vec3(0.0, 1.2, 4.0)
    var cam_tgt = Vec3(0.0, 0.0, 0.0)
    ren.tsr_history_weight = Float32(0.85)
    ren.furnace_white_dome = False
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4())
    ren.add_cluster_light(AaaClusterLight.point(Vec3(2.0, 2.0, 2.0), Vec3(4.0, 3.5, 3.0), Float32(10.0)))
    assert_true(ren.render_frame(capture_readback=True), "#006/#007 live GPU: frame 0 TSR4 ok")
    if ren.vk.has_ray_query:
        assert_equal(ren.last_local_vsm_regions, 0, "#006 live GPU: RT active -> 0 unbacked local VSM regions")
    ren.raster_fallbacks.local_shadow_mode = AAA_FALLBACK_ON
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4())
    ren.add_cluster_light(AaaClusterLight.point(Vec3(2.0, 2.0, 2.0), Vec3(4.0, 3.5, 3.0), Float32(10.0)))
    assert_true(ren.render_frame(capture_readback=True), "#006 live GPU: forced raster local shadow frame ok")
    assert_true(ren.last_local_vsm_regions >= 1, "#006 live GPU: forced raster local shadow backed region >= 1")

    # #007: Live DRS 0.75x with ML upscaler + FXAA fallback (zero b_hdr read/write race!)
    var ml_w = SotaMlUpWeights(8)
    for wi in range(len(ml_w.data)):
        ml_w.set(wi, Float32(0.05) if (wi & 1) == 0 else Float32(-0.03))
    ren.sota_ml_up.set_weights(ml_w^)
    ren.enable_ml_upscale = True
    assert_true(ren.set_render_scale(Float32(0.75)), "#007 live GPU: DRS set_render_scale(0.75) ok")
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "#007 live GPU: DRS ML upscale frame ok")
    assert_true(ren.sota_ml_up.ran_last_frame, "#007 live GPU: SotaMlUpscaler executed cleanly")

    ren.tsr_history_weight = Float32(0.0)
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "#007 live GPU: DRS FXAA spatial fallback frame ok")

    # #015: Live foliage field upload wiring `FoliageFieldConfig.material_id` into push[12]
    var fcfg = FoliageFieldConfig.default_meadow(512)
    fcfg.material_id = UInt32(mat0 + 1)
    var fsys = FoliageFieldSystem(fcfg)
    var fdisp = fsys.generate_and_cull(cam_eye, Vec3(0.0, 0.0, -1.0))
    var n_up = ren.upload_foliage_dispatch(fdisp, fsys)
    assert_true(n_up > 0, "#015 live GPU: uploaded foliage blades")
    assert_equal(ren.foliage_material_id, UInt32(mat0 + 1), "#015 live GPU: foliage_material_id wired from config")
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "#015 live GPU: foliage push[12] render ok")

    # v23-A #007: Live Vulkan TSR4 + dedicated output-res post-resolve RCAS pass
    ren.enable_ml_upscale = False
    ren.tsr_history_weight = Float32(0.85)
    ren.tsr_sharpness = Float32(0.75)
    var rcas_before = ren.tsr4_rcas_frames_executed
    ren.begin_frame(cam_eye, cam_tgt)
    ren.draw_instance(me0.mesh_id, Mat4())
    assert_true(ren.render_frame(capture_readback=True), "v23-A #007 live GPU: TSR4 + post-resolve RCAS frame ok")
    assert_true(ren.pipe_tsr4_rcas != 0, "v23-A #007 live GPU: pipe_tsr4_rcas pipeline created")
    assert_equal(
        ren.tsr4_rcas_frames_executed,
        rcas_before + 1,
        "v23-A #007 live GPU: dedicated post-resolve RCAS pass executed when rcas_val > 0.001",
    )
    ren.shutdown()


struct _MockUploadTargetV23(TextureUploadTarget):
    var next_slot: Int

    def __init__(out self):
        self.next_slot = 10

    def upload_procedural_texture(
        mut self,
        pixels: List[UInt32],
        width: Int,
        height: Int,
        kind: Int,
        srgb: Bool = True,
        generate_mips: Bool = True,
    ) -> Int:
        var s = self.next_slot
        self.next_slot += 1
        return s


def _has_execution_mode(spv: List[UInt32], mode: UInt32) -> Bool:
    var pc = 5
    var n = len(spv)
    while pc < n:
        var w0 = spv[pc]
        var wc = Int(w0 >> UInt32(16))
        var op = w0 & UInt32(0xFFFF)
        if wc <= 0 or pc + wc > n:
            break
        if op == OP_EXECUTION_MODE and wc >= 3 and spv[pc + 2] == mode:
            return True
        pc += wc
    return False


def test_task7_v23a_rcas_foliage_pbr_and_botany_regressions() raises:
    # 1. #007: Dedicated output-res post-resolve RCAS pass + split out of TSR4 resolve
    var rcas_spv = aaa_tsr_v4_rcas_pass_shader()
    _assert_valid_spv(rcas_spv, "v23-A #007 aaa_tsr_v4_rcas_pass_shader")
    assert_equal(_count_opcode(rcas_spv, OP_IMAGE_READ), 5, "v23-A #007: RCAS reads 5 converged neighbors from tsr4_hist")
    assert_equal(_count_opcode(rcas_spv, OP_IMAGE_WRITE), 0, "v23-A #007: RCAS leaves tsr4_hist unsharpened (0 writes)")
    var rcas_hdr = _inspect_binding_access(rcas_spv, BIND_TSR4_HDR)
    assert_equal(rcas_hdr[0], 0, "v23-A #007: RCAS has zero b_hdr reads")
    assert_equal(rcas_hdr[1], 3, "v23-A #007: RCAS writes sharpened RGB to b_hdr[0..2]")
    var tsr4_spv = aaa_tsr_v4_image_resolve_shader()
    assert_false(_uses_push_word_index(tsr4_spv, 10), "v23-A #007: TSR4 resolve no longer runs inline push[10] RCAS")

    # 2. #015: Foliage forward fragment shader has `early_depth=False` (no EarlyFragmentTests before OpKill!)
    var fol_fs = foliage_forward_fragment_shader()
    _assert_valid_spv(fol_fs, "v23-A #015 foliage_forward_fragment_shader(early_depth=False)")
    assert_false(
        _has_execution_mode(fol_fs, MODE_EARLY_FRAGMENT_TESTS),
        "v23-A #015: foliage_forward_fragment_shader must NOT emit EarlyFragmentTests before dither OpKill",
    )
    assert_true(_count_opcode(fol_fs, OP_KILL) >= 1, "v23-A #015: foliage_forward_fragment_shader keeps dither OpKill")

    # 3. #080: No double-applied GPU weathering on CPU-weathered PBR + VisBuffer POM skip when irid_w > 0.001
    var base_pbr = synthesize_atlas_material("concrete_poured_raw", 16, UInt32(77))
    var wp = PbrWeatherParams.clean()
    wp.dirt = Float32(0.75)
    wp.moss = Float32(0.60)
    wp.wet = Float32(0.55)
    var weathered = apply_pbr_weathering(base_pbr, wp)
    assert_true(weathered.cpu_weathered, "v23-A #080: WeatheredPbrResult marks cpu_weathered=True")

    # Non-uploading staged material keeps weather_mask_slot unbound & neutral zero pending mask
    var mat_w_cpu = make_stage_material_from_weathered_pbr(weathered)
    assert_equal(mat_w_cpu.asset.weather_mask_slot, UInt16(0xFFFF), "v23-A #080: staged weathered material leaves weather_mask_slot unbound")
    var nonzero_wm = 0
    for i in range(len(mat_w_cpu.pending_weather_mask_px)):
        if mat_w_cpu.pending_weather_mask_px[i] != UInt32(0):
            nonzero_wm += 1
    assert_equal(nonzero_wm, 0, "v23-A #080: staged weathered material stages neutral zero mask (no GPU double-weathering)")

    # Uploading weathered material leaves `weather_mask_slot` unbound (`0xFFFF`) unless `apply_gpu_weather_mask=True`
    var mock_t = _MockUploadTargetV23()
    var mat_w_gpu = make_stage_material_from_weathered_pbr(weathered, mock_t)
    assert_equal(mat_w_gpu.asset.weather_mask_slot, UInt16(0xFFFF), "v23-A #080: uploaded weathered material skips weather_mask_slot binding")
    var mat_w_optin = make_stage_material_from_weathered_pbr(weathered, mock_t, apply_gpu_weather_mask=True)
    assert_true(mat_w_optin.asset.weather_mask_slot != UInt16(0xFFFF), "v23-A #080: apply_gpu_weather_mask=True explicitly binds weather_mask_slot")
    var live_mask = List[UInt32](length=16 * 16, fill=UInt32(0xFF4080C0))
    var mat_unw_gpu = make_stage_material_from_pbr(base_pbr, mock_t, weather_mask_px=live_mask, weather_mask_w=16, weather_mask_h=16)
    assert_true(mat_unw_gpu.asset.weather_mask_slot != UInt16(0xFFFF), "v23-A #080: un-weathered PBR still binds live GPU weather_mask_slot")

    # VisBuffer shade shader validates with POM iridescence guard + dielectric metallic attenuation (`0.85`)
    var spv_vb_all = aaa_deferred_shade_class_shader(False, AAA_SHADE_CLASS_ALL)
    _assert_valid_spv(spv_vb_all, "v23-A #080 aaa_deferred_shade(ALL, POM irid skip + metallic atten)")
    assert_true(_has_float_constant(spv_vb_all, Float32(0.001)), "v23-A #080: POM irid_w <= 0.001 threshold present")
    assert_true(_has_float_constant(spv_vb_all, Float32(0.85)), "v23-A #080: dielectric dirt metallic attenuation constant present")

    # 4. #079: `bake_shrub_sprig_512()` + `SpeciesAssetCache.get_or_build` separate trunk/leaf alpha-cutout impostor bake
    var shrub = bake_shrub_sprig_512()
    var oak = bake_oak_leaf_sprig_512()
    assert_equal(len(shrub[0]), 512 * 512, "v23-A #079: bake_shrub_sprig_512 albedo 512x512")
    assert_equal(len(shrub[1]), 512 * 512, "v23-A #079: bake_shrub_sprig_512 normals 512x512")
    var sh_opaque = 0
    var sh_transp = 0
    var sh_diff_oak = 0
    for i in range(512 * 512):
        var a = (shrub[0][i] >> UInt32(24)) & UInt32(0xFF)
        if a >= UInt32(200):
            sh_opaque += 1
        elif a == UInt32(0):
            sh_transp += 1
        if shrub[0][i] != oak[0][i]:
            sh_diff_oak += 1
    assert_true(sh_opaque > 30000 and sh_transp > 30000, "v23-A #079: shrub sprig has real alpha cutout coverage & sky gaps")
    assert_true(sh_diff_oak > 50000, "v23-A #079: shrub sprig is visually distinct from oak sprig")

    var scache = SpeciesAssetCache()
    var idx_tree = scache.get_or_build("temperate", 0, ECO_AGE_BIN_MATURE, seed=42, grid_n=4, cell_res=32)
    var idx_shrub = scache.get_or_build("temperate", 3, ECO_AGE_BIN_MATURE, seed=42, grid_n=4, cell_res=32)
    assert_true(scache.atlases_baked, "v23-A #079: get_or_build lazily bakes species sprig & bark atlases")
    assert_equal(len(scache.shrub_sprig_rgba_512), 512 * 512, "v23-A #079: SpeciesAssetCache caches shrub_sprig_rgba_512")
    assert_equal(scache.assets[idx_shrub].foliage_style, SPECIES_FOLIAGE_SHRUB, "v23-A #079: temperate role 3 is SPECIES_FOLIAGE_SHRUB")

    # Verify composited impostor has real silhouette alpha cutout (both covered & uncovered texels)
    var tree_cov = 0
    var tree_uncov = 0
    var tree_n = len(scache.assets[idx_tree].impostor_depth_rgba)
    for i in range(tree_n):
        if ((scache.assets[idx_tree].impostor_depth_rgba[i] >> UInt32(24)) & UInt32(0xFF)) >= UInt32(128):
            tree_cov += 1
        else:
            tree_uncov += 1
    assert_true(tree_cov > 200 and tree_uncov > 200, "v23-A #079: separate trunk/leaf impostor has real cutout silhouette")
    var shrub_cov = 0
    for i in range(len(scache.assets[idx_shrub].impostor_depth_rgba)):
        if ((scache.assets[idx_shrub].impostor_depth_rgba[i] >> UInt32(24)) & UInt32(0xFF)) >= UInt32(128):
            shrub_cov += 1
    assert_true(shrub_cov > 100, "v23-A #079: shrub impostor baked with shrub sprig alpha cutout")


def test_task8_v6_pod2_render_vfx_and_colorblind() raises:
    # 1. MoltenVK portability enumeration constants & helpers
    assert_equal(VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR, UInt32(0x00000001), "MoltenVK portability flag bit")
    assert_equal(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME, "VK_KHR_portability_enumeration", "MoltenVK enum ext name")
    assert_equal(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME, "VK_KHR_portability_subset", "MoltenVK subset ext name")
    var ext_with = List[String]()
    ext_with.append("VK_KHR_surface")
    ext_with.append("VK_KHR_portability_enumeration")
    var ext_without = List[String]()
    ext_without.append("VK_KHR_surface")
    var mv_on = moltenvk_instance_create_flags(ext_with, force_macos=True)
    var mv_off = moltenvk_instance_create_flags(ext_without, force_macos=True)
    assert_equal(mv_on[0], VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR, "MoltenVK enables portability bit on macOS when offered")
    assert_true(mv_on[1], "MoltenVK requests VK_KHR_portability_enumeration on macOS when offered")
    assert_equal(mv_off[0], UInt32(0), "MoltenVK flags remain 0 when extension is not offered")
    assert_false(mv_off[1], "MoltenVK does not request missing extension")

    var dev_with = List[String]()
    dev_with.append("VK_KHR_swapchain")
    dev_with.append("VK_KHR_portability_subset")
    var dev_without = List[String]()
    dev_without.append("VK_KHR_swapchain")
    assert_true(moltenvk_should_enable_portability_subset(dev_with, force_macos=True), "MoltenVK enables portability_subset when offered")
    assert_false(moltenvk_should_enable_portability_subset(dev_without, force_macos=True), "portability_subset disabled when not offered")

    # 2. Secondary command buffer constants, inheritance struct & CommandRecorder API
    assert_equal(VK_COMMAND_BUFFER_LEVEL_PRIMARY, UInt32(0), "VK_COMMAND_BUFFER_LEVEL_PRIMARY == 0")
    assert_equal(VK_COMMAND_BUFFER_LEVEL_SECONDARY, UInt32(1), "VK_COMMAND_BUFFER_LEVEL_SECONDARY == 1")
    var inh = CommandBufferInheritanceInfo(render_pass=42, subpass=UInt32(1), framebuffer=99)
    assert_equal(inh.render_pass, 42, "CommandBufferInheritanceInfo stores render_pass")
    assert_equal(inh.subpass, UInt32(1), "CommandBufferInheritanceInfo stores subpass")
    assert_equal(inh.framebuffer, 99, "CommandBufferInheritanceInfo stores framebuffer")
    var dummy_rec = CommandRecorder()
    assert_true(dummy_rec.begin_secondary(inh), "CommandRecorder.begin_secondary succeeds on dry recorder")
    assert_true(dummy_rec.is_secondary, "CommandRecorder marks is_secondary=True")
    assert_true(dummy_rec.end(), "CommandRecorder.end succeeds on dry secondary recorder")

    # 3. Deferred blend-image retirement, O(N log N) detsort ordering & configurable 4096 OIT cap
    var rf = AaaRasterFallbacks()
    assert_equal(rf.oit_max_triangles, 4096, "AaaRasterFallbacks OIT triangle cap raised to 4096")
    assert_equal(AAA_OIT_DEFAULT_MAX_TRIS, 4096, "AAA_OIT_DEFAULT_MAX_TRIS == 4096")
    var fake_img = VulkanImage()
    fake_img.image = 12345
    fake_img.width = 320
    fake_img.height = 180
    rf.retire_blend_image(fake_img^, delay_frames=3)
    assert_equal(rf.pending_retired_image_count(), 1, "resized blend_img queued on deferred retirement list")
    var dry_vk = VulkanGpu()
    assert_equal(rf.drain_retired_images(dry_vk), 0, "frame 1 drain keeps in-flight image alive")
    assert_equal(rf.pending_retired_image_count(), 1, "still 1 retired image pending after 1 frame")
    assert_equal(rf.drain_retired_images(dry_vk), 0, "frame 2 drain keeps in-flight image alive")
    assert_equal(rf.drain_retired_images(dry_vk), 1, "frame 3 drain destroys image after FRAMES_IN_FLIGHT fences")
    assert_equal(rf.pending_retired_image_count(), 0, "retirement queue empty after 3rd drain")

    var draws = List[AaaBlendDraw]()
    draws.append(AaaBlendDraw(0, 0, 12, 0, Float32(0.5), Float32(4.0)))
    draws.append(AaaBlendDraw(1, 0, 12, 0, Float32(0.5), Float32(25.0)))
    draws.append(AaaBlendDraw(2, 0, 12, 0, Float32(0.5), Float32(9.0)))
    draws.append(AaaBlendDraw(3, 0, 12, 0, Float32(0.5), Float32(25.0)))
    var ord = sort_blend_draws_back_to_front(draws)
    assert_equal(ord[0], 1, "detsort places farthest draw first (stable tie idx 1)")
    assert_equal(ord[1], 3, "detsort preserves submission order on distance tie (idx 3)")
    assert_equal(ord[2], 2, "detsort places middle draw third")
    assert_equal(ord[3], 0, "detsort places nearest draw last")

    # 4. Persistent ribbon trail ring history (`AAA_MAX_RIBBON_CTRL_PTS == 2048`)
    assert_equal(AAA_MAX_RIBBON_CTRL_PTS, 2048, "AAA_MAX_RIBBON_CTRL_PTS raised to 2048")
    var rstate = RibbonTrailState()
    var r_pts = [Vec3(0.0, 0.0, 0.0), Vec3(1.0, 0.5, 0.0), Vec3(2.0, 2.0, 0.5), Vec3(3.0, 1.0, 1.5)]
    var last_rib_words = List[UInt32]()
    var last_rib_cnt = 0
    for fi in range(len(r_pts)):
        var strips = List[GpuRibbonStripDesc]()
        strips.append(
            GpuRibbonStripDesc(
                "slash_arc",
                r_pts[fi],
                Vec3(10.0, 0.0, 0.0),
                Float32(0.25),
                Float32(0.02),
                12,
                Vec3(1.0, 0.6, 0.2),
                Vec3(0.2, 0.1, 0.0),
                Float32(0.95),
                VFX_FLIPBOOK_SLOT_NONE,
                UInt32(1),
                UInt32(1),
                True,
            )
        )
        var res = stage_ribbon_control_points_persistent(rstate, strips, Float32(1.0 / 60.0))
        last_rib_words = res[0].copy()
        last_rib_cnt = res[1]
    assert_true(last_rib_cnt >= 4, "persistent ribbon trail keeps >= 4 historical samples across frames")
    # Head (sample 0) is latest position (3, 1, 1.5), next sample is previous frame's curved pos (2, 2, 0.5)
    var p0_x = bitcast[DType.float32](last_rib_words[0])
    var p0_y = bitcast[DType.float32](last_rib_words[1])
    var p1_x = bitcast[DType.float32](last_rib_words[8])
    var p1_y = bitcast[DType.float32](last_rib_words[9])
    var p2_x = bitcast[DType.float32](last_rib_words[16])
    var p2_y = bitcast[DType.float32](last_rib_words[17])
    assert_true(abs(p0_x - Float32(3.0)) < Float32(1e-4) and abs(p0_y - Float32(1.0)) < Float32(1e-4), "ribbon head matches frame 3 pos")
    assert_true(abs(p1_x - Float32(2.0)) < Float32(1e-4) and abs(p1_y - Float32(2.0)) < Float32(1e-4), "ribbon sample 1 preserves curved frame 2 pos")
    assert_true(abs(p2_x - Float32(1.0)) < Float32(1e-4) and abs(p2_y - Float32(0.5)) < Float32(1e-4), "ribbon sample 2 preserves curved frame 1 pos")

    # 5. Persistent mesh particles (age/color/emissive/mesh-class preserved) + 3D depth collision shaders
    assert_equal(AAA_MESH_PARTICLE_WORDS, 16, "mesh particle record expanded to 16 words (tint/emissive/scale/class)")
    var mstate = MeshParticleState()
    var mps = List[GpuMeshParticleInstance]()
    mps.append(
        GpuMeshParticleInstance(
            "ice_shards",
            Vec3(0.0, 2.0, 0.0),
            Vec3(1.0, 3.0, 0.0),
            Float32(0.4),
            Float32(0.1),
            4,
            "ring",
            UInt32(0),
            Vec3(0.2, 0.85, 1.0),
            Float32(3.5),
            Float32(1.5),
        )
    )
    var m_f0 = stage_mesh_particle_instances_persistent(mstate, mps, Float32(0.0))
    assert_equal(m_f0[1], 4, "frame 0 spawns 4 mesh particles")
    var m_f1 = stage_mesh_particle_instances_persistent(mstate, mps, Float32(0.05))
    assert_equal(m_f1[1], 4, "frame 1 preserves existing 4 mesh particles without resetting")
    var age_f1 = bitcast[DType.float32](m_f1[0][3])
    var tint_r = bitcast[DType.float32](m_f1[0][8])
    var tint_g = bitcast[DType.float32](m_f1[0][9])
    var tint_b = bitcast[DType.float32](m_f1[0][10])
    var em_b = bitcast[DType.float32](m_f1[0][11])
    var cls_id = m_f1[0][14]
    assert_true(age_f1 >= Float32(0.049), "mesh particle age advances across frames (never overwritten to 0.0)")
    assert_true(abs(tint_r - Float32(0.2)) < Float32(1e-4) and abs(tint_g - Float32(0.85)) < Float32(1e-4) and abs(tint_b - Float32(1.0)) < Float32(1e-4), "mesh particle preserves per-instance RGB tint")
    assert_true(abs(em_b - Float32(3.5)) < Float32(1e-4), "mesh particle preserves per-instance emissive_boost")
    assert_equal(cls_id, UInt32(2), "mesh particle encodes mesh_asset_class ('ring' -> 2)")

    # Physical 3D reflection (Z normal) + SPIR-V validation of particle/mesh/ribbon shaders
    var refl = reflect_particle_velocity_cpu(Vec3(0.0, -4.0, -2.0), Vec3(0.0, 0.0, 1.0), Float32(0.5))
    assert_true(abs(refl.y - Float32(-2.0)) < Float32(1e-4) and abs(refl.z - Float32(1.0)) < Float32(1e-4), "3D reflection reflects Z normal cleanly without upward hack")
    var sim_spv = gpu_particle_sim_and_bin_shader()
    _assert_valid_spv(sim_spv, "Pod2 gpu_particle_sim_and_bin_shader (full 3D oct normal bounce)")
    _assert_valid_spv(gpu_vfx_ribbon_strip_build_shader(), "Pod2 gpu_vfx_ribbon_strip_build_shader")
    _assert_valid_spv(gpu_vfx_mesh_instance_sim_shader(), "Pod2 gpu_vfx_mesh_instance_sim_shader (16-word stride)")
    _assert_valid_spv(vfx_mesh_particle_indirect_vertex_shader(), "Pod2 vfx_mesh_particle_indirect_vertex_shader")
    _assert_valid_spv(vfx_mesh_particle_indirect_fragment_shader(), "Pod2 vfx_mesh_particle_indirect_fragment_shader")

    # 6. VfxScreenStateResource -> post-process coupling & live .flvfx hot-reload
    var scr_res = VfxScreenStateResource()
    scr_res.frame.camera_shake = Float32(0.75)
    scr_res.frame.flash = Float32(0.6)
    scr_res.frame.vignette = Float32(0.45)
    scr_res.frame.chromatic = Float32(0.35)
    scr_res.frame.radial_blur = Float32(0.5)
    scr_res.frame.shockwave = Float32(0.8)
    var post_fx = VfxPostFxParams()
    apply_vfx_screen_fx_to_post(scr_res.frame, post_fx)
    assert_true(abs(post_fx.camera_shake - Float32(0.75)) < Float32(1e-4), "VfxScreenStateResource couples camera_shake")
    assert_true(abs(post_fx.flash - Float32(0.6)) < Float32(1e-4), "VfxScreenStateResource couples flash")
    assert_true(abs(post_fx.vignette - Float32(0.45)) < Float32(1e-4), "VfxScreenStateResource couples vignette")
    assert_true(abs(post_fx.chromatic - Float32(0.35)) < Float32(1e-4), "VfxScreenStateResource couples chromatic")
    assert_true(abs(post_fx.radial_blur - Float32(0.5)) < Float32(1e-4), "VfxScreenStateResource couples radial_blur")
    assert_true(abs(post_fx.shockwave - Float32(0.8)) < Float32(1e-4), "VfxScreenStateResource couples shockwave")

    var ren_dry = FlintAaaVulkanRenderer()
    assert_equal(ren_dry.oit_max_translucent_tris, 4096, "FlintAaaVulkanRenderer default OIT triangle cap is 4096")
    apply_vfx_screen_fx_to_post(scr_res, ren_dry)
    assert_true(abs(ren_dry.vfx_post_fx.flash - Float32(0.6)) < Float32(1e-4), "apply_vfx_screen_fx_to_post updates renderer uniforms")
    assert_true(len(ren_dry.frame_shockwaves) >= 1, "VfxScreenStateResource shockwave submits live shockwave ring")

    # Live .flvfx hot-reload via VfxPlugin.reload_modified_effects
    var hr_path = String("/tmp/s2_vfx_hotreload_test.flvfx")
    var t1 = EffectTree("FireV1", "particles", Float32(2.0), True, Float32(1.0))
    t1.elements.append(VfxElement("sparks"))
    var j1 = t1.to_json()
    var b1 = List[UInt8](capacity=j1.byte_length())
    for bi in range(j1.byte_length()):
        b1.append(j1.as_bytes()[bi])
    assert_true(write_bytes(hr_path, b1), "wrote initial .flvfx test file")

    var world = World()
    register_vfx_components(world)
    var ent = world.spawn()
    var vp = VfxPlayerComponent.from_file(hr_path)
    assert_true(world.insert(ent, vp^), "inserted VfxPlayerComponent into World")
    assert_equal(VfxPlugin.reload_modified_effects(world), 0, "unmodified .flvfx triggers 0 reloads")

    var t2 = EffectTree("FireV2_Reloaded", "particles", Float32(4.5), True, Float32(1.0))
    t2.elements.append(VfxElement("sparks"))
    t2.elements.append(VfxElement("ember_ring"))
    var j2 = t2.to_json()
    var b2 = List[UInt8](capacity=j2.byte_length())
    for bi in range(j2.byte_length()):
        b2.append(j2.as_bytes()[bi])
    assert_true(write_bytes(hr_path, b2), "wrote updated .flvfx test file")
    assert_equal(VfxPlugin.reload_modified_effects(world), 1, "modified .flvfx hot-reloads 1 component")
    var vp_after = world.get_ptr[VfxPlayerComponent](ent)
    assert_true(Bool(vp_after), "reloaded VfxPlayerComponent exists")
    assert_equal(vp_after.value()[unsafe_offset=0].reload_count, 1, "reload_count incremented to 1")
    assert_equal(vp_after.value()[unsafe_offset=0].tree.name, "FireV2_Reloaded", "hot-reloaded EffectTree name updated")
    assert_true(abs(vp_after.value()[unsafe_offset=0].tree.duration_sec - Float32(4.5)) < Float32(1e-4), "hot-reloaded duration updated")

    # 7. Selectable Tonemappers (AgX / ACES / Khronos PBR Neutral / Linear) & GPU Colorblind Daltonization
    assert_equal(AAA_TONEMAP_AGX, 0, "AAA_TONEMAP_AGX == 0")
    assert_equal(AAA_TONEMAP_ACES, 1, "AAA_TONEMAP_ACES == 1")
    assert_equal(AAA_TONEMAP_KHRONOS_PBR_NEUTRAL, 2, "AAA_TONEMAP_KHRONOS_PBR_NEUTRAL == 2")
    assert_equal(AAA_TONEMAP_LINEAR, 3, "AAA_TONEMAP_LINEAR == 3")
    var disp_spv = aaa_display_tonemap_shader()
    var disp_dir_spv = aaa_display_tonemap_direct_shader()
    var disp_frag_spv = aaa_display_present_fragment_shader()
    _assert_valid_spv(disp_spv, "Pod2/Pod4 aaa_display_tonemap_shader (tonemap+daltonize+vfx)")
    _assert_valid_spv(disp_dir_spv, "Pod2/Pod4 aaa_display_tonemap_direct_shader (tonemap+daltonize+vfx)")
    _assert_valid_spv(disp_frag_spv, "Pod2/Pod4 aaa_display_present_fragment_shader (tonemap+daltonize+vfx)")
    assert_true(_uses_push_word_index(disp_spv, 13), "display shader reads push[13] tonemap_mode")
    assert_true(_uses_push_word_index(disp_spv, 14), "display shader reads push[14] colorblind_mode")
    assert_true(_uses_push_word_index(disp_spv, 15), "display shader reads push[15] colorblind_strength")

    var hdr_sample = Vec3(3.0, 1.2, 0.4)
    var c_agx = eval_agx_tonemap_cpu(hdr_sample)
    var c_aces = eval_aces_tonemap_cpu(hdr_sample)
    var c_kpn = eval_khronos_pbr_neutral_tonemap_cpu(hdr_sample)
    assert_true(c_aces.x > Float32(0.5) and c_aces.x <= Float32(1.0), "ACES tonemapper produces valid bounded output")
    assert_true(c_kpn.x > Float32(0.5) and c_kpn.x <= Float32(1.0), "Khronos PBR Neutral tonemapper produces valid bounded output")
    assert_true(abs(c_agx.x - c_aces.x) > Float32(1e-3) or abs(c_agx.y - c_aces.y) > Float32(1e-3), "ACES differs from AgX")
    assert_true(abs(c_kpn.y - c_aces.y) > Float32(1e-3) or abs(c_kpn.z - c_aces.z) > Float32(1e-3), "Khronos PBR Neutral differs from ACES")

    var red_col = Vec3(0.95, 0.10, 0.10)
    var cb_off = eval_colorblind_daltonize_cpu(red_col, AAA_COLORBLIND_OFF, Float32(1.0))
    var cb_pro = eval_colorblind_daltonize_cpu(red_col, AAA_COLORBLIND_PROTANOPIA, Float32(1.0))
    var cb_deu = eval_colorblind_daltonize_cpu(red_col, AAA_COLORBLIND_DEUTERANOPIA, Float32(1.0))
    var cb_tri = eval_colorblind_daltonize_cpu(Vec3(0.10, 0.20, 0.95), AAA_COLORBLIND_TRITANOPIA, Float32(1.0))
    var grey_cb = eval_colorblind_daltonize_cpu(Vec3(0.5, 0.5, 0.5), AAA_COLORBLIND_DEUTERANOPIA, Float32(1.0))
    assert_true(abs(cb_off.x - red_col.x) < Float32(1e-6) and abs(cb_off.y - red_col.y) < Float32(1e-6), "Colorblind OFF is bit-exact identity")
    assert_true(abs(cb_pro.y - red_col.y) > Float32(0.05) or abs(cb_pro.z - red_col.z) > Float32(0.05), "Protanopia daltonization shifts red error into visible G/B")
    assert_true(abs(cb_deu.y - red_col.y) > Float32(0.02) or abs(cb_deu.z - red_col.z) > Float32(0.02), "Deuteranopia daltonization shifts error into visible channels")
    assert_true(abs(cb_tri.x - Float32(0.10)) > Float32(0.02) or abs(cb_tri.y - Float32(0.20)) > Float32(0.02), "Tritanopia daltonization shifts blue error into visible R/G")
    assert_true(abs(grey_cb.x - Float32(0.5)) < Float32(0.01) and abs(grey_cb.y - Float32(0.5)) < Float32(0.01), "LMS daltonization preserves neutral D65 grey")

    ren_dry.set_tonemap_mode(AAA_TONEMAP_KHRONOS_PBR_NEUTRAL)
    ren_dry.set_colorblind_mode(AAA_COLORBLIND_TRITANOPIA, Float32(0.85))
    assert_equal(ren_dry.tonemap_mode, AAA_TONEMAP_KHRONOS_PBR_NEUTRAL, "renderer stores tonemap_mode")
    assert_equal(ren_dry.colorblind_mode, AAA_COLORBLIND_TRITANOPIA, "renderer stores colorblind_mode")
    assert_true(abs(ren_dry.colorblind_strength - Float32(0.85)) < Float32(1e-4), "renderer stores colorblind_strength")

    # Live Vulkan verification for secondary CB execution, parallel PSO prewarm, ACES/Neutral/Colorblind live render
    var ren_live = FlintAaaVulkanRenderer(width=128, height=72, tsr_scale=1.0)
    if ren_live.active:
        assert_true(ren_live.core_pipelines_prewarmed >= 4, "live GPU: prewarm_core_pipelines warmed core compute PSOs via sota_e_parallel_pso")
        var sec_cb = ren_live.vk.allocate_secondary_command_buffer()
        assert_true(sec_cb != 0, "live GPU: allocate_secondary_command_buffer returned valid handle")
        assert_true(ren_live.vk.begin_secondary_command_buffer(sec_cb), "live GPU: begin_secondary_command_buffer ok")
        assert_true(ren_live.vk.end_secondary_command_buffer(sec_cb), "live GPU: end_secondary_command_buffer ok")

        var box = make_box_mesh(Float32(1.0), Float32(1.0), Float32(1.0))
        var m0 = ren_live.add_material(AaaMaterial(base_color=Vec3(0.85, 0.25, 0.15), roughness=Float32(0.35)))
        var me0 = ren_live.add_mesh(box, m0, build_lods=False)
        ren_live.enable_gpu_breadcrumbs = True
        ren_live.set_tonemap_mode(AAA_TONEMAP_ACES)
        ren_live.set_colorblind_mode(AAA_COLORBLIND_DEUTERANOPIA, Float32(1.0))
        ren_live.begin_frame(Vec3(0.0, 1.0, 3.5), Vec3(0.0, 0.0, 0.0))
        ren_live.draw_instance(me0.mesh_id, Mat4())
        assert_true(ren_live.render_frame(capture_readback=True), "live GPU: ACES + Deuteranopia + secondary CB frame ok")
        assert_true(ren_live.last_secondary_cbs_executed >= 2, "live GPU: vkCmdExecuteCommands executed >= 2 parallel secondary CBs")

        # Serial fast path check when parallel secondary recording is disabled
        ren_live.enable_parallel_secondary_recording = False
        ren_live.set_tonemap_mode(AAA_TONEMAP_KHRONOS_PBR_NEUTRAL)
        ren_live.set_colorblind_mode(AAA_COLORBLIND_OFF, Float32(0.0))
        ren_live.begin_frame(Vec3(0.0, 1.0, 3.5), Vec3(0.0, 0.0, 0.0))
        ren_live.draw_instance(me0.mesh_id, Mat4())
        assert_true(ren_live.render_frame(capture_readback=True), "live GPU: Khronos PBR Neutral + serial fast path frame ok")
        assert_equal(ren_live.last_secondary_cbs_executed, 0, "live GPU: serial fast path executes 0 secondary CBs")
        ren_live.shutdown()


def test_task9_v25_pod2_p0_p1_hardening() raises:
    # 1. P0: Non-overlapping ribbon vertex layout & VFX indirect/sub-ring word offsets clear of exposure_hist[0..65] and SOTA_AE[768..]
    assert_true(AAA_VFX_RIBBON_IND_WORD >= 128, "P0: AAA_VFX_RIBBON_IND_WORD >= 128 (clear of AAA_POST_ADAPTED_EXP_WORD=64)")
    assert_true(AAA_VFX_RIBBON_IND_WORD > AAA_POST_ADAPTED_EXP_WORD + 1, "P0: indirect draw args do not clobber adapted exposure")
    assert_true(AAA_VFX_MESH_IND_WORD >= AAA_VFX_RIBBON_IND_WORD + 4, "P0: mesh indirect args clear of ribbon indirect args")
    assert_true(AAA_VFX_SUB_RING_WORD >= AAA_VFX_MESH_IND_WORD + 5, "P0: sub-emitter ring clear of mesh indirect args")
    assert_true(AAA_VFX_SUB_RING_WORD + 260 <= 768, "P0: sub-emitter ring fits strictly before SOTA_AE_HIST_WORD (768)")
    assert_equal(AAA_VFX_RIBBON_VERTS_WORDS, AAA_MAX_RIBBON_CTRL_PTS * 16, "P0: ribbon vertex slice sized for 2048*16 words")

    var ren_lay = FlintAaaVulkanRenderer()
    var max_pix = 128 * 72
    assert_true(ren_lay._build_buffer_layouts(max_pix, False), "P0: _build_buffer_layouts succeeds with vfx_ribbon_verts reserved")
    assert_true(
        ren_lay.layout_vfx_ribbon_verts >= AAA_POST_BLOOM_BASE + max_pix * 10,
        "P0: vfx_ribbon_verts placed past hdr_ping_pong + bloom_mips (zero overlap!)",
    )
    assert_true(
        ren_lay.post_scratch_layout.total_bytes() >= (ren_lay.layout_vfx_ribbon_verts + AAA_VFX_RIBBON_VERTS_WORDS) * 4,
        "P0: post_scratch_layout covers full ribbon vertex slice bytes",
    )
    ren_lay.post_scratch_layout.assert_no_overlaps()
    _assert_valid_spv(vfx_ribbon_indirect_vertex_shader(), "P0 vfx_ribbon_indirect_vertex_shader")

    # 2. P0: MoltenVK Vulkan 1.2 feature & KHR extension path + iOS/Apple flag coverage
    assert_equal(TYPE_PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR, UInt32(1000163000), "P0: PortabilitySubsetFeaturesKHR sType == 1000163000")
    assert_equal(TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES_KHR, UInt32(1000044003), "P0: DynamicRenderingFeaturesKHR sType == 1000044003")
    assert_equal(TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES_KHR, UInt32(1000314002), "P0: Synchronization2FeaturesKHR sType == 1000314002")
    var ext_apple = List[String]()
    ext_apple.append("VK_KHR_surface")
    ext_apple.append(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME)
    var mv_ios = moltenvk_instance_create_flags(ext_apple, force_apple=True)
    assert_equal(mv_ios[0], VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR, "P0: Apple/iOS target sets ENUMERATE_PORTABILITY_BIT_KHR")
    assert_true(mv_ios[1], "P0: Apple/iOS target enables VK_KHR_portability_enumeration")

    var mv_dev_offered = List[String]()
    mv_dev_offered.append("VK_KHR_swapchain")
    mv_dev_offered.append(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME)
    mv_dev_offered.append(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME)
    mv_dev_offered.append(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME)
    var plan_12 = moltenvk_plan_device_extensions(API_VERSION_1_2, mv_dev_offered, force_apple=True)
    assert_true(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME in plan_12, "P0: Vulkan 1.2 enables VK_KHR_portability_subset")
    assert_true(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME in plan_12, "P0: Vulkan 1.2 enables VK_KHR_dynamic_rendering")
    assert_true(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME in plan_12, "P0: Vulkan 1.2 enables VK_KHR_synchronization2")
    var plan_13 = moltenvk_plan_device_extensions(API_VERSION_1_3, mv_dev_offered, force_apple=True)
    assert_true(VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME in plan_13, "P0: Vulkan 1.3 still enables VK_KHR_portability_subset")
    assert_false(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME in plan_13, "P0: Vulkan 1.3 uses core dynamicRendering (no duplicate KHR ext)")
    assert_false(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME in plan_13, "P0: Vulkan 1.3 uses core synchronization2 (no duplicate KHR ext)")

    # 3. P0: CommandBufferInheritanceRenderingInfo (56B, sType=1000044001) & VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT
    assert_equal(size_of[CommandBufferInheritanceRenderingInfo](), 56, "P0: VkCommandBufferInheritanceRenderingInfo ABI size == 56 bytes")
    assert_equal(COMMAND_BUFFER_INHERITANCE_RENDERING_INFO_BYTES, 56, "P0: COMMAND_BUFFER_INHERITANCE_RENDERING_INFO_BYTES == 56")
    assert_equal(TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO, UInt32(1000044001), "P0: InheritanceRenderingInfo sType == 1000044001")
    assert_equal(VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT, UInt32(0x00000001), "P0: VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT == 0x1")
    var rend_inh = CommandBufferInheritanceRenderingInfo(
        flags=UInt32(0),
        view_mask=UInt32(0),
        color_attachment_count=UInt32(1),
        p_color_attachment_formats=0,
        depth_attachment_format=UInt32(126),
        stencil_attachment_format=UInt32(0),
        rasterization_samples=UInt32(1),
    )
    assert_equal(rend_inh.s_type, UInt32(1000044001), "P0: CommandBufferInheritanceRenderingInfo initializes s_type = 1000044001")
    assert_equal(rend_inh.color_attachment_count, UInt32(1), "P0: stores color_attachment_count")
    assert_equal(rend_inh.depth_attachment_format, UInt32(126), "P0: stores depth_attachment_format")
    assert_equal(rend_inh.rasterization_samples, UInt32(1), "P0: stores rasterization_samples")
    var pnext_addr = Int(Pointer(to=rend_inh))
    var inh_dr = CommandBufferInheritanceInfo(p_next=pnext_addr)
    assert_equal(inh_dr.p_next, pnext_addr, "P0: CommandBufferInheritanceInfo wires p_next")
    var sec_rec = CommandRecorder()
    assert_true(sec_rec.begin_secondary(inh_dr), "P0: CommandRecorder.begin_secondary accepts dynamic-rendering p_next")
    sec_rec.begin_rendering(
        0, 0, 128, 72, False, 0, False, 0, 0, False, 0, False, 0.0, 0, 0,
        flags=VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
    )
    assert_true(sec_rec.end(), "P0: dry secondary recorder with flags ends cleanly")

    # 4. P1: Single-drain RetiredBlendImage (`record_blend` must NOT decrement retirement counter!)
    var rf_sd = AaaRasterFallbacks()
    var dry_vk = VulkanGpu()
    var dry_depth = VulkanImage()
    var dry_hist = GpuBuffer()
    var r_img = VulkanImage()
    r_img.image = 77777
    r_img.width = 256
    r_img.height = 144
    rf_sd.retire_blend_image(r_img^, delay_frames=3)
    assert_equal(rf_sd.pending_retired_image_count(), 1, "P1: retired image queued with delay=3")
    # Simulate 4 multi-viewport `record_blend` calls in the same frame — NONE may drain!
    for _ in range(4):
        rf_sd.record_blend(dry_vk, 0, 0, 0, dry_depth, dry_hist, 256 * 144, 256, 144)
    assert_equal(rf_sd.pending_retired_image_count(), 1, "P1: record_blend does NOT prematurely drain retired blend images")
    assert_equal(rf_sd.retired_blend_images[0].frames_remaining, 3, "P1: frames_remaining stays 3 across repeated record_blend calls")
    assert_equal(rf_sd.drain_retired_images(dry_vk), 0, "P1: fence 1 drain -> remaining=2")
    assert_equal(rf_sd.drain_retired_images(dry_vk), 0, "P1: fence 2 drain -> remaining=1")
    assert_equal(rf_sd.drain_retired_images(dry_vk), 1, "P1: fence 3 drain -> destroyed once")
    assert_equal(rf_sd.pending_retired_image_count(), 0, "P1: queue empty after 3rd fence drain")

    # 5. P1: Persistent mesh particle survival after emitter stops + zero GPU double-integration
    var mesh_sim_spv = gpu_vfx_mesh_instance_sim_shader()
    _assert_valid_spv(mesh_sim_spv, "P1 gpu_vfx_mesh_instance_sim_shader (CPU-authoritative read-only b_inst)")
    var mesh_sim_oit = _inspect_binding_access(mesh_sim_spv, BIND_AAA_OIT_NODES)
    assert_equal(mesh_sim_oit[1], 0, "P1: gpu_vfx_mesh_instance_sim_shader has ZERO writes to BIND_AAA_OIT_NODES (no double-integration!)")
    assert_true(mesh_sim_oit[0] >= 5, "P1: gpu_vfx_mesh_instance_sim_shader reads pos/age/life from BIND_AAA_OIT_NODES")

    var m_surv = MeshParticleState()
    var spawn_burst = List[GpuMeshParticleInstance]()
    spawn_burst.append(
        GpuMeshParticleInstance(
            "burst_debris",
            Vec3(0.0, 4.0, 0.0),
            Vec3(2.0, 1.0, 0.0),
            Float32(0.35),
            Float32(0.05),
            4,
            "debris",
            UInt32(0),
            Vec3(1.0, 0.5, 0.2),
            Float32(2.0),
            Float32(0.50),
        )
    )
    var s0 = stage_mesh_particle_instances_persistent(m_surv, spawn_burst, Float32(0.0))
    assert_equal(s0[1], 4, "P1: burst frame 0 spawns 4 mesh particles")
    # Subsequent frames pass EMPTY emitter list — existing persistent particles must survive & advance cleanly!
    var empty_mps = List[GpuMeshParticleInstance]()
    var s1 = stage_mesh_particle_instances_persistent(m_surv, empty_mps, Float32(0.10))
    assert_equal(s1[1], 4, "P1: frame 1 with empty emitter keeps all 4 persistent mesh particles alive")
    var s2 = stage_mesh_particle_instances_persistent(m_surv, empty_mps, Float32(0.10))
    assert_equal(s2[1], 4, "P1: frame 2 with empty emitter keeps all 4 persistent mesh particles alive")
    var age_s2 = bitcast[DType.float32](s2[0][3])
    assert_true(abs(age_s2 - Float32(0.20)) < Float32(1e-4), "P1: persistent mesh particle integrates exact single dt (0.20s, not 0.40s)")
    # Advance past 0.50s lifetime -> all particles expire cleanly
    _ = stage_mesh_particle_instances_persistent(m_surv, empty_mps, Float32(0.20))
    var s_end = stage_mesh_particle_instances_persistent(m_surv, empty_mps, Float32(0.20))
    assert_equal(s_end[1], 0, "P1: persistent mesh particles expire cleanly after full lifetime")

    # 6. P1: +Inf / NaN ACES & Khronos PBR Neutral NaN-freedom + 65504.0 SPIR-V clamp + SSR octahedral decode
    var pos_inf = Float32(1.0) / Float32(0.0)
    var q_nan = Float32(0.0) / Float32(0.0)
    var inf_rgb = Vec3(pos_inf, pos_inf, pos_inf)
    var mix_inf = Vec3(pos_inf, Float32(0.5), Float32(0.0))
    var nan_rgb = Vec3(q_nan, Float32(1.0), Float32(0.0))
    for sample in [inf_rgb, mix_inf, nan_rgb]:
        var r_aces = eval_aces_tonemap_cpu(sample)
        var r_kpn = eval_khronos_pbr_neutral_tonemap_cpu(sample)
        var r_agx = eval_agx_tonemap_cpu(sample)
        assert_true(
            isfinite(r_aces.x) and isfinite(r_aces.y) and isfinite(r_aces.z),
            "P1: ACES tonemapper is NaN/Inf-free on +Inf and NaN HDR inputs",
        )
        assert_true(
            isfinite(r_kpn.x) and isfinite(r_kpn.y) and isfinite(r_kpn.z),
            "P1: Khronos PBR Neutral tonemapper is NaN/Inf-free on +Inf and NaN HDR inputs",
        )
        assert_true(
            isfinite(r_agx.x) and isfinite(r_agx.y) and isfinite(r_agx.z),
            "P1: AgX tonemapper is NaN/Inf-free on +Inf and NaN HDR inputs",
        )
        assert_true(
            r_aces.x >= Float32(0.0) and r_aces.x <= Float32(1.0)
            and r_kpn.x >= Float32(0.0) and r_kpn.x <= Float32(1.0),
            "P1: ACES and Khronos PBR Neutral stay bounded in [0, 1]",
        )
    assert_true(_has_float_constant(aaa_display_tonemap_shader(), AAA_HDR_TONEMAP_MAX), "P1: display_tonemap clamps HDR at 65504.0")
    assert_true(_has_float_constant(aaa_display_tonemap_direct_shader(), AAA_HDR_TONEMAP_MAX), "P1: display_tonemap_direct clamps HDR at 65504.0")
    assert_true(_has_float_constant(aaa_display_present_fragment_shader(), AAA_HDR_TONEMAP_MAX), "P1: display_present_fragment clamps HDR at 65504.0")
    var ssr_spv = ssr_trace_shader()
    _assert_valid_spv(ssr_spv, "P1 ssr_trace_shader (octahedral normal decode via emit_oct_decode_normal_spv)")

    # 7. P1: Present pass push[13..15] preservation after Liquid Glass Kawase backdrop
    var p_scr = List[UInt32](length=16, fill=0)
    populate_display_tonemap_push(
        p_scr,
        1280,
        720,
        4096,
        UInt32(0),
        True,
        640,
        360,
        8192,
        Float32(1.1),
        Float32(1.05),
        False,
        Float32(1000.0),
        Float32(203.0),
        AAA_TONEMAP_ACES,
        AAA_COLORBLIND_TRITANOPIA,
        Float32(0.75),
    )
    var saved_p13 = p_scr[13]
    var saved_p14 = p_scr[14]
    var saved_p15 = p_scr[15]
    assert_equal(saved_p13, UInt32(AAA_TONEMAP_ACES), "P1: push[13] encodes ACES tonemap_mode")
    assert_equal(saved_p14, UInt32(AAA_COLORBLIND_TRITANOPIA), "P1: push[14] encodes Tritanopia colorblind_mode")
    assert_true(abs(bitcast[DType.float32](saved_p15) - Float32(0.75)) < Float32(1e-5), "P1: push[15] encodes colorblind_strength=0.75")
    # Simulate Kawase clobbering push_scratch[0..15] and restoring via populate_display_tonemap_push
    for pi in range(16):
        p_scr[pi] = UInt32(0)
    populate_display_tonemap_push(
        p_scr,
        1280,
        720,
        4096,
        UInt32(0),
        True,
        640,
        360,
        8192,
        Float32(1.1),
        Float32(1.05),
        False,
        Float32(1000.0),
        Float32(203.0),
        AAA_TONEMAP_ACES,
        AAA_COLORBLIND_TRITANOPIA,
        Float32(0.75),
    )
    assert_equal(p_scr[13], saved_p13, "P1: restored push[13] preserves tonemap_mode after Liquid Glass Kawase")
    assert_equal(p_scr[14], saved_p14, "P1: restored push[14] preserves colorblind_mode after Liquid Glass Kawase")
    assert_equal(p_scr[15], saved_p15, "P1: restored push[15] preserves colorblind_strength after Liquid Glass Kawase")


def test_task10_v28_aaa_render_vfx_deepening() raises:
    # 1. Lock-free IEEE-754 float atomic add (`OpAtomicCompareExchange`) in ribbon & mesh particle fragment shaders
    var rib_fs = vfx_ribbon_indirect_fragment_shader()
    var mesh_fs = vfx_mesh_particle_indirect_fragment_shader()
    _assert_valid_spv(rib_fs, "v28 vfx_ribbon_indirect_fragment_shader (CAS atomic float add)")
    _assert_valid_spv(mesh_fs, "v28 vfx_mesh_particle_indirect_fragment_shader (CAS atomic float add)")
    assert_true(
        _count_opcode(rib_fs, OP_ATOMIC_COMPARE_EXCHANGE) >= 3,
        "v28: ribbon fragment shader emits >= 3 OpAtomicCompareExchange CAS loops (R,G,B)",
    )
    assert_true(
        _count_opcode(mesh_fs, OP_ATOMIC_COMPARE_EXCHANGE) >= 3,
        "v28: mesh particle fragment shader emits >= 3 OpAtomicCompareExchange CAS loops (R,G,B)",
    )
    assert_true(_count_opcode(rib_fs, OP_LOOP_MERGE) >= 3, "v28: ribbon fragment shader has >= 3 CAS loops")
    assert_true(_count_opcode(mesh_fs, OP_LOOP_MERGE) >= 3, "v28: mesh particle fragment shader has >= 3 CAS loops")
    var rib_hdr_acc = _inspect_binding_access(rib_fs, BIND_AAA_HDR_OUT)
    var mesh_hdr_acc = _inspect_binding_access(mesh_fs, BIND_AAA_HDR_OUT)
    assert_equal(rib_hdr_acc[1], 0, "v28: ribbon fragment shader has ZERO non-atomic OpStore writes to b_hdr")
    assert_equal(mesh_hdr_acc[1], 0, "v28: mesh particle fragment shader has ZERO non-atomic OpStore writes to b_hdr")

    # 2. Cluster-culled decals + emissive/metallic channels + dynamic `log2(max_deriv)` mip LOD in VisBuffer shading
    var dec_list = List[GpuDecalVolume]()
    for di in range(12):
        var cx = Float32(di) * Float32(6.0) - Float32(30.0)
        var d = GpuDecalVolume(center=Vec3(cx, Float32(0.0), Float32(0.0)), half_extents=Vec3(1.5, 0.5, 1.5))
        d.blend_flags = DECAL_BLEND_ALBEDO | DECAL_BLEND_ROUGHNESS | DECAL_BLEND_EMISSIVE | DECAL_BLEND_METALLIC
        dec_list.append(d^)
    var ab0 = dec_list[0].world_aabb()
    assert_true(abs(ab0[0].x - Float32(-31.5)) < Float32(1e-3) and abs(ab0[1].x - Float32(-28.5)) < Float32(1e-3), "v28: GpuDecalVolume.world_aabb recovers exact OBB bounds")
    var dec_tbl = build_decal_cluster_table_from_volumes(dec_list)
    var q_near0 = dec_tbl.query_point_decals(Vec3(-30.0, 0.0, 0.0))
    var q_near11 = dec_tbl.query_point_decals(Vec3(36.0, 0.0, 0.0))
    assert_true(0 in q_near0 and not (11 in q_near0), "v28: DecalClusterTable isolates decal 0 from distant decal 11")
    assert_true(11 in q_near11 and not (0 in q_near11), "v28: DecalClusterTable isolates decal 11 from distant decal 0")
    var gpu_cl_on = dec_tbl.pack_gpu_words(12, True)
    var gpu_cl_fallback = dec_tbl.pack_gpu_words(6, True)
    assert_equal(gpu_cl_on[0], UInt32(1), "v28: pack_gpu_words enables clustered lookup for n_decals > 8")
    assert_equal(gpu_cl_fallback[0], UInt32(0), "v28: pack_gpu_words cleanly falls back to linear for n_decals <= 8")

    var spv_shade_std = aaa_deferred_shade_class_shader(False, AAA_SHADE_CLASS_STANDARD_PBR)
    var spv_shade_rt_all = aaa_deferred_shade_class_shader(True, AAA_SHADE_CLASS_ALL)
    _assert_valid_spv(spv_shade_std, "v28 aaa_deferred_shade(STANDARD_PBR, clustered decals + contact + probes)")
    _assert_valid_spv(spv_shade_rt_all, "v28 aaa_deferred_shade(ALL, RT + 8-light budget + clustered decals + probes)")
    assert_true(_has_float_constant(spv_shade_std, Float32(512.0)), "v28: VisBuffer decal mip LOD emits 512.0 texel footprint scale")
    assert_true(_has_float_constant(spv_shade_std, Float32(9.0)), "v28: VisBuffer decal mip LOD clamps to max mip 9.0")
    assert_true(_count_opcode(spv_shade_std, OP_IMAGE_FETCH) >= 1, "v28: VisBuffer shade wires sota_shadow_contact depth texel fetches")

    # 3. Parallax box-projected local reflection probes (`LocalReflectionProbe`, `parallax_correct_ray_box`)
    var pc_dir = parallax_correct_ray_box(
        Vec3(3.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        Vec3(0.0, 0.0, 0.0),
        Vec3(-5.0, -5.0, -5.0),
        Vec3(5.0, 5.0, 5.0),
    )
    var exp_dir = Vec3(3.0, 5.0, 0.0).normalized()
    assert_true(
        abs(pc_dir.x - exp_dir.x) < Float32(1e-4)
        and abs(pc_dir.y - exp_dir.y) < Float32(1e-4)
        and abs(pc_dir.z - exp_dir.z) < Float32(1e-4),
        "v28: parallax_correct_ray_box projects ceiling hit (3,5,0) accurately from probe center",
    )
    var w_out = eval_local_probe_blend_weight(Vec3(6.0, 0.0, 0.0), Vec3(-5.0, -5.0, -5.0), Vec3(5.0, 5.0, 5.0), Float32(1.0))
    var w_edge = eval_local_probe_blend_weight(Vec3(4.5, 0.0, 0.0), Vec3(-5.0, -5.0, -5.0), Vec3(5.0, 5.0, 5.0), Float32(1.0))
    var w_in = eval_local_probe_blend_weight(Vec3(0.0, 0.0, 0.0), Vec3(-5.0, -5.0, -5.0), Vec3(5.0, 5.0, 5.0), Float32(1.0))
    assert_true(abs(w_out) < Float32(1e-6), "v28: local probe blend weight == 0.0 outside box")
    assert_true(abs(w_edge - Float32(0.5)) < Float32(1e-4), "v28: local probe smoothstep blend weight == 0.5 at mid-fade")
    assert_true(abs(w_in - Float32(1.0)) < Float32(1e-6), "v28: local probe blend weight == 1.0 inside interior")

    var p_list = List[LocalReflectionProbe]()
    p_list.append(LocalReflectionProbe(Vec3(0.0, 0.0, 0.0), Vec3(-5.0, -5.0, -5.0), Vec3(5.0, 5.0, 5.0), Float32(1.0), UInt16(3), Float32(1.0), True))
    var p_cols = List[Vec3]()
    p_cols.append(Vec3(1.0, 0.2, 0.1))
    var sky_rgb = Vec3(0.1, 0.4, 0.9)
    var b_out = blend_local_reflection_probes_cpu(Vec3(8.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), sky_rgb, p_list, p_cols)
    var b_edge = blend_local_reflection_probes_cpu(Vec3(4.5, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), sky_rgb, p_list, p_cols)
    var b_in = blend_local_reflection_probes_cpu(Vec3(0.0, 0.0, 0.0), Vec3(0.0, 1.0, 0.0), sky_rgb, p_list, p_cols)
    assert_true(abs(b_out[1]) < Float32(1e-5) and abs(b_out[0].z - Float32(0.9)) < Float32(1e-4), "v28: outside probe falls back cleanly to global sky IBL")
    assert_true(abs(b_edge[1] - Float32(0.5)) < Float32(1e-4) and abs(b_edge[0].x - Float32(0.55)) < Float32(1e-4), "v28: edge blends 50/50 between global sky IBL and local probe")
    assert_true(abs(b_in[1] - Float32(1.0)) < Float32(1e-4) and abs(b_in[0].x - Float32(1.0)) < Float32(1e-4), "v28: interior uses local probe radiance")
    var packed_p = p_list[0].pack_words()
    assert_equal(len(packed_p), AAA_LOCAL_PROBE_WORDS, "v28: LocalReflectionProbe packs exact 12 words")
    assert_equal(packed_p[11] & UInt32(0xFFFF), UInt32(3), "v28: LocalReflectionProbe encodes env_slot")
    assert_equal(packed_p[11] >> UInt32(16), UInt32(1), "v28: LocalReflectionProbe encodes parallax_correct=True")

    # 4. Dynamic/Configurable Skinning Arena Scaling (262,144 verts / 4,096 bones + overflow telemetry)
    assert_equal(AAA_SKIN_DEFAULT_MAX_VERTS, 262144, "v28: AAA_SKIN_DEFAULT_MAX_VERTS == 262144")
    assert_equal(AAA_SKIN_DEFAULT_MAX_BONES, 4096, "v28: AAA_SKIN_DEFAULT_MAX_BONES == 4096")
    var scaled_layout = SkinningArenaLayout()
    assert_equal(scaled_layout.max_verts, 262144, "v28: SkinningArenaLayout default max_verts == 262144")
    assert_equal(scaled_layout.max_bones, 4096, "v28: SkinningArenaLayout default max_bones == 4096")
    assert_true(scaled_layout.total_words > AAA_SKIN_BUFFER_WORDS, "v28: scaled skinning buffer layout exceeds legacy 98k layout")
    _assert_valid_spv(aaa_dq_skinning_shader(0, 1, scaled_layout), "v28 aaa_dq_skinning_shader (262k/4096 layout)")

    var sk_arena = FlintAaaSkinningArena.scaled()
    assert_equal(sk_arena.max_verts, 262144, "v28: scaled skinning arena holds 262,144 verts")
    assert_equal(sk_arena.max_bones, 4096, "v28: scaled skinning arena holds 4,096 bones")
    var v_big = sk_arena.alloc_vertices(200000)
    var b_big = sk_arena.alloc_bone_palette(3000)
    assert_equal(v_big[1], 200000, "v28: scaled arena allocates 200,000 verts (> old 98,304 cap)")
    assert_equal(b_big, 0, "v28: scaled arena allocates 3,000 bones (> old 2,048 cap)")
    assert_equal(sk_arena.skin_alloc_overflows, 0, "v28: zero overflows while within 262k / 4096 budget")
    var v_over = sk_arena.alloc_vertices(100000)
    var b_over = sk_arena.alloc_bone_palette(2000)
    assert_equal(v_over[1], 0, "v28: vertex overflow refuses allocation cleanly without corruption")
    assert_equal(b_over, -1, "v28: bone overflow refuses allocation cleanly without corruption")
    assert_equal(sk_arena.skin_alloc_overflows, 2, "v28: skin_alloc_overflows telemetry records both overflows")

    # 5. Renderer controls: clustered decals, 16 local probes, 262k skinning, contact shadows, 8-light RT shadow budget & SOTA EV100 exposure
    var ren_v28 = FlintAaaVulkanRenderer()
    assert_true(ren_v28.use_clustered_decals, "v28: use_clustered_decals defaults True")
    ren_v28.set_use_clustered_decals(False)
    assert_false(ren_v28.use_clustered_decals, "v28: set_use_clustered_decals(False) toggles off")
    ren_v28.set_use_clustered_decals(True)
    assert_equal(ren_v28.skin_max_verts, 262144, "v28: renderer defaults skin_max_verts == 262144")
    assert_equal(ren_v28.skin_max_bones, 4096, "v28: renderer defaults skin_max_bones == 4096")
    assert_equal(ren_v28.skin_alloc_overflows, 0, "v28: renderer starts with 0 skin_alloc_overflows")

    for pi in range(AAA_MAX_LOCAL_REFLECTION_PROBES):
        var p_idx = ren_v28.add_local_reflection_probe(
            Vec3(Float32(pi) * Float32(4.0), 1.0, 0.0),
            Vec3(Float32(pi) * Float32(4.0) - 2.0, -1.0, -2.0),
            Vec3(Float32(pi) * Float32(4.0) + 2.0, 3.0, 2.0),
        )
        assert_equal(p_idx, pi, "v28: add_local_reflection_probe accepts up to 16 probes")
    assert_equal(
        ren_v28.add_local_reflection_probe(Vec3(99.0, 0.0, 0.0), Vec3(98.0, -1.0, -1.0), Vec3(100.0, 1.0, 1.0)),
        -1,
        "v28: 17th local reflection probe cleanly rejected at 16-probe cap",
    )
    ren_v28.clear_local_reflection_probes()
    assert_equal(len(ren_v28.local_reflection_probes), 0, "v28: clear_local_reflection_probes clears table")

    ren_v28.set_contact_shadows(True, Float32(0.45), Float32(0.18))
    assert_true(ren_v28.sota_shadow.contact, "v28: set_contact_shadows enables sota_shadow.contact")
    assert_true(abs(ren_v28.sota_shadow.contact_length_m - Float32(0.45)) < Float32(1e-4), "v28: contact_length_m wired")
    assert_true(abs(ren_v28.sota_shadow.contact_thickness_m - Float32(0.18)) < Float32(1e-4), "v28: contact_thickness_m wired")

    assert_equal(AAA_MAX_LOCAL_RT_SHADOW_LIGHTS, 8, "v28: AAA_MAX_LOCAL_RT_SHADOW_LIGHTS == 8")
    assert_equal(ren_v28.effective_local_rt_shadow_budget(), 2, "v28: default local RT shadow budget == 2")
    ren_v28.enable_local_rt_shadows_all = True
    assert_equal(ren_v28.effective_local_rt_shadow_budget(), 8, "v28: enable_local_rt_shadows_all raises budget to 8")
    ren_v28.set_local_rt_shadow_budget(6, enable_all=True)
    assert_equal(ren_v28.effective_local_rt_shadow_budget(), 6, "v28: set_local_rt_shadow_budget configures 6 lights")

    ren_v28.set_sota_auto_exposure(True, key=Float32(0.18), night_comp_ev=Float32(-2.5), purkinje=True)
    assert_true(ren_v28.sota_ae.enable and ren_v28.enable_auto_exposure and ren_v28.sota_ae.purkinje, "v28: set_sota_auto_exposure configures SotaAutoExposure")
    var ae_day = eval_physical_ev100_exposure_cpu(Float32(1.0), ren_v28.sota_ae, snap=True)
    var ae_night = eval_physical_ev100_exposure_cpu(Float32(1e-4), ren_v28.sota_ae, snap=True)
    assert_true(ae_day[0] > ae_night[0], "v28: physical EV100 metered day > night")
    assert_true(ae_night[2] > ae_day[2] and isfinite(ae_night[2]), "v28: physical EV100 exposure multiplier brightens night cleanly without NaN")

    # Optional live Vulkan GPU end-to-end check for v28 clustered decals, local probes, contact shadows & SOTA AE
    var ren_gpu = FlintAaaVulkanRenderer(width=128, height=72, tsr_scale=1.0)
    if ren_gpu.active:
        var box = make_box_mesh(Float32(1.0), Float32(1.0), Float32(1.0))
        var m0 = ren_gpu.add_material(AaaMaterial(base_color=Vec3(0.7, 0.65, 0.6), roughness=Float32(0.25), metallic=Float32(0.2)))
        var me0 = ren_gpu.add_mesh(box, m0, build_lods=False)
        ren_gpu.set_use_clustered_decals(True)
        ren_gpu.set_contact_shadows(True, Float32(0.35), Float32(0.15))
        ren_gpu.enable_local_rt_shadows_all = True
        ren_gpu.set_sota_auto_exposure(True, key=Float32(0.18), night_comp_ev=Float32(-2.5), purkinje=False)
        _ = ren_gpu.add_local_reflection_probe(Vec3(0.0, 0.5, 0.0), Vec3(-4.0, -2.0, -4.0), Vec3(4.0, 4.0, 4.0), Float32(1.0))
        ren_gpu.begin_frame(Vec3(0.0, 1.0, 3.5), Vec3(0.0, 0.0, 0.0))
        ren_gpu.draw_instance(me0.mesh_id, Mat4())
        for di in range(10):
            var dv = GpuDecalVolume(center=Vec3(Float32(di) * Float32(0.4) - Float32(1.8), 0.5, 0.0), half_extents=Vec3(0.4, 0.4, 0.4))
            dv.blend_flags = DECAL_BLEND_ALBEDO | DECAL_BLEND_EMISSIVE | DECAL_BLEND_METALLIC
            ren_gpu.frame_decals.append(dv^)
        for li in range(4):
            ren_gpu.add_cluster_light(AaaClusterLight.point(Vec3(Float32(li) - Float32(1.5), 2.0, 1.5), Vec3(3.0, 2.5, 2.0), Float32(8.0)))
        assert_true(ren_gpu.render_frame(capture_readback=True), "v28 live GPU: clustered decals + local probe + contact shadows + 8-light RT + SOTA AE frame ok")
        assert_equal(ren_gpu.decal_cluster_uploaded_count, 10, "v28 live GPU: uploaded 10-decal cluster table")
        ren_gpu.shutdown()


def test_task11_r10_v33_zero_p0_hardening() raises:
    # 1. `set_local_rt_shadow_budget(0..8)` encoding & direct `enable_local_rt_shadows_all` compatibility
    var ren = FlintAaaVulkanRenderer()
    assert_equal(ren.effective_local_rt_shadow_budget(), 2, "R10: default RT local shadow budget == 2")
    ren.enable_local_rt_shadows_all = True
    assert_equal(ren.effective_local_rt_shadow_budget(), 8, "R10: direct enable_local_rt_shadows_all=True upgrades 2 -> 8")
    ren.set_local_rt_shadow_budget(0, False)
    assert_equal(ren.effective_local_rt_shadow_budget(), 0, "R10: set_local_rt_shadow_budget(0, False) == 0")
    ren.set_local_rt_shadow_budget(0)
    assert_equal(ren.effective_local_rt_shadow_budget(), 0, "R10: set_local_rt_shadow_budget(0) == 0")
    ren.set_local_rt_shadow_budget(1)
    assert_equal(ren.effective_local_rt_shadow_budget(), 1, "R10: set_local_rt_shadow_budget(1) == 1")
    ren.set_local_rt_shadow_budget(2)
    assert_equal(ren.effective_local_rt_shadow_budget(), 2, "R10: set_local_rt_shadow_budget(2) == 2")
    for b in range(3, 9):
        ren.set_local_rt_shadow_budget(b)
        assert_equal(ren.effective_local_rt_shadow_budget(), b, "R10: set_local_rt_shadow_budget(3..8) preserves exact budget")
    ren.set_local_rt_shadow_budget(99)
    assert_equal(ren.effective_local_rt_shadow_budget(), 8, "R10: set_local_rt_shadow_budget clamps upper bound to 8")
    ren.set_local_rt_shadow_budget(-5)
    assert_equal(ren.effective_local_rt_shadow_budget(), 0, "R10: set_local_rt_shadow_budget clamps lower bound to 0")

    # 2. Parallax ray-box: axis-parallel ray on wall must NOT truncate at t=0, plus zero-length & probe-hit fallback
    var bmin = Vec3(-5.0, -5.0, -5.0)
    var bmax = Vec3(5.0, 5.0, 5.0)
    var pc_wall = parallax_correct_ray_box(
        Vec3(5.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        Vec3(0.0, 0.0, 0.0),
        bmin,
        bmax,
    )
    var exp_wall = Vec3(5.0, 5.0, 0.0).normalized()
    assert_true(
        abs(pc_wall.x - exp_wall.x) < Float32(1e-4)
        and abs(pc_wall.y - exp_wall.y) < Float32(1e-4)
        and abs(pc_wall.z - exp_wall.z) < Float32(1e-4),
        "R10: parallax_correct_ray_box does not truncate axis-parallel rays on AABB walls",
    )
    var pc_zero = parallax_correct_ray_box(
        Vec3(0.0, 0.0, 0.0),
        Vec3(0.0, 0.0, 0.0),
        Vec3(0.0, 0.0, 0.0),
        bmin,
        bmax,
    )
    assert_true(
        isfinite(pc_zero.x) and isfinite(pc_zero.y) and isfinite(pc_zero.z),
        "R10: parallax_correct_ray_box is finite on zero-length refl_dir",
    )
    var pc_probe_hit = parallax_correct_ray_box(
        Vec3(0.0, 0.0, 0.0),
        Vec3(0.0, 1.0, 0.0),
        Vec3(0.0, 5.0, 0.0),
        bmin,
        bmax,
    )
    assert_true(
        abs(pc_probe_hit.x) < Float32(1e-4)
        and abs(pc_probe_hit.y - Float32(1.0)) < Float32(1e-4)
        and abs(pc_probe_hit.z) < Float32(1e-4),
        "R10: parallax_correct_ray_box falls back to refl_dir when hit_pt == probe_pos",
    )

    # 3. `eval_physical_ev100_exposure_cpu` NaN / +Inf / -Inf safety across all 4 float inputs
    var ae_cfg = SotaAutoExposure()
    ae_cfg.enable = True
    var pos_inf = Float32(1.0) / Float32(0.0)
    var neg_inf = Float32(-1.0) / Float32(0.0)
    var q_nan = Float32(0.0) / Float32(0.0)
    var bad_vals = List[Float32]()
    bad_vals.append(q_nan)
    bad_vals.append(pos_inf)
    bad_vals.append(neg_inf)
    for bi in range(len(bad_vals)):
        var bv = bad_vals[bi]
        var r0 = eval_physical_ev100_exposure_cpu(bv, ae_cfg, Float32(10.0), Float32(1.0 / 60.0), Float32(0.0), snap=False)
        var r1 = eval_physical_ev100_exposure_cpu(Float32(1.0), ae_cfg, bv, Float32(1.0 / 60.0), Float32(0.0), snap=False)
        var r2 = eval_physical_ev100_exposure_cpu(Float32(1.0), ae_cfg, Float32(10.0), bv, Float32(0.0), snap=False)
        var r3 = eval_physical_ev100_exposure_cpu(Float32(1.0), ae_cfg, Float32(10.0), Float32(1.0 / 60.0), bv, snap=False)
        for res in [r0, r1, r2, r3]:
            assert_true(
                isfinite(res[0]) and isfinite(res[1]) and isfinite(res[2]) and res[2] > Float32(0.0),
                "R10: eval_physical_ev100_exposure_cpu returns finite positive exposure on NaN/Inf inputs",
            )

    # 4. `SkinningArenaLayout` & `FlintAaaSkinningArena` 32-bit/16-bit upper caps
    var cap_layout = SkinningArenaLayout(999_999_999, 999_999)
    assert_equal(cap_layout.max_verts, 33_554_432, "R10: SkinningArenaLayout clamps max_verts to 33_554_432")
    assert_equal(cap_layout.max_bones, 65536, "R10: SkinningArenaLayout clamps max_bones to 65536")
    var cap_arena = FlintAaaSkinningArena(999_999_999, 999_999)
    assert_equal(cap_arena.max_verts, 33_554_432, "R10: FlintAaaSkinningArena clamps max_verts to 33_554_432")
    assert_equal(cap_arena.max_bones, 65536, "R10: FlintAaaSkinningArena clamps max_bones to 65536")
    cap_arena.configure_capacity(500_000_000, 100_000)
    assert_equal(cap_arena.max_verts, 33_554_432, "R10: configure_capacity clamps max_verts to 33_554_432")
    assert_equal(cap_arena.max_bones, 65536, "R10: configure_capacity clamps max_bones to 65536")

    # 5. Clustered decal table grid bounds & `AAA_DECAL_CLUSTER_IDS_BASE` alignment + shader SPIR-V checks
    var small_tbl = DecalClusterTable(4, 4, 4, 8)
    var small_packed = small_tbl.pack_gpu_words(12, True)
    assert_equal(len(small_packed), AAA_DECAL_CLUSTER_TOTAL_WORDS, "R10: small DecalClusterTable packs aligned AAA_DECAL_CLUSTER_TOTAL_WORDS")
    assert_equal(small_packed[0], UInt32(1), "R10: small DecalClusterTable within AAA_TOTAL_CLUSTERS enabled")
    var huge_tbl = DecalClusterTable(32, 16, 16, 16)
    var huge_packed = huge_tbl.pack_gpu_words(12, True)
    assert_equal(huge_packed[0], UInt32(0), "R10: oversized DecalClusterTable cleanly disables clustered lookup")
    var over_per_tbl = DecalClusterTable(4, 4, 4, 32)
    var over_per_packed = over_per_tbl.pack_gpu_words(12, True)
    assert_equal(over_per_packed[0], UInt32(0), "R10: DecalClusterTable with max_per_cluster > 16 cleanly disables clustered lookup")

    var spv_mesh_fs = vfx_mesh_particle_indirect_fragment_shader()
    _assert_valid_spv(spv_mesh_fs, "R10 vfx_mesh_particle_indirect_fragment_shader (zero-fade early-out)")
    assert_true(_has_float_constant(spv_mesh_fs, Float32(1e-4)), "R10: mesh particle fragment shader emits 1e-4 fade early-out")

    var spv_rt_all = aaa_deferred_shade_class_shader(True, AAA_SHADE_CLASS_ALL)
    _assert_valid_spv(spv_rt_all, "R10 aaa_deferred_shade(ALL, RT, contact gate, ortho guard, d_cell clamp, budget+1, parallax)")
    assert_true(_has_float_constant(spv_rt_all, Float32(1e30)), "R10: parallax GPU shader emits 1e30 axis-parallel sentinel")

    # 6. `_copy_settings_from` preserves v28 state & clears `sota_ae` pipeline handles + `create_pipelines` idempotency
    ren.set_use_clustered_decals(False)
    ren.set_contact_shadows(True, Float32(0.42), Float32(0.19))
    ren.set_local_rt_shadow_budget(5, enable_all=True)
    ren.set_sota_auto_exposure(True, key=Float32(0.22), night_comp_ev=Float32(-3.0), purkinje=True)
    if ren.active and ren.vk.device != 0:
        assert_true(ren.sota_ae.create_pipelines(ren.vk, ren.pipe_layout), "R10 live GPU: SotaAutoExposure.create_pipelines ok")
        var h0 = ren.sota_ae.pipe_hist
        var a0 = ren.sota_ae.pipe_adapt
        var p0 = ren.sota_ae.pipe_purkinje
        assert_true(h0 != 0 and a0 != 0 and p0 != 0, "R10 live GPU: SotaAutoExposure created non-zero pipelines")
        assert_true(ren.sota_ae.create_pipelines(ren.vk, ren.pipe_layout), "R10 live GPU: second create_pipelines call ok")
        assert_equal(ren.sota_ae.pipe_hist, h0, "R10 live GPU: create_pipelines does not leak pipe_hist")
        assert_equal(ren.sota_ae.pipe_adapt, a0, "R10 live GPU: create_pipelines does not leak pipe_adapt")
        assert_equal(ren.sota_ae.pipe_purkinje, p0, "R10 live GPU: create_pipelines does not leak pipe_purkinje")
    else:
        ren.sota_ae.pipe_hist = 111
        ren.sota_ae.pipe_adapt = 222
        ren.sota_ae.pipe_purkinje = 333
    ren.sota_ae.snap_next = False
    _ = ren.add_local_reflection_probe(Vec3(1.0, 2.0, 3.0), Vec3(-4.0, -4.0, -4.0), Vec3(4.0, 4.0, 4.0))
    var ren_copy = FlintAaaVulkanRenderer(width=64, height=36, tsr_scale=1.0)
    ren_copy._copy_settings_from(ren)
    if not ren.active:
        ren.sota_ae.pipe_hist = 0
        ren.sota_ae.pipe_adapt = 0
        ren.sota_ae.pipe_purkinje = 0
    assert_false(ren_copy.use_clustered_decals, "R10: _copy_settings_from preserves use_clustered_decals")
    assert_equal(len(ren_copy.local_reflection_probes), 1, "R10: _copy_settings_from preserves local_reflection_probes")
    assert_equal(ren_copy.effective_local_rt_shadow_budget(), 5, "R10: _copy_settings_from preserves local RT shadow budget")
    assert_true(ren_copy.sota_shadow.contact, "R10: _copy_settings_from preserves sota_shadow.contact")
    assert_true(abs(ren_copy.sota_shadow.contact_length_m - Float32(0.42)) < Float32(1e-4), "R10: _copy_settings_from preserves contact_length_m")
    assert_true(ren_copy.sota_ae.enable and ren_copy.sota_ae.purkinje and ren_copy.sota_ae.snap_next, "R10: _copy_settings_from preserves sota_ae & resets snap_next")
    assert_equal(ren_copy.sota_ae.pipe_hist, 0, "R10: _copy_settings_from clears sota_ae.pipe_hist")
    assert_equal(ren_copy.sota_ae.pipe_adapt, 0, "R10: _copy_settings_from clears sota_ae.pipe_adapt")
    assert_equal(ren_copy.sota_ae.pipe_purkinje, 0, "R10: _copy_settings_from clears sota_ae.pipe_purkinje")
    ren_copy.shutdown()
    ren.shutdown()

    # 7. Optional live GPU check: `configure_skinning_arena` resizes safely when idle & refuses when cursors > 0
    var ren_sk = FlintAaaVulkanRenderer(width=96, height=54, tsr_scale=1.0, skin_max_verts=4096, skin_max_bones=256)
    if ren_sk.active:
        assert_equal(ren_sk.skin_max_verts, 4096, "R10 live GPU: custom constructor skin_max_verts honored")
        assert_equal(ren_sk.skin_max_bones, 256, "R10 live GPU: custom constructor skin_max_bones honored")
        var old_skin_bytes = ren_sk.buf_skinning.size
        ren_sk.configure_skinning_arena(8192, 512)
        assert_equal(ren_sk.skin_max_verts, 8192, "R10 live GPU: empty configure_skinning_arena resizes max_verts")
        assert_equal(ren_sk.skin_max_bones, 512, "R10 live GPU: empty configure_skinning_arena resizes max_bones")
        assert_true(
            ren_sk.buf_skinning.size >= ren_sk.skin_layout.total_words * 4 and ren_sk.buf_skinning.size > old_skin_bytes,
            "R10 live GPU: buf_skinning recreated to cover new layout size",
        )
        assert_equal(ren_sk.pipe_dq_skinning, 0, "R10 live GPU: pipe_dq_skinning invalidated after resize")
        ren_sk.begin_frame(Vec3(0.0, 1.0, 3.0), Vec3(0.0, 0.0, 0.0))
        assert_true(ren_sk.render_frame(capture_readback=True), "R10 live GPU: frame renders cleanly after configure_skinning_arena")
        ren_sk.skin_arena.vertex_cursor = 128
        ren_sk.configure_skinning_arena(16384, 1024)
        assert_equal(ren_sk.skin_max_verts, 8192, "R10 live GPU: configure_skinning_arena refuses resize while vertex_cursor > 0")
        assert_equal(ren_sk.skin_max_bones, 512, "R10 live GPU: configure_skinning_arena refuses bone resize while vertex_cursor > 0")
        ren_sk.shutdown()


def _make_cas_test_spv(equal_sem: UInt32, unequal_sem: UInt32, use_function_ptr: Bool = False, truncate_wc: Bool = False) -> List[UInt32]:
    """Builds a minimal compute SPIR-V module exercising `OpAtomicCompareExchange` for validator tests."""
    var m = SpirvModule(1, 1, 0)
    var buf = m.buffer(0)
    var zero = m.uint(0)
    var val = m.uint(42)
    var cmp = m.uint(7)
    var scope = m.uint(1)
    var eq_c = m.uint(equal_sem)
    var neq_c = m.uint(unequal_sem)
    var ptr: UInt32
    if use_function_ptr:
        ptr = m.uvar(zero)
    else:
        ptr = m.fresh()
        m.code.append((UInt32(6) << 16) | OP_ACCESS_CHAIN)
        m.code.append(m.pointer_buffer_uint)
        m.code.append(ptr)
        m.code.append(buf)
        m.code.append(zero)
        m.code.append(zero)
    var cas_res = m.fresh()
    if truncate_wc:
        m.code.append((UInt32(8) << 16) | OP_ATOMIC_COMPARE_EXCHANGE)
        m.code.append(m.type_uint)
        m.code.append(cas_res)
        m.code.append(ptr)
        m.code.append(scope)
        m.code.append(eq_c)
        m.code.append(neq_c)
        m.code.append(val)
    else:
        m.code.append((UInt32(9) << 16) | OP_ATOMIC_COMPARE_EXCHANGE)
        m.code.append(m.type_uint)
        m.code.append(cas_res)
        m.code.append(ptr)
        m.code.append(scope)
        m.code.append(eq_c)
        m.code.append(neq_c)
        m.code.append(val)
        m.code.append(cmp)
    m.store_word(buf, zero, cas_res)
    return m.finish()


def test_task12_v34_s2_topk_rt_decal_lod_cas_and_gpu_mip_demotion() raises:
    # 1. Top-K (`K = 3..8`) brightest hero-light selection CPU parity & SPIR-V validation
    var weights = List[Float32]()
    weights.append(Float32(0.05))
    weights.append(Float32(0.10))
    weights.append(Float32(0.08))
    weights.append(Float32(0.02))
    weights.append(Float32(4.50))  # idx 4 (bright hero)
    weights.append(Float32(0.12))
    weights.append(Float32(9.20))  # idx 6 (brightest hero)
    weights.append(Float32(3.10))  # idx 7 (bright hero)
    weights.append(Float32(6.00))  # idx 8 (2nd brightest hero)
    var top3 = select_topk_hero_light_indices(weights, 3)
    assert_equal(len(top3), 3, "v34-s2: Top-3 selection returns exactly 3 hero light indices")
    var has4 = False
    var has6 = False
    var has8 = False
    for i in range(len(top3)):
        if top3[i] == 4:
            has4 = True
        elif top3[i] == 6:
            has6 = True
        elif top3[i] == 8:
            has8 = True
    assert_true(has4 and has6 and has8, "v34-s2: Top-3 selects brightest hero lights (4, 6, 8) instead of first 3")

    # 2. Top-K RT shadow + Decal ortho/grazing mip LOD SPIR-V validation
    var spv_rt_all = aaa_deferred_shade_class_shader(True, AAA_SHADE_CLASS_ALL)
    _assert_valid_spv(spv_rt_all, "v34-s2 aaa_deferred_shade(ALL, RT Top-K + ortho/grazing decal LOD)")
    var spv_rt_std = aaa_deferred_shade_class_shader(True, AAA_SHADE_CLASS_STANDARD_PBR)
    _assert_valid_spv(spv_rt_std, "v34-s2 aaa_deferred_shade(STANDARD_PBR, RT Top-K + ortho/grazing decal LOD)")
    var spv_no_rt = aaa_deferred_shade_class_shader(False, AAA_SHADE_CLASS_ALL)
    _assert_valid_spv(spv_no_rt, "v34-s2 aaa_deferred_shade(ALL, non-RT + ortho/grazing decal LOD)")

    # 3. Explicit `OP_ATOMIC_COMPARE_EXCHANGE` validator checks
    var spv_cas_ok = _make_cas_test_spv(UInt32(0x0), UInt32(0x0))
    _assert_valid_spv(spv_cas_ok, "v34-s2 OpAtomicCompareExchange valid Relaxed/Relaxed")
    var spv_cas_ok2 = _make_cas_test_spv(UInt32(0x8), UInt32(0x2))
    _assert_valid_spv(spv_cas_ok2, "v34-s2 OpAtomicCompareExchange valid AcquireRelease/Acquire")

    var rep_rel = validate_spirv_module(_make_cas_test_spv(UInt32(0x4), UInt32(0x4)))
    assert_false(rep_rel.valid, "v34-s2: OpAtomicCompareExchange must reject Unequal=Release (0x4)")
    var rep_acqrel = validate_spirv_module(_make_cas_test_spv(UInt32(0x8), UInt32(0x8)))
    assert_false(rep_acqrel.valid, "v34-s2: OpAtomicCompareExchange must reject Unequal=AcquireRelease (0x8)")
    var rep_seq = validate_spirv_module(_make_cas_test_spv(UInt32(0x0), UInt32(0x10)))
    assert_false(rep_seq.valid, "v34-s2: OpAtomicCompareExchange must reject Unequal=0x10")
    var rep_fnptr = validate_spirv_module(_make_cas_test_spv(UInt32(0x0), UInt32(0x0), use_function_ptr=True))
    assert_false(rep_fnptr.valid, "v34-s2: OpAtomicCompareExchange must reject Function storage-class pointer")
    var rep_wc = validate_spirv_module(_make_cas_test_spv(UInt32(0x0), UInt32(0x0), truncate_wc=True))
    assert_false(rep_wc.valid, "v34-s2: OpAtomicCompareExchange must reject word count != 9")

    # 4. Live Vulkan GPU: `apply_vram_mip_demotion`, `drain_asset_vram_mip_releases`, Top-K RT & ortho decal frame
    var ren_dry = FlintAaaVulkanRenderer()
    assert_false(ren_dry.apply_vram_mip_demotion(0, 2, 4096), "v34-s2: inactive renderer safely refuses apply_vram_mip_demotion")

    var ren_gpu = FlintAaaVulkanRenderer(width=96, height=54, tsr_scale=1.0)
    if ren_gpu.active:
        var b_slot = ren_gpu.allocate_bindless_texture_slot(64, 64, 6, FORMAT_BC7_SRGB)
        assert_true(b_slot >= 0, "v34-s2 live GPU: allocate_bindless_texture_slot succeeded")
        var mip0_bytes = List[UInt8](length=4096, fill=UInt8(0xAA))
        var up_sz = ren_gpu.upload_bindless_mip_staged(b_slot, 0, 64, 64, Int(mip0_bytes.unsafe_ptr()), len(mip0_bytes))
        assert_true(up_sz > 0, "v34-s2 live GPU: upload_bindless_mip_staged mip 0 ok")
        var orig_view = ren_gpu.bindless_images[b_slot].view
        assert_true(orig_view != 0, "v34-s2 live GPU: initial VkImageView non-zero")

        assert_true(ren_gpu.apply_vram_mip_demotion(b_slot, 2, 8192), "v34-s2 live GPU: apply_vram_mip_demotion ok")
        assert_equal(ren_gpu.bindless_min_lod_overrides[b_slot], 2, "v34-s2 live GPU: bindless_min_lod_overrides recorded == 2")
        assert_equal(ren_gpu.bindless_resident_min_mip[b_slot], 2, "v34-s2 live GPU: bindless_resident_min_mip updated == 2")
        assert_equal(ren_gpu.vram_mip_demotions_applied, 1, "v34-s2 live GPU: vram_mip_demotions_applied == 1")
        assert_equal(ren_gpu.vram_mip_bytes_reclaimed, 8192, "v34-s2 live GPU: vram_mip_bytes_reclaimed == 8192")
        var demoted_view = ren_gpu.bindless_images[b_slot].view
        assert_true(
            demoted_view != 0 and demoted_view != orig_view,
            "v34-s2 live GPU: apply_vram_mip_demotion created a fresh mip-clamped VkImageView",
        )

        # Render live frame with Top-K (budget=4 over 8 lights) + orthographic decal + demoted bindless texture
        var box = make_box_mesh(Float32(1.0), Float32(1.0), Float32(1.0))
        var mat = AaaMaterial(base_color=Vec3(0.8, 0.8, 0.8), roughness=Float32(0.35), metallic=Float32(0.1))
        mat.albedo_tex = b_slot
        var m0 = ren_gpu.add_material(mat)
        var me0 = ren_gpu.add_mesh(box, m0, build_lods=False)
        ren_gpu.set_local_rt_shadow_budget(4, enable_all=True)
        ren_gpu.ortho_height = Float32(5.0)
        ren_gpu.begin_frame(Vec3(0.0, 1.0, 4.0), Vec3(0.0, 0.0, 0.0))
        ren_gpu.draw_instance(me0.mesh_id, Mat4())
        var dv = GpuDecalVolume(center=Vec3(0.0, 0.5, 0.0), half_extents=Vec3(0.5, 0.5, 0.5))
        dv.blend_flags = DECAL_BLEND_ALBEDO
        ren_gpu.frame_decals.append(dv^)
        for li in range(8):
            var rad_scale = Float32(0.2) if li < 4 else Float32(6.0)
            ren_gpu.add_cluster_light(
                AaaClusterLight.point(
                    Vec3(Float32(li - 4) * Float32(0.5), 2.0, 1.5),
                    Vec3(rad_scale, rad_scale, rad_scale),
                    Float32(10.0),
                )
            )
        assert_true(ren_gpu.render_frame(capture_readback=True), "v34-s2 live GPU: Top-K RT + ortho decal + demoted bindless frame ok")

        # Drain batch + re-promote mip 0 restores full-range view
        var batch = List[Tuple[Int, Int, Int]]()
        batch.append((b_slot, 3, 2048))
        var n_drained = ren_gpu.drain_asset_vram_mip_releases(batch)
        assert_equal(n_drained, 1, "v34-s2 live GPU: drain_asset_vram_mip_releases applied 1")
        assert_equal(len(batch), 0, "v34-s2 live GPU: drain_asset_vram_mip_releases emptied input list")
        assert_equal(ren_gpu.bindless_min_lod_overrides[b_slot], 3)
        assert_equal(ren_gpu.vram_mip_demotions_applied, 2)
        assert_equal(ren_gpu.vram_mip_bytes_reclaimed, 10240)

        assert_true(
            ren_gpu.upload_bindless_mip_staged(b_slot, 0, 64, 64, Int(mip0_bytes.unsafe_ptr()), len(mip0_bytes)) > 0,
            "v34-s2 live GPU: re-promoting mip 0 after demotion ok",
        )
        assert_equal(ren_gpu.bindless_min_lod_overrides[b_slot], 0, "v34-s2 live GPU: re-promoting mip 0 clears min_lod override")
        ren_gpu.shutdown()


def main() raises:
    print("Running Sprint v22/v23 Stream A (`v22-A` + `v23-A`) Regression Suite...")
    test_task1_004_ir_consolidation_and_surface_shader_gates()
    print("  [PASS] (1) #004 Shared ir_only=True material-bake harness & 4x SurfaceShader.compile_spirv* SPIR-V gates")
    test_task2_007_tsr4_fxaa_ml_non_racing_b_post_and_ml_vel()
    print("  [PASS] (2) #007 TSR4/FXAA/ML non-racing b_post normal staging & ML (vel_u, vel_v) writeback")
    test_task3_006_local_light_vsm_region_id_when_skipped()
    print("  [PASS] (3) #006 Local light vsm_region_id = -1 when raster local shadows skipped")
    test_task4_015_foliage_material_id_cel_and_impostor_mip_lod()
    print("  [PASS] (4) #015 Foliage material_id push[12] cel scan & 3x impostor cell-clamped mip LOD")
    test_task5_080_visbuffer_iridescence_height_sampling()
    print("  [PASS] (5) #080 VisBuffer spatially varying thin-film iridescence height_slot sampling")
    test_task6_live_vulkan_gpu_end_to_end()
    print("  [PASS] (6) Live Vulkan GPU end-to-end verification (#004/#006/#007/#015)")
    test_task7_v23a_rcas_foliage_pbr_and_botany_regressions()
    print("  [PASS] (7) v23-A #007/#015/#079/#080 post-resolve RCAS, early_depth=False, non-double-weathered PBR, shrub/trunk+leaf impostors")
    test_task8_v6_pod2_render_vfx_and_colorblind()
    print("  [PASS] (8) v6 Pod2/Pod4 MoltenVK portability, secondary CBs, parallel PSO prewarm, deferred blend retirement, persistent ribbon/mesh VFX, hot-reload, ACES/Neutral & colorblind daltonization")
    test_task9_v25_pod2_p0_p1_hardening()
    print("  [PASS] (9) v25 Pod2 P0/P1 hardening: non-overlapping ribbon layout, MoltenVK 1.2 KHR/PortabilitySubset, InheritanceRenderingInfo 56B, single-drain RetiredBlendImage, persistent mesh survival, +Inf NaN-free tonemappers, SSR oct decode & push[13..15] preservation")
    test_task10_v28_aaa_render_vfx_deepening()
    print("  [PASS] (10) v28 AAA Render & VFX deepening: CAS atomic float-add ribbons/mesh particles, cluster-culled decals + emissive/metallic + dynamic mip LOD, parallax box-projected local probes, 262k/4096 skinning arena + overflow telemetry, contact shadows, 8-light RT budget & SOTA EV100 exposure")
    test_task11_r10_v33_zero_p0_hardening()
    print("  [PASS] (11) R10 v33 zero-P0 hardening: configure_skinning_arena GPU sync/refusal, device-loss v28 preservation, d_cell clamp & table consistency, budget(0..8) encoding, contact RT/ortho/tan guard, parallax wall/zero fallback, EV100 NaN/Inf guard, skinning 32b/16b caps & zero-fade early-out")
    test_task12_v34_s2_topk_rt_decal_lod_cas_and_gpu_mip_demotion()
    print("  [PASS] (12) v34-s2: Top-K brightest hero-light RT shadow selection (3..8), decal ortho/grazing mip LOD, explicit OpAtomicCompareExchange SPIR-V validation & live GPU apply_vram_mip_demotion")
    print("ALL Sprint v22-A + v23-A + v6 Pod2/Pod4 + v25 Pod2 P0/P1 + v28 AAA Render/VFX + R10 v33 + v34-s2 tests PASSED!")
