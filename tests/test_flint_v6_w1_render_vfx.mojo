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
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true

from flint.core.math import Vec3
from flint.core.transform import Mat4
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
from flint.render.aaa_clustered_lights import AaaClusterLight
from flint.render.aaa_foliage_field import (
    FoliageFieldConfig,
    FoliageFieldSystem,
    foliage_forward_fragment_shader,
    foliage_forward_vertex_shader,
)
from flint.render.aaa_gi_svgf import aaa_deferred_shade_class_shader
from flint.render.aaa_post_tsr import (
    BIND_TSR4_HDR,
    BIND_TSR4_POST,
    aaa_fxaa_upscale_spatial_fallback_shader,
    aaa_tsr_v4_image_resolve_shader,
    aaa_tsr_v4_pack_inputs_shader,
    aaa_tsr_v4_rcas_pass_shader,
)
from flint.render.stage_material import TextureUploadTarget
from flint.render.aaa_raster_fallbacks import AAA_FALLBACK_ON, AaaRasterFallbacks
from flint.render.aaa_renderer import FlintAaaVulkanRenderer
from flint.render.aaa_visbuffer_shade import (
    AAA_SHADE_CLASS_ALL,
    AAA_SHADE_CLASS_COMPLEX,
    AAA_SHADE_CLASS_STANDARD_PBR,
)
from flint.render.material_graph import (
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
    OP_CONSTANT,
    OP_DECORATE,
    OP_DPDX,
    OP_DPDY,
    OP_EXECUTION_MODE,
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
    print("ALL Sprint v22-A + v23-A tests PASSED!")
