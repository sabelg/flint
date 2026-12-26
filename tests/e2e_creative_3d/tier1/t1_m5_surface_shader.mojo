# PHASES: m5
"""Tier 1 Feature Coverage: Area A6 — SurfaceShader, shader_dsl Math Library & Live VisBuffer Hot-Swap (F21, F22)."""

from e2e_creative_3d.common.creative_test_utils import (
    CreativeSuiteRunner,
    assert_equal,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
from flint.platform.os import env_flag
from flint.render.aaa_visbuffer import AAA_MAX_BINDLESS
from flint.render.material_graph import (
    BIND_AAA_BINDLESS_TEX,
    BIND_AAA_MATERIALS,
    MATERIAL_ASSET_WORDS,
    SurfaceMaterialInputs,
    SurfaceMaterialNode,
    SurfaceMaterialOutputs,
    compile_surface_material_shader,
)
from flint.render.render_world import ScalableRenderer
from flint.render.shader_dsl import (
    BindlessTex2D,
    BufferRef,
    GpuF32,
    GpuVec3,
    MODEL_GL_COMPUTE,
    ShaderDsl,
    clamp_f,
    cosine_palette,
    fbm,
    fresnel,
    noise3d,
    sin_f,
    smoothstep,
    triplanar,
    voronoi,
)
from flint.render.spirv_validate import validate_spirv_module
from flint.render.surface_shader import (
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)
from flint.sketch import STAGE_MAT_SURFACE_SHADER, Stage3D, StageMaterial


def _make_sphere(r: Float32 = 1.0) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(), Vec3(r, r, r), rings=20, segments=32)
    return mb^.finish()


def _make_floor() -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(), Vec3(3.0, 0.2, 3.0), bevel=0.04)
    return mb^.finish()


struct _LocalPosNode(SurfaceMaterialNode):
    def __init__(out self):
        pass

    def evaluate_surface(
        self,
        mut dsl: ShaderDsl,
        inputs: SurfaceMaterialInputs,
        b_mats: BufferRef[MATERIAL_ASSET_WORDS],
        bindless: BindlessTex2D,
    ) -> SurfaceMaterialOutputs:
        var lp = inputs.local_pos
        var col = dsl.vec3(
            clamp_f(lp.x() * Float32(0.5) + Float32(0.5), 0.0, 1.0),
            clamp_f(lp.y() * Float32(0.5) + Float32(0.5), 0.0, 1.0),
            clamp_f(lp.z() * Float32(0.5) + Float32(0.5), 0.0, 1.0),
        )
        return SurfaceMaterialOutputs(
            col,
            dsl.vec3_const(0.0, 0.0, 1.0),
            dsl.f32(0.45),
            dsl.f32(0.0),
            dsl.vec3_const(0.0, 0.0, 0.0),
            dsl.f32(1.0),
            dsl.f32(0.0),
            dsl.f32(0.2),
            dsl.vec3_const(0.0, 0.0, 0.0),
        )


def _eval_warm_shader(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var p = inp.world_pos * Float32(1.4) + inp.local_pos * Float32(0.5)
    var n_val = fbm(p + dsl.vec3_const(0.0, 0.0, 0.0), octaves=4)
    var v_val = voronoi(inp.uv * Float32(4.0))
    var t = smoothstep(dsl.f32(0.15), dsl.f32(0.85), n_val * Float32(0.6) + v_val * Float32(0.4) + sin_f(inp.time) * Float32(0.1))
    var pal = cosine_palette(
        t,
        dsl.vec3_const(0.55, 0.45, 0.35),
        dsl.vec3_const(0.45, 0.35, 0.25),
        dsl.vec3_const(1.0, 0.8, 0.5),
        dsl.vec3_const(0.0, 0.15, 0.35),
    )
    var rim = fresnel(inp.normal, inp.view_dir, power=3.0)
    var col = pal + dsl.vec3_const(1.0, 0.55, 0.18) * (rim * Float32(0.45))
    return SurfaceShaderOutputs(base_color=col, roughness=dsl.f32(0.28), metallic=dsl.f32(0.15))


def _eval_cool_shader(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var n_val = noise3d(inp.local_pos * Float32(3.5) + dsl.vec3(inp.time, dsl.f32(0.0), inp.time))
    var cell = voronoi(inp.uv * Float32(8.0) + dsl.vec2(inp.time * Float32(0.4), dsl.f32(0.0)))
    var rim = fresnel(inp.normal, inp.view_dir, power=2.5)
    var band = smoothstep(dsl.f32(0.2), dsl.f32(0.8), cell + n_val * Float32(0.25))
    var col = dsl.vec3(
        Float32(0.08) + rim * Float32(0.35),
        Float32(0.35) + band * Float32(0.55),
        Float32(0.85) + rim * Float32(0.4),
    )
    return SurfaceShaderOutputs(
        base_color=col,
        roughness=dsl.f32(0.18),
        metallic=dsl.f32(0.75),
        emissive=col * (rim * Float32(1.2)),
    )


def _eval_time_wave_shader(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var wave = sin_f(inp.world_pos.x() * Float32(2.0) + inp.time * Float32(6.0)) * Float32(0.5) + Float32(0.5)
    var col = cosine_palette(
        wave,
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(1.0, 1.0, 1.0),
        dsl.vec3_const(0.0, 0.33, 0.67),
    )
    return SurfaceShaderOutputs(base_color=col, roughness=dsl.f32(0.35), emissive=col * Float32(0.8))


def _case_shader_dsl_math_library_spirv_valid() raises:
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=8, enable_bindless=True)
    var b_out = dsl.buffer[1](0)
    var bindless = dsl.bindless_tex2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var gx = dsl.global_id_x()
    var gy = dsl.global_id_y()
    var t = dsl.push_f32(0)

    var uv = dsl.vec2(gx.to_f32() * Float32(0.01), gy.to_f32() * Float32(0.01))
    var p3 = dsl.vec3(uv.x(), uv.y(), t)
    var nrm = dsl.vec3_const(0.0, 1.0, 0.0)
    var view = dsl.vec3_const(0.0, 0.707, 0.707)

    var s_n3 = noise3d(p3)
    var s_fbm = fbm(p3, octaves=3)
    var s_vor = voronoi(uv)
    var s_fre = fresnel(nrm, view, power=3.0)
    var s_sm = smoothstep(dsl.f32(0.1), dsl.f32(0.9), s_n3 * Float32(0.5) + s_fbm * Float32(0.5))
    var pal = cosine_palette(
        s_sm + s_vor * Float32(0.2),
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(1.0, 1.0, 1.0),
        dsl.vec3_const(0.0, 0.33, 0.67),
    )
    var tri = triplanar(bindless, dsl.u32(0), p3, nrm, scale=1.0)
    var final_val = (pal.x() + tri.y() + s_fre) * Float32(0.25)
    b_out.store_f32(gx, final_val)

    var spv = dsl.finish()
    var rep = validate_spirv_module(spv)
    assert_true(rep.valid, "shader_dsl math library SPIR-V invalid: " + (rep.errors[0] if len(rep.errors) > 0 else String("unknown")))
    assert_true(rep.instruction_count > 50, "expected non-trivial instruction count")


def _case_surface_shader_all_inputs_compile_spirv() raises:
    var shader = SurfaceShader("warm_marble", _eval_warm_shader)
    var spv = shader.compile_spirv()
    var rep = validate_spirv_module(spv)
    assert_true(rep.valid, "SurfaceShader SPIR-V invalid: " + (rep.errors[0] if len(rep.errors) > 0 else String("unknown")))
    assert_true(rep.instruction_count > 50, "SurfaceShader SPIR-V instruction_count too small")


def _case_surface_material_inputs_local_pos() raises:
    var spv = compile_surface_material_shader(_LocalPosNode())
    var rep = validate_spirv_module(spv)
    assert_true(rep.valid, "SurfaceMaterialInputs.local_pos SPIR-V invalid")


def _case_stage3d_surface_shader_renders_non_blank(tmp_dir: String) raises:
    var stage = Stage3D("SurfaceShader Render", width=240, height=135, mood="overcast_studio", headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU=1 expects Vulkan")

    var sh_warm = SurfaceShader("warm_marble", _eval_warm_shader)
    var mat_sh = StageMaterial.surface_shader(sh_warm)
    assert_equal(mat_sh.kind, STAGE_MAT_SURFACE_SHADER)

    _ = stage.add(_make_floor(), StageMaterial.pbr(Vec3(0.35, 0.35, 0.38), roughness=0.8), pos=Vec3(0.0, -1.2, 0.0))
    _ = stage.add(_make_sphere(1.0), mat_sh, pos=Vec3(0.0, 0.2, 0.0))
    stage.set_camera(Vec3(0.0, 0.6, 3.2), Vec3(0.0, 0.1, 0.0))

    var out_png = tmp_dir + "/m5_surf_a.png"
    assert_true(stage.capture_shot(out_png), "capture_shot failed for SurfaceShader")
    stage.app.shutdown()
    _ = assert_png_valid_and_non_blank(out_png, 240, 135, 16)


def _case_surface_shader_live_hotswap_changes_render(tmp_dir: String) raises:
    var stage = Stage3D("SurfaceShader HotSwap", width=240, height=135, mood="overcast_studio", headless=True)
    var sh_warm = SurfaceShader("swap_target", _eval_warm_shader)
    var mat_sh = StageMaterial.surface_shader(sh_warm)
    var reg_id = stage.register_material(mat_sh)
    var target_id = mat_sh.shader_id if mat_sh.shader_id >= 0 else reg_id

    _ = stage.add(_make_sphere(1.05), mat_sh, pos=Vec3(0.0, 0.0, 0.0))
    stage.set_camera(Vec3(0.0, 0.3, 2.8), Vec3(0.0, 0.0, 0.0))

    var shot_a = tmp_dir + "/m5_hotswap_a.png"
    assert_true(stage.capture_shot(shot_a), "capture_shot before hotswap failed")

    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU=1 expects Vulkan")
    var rend_opt = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    assert_true(Bool(rend_opt), "ScalableRenderer missing")
    var sh_cool = SurfaceShader("swap_target", _eval_cool_shader)
    var swapped = rend_opt.value()[unsafe_offset=0].hotswap_surface_shader(target_id, sh_cool)
    if stage.uses_vulkan():
        assert_true(swapped, "hotswap_surface_shader returned False on Vulkan")

    var shot_b = tmp_dir + "/m5_hotswap_b.png"
    assert_true(stage.capture_shot(shot_b), "capture_shot after hotswap failed")
    stage.app.shutdown()

    _ = assert_png_valid_and_non_blank(shot_a, 240, 135, 16)
    _ = assert_png_valid_and_non_blank(shot_b, 240, 135, 16)
    if stage.uses_vulkan() or swapped:
        assert_pngs_differ(shot_a, shot_b, min_diff_frac=0.05, msg="live SurfaceShader hot-swap must visibly change render")


def _case_surface_shader_time_animation_progression(tmp_dir: String) raises:
    var stage = Stage3D("SurfaceShader Time", width=240, height=135, mood="overcast_studio", headless=True)
    var sh_anim = SurfaceShader("time_wave", _eval_time_wave_shader)
    _ = stage.add(_make_sphere(1.1), StageMaterial.surface_shader(sh_anim), pos=Vec3(0.0, 0.0, 0.0))
    stage.set_camera(Vec3(0.0, 0.2, 2.7), Vec3(0.0, 0.0, 0.0))

    var shot_t0 = tmp_dir + "/m5_time_0.png"
    assert_true(stage.capture_shot(shot_t0))

    for _ in range(15):
        _ = stage.step(Float32(0.05))

    var shot_t1 = tmp_dir + "/m5_time_1.png"
    assert_true(stage.capture_shot(shot_t1))
    stage.app.shutdown()

    _ = assert_png_valid_and_non_blank(shot_t0, 240, 135, 16)
    _ = assert_png_valid_and_non_blank(shot_t1, 240, 135, 16)
    assert_pngs_differ(shot_t0, shot_t1, min_diff_frac=0.005, msg="time progression must update animated SurfaceShader")


def main() raises:
    var runner = CreativeSuiteRunner("t1_m5_surface_shader")
    var tmp_dir = make_tmp_dir("t1_m5_surf")

    try:
        _case_shader_dsl_math_library_spirv_valid()
        runner.pass_case("m5_shader_dsl_math_library_spirv_valid")
    except e:
        runner.fail_case("m5_shader_dsl_math_library_spirv_valid", String(e))

    try:
        _case_surface_shader_all_inputs_compile_spirv()
        runner.pass_case("m5_surface_shader_all_inputs_compile_spirv")
    except e:
        runner.fail_case("m5_surface_shader_all_inputs_compile_spirv", String(e))

    try:
        _case_surface_material_inputs_local_pos()
        runner.pass_case("m5_surface_material_inputs_local_pos")
    except e:
        runner.fail_case("m5_surface_material_inputs_local_pos", String(e))

    try:
        _case_stage3d_surface_shader_renders_non_blank(tmp_dir)
        runner.pass_case("m5_stage3d_surface_shader_renders_non_blank")
    except e:
        runner.fail_case("m5_stage3d_surface_shader_renders_non_blank", String(e))

    try:
        _case_surface_shader_live_hotswap_changes_render(tmp_dir)
        runner.pass_case("m5_surface_shader_live_hotswap_changes_render")
    except e:
        runner.fail_case("m5_surface_shader_live_hotswap_changes_render", String(e))

    try:
        _case_surface_shader_time_animation_progression(tmp_dir)
        runner.pass_case("m5_surface_shader_time_animation_progression")
    except e:
        runner.fail_case("m5_surface_shader_time_animation_progression", String(e))

    rm_rf_tmp(tmp_dir)
    runner.finish()
