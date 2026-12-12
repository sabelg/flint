"""Tier 2 Boundary & Negative E2E Suite: Phase 5 `SurfaceShader` & `shader_dsl` Math Bounds (Area A6)."""
# PHASES: m5

from std.collections import List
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
from flint.render.aaa_visbuffer import AAA_MAX_BINDLESS, BIND_AAA_BINDLESS_TEX
from flint.render.material_graph import SurfaceMaterialInputs
from flint.render.render_world import ScalableRenderer
from flint.render.shader_dsl import (
    MODEL_GL_COMPUTE,
    ShaderDsl,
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

comptime SPIRV_MAGIC: UInt32 = 0x07230203


def _make_sphere(r: Float32 = 0.7) -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_ellipsoid(Vec3(), Vec3(r, r, r), rings=16, segments=24)
    return mb^.finish()


def _make_uv_edge_quad() -> NativeMesh:
    var m = NativeMesh()
    # Quad exercising uv=(0,0), (1,1), (-1,2)
    m.positions.extend(
        [
            Float32(-1.0), Float32(0.0), Float32(-1.0),
            Float32(1.0), Float32(0.0), Float32(-1.0),
            Float32(1.0), Float32(0.0), Float32(1.0),
            Float32(-1.0), Float32(0.0), Float32(1.0),
        ]
    )
    m.normals.extend(
        [
            Float32(0.0), Float32(1.0), Float32(0.0),
            Float32(0.0), Float32(1.0), Float32(0.0),
            Float32(0.0), Float32(1.0), Float32(0.0),
            Float32(0.0), Float32(1.0), Float32(0.0),
        ]
    )
    m.texcoords.extend(
        [
            Float32(0.0), Float32(0.0),
            Float32(1.0), Float32(1.0),
            Float32(-1.0), Float32(2.0),
            Float32(0.5), Float32(0.5),
        ]
    )
    m.indices.extend([0, 1, 2, 0, 2, 3])
    m.ensure_bounds()
    return m^


def _assert_valid_spirv_words(words: List[UInt32], msg: String) raises:
    assert_true(len(words) >= 5, msg + " (SPIR-V too short)")
    assert_true(words[0] == SPIRV_MAGIC, msg + " (invalid SPIR-V magic header)")
    var rep = validate_spirv_module(words)
    assert_true(
        rep.valid,
        msg + " (SPIR-V validator failed: " + (rep.errors[0] if len(rep.errors) > 0 else String("unknown")) + ")",
    )


def _eval_noise_uv_time(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var p = inp.world_pos * Float32(2.5) + inp.local_pos * Float32(0.5)
    var n = noise3d(p + dsl.vec3(inp.time * Float32(0.05), dsl.f32(0.0), dsl.f32(0.0)))
    var band = smoothstep(dsl.f32(-0.5), dsl.f32(0.5), n + sin_f(inp.uv.x() * Float32(3.14159)) * Float32(0.25))
    var col = cosine_palette(
        band,
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(0.45, 0.45, 0.45),
        dsl.vec3_const(1.0, 0.85, 0.6),
        dsl.vec3_const(0.0, 0.18, 0.42),
    )
    return SurfaceShaderOutputs(base_color=col, roughness=dsl.f32(0.35), metallic=dsl.f32(0.1))


def _eval_swap_red(mut dsl: ShaderDsl, _inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    return SurfaceShaderOutputs(
        base_color=dsl.vec3_const(0.95, 0.20, 0.15),
        roughness=dsl.f32(0.25),
        metallic=dsl.f32(0.1),
    )


def _eval_swap_green(mut dsl: ShaderDsl, _inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    return SurfaceShaderOutputs(
        base_color=dsl.vec3_const(0.15, 0.85, 0.30),
        roughness=dsl.f32(0.30),
        metallic=dsl.f32(0.0),
    )


def _eval_swap_blue(mut dsl: ShaderDsl, _inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    return SurfaceShaderOutputs(
        base_color=dsl.vec3_const(0.20, 0.40, 0.95),
        roughness=dsl.f32(0.30),
        metallic=dsl.f32(0.0),
    )


def _eval_swap_yellow(mut dsl: ShaderDsl, _inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    return SurfaceShaderOutputs(
        base_color=dsl.vec3_const(0.95, 0.85, 0.15),
        roughness=dsl.f32(0.30),
        metallic=dsl.f32(0.0),
    )


def _eval_extreme_params(mut dsl: ShaderDsl, _inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    return SurfaceShaderOutputs(
        base_color=dsl.vec3_const(-2.0, 5.0, 0.5),
        roughness=dsl.f32(-0.5),
        metallic=dsl.f32(2.5),
    )


def case_shader_dsl_math_edge_inputs() raises:
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=8, enable_bindless=True)
    var b_out = dsl.buffer[4](0)
    var bindless = dsl.bindless_tex2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var gx = dsl.global_id_x()
    dsl.return_if(gx.ge(dsl.u32(1)))

    # smoothstep with edge0 == edge1 and inverted edge0 > edge1
    var x = dsl.f32(0.5)
    var ss_eq = smoothstep(dsl.f32(0.5), dsl.f32(0.5), x)
    var ss_inv = smoothstep(dsl.f32(1.0), dsl.f32(0.0), x)

    # noise3d, fbm, voronoi on zero and large coords
    var p0 = dsl.vec3_const(0.0, 0.0, 0.0)
    var p_big = dsl.vec3_const(1e6, -1e6, 1e6)
    var n0 = noise3d(p0)
    var nb = noise3d(p_big)
    var f0 = fbm(p0, octaves=1)
    var fb = fbm(p_big, octaves=8)
    var uv0 = dsl.vec2(dsl.f32(0.0), dsl.f32(0.0))
    var uv1 = dsl.vec2(dsl.f32(1.0), dsl.f32(1.0))
    var v0 = voronoi(uv0)
    var vb = voronoi(uv1)

    # triplanar with zero/degenerate normal & cosine_palette outside [0,1]
    var n_zero = dsl.vec3_const(0.0, 0.0, 0.0)
    var tri = triplanar(bindless, dsl.u32(0), p0, n_zero, scale=1.0)
    var pal = cosine_palette(
        dsl.f32(-0.5),
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(1.0, 1.0, 1.0),
        dsl.vec3_const(0.0, 0.33, 0.67),
    )

    var accum = ss_eq + ss_inv + n0 + nb + f0 + fb + v0 + vb + tri.x() + pal.x()
    b_out.store_f32(dsl.u32(0), accum)

    var words = dsl.finish()
    _assert_valid_spirv_words(words, "shader_dsl math edge inputs")

    # Verify SurfaceMaterialInputs carries local_pos distinct from world_pos
    var inputs = SurfaceMaterialInputs(
        uv=dsl.vec2(dsl.f32(0.0), dsl.f32(0.0)),
        world_pos=dsl.vec3_const(10.0, 20.0, 30.0),
        local_pos=dsl.vec3_const(1.0, 2.0, 3.0),
        world_normal=dsl.vec3_const(0.0, 1.0, 0.0),
        view_dir=dsl.vec3_const(0.0, 0.0, 1.0),
        time_sec=dsl.f32(0.0),
        mat_id=dsl.u32(0),
    )
    assert_true(inputs.local_pos.x_id != inputs.world_pos.x_id, "local_pos must be distinct from world_pos")


def case_fresnel_grazing_vs_normal_incidence() raises:
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=8, group_height=8, push_words=4)
    var b_out = dsl.buffer[4](0)
    var gx = dsl.global_id_x()
    dsl.return_if(gx.ge(dsl.u32(1)))

    var n = dsl.vec3_const(0.0, 1.0, 0.0)
    var v_normal = dsl.vec3_const(0.0, 1.0, 0.0)   # head-on NdotV=1
    var v_grazing = dsl.vec3_const(1.0, 0.0, 0.0)  # grazing NdotV=0
    var f_norm = fresnel(n, v_normal, power=3.0)
    var f_graz = fresnel(n, v_grazing, power=3.0)
    b_out.store_f32(dsl.u32(0), f_norm)
    b_out.store_f32(dsl.u32(1), f_graz)
    var words = dsl.finish()
    _assert_valid_spirv_words(words, "fresnel grazing vs normal incidence")


def case_surface_shader_time_zero_vs_large_and_uv_bounds(tmp_dir: String) raises:
    var sh = SurfaceShader("TimeAndUvBounds", _eval_noise_uv_time)
    var spv = sh.compile_spirv()
    _assert_valid_spirv_words(spv, "SurfaceShader compile_spirv")

    var stage = Stage3D("Shader Time UV", width=192, height=144, mood="void_gallery", headless=True)
    var mat = StageMaterial.surface_shader(sh)
    assert_equal(mat.kind, STAGE_MAT_SURFACE_SHADER)
    _ = stage.register_material(mat)
    _ = stage.add(_make_uv_edge_quad(), mat, pos=Vec3(0.0, -0.4, 0.0))
    _ = stage.add(_make_sphere(0.6), mat, pos=Vec3(0.0, 0.6, 0.0))
    stage.frame_all()

    # Render at time=0.0
    stage.time_sec = Float32(0.0)
    var p0 = tmp_dir + "/shader_t0.png"
    assert_true(stage.capture_shot(p0), "capture_shot at time=0.0")
    _ = assert_png_valid_and_non_blank(p0, 64, 64, 4, "time=0.0 PNG non-blank")

    # Render at huge time=1e6
    stage.time_sec = Float32(1e6)
    var p1 = tmp_dir + "/shader_t_huge.png"
    assert_true(stage.capture_shot(p1), "capture_shot at time=1e6")
    _ = assert_png_valid_and_non_blank(p1, 64, 64, 4, "time=1e6 PNG non-blank")
    stage.app.shutdown()


def case_surface_shader_hotswap_repeat_and_invalid_rejection(tmp_dir: String) raises:
    var sh_a = SurfaceShader("HotSwapTarget", _eval_swap_red)

    var stage = Stage3D("Shader HotSwap Bounds", width=192, height=144, mood="overcast_studio", headless=True)
    var mat = StageMaterial.surface_shader(sh_a)
    var reg_id = stage.register_material(mat)
    var sid = mat.shader_id if mat.shader_id >= 0 else reg_id
    _ = stage.add(_make_sphere(0.85), mat, pos=Vec3(0.0, 0.5, 0.0))
    stage.frame_all()
    assert_true(stage.step(Float32(1.0 / 60.0)), "initial step with SurfaceShader A")

    var ren_ptr = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    assert_true(Bool(ren_ptr), "ScalableRenderer missing")
    ref ren = ren_ptr.value()[unsafe_offset=0]
    if ren.uses_vulkan():
        assert_true(sid >= 0, "registered SurfaceShader must yield shader_id >= 0 on Vulkan")

    var shot_a = tmp_dir + "/hotswap_a.png"
    assert_true(stage.capture_shot(shot_a), "capture shot A")
    _ = assert_png_valid_and_non_blank(shot_a, 64, 64, 4, "shot A non-blank")

    # Invalid shader IDs and empty SPIR-V must be rejected cleanly without destroying prior shader
    assert_true(
        not ren.hotswap_surface_shader(-1, SurfaceShader("BadNeg", _eval_swap_green)),
        "negative shader_id hotswap must be rejected",
    )
    assert_true(
        not ren.hotswap_surface_shader(999999, SurfaceShader("BadOOB", _eval_swap_green)),
        "out-of-range shader_id hotswap must be rejected",
    )
    var empty_spv = List[UInt32]()
    assert_true(not validate_spirv_module(empty_spv).valid, "empty SPIR-V must fail validation")

    # >= 3 valid live hot-swaps exercised unconditionally (no silent skip)
    var sh_g = SurfaceShader("HotSwapTarget", _eval_swap_green)
    _assert_valid_spirv_words(sh_g.compile_spirv(), "hotswap shader 0")
    assert_true(ren.hotswap_surface_shader(sid, sh_g), "valid hotswap 0 must succeed")
    assert_true(stage.step(Float32(1.0 / 60.0)), "step after hotswap 0")

    var sh_b = SurfaceShader("HotSwapTarget", _eval_swap_blue)
    _assert_valid_spirv_words(sh_b.compile_spirv(), "hotswap shader 1")
    assert_true(ren.hotswap_surface_shader(sid, sh_b), "valid hotswap 1 must succeed")
    assert_true(stage.step(Float32(1.0 / 60.0)), "step after hotswap 1")

    var sh_y = SurfaceShader("HotSwapTarget", _eval_swap_yellow)
    _assert_valid_spirv_words(sh_y.compile_spirv(), "hotswap shader 2")
    assert_true(ren.hotswap_surface_shader(sid, sh_y), "valid hotswap 2 must succeed")
    assert_true(stage.step(Float32(1.0 / 60.0)), "step after hotswap 2")

    var shot_b = tmp_dir + "/hotswap_b.png"
    assert_true(stage.capture_shot(shot_b), "capture shot B")
    _ = assert_png_valid_and_non_blank(shot_b, 64, 64, 4, "shot B non-blank")
    if ren.uses_vulkan():
        assert_pngs_differ(shot_a, shot_b, min_diff_frac=0.01, msg="hot-swapped SurfaceShader must visibly update render")
    stage.app.shutdown()


def case_surface_shader_empty_name_and_extreme_params() raises:
    var sh = SurfaceShader("", _eval_extreme_params)
    var spv = sh.compile_spirv()
    _assert_valid_spirv_words(spv, "empty name / extreme params SurfaceShader")


def main() raises:
    var runner = CreativeSuiteRunner("t2_m5_shader_bounds")
    var tmp_dir = make_tmp_dir("t2_m5_shader")

    try:
        case_shader_dsl_math_edge_inputs()
        runner.pass_case("m5_shader_dsl_math_edge_inputs")
    except e:
        runner.fail_case("m5_shader_dsl_math_edge_inputs", String(e))

    try:
        case_fresnel_grazing_vs_normal_incidence()
        runner.pass_case("m5_fresnel_grazing_vs_normal_incidence")
    except e:
        runner.fail_case("m5_fresnel_grazing_vs_normal_incidence", String(e))

    try:
        case_surface_shader_time_zero_vs_large_and_uv_bounds(tmp_dir)
        runner.pass_case("m5_surface_shader_time_zero_vs_large_and_uv_bounds")
    except e:
        runner.fail_case("m5_surface_shader_time_zero_vs_large_and_uv_bounds", String(e))

    try:
        case_surface_shader_hotswap_repeat_and_invalid_rejection(tmp_dir)
        runner.pass_case("m5_surface_shader_hotswap_repeat_and_invalid_rejection")
    except e:
        runner.fail_case("m5_surface_shader_hotswap_repeat_and_invalid_rejection", String(e))

    try:
        case_surface_shader_empty_name_and_extreme_params()
        runner.pass_case("m5_surface_shader_empty_name_and_extreme_params")
    except e:
        runner.fail_case("m5_surface_shader_empty_name_and_extreme_params", String(e))

    rm_rf_tmp(tmp_dir)
    runner.finish()
