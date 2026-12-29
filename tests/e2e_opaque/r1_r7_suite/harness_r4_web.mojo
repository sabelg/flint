"""Opaque-box E2E harness for R4 (`SurfaceShader` WPO, `ImageEffect` WGSL/GLSL ES 3.00, `DroneSplinePath`, lookdev)."""
from std.math import isfinite
from std.sys import argv
from std.testing import assert_false, assert_true

from flint.camera.spline_sequencer import DroneKeyframe, DroneSplinePath, evaluate_drone_spline
from flint.core.math import Vec3
from flint.procedural.shapes import box, sphere
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD
from flint.render.shader_dsl import GpuVec3, ShaderDsl, clamp_f, sin_f, smoothstep
from flint.render.shader_transpile import (
    emit_image_effect_glsl_es300,
    emit_image_effect_wgsl,
    validate_glsl_es300_source,
    validate_wgsl_source,
)
from flint.render.sketch_effects import ImageEffectInputs, compile_image_effect_ir
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs, SurfaceShaderOutputs
from flint.sketch import Stage3D, StageMaterial


def _wpo_surface_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var amp = dsl.param_float("wpo_amp", Float32(0.18), Float32(0.0), Float32(1.0))
    var tint = dsl.param_color("wpo_tint", Vec3(0.20, 0.78, 0.95))
    var wave = sin_f(inp.world_pos.x() * Float32(2.5) + inp.time * Float32(3.0))
    var wpo = dsl.vec3(dsl.f32(0.0), wave * amp, dsl.f32(0.0))
    var mask = smoothstep(dsl, Float32(-1.0), Float32(1.0), wave)
    return SurfaceShaderOutputs(
        base_color=tint * (Float32(0.55) + mask * Float32(0.45)),
        roughness=dsl.f32(0.22),
        emissive=tint * (mask * Float32(0.35)),
        world_pos_offset=wpo,
    )


def _secondary_surface_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var glow = dsl.param_float("glow_gain", Float32(1.4), Float32(0.0), Float32(5.0))
    var pulse = Float32(0.5) + Float32(0.5) * sin_f(inp.uv.x() * Float32(6.28318) + inp.time)
    return SurfaceShaderOutputs(
        base_color=dsl.vec3_const(0.85, 0.35, 0.18),
        roughness=dsl.f32(0.30),
        metallic=dsl.f32(0.75),
        emissive=dsl.vec3_const(1.0, 0.45, 0.15) * (pulse * glow),
    )


def _third_surface_eval(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var mix_v = clamp_f(inp.uv.y(), Float32(0.0), Float32(1.0))
    return SurfaceShaderOutputs(
        base_color=dsl.vec3(mix_v, dsl.f32(0.6), Float32(1.0) - mix_v),
        roughness=dsl.f32(0.45),
    )


def _grade_image_effect(mut dsl: ShaderDsl, inp: ImageEffectInputs) -> GpuVec3:
    var dx = inp.uv.x() - Float32(0.5)
    var dy = inp.uv.y() - Float32(0.5)
    var vig = clamp_f(dsl.f32(1.0) - (dx * dx + dy * dy) * Float32(0.5), Float32(0.35), Float32(1.0))
    return GpuVec3(
        inp.color.x() * Float32(1.05) * vig,
        inp.color.y() * Float32(1.00) * vig,
        inp.color.z() * Float32(0.95) * vig,
    )


def _check_balanced(src: String) -> Bool:
    var b = src.as_bytes()
    var braces = 0
    var parens = 0
    var brackets = 0
    for i in range(len(b)):
        var c = b[i]
        if c == 123:
            braces += 1
        elif c == 125:
            braces -= 1
        elif c == 40:
            parens += 1
        elif c == 41:
            parens -= 1
        elif c == 91:
            brackets += 1
        elif c == 93:
            brackets -= 1
        if braces < 0 or parens < 0 or brackets < 0:
            return False
    return braces == 0 and parens == 0 and brackets == 0


def test_t1_surface_shader_wpo_transpile() raises:
    var sh = SurfaceShader("wpo_wave", _wpo_surface_eval)
    var wgsl = sh.compile_wgsl()
    var glsl = sh.compile_glsl_es300(True)

    var v_wgsl = validate_wgsl_source(wgsl)
    assert_true(v_wgsl.valid)
    var v_glsl = validate_glsl_es300_source(glsl, require_version_header=True)
    assert_true(v_glsl.valid)

    assert_true(wgsl.find("world_pos_offset").or_else(-1) >= 0 or wgsl.find("wpo").or_else(-1) >= 0 or wgsl.find("sin(").or_else(-1) >= 0)
    assert_true(glsl.find("world_pos_offset").or_else(-1) >= 0 or glsl.find("wpo").or_else(-1) >= 0 or glsl.find("sin(").or_else(-1) >= 0)
    print("[r4] t1_surface_wpo ok wgsl_len=", wgsl.byte_length(), "glsl_len=", glsl.byte_length())


def test_t1_image_effect_transpile() raises:
    var ir = compile_image_effect_ir(_grade_image_effect, name="warm_grade")
    var wgsl = emit_image_effect_wgsl(ir)
    var glsl = emit_image_effect_glsl_es300(ir)

    assert_true(wgsl.byte_length() > 32)
    assert_true(glsl.byte_length() > 32)
    assert_true(_check_balanced(wgsl))
    assert_true(_check_balanced(glsl))

    # Language-exclusivity invariants
    assert_true(wgsl.find("#version").or_else(-1) < 0)
    assert_true(wgsl.find("inversesqrt(").or_else(-1) < 0)
    assert_true(wgsl.find("textureGrad(").or_else(-1) < 0)

    assert_true(glsl.startswith("#version 300 es"))
    assert_true(glsl.find("vec3<f32>").or_else(-1) < 0)
    assert_true(glsl.find("var<uniform>").or_else(-1) < 0)
    assert_true(glsl.find("inverseSqrt(").or_else(-1) < 0)
    assert_true(glsl.find("fma(").or_else(-1) < 0)
    print("[r4] t1_image_effect ok wgsl_len=", wgsl.byte_length(), "glsl_len=", glsl.byte_length())


def test_t1_spline_and_lookdev_stage() raises:
    var stage = Stage3D("r4_t1_spline", width=128, height=96, mood="golden_hour", headless=True)
    var mat_wpo = StageMaterial.surface_shader(SurfaceShader("wpo_wave", _wpo_surface_eval))
    _ = stage.add(box(2.0, 1.0, 2.0, smooth=True), mat_wpo, pos=Vec3(0.0, 0.5, 0.0), name="wpo_box")
    stage.water_plane(y=Float32(-0.1), wave_scale=Float32(0.6), foam=Float32(0.25))
    _ = stage.set_bloom(Float32(0.85), threshold=Float32(0.70))
    _ = stage.add_image_effect(_grade_image_effect)

    var spline = DroneSplinePath("t1_orbit")
    spline.keyframes.append(DroneKeyframe(0.0, Vec3(0.0, 1.5, 5.0), Vec3(0.0, 0.5, 0.0), 0.0, 50.0))
    spline.keyframes.append(DroneKeyframe(2.0, Vec3(4.0, 2.0, 2.0), Vec3(0.0, 0.5, 0.0), -5.0, 52.0))
    spline.keyframes.append(DroneKeyframe(4.0, Vec3(0.0, 2.5, -4.5), Vec3(0.0, 0.5, 0.0), 3.0, 55.0))
    assert_true(stage.set_camera_spline(spline, duration_s=Float32(4.0), loop=True))

    var s0 = evaluate_drone_spline(spline, Float32(0.0))
    var s1 = evaluate_drone_spline(spline, Float32(2.0))
    assert_true(isfinite(s0.pos.x) and isfinite(s1.pos.x))
    assert_true((s1.pos - s0.pos).length_squared() > Float32(1.0))

    var cap = stage.capture_pixels()
    assert_true(cap[0])
    assert_true(len(cap[1]) == cap[2] * cap[3])
    print("[r4] t1_spline_stage ok")


def test_t2_multi_custom_shaders() raises:
    var s1 = SurfaceShader("shader_a", _wpo_surface_eval)
    var s2 = SurfaceShader("shader_b", _secondary_surface_eval)
    var s3 = SurfaceShader("shader_c", _third_surface_eval)

    assert_true(validate_wgsl_source(s1.compile_wgsl()).valid)
    assert_true(validate_wgsl_source(s2.compile_wgsl()).valid)
    assert_true(validate_wgsl_source(s3.compile_wgsl()).valid)
    assert_true(validate_glsl_es300_source(s1.compile_glsl_es300(True), True).valid)
    assert_true(validate_glsl_es300_source(s2.compile_glsl_es300(True), True).valid)
    assert_true(validate_glsl_es300_source(s3.compile_glsl_es300(True), True).valid)

    var stage = Stage3D("r4_t2_multi", width=128, height=96, mood="void_gallery", headless=True)
    _ = stage.add(box(1.0, 1.0, 1.0), StageMaterial.surface_shader(s1), pos=Vec3(-2.0, 0.5, 0.0), name="m1")
    _ = stage.add(sphere(0.6, segs=20), StageMaterial.surface_shader(s2), pos=Vec3(0.0, 0.6, 0.0), name="m2")
    _ = stage.add(box(1.0, 1.0, 1.0), StageMaterial.surface_shader(s3), pos=Vec3(2.0, 0.5, 0.0), name="m3")
    stage.set_camera(Vec3(0.0, 1.8, 5.5), Vec3(0.0, 0.5, 0.0), fov_deg=50.0)
    var cap = stage.capture_pixels()
    assert_true(cap[0])
    print("[r4] t2_multi_shader ok")


def test_t2_spline_bounds() raises:
    var stage = Stage3D("r4_t2_spline_bound", width=96, height=72, mood="golden_hour", headless=True)
    _ = stage.add(box(1.0, 1.0, 1.0), StageMaterial.pbr(Vec3(0.7, 0.4, 0.2)), pos=Vec3(0.0, 0.5, 0.0))

    var single = DroneSplinePath("single_kf")
    single.keyframes.append(DroneKeyframe(0.0, Vec3(0.0, 1.5, 4.0), Vec3(0.0, 0.5, 0.0), 0.0, 50.0))
    _ = stage.set_camera_spline(single, duration_s=Float32(0.0), loop=False)
    var st0 = evaluate_drone_spline(single, Float32(5.0))
    assert_true(isfinite(st0.pos.x) and isfinite(st0.pos.y) and isfinite(st0.pos.z))

    var empty_sp = DroneSplinePath("empty_kf")
    _ = stage.set_camera_spline(empty_sp, duration_s=Float32(-1.0), loop=False)

    var cap = stage.capture_pixels()
    assert_true(cap[0])
    print("[r4] t2_spline_bounds ok")


def test_t2_water_bloom_extremes() raises:
    var stage = Stage3D("r4_t2_lookdev", width=96, height=72, mood="neon_rain", headless=True)
    _ = stage.add(sphere(0.6, segs=20), StageMaterial.emissive(Vec3(1.0, 0.7, 0.2), intensity=8.0), pos=Vec3(0.0, 1.0, 0.0))
    stage.water_plane(y=Float32(0.0), wave_scale=Float32(0.0), foam=Float32(0.0))
    _ = stage.set_bloom(Float32(0.0), threshold=Float32(10.0))
    var c_low = stage.capture_pixels()
    assert_true(c_low[0])

    stage.water_plane(y=Float32(0.0), wave_scale=Float32(3.0), foam=Float32(1.0))
    _ = stage.set_bloom(Float32(4.0), threshold=Float32(0.1))
    var c_hi = stage.capture_pixels()
    assert_true(c_hi[0])
    print("[r4] t2_water_bloom_extremes ok")


def test_t2_image_effect_nonvulkan() raises:
    var stage = Stage3D(
        "r4_t2_nonvk",
        width=96,
        height=72,
        mood="golden_hour",
        headless=True,
        tier=RENDER_TIER_0_HEADLESS_SIMD,
    )
    assert_false(stage.uses_vulkan())
    _ = stage.add(box(1.0, 1.0, 1.0), StageMaterial.pbr(Vec3(0.6, 0.6, 0.7)), pos=Vec3(0.0, 0.5, 0.0))
    _ = stage.add_image_effect(_grade_image_effect)
    stage.clear_image_effects()
    var cap = stage.capture_pixels()
    assert_true(cap[0])
    print("[r4] t2_image_effect_nonvulkan ok")


def main() raises:
    var args = argv()
    assert_true(len(args) >= 2)
    var cmd = String(args[1])
    if cmd == "t1_surface_wpo":
        test_t1_surface_shader_wpo_transpile()
    elif cmd == "t1_image_effect":
        test_t1_image_effect_transpile()
    elif cmd == "t1_spline_stage":
        test_t1_spline_and_lookdev_stage()
    elif cmd == "t2_multi_shader":
        test_t2_multi_custom_shaders()
    elif cmd == "t2_spline_bounds":
        test_t2_spline_bounds()
    elif cmd == "t2_water_bloom_extremes":
        test_t2_water_bloom_extremes()
    elif cmd == "t2_image_effect_nonvulkan":
        test_t2_image_effect_nonvulkan()
    else:
        assert_true(False)
