"""Flint v5 Milestone M5 (R4) Verification Suite: Web Shader, ImageEffect & Spline Parity.

Verifies:
1. `SurfaceShader` with `world_pos_offset` (WPO), multi-slot textures (`sample_texture`,
   `sample_slot_lod`, `sample_slot_grad` on `albedo_tex`, `normal_tex`, `orm_tex`), and typed
   `param_float` transpiles to valid WGSL and GLSL ES 3.00 (`validate_wgsl_source`,
   `validate_glsl_es300_source`) with `// uses_wpo: true`, multi-slot helpers, and
   `[-1000.0, 1000.0]` WPO clamping.
2. `ImageEffectFn` using `color`, `previous`, `uv`, `time`, `dt`, `param_float`, and
   `return_if` compiles via `compile_image_effect_ir` and transpiles via
   `emit_image_effect_wgsl` and `emit_image_effect_glsl_es300` into valid WGSL & GLSL ES 3.00.
3. `StageMaterial.surface_shader` preserves `pending_shader_glsl`, `pending_shader_wgsl`, and
   `shader_params`, and `stage_material_signature` distinguishes shaders/params cleanly.
4. Headless Tier-0 `Stage3D` (`RENDER_TIER_0_HEADLESS_SIMD`) records `add_image_effect`,
   `set_bloom`, `water_plane`, and `set_camera_spline` / `clear_camera_spline`, and advances
   live spline camera motion during `stage.step(dt)`.
"""
from std.math import abs, isfinite
from std.testing import assert_equal, assert_false, assert_true
from flint.camera.spline_sequencer import (
    DroneKeyframe,
    DroneSplinePath,
    build_waterfront_flyover_path,
    evaluate_drone_spline,
)
from flint.core.math import Vec3
from flint.platform.os import read_bytes
from flint.procedural.shapes import box
from flint.render.material_graph import BINDLESS_SLOT_NONE, MaterialAsset
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, ScalableRenderer
from flint.render.shader_dsl import (
    GpuVec3,
    ShaderDsl,
    clamp_f,
    cosine_palette,
    fbm,
    fresnel,
    mix_vec3,
    noise3d,
    sin_f,
    smoothstep,
    triplanar,
    voronoi,
)
from flint.render.shader_transpile import (
    emit_glsl_es300,
    emit_image_effect_glsl_es300,
    emit_image_effect_wgsl,
    emit_wgsl,
    validate_glsl_es300_source,
    validate_wgsl_source,
)
from flint.render.sketch_effects import ImageEffectInputs, compile_image_effect_ir
from flint.render.stage_material import StageMaterial, stage_material_signature
from flint.render.surface_shader import (
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)
from flint.sketch.stage import Stage3D, StageStateResource


def _wpo_multislot_shader(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var wave_amp = dsl.param_float("wave_amp", Float32(0.25), Float32(0.0), Float32(2.0))
    var alb = inp.sample_texture(inp.uv, dsl.f32(0.0))
    var nrm = inp.sample_slot_grad(inp.normal_tex, inp.uv)
    var orm = inp.sample_slot_lod(inp.orm_tex, inp.uv, dsl.f32(1.0))
    var dtl_g = inp.sample_slot_grad(inp.detail_tex, inp.uv)
    var dtl_l = inp.sample_slot_lod(inp.detail_tex, inp.uv, dsl.f32(0.5))
    var lift = sin_f(inp.time * Float32(2.0) + inp.world_pos.x()) * wave_amp
    var col = alb * dsl.vec3_const(0.9, 0.95, 1.0) * dtl_g.x() * dtl_l.y()
    var nrm_v3 = dsl.vec3(nrm.x(), nrm.y(), nrm.z())
    return SurfaceShaderOutputs(
        base_color=col,
        normal_ts=nrm_v3,
        roughness=clamp_f(orm.y(), Float32(0.05), Float32(0.95)),
        metallic=clamp_f(orm.z(), Float32(0.0), Float32(1.0)),
        emissive=col * Float32(0.15),
        opacity=dsl.f32(1.0),
        world_pos_offset=dsl.vec3(dsl.f32(0.0), lift, dsl.f32(0.0)),
    )


def _fx_temporal_grade(mut dsl: ShaderDsl, inp: ImageEffectInputs) -> GpuVec3:
    var gain = dsl.param_float("gain", Float32(1.35), Float32(0.0), Float32(4.0))
    dsl.return_if(inp.uv.x().lt(Float32(0.05)))
    var blend_amt = clamp_f(inp.dt * Float32(4.0), Float32(0.0), Float32(0.75))
    var mixed = mix_vec3(inp.color, inp.previous, blend_amt)
    var pulse = Float32(0.85) + Float32(0.15) * sin_f(inp.time * Float32(1.5))
    return mixed * (gain * pulse)


def _contains(haystack: String, needle: String) -> Bool:
    return haystack.find(needle).or_else(-1) >= 0


def test_surface_shader_wpo_multislot_transpilation() raises:
    var sh = SurfaceShader("r4_wpo_multislot", _wpo_multislot_shader)
    var ir = sh.compile_ir()
    var wgsl = emit_wgsl(ir)
    var glsl = emit_glsl_es300(ir)

    var w_rep = validate_wgsl_source(wgsl)
    assert_true(w_rep.valid, "SurfaceShader WGSL must validate: " + w_rep.error)
    assert_true(_contains(wgsl, "// uses_wpo: true"), "WGSL must flag WPO active")
    assert_true(_contains(wgsl, "flint_normal_tex"), "WGSL must declare flint_normal_tex")
    assert_true(_contains(wgsl, "flint_orm_tex"), "WGSL must declare flint_orm_tex")
    assert_true(_contains(wgsl, "flint_detail_tex"), "WGSL must declare flint_detail_tex")
    assert_true(_contains(wgsl, "detail_slot: u32"), "WGSL must include detail_slot dispatch parameter")
    assert_true(_contains(wgsl, "slot == detail_slot && detail_slot != albedo_slot"), "WGSL must dispatch detail_slot")
    assert_true(_contains(wgsl, ", inp.albedo_tex, inp.normal_tex, inp.orm_tex, inp.detail_tex, "), "WGSL must pass inp.detail_tex")
    assert_true(_contains(wgsl, "flint_sample_slot_lod("), "WGSL must emit slot LOD helper")
    assert_true(_contains(wgsl, "flint_sample_slot_grad("), "WGSL must emit slot Grad helper")
    assert_true(_contains(wgsl, "flint_params.data"), "WGSL must access flint_params.data")

    var g_rep = validate_glsl_es300_source(glsl)
    assert_true(g_rep.valid, "SurfaceShader GLSL ES 3.00 must validate: " + g_rep.error)
    assert_true(_contains(glsl, "// uses_wpo: true"), "GLSL must flag WPO active")
    assert_true(_contains(glsl, "u_flint_normal_tex"), "GLSL must declare u_flint_normal_tex")
    assert_true(_contains(glsl, "u_flint_orm_tex"), "GLSL must declare u_flint_orm_tex")
    assert_true(_contains(glsl, "u_flint_detail_tex"), "GLSL must declare u_flint_detail_tex")
    assert_true(_contains(glsl, "uint detail_slot"), "GLSL must include detail_slot dispatch parameter")
    assert_true(_contains(glsl, "slot == detail_slot && detail_slot != albedo_slot"), "GLSL must dispatch detail_slot")
    assert_true(_contains(glsl, ", inp.albedo_tex, inp.normal_tex, inp.orm_tex, inp.detail_tex, "), "GLSL must pass inp.detail_tex")
    assert_true(_contains(glsl, "flint_sample_slot_lod("), "GLSL must emit slot LOD helper")
    assert_true(_contains(glsl, "flint_sample_slot_grad("), "GLSL must emit slot Grad helper")
    assert_true(_contains(glsl, "vec3(-1000.0), vec3(1000.0)"), "GLSL must clamp WPO to [-1000, 1000]")


def test_image_effect_wgsl_glsl_transpilation() raises:
    var ir = compile_image_effect_ir(_fx_temporal_grade, "r4_temporal_grade")
    var wgsl = emit_image_effect_wgsl(ir)
    var glsl = emit_image_effect_glsl_es300(ir)

    var w_rep = validate_wgsl_source(wgsl)
    assert_true(w_rep.valid, "ImageEffect WGSL must validate: " + w_rep.error)
    assert_true(_contains(wgsl, "flint_eval_image_effect("))
    assert_true(_contains(wgsl, "flint_color_tex"))
    assert_true(_contains(wgsl, "flint_prev_tex"))
    assert_true(_contains(wgsl, "flint_fx.time_dt_res.x"))
    assert_true(_contains(wgsl, "flint_fx.time_dt_res.y"))
    assert_true(_contains(wgsl, "flint_params.data"))
    assert_true(_contains(wgsl, "return inp.color;"))

    var g_rep = validate_glsl_es300_source(glsl)
    assert_true(g_rep.valid, "ImageEffect GLSL ES 3.00 must validate: " + g_rep.error)
    assert_true(_contains(glsl, "flint_eval_image_effect("))
    assert_true(_contains(glsl, "u_flint_color_tex"))
    assert_true(_contains(glsl, "u_flint_prev_tex"))
    assert_true(_contains(glsl, "u_time"))
    assert_true(_contains(glsl, "u_dt"))
    assert_true(_contains(glsl, "u_flint_params"))
    assert_true(_contains(glsl, "return inp.color;"))


def test_stage_material_surface_shader_metadata() raises:
    var sh1 = SurfaceShader("r4_mat_sh1", _wpo_multislot_shader)
    var m1 = StageMaterial.surface_shader(sh1)
    assert_true(m1.has_shader_params)
    assert_true(m1.pending_shader_wgsl.byte_length() > 0)
    assert_true(m1.pending_shader_glsl.byte_length() > 0)
    assert_true(len(m1.shader_params.values) > 0)
    assert_true(abs(m1.shader_params.values[0] - Float32(0.25)) < Float32(1e-5))

    var m2 = m1.copy()
    m2.shader_params.values[0] = Float32(1.1)
    m2.has_shader_params = True
    var sig1 = stage_material_signature(m1)
    var sig2 = stage_material_signature(m2)
    assert_true(sig1 != sig2, "changing shader_params must produce distinct stage_material_signature")


def test_tier0_stage3d_spline_fx_bloom_and_water() raises:
    var stage = Stage3D(
        title="R4 Tier0 Parity",
        width=160,
        height=90,
        headless=True,
        tier=RENDER_TIER_0_HEADLESS_SIMD,
    )
    assert_false(stage.uses_vulkan(), "Expected Tier-0 non-Vulkan stage")

    # Spawn a custom-shader box + water plane
    var sh = SurfaceShader("r4_stage_wpo", _wpo_multislot_shader)
    var mat = StageMaterial.surface_shader(sh)
    _ = stage.add(box(1.0, 1.0, 1.0), mat, pos=Vec3(0.0, 1.0, 0.0), name="wpo_box")
    stage.water_plane(y=Float32(-0.5))

    # ImageEffect & Bloom must record cleanly in Tier-0 for `--web-hosted` export
    assert_true(stage.add_image_effect(_fx_temporal_grade), "Tier-0 Stage3D.add_image_effect must record")
    _ = stage.set_bloom(Float32(0.55), Float32(0.8))

    var r_opt = stage.app.resources.get_ptr[ScalableRenderer]()
    assert_true(Bool(r_opt))
    ref ren = r_opt.value()[unsafe_offset=0]
    assert_equal(len(ren.cpu_image_effects), 1)
    assert_true(len(ren.cpu_image_effects[0].params.values) > 0)
    assert_true(abs(ren.cpu_image_effects[0].params.values[0] - Float32(1.35)) < Float32(1e-5))
    assert_true(ren.bloom_explicitly_set)
    assert_true(abs(ren.bloom_intensity - Float32(0.55)) < Float32(1e-5))
    assert_true(abs(ren.bloom_threshold - Float32(0.8)) < Float32(1e-5))
    assert_equal(len(ren.cpu_surface_shaders), 1)
    assert_equal(len(ren.cpu_surface_shader_wgsl), 1)
    assert_equal(len(ren.cpu_surface_shader_glsl), 1)

    # Camera spline live evaluation in Stage3D
    var path: DroneSplinePath = build_waterfront_flyover_path()
    assert_true(stage.set_camera_spline(path, duration_s=Float32(8.0), loop=True))
    var s0_opt = stage.app.resources.get_ptr[StageStateResource]()
    assert_true(Bool(s0_opt))
    assert_true(s0_opt.value()[unsafe_offset=0].camera_spline_active)

    assert_true(stage.step(Float32(0.1)))
    var eye_a = stage.camera_eye()
    assert_true(stage.step(Float32(2.5)))
    var eye_b = stage.camera_eye()
    var moved = abs(eye_b.x - eye_a.x) + abs(eye_b.y - eye_a.y) + abs(eye_b.z - eye_a.z)
    assert_true(moved > Float32(0.05), "Camera spline must advance camera position on step()")

    stage.clear_camera_spline()
    assert_false(s0_opt.value()[unsafe_offset=0].camera_spline_active)
    stage.app.shutdown()


def _noise_branch_loop_shader(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var n = noise3d(dsl, inp.world_pos * Float32(0.5))
    var f = fbm(inp.world_pos * Float32(0.25), octaves=3)
    var v = voronoi(dsl, inp.uv * Float32(4.0))
    var tp = triplanar(inp.world_pos, inp.normal, Float32(0.5))
    var sm = smoothstep(dsl, Float32(0.2), Float32(0.8), n)
    var fr = fresnel(dsl, inp.normal, inp.view_dir, Float32(3.0))
    var pal = cosine_palette(
        dsl,
        sm,
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(1.0, 1.0, 1.0),
        dsl.vec3_const(0.0, 0.33, 0.67),
    )
    var acc = dsl.var_f32_const(Float32(0.0))
    var idx = dsl.var_f32_const(Float32(0.0))
    dsl.begin_loop()
    dsl.break_if(idx.get().gt(Float32(2.5)))
    acc.set(acc.get() + Float32(0.1) * f)
    idx.set(idx.get() + Float32(1.0))
    dsl.end_loop()

    var out_col = dsl.var_vec3(pal)
    dsl.if_then(inp.has_detail_tex)
    var dtl = inp.sample_slot_grad(inp.detail_tex, inp.uv)
    var dtl_v3 = dsl.vec3(dtl.x(), dtl.y(), dtl.z())
    out_col.set(out_col.get() * dtl_v3 + dsl.vec3(v * Float32(0.1), tp * Float32(0.1), fr * Float32(0.1)))
    dsl.else_branch()
    out_col.set(out_col.get() * (Float32(0.5) + acc.get()))
    dsl.end_if()
    return SurfaceShaderOutputs(base_color=out_col.get(), roughness=clamp_f(sm, Float32(0.08), Float32(0.95)))


def _fx_noise_branch(mut dsl: ShaderDsl, inp: ImageEffectInputs) -> GpuVec3:
    var n = noise3d(dsl, dsl.vec3(inp.uv.x() * Float32(4.0), inp.uv.y() * Float32(4.0), inp.time))
    var c = dsl.var_vec3(inp.color)
    dsl.if_then(n.gt(Float32(0.5)))
    c.set(mix_vec3(inp.color, inp.previous, dsl.f32(0.5)))
    dsl.else_branch()
    c.set(inp.color * Float32(1.1))
    dsl.end_if()
    return c.get()


def test_surface_shader_noise_control_flow_and_detail_tex() raises:
    var sh = SurfaceShader("r4_noise_ctrl", _noise_branch_loop_shader)
    var ir = sh.compile_ir()
    assert_true(ir.is_portable)
    var wgsl = emit_wgsl(ir)
    var glsl = emit_glsl_es300(ir)
    assert_true(validate_wgsl_source(wgsl).valid)
    assert_true(validate_glsl_es300_source(glsl).valid)
    assert_true(_contains(wgsl, "inp.has_detail_tex"))
    assert_true(_contains(glsl, "inp.has_detail_tex"))


def test_image_effect_noise_branch_and_early_return() raises:
    var ir1 = compile_image_effect_ir(_fx_noise_branch, "r4_fx_branch")
    var w1 = emit_image_effect_wgsl(ir1)
    var g1 = emit_image_effect_glsl_es300(ir1)
    assert_true(validate_wgsl_source(w1).valid)
    assert_true(validate_glsl_es300_source(g1).valid)

    var ir2 = compile_image_effect_ir(_fx_temporal_grade, "r4_fx_ret")
    assert_true(validate_wgsl_source(emit_image_effect_wgsl(ir2)).valid)
    assert_true(validate_glsl_es300_source(emit_image_effect_glsl_es300(ir2)).valid)


def test_drone_spline_boundary_cases() raises:
    var p0 = DroneSplinePath("empty")
    var s0 = evaluate_drone_spline(p0, Float32(0.0))
    assert_true(isfinite(s0.pos.x) and isfinite(s0.forward.z))

    var p1 = DroneSplinePath("one")
    p1.keyframes.append(DroneKeyframe(0.0, Vec3(1.0, 2.0, 3.0), Vec3(1.0, 2.0, 3.0), 0.0, 55.0))
    var s1 = evaluate_drone_spline(p1, Float32(1.0))
    assert_true(isfinite(s1.pos.x) and isfinite(s1.forward.x) and isfinite(s1.right.x) and isfinite(s1.up.x))

    var p2 = DroneSplinePath("equal_t")
    p2.keyframes.append(DroneKeyframe(1.0, Vec3(0.0, 1.0, 2.0), Vec3(0.0, 1.0, 2.0), 0.0, 50.0))
    p2.keyframes.append(DroneKeyframe(1.0, Vec3(2.0, 1.0, 2.0), Vec3(0.0, 1.0, 0.0), 5.0, 60.0))
    var s2 = evaluate_drone_spline(p2, Float32(1.0))
    assert_true(isfinite(s2.pos.x) and isfinite(s2.forward.z))

    var st = Stage3D("r4_spline_bound", width=64, height=48, headless=True, tier=RENDER_TIER_0_HEADLESS_SIMD)
    assert_false(st.set_camera_spline(p0, duration_s=Float32(4.0)))
    assert_false(st.set_camera_spline(p2, duration_s=Float32(0.0)))
    assert_false(st.set_camera_spline(p2, duration_s=Float32(-1.0)))

    # Multi-shader & multi-effect recording
    var m1 = StageMaterial.surface_shader(SurfaceShader("sh_a", _wpo_multislot_shader))
    var m2 = StageMaterial.surface_shader(SurfaceShader("sh_b", _noise_branch_loop_shader))
    _ = st.add(box(1.0, 1.0, 1.0), m1, pos=Vec3(-1.0, 0.0, 0.0))
    _ = st.add(box(1.0, 1.0, 1.0), m2, pos=Vec3(1.0, 0.0, 0.0))
    assert_true(st.add_image_effect(_fx_temporal_grade, "fx_a"))
    assert_true(st.add_image_effect(_fx_noise_branch, "fx_b"))
    ref ren = st.app.resources.get_ptr[ScalableRenderer]().value()[]
    assert_equal(len(ren.cpu_surface_shaders), 2)
    assert_equal(len(ren.cpu_image_effects), 2)
    st.app.shutdown()


def test_web_detail_map_separation_and_markers() raises:
    # Verify MaterialAsset keeps detail_normal_slot distinct from emissive_slot
    var m_det = MaterialAsset()
    m_det.set_detail_normal_slot(3)
    assert_equal(Int(m_det.detail_normal_slot), 3)
    assert_equal(Int(m_det.emissive_slot), Int(BINDLESS_SLOT_NONE))

    var m_emi = MaterialAsset()
    m_emi.set_emissive_slot(5)
    assert_equal(Int(m_emi.emissive_slot), 5)
    assert_equal(Int(m_emi.detail_normal_slot), Int(BINDLESS_SLOT_NONE))

    # Verify web viewers bind detailMap (NOT draw.maps[3] / emissive_slot) to detail_tex
    var webgpu_js = String(unsafe_from_utf8=read_bytes("tools/sketch_webgpu.js"))
    assert_true(_contains(webgpu_js, "(detailMap > 0 ? 0.25 : 0.0)"))
    assert_true(_contains(webgpu_js, "item.detailMap || 0"))
    assert_true(_contains(webgpu_js, "(nxt.detailMap || 0) !== (item.detailMap || 0)"))
    assert_false(_contains(webgpu_js, "(maps[3] > 0 ? 0.25 : 0.0)"))

    var web_html = String(unsafe_from_utf8=read_bytes("tools/sketch_web.html"))
    assert_true(_contains(web_html, "flintMeta.draw_detail_maps"))
    assert_true(_contains(web_html, "(draw.detailMap || 0) !== 0"))
    assert_true(_contains(web_html, "const detId = draw.detailMap || 0;"))
    assert_false(_contains(web_html, "gl.uniform1i(u.hasDetail, (draw.maps[3] || 0) !== 0)"))

    var draws_js = String(unsafe_from_utf8=read_bytes("tools/sketch_draws.js"))
    assert_true(_contains(draws_js, "(a.detailMap || 0) === (b.detailMap || 0)"))


def main() raises:
    print("[Flint v5] R4 Web Shader, ImageEffect & Spline Parity Suite")
    test_surface_shader_wpo_multislot_transpilation()
    print("  [PASS] (1) SurfaceShader WPO + multi-slot textures WGSL & GLSL ES 3.00 transpilation")
    test_image_effect_wgsl_glsl_transpilation()
    print("  [PASS] (2) ImageEffect IR -> WGSL & GLSL ES 3.00 transpilation")
    test_stage_material_surface_shader_metadata()
    print("  [PASS] (3) StageMaterial.surface_shader WGSL/GLSL/params preservation")
    test_tier0_stage3d_spline_fx_bloom_and_water()
    print("  [PASS] (4) Tier-0 Stage3D spline, ImageEffect, bloom & water recording")
    test_surface_shader_noise_control_flow_and_detail_tex()
    print("  [PASS] (5) SurfaceShader noise/fbm/voronoi/triplanar/loops/if-else/detail_tex")
    test_image_effect_noise_branch_and_early_return()
    print("  [PASS] (6) ImageEffect noise+branch & early-return transpilation")
    test_drone_spline_boundary_cases()
    print("  [PASS] (7) DroneSplinePath boundary cases & multi-shader/effect registration")
    test_web_detail_map_separation_and_markers()
    print("  [PASS] (8) Web detailMap vs emissive_slot separation & viewer bindings")
