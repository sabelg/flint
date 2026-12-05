# PHASES: m1,m2,m3,m5
"""Tier 3 Pairwise E2E Suite: SurfaceShader (M5) x Stage3D Moods, Time, Coexistence & Hot-Swap."""

from e2e_creative_3d.common import (
    CreativeSuiteRunner,
    assert_equal,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)
from flint.core.math import Vec3
from flint.platform.os import env_flag
from flint.procedural.shapes import box, grid, icosahedron, sphere, torus, torus_knot
from flint.procedural.textures import mat_clay, mat_glass, mat_pbr
from flint.render.aaa_visbuffer import AAA_MAX_BINDLESS
from flint.render.material_graph import BIND_AAA_BINDLESS_TEX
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


def _eval_fbm_voronoi_shader(
    mut dsl: ShaderDsl, inp: SurfaceShaderInputs
) -> SurfaceShaderOutputs:
    var p = inp.world_pos * Float32(1.6) + inp.local_pos * Float32(0.5)
    var n = noise3d(p)
    var f = fbm(p, octaves=4)
    var v = voronoi(inp.uv * Float32(4.0))
    var band = smoothstep(
        dsl.f32(-0.2),
        dsl.f32(0.8),
        n * Float32(0.4) + f * Float32(0.4) + v * Float32(0.2),
    )
    var base = cosine_palette(
        band,
        dsl.vec3_const(0.45, 0.50, 0.55),
        dsl.vec3_const(0.40, 0.35, 0.35),
        dsl.vec3_const(1.0, 0.9, 0.7),
        dsl.vec3_const(0.0, 0.20, 0.45),
    )
    var rim = fresnel(inp.normal, inp.view_dir, power=2.5)
    var col = base + dsl.vec3_const(0.25, 0.65, 0.95) * (rim * Float32(0.35))
    return SurfaceShaderOutputs(
        base_color=col,
        roughness=dsl.f32(0.30),
        metallic=dsl.f32(0.15),
    )


def _eval_fresnel_palette_time_shader(
    mut dsl: ShaderDsl, inp: SurfaceShaderInputs
) -> SurfaceShaderOutputs:
    var f = fresnel(inp.normal, inp.view_dir, power=3.0)
    var v = voronoi(inp.uv * Float32(6.0) + dsl.vec2(inp.time * Float32(0.3), dsl.f32(0.0)))
    var t = f + v * Float32(0.25) + sin_f(inp.time * Float32(2.5)) * Float32(0.5)
    var col = cosine_palette(
        t,
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(0.5, 0.5, 0.5),
        dsl.vec3_const(1.0, 1.0, 1.0),
        dsl.vec3_const(0.0, 0.33, 0.67),
    )
    return SurfaceShaderOutputs(
        base_color=col,
        roughness=dsl.f32(0.18),
        metallic=dsl.f32(0.25),
        emissive=col * (f * Float32(2.2)),
        clearcoat=dsl.f32(0.35),
    )


def _eval_hotswap_alt_shader(
    mut dsl: ShaderDsl, inp: SurfaceShaderInputs
) -> SurfaceShaderOutputs:
    var p = inp.local_pos * Float32(2.4) + inp.world_pos * Float32(0.8)
    var n = noise3d(p)
    var band = smoothstep(dsl.f32(0.0), dsl.f32(0.35), n)
    var hot_col = dsl.vec3_const(0.95, 0.16, 0.12) * band + dsl.vec3_const(0.98, 0.85, 0.18) * (
        dsl.f32(1.0) - band
    )
    return SurfaceShaderOutputs(
        base_color=hot_col,
        roughness=dsl.f32(0.14),
        metallic=dsl.f32(0.75),
        emissive=hot_col * Float32(1.4),
    )


def _verify_triplanar_and_dsl_math_spirv() raises:
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=8,
        group_height=8,
        push_words=8,
        enable_bindless=True,
    )
    var b_out = dsl.buffer[1](0)
    var bindless = dsl.bindless_tex2d(BIND_AAA_BINDLESS_TEX, AAA_MAX_BINDLESS)
    var gx = dsl.global_id_x()
    var gy = dsl.global_id_y()
    var uv = dsl.vec2(gx.to_f32() * Float32(0.01), gy.to_f32() * Float32(0.01))
    var p3 = dsl.vec3(uv.x(), uv.y(), dsl.push_f32(0))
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
    b_out.store_f32(gx, (pal.x() + tri.y() + s_fre) * Float32(0.25))

    var spv = dsl.finish()
    var rep = validate_spirv_module(spv)
    assert_true(rep.valid, "shader_dsl triplanar/math SPIR-V invalid")


def _case_1_surfaceshader_x_moods(tmp_dir: String) raises:
    _verify_triplanar_and_dsl_math_spirv()

    var shader = SurfaceShader("fbm_voronoi", _eval_fbm_voronoi_shader)
    var spv = shader.compile_spirv()
    var rep = validate_spirv_module(spv)
    assert_true(rep.valid, "SurfaceShader SPIR-V validation failed")

    var stage = Stage3D(
        "Case1 SurfaceShader x Moods",
        width=320,
        height=180,
        mood="golden_hour",
        headless=True,
    )
    try:
        if env_flag("FLINT_REQUIRE_GPU"):
            assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU requires Vulkan")

        var mat_sh = StageMaterial.surface_shader(shader)
        assert_equal(mat_sh.kind, STAGE_MAT_SURFACE_SHADER)
        var mat_ground = mat_clay(Vec3(0.32, 0.34, 0.36))

        _ = stage.add(grid(10.0, 10.0, 10, 10, True), mat_ground, pos=Vec3(0.0, -0.7, 0.0))
        _ = stage.add(sphere(0.85, 28, True), mat_sh, pos=Vec3(-1.0, 0.35, 0.0))
        _ = stage.add(torus_knot(2, 3, 0.65, 0.18, 72, 12, True), mat_sh, pos=Vec3(1.1, 0.45, 0.0))
        stage.frame_all(padding=1.15)

        var p_gold = tmp_dir + "/c1_shader_golden_hour.png"
        assert_true(stage.capture_shot(p_gold), "capture golden_hour shader PNG")
        _ = assert_png_valid_and_non_blank(p_gold, 320, 180, 12, "golden_hour shader PNG")

        stage.mood("neon_rain")
        var p_neon = tmp_dir + "/c1_shader_neon_rain.png"
        assert_true(stage.capture_shot(p_neon), "capture neon_rain shader PNG")
        _ = assert_png_valid_and_non_blank(p_neon, 320, 180, 12, "neon_rain shader PNG")

        assert_pngs_differ(
            p_gold,
            p_neon,
            0.02,
            2,
            "SurfaceShader under golden_hour vs neon_rain must differ",
        )
    finally:
        stage.app.shutdown()


def _case_2_surfaceshader_fresnel_palette_time(tmp_dir: String) raises:
    var stage = Stage3D(
        "Case2 SurfaceShader Time Animation",
        width=320,
        height=180,
        mood="void_gallery",
        headless=True,
    )
    try:
        var shader = SurfaceShader("fresnel_palette_time", _eval_fresnel_palette_time_shader)
        var mat_anim = StageMaterial.surface_shader(shader)
        assert_equal(mat_anim.kind, STAGE_MAT_SURFACE_SHADER)

        _ = stage.add(grid(10.0, 10.0, 8, 8, True), mat_clay(Vec3(0.24, 0.25, 0.28)), pos=Vec3(0.0, -0.8, 0.0))
        _ = stage.add(sphere(0.95, 32, True), mat_anim, pos=Vec3(0.0, 0.35, 0.0))
        _ = stage.point_light(Vec3(2.0, 2.5, 2.5), Vec3(1.0, 0.96, 0.92), Float32(18.0), Float32(12.0))
        stage.frame_all(padding=1.15)

        var p_t1 = tmp_dir + "/c2_shader_t1.png"
        assert_true(stage.capture_shot(p_t1), "capture t1 shader PNG")
        _ = assert_png_valid_and_non_blank(p_t1, 320, 180, 12, "shader t1 PNG")

        # Advance stage time significantly to shift cosine_palette + voronoi phase
        for _ in range(24):
            assert_true(stage.step(Float32(0.04)), "time step failed")

        var p_t2 = tmp_dir + "/c2_shader_t2.png"
        assert_true(stage.capture_shot(p_t2), "capture t2 shader PNG")
        _ = assert_png_valid_and_non_blank(p_t2, 320, 180, 12, "shader t2 PNG")
        assert_pngs_differ(
            p_t1,
            p_t2,
            0.005,
            2,
            "time-driven SurfaceShader must differ between t1 and t2",
        )
    finally:
        stage.app.shutdown()


def _case_3_surfaceshader_coexists_with_glass_and_pbr(tmp_dir: String) raises:
    var stage = Stage3D(
        "Case3 SurfaceShader + Glass + PBR",
        width=320,
        height=180,
        mood="overcast_studio",
        headless=True,
    )
    try:
        var shader = SurfaceShader("coexist_shader", _eval_fbm_voronoi_shader)
        var mat_sh = StageMaterial.surface_shader(shader)
        var m_glass = mat_glass(Vec3(0.75, 0.95, 1.0), Float32(0.04), Float32(1.52), Float32(0.15))
        var m_pbr = mat_pbr(Vec3(0.84, 0.62, 0.28), roughness=Float32(0.24), metallic=Float32(0.88))
        var m_floor = mat_clay(Vec3(0.36, 0.36, 0.40))

        _ = stage.add(grid(12.0, 10.0, 10, 10, True), m_floor, pos=Vec3(0.0, -0.75, 0.0))
        _ = stage.add(box(0.8, 0.8, 0.8, 0.05, False), m_pbr, pos=Vec3(-1.8, 0.15, 0.0))
        _ = stage.add(icosahedron(0.72, 2, True), mat_sh, pos=Vec3(0.0, 0.25, 0.0))
        _ = stage.add(torus(0.58, 0.18, 24, 14, True), m_glass, pos=Vec3(1.8, 0.20, 0.0))
        stage.sun(Float32(45.0), Float32(34.0))
        stage.frame_all(padding=1.15)

        var out_png = tmp_dir + "/c3_coexistence.png"
        assert_true(stage.capture_shot(out_png), "capture coexistence PNG")
        _ = assert_png_valid_and_non_blank(out_png, 320, 180, 12, "SurfaceShader + glass + PBR PNG")
    finally:
        stage.app.shutdown()


def _case_4_surfaceshader_live_hotswap(tmp_dir: String) raises:
    var ground_mesh = grid(10.0, 10.0, 8, 8, True)
    var hero_mesh = sphere(0.95, 28, True)
    var p_ctrl_v1 = tmp_dir + "/c4_ctrl_v1.png"

    var stage_ctrl = Stage3D(
        "Case4 SurfaceShader Control",
        width=320,
        height=180,
        mood="overcast_studio",
        headless=True,
    )
    try:
        var shader_ctrl = SurfaceShader("hotswap_mat", _eval_fbm_voronoi_shader)
        var mat_ctrl = StageMaterial.surface_shader(shader_ctrl)
        _ = stage_ctrl.register_material(mat_ctrl)
        _ = stage_ctrl.add(ground_mesh, mat_clay(Vec3(0.34, 0.35, 0.38)), pos=Vec3(0.0, -0.75, 0.0))
        _ = stage_ctrl.add(hero_mesh, mat_ctrl, pos=Vec3(0.0, 0.35, 0.0))
        stage_ctrl.frame_all(padding=1.15)

        var p_ctrl_pre = tmp_dir + "/c4_ctrl_pre.png"
        assert_true(stage_ctrl.capture_shot(p_ctrl_pre), "capture control pre PNG")
        assert_true(stage_ctrl.step(Float32(1.0 / 60.0)), "control step failed")
        assert_true(stage_ctrl.capture_shot(p_ctrl_v1), "capture control v1 PNG")
        _ = assert_png_valid_and_non_blank(p_ctrl_v1, 320, 180, 12, "control v1 PNG")
    finally:
        stage_ctrl.app.shutdown()

    var stage = Stage3D(
        "Case4 SurfaceShader Live HotSwap",
        width=320,
        height=180,
        mood="overcast_studio",
        headless=True,
    )
    try:
        if env_flag("FLINT_REQUIRE_GPU"):
            assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU requires Vulkan")

        var shader_v1 = SurfaceShader("hotswap_mat", _eval_fbm_voronoi_shader)
        var mat_sh = StageMaterial.surface_shader(shader_v1)
        var reg_id = stage.register_material(mat_sh)
        if stage.uses_vulkan():
            assert_true(mat_sh.shader_id >= 0, "register_material must populate shader_id on Vulkan")
        var target_id = mat_sh.shader_id if mat_sh.shader_id >= 0 else reg_id

        _ = stage.add(ground_mesh, mat_clay(Vec3(0.34, 0.35, 0.38)), pos=Vec3(0.0, -0.75, 0.0))
        _ = stage.add(hero_mesh, mat_sh, pos=Vec3(0.0, 0.35, 0.0))
        stage.frame_all(padding=1.15)

        var p_pre = tmp_dir + "/c4_pre_hotswap.png"
        assert_true(stage.capture_shot(p_pre), "capture pre-hotswap PNG")
        _ = assert_png_valid_and_non_blank(p_pre, 320, 180, 12, "pre-hotswap PNG")

        var shader_v2 = SurfaceShader("hotswap_mat", _eval_hotswap_alt_shader)
        var rend_opt = stage.app.resources.get_ptr_mut[ScalableRenderer]()
        assert_true(Bool(rend_opt), "ScalableRenderer must exist on Stage3D")
        var swapped = rend_opt.value()[unsafe_offset=0].hotswap_surface_shader(target_id, shader_v2)
        if stage.uses_vulkan():
            assert_true(swapped, "hotswap_surface_shader must succeed on Vulkan Stage3D")

        assert_true(stage.step(Float32(1.0 / 60.0)), "step after shader hot-swap failed")
        var p_post = tmp_dir + "/c4_post_hotswap.png"
        assert_true(stage.capture_shot(p_post), "capture post-hotswap PNG")
        _ = assert_png_valid_and_non_blank(p_post, 320, 180, 12, "post-hotswap PNG")
        if stage.uses_vulkan() or swapped:
            assert_pngs_differ(
                p_ctrl_v1,
                p_post,
                0.005,
                8,
                "hot-swapped SurfaceShader must differ from identical-frame v1 control",
            )
            assert_pngs_differ(
                p_pre,
                p_post,
                0.005,
                8,
                "hot-swapped SurfaceShader must produce distinct PNG",
            )
    finally:
        stage.app.shutdown()


def main() raises:
    var runner = CreativeSuiteRunner("t3_m5_shader_stage_combos")
    var tmp_dir = make_tmp_dir("t3_m5")
    try:
        try:
            _case_1_surfaceshader_x_moods(tmp_dir)
            runner.pass_case("t3_m5_surfaceshader_x_moods")
        except e:
            runner.fail_case("t3_m5_surfaceshader_x_moods", String(e))

        try:
            _case_2_surfaceshader_fresnel_palette_time(tmp_dir)
            runner.pass_case("t3_m5_surfaceshader_fresnel_palette_time")
        except e:
            runner.fail_case("t3_m5_surfaceshader_fresnel_palette_time", String(e))

        try:
            _case_3_surfaceshader_coexists_with_glass_and_pbr(tmp_dir)
            runner.pass_case("t3_m5_surfaceshader_coexists_with_glass_and_pbr")
        except e:
            runner.fail_case("t3_m5_surfaceshader_coexists_with_glass_and_pbr", String(e))

        try:
            _case_4_surfaceshader_live_hotswap(tmp_dir)
            runner.pass_case("t3_m5_surfaceshader_live_hotswap")
        except e:
            runner.fail_case("t3_m5_surfaceshader_live_hotswap", String(e))
    finally:
        rm_rf_tmp(tmp_dir)

    runner.finish()
