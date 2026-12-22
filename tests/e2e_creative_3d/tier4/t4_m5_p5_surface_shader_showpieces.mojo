# PHASES: m1,m2,m3,m5
"""Tier 4 Scenario 6: Phase 5 Exit — Animated SurfaceShader gallery (triplanar, voronoi, fresnel+palette) & hot-swap."""

from flint.core.math import Vec3
from flint.platform.os import env_flag
from flint.procedural.shapes import heightfield, icosahedron, sphere
from flint.render.material_graph import SurfaceMaterialOutputs
from flint.render.shader_dsl import (
    ShaderDsl,
    cosine_palette,
    fbm,
    fresnel,
    noise3d,
    smoothstep,
    triplanar,
    voronoi,
)
from flint.render.surface_shader import SurfaceShader, SurfaceShaderInputs
from flint.sketch import STAGE_MAT_SURFACE_SHADER, Stage3D, StageMaterial
from e2e_creative_3d.common import (
    CreativeSuiteRunner,
    assert_equal,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)


def _terrain_h(x: Float32, z: Float32) -> Float32:
    return Float32(0.45) * (x * Float32(0.15)) * (z * Float32(0.15))


def _default_outputs(mut dsl: ShaderDsl) -> SurfaceMaterialOutputs:
    return SurfaceMaterialOutputs(
        dsl.vec3_const(0.8, 0.8, 0.8),
        dsl.vec3_const(0.0, 0.0, 1.0),
        dsl.f32(0.5),
        dsl.f32(0.0),
        dsl.vec3_const(0.0, 0.0, 0.0),
        dsl.f32(1.0),
        dsl.f32(0.0),
        dsl.f32(0.1),
        dsl.vec3_const(0.0, 0.0, 0.0),
    )


def _triplanar_terrain_eval(
    mut dsl: ShaderDsl, inp: SurfaceShaderInputs
) -> SurfaceMaterialOutputs:
    var out = _default_outputs(dsl)
    var tri = triplanar(dsl, inp.world_pos, inp.normal, scale=dsl.f32(0.35))
    var n = fbm(dsl, inp.world_pos * dsl.f32(0.4), octaves=4)
    var micro = noise3d(dsl, inp.world_pos * dsl.f32(2.5))
    var rock_mask = smoothstep(dsl, dsl.f32(0.35), dsl.f32(0.75), inp.normal.y())
    var grass = dsl.vec3_const(0.16, 0.42, 0.18) * (dsl.f32(0.75) + dsl.f32(0.35) * n)
    var cliff = dsl.vec3_const(0.42, 0.38, 0.34) * (dsl.f32(0.70) + dsl.f32(0.30) * tri)
    out.base_color = cliff * (dsl.f32(1.0) - rock_mask) + grass * rock_mask
    out.roughness = dsl.f32(0.65) + dsl.f32(0.25) * micro
    return out


def _alien_crystal_eval(
    mut dsl: ShaderDsl, inp: SurfaceShaderInputs
) -> SurfaceMaterialOutputs:
    var out = _default_outputs(dsl)
    var cell = voronoi(dsl, inp.local_pos * dsl.f32(2.2) + dsl.vec3(inp.time * dsl.f32(0.35), dsl.f32(0.0), dsl.f32(0.0)))
    var pulse = smoothstep(dsl, dsl.f32(0.15), dsl.f32(0.65), cell)
    var rim = fresnel(dsl, inp.normal, inp.view_dir, power=dsl.f32(3.0))
    out.base_color = dsl.vec3_const(0.08, 0.24, 0.38) + dsl.vec3_const(0.25, 0.72, 0.85) * pulse
    out.emissive = dsl.vec3_const(0.20, 0.95, 0.88) * (pulse * dsl.f32(2.5) + rim * dsl.f32(1.8))
    out.roughness = dsl.f32(0.14)
    out.metallic = dsl.f32(0.15)
    return out


def _forcefield_v1_eval(
    mut dsl: ShaderDsl, inp: SurfaceShaderInputs
) -> SurfaceMaterialOutputs:
    var out = _default_outputs(dsl)
    var rim = fresnel(dsl, inp.normal, inp.view_dir, power=dsl.f32(2.4))
    var phase = inp.uv.y() * dsl.f32(3.0) + inp.time * dsl.f32(1.4) + rim
    var pal = cosine_palette(
        dsl,
        phase,
        a=dsl.vec3_const(0.5, 0.5, 0.5),
        b=dsl.vec3_const(0.5, 0.5, 0.5),
        c=dsl.vec3_const(1.0, 1.0, 1.0),
        d=dsl.vec3_const(0.0, 0.33, 0.67),
    )
    var band = smoothstep(dsl, dsl.f32(0.25), dsl.f32(0.85), rim)
    out.base_color = pal
    out.emissive = pal * (band * dsl.f32(4.2))
    out.roughness = dsl.f32(0.10)
    out.opacity = dsl.f32(0.45) + band * dsl.f32(0.50)
    return out


def _forcefield_v2_hotswap_eval(
    mut dsl: ShaderDsl, inp: SurfaceShaderInputs
) -> SurfaceMaterialOutputs:
    var out = _default_outputs(dsl)
    var rim = fresnel(dsl, inp.normal, inp.view_dir, power=dsl.f32(1.8))
    var phase = inp.uv.x() * dsl.f32(4.0) - inp.time * dsl.f32(2.0)
    var pal = cosine_palette(
        dsl,
        phase,
        a=dsl.vec3_const(0.55, 0.45, 0.35),
        b=dsl.vec3_const(0.45, 0.45, 0.45),
        c=dsl.vec3_const(1.0, 0.7, 0.4),
        d=dsl.vec3_const(0.0, 0.15, 0.20),
    )
    out.base_color = pal
    out.emissive = pal * (dsl.f32(1.8) + rim * dsl.f32(6.0))
    out.roughness = dsl.f32(0.08)
    return out


def main() raises:
    var runner = CreativeSuiteRunner("t4_m5_p5_surface_shader_showpieces")
    var tmp_dir = make_tmp_dir("t4_m5_shaders")
    var shot_t0 = tmp_dir + "/p5_gallery_t0.png"
    var shot_t1 = tmp_dir + "/p5_gallery_t1.png"
    var shot_hotswap = tmp_dir + "/p5_gallery_hotswap.png"

    try:
        var sh_terrain = SurfaceShader("triplanar_terrain", _triplanar_terrain_eval)
        var sh_crystal = SurfaceShader("alien_crystal", _alien_crystal_eval)
        var sh_field_v1 = SurfaceShader("forcefield", _forcefield_v1_eval)
        var sh_field_v2 = SurfaceShader("forcefield", _forcefield_v2_hotswap_eval)

        try:
            var spv_terrain = sh_terrain.compile_spirv()
            var spv_crystal = sh_crystal.compile_spirv()
            var spv_field = sh_field_v1.compile_spirv()
            assert_true(len(spv_terrain) >= 16, "terrain shader SPIR-V too small")
            assert_true(len(spv_crystal) >= 16, "crystal shader SPIR-V too small")
            assert_true(len(spv_field) >= 16, "forcefield shader SPIR-V too small")
            assert_equal(spv_terrain[0], UInt32(0x07230203), "terrain SPIR-V magic mismatch")
            assert_equal(spv_crystal[0], UInt32(0x07230203), "crystal SPIR-V magic mismatch")
            assert_equal(spv_field[0], UInt32(0x07230203), "forcefield SPIR-V magic mismatch")
            runner.pass_case("p5_surface_shader_spirv_compilation")
        except e:
            runner.fail_case("p5_surface_shader_spirv_compilation", String(e))

        var stage = Stage3D(
            "Phase 5 Exit - SurfaceShader Gallery",
            width=640,
            height=360,
            mood="neon_rain",
            headless=True,
        )
        try:
            if env_flag("FLINT_REQUIRE_GPU"):
                assert_true(stage.uses_vulkan(), "expected Vulkan Tier 2 renderer when FLINT_REQUIRE_GPU=1")

            var mat_terrain = StageMaterial.surface_shader(sh_terrain)
            var mat_crystal = StageMaterial.surface_shader(sh_crystal)
            var mat_field = StageMaterial.surface_shader(sh_field_v1)
            assert_equal(mat_terrain.kind, STAGE_MAT_SURFACE_SHADER)
            assert_equal(mat_crystal.kind, STAGE_MAT_SURFACE_SHADER)
            assert_equal(mat_field.kind, STAGE_MAT_SURFACE_SHADER)

            var ground = heightfield(Float32(16.0), Float32(12.0), nx=32, nz=24, height_fn=_terrain_h, smooth=True)
            var crystal = icosahedron(Float32(1.05), detail=2, smooth=False)
            var orb = sphere(Float32(1.15), segs=32, smooth=True)

            _ = stage.add(ground, mat_terrain, pos=Vec3(0.0, -0.4, 0.0))
            _ = stage.add(crystal, mat_crystal, pos=Vec3(-2.4, 1.35, 0.0))
            _ = stage.add(orb, mat_field, pos=Vec3(2.4, 1.35, 0.0))

            stage.sun(azimuth_deg=220.0, elevation_deg=28.0)
            _ = stage.point_light(Vec3(0.0, 3.2, 2.5), Vec3(0.5, 0.8, 1.0), intensity=16.0, radius=14.0)
            stage.set_camera(Vec3(0.0, 2.5, 7.2), Vec3(0.0, 1.1, 0.0), fov_deg=50.0)

            assert_true(stage.capture_shot(shot_t0), "capture_shot(t0) failed")
            _ = assert_png_valid_and_non_blank(
                shot_t0,
                min_width=320,
                min_height=180,
                min_distinct_colors=16,
                msg="Phase 5 shader gallery t0 PNG",
            )

            for _ in range(12):
                assert_true(stage.step(Float32(0.08)))
            assert_true(stage.capture_shot(shot_t1), "capture_shot(t1) failed")
            _ = assert_png_valid_and_non_blank(
                shot_t1,
                min_width=320,
                min_height=180,
                min_distinct_colors=16,
                msg="Phase 5 shader gallery t1 PNG",
            )
            assert_pngs_differ(
                shot_t0,
                shot_t1,
                min_diff_frac=0.01,
                tolerance=2,
                msg="animated SurfaceShader t0 vs t1 time progression",
            )
            runner.pass_case("p5_surface_shader_animated_gallery_render")
        except e:
            runner.fail_case("p5_surface_shader_animated_gallery_render", String(e))

        try:
            var ok_swap = stage.hotswap_surface_shader("forcefield", sh_field_v2)
            assert_true(ok_swap, "hotswap_surface_shader('forcefield', v2) returned False")
            assert_true(stage.capture_shot(shot_hotswap), "capture_shot(hotswap) failed")
            _ = assert_png_valid_and_non_blank(
                shot_hotswap,
                min_width=320,
                min_height=180,
                min_distinct_colors=16,
                msg="Phase 5 shader gallery post-hotswap PNG",
            )
            assert_pngs_differ(
                shot_t1,
                shot_hotswap,
                min_diff_frac=0.02,
                tolerance=2,
                msg="before vs after SurfaceShader live hot-swap diff",
            )
            runner.pass_case("p5_surface_shader_live_hotswap")
        except e:
            runner.fail_case("p5_surface_shader_live_hotswap", String(e))

        stage.app.shutdown()
    finally:
        rm_rf_tmp(tmp_dir)

    runner.finish()
