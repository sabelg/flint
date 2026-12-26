# PHASES: m1,m2,m3,m5
"""Tier 4 Scenario 11: Moonlit crystal cavern with SSS, iridescence, glass & SurfaceShader runes."""

from std.math import cos, sin
from flint.core.math import Vec3
from flint.procedural.shapes import (
    box,
    cylinder,
    displace,
    grid,
    icosahedron,
    taper,
    torus_knot,
)
from flint.procedural.textures import (
    mat_clay,
    mat_glass,
    mat_iridescent,
    mat_subsurface,
)
from flint.render.shader_dsl import (
    ShaderDsl,
    cosine_palette,
    fbm,
    fresnel,
    noise3d,
    smoothstep,
    voronoi,
)
from flint.render.surface_shader import (
    SurfaceShader,
    SurfaceShaderInputs,
    SurfaceShaderOutputs,
)
from flint.sketch import (
    STAGE_MAT_GLASS,
    STAGE_MAT_SURFACE_SHADER,
    Stage3D,
    StageMaterial,
)
from e2e_creative_3d.common.creative_test_utils import (
    CreativeSuiteRunner,
    assert_equal,
    assert_mesh_valid,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)


def _cavern_floor_displace(pos: Vec3, normal: Vec3) -> Vec3:
    var basin = (pos.x * pos.x + pos.z * pos.z) * Float32(0.015)
    var crag = sin(pos.x * Float32(1.4)) * cos(pos.z * Float32(1.3)) * Float32(0.32)
    return pos + normal * (basin + crag)


def _cavern_rock_displace(pos: Vec3, normal: Vec3) -> Vec3:
    var ridge = sin(pos.x * Float32(2.6) + pos.y * Float32(1.8)) * cos(pos.z * Float32(2.4)) * Float32(0.28)
    return pos + normal * ridge


def _rune_monolith_shader(mut dsl: ShaderDsl, inp: SurfaceShaderInputs) -> SurfaceShaderOutputs:
    var p_world = inp.world_pos * Float32(1.6)
    var p_local = inp.local_pos * Float32(2.5) + dsl.vec3(dsl.f32(0.0), inp.time * Float32(0.35), dsl.f32(0.0))

    var cell = voronoi(
        inp.uv * Float32(6.0)
        + dsl.vec2(inp.time * Float32(0.20), p_local.y() * Float32(0.35))
    )
    var rune_band = smoothstep(dsl.f32(0.18), dsl.f32(0.04), cell)
    var mist = fbm(p_world + dsl.vec3(inp.time * Float32(0.15), dsl.f32(0.0), dsl.f32(0.0)))
    var micro = noise3d(p_local * Float32(3.0))
    var rim = fresnel(inp.normal, inp.view_dir, Float32(3.2))

    var phase = inp.uv.y() + mist * Float32(0.45) + inp.time * Float32(0.25)
    var glow_tint = cosine_palette(
        phase,
        dsl.vec3_const(0.45, 0.55, 0.78),
        dsl.vec3_const(0.35, 0.35, 0.25),
        dsl.vec3_const(1.0, 1.0, 1.0),
        dsl.vec3_const(0.05, 0.25, 0.55),
    )

    var base_stone = dsl.vec3_const(0.12, 0.14, 0.20) + glow_tint * (micro * Float32(0.08))
    var emissive_glow = glow_tint * ((rune_band * Float32(4.2)) + (rim * Float32(1.8)))
    var rough = smoothstep(dsl.f32(0.0), dsl.f32(1.0), dsl.f32(0.75) - rune_band * Float32(0.45))

    return SurfaceShaderOutputs(
        base_color=base_stone,
        roughness=rough,
        metallic=dsl.f32(0.18),
        emissive=emissive_glow,
    )


def main() raises:
    var runner = CreativeSuiteRunner("t4_m5_crystal_cavern_sss")
    var tmp_dir = make_tmp_dir("t4_m5_crystal_cavern_sss")

    var m_floor = displace(grid(18.0, 18.0, nx=24, nz=24, smooth=True), _cavern_floor_displace)
    var m_rock_wall = displace(icosahedron(2.2, detail=2, smooth=True), _cavern_rock_displace)
    var m_pillar_rock = displace(box(1.8, 5.2, 1.8, bevel=0.15), _cavern_rock_displace)
    var m_monolith = taper(cylinder(0.55, 0.78, 3.2, segs=8, smooth=False), Float32(0.72))
    var m_knot = torus_knot(p=2, q=3, major_r=0.95, minor_r=0.22, segs=96, sides=14, smooth=True)
    var m_crystal = taper(icosahedron(0.85, detail=1, smooth=False), Float32(0.55))

    try:
        assert_mesh_valid(m_floor, min_vertices=100, min_triangles=100, msg="cavern_floor")
        assert_mesh_valid(m_rock_wall, min_vertices=32, min_triangles=32, msg="cavern_rock_wall")
        assert_mesh_valid(m_pillar_rock, min_vertices=12, min_triangles=12, msg="cavern_pillar")
        assert_mesh_valid(m_monolith, min_vertices=16, min_triangles=12, msg="rune_monolith")
        assert_mesh_valid(m_knot, min_vertices=128, min_triangles=128, msg="hero_torus_knot")
        assert_mesh_valid(m_crystal, min_vertices=12, min_triangles=12, msg="hero_crystal")
        runner.pass_case("crystal_cavern_meshes_valid")
    except e:
        runner.fail_case("crystal_cavern_meshes_valid", String(e))

    var stage = Stage3D(
        "Moonlit Crystal Cavern",
        width=320,
        height=180,
        mood="moonlit_fog",
        headless=True,
    )

    var mat_cavern_rock = mat_clay(Vec3(0.18, 0.21, 0.27), roughness=0.88)
    var mat_crystal_glass = mat_glass(Vec3(0.68, 0.90, 1.0), roughness=0.05, ior=1.58, thickness=0.65)
    var mat_crystal_irid = mat_iridescent(Vec3(0.45, 0.62, 0.96), roughness=0.14, strength=0.85)
    var mat_crystal_sss = mat_subsurface(
        Vec3(0.48, 0.78, 0.94),
        sss_color=Vec3(0.24, 0.92, 0.88),
        strength=0.85,
    )

    var rune_shader = SurfaceShader("arcane_rune_monolith", _rune_monolith_shader)
    var mat_monolith = StageMaterial.surface_shader(rune_shader)

    try:
        assert_equal(stage.active_mood(), String("moonlit_fog"), "active_mood must be moonlit_fog")
        assert_equal(mat_monolith.kind, STAGE_MAT_SURFACE_SHADER, "mat_monolith must be STAGE_MAT_SURFACE_SHADER")
        assert_equal(mat_crystal_glass.kind, STAGE_MAT_GLASS, "mat_crystal_glass must be STAGE_MAT_GLASS")
        assert_true(
            mat_crystal_sss.asset.subsurface_amount > Float32(0.0),
            "mat_crystal_sss subsurface_amount must be > 0",
        )
        assert_true(
            mat_crystal_irid.asset.iridescence > Float32(0.0),
            "mat_crystal_irid iridescence must be > 0",
        )
        runner.pass_case("crystal_cavern_materials_and_mood")
    except e:
        runner.fail_case("crystal_cavern_materials_and_mood", String(e))

    var cavern = stage.group("crystal_cavern")
    _ = stage.add(m_floor, mat_cavern_rock, pos=Vec3(0.0, 0.0, 0.0), parent=cavern)
    _ = stage.add(m_rock_wall, mat_cavern_rock, pos=Vec3(-5.8, 1.8, -4.2), scale=Vec3(1.5, 1.8, 1.3), parent=cavern)
    _ = stage.add(m_rock_wall, mat_cavern_rock, pos=Vec3(5.6, 1.6, -3.8), scale=Vec3(1.4, 1.7, 1.5), parent=cavern)
    _ = stage.add(m_pillar_rock, mat_cavern_rock, pos=Vec3(-4.2, 2.4, 2.2), parent=cavern)
    _ = stage.add(m_pillar_rock, mat_cavern_rock, pos=Vec3(4.5, 2.5, 1.8), parent=cavern)

    # Arcane rune monolith centerpiece with custom SurfaceShader
    _ = stage.add(m_monolith, mat_monolith, pos=Vec3(0.0, 1.65, 0.0), parent=cavern)

    # Hero crystal formations: glass, iridescent, and subsurface scattering
    _ = stage.add(
        m_knot,
        mat_crystal_irid,
        pos=Vec3(0.0, 3.8, 0.0),
        rot_deg=Vec3(24.0, 18.0, 0.0),
        parent=cavern,
    )
    _ = stage.add(
        m_crystal,
        mat_crystal_sss,
        pos=Vec3(-2.3, 1.3, 1.1),
        rot_deg=Vec3(12.0, 20.0, -18.0),
        scale=Vec3(0.9, 2.0, 0.9),
        parent=cavern,
    )
    _ = stage.add(
        m_crystal,
        mat_crystal_glass,
        pos=Vec3(2.2, 1.4, 0.8),
        rot_deg=Vec3(-14.0, -25.0, 16.0),
        scale=Vec3(0.85, 2.2, 0.85),
        parent=cavern,
    )
    _ = stage.add(
        m_crystal,
        mat_crystal_sss,
        pos=Vec3(1.5, 1.0, -1.9),
        rot_deg=Vec3(10.0, 45.0, 12.0),
        scale=Vec3(0.75, 1.6, 0.75),
        parent=cavern,
    )

    _ = stage.point_light(Vec3(0.0, 2.6, 0.8), Vec3(0.32, 0.82, 1.0), intensity=20.0, radius=14.0)
    _ = stage.point_light(Vec3(-2.2, 1.6, 1.2), Vec3(0.30, 1.0, 0.85), intensity=14.0, radius=10.0)
    _ = stage.spot_light(
        Vec3(3.5, 6.5, 4.5),
        Vec3(0.0, 1.8, 0.0),
        Vec3(0.68, 0.78, 1.0),
        intensity=26.0,
        radius=18.0,
        inner_deg=18.0,
        outer_deg=40.0,
    )

    try:
        stage.set_camera(Vec3(0.2, 3.0, 8.6), Vec3(0.0, 2.0, 0.0), fov_deg=52.0)
        _ = stage.step(Float32(1.0 / 60.0))
        var shot_t0 = tmp_dir + "/cavern_t0.png"
        assert_true(stage.capture_shot(shot_t0), "capture_shot cavern_t0 failed")
        _ = assert_png_valid_and_non_blank(
            shot_t0,
            min_width=320,
            min_height=180,
            min_distinct_colors=16,
            msg="cavern_t0",
        )

        # Advance time at the SAME camera pose to verify animated SurfaceShader progression
        for _ in range(30):
            _ = stage.step(Float32(1.0 / 30.0))
        var shot_t1 = tmp_dir + "/cavern_t1.png"
        assert_true(stage.capture_shot(shot_t1), "capture_shot cavern_t1 failed")
        _ = assert_png_valid_and_non_blank(
            shot_t1,
            min_width=320,
            min_height=180,
            min_distinct_colors=16,
            msg="cavern_t1",
        )
        assert_pngs_differ(
            shot_t0,
            shot_t1,
            min_diff_frac=0.005,
            tolerance=2,
            msg="cavern_t0 vs cavern_t1 (animated SurfaceShader at same camera)",
        )

        # Inspect a second camera angle
        stage.set_camera(Vec3(-5.8, 4.4, 6.2), Vec3(0.0, 2.1, 0.0), fov_deg=50.0)
        var shot_side = tmp_dir + "/cavern_side.png"
        assert_true(stage.capture_shot(shot_side), "capture_shot cavern_side failed")
        _ = assert_png_valid_and_non_blank(
            shot_side,
            min_width=320,
            min_height=180,
            min_distinct_colors=16,
            msg="cavern_side",
        )

        assert_pngs_differ(shot_t0, shot_side, min_diff_frac=0.05, tolerance=2, msg="cavern_t0 vs cavern_side")
        runner.pass_case("crystal_cavern_renders_and_views_differ")
    except e:
        runner.fail_case("crystal_cavern_renders_and_views_differ", String(e))

    stage.app.shutdown()
    rm_rf_tmp(tmp_dir)
    runner.finish()
