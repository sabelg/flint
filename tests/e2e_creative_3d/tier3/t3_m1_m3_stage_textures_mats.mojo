# PHASES: m1,m2,m3
"""Tier 3 Pairwise E2E Suite: Stage3D (M1) x Procedural Textures & Materials (M3) on Shapes (M2)."""

from std.ffi import external_call
from std.sys import argv
from e2e_creative_3d.common import (
    CreativeSuiteRunner,
    assert_approx,
    assert_equal,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)
from flint.core.math import Vec3
from flint.platform.os import env_flag
from flint.procedural.shapes import (
    box,
    capsule,
    cylinder,
    grid,
    icosahedron,
    sphere,
    torus,
    torus_knot,
)
from flint.procedural.textures import (
    TexCanvas,
    bake_pbr_maps,
    height_to_normal,
    mat_clay,
    mat_clearcoat,
    mat_emissive,
    mat_glass,
    mat_iridescent,
    mat_pbr,
    mat_subsurface,
    mat_toon,
)
from flint.sketch import Stage3D


def _assert_tex_slot(stage: Stage3D, slot: Int, label: String) raises:
    if stage.uses_vulkan():
        assert_true(slot >= 0 and slot <= 254, label + " bindless slot out of 0..254 budget")
    else:
        assert_equal(slot, -1, label + " Tier 0 upload must return -1")


def _run_cli_shots_mode():
    var stage = Stage3D(
        "Tier3 M1xM3 CLI Shots",
        width=320,
        height=180,
        mood="overcast_studio",
    )
    var canvas = TexCanvas(64, 64)
    canvas.checker(8)
    var nrm = height_to_normal(canvas, strength=Float32(1.5))
    var albedo_slot = canvas.upload(stage)
    var normal_slot = nrm.upload(stage)
    var mat = mat_pbr(
        Vec3(0.85, 0.72, 0.56),
        roughness=Float32(0.35),
        metallic=Float32(0.25),
        albedo_tex=albedo_slot,
        normal_tex=normal_slot,
    )
    _ = stage.add(grid(8.0, 8.0, 8, 8, True), mat_clay(Vec3(0.38, 0.40, 0.44)), pos=Vec3(0.0, -0.6, 0.0))
    _ = stage.add(sphere(0.85, 24, True), mat, pos=Vec3(0.0, 0.4, 0.0))
    stage.sun(Float32(45.0), Float32(35.0))
    stage.frame_all()
    stage.run()


def _case_1_moods_x_expressive_materials(tmp_dir: String) raises:
    var stage = Stage3D(
        "Case1 Moods x Expressive Mats",
        width=320,
        height=180,
        mood="golden_hour",
        headless=True,
    )
    try:
        if env_flag("FLINT_REQUIRE_GPU"):
            assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU requires Vulkan")

        var m_glass = mat_glass(Vec3(0.74, 0.94, 1.0), Float32(0.04), Float32(1.52), Float32(0.18))
        var m_toon = mat_toon(
            Vec3(0.88, 0.34, 0.24),
            Vec3(0.35, 0.20, 0.36),
            Vec3(0.95, 0.85, 0.55),
            Float32(2.0),
        )
        var m_sss = mat_subsurface(Vec3(0.82, 0.38, 0.32), Vec3(1.0, 0.28, 0.16), Float32(0.85))
        var m_irid = mat_iridescent(Vec3(0.22, 0.26, 0.34), Float32(0.18), Float32(1.0), Float32(460.0))
        var m_cc = mat_clearcoat(Vec3(0.75, 0.12, 0.16), Float32(0.28), Float32(0.95), Float32(0.05))
        var m_emit = mat_emissive(Vec3(0.25, 0.88, 1.0), Float32(5.5))
        var m_floor = mat_clay(Vec3(0.34, 0.34, 0.38))

        _ = stage.add(grid(12.0, 10.0, 12, 12, True), m_floor, pos=Vec3(0.0, -0.7, 0.0))
        _ = stage.add(sphere(0.65, 24, True), m_glass, pos=Vec3(-3.0, 0.2, 0.0))
        _ = stage.add(torus(0.55, 0.18, 24, 14, True), m_toon, pos=Vec3(-1.5, 0.2, 0.0))
        _ = stage.add(capsule(0.32, 0.85, 18, True), m_sss, pos=Vec3(0.0, 0.2, 0.0))
        _ = stage.add(torus_knot(2, 3, 0.45, 0.12, 64, 10, True), m_irid, pos=Vec3(1.5, 0.25, 0.0))
        _ = stage.add(icosahedron(0.55, 2, True), m_cc, pos=Vec3(3.0, 0.2, 0.0))
        _ = stage.add(cylinder(0.24, 0.24, 0.9, 18, True), m_emit, pos=Vec3(0.0, 0.4, -1.6))
        stage.frame_all(padding=1.15)

        var p_gold = tmp_dir + "/c1_golden_hour.png"
        var p_neon = tmp_dir + "/c1_neon_rain.png"
        var p_moon = tmp_dir + "/c1_moonlit_fog.png"
        var p_void = tmp_dir + "/c1_void_gallery.png"

        stage.mood("golden_hour")
        assert_true(stage.capture_shot(p_gold), "capture golden_hour")
        _ = assert_png_valid_and_non_blank(p_gold, 320, 180, 12, "golden_hour mats")

        stage.mood("neon_rain")
        assert_true(stage.capture_shot(p_neon), "capture neon_rain")
        _ = assert_png_valid_and_non_blank(p_neon, 320, 180, 12, "neon_rain mats")

        stage.mood("moonlit_fog")
        assert_true(stage.capture_shot(p_moon), "capture moonlit_fog")
        _ = assert_png_valid_and_non_blank(p_moon, 320, 180, 12, "moonlit_fog mats")

        stage.mood("void_gallery")
        assert_true(stage.capture_shot(p_void), "capture void_gallery")
        _ = assert_png_valid_and_non_blank(p_void, 320, 180, 12, "void_gallery mats")

        assert_pngs_differ(p_gold, p_neon, 0.02, 2, "golden_hour vs neon_rain expressive mats")
        assert_pngs_differ(p_moon, p_void, 0.02, 2, "moonlit_fog vs void_gallery expressive mats")
    finally:
        stage.app.shutdown()


def _case_2_texcanvas_bake_pbr_x_light_rig(tmp_dir: String) raises:
    var pedestal = box(2.4, 0.25, 2.4, 0.04, False)
    var orb = sphere(0.75, 28, True)
    var block = box(0.9, 1.1, 0.9, 0.06, False)

    var p_untex = tmp_dir + "/c2_untextured_dim.png"
    var stage_untex = Stage3D(
        "Case2 Untextured Dim",
        width=320,
        height=180,
        mood="void_gallery",
        headless=True,
    )
    try:
        var m_untex = mat_pbr(
            Vec3(0.88, 0.78, 0.68),
            roughness=Float32(0.45),
            metallic=Float32(0.15),
        )
        _ = stage_untex.add(pedestal, m_untex, pos=Vec3(0.0, -0.5, 0.0))
        _ = stage_untex.add(orb, m_untex, pos=Vec3(-0.9, 0.55, 0.0))
        _ = stage_untex.add(block, m_untex, pos=Vec3(0.9, 0.5, 0.2), rot_deg=Vec3(0.0, 28.0, 0.0))
        stage_untex.sun(Float32(20.0), Float32(8.0), Vec3(0.35, 0.40, 0.55), Float32(0.4))
        stage_untex.set_camera(Vec3(0.0, 1.8, 4.0), Vec3(0.0, 0.2, 0.0), fov_deg=50.0)
        assert_true(stage_untex.capture_shot(p_untex), "capture untextured dim rig")
        _ = assert_png_valid_and_non_blank(p_untex, 320, 180, 10, "untextured dim PNG")
    finally:
        stage_untex.app.shutdown()

    var stage = Stage3D(
        "Case2 BakePBR x LightRig",
        width=320,
        height=180,
        mood="void_gallery",
        headless=True,
    )
    try:
        if env_flag("FLINT_REQUIRE_GPU"):
            assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU requires Vulkan")

        var albedo_c = TexCanvas(128, 128)
        albedo_c.wood_grain(Float32(6.0), Float32(0.35), 42)
        var height_c = TexCanvas(128, 128)
        height_c.fbm(Float32(4.0), 4, Float32(0.5), Float32(2.0), 77)

        var baked = bake_pbr_maps(height_c, strength=Float32(2.5))
        var slot_alb = albedo_c.upload(stage)
        var slot_nrm = baked.normal.upload(stage)
        var slot_rgh = baked.roughness.upload(stage)

        _assert_tex_slot(stage, slot_alb, "albedo")
        _assert_tex_slot(stage, slot_nrm, "baked.normal")
        _assert_tex_slot(stage, slot_rgh, "baked.roughness")

        var m_baked = mat_pbr(
            Vec3(0.88, 0.78, 0.68),
            roughness=Float32(0.45),
            metallic=Float32(0.15),
            albedo_tex=slot_alb,
            normal_tex=slot_nrm,
            rough_tex=slot_rgh,
        )

        _ = stage.add(pedestal, m_baked, pos=Vec3(0.0, -0.5, 0.0))
        _ = stage.add(orb, m_baked, pos=Vec3(-0.9, 0.55, 0.0))
        _ = stage.add(block, m_baked, pos=Vec3(0.9, 0.5, 0.2), rot_deg=Vec3(0.0, 28.0, 0.0))

        stage.sun(Float32(20.0), Float32(8.0), Vec3(0.35, 0.40, 0.55), Float32(0.4))
        stage.set_camera(Vec3(0.0, 1.8, 4.0), Vec3(0.0, 0.2, 0.0), fov_deg=50.0)

        var p_dim = tmp_dir + "/c2_dim_rig.png"
        assert_true(stage.capture_shot(p_dim), "capture dim light rig")
        _ = assert_png_valid_and_non_blank(p_dim, 320, 180, 10, "dim PBR PNG")
        assert_pngs_differ(
            p_untex,
            p_dim,
            0.01,
            2,
            "baked procedural textures must visibly differ from untextured PBR",
        )

        # Now add dramatic multi-light rig: bright sun + warm point + cool spot
        stage.sun(Float32(52.0), Float32(34.0), Vec3(1.0, 0.92, 0.80), Float32(3.8))
        _ = stage.point_light(Vec3(-1.5, 2.2, 1.6), Vec3(1.0, 0.45, 0.15), Float32(22.0), Float32(10.0))
        _ = stage.spot_light(
            Vec3(2.4, 3.2, 2.0),
            Vec3(0.6, 0.4, 0.0),
            Vec3(0.25, 0.72, 1.0),
            Float32(28.0),
            Float32(12.0),
            Float32(18.0),
            Float32(35.0),
        )

        var p_lit = tmp_dir + "/c2_full_rig.png"
        assert_true(stage.capture_shot(p_lit), "capture full light rig")
        _ = assert_png_valid_and_non_blank(p_lit, 320, 180, 12, "lit PBR PNG")
        assert_pngs_differ(p_dim, p_lit, 0.03, 2, "sun + point + spot light rig should noticeably change PNG")
    finally:
        stage.app.shutdown()


def _case_3_water_particles_x_emissive(tmp_dir: String) raises:
    var stage = Stage3D(
        "Case3 Water Particles Emissive",
        width=320,
        height=180,
        mood="moonlit_fog",
        headless=True,
    )
    try:
        var m_beacon = mat_emissive(Vec3(1.0, 0.52, 0.16), Float32(7.0))
        var m_plasma = mat_emissive(Vec3(0.22, 0.82, 1.0), Float32(6.5))
        var m_stone = mat_clay(Vec3(0.32, 0.34, 0.38))

        _ = stage.add(box(4.5, 0.2, 4.5, 0.04, False), m_stone, pos=Vec3(0.0, -0.45, 0.0))
        _ = stage.add(cylinder(0.35, 0.45, 1.2, 18, True), m_stone, pos=Vec3(0.0, 0.25, 0.0))
        _ = stage.add(sphere(0.36, 20, True), m_beacon, pos=Vec3(0.0, 1.15, 0.0))
        _ = stage.add(torus(0.55, 0.10, 24, 12, True), m_plasma, pos=Vec3(-1.6, 0.8, 0.6))
        _ = stage.add(torus(0.55, 0.10, 24, 12, True), m_beacon, pos=Vec3(1.6, 0.8, -0.6))

        stage.water_plane(
            y=Float32(0.0),
            absorption=Vec3(0.30, 0.10, 0.04),
            wave_scale=Float32(0.6),
            foam=Float32(0.30),
            bounds_min_xz=(Float32(-10.0), Float32(-10.0)),
            bounds_max_xz=(Float32(10.0), Float32(10.0)),
        )
        _ = stage.particles("sparks", pos=Vec3(0.0, 1.2, 0.0), rate=Float32(36.0), scale=Float32(1.2))
        _ = stage.particles("fire", pos=Vec3(1.6, 0.9, -0.6), rate=Float32(28.0), scale=Float32(1.0))
        _ = stage.particles("plasma", pos=Vec3(-1.6, 0.9, 0.6), rate=Float32(28.0), scale=Float32(1.0))

        stage.frame_all(padding=1.15)
        for _ in range(10):
            assert_true(stage.step(Float32(1.0 / 60.0)), "particle/water simulation step failed")

        var out_png = tmp_dir + "/c3_water_particles.png"
        assert_true(stage.capture_shot(out_png), "capture water + particles PNG")
        _ = assert_png_valid_and_non_blank(out_png, 320, 180, 12, "water + particles + emissive PNG")
    finally:
        stage.app.shutdown()


def _case_4_tweaks_driving_materials_and_shots(tmp_dir: String) raises:
    var floor = grid(10.0, 10.0, 8, 8, True)
    var hero_mesh = torus_knot(2, 3, 0.72, 0.22, 64, 12, True)
    var p_a = tmp_dir + "/c4_mat_a.png"
    var p_b = tmp_dir + "/c4_mat_b.png"

    var stage_a = Stage3D(
        "Case4 Tweaks x Materials A",
        width=320,
        height=180,
        mood="overcast_studio",
        headless=True,
    )
    try:
        _ = stage_a.tweak_number("mat.roughness", Float32(0.15), Float32(0.05), Float32(0.95), Float32(0.05))
        _ = stage_a.tweak_number("mat.metallic", Float32(0.90), Float32(0.0), Float32(1.0), Float32(0.05))
        _ = stage_a.tweak_number("mat.emit", Float32(0.0), Float32(0.0), Float32(10.0), Float32(0.5))
        _ = stage_a.tweak_choice("mat.preset", ["brass_pbr", "neon_emissive", "cobalt_clearcoat"], 0)

        var preset_a = stage_a.tweak_option("mat.preset")
        assert_equal(preset_a, "brass_pbr")
        var m_a = mat_pbr(
            Vec3(0.88, 0.66, 0.28),
            roughness=stage_a.tweak_get("mat.roughness"),
            metallic=stage_a.tweak_get("mat.metallic"),
        )
        _ = stage_a.add(floor, mat_clay(Vec3(0.42, 0.42, 0.45)), pos=Vec3(0.0, -0.8, 0.0))
        _ = stage_a.add(hero_mesh, m_a, pos=Vec3(0.0, 0.3, 0.0))
        stage_a.set_camera(Vec3(0.0, 1.8, 3.8), Vec3(0.0, 0.2, 0.0), fov_deg=50.0)
        assert_true(stage_a.capture_shot(p_a), "capture initial tweaked material PNG")
        _ = assert_png_valid_and_non_blank(p_a, 320, 180, 10, "initial tweaked material PNG")
    finally:
        stage_a.app.shutdown()

    # Exact same scene & hero_mesh with TweakPanel overrides driving material change
    var stage_b = Stage3D(
        "Case4 Tweaks x Materials B",
        width=320,
        height=180,
        mood="overcast_studio",
        headless=True,
    )
    try:
        _ = stage_b.tweak_number("mat.roughness", Float32(0.15), Float32(0.05), Float32(0.95), Float32(0.05))
        _ = stage_b.tweak_number("mat.metallic", Float32(0.90), Float32(0.0), Float32(1.0), Float32(0.05))
        _ = stage_b.tweak_number("mat.emit", Float32(0.0), Float32(0.0), Float32(10.0), Float32(0.5))
        _ = stage_b.tweak_choice("mat.preset", ["brass_pbr", "neon_emissive", "cobalt_clearcoat"], 0)

        assert_true(stage_b.tweak_set("mat.roughness", Float32(0.75)))
        assert_true(stage_b.tweak_set("mat.metallic", Float32(0.05)))
        assert_true(stage_b.tweak_set("mat.emit", Float32(8.0)))
        assert_true(stage_b.tweak_set("mat.preset", Float32(1.0)))
        assert_approx(stage_b.tweak_get("mat.roughness"), Float32(0.75), Float32(0.01), "mat.roughness tweak_get mismatch")
        assert_approx(stage_b.tweak_get("mat.metallic"), Float32(0.05), Float32(0.01), "mat.metallic tweak_get mismatch")
        assert_approx(stage_b.tweak_get("mat.emit"), Float32(8.0), Float32(0.01), "mat.emit tweak_get mismatch")
        assert_equal(stage_b.tweak_option("mat.preset"), "neon_emissive")

        var m_b = mat_emissive(Vec3(0.18, 0.85, 1.0), stage_b.tweak_get("mat.emit"))
        _ = stage_b.add(floor, mat_clay(Vec3(0.42, 0.42, 0.45)), pos=Vec3(0.0, -0.8, 0.0))
        _ = stage_b.add(hero_mesh, m_b, pos=Vec3(0.0, 0.3, 0.0))
        stage_b.set_camera(Vec3(0.0, 1.8, 3.8), Vec3(0.0, 0.2, 0.0), fov_deg=50.0)
        assert_true(stage_b.capture_shot(p_b), "capture updated tweaked material PNG")
        _ = assert_png_valid_and_non_blank(p_b, 320, 180, 10, "updated tweaked material PNG")
    finally:
        stage_b.app.shutdown()

    assert_pngs_differ(
        p_a,
        p_b,
        0.02,
        2,
        "TweakPanel-driven material change on same mesh must produce distinct PNG",
    )

    # Verify --shots --out CLI path with TexCanvas + mat_pbr
    var cli_png = tmp_dir + "/c4_cli_tex_shots.png"
    var exe = String(argv()[0])
    var cmd = "'" + exe + "' --shots --out '" + cli_png + "' >/dev/null 2>&1"
    var rc = Int(external_call["system", Int32](cmd.as_c_string_span()))
    assert_equal(rc, 0, "self --shots --out failed for textures+mats")
    _ = assert_png_valid_and_non_blank(cli_png, 320, 180, 10, "CLI --shots --out texture PNG")


def main() raises:
    var args = argv()
    for i in range(1, len(args)):
        if String(args[i]) == "--shots":
            _run_cli_shots_mode()
            return

    var runner = CreativeSuiteRunner("t3_m1_m3_stage_textures_mats")
    var tmp_dir = make_tmp_dir("t3_m1_m3")
    try:
        try:
            _case_1_moods_x_expressive_materials(tmp_dir)
            runner.pass_case("t3_m1_m3_moods_x_expressive_materials")
        except e:
            runner.fail_case("t3_m1_m3_moods_x_expressive_materials", String(e))

        try:
            _case_2_texcanvas_bake_pbr_x_light_rig(tmp_dir)
            runner.pass_case("t3_m1_m3_texcanvas_bake_pbr_x_light_rig")
        except e:
            runner.fail_case("t3_m1_m3_texcanvas_bake_pbr_x_light_rig", String(e))

        try:
            _case_3_water_particles_x_emissive(tmp_dir)
            runner.pass_case("t3_m1_m3_water_particles_x_emissive")
        except e:
            runner.fail_case("t3_m1_m3_water_particles_x_emissive", String(e))

        try:
            _case_4_tweaks_driving_materials_and_shots(tmp_dir)
            runner.pass_case("t3_m1_m3_tweaks_driving_materials_and_shots")
        except e:
            runner.fail_case("t3_m1_m3_tweaks_driving_materials_and_shots", String(e))
    finally:
        rm_rf_tmp(tmp_dir)

    runner.finish()
