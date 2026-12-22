# PHASES: m1,m2
"""Tier 3 Pairwise E2E Suite: Stage3D (M1) x Procedural Shapes & Scatter (M2)."""

from std.collections import List
from std.ffi import external_call
from std.math import cos, sin
from std.sys import argv
from e2e_creative_3d.common import (
    CreativeSuiteRunner,
    assert_equal,
    assert_false,
    assert_mesh_valid,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.platform.os import env_flag
from flint.procedural.shapes import (
    bend,
    box,
    capsule,
    cone,
    cylinder,
    disc,
    displace,
    extrude,
    grid,
    heightfield,
    icosahedron,
    lathe,
    merge,
    recompute_normals,
    sphere,
    subdivide,
    taper,
    torus,
    torus_knot,
    tube,
    tube_var,
    twist,
)
from flint.scene.transform_hierarchy import GlobalTransform
from flint.sketch import Stage3D, StageMaterial


def _var_tube_radius(t: Float32) -> Float32:
    return Float32(0.08) + Float32(0.06) * sin(t * Float32(3.14159))


def _terrain_height(x: Float32, z: Float32) -> Float32:
    var r2 = x * x + z * z
    var basin = Float32(-0.65) if r2 < Float32(14.0) else Float32(0.35)
    return (
        basin
        + Float32(0.45) * sin(x * Float32(0.35)) * cos(z * Float32(0.30))
        + Float32(0.18) * cos((x + z) * Float32(0.6))
    )


def _ridge_disp(pos: Vec3, normal: Vec3) -> Vec3:
    var bump = Float32(0.08) * sin(pos.y * Float32(4.0) + pos.x * Float32(3.0))
    return pos + normal * bump


def _on_tweak_frame(mut stage: Stage3D, _dt: Float32):
    var chosen = stage.tweak_option("scene.mood")
    if chosen.byte_length() > 0 and chosen != stage.active_mood():
        stage.mood(chosen)
    if stage.tweak_on("scene.spin_sun"):
        var az = stage.tweak_get("sun.azimuth")
        var el = stage.tweak_get("sun.elevation")
        stage.sun(az, el)


def _run_cli_shots_mode():
    var stage = Stage3D(
        "Tier3 M1xM2 CLI Shots",
        width=320,
        height=180,
        mood="golden_hour",
    )
    var ground_mat = StageMaterial.pbr(Vec3(0.42, 0.48, 0.36), roughness=0.8)
    var hero_mat = StageMaterial.pbr(Vec3(0.82, 0.52, 0.24), roughness=0.3, metallic=0.65)
    var terrain = heightfield(10.0, 10.0, 16, 16, _terrain_height, True)
    _ = stage.add(terrain, ground_mat, pos=Vec3(0.0, -0.3, 0.0))
    _ = stage.add(torus_knot(2, 3, 0.9, 0.22, 64, 10, True), hero_mat, pos=Vec3(0.0, 1.1, 0.0))
    stage.sun(Float32(40.0), Float32(28.0))
    stage.frame_all()
    stage.run()


def _case_1_moods_x_primitives_and_splines(tmp_dir: String) raises:
    var profile = List[Vec2]()
    profile.append(Vec2(Float32(0.35), Float32(0.0)))
    profile.append(Vec2(Float32(0.45), Float32(0.35)))
    profile.append(Vec2(Float32(0.22), Float32(0.75)))
    profile.append(Vec2(Float32(0.30), Float32(1.1)))

    var poly = List[Vec2]()
    poly.append(Vec2(Float32(-0.4), Float32(-0.4)))
    poly.append(Vec2(Float32(0.4), Float32(-0.4)))
    poly.append(Vec2(Float32(0.5), Float32(0.15)))
    poly.append(Vec2(Float32(0.0), Float32(0.5)))
    poly.append(Vec2(Float32(-0.5), Float32(0.15)))

    var pts = List[Vec3]()
    pts.append(Vec3(Float32(-1.2), Float32(0.2), Float32(0.0)))
    pts.append(Vec3(Float32(-0.4), Float32(0.9), Float32(0.4)))
    pts.append(Vec3(Float32(0.4), Float32(0.5), Float32(-0.4)))
    pts.append(Vec3(Float32(1.2), Float32(1.1), Float32(0.1)))

    var m_box = box(0.8, 0.8, 0.8, 0.05, False)
    var m_sph = sphere(0.5, 20, True)
    var m_ico = icosahedron(0.48, 2, True)
    var m_cyl = cylinder(0.32, 0.42, 1.0, 20, True)
    var m_con = cone(0.45, 1.0, 20, True)
    var m_tor = torus(0.55, 0.18, 24, 14, True)
    var m_tkn = torus_knot(2, 3, 0.48, 0.12, 64, 10, True)
    var m_cap = capsule(0.30, 0.85, 16, True)
    var m_dsc = disc(0.65, 24, True)
    var m_grd = grid(8.0, 8.0, 12, 12, True)
    var m_lat = lathe(profile, 20, True)
    var m_ext = extrude(poly, 0.45, 0.04, False)
    var m_tub = tube(pts, 0.10)
    var m_tbv = tube_var(pts, _var_tube_radius)

    assert_mesh_valid(m_box, 8, 12, True, True, "box")
    assert_mesh_valid(m_sph, 20, 20, True, True, "sphere")
    assert_mesh_valid(m_ico, 12, 20, True, True, "icosahedron")
    assert_mesh_valid(m_cyl, 20, 20, True, True, "cylinder")
    assert_mesh_valid(m_con, 16, 16, True, True, "cone")
    assert_mesh_valid(m_tor, 40, 40, True, True, "torus")
    assert_mesh_valid(m_tkn, 60, 60, True, True, "torus_knot")
    assert_mesh_valid(m_cap, 20, 20, True, True, "capsule")
    assert_mesh_valid(m_dsc, 12, 12, True, True, "disc")
    assert_mesh_valid(m_grd, 25, 32, True, True, "grid")
    assert_mesh_valid(m_lat, 20, 20, True, True, "lathe")
    assert_mesh_valid(m_ext, 10, 8, True, True, "extrude")
    assert_mesh_valid(m_tub, 24, 24, True, True, "tube")
    assert_mesh_valid(m_tbv, 24, 24, True, True, "tube_var")

    var stage = Stage3D(
        "Case1 Moods x Shapes",
        width=320,
        height=180,
        mood="golden_hour",
        headless=True,
    )
    try:
        if env_flag("FLINT_REQUIRE_GPU"):
            assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU requires Vulkan")

        var mat_clay_a = StageMaterial.pbr(Vec3(0.76, 0.48, 0.34), roughness=0.55, metallic=0.05)
        var mat_metal = StageMaterial.pbr(Vec3(0.84, 0.68, 0.36), roughness=0.24, metallic=0.88)
        var mat_teal = StageMaterial.pbr(Vec3(0.22, 0.64, 0.68), roughness=0.38, metallic=0.15)
        var mat_floor = StageMaterial.pbr(Vec3(0.32, 0.34, 0.38), roughness=0.82, metallic=0.0)

        _ = stage.add(m_grd, mat_floor, pos=Vec3(0.0, -0.6, 0.0))
        _ = stage.add(m_box, mat_clay_a, pos=Vec3(-3.2, 0.0, -1.5))
        _ = stage.add(m_sph, mat_metal, pos=Vec3(-1.6, 0.1, -1.5))
        _ = stage.add(m_ico, mat_teal, pos=Vec3(0.0, 0.1, -1.5))
        _ = stage.add(m_cyl, mat_clay_a, pos=Vec3(1.6, 0.1, -1.5))
        _ = stage.add(m_con, mat_metal, pos=Vec3(3.2, 0.1, -1.5))
        _ = stage.add(m_tor, mat_teal, pos=Vec3(-2.6, 0.2, 0.4))
        _ = stage.add(m_tkn, mat_metal, pos=Vec3(-0.8, 0.3, 0.4))
        _ = stage.add(m_cap, mat_clay_a, pos=Vec3(1.0, 0.2, 0.4))
        _ = stage.add(m_dsc, mat_teal, pos=Vec3(2.6, -0.4, 0.4))
        _ = stage.add(m_lat, mat_metal, pos=Vec3(-2.2, -0.5, 2.0))
        _ = stage.add(m_ext, mat_clay_a, pos=Vec3(-0.4, 0.1, 2.0))
        _ = stage.add(m_tub, mat_teal, pos=Vec3(1.4, 0.1, 2.0))
        _ = stage.add(m_tbv, mat_metal, pos=Vec3(3.0, 0.1, 2.0))
        stage.frame_all(padding=1.15)

        var moods: List[String] = [
            "golden_hour",
            "overcast_studio",
            "neon_rain",
            "moonlit_fog",
            "stylized_meadow",
            "void_gallery",
        ]
        var png_paths = List[String]()
        for i in range(len(moods)):
            var mood_name = moods[i]
            stage.mood(mood_name)
            assert_equal(stage.active_mood(), mood_name, "active_mood mismatch")
            var out_png = tmp_dir + "/c1_" + mood_name + ".png"
            assert_true(stage.capture_shot(out_png), "capture_shot failed for " + mood_name)
            _ = assert_png_valid_and_non_blank(out_png, 320, 180, 12, "mood " + mood_name)
            png_paths.append(out_png)

        assert_pngs_differ(png_paths[0], png_paths[2], 0.02, 2, "golden_hour vs neon_rain")
        assert_pngs_differ(png_paths[1], png_paths[3], 0.02, 2, "overcast_studio vs moonlit_fog")
        assert_pngs_differ(png_paths[4], png_paths[5], 0.02, 2, "stylized_meadow vs void_gallery")
    finally:
        stage.app.shutdown()


def _case_2_group_hierarchy_x_sculpt_ops(tmp_dir: String) raises:
    var m_twist = twist(box(0.5, 1.8, 0.5, 0.03, False), Float32(1.4))
    var m_bend = bend(cylinder(0.25, 0.25, 1.8, 18, True), Float32(0.75))
    var m_taper = taper(cone(0.55, 1.4, 18, True), Float32(0.5))
    var m_subd = subdivide(icosahedron(0.45, 1, True), 1)
    var m_disp = displace(sphere(0.48, 18, True), _ridge_disp)
    var m_recomp = recompute_normals(box(0.7, 0.5, 0.7, 0.05, False), Float32(45.0))

    assert_mesh_valid(m_twist, 8, 12, True, True, "twist")
    assert_mesh_valid(m_bend, 16, 16, True, True, "bend")
    assert_mesh_valid(m_taper, 16, 16, True, True, "taper")
    assert_mesh_valid(m_subd, 24, 32, True, True, "subdivide")
    assert_mesh_valid(m_disp, 20, 20, True, True, "displace")
    assert_mesh_valid(m_recomp, 8, 12, True, True, "recompute_normals")

    var to_merge = List[NativeMesh]()
    to_merge.append(m_twist.copy())
    to_merge.append(m_taper.copy())
    var m_merged = merge(to_merge)
    assert_mesh_valid(m_merged, 24, 28, True, True, "merge")

    var stage = Stage3D(
        "Case2 Group x Sculpt",
        width=320,
        height=180,
        mood="overcast_studio",
        headless=True,
    )
    try:
        var root = stage.group(
            "sculpt_root",
            pos=Vec3(2.0, 0.0, -1.0),
            rot_deg=Vec3(0.0, 25.0, 0.0),
            scale=Vec3(1.1, 1.1, 1.1),
        )
        var sub_grp = stage.group(
            "sculpt_arm",
            pos=Vec3(0.0, 1.2, 0.0),
            rot_deg=Vec3(0.0, 0.0, 12.0),
            scale=Vec3(0.95, 0.95, 0.95),
            parent=root,
        )

        var mat_bronze = StageMaterial.pbr(Vec3(0.84, 0.58, 0.28), roughness=0.28, metallic=0.85)
        var mat_stone = StageMaterial.pbr(Vec3(0.55, 0.54, 0.50), roughness=0.72, metallic=0.05)

        var h_merged = stage.add(
            m_merged,
            mat_bronze,
            pos=Vec3(-1.2, 0.0, 0.0),
            rot_deg=Vec3(0.0, 15.0, 0.0),
            parent=root,
        )
        var h_bend = stage.add(
            m_bend,
            mat_stone,
            pos=Vec3(1.2, 0.0, 0.0),
            parent=sub_grp,
        )
        _ = stage.add(m_subd, mat_bronze, pos=Vec3(0.0, 1.0, 0.8), parent=sub_grp)
        _ = stage.add(m_disp, mat_stone, pos=Vec3(0.0, -0.8, 0.8), parent=root)
        _ = stage.add(m_recomp, mat_stone, pos=Vec3(0.0, -1.5, 0.0), scale=Vec3(4.0, 0.4, 4.0), parent=root)

        stage.frame_all(padding=1.2)
        assert_true(stage.step(Float32(1.0 / 60.0)), "step failed in case 2")

        var gt_merged = stage.app.world.get_ptr[GlobalTransform](stage.entity_of(h_merged))
        var gt_bend = stage.app.world.get_ptr[GlobalTransform](stage.entity_of(h_bend))
        assert_true(Bool(gt_merged) and Bool(gt_bend), "expected GlobalTransform on hierarchy children")
        var p_bend = gt_bend.value()[unsafe_offset=0].translation
        assert_true(p_bend.y > Float32(0.8), "child of sub_grp should inherit parent Y offset")

        var out_png = tmp_dir + "/c2_group_sculpt.png"
        assert_true(stage.capture_shot(out_png), "capture_shot failed in case 2")
        _ = assert_png_valid_and_non_blank(out_png, 320, 180, 12, "group x sculpt PNG")
    finally:
        stage.app.shutdown()


def _case_3_heightfield_water_scatter_sun(tmp_dir: String) raises:
    var terrain = heightfield(20.0, 20.0, 28, 28, _terrain_height, True)
    assert_mesh_valid(terrain, 400, 400, True, True, "heightfield terrain")

    var tree_parts = List[NativeMesh]()
    tree_parts.append(cylinder(0.12, 0.18, 0.9, 10, True))
    tree_parts.append(taper(cone(0.55, 1.3, 12, True), Float32(0.65)))
    var tree_proto = merge(tree_parts)
    assert_mesh_valid(tree_proto, 20, 20, True, True, "tree_proto")

    var terrain_mat = StageMaterial.pbr(Vec3(0.28, 0.46, 0.22), roughness=0.85, metallic=0.0)
    var foliage_mat = StageMaterial.pbr(Vec3(0.18, 0.52, 0.20), roughness=0.68, metallic=0.0)
    var bare_png = tmp_dir + "/c3_bare_terrain_water.png"

    var stage_bare = Stage3D(
        "Case3 Bare Terrain",
        width=320,
        height=180,
        mood="stylized_meadow",
        headless=True,
    )
    try:
        _ = stage_bare.add(terrain, terrain_mat, pos=Vec3(0.0, 0.0, 0.0))
        stage_bare.water_plane(
            y=Float32(0.0),
            absorption=Vec3(0.32, 0.10, 0.05),
            wave_scale=Float32(0.75),
            foam=Float32(0.25),
            bounds_min_xz=(Float32(-12.0), Float32(-12.0)),
            bounds_max_xz=(Float32(12.0), Float32(12.0)),
        )
        stage_bare.sun(Float32(48.0), Float32(30.0), Vec3(1.0, 0.94, 0.84), Float32(3.4))
        stage_bare.set_camera(Vec3(0.0, 8.5, 14.0), Vec3(0.0, 0.2, 0.0), fov_deg=52.0)
        assert_true(stage_bare.capture_shot(bare_png), "capture_shot bare terrain+water failed in case 3")
        _ = assert_png_valid_and_non_blank(bare_png, 320, 180, 10, "bare terrain+water PNG")
    finally:
        stage_bare.app.shutdown()

    var stage = Stage3D(
        "Case3 Terrain Scatter",
        width=320,
        height=180,
        mood="stylized_meadow",
        headless=True,
    )
    try:
        _ = stage.add(terrain, terrain_mat, pos=Vec3(0.0, 0.0, 0.0))
        stage.water_plane(
            y=Float32(0.0),
            absorption=Vec3(0.32, 0.10, 0.05),
            wave_scale=Float32(0.75),
            foam=Float32(0.25),
            bounds_min_xz=(Float32(-12.0), Float32(-12.0)),
            bounds_max_xz=(Float32(12.0), Float32(12.0)),
        )
        stage.sun(Float32(48.0), Float32(30.0), Vec3(1.0, 0.94, 0.84), Float32(3.4))
        stage.set_camera(Vec3(0.0, 8.5, 14.0), Vec3(0.0, 0.2, 0.0), fov_deg=52.0)

        var scattered = stage.scatter(
            tree_proto,
            foliage_mat,
            terrain,
            count=40,
            min_dist=Float32(1.1),
            seed=42,
            yaw_jitter=Float32(180.0),
            scale_min=Float32(0.75),
            scale_max=Float32(1.35),
            tilt_max_deg=Float32(8.0),
            noise_mask_threshold=Float32(0.15),
            align_normal=True,
        )
        assert_true(len(scattered) > 0, "stage.scatter must return non-empty handle list")

        var out_png = tmp_dir + "/c3_scatter_water.png"
        assert_true(stage.capture_shot(out_png), "capture_shot failed in case 3")
        _ = assert_png_valid_and_non_blank(out_png, 320, 180, 12, "scatter + water PNG")
        assert_pngs_differ(
            bare_png,
            out_png,
            0.005,
            2,
            "stage.scatter must visibly add trees onto terrain+water",
        )
    finally:
        stage.app.shutdown()


def _case_4_tweaks_rebuild_and_cli_shots(tmp_dir: String) raises:
    var stage = Stage3D(
        "Case4 Tweaks Rebuild",
        width=320,
        height=180,
        mood="golden_hour",
        headless=True,
    )
    try:
        _ = stage.tweak_number("sun.azimuth", Float32(35.0), Float32(0.0), Float32(360.0), Float32(1.0))
        _ = stage.tweak_number("sun.elevation", Float32(24.0), Float32(5.0), Float32(85.0), Float32(1.0))
        _ = stage.tweak_int("scatter.count", 16, 4, 48)
        _ = stage.tweak_toggle("scene.spin_sun", True)
        _ = stage.tweak_choice(
            "scene.mood",
            ["golden_hour", "neon_rain", "moonlit_fog"],
            0,
        )
        _ = stage.tweak_action("scene.rebuild")

        assert_equal(stage.tweak_get_int("scatter.count"), 16)
        assert_true(stage.tweak_on("scene.spin_sun"))
        assert_equal(stage.tweak_option("scene.mood"), "golden_hour")

        var ground = grid(12.0, 12.0, 16, 16, True)
        var mat_ground = StageMaterial.pbr(Vec3(0.45, 0.44, 0.42), roughness=0.8)
        var mat_pillar = StageMaterial.pbr(Vec3(0.85, 0.45, 0.25), roughness=0.35, metallic=0.4)
        _ = stage.add(ground, mat_ground, pos=Vec3(0.0, -0.5, 0.0))

        var pillar_a = twist(box(0.45, 1.4, 0.45, 0.04, False), Float32(0.5))
        var h_hero = stage.add(pillar_a, mat_pillar, pos=Vec3(0.0, 0.2, 0.0))
        _ = stage.scatter(
            cone(0.28, 0.8, 12, True),
            mat_pillar,
            ground,
            count=stage.tweak_get_int("scatter.count"),
            min_dist=Float32(0.9),
            seed=7,
        )

        stage.on_frame(_on_tweak_frame)
        stage.frame_all(padding=1.15)
        var png_before = tmp_dir + "/c4_before.png"
        assert_true(stage.capture_shot(png_before), "capture_shot before tweak failed")
        _ = assert_png_valid_and_non_blank(png_before, 320, 180, 10, "before tweak PNG")

        # Apply tweak overrides and trigger rebuild action
        assert_true(stage.tweak_set("sun.azimuth", Float32(195.0)))
        assert_true(stage.tweak_set("sun.elevation", Float32(14.0)))
        assert_true(stage.tweak_set("scatter.count", Float32(32.0)))
        assert_true(stage.tweak_set("scene.mood", Float32(1.0)))  # neon_rain
        stage.tweak_press("scene.rebuild")
        assert_true(stage.tweak_fired("scene.rebuild"), "tweak_press should fire action once")
        assert_false(stage.tweak_fired("scene.rebuild"), "tweak_fired should reset after read")
        assert_equal(stage.tweak_option("scene.mood"), "neon_rain")

        stage.set_scale(h_hero, Vec3(1.5, 1.4, 1.5))
        _ = stage.scatter(
            torus(0.32, 0.10, 16, 10, True),
            mat_pillar,
            ground,
            count=stage.tweak_get_int("scatter.count"),
            min_dist=Float32(0.8),
            seed=11,
        )

        var png_after = tmp_dir + "/c4_after.png"
        assert_true(stage.capture_shot(png_after), "capture_shot after tweak failed")
        _ = assert_png_valid_and_non_blank(png_after, 320, 180, 10, "after tweak PNG")
        assert_pngs_differ(png_before, png_after, 0.02, 2, "tweak rebuild should alter rendered PNG")
    finally:
        stage.app.shutdown()

    # Verify Stage3D --shots --out CLI path cleanly via self-invocation
    var cli_png = tmp_dir + "/c4_cli_shots.png"
    var exe = String(argv()[0])
    var cmd = "'" + exe + "' --shots --out '" + cli_png + "' >/dev/null 2>&1"
    var rc = Int(external_call["system", Int32](cmd.as_c_string_span()))
    assert_equal(rc, 0, "self --shots --out invocation failed")
    _ = assert_png_valid_and_non_blank(cli_png, 320, 180, 10, "CLI --shots --out PNG")


def main() raises:
    var args = argv()
    for i in range(1, len(args)):
        if String(args[i]) == "--shots":
            _run_cli_shots_mode()
            return

    var runner = CreativeSuiteRunner("t3_m1_m2_stage_shapes_scatter")
    var tmp_dir = make_tmp_dir("t3_m1_m2")
    try:
        try:
            _case_1_moods_x_primitives_and_splines(tmp_dir)
            runner.pass_case("t3_m1_m2_moods_x_primitives_and_splines")
        except e:
            runner.fail_case("t3_m1_m2_moods_x_primitives_and_splines", String(e))

        try:
            _case_2_group_hierarchy_x_sculpt_ops(tmp_dir)
            runner.pass_case("t3_m1_m2_group_hierarchy_x_sculpt_ops")
        except e:
            runner.fail_case("t3_m1_m2_group_hierarchy_x_sculpt_ops", String(e))

        try:
            _case_3_heightfield_water_scatter_sun(tmp_dir)
            runner.pass_case("t3_m1_m2_heightfield_water_scatter_sun")
        except e:
            runner.fail_case("t3_m1_m2_heightfield_water_scatter_sun", String(e))

        try:
            _case_4_tweaks_rebuild_and_cli_shots(tmp_dir)
            runner.pass_case("t3_m1_m2_tweaks_rebuild_and_cli_shots")
        except e:
            runner.fail_case("t3_m1_m2_tweaks_rebuild_and_cli_shots", String(e))
    finally:
        rm_rf_tmp(tmp_dir)

    runner.finish()
