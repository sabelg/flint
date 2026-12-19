# PHASES: m1,m2,m3
"""Tier 4 Scenario 8: Multi-mood architectural/sculptural turntable study across all 6 moods & camera poses."""

from std.collections import List
from std.math import cos, sin
from flint.core.math import Vec3
from flint.procedural.shapes import box, cone, cylinder, disc, sphere, torus
from flint.procedural.textures import (
    mat_clay,
    mat_clearcoat,
    mat_emissive,
    mat_glass,
    mat_pbr,
)
from flint.sketch import Stage3D
from e2e_creative_3d.common.creative_test_utils import (
    CreativeSuiteRunner,
    assert_mesh_valid,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)


def main() raises:
    var runner = CreativeSuiteRunner("t4_m5_multi_mood_turntable")
    var tmp_dir = make_tmp_dir("t4_m5_multi_mood_turntable")

    var m_plinth_base = box(8.0, 0.35, 8.0, bevel=0.05)
    var m_plinth_mid = box(5.4, 0.45, 5.4, bevel=0.06)
    var m_plinth_top = disc(2.2, segs=32)
    var m_column = cylinder(0.24, 0.30, 3.2, segs=24)
    var m_cap = cone(0.45, 0.55, segs=24)
    var m_arch = torus(1.65, 0.20, segs=40, sides=16)
    var m_orb = sphere(0.75, segs=32)
    var m_core = sphere(0.32, segs=20)

    try:
        assert_mesh_valid(m_plinth_base, min_vertices=8, min_triangles=12, msg="plinth_base")
        assert_mesh_valid(m_plinth_mid, min_vertices=8, min_triangles=12, msg="plinth_mid")
        assert_mesh_valid(m_plinth_top, min_vertices=16, min_triangles=16, msg="plinth_top")
        assert_mesh_valid(m_column, min_vertices=16, min_triangles=24, msg="column")
        assert_mesh_valid(m_cap, min_vertices=16, min_triangles=16, msg="cap")
        assert_mesh_valid(m_arch, min_vertices=64, min_triangles=64, msg="arch_torus")
        assert_mesh_valid(m_orb, min_vertices=32, min_triangles=32, msg="orb")
        assert_mesh_valid(m_core, min_vertices=16, min_triangles=16, msg="core")
        runner.pass_case("turntable_procedural_meshes_valid")
    except e:
        runner.fail_case("turntable_procedural_meshes_valid", String(e))

    var stage = Stage3D(
        "Multi-Mood Architectural Turntable",
        width=320,
        height=180,
        mood="golden_hour",
        headless=True,
    )

    var clay_stone = mat_clay(Vec3(0.62, 0.58, 0.52), roughness=0.82)
    var bronze_pbr = mat_pbr(Vec3(0.82, 0.58, 0.28), roughness=0.28, metallic=0.88)
    var lacquer_ring = mat_clearcoat(Vec3(0.18, 0.36, 0.68), roughness=0.22, clearcoat=0.9)
    var crystal_shell = mat_glass(Vec3(0.84, 0.95, 1.0), roughness=0.04, ior=1.52, thickness=0.45)
    var beacon_glow = mat_emissive(Vec3(1.0, 0.55, 0.18), intensity=6.5)

    var sanctuary = stage.group("sanctuary")
    _ = stage.add(m_plinth_base, clay_stone, pos=Vec3(0.0, -0.18, 0.0), parent=sanctuary)
    _ = stage.add(m_plinth_mid, clay_stone, pos=Vec3(0.0, 0.22, 0.0), parent=sanctuary)
    _ = stage.add(m_plinth_top, bronze_pbr, pos=Vec3(0.0, 0.48, 0.0), parent=sanctuary)

    var col_angles: List[Float32] = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0]
    for i in range(len(col_angles)):
        var rad = col_angles[i] * Float32(3.14159265 / 180.0)
        var cx = cos(rad) * Float32(2.6)
        var cz = sin(rad) * Float32(2.6)
        _ = stage.add(m_column, clay_stone, pos=Vec3(cx, 1.6, cz), parent=sanctuary)
        _ = stage.add(m_cap, bronze_pbr, pos=Vec3(cx, 3.35, cz), parent=sanctuary)

    _ = stage.add(
        m_arch,
        lacquer_ring,
        pos=Vec3(0.0, 1.85, 0.0),
        rot_deg=Vec3(15.0, 25.0, 0.0),
        parent=sanctuary,
    )
    _ = stage.add(m_orb, crystal_shell, pos=Vec3(0.0, 1.85, 0.0), parent=sanctuary)
    _ = stage.add(m_core, beacon_glow, pos=Vec3(0.0, 1.85, 0.0), parent=sanctuary)

    stage.sun(azimuth_deg=42.0, elevation_deg=26.0, intensity=3.2)
    _ = stage.point_light(Vec3(0.0, 2.2, 0.0), Vec3(1.0, 0.65, 0.30), intensity=14.0, radius=10.0)
    _ = stage.spot_light(
        Vec3(-4.5, 5.5, 4.5),
        Vec3(0.0, 1.5, 0.0),
        Vec3(0.55, 0.78, 1.0),
        intensity=20.0,
        radius=16.0,
    )

    try:
        stage.frame_all(padding=1.15)
        var eye = stage.camera_eye()
        var tgt = stage.camera_target()
        assert_true((eye - tgt).length() > Float32(1.0), "frame_all camera distance too small")
        var framed_shot = tmp_dir + "/framed_initial.png"
        assert_true(stage.capture_shot(framed_shot), "capture_shot framed_initial failed")
        _ = assert_png_valid_and_non_blank(
            framed_shot,
            min_width=320,
            min_height=180,
            min_distinct_colors=16,
            msg="framed_initial",
        )
        runner.pass_case("turntable_frame_all_initial_shot")
    except e:
        runner.fail_case("turntable_frame_all_initial_shot", String(e))

    var moods: List[String] = [
        "golden_hour",
        "overcast_studio",
        "neon_rain",
        "moonlit_fog",
        "stylized_meadow",
        "void_gallery",
    ]
    var mood_shots = List[String]()
    var hero_eye = Vec3(0.0, 3.6, 8.6)
    var hero_tgt = Vec3(0.0, 1.5, 0.0)

    try:
        stage.set_camera(hero_eye, hero_tgt, fov_deg=50.0)
        for i in range(len(moods)):
            var mname = moods[i]
            stage.mood(mname)
            assert_true(stage.active_mood() == mname, "active_mood mismatch for " + mname)
            var spath = tmp_dir + "/mood_" + mname + ".png"
            assert_true(stage.capture_shot(spath), "capture_shot failed for mood " + mname)
            _ = assert_png_valid_and_non_blank(
                spath,
                min_width=320,
                min_height=180,
                min_distinct_colors=12,
                msg="mood_" + mname,
            )
            mood_shots.append(spath)
        runner.pass_case("all_six_moods_render_valid")
    except e:
        runner.fail_case("all_six_moods_render_valid", String(e))

    try:
        assert_true(len(mood_shots) == 6, "expected 6 mood PNGs")
        for i in range(len(mood_shots)):
            for j in range(i + 1, len(mood_shots)):
                assert_pngs_differ(
                    mood_shots[i],
                    mood_shots[j],
                    min_diff_frac=0.02,
                    tolerance=2,
                    msg="moods must produce distinct grading/lighting: "
                    + moods[i]
                    + " vs "
                    + moods[j],
                )
        runner.pass_case("all_six_moods_visually_distinct")
    except e:
        runner.fail_case("all_six_moods_visually_distinct", String(e))

    try:
        stage.mood("golden_hour")
        var angle_shots = List[String]()
        var eyes: List[Vec3] = [
            Vec3(0.0, 3.4, 8.2),
            Vec3(8.2, 3.8, 0.0),
            Vec3(-6.2, 5.4, -6.2),
        ]
        for k in range(len(eyes)):
            stage.set_camera(eyes[k], hero_tgt, fov_deg=50.0)
            var apath = tmp_dir + "/turntable_angle_" + String(k) + ".png"
            assert_true(stage.capture_shot(apath), "capture_shot failed at angle " + String(k))
            _ = assert_png_valid_and_non_blank(
                apath,
                min_width=320,
                min_height=180,
                min_distinct_colors=16,
                msg="angle_" + String(k),
            )
            angle_shots.append(apath)
        assert_pngs_differ(angle_shots[0], angle_shots[1], min_diff_frac=0.05, tolerance=2, msg="angle 0 vs 1")
        assert_pngs_differ(angle_shots[1], angle_shots[2], min_diff_frac=0.05, tolerance=2, msg="angle 1 vs 2")
        assert_pngs_differ(angle_shots[0], angle_shots[2], min_diff_frac=0.05, tolerance=2, msg="angle 0 vs 2")
        runner.pass_case("turntable_camera_angles_distinct")
    except e:
        runner.fail_case("turntable_camera_angles_distinct", String(e))

    stage.app.shutdown()
    rm_rf_tmp(tmp_dir)
    runner.finish()
