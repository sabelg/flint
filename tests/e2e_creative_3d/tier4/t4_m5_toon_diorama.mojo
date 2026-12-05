# PHASES: m1,m2,m3
"""Tier 4 Scenario 9: Stylized cel-shaded island diorama under stylized_meadow mood."""

from std.math import cos, exp, sin, sqrt
from flint.core.math import Vec3
from flint.procedural.shapes import (
    box,
    cone,
    cylinder,
    displace,
    heightfield,
    icosahedron,
    subdivide,
    torus,
)
from flint.procedural.textures import mat_emissive, mat_toon
from flint.sketch import STAGE_MAT_CEL, Stage3D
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


def _island_height(x: Float32, z: Float32) -> Float32:
    var r2 = x * x + z * z
    var mound = exp(-r2 * Float32(0.042)) * Float32(2.4)
    var ridge = sin(x * Float32(0.75)) * cos(z * Float32(0.70)) * Float32(0.28)
    var terrace = sin(sqrt(r2 + Float32(0.1)) * Float32(1.4)) * Float32(0.12)
    return mound + ridge + terrace - Float32(0.65)


def _rock_displace(pos: Vec3, normal: Vec3) -> Vec3:
    var ripple = (
        sin(pos.x * Float32(3.7) + pos.y * Float32(2.3))
        * cos(pos.z * Float32(3.1) - pos.x * Float32(1.9))
    ) * Float32(0.18)
    return pos + normal * ripple


def main() raises:
    var runner = CreativeSuiteRunner("t4_m5_toon_diorama")
    var tmp_dir = make_tmp_dir("t4_m5_toon_diorama")

    var m_island = heightfield(18.0, 18.0, 28, 28, _island_height, smooth=True)
    var m_rock_base = subdivide(icosahedron(0.75, detail=1, smooth=True), levels=1)
    var m_rock = displace(m_rock_base, _rock_displace)
    var m_tower = cylinder(0.55, 0.85, 3.8, segs=20, smooth=True)
    var m_roof = cone(0.95, 1.15, segs=20, smooth=True)
    var m_lantern = cylinder(0.45, 0.45, 0.65, segs=16, smooth=True)
    var m_shrine_arch = torus(1.25, 0.16, segs=28, sides=12, smooth=True)
    var m_pier = box(1.2, 0.25, 3.4, bevel=0.04)
    var m_tuft = subdivide(cone(0.32, 0.85, segs=10, smooth=True), levels=1)
    var m_pebble = displace(icosahedron(0.26, detail=1, smooth=True), _rock_displace)

    try:
        assert_mesh_valid(m_island, min_vertices=100, min_triangles=100, msg="island_heightfield")
        assert_mesh_valid(m_rock, min_vertices=24, min_triangles=24, msg="organic_rock")
        assert_mesh_valid(m_tower, min_vertices=16, min_triangles=20, msg="lighthouse_tower")
        assert_mesh_valid(m_roof, min_vertices=12, min_triangles=12, msg="lighthouse_roof")
        assert_mesh_valid(m_shrine_arch, min_vertices=32, min_triangles=32, msg="shrine_arch")
        assert_mesh_valid(m_pier, min_vertices=8, min_triangles=12, msg="pier_box")
        assert_mesh_valid(m_tuft, min_vertices=12, min_triangles=12, msg="foliage_tuft")
        assert_mesh_valid(m_pebble, min_vertices=12, min_triangles=12, msg="pebble")
        runner.pass_case("toon_diorama_meshes_valid")
    except e:
        runner.fail_case("toon_diorama_meshes_valid", String(e))

    var stage = Stage3D(
        "Stylized Toon Island Diorama",
        width=320,
        height=180,
        mood="stylized_meadow",
        headless=True,
    )

    var toon_grass = mat_toon(
        Vec3(0.32, 0.72, 0.34),
        shadow_tint=Vec3(0.18, 0.38, 0.36),
        rim_color=Vec3(0.75, 0.96, 0.60),
        outline_px=1.8,
    )
    var toon_rock = mat_toon(
        Vec3(0.56, 0.54, 0.58),
        shadow_tint=Vec3(0.28, 0.30, 0.42),
        rim_color=Vec3(0.72, 0.80, 0.94),
        outline_px=2.2,
    )
    var toon_tower = mat_toon(
        Vec3(0.92, 0.90, 0.84),
        shadow_tint=Vec3(0.48, 0.50, 0.64),
        rim_color=Vec3(1.0, 0.95, 0.78),
        outline_px=2.5,
    )
    var toon_roof = mat_toon(
        Vec3(0.86, 0.28, 0.24),
        shadow_tint=Vec3(0.45, 0.16, 0.28),
        rim_color=Vec3(1.0, 0.72, 0.55),
        outline_px=2.4,
    )
    var toon_tuft = mat_toon(
        Vec3(0.22, 0.64, 0.30),
        shadow_tint=Vec3(0.12, 0.32, 0.28),
        rim_color=Vec3(0.68, 0.94, 0.52),
        outline_px=1.6,
    )
    var toon_wood = mat_toon(
        Vec3(0.58, 0.38, 0.22),
        shadow_tint=Vec3(0.30, 0.20, 0.22),
        rim_color=Vec3(0.88, 0.74, 0.54),
        outline_px=2.0,
    )
    var beacon = mat_emissive(Vec3(1.0, 0.82, 0.36), intensity=7.0)

    try:
        assert_equal(stage.active_mood(), String("stylized_meadow"), "active_mood must be stylized_meadow")
        assert_equal(toon_grass.kind, STAGE_MAT_CEL, "toon_grass must have STAGE_MAT_CEL kind")
        assert_true(
            toon_tower.cel_params.outline_width_px > Float32(0.0),
            "toon_tower outline_width_px must be > 0",
        )
        runner.pass_case("toon_diorama_materials_and_mood")
    except e:
        runner.fail_case("toon_diorama_materials_and_mood", String(e))

    var island_grp = stage.group("island_diorama")
    _ = stage.add(m_island, toon_grass, pos=Vec3(0.0, 0.0, 0.0), parent=island_grp)

    # Lighthouse atop the island crest
    _ = stage.add(m_tower, toon_tower, pos=Vec3(0.4, 3.2, -0.3), parent=island_grp)
    _ = stage.add(m_lantern, beacon, pos=Vec3(0.4, 5.2, -0.3), parent=island_grp)
    _ = stage.add(m_roof, toon_roof, pos=Vec3(0.4, 6.0, -0.3), parent=island_grp)

    # Stylized shrine arch & rocks & wooden dock
    _ = stage.add(
        m_shrine_arch,
        toon_roof,
        pos=Vec3(-2.3, 1.6, 1.4),
        rot_deg=Vec3(0.0, 35.0, 0.0),
        parent=island_grp,
    )
    _ = stage.add(m_pier, toon_wood, pos=Vec3(0.0, -0.05, 5.4), parent=island_grp)
    _ = stage.add(m_rock, toon_rock, pos=Vec3(-3.2, 0.5, -2.1), scale=Vec3(1.4, 1.1, 1.3), parent=island_grp)
    _ = stage.add(m_rock, toon_rock, pos=Vec3(3.1, 0.4, 1.8), scale=Vec3(1.2, 0.9, 1.1), parent=island_grp)

    # Scatter foliage tufts and coastal pebbles onto the island heightfield
    _ = stage.scatter(
        m_tuft,
        toon_tuft,
        m_island,
        count=36,
        min_dist=0.75,
        seed=109,
        yaw_jitter=Float32(360.0),
        scale_min=Float32(0.7),
        scale_max=Float32(1.45),
        tilt_max_deg=Float32(12.0),
        noise_mask_threshold=Float32(0.15),
        align_normal=True,
    )
    _ = stage.scatter(
        m_pebble,
        toon_rock,
        m_island,
        count=24,
        min_dist=0.90,
        seed=211,
        yaw_jitter=Float32(360.0),
        scale_min=Float32(0.6),
        scale_max=Float32(1.5),
        tilt_max_deg=Float32(20.0),
        noise_mask_threshold=Float32(0.05),
        align_normal=True,
    )

    stage.water_plane(
        y=-0.25,
        absorption=Vec3(0.22, 0.09, 0.05),
        wave_scale=0.65,
        foam=0.35,
        bounds_min_xz=(Float32(-40.0), Float32(-40.0)),
        bounds_max_xz=(Float32(40.0), Float32(40.0)),
    )
    stage.sun(azimuth_deg=52.0, elevation_deg=38.0, color=Vec3(1.0, 0.96, 0.86), intensity=3.4)
    _ = stage.point_light(Vec3(0.4, 5.2, -0.3), Vec3(1.0, 0.80, 0.40), intensity=16.0, radius=14.0)

    try:
        stage.frame_all(padding=1.15)
        var shot_framed = tmp_dir + "/toon_framed.png"
        assert_true(stage.capture_shot(shot_framed), "capture_shot toon_framed failed")
        _ = assert_png_valid_and_non_blank(
            shot_framed,
            min_width=320,
            min_height=180,
            min_distinct_colors=16,
            msg="toon_framed",
        )

        var shot_front = tmp_dir + "/toon_front.png"
        stage.set_camera(Vec3(0.0, 3.8, 12.5), Vec3(0.0, 1.8, 0.0), fov_deg=50.0)
        assert_true(stage.capture_shot(shot_front), "capture_shot toon_front failed")
        _ = assert_png_valid_and_non_blank(
            shot_front,
            min_width=320,
            min_height=180,
            min_distinct_colors=16,
            msg="toon_front",
        )

        var shot_aerial = tmp_dir + "/toon_aerial.png"
        stage.set_camera(Vec3(10.5, 9.5, -8.5), Vec3(0.0, 1.2, 0.0), fov_deg=52.0)
        assert_true(stage.capture_shot(shot_aerial), "capture_shot toon_aerial failed")
        _ = assert_png_valid_and_non_blank(
            shot_aerial,
            min_width=320,
            min_height=180,
            min_distinct_colors=16,
            msg="toon_aerial",
        )

        assert_pngs_differ(shot_front, shot_aerial, min_diff_frac=0.05, tolerance=2, msg="front vs aerial")
        assert_pngs_differ(shot_framed, shot_aerial, min_diff_frac=0.05, tolerance=2, msg="framed vs aerial")
        runner.pass_case("toon_diorama_renders_and_views_differ")
    except e:
        runner.fail_case("toon_diorama_renders_and_views_differ", String(e))

    stage.app.shutdown()
    rm_rf_tmp(tmp_dir)
    runner.finish()
