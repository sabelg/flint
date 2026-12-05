# PHASES: m1,m2
"""Tier 4 Scenario 2: Phase 2 Exit Scene — zero-.glb organic landscape, lake, trees, arched bridge & lanterns."""

from std.math import cos, exp, sin
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.platform.os import env_flag
from flint.procedural.noise import fbm, ridged, simplex2d
from flint.procedural.shapes import (
    bend,
    box,
    cone,
    cylinder,
    displace,
    extrude,
    heightfield,
    icosahedron,
    lathe,
    merge,
    recompute_normals,
    tube,
)
from flint.sketch import Stage3D, StageMaterial
from e2e_creative_3d.common import (
    CreativeSuiteRunner,
    assert_mesh_valid,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)


def _terrain_height(x: Float32, z: Float32) -> Float32:
    # Carved river/lake channel along z-axis (x near 0) with gentle terraced hills on either bank.
    var channel = Float32(-1.45) * exp(-(x * x) / Float32(18.0))
    var hills = Float32(2.4) * fbm(x * Float32(0.06), z * Float32(0.06), octaves=4)
    var ridge = Float32(0.9) * ridged(x * Float32(0.04) + Float32(3.1), z * Float32(0.04) - Float32(1.7), octaves=3)
    var bank_lift = Float32(0.08) * (x * x) / Float32(16.0)
    return channel + hills + ridge + bank_lift - Float32(0.35)


def _foliage_displace(pos: Vec3, normal: Vec3) -> Vec3:
    var n = simplex2d(pos.x * Float32(1.9) + pos.y * Float32(1.3), pos.z * Float32(1.9) - pos.y * Float32(0.7))
    return pos + normal * (n * Float32(0.22))


def _rock_displace(pos: Vec3, normal: Vec3) -> Vec3:
    var n = ridged(pos.x * Float32(2.1) + pos.y, pos.z * Float32(2.1) - pos.y, octaves=2)
    return pos + normal * ((n - Float32(0.4)) * Float32(0.18))


def _build_tree_proto() -> NativeMesh:
    var trunk = cylinder(Float32(0.12), Float32(0.22), Float32(2.2), segs=12, smooth=True)
    var crown_a = displace(icosahedron(Float32(1.05), detail=2, smooth=True), _foliage_displace)
    var crown_b = displace(cone(Float32(0.88), Float32(1.65), segs=14, smooth=True), _foliage_displace)
    var parts = List[NativeMesh]()
    parts.append(trunk^)
    parts.append(crown_a^)
    parts.append(crown_b^)
    return recompute_normals(merge(parts), angle_deg=55.0)


def _build_rock_proto() -> NativeMesh:
    return recompute_normals(
        displace(icosahedron(Float32(0.55), detail=1, smooth=False), _rock_displace),
        angle_deg=35.0,
    )


def _build_arched_bridge() -> NativeMesh:
    var deck_poly = List[Vec2]()
    deck_poly.append(Vec2(Float32(-5.5), Float32(-0.14)))
    deck_poly.append(Vec2(Float32(5.5), Float32(-0.14)))
    deck_poly.append(Vec2(Float32(5.5), Float32(0.14)))
    deck_poly.append(Vec2(Float32(-5.5), Float32(0.14)))
    var deck = bend(extrude(deck_poly, depth=Float32(2.1), bevel=Float32(0.03), smooth=False), angle_rad=Float32(0.42))

    var rail_poly = List[Vec2]()
    rail_poly.append(Vec2(Float32(-5.4), Float32(0.48)))
    rail_poly.append(Vec2(Float32(5.4), Float32(0.48)))
    rail_poly.append(Vec2(Float32(5.4), Float32(0.62)))
    rail_poly.append(Vec2(Float32(-5.4), Float32(0.62)))
    var rail = bend(extrude(rail_poly, depth=Float32(0.12), bevel=Float32(0.015), smooth=False), angle_rad=Float32(0.42))

    var parts = List[NativeMesh]()
    parts.append(deck^)
    parts.append(rail^)
    return recompute_normals(merge(parts), angle_deg=45.0)


def _build_lantern_housing() -> NativeMesh:
    var profile = List[Vec2]()
    profile.append(Vec2(Float32(0.02), Float32(-0.22)))
    profile.append(Vec2(Float32(0.16), Float32(-0.16)))
    profile.append(Vec2(Float32(0.20), Float32(0.00)))
    profile.append(Vec2(Float32(0.18), Float32(0.16)))
    profile.append(Vec2(Float32(0.26), Float32(0.22)))
    profile.append(Vec2(Float32(0.04), Float32(0.32)))
    return lathe(profile, segs=18, smooth=True)


def _build_lantern_post() -> NativeMesh:
    var pts = List[Vec3]()
    pts.append(Vec3(Float32(0.0), Float32(0.0), Float32(0.0)))
    pts.append(Vec3(Float32(0.0), Float32(1.1), Float32(0.0)))
    pts.append(Vec3(Float32(0.12), Float32(1.75), Float32(0.0)))
    pts.append(Vec3(Float32(0.45), Float32(1.92), Float32(0.0)))
    return tube(pts, radius=Float32(0.045), segs=20, sides=10, smooth=True)


def main() raises:
    var runner = CreativeSuiteRunner("t4_m2_p2_landscape_arch")
    var tmp_dir = make_tmp_dir("t4_m2_landscape")
    var shot_wide = tmp_dir + "/p2_wide_golden.png"
    var shot_bridge = tmp_dir + "/p2_bridge_moonlit.png"

    try:
        var terrain = heightfield(Float32(36.0), Float32(36.0), nx=64, nz=64, height_fn=_terrain_height, smooth=True)
        var tree_proto = _build_tree_proto()
        var rock_proto = _build_rock_proto()
        var bridge_mesh = _build_arched_bridge()
        var lantern_housing = _build_lantern_housing()
        var lantern_post = _build_lantern_post()
        var lantern_core = icosahedron(Float32(0.11), detail=1, smooth=True)
        var pillar_stone = box(Float32(0.38), Float32(1.15), Float32(0.38), bevel=Float32(0.03))

        try:
            assert_mesh_valid(terrain, min_vertices=1000, min_triangles=1000, msg="terrain heightfield")
            assert_mesh_valid(tree_proto, min_vertices=40, min_triangles=40, msg="procedural tree")
            assert_mesh_valid(rock_proto, min_vertices=12, min_triangles=20, msg="procedural rock")
            assert_mesh_valid(bridge_mesh, min_vertices=24, min_triangles=24, msg="arched bridge")
            assert_mesh_valid(lantern_housing, min_vertices=20, min_triangles=20, msg="lantern lathe")
            assert_mesh_valid(lantern_post, min_vertices=20, min_triangles=20, msg="lantern tube")
            assert_mesh_valid(pillar_stone, min_vertices=24, min_triangles=12, msg="bridge pillar")
            runner.pass_case("p2_procedural_geometry_validation")
        except e:
            runner.fail_case("p2_procedural_geometry_validation", String(e))

        var stage = Stage3D(
            "Phase 2 Exit - Procedural Landscape & Arch",
            width=640,
            height=360,
            mood="golden_hour",
            headless=True,
        )
        try:
            if env_flag("FLINT_REQUIRE_GPU"):
                assert_true(stage.uses_vulkan(), "expected Vulkan Tier 2 renderer when FLINT_REQUIRE_GPU=1")

            var terrain_mat = StageMaterial.pbr(Vec3(0.28, 0.38, 0.20), roughness=0.88, metallic=0.0)
            var tree_mat = StageMaterial.pbr(Vec3(0.18, 0.34, 0.16), roughness=0.76, metallic=0.0)
            var rock_mat = StageMaterial.pbr(Vec3(0.42, 0.40, 0.38), roughness=0.85, metallic=0.02)
            var bridge_mat = StageMaterial.pbr(Vec3(0.46, 0.30, 0.18), roughness=0.68, metallic=0.05)
            var iron_mat = StageMaterial.pbr(Vec3(0.16, 0.17, 0.20), roughness=0.38, metallic=0.85)
            var glow_mat = StageMaterial.emissive(Vec3(1.0, 0.62, 0.22), intensity=8.5)

            _ = stage.add(terrain, terrain_mat, pos=Vec3(0.0, 0.0, 0.0))
            stage.water_plane(
                y=Float32(0.0),
                absorption=Vec3(0.25, 0.09, 0.06),
                wave_scale=Float32(0.65),
                foam=Float32(0.30),
                bounds_min_xz=(Float32(-18.0), Float32(-18.0)),
                bounds_max_xz=(Float32(18.0), Float32(18.0)),
            )

            var bridge_grp = stage.group("arched_bridge", pos=Vec3(0.0, 0.85, 0.0))
            _ = stage.add(bridge_mesh, bridge_mat, pos=Vec3(0.0, 0.0, 0.0), parent=bridge_grp)
            _ = stage.add(pillar_stone, rock_mat, pos=Vec3(-4.6, -0.55, 0.85), parent=bridge_grp)
            _ = stage.add(pillar_stone, rock_mat, pos=Vec3(4.6, -0.55, 0.85), parent=bridge_grp)
            _ = stage.add(pillar_stone, rock_mat, pos=Vec3(-4.6, -0.55, -0.85), parent=bridge_grp)
            _ = stage.add(pillar_stone, rock_mat, pos=Vec3(4.6, -0.55, -0.85), parent=bridge_grp)

            var lantern_xs: List[Float32] = [-4.2, 4.2]
            for lx in lantern_xs:
                var lpos = Vec3(lx, 0.95, 1.05)
                _ = stage.add(lantern_post, iron_mat, pos=lpos, parent=bridge_grp)
                _ = stage.add(lantern_housing, iron_mat, pos=lpos + Vec3(0.45, 1.62, 0.0), parent=bridge_grp)
                _ = stage.add(lantern_core, glow_mat, pos=lpos + Vec3(0.45, 1.62, 0.0), parent=bridge_grp)
                _ = stage.point_light(
                    Vec3(lx + 0.45, 3.42, 1.05),
                    Vec3(1.0, 0.65, 0.25),
                    intensity=16.0,
                    radius=11.0,
                )

            _ = stage.scatter(
                tree_proto,
                tree_mat,
                terrain,
                count=28,
                min_dist=1.8,
                seed=42,
                yaw_jitter=360.0,
                scale_min=0.75,
                scale_max=1.35,
                tilt_max_deg=6.0,
                noise_mask_threshold=0.12,
                align_normal=False,
            )
            _ = stage.scatter(
                rock_proto,
                rock_mat,
                terrain,
                count=22,
                min_dist=1.2,
                seed=1337,
                yaw_jitter=360.0,
                scale_min=0.6,
                scale_max=1.4,
                tilt_max_deg=14.0,
                noise_mask_threshold=0.0,
                align_normal=True,
            )

            stage.sun(azimuth_deg=44.0, elevation_deg=20.0)
            stage.set_camera(Vec3(11.5, 6.2, 13.5), Vec3(0.0, 1.0, 0.0), fov_deg=52.0)
            assert_true(stage.capture_shot(shot_wide), "capture_shot(wide golden_hour) failed")
            _ = assert_png_valid_and_non_blank(
                shot_wide,
                min_width=320,
                min_height=180,
                min_distinct_colors=16,
                msg="Phase 2 wide golden_hour PNG",
            )
            runner.pass_case("p2_landscape_scatter_and_wide_render")
        except e:
            runner.fail_case("p2_landscape_scatter_and_wide_render", String(e))

        try:
            stage.mood("moonlit_fog")
            stage.set_camera(Vec3(4.2, 2.9, 5.8), Vec3(0.0, 1.2, 0.4), fov_deg=48.0)
            assert_true(stage.capture_shot(shot_bridge), "capture_shot(bridge moonlit_fog) failed")
            _ = assert_png_valid_and_non_blank(
                shot_bridge,
                min_width=320,
                min_height=180,
                min_distinct_colors=16,
                msg="Phase 2 bridge moonlit_fog PNG",
            )
            assert_pngs_differ(
                shot_wide,
                shot_bridge,
                min_diff_frac=0.05,
                tolerance=2,
                msg="wide golden_hour vs close moonlit_fog bridge diff",
            )
            runner.pass_case("p2_bridge_lanterns_mood_camera_diff")
        except e:
            runner.fail_case("p2_bridge_lanterns_mood_camera_diff", String(e))

        stage.app.shutdown()
    finally:
        rm_rf_tmp(tmp_dir)

    runner.finish()
