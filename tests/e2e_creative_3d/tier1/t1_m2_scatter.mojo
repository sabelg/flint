# PHASES: m2
"""Tier 1 Feature Coverage: Area A2 — stage.scatter GPU Instancing & Phase 2 Landscape+Arch Scene (F12, F13)."""

from e2e_creative_3d.common.creative_test_utils import (
    CreativeSuiteRunner,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
    verify_creative_golden,
)
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.platform.os import env_flag
from flint.procedural.noise import fbm
from flint.procedural.shapes import (
    bend,
    cone,
    cylinder,
    extrude,
    grid,
    heightfield,
    icosahedron,
    lathe,
    merge,
    sphere,
)
from flint.sketch import Stage3D, StageMaterial


def _terrain_h(x: Float32, z: Float32) -> Float32:
    var ridge = fbm(x * Float32(0.18), z * Float32(0.18)) * Float32(2.0)
    var basin = (x * x + z * z) * Float32(0.012)
    return ridge + basin - Float32(0.8)


def _flat_h(x: Float32, z: Float32) -> Float32:
    return Float32(0.0)


def _case_scatter_basic_and_determinism(tmp_dir: String) raises:
    var ground = heightfield(16.0, 16.0, 24, 24, _terrain_h, smooth=True)
    var ground_mat = StageMaterial.pbr(Vec3(0.30, 0.48, 0.25), roughness=0.88)
    var tree_proto = cone(0.45, 1.4, segs=12, smooth=True)
    var tree_mat = StageMaterial.pbr(Vec3(0.18, 0.58, 0.22), roughness=0.75)

    var s_bare = Stage3D("Scatter Bare", width=320, height=180, mood="overcast_studio", headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(s_bare.uses_vulkan(), "FLINT_REQUIRE_GPU=1 expects Vulkan")
    _ = s_bare.add(ground, ground_mat)
    s_bare.set_camera(Vec3(0.0, 10.0, 16.0), Vec3(0.0, 0.0, 0.0))
    var bare_png = tmp_dir + "/m2_scatter_bare.png"
    assert_true(s_bare.capture_shot(bare_png), "bare capture failed")
    s_bare.app.shutdown()

    var s1 = Stage3D("Scatter Run 1", width=320, height=180, mood="overcast_studio", headless=True)
    _ = s1.add(ground, ground_mat)
    _ = s1.scatter(tree_proto, tree_mat, ground, count=25, min_dist=0.8, seed=42)
    s1.set_camera(Vec3(0.0, 10.0, 16.0), Vec3(0.0, 0.0, 0.0))
    var scat1_png = tmp_dir + "/m2_scatter_1.png"
    assert_true(s1.capture_shot(scat1_png), "scatter 1 capture failed")
    s1.app.shutdown()

    var s2 = Stage3D("Scatter Run 2", width=320, height=180, mood="overcast_studio", headless=True)
    _ = s2.add(ground, ground_mat)
    _ = s2.scatter(tree_proto, tree_mat, ground, count=25, min_dist=0.8, seed=42)
    s2.set_camera(Vec3(0.0, 10.0, 16.0), Vec3(0.0, 0.0, 0.0))
    var scat2_png = tmp_dir + "/m2_scatter_2.png"
    assert_true(s2.capture_shot(scat2_png), "scatter 2 capture failed")
    s2.app.shutdown()

    var s3 = Stage3D("Scatter Seed 99", width=320, height=180, mood="overcast_studio", headless=True)
    _ = s3.add(ground, ground_mat)
    _ = s3.scatter(tree_proto, tree_mat, ground, count=25, min_dist=0.8, seed=99)
    s3.set_camera(Vec3(0.0, 10.0, 16.0), Vec3(0.0, 0.0, 0.0))
    var scat3_png = tmp_dir + "/m2_scatter_seed99.png"
    assert_true(s3.capture_shot(scat3_png), "scatter seed 99 capture failed")
    s3.app.shutdown()

    var img1 = assert_png_valid_and_non_blank(scat1_png, 320, 180, 16)
    _ = assert_png_valid_and_non_blank(scat2_png, 320, 180, 16)
    _ = assert_png_valid_and_non_blank(scat3_png, 320, 180, 16)
    assert_pngs_differ(bare_png, scat1_png, min_diff_frac=0.005, msg="scatter must visibly add instances")
    var det_check = verify_creative_golden(
        img1.pixels,
        img1.width,
        img1.height,
        scat2_png,
        tolerance=2,
        spread_per_million=500,
        flip_limit=0.01,
    )
    assert_true(det_check[0], "scatter with identical seed=42 must be deterministic: " + det_check[1])
    assert_pngs_differ(scat1_png, scat3_png, min_diff_frac=0.002, msg="distinct scatter seeds must produce distinct placements")


def _case_scatter_poisson_spacing_and_jitter(tmp_dir: String) raises:
    var ground = grid(16.0, 16.0, nx=16, nz=16, smooth=True)
    var ground_mat = StageMaterial.pbr(Vec3(0.55, 0.52, 0.45), roughness=0.85)
    var proto = cone(0.4, 1.3, segs=12, smooth=True)
    var proto_mat = StageMaterial.pbr(Vec3(0.80, 0.35, 0.20), roughness=0.65)

    var s_bare = Stage3D("Grid Bare", width=320, height=180, mood="overcast_studio", headless=True)
    _ = s_bare.add(ground, ground_mat)
    s_bare.set_camera(Vec3(0.0, 9.0, 14.0), Vec3(0.0, 0.0, 0.0))
    var bare_png = tmp_dir + "/m2_grid_bare.png"
    assert_true(s_bare.capture_shot(bare_png))
    s_bare.app.shutdown()

    var s_unjit = Stage3D("Grid Unjittered", width=320, height=180, mood="overcast_studio", headless=True)
    _ = s_unjit.add(ground, ground_mat)
    _ = s_unjit.scatter(
        proto,
        proto_mat,
        ground,
        count=30,
        min_dist=1.2,
        seed=7,
        yaw_jitter=0.0,
        scale_min=1.0,
        scale_max=1.0,
        tilt_max_deg=0.0,
    )
    s_unjit.set_camera(Vec3(0.0, 9.0, 14.0), Vec3(0.0, 0.0, 0.0))
    var unjit_png = tmp_dir + "/m2_grid_unjittered.png"
    assert_true(s_unjit.capture_shot(unjit_png))
    s_unjit.app.shutdown()

    var s_jit = Stage3D("Grid Jitter", width=320, height=180, mood="overcast_studio", headless=True)
    _ = s_jit.add(ground, ground_mat)
    _ = s_jit.scatter(
        proto,
        proto_mat,
        ground,
        count=30,
        min_dist=1.2,
        seed=7,
        yaw_jitter=180.0,
        scale_min=0.7,
        scale_max=1.4,
        tilt_max_deg=10.0,
    )
    s_jit.set_camera(Vec3(0.0, 9.0, 14.0), Vec3(0.0, 0.0, 0.0))
    var jit_png = tmp_dir + "/m2_grid_jitter.png"
    assert_true(s_jit.capture_shot(jit_png))
    s_jit.app.shutdown()

    _ = assert_png_valid_and_non_blank(unjit_png, 320, 180, 16)
    _ = assert_png_valid_and_non_blank(jit_png, 320, 180, 16)
    assert_pngs_differ(bare_png, jit_png, min_diff_frac=0.005)
    assert_pngs_differ(unjit_png, jit_png, min_diff_frac=0.002, msg="scatter jitter args must visibly vary transforms")


def _case_scatter_noise_mask_threshold(tmp_dir: String) raises:
    var ground = heightfield(16.0, 16.0, 20, 20, _flat_h, smooth=True)
    var ground_mat = StageMaterial.pbr(Vec3(0.35, 0.38, 0.42), roughness=0.85)
    var proto = icosahedron(0.45, detail=1, smooth=False)
    var proto_mat = StageMaterial.pbr(Vec3(0.90, 0.45, 0.18), roughness=0.55)

    var s_low = Stage3D("Mask Low", width=320, height=180, mood="overcast_studio", headless=True)
    _ = s_low.add(ground, ground_mat)
    _ = s_low.scatter(
        proto,
        proto_mat,
        ground,
        count=40,
        min_dist=0.5,
        seed=99,
        noise_mask_threshold=0.0,
    )
    s_low.set_camera(Vec3(0.0, 10.0, 14.0), Vec3(0.0, 0.0, 0.0))
    var low_png = tmp_dir + "/m2_mask_low.png"
    assert_true(s_low.capture_shot(low_png))
    s_low.app.shutdown()

    var s_high = Stage3D("Mask High", width=320, height=180, mood="overcast_studio", headless=True)
    _ = s_high.add(ground, ground_mat)
    _ = s_high.scatter(
        proto,
        proto_mat,
        ground,
        count=40,
        min_dist=0.5,
        seed=99,
        noise_mask_threshold=0.75,
    )
    s_high.set_camera(Vec3(0.0, 10.0, 14.0), Vec3(0.0, 0.0, 0.0))
    var high_png = tmp_dir + "/m2_mask_high.png"
    assert_true(s_high.capture_shot(high_png))
    s_high.app.shutdown()

    _ = assert_png_valid_and_non_blank(low_png, 320, 180, 16)
    _ = assert_png_valid_and_non_blank(high_png, 320, 180, 16)
    assert_pngs_differ(low_png, high_png, min_diff_frac=0.002)


def _case_scatter_align_normal_curved_surface(tmp_dir: String) raises:
    var host = sphere(3.0, segs=24, smooth=True)
    var host_mat = StageMaterial.pbr(Vec3(0.32, 0.42, 0.56), roughness=0.75)
    var spike = cone(0.22, 0.85, segs=10, smooth=False)
    var spike_mat = StageMaterial.pbr(Vec3(0.92, 0.72, 0.25), roughness=0.35, metallic=0.4)

    var s_bare = Stage3D("Sphere Bare", width=320, height=180, mood="overcast_studio", headless=True)
    _ = s_bare.add(host, host_mat)
    s_bare.set_camera(Vec3(0.0, 2.0, 8.5), Vec3(0.0, 0.0, 0.0))
    var bare_png = tmp_dir + "/m2_sphere_bare.png"
    assert_true(s_bare.capture_shot(bare_png))
    s_bare.app.shutdown()

    var s_align = Stage3D("Sphere Align", width=320, height=180, mood="overcast_studio", headless=True)
    _ = s_align.add(host, host_mat)
    _ = s_align.scatter(
        spike,
        spike_mat,
        host,
        count=36,
        min_dist=0.4,
        seed=17,
        align_normal=True,
    )
    s_align.set_camera(Vec3(0.0, 2.0, 8.5), Vec3(0.0, 0.0, 0.0))
    var align_png = tmp_dir + "/m2_sphere_align.png"
    assert_true(s_align.capture_shot(align_png))
    s_align.app.shutdown()

    var s_up = Stage3D("Sphere Unaligned", width=320, height=180, mood="overcast_studio", headless=True)
    _ = s_up.add(host, host_mat)
    _ = s_up.scatter(
        spike,
        spike_mat,
        host,
        count=36,
        min_dist=0.4,
        seed=17,
        align_normal=False,
    )
    s_up.set_camera(Vec3(0.0, 2.0, 8.5), Vec3(0.0, 0.0, 0.0))
    var up_png = tmp_dir + "/m2_sphere_up.png"
    assert_true(s_up.capture_shot(up_png))
    s_up.app.shutdown()

    _ = assert_png_valid_and_non_blank(align_png, 320, 180, 16)
    _ = assert_png_valid_and_non_blank(up_png, 320, 180, 16)
    assert_pngs_differ(bare_png, align_png, min_diff_frac=0.005)
    assert_pngs_differ(align_png, up_png, min_diff_frac=0.002)


def _case_scatter_multiple_prototypes(tmp_dir: String) raises:
    var ground = heightfield(18.0, 18.0, 24, 24, _terrain_h, smooth=True)
    var ground_mat = StageMaterial.pbr(Vec3(0.36, 0.48, 0.28), roughness=0.88)
    var rock = icosahedron(0.38, detail=1, smooth=False)
    var rock_mat = StageMaterial.pbr(Vec3(0.50, 0.48, 0.46), roughness=0.82)
    var tree = cone(0.42, 1.5, segs=12, smooth=True)
    var tree_mat = StageMaterial.pbr(Vec3(0.16, 0.56, 0.22), roughness=0.72)

    var s_single = Stage3D("Single Scatter", width=320, height=180, mood="stylized_meadow", headless=True)
    _ = s_single.add(ground, ground_mat)
    _ = s_single.scatter(rock, rock_mat, ground, count=18, min_dist=1.0, seed=101, scale_min=0.7, scale_max=1.5)
    s_single.set_camera(Vec3(0.0, 9.0, 15.0), Vec3(0.0, 0.0, 0.0))
    var single_png = tmp_dir + "/m2_single_proto.png"
    assert_true(s_single.capture_shot(single_png))
    s_single.app.shutdown()

    var stage = Stage3D("Multi Scatter", width=320, height=180, mood="stylized_meadow", headless=True)
    _ = stage.add(ground, ground_mat)
    _ = stage.scatter(rock, rock_mat, ground, count=18, min_dist=1.0, seed=101, scale_min=0.7, scale_max=1.5)
    _ = stage.scatter(tree, tree_mat, ground, count=22, min_dist=1.1, seed=202, scale_min=0.8, scale_max=1.3)
    stage.set_camera(Vec3(0.0, 9.0, 15.0), Vec3(0.0, 0.0, 0.0))
    var out_png = tmp_dir + "/m2_multi_proto.png"
    assert_true(stage.capture_shot(out_png))
    stage.app.shutdown()
    _ = assert_png_valid_and_non_blank(single_png, 320, 180, 16)
    _ = assert_png_valid_and_non_blank(out_png, 320, 180, 24)
    assert_pngs_differ(single_png, out_png, min_diff_frac=0.005, msg="second scattered prototype must visibly appear")


def _case_p2_landscape_arch_composition(tmp_dir: String) raises:
    var stage = Stage3D("P2 Landscape Arch", width=320, height=180, mood="golden_hour", headless=True)
    var terrain = heightfield(26.0, 26.0, 32, 32, _terrain_h, smooth=True)
    var terrain_mat = StageMaterial.pbr(Vec3(0.30, 0.46, 0.24), roughness=0.86)
    _ = stage.add(terrain, terrain_mat)

    stage.water_plane(
        y=-0.35,
        absorption=Vec3(0.32, 0.10, 0.05),
        wave_scale=0.6,
        foam=0.25,
        bounds_min_xz=(Float32(-14.0), Float32(-14.0)),
        bounds_max_xz=(Float32(14.0), Float32(14.0)),
    )

    var trunk = cylinder(0.12, 0.18, 0.9, segs=10, smooth=True)
    var foliage = cone(0.55, 1.6, segs=12, smooth=True)
    var tree_parts = List[NativeMesh]()
    tree_parts.append(trunk.copy())
    tree_parts.append(foliage.copy())
    var tree_mesh = merge(tree_parts)
    var tree_mat = StageMaterial.pbr(Vec3(0.18, 0.50, 0.22), roughness=0.76)
    _ = stage.scatter(
        tree_mesh,
        tree_mat,
        terrain,
        count=28,
        min_dist=1.4,
        seed=515,
        yaw_jitter=180.0,
        scale_min=0.8,
        scale_max=1.35,
        noise_mask_threshold=0.2,
    )

    var bridge_poly = List[Vec2]()
    bridge_poly.append(Vec2(-0.8, -0.15))
    bridge_poly.append(Vec2(0.8, -0.15))
    bridge_poly.append(Vec2(0.8, 0.15))
    bridge_poly.append(Vec2(-0.8, 0.15))
    var bridge_raw = extrude(bridge_poly, depth=6.5, bevel=0.03, smooth=True)
    var bridge = bend(bridge_raw, Float32(0.55))
    var wood_mat = StageMaterial.pbr(Vec3(0.52, 0.34, 0.20), roughness=0.72)
    _ = stage.add(bridge, wood_mat, pos=Vec3(0.0, 0.25, 0.0), rot_deg=Vec3(0.0, 90.0, 0.0))

    var lantern_prof = List[Vec2]()
    lantern_prof.append(Vec2(0.0, 0.0))
    lantern_prof.append(Vec2(0.22, 0.0))
    lantern_prof.append(Vec2(0.12, 1.3))
    lantern_prof.append(Vec2(0.26, 1.5))
    lantern_prof.append(Vec2(0.0, 1.7))
    var post_mesh = lathe(lantern_prof, segs=14, smooth=True)
    var iron_mat = StageMaterial.pbr(Vec3(0.22, 0.24, 0.26), roughness=0.35, metallic=0.82)
    var glow_mat = StageMaterial.emissive(Vec3(1.0, 0.62, 0.22), intensity=5.0)
    var orb = sphere(0.16, segs=12, smooth=True)

    _ = stage.add(post_mesh, iron_mat, pos=Vec3(-2.6, 0.0, 1.1))
    _ = stage.add(orb, glow_mat, pos=Vec3(-2.6, 1.45, 1.1))
    _ = stage.point_light(Vec3(-2.6, 1.5, 1.1), Vec3(1.0, 0.62, 0.25), intensity=12.0, radius=8.0)

    _ = stage.add(post_mesh, iron_mat, pos=Vec3(2.6, 0.0, 1.1))
    _ = stage.add(orb, glow_mat, pos=Vec3(2.6, 1.45, 1.1))
    _ = stage.point_light(Vec3(2.6, 1.5, 1.1), Vec3(1.0, 0.62, 0.25), intensity=12.0, radius=8.0)

    stage.frame_all(padding=1.1)
    var out_png = tmp_dir + "/m2_p2_landscape_arch.png"
    assert_true(stage.capture_shot(out_png), "P2 exit scene capture failed")
    stage.app.shutdown()
    _ = assert_png_valid_and_non_blank(out_png, 320, 180, 32)


def main() raises:
    var runner = CreativeSuiteRunner("t1_m2_scatter")
    var tmp_dir = make_tmp_dir("t1_m2_scatter")

    try:
        _case_scatter_basic_and_determinism(tmp_dir)
        runner.pass_case("m2_scatter_basic_and_determinism")
    except e:
        runner.fail_case("m2_scatter_basic_and_determinism", String(e))

    try:
        _case_scatter_poisson_spacing_and_jitter(tmp_dir)
        runner.pass_case("m2_scatter_poisson_spacing_and_jitter")
    except e:
        runner.fail_case("m2_scatter_poisson_spacing_and_jitter", String(e))

    try:
        _case_scatter_noise_mask_threshold(tmp_dir)
        runner.pass_case("m2_scatter_noise_mask_threshold")
    except e:
        runner.fail_case("m2_scatter_noise_mask_threshold", String(e))

    try:
        _case_scatter_align_normal_curved_surface(tmp_dir)
        runner.pass_case("m2_scatter_align_normal_curved_surface")
    except e:
        runner.fail_case("m2_scatter_align_normal_curved_surface", String(e))

    try:
        _case_scatter_multiple_prototypes(tmp_dir)
        runner.pass_case("m2_scatter_multiple_prototypes")
    except e:
        runner.fail_case("m2_scatter_multiple_prototypes", String(e))

    try:
        _case_p2_landscape_arch_composition(tmp_dir)
        runner.pass_case("m2_p2_landscape_arch_composition")
    except e:
        runner.fail_case("m2_p2_landscape_arch_composition", String(e))

    rm_rf_tmp(tmp_dir)
    runner.finish()
