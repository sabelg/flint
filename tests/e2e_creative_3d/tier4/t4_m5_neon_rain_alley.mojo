# PHASES: m1,m2,m3
"""Tier 4 Scenario 10: Wet cyberpunk neon plaza under neon_rain mood with procedural textures."""

from std.collections import List
from flint.core.math import Vec3
from flint.platform.os import env_flag
from flint.procedural.shapes import box, cylinder, grid, torus
from flint.procedural.textures import (
    TexCanvas,
    bake_pbr_maps,
    mat_emissive,
    mat_glass,
    mat_pbr,
)
from flint.sketch import STAGE_MAT_GLASS, Stage3D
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


def _count_distinct(pixels: List[UInt32], cap: Int = 16) -> Int:
    var seen = List[UInt32](capacity=cap)
    for i in range(len(pixels)):
        var p = pixels[i] & UInt32(0x00FFFFFF)
        var found = False
        for j in range(len(seen)):
            if seen[j] == p:
                found = True
                break
        if not found:
            seen.append(p)
            if len(seen) >= cap:
                return len(seen)
    return len(seen)


def main() raises:
    var runner = CreativeSuiteRunner("t4_m5_neon_rain_alley")
    var tmp_dir = make_tmp_dir("t4_m5_neon_rain_alley")

    var m_plaza = grid(16.0, 20.0, nx=16, nz=20, smooth=True)
    var m_facade = box(1.2, 6.5, 16.0, bevel=0.04)
    var m_pillar = cylinder(0.24, 0.28, 5.8, segs=20, smooth=True)
    var m_window = box(0.12, 2.4, 4.2, bevel=0.02)
    var m_sign_bar = box(0.18, 0.45, 2.8, bevel=0.02)
    var m_sign_ring = torus(0.75, 0.08, segs=32, sides=12, smooth=True)
    var m_kiosk = box(2.2, 2.4, 2.2, bevel=0.05)

    try:
        assert_mesh_valid(m_plaza, min_vertices=64, min_triangles=64, msg="plaza_grid")
        assert_mesh_valid(m_facade, min_vertices=8, min_triangles=12, msg="brick_facade")
        assert_mesh_valid(m_pillar, min_vertices=16, min_triangles=20, msg="street_pillar")
        assert_mesh_valid(m_window, min_vertices=8, min_triangles=12, msg="storefront_window")
        assert_mesh_valid(m_sign_bar, min_vertices=8, min_triangles=12, msg="neon_sign_bar")
        assert_mesh_valid(m_sign_ring, min_vertices=32, min_triangles=32, msg="neon_sign_ring")
        assert_mesh_valid(m_kiosk, min_vertices=8, min_triangles=12, msg="kiosk")
        runner.pass_case("neon_rain_meshes_valid")
    except e:
        runner.fail_case("neon_rain_meshes_valid", String(e))

    var stage = Stage3D(
        "Neon Rain Cyberpunk Plaza",
        width=320,
        height=180,
        mood="neon_rain",
        headless=True,
    )

    var brick_albedo = TexCanvas(256, 256)
    brick_albedo.brick(rows=8, cols=16, mortar=0.08)
    brick_albedo.stroke_line(16, 32, 240, 32, 0xFF282A36, width=4)
    var brick_baked = bake_pbr_maps(brick_albedo, strength=Float32(2.4))
    var brick_alb_slot = brick_albedo.upload(stage)
    var brick_nrm_slot = brick_baked.normal.upload(stage)
    var brick_rgh_slot = brick_baked.roughness.upload(stage)

    var floor_marble = TexCanvas(256, 256)
    floor_marble.marble(scale=4.5, octaves=4)
    floor_marble.fill_rect(0, 124, 256, 8, 0xFF1A1E28)
    var floor_baked = bake_pbr_maps(floor_marble, strength=Float32(1.2))
    var floor_alb_slot = floor_marble.upload(stage)
    var floor_nrm_slot = floor_baked.normal.upload(stage)
    var floor_rgh_slot = floor_baked.roughness.upload(stage)

    try:
        assert_true(
            _count_distinct(brick_albedo.pixels, cap=16) >= 2,
            "brick_albedo pixels must be non-flat",
        )
        assert_true(
            _count_distinct(floor_marble.pixels, cap=16) >= 8,
            "floor_marble pixels must be non-flat",
        )
        assert_equal(brick_baked.normal.width, 256, "brick_baked.normal width mismatch")
        assert_equal(brick_baked.roughness.width, 256, "brick_baked.roughness width mismatch")
        assert_equal(floor_baked.normal.width, 256, "floor_baked.normal width mismatch")
        assert_equal(floor_baked.roughness.width, 256, "floor_baked.roughness width mismatch")
        if env_flag("FLINT_REQUIRE_GPU"):
            assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU=1 expects Vulkan")
        if stage.uses_vulkan():
            assert_true(
                brick_alb_slot >= 0 and brick_alb_slot <= 254,
                "brick albedo bindless slot out of 0..254",
            )
            assert_true(
                brick_nrm_slot >= 0 and brick_nrm_slot <= 254,
                "brick normal bindless slot out of 0..254",
            )
            assert_true(
                brick_rgh_slot >= 0 and brick_rgh_slot <= 254,
                "brick roughness bindless slot out of 0..254",
            )
            assert_true(
                floor_alb_slot >= 0 and floor_alb_slot <= 254,
                "floor albedo bindless slot out of 0..254",
            )
            assert_true(
                floor_nrm_slot >= 0 and floor_nrm_slot <= 254,
                "floor normal bindless slot out of 0..254",
            )
            assert_true(
                floor_rgh_slot >= 0 and floor_rgh_slot <= 254,
                "floor roughness bindless slot out of 0..254",
            )
        else:
            assert_equal(brick_alb_slot, -1, "Tier 0 brick albedo slot must be -1")
            assert_equal(brick_nrm_slot, -1, "Tier 0 brick normal slot must be -1")
            assert_equal(brick_rgh_slot, -1, "Tier 0 brick roughness slot must be -1")
            assert_equal(floor_alb_slot, -1, "Tier 0 floor albedo slot must be -1")
            assert_equal(floor_nrm_slot, -1, "Tier 0 floor normal slot must be -1")
            assert_equal(floor_rgh_slot, -1, "Tier 0 floor roughness slot must be -1")
        runner.pass_case("neon_rain_texcanvas_pbr_bake_upload")
    except e:
        runner.fail_case("neon_rain_texcanvas_pbr_bake_upload", String(e))

    var mat_brick = mat_pbr(
        Vec3(0.55, 0.48, 0.52),
        roughness=0.72,
        metallic=0.05,
        albedo_tex=brick_alb_slot,
        normal_tex=brick_nrm_slot,
        rough_tex=brick_rgh_slot,
    )
    var mat_wet_plaza = mat_pbr(
        Vec3(0.24, 0.26, 0.32),
        roughness=0.14,
        metallic=0.18,
        albedo_tex=floor_alb_slot,
        normal_tex=floor_nrm_slot,
        rough_tex=floor_rgh_slot,
    )
    var mat_chrome = mat_pbr(Vec3(0.76, 0.80, 0.86), roughness=0.20, metallic=0.92)
    var mat_storefront = mat_glass(Vec3(0.72, 0.90, 1.0), roughness=0.06, ior=1.52, thickness=0.25)
    var neon_cyan = mat_emissive(Vec3(0.08, 0.92, 1.0), intensity=9.0)
    var neon_magenta = mat_emissive(Vec3(1.0, 0.12, 0.72), intensity=9.5)
    var neon_amber = mat_emissive(Vec3(1.0, 0.62, 0.10), intensity=8.0)

    try:
        assert_equal(stage.active_mood(), String("neon_rain"), "active_mood must be neon_rain")
        assert_equal(mat_storefront.kind, STAGE_MAT_GLASS, "mat_storefront must have STAGE_MAT_GLASS kind")
        runner.pass_case("neon_rain_materials_and_mood")
    except e:
        runner.fail_case("neon_rain_materials_and_mood", String(e))

    var alley = stage.group("cyberpunk_plaza")
    _ = stage.add(m_plaza, mat_wet_plaza, pos=Vec3(0.0, 0.0, 0.0), parent=alley)
    _ = stage.add(m_facade, mat_brick, pos=Vec3(-5.8, 3.25, 0.0), parent=alley)
    _ = stage.add(m_facade, mat_brick, pos=Vec3(5.8, 3.25, 0.0), parent=alley)
    _ = stage.add(m_kiosk, mat_chrome, pos=Vec3(-1.4, 1.2, -2.5), parent=alley)

    # Storefront glass windows along both alley facades
    _ = stage.add(m_window, mat_storefront, pos=Vec3(-5.15, 1.7, 1.8), parent=alley)
    _ = stage.add(m_window, mat_storefront, pos=Vec3(5.15, 1.7, -1.6), parent=alley)

    # Street pillars & neon signage (cyan, magenta, amber)
    var z_coords: List[Float32] = [-4.5, 0.0, 4.5]
    for i in range(len(z_coords)):
        var z = z_coords[i]
        _ = stage.add(m_pillar, mat_chrome, pos=Vec3(-4.2, 2.9, z), parent=alley)
        _ = stage.add(m_pillar, mat_chrome, pos=Vec3(4.2, 2.9, z), parent=alley)

    _ = stage.add(m_sign_bar, neon_cyan, pos=Vec3(-4.9, 3.8, 1.6), parent=alley)
    _ = stage.add(m_sign_bar, neon_magenta, pos=Vec3(4.9, 4.1, -1.4), parent=alley)
    _ = stage.add(m_sign_bar, neon_amber, pos=Vec3(-1.4, 2.75, -2.5), rot_deg=Vec3(0.0, 90.0, 0.0), parent=alley)
    _ = stage.add(m_sign_ring, neon_magenta, pos=Vec3(-4.6, 4.7, -2.4), rot_deg=Vec3(0.0, 90.0, 0.0), parent=alley)
    _ = stage.add(m_sign_ring, neon_cyan, pos=Vec3(4.6, 3.5, 2.8), rot_deg=Vec3(0.0, 90.0, 0.0), parent=alley)

    # Point lights, overhead spot lights, and sparks particles
    _ = stage.point_light(Vec3(-3.8, 3.6, 1.6), Vec3(0.10, 0.90, 1.0), intensity=22.0, radius=12.0)
    _ = stage.point_light(Vec3(3.8, 3.8, -1.4), Vec3(1.0, 0.16, 0.74), intensity=22.0, radius=12.0)
    _ = stage.point_light(Vec3(-1.4, 2.6, -2.5), Vec3(1.0, 0.65, 0.14), intensity=16.0, radius=9.0)
    _ = stage.spot_light(
        Vec3(0.0, 7.5, 4.0),
        Vec3(0.0, 0.2, -1.5),
        Vec3(0.35, 0.85, 1.0),
        intensity=28.0,
        radius=18.0,
        inner_deg=18.0,
        outer_deg=38.0,
    )
    _ = stage.particles("sparks", pos=Vec3(-1.4, 2.9, -2.5), rate=32.0, scale=1.1)

    try:
        for _ in range(4):
            _ = stage.step(Float32(1.0 / 60.0))

        var shot_street = tmp_dir + "/neon_street.png"
        stage.set_camera(Vec3(0.4, 1.85, 8.8), Vec3(0.0, 2.3, -2.0), fov_deg=56.0)
        assert_true(stage.capture_shot(shot_street), "capture_shot neon_street failed")
        _ = assert_png_valid_and_non_blank(
            shot_street,
            min_width=320,
            min_height=180,
            min_distinct_colors=16,
            msg="neon_street",
        )

        var shot_high = tmp_dir + "/neon_high_angle.png"
        stage.set_camera(Vec3(-3.6, 5.4, -8.2), Vec3(0.5, 1.6, 1.5), fov_deg=52.0)
        assert_true(stage.capture_shot(shot_high), "capture_shot neon_high_angle failed")
        _ = assert_png_valid_and_non_blank(
            shot_high,
            min_width=320,
            min_height=180,
            min_distinct_colors=16,
            msg="neon_high_angle",
        )

        assert_pngs_differ(shot_street, shot_high, min_diff_frac=0.05, tolerance=2, msg="street vs high_angle")
        runner.pass_case("neon_rain_alley_renders_and_views_differ")
    except e:
        runner.fail_case("neon_rain_alley_renders_and_views_differ", String(e))

    stage.app.shutdown()
    rm_rf_tmp(tmp_dir)
    runner.finish()
