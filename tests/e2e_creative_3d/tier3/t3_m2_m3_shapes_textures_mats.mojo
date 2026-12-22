# PHASES: m2,m3
"""Tier 3 Pairwise E2E Suite: Procedural Shapes & Scatter (M2) x TexCanvas & Expressive Materials (M3)."""

from std.collections import List
from std.math import cos, sin
from e2e_creative_3d.common import (
    CreativeSuiteRunner,
    assert_equal,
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
    box,
    cylinder,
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
    torus,
)
from flint.procedural.textures import (
    TexCanvas,
    bake_pbr_maps,
    height_to_normal,
    mat_clay,
    mat_clearcoat,
    mat_iridescent,
    mat_pbr,
    mat_subsurface,
    mat_toon,
)
from flint.sketch import Stage3D


def _wave_disp(pos: Vec3, normal: Vec3) -> Vec3:
    var offset = Float32(0.06) * sin(pos.x * Float32(4.5)) * cos(pos.z * Float32(4.5))
    return pos + normal * offset


def _meadow_height(x: Float32, z: Float32) -> Float32:
    return Float32(0.55) * sin(x * Float32(0.32)) * cos(z * Float32(0.28))


def _assert_tex_slot(stage: Stage3D, slot: Int, label: String) raises:
    if stage.uses_vulkan():
        assert_true(slot >= 0 and slot <= 254, label + " bindless slot out of 0..254 budget")
    else:
        assert_equal(slot, -1, label + " Tier 0 upload must return -1")


def _case_1_mesh_uvs_x_texcanvas_patterns(tmp_dir: String) raises:
    var profile = List[Vec2]()
    profile.append(Vec2(Float32(0.30), Float32(0.0)))
    profile.append(Vec2(Float32(0.50), Float32(0.45)))
    profile.append(Vec2(Float32(0.24), Float32(0.95)))
    profile.append(Vec2(Float32(0.36), Float32(1.30)))

    var poly = List[Vec2]()
    poly.append(Vec2(Float32(-0.5), Float32(-0.4)))
    poly.append(Vec2(Float32(0.5), Float32(-0.4)))
    poly.append(Vec2(Float32(0.6), Float32(0.2)))
    poly.append(Vec2(Float32(0.0), Float32(0.6)))
    poly.append(Vec2(Float32(-0.6), Float32(0.2)))

    var m_subd = subdivide(box(0.8, 0.8, 0.8, 0.04, False), 1)
    var m_disp = displace(sphere(0.62, 20, True), _wave_disp)
    var m_ext = extrude(poly, 0.55, 0.04, False)
    var m_lat = lathe(profile, 24, True)

    assert_mesh_valid(m_subd, 20, 20, True, True, "subdivide UVs/normals")
    assert_mesh_valid(m_disp, 20, 20, True, True, "displace UVs/normals")
    assert_mesh_valid(m_ext, 10, 8, True, True, "extrude UVs/normals")
    assert_mesh_valid(m_lat, 24, 24, True, True, "lathe UVs/normals")

    var c_wood = TexCanvas(128, 128)
    c_wood.wood_grain(Float32(8.0), Float32(0.40), 17)
    var c_brick = TexCanvas(128, 128)
    c_brick.brick(6, 4, Float32(0.08))
    var c_marble = TexCanvas(128, 128)
    c_marble.marble(Float32(5.0), 4, 29)
    var c_check = TexCanvas(128, 128)
    c_check.checker(8)

    var nrm_wood = height_to_normal(c_wood, strength=Float32(2.0))
    var nrm_brick = height_to_normal(c_brick, strength=Float32(3.0))

    var p_a = tmp_dir + "/c1_patterns_a.png"
    var p_b = tmp_dir + "/c1_patterns_b.png"
    var m_floor = grid(12.0, 10.0, 10, 10, True)

    var stage_a = Stage3D(
        "Case1 UVs x Patterns A",
        width=320,
        height=180,
        mood="overcast_studio",
        headless=True,
    )
    try:
        if env_flag("FLINT_REQUIRE_GPU"):
            assert_true(stage_a.uses_vulkan(), "FLINT_REQUIRE_GPU requires Vulkan")

        var slot_wood = c_wood.upload(stage_a)
        var slot_wood_n = nrm_wood.upload(stage_a)
        var slot_brick = c_brick.upload(stage_a)
        var slot_brick_n = nrm_brick.upload(stage_a)
        var slot_marble = c_marble.upload(stage_a)
        var slot_check = c_check.upload(stage_a)

        _assert_tex_slot(stage_a, slot_wood, "c_wood")
        _assert_tex_slot(stage_a, slot_wood_n, "nrm_wood")
        _assert_tex_slot(stage_a, slot_brick, "c_brick")
        _assert_tex_slot(stage_a, slot_brick_n, "nrm_brick")
        _assert_tex_slot(stage_a, slot_marble, "c_marble")
        _assert_tex_slot(stage_a, slot_check, "c_check")

        var mat_wood = mat_pbr(
            Vec3(0.75, 0.55, 0.36),
            roughness=Float32(0.55),
            metallic=Float32(0.0),
            albedo_tex=slot_wood,
            normal_tex=slot_wood_n,
        )
        var mat_brick = mat_pbr(
            Vec3(0.72, 0.36, 0.28),
            roughness=Float32(0.75),
            metallic=Float32(0.0),
            albedo_tex=slot_brick,
            normal_tex=slot_brick_n,
        )
        var mat_marble = mat_pbr(
            Vec3(0.92, 0.90, 0.88),
            roughness=Float32(0.22),
            metallic=Float32(0.05),
            albedo_tex=slot_marble,
        )
        var mat_check = mat_pbr(
            Vec3(0.82, 0.84, 0.88),
            roughness=Float32(0.42),
            metallic=Float32(0.15),
            albedo_tex=slot_check,
        )

        _ = stage_a.add(m_floor, mat_check, pos=Vec3(0.0, -0.7, 0.0))
        _ = stage_a.add(m_subd, mat_wood, pos=Vec3(-2.1, 0.2, 0.0))
        _ = stage_a.add(m_disp, mat_marble, pos=Vec3(-0.7, 0.3, 0.0))
        _ = stage_a.add(m_ext, mat_brick, pos=Vec3(0.8, 0.2, 0.0))
        _ = stage_a.add(m_lat, mat_wood, pos=Vec3(2.2, -0.5, 0.0))
        stage_a.set_camera(Vec3(0.0, 2.2, 5.2), Vec3(0.0, 0.2, 0.0), fov_deg=50.0)

        assert_true(stage_a.capture_shot(p_a), "capture patterns_a")
        _ = assert_png_valid_and_non_blank(p_a, 320, 180, 12, "patterns_a PNG")
    finally:
        stage_a.app.shutdown()

    # Clean stage with identical positions, transforms, and camera; only swap TexCanvas materials
    var stage_b = Stage3D(
        "Case1 UVs x Patterns B",
        width=320,
        height=180,
        mood="overcast_studio",
        headless=True,
    )
    try:
        var slot_wood_b = c_wood.upload(stage_b)
        var slot_wood_nb = nrm_wood.upload(stage_b)
        var slot_brick_b = c_brick.upload(stage_b)
        var slot_brick_nb = nrm_brick.upload(stage_b)
        var slot_marble_b = c_marble.upload(stage_b)
        var slot_check_b = c_check.upload(stage_b)

        _assert_tex_slot(stage_b, slot_wood_b, "c_wood_b")
        _assert_tex_slot(stage_b, slot_wood_nb, "nrm_wood_b")
        _assert_tex_slot(stage_b, slot_brick_b, "c_brick_b")
        _assert_tex_slot(stage_b, slot_brick_nb, "nrm_brick_b")
        _assert_tex_slot(stage_b, slot_marble_b, "c_marble_b")
        _assert_tex_slot(stage_b, slot_check_b, "c_check_b")

        var mat_wood_b = mat_pbr(
            Vec3(0.75, 0.55, 0.36),
            roughness=Float32(0.55),
            metallic=Float32(0.0),
            albedo_tex=slot_wood_b,
            normal_tex=slot_wood_nb,
        )
        var mat_brick_b = mat_pbr(
            Vec3(0.72, 0.36, 0.28),
            roughness=Float32(0.75),
            metallic=Float32(0.0),
            albedo_tex=slot_brick_b,
            normal_tex=slot_brick_nb,
        )
        var mat_marble_b = mat_pbr(
            Vec3(0.92, 0.90, 0.88),
            roughness=Float32(0.22),
            metallic=Float32(0.05),
            albedo_tex=slot_marble_b,
        )
        var mat_check_b = mat_pbr(
            Vec3(0.82, 0.84, 0.88),
            roughness=Float32(0.42),
            metallic=Float32(0.15),
            albedo_tex=slot_check_b,
        )

        _ = stage_b.add(m_floor, mat_wood_b, pos=Vec3(0.0, -0.7, 0.0))
        _ = stage_b.add(m_subd, mat_marble_b, pos=Vec3(-2.1, 0.2, 0.0))
        _ = stage_b.add(m_disp, mat_brick_b, pos=Vec3(-0.7, 0.3, 0.0))
        _ = stage_b.add(m_ext, mat_check_b, pos=Vec3(0.8, 0.2, 0.0))
        _ = stage_b.add(m_lat, mat_marble_b, pos=Vec3(2.2, -0.5, 0.0))
        stage_b.set_camera(Vec3(0.0, 2.2, 5.2), Vec3(0.0, 0.2, 0.0), fov_deg=50.0)

        assert_true(stage_b.capture_shot(p_b), "capture patterns_b")
        _ = assert_png_valid_and_non_blank(p_b, 320, 180, 12, "patterns_b PNG")
    finally:
        stage_b.app.shutdown()

    assert_pngs_differ(
        p_a,
        p_b,
        0.02,
        2,
        "swapping wood/brick/marble/checker textures with fixed transforms must differ",
    )


def _case_2_scatter_x_subsurface_and_toon(tmp_dir: String) raises:
    var hf = heightfield(16.0, 16.0, 24, 24, _meadow_height, True)
    var flat_pad = grid(6.0, 6.0, 8, 8, True)
    assert_mesh_valid(hf, 200, 200, True, True, "heightfield")
    assert_mesh_valid(flat_pad, 25, 32, True, True, "grid")

    var m_terrain = mat_clay(Vec3(0.28, 0.44, 0.22))
    var m_sss = mat_subsurface(Vec3(0.32, 0.72, 0.30), Vec3(0.65, 0.95, 0.28), Float32(0.9))
    var m_toon = mat_toon(
        Vec3(0.90, 0.44, 0.28),
        Vec3(0.38, 0.22, 0.34),
        Vec3(1.0, 0.90, 0.65),
        Float32(2.0),
    )

    var bare_png = tmp_dir + "/c2_bare_terrain.png"
    var stage_bare = Stage3D(
        "Case2 Bare Terrain",
        width=320,
        height=180,
        mood="stylized_meadow",
        headless=True,
    )
    try:
        _ = stage_bare.add(hf, m_terrain, pos=Vec3(0.0, 0.0, 0.0))
        _ = stage_bare.add(flat_pad, m_terrain, pos=Vec3(0.0, 0.45, 0.0))
        stage_bare.set_camera(Vec3(0.0, 7.5, 12.5), Vec3(0.0, 0.2, 0.0), fov_deg=52.0)
        assert_true(stage_bare.capture_shot(bare_png), "capture bare terrain PNG")
        _ = assert_png_valid_and_non_blank(bare_png, 320, 180, 10, "bare terrain PNG")
    finally:
        stage_bare.app.shutdown()

    var stage = Stage3D(
        "Case2 Scatter x SSS+Toon",
        width=320,
        height=180,
        mood="stylized_meadow",
        headless=True,
    )
    try:
        _ = stage.add(hf, m_terrain, pos=Vec3(0.0, 0.0, 0.0))
        _ = stage.add(flat_pad, m_terrain, pos=Vec3(0.0, 0.45, 0.0))
        stage.set_camera(Vec3(0.0, 7.5, 12.5), Vec3(0.0, 0.2, 0.0), fov_deg=52.0)

        var scattered_sss = stage.scatter(
            icosahedron(0.42, 1, True),
            m_sss,
            hf,
            count=36,
            min_dist=Float32(1.0),
            seed=101,
            yaw_jitter=Float32(180.0),
            scale_min=Float32(0.7),
            scale_max=Float32(1.3),
            tilt_max_deg=Float32(10.0),
            noise_mask_threshold=Float32(0.1),
            align_normal=True,
        )
        assert_true(len(scattered_sss) > 0, "stage.scatter must return non-empty handle list for subsurface instances")
        var scattered_toon = stage.scatter(
            torus(0.28, 0.09, 16, 10, True),
            m_toon,
            flat_pad,
            count=14,
            min_dist=Float32(0.8),
            seed=202,
            yaw_jitter=Float32(180.0),
            scale_min=Float32(0.8),
            scale_max=Float32(1.2),
        )
        assert_true(len(scattered_toon) > 0, "stage.scatter must return non-empty handle list for toon instances")

        var out_png = tmp_dir + "/c2_scatter_sss_toon.png"
        assert_true(stage.capture_shot(out_png), "capture scatter sss+toon")
        _ = assert_png_valid_and_non_blank(out_png, 320, 180, 12, "scatter sss+toon PNG")
        assert_pngs_differ(
            bare_png,
            out_png,
            0.005,
            2,
            "stage.scatter must visibly populate terrain with subsurface and toon instances",
        )
    finally:
        stage.app.shutdown()


def _case_3_merge_x_bake_pbr_maps(tmp_dir: String) raises:
    var parts = List[NativeMesh]()
    parts.append(box(1.4, 0.25, 1.4, 0.03, False))
    parts.append(cylinder(0.42, 0.55, 1.1, 18, True))
    parts.append(torus(0.60, 0.16, 24, 14, True))
    var merged = merge(parts)
    assert_mesh_valid(merged, 40, 40, True, True, "merged sculptural assembly")

    var untex_png = tmp_dir + "/c3_merge_untextured.png"
    var stage_untex = Stage3D(
        "Case3 Merge Untextured",
        width=320,
        height=180,
        mood="golden_hour",
        headless=True,
    )
    try:
        var m_untex = mat_pbr(
            Vec3(0.78, 0.72, 0.64),
            roughness=Float32(0.40),
            metallic=Float32(0.35),
        )
        _ = stage_untex.add(merged, m_untex, pos=Vec3(0.0, 0.2, 0.0), rot_deg=Vec3(0.0, 22.0, 0.0))
        stage_untex.sun(Float32(45.0), Float32(32.0))
        stage_untex.set_camera(Vec3(0.0, 1.4, 3.2), Vec3(0.0, 0.2, 0.0), fov_deg=50.0)
        assert_true(stage_untex.capture_shot(untex_png), "capture untextured merged mesh")
        _ = assert_png_valid_and_non_blank(untex_png, 320, 180, 12, "untextured merged PNG")
    finally:
        stage_untex.app.shutdown()

    var out_png = tmp_dir + "/c3_merge_bake_pbr.png"
    var stage = Stage3D(
        "Case3 Merge x BakePBR",
        width=320,
        height=180,
        mood="golden_hour",
        headless=True,
    )
    try:
        if env_flag("FLINT_REQUIRE_GPU"):
            assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU requires Vulkan")

        var alb = TexCanvas(128, 128)
        alb.voronoi(Float32(6.0), 33)
        var hgt = TexCanvas(128, 128)
        hgt.ridged(Float32(4.0), 4, 55)

        var baked = bake_pbr_maps(hgt, strength=Float32(2.2))
        var slot_alb = alb.upload(stage)
        var slot_nrm = baked.normal.upload(stage)
        var slot_rgh = baked.roughness.upload(stage)

        _assert_tex_slot(stage, slot_alb, "baked albedo")
        _assert_tex_slot(stage, slot_nrm, "baked normal")
        _assert_tex_slot(stage, slot_rgh, "baked roughness")

        var mat = mat_pbr(
            Vec3(0.78, 0.72, 0.64),
            roughness=Float32(0.40),
            metallic=Float32(0.35),
            albedo_tex=slot_alb,
            normal_tex=slot_nrm,
            rough_tex=slot_rgh,
        )

        _ = stage.add(merged, mat, pos=Vec3(0.0, 0.2, 0.0), rot_deg=Vec3(0.0, 22.0, 0.0))
        stage.sun(Float32(45.0), Float32(32.0))
        stage.set_camera(Vec3(0.0, 1.4, 3.2), Vec3(0.0, 0.2, 0.0), fov_deg=50.0)

        assert_true(stage.capture_shot(out_png), "capture merge + bake_pbr_maps")
        _ = assert_png_valid_and_non_blank(out_png, 320, 180, 12, "merge + bake_pbr_maps PNG")
        assert_pngs_differ(
            untex_png,
            out_png,
            0.01,
            2,
            "PBR-baked merged mesh must visibly differ from untextured merged mesh",
        )
    finally:
        stage.app.shutdown()


def _case_4_recompute_normals_x_canvas_2d_draw_x_clearcoat_irid(tmp_dir: String) raises:
    var m_a = recompute_normals(box(0.85, 0.85, 0.85, 0.06, False), Float32(35.0))
    var m_b = recompute_normals(icosahedron(0.62, 2, True), Float32(75.0))
    assert_mesh_valid(m_a, 8, 12, True, True, "recompute_normals box")
    assert_mesh_valid(m_b, 20, 20, True, True, "recompute_normals icosahedron")

    var stage = Stage3D(
        "Case4 Recompute x 2D Draw x Clearcoat/Irid",
        width=320,
        height=180,
        mood="void_gallery",
        headless=True,
    )
    try:
        var canvas = TexCanvas(128, 128)
        canvas.gradient(0xFF182848, 0xFF4B6CB7, True)
        canvas.fill_rect(12, 12, 44, 44, 0xFFE63946)
        canvas.fill_circle(92, 92, 24, 0xFFF4A261)
        canvas.stroke_line(8, 116, 120, 12, 0xFFF1FAEE, 3)
        canvas.blur(1)
        var draw_slot = canvas.upload(stage)
        _assert_tex_slot(stage, draw_slot, "2d_draw")

        var m_cc = mat_clearcoat(Vec3(0.80, 0.14, 0.18), Float32(0.24), Float32(0.95), Float32(0.04))
        var m_irid = mat_iridescent(Vec3(0.24, 0.28, 0.38), Float32(0.16), Float32(1.0), Float32(440.0))
        var m_drawn = mat_pbr(
            Vec3(0.95, 0.95, 0.95),
            roughness=Float32(0.28),
            metallic=Float32(0.10),
            albedo_tex=draw_slot,
        )

        _ = stage.add(grid(10.0, 10.0, 8, 8, True), m_drawn, pos=Vec3(0.0, -0.75, 0.0))
        _ = stage.add(m_a, m_cc, pos=Vec3(-1.1, 0.15, 0.0), rot_deg=Vec3(0.0, 30.0, 0.0))
        _ = stage.add(m_b, m_irid, pos=Vec3(1.1, 0.25, 0.0))
        _ = stage.point_light(Vec3(0.0, 2.5, 2.5), Vec3(1.0, 0.96, 0.90), Float32(20.0), Float32(12.0))
        stage.frame_all(padding=1.15)

        var out_png = tmp_dir + "/c4_recompute_2d_cc_irid.png"
        assert_true(stage.capture_shot(out_png), "capture recompute + 2D draw + clearcoat/irid")
        _ = assert_png_valid_and_non_blank(out_png, 320, 180, 12, "recompute + 2D draw PNG")
    finally:
        stage.app.shutdown()


def main() raises:
    var runner = CreativeSuiteRunner("t3_m2_m3_shapes_textures_mats")
    var tmp_dir = make_tmp_dir("t3_m2_m3")
    try:
        try:
            _case_1_mesh_uvs_x_texcanvas_patterns(tmp_dir)
            runner.pass_case("t3_m2_m3_mesh_uvs_x_texcanvas_patterns")
        except e:
            runner.fail_case("t3_m2_m3_mesh_uvs_x_texcanvas_patterns", String(e))

        try:
            _case_2_scatter_x_subsurface_and_toon(tmp_dir)
            runner.pass_case("t3_m2_m3_scatter_x_subsurface_and_toon")
        except e:
            runner.fail_case("t3_m2_m3_scatter_x_subsurface_and_toon", String(e))

        try:
            _case_3_merge_x_bake_pbr_maps(tmp_dir)
            runner.pass_case("t3_m2_m3_merge_x_bake_pbr_maps")
        except e:
            runner.fail_case("t3_m2_m3_merge_x_bake_pbr_maps", String(e))

        try:
            _case_4_recompute_normals_x_canvas_2d_draw_x_clearcoat_irid(tmp_dir)
            runner.pass_case("t3_m2_m3_recompute_normals_x_canvas_2d_draw_x_clearcoat_irid")
        except e:
            runner.fail_case(
                "t3_m2_m3_recompute_normals_x_canvas_2d_draw_x_clearcoat_irid",
                String(e),
            )
    finally:
        rm_rf_tmp(tmp_dir)

    runner.finish()
