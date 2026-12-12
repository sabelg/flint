# PHASES: m1,m2,m3
"""Tier 4 Scenario 3: Phase 3 Exit Scene — <15-line procedural wood, stone, metal, glass & foliage showcase."""

from flint.core.math import Vec3
from flint.platform.os import env_flag
from flint.procedural.shapes import box, cylinder, sphere, torus
from flint.procedural.textures import (
    TexCanvas,
    mat_clay,
    mat_glass,
    mat_pbr,
    mat_subsurface,
)
from flint.sketch import Stage3D, StageMaterial
from e2e_creative_3d.common import (
    CreativeSuiteRunner,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)


def _mat_wood(mut stage: Stage3D) -> StageMaterial:
    var h = TexCanvas(256, 256)
    h.wood_grain(scale=6.0, rings=14.0, seed=11)
    var nrm = h.height_to_normal(strength=2.2)
    var orm = h.bake_pbr_maps(roughness_base=0.58, roughness_range=0.22, metallic=0.0)
    return mat_pbr(
        Vec3(0.55, 0.34, 0.18),
        roughness=0.62,
        metallic=0.0,
        albedo_tex=h.upload_albedo(stage),
        normal_tex=nrm.upload_normal(stage),
        rough_tex=orm.upload_orm(stage),
    )


def _mat_weathered_stone(mut stage: Stage3D) -> StageMaterial:
    var h = TexCanvas(256, 256)
    h.brick(rows=6, cols=4, mortar=0.08)
    h.fbm(scale=5.0, octaves=4, seed=23, blend=0.35)
    h.ridged(scale=7.0, octaves=3, seed=29, blend=0.20)
    var nrm = h.height_to_normal(strength=3.0)
    var orm = h.bake_pbr_maps(roughness_base=0.82, roughness_range=0.14, metallic=0.0)
    return mat_pbr(
        Vec3(0.46, 0.44, 0.40), roughness=0.84, metallic=0.0,
        albedo_tex=h.upload_albedo(stage), normal_tex=nrm.upload_normal(stage), rough_tex=orm.upload_orm(stage),
    )


def _mat_brushed_metal(mut stage: Stage3D) -> StageMaterial:
    var h = TexCanvas(256, 256)
    h.gradient(Vec3(0.45, 0.45, 0.45), Vec3(0.55, 0.55, 0.55), vertical=False)
    for y in range(0, 256, 3):
        h.stroke_line(0, y, 255, y, color=0xFFB8BCC4, thickness=1)
    h.simplex2d(scale=36.0, seed=41, blend=0.22)
    h.blur(radius=1)
    var nrm = h.height_to_normal(strength=1.2)
    var orm = h.bake_pbr_maps(roughness_base=0.24, roughness_range=0.10, metallic=0.95)
    return mat_pbr(
        Vec3(0.78, 0.80, 0.84), roughness=0.24, metallic=0.95,
        albedo_tex=h.upload_albedo(stage), normal_tex=nrm.upload_normal(stage), rough_tex=orm.upload_orm(stage),
    )


def _mat_frosted_glass() -> StageMaterial:
    return mat_glass(
        tint=Vec3(0.84, 0.94, 0.98),
        roughness=0.22,
        ior=1.52,
        thickness=0.35,
    )


def _mat_stylized_foliage(mut stage: Stage3D) -> StageMaterial:
    var c = TexCanvas(256, 256)
    c.voronoi(scale=7.0, seed=77)
    for i in range(12):
        c.fill_circle(24 + (i * 19) % 210, 28 + (i * 37) % 200, radius=14, color=0xFF4CA844)
    return mat_subsurface(
        color=Vec3(0.22, 0.62, 0.24),
        sss_color=Vec3(0.55, 0.88, 0.22),
        strength=0.65,
        albedo_tex=c.upload_albedo(stage),
    )


def _assert_slot_budget(stage: Stage3D, mat: StageMaterial, label: String) raises:
    if stage.uses_vulkan():
        var alb = Int(mat.asset.albedo_slot)
        if alb != 0xFFFF:
            assert_true(alb >= 0 and alb <= 254, label + " albedo_slot out of 0..254")
        var nrm = Int(mat.asset.normal_slot)
        if nrm != 0xFFFF:
            assert_true(nrm >= 0 and nrm <= 254, label + " normal_slot out of 0..254")
        var orm = Int(mat.asset.orm_slot)
        if orm != 0xFFFF:
            assert_true(orm >= 0 and orm <= 254, label + " orm_slot out of 0..254")


def main() raises:
    var runner = CreativeSuiteRunner("t4_m3_p3_material_showcase")
    var tmp_dir = make_tmp_dir("t4_m3_materials")
    var shot_studio = tmp_dir + "/p3_overcast_studio.png"
    var shot_golden = tmp_dir + "/p3_golden_hour.png"

    try:
        var stage = Stage3D(
            "Phase 3 Exit - Procedural Material Showcase",
            width=640,
            height=360,
            mood="overcast_studio",
            headless=True,
        )

        var wood_mat = _mat_wood(stage)
        var stone_mat = _mat_weathered_stone(stage)
        var metal_mat = _mat_brushed_metal(stage)
        var glass_mat = _mat_frosted_glass()
        var foliage_mat = _mat_stylized_foliage(stage)
        var plinth_mat = mat_clay(Vec3(0.68, 0.67, 0.65))

        try:
            if env_flag("FLINT_REQUIRE_GPU"):
                assert_true(stage.uses_vulkan(), "expected Vulkan Tier 2 renderer when FLINT_REQUIRE_GPU=1")
            _assert_slot_budget(stage, wood_mat, "wood")
            _assert_slot_budget(stage, stone_mat, "stone")
            _assert_slot_budget(stage, metal_mat, "metal")
            _assert_slot_budget(stage, foliage_mat, "foliage")
            if stage.uses_vulkan():
                assert_true(Int(wood_mat.asset.albedo_slot) <= 254, "wood albedo must be uploaded")
                assert_true(Int(stone_mat.asset.normal_slot) <= 254, "stone normal must be uploaded")
                assert_true(Int(metal_mat.asset.orm_slot) <= 254, "metal orm must be uploaded")
                assert_true(Int(foliage_mat.asset.albedo_slot) <= 254, "foliage albedo must be uploaded")
            runner.pass_case("p3_procedural_textures_and_bindless_slots")
        except e:
            runner.fail_case("p3_procedural_textures_and_bindless_slots", String(e))

        try:
            var floor_mesh = box(Float32(14.0), Float32(0.2), Float32(6.0), bevel=Float32(0.03))
            var pedestal_mesh = cylinder(Float32(0.55), Float32(0.62), Float32(0.9), segs=24, smooth=True)
            var orb_mesh = sphere(Float32(0.62), segs=32, smooth=True)
            var ring_mesh = torus(Float32(0.52), Float32(0.16), segs=32, sides=16, smooth=True)

            _ = stage.add(floor_mesh, plinth_mat, pos=Vec3(0.0, -0.1, 0.0))

            var xs: List[Float32] = [-4.4, -2.2, 0.0, 2.2, 4.4]
            var mats = List[StageMaterial]()
            mats.append(wood_mat^)
            mats.append(stone_mat^)
            mats.append(metal_mat^)
            mats.append(glass_mat^)
            mats.append(foliage_mat^)

            for i in range(5):
                var px = xs[i]
                _ = stage.add(pedestal_mesh, plinth_mat, pos=Vec3(px, 0.0, 0.0))
                _ = stage.add(orb_mesh, mats[i], pos=Vec3(px, 1.55, 0.0))
                if i == 2:
                    _ = stage.add(ring_mesh, mats[i], pos=Vec3(px, 1.55, 0.0), rot_deg=Vec3(55.0, 20.0, 0.0))

            stage.sun(azimuth_deg=35.0, elevation_deg=42.0)
            _ = stage.point_light(Vec3(0.0, 3.6, 2.4), Vec3(1.0, 0.96, 0.90), intensity=20.0, radius=16.0)
            stage.set_camera(Vec3(0.0, 2.4, 7.6), Vec3(0.0, 1.2, 0.0), fov_deg=46.0)

            assert_true(stage.capture_shot(shot_studio), "capture_shot(overcast_studio) failed")
            _ = assert_png_valid_and_non_blank(
                shot_studio,
                min_width=320,
                min_height=180,
                min_distinct_colors=16,
                msg="Phase 3 overcast_studio showcase PNG",
            )
            runner.pass_case("p3_material_showcase_overcast_studio")
        except e:
            runner.fail_case("p3_material_showcase_overcast_studio", String(e))

        try:
            stage.mood("golden_hour")
            stage.sun(azimuth_deg=65.0, elevation_deg=18.0)
            assert_true(stage.capture_shot(shot_golden), "capture_shot(golden_hour) failed")
            _ = assert_png_valid_and_non_blank(
                shot_golden,
                min_width=320,
                min_height=180,
                min_distinct_colors=16,
                msg="Phase 3 golden_hour showcase PNG",
            )
            assert_pngs_differ(
                shot_studio,
                shot_golden,
                min_diff_frac=0.05,
                tolerance=2,
                msg="overcast_studio vs golden_hour material showcase diff",
            )
            runner.pass_case("p3_material_showcase_golden_hour_diff")
        except e:
            runner.fail_case("p3_material_showcase_golden_hour_diff", String(e))

        stage.app.shutdown()
    finally:
        rm_rf_tmp(tmp_dir)

    runner.finish()
