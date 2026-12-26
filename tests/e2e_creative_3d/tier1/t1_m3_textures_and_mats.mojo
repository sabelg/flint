# PHASES: m3
"""Tier 1 Feature Coverage: Area A3 — TexCanvas Patterns, 2D Drawing, Baking, GPU Upload & mat_* Presets (F14, F15, F16, F17)."""

from e2e_creative_3d.common.creative_test_utils import (
    CreativeSuiteRunner,
    assert_equal,
    assert_png_valid_and_non_blank,
    assert_pngs_differ,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)
from flint.core.math import Vec3
from flint.platform.os import env_flag
from flint.procedural.shapes import box, cylinder, icosahedron, sphere, torus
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
from flint.render.render_world import RENDER_TIER_0_HEADLESS_SIMD, ScalableRenderer
from flint.sketch import (
    STAGE_MAT_CEL,
    STAGE_MAT_GLASS,
    STAGE_MAT_PBR,
    Stage3D,
    StageMaterial,
)


def _count_distinct(pixels: List[UInt32], cap: Int = 32) -> Int:
    var seen = List[UInt32](capacity=cap)
    for i in range(len(pixels)):
        var p = pixels[i]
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


def _pixels_equal(a: List[UInt32], b: List[UInt32]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _case_texcanvas_all_patterns_and_noise() raises:
    var c_chk1 = TexCanvas(128, 128)
    c_chk1.checker(16)
    var c_chk2 = TexCanvas(128, 128)
    c_chk2.checker(16)
    assert_equal(c_chk1.width, 128)
    assert_equal(c_chk1.height, 128)
    assert_equal(len(c_chk1.pixels), 128 * 128)
    assert_true(_pixels_equal(c_chk1.pixels, c_chk2.pixels), "checker must be deterministic")
    assert_true(_count_distinct(c_chk1.pixels) >= 2, "checker must have >= 2 colors")

    var c_brk = TexCanvas(128, 128)
    c_brk.brick()
    var c_wood = TexCanvas(128, 128)
    c_wood.wood_grain()
    var c_marb = TexCanvas(128, 128)
    c_marb.marble()
    var c_grad = TexCanvas(128, 128)
    c_grad.gradient()
    var c_s2 = TexCanvas(128, 128)
    c_s2.simplex2d()
    var c_s3 = TexCanvas(128, 128)
    c_s3.simplex3d()
    var c_fbm = TexCanvas(128, 128)
    c_fbm.fbm()
    var c_rdg = TexCanvas(128, 128)
    c_rdg.ridged()
    var c_vor = TexCanvas(128, 128)
    c_vor.voronoi()
    var c_wor = TexCanvas(128, 128)
    c_wor.worley()

    assert_true(_count_distinct(c_brk.pixels) >= 2, "brick non-uniform")
    assert_true(_count_distinct(c_wood.pixels) >= 8, "wood_grain non-uniform")
    assert_true(_count_distinct(c_marb.pixels) >= 8, "marble non-uniform")
    assert_true(_count_distinct(c_grad.pixels) >= 8, "gradient non-uniform")
    assert_true(_count_distinct(c_s2.pixels) >= 8, "simplex2d non-uniform")
    assert_true(_count_distinct(c_s3.pixels) >= 8, "simplex3d non-uniform")
    assert_true(_count_distinct(c_fbm.pixels) >= 8, "fbm non-uniform")
    assert_true(_count_distinct(c_rdg.pixels) >= 8, "ridged non-uniform")
    assert_true(_count_distinct(c_vor.pixels) >= 8, "voronoi non-uniform")
    assert_true(_count_distinct(c_wor.pixels) >= 8, "worley non-uniform")

    assert_true(not _pixels_equal(c_chk1.pixels, c_brk.pixels), "checker != brick")
    assert_true(not _pixels_equal(c_wood.pixels, c_marb.pixels), "wood_grain != marble")
    assert_true(not _pixels_equal(c_fbm.pixels, c_vor.pixels), "fbm != voronoi")


def _case_texcanvas_2d_drawing_and_blur() raises:
    var canvas = TexCanvas(64, 64)
    var bg = canvas.pixels[0]
    canvas.fill_rect(8, 8, 20, 20, 0xFFFF2020)
    canvas.fill_circle(44, 44, 12, 0xFF20FF20)
    canvas.stroke_line(4, 60, 60, 4, 0xFF2020FF, width=2)

    assert_true(canvas.pixels[18 * 64 + 18] != bg, "fill_rect interior unchanged")
    assert_true(canvas.pixels[44 * 64 + 44] != bg, "fill_circle center unchanged")
    assert_true(canvas.pixels[32 * 64 + 32] != bg, "stroke_line midpoint unchanged")

    var before_blur = canvas.pixels.copy()
    canvas.blur(radius=2)
    assert_true(not _pixels_equal(before_blur, canvas.pixels), "blur did not alter sharp edges")


def _case_texcanvas_height_to_normal_and_bake_pbr() raises:
    var h = TexCanvas(128, 128)
    h.brick()
    var nrm = height_to_normal(h, strength=2.0)
    assert_equal(nrm.width, 128)
    assert_equal(nrm.height, 128)
    assert_equal(len(nrm.pixels), 128 * 128)

    var z_sum = Int64(0)
    for i in range(len(nrm.pixels)):
        z_sum += Int64(nrm.pixels[i] & UInt32(0xFF))
    var z_avg = Float64(z_sum) / Float64(len(nrm.pixels))
    assert_true(z_avg > 128.0, "tangent-space normal Z/blue average expected > 128")

    var baked = bake_pbr_maps(h, strength=2.0)
    assert_equal(baked.normal.width, 128)
    assert_equal(baked.roughness.width, 128)
    assert_true(_count_distinct(baked.roughness.pixels) >= 2, "baked roughness/ORM should vary")


def _case_texcanvas_gpu_upload_and_budget() raises:
    var t0 = ScalableRenderer(tier=RENDER_TIER_0_HEADLESS_SIMD, width=64, height=64)
    var tex = TexCanvas(64, 64)
    tex.checker(8)
    assert_equal(tex.upload(t0), -1, "Tier 0 upload must return -1 safely")

    var stage = Stage3D("Tex Upload", width=160, height=120, headless=True)
    if env_flag("FLINT_REQUIRE_GPU"):
        assert_true(stage.uses_vulkan(), "FLINT_REQUIRE_GPU=1 expects Vulkan")
    var slot = tex.upload(stage)
    if stage.uses_vulkan():
        assert_true(slot >= 0 and slot <= 254, "bindless slot out of 0..254 budget")
    else:
        assert_equal(slot, -1)
    stage.app.shutdown()


def _case_mat_pbr_and_mat_emissive(tmp_dir: String) raises:
    var m_flat = mat_pbr(Vec3(0.75, 0.45, 0.25), roughness=0.55, metallic=0.1)
    assert_equal(m_flat.kind, STAGE_MAT_PBR)

    var alb = TexCanvas(128, 128)
    alb.checker(16)
    var h = TexCanvas(128, 128)
    h.brick()
    var nrm = height_to_normal(h, strength=2.2)
    var rgh = TexCanvas(128, 128)
    rgh.fbm()

    var m_tex = mat_pbr(
        Vec3(1.0, 1.0, 1.0),
        roughness=0.5,
        metallic=0.1,
        albedo_tex=alb,
        normal_tex=nrm,
        rough_tex=rgh,
    )
    assert_equal(m_tex.kind, STAGE_MAT_PBR)

    var m_emi = mat_emissive(Vec3(0.2, 0.85, 1.0), intensity=6.0)
    assert_equal(m_emi.kind, STAGE_MAT_PBR)
    assert_true(m_emi.asset.emissive.y > Float32(4.0))

    var sph = sphere(1.0, segs=24, smooth=True)
    var s1 = Stage3D("PBR Flat", width=240, height=160, mood="overcast_studio", headless=True)
    _ = s1.add(sph, m_flat)
    s1.set_camera(Vec3(0.0, 0.4, 3.0), Vec3(0.0, 0.0, 0.0))
    var p_flat = tmp_dir + "/m3_pbr_flat.png"
    assert_true(s1.capture_shot(p_flat))
    s1.app.shutdown()

    var s2 = Stage3D("PBR Tex", width=240, height=160, mood="overcast_studio", headless=True)
    _ = s2.add(sph, m_tex)
    s2.set_camera(Vec3(0.0, 0.4, 3.0), Vec3(0.0, 0.0, 0.0))
    var p_tex = tmp_dir + "/m3_pbr_tex.png"
    assert_true(s2.capture_shot(p_tex))
    s2.app.shutdown()

    _ = assert_png_valid_and_non_blank(p_flat, 240, 160, 16)
    _ = assert_png_valid_and_non_blank(p_tex, 240, 160, 16)
    assert_pngs_differ(p_flat, p_tex, min_diff_frac=0.01, msg="textured mat_pbr must differ from flat")


def _case_mat_glass_and_mat_toon(tmp_dir: String) raises:
    var m_glass = mat_glass(Vec3(0.75, 0.94, 1.0), roughness=0.06, ior=1.52, thickness=0.35)
    var m_toon = mat_toon(
        Vec3(0.90, 0.35, 0.25),
        shadow_tint=Vec3(0.32, 0.20, 0.42),
        rim_color=Vec3(0.95, 0.90, 0.65),
        outline_px=2.5,
    )
    var m_clay = mat_clay(Vec3(0.78, 0.72, 0.66))
    assert_equal(m_glass.kind, STAGE_MAT_GLASS)
    assert_equal(m_toon.kind, STAGE_MAT_CEL)
    assert_equal(m_clay.kind, STAGE_MAT_PBR)

    var obj = torus(0.8, 0.3, segs=28, sides=14, smooth=True)
    var s_clay = Stage3D("Clay", width=240, height=160, mood="overcast_studio", headless=True)
    _ = s_clay.add(obj, m_clay)
    s_clay.set_camera(Vec3(0.0, 1.0, 3.0), Vec3(0.0, 0.0, 0.0))
    var p_clay = tmp_dir + "/m3_clay.png"
    assert_true(s_clay.capture_shot(p_clay))
    s_clay.app.shutdown()

    var s_toon = Stage3D("Toon", width=240, height=160, mood="overcast_studio", headless=True)
    _ = s_toon.add(obj, m_toon)
    s_toon.set_camera(Vec3(0.0, 1.0, 3.0), Vec3(0.0, 0.0, 0.0))
    var p_toon = tmp_dir + "/m3_toon.png"
    assert_true(s_toon.capture_shot(p_toon))
    s_toon.app.shutdown()

    var s_glass = Stage3D("Glass", width=240, height=160, mood="overcast_studio", headless=True)
    _ = s_glass.add(box(2.5, 0.15, 2.5), m_clay, pos=Vec3(0.0, -1.0, 0.0))
    _ = s_glass.add(obj, m_glass)
    s_glass.set_camera(Vec3(0.0, 1.0, 3.0), Vec3(0.0, 0.0, 0.0))
    var p_glass = tmp_dir + "/m3_glass.png"
    assert_true(s_glass.capture_shot(p_glass))
    s_glass.app.shutdown()

    _ = assert_png_valid_and_non_blank(p_clay, 240, 160, 16)
    _ = assert_png_valid_and_non_blank(p_toon, 240, 160, 16)
    _ = assert_png_valid_and_non_blank(p_glass, 240, 160, 16)
    assert_pngs_differ(p_clay, p_toon, min_diff_frac=0.01)
    assert_pngs_differ(p_clay, p_glass, min_diff_frac=0.01)


def _case_mat_all_eight_presets_render(tmp_dir: String) raises:
    var m0 = mat_pbr(Vec3(0.80, 0.25, 0.22), roughness=0.35, metallic=0.85)
    var m1 = mat_emissive(Vec3(1.0, 0.65, 0.15), intensity=5.0)
    var m2 = mat_glass(Vec3(0.70, 0.92, 1.0), roughness=0.05, ior=1.50, thickness=0.25)
    var m3 = mat_toon(Vec3(0.25, 0.72, 0.88), Vec3(0.15, 0.28, 0.45), Vec3(1.0, 0.95, 0.8), 2.0)
    var m4 = mat_subsurface(Vec3(0.88, 0.42, 0.36), sss_color=Vec3(1.0, 0.25, 0.18), strength=0.7)
    var m5 = mat_iridescent(Vec3(0.22, 0.24, 0.30), roughness=0.18, strength=0.85)
    var m6 = mat_clearcoat(Vec3(0.14, 0.36, 0.85), roughness=0.35, clearcoat=1.0)
    var m7 = mat_clay(Vec3(0.76, 0.70, 0.64))

    assert_true(m4.asset.subsurface_amount > Float32(0.0), "mat_subsurface must set subsurface_amount")
    assert_true(m5.asset.iridescence > Float32(0.0), "mat_iridescent must set iridescence")
    assert_true(m6.asset.clearcoat > Float32(0.0), "mat_clearcoat must set clearcoat")

    var stage = Stage3D("All 8 Mats", width=320, height=180, mood="overcast_studio", headless=True)
    var sph = sphere(0.55, segs=20, smooth=True)
    _ = stage.add(box(6.0, 0.15, 3.0), m7, pos=Vec3(0.0, -0.7, 0.0))
    _ = stage.add(sph, m0, pos=Vec3(-3.5, 0.2, 0.0))
    _ = stage.add(sph, m1, pos=Vec3(-2.5, 0.2, 0.0))
    _ = stage.add(sph, m2, pos=Vec3(-1.5, 0.2, 0.0))
    _ = stage.add(sph, m3, pos=Vec3(-0.5, 0.2, 0.0))
    _ = stage.add(sph, m4, pos=Vec3(0.5, 0.2, 0.0))
    _ = stage.add(sph, m5, pos=Vec3(1.5, 0.2, 0.0))
    _ = stage.add(sph, m6, pos=Vec3(2.5, 0.2, 0.0))
    _ = stage.add(sph, m7, pos=Vec3(3.5, 0.2, 0.0))

    stage.frame_all(padding=1.12)
    var out_png = tmp_dir + "/m3_all_8_mats.png"
    assert_true(stage.capture_shot(out_png))
    stage.app.shutdown()
    _ = assert_png_valid_and_non_blank(out_png, 320, 180, 32)


def _case_p3_five_materials_showcase(tmp_dir: String) raises:
    # 1. Procedural wood
    var wood_alb = TexCanvas(128, 128)
    wood_alb.wood_grain()
    var wood_nrm = height_to_normal(wood_alb, strength=1.5)
    var wood_mat = mat_pbr(Vec3(0.85, 0.65, 0.45), roughness=0.62, metallic=0.0, albedo_tex=wood_alb, normal_tex=wood_nrm)

    # 2. Weathered stone
    var stone_h = TexCanvas(128, 128)
    stone_h.fbm()
    var stone_nrm = height_to_normal(stone_h, strength=2.5)
    var stone_mat = mat_pbr(Vec3(0.54, 0.52, 0.48), roughness=0.86, metallic=0.0, albedo_tex=stone_h, normal_tex=stone_nrm)

    # 3. Brushed metal
    var metal_h = TexCanvas(128, 128)
    metal_h.gradient()
    var metal_nrm = height_to_normal(metal_h, strength=1.0)
    var metal_mat = mat_pbr(Vec3(0.84, 0.86, 0.88), roughness=0.28, metallic=0.95, normal_tex=metal_nrm)

    # 4. Frosted glass
    var frosted_mat = mat_glass(Vec3(0.80, 0.94, 0.98), roughness=0.32, ior=1.48, thickness=0.4)

    # 5. Stylized foliage
    var foliage_mat = mat_subsurface(Vec3(0.22, 0.62, 0.24), sss_color=Vec3(0.55, 0.88, 0.22), strength=0.65)

    var stage = Stage3D("P3 Materials", width=320, height=180, mood="overcast_studio", headless=True)
    _ = stage.add(box(5.5, 0.15, 2.5), stone_mat, pos=Vec3(0.0, -0.8, 0.0))
    _ = stage.add(cylinder(0.45, 0.45, 1.3, segs=20), wood_mat, pos=Vec3(-2.4, 0.0, 0.0))
    _ = stage.add(icosahedron(0.6, detail=2), stone_mat, pos=Vec3(-1.2, 0.0, 0.0))
    _ = stage.add(torus(0.55, 0.18, segs=24, sides=12), metal_mat, pos=Vec3(0.0, 0.0, 0.0))
    _ = stage.add(sphere(0.58, segs=24), frosted_mat, pos=Vec3(1.2, 0.0, 0.0))
    _ = stage.add(icosahedron(0.62, detail=2), foliage_mat, pos=Vec3(2.4, 0.0, 0.0))
    stage.frame_all(padding=1.15)
    var out_png = tmp_dir + "/m3_p3_showcase.png"
    assert_true(stage.capture_shot(out_png))
    stage.app.shutdown()
    _ = assert_png_valid_and_non_blank(out_png, 320, 180, 32)


def main() raises:
    var runner = CreativeSuiteRunner("t1_m3_textures_and_mats")
    var tmp_dir = make_tmp_dir("t1_m3_texmats")

    try:
        _case_texcanvas_all_patterns_and_noise()
        runner.pass_case("m3_texcanvas_all_patterns_and_noise")
    except e:
        runner.fail_case("m3_texcanvas_all_patterns_and_noise", String(e))

    try:
        _case_texcanvas_2d_drawing_and_blur()
        runner.pass_case("m3_texcanvas_2d_drawing_and_blur")
    except e:
        runner.fail_case("m3_texcanvas_2d_drawing_and_blur", String(e))

    try:
        _case_texcanvas_height_to_normal_and_bake_pbr()
        runner.pass_case("m3_texcanvas_height_to_normal_and_bake_pbr")
    except e:
        runner.fail_case("m3_texcanvas_height_to_normal_and_bake_pbr", String(e))

    try:
        _case_texcanvas_gpu_upload_and_budget()
        runner.pass_case("m3_texcanvas_gpu_upload_and_budget")
    except e:
        runner.fail_case("m3_texcanvas_gpu_upload_and_budget", String(e))

    try:
        _case_mat_pbr_and_mat_emissive(tmp_dir)
        runner.pass_case("m3_mat_pbr_and_mat_emissive")
    except e:
        runner.fail_case("m3_mat_pbr_and_mat_emissive", String(e))

    try:
        _case_mat_glass_and_mat_toon(tmp_dir)
        runner.pass_case("m3_mat_glass_and_mat_toon")
    except e:
        runner.fail_case("m3_mat_glass_and_mat_toon", String(e))

    try:
        _case_mat_all_eight_presets_render(tmp_dir)
        runner.pass_case("m3_mat_all_eight_presets_render")
    except e:
        runner.fail_case("m3_mat_all_eight_presets_render", String(e))

    try:
        _case_p3_five_materials_showcase(tmp_dir)
        runner.pass_case("m3_p3_five_materials_showcase")
    except e:
        runner.fail_case("m3_p3_five_materials_showcase", String(e))

    rm_rf_tmp(tmp_dir)
    runner.finish()
