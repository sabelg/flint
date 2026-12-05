"""Tier 2 Boundary & Negative E2E Suite: Phase 3 `TexCanvas` & `mat_*` Presets (Area A3)."""
# PHASES: m3

from std.collections import List
from std.math import isfinite
from e2e_creative_3d.common.creative_test_utils import (
    CreativeSuiteRunner,
    assert_equal,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh
from flint.core.math import Vec3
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
from flint.render.render_world import (
    RENDER_TIER_0_HEADLESS_SIMD,
    ScalableRenderer,
)
from flint.sketch import Stage3D, StageMaterial


def _make_box() -> NativeMesh:
    var mb = MeshBuilder()
    mb.add_beveled_box(Vec3(), Vec3(0.5, 0.5, 0.5), bevel=0.04)
    return mb^.finish()


def case_texcanvas_zero_negative_1x1_and_non_pot() raises:
    var c0 = TexCanvas(0, 0)
    assert_true(c0.width >= 1 and c0.height >= 1, "TexCanvas(0,0) must clamp >= 1x1")
    c0.fbm(scale=4.0, seed=1)
    c0.blur(radius=1)

    var cneg = TexCanvas(-8, -16)
    assert_true(cneg.width >= 1 and cneg.height >= 1, "TexCanvas(-8,-16) must clamp >= 1x1")
    cneg.checker(4)

    var c1 = TexCanvas(1, 1)
    assert_equal(c1.width, 1)
    assert_equal(c1.height, 1)
    c1.simplex2d(scale=4.0, seed=7)
    c1.voronoi(scale=4.0, seed=7)
    c1.gradient(0xFF000000, 0xFFFFFFFF)

    # Non-power-of-two odd dimensions
    var cnpot = TexCanvas(127, 65)
    assert_equal(cnpot.width, 127)
    assert_equal(cnpot.height, 65)
    cnpot.brick()
    cnpot.wood_grain()
    cnpot.marble()
    assert_equal(len(cnpot.pixels), 127 * 65, "non-PoT pixel buffer must equal 127*65")


def case_texcanvas_out_of_bounds_drawing() raises:
    var c = TexCanvas(32, 24)
    var expected_len = c.width * c.height

    c.fill_rect(-100, -100, 50, 50, 0xFFFF0000)
    c.fill_rect(20, 12, 200, 200, 0xFF00FF00)
    c.fill_rect(10, 10, -20, -20, 0xFF0000FF)
    c.fill_circle(-10, -10, -5, 0xFFFFFFFF)
    c.fill_circle(500, 500, 12, 0xFF123456)
    c.stroke_line(-50, -50, -10, -10, 0xFFFFFF00, width=2)
    c.stroke_line(-20, 12, 100, 12, 0xFF00FFFF, width=0)
    assert_equal(len(c.pixels), expected_len, "OOB drawing must never resize or corrupt pixel buffer")


def case_texcanvas_blur_zero_neg_and_large() raises:
    var c = TexCanvas(32, 32)
    c.checker(4)
    var before_len = len(c.pixels)
    c.blur(radius=0)
    c.blur(radius=-5)
    c.blur(radius=256)
    assert_equal(len(c.pixels), before_len, "blur with 0, negative, or huge radius must keep buffer intact")


def case_height_to_normal_and_bake_bounds() raises:
    var c = TexCanvas(16, 16)
    c.gradient(0xFF000000, 0xFFFFFFFF)

    var n_zero = height_to_normal(c, strength=0.0)
    assert_equal(n_zero.width, 16)
    assert_equal(n_zero.height, 16)

    var n_neg = height_to_normal(c, strength=-4.0)
    assert_equal(n_neg.width, 16)

    var n_huge = height_to_normal(c, strength=1000.0)
    assert_equal(n_huge.width, 16)

    var c_min = TexCanvas(1, 1)
    c_min.fbm(scale=2.0, seed=3)
    var n_min = height_to_normal(c_min, strength=1.0)
    assert_equal(n_min.width, 1)
    assert_equal(n_min.height, 1)
    var baked = bake_pbr_maps(c, strength=2.0)
    assert_equal(baked.normal.width, 16)
    assert_equal(baked.roughness.width, 16)


def case_bindless_255_slot_budget_pressure() raises:
    # 1. Tier-0 renderer must cleanly return -1 for uploads
    var t0 = ScalableRenderer(tier=RENDER_TIER_0_HEADLESS_SIMD, width=64, height=64)
    var px = List[UInt32](length=16, fill=0xFFFFFFFF)
    assert_equal(t0.upload_bc7_texture(px, 4, 4), -1, "Tier 0 upload_bc7_texture must return -1")

    # 2. Vulkan Stage3D / ScalableRenderer 255-slot cap (0..254)
    var stage = Stage3D("Slot Budget Pressure", width=160, height=120, headless=True)
    _ = stage.add(_make_box(), StageMaterial.pbr())
    assert_true(stage.step(Float32(1.0 / 60.0)), "stage startup before slot saturation")

    var ren_ptr = stage.app.resources.get_ptr_mut[ScalableRenderer]()
    assert_true(Bool(ren_ptr), "ScalableRenderer resource missing")
    ref ren = ren_ptr.value()[unsafe_offset=0]
    var on_vulkan = ren.uses_vulkan()
    var initial_bindless = len(ren.gpu_slot[0].bindless_images) if on_vulkan else 0

    var accepted = 0
    var rejected = 0
    var max_slot = -1
    for i in range(265):
        # Distinct pixel pattern per upload so caching cannot collapse slots
        var c = TexCanvas(4, 4)
        var r = UInt32((i * 37) & 0xFF)
        var g = UInt32(((i * 73) ^ (i >> 8)) & 0xFF)
        var b = UInt32(((i * 19) + (i // 16)) & 0xFF)
        var rgb = UInt32(0xFF000000) | (r << 16) | (g << 8) | b
        c.fill_rect(0, 0, 4, 4, rgb)
        var slot = ren.upload_bc7_texture(c.pixels, 4, 4)
        if slot >= 0:
            assert_true(slot <= 254, "bindless slot must never exceed 254 (AaaMaterial 8-bit limit)")
            if slot > max_slot:
                max_slot = slot
            accepted += 1
        else:
            rejected += 1

    if on_vulkan:
        assert_true(
            initial_bindless + accepted <= 255,
            "initial_bindless + accepted must never exceed 255",
        )
        assert_true(
            initial_bindless + accepted == 255,
            "Vulkan uploads must saturate remaining 255-slot budget cleanly",
        )
        assert_true(
            rejected == 265 - accepted and rejected >= 10,
            "uploads past 255 slot budget must return -1 cleanly",
        )
    else:
        assert_equal(accepted, 0, "Tier 0 must return -1 for all uploads")
        assert_equal(rejected, 265)

    assert_true(stage.step(Float32(1.0 / 60.0)), "stage must survive 255-slot budget exhaustion without crash")
    stage.app.shutdown()


def case_mat_preset_extreme_bounds() raises:
    var nan32 = Float32(0.0) / Float32(0.0)
    var stage = Stage3D("Mat Presets Bounds", width=160, height=120, headless=True)
    var mesh = _make_box()

    var m1 = mat_pbr(color=Vec3(-1.0, 5.0, 0.5), roughness=-0.5, metallic=2.5)
    assert_true(m1.asset.roughness >= Float32(0.04) and m1.asset.roughness <= Float32(1.0))
    assert_true(m1.asset.metallic >= Float32(0.0) and m1.asset.metallic <= Float32(1.0))

    var m1_nan = mat_pbr(color=Vec3(0.5, 0.5, 0.5), roughness=nan32, metallic=nan32)
    assert_true(isfinite(m1_nan.asset.roughness) and isfinite(m1_nan.asset.metallic))

    var m2 = mat_emissive(Vec3(1.0, 0.3, 0.1), intensity=-10.0)
    assert_true(m2.asset.emissive.x >= Float32(0.0))

    var m3 = mat_glass(tint=Vec3(2.0, -1.0, 0.5), roughness=0.0, ior=0.2, thickness=-1.0)
    assert_true(m3.glass_params.ior >= Float32(1.0) and m3.glass_params.ior <= Float32(3.0))
    assert_true(m3.glass_params.roughness >= Float32(0.02))

    var m4 = mat_toon(Vec3(0.9, 0.4, 0.2), Vec3(0.2, 0.1, 0.3), Vec3(1.0, 1.0, 1.0), outline_px=-3.0)
    assert_true(m4.cel_params.outline_width_px >= Float32(0.0))

    var m5 = mat_subsurface(Vec3(0.9, 0.7, 0.6), Vec3(0.9, 0.2, 0.1), strength=5.0)
    assert_true(
        isfinite(m5.asset.subsurface_amount)
        and m5.asset.subsurface_amount > Float32(0.0)
        and m5.asset.subsurface_amount <= Float32(1.0),
        "mat_subsurface strength=5.0 must clamp into (0.0, 1.0]",
    )

    var m6 = mat_iridescent(Vec3(0.2, 0.6, 0.9), roughness=-0.2)
    assert_true(
        isfinite(m6.asset.roughness)
        and m6.asset.roughness >= Float32(0.04)
        and m6.asset.roughness <= Float32(1.0),
        "mat_iridescent roughness=-0.2 must clamp [0.04, 1.0]",
    )
    assert_true(
        isfinite(m6.asset.iridescence)
        and m6.asset.iridescence > Float32(0.0)
        and m6.asset.iridescence <= Float32(1.0),
        "mat_iridescent must set clamped iridescence in (0.0, 1.0]",
    )

    var m7 = mat_clearcoat(Vec3(0.8, 0.1, 0.1), roughness=-0.1, clearcoat=3.0)
    assert_true(
        isfinite(m7.asset.roughness)
        and m7.asset.roughness >= Float32(0.04)
        and m7.asset.roughness <= Float32(1.0),
        "mat_clearcoat roughness=-0.1 must clamp [0.04, 1.0]",
    )
    assert_true(
        isfinite(m7.asset.clearcoat)
        and m7.asset.clearcoat >= Float32(0.0)
        and m7.asset.clearcoat <= Float32(1.0),
        "mat_clearcoat clearcoat=3.0 must clamp [0.0, 1.0]",
    )

    var m8 = mat_clay(Vec3(0.7, 0.65, 0.6), roughness=2.0)
    assert_true(
        isfinite(m8.asset.roughness)
        and m8.asset.roughness >= Float32(0.04)
        and m8.asset.roughness <= Float32(1.0),
        "mat_clay roughness=2.0 must clamp [0.04, 1.0]",
    )

    _ = stage.add(mesh, m1, pos=Vec3(-3.0, 0.0, 0.0))
    _ = stage.add(mesh, m2, pos=Vec3(-2.0, 0.0, 0.0))
    _ = stage.add(mesh, m3, pos=Vec3(-1.0, 0.0, 0.0))
    _ = stage.add(mesh, m4, pos=Vec3(0.0, 0.0, 0.0))
    _ = stage.add(mesh, m5, pos=Vec3(1.0, 0.0, 0.0))
    _ = stage.add(mesh, m6, pos=Vec3(2.0, 0.0, 0.0))
    _ = stage.add(mesh, m7, pos=Vec3(3.0, 0.0, 0.0))
    _ = stage.add(mesh, m8, pos=Vec3(4.0, 0.0, 0.0))
    assert_true(stage.step(Float32(1.0 / 60.0)), "all 8 extreme-clamped mat_* presets render cleanly")
    stage.app.shutdown()


def main() raises:
    var runner = CreativeSuiteRunner("t2_m3_textures_mats_bounds")
    var tmp_dir = make_tmp_dir("t2_m3_textures")

    try:
        case_texcanvas_zero_negative_1x1_and_non_pot()
        runner.pass_case("m3_texcanvas_zero_negative_1x1_and_non_pot")
    except e:
        runner.fail_case("m3_texcanvas_zero_negative_1x1_and_non_pot", String(e))

    try:
        case_texcanvas_out_of_bounds_drawing()
        runner.pass_case("m3_texcanvas_out_of_bounds_drawing")
    except e:
        runner.fail_case("m3_texcanvas_out_of_bounds_drawing", String(e))

    try:
        case_texcanvas_blur_zero_neg_and_large()
        runner.pass_case("m3_texcanvas_blur_zero_neg_and_large")
    except e:
        runner.fail_case("m3_texcanvas_blur_zero_neg_and_large", String(e))

    try:
        case_height_to_normal_and_bake_bounds()
        runner.pass_case("m3_height_to_normal_and_bake_bounds")
    except e:
        runner.fail_case("m3_height_to_normal_and_bake_bounds", String(e))

    try:
        case_bindless_255_slot_budget_pressure()
        runner.pass_case("m3_bindless_255_slot_budget_pressure")
    except e:
        runner.fail_case("m3_bindless_255_slot_budget_pressure", String(e))

    try:
        case_mat_preset_extreme_bounds()
        runner.pass_case("m3_mat_preset_extreme_bounds")
    except e:
        runner.fail_case("m3_mat_preset_extreme_bounds", String(e))

    rm_rf_tmp(tmp_dir)
    runner.finish()
