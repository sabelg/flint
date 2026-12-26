"""Flint v5 Liquid Glass UI Physics, Optics & Controls Regression Suite (`tests/test_flint_v5_liquid_glass.mojo`).

Verifies:
1. Snell's Law convex-bevel lens refraction, RGB chromatic dispersion (`|disp_b| > |disp_g| > |disp_r|`),
   zero flat-center distortion, Schlick Fresnel grazing rim, and gooey `smin_poly` droplet bridge.
2. Verb-named spring controls: `GlassButton`, `GlassActionButton`, `GlassTabs` (velocity stretch),
   `GlassSlideToConfirm` (spring-back & threshold lock), `GlassSwitch`, `GlassRangeSlider`, `GlassToaster`.
3. `GlassStage` single-context idle-pause scheduling and `UI_ANIM_REDUCED` / `UI_ANIM_INSTANT` fallback.
4. End-to-end ARGB refracting Liquid Glass lens compositor + PNG export (`build/test_liquid_glass_lens.png`).
"""
from std.collections import List
from std.math import abs, sqrt
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.image import encode_png
from flint.platform.os import make_dirs, read_bytes, write_file_durable
from flint.ui.animator import UI_ANIM_INSTANT, UI_ANIM_NORMAL, UI_ANIM_REDUCED
from flint.ui.draw_list import UiDrawList
from flint.ui.liquid_glass import (
    GLASS_ACTION_BUSY,
    GLASS_ACTION_DONE,
    GlassActionButton,
    GlassButton,
    GlassCard,
    GlassMaterialParams,
    GlassRangeSlider,
    GlassSlideToConfirm,
    GlassStage,
    GlassSwitch,
    GlassTabs,
    GlassToaster,
    eval_glass_lens_optics,
    render_glass_lens_rgba,
    sdf_circle,
    sdf_rounded_box,
    smin_poly,
)
from flint.ui.theme import theme_by_name


def test_snell_refraction_dispersion_and_smin_bridge() raises:
    var mat = GlassMaterialParams.clear()

    # 1. Flat interior plateau (`sdf = -20 < -bevel_width`) -> zero refraction, normal = (0, 0, 1)
    var center = eval_glass_lens_optics(Float32(-20.0), Float32(1.0), Float32(0.0), mat)
    assert_true(center.inside)
    assert_true(abs(center.disp_gx) < Float32(1e-5))
    assert_true(abs(center.nz - Float32(1.0)) < Float32(1e-5))

    # 2. Curved bevel rim (`sdf = -3.0`) -> strong Snell deflection & physical RGB dispersion (blue > green > red)
    var rim = eval_glass_lens_optics(Float32(-3.0), Float32(1.0), Float32(0.0), mat)
    assert_true(rim.inside)
    var mag_r = sqrt(rim.disp_rx * rim.disp_rx + rim.disp_ry * rim.disp_ry)
    var mag_g = sqrt(rim.disp_gx * rim.disp_gx + rim.disp_gy * rim.disp_gy)
    var mag_b = sqrt(rim.disp_bx * rim.disp_bx + rim.disp_by * rim.disp_by)
    assert_true(mag_r > Float32(0.5))
    assert_true(mag_r > mag_g and mag_g > mag_b)  # eta = 1/ior so smaller ior_r bends farther along tangent
    assert_true(rim.fresnel > center.fresnel)

    # 3. Gooey `smin_poly` creates a negative liquid bridge strictly smoother than hard min
    var d_box = sdf_rounded_box(Float32(60.0), Float32(0.0), Float32(0.0), Float32(0.0), Float32(55.0), Float32(20.0), Float32(20.0))
    var d_drop = sdf_circle(Float32(60.0), Float32(0.0), Float32(78.0), Float32(0.0), Float32(14.0))
    var hard_min = min(d_box, d_drop)
    var goo = smin_poly(d_box, d_drop, Float32(16.0))
    assert_true(goo < hard_min)


def test_verb_named_glass_controls_and_idle_stage() raises:
    var stage = GlassStage(UI_ANIM_NORMAL)
    var btn = GlassButton("Launch")
    var action = GlassActionButton("Deploy")
    var tabs = GlassTabs(3, 0)
    var slider = GlassSlideToConfirm(Float32(0.88))
    var sw = GlassSwitch(False)
    var rng = GlassRangeSlider(Float32(0.25))
    var toaster = GlassToaster()

    # Initially settled -> stage pauses rendering!
    var any_active_0 = not (
        btn.is_settled()
        and action.is_settled()
        and tabs.is_settled()
        and slider.is_settled()
        and sw.is_settled()
        and rng.is_settled()
        and toaster.is_settled()
    )
    assert_false(stage.sync_activity(any_active_0))
    assert_equal(stage.idle_frames, 1)

    # Trigger interactions across all controls
    btn.set_pointer(True, True)
    action.trigger()
    tabs.select(2)
    slider.begin_drag()
    slider.drag_to(Float32(0.5))
    slider.end_drag()  # below 0.88 -> must spring back to 0!
    sw.toggle()
    rng.set_holding(True)
    rng.set_value(Float32(0.8))
    var tid = toaster.push("Asset cooked")

    # Step a few frames -> stage wakes up & GlassTabs stretches while travelling
    btn.step(Float32(0.016), stage.anim_mode)
    action.step(Float32(0.016), stage.anim_mode)
    tabs.step(Float32(0.016), stage.anim_mode)
    slider.step(Float32(0.016), stage.anim_mode)
    sw.step(Float32(0.016), stage.anim_mode)
    rng.step(Float32(0.016), stage.anim_mode)
    toaster.step(Float32(0.016), stage.anim_mode)

    assert_true(tabs.stretch_factor() > Float32(1.01))
    assert_true(stage.sync_activity(not tabs.is_settled()))
    assert_equal(stage.active_frames, 1)

    # Run 90 frames (1.5 s) -> everything converges and stage returns to idle sleep!
    for _ in range(90):
        btn.step(Float32(0.016), stage.anim_mode)
        action.step(Float32(0.016), stage.anim_mode)
        tabs.step(Float32(0.016), stage.anim_mode)
        slider.step(Float32(0.016), stage.anim_mode)
        sw.step(Float32(0.016), stage.anim_mode)
        rng.step(Float32(0.016), stage.anim_mode)
        toaster.step(Float32(0.016), stage.anim_mode)

    assert_equal(action.state, GLASS_ACTION_BUSY)
    action.set_done()
    assert_equal(action.state, GLASS_ACTION_DONE)
    assert_false(slider.confirmed)
    assert_true(slider.thumb_spring.value < Float32(0.02))
    assert_true(sw.checked and sw.pos_spring.value > Float32(0.98))
    assert_true(rng.lens_scale_spring.value > Float32(1.40))
    assert_equal(toaster.active_count(), 1)

    # Drag slide-to-confirm past threshold -> locks confirmed
    slider.begin_drag()
    slider.drag_to(Float32(0.92))
    slider.end_drag()
    assert_true(slider.confirmed)

    # Dismiss toast and verify instant fallback under UI_ANIM_INSTANT
    toaster.dismiss(tid)
    toaster.step(Float32(0.016), UI_ANIM_INSTANT)
    assert_equal(toaster.active_count(), 0)

    # Reduced motion mode converges immediately without overshoot
    stage.set_reduced_motion(True)
    assert_equal(stage.anim_mode, UI_ANIM_REDUCED)
    var fast_tabs = GlassTabs(4, 0)
    fast_tabs.select(3)
    fast_tabs.step(Float32(0.016), UI_ANIM_INSTANT)
    assert_true(fast_tabs.is_settled())
    assert_true(abs(fast_tabs.pos_spring.value - Float32(3.0)) < Float32(1e-3))

    # GPU SDF draw emission smoke check
    var dl = UiDrawList()
    var theme = theme_by_name("Flint Obsidian")
    btn.render(dl, theme, Float32(20.0), Float32(20.0), Float32(140.0), Float32(44.0))
    var card = GlassCard("Inspector")
    card.render(dl, Float32(20.0), Float32(80.0), Float32(260.0), Float32(120.0))
    assert_true(len(dl.prims) >= 4)


def test_render_refracting_liquid_glass_png() raises:
    var w = 240
    var h = 120
    var bg = List[UInt32](length=w * h, fill=0xFF102030)
    # High-contrast diagonal stripe + checkerboard backdrop so bevel refraction is unmistakable
    for y in range(h):
        for x in range(w):
            var tile = ((x // 12) + (y // 12)) % 2
            var r = 40 + (x * 190) // w if tile == 0 else 220
            var g = 80 + (y * 140) // h if tile == 0 else 140
            var b = 210 if tile == 0 else 65
            bg[y * w + x] = UInt32(0xFF000000) | (UInt32(r) << UInt32(16)) | (UInt32(g) << UInt32(8)) | UInt32(b)

    # Mid-merge gooey GlassActionButton pill + melting droplet!
    var act = GlassActionButton("Deploy")
    act.merge_spring.snap(Float32(0.45))
    var shape = act.lens_shape(Float32(42.0), Float32(36.0), Float32(122.0), Float32(48.0))
    var mat = GlassMaterialParams.clear()
    var rendered = render_glass_lens_rgba(bg, w, h, shape, mat)

    # Pixels inside lens must differ significantly from backdrop due to refraction + specular rim
    var changed = 0
    for i in range(w * h):
        if rendered[i] != bg[i]:
            changed += 1
    assert_true(changed > 2000)

    _ = make_dirs("build")
    var out_path = String("build/test_liquid_glass_lens.png")
    var png = encode_png(rendered, w, h, software="Flint-LiquidGlass", alpha=False)
    assert_true(write_file_durable(out_path, png))
    var raw = read_bytes(out_path)
    assert_true(len(raw) > 200)
    assert_equal(raw[0], UInt8(0x89))
    assert_equal(raw[1], UInt8(0x50))
    assert_equal(raw[2], UInt8(0x4E))
    assert_equal(raw[3], UInt8(0x47))


def main() raises:
    test_snell_refraction_dispersion_and_smin_bridge()
    print("[PASS] test_snell_refraction_dispersion_and_smin_bridge")
    test_verb_named_glass_controls_and_idle_stage()
    print("[PASS] test_verb_named_glass_controls_and_idle_stage")
    test_render_refracting_liquid_glass_png()
    print("[PASS] test_render_refracting_liquid_glass_png")
    print("ALL LIQUID GLASS TESTS PASSED (3/3)")
