"""Standalone Pure-Mojo v5 unit test suite for `flint.anim.anime_pilot`."""

from std.testing import assert_equal, assert_true

from flint.anim.anime_pilot import (
    blend_gait_for_speed,
    eval_blink_closure,
    eval_knee_helper,
    run_6pace_gait_suite,
    run_anime_pilot_mode,
    run_anime_pilot_suite,
    run_coupled_springs_suite,
    run_curve_face_and_toon_suite,
    run_knees_volume_suite,
)


def test_curve_face_blink_glisten_and_tinted_toon() raises:
    assert_true(eval_blink_closure(0.0) < 1e-6)
    assert_true(eval_blink_closure(0.11) > 0.999)
    assert_true(eval_blink_closure(0.40) < 1e-6)
    var ft = run_curve_face_and_toon_suite("/tmp")
    assert_true(ft.all_ok)
    assert_true(ft.blink_open_mm > 17.0 and ft.blink_shut_mm < 0.05)
    assert_true(ft.glisten_shift_mm > 4.5)
    assert_true(ft.shade_chroma_min >= 0.08)
    assert_true(ft.outline_width_drift_px < 1e-4)
    assert_true(ft.face_ppm_bytes > 48000)
    print(
        "[PASS] Curve-drawn anime face & tinted toon: blink",
        ft.blink_open_mm,
        "->",
        ft.blink_shut_mm,
        "mm, glisten_shift=",
        ft.glisten_shift_mm,
        "mm, outline_drift=",
        ft.outline_width_drift_px,
        "px",
    )


def test_6pace_gait_and_knees_volume_preserver() raises:
    var g = run_6pace_gait_suite()
    assert_true(g.all_ok)
    assert_equal(g.pace_count, 6)
    assert_true(g.frequency_monotonic and g.lean_monotonic)
    assert_equal(g.floor_penetrations, 0)
    var b = blend_gait_for_speed(2.20)
    assert_true(b.knee_max_deg > 62.0 and b.knee_max_deg < 86.0)

    var k = run_knees_volume_suite()
    assert_true(k.all_ok)
    var k120 = eval_knee_helper(120.0)
    assert_true(k120.hollow_out_mm > 41.9 and k120.hollow_scale_y >= 0.12)
    print(
        "[PASS] 6-pace gait (Stroll->Sprint) + Knees helper (120deg LBS=",
        k.lbs_collapse_ratio_120,
        "-> fixed=",
        k.fixed_volume_ratio_120,
        ", out=",
        k.bend120_out_mm,
        "mm)",
    )


def test_coupled_coat_and_hair_springs() raises:
    var sp = run_coupled_springs_suite()
    assert_true(sp.all_ok)
    assert_true(sp.coat_limb_pokes_before > 50)
    assert_equal(sp.coat_limb_pokes_after, 0)
    assert_equal(sp.coat_self_folds_after, 0)
    assert_true(sp.min_chain_apart_ratio >= 0.7399)
    assert_equal(sp.hair_chest_pokes_after, 0)
    print(
        "[PASS] Coupled coat/hair springs: pokes",
        sp.coat_limb_pokes_before,
        "->",
        sp.coat_limb_pokes_after,
        ", self_folds=0, hair_clr=",
        sp.min_hair_clearance_mm,
        "mm",
    )


def test_unified_anime_pilot_glb_and_json() raises:
    var rep = run_anime_pilot_suite("/tmp")
    assert_true(rep.all_ok)
    assert_true(rep.pilot_glb_bytes > 25000 and rep.pilot_height_m > 1.60)
    var js = run_anime_pilot_mode("all")
    assert_true('"all_ok":true' in js and not ('"all_ok":false' in js))
    assert_true('"pace_count":6' in js and '"coat_self_folds_after":0' in js)
    print("[PASS] Unified Anime Pilot GLB + JSON ->", js)


def main() raises:
    test_curve_face_blink_glisten_and_tinted_toon()
    test_6pace_gait_and_knees_volume_preserver()
    test_coupled_coat_and_hair_springs()
    test_unified_anime_pilot_glb_and_json()
    print("=== ALL 4/4 PURE-MOJO ANIME PILOT TESTS PASSED ===")
