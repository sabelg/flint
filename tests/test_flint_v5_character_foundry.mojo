"""Standalone Pure-Mojo v5 unit test suite for `flint.anim.character_foundry`."""

from std.testing import assert_equal, assert_true

from flint.anim.character_foundry import (
    BodyMeasurements,
    compile_motion_prompt,
    handcraft_clip_name,
    run_character_foundry_mode,
    run_character_foundry_suite,
    run_garment_code_suite,
    run_handcraft_64_suite,
    run_kimodo_motion_suite,
)


def test_garment_code_10_panels_and_drape() raises:
    var bm = BodyMeasurements()
    var res = run_garment_code_suite(bm, "/tmp")
    var g = res[0].copy()
    assert_true(g.all_ok)
    assert_equal(g.panel_count, 10)
    assert_equal(g.seam_pairs, 12)
    assert_true(g.seam_gap_before_mm > 5.0)
    assert_true(g.seam_gap_after_mm < 0.25)
    assert_true(g.pokes_before > 100)
    assert_equal(g.pokes_after, 0)
    assert_true(g.min_clearance_mm >= 2.0)
    assert_true(g.svg_bytes > 1000)
    print(
        "[PASS] GarmentCode 10-panel jacket+skirt drape: seam",
        g.seam_gap_before_mm,
        "->",
        g.seam_gap_after_mm,
        "mm, pokes",
        g.pokes_before,
        "->",
        g.pokes_after,
    )


def test_handcraft_64_clips_and_catch_ball() raises:
    assert_equal(handcraft_clip_name(0), "clasped_idle")
    assert_equal(handcraft_clip_name(8), "catch_ball")
    assert_equal(handcraft_clip_name(48), "adjust_lapel")
    var h = run_handcraft_64_suite()
    assert_true(h.all_ok)
    assert_equal(h.clip_count, 64)
    assert_equal(h.total_joint_samples, 15360)
    assert_equal(h.rom_violations, 0)
    assert_equal(h.self_collisions_after, 0)
    assert_true(h.min_tip_clearance_mm >= 4.0)
    assert_true(h.catch_ball_open_mm > 60.0)
    assert_true(h.catch_ball_closed_mm < h.catch_ball_open_mm - 15.0)
    print(
        "[PASS] Handcraft 64-clip library (15,360 samples, 0 ROM/collisions, catch_ball aperture",
        h.catch_ball_open_mm,
        "->",
        h.catch_ball_closed_mm,
        "mm)",
    )


def test_kimodo_text_to_motion_compiler() raises:
    var phases = compile_motion_prompt("walk forward 2.4m, turn right 90 deg, pause and clasp hands, catch ball")
    assert_equal(len(phases), 4)
    var k = run_kimodo_motion_suite()
    assert_true(k.all_ok)
    assert_equal(k.phases_compiled, 4)
    assert_true(k.path_length_m > 2.25)
    assert_true(k.max_foot_slide_mm < 0.05)
    assert_equal(k.floor_penetrations, 0)
    assert_equal(k.nan_count, 0)
    print(
        "[PASS] Kimodo text-to-motion:",
        k.total_frames,
        "frames, path=",
        k.path_length_m,
        "m, yaw=",
        k.final_yaw_deg,
        "deg, slide=",
        k.max_foot_slide_mm,
        "mm",
    )


def test_unified_mira_foundry_glb_and_json() raises:
    var rep = run_character_foundry_suite("/tmp")
    assert_true(rep.all_ok)
    assert_equal(rep.mira_parts, 6)
    assert_true(rep.mira_verts > 2000)
    assert_true(rep.mira_tris > 3500)
    assert_true(rep.mira_glb_bytes > 100000)
    var js = run_character_foundry_mode("all")
    assert_true('"all_ok":true' in js)
    assert_true(not ('"all_ok":false' in js))
    assert_true('"clip_count":64' in js and '"panel_count":10' in js)
    print("[PASS] Unified Mira Character Foundry GLB + JSON ->", js)


def main() raises:
    test_garment_code_10_panels_and_drape()
    test_handcraft_64_clips_and_catch_ball()
    test_kimodo_text_to_motion_compiler()
    test_unified_mira_foundry_glb_and_json()
    print("=== ALL 4/4 PURE-MOJO CHARACTER FOUNDRY TESTS PASSED ===")
