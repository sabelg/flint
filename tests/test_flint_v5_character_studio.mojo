"""Standalone Pure-Mojo v5 unit test suite for `flint.anim.character_studio`."""

from std.testing import assert_equal, assert_true

from flint.anim.character_studio import (
    CS_BONE_COUNT,
    VP_PART_COUNT,
    build_vesper_character,
    encode_vesper_glb,
    run_character_studio_mode,
    run_deca_wrinkle_suite,
    run_econ_clothed_fusion,
    run_gaussian_haircut_suite,
    run_hamer_hand_suite,
    run_keemap_retarget_suite,
    run_wham_motion_suite,
)


def test_econ_and_gaussian_haircut() raises:
    var econ = run_econ_clothed_fusion()
    assert_true(econ.all_ok)
    assert_equal(econ.penetrations_after, 0)
    assert_true(econ.min_clearance_mm >= 1.9)
    print("[PASS] ECON d-BiNI clothed fusion ->", econ.to_json())

    var hair = run_gaussian_haircut_suite()
    assert_true(hair.all_ok)
    assert_true(hair.all_spd)
    assert_true(hair.mean_anisotropy > 8.0)
    assert_true(hair.mean_orient_err_deg < 0.1)
    print("[PASS] Gaussian Haircut 3DGS ->", hair.to_json())


def test_deca_hamer_wham_keemap() raises:
    var deca = run_deca_wrinkle_suite()
    assert_true(deca.all_ok)
    assert_true(deca.neutral_rms_mm < 1e-6)
    assert_true(deca.max_normal_tilt_deg > 4.0)
    print("[PASS] DECA dynamic wrinkles ->", deca.to_json())

    var hand = run_hamer_hand_suite()
    assert_true(hand.all_ok)
    assert_equal(hand.joints_per_hand, 15)
    assert_equal(hand.limit_violations, 0)
    assert_equal(hand.finger_collisions, 0)
    print("[PASS] HaMeR 15-joint hands ->", hand.to_json())

    var wham = run_wham_motion_suite()
    assert_true(wham.all_ok)
    assert_true(wham.locked_foot_slide_mm < 0.01)
    assert_equal(wham.floor_penetrations, 0)
    print("[PASS] WHAM world motion & foot-lock ->", wham.to_json())

    var kmap = run_keemap_retarget_suite()
    assert_true(kmap.all_ok)
    assert_equal(kmap.mapped_bones, CS_BONE_COUNT)
    assert_true(kmap.rest_pose_drift_deg < 1e-4)
    print("[PASS] Keemap bone retargeter ->", kmap.to_json())


def test_vesper_skinned_glb_and_full_suite() raises:
    var vesper = build_vesper_character()
    assert_equal(len(vesper.parts), VP_PART_COUNT)
    var glb = encode_vesper_glb(vesper)
    assert_true(len(glb) > 200000)
    assert_equal(Int(glb[0]), 0x67)
    assert_equal(Int(glb[1]), 0x6C)
    assert_equal(Int(glb[2]), 0x54)
    assert_equal(Int(glb[3]), 0x46)

    var full = run_character_studio_mode("all", "/tmp")
    assert_true('"all_ok":true' in full)
    assert_true(not ('"all_ok":false' in full))
    assert_true('"chapters":6' in full)
    print("[PASS] Vesper 8-part skinned GLB + 7-pillar suite ->", full)


def main() raises:
    test_econ_and_gaussian_haircut()
    test_deca_hamer_wham_keemap()
    test_vesper_skinned_glb_and_full_suite()
    print("=== ALL 3/3 CHARACTER STUDIO 7-PILLAR & VESPER GLB TESTS PASSED ===")
