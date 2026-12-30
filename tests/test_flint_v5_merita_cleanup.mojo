"""Standalone Pure-Mojo v5 unit test suite for `flint.anim.merita_rig_cleanup`."""

from std.testing import assert_true

from flint.anim.merita_rig_cleanup import (
    run_garment_weight_cleanup,
    run_living_head_synthesis,
    run_merita_mode,
    run_motion_video_cleanup,
)


def test_garment_skin_weight_cleanup() raises:
    var rep = run_garment_weight_cleanup()
    assert_true(rep.all_ok)
    assert_true(rep.crotch_stretch_after < rep.crotch_stretch_before * 0.35)
    assert_true(rep.hem_flap_after_mm < 0.01)
    assert_true(rep.arm_clearance_after_mm >= 3.0)
    print("[PASS] Garment cleanup (crotch/hem/arm-clearance/blends) ->", rep.to_json())


def test_monocular_motion_cleanup() raises:
    var rep = run_motion_video_cleanup()
    assert_true(rep.all_ok)
    assert_true(rep.cam_lean_after_deg < 0.15)
    assert_true(rep.real_crouch_preserved_pct > 98.0)
    assert_true(rep.locked_knee_vel_after_dps < 0.1)
    assert_true(rep.max_toe_roll_deg >= 30.0)
    assert_true(rep.hand_touch_err_after_mm < 0.01)
    print("[PASS] Motion cleanup (level-pose/unseen-legs/toe-roll/hand-touch) ->", rep.to_json())


def test_living_head_and_full_audit() raises:
    var rep = run_living_head_synthesis("/tmp")
    assert_true(rep.all_ok)
    assert_true(rep.oral_eye_verts > 1200)
    assert_true(rep.eyelid_protrusion_after_mm < 0.6)
    assert_true(rep.bighair_shrink_err_after_mm < 0.01)
    print("[PASS] Living head (teeth/tongue/eyes/lids/seam/big-hair) ->", rep.to_json())

    var full = run_merita_mode("all", "/tmp")
    assert_true('"all_ok":true' in full)
    assert_true(not ('"all_ok":false' in full))
    print("[PASS] Full MeRiTA clean-room audit JSON")


def main() raises:
    test_garment_skin_weight_cleanup()
    test_monocular_motion_cleanup()
    test_living_head_and_full_audit()
    print("=== ALL 3/3 MERITA RIG-CLEANUP & LIVING-HEAD TESTS PASSED ===")
