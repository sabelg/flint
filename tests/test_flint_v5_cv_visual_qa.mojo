"""Standalone Pure-Mojo v5 unit test suite for `flint.render.cv_visual_qa`."""

from std.testing import assert_true

from flint.render.cv_visual_qa import (
    ModelParams,
    capture_ortho_view,
    compare_view_cv,
    run_cv_autonomous_repair,
    run_cv_qa_mode,
)


def test_identical_view_zero_error() raises:
    var p = ModelParams()
    var v0 = capture_ortho_view(p, 0)
    var m = compare_view_cv(v0, v0)
    assert_true(m.iou > 0.9999)
    assert_true(m.chamfer_px < 1e-5)
    assert_true(m.depth_rmse < 1e-5)
    assert_true(m.hu_err < 1e-5)
    print("[PASS] Identical view CV metrics (IoU=1.0, Chamfer=0.0, DepthRMSE=0.0)")


def test_autonomous_repair_and_non_regression_rollback() raises:
    var rep = run_cv_autonomous_repair("/tmp", 24)
    assert_true(rep.all_ok)
    assert_true(rep.initial_mean_iou < 0.88)
    assert_true(rep.final_mean_iou > 0.985)
    assert_true(rep.final_mean_chamfer_px < 0.25)
    assert_true(rep.single_view_regression_caught)
    assert_true(rep.rollbacks_triggered >= 1)
    assert_true(rep.heatmap_ppm_bytes > 40000)
    print("[PASS] Autonomous CV-QA repair + rollback ->", rep.to_json())


def test_cv_qa_mode_json() raises:
    var js = run_cv_qa_mode("all")
    assert_true('"all_ok":true' in js)
    assert_true(not ('"all_ok":false' in js))
    assert_true('"single_view_regression_caught":true' in js)
    print("[PASS] CV-QA JSON report verified")


def main() raises:
    test_identical_view_zero_error()
    test_autonomous_repair_and_non_regression_rollback()
    test_cv_qa_mode_json()
    print("=== ALL 3/3 PURE-MOJO CV VISUAL QA & ROLLBACK TESTS PASSED ===")
