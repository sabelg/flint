"""Standalone Pure-Mojo v5 unit test suite for `flint.render.cv_visual_qa` v2."""

from std.collections import List
from std.testing import assert_equal, assert_true

from flint.render.cv_visual_qa import (
    CV_HOLDOUT_VIEWS,
    CV_VIEWS,
    CameraPose,
    ModelParams,
    canonical_camera_pose,
    capture_ortho_view,
    compare_view_cv,
    compute_camera_rig_hash,
    extract_worst_defect_bbox,
    run_cv_autonomous_repair,
    run_cv_qa_mode,
    verify_camera_lock,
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


def test_camera_lock_and_hair_off_peek() raises:
    var poses = List[CameraPose]()
    for v in range(CV_VIEWS + CV_HOLDOUT_VIEWS):
        poses.append(canonical_camera_pose(v))
    var h0 = compute_camera_rig_hash(poses)
    assert_equal(h0.byte_length(), 16)
    assert_true(verify_camera_lock(h0, poses))

    var tampered = poses.copy()
    tampered[2].yaw += 0.05
    assert_true(not verify_camera_lock(h0, tampered))

    var ref_p = ModelParams()
    var bad_p = ModelParams(0.32, 0.25, 0.19, 0.16, 0.48, 0.22)
    var crop = extract_worst_defect_bbox(capture_ortho_view(ref_p, 0), capture_ortho_view(bad_p, 0))
    assert_equal(crop.x1 - crop.x0, 16)
    assert_equal(crop.y1 - crop.y0, 16)
    assert_true(crop.err_px > 0)
    print("[PASS] Camera-lock hash anti-cheat + 16x16 worst-defect crop verified (hash=" + h0 + ")")


def test_autonomous_repair_holdout_peek_and_12tile_sheet() raises:
    var rep = run_cv_autonomous_repair("/tmp", 24)
    assert_true(rep.all_ok)
    assert_equal(rep.views_checked, 4)
    assert_equal(rep.holdout_views_checked, 3)
    assert_true(rep.initial_mean_iou < 0.88)
    assert_true(rep.final_mean_iou > 0.985)
    assert_true(rep.final_mean_chamfer_px < 0.25)
    assert_true(rep.holdout_mean_iou > 0.980)
    assert_true(rep.holdout_mean_chamfer_px < 0.30)
    assert_true(rep.overfit_gap < 0.025)
    assert_true(rep.peek_final_iou > 0.985)
    assert_true(rep.hair_occlusion_defect_caught)
    assert_true(rep.camera_lock_verified)
    assert_true(rep.camera_cheat_caught)
    assert_true(rep.single_view_regression_caught)
    assert_true(rep.rollbacks_triggered >= 1)
    assert_equal(rep.defect_crop_zoom, 4)
    assert_equal(rep.contact_sheet_tiles, 12)
    assert_true(rep.heatmap_ppm_bytes > 40000)
    assert_true(rep.contact_sheet_ppm_bytes > 150000)
    print("[PASS] Autonomous CV-QA v2 (Holdout + Peek + 4x Crop + 12-Tile Sheet) ->", rep.to_json())


def test_cv_qa_mode_json() raises:
    var js = run_cv_qa_mode("all")
    assert_true('"all_ok":true' in js)
    assert_true(not ('"all_ok":false' in js))
    assert_true('"single_view_regression_caught":true' in js)
    assert_true('"hair_occlusion_defect_caught":true' in js)
    assert_true('"camera_cheat_caught":true' in js)
    assert_true('"contact_sheet_tiles":12' in js)
    print("[PASS] CV-QA v2 JSON report verified")


def main() raises:
    test_identical_view_zero_error()
    test_camera_lock_and_hair_off_peek()
    test_autonomous_repair_holdout_peek_and_12tile_sheet()
    test_cv_qa_mode_json()
    print("=== ALL 4/4 PURE-MOJO CV VISUAL QA v2 (HOLDOUT + PEEK + 12-TILE SHEET) TESTS PASSED ===")
