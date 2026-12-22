"""Flint v5 Test — Native MAX 26.8 GPU Scene-Anything (`flint.vision.scene_anything_gpu`)."""

from std.testing import assert_equal, assert_true
from flint.vision.scene_anything_gpu import run_scene_anything_gpu_suite


def main() raises:
    var s = run_scene_anything_gpu_suite()
    print(
        "[MAX 26.8 GPU Scene-Anything] GPU=" + String(s.used_gpu)
        + " feats=" + String(s.feature_count)
        + " measured=" + String(s.measured_count)
        + " estimated=" + String(s.estimated_count)
        + " tri_err_m=" + String(s.tri_max_err_m)
        + " scale_err_cm=" + String(s.scale_error_cm)
        + " cls_mis=" + String(s.class_mismatches)
        + " photo_px=" + String(s.photo_samples)
        + " photo_err=" + String(s.photo_max_err)
    )

    assert_equal(Int(s.class_mismatches), 0)
    assert_true(s.tri_max_err_m < Float32(1e-4))
    assert_true(s.photo_max_err < Float32(1e-5))
    assert_equal(Int(s.measured_count), 768)
    assert_equal(Int(s.estimated_count), 256)
    print("[MAX 26.8 GPU Scene-Anything] True-Scale Triangulation + Provenance + Photometric Match PASS")
