"""Standalone Pure-Mojo v5 unit test suite for `flint.ml.depth_stream_pro`."""

from std.collections import List
from std.math import abs
from std.testing import assert_equal, assert_true

from flint.ml.depth_stream_pro import (
    align_multiple_32,
    blend_ramp,
    canonical_inv_depth_from_meters,
    center_crop_for_fov,
    median_focal_length_px,
    meters_from_canonical_inv_depth,
    run_depthpro2_fov_suite,
    run_depthpro2_full_suite,
    run_depthpro2_quant16_suite,
    run_depthpro2_streaming_suite,
)


def test_blend_ramp_endpoint_excluded() raises:
    var r = blend_ramp(4)
    assert_equal(len(r), 4)
    assert_true(abs(r[0] - 0.8) < 1e-9)
    assert_true(abs(r[1] - 0.6) < 1e-9)
    assert_true(abs(r[2] - 0.4) < 1e-9)
    assert_true(abs(r[3] - 0.2) < 1e-9)
    print("[PASS] test_blend_ramp_endpoint_excluded")


def test_fov_center_crop_and_median_lock() raises:
    var cr = center_crop_for_fov(2560, 1080)
    assert_equal(cr[0], 1920)
    assert_equal(cr[1], 1080)
    assert_equal(align_multiple_32(1080), 1088)

    var s = List[Float64]()
    s.append(1200.0)
    s.append(1204.0)
    s.append(1198.0)
    s.append(9999.0)
    s.append(100.0)
    assert_true(abs(median_focal_length_px(s) - 1200.0) < 1e-9)

    var inv = canonical_inv_depth_from_meters(3.5, 1200.0, 1920)
    var rec = meters_from_canonical_inv_depth(inv, 1200.0, 1920)
    assert_true(abs(rec - 3.5) < 1e-9)
    assert_true('"all_ok":true' in run_depthpro2_fov_suite())
    print("[PASS] test_fov_center_crop_and_median_lock")


def test_buffered_and_unbuffered_kv_streaming() raises:
    var js = run_depthpro2_streaming_suite("both")
    assert_true('"all_ok":true' in js)
    assert_true('"buffered_emitted":34' in js)
    assert_true('"buffered_order_ok":true' in js)
    assert_true('"kv_cache_max_slots":15' in js)
    assert_true('"kv_future_leaks":0' in js)
    print("[PASS] test_buffered_and_unbuffered_kv_streaming")


def test_quant16_and_sky_clipped_ply() raises:
    var js = run_depthpro2_quant16_suite()
    assert_true('"all_ok":true' in js)
    print("[PASS] test_quant16_and_sky_clipped_ply")


def test_full_depthpro2_suite_json() raises:
    var js = run_depthpro2_full_suite()
    assert_true('"all_ok":true' in js)
    assert_true(not ('"all_ok":false' in js))
    assert_true('"fov_lock":' in js and '"streaming":' in js and '"quant16_ply":' in js)
    print("[PASS] test_full_depthpro2_suite_json")


def main() raises:
    test_blend_ramp_endpoint_excluded()
    test_fov_center_crop_and_median_lock()
    test_buffered_and_unbuffered_kv_streaming()
    test_quant16_and_sky_clipped_ply()
    test_full_depthpro2_suite_json()
    print("=== ALL 5/5 DEPTH PRO 2 STREAMING TESTS PASSED ===")
