"""Standalone Pure-Mojo v5 unit test suite for `flint.procedural.open3d_geom`."""

from std.testing import assert_true

from flint.procedural.open3d_geom import (
    run_open3d_filters_suite,
    run_open3d_fpfh_icp_suite,
    run_open3d_full_suite,
    run_open3d_posegraph_suite,
    run_open3d_tsdf_suite,
)


def test_fpfh_so3_and_robust_symmetric_icp() raises:
    var js = run_open3d_fpfh_icp_suite()
    assert_true('"all_ok":true' in js)
    print("[PASS] test_fpfh_so3_and_robust_symmetric_icp ->", js)


def test_posegraph_line_process_pruning() raises:
    var js = run_open3d_posegraph_suite()
    assert_true('"all_ok":true' in js)
    assert_true('"false_loop_pruned":true' in js)
    print("[PASS] test_posegraph_line_process_pruning ->", js)


def test_tsdf_multiview_fusion_and_surface_nets() raises:
    var js = run_open3d_tsdf_suite()
    assert_true('"all_ok":true' in js)
    print("[PASS] test_tsdf_multiview_fusion_and_surface_nets ->", js)


def test_pca_obb_sor_ransac_dbscan_taubin() raises:
    var js = run_open3d_filters_suite()
    assert_true('"all_ok":true' in js)
    assert_true('"sor_outliers_removed":6' in js)
    assert_true('"dbscan_clusters":3' in js)
    assert_true('"dbscan_noise":3' in js)
    print("[PASS] test_pca_obb_sor_ransac_dbscan_taubin ->", js)


def test_full_open3d_suite_json() raises:
    var js = run_open3d_full_suite()
    assert_true('"all_ok":true' in js)
    assert_true(not ('"all_ok":false' in js))
    assert_true('"fpfh_icp":' in js and '"posegraph":' in js and '"tsdf_mesh":' in js and '"filters":' in js)
    print("[PASS] test_full_open3d_suite_json")


def main() raises:
    test_fpfh_so3_and_robust_symmetric_icp()
    test_posegraph_line_process_pruning()
    test_tsdf_multiview_fusion_and_surface_nets()
    test_pca_obb_sor_ransac_dbscan_taubin()
    test_full_open3d_suite_json()
    print("=== ALL 5/5 OPEN3D GEOMETRY & RECONSTRUCTION TESTS PASSED ===")
