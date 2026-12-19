"""Flint v5 Regression Suite: Pure-Mojo COLMAP/TUM SfM I/O, Keyframe SLERP & Adaptive Loop Refiner."""
from std.collections import List
from std.math import abs, sqrt
from std.testing import assert_equal, assert_true

from flint.assets.sfm_io import (
    SfmCameraIntrinsics,
    SfmImagePose,
    SfmPoint3D,
    export_colmap_cameras_txt,
    export_colmap_images_txt,
    export_colmap_points3d_txt,
    export_tum_trajectory,
    flint_to_opencv_pose,
    interpolate_keyframe_trajectory,
    opencv_to_flint_pose,
    parse_colmap_cameras_txt,
    parse_colmap_images_txt,
    parse_colmap_points3d_txt,
    parse_tum_trajectory,
    quat_normalize,
)
from flint.core.math import Quat, Vec3
from flint.procedural.loop_bundle import (
    LoopRefineConfig,
    build_synthetic_orbit_sfm_bench,
    coarse_pose_graph_average,
    compute_reprojection_rmse,
    refine_sfm_adaptive,
)


def test_colmap_and_tum_roundtrip_and_basis_conversion() raises:
    var cams = List[SfmCameraIntrinsics]()
    cams.append(SfmCameraIntrinsics(1, "PINHOLE", 1280, 720, Float32(920.0), Float32(920.0), Float32(640.0), Float32(360.0)))
    var c_txt = export_colmap_cameras_txt(cams)
    var cams2 = parse_colmap_cameras_txt(c_txt)
    assert_equal(len(cams2), 1)
    assert_equal(cams2[0].width, 1280)
    assert_true(abs(cams2[0].fx - Float32(920.0)) < Float32(1e-3))

    var poses = List[SfmImagePose]()
    poses.append(SfmImagePose(1, 1, "img_000.png", 0.0, Vec3(1.5, -0.25, 3.0), quat_normalize(Quat(0.1, 0.2, -0.05, 0.97)), True))
    poses.append(SfmImagePose(2, 1, "img_001.png", 1.0, Vec3(-1.2, 0.5, 2.4), quat_normalize(Quat(-0.15, 0.35, 0.1, 0.91)), True))

    # COLMAP images.txt roundtrip (verifies w2c <-> c2w exact inversion!)
    var i_txt = export_colmap_images_txt(poses)
    var poses2 = parse_colmap_images_txt(i_txt)
    assert_equal(len(poses2), 2)
    for i in range(2):
        var dp = poses2[i].pos_c2w - poses[i].pos_c2w
        var dist = sqrt(dp.x * dp.x + dp.y * dp.y + dp.z * dp.z)
        assert_true(dist < Float32(1e-3), "COLMAP c2w<->w2c position roundtrip drift: " + String(dist))
        var dot_q = abs(
            poses2[i].rot_c2w.x * poses[i].rot_c2w.x
            + poses2[i].rot_c2w.y * poses[i].rot_c2w.y
            + poses2[i].rot_c2w.z * poses[i].rot_c2w.z
            + poses2[i].rot_c2w.w * poses[i].rot_c2w.w
        )
        assert_true(dot_q > Float32(0.9999), "COLMAP rotation roundtrip drift")

    # points3D.txt roundtrip
    var pts = List[SfmPoint3D]()
    pts.append(SfmPoint3D(10, Vec3(0.5, 1.0, -0.75), Vec3(0.8, 0.4, 0.2), Float32(0.12)))
    var p_txt = export_colmap_points3d_txt(pts)
    var pts2 = parse_colmap_points3d_txt(p_txt)
    assert_equal(len(pts2), 1)
    assert_equal(pts2[0].point_id, 10)
    assert_true(abs(pts2[0].pos.z - Float32(-0.75)) < Float32(1e-4))

    # TUM roundtrip + OpenCV <-> Flint Y-up involution
    var t_txt = export_tum_trajectory(poses)
    var poses_tum = parse_tum_trajectory(t_txt)
    assert_equal(len(poses_tum), 2)
    assert_true(abs(poses_tum[1].timestamp - 1.0) < 1e-6)

    var fl = opencv_to_flint_pose(poses[0].pos_c2w, poses[0].rot_c2w)
    assert_true(abs(fl[0].y - (-poses[0].pos_c2w.y)) < Float32(1e-5))
    assert_true(abs(fl[0].z - (-poses[0].pos_c2w.z)) < Float32(1e-5))
    var back = flint_to_opencv_pose(fl[0], fl[1])
    var db = back[0] - poses[0].pos_c2w
    assert_true(sqrt(db.x * db.x + db.y * db.y + db.z * db.z) < Float32(1e-5))


def test_keyframe_slerp_trajectory_interpolation() raises:
    var kfs = List[SfmImagePose]()
    kfs.append(SfmImagePose(1, 1, "kf0", 0.0, Vec3(0.0, 0.0, 0.0), Quat.identity(), True))
    kfs.append(SfmImagePose(2, 1, "kf1", 2.0, Vec3(4.0, 2.0, 0.0), quat_normalize(Quat(0.0, 0.70710678, 0.0, 0.70710678)), True))

    var ts = List[Float64]()
    ts.append(0.0)
    ts.append(1.0)
    ts.append(2.0)
    var dense = interpolate_keyframe_trajectory(kfs, ts)
    assert_equal(len(dense), 3)
    # Midpoint at t=1.0: linear pos = (2, 1, 0), SLERP rot = 45-deg around Y -> (0, sin(22.5°), 0, cos(22.5°))
    assert_true(abs(dense[1].pos_c2w.x - Float32(2.0)) < Float32(1e-4))
    assert_true(abs(dense[1].pos_c2w.y - Float32(1.0)) < Float32(1e-4))
    assert_true(abs(dense[1].rot_c2w.y - Float32(0.38268343)) < Float32(1e-3))
    assert_true(abs(dense[1].rot_c2w.w - Float32(0.92387953)) < Float32(1e-3))


def test_coarse_pose_graph_and_adaptive_bundle_refinement() raises:
    var bench = build_synthetic_orbit_sfm_bench(8, 36, Float32(0.08), Float32(0.06))
    var scene = bench[0].copy()
    ref obs = bench[1]
    ref edges = bench[2]

    var rmse_noisy = compute_reprojection_rmse(scene, obs)
    assert_true(rmse_noisy > Float32(5.0), "Noisy benchmark should start with significant reprojection error")

    coarse_pose_graph_average(scene.poses, edges, 12)
    var rmse_coarse = compute_reprojection_rmse(scene, obs)
    assert_true(rmse_coarse < rmse_noisy, "Coarse pose-graph motion averaging must reduce reprojection error")

    var rep = refine_sfm_adaptive(scene, obs, LoopRefineConfig(20, Float32(0.25), Float32(1e-4), Float32(1e-2), True, True))
    assert_true(rep.converged, "Adaptive bundle refiner failed to converge")
    assert_true(rep.final_rmse_px < Float32(0.5), "Final reprojection RMSE too high: " + String(rep.final_rmse_px))
    assert_true(rep.final_rmse_px < rmse_coarse * Float32(0.15), "Expected >= 85% RMSE reduction from bundle refinement")
    assert_true(rep.stop_iter < 20, "Adaptive stopping should halt early once converged")


def main() raises:
    test_colmap_and_tum_roundtrip_and_basis_conversion()
    test_keyframe_slerp_trajectory_interpolation()
    test_coarse_pose_graph_and_adaptive_bundle_refinement()
    print("[PASS] test_flint_v5_sfm_loop (3/3 tests)")
