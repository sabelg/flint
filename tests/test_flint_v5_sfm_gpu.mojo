"""Native MAX 26.8 GPU verification & benchmark suite for Flint SfM (`tests/test_flint_v5_sfm_gpu.mojo`)."""

from std.collections import List
from std.math import abs, cos, max, sin, sqrt
from std.testing import assert_equal, assert_true
from std.time import perf_counter_ns
from flint.bim.graph import BimSceneAuthority
from flint.bim.scan_to_bim import extract_building_ransac, ingest_point_cloud_scan
from flint.vision.sfm_gpu import (
    SfmCamera,
    SfmObservation,
    match_descriptors_gpu,
    run_bundle_adjustment,
    run_patchmatch_mvs_gpu,
    triangulate_rays_gpu,
)


def test_gpu_matching_triangulation_and_patchmatch() raises:
    # 1. GPU Descriptor Matching with Lowe's ratio test (1024 x 64 descriptors!)
    var n = 1024
    var dim = 64
    var da = List[Float32](length=n * dim, fill=0.0)
    var db = List[Float32](length=n * dim, fill=0.0)
    for i in range(n):
        for d in range(dim):
            var v = sin(Float32((i + 1) * (d + 3) * 19 + i * 7 + d * 53) * Float32(0.37))
            da[i * dim + d] = v
            db[((i + 13) % n) * dim + d] = v + Float32(0.01) * cos(Float32(d))
    var t0 = perf_counter_ns()
    var mres = match_descriptors_gpu(da, db, n, n, dim, 0.78)
    var match_ms = Float64(perf_counter_ns() - t0) / 1.0e6
    var correct = 0
    for i in range(n):
        if Int(mres[1][i]) == (i + 13) % n:
            correct += 1
    print("  [MAX 26.8 GPU Matcher] 1024x1024 (64-D) GPU=", mres[0], "correct=", correct, "/", n, "time=", match_ms, "ms")
    assert_equal(correct, n)

    # 2. GPU Exact 2-Ray Triangulation (2048 tracks)
    var nt = 2048
    var ra = List[Float32](length=nt * 6, fill=0.0)
    var rb = List[Float32](length=nt * 6, fill=0.0)
    var gt_x = List[Float32](capacity=nt); var gt_y = List[Float32](capacity=nt); var gt_z = List[Float32](capacity=nt)
    for i in range(nt):
        var gx = Float32(-4.0) + Float32(i % 64) * Float32(0.125)
        var gy = Float32(-2.0) + Float32(i // 64) * Float32(0.125)
        var gz = Float32(6.0) + Float32(0.8) * sin(gx)
        gt_x.append(gx); gt_y.append(gy); gt_z.append(gz)
        var oax = Float32(-1.5); var obx = Float32(1.5)
        var dax = gx - oax; var day = gy; var daz = gz
        var la = sqrt(dax * dax + day * day + daz * daz)
        var dbx = gx - obx; var dby = gy; var dbz = gz
        var lb = sqrt(dbx * dbx + dby * dby + dbz * dbz)
        ra[i*6+0] = oax; ra[i*6+1] = 0.0; ra[i*6+2] = 0.0; ra[i*6+3] = dax/la; ra[i*6+4] = day/la; ra[i*6+5] = daz/la
        rb[i*6+0] = obx; rb[i*6+1] = 0.0; rb[i*6+2] = 0.0; rb[i*6+3] = dbx/lb; rb[i*6+4] = dby/lb; rb[i*6+5] = dbz/lb
    var tri = triangulate_rays_gpu(ra, rb, nt)
    var max_err: Float32 = 0.0
    for i in range(nt):
        var ex = abs(tri[1][i*4+0] - gt_x[i])
        var ey = abs(tri[1][i*4+1] - gt_y[i])
        var ez = abs(tri[1][i*4+2] - gt_z[i])
        max_err = max(max_err, max(ex, max(ey, ez)))
    print("  [MAX 26.8 GPU Triangulation] 2048 rays GPU=", tri[0], "max_3D_err=", max_err, "m")
    assert_true(max_err < 1e-4)

    # 3. GPU PatchMatch MVS Depth Sweep (128x128 stereo pair at exact true depth = 8.0 m -> disp = 10 px!)
    var w = 128; var h = 128
    var ref_img = List[Float32](length=w * h, fill=0.0)
    var src_img = List[Float32](length=w * h, fill=0.0)
    for y in range(h):
        for x in range(w):
            var v = sin(Float32(x) * Float32(0.37)) * cos(Float32(y) * Float32(0.29)) + Float32(0.5) * sin(Float32(x + y) * Float32(0.61))
            ref_img[y * w + x] = v
            var sx = x - 10
            if sx >= 0:
                src_img[y * w + sx] = v
    var pm = run_patchmatch_mvs_gpu(ref_img, src_img, w, h, baseline_fx=80.0, min_d=4.0, max_d=12.0, num_hyp=33)
    var center_d = pm[1][64 * w + 64]
    print("  [MAX 26.8 GPU PatchMatch] 128x128 GPU=", pm[0], "center_depth=", center_d, "m (gt=8.0m)")
    assert_true(abs(center_d - Float32(8.0)) < 0.35)


def test_bundle_adjustment_and_scan_to_bim_bridge() raises:
    # 4 calibrated cameras looking at 16 3D landmarks
    var gt_cams = List[SfmCamera]()
    gt_cams.append(SfmCamera(500.0, 320.0, 240.0, -2.0, 0.0, 0.0, 0.20, 0.0))
    gt_cams.append(SfmCamera(500.0, 320.0, 240.0,  2.0, 0.0, 0.0, -0.20, 0.0))
    gt_cams.append(SfmCamera(500.0, 320.0, 240.0,  0.0, 1.8, 0.0, 0.0, -0.18))
    gt_cams.append(SfmCamera(500.0, 320.0, 240.0,  0.5, -1.2, 0.4, -0.06, 0.12))

    var gt_pts = List[Float32]()
    for i in range(16):
        gt_pts.append(Float32(-2.2) + Float32(i % 4) * Float32(1.45))
        gt_pts.append(Float32(-1.5) + Float32(i // 4) * Float32(1.0))
        gt_pts.append(Float32(6.5) + Float32(0.5) * sin(Float32(i)))

    # Synthesize exact 2D observations from ground truth
    var obs = List[SfmObservation]()
    for ci in range(len(gt_cams)):
        var c = gt_cams[ci].copy()
        for pi in range(16):
            var dx = gt_pts[pi*3] - c.pos_x; var dy = gt_pts[pi*3+1] - c.pos_y; var dz = gt_pts[pi*3+2] - c.pos_z
            var cy = cos(c.yaw); var sy = sin(c.yaw)
            var rx = cy * dx - sy * dz; var rz0 = sy * dx + cy * dz
            var cp = cos(c.pitch); var sp = sin(c.pitch)
            var ry = cp * dy - sp * rz0; var rz = sp * dy + cp * rz0
            obs.append(SfmObservation(ci, pi, c.fx * rx / rz + c.cx_px, c.fx * ry / rz + c.cy_px))

    # Perturb initial camera positions & 3D landmarks -> verify LM Bundle Adjustment converges sub-pixel!
    var est_cams = gt_cams.copy()
    for ci in range(1, len(est_cams)):
        est_cams[ci].pos_x += Float32(0.28)
        est_cams[ci].pos_y -= Float32(0.18)
    var est_pts = gt_pts.copy()
    for i in range(len(est_pts)):
        est_pts[i] += Float32(0.22) * sin(Float32(i * 3 + 1))

    var rep = run_bundle_adjustment(est_cams, est_pts, obs, iters=30)
    print("  [LM Bundle Adjustment] RMSE:", rep.initial_rmse_px, "px ->", rep.final_rmse_px, "px")
    assert_true(rep.initial_rmse_px > 8.0)
    assert_true(rep.final_rmse_px < 0.25)

    # Bridge reconstructed SfM points straight into Flint Scan-to-BIM authority!
    var auth = BimSceneAuthority("WebSfM -> BIM Bridge")
    var cols = List[UInt8](length=len(est_pts), fill=UInt8(200))
    var confs = List[Float32](length=len(est_pts) // 3, fill=Float32(0.95))
    var scan_id = ingest_point_cloud_scan(auth, "Flint SfM Cloud", "flint_sfm_gpu", est_pts^, cols^, confs^)
    assert_true(scan_id > 0)
    _ = extract_building_ransac(auth, scan_id)
    assert_true(auth.active_node_count() >= 1)


def main() raises:
    print("Running tests/test_flint_v5_sfm_gpu.mojo ...")
    test_gpu_matching_triangulation_and_patchmatch()
    print("  [PASS] test_gpu_matching_triangulation_and_patchmatch")
    test_bundle_adjustment_and_scan_to_bim_bridge()
    print("  [PASS] test_bundle_adjustment_and_scan_to_bim_bridge")
    print("ALL FLINT SFM MAX 26.8 GPU & BUNDLE ADJUSTMENT TESTS PASSED!")
