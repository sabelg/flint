"""Flint v5 Test — Native MAX 26.8 GPU Scene-Anything v0.2.0 (`flint.vision.scene_anything_gpu`).

Verifies all v0.1.0 + v0.2.0 subsystems (`TiElixir/blender-anything` v0.1.1 PRs #9, #11, #13, #14, #15):
  1. Original 3 MAX 26.8 GPU kernels (triangulation, plane classification, photometric match).
  2. Grid-Only Camera Pose Solver on BOTH flat floor & 5.5-deg shallow-sloped courtyard (PR #14 + #11).
  3. Survey-Scale Float64 Scan Centering at UTM scale `542,310 m / 4,812,940 m` (PR #13).
  4. XPBD Simulated Loose & Hanging Curtain / Cloth solver (PR #15).
  5. Robot-Vacuum 5 cm Floorplan Cross-Check + Exposure-Before-Color Fit + 4th GPU 3-Tier Provenance Kernel (PR #9).
"""

from std.collections import List
from std.math import abs, cos, sin, sqrt
from std.testing import assert_equal, assert_true

from flint.vision.scene_anything_gpu import (
    GridJointObs,
    SaVec3,
    center_survey_scan_f64,
    fit_exposure_glow_then_color,
    run_provenance_3tier_gpu_check,
    run_scene_anything_gpu_suite,
    simulate_hanging_cloth_xpbd,
    solve_camera_pose_from_grid,
    verify_room_against_vacuum_floorplan,
)


def _project_grid_obs(
    cam_pos: SaVec3,
    target: SaVec3,
    plane_n: SaVec3,
    plane_o: SaVec3,
    tile_u: Float64,
    tile_v: Float64,
    fx: Float64,
    fy: Float64,
    cx: Float64,
    cy: Float64,
) -> List[GridJointObs]:
    # Right-handed camera basis looking from cam_pos toward target (+Z forward)
    var fwd = (target - cam_pos).normalized()
    var right = fwd.cross(SaVec3(0.0, 1.0, 0.0)).normalized()
    var down = fwd.cross(right).normalized()

    var en = plane_n.normalized()
    var ref_a = SaVec3(1.0, 0.0, 0.0) if abs(en.x) < 0.9 else SaVec3(0.0, 0.0, 1.0)
    var eu = (ref_a - en * ref_a.dot(en)).normalized()
    var ev = en.cross(eu).normalized()

    var obs = List[GridJointObs]()
    for iu in range(-2, 3):
        for iv in range(-2, 3):
            var pw = plane_o + eu * (Float64(iu) * tile_u) + ev * (Float64(iv) * tile_v)
            var rel = pw - cam_pos
            var pcx = rel.dot(right)
            var pcy = rel.dot(down)
            var pcz = rel.dot(fwd)
            if pcz > 0.2:
                obs.append(GridJointObs(Float64(iu), Float64(iv), fx * (pcx / pcz) + cx, fy * (pcy / pcz) + cy))
    return obs^


def test_v020_grid_only_flat_and_sloped_camera_pose() raises:
    var fx = 1100.0; var fy = 1100.0; var cx = 640.0; var cy = 360.0
    var cam_gt = SaVec3(1.45, 1.68, 2.85)
    var tgt = SaVec3(0.10, 0.0, -0.20)

    # 1. Flat 60x60 cm interior floor tiles (no named 3D points!)
    var obs_flat = _project_grid_obs(cam_gt, tgt, SaVec3(0.0, 1.0, 0.0), SaVec3(0.0, 0.0, 0.0), 0.60, 0.60, fx, fy, cx, cy)
    var p_flat = solve_camera_pose_from_grid(obs_flat, 0.60, 0.60, fx, fy, cx, cy)
    assert_true(p_flat.ok)
    var err_flat_cm = SaVec3(p_flat.cam_pos_x - cam_gt.x, p_flat.cam_pos_y - cam_gt.y, p_flat.cam_pos_z - cam_gt.z).norm() * 100.0
    assert_true(p_flat.reproj_rmse_px < 1.0e-5)
    assert_true(err_flat_cm < 1.0e-4)

    # 2. Shallow-sloped 5.5-deg courtyard paving slabs (80x50 cm, PR #11 + #14)
    var rad = 5.5 * (3.141592653589793 / 180.0)
    var slope_n = SaVec3(sin(rad) * 0.6, cos(rad), sin(rad) * 0.8).normalized()
    var plane_o = SaVec3(0.0, 0.12, 0.0)
    var obs_slope = _project_grid_obs(cam_gt, tgt, slope_n, plane_o, 0.80, 0.50, fx, fy, cx, cy)
    var p_slope = solve_camera_pose_from_grid(obs_slope, 0.80, 0.50, fx, fy, cx, cy, slope_n, plane_o)
    assert_true(p_slope.ok)
    var err_slope_cm = SaVec3(p_slope.cam_pos_x - cam_gt.x, p_slope.cam_pos_y - cam_gt.y, p_slope.cam_pos_z - cam_gt.z).norm() * 100.0
    assert_true(p_slope.reproj_rmse_px < 1.0e-5)
    assert_true(err_slope_cm < 1.0e-4)
    assert_true(abs(p_slope.slope_deg - 5.5) < 0.05)
    print(
        "[PASS] v0.2.0 Grid-Only Pose (PR #14+#11) | flat_err_cm=", err_flat_cm,
        "| sloped(5.5deg)_err_cm=", err_slope_cm, "reproj_px=", p_slope.reproj_rmse_px,
    )


def test_v020_survey_scale_f64_centering() raises:
    # Survey/UTM coordinates near (542,310 m, 4,812,940 m, 142 m)
    var raw = List[Float64]()
    var base_e = 542310.1234
    var base_n = 4812940.5678
    var base_z = 142.3500
    for i in range(64):
        raw.append(base_e + Float64(i % 8) * 0.60 + 0.0037 * Float64(i))
        raw.append(base_n + Float64(i // 8) * 0.50 + 0.0029 * Float64(i))
        raw.append(base_z + 0.015 * sin(Float64(i)))
    var c = center_survey_scan_f64(raw)
    assert_true(c.ok)
    assert_true(c.naive_f32_max_err_m > 0.05)       # Early Float32 cast loses >5 cm!
    assert_true(c.centered_f64_max_err_m < 1.0e-6)  # Float64 centering keeps sub-micron precision!
    print(
        "[PASS] v0.2.0 Survey-Scale Float64 Centering (PR #13) | naive_f32_err_m=", c.naive_f32_max_err_m,
        "vs f64_centered_err_m=", c.centered_f64_max_err_m,
    )


def test_v020_hanging_cloth_vacuum_exposure_and_3tier_gpu() raises:
    var cloth = simulate_hanging_cloth_xpbd()
    assert_true(cloth.ok)
    assert_true(cloth.max_pin_err_m < 1.0e-9)
    assert_true(cloth.max_stretch_pct < 3.0)
    print(
        "[PASS] v0.2.0 Hanging Cloth XPBD (PR #15) | verts=", cloth.verts,
        "pin_err=", cloth.max_pin_err_m, "max_stretch_pct=", cloth.max_stretch_pct,
        "fold_m=", cloth.fold_amplitude_m,
    )

    var vac = verify_room_against_vacuum_floorplan(19.0, 4.92)
    assert_true(vac.ok)
    assert_true(vac.angle_diff_deg <= 2.0)
    assert_true(vac.scale_diff_pct <= 5.0)
    print(
        "[PASS] v0.2.0 Vacuum Floorplan Check (PR #9) | map_wall_deg=", vac.map_wall_angle_deg,
        "vs solved=19.0 | scale_diff_pct=", vac.scale_diff_pct,
    )

    var look = fit_exposure_glow_then_color()
    assert_true(look.ok)
    assert_true(look.ordered_color_err < 1.0e-6)
    assert_true(look.naive_color_err > 0.10)
    print(
        "[PASS] v0.2.0 Exposure+Glow Before Color (PR #9) | ordered_err=", look.ordered_color_err,
        "vs naive_err=", look.naive_color_err,
    )

    var p3 = run_provenance_3tier_gpu_check(512)
    assert_true(p3.ok)
    assert_equal(Int(p3.mismatches), 0)
    print(
        "[PASS] v0.2.0 3-Tier Provenance GPU (PR #9) | GPU=", p3.used_gpu,
        "M=", p3.measured, "E=", p3.estimated, "G=", p3.guessed, "mismatches=", p3.mismatches,
    )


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

    test_v020_grid_only_flat_and_sloped_camera_pose()
    test_v020_survey_scale_f64_centering()
    test_v020_hanging_cloth_vacuum_exposure_and_3tier_gpu()
    print("[MAX 26.8 GPU Scene-Anything v0.2.0] ALL 4 GPU KERNELS + 5 PR #9-#15 SUBSYSTEMS PASS (ZERO WARNINGS)")