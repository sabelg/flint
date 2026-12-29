"""Verification Suite for Flint OrbitScan Metrology, Photometric Stereo, Metric Cleanup & Print-Kit Packer.

Tests all 6 Pure-Mojo 1.3 OrbitScan subsystems under `-O3 --fp-mode contract=off --Werror`:
  1. Umeyama (1991) SVD Similarity Solver: true-mm scaling (`s=37.5`), 3D rotation + translation (`rmse < 1e-6 mm`) + noisy mat (`rmse < 0.20 mm`).
  2. ArUco 5x5 Calibration Mat Generator: `macro` (60 mm), `standard` (110 mm), `xl_450` (450 mm) -> Vector PDF 1.4 (`%PDF-1.4`) + two-color `.3mf` ZIP (`PK\x03\x04`).
  3. 2-Pass Top/Bottom Flip ICP Stitcher: 180-deg flip + 22-deg yaw drift + shift -> converges to `final_rmse < 0.25 mm` and fuses mesh.
  4. 4-LED Woodham Photometric Stereo Relief Solver: 1.8 mm embossed boss -> `< 0.5 deg` mean normal error & accurate relief height recovery.
  5. Scan-to-CAD Cleanup: Taubin smooth + flat-plane snap (`roughness -> 0.0`) + ISO 261 M3 (`3.20 mm`) & M5 (`5.30 mm`) bolt-hole re-bore.
  6. 14-Printer Bed Catalog + 0°/45° Diagonal Fit Solver & Multi-Plate `.3mf` Kit Packer (verifies 235 mm arm fits 220x220 Ender-3 V3 at 45°!).
"""

from std.collections import List
from std.math import abs, sin
from std.testing import assert_equal, assert_true

from flint.procedural.orbitscan_metrology import (
    MAT_MACRO,
    MAT_STANDARD,
    MAT_XL_450,
    Vec3m,
    _rot_axis_angle,
    export_aruco_mat_3mf,
    export_aruco_mat_pdf,
    export_print_kit_3mf,
    get_orbitscan_printer_profiles,
    make_aruco_mat_layout,
    make_autorig_compact_kit_parts,
    make_dual_pass_test_part,
    make_noisy_bracket_scan_fixture,
    make_photometric_stereo_coin_fixture,
    orbitscan_cad_cleanup,
    orbitscan_flip_stitch,
    orbitscan_pack_print_kit,
    solve_photometric_stereo_4led,
    umeyama_similarity_solve,
)


def test_1_umeyama_svd_true_mm_calibration() raises:
    var mat = make_aruco_mat_layout(MAT_STANDARD)
    var true_scale = 37.5
    var true_rot = _rot_axis_angle(Vec3m(0.3, -0.5, 0.8), 0.72)
    var true_t = Vec3m(14.2, -23.7, 8.5)

    # Exact synthetic photogrammetry reconstruction in arbitrary SfM units -> true-mm mat
    var dst_mm = List[Vec3m]()
    var src_sfm = List[Vec3m]()
    var src_noisy = List[Vec3m]()
    var inv_rot = true_rot.transpose()
    for i in range(len(mat.markers)):
        var mk = mat.markers[i]
        # Give markers slight 3D elevation variation (e.g. calibrated fiducial step block) + planar ring
        var z_mm = 0.0 if (i % 3 != 0) else 6.0
        var q = Vec3m(mk.cx_mm, mk.cy_mm, z_mm)
        dst_mm.append(q)
        var p = inv_rot.mul_vec(q - true_t) * (1.0 / true_scale)
        src_sfm.append(p)
        var n_mm = Vec3m(0.08 * sin(Float64(i * 3)), 0.08 * sin(Float64(i * 5 + 1)), 0.05 * sin(Float64(i * 7)))
        src_noisy.append(p + inv_rot.mul_vec(n_mm) * (1.0 / true_scale))

    var res = umeyama_similarity_solve(src_sfm, dst_mm, True)
    assert_true(res.ok)
    assert_true(abs(res.scale - true_scale) < 1.0e-6)
    assert_true(res.rmse_mm < 1.0e-6)
    assert_true(abs(res.det_r - 1.0) < 1.0e-6)

    var res_n = umeyama_similarity_solve(src_noisy, dst_mm, True)
    assert_true(res_n.ok)
    assert_true(res_n.rmse_mm < 0.15)
    assert_true(abs(res_n.scale - true_scale) < 0.15)
    print(
        "[PASS] Test 1 Umeyama SVD True-mm | exact_scale=", res.scale,
        "exact_rmse=", res.rmse_mm, "noisy_rmse_mm=", res_n.rmse_mm,
    )


def test_2_aruco_mats_pdf_and_twocolor_3mf() raises:
    var m_macro = make_aruco_mat_layout(MAT_MACRO)
    var m_std = make_aruco_mat_layout(MAT_STANDARD)
    var m_xl = make_aruco_mat_layout(MAT_XL_450)
    assert_equal(len(m_macro.markers), 8)
    assert_equal(len(m_std.markers), 12)
    assert_equal(len(m_xl.markers), 16)
    assert_equal(Int(m_xl.tile_cols), 3)

    var pdf = export_aruco_mat_pdf(m_std)
    assert_true(len(pdf) > 4000)
    assert_equal(Int(pdf[0]), 0x25)  # '%'
    assert_equal(Int(pdf[1]), 0x50)  # 'P'
    assert_equal(Int(pdf[2]), 0x44)  # 'D'
    assert_equal(Int(pdf[3]), 0x46)  # 'F'

    var tmf = export_aruco_mat_3mf(m_std)
    assert_true(len(tmf) > 8000)
    assert_equal(Int(tmf[0]), 0x50)  # 'P'
    assert_equal(Int(tmf[1]), 0x4B)  # 'K'
    assert_equal(Int(tmf[2]), 0x03)
    assert_equal(Int(tmf[3]), 0x04)
    print(
        "[PASS] Test 2 ArUco 5x5 Mats | standard_pdf=", len(pdf), "B | two_color_3mf=", len(tmf), "B",
    )


def test_3_dual_pass_flip_icp_stitch() raises:
    var pair = make_dual_pass_test_part()
    var res = orbitscan_flip_stitch(pair[0], pair[1])
    var rep = res[1]
    print(
        "[INFO] Test 3 Dual-Pass Flip ICP | init_rmse=", rep.initial_rmse_mm,
        "mm -> final_rmse=", rep.final_rmse_mm, "mm | yaw=", rep.best_yaw_deg,
        "overlap=", rep.overlap_verts, "iters=", rep.iterations, "fused_tris=", rep.fused_tris,
    )
    assert_true(rep.ok)
    assert_true(rep.initial_rmse_mm > 5.0)
    assert_true(rep.final_rmse_mm < 0.25)
    assert_true(rep.fused_tris > pair[0].num_tris())
    print("[PASS] Test 3 Dual-Pass Flip ICP")


def test_4_photometric_stereo_4led_relief() raises:
    var fx = make_photometric_stereo_coin_fixture(32, 32, 0.5, 1.8)
    var res = solve_photometric_stereo_4led(32, 32, 0.5, fx[0], fx[1], fx[2], fx[3], fx[4], fx[5])
    assert_true(res.ok)
    assert_true(res.mean_normal_err_deg < 0.5)
    assert_true(res.peak_height_mm > 1.5 and res.peak_height_mm < 2.1)
    print(
        "[PASS] Test 4 4-LED Photometric Stereo | normal_err_deg=", res.mean_normal_err_deg,
        "| peak_relief_mm=", res.peak_height_mm,
    )


def test_5_cad_cleanup_metric_rebore_and_14printer_pack() raises:
    var scan = make_noisy_bracket_scan_fixture()
    var clean = orbitscan_cad_cleanup(scan)
    assert_true(clean.ok)
    assert_true(clean.roughness_before_mm > 0.08)
    assert_true(clean.roughness_after_mm < 1.0e-4)
    assert_equal(len(clean.holes_rebored), 2)
    assert_equal(clean.holes_rebored[0].iso_name, "M3")
    assert_true(abs(clean.holes_rebored[0].snapped_diam_mm - 3.2) < 1.0e-4)
    assert_equal(clean.holes_rebored[1].iso_name, "M5")
    assert_true(abs(clean.holes_rebored[1].snapped_diam_mm - 5.3) < 1.0e-4)

    var printers = get_orbitscan_printer_profiles()
    assert_equal(len(printers), 14)
    var kit = make_autorig_compact_kit_parts()
    # Test on 220x220 Ender-3 V3 (index 2): the 235x34 mm arm MUST trigger 45-deg diagonal fit!
    var pack = orbitscan_pack_print_kit(printers[2], kit)
    assert_true(pack.ok)
    assert_equal(pack.unplaceable_parts, 0)
    assert_equal(pack.diagonal_45_used, 1)
    assert_true(pack.plates_used >= 2 and pack.plates_used <= 4)

    var plate0_3mf = export_print_kit_3mf(pack, 0)
    assert_true(len(plate0_3mf) > 1000)
    assert_equal(Int(plate0_3mf[0]), 0x50)
    assert_equal(Int(plate0_3mf[1]), 0x4B)
    print(
        "[PASS] Test 5 CAD Cleanup & 14-Printer Pack | rough:", clean.roughness_before_mm,
        "->", clean.roughness_after_mm, "| holes=M3,M5 | ender3_plates=", pack.plates_used,
        "diag45=", pack.diagonal_45_used, "plate0_3mf=", len(plate0_3mf), "B",
    )


def main() raises:
    print("=== Flint OrbitScan (Pure-Mojo 1.3 Metrology, Photometric Stereo & Print-Kit) Verification ===")
    test_1_umeyama_svd_true_mm_calibration()
    test_2_aruco_mats_pdf_and_twocolor_3mf()
    test_3_dual_pass_flip_icp_stitch()
    test_4_photometric_stereo_4led_relief()
    test_5_cad_cleanup_metric_rebore_and_14printer_pack()
    print("=== ALL FLINT ORBITSCAN METROLOGY TESTS PASSED (ZERO WARNINGS) ===")
