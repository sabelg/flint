"""Flint Unrender Inverse-Rendering & Walk-Clearance Verification Suite (`test_flint_v5_unrender_fit.mojo`).

Verifies all 5 MIT-adapted Pure-Mojo tools in `flint.render.unrender_fit`:
  1. Vanishing-point camera calibration (focal length, FOV, pitch, roll) & project/unproject round-trip
  2. Spatial residual ranker identifying worst `(row, col)` cell & accurate luma/tint diagnosis
  3. Non-negative linear light-basis NNLS solver recovering exact known light weights
  4. Beer-Lambert aerial-perspective extinction fitter recovering exact `beta` (m^-1)
  5. First-person walk-clearance auditor catching `low_headroom` lintels & `corridor_pinch` obstacles
"""
from std.collections import List
from std.math import abs, exp
from std.testing import assert_equal, assert_false, assert_true

from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.render.unrender_fit import (
    Line2D,
    UnrenderCamera,
    WalkClearanceConfig,
    apply_aerial_perspective,
    audit_walk_clearance,
    fit_aerial_extinction,
    fit_light_basis_nnls,
    intersect_lines_2d,
    project_world_to_pixel,
    rank_image_residuals,
    solve_camera_from_vanishing_points,
    unproject_pixel_at_depth,
)


def _box_mesh(center: Vec3, half: Vec3) -> NativeMesh:
    var m = NativeMesh()
    var cx = center.x; var cy = center.y; var cz = center.z
    var hx = half.x;   var hy = half.y;   var hz = half.z
    var pts = List[Vec3]()
    pts.append(Vec3(cx - hx, cy - hy, cz - hz)); pts.append(Vec3(cx + hx, cy - hy, cz - hz))
    pts.append(Vec3(cx + hx, cy + hy, cz - hz)); pts.append(Vec3(cx - hx, cy + hy, cz - hz))
    pts.append(Vec3(cx - hx, cy - hy, cz + hz)); pts.append(Vec3(cx + hx, cy - hy, cz + hz))
    pts.append(Vec3(cx + hx, cy + hy, cz + hz)); pts.append(Vec3(cx - hx, cy + hy, cz + hz))
    for i in range(8):
        m.positions.append(pts[i].x); m.positions.append(pts[i].y); m.positions.append(pts[i].z)
    var idx = List[Int]()
    idx.append(0); idx.append(2); idx.append(1); idx.append(0); idx.append(3); idx.append(2)
    idx.append(4); idx.append(5); idx.append(6); idx.append(4); idx.append(6); idx.append(7)
    idx.append(0); idx.append(1); idx.append(5); idx.append(0); idx.append(5); idx.append(4)
    idx.append(2); idx.append(3); idx.append(7); idx.append(2); idx.append(7); idx.append(6)
    idx.append(0); idx.append(4); idx.append(7); idx.append(0); idx.append(7); idx.append(3)
    idx.append(1); idx.append(2); idx.append(6); idx.append(1); idx.append(6); idx.append(5)
    m.indices = idx^
    return m^


def test_vanishing_point_camera_and_projection() raises:
    # Two orthogonal horizontal vanishing points for a level 1280x720 camera with f = 600 px:
    # u1 = (-600, 0), u2 = (+600, 0) -> -(u1 . u2) = 360000 -> f = 600 px!
    var vp_hit = intersect_lines_2d(Line2D(Vec2(0.0, 0.0), Vec2(40.0, 360.0)), Line2D(Vec2(0.0, 720.0), Vec2(40.0, 360.0)))
    assert_true(vp_hit[0])
    assert_true(abs(vp_hit[1].x - Float32(40.0)) < Float32(1.0e-3))

    var solved = solve_camera_from_vanishing_points(Vec2(40.0, 360.0), Vec2(1240.0, 360.0), 1280, 720)
    assert_true(solved[0])
    var cam = solved[1]
    assert_true(abs(cam.focal_px - Float32(600.0)) < Float32(0.5))
    assert_true(abs(cam.roll_deg) < Float32(0.1))
    assert_true(abs(cam.pitch_deg) < Float32(0.1))

    # Project & unproject round-trip on a tilted, yawed camera
    var c2 = UnrenderCamera(1280, 720, fov_y_deg=52.0, eye=Vec3(2.0, 5.0, 10.0), yaw_deg=-18.0, pitch_deg=-12.0, roll_deg=3.0)
    var wp = Vec3(4.5, 2.2, -6.0)
    var pr = project_world_to_pixel(c2, wp)
    assert_true(pr[0])
    var back = unproject_pixel_at_depth(c2, pr[1], pr[2])
    assert_true((back - wp).length() < Float32(1.0e-3))


def test_spatial_residual_ranker() raises:
    var w = 32
    var h = 32
    var ref_img = List[UInt8](length=w * h * 4, fill=UInt8(140))
    var act_img = List[UInt8](length=w * h * 4, fill=UInt8(140))
    for i in range(w * h):
        ref_img[i * 4 + 3] = UInt8(255)
        act_img[i * 4 + 3] = UInt8(255)
    # Darken bottom-right patch (row=3, col=3 -> x in [24..32), y in [24..32))
    for y in range(24, 32):
        for x in range(24, 32):
            var b = (y * w + x) * 4
            act_img[b] = UInt8(40); act_img[b + 1] = UInt8(40); act_img[b + 2] = UInt8(40)

    var rep = rank_image_residuals(act_img, ref_img, w, h, grid_x=4, grid_y=4)
    assert_equal(len(rep.ranked_patches), 16)
    assert_equal(rep.ranked_patches[0].row, 3)
    assert_equal(rep.ranked_patches[0].col, 3)
    assert_equal(rep.ranked_patches[0].diagnosis, "too_dark")
    assert_true(rep.ranked_patches[0].rmse > Float32(0.35))
    assert_true(rep.to_json(top_k=3).find("\"too_dark\"").or_else(-1) >= 0)


def test_light_basis_nnls_and_aerial_extinction() raises:
    # 3 orthogonal unit light bases (sun, sky, lamp) combined with true weights (2.4, 0.8, 1.5)
    var m = 12
    var b0 = List[Float32](length=m, fill=Float32(0.0))
    var b1 = List[Float32](length=m, fill=Float32(0.0))
    var b2 = List[Float32](length=m, fill=Float32(0.0))
    for i in range(4):
        b0[i] = Float32(1.0)
        b1[i + 4] = Float32(1.0)
        b2[i + 8] = Float32(1.0)
    b0[4] = Float32(0.3); b1[8] = Float32(0.25)

    var target = List[Float32](length=m, fill=Float32(0.0))
    for i in range(m):
        target[i] = Float32(2.4) * b0[i] + Float32(0.8) * b1[i] + Float32(1.5) * b2[i]

    var bases = List[List[Float32]]()
    bases.append(b0^); bases.append(b1^); bases.append(b2^)
    var fit = fit_light_basis_nnls(bases, target, iters=64)
    assert_equal(len(fit.weights), 3)
    assert_true(abs(fit.weights[0] - Float32(2.4)) < Float32(1.0e-3))
    assert_true(abs(fit.weights[1] - Float32(0.8)) < Float32(1.0e-3))
    assert_true(abs(fit.weights[2] - Float32(1.5)) < Float32(1.0e-3))
    assert_true(fit.residual_rmse < Float32(1.0e-3))

    # Beer-Lambert aerial extinction fitter: true beta = 0.0035 m^-1
    var true_beta = Float32(0.0035)
    var c_near = exp(-true_beta * Float32(20.0))
    var c_far = exp(-true_beta * Float32(180.0))
    var atm = fit_aerial_extinction(20.0, c_near, 180.0, c_far, Vec3(0.82, 0.88, 0.94))
    assert_true(abs(atm.extinction_beta - true_beta) < Float32(1.0e-5))
    var hazy = apply_aerial_perspective(Vec3(0.2, 0.2, 0.2), atm, 400.0)
    assert_true(hazy.x > Float32(0.6))


def test_walk_clearance_auditor() raises:
    var path = List[Vec3]()
    path.append(Vec3(0.0, 0.0, 0.0))
    path.append(Vec3(0.0, 0.0, -6.0))

    # 1. Open archway with 2.6m overhead lintel & side walls at X = +/- 1.5m -> CLEAR!
    var obs_ok = List[NativeMesh]()
    var names_ok = List[String]()
    obs_ok.append(_box_mesh(Vec3(0.0, 2.8, -3.0), Vec3(1.5, 0.2, 0.4)))
    names_ok.append("high_lintel")
    obs_ok.append(_box_mesh(Vec3(-1.5, 1.4, -3.0), Vec3(0.3, 1.4, 3.0)))
    names_ok.append("left_wall")
    var r_ok = audit_walk_clearance(path, obs_ok, names_ok, WalkClearanceConfig())
    assert_true(r_ok.passed)
    assert_equal(len(r_ok.snags), 0)

    # 2. Low lintel at Y in [1.45, 1.95] -> flags `low_headroom`!
    var obs_low = List[NativeMesh]()
    var names_low = List[String]()
    obs_low.append(_box_mesh(Vec3(0.0, 1.70, -3.0), Vec3(1.5, 0.25, 0.4)))
    names_low.append("low_beam")
    var r_low = audit_walk_clearance(path, obs_low, names_low, WalkClearanceConfig())
    assert_false(r_low.passed)
    assert_true(len(r_low.snags) > 0)
    assert_equal(r_low.snags[0].reason, "low_headroom")
    assert_equal(r_low.snags[0].obstacle_name, "low_beam")

    # 3. Cargo crate protruding into walkway at X=0.15, Y in [0.0, 0.9] -> flags `corridor_pinch`!
    var obs_crate = List[NativeMesh]()
    var names_crate = List[String]()
    obs_crate.append(_box_mesh(Vec3(0.15, 0.45, -2.5), Vec3(0.4, 0.45, 0.4)))
    names_crate.append("quay_crate")
    var r_cr = audit_walk_clearance(path, obs_crate, names_crate, WalkClearanceConfig())
    assert_false(r_cr.passed)
    assert_true(len(r_cr.snags) > 0)
    assert_equal(r_cr.snags[0].reason, "corridor_pinch")


def main() raises:
    test_vanishing_point_camera_and_projection()
    test_spatial_residual_ranker()
    test_light_basis_nnls_and_aerial_extinction()
    test_walk_clearance_auditor()
    print("[PASS] test_flint_v5_unrender_fit (VP camera, residual ranker, NNLS light basis, aerial extinction & walk clearance verified!)")