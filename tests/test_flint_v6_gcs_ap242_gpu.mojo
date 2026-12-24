"""Comprehensive Verification Suite for Engineer 4 (GCS Solver, STEP AP242, MAX 26.8 GPU).

Tests:
  1. Pure-Mojo 1.3 2D/3D Geometric Constraint Solver (`flint.procedural.gcs_solver`).
  2. ISO 10303-21 Lexer & STEP AP242 Trimmed NURBS + Styling + PMI (`flint.procedural.step_ap242`).
  3. MAX 26.8 GPU CAD Accelerator (`flint.procedural.cad_nurbs_gpu`) on NVIDIA GB10.
"""

from std.collections import List
from std.math import abs, cos, max, sin, sqrt
from std.testing import assert_equal, assert_true

from flint.procedural.brep import NurbsSurface, Vec3d
from flint.procedural.brep_boolean_v6 import (
    BOOL_SUBTRACT,
    brep_boolean_curved,
    make_trimmed_box,
    make_trimmed_cylinder,
    make_trimmed_sphere,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.gcs_solver import (
    GCS_PI,
    GCS_STATUS_FULLY_CONSTRAINED,
    GCS_STATUS_OVER_CONSTRAINED_CONFLICT,
    GCS_STATUS_REDUNDANT,
    GCS_STATUS_UNDER_CONSTRAINED,
    GcsSystem,
    Vec3f64,
)
from flint.procedural.step_ap242 import (
    AP242_CURVE_CIRCLE,
    AP242_CURVE_LINE,
    AP242_PCURVE_LINE,
    AP242_PMI_DATUM,
    AP242_PMI_DIMENSIONAL_SIZE,
    AP242_PMI_FLATNESS,
    AP242_PMI_POSITION,
    AP242_SURF_CONE,
    AP242_SURF_CYLINDER,
    AP242_SURF_NURBS,
    AP242_SURF_PLANE,
    AP242_SURF_SPHERE,
    AP242_SURF_TORUS,
    Ap242Color,
    Ap242Edge,
    Ap242Face,
    Ap242Loop,
    Ap242Model,
    Ap242PCurve,
    Ap242Pmi,
    Ap242Vec2d,
    StepLexer,
    ap242_to_trimmed_brep,
    export_ap242_step,
    format_step_f64,
    import_ap242_step,
    parse_step_f64,
    trimmed_brep_to_ap242,
)
from flint.procedural.cad_nurbs_gpu import (
    ROLLING_BALL_OUT_STRIDE,
    ROLLING_BALL_STATIONS,
    broadphase_aabb_pairs_gpu,
    eval_nurbs_grid_gpu,
    march_rolling_ball_gpu,
    orient3d_exact_batch_gpu,
    pack_rolling_ball_plane_cylinder,
    pack_rolling_ball_plane_plane,
)


# ============================================================================
# Part 1: 2D Sketch & 3D Assembly Mate GCS Tests
# ============================================================================


def test_gcs_sketch1_right_triangle() raises:
    var sys = GcsSystem()
    var p0 = sys.add_point2d(0.0, 0.0, is_fixed=True)
    var p1 = sys.add_point2d(2.5, 0.7)   # perturbed guess
    var p2 = sys.add_point2d(0.4, 3.2)   # perturbed guess

    _ = sys.add_horizontal(p0, p1)
    _ = sys.add_perpendicular(p0, p1, p0, p2)
    _ = sys.add_distance_pp(p0, p1, 3.0)
    _ = sys.add_distance_pp(p0, p2, 4.0)

    var rep = sys.solve()
    assert_true(rep.converged)
    assert_true(rep.max_residual < 1.0e-10)
    assert_equal(rep.dof, 0)
    assert_equal(rep.status, GCS_STATUS_FULLY_CONSTRAINED)
    assert_equal(len(rep.redundant_ids), 0)
    assert_equal(len(rep.conflicting_ids), 0)

    var hyp = sqrt(
        (sys.params[p1.x] - sys.params[p2.x]) ** 2
        + (sys.params[p1.y] - sys.params[p2.y]) ** 2
    )
    assert_true(abs(hyp - 5.0) < 1.0e-10)
    assert_true(abs(sys.params[p1.x] - 3.0) < 1.0e-10)
    assert_true(abs(sys.params[p1.y] - 0.0) < 1.0e-10)
    assert_true(abs(sys.params[p2.x] - 0.0) < 1.0e-10)
    assert_true(abs(sys.params[p2.y] - 4.0) < 1.0e-10)
    print("[PASS] GCS Sketch 1: 3-4-5 Right Triangle (residual =", rep.max_residual, ", dof =", rep.dof, ")")


def test_gcs_sketch2_tangent_slot() raises:
    """Horizontal obround slot: 2 end circles R=5 separated by 20, tangent lines + symmetry + midpoint."""
    var sys2 = GcsSystem()
    var pa = sys2.add_point2d(0.0, 0.0, is_fixed=True)
    var pb = sys2.add_point2d(18.5, 0.9)
    var ca = sys2.add_circle2d(0.0, 0.0, 4.8, fix_center=True, fix_radius=False)
    var cb = sys2.add_circle2d(18.5, 0.9, 5.3)

    _ = sys2.add_horizontal(pa, pb)
    _ = sys2.add_distance_pp(pa, pb, 20.0)
    _ = sys2.add_fix_param(cb.cx, 20.0)
    _ = sys2.add_fix_param(cb.cy, 0.0)
    _ = sys2.add_radius(ca, 5.0)
    _ = sys2.add_radius(cb, 5.0)

    var top1 = sys2.add_point2d(0.2, 4.5)
    var top2 = sys2.add_point2d(19.6, 5.6)
    var bot1 = sys2.add_point2d(-0.3, -4.6)
    var bot2 = sys2.add_point2d(20.4, -5.5)
    var m_center = sys2.add_point2d(9.5, 0.6)

    # Top line horizontal, tangent to circle ca, with radial perpendicularity at both tangent endpoints
    _ = sys2.add_horizontal(top1, top2)
    _ = sys2.add_tangent_line_circle(top1, top2, ca, side=0)
    _ = sys2.add_perpendicular(pa, top1, top1, top2)
    _ = sys2.add_perpendicular(pb, top2, top1, top2)
    # Bottom line symmetric across centerline pa-pb, plus midpoint
    _ = sys2.add_symmetric_line(top1, bot1, pa, pb)
    _ = sys2.add_symmetric_line(top2, bot2, pa, pb)
    _ = sys2.add_midpoint(m_center, pa, pb)

    var rep = sys2.solve()
    assert_true(rep.converged)
    assert_true(rep.max_residual < 1.0e-10)
    assert_equal(rep.dof, 0)
    assert_equal(rep.status, GCS_STATUS_FULLY_CONSTRAINED)
    assert_true(abs(sys2.params[top1.x] - 0.0) < 1.0e-10)
    assert_true(abs(sys2.params[top1.y] - 5.0) < 1.0e-10)
    assert_true(abs(sys2.params[top2.x] - 20.0) < 1.0e-10)
    assert_true(abs(sys2.params[top2.y] - 5.0) < 1.0e-10)
    assert_true(abs(sys2.params[bot1.y] + 5.0) < 1.0e-10)
    assert_true(abs(sys2.params[bot2.y] + 5.0) < 1.0e-10)
    assert_true(abs(sys2.params[m_center.x] - 10.0) < 1.0e-10)
    assert_true(abs(sys2.params[m_center.y] - 0.0) < 1.0e-10)
    print("[PASS] GCS Sketch 2: Tangent Slot + Symmetry + Midpoint (residual =", rep.max_residual, ", dof =", rep.dof, ")")


def test_gcs_sketch3_concentric_pulley() raises:
    """Concentric pulley bore/rim + external tangent idler gear + keyway angle & distance-to-line."""
    var sys = GcsSystem()
    var rim = sys.add_circle2d(0.0, 0.0, 20.0, fix_center=True, fix_radius=False)
    var bore = sys.add_circle2d(1.2, -0.7, 7.5)
    var idler = sys.add_circle2d(28.0, 3.0, 9.2)
    var p_origin = sys.add_point2d(0.0, 0.0, is_fixed=True)
    var p_x = sys.add_point2d(10.0, 0.0, is_fixed=True)
    var p_spoke = sys.add_point2d(8.0, 8.0)
    var p_key = sys.add_point2d(10.0, 5.0)

    _ = sys.add_radius(rim, 20.0)
    _ = sys.add_radius(bore, 8.0)
    _ = sys.add_radius(idler, 10.0)
    _ = sys.add_concentric(rim, bore)
    _ = sys.add_tangent_circle_circle(rim, idler, internal=False)
    _ = sys.add_fix_param(idler.cy, 0.0)
    # Spoke at 45 degrees on the rim
    _ = sys.add_angle_ll(p_origin, p_x, p_origin, p_spoke, GCS_PI * 0.25)
    _ = sys.add_point_on_circle(p_spoke, rim)
    # Key point at distance 4.0 above X-axis and on vertical line x=10
    _ = sys.add_distance_pl(p_key, p_origin, p_x, 4.0, side=1)
    _ = sys.add_vertical(p_key, p_x)

    var rep = sys.solve()
    assert_true(rep.converged)
    assert_true(rep.max_residual < 1.0e-10)
    assert_equal(rep.dof, 0)
    assert_equal(rep.status, GCS_STATUS_FULLY_CONSTRAINED)
    assert_true(abs(sys.params[bore.cx] - 0.0) < 1.0e-10)
    assert_true(abs(sys.params[bore.cy] - 0.0) < 1.0e-10)
    assert_true(abs(sys.params[idler.cx] - 30.0) < 1.0e-10)
    var expected_s = 20.0 * sqrt(0.5)
    assert_true(abs(sys.params[p_spoke.x] - expected_s) < 1.0e-9)
    assert_true(abs(sys.params[p_spoke.y] - expected_s) < 1.0e-9)
    assert_true(abs(sys.params[p_key.x] - 10.0) < 1.0e-10)
    assert_true(abs(sys.params[p_key.y] - 4.0) < 1.0e-10)
    print("[PASS] GCS Sketch 3: Concentric Pulley + Tangent Idler + AngleLL (residual =", rep.max_residual, ")")


def test_gcs_sketch4_qr_dof_and_drag_projection() raises:
    # 4A. Under-constrained (point on circle of radius 10 -> 1 DOF) + nullspace drag projection
    var sys_u = GcsSystem()
    var c = sys_u.add_circle2d(0.0, 0.0, 10.0, fix_center=True, fix_radius=True)
    var p = sys_u.add_point2d(10.0, 0.0)
    _ = sys_u.add_point_on_circle(p, c)
    var rep_u = sys_u.solve()
    assert_true(rep_u.converged)
    assert_equal(rep_u.dof, 1)
    assert_equal(rep_u.status, GCS_STATUS_UNDER_CONSTRAINED)

    # Raw drag (dx=2.0, dy=1.5) at (10, 0): radial dx=2.0 must be projected out, leaving tangential dy=1.5!
    var raw_d = List[Float64](length=len(sys_u.params), fill=0.0)
    raw_d[p.x] = 2.0
    raw_d[p.y] = 1.5
    var proj_d = sys_u.project_drag_delta(raw_d)
    assert_true(abs(proj_d[p.x]) < 1.0e-10)
    assert_true(abs(proj_d[p.y] - 1.5) < 1.0e-10)
    var rep_drag = sys_u.drag_and_solve(raw_d)
    assert_true(rep_drag.converged)
    assert_true(abs(sqrt(sys_u.params[p.x] ** 2 + sys_u.params[p.y] ** 2) - 10.0) < 1.0e-10)
    assert_true(sys_u.params[p.y] > 1.0)

    # 4B. Redundant sketch: 3-4-5 right triangle with redundant hypotenuse = 5.0
    var sys_r = GcsSystem()
    var r0 = sys_r.add_point2d(0.0, 0.0, is_fixed=True)
    var r1 = sys_r.add_point2d(2.8, 0.2)
    var r2 = sys_r.add_point2d(0.1, 3.8)
    _ = sys_r.add_horizontal(r0, r1)
    _ = sys_r.add_vertical(r0, r2)
    _ = sys_r.add_distance_pp(r0, r1, 3.0)
    _ = sys_r.add_distance_pp(r0, r2, 4.0)
    _ = sys_r.add_distance_pp(r1, r2, 5.0)  # consistent & redundant!
    var rep_r = sys_r.solve()
    assert_true(rep_r.converged)
    assert_equal(rep_r.dof, 0)
    assert_equal(rep_r.status, GCS_STATUS_REDUNDANT)
    assert_equal(len(rep_r.redundant_ids), 1)
    assert_equal(len(rep_r.conflicting_ids), 0)

    # 4C. Over-constrained conflicting sketch: 3-4 triangle forced to hypotenuse 8.0
    var sys_c = GcsSystem()
    var k0 = sys_c.add_point2d(0.0, 0.0, is_fixed=True)
    var k1 = sys_c.add_point2d(3.0, 0.0)
    var k2 = sys_c.add_point2d(0.0, 4.0)
    _ = sys_c.add_horizontal(k0, k1)
    _ = sys_c.add_vertical(k0, k2)
    _ = sys_c.add_distance_pp(k0, k1, 3.0)
    _ = sys_c.add_distance_pp(k0, k2, 4.0)
    _ = sys_c.add_distance_pp(k1, k2, 8.0)  # geometrically impossible conflict!
    var rep_c = sys_c.solve()
    assert_equal(rep_c.status, GCS_STATUS_OVER_CONSTRAINED_CONFLICT)
    assert_true(len(rep_c.conflicting_ids) >= 1)
    assert_true(rep_c.max_residual > 0.1)

    # 4D. Multi-component Union-Find decomposition (2 independent sketches)
    var sys_m = GcsSystem()
    var a0 = sys_m.add_point2d(0.0, 0.0, is_fixed=True)
    var a1 = sys_m.add_point2d(4.0, 1.0)
    _ = sys_m.add_horizontal(a0, a1)
    _ = sys_m.add_distance_pp(a0, a1, 5.0)
    var b0 = sys_m.add_point2d(100.0, 0.0, is_fixed=True)
    var b1 = sys_m.add_point2d(101.0, 7.0)
    _ = sys_m.add_vertical(b0, b1)
    _ = sys_m.add_distance_pp(b0, b1, 8.0)
    var rep_m = sys_m.solve()
    assert_true(rep_m.converged)
    assert_equal(rep_m.n_components, 2)
    assert_equal(rep_m.dof, 0)
    print("[PASS] GCS Sketch 4: QR-DOF (Under/Redundant/Conflict), Nullspace Drag & Union-Find (2 comps)")


def test_gcs_3d_assembly_frame_se3_mates() raises:
    """3D FrameSE3 CoaxialAxis3D + CoincidentPlane3D assembly mate (< 1e-10 residual)."""
    var sys = GcsSystem()
    # Fixed housing at origin, bore axis +Z, mounting flange at z = 10.0
    var housing = sys.add_frame_se3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, is_fixed=True)
    # Free shaft starting displaced and tilted (~20 deg around X & Y)
    var shaft = sys.add_frame_se3(3.5, -2.2, 16.4, 0.96, 0.18, -0.15, 0.14, is_fixed=False)

    # Mate shaft local Z-axis coaxial with housing Z-axis, and shaft local z=2 flange flush with housing z=10
    _ = sys.add_coaxial_axis_3d(
        housing, Vec3f64(0.0, 0.0, 0.0), Vec3f64(0.0, 0.0, 1.0),
        shaft, Vec3f64(0.0, 0.0, 0.0), Vec3f64(0.0, 0.0, 1.0),
    )
    _ = sys.add_coincident_plane_3d(
        housing, Vec3f64(0.0, 0.0, 10.0), Vec3f64(0.0, 0.0, 1.0),
        shaft, Vec3f64(0.0, 0.0, 2.0), Vec3f64(0.0, 0.0, 1.0),
        offset=0.0,
    )

    var rep = sys.solve()
    assert_true(rep.converged)
    assert_true(rep.max_residual < 1.0e-10)
    # 1 spin DOF remains around Z axis!
    assert_equal(rep.dof, 1)

    # Verify shaft translation: (0, 0, 8.0) and unit quaternion with zero X/Y tilt
    var tx = sys.params[shaft.tx]; var ty = sys.params[shaft.ty]; var tz = sys.params[shaft.tz]
    var qw = sys.params[shaft.qw]; var qx = sys.params[shaft.qx]
    var qy = sys.params[shaft.qy]; var qz = sys.params[shaft.qz]
    var qnorm = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    assert_true(abs(qnorm - 1.0) < 1.0e-10)
    assert_true(abs(tx) < 1.0e-10)
    assert_true(abs(ty) < 1.0e-10)
    assert_true(abs(tz - 8.0) < 1.0e-10)
    # World Z-axis of shaft = (2(xz+wy), 2(yz-wx), w^2-x^2-y^2+z^2) must equal (0, 0, 1)
    var az_x = 2.0 * (qx * qz + qw * qy)
    var az_y = 2.0 * (qy * qz - qw * qx)
    var az_z = qw * qw - qx * qx - qy * qy + qz * qz
    assert_true(abs(az_x) < 1.0e-10)
    assert_true(abs(az_y) < 1.0e-10)
    assert_true(abs(abs(az_z) - 1.0) < 1.0e-10)

    # Also verify ParallelAxis3D + Distance3D + EqualLength + PointOnLine + Parallel
    var sys_extra = GcsSystem()
    var f0 = sys_extra.add_frame_se3(0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, is_fixed=True)
    var f1 = sys_extra.add_frame_se3(5.0, 0.2, 0.3, 0.98, 0.12, -0.1, 0.05, is_fixed=False)
    _ = sys_extra.add_parallel_axis_3d(f0, Vec3f64(0.0, 1.0, 0.0), f1, Vec3f64(0.0, 1.0, 0.0))
    _ = sys_extra.add_distance_3d(f0, Vec3f64(0.0, 0.0, 0.0), f1, Vec3f64(0.0, 0.0, 0.0), 12.0)
    var q0 = sys_extra.add_point2d(0.0, 0.0, is_fixed=True)
    var q1 = sys_extra.add_point2d(6.0, 0.0, is_fixed=True)
    var q2 = sys_extra.add_point2d(1.0, 4.0, is_fixed=True)
    var q3 = sys_extra.add_point2d(5.2, 4.9)
    var q4 = sys_extra.add_point2d(3.2, 0.8)
    _ = sys_extra.add_parallel(q0, q1, q2, q3)
    _ = sys_extra.add_equal_length(q0, q1, q2, q3)
    _ = sys_extra.add_point_on_line(q4, q0, q1)
    var rep_ex = sys_extra.solve()
    assert_true(rep_ex.converged)
    assert_true(rep_ex.max_residual < 1.0e-10)
    assert_true(abs(sys_extra.params[q3.x] - 7.0) < 1.0e-10)
    assert_true(abs(sys_extra.params[q3.y] - 4.0) < 1.0e-10)
    assert_true(abs(sys_extra.params[q4.y]) < 1.0e-10)
    print("[PASS] GCS 3D FrameSE3 Coaxial + CoincidentPlane + ParallelAxis3D + Distance3D (residual =", rep.max_residual, ", spin dof =", rep.dof, ")")


# ============================================================================
# Part 2: AP242 Trimmed NURBS + 1-Edge Cylinder Cap + Styling + PMI Round-Trip
# ============================================================================


def test_ap242_roundtrip() raises:
    # Verify 15-significant-digit Float64 formatting & parsing first
    var test_vals = List[Float64]()
    test_vals.append(0.0)
    test_vals.append(1.0)
    test_vals.append(-123.456789012345)
    test_vals.append(3.14159265358979)
    test_vals.append(1.23456789012345e-7)
    test_vals.append(-9.87654321098765e12)
    for i in range(len(test_vals)):
        var s = format_step_f64(test_vals[i])
        var v = parse_step_f64(s)
        var scale = max(1.0, abs(test_vals[i]))
        assert_true(abs(v - test_vals[i]) / scale < 1.0e-13)

    var model = Ap242Model("Turbine'Blisk_V6")

    # Face 0: Trimmed rational bicubic NURBS face with non-unit weights + SURFACE_CURVE + PCURVE + 2-edge inner hole
    var nurbs_face = Ap242Face("blade_suction_surface", AP242_SURF_NURBS)
    var cps = List[Vec3d]()
    var wts = List[Float64]()
    for i in range(4):
        for j in range(4):
            var x = Float64(i) * 10.1234567891
            var y = Float64(j) * 8.9876543212
            var z = 2.5 * sin(Float64(i) * 0.7) * cos(Float64(j) * 0.5)
            cps.append(Vec3d(x, y, z))
            wts.append(1.0 + 0.15 * Float64((i + j) % 3))
    nurbs_face.nurbs = NurbsSurface.uniform_clamped(3, 3, 4, 4, cps, wts)
    nurbs_face.color = Ap242Color(0.184313725490196, 0.52156862745098, 0.870588235294118, True)

    # Outer 4-edge loop with SURFACE_CURVE + 2D PCURVE
    var outer_lp = Ap242Loop(is_outer=True, orientation=True)
    var p00 = cps[0]; var p10 = cps[12]; var p11 = cps[15]; var p01 = cps[3]
    var e0 = Ap242Edge.line(p00, p10); e0.pcurves.append(Ap242PCurve.line(0.0, 0.0, 1.0, 0.0))
    var e1 = Ap242Edge.line(p10, p11); e1.pcurves.append(Ap242PCurve.line(1.0, 0.0, 1.0, 1.0))
    var e2 = Ap242Edge.line(p11, p01); e2.pcurves.append(Ap242PCurve.line(1.0, 1.0, 0.0, 1.0))
    var e3 = Ap242Edge.line(p01, p00); e3.pcurves.append(Ap242PCurve.line(0.0, 1.0, 0.0, 0.0))
    outer_lp.edges.append(e0^)
    outer_lp.edges.append(e1^)
    outer_lp.edges.append(e2^)
    outer_lp.edges.append(e3^)
    nurbs_face.loops.append(outer_lp^)

    # Inner 2-edge circular hole loop on the NURBS face
    var inner_lp = Ap242Loop(is_outer=False, orientation=True)
    var hc = Vec3d(15.0, 13.0, 1.0)
    var ha = Vec3d(18.0, 13.0, 1.0)
    var hb = Vec3d(12.0, 13.0, 1.0)
    var arc1 = Ap242Edge.arc(ha, hb, hc, Vec3d(0.0, 0.0, 1.0), Vec3d(1.0, 0.0, 0.0), 3.0)
    arc1.pcurves.append(Ap242PCurve.circle(0.5, 0.5, 0.12))
    var arc2 = Ap242Edge.arc(hb, ha, hc, Vec3d(0.0, 0.0, 1.0), Vec3d(1.0, 0.0, 0.0), 3.0)
    arc2.pcurves.append(Ap242PCurve.circle(0.5, 0.5, 0.12))
    inner_lp.edges.append(arc1^)
    inner_lp.edges.append(arc2^)
    nurbs_face.loops.append(inner_lp^)
    model.faces.append(nurbs_face^)

    # Face 1: 1-edge closed circular cylinder cap (PLANE + 1-edge EDGE_LOOP with CIRCLE)
    var cap_face = Ap242Face("cyl_top_cap", AP242_SURF_PLANE)
    cap_face.origin = Vec3d(0.0, 0.0, 25.0)
    cap_face.axis = Vec3d(0.0, 0.0, 1.0)
    cap_face.ref_dir = Vec3d(1.0, 0.0, 0.0)
    cap_face.color = Ap242Color(0.92, 0.35, 0.12, True)
    var cap_lp = Ap242Loop(is_outer=True, orientation=True)
    var circ_e = Ap242Edge.closed_circle(Vec3d(0.0, 0.0, 25.0), Vec3d(0.0, 0.0, 1.0), Vec3d(1.0, 0.0, 0.0), 12.5)
    cap_lp.edges.append(circ_e^)
    cap_face.loops.append(cap_lp^)
    model.faces.append(cap_face^)

    # Face 2: Cylindrical wall with SEAM_CURVE (2 PCURVEs at u=0 and u=2*pi)
    var cyl_face = Ap242Face("cyl_barrel", AP242_SURF_CYLINDER)
    cyl_face.origin = Vec3d(0.0, 0.0, 0.0)
    cyl_face.axis = Vec3d(0.0, 0.0, 1.0)
    cyl_face.ref_dir = Vec3d(1.0, 0.0, 0.0)
    cyl_face.radius = 12.5
    var cyl_lp = Ap242Loop(is_outer=True, orientation=True)
    var seam_e = Ap242Edge.line(Vec3d(12.5, 0.0, 0.0), Vec3d(12.5, 0.0, 25.0))
    seam_e.is_seam = True
    seam_e.pcurves.append(Ap242PCurve.line(0.0, 0.0, 0.0, 25.0))
    seam_e.pcurves.append(Ap242PCurve.line(6.283185307179586, 0.0, 6.283185307179586, 25.0))
    cyl_lp.edges.append(seam_e^)
    cyl_face.loops.append(cyl_lp^)
    model.faces.append(cyl_face^)

    # Semantic PMI: DATUM_FEATURE, DIMENSIONAL_SIZE, FLATNESS_TOLERANCE, POSITION_TOLERANCE
    model.pmis.append(Ap242Pmi(AP242_PMI_DATUM, "A", "cyl_top_cap", 0.0, "A"))
    model.pmis.append(Ap242Pmi(AP242_PMI_DIMENSIONAL_SIZE, "bore_diameter", "cyl_barrel", 25.0, ""))
    model.pmis.append(Ap242Pmi(AP242_PMI_FLATNESS, "cap_flatness", "cyl_top_cap", 0.015, ""))
    model.pmis.append(Ap242Pmi(AP242_PMI_POSITION, "hole_true_pos", "blade_suction_surface", 0.05, "A"))

    var step_text = export_ap242_step(model, include_comments=True)
    # Inject an extra multi-line block comment right inside DATA to verify streaming lexer robustness
    var injected = step_text.replace(
        "DATA;\n",
        "DATA;\n/* multi-line injected comment\n   with #999 = FAKE_ENTITY(''quoted''); inside! */\n",
    )

    var lex = StepLexer(injected)
    var ents = lex.parse_all()
    assert_equal(lex.schema_name, "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF")
    assert_true(len(ents) > 40)

    var rt = import_ap242_step(injected)
    assert_equal(rt.product_name, "Turbine'Blisk_V6")
    assert_equal(rt.schema_name, "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF")
    assert_equal(len(rt.faces), 3)

    # Check NURBS face exact round-trip (< 1e-9)
    var rf0 = rt.faces[0].copy()
    assert_equal(rf0.surface_kind, AP242_SURF_NURBS)
    assert_equal(rf0.nurbs.degree_u, 3)
    assert_equal(rf0.nurbs.degree_v, 3)
    assert_equal(rf0.nurbs.num_u, 4)
    assert_equal(rf0.nurbs.num_v, 4)
    var max_cp_err = 0.0
    var max_wt_err = 0.0
    for i in range(16):
        var d = (rf0.nurbs.control_points[i] - model.faces[0].nurbs.control_points[i]).length()
        max_cp_err = max(max_cp_err, d)
        max_wt_err = max(max_wt_err, abs(rf0.nurbs.weights[i] - model.faces[0].nurbs.weights[i]))
    assert_true(max_cp_err < 1.0e-9)
    assert_true(max_wt_err < 1.0e-9)
    assert_equal(len(rf0.loops), 2)
    assert_equal(len(rf0.loops[0].edges), 4)
    assert_equal(len(rf0.loops[0].edges[0].pcurves), 1)
    assert_equal(rf0.loops[0].edges[0].pcurves[0].kind, AP242_PCURVE_LINE)
    assert_equal(len(rf0.loops[1].edges), 2)  # 2-edge inner loop!
    assert_true(rf0.color.valid)
    assert_true(abs(rf0.color.r - 0.184313725490196) < 1.0e-9)
    assert_true(abs(rf0.color.g - 0.52156862745098) < 1.0e-9)
    assert_true(abs(rf0.color.b - 0.870588235294118) < 1.0e-9)

    # Check 1-edge closed circular cylinder cap
    var rf1 = rt.faces[1].copy()
    assert_equal(rf1.surface_kind, AP242_SURF_PLANE)
    assert_equal(len(rf1.loops), 1)
    assert_equal(len(rf1.loops[0].edges), 1)
    assert_equal(rf1.loops[0].edges[0].curve_kind, AP242_CURVE_CIRCLE)
    assert_true(abs(rf1.loops[0].edges[0].radius - 12.5) < 1.0e-9)
    assert_true((rf1.loops[0].edges[0].start_pt - rf1.loops[0].edges[0].end_pt).length() < 1.0e-9)
    assert_true(rf1.color.valid)
    assert_true(abs(rf1.color.r - 0.92) < 1.0e-9)

    # Check cylinder SEAM_CURVE with 2 PCURVEs
    var rf2 = rt.faces[2].copy()
    assert_equal(rf2.surface_kind, AP242_SURF_CYLINDER)
    assert_true(abs(rf2.radius - 12.5) < 1.0e-9)
    assert_true(rf2.loops[0].edges[0].is_seam)
    assert_equal(len(rf2.loops[0].edges[0].pcurves), 2)
    assert_true(abs(rf2.loops[0].edges[0].pcurves[1].p0.u - 6.283185307179586) < 1.0e-9)

    # Check all 4 PMI entities round-tripped
    assert_equal(len(rt.pmis), 4)
    var seen_datum = False; var seen_dim = False; var seen_flat = False; var seen_pos = False
    for i in range(len(rt.pmis)):
        var p = rt.pmis[i].copy()
        if p.kind == AP242_PMI_DATUM and p.datum_label == "A":
            seen_datum = True
        elif p.kind == AP242_PMI_DIMENSIONAL_SIZE and abs(p.value - 25.0) < 1.0e-9:
            seen_dim = True
        elif p.kind == AP242_PMI_FLATNESS and abs(p.value - 0.015) < 1.0e-9:
            seen_flat = True
        elif p.kind == AP242_PMI_POSITION and abs(p.value - 0.05) < 1.0e-9 and p.datum_label == "A":
            seen_pos = True
    assert_true(seen_datum and seen_dim and seen_flat and seen_pos)
    print("[PASS] AP242 Round-Trip: Rational NURBS + 1-Edge Cap + Seam + RGB + 4 PMI (max_err =", max_cp_err, ")")


def test_ap242_closed_shell_analytic_surfaces() raises:
    """Tests CLOSED_SHELL + MANIFOLD_SOLID_BREP + CONICAL/SPHERICAL/TOROIDAL_SURFACE + STYLED_ITEM + PMI."""
    var model = Ap242Model("NozzleClosedSolid")
    model.is_closed_shell = True

    # Face 0: CONICAL_SURFACE
    var f_cone = Ap242Face("nozzle_cone", AP242_SURF_CONE)
    f_cone.origin = Vec3d(0.0, 0.0, 0.0)
    f_cone.axis = Vec3d(0.0, 0.0, 1.0)
    f_cone.ref_dir = Vec3d(1.0, 0.0, 0.0)
    f_cone.radius = 5.0
    f_cone.semi_angle = 0.2617993877991494  # 15 deg
    f_cone.color = Ap242Color(0.25, 0.65, 0.85, True)
    var lp_cone = Ap242Loop(is_outer=True, orientation=True)
    lp_cone.edges.append(
        Ap242Edge.closed_circle(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), Vec3d(1.0, 0.0, 0.0), 5.0)
    )
    f_cone.loops.append(lp_cone^)
    model.faces.append(f_cone^)

    # Face 1: SPHERICAL_SURFACE
    var f_sph = Ap242Face("dome_sphere", AP242_SURF_SPHERE)
    f_sph.origin = Vec3d(0.0, 0.0, 10.0)
    f_sph.axis = Vec3d(0.0, 0.0, 1.0)
    f_sph.ref_dir = Vec3d(1.0, 0.0, 0.0)
    f_sph.radius = 4.25
    f_sph.color = Ap242Color(0.85, 0.45, 0.15, True)
    var lp_sph = Ap242Loop(is_outer=True, orientation=True)
    lp_sph.edges.append(
        Ap242Edge.closed_circle(Vec3d(0.0, 0.0, 10.0), Vec3d(0.0, 0.0, 1.0), Vec3d(1.0, 0.0, 0.0), 4.25)
    )
    f_sph.loops.append(lp_sph^)
    model.faces.append(f_sph^)

    # Face 2: TOROIDAL_SURFACE
    var f_tor = Ap242Face("fillet_torus", AP242_SURF_TORUS)
    f_tor.origin = Vec3d(1.0, -2.0, 3.0)
    f_tor.axis = Vec3d(0.0, 0.0, 1.0)
    f_tor.ref_dir = Vec3d(1.0, 0.0, 0.0)
    f_tor.radius = 6.5
    f_tor.minor_radius = 1.25
    var lp_tor = Ap242Loop(is_outer=True, orientation=True)
    lp_tor.edges.append(
        Ap242Edge.closed_circle(Vec3d(1.0, -2.0, 3.0), Vec3d(0.0, 0.0, 1.0), Vec3d(1.0, 0.0, 0.0), 7.75)
    )
    f_tor.loops.append(lp_tor^)
    model.faces.append(f_tor^)

    model.pmis.append(Ap242Pmi(AP242_PMI_DATUM, "A", "nozzle_cone", 0.0, "A"))
    model.pmis.append(Ap242Pmi(AP242_PMI_DIMENSIONAL_SIZE, "cone_base_dia", "nozzle_cone", 10.0, ""))

    var step_text = export_ap242_step(model, include_comments=True)
    assert_true("CLOSED_SHELL(" in step_text, "Closed model must emit CLOSED_SHELL")
    assert_true("MANIFOLD_SOLID_BREP(" in step_text, "Closed model must emit MANIFOLD_SOLID_BREP")
    assert_true("CONICAL_SURFACE(" in step_text, "Must emit CONICAL_SURFACE")
    assert_true("SPHERICAL_SURFACE(" in step_text, "Must emit SPHERICAL_SURFACE")
    assert_true("TOROIDAL_SURFACE(" in step_text, "Must emit TOROIDAL_SURFACE")
    assert_true("STYLED_ITEM(" in step_text, "Must emit STYLED_ITEM alongside CLOSED_SHELL")

    var rt = import_ap242_step(step_text)
    assert_true(rt.is_closed_shell, "Imported CLOSED_SHELL model must set is_closed_shell == True")
    assert_equal(len(rt.faces), 3)

    # Verify CONICAL_SURFACE exact round-trip
    assert_equal(rt.faces[0].surface_kind, AP242_SURF_CONE)
    assert_true(abs(rt.faces[0].radius - 5.0) < 1.0e-12)
    assert_true(abs(rt.faces[0].semi_angle - 0.2617993877991494) < 1.0e-12)
    assert_true(rt.faces[0].color.valid and abs(rt.faces[0].color.r - 0.25) < 1.0e-12)

    # Verify SPHERICAL_SURFACE exact round-trip
    assert_equal(rt.faces[1].surface_kind, AP242_SURF_SPHERE)
    assert_true(abs(rt.faces[1].radius - 4.25) < 1.0e-12)
    assert_true((rt.faces[1].origin - Vec3d(0.0, 0.0, 10.0)).length() < 1.0e-12)

    # Verify TOROIDAL_SURFACE exact round-trip
    assert_equal(rt.faces[2].surface_kind, AP242_SURF_TORUS)
    assert_true(abs(rt.faces[2].radius - 6.5) < 1.0e-12)
    assert_true(abs(rt.faces[2].minor_radius - 1.25) < 1.0e-12)
    assert_true((rt.faces[2].origin - Vec3d(1.0, -2.0, 3.0)).length() < 1.0e-12)
    assert_equal(len(rt.pmis), 2)

    print("[PASS] AP242 CLOSED_SHELL + MANIFOLD_SOLID_BREP + CONICAL/SPHERICAL/TOROIDAL_SURFACE + PMI")


def test_ap242_trimmed_brep_solid_lossless_roundtrip() raises:
    """Full TrimmedBRepSolid -> trimmed_brep_to_ap242 -> export_ap242_step -> import_ap242_step -> ap242_to_trimmed_brep round-trip."""
    # Case 1: Analytic Sphere (SPHERICAL_SURFACE + degenerate poles)
    var sph = make_trimmed_sphere(Vec3d(1.0, -0.5, 2.0), 1.5)
    var sph_mesh_orig = tessellate_trimmed_brep_watertight(sph, 0.03)
    assert_true(sph_mesh_orig.is_watertight)

    var sph_ap = trimmed_brep_to_ap242(sph, "AnalyticSphere")
    assert_true(sph_ap.is_closed_shell)
    var sph_step = export_ap242_step(sph_ap, include_comments=False)
    assert_true("CLOSED_SHELL(" in sph_step)
    assert_true("MANIFOLD_SOLID_BREP(" in sph_step)
    assert_true("SPHERICAL_SURFACE(" in sph_step)

    var sph_rt_ap = import_ap242_step(sph_step)
    assert_true(sph_rt_ap.is_closed_shell)
    assert_equal(len(sph_rt_ap.faces), len(sph.faces))
    var sph_rt = ap242_to_trimmed_brep(sph_rt_ap)
    var sph_mesh_rt = tessellate_trimmed_brep_watertight(sph_rt, 0.03)
    assert_true(sph_mesh_rt.is_watertight, "Round-tripped sphere must tessellate watertight")
    assert_equal(sph_mesh_rt.open_edges, 0)
    assert_equal(sph_mesh_rt.non_manifold_edges, 0)
    assert_true(
        abs(sph_mesh_rt.volume - sph_mesh_orig.volume) < 1.0e-6,
        "Round-tripped sphere volume must match original to < 1e-6",
    )

    # Case 2: Curved Boolean Box minus Cylinder (PLANE + CYLINDRICAL_SURFACE + inner hole UV loops!)
    var box = make_trimmed_box(Vec3d(-2.0, -1.5, 0.0), Vec3d(2.0, 1.5, 2.0))
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -0.5), Vec3d(0.0, 0.0, 1.0), 0.75, 3.0)
    var bool_res = brep_boolean_curved(box, cyl, BOOL_SUBTRACT)
    var drilled = bool_res[0].copy()
    var drilled_mesh_orig = tessellate_trimmed_brep_watertight(drilled, 0.02)
    assert_true(drilled_mesh_orig.is_watertight)

    var drilled_ap = trimmed_brep_to_ap242(drilled, "DrilledBlockAP242")
    assert_true(drilled_ap.is_closed_shell)
    var drilled_step = export_ap242_step(drilled_ap, include_comments=True)
    assert_true("CLOSED_SHELL(" in drilled_step)
    assert_true("MANIFOLD_SOLID_BREP(" in drilled_step)
    assert_true("CYLINDRICAL_SURFACE(" in drilled_step)
    assert_true("FACE_BOUND(" in drilled_step, "Inner circular bore hole loops must emit FACE_BOUND")

    var drilled_rt_ap = import_ap242_step(drilled_step)
    assert_true(drilled_rt_ap.is_closed_shell)
    assert_equal(len(drilled_rt_ap.faces), len(drilled.faces))
    var drilled_rt = ap242_to_trimmed_brep(drilled_rt_ap)
    var drilled_mesh_rt = tessellate_trimmed_brep_watertight(drilled_rt, 0.02)
    assert_true(drilled_mesh_rt.is_watertight, "Round-tripped drilled curved-boolean block must tessellate watertight")
    assert_equal(drilled_mesh_rt.open_edges, 0)
    assert_equal(drilled_mesh_rt.non_manifold_edges, 0)
    assert_true(
        abs(drilled_mesh_rt.volume - drilled_mesh_orig.volume) < 1.0e-5,
        "Round-tripped drilled block volume must match original",
    )

    print(
        "[PASS] AP242 TrimmedBRepSolid Lossless Round-Trip: "
        + "sphere_vol="
        + String(sph_mesh_rt.volume)
        + " (err="
        + String(abs(sph_mesh_rt.volume - sph_mesh_orig.volume))
        + "), drilled_vol="
        + String(drilled_mesh_rt.volume)
        + " (err="
        + String(abs(drilled_mesh_rt.volume - drilled_mesh_orig.volume))
        + "), open_edges=0"
    )


# ============================================================================
# Part 3: MAX 26.8 GPU CAD Kernels (GB10 GPU = True + 0 CPU<->GPU Mismatches)
# ============================================================================


def test_gpu_kernel1_nurbs_eval() raises:
    """Kernel 1: Rational cubic B-spline surface D0 + normal + curvature across 8 patches x 16x16."""
    var n_patches = 8
    var grid_k = 16
    var patches = List[Float32]()
    for p in range(n_patches):
        # Patch 0: exact saddle z = x^2 - y^2 on [-1, 1]^2 (Bernstein control net)
        # x(u) = 2u - 1, y(v) = 2v - 1 => x^2 = 1 - 4u + 4u^2 => cubic Bernstein coeffs [1, -1/3, -1/3, 1]
        var q_vals = Array[Float32, 4](fill=Float32(0.0))
        q_vals[0] = Float32(1.0)
        q_vals[1] = Float32(-1.0) / Float32(3.0)
        q_vals[2] = Float32(-1.0) / Float32(3.0)
        q_vals[3] = Float32(1.0)
        for i in range(4):
            var u = Float32(i) / Float32(3.0)
            var x = Float32(2.0) * u - Float32(1.0)
            for j in range(4):
                var v = Float32(j) / Float32(3.0)
                var y = Float32(2.0) * v - Float32(1.0)
                var z: Float32
                var w: Float32
                if p == 0:
                    z = q_vals[i] - q_vals[j]  # exact z(x, y) = x^2 - y^2!
                    w = Float32(1.0)
                else:
                    z = Float32(0.4) * sin(Float32(p) + x) * cos(y)
                    w = Float32(1.0) + Float32(0.2) * Float32((i + j + p) % 3)
                patches.append(x + Float32(p) * Float32(3.0))
                patches.append(y)
                patches.append(z)
                patches.append(w)

    var gpu_res = eval_nurbs_grid_gpu(patches, n_patches, grid_k, force_cpu=False)
    var cpu_res = eval_nurbs_grid_gpu(patches, n_patches, grid_k, force_cpu=True)
    assert_true(gpu_res[0])
    assert_equal(len(gpu_res[1]), len(cpu_res[1]))

    var max_diff: Float32 = 0.0
    var mismatches = 0
    for i in range(len(gpu_res[1])):
        var d = abs(gpu_res[1][i] - cpu_res[1][i])
        if d > max_diff:
            max_diff = d
        if d > Float32(1.0e-5):
            mismatches += 1
    assert_equal(mismatches, 0)

    # Check exact Gaussian curvature K=-4 and Mean curvature H=0 at center of saddle patch (grid_k=17 would hit 0.5 exactly; check symmetric mean around center)
    # Also evaluate patch 0 at grid_k=3 so (iu=1, iv=1) is exact (u=0.5, v=0.5) => (x=0, y=0)!
    var p0_only = List[Float32]()
    for i in range(64):
        p0_only.append(patches[i])
    var c3 = eval_nurbs_grid_gpu(p0_only, 1, 3, force_cpu=False)
    assert_true(c3[0])
    var mid_off = (1 * 3 + 1) * 8
    var k_mid = c3[1][mid_off + 6]
    var h_mid = c3[1][mid_off + 7]
    assert_true(abs(k_mid - Float32(-4.0)) < Float32(1.0e-4))
    assert_true(abs(h_mid) < Float32(1.0e-4))
    print("[PASS] GPU Kernel 1 (NURBS D0+N+K+H): GPU=True, 0 mismatches, max_diff =", max_diff, ", saddle K =", k_mid, ", H =", h_mid)


def test_gpu_kernel2_lbvh_morton_pairs() raises:
    """Kernel 2: 30-bit Morton LBVH AABB broadphase on 256 sub-patches vs CPU & brute-force."""
    var n_boxes = 256
    var aabbs = List[Float32]()
    for i in range(n_boxes):
        var gx = Float32(i % 8) * Float32(1.0)
        var gy = Float32((i // 8) % 8) * Float32(1.0)
        var gz = Float32(i // 64) * Float32(1.0)
        # Half-extent 0.62 causes overlap with immediate grid neighbors while remaining sparse
        var h = Float32(0.62)
        aabbs.append(gx - h); aabbs.append(gy - h); aabbs.append(gz - h)
        aabbs.append(gx + h); aabbs.append(gy + h); aabbs.append(gz + h)

    var gpu_res = broadphase_aabb_pairs_gpu(aabbs, n_boxes, 64, force_cpu=False)
    var cpu_res = broadphase_aabb_pairs_gpu(aabbs, n_boxes, 64, force_cpu=True)
    assert_true(gpu_res[0])

    # Verify exact Morton code parity
    var morton_mismatches = 0
    for i in range(n_boxes):
        if gpu_res[1][i] != cpu_res[1][i]:
            morton_mismatches += 1
    assert_equal(morton_mismatches, 0)

    # Verify exact pair list parity GPU vs CPU
    assert_equal(len(gpu_res[2]), len(cpu_res[2]))
    var pair_mismatches = 0
    for i in range(len(gpu_res[2])):
        if gpu_res[2][i] != cpu_res[2][i]:
            pair_mismatches += 1
    assert_equal(pair_mismatches, 0)

    # Verify against O(N^2) brute-force exact ground truth
    var bf_pairs = List[Int32]()
    for i in range(n_boxes):
        var io = i * 6
        for j in range(i + 1, n_boxes):
            var jo = j * 6
            if (
                aabbs[io + 0] <= aabbs[jo + 3] and aabbs[io + 3] >= aabbs[jo + 0]
                and aabbs[io + 1] <= aabbs[jo + 4] and aabbs[io + 4] >= aabbs[jo + 1]
                and aabbs[io + 2] <= aabbs[jo + 5] and aabbs[io + 5] >= aabbs[jo + 2]
            ):
                bf_pairs.append(Int32(i))
                bf_pairs.append(Int32(j))
    assert_equal(len(gpu_res[2]), len(bf_pairs))
    for i in range(len(bf_pairs)):
        assert_equal(gpu_res[2][i], bf_pairs[i])
    print("[PASS] GPU Kernel 2 (30-bit Morton LBVH): GPU=True, 0 mismatches,", len(bf_pairs) // 2, "exact overlap pairs")


def test_gpu_kernel3_rolling_ball_fillet() raises:
    """Kernel 3: Batched Rolling-Ball Fillet Solver (Plane-Plane & Plane-Cylinder variable-R)."""
    var chains = List[Float32]()
    var n_chains = 16
    for i in range(8):
        # 8 Plane-Plane variable-R chains with varying dihedral angles & bulges
        var ang = Float32(0.3) + Float32(i) * Float32(0.15)
        pack_rolling_ball_plane_plane(
            chains,
            Float32(0.0), Float32(0.0), Float32(0.0),
            Float32(0.0), Float32(0.0), Float32(1.0),
            Float32(0.0), Float32(0.0), Float32(0.0),
            sin(ang), Float32(0.0), cos(ang),
            Float32(1.5), Float32(3.5), Float32(0.5) * Float32(i % 3),
            Float32(0.0), Float32(20.0),
        )
    for i in range(8):
        # 8 Plane-Cylinder variable-R chains (exterior & interior fillets, orthogonal & oblique planes)
        var tilt = Float32(0.0) if i < 4 else Float32(0.2)
        var sgn = Float32(1.0) if (i % 2 == 0) else Float32(-1.0)
        pack_rolling_ball_plane_cylinder(
            chains,
            Float32(0.0), Float32(0.0), Float32(0.0),
            sin(tilt), Float32(0.0), cos(tilt),
            Float32(0.0), Float32(0.0), Float32(0.0),
            Float32(0.0), Float32(0.0), Float32(1.0),
            Float32(1.0), Float32(2.5), Float32(0.3),
            Float32(0.0), Float32(6.2831853),
            Float32(10.0), sgn,
        )

    var gpu_res = march_rolling_ball_gpu(chains, n_chains, force_cpu=False)
    var cpu_res = march_rolling_ball_gpu(chains, n_chains, force_cpu=True)
    assert_true(gpu_res[0])
    assert_equal(len(gpu_res[1]), len(cpu_res[1]))

    var max_diff: Float32 = 0.0
    var mismatches = 0
    for i in range(len(gpu_res[1])):
        var d = abs(gpu_res[1][i] - cpu_res[1][i])
        if d > max_diff:
            max_diff = d
        if d > Float32(1.0e-5):
            mismatches += 1
    assert_equal(mismatches, 0)

    # Geometric contact invariant check on all 16 x 64 = 1024 stations
    for ch in range(n_chains):
        for st in range(ROLLING_BALL_STATIONS):
            var o = (ch * ROLLING_BALL_STATIONS + st) * ROLLING_BALL_OUT_STRIDE
            var cx = gpu_res[1][o + 0]; var cy = gpu_res[1][o + 1]; var cz = gpu_res[1][o + 2]
            var q1x = gpu_res[1][o + 3]; var q1y = gpu_res[1][o + 4]; var q1z = gpu_res[1][o + 5]
            var q2x = gpu_res[1][o + 6]; var q2y = gpu_res[1][o + 7]; var q2z = gpu_res[1][o + 8]
            var r = gpu_res[1][o + 9]
            var d1 = sqrt((cx - q1x) ** 2 + (cy - q1y) ** 2 + (cz - q1z) ** 2)
            var d2 = sqrt((cx - q2x) ** 2 + (cy - q2y) ** 2 + (cz - q2z) ** 2)
            assert_true(abs(d1 - r) < Float32(1.0e-4))
            assert_true(abs(d2 - r) < Float32(1.0e-4))
            if ch >= 8:
                # Cylinder contact Q2 must lie strictly on cylinder radius 10.0!
                var cyl_dist = sqrt(q2x * q2x + q2y * q2y)
                assert_true(abs(cyl_dist - Float32(10.0)) < Float32(1.0e-4))
    print("[PASS] GPU Kernel 3 (Rolling-Ball Fillet 16x64): GPU=True, 0 mismatches, max_diff =", max_diff)


def test_gpu_kernel4_orient3d_exact() raises:
    """Kernel 4: Float64 Shewchuk exact orient3d across 512 near-coplanar / large-offset tetrahedra."""
    var n_tets = 512
    var tets = List[Float64]()
    var expected_signs = List[Int32]()

    for i in range(n_tets):
        var mode = i % 4
        var off_x = 1.0e5 + Float64(i) * 13.0
        var off_y = -2.0e5 + Float64(i) * 7.0
        var off_z = 3.0e5 - Float64(i) * 11.0
        var ax = off_x + 1.0; var ay = off_y; var az = off_z
        var bx = off_x; var by = off_y + 1.0; var bz = off_z
        var cx = off_x + 1.0; var cy = off_y + 1.0; var cz = off_z
        var dx = off_x; var dy = off_y; var dz = off_z

        if mode == 0:
            # Strictly coplanar! (a-d)=(1,0,0), (b-d)=(0,1,0), (c-d)=(1,1,0) -> exact 0
            expected_signs.append(Int32(0))
        elif mode == 1:
            # Exact binary-representable perturbation +2^-30 above plane at ~3e5 offset -> exact +1
            # det([[1,0,0],[0,1,0],[1,1,+eps]]) = +eps > 0
            cz += 9.313225746154785e-10
            expected_signs.append(Int32(1))
        elif mode == 2:
            # Exact binary-representable perturbation -2^-30 below plane at ~3e5 offset -> exact -1
            cz -= 9.313225746154785e-10
            expected_signs.append(Int32(-1))
        else:
            # Near-collinear twisted plane with exact det = -2^-48 (~ -3.55e-15, below naive F64 noise!)
            var s20 = 9.5367431640625e-07      # 2^-20 (exact in Float64)
            var s28 = 3.725290298461914e-09    # 2^-28 (exact in Float64)
            ax = off_x + 1.0; ay = off_y + s20; az = off_z
            bx = off_x + 2.0; by = off_y + 2.0 * s20; bz = off_z + s20
            cx = off_x + 3.0; cy = off_y + 3.0 * s20 + s28; cz = off_z + 2.0 * s20
            expected_signs.append(Int32(-1))

        tets.append(ax); tets.append(ay); tets.append(az)
        tets.append(bx); tets.append(by); tets.append(bz)
        tets.append(cx); tets.append(cy); tets.append(cz)
        tets.append(dx); tets.append(dy); tets.append(dz)

    var gpu_res = orient3d_exact_batch_gpu(tets, n_tets, force_cpu=False)
    var cpu_res = orient3d_exact_batch_gpu(tets, n_tets, force_cpu=True)
    assert_true(gpu_res[0])

    var cpu_gpu_mismatches = 0
    var truth_mismatches = 0
    for i in range(n_tets):
        if gpu_res[1][i] != cpu_res[1][i]:
            cpu_gpu_mismatches += 1
        if gpu_res[1][i] != expected_signs[i]:
            truth_mismatches += 1
    assert_equal(cpu_gpu_mismatches, 0)
    assert_equal(truth_mismatches, 0)
    print("[PASS] GPU Kernel 4 (Float64 Shewchuk orient3d_exact): GPU=True, 0 CPU<->GPU mismatches, 512/512 exact")


def main() raises:
    print("=== Flint v6: GCS Solver + STEP AP242 + MAX 26.8 GPU CAD Verification ===")
    test_gcs_sketch1_right_triangle()
    test_gcs_sketch2_tangent_slot()
    test_gcs_sketch3_concentric_pulley()
    test_gcs_sketch4_qr_dof_and_drag_projection()
    test_gcs_3d_assembly_frame_se3_mates()
    test_ap242_roundtrip()
    test_ap242_closed_shell_analytic_surfaces()
    test_ap242_trimmed_brep_solid_lossless_roundtrip()
    test_gpu_kernel1_nurbs_eval()
    test_gpu_kernel2_lbvh_morton_pairs()
    test_gpu_kernel3_rolling_ball_fillet()
    test_gpu_kernel4_orient3d_exact()
    print("=== ALL 12 TESTS PASSED WITH ZERO ERRORS ===")
