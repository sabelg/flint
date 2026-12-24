"""Verification suite for Class-A Rolling-Ball Fillets, Gregory Vertex Blends & Exact Thick Shelling."""

from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin, sqrt
from std.testing import assert_equal, assert_true

from flint.core.math import Vec2, Vec3
from flint.procedural.brep import (
    BRepSolid,
    Vec3d,
    Wire2D,
    brep_box,
    brep_extrude,
    wire_rect,
)
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.fillet_rolling_ball import (
    FilletSurface,
    RadiusLaw,
    SpineCurve,
    build_fillet_g1_nurbs,
    build_fillet_g2_nurbs,
    march_rolling_ball_fillet,
    measure_continuity_g0_g1_g2,
    nurbs_eval_d2,
)
from flint.procedural.gregory_blend import (
    CharrotGregoryPatch,
    GP_P11_U,
    GP_P11_V,
    GP_P12_U,
    GP_P12_V,
    GP_P21_U,
    GP_P21_V,
    GP_P22_U,
    GP_P22_V,
    Vec2d,
    brep_shell_thick,
    build_gregory_g1_patch,
    measure_gregory_boundary_g1_deg,
    solve_spherical_three_corner,
)

comptime _PI: Float64 = 3.14159265358979323846
comptime _TAU: Float64 = 6.28318530717958647692


def test_rolling_ball_plane_plane_convex_and_concave() raises:
    """Tests constant & S-curve variable-radius rolling-ball fillets on Plane-Plane (convex + concave)."""
    var s1 = FilletSurface.plane(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 1.0, 0.0))
    var s2 = FilletSurface.plane(Vec3d(0.0, 0.0, 0.0), Vec3d(1.0, 0.0, 0.0))
    var spine = SpineCurve.line(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 4.0))

    # 1. Convex constant-radius Plane-Plane (sigma = -1)
    var law_const = RadiusLaw.constant(0.35)
    var rb_conv = march_rolling_ball_fillet(s1, s2, spine, law_const, -1.0, -1.0, 33)
    assert_true(rb_conv.converged)
    assert_true(rb_conv.max_contact_residual < 1.0e-10)
    assert_true(rb_conv.max_tilt_residual < 1.0e-10)
    assert_true(not rb_conv.has_self_intersection)
    assert_true(not rb_conv.has_retrograde_rail)

    var g1_conv = build_fillet_g1_nurbs(rb_conv)
    assert_true(g1_conv.is_valid())
    var rep_g1 = measure_continuity_g0_g1_g2(g1_conv, s1, s2, rb_conv, 41)
    assert_true(rep_g1.max_g0_gap < 1.0e-9)
    assert_true(rep_g1.max_g1_angle_deg < 0.01)

    var g2_conv = build_fillet_g2_nurbs(rb_conv)
    assert_true(g2_conv.is_valid())
    var rep_g2 = measure_continuity_g0_g1_g2(g2_conv, s1, s2, rb_conv, 41)
    assert_true(rep_g2.max_g0_gap < 1.0e-9)
    assert_true(rep_g2.max_g1_angle_deg < 0.01)
    assert_true(rep_g2.max_g2_rel_pct < 0.1)

    # 2. Concave variable S-curve Hermite Plane-Plane (sigma = +1, R: 0.2 -> 0.5)
    var law_scurve = RadiusLaw.scurve_hermite(0.2, 0.5)
    var rb_conc = march_rolling_ball_fillet(s1, s2, spine, law_scurve, 1.0, 1.0, 33)
    assert_true(rb_conc.converged)
    assert_true(rb_conc.max_contact_residual < 1.0e-10)
    assert_true(rb_conc.max_tilt_residual < 1.0e-10)
    assert_true(not rb_conc.has_retrograde_rail)

    # Check S-curve radius endpoints and midpoint
    assert_true(abs(rb_conc.stations[0].radius - 0.2) < 1.0e-12)
    assert_true(abs(rb_conc.stations[16].radius - 0.35) < 1.0e-12)
    assert_true(abs(rb_conc.stations[32].radius - 0.5) < 1.0e-12)
    assert_true(abs(rb_conc.stations[0].dr_dt) < 1.0e-12)
    assert_true(abs(rb_conc.stations[32].dr_dt) < 1.0e-12)

    var g1_conc = build_fillet_g1_nurbs(rb_conc)
    var rep_g1_c = measure_continuity_g0_g1_g2(g1_conc, s1, s2, rb_conc, 41)
    assert_true(rep_g1_c.max_g0_gap < 1.0e-9)
    assert_true(rep_g1_c.max_g1_angle_deg < 0.01)

    var g2_conc = build_fillet_g2_nurbs(rb_conc)
    var rep_g2_c = measure_continuity_g0_g1_g2(g2_conc, s1, s2, rb_conc, 41)
    assert_true(rep_g2_c.max_g0_gap < 1.0e-9)
    assert_true(rep_g2_c.max_g1_angle_deg < 0.01)
    assert_true(rep_g2_c.max_g2_rel_pct < 0.1)

    # 3. Verify chord-width law & linear law & self-intersection guard
    var law_chord = RadiusLaw.from_chord_width(0.5)
    var rc = law_chord.eval_with_angle(0.5, _PI * 0.5, 0.0)[0]
    assert_true(abs(rc - 0.5 / sqrt(2.0)) < 1.0e-12)
    var law_lin = RadiusLaw.linear(0.1, 0.3)
    var rl = law_lin.eval(0.5)
    assert_true(abs(rl[0] - 0.2) < 1.0e-12 and abs(rl[1] - 0.2) < 1.0e-12)

    print(
        "[PASS] Plane-Plane convex & concave S-curve fillets | G0=",
        rep_g2_c.max_g0_gap,
        " G1_deg=",
        rep_g2_c.max_g1_angle_deg,
        " G2_%=",
        rep_g2_c.max_g2_rel_pct,
    )


def test_rolling_ball_plane_cylinder_and_sphere_curved_spine() raises:
    """Tests constant & S-curve rolling-ball fillets on Plane-Cylinder and Sphere-Plane curved spines."""
    # Plane z=0 (+Z normal) meeting vertical Cylinder (axis +Z, R_cyl = 2.0, outward normal)
    var plane_z0 = FilletSurface.plane(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0))
    var cyl = FilletSurface.cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 2.0, True)
    var spine_arc = SpineCurve.circle_arc(
        Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 2.0, 0.0, _PI * 0.5
    )

    # Constant radius concave fillet around cylinder boss base (sigma = +1)
    var rb_cyl = march_rolling_ball_fillet(
        plane_z0, cyl, spine_arc, RadiusLaw.constant(0.3), 1.0, 1.0, 49
    )
    assert_true(rb_cyl.converged)
    assert_true(rb_cyl.max_contact_residual < 1.0e-10)
    assert_true(not rb_cyl.has_self_intersection)
    assert_true(not rb_cyl.has_retrograde_rail)
    assert_true(abs(rb_cyl.max_self_intersection_ratio - 0.3 / 2.0) < 1.0e-10)

    var g1_cyl = build_fillet_g1_nurbs(rb_cyl)
    var rep_g1_cyl = measure_continuity_g0_g1_g2(g1_cyl, plane_z0, cyl, rb_cyl, 51)
    assert_true(rep_g1_cyl.max_g0_gap < 1.0e-9)
    assert_true(rep_g1_cyl.max_g1_angle_deg < 0.01)

    var g2_cyl = build_fillet_g2_nurbs(rb_cyl)
    var rep_g2_cyl = measure_continuity_g0_g1_g2(g2_cyl, plane_z0, cyl, rb_cyl, 51)
    assert_true(rep_g2_cyl.max_g0_gap < 1.0e-9)
    assert_true(rep_g2_cyl.max_g1_angle_deg < 0.01)
    assert_true(rep_g2_cyl.max_g2_rel_pct < 0.1)

    # Variable S-curve radius on Plane-Cylinder curved spine!
    var rb_cyl_var = march_rolling_ball_fillet(
        plane_z0, cyl, spine_arc, RadiusLaw.scurve_hermite(0.2, 0.45), 1.0, 1.0, 49
    )
    assert_true(rb_cyl_var.converged)
    assert_true(rb_cyl_var.max_contact_residual < 1.0e-10)
    assert_true(rb_cyl_var.max_tilt_residual < 1.0e-10)
    assert_true(not rb_cyl_var.has_retrograde_rail)

    var g2_cyl_var = build_fillet_g2_nurbs(rb_cyl_var)
    var rep_g2_var = measure_continuity_g0_g1_g2(g2_cyl_var, plane_z0, cyl, rb_cyl_var, 51)
    assert_true(rep_g2_var.max_g0_gap < 1.0e-9)
    assert_true(rep_g2_var.max_g1_angle_deg < 0.01)
    assert_true(rep_g2_var.max_g2_rel_pct < 0.1)

    # Sphere-Plane curved spine where Sphere has NONZERO normal curvature kappa_n2 = -1/R_sph = -0.5!
    var sph = FilletSurface.sphere(Vec3d(0.0, 0.0, 0.0), 2.0, True)
    var rb_sph = march_rolling_ball_fillet(
        plane_z0, sph, spine_arc, RadiusLaw.constant(0.25), 1.0, 1.0, 49
    )
    assert_true(rb_sph.converged)
    assert_true(rb_sph.max_contact_residual < 1.0e-10)
    # Confirm sphere normal curvature is genuinely nonzero (-0.5)
    assert_true(abs(rb_sph.stations[24].kappa_n2 - (-0.5)) < 1.0e-10)

    var g2_sph = build_fillet_g2_nurbs(rb_sph)
    var rep_g2_sph = measure_continuity_g0_g1_g2(g2_sph, plane_z0, sph, rb_sph, 51)
    assert_true(rep_g2_sph.max_g0_gap < 1.0e-9)
    assert_true(rep_g2_sph.max_g1_angle_deg < 0.01)
    assert_true(rep_g2_sph.max_g2_rel_pct < 0.1)

    # Confirm spine curvature self-intersection guard triggers when R >= R_spine
    var rb_self = march_rolling_ball_fillet(
        plane_z0, cyl, spine_arc, RadiusLaw.constant(2.5), 1.0, 1.0, 9
    )
    assert_true(rb_self.has_self_intersection)

    print(
        "[PASS] Plane-Cylinder & Sphere-Plane curved-spine fillets | cyl G2_%=",
        rep_g2_cyl.max_g2_rel_pct,
        " sph(kappa=-0.5) G2_%=",
        rep_g2_sph.max_g2_rel_pct,
    )


def test_bilinear_and_bicubic_surfaces() raises:
    """Verifies exact eval_d2 & normal curvature on Bilinear and Bicubic Bezier patches plus rolling-ball fillet."""
    # Bilinear hyperbolic paraboloid z = 0.2 * u * v
    var bl = FilletSurface.bilinear(
        Vec3d(0.0, 0.0, 0.0),
        Vec3d(1.0, 0.0, 0.0),
        Vec3d(0.0, 1.0, 0.0),
        Vec3d(1.0, 1.0, 0.2),
    )
    var ev_bl = bl.eval_d2(0.5, 0.5)
    assert_true(abs(ev_bl.pos.z - 0.05) < 1.0e-12)
    assert_true(abs(ev_bl.suv.z - 0.2) < 1.0e-12)
    assert_true(ev_bl.k_gauss < 0.0)  # Saddle surface has negative Gaussian curvature

    # Curved bicubic patch z(x, y) = -0.15 * x^2 meeting plane x = 0 along line (0, y, 0)
    var ctrl = Array[Vec3d, 16](fill=Vec3d(0.0, 0.0, 0.0))
    for i in range(4):
        var u = Float64(i) / 3.0
        for j in range(4):
            var v = Float64(j) / 3.0
            # Exact degree-3 representation of -0.15 * x^2 over x in [0, 2]:
            # Bernstein coefficients of x^2 on [0, 1] are [0, 0, 1/3, 1]; scaled by 4 for x = 2*u -> [0, 0, 4/3, 4]
            var b_quad = 0.0
            if i == 2:
                b_quad = 4.0 / 3.0
            elif i == 3:
                b_quad = 4.0
            ctrl[i * 4 + j] = Vec3d(2.0 * u, 2.0 * v, -0.15 * b_quad)
    var bc = FilletSurface.bicubic(ctrl)
    var ev_bc = bc.eval_d2(0.0, 0.5)
    # At x = 0: z = 0, dz/dx = 0, d^2z/dx^2 = -0.30 => kappa_n along +X is -0.30!
    assert_true(abs(ev_bc.normal_curvature(Vec3d(1.0, 0.0, 0.0)) - (-0.30)) < 1.0e-10)

    # Concave G2 rolling-ball fillet between vertical plane x=0 (+X normal) and curved bicubic patch (+Z normal)
    var wall_x0 = FilletSurface.plane(Vec3d(0.0, 0.0, 0.0), Vec3d(1.0, 0.0, 0.0))
    var spine_y = SpineCurve.line(Vec3d(0.0, 0.2, 0.0), Vec3d(0.0, 1.8, 0.0))
    var rb_bc = march_rolling_ball_fillet(
        wall_x0, bc, spine_y, RadiusLaw.constant(0.25), 1.0, 1.0, 25
    )
    assert_true(rb_bc.converged)
    assert_true(rb_bc.max_contact_residual < 1.0e-10)
    var g2_bc = build_fillet_g2_nurbs(rb_bc)
    var rep_bc = measure_continuity_g0_g1_g2(g2_bc, wall_x0, bc, rb_bc, 31)
    assert_true(rep_bc.max_g0_gap < 1.0e-9)
    assert_true(rep_bc.max_g1_angle_deg < 0.01)
    assert_true(rep_bc.max_g2_rel_pct < 0.1)
    print(
        "[PASS] Bilinear & Bicubic patch eval_d2 + G2 fillet | G2_%=",
        rep_bc.max_g2_rel_pct,
    )


def test_spherical_three_corner() raises:
    """Tests 3-way equal-radius spherical octant corner solver & NURBS conversion."""
    var corner = solve_spherical_three_corner(
        Vec3d(1.0, 0.0, 0.0),
        Vec3d(1.0, 0.0, 0.0),
        Vec3d(0.0, 1.0, 0.0),
        Vec3d(0.0, 1.0, 0.0),
        Vec3d(0.0, 0.0, 1.0),
        Vec3d(0.0, 0.0, 1.0),
        0.3,
    )
    assert_true(corner.valid)
    assert_true(corner.max_plane_residual < 1.0e-12)
    assert_true((corner.center - Vec3d(0.7, 0.7, 0.7)).length() < 1.0e-12)
    assert_true((corner.q1 - Vec3d(1.0, 0.7, 0.7)).length() < 1.0e-12)
    assert_true((corner.q2 - Vec3d(0.7, 1.0, 0.7)).length() < 1.0e-12)
    assert_true((corner.q3 - Vec3d(0.7, 0.7, 1.0)).length() < 1.0e-12)

    # Verify exact rational biquadratic NURBS spherical octant lies exactly on the sphere!
    var nurbs = corner.to_nurbs()
    assert_true(nurbs.is_valid())
    for iu in range(5):
        var u = Float64(iu) / 4.0
        for iv in range(5):
            var v = Float64(iv) / 4.0
            var ev = nurbs_eval_d2(nurbs, u, v)
            var r_err = abs((ev.pos - corner.center).length() - 0.3)
            assert_true(r_err < 1.0e-12)

    print("[PASS] 3-way equal-radius spherical octant corner & exact NURBS")


def test_gregory_20pt_mismatched_twists() raises:
    """Tests 20-pt Bicubic Gregory patch with deliberately mismatched corner twists (G1 < 0.05 deg on all 4 sides)."""
    # Smoothly arched 4-sided boundary loop
    var c_v0 = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
    c_v0[0] = Vec3d(0.0, 0.0, 0.0)
    c_v0[1] = Vec3d(1.0 / 3.0, 0.0, 0.12)
    c_v0[2] = Vec3d(2.0 / 3.0, 0.0, 0.12)
    c_v0[3] = Vec3d(1.0, 0.0, 0.0)

    var c_v1 = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
    c_v1[0] = Vec3d(0.0, 1.0, 0.0)
    c_v1[1] = Vec3d(1.0 / 3.0, 1.0, 0.15)
    c_v1[2] = Vec3d(2.0 / 3.0, 1.0, 0.10)
    c_v1[3] = Vec3d(1.0, 1.0, 0.0)

    var c_u0 = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
    c_u0[0] = Vec3d(0.0, 0.0, 0.0)
    c_u0[1] = Vec3d(0.0, 1.0 / 3.0, 0.14)
    c_u0[2] = Vec3d(0.0, 2.0 / 3.0, 0.14)
    c_u0[3] = Vec3d(0.0, 1.0, 0.0)

    var c_u1 = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
    c_u1[0] = Vec3d(1.0, 0.0, 0.0)
    c_u1[1] = Vec3d(1.0, 1.0 / 3.0, 0.10)
    c_u1[2] = Vec3d(1.0, 2.0 / 3.0, 0.16)
    c_u1[3] = Vec3d(1.0, 1.0, 0.0)

    # Deliberately incompatible cross-boundary ribbons (large conflicting Z-twists at every corner!)
    var r_v0 = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
    r_v0[0] = c_u0[1] - c_u0[0]
    r_v0[1] = Vec3d(0.0, 1.0 / 3.0, 0.45)  # Strong positive Z twist on v=0 side
    r_v0[2] = Vec3d(0.0, 1.0 / 3.0, -0.25)
    r_v0[3] = c_u1[1] - c_u1[0]

    var r_v1 = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
    r_v1[0] = c_u0[2] - c_u0[3]
    r_v1[1] = Vec3d(0.0, -1.0 / 3.0, 0.42)
    r_v1[2] = Vec3d(0.0, -1.0 / 3.0, -0.20)
    r_v1[3] = c_u1[2] - c_u1[3]

    var r_u0 = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
    r_u0[0] = c_v0[1] - c_v0[0]
    r_u0[1] = Vec3d(1.0 / 3.0, 0.0, -0.35)  # Deliberately opposite Z twist on u=0 side!
    r_u0[2] = Vec3d(1.0 / 3.0, 0.0, -0.30)
    r_u0[3] = c_v1[1] - c_v1[0]

    var r_u1 = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
    r_u1[0] = c_v0[2] - c_v0[3]
    r_u1[1] = Vec3d(-1.0 / 3.0, 0.0, 0.40)  # Deliberately opposite Z twist on u=1 side!
    r_u1[2] = Vec3d(-1.0 / 3.0, 0.0, 0.35)
    r_u1[3] = c_v1[2] - c_v1[3]

    var gp = build_gregory_g1_patch(c_v0, c_v1, c_u0, c_u1, r_v0, r_v1, r_u0, r_u1)

    # Confirm all 4 corners genuinely have mismatched split twist points!
    assert_true((gp.pts[GP_P11_U] - gp.pts[GP_P11_V]).length() > 0.25)
    assert_true((gp.pts[GP_P21_U] - gp.pts[GP_P21_V]).length() > 0.25)
    assert_true((gp.pts[GP_P12_U] - gp.pts[GP_P12_V]).length() > 0.25)
    assert_true((gp.pts[GP_P22_U] - gp.pts[GP_P22_V]).length() > 0.25)

    # Verify G1 < 0.05 deg on ALL 4 sides!
    var max_g1 = measure_gregory_boundary_g1_deg(
        gp, c_v0, c_v1, c_u0, c_u1, r_v0, r_v1, r_u0, r_u1, 31
    )
    assert_true(max_g1 < 0.05)

    # Verify corner 0/0 guard produces exact finite positions & unit normals at all 4 corners
    var corners_u = Array[Float64, 4](fill=0.0)
    var corners_v = Array[Float64, 4](fill=0.0)
    corners_u[0] = 0.0; corners_v[0] = 0.0
    corners_u[1] = 1.0; corners_v[1] = 0.0
    corners_u[2] = 0.0; corners_v[2] = 1.0
    corners_u[3] = 1.0; corners_v[3] = 1.0
    for c in range(4):
        var ev = gp.eval_d1(corners_u[c], corners_v[c])
        assert_true(isfinite(ev[0].x) and isfinite(ev[0].y) and isfinite(ev[0].z))
        assert_true(abs(ev[3].length() - 1.0) < 1.0e-12)

    # Verify NURBS conversion
    var nurbs = gp.to_nurbs(11)
    assert_true(nurbs.is_valid())
    var p_gp = gp.eval_d1(0.5, 0.5)[0]
    var p_nu = nurbs.evaluate(0.5, 0.5)
    assert_true((p_gp - p_nu).length() < 1.0e-5)

    print("[PASS] 20-pt Bicubic Gregory patch (mismatched twists) | max_G1_deg=", max_g1)


def _build_dome_ngon_patch(n_sides: Int, dome_h: Float64 = 0.25) -> CharrotGregoryPatch:
    """Constructs a smooth N-sided setback corner dome patch with corner-compatible curved boundaries and ribbons."""
    var curves = List[Array[Vec3d, 4]]()
    var ribbons = List[Array[Vec3d, 4]]()

    # Exact paraboloid dome F(x, y) = (x, y, dome_h * (1 - x^2 - y^2)) on the regular N-gon
    # with an extra interior-only smooth bulge along each ribbon so the patch is non-trivial.
    var verts = List[Vec3d](capacity=n_sides)
    for i in range(n_sides):
        var th = _TAU * Float64(i) / Float64(n_sides)
        verts.append(Vec3d(cos(th), sin(th), 0.0))

    for i in range(n_sides):
        var v0 = verts[i]
        var v1 = verts[(i + 1) % n_sides]
        var edge = v1 - v0
        var elen = max(1.0e-12, edge.length())
        # Inward 2D unit normal to side i: (-ey, ex) / ||e||
        var in_nx = -edge.y / elen
        var in_ny = edge.x / elen

        # Along p(s) = (1-s)*v0 + s*v1, z(s) = dome_h * (1 - ||p(s)||^2) is quadratic in s:
        # z(0) = 0, z(1) = 0, z'(0) = -2*dome_h*(v0 . (v1 - v0)), z'(1) = -2*dome_h*(v1 . (v1 - v0)).
        # Degree-elevated cubic Bezier reproduces z(s) identically!
        var dz0 = -2.0 * dome_h * v0.dot(edge)
        var dz1 = -2.0 * dome_h * v1.dot(edge)

        var c = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
        c[0] = v0
        c[1] = v0 * (2.0 / 3.0) + v1 * (1.0 / 3.0) + Vec3d(0.0, 0.0, dz0 / 3.0)
        c[2] = v0 * (1.0 / 3.0) + v1 * (2.0 / 3.0) + Vec3d(0.0, 0.0, -dz1 / 3.0)
        c[3] = v1
        curves.append(c^)

        # Exact inward cross-boundary tangent of the dome along in_n = (in_nx, in_ny):
        # dF/d(in_n) = (in_nx, in_ny, -2*dome_h*(p(s) . in_n)), plus small asymmetric interior tilt
        var r = Array[Vec3d, 4](fill=Vec3d(0.0, 0.0, 0.0))
        for j in range(4):
            var s = Float64(j) / 3.0
            var px = v0.x * (1.0 - s) + v1.x * s
            var py = v0.y * (1.0 - s) + v1.y * s
            var dz_in = -2.0 * dome_h * (px * in_nx + py * in_ny)
            var asym = 0.04 * dome_h if (j == 1 or j == 2) else 0.0
            r[j] = Vec3d(in_nx, in_ny, dz_in + asym)
        ribbons.append(r^)

    return CharrotGregoryPatch.build(curves, ribbons)


def test_charrot_gregory_ngon_setback() raises:
    """Tests 6-sided (plus 3- and 5-sided) Charrot-Gregory setback corner S-patches."""
    var n_list = Array[Int, 3](fill=6)
    n_list[0] = 3
    n_list[1] = 5
    n_list[2] = 6

    for ni in range(3):
        var n = n_list[ni]
        var patch = _build_dome_ngon_patch(n, 0.30)
        assert_equal(patch.n_sides, n)

        # Verify exact partition of unity of side-distance weights W_i(p)
        var w_center = patch.weights(Vec2d(0.0, 0.0))
        var w_sum = 0.0
        for i in range(n):
            w_sum += w_center[i]
            assert_true(abs(w_center[i] - 1.0 / Float64(n)) < 1.0e-12)
        assert_true(abs(w_sum - 1.0) < 1.0e-12)

        # Verify exact G0 on all N sides
        var max_g0 = 0.0
        for si in range(n):
            for k in range(11):
                var s = Float64(k) / 10.0
                var p2 = patch.side_point_2d(si, s)
                var p_eval = patch.eval_point(p2.x, p2.y)
                var p_curve = patch.sides[si].eval_curve_d1(s)[0]
                max_g0 = max(max_g0, (p_eval - p_curve).length())
        assert_true(max_g0 < 1.0e-11)

        # Verify smooth G1 (< 0.05 deg) across all N sides
        var max_g1 = patch.measure_boundary_g1_deg(15)
        assert_true(max_g1 < 0.05)

        # Verify interior dome rises smoothly and has unit normal
        var ev_c = patch.eval_d1(0.0, 0.0)
        assert_true(ev_c[0].z > 0.05)
        assert_true(abs(ev_c[3].length() - 1.0) < 1.0e-12)

        if n == 6:
            print(
                "[PASS] 6-sided Charrot-Gregory setback S-patch | max_G0=",
                max_g0,
                " max_G1_deg=",
                max_g1,
                " center_z=",
                ev_c[0].z,
            )


def _find_face_by_tag(solid: BRepSolid, tag: String) -> Int:
    for fi in range(len(solid.faces)):
        if solid.faces[fi].tag == tag:
            return fi
    return -1


def _build_asymmetric_pyramid() -> BRepSolid:
    """Builds a watertight 4-sided pyramid with unequal base dimensions so the 4 apex offset planes are non-concurrent."""
    var s = BRepSolid("AsymPyramid")
    # Asymmetric rectangular base in y = 0: X in [-2.0, 2.0], Z in [-1.0, 1.0], apex at (0.3, 2.5, 0.1)
    var v0 = s.add_vertex_f64(Vec3d(-2.0, 0.0, -1.0))
    var v1 = s.add_vertex_f64(Vec3d(2.0, 0.0, -1.0))
    var v2 = s.add_vertex_f64(Vec3d(2.0, 0.0, 1.0))
    var v3 = s.add_vertex_f64(Vec3d(-2.0, 0.0, 1.0))
    var apex = s.add_vertex_f64(Vec3d(0.3, 2.5, 0.1))

    # Base (-Y outward normal): CCW looking from -Y is v0 -> v1 -> v2 -> v3
    var base = List[Int]()
    base.append(v0); base.append(v1); base.append(v2); base.append(v3)
    _ = s.add_face_indices(base, "base")

    # 4 triangular side faces (outward normals)
    var f0 = List[Int]()
    f0.append(v0); f0.append(apex); f0.append(v1)
    _ = s.add_face_indices(f0, "side0")

    var f1 = List[Int]()
    f1.append(v1); f1.append(apex); f1.append(v2)
    _ = s.add_face_indices(f1, "side1")

    var f2 = List[Int]()
    f2.append(v2); f2.append(apex); f2.append(v3)
    _ = s.add_face_indices(f2, "side2")

    var f3 = List[Int]()
    f3.append(v3); f3.append(apex); f3.append(v0)
    _ = s.add_face_indices(f3, "side3")
    return s^


def test_brep_shell_thick_open_box_and_perforated_plate() raises:
    """Tests exact watertight thick shelling on open-top box, perforated plate with through-hole, and valence-4 pyramid."""
    # 1. Open-top box: 4.0 x 2.0 x 3.0, wall_thickness = 0.25, remove cap_top
    var box = brep_box(Float32(4.0), Float32(2.0), Float32(3.0))
    var top_idx = _find_face_by_tag(box, "cap_top")
    assert_true(top_idx >= 0)

    var rem_box = List[Int]()
    rem_box.append(top_idx)
    var shelled_box = brep_shell_thick(box, 0.25, rem_box, False, "OpenTopBox")
    var val_box = brep_validate(shelled_box)
    assert_true(val_box.valid)
    assert_true(val_box.is_closed)
    assert_true(val_box.is_manifold)
    assert_true(val_box.positive_volume)
    assert_equal(val_box.unpaired_edges, 0)
    assert_equal(val_box.non_manifold_edges, 0)

    var meas_box = brep_measure(shelled_box)
    # Exact analytical volume: 4*2*3 - (4-0.5)*(2-0.25)*(3-0.5) = 24.0 - 3.5*1.75*2.5 = 8.6875
    var expected_box_vol = 4.0 * 2.0 * 3.0 - 3.5 * 1.75 * 2.5
    assert_true(abs(meas_box.volume - expected_box_vol) < 1.0e-5)

    # Verify exact wall thickness = 0.25 on every inner face of the open-top box!
    var inner_checked = 0
    for fi in range(len(shelled_box.faces)):
        ref f = shelled_box.faces[fi]
        if f.tag == "shell_inner":
            var p = shelled_box.vertex_f64(f.outer[0])
            var n = Vec3d.from_vec3(f.normal)
            if abs(n.y - 1.0) < 1.0e-4:
                # Inner bottom floor sits at y = -1.0 + 0.25 = -0.75
                assert_true(abs(p.y - (-0.75)) < 1.0e-6)
            elif abs(abs(n.x) - 1.0) < 1.0e-4:
                # Inner X walls sit at x = +/- (2.0 - 0.25) = +/- 1.75
                assert_true(abs(abs(p.x) - 1.75) < 1.0e-6)
            elif abs(abs(n.z) - 1.0) < 1.0e-4:
                # Inner Z walls sit at z = +/- (1.5 - 0.25) = +/- 1.25
                assert_true(abs(abs(p.z) - 1.25) < 1.0e-6)
            inner_checked += 1
    assert_equal(inner_checked, 5)

    # 2. Perforated plate with a rectangular through-hole:
    # Outer: 6.0 x 4.0, Hole: 1.2 x 1.0, Height: 1.5, wall_thickness = 0.2, remove cap_top
    var outer_w = wire_rect(Float32(6.0), Float32(4.0))
    var hole_w = wire_rect(Float32(1.2), Float32(1.0))
    var holes = List[Wire2D]()
    holes.append(hole_w^)
    var plate = brep_extrude(outer_w, holes, Float32(1.5), Float32(0.0), "PerfPlate")
    assert_true(brep_validate(plate).valid)

    var plate_top = _find_face_by_tag(plate, "cap_top")
    assert_true(plate_top >= 0)
    var rem_plate = List[Int]()
    rem_plate.append(plate_top)
    var shelled_plate = brep_shell_thick(plate, 0.2, rem_plate, False, "ShelledPlate")
    var val_plate = brep_validate(shelled_plate)
    assert_true(val_plate.valid)
    assert_true(val_plate.is_closed)
    assert_true(val_plate.is_manifold)
    assert_true(val_plate.positive_volume)
    assert_equal(val_plate.unpaired_edges, 0)
    assert_equal(val_plate.non_manifold_edges, 0)

    var meas_plate = brep_measure(shelled_plate)
    # Outer volume = (6*4 - 1.2*1.0) * 1.5 = 34.2
    # Cavity cross-section = (5.6 * 3.6) - (1.6 * 1.4) = 20.16 - 2.24 = 17.92
    # Cavity height = 1.5 - 0.2 = 1.3 => Cavity vol = 23.296 => Shell vol = 10.904
    var expected_plate_vol = (6.0 * 4.0 - 1.2 * 1.0) * 1.5 - (
        5.6 * 3.6 - 1.6 * 1.4
    ) * 1.3
    assert_true(abs(meas_plate.volume - expected_plate_vol) < 1.0e-4)

    # Verify exact wall thickness = 0.2 around the through-hole sleeve (inner sleeve at x = +/- 0.8, z = +/- 0.7)
    var hole_sleeve_x_ok = False
    var hole_sleeve_z_ok = False
    for fi in range(len(shelled_plate.faces)):
        ref f = shelled_plate.faces[fi]
        if f.tag == "shell_inner":
            var p = shelled_plate.vertex_f64(f.outer[0])
            var n = Vec3d.from_vec3(f.normal)
            if abs(abs(n.x) - 1.0) < 1.0e-4 and abs(abs(p.x) - 0.8) < 1.0e-5:
                hole_sleeve_x_ok = True
            if abs(abs(n.z) - 1.0) < 1.0e-4 and abs(abs(p.z) - 0.7) < 1.0e-5:
                hole_sleeve_z_ok = True
    assert_true(hole_sleeve_x_ok)
    assert_true(hole_sleeve_z_ok)

    # 3. Valence-4 asymmetric pyramid (non-concurrent apex offset planes => dual-cell vertex splitting!)
    var pyr = _build_asymmetric_pyramid()
    assert_true(brep_validate(pyr).valid)
    var pyr_base = _find_face_by_tag(pyr, "base")
    var rem_pyr = List[Int]()
    rem_pyr.append(pyr_base)
    var shelled_pyr = brep_shell_thick(pyr, 0.2, rem_pyr, True, "ShelledAsymPyramid")
    var val_pyr = brep_validate(shelled_pyr)
    assert_true(val_pyr.valid)
    assert_true(val_pyr.is_closed)
    assert_true(val_pyr.is_manifold)
    assert_true(val_pyr.positive_volume)
    # Confirm dual-cell cap face was generated at the split valence-4 apex
    var dual_caps = 0
    for fi in range(len(shelled_pyr.faces)):
        if shelled_pyr.faces[fi].tag == "shell_dual_cap":
            dual_caps += 1
    assert_true(dual_caps >= 1)

    print(
        "[PASS] brep_shell_thick | open_box_vol=",
        meas_box.volume,
        " perf_plate_vol=",
        meas_plate.volume,
        " valence4_dual_caps=",
        dual_caps,
    )


def main() raises:
    test_rolling_ball_plane_plane_convex_and_concave()
    test_rolling_ball_plane_cylinder_and_sphere_curved_spine()
    test_bilinear_and_bicubic_surfaces()
    test_spherical_three_corner()
    test_gregory_20pt_mismatched_twists()
    test_charrot_gregory_ngon_setback()
    test_brep_shell_thick_open_box_and_perforated_plate()
    print("=== ALL V6 FILLET, GREGORY & THICK SHELL TESTS PASSED ===")
