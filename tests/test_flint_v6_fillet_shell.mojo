"""Verification suite for Class-A Rolling-Ball Fillets, Gregory Vertex Blends & Exact Thick Shelling."""

from std.collections import List
from std.math import abs, cos, isfinite, max, min, sin, sqrt
from std.testing import assert_equal, assert_true

from flint.core.math import Vec2, Vec3
from flint.procedural.brep import (
    BRepSolid,
    SURFACE_CONE,
    SURFACE_CYLINDER,
    SURFACE_PLANE,
    Vec3d,
    Wire2D,
    brep_box,
    brep_extrude,
    wire_rect,
)
from flint.procedural.brep_boolean_v6 import (
    BOOL_SUBTRACT,
    BOOL_UNION,
    ProfileSeg2D,
    brep_boolean_curved,
    make_trimmed_box,
    make_trimmed_cone,
    make_trimmed_cylinder,
    make_trimmed_extrude,
    make_trimmed_extrude_profile,
    make_trimmed_nurbs_slab,
    make_trimmed_sphere,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.brep_query import brep_measure, brep_validate
from flint.procedural.fillet_rolling_ball import (
    DraftSolidResult,
    FilletSolidResult,
    FilletSurface,
    RadiusLaw,
    SpineCurve,
    TrimmedFilletReport,
    build_fillet_g1_nurbs,
    build_fillet_g2_nurbs,
    draft_trimmed_solid_v6,
    fillet_trimmed_corner_unequal_v6,
    fillet_trimmed_curved_corner_v6,
    fillet_trimmed_edge_chain_v6,
    fillet_trimmed_edge_v6,
    fillet_trimmed_edge_variable_v6,
    march_rolling_ball_fillet,
    measure_continuity_g0_g1_g2,
    nurbs_eval_d2,
)
from flint.procedural.geom_kernel import AnalyticSurf3D, Vec2d as UVVec2d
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
    PlateFillResult,
    TrimmedShellReport,
    Vec2d,
    brep_shell_thick,
    build_gregory_g1_patch,
    fill_n_sided_plate_energy_v6,
    measure_gregory_boundary_g1_deg,
    offset_analytic_surface_3d,
    offset_nurbs_surface,
    shell_trimmed_solid_v6,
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


def test_fillet_trimmed_edge_v6_bore_and_tpipe() raises:
    """Test 8: Curved-edge rolling-ball G2 fillet on Plane-Cylinder bore rim AND Cylinder-Cylinder T-Pipe Viviani saddle + GPU Kernel #1."""
    # --- (a) Plane-Cylinder bore rim on Box - Cylinder TrimmedBRepSolid ---
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var r_bore = 0.4
    var r_fil_bore = 0.15
    var bore_cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), r_bore, 3.0)
    var bool_bore = brep_boolean_curved(box, bore_cyl, BOOL_SUBTRACT)
    var flange = bool_bore[0].copy()
    var m_flange_orig = tessellate_trimmed_brep_watertight(flange, 0.01)

    # Locate top plane (+Z at z=1.0) and inner bore cylinder face
    var top_plane_idx = -1
    var bore_face_idx = -1
    for fi in range(len(flange.faces)):
        ref f = flange.faces[fi]
        if f.use_nurbs:
            continue
        if f.analytic_surf.kind == SURFACE_PLANE and abs(f.analytic_surf.frame.origin.z - 1.0) < 1.0e-4:
            if f.eval_d2(0.0, 0.0).normal.z > 0.9:
                top_plane_idx = fi
        elif f.analytic_surf.kind == SURFACE_CYLINDER and bore_face_idx < 0:
            bore_face_idx = fi
    assert_true(top_plane_idx >= 0)
    assert_true(bore_face_idx >= 0)

    var rep_bore = fillet_trimmed_edge_v6(flange, top_plane_idx, bore_face_idx, r_fil_bore, 49, 9)
    assert_true(rep_bore.used_gpu)
    assert_true(rep_bore.gpu_max_diff < 1.0e-4)
    assert_true(rep_bore.max_g0 < 1.0e-9)
    assert_true(rep_bore.max_g1_deg < 1.0e-4)
    assert_true(rep_bore.max_g2_pct < 1.0e-6)
    assert_equal(rep_bore.open_edges, 0)
    assert_equal(rep_bore.non_manifold, 0)

    # Analytical removed ring volume (Pappus centroid theorem for circular arc fillet)
    var v_rem_est = (
        _TAU
        * r_fil_bore
        * r_fil_bore
        * (r_bore * (1.0 - _PI * 0.25) + r_fil_bore * (5.0 / 6.0 - _PI * 0.25))
    )
    var v_bore_expected = m_flange_orig.volume - v_rem_est
    assert_true(rep_bore.volume < m_flange_orig.volume)
    assert_true(abs(rep_bore.volume - v_bore_expected) / v_bore_expected < 0.005)

    # --- (b) Cylinder-Cylinder T-Pipe Viviani Saddle curved edge ---
    var r1 = 0.8
    var h1 = 3.0
    var r2 = 0.4
    var l2 = 1.5
    var r_fil_tpipe = 0.15
    var main_cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), r1, h1)
    var branch_cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(1.0, 0.0, 0.0), r2, l2)
    var bool_tp = brep_boolean_curved(main_cyl, branch_cyl, BOOL_UNION)
    var tpipe = bool_tp[0].copy()
    var m_tp_orig = tessellate_trimmed_brep_watertight(tpipe, 0.01)

    var main_idx = -1
    var branch_idx = -1
    for fi in range(len(tpipe.faces)):
        ref f = tpipe.faces[fi]
        if f.use_nurbs or f.analytic_surf.kind != SURFACE_CYLINDER:
            continue
        if abs(f.analytic_surf.radius - r1) < 1.0e-4 and main_idx < 0:
            main_idx = fi
        elif abs(f.analytic_surf.radius - r2) < 1.0e-4 and branch_idx < 0:
            branch_idx = fi
    assert_true(main_idx >= 0)
    assert_true(branch_idx >= 0)

    var rep_tp = fillet_trimmed_edge_v6(tpipe, main_idx, branch_idx, r_fil_tpipe, 65, 9)
    assert_true(rep_tp.used_gpu)
    assert_true(rep_tp.gpu_max_diff < 1.0e-4)
    assert_true(rep_tp.max_g0 < 1.0e-9)
    assert_true(rep_tp.max_g1_deg < 1.0e-4)
    assert_true(rep_tp.max_g2_pct < 1.0e-6)
    assert_equal(rep_tp.open_edges, 0)
    assert_equal(rep_tp.non_manifold, 0)
    # Concave exterior G2 saddle fillet ADDS material cleanly above unfilleted T-Pipe volume
    # (for degree-5 G2 cross-section with lambda=0.40, mu=0.45, spandrel area ~ 0.074 * R_f^2 => dV ~ 0.004-0.005)
    var v_added = rep_tp.volume - m_tp_orig.volume
    assert_true(v_added > 0.002 and v_added < 0.02)

    print(
        "[PASS] Test 8 fillet_trimmed_edge_v6 | bore: GPU=",
        rep_bore.used_gpu,
        " gpu_diff=",
        rep_bore.gpu_max_diff,
        " G0=",
        rep_bore.max_g0,
        " G1_deg=",
        rep_bore.max_g1_deg,
        " G2_%=",
        rep_bore.max_g2_pct,
        " open=",
        rep_bore.open_edges,
        " V=",
        rep_bore.volume,
        " | T-Pipe: GPU=",
        rep_tp.used_gpu,
        " gpu_diff=",
        rep_tp.gpu_max_diff,
        " G0=",
        rep_tp.max_g0,
        " G1_deg=",
        rep_tp.max_g1_deg,
        " G2_%=",
        rep_tp.max_g2_pct,
        " open=",
        rep_tp.open_edges,
        " V=",
        rep_tp.volume,
        " (+",
        v_added,
        ")",
    )


def test_shell_trimmed_solid_v6_curved_and_clamped() raises:
    """Test 9: Curved thick-shell on open-top Cylinder, NURBS Slab, Cone/Torus offsets, and R < t self-intersection clamp."""
    # --- (a) Open-top Cylinder: R=1.0, H=2.0, t=0.2 -> exact cup volume pi*(1^2*2 - 0.8^2*1.8) ---
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0, 2.0)
    var rep_cup = shell_trimmed_solid_v6(cyl, 0.2, 2)  # face 2 = cyl:top
    var expected_cup_vol = _PI * (1.0 * 1.0 * 2.0 - 0.8 * 0.8 * 1.8)
    var cup_rel_err = abs(rep_cup.volume - expected_cup_vol) / expected_cup_vol
    assert_equal(rep_cup.open_edges, 0)
    assert_equal(rep_cup.non_manifold, 0)
    assert_equal(rep_cup.clamped_self_intersections, 0)
    assert_true(rep_cup.used_gpu)
    assert_true(cup_rel_err < 0.015)

    # --- (b) Curved NURBS Saddle Slab thick shell (open bottom face 0 -> vaulted NURBS shell) ---
    var slab = make_trimmed_nurbs_slab(UVVec2d(-1.0, -1.0), UVVec2d(1.0, 1.0), -1.0, 1.0, 0.25)
    var m_slab_orig = tessellate_trimmed_brep_watertight(slab, 0.015)
    var rep_slab = shell_trimmed_solid_v6(slab, 0.2, 0)  # face 0 = slab:bot removed
    assert_equal(rep_slab.open_edges, 0)
    assert_equal(rep_slab.non_manifold, 0)
    assert_equal(rep_slab.clamped_self_intersections, 0)
    assert_true(rep_slab.used_gpu)
    # Outer vol = 8.0; inner cavity approx (1.6 * 1.6 * 1.8) = 4.608 -> shell vol approx 3.39
    assert_true(rep_slab.volume > 2.5 and rep_slab.volume < m_slab_orig.volume * 0.6)

    # Also verify exact Cone (`r_off = r + t/cos(alpha)`), Torus (`r_minor_off = r_minor + t`), and `offset_nurbs_surface`
    var cone_s = AnalyticSurf3D.make_cone(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0, 0.5)
    var cone_off = offset_analytic_surface_3d(cone_s, 0.2)
    assert_true(not cone_off[1])
    assert_true(abs(cone_off[0].radius - (1.0 + 0.2 / cos(0.5))) < 1.0e-12)

    var tor_s = AnalyticSurf3D.make_torus(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 2.0, 0.5)
    var tor_off = offset_analytic_surface_3d(tor_s, 0.15)
    assert_true(not tor_off[1])
    assert_true(abs(tor_off[0].minor_radius - 0.65) < 1.0e-12)

    var top_nurbs = slab.faces[1].nurbs_surf.copy()
    var off_nurbs = offset_nurbs_surface(top_nurbs, -0.2)
    var ev_orig = top_nurbs.eval_d2(0.5, 0.5)
    var p_off = off_nurbs.eval_point(0.5, 0.5)
    assert_true(((p_off - ev_orig.p) - ev_orig.normal * (-0.2)).length() < 1.0e-3)

    # --- (c) Tight-radius R < t self-intersection clamp (R=0.15, t=0.25) ---
    var thin_cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.15, 2.0)
    var rep_clamp = shell_trimmed_solid_v6(thin_cyl, 0.25, 2)
    assert_true(rep_clamp.clamped_self_intersections >= 1)
    assert_equal(rep_clamp.open_edges, 0)
    assert_equal(rep_clamp.non_manifold, 0)
    var expected_thin_vol = _PI * 0.15 * 0.15 * 2.0
    assert_true(rep_clamp.volume > 0.0)
    assert_true(abs(rep_clamp.volume - expected_thin_vol) / expected_thin_vol < 0.015)

    print(
        "[PASS] Test 9 shell_trimmed_solid_v6 | cup V=",
        rep_cup.volume,
        " (exact=",
        expected_cup_vol,
        ", rel_err=",
        cup_rel_err,
        ", open=",
        rep_cup.open_edges,
        ") | nurbs_slab V=",
        rep_slab.volume,
        " (open=",
        rep_slab.open_edges,
        ", GPU=",
        rep_slab.used_gpu,
        ") | R<t clamp=",
        rep_clamp.clamped_self_intersections,
        " open=",
        rep_clamp.open_edges,
        " V=",
        rep_clamp.volume,
    )


def test_r5_cone_parallel_shell_bored_box_and_fillet_guards() raises:
    """Test 10: 45-deg Cone exact parallel wall shelling, Box-Cyl bored block shelling, and fillet validation guards."""
    # --- (a) 45-degree Cone Frustum `shell_trimmed_solid_v6` exact parallel wall thickness ---
    # r_bot = 1.5, r_top = 0.5, h = 1.0 => alpha = 45 deg (tan(alpha) = 1.0, sin_a = cos_a = sqrt(2)/2)
    var r_bot = 1.5
    var r_top = 0.5
    var h_cone = 1.0
    var t_wall = 0.1
    var cone_45 = make_trimmed_cone(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), r_bot, h_cone, r_top)
    var rep_cone = shell_trimmed_solid_v6(cone_45, t_wall)

    var sin_a = sin(_PI * 0.25)
    var cos_a = cos(_PI * 0.25)
    var r_bot_in = r_bot - t_wall * (1.0 + sin_a) / cos_a
    var r_top_in = r_top - t_wall * (1.0 - sin_a) / cos_a
    var h_in = h_cone - 2.0 * t_wall
    var v_outer_cone = (_PI / 3.0) * h_cone * (r_bot * r_bot + r_bot * r_top + r_top * r_top)
    var v_inner_cone = (_PI / 3.0) * h_in * (r_bot_in * r_bot_in + r_bot_in * r_top_in + r_top_in * r_top_in)
    var v_shell_cone_exact = v_outer_cone - v_inner_cone
    var cone_rel_err = abs(rep_cone.volume - v_shell_cone_exact) / v_shell_cone_exact

    assert_equal(rep_cone.open_edges, 0)
    assert_equal(rep_cone.non_manifold, 0)
    assert_equal(rep_cone.clamped_self_intersections, 0)
    assert_true(cone_rel_err < 0.01)

    # Also verify `offset_analytic_surface_3d` pointed cone apex shift & outward torus spindle guard
    var pt_cone = AnalyticSurf3D.make_cone(Vec3d(0.0, 0.0, 1.0), Vec3d(0.0, 0.0, -1.0), 0.0, _PI * 0.25)
    var pt_off = offset_analytic_surface_3d(pt_cone, -0.1)
    assert_true(not pt_off[1])
    assert_true(abs(pt_off[0].radius) < 1.0e-12)
    # Apex shifts inward along +z_dir (downward -Z) by 0.1 / sin(45 deg) = 0.1 * sqrt(2)
    assert_true(abs(pt_off[0].frame.origin.z - (1.0 - 0.1 / sin_a)) < 1.0e-12)

    var tor_spindle = AnalyticSurf3D.make_torus(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0, 0.4)
    var tor_sp_off = offset_analytic_surface_3d(tor_spindle, 0.7)
    assert_true(tor_sp_off[1])  # r_minor + offset = 1.1 >= r_major = 1.0 -> clamped!

    # --- (b) `Box - Cyl` bored block passed to `shell_trimmed_solid_v6` preserves outer box ---
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var bore = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), 0.35, 3.0)
    var bored_box = brep_boolean_curved(box, bore, BOOL_SUBTRACT)[0].copy()
    var m_bored_orig = tessellate_trimmed_brep_watertight(bored_box, 0.012)
    var t_box = 0.15
    var rep_bored = shell_trimmed_solid_v6(bored_box, t_box)
    assert_equal(rep_bored.open_edges, 0)
    assert_equal(rep_bored.non_manifold, 0)
    # Outer AABB must still be the full [-1, 1]^3 box (NOT destroyed into a bare cylinder!)
    assert_true(abs(rep_bored.solid.aabb_min.x - (-1.0)) < 1.0e-3)
    assert_true(abs(rep_bored.solid.aabb_max.x - 1.0) < 1.0e-3)
    assert_true(abs(rep_bored.solid.aabb_min.y - (-1.0)) < 1.0e-3)
    assert_true(abs(rep_bored.solid.aabb_max.y - 1.0) < 1.0e-3)
    assert_true(len(rep_bored.solid.faces) >= len(bored_box.faces))
    # Exact hollow bored-box volume: (8 - pi*0.35^2*2) - (1.7^3 - pi*0.50^2*1.7)
    var v_cav_exact = 1.7 * 1.7 * 1.7 - _PI * 0.50 * 0.50 * 1.7
    var v_bored_shell_exact = (8.0 - _PI * 0.35 * 0.35 * 2.0) - v_cav_exact
    var bored_rel_err = abs(rep_bored.volume - v_bored_shell_exact) / v_bored_shell_exact
    assert_true(rep_bored.volume < m_bored_orig.volume)
    assert_true(bored_rel_err < 0.02)

    # --- (c) `fillet_trimmed_edge_v6` returns `success = False` on disjoint/unsupported/invalid inputs ---
    # 1. Disjoint opposite faces on Box (e.g. face 0 vs face 1 at z=-1 vs z=+1, or find disjoint pair)
    var disj_a = 0
    var disj_b = -1
    var n0 = box.faces[0].eval_d2(0.0, 0.0).normal
    for fi in range(1, len(box.faces)):
        var nf_i = box.faces[fi].eval_d2(0.0, 0.0).normal
        if n0.dot(nf_i) < -0.99:
            disj_b = fi
            break
    assert_true(disj_b > 0)
    var rep_disj = fillet_trimmed_edge_v6(box, disj_a, disj_b, 0.1)
    assert_true(not rep_disj.success)
    assert_true(rep_disj.error_msg.byte_length() > 0)

    # 2. Invalid radius <= 0 and oversized radius >= face span on adjacent Box faces
    var adj_b = -1
    for fi in range(1, len(box.faces)):
        if fi != disj_b:
            adj_b = fi
            break
    var rep_neg_r = fillet_trimmed_edge_v6(box, disj_a, adj_b, -0.05)
    assert_true(not rep_neg_r.success)
    assert_true(rep_neg_r.error_msg.byte_length() > 0)
    var rep_big_r = fillet_trimmed_edge_v6(box, disj_a, adj_b, 2.5)
    assert_true(not rep_big_r.success)
    assert_true(rep_big_r.error_msg.byte_length() > 0)

    # 3. Disjoint Box side face (+X) vs inner bore Cylinder on `bored_box`
    var side_x_idx = -1
    var bore_idx = -1
    for fi in range(len(bored_box.faces)):
        ref f = bored_box.faces[fi]
        if f.use_nurbs:
            continue
        if f.analytic_surf.kind == SURFACE_PLANE and f.eval_d2(0.0, 0.0).normal.x > 0.9:
            side_x_idx = fi
        elif f.analytic_surf.kind == SURFACE_CYLINDER and bore_idx < 0:
            bore_idx = fi
    assert_true(side_x_idx >= 0 and bore_idx >= 0)
    var rep_disj_pc = fillet_trimmed_edge_v6(bored_box, side_x_idx, bore_idx, 0.1)
    assert_true(not rep_disj_pc.success)
    assert_true(rep_disj_pc.error_msg.byte_length() > 0)

    # 4. Out-of-bounds radius (rf >= cyl_r) on valid adjacent top plane & bore cylinder
    var top_z_idx = -1
    for fi in range(len(bored_box.faces)):
        ref f = bored_box.faces[fi]
        if not f.use_nurbs and f.analytic_surf.kind == SURFACE_PLANE:
            if f.eval_d2(0.0, 0.0).normal.z > 0.9:
                top_z_idx = fi
                break
    assert_true(top_z_idx >= 0)
    var rep_oob = fillet_trimmed_edge_v6(bored_box, top_z_idx, bore_idx, 0.5)
    assert_true(not rep_oob.success)
    assert_true(rep_oob.error_msg.byte_length() > 0)

    # 5. Unsupported surface pair (adjacent Sphere-Sphere lunes)
    var sph = make_trimmed_sphere(Vec3d(0.0, 0.0, 0.0), 1.0)
    var rep_unsup_sph = fillet_trimmed_edge_v6(sph, 0, 1, 0.1)
    assert_true(not rep_unsup_sph.success)
    assert_true(rep_unsup_sph.error_msg.byte_length() > 0)

    print(
        "[PASS] Test 10 R5 hardening | 45-deg cone shell V=",
        rep_cone.volume,
        " exact=",
        v_shell_cone_exact,
        " rel_err=",
        cone_rel_err,
        " | bored_box shell V=",
        rep_bored.volume,
        " exact=",
        v_bored_shell_exact,
        " rel_err=",
        bored_rel_err,
        " open=",
        rep_bored.open_edges,
        " | fillet failure guards=6/6 rejected cleanly",
    )


def test_fillet_general_pairs_and_corner_chain() raises:
    """Test 11: Plane-Plane (box + oblique), Plane-Cone frustum, Plane-NURBS saddle, and 3-edge corner chain."""
    # --- (a) Plane-Plane Box edge fillet (orthogonal 90 deg) + Oblique dihedral prism ---
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var top_fi = -1
    var px_fi = -1
    var py_fi = -1
    for fi in range(len(box.faces)):
        var n = box.faces[fi].eval_d2(0.0, 0.0).normal
        if n.z > 0.9:
            top_fi = fi
        elif n.x > 0.9:
            px_fi = fi
        elif n.y > 0.9:
            py_fi = fi
    assert_true(top_fi >= 0 and px_fi >= 0 and py_fi >= 0)

    var r_pp = 0.25
    var rep_pp = fillet_trimmed_edge_v6(box, top_fi, px_fi, r_pp, 33, 9)
    assert_true(rep_pp.success)
    assert_true(rep_pp.used_gpu)
    assert_true(rep_pp.gpu_max_diff < 1.0e-4)
    assert_true(rep_pp.max_g0 < 1.0e-9)
    assert_true(rep_pp.max_g1_deg < 1.0e-4)
    assert_true(rep_pp.max_g2_pct < 1.0e-6)
    assert_equal(rep_pp.open_edges, 0)
    assert_equal(rep_pp.non_manifold, 0)

    var v_pp_exact = 8.0 - (1.0 - _PI * 0.25) * r_pp * r_pp * 2.0
    var pp_rel_err = abs(rep_pp.volume - v_pp_exact) / v_pp_exact
    assert_true(pp_rel_err < 0.005)

    # Oblique dihedral trapezoidal prism (side faces meet at acute/obtuse dihedral angles)
    var trap_prof = List[UVVec2d]()
    trap_prof.append(UVVec2d(-1.5, -1.0))
    trap_prof.append(UVVec2d(1.5, -1.0))
    trap_prof.append(UVVec2d(0.8, 1.0))
    trap_prof.append(UVVec2d(-0.8, 1.0))
    var prism = make_trimmed_extrude(trap_prof, 2.0)
    var m_prism_orig = tessellate_trimmed_brep_watertight(prism, 0.01)
    # Find two adjacent slanted vertical side walls (oblique dihedral angle!)
    var side_a = -1
    var side_b = -1
    for fi in range(len(prism.faces)):
        var nf_a = prism.faces[fi].eval_d2(0.0, 0.0).normal
        if abs(nf_a.z) > 0.5:
            continue
        for fj in range(fi + 1, len(prism.faces)):
            var nf_b = prism.faces[fj].eval_d2(0.0, 0.0).normal
            if abs(nf_b.z) > 0.5:
                continue
            var d = abs(nf_a.dot(nf_b))
            if d > 0.1 and d < 0.9:
                side_a = fi
                side_b = fj
                break
        if side_a >= 0:
            break
    assert_true(side_a >= 0 and side_b >= 0)
    var rep_oblique = fillet_trimmed_edge_v6(prism, side_a, side_b, 0.2, 33, 9)
    assert_true(rep_oblique.success)
    assert_true(rep_oblique.used_gpu)
    assert_true(rep_oblique.max_g2_pct < 1.0e-6)
    assert_equal(rep_oblique.open_edges, 0)
    assert_equal(rep_oblique.non_manifold, 0)
    assert_true(rep_oblique.volume > 0.0 and rep_oblique.volume < m_prism_orig.volume)

    # --- (b) Plane-Cone Frustum rim fillet & Plane-NURBS Saddle edge fillet ---
    var frustum = make_trimmed_cone(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.5, 1.0, 0.5)
    var m_frust_orig = tessellate_trimmed_brep_watertight(frustum, 0.01)
    var cone_wall_fi = -1
    var cone_top_fi = -1
    for fi in range(len(frustum.faces)):
        ref f = frustum.faces[fi]
        if f.use_nurbs:
            continue
        if f.analytic_surf.kind == SURFACE_CONE and cone_wall_fi < 0:
            cone_wall_fi = fi
        elif f.analytic_surf.kind == SURFACE_PLANE and f.eval_d2(0.0, 0.0).normal.z > 0.9:
            cone_top_fi = fi
    assert_true(cone_wall_fi >= 0 and cone_top_fi >= 0)

    var rep_cone = fillet_trimmed_edge_v6(frustum, cone_top_fi, cone_wall_fi, 0.15, 49, 9)
    assert_true(rep_cone.success)
    assert_true(rep_cone.used_gpu)
    assert_true(rep_cone.gpu_max_diff < 1.0e-4)
    assert_true(rep_cone.max_g0 < 1.0e-9)
    assert_true(rep_cone.max_g1_deg < 1.0e-4)
    assert_true(rep_cone.max_g2_pct < 1.0e-5)
    assert_equal(rep_cone.open_edges, 0)
    assert_equal(rep_cone.non_manifold, 0)
    assert_true(rep_cone.volume > 0.0 and rep_cone.volume < m_frust_orig.volume)

    # Plane-NURBS curved edge on `make_trimmed_nurbs_slab`
    var slab = make_trimmed_nurbs_slab(UVVec2d(-1.0, -1.0), UVVec2d(1.0, 1.0), -1.0, 1.0, 0.25)
    var m_slab_orig = tessellate_trimmed_brep_watertight(slab, 0.01)
    # face 1 = slab:top_nurbs (curved saddle), face 2 = slab:wall0 (planar -Y wall)
    var rep_pn = fillet_trimmed_edge_v6(slab, 2, 1, 0.20, 41, 9)
    assert_true(rep_pn.success)
    assert_true(rep_pn.used_gpu)
    assert_true(rep_pn.gpu_max_diff < 1.0e-4)
    assert_true(rep_pn.max_g0 < 1.0e-6)
    assert_true(rep_pn.max_g1_deg < 1.0e-2)
    assert_true(rep_pn.max_g2_pct < 1.0e-4)
    assert_equal(rep_pn.open_edges, 0)
    assert_equal(rep_pn.non_manifold, 0)
    assert_true(rep_pn.volume > 0.0 and rep_pn.volume < m_slab_orig.volume)

    # --- (c) `fillet_trimmed_edge_chain_v6` 3-Edge Corner Chain + Setback Corner Blend ---
    var r_ch = 0.25
    var chain_pairs = List[Tuple[Int, Int]]()
    chain_pairs.append((top_fi, px_fi))
    chain_pairs.append((top_fi, py_fi))
    chain_pairs.append((px_fi, py_fi))

    var rep_ch = fillet_trimmed_edge_chain_v6(box, chain_pairs, r_ch, 33)
    assert_true(rep_ch.success)
    assert_true(rep_ch.used_gpu)
    assert_true(rep_ch.gpu_max_diff < 1.0e-4)
    assert_true(rep_ch.max_g0 < 1.0e-9)
    assert_true(rep_ch.max_g1_deg < 1.0e-4)
    assert_true(rep_ch.max_g2_pct < 1.0e-5)
    assert_equal(rep_ch.open_edges, 0)
    assert_equal(rep_ch.non_manifold, 0)

    # Exact analytical volume for 3 concurrent edges of length L=2.0 meeting at 1 spherical octant corner:
    # V = L^3 - 3 * (1 - pi/4) * r^2 * (L - r) - (1 - pi/6) * r^3
    var v_ch_exact = (
        8.0
        - 3.0 * (1.0 - _PI * 0.25) * r_ch * r_ch * (2.0 - r_ch)
        - (1.0 - _PI / 6.0) * r_ch * r_ch * r_ch
    )
    var ch_rel_err = abs(rep_ch.volume - v_ch_exact) / v_ch_exact
    assert_true(ch_rel_err < 0.005)

    print(
        "[PASS] Test 11 general fillets & 3-way corner chain | Plane-Plane V=",
        rep_pp.volume,
        " (exact=",
        v_pp_exact,
        ", rel_err=",
        pp_rel_err,
        ", G2_%=",
        rep_pp.max_g2_pct,
        ") | Oblique open=",
        rep_oblique.open_edges,
        " G2_%=",
        rep_oblique.max_g2_pct,
        " | Plane-Cone V=",
        rep_cone.volume,
        " G2_%=",
        rep_cone.max_g2_pct,
        " open=",
        rep_cone.open_edges,
        " | Plane-NURBS V=",
        rep_pn.volume,
        " G2_%=",
        rep_pn.max_g2_pct,
        " open=",
        rep_pn.open_edges,
        " | 3-Corner Chain V=",
        rep_ch.volume,
        " (exact=",
        v_ch_exact,
        ", rel_err=",
        ch_rel_err,
        ", G2_%=",
        rep_ch.max_g2_pct,
        ", open=",
        rep_ch.open_edges,
        ", GPU=",
        rep_ch.used_gpu,
        ")",
    )


def test_r7_variable_unequal_curved_plate_draft() raises:
    """Test 12: Variable-radius fillet, unequal & mixed curved 3-way corners, plate-energy N-sided fill, and parting-line draft."""
    # --- 12a: Variable-radius fillet (r: 0.15 -> 0.35) on Box edge ---
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var top_fi = -1
    var px_fi = -1
    var py_fi = -1
    for fi in range(len(box.faces)):
        var n = box.faces[fi].eval_d2(0.0, 0.0).normal
        if n.z > 0.9:
            top_fi = fi
        elif n.x > 0.9:
            px_fi = fi
        elif n.y > 0.9:
            py_fi = fi
    assert_true(top_fi >= 0 and px_fi >= 0 and py_fi >= 0)

    var r_s = 0.15
    var r_e = 0.35
    var rep_var = fillet_trimmed_edge_variable_v6(box, top_fi, px_fi, r_s, r_e, True)
    assert_true(rep_var.success)
    assert_true(rep_var.used_gpu)
    assert_true(rep_var.gpu_max_diff < 1.0e-4)
    assert_equal(rep_var.open_edges, 0)
    assert_equal(rep_var.non_manifold, 0)
    assert_true(rep_var.max_g0 < 1.0e-6)
    assert_true(rep_var.max_g1_deg < 0.05)

    # Exact integral: V = 8.0 - (1 - pi/4) * int_0^2 r(s)^2 ds
    # For r(u) = r_s + dr*(3u^2 - 2u^3), int_0^1 r(u)^2 du = r_s^2 + r_s*dr + (13/35)*dr^2
    var dr = r_e - r_s
    var int_r2 = 2.0 * (r_s * r_s + r_s * dr + (13.0 / 35.0) * dr * dr)
    var v_var_exact = 8.0 - (1.0 - _PI * 0.25) * int_r2
    var var_rel_err = abs(rep_var.volume - v_var_exact) / v_var_exact
    assert_true(var_rel_err < 0.001)

    # Variable fillet invalid radius guards
    var rep_var_bad1 = fillet_trimmed_edge_variable_v6(box, top_fi, px_fi, -0.1, 0.3)
    var rep_var_bad2 = fillet_trimmed_edge_variable_v6(box, top_fi, px_fi, 0.1, 2.5)
    assert_true(not rep_var_bad1.success)
    assert_true(not rep_var_bad2.success)

    # --- 12b: Unequal-radius 3-edge corner (0.25, 0.20, 0.15) & Mixed Curved Plane-Plane-Cylinder 3-way corner ---
    var rep_uneq = fillet_trimmed_corner_unequal_v6(
        box, top_fi, px_fi, 0.25, px_fi, py_fi, 0.20, py_fi, top_fi, 0.15, True
    )
    assert_true(rep_uneq.success)
    assert_true(rep_uneq.used_gpu)
    assert_true(rep_uneq.gpu_max_diff < 1.0e-4)
    assert_equal(rep_uneq.open_edges, 0)
    assert_equal(rep_uneq.non_manifold, 0)
    assert_true(rep_uneq.max_g0 < 1.0e-6)
    assert_true(rep_uneq.max_g1_deg < 0.05)
    assert_true(rep_uneq.volume > 7.8 and rep_uneq.volume < 8.0)

    # Quarter-cylinder wedge (2 orthogonal planes + 1 cylindrical wall + top/bottom caps)
    var r_w = 1.5
    var h_w = 2.0
    var segs = List[ProfileSeg2D]()
    segs.append(ProfileSeg2D.line(UVVec2d(0.0, 0.0), UVVec2d(r_w, 0.0)))
    segs.append(ProfileSeg2D.arc(UVVec2d(0.0, 0.0), r_w, 0.0, _PI * 0.5))
    segs.append(ProfileSeg2D.line(UVVec2d(0.0, r_w), UVVec2d(0.0, 0.0)))
    var wedge = make_trimmed_extrude_profile(segs, h_w)
    var m_wedge_orig = tessellate_trimmed_brep_watertight(wedge, 0.01)
    assert_equal(m_wedge_orig.open_edges, 0)

    var w_top_fi = -1
    var w_wall_fi = -1
    var w_cyl_fi = -1
    for fi in range(len(wedge.faces)):
        ref f = wedge.faces[fi]
        if f.use_nurbs:
            continue
        if f.analytic_surf.kind == SURFACE_CYLINDER:
            w_cyl_fi = fi
        elif f.analytic_surf.kind == SURFACE_PLANE:
            var n = f.eval_d2(0.0, 0.0).normal
            if n.z > 0.9:
                w_top_fi = fi
            elif n.y < -0.9:
                w_wall_fi = fi
    assert_true(w_top_fi >= 0 and w_wall_fi >= 0 and w_cyl_fi >= 0)

    var rep_cc = fillet_trimmed_curved_corner_v6(wedge, w_top_fi, w_wall_fi, w_cyl_fi, 0.20, True)
    assert_true(rep_cc.success)
    assert_true(rep_cc.used_gpu)
    assert_true(rep_cc.gpu_max_diff < 1.0e-4)
    assert_equal(rep_cc.open_edges, 0)
    assert_equal(rep_cc.non_manifold, 0)
    assert_true(rep_cc.max_g0 < 1.0e-6)
    assert_true(rep_cc.max_g1_deg < 0.05)
    assert_true(rep_cc.volume > 0.0 and rep_cc.volume < m_wedge_orig.volume)

    # --- 12c: Plate-energy N-sided Class-A hole fill (5-sided curved hole + 2 interior constraints) ---
    var b_pts = List[List[Vec3]]()
    var b_norms = List[List[Vec3]]()
    var n_sides_pf = 5
    var pts_per_side = 5
    for s in range(n_sides_pf):
        var th0 = _TAU * Float64(s) / Float64(n_sides_pf)
        var th1 = _TAU * Float64((s + 1) % n_sides_pf) / Float64(n_sides_pf)
        var v0x = cos(th0)
        var v0y = sin(th0)
        var v1x = cos(th1)
        var v1y = sin(th1)
        var s_pts = List[Vec3]()
        var s_nrms = List[Vec3]()
        for k in range(pts_per_side):
            var t = Float64(k) / Float64(pts_per_side - 1)
            var x = v0x * (1.0 - t) + v1x * t
            var y = v0y * (1.0 - t) + v1y * t
            # Smooth curved Class-A dome: z = 0.25*(1 - 0.5*(x^2 + y^2)) + 0.06*x*y
            var z = 0.25 * (1.0 - 0.5 * (x * x + y * y)) + 0.06 * x * y
            var dz_dx = -0.25 * x + 0.06 * y
            var dz_dy = -0.25 * y + 0.06 * x
            var nlen = sqrt(dz_dx * dz_dx + dz_dy * dz_dy + 1.0)
            s_pts.append(Vec3(Float32(x), Float32(y), Float32(z)))
            s_nrms.append(
                Vec3(Float32(-dz_dx / nlen), Float32(-dz_dy / nlen), Float32(1.0 / nlen))
            )
        b_pts.append(s_pts^)
        b_norms.append(s_nrms^)

    var int_pts = List[Vec3]()
    var ix0 = 0.15
    var iy0 = 0.10
    var iz0 = 0.25 * (1.0 - 0.5 * (ix0 * ix0 + iy0 * iy0)) + 0.06 * ix0 * iy0 + 0.08
    var ix1 = -0.20
    var iy1 = -0.15
    var iz1 = 0.25 * (1.0 - 0.5 * (ix1 * ix1 + iy1 * iy1)) + 0.06 * ix1 * iy1 - 0.05
    int_pts.append(Vec3(Float32(ix0), Float32(iy0), Float32(iz0)))
    int_pts.append(Vec3(Float32(ix1), Float32(iy1), Float32(iz1)))

    var pf = fill_n_sided_plate_energy_v6(b_pts, b_norms, int_pts, 9, 9)
    assert_true(pf.converged)
    assert_equal(pf.n_sides, 5)
    assert_true(pf.max_g0_err < 1.0e-5)
    assert_true(pf.max_g1_deg < 0.5)
    assert_true(pf.max_point_err < 1.0e-5)
    assert_true(pf.bending_energy < pf.baseline_energy)

    # --- 12d: Parting-line Draft (5 deg) on Box & Cylinder + invalid angle guards ---
    var draft_deg = 5.0
    var alpha_dr = draft_deg * _PI / 180.0
    var tan_dr = sin(alpha_dr) / cos(alpha_dr)

    var dr_box = draft_trimmed_solid_v6(
        box, Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, -1.0), draft_deg
    )
    assert_true(dr_box.success)
    assert_equal(dr_box.drafted_faces, 4)
    assert_equal(dr_box.open_edges, 0)
    assert_equal(dr_box.non_manifold_edges, 0)
    var a_box = 2.0
    var b_box = 2.0 - 4.0 * tan_dr
    var v_box_draft_exact = (2.0 / 3.0) * (a_box * a_box + a_box * b_box + b_box * b_box)
    var dr_box_rel_err = abs(dr_box.volume - v_box_draft_exact) / v_box_draft_exact
    assert_true(dr_box_rel_err < 0.001)

    var cyl_dr = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0, 2.0)
    var dr_cyl = draft_trimmed_solid_v6(
        cyl_dr, Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, 0.0), draft_deg
    )
    assert_true(dr_cyl.success)
    assert_equal(dr_cyl.open_edges, 0)
    assert_equal(dr_cyl.non_manifold_edges, 0)
    var cone_faces_found = 0
    for fi in range(len(dr_cyl.solid.faces)):
        ref f = dr_cyl.solid.faces[fi]
        if not f.use_nurbs and f.analytic_surf.kind == SURFACE_CONE:
            cone_faces_found += 1
            assert_true(abs(f.analytic_surf.half_angle - alpha_dr) < 1.0e-10)
    assert_true(cone_faces_found >= 2)
    var r0_c = 1.0
    var r1_c = 1.0 - 2.0 * tan_dr
    var v_cyl_draft_exact = (_PI / 3.0) * 2.0 * (r0_c * r0_c + r0_c * r1_c + r1_c * r1_c)
    var dr_cyl_rel_err = abs(dr_cyl.volume - v_cyl_draft_exact) / v_cyl_draft_exact
    assert_true(dr_cyl_rel_err < 0.001)

    # Invalid draft angle guards
    var dr_bad0 = draft_trimmed_solid_v6(box, Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, 0.0), 0.0)
    var dr_bad_neg = draft_trimmed_solid_v6(box, Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, 0.0), -5.0)
    var dr_bad_45 = draft_trimmed_solid_v6(box, Vec3(0.0, 0.0, 1.0), Vec3(0.0, 0.0, 0.0), 45.0)
    assert_true(not dr_bad0.success)
    assert_true(not dr_bad_neg.success)
    assert_true(not dr_bad_45.success)

    print(
        "[PASS] Test 12 R7-B long-tail | 12a VarFillet V=",
        rep_var.volume,
        " (exact=",
        v_var_exact,
        ", rel_err=",
        var_rel_err,
        ", G0=",
        rep_var.max_g0,
        ", G1_deg=",
        rep_var.max_g1_deg,
        ", open=",
        rep_var.open_edges,
        ", GPU=",
        rep_var.used_gpu,
        ") | 12b UneqCorner V=",
        rep_uneq.volume,
        " (open=",
        rep_uneq.open_edges,
        ", GPU=",
        rep_uneq.used_gpu,
        ") CurvedCorner V=",
        rep_cc.volume,
        " (open=",
        rep_cc.open_edges,
        ", GPU=",
        rep_cc.used_gpu,
        ") | 12c PlateFill5 G0=",
        pf.max_g0_err,
        " G1_deg=",
        pf.max_g1_deg,
        " PtErr=",
        pf.max_point_err,
        " E_plate=",
        pf.bending_energy,
        " < E_base=",
        pf.baseline_energy,
        " | 12d Draft5deg Box_err=",
        dr_box_rel_err,
        " Cyl->Cone_err=",
        dr_cyl_rel_err,
        " cones=",
        cone_faces_found,
    )


def main() raises:
    test_rolling_ball_plane_plane_convex_and_concave()
    test_rolling_ball_plane_cylinder_and_sphere_curved_spine()
    test_bilinear_and_bicubic_surfaces()
    test_spherical_three_corner()
    test_gregory_20pt_mismatched_twists()
    test_charrot_gregory_ngon_setback()
    test_brep_shell_thick_open_box_and_perforated_plate()
    test_fillet_trimmed_edge_v6_bore_and_tpipe()
    test_shell_trimmed_solid_v6_curved_and_clamped()
    test_r5_cone_parallel_shell_bored_box_and_fillet_guards()
    test_fillet_general_pairs_and_corner_chain()
    test_r7_variable_unequal_curved_plate_draft()
    print("=== ALL V6 FILLET, GREGORY & THICK SHELL TESTS PASSED ===")
