"""Comprehensive Verification Suite for Flint v6 Differential Geometry, NURBS, Trimmed Faces & SSI."""

from std.collections import List
from std.math import abs, cos, max, sin, sqrt
from std.testing import assert_equal, assert_false, assert_true

from flint.procedural.brep import Vec3d
from flint.procedural.geom_kernel import (
    GEOM_PI,
    GEOM_TAU,
    AnalyticSurf3D,
    CoEdge,
    Frame3d,
    NurbsCurve2D,
    NurbsCurve3D,
    NurbsSurface3D,
    PCurve2D,
    TrimmedFace,
    UVLoop,
    Vec2d,
    Vec4d,
    make_clamped_uniform_knots,
    nurbs_coons_patch,
    nurbs_gordon_surface,
    nurbs_loft_sections,
    vec3d_dist,
)
from flint.procedural.ssi_solver import (
    SSI_CURVE_CIRCLE,
    SSI_CURVE_ELLIPSE,
    SSI_CURVE_HYPERBOLA,
    SSI_CURVE_LINE,
    SSI_CURVE_NURBS,
    SSI_CURVE_PARABOLA,
    dupin_tangency_branches,
    intersect_analytic_surfaces,
    intersect_nurbs_surfaces,
    normal_cones_loop_free,
)


def _make_rational_test_surface() -> NurbsSurface3D:
    """Create a non-trivial rational bicubic NURBS surface with varying weights."""
    var ku = make_clamped_uniform_knots(4, 3)
    var kv = make_clamped_uniform_knots(4, 3)
    var pts = List[Vec3d]()
    var wts = List[Float64]()
    for i in range(4):
        var x = Float64(i) * 1.0 - 1.5
        for j in range(4):
            var y = Float64(j) * 1.0 - 1.5
            var z = 0.35 * sin(x * 0.9) + 0.25 * cos(y * 0.8) + 0.12 * x * y
            var w = 1.0 + 0.25 * Float64((i + 2 * j) % 3)
            pts.append(Vec3d(x, y, z))
            wts.append(w)
    return NurbsSurface3D.from_grid_weights(3, 3, ku, kv, 4, 4, pts, wts)


def _make_dome_nurbs(height: Float64, z_offset: Float64) -> NurbsSurface3D:
    """Smooth bicubic NURBS dome `z(x,y) ~ z_offset + height * (1 - r^2)` over `[-2, 2]^2`."""
    var ku = make_clamped_uniform_knots(5, 3)
    var kv = make_clamped_uniform_knots(5, 3)
    var pts = List[Vec3d]()
    for i in range(5):
        var x = -2.0 + Float64(i) * 1.0
        for j in range(5):
            var y = -2.0 + Float64(j) * 1.0
            var r2 = (x * x + y * y) * 0.25
            var z = z_offset + height * (1.0 - r2)
            pts.append(Vec3d(x, y, z))
    return NurbsSurface3D.from_grid(3, 3, ku, kv, 5, 5, pts)


def _make_wave_nurbs() -> NurbsSurface3D:
    """Curved bicubic NURBS wave surface over `[-2, 2]^2`."""
    var ku = make_clamped_uniform_knots(4, 3)
    var kv = make_clamped_uniform_knots(4, 3)
    var pts = List[Vec3d]()
    for i in range(4):
        var x = -2.0 + Float64(i) * (4.0 / 3.0)
        for j in range(4):
            var y = -2.0 + Float64(j) * (4.0 / 3.0)
            var z = 0.25 * x - 0.15 * y + 0.3 * sin(0.7 * x)
            pts.append(Vec3d(x, y, z))
    return NurbsSurface3D.from_grid(3, 3, ku, kv, 4, 4, pts)


def test_nurbs_curve_d1_d2_and_boehm() raises:
    # Exact rational quadratic circle arc of radius 2.5
    var circ = NurbsCurve3D.make_circle_arc(
        Frame3d.from_origin_z(Vec3d(1.0, -0.5, 0.25), Vec3d(0.0, 0.0, 1.0)),
        2.5,
        0.0,
        GEOM_TAU,
    )
    # Also construct a weighted non-uniform cubic NURBS curve
    var knots = List[Float64]()
    knots.append(0.0)
    knots.append(0.0)
    knots.append(0.0)
    knots.append(0.0)
    knots.append(0.35)
    knots.append(0.72)
    knots.append(1.0)
    knots.append(1.0)
    knots.append(1.0)
    knots.append(1.0)
    var pts = List[Vec3d]()
    pts.append(Vec3d(0.0, 0.0, 0.0))
    pts.append(Vec3d(0.5, 1.2, 0.4))
    pts.append(Vec3d(1.4, 1.8, -0.3))
    pts.append(Vec3d(2.3, 0.9, 0.7))
    pts.append(Vec3d(3.1, -0.4, 1.1))
    pts.append(Vec3d(4.0, 0.2, 0.5))
    var wts = List[Float64]()
    wts.append(1.0)
    wts.append(1.4)
    wts.append(0.75)
    wts.append(1.8)
    wts.append(0.9)
    wts.append(1.0)
    var crv = NurbsCurve3D.from_points_weights(3, knots, pts, wts)

    # 1. Verify D1 & D2 against 4th-order central differences (< 1e-9)
    var h = 1.0e-4
    var test_us = List[Float64]()
    test_us.append(0.12)
    test_us.append(0.28)
    test_us.append(0.51)
    test_us.append(0.83)

    for k in range(len(test_us)):
        var u = test_us[k]
        var ev = crv.eval_d2(u)
        var pm2 = crv.eval_point(u - 2.0 * h)
        var pm1 = crv.eval_point(u - h)
        var pp1 = crv.eval_point(u + h)
        var pp2 = crv.eval_point(u + 2.0 * h)
        var d1_fd = (pm2 - pm1 * 8.0 + pp1 * 8.0 - pp2) * (1.0 / (12.0 * h))
        var d2_fd = (
            crv.eval_d2(u - 2.0 * h).d1
            - crv.eval_d2(u - h).d1 * 8.0
            + crv.eval_d2(u + h).d1 * 8.0
            - crv.eval_d2(u + 2.0 * h).d1
        ) * (1.0 / (12.0 * h))
        assert_true(vec3d_dist(ev.d1, d1_fd) < 1.0e-9)
        assert_true(vec3d_dist(ev.d2, d2_fd) < 1.0e-9)

        # Also verify circle arc exact radius and curvature = 1 / 2.5 = 0.4
        var cev = circ.eval_d2(u)
        var rad = vec3d_dist(cev.p, Vec3d(1.0, -0.5, 0.25))
        assert_true(abs(rad - 2.5) < 1.0e-13)
        assert_true(abs(cev.curvature() - 0.4) < 1.0e-11)

    # 2. Verify Boehm knot insertion & knot refinement geometric invariance (< 1e-13)
    var ins1 = crv.insert_knot(0.5, 1)
    var ins2 = ins1.insert_knot(0.5, 2)
    var extra = List[Float64]()
    extra.append(0.15)
    extra.append(0.5)
    extra.append(0.85)
    var ref_crv = crv.refine_knots(extra)
    var elev_crv = crv.elevate_degree(5)

    for s in range(41):
        var u = Float64(s) / 40.0
        var p0 = crv.eval_point(u)
        assert_true(vec3d_dist(p0, ins1.eval_point(u)) < 1.0e-13)
        assert_true(vec3d_dist(p0, ins2.eval_point(u)) < 1.0e-13)
        assert_true(vec3d_dist(p0, ref_crv.eval_point(u)) < 1.0e-13)
        assert_true(vec3d_dist(p0, elev_crv.eval_point(u)) < 1.0e-12)

    # 3. Verify Newton point projection onto curve
    var target_u = 0.617
    var target_ev = crv.eval_d2(target_u)
    var n_perp = target_ev.d1.cross(Vec3d(0.0, 0.0, 1.0))
    n_perp = n_perp * (0.15 / n_perp.length())
    var query = target_ev.p + n_perp
    var proj = crv.project_point(query)
    assert_true(abs(proj.u - target_u) < 1.0e-10)
    assert_true(abs(proj.dist - 0.15) < 1.0e-10)
    print("[PASS] test_nurbs_curve_d1_d2_and_boehm")


def test_nurbs_surface_d1_d2_and_bezier() raises:
    var surf = _make_rational_test_surface()
    var h = 1.0e-4

    # Verify exact rational surface D1 (du, dv) and D2 (duu, duv, dvv) < 1e-9
    var us = List[Float64]()
    us.append(0.23)
    us.append(0.57)
    us.append(0.81)
    for iu in range(len(us)):
        var u = us[iu]
        for iv in range(len(us)):
            var v = us[iv]
            var ev = surf.eval_d2(u, v)

            var pu_m2 = surf.eval_point(u - 2.0 * h, v)
            var pu_m1 = surf.eval_point(u - h, v)
            var pu_p1 = surf.eval_point(u + h, v)
            var pu_p2 = surf.eval_point(u + 2.0 * h, v)
            var du_fd = (pu_m2 - pu_m1 * 8.0 + pu_p1 * 8.0 - pu_p2) * (
                1.0 / (12.0 * h)
            )
            var duu_fd = (
                surf.eval_d2(u - 2.0 * h, v).du
                - surf.eval_d2(u - h, v).du * 8.0
                + surf.eval_d2(u + h, v).du * 8.0
                - surf.eval_d2(u + 2.0 * h, v).du
            ) * (1.0 / (12.0 * h))

            var pv_m2 = surf.eval_point(u, v - 2.0 * h)
            var pv_m1 = surf.eval_point(u, v - h)
            var pv_p1 = surf.eval_point(u, v + h)
            var pv_p2 = surf.eval_point(u, v + 2.0 * h)
            var dv_fd = (pv_m2 - pv_m1 * 8.0 + pv_p1 * 8.0 - pv_p2) * (
                1.0 / (12.0 * h)
            )
            var dvv_fd = (
                surf.eval_d2(u, v - 2.0 * h).dv
                - surf.eval_d2(u, v - h).dv * 8.0
                + surf.eval_d2(u, v + h).dv * 8.0
                - surf.eval_d2(u, v + 2.0 * h).dv
            ) * (1.0 / (12.0 * h))

            var duv_fd = (
                surf.eval_d2(u, v - 2.0 * h).du
                - surf.eval_d2(u, v - h).du * 8.0
                + surf.eval_d2(u, v + h).du * 8.0
                - surf.eval_d2(u, v + 2.0 * h).du
            ) * (1.0 / (12.0 * h))

            assert_true(vec3d_dist(ev.du, du_fd) < 1.0e-9)
            assert_true(vec3d_dist(ev.dv, dv_fd) < 1.0e-9)
            assert_true(vec3d_dist(ev.duu, duu_fd) < 1.0e-9)
            assert_true(vec3d_dist(ev.dvv, dvv_fd) < 1.0e-9)
            assert_true(vec3d_dist(ev.duv, duv_fd) < 1.0e-9)

    # Verify insert_knot_u, insert_knot_v, and decompose_bezier exactness (< 1e-13)
    var s_ref = surf.insert_knot_u(0.45, 1).insert_knot_v(0.62, 1)
    var patches = s_ref.decompose_bezier()
    assert_equal(len(patches), 4)

    for p_idx in range(len(patches)):
        var bp = patches[p_idx].copy()
        for iu in range(5):
            var ls = Float64(iu) / 4.0
            var u = bp.u0 + (bp.u1 - bp.u0) * ls
            for iv in range(5):
                var lt = Float64(iv) / 4.0
                var v = bp.v0 + (bp.v1 - bp.v0) * lt
                var p_orig = surf.eval_point(u, v)
                var p_ref = s_ref.eval_point(u, v)
                var p_bez = bp.eval_local(ls, lt)
                assert_true(vec3d_dist(p_orig, p_ref) < 1.0e-13)
                assert_true(vec3d_dist(p_orig, p_bez) < 1.0e-13)
                # Verify normal lies inside Gauss-map normal cone!
                var ev = surf.eval_d2(u, v)
                var c = ev.normal.dot(bp.cone_axis)
                assert_true(c >= cos(bp.cone_half_angle) - 1.0e-6)

    # Verify 2D Newton point projection onto surface
    var q_ev = surf.eval_d2(0.41, 0.67)
    var query = q_ev.p + q_ev.normal * 0.2
    var proj = surf.project_point(query)
    assert_true(abs(proj.uv.u - 0.41) < 1.0e-9)
    assert_true(abs(proj.uv.v - 0.67) < 1.0e-9)
    assert_true(abs(proj.dist - 0.2) < 1.0e-9)
    print("[PASS] test_nurbs_surface_d1_d2_and_bezier")


def test_constructive_nurbs_loft_coons_gordon() raises:
    # 1. Coons patch boundary interpolation (< 1e-12)
    var k3 = make_clamped_uniform_knots(4, 3)
    var p_u0 = List[Vec3d]()
    p_u0.append(Vec3d(0.0, 0.0, 0.0))
    p_u0.append(Vec3d(1.0, 0.0, 0.6))
    p_u0.append(Vec3d(2.0, 0.0, -0.3))
    p_u0.append(Vec3d(3.0, 0.0, 0.2))
    var c_u0 = NurbsCurve3D.from_points(3, k3, p_u0)

    var p_u1 = List[Vec3d]()
    p_u1.append(Vec3d(0.0, 2.0, 0.4))
    p_u1.append(Vec3d(1.0, 2.0, -0.2))
    p_u1.append(Vec3d(2.0, 2.0, 0.9))
    p_u1.append(Vec3d(3.0, 2.0, 0.1))
    var c_u1 = NurbsCurve3D.from_points(3, k3, p_u1)

    var k2 = make_clamped_uniform_knots(3, 2)
    var p_v0 = List[Vec3d]()
    p_v0.append(Vec3d(0.0, 0.0, 0.0))
    p_v0.append(Vec3d(-0.3, 1.0, 0.8))
    p_v0.append(Vec3d(0.0, 2.0, 0.4))
    var c_v0 = NurbsCurve3D.from_points(2, k2, p_v0)

    var p_v1 = List[Vec3d]()
    p_v1.append(Vec3d(3.0, 0.0, 0.2))
    p_v1.append(Vec3d(3.4, 1.0, -0.5))
    p_v1.append(Vec3d(3.0, 2.0, 0.1))
    var c_v1 = NurbsCurve3D.from_points(2, k2, p_v1)

    var coons = nurbs_coons_patch(c_u0, c_u1, c_v0, c_v1)
    for s in range(25):
        var t = Float64(s) / 24.0
        assert_true(vec3d_dist(coons.eval_point(t, 0.0), c_u0.eval_point(t)) < 1.0e-12)
        assert_true(vec3d_dist(coons.eval_point(t, 1.0), c_u1.eval_point(t)) < 1.0e-12)
        assert_true(vec3d_dist(coons.eval_point(0.0, t), c_v0.eval_point(t)) < 1.0e-12)
        assert_true(vec3d_dist(coons.eval_point(1.0, t), c_v1.eval_point(t)) < 1.0e-12)

    # 2. Loft sections exact interpolation
    var sections = List[NurbsCurve3D]()
    for k in range(4):
        var y = Float64(k) * 1.2
        var sp = List[Vec3d]()
        sp.append(Vec3d(0.0, y, 0.2 * Float64(k)))
        sp.append(Vec3d(1.0, y, 0.5 + 0.3 * sin(Float64(k))))
        sp.append(Vec3d(2.0, y, -0.2 + 0.25 * cos(Float64(k))))
        sp.append(Vec3d(3.0, y, 0.1 * Float64(k)))
        sections.append(NurbsCurve3D.from_points(3, k3, sp))

    var loft = nurbs_loft_sections(sections, 3)
    # First and last sections lie at v = 0 and v = 1 exactly
    for s in range(17):
        var u = Float64(s) / 16.0
        assert_true(
            vec3d_dist(loft.eval_point(u, 0.0), sections[0].eval_point(u)) < 1.0e-12
        )
        assert_true(
            vec3d_dist(loft.eval_point(u, 1.0), sections[3].eval_point(u)) < 1.0e-12
        )

    # 3. Gordon surface 3x3 curve network interpolation (< 1e-12)
    # Use a polynomial target surface z(u,v) = sin-like cubic + cross term to build exact intersecting curves
    var u_params = List[Float64]()
    u_params.append(0.0)
    u_params.append(0.5)
    u_params.append(1.0)
    var v_params = List[Float64]()
    v_params.append(0.0)
    v_params.append(0.5)
    v_params.append(1.0)

    var u_curves = List[NurbsCurve3D]()
    for k in range(3):
        var vk = v_params[k]
        var qpts = List[Vec3d]()
        qpts.append(Vec3d(0.0, vk * 2.0, vk * vk * 0.5))
        qpts.append(Vec3d(1.5, vk * 2.0, 0.6 + vk * 0.4 + vk * vk * 0.5))
        qpts.append(Vec3d(3.0, vk * 2.0, 0.2 + vk * 0.8 + vk * vk * 0.5))
        u_curves.append(NurbsCurve3D.from_points(2, k2, qpts))

    var v_curves = List[NurbsCurve3D]()
    for l in range(3):
        var ul = u_params[l]
        var p0 = u_curves[0].eval_point(ul)
        var pm = u_curves[1].eval_point(ul)
        var p2 = u_curves[2].eval_point(ul)
        # Quadratic Bezier with midpoint pm has middle ctrl point = 2*pm - 0.5*(p0+p2)
        var p1 = pm * 2.0 - (p0 + p2) * 0.5
        var qpts = List[Vec3d]()
        qpts.append(p0)
        qpts.append(p1)
        qpts.append(p2)
        v_curves.append(NurbsCurve3D.from_points(2, k2, qpts))

    var gordon = nurbs_gordon_surface(u_curves, v_params, v_curves, u_params, 2, 2)
    for k in range(3):
        for s in range(13):
            var t = Float64(s) / 12.0
            assert_true(
                vec3d_dist(
                    gordon.eval_point(t, v_params[k]), u_curves[k].eval_point(t)
                )
                < 1.0e-12
            )
            assert_true(
                vec3d_dist(
                    gordon.eval_point(u_params[k], t), v_curves[k].eval_point(t)
                )
                < 1.0e-12
            )
    print("[PASS] test_constructive_nurbs_loft_coons_gordon")


def test_analytic_surfaces_and_trimmed_face() raises:
    # 1. Verify AnalyticSurf3D eval_d2 & project across all 5 canonical primitives
    var sphere = AnalyticSurf3D.make_sphere(Vec3d(1.0, 2.0, -1.0), 3.0)
    var sev = sphere.eval_d2(0.7, 0.4)
    assert_true(abs(sev.gauss_k - (1.0 / 9.0)) < 1.0e-12)
    assert_true(abs(abs(sev.mean_h) - (1.0 / 3.0)) < 1.0e-12)
    var sproj = sphere.project(sev.p)
    assert_true(vec3d_dist(sphere.eval_point(sproj.u, sproj.v), sev.p) < 1.0e-12)

    var cyl = AnalyticSurf3D.make_cylinder(
        Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 2.0
    )
    var cev = cyl.eval_d2(1.1, 2.5)
    assert_true(abs(cev.gauss_k) < 1.0e-12)
    assert_true(abs(abs(cev.mean_h) - 0.25) < 1.0e-12)

    var torus = AnalyticSurf3D.make_torus(
        Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 4.0, 1.0
    )
    var tev = torus.eval_d2(0.5, 0.0)  # Outer equator: K = 1 / (r * (R + r)) = 1/5
    assert_true(abs(tev.gauss_k - 0.2) < 1.0e-12)
    var tproj = torus.project(tev.p)
    assert_true(vec3d_dist(torus.eval_point(tproj.u, tproj.v), tev.p) < 1.0e-12)

    var cone = AnalyticSurf3D.make_cone(
        Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0, 0.4
    )
    var knev = cone.eval_d2(0.9, 1.5)
    assert_true(abs(knev.gauss_k) < 1.0e-12)
    var knproj = cone.project(knev.p)
    assert_true(vec3d_dist(cone.eval_point(knproj.u, knproj.v), knev.p) < 1.0e-12)

    # 2. Verify TrimmedFace UV point-in-face winding test with inner hole + same_parameter
    var plane = AnalyticSurf3D.make_plane_frame(
        Frame3d(
            Vec3d(0.0, 0.0, 1.5),
            Vec3d(1.0, 0.0, 0.0),
            Vec3d(0.0, 1.0, 0.0),
            Vec3d(0.0, 0.0, 1.0),
        )
    )
    var face = TrimmedFace(plane, True)

    # Outer square [0, 4] x [0, 4] (CCW)
    var outer = UVLoop(True)
    var sq_pts = List[Vec2d]()
    sq_pts.append(Vec2d(0.0, 0.0))
    sq_pts.append(Vec2d(4.0, 0.0))
    sq_pts.append(Vec2d(4.0, 4.0))
    sq_pts.append(Vec2d(0.0, 4.0))
    for i in range(4):
        var a = sq_pts[i]
        var b = sq_pts[(i + 1) % 4]
        var pc = PCurve2D(NurbsCurve2D.make_line(a, b))
        var c3 = NurbsCurve3D.make_line(
            plane.eval_point(a.u, a.v), plane.eval_point(b.u, b.v)
        )
        outer.add_coedge(CoEdge(i, c3, pc, True))
    face.set_outer_loop(outer)

    # Inner circular hole centered at (2, 2), radius 0.8 (CW via same_sense=False)
    var hole = UVLoop(False)
    var pc_hole = PCurve2D(
        NurbsCurve2D.make_circle_arc(Vec2d(2.0, 2.0), 0.8, 0.0, GEOM_TAU)
    )
    var c3_hole = NurbsCurve3D.make_circle_arc(
        Frame3d(
            Vec3d(2.0, 2.0, 1.5),
            Vec3d(1.0, 0.0, 0.0),
            Vec3d(0.0, 1.0, 0.0),
            Vec3d(0.0, 0.0, 1.0),
        ),
        0.8,
        0.0,
        GEOM_TAU,
    )
    hole.add_coedge(CoEdge(10, c3_hole, pc_hole, False))
    face.add_inner_loop(hole)

    # Point inside outer & outside hole -> True
    assert_true(face.contains_uv(Vec2d(0.5, 0.5)))
    assert_true(face.contains_uv(Vec2d(3.5, 2.0)))
    # Point inside inner hole -> False
    assert_false(face.contains_uv(Vec2d(2.0, 2.0)))
    assert_false(face.contains_uv(Vec2d(2.4, 2.3)))
    # Point outside outer square -> False
    assert_false(face.contains_uv(Vec2d(-0.2, 2.0)))
    assert_false(face.contains_uv(Vec2d(4.5, 3.0)))

    # Same-parameter check: exact match (< 1e-12)
    var dev = face.same_parameter_deviation(32)
    assert_true(dev < 1.0e-12)
    assert_true(face.check_same_parameter(1.0e-6))
    print("[PASS] test_analytic_surfaces_and_trimmed_face")


def test_analytic_ssi_all_pairs() raises:
    # 1. Plane-Plane -> Line
    var pl1 = AnalyticSurf3D.make_plane(Vec3d(0.0, 0.0, 1.0), Vec3d(0.0, 0.0, 1.0))
    var pl2 = AnalyticSurf3D.make_plane(Vec3d(2.0, 0.0, 0.0), Vec3d(1.0, 0.0, 1.0))
    var r_pp = intersect_analytic_surfaces(pl1, pl2)
    assert_equal(len(r_pp.curves), 1)
    assert_equal(r_pp.curves[0].kind, SSI_CURVE_LINE)
    for k in range(5):
        var pt = r_pp.curves[0].eval_point(Float64(k - 2) * 1.5)
        assert_true(pl1.distance_to_point(pt) < 1.0e-12)
        assert_true(pl2.distance_to_point(pt) < 1.0e-12)

    # 2. Plane-Sphere -> Circle
    var sp_a = AnalyticSurf3D.make_sphere(Vec3d(0.0, 0.0, 0.0), 5.0)
    var pl_s = AnalyticSurf3D.make_plane(Vec3d(0.0, 0.0, 3.0), Vec3d(0.0, 0.0, 1.0))
    var r_ps = intersect_analytic_surfaces(pl_s, sp_a)
    assert_equal(len(r_ps.curves), 1)
    assert_equal(r_ps.curves[0].kind, SSI_CURVE_CIRCLE)
    assert_true(abs(r_ps.curves[0].param_a - 4.0) < 1.0e-12)

    # 3. Sphere-Sphere -> Circle (centers (0,0,0) R=5 and (6,0,0) R=5 -> x=3, r=4)
    var sp_b = AnalyticSurf3D.make_sphere(Vec3d(6.0, 0.0, 0.0), 5.0)
    var r_ss = intersect_analytic_surfaces(sp_a, sp_b)
    assert_equal(len(r_ss.curves), 1)
    assert_equal(r_ss.curves[0].kind, SSI_CURVE_CIRCLE)
    assert_true(abs(r_ss.curves[0].param_a - 4.0) < 1.0e-12)
    assert_true(vec3d_dist(r_ss.curves[0].frame.origin, Vec3d(3.0, 0.0, 0.0)) < 1.0e-12)
    for k in range(16):
        var t = GEOM_TAU * Float64(k) / 16.0
        var pt = r_ss.curves[0].eval_point(t)
        assert_true(sp_a.distance_to_point(pt) < 1.0e-12)
        assert_true(sp_b.distance_to_point(pt) < 1.0e-12)

    # 4. Plane-Cylinder: tilted ellipse, 2 parallel lines, circle
    var cyl_z = AnalyticSurf3D.make_cylinder(
        Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 2.0
    )
    # Tilted plane at 30 degrees (cos = sqrt(3)/2 -> a = 2 / (sqrt(3)/2) = 4/sqrt(3), b = 2)
    var pl_tilt = AnalyticSurf3D.make_plane(
        Vec3d(0.0, 0.0, 1.0), Vec3d(0.5, 0.0, sqrt(3.0) * 0.5)
    )
    var r_pc_ell = intersect_analytic_surfaces(pl_tilt, cyl_z)
    assert_equal(len(r_pc_ell.curves), 1)
    assert_equal(r_pc_ell.curves[0].kind, SSI_CURVE_ELLIPSE)
    assert_true(abs(r_pc_ell.curves[0].param_a - (4.0 / sqrt(3.0))) < 1.0e-12)
    assert_true(abs(r_pc_ell.curves[0].param_b - 2.0) < 1.0e-12)
    for k in range(24):
        var t = GEOM_TAU * Float64(k) / 24.0
        var pt = r_pc_ell.curves[0].eval_point(t)
        assert_true(pl_tilt.distance_to_point(pt) < 1.0e-12)
        assert_true(cyl_z.distance_to_point(pt) < 1.0e-12)

    # Plane parallel to cylinder axis -> 2 lines
    var pl_par = AnalyticSurf3D.make_plane(Vec3d(1.0, 0.0, 0.0), Vec3d(1.0, 0.0, 0.0))
    var r_pc_lines = intersect_analytic_surfaces(pl_par, cyl_z)
    assert_equal(len(r_pc_lines.curves), 2)
    assert_equal(r_pc_lines.curves[0].kind, SSI_CURVE_LINE)
    assert_equal(r_pc_lines.curves[1].kind, SSI_CURVE_LINE)

    # 5. Plane-Cone: Circle, Ellipse, Parabola, Hyperbola (cone half-angle = pi/6 = 30 deg)
    var cone = AnalyticSurf3D.make_cone(
        Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.0, GEOM_PI / 6.0
    )
    # Circle
    var pl_cc = AnalyticSurf3D.make_plane(Vec3d(0.0, 0.0, 2.0), Vec3d(0.0, 0.0, 1.0))
    var r_cc = intersect_analytic_surfaces(pl_cc, cone)
    assert_equal(len(r_cc.curves), 1)
    assert_equal(r_cc.curves[0].kind, SSI_CURVE_CIRCLE)
    # Ellipse (angle theta = 15 deg < 60 deg -> cos(15) > sin(30)=0.5)
    var pl_ce = AnalyticSurf3D.make_plane(
        Vec3d(0.0, 0.0, 2.0), Vec3d(sin(GEOM_PI / 12.0), 0.0, cos(GEOM_PI / 12.0))
    )
    var r_ce = intersect_analytic_surfaces(pl_ce, cone)
    assert_equal(len(r_ce.curves), 1)
    assert_equal(r_ce.curves[0].kind, SSI_CURVE_ELLIPSE)
    for k in range(16):
        var pt = r_ce.curves[0].eval_point(GEOM_TAU * Float64(k) / 16.0)
        assert_true(pl_ce.distance_to_point(pt) < 1.0e-11)
        assert_true(cone.distance_to_point(pt) < 1.0e-11)
    # Parabola (cos(theta) == sin(30 deg) == 0.5 -> theta = 60 deg)
    var pl_cp = AnalyticSurf3D.make_plane(
        Vec3d(0.0, 0.0, 2.0), Vec3d(sqrt(3.0) * 0.5, 0.0, 0.5)
    )
    var r_cp = intersect_analytic_surfaces(pl_cp, cone)
    assert_equal(len(r_cp.curves), 1)
    assert_equal(r_cp.curves[0].kind, SSI_CURVE_PARABOLA)
    for k in range(-4, 5):
        var pt = r_cp.curves[0].eval_point(Float64(k) * 0.5)
        assert_true(pl_cp.distance_to_point(pt) < 1.0e-11)
        assert_true(cone.distance_to_point(pt) < 1.0e-11)
    # Hyperbola (vertical plane x = 1 -> cos(theta) = 0 < 0.5 -> 2 branches)
    var pl_ch = AnalyticSurf3D.make_plane(Vec3d(1.0, 0.0, 0.0), Vec3d(1.0, 0.0, 0.0))
    var r_ch = intersect_analytic_surfaces(pl_ch, cone)
    assert_equal(len(r_ch.curves), 2)
    assert_equal(r_ch.curves[0].kind, SSI_CURVE_HYPERBOLA)
    assert_equal(r_ch.curves[1].kind, SSI_CURVE_HYPERBOLA)
    for b in range(2):
        for k in range(-3, 4):
            var pt = r_ch.curves[b].eval_point(Float64(k) * 0.3)
            assert_true(pl_ch.distance_to_point(pt) < 1.0e-11)
            assert_true(cone.distance_to_point(pt) < 1.0e-11)

    # 6. Equal-Radius Intersecting Cylinder-Cylinder -> Dual Ellipses!
    var cyl_x = AnalyticSurf3D.make_cylinder(
        Vec3d(0.0, 0.0, 0.0), Vec3d(1.0, 0.0, 0.0), 2.0
    )
    var r_cc2 = intersect_analytic_surfaces(cyl_z, cyl_x)
    assert_equal(len(r_cc2.curves), 2)
    assert_equal(r_cc2.curves[0].kind, SSI_CURVE_ELLIPSE)
    assert_equal(r_cc2.curves[1].kind, SSI_CURVE_ELLIPSE)
    # Orthogonal cylinders R=2: semi-major = 2*sqrt(2), semi-minor = 2
    assert_true(abs(r_cc2.curves[0].param_a - 2.0 * sqrt(2.0)) < 1.0e-12)
    assert_true(abs(r_cc2.curves[0].param_b - 2.0) < 1.0e-12)
    for b in range(2):
        for k in range(24):
            var pt = r_cc2.curves[b].eval_point(GEOM_TAU * Float64(k) / 24.0)
            assert_true(cyl_z.distance_to_point(pt) < 1.0e-12)
            assert_true(cyl_x.distance_to_point(pt) < 1.0e-12)

    # 7. Unequal / Skew Cylinder-Cylinder -> Discriminant Viviani Branch Solver
    var cyl_small = AnalyticSurf3D.make_cylinder(
        Vec3d(0.0, 0.25, 0.0), Vec3d(1.0, 0.0, 0.0), 1.0
    )
    var r_cc_skew = intersect_analytic_surfaces(cyl_z, cyl_small)
    assert_equal(len(r_cc_skew.curves), 2)
    for b in range(2):
        assert_true(r_cc_skew.curves[b].max_surface_residual < 1.0e-6)
        for k in range(len(r_cc_skew.curves[b].points)):
            var pt = r_cc_skew.curves[b].points[k]
            assert_true(cyl_z.distance_to_point(pt) < 1.0e-12)
            assert_true(cyl_small.distance_to_point(pt) < 1.0e-12)

    # 8. Classic Viviani Cylinder-Sphere Curve (Sphere R=2 at origin, Cylinder R=1 centered at (1,0,0))
    var sp_viv = AnalyticSurf3D.make_sphere(Vec3d(0.0, 0.0, 0.0), 2.0)
    var cyl_viv = AnalyticSurf3D.make_cylinder(
        Vec3d(1.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0
    )
    var r_viv = intersect_analytic_surfaces(cyl_viv, sp_viv)
    assert_equal(len(r_viv.curves), 1)
    assert_equal(r_viv.curves[0].kind, SSI_CURVE_NURBS)
    assert_true(r_viv.curves[0].is_closed)
    assert_true(r_viv.curves[0].max_surface_residual < 1.0e-5)
    # Every exact sample point lies on BOTH sphere and cylinder to machine precision!
    for k in range(len(r_viv.curves[0].points)):
        var pt = r_viv.curves[0].points[k]
        assert_true(sp_viv.distance_to_point(pt) < 1.0e-12)
        assert_true(cyl_viv.distance_to_point(pt) < 1.0e-12)

    print("[PASS] test_analytic_ssi_all_pairs")


def test_nurbs_nurbs_4d_marching_and_dupin() raises:
    # 1. Open boundary-to-boundary curve: curved NURBS wave vs tilted NURBS plane
    var dome = _make_dome_nurbs(1.5, 0.0)
    var wave = _make_wave_nurbs()
    var tilt_plane = NurbsSurface3D.make_bilinear(
        Vec3d(-2.2, -2.2, -0.3),
        Vec3d(2.2, -2.2, 0.5),
        Vec3d(-2.2, 2.2, 0.2),
        Vec3d(2.2, 2.2, 1.0),
    )

    var res_open = intersect_nurbs_surfaces(wave, tilt_plane, 1.0e-9)
    assert_true(len(res_open.curves) >= 1)
    var crv0 = res_open.curves[0].copy()
    assert_true(len(crv0.points) >= 8)
    assert_false(crv0.is_closed)
    assert_true(crv0.max_surface_residual < 1.0e-9)
    assert_true(crv0.max_same_param_error < 1.0e-5)

    # Independent verification of 4D marched surface residual (< 1e-9) & dense same_parameter (< 1e-5)
    for k in range(len(crv0.points)):
        var pr1 = wave.project_point(crv0.points[k])
        var pr2 = tilt_plane.project_point(crv0.points[k])
        assert_true(pr1.dist < 1.0e-9)
        assert_true(pr2.dist < 1.0e-9)

    var max_sp_err = 0.0
    for k in range(65):
        var t = Float64(k) / 64.0
        var p3 = crv0.curve_3d.eval_point(t)
        var uv1 = crv0.pcurve_1.eval_point(t)
        var uv2 = crv0.pcurve_2.eval_point(t)
        var ps1 = wave.eval_point(uv1.u, uv1.v)
        var ps2 = tilt_plane.eval_point(uv2.u, uv2.v)
        var sp = max(vec3d_dist(ps1, p3), vec3d_dist(ps2, p3))
        if sp > max_sp_err:
            max_sp_err = sp
    assert_true(max_sp_err < 1.0e-5)

    # 2. Closed interior loop: dome poking cleanly through horizontal plane z = 0.9
    var h_plane = NurbsSurface3D.make_bilinear(
        Vec3d(-2.5, -2.5, 0.9),
        Vec3d(2.5, -2.5, 0.9),
        Vec3d(-2.5, 2.5, 0.9),
        Vec3d(2.5, 2.5, 0.9),
    )
    var res_loop = intersect_nurbs_surfaces(dome, h_plane, 1.0e-9)
    assert_equal(len(res_loop.curves), 1)
    var loop_c = res_loop.curves[0].copy()
    assert_true(loop_c.is_closed)
    assert_true(loop_c.max_surface_residual < 1.0e-9)
    assert_true(loop_c.max_same_param_error < 1.0e-5)
    # Verify loop start and end coincide and every point lies on both surfaces (< 1e-9)
    assert_true(
        vec3d_dist(
            loop_c.curve_3d.eval_point(0.0), loop_c.curve_3d.eval_point(1.0)
        )
        < 1.0e-9
    )
    for k in range(len(loop_c.points)):
        var pr1 = dome.project_point(loop_c.points[k])
        var pr2 = h_plane.project_point(loop_c.points[k])
        assert_true(pr1.dist < 1.0e-9)
        assert_true(pr2.dist < 1.0e-9)

    # 3. Curved-Curved NURBS SSI: dome vs curved bicubic wave surface
    var res_cc = intersect_nurbs_surfaces(dome, wave, 1.0e-9)
    assert_true(len(res_cc.curves) >= 1)
    var cc_c = res_cc.curves[0].copy()
    assert_true(cc_c.max_surface_residual < 1.0e-9)
    assert_true(cc_c.max_same_param_error < 1.0e-5)
    for k in range(65):
        var t = Float64(k) / 64.0
        var p3 = cc_c.curve_3d.eval_point(t)
        var uv1 = cc_c.pcurve_1.eval_point(t)
        var uv2 = cc_c.pcurve_2.eval_point(t)
        var ps1 = dome.eval_point(uv1.u, uv1.v)
        var ps2 = wave.eval_point(uv2.u, uv2.v)
        assert_true(max(vec3d_dist(ps1, p3), vec3d_dist(ps2, p3)) < 1.0e-5)

    # 4. Verify Sederberg normal-cone loop-freedom test on orthogonal planar patches
    var px = NurbsSurface3D.make_bilinear(
        Vec3d(0.0, 0.0, 0.0),
        Vec3d(1.0, 0.0, 0.0),
        Vec3d(0.0, 1.0, 0.0),
        Vec3d(1.0, 1.0, 0.0),
    )
    var py = NurbsSurface3D.make_bilinear(
        Vec3d(0.0, 0.0, 0.0),
        Vec3d(1.0, 0.0, 0.0),
        Vec3d(0.0, 0.0, 1.0),
        Vec3d(1.0, 0.0, 1.0),
    )
    var bp_x = px.decompose_bezier()
    var bp_y = py.decompose_bezier()
    assert_true(normal_cones_loop_free(bp_x[0], bp_y[0]))

    # 5. Verify Dupin indicatrix tangency branch-switching on saddle z = x^2 - y^2 vs z = 0
    # Saddle Bezier surface z = x^2 - y^2 over [-1, 1]^2 (exact degree 2x2):
    # x(u) = 2u-1, y(v) = 2v-1 -> at (0.5, 0.5): p=(0,0,0), du=(2,0,0), dv=(0,2,0), duu=(0,0,8), dvv=(0,0,-8)
    var k2 = make_clamped_uniform_knots(3, 2)
    var s_pts = List[Vec3d]()
    # 1D quadratic Bezier for t^2 on [-1,1] has ctrl values (1, -1, 1)
    var bx = Array[Float64, 3](fill=0.0)
    bx[0] = -1.0
    bx[1] = 0.0
    bx[2] = 1.0
    var bsq = Array[Float64, 3](fill=0.0)
    bsq[0] = 1.0
    bsq[1] = -1.0
    bsq[2] = 1.0
    for i in range(3):
        for j in range(3):
            s_pts.append(Vec3d(bx[i], bx[j], bsq[i] - bsq[j]))
    var saddle = NurbsSurface3D.from_grid(2, 2, k2, k2, 3, 3, s_pts)
    var z0_plane = NurbsSurface3D.make_bilinear(
        Vec3d(-1.0, -1.0, 0.0),
        Vec3d(1.0, -1.0, 0.0),
        Vec3d(-1.0, 1.0, 0.0),
        Vec3d(1.0, 1.0, 0.0),
    )
    var ev_saddle = saddle.eval_d2(0.5, 0.5)
    var ev_z0 = z0_plane.eval_d2(0.5, 0.5)
    var dup = dupin_tangency_branches(ev_saddle, ev_z0)
    assert_true(dup.is_tangent)
    assert_equal(dup.branch_count, 2)
    # Exact asymptotic branches of x^2 - y^2 = 0 are (1, 1, 0)/sqrt(2) and (1, -1, 0)/sqrt(2)
    assert_true(abs(abs(dup.dir_a.x) - abs(dup.dir_a.y)) < 1.0e-12)
    assert_true(abs(dup.dir_a.z) < 1.0e-12)
    assert_true(abs(dup.dir_a.dot(dup.dir_b)) < 1.0e-12)
    print("[PASS] test_nurbs_nurbs_4d_marching_and_dupin")


def main() raises:
    test_nurbs_curve_d1_d2_and_boehm()
    test_nurbs_surface_d1_d2_and_bezier()
    test_constructive_nurbs_loft_coons_gordon()
    test_analytic_surfaces_and_trimmed_face()
    test_analytic_ssi_all_pairs()
    test_nurbs_nurbs_4d_marching_and_dupin()
    print("=== ALL FLINT V6 NURBS & SSI TESTS PASSED ===")
