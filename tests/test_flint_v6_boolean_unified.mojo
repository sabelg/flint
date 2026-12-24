"""End-to-End Regression Suite for Unified Curved B-Rep Boolean & Watertight CDT Mesher (`flint.procedural.brep_boolean_v6`).

Tests:
  1. Primitive watertightness & exact analytical volumes (Box, Cylinder, Sphere, NURBS Saddle Slab).
  2. Box - Cylinder (through-hole subtraction): GPU LBVH (`used_gpu == True`), exact circular SSI,
     watertight mesh (`open_edges == 0`), volume within < 2% of `V_box - pi * r^2 * h`.
  3. Box U Cylinder (curved union): GPU LBVH, watertight mesh (`open_edges == 0`), exact volume.
  4. Box n Sphere (curved intersection): GPU LBVH, 6 spherical cap cuts, watertight mesh
     (`open_edges == 0`), exact analytical volume `V_sphere - 6 * V_cap`.
  5. NURBS Saddle Slab - Cylinder (NURBS-vs-Analytic curved boolean): `intersect_nurbs_surfaces`
     residual `< 1e-8`, trimmed UV inner hole creation on NURBS face, non-planar 3D SSI curve,
     watertight mesh (`open_edges == 0`), and exact volume!
  6. Box - Blind Cylinder (partial-depth pocket).
  7. (Box - Cyl_A) - Cyl_B (chained 2-step curved boolean preserving existing inner hole loops).
  8. Cylinder - Cylinder perpendicular T-Pipe junction (true curved-analytic vs curved-analytic
     Viviani saddle SSI on both cylindrical faces, watertight & exact Steinmetz overlap volume).
"""

from std.math import abs, acos, cos, sin, sqrt
from std.testing import assert_equal, assert_true

from flint.procedural.brep import Vec3d
from flint.procedural.brep_boolean_v6 import (
    BOOL_INTERSECT,
    BOOL_SUBTRACT,
    BOOL_UNION,
    brep_boolean_curved,
    make_trimmed_box,
    make_trimmed_cylinder,
    make_trimmed_nurbs_slab,
    make_trimmed_sphere,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.geom_kernel import GEOM_PI, Vec2d


def test_primitives_watertight() raises:
    print("[1/8] Testing watertightness & exact volumes of TrimmedBRepSolid primitives...")

    # Box [-1, 1]^3 -> V = 8.0
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var m_box = tessellate_trimmed_brep_watertight(box, 0.02)
    print("  Box: tris=", m_box.triangle_count, " open=", m_box.open_edges, " nm=", m_box.non_manifold_edges, " V=", m_box.volume)
    assert_equal(m_box.open_edges, 0)
    assert_equal(m_box.non_manifold_edges, 0)
    assert_true(m_box.is_watertight)
    assert_true(abs(m_box.volume - 8.0) / 8.0 < 1.0e-6)

    # Cylinder r=0.4, h=3.0 -> V = pi * 0.16 * 3.0 = 1.50796447
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), 0.4, 3.0)
    var m_cyl = tessellate_trimmed_brep_watertight(cyl, 0.01)
    var v_cyl_exact = GEOM_PI * 0.4 * 0.4 * 3.0
    print("  Cylinder: tris=", m_cyl.triangle_count, " open=", m_cyl.open_edges, " nm=", m_cyl.non_manifold_edges, " V=", m_cyl.volume, " exact=", v_cyl_exact)
    assert_equal(m_cyl.open_edges, 0)
    assert_equal(m_cyl.non_manifold_edges, 0)
    assert_true(m_cyl.is_watertight)
    assert_true(abs(m_cyl.volume - v_cyl_exact) / v_cyl_exact < 0.01)

    # Sphere R=1.2 -> V = (4/3) * pi * 1.2^3 = 7.23822947
    var sph = make_trimmed_sphere(Vec3d(0.0, 0.0, 0.0), 1.2)
    var m_sph = tessellate_trimmed_brep_watertight(sph, 0.015)
    var v_sph_exact = (4.0 / 3.0) * GEOM_PI * 1.2 * 1.2 * 1.2
    print("  Sphere: tris=", m_sph.triangle_count, " open=", m_sph.open_edges, " nm=", m_sph.non_manifold_edges, " V=", m_sph.volume, " exact=", v_sph_exact)
    assert_equal(m_sph.open_edges, 0)
    assert_equal(m_sph.non_manifold_edges, 0)
    assert_true(m_sph.is_watertight)
    assert_true(abs(m_sph.volume - v_sph_exact) / v_sph_exact < 0.02)

    # NURBS Saddle Slab [-1,1]^2, z_bot=-1, z_top_base=1, amp=0.25 -> V = 8.0 exact
    var slab = make_trimmed_nurbs_slab(Vec2d(-1.0, -1.0), Vec2d(1.0, 1.0), -1.0, 1.0, 0.25)
    var m_slab = tessellate_trimmed_brep_watertight(slab, 0.015)
    print("  NURBS Slab: tris=", m_slab.triangle_count, " open=", m_slab.open_edges, " nm=", m_slab.non_manifold_edges, " V=", m_slab.volume)
    assert_equal(m_slab.open_edges, 0)
    assert_equal(m_slab.non_manifold_edges, 0)
    assert_true(m_slab.is_watertight)
    assert_true(abs(m_slab.volume - 8.0) / 8.0 < 0.01)


def test_box_minus_cylinder() raises:
    print("[2/8] Testing Box - Cylinder (through-hole subtraction)...")
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), 0.4, 3.0)

    var res = brep_boolean_curved(box, cyl, BOOL_SUBTRACT)
    var solid = res[0].copy()
    var rep = res[1]
    var mesh = tessellate_trimmed_brep_watertight(solid, 0.01)

    var v_exact = 8.0 - GEOM_PI * 0.4 * 0.4 * 2.0
    var rel_err = abs(mesh.volume - v_exact) / v_exact
    print(
        "  Box-Cyl: used_gpu=", rep.used_gpu,
        " bp_pairs=", rep.broadphase_pairs,
        " ssi_curves=", rep.ssi_curves_found,
        " common_blocks=", rep.common_blocks_count,
        " faces=", rep.output_faces,
        " open=", mesh.open_edges,
        " nm=", mesh.non_manifold_edges,
        " V=", mesh.volume,
        " exact=", v_exact,
        " rel_err=", rel_err,
    )
    assert_true(rep.used_gpu)
    assert_true(rep.ssi_curves_found >= 4)
    assert_true(rep.max_ssi_residual < 1.0e-8)
    assert_equal(mesh.open_edges, 0)
    assert_equal(mesh.non_manifold_edges, 0)
    assert_true(mesh.is_watertight)
    assert_true(rel_err < 0.02)

    # Verify top & bottom faces acquired inner circular hole loops
    var hole_faces = 0
    for fi in range(len(solid.faces)):
        if len(solid.faces[fi].inner_loops) >= 1:
            hole_faces += 1
    print("  Box-Cyl faces with inner UV hole loops:", hole_faces)
    assert_equal(hole_faces, 2)


def test_box_union_cylinder() raises:
    print("[3/8] Testing Box U Cylinder (curved union)...")
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), 0.4, 3.0)

    var res = brep_boolean_curved(box, cyl, BOOL_UNION)
    var solid = res[0].copy()
    var rep = res[1]
    var mesh = tessellate_trimmed_brep_watertight(solid, 0.01)

    var v_exact = 8.0 + GEOM_PI * 0.4 * 0.4 * 1.0
    var rel_err = abs(mesh.volume - v_exact) / v_exact
    print(
        "  Box U Cyl: used_gpu=", rep.used_gpu,
        " ssi_curves=", rep.ssi_curves_found,
        " faces=", rep.output_faces,
        " open=", mesh.open_edges,
        " nm=", mesh.non_manifold_edges,
        " V=", mesh.volume,
        " exact=", v_exact,
        " rel_err=", rel_err,
    )
    assert_true(rep.used_gpu)
    assert_true(rep.ssi_curves_found >= 4)
    assert_equal(mesh.open_edges, 0)
    assert_equal(mesh.non_manifold_edges, 0)
    assert_true(mesh.is_watertight)
    assert_true(rel_err < 0.02)


def test_box_intersect_sphere() raises:
    print("[4/8] Testing Box n Sphere (curved intersection)...")
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var R = 1.2
    var sph = make_trimmed_sphere(Vec3d(0.0, 0.0, 0.0), R)

    var res = brep_boolean_curved(box, sph, BOOL_INTERSECT)
    var solid = res[0].copy()
    var rep = res[1]
    var mesh = tessellate_trimmed_brep_watertight(solid, 0.015)

    # Exact volume: V_sphere - 6 * V_cap(h = R - 1.0)
    var h = R - 1.0
    var v_sph = (4.0 / 3.0) * GEOM_PI * R * R * R
    var v_cap = GEOM_PI * h * h * (3.0 * R - h) / 3.0
    var v_exact = v_sph - 6.0 * v_cap
    var rel_err = abs(mesh.volume - v_exact) / v_exact
    print(
        "  Box n Sphere: used_gpu=", rep.used_gpu,
        " bp_pairs=", rep.broadphase_pairs,
        " ssi_curves=", rep.ssi_curves_found,
        " faces=", rep.output_faces,
        " open=", mesh.open_edges,
        " nm=", mesh.non_manifold_edges,
        " V=", mesh.volume,
        " exact=", v_exact,
        " rel_err=", rel_err,
    )
    assert_true(rep.used_gpu)
    assert_true(rep.ssi_curves_found >= 6)
    assert_equal(mesh.open_edges, 0)
    assert_equal(mesh.non_manifold_edges, 0)
    assert_true(mesh.is_watertight)
    assert_true(rel_err < 0.02)


def test_nurbs_saddle_minus_cylinder() raises:
    print("[5/8] Testing NURBS Saddle Slab - Cylinder (NURBS-vs-Analytic boolean)...")
    var amp = 0.25
    var r = 0.4
    var slab = make_trimmed_nurbs_slab(Vec2d(-1.0, -1.0), Vec2d(1.0, 1.0), -1.0, 1.0, amp)
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), r, 3.0)

    var res = brep_boolean_curved(slab, cyl, BOOL_SUBTRACT)
    var solid = res[0].copy()
    var rep = res[1]
    var mesh = tessellate_trimmed_brep_watertight(solid, 0.015)

    # Exact volume: int(x^2 - y^2) over [-1,1]^2 and disk r=0.4 are both 0 -> V_exact = 8 - pi*r^2*2
    var v_exact = 8.0 - GEOM_PI * r * r * 2.0
    var rel_err = abs(mesh.volume - v_exact) / v_exact
    print(
        "  NURBS Saddle - Cyl: used_gpu=", rep.used_gpu,
        " ssi_curves=", rep.ssi_curves_found,
        " max_ssi_res=", rep.max_ssi_residual,
        " faces=", rep.output_faces,
        " open=", mesh.open_edges,
        " nm=", mesh.non_manifold_edges,
        " V=", mesh.volume,
        " exact=", v_exact,
        " rel_err=", rel_err,
    )
    assert_true(rep.used_gpu)
    assert_true(rep.ssi_curves_found >= 4)
    assert_true(rep.max_ssi_residual < 1.0e-8)
    assert_equal(mesh.open_edges, 0)
    assert_equal(mesh.non_manifold_edges, 0)
    assert_true(mesh.is_watertight)
    assert_true(rel_err < 0.02)

    # Verify the NURBS saddle face acquired a trimmed inner UV hole loop with non-planar 3D z variation!
    var found_nurbs_hole = False
    var z_min_hole = 1.0e300
    var z_max_hole = -1.0e300
    for fi in range(len(solid.faces)):
        if solid.faces[fi].use_nurbs and len(solid.faces[fi].inner_loops) >= 1:
            found_nurbs_hole = True
            var h_poly = solid.faces[fi].inner_loops[0].sample_polygon(32)
            for k in range(len(h_poly)):
                var p = solid.faces[fi].eval_point(h_poly[k].u, h_poly[k].v)
                if p.z < z_min_hole:
                    z_min_hole = p.z
                if p.z > z_max_hole:
                    z_max_hole = p.z
    var z_span = z_max_hole - z_min_hole
    var expected_z_span = 2.0 * amp * r * r  # 2 * 0.25 * 0.16 = 0.08
    print("  NURBS trimmed hole z_span=", z_span, " expected=", expected_z_span)
    assert_true(found_nurbs_hole)
    assert_true(abs(z_span - expected_z_span) < 0.01)


def test_blind_pocket_box_minus_cylinder() raises:
    print("[6/8] Testing Box - Blind Cylinder (partial-depth pocket)...")
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    # Blind cylinder from z=0.0 to z=1.5 (depth 1.0 inside box top)
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.4, 1.5)

    var res = brep_boolean_curved(box, cyl, BOOL_SUBTRACT)
    var solid = res[0].copy()
    var rep = res[1]
    var mesh = tessellate_trimmed_brep_watertight(solid, 0.01)

    var v_exact = 8.0 - GEOM_PI * 0.4 * 0.4 * 1.0
    var rel_err = abs(mesh.volume - v_exact) / v_exact
    print(
        "  Blind Pocket: used_gpu=", rep.used_gpu,
        " ssi_curves=", rep.ssi_curves_found,
        " faces=", rep.output_faces,
        " open=", mesh.open_edges,
        " nm=", mesh.non_manifold_edges,
        " V=", mesh.volume,
        " exact=", v_exact,
        " rel_err=", rel_err,
    )
    assert_true(rep.used_gpu)
    assert_equal(mesh.open_edges, 0)
    assert_equal(mesh.non_manifold_edges, 0)
    assert_true(mesh.is_watertight)
    assert_true(rel_err < 0.02)

    var hole_faces = 0
    for fi in range(len(solid.faces)):
        if len(solid.faces[fi].inner_loops) >= 1:
            hole_faces += 1
    assert_equal(hole_faces, 1)


def _steinmetz_overlap_integral(r: Float64, R: Float64, n_steps: Int = 1000) -> Float64:
    """High-precision Simpson quadrature of `int_0^r sqrt((r^2 - y^2) * (R^2 - y^2)) dy`.

    With `y = r * sin(t)`, `t in [0, pi/2]`:
      `I = r^2 * int_0^{pi/2} cos^2(t) * sqrt(R^2 - r^2 * sin^2(t)) dt`.
    """
    var half_pi = 0.5 * GEOM_PI
    var n = n_steps if (n_steps % 2 == 0) else (n_steps + 1)
    var h = half_pi / Float64(n)
    var acc: Float64 = 0.0
    for i in range(n + 1):
        var t = Float64(i) * h
        var ct = cos(t)
        var st = sin(t)
        var f = ct * ct * sqrt(R * R - r * r * st * st)
        var w: Float64
        if i == 0 or i == n:
            w = 1.0
        elif i % 2 == 1:
            w = 4.0
        else:
            w = 2.0
        acc += w * f
    return r * r * acc * (h / 3.0)


def test_chained_box_minus_two_cylinders() raises:
    print("[7/8] Testing (Box - Cyl_A) - Cyl_B (chained 2-step curved boolean)...")
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var cyl_a = make_trimmed_cylinder(Vec3d(-0.45, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), 0.3, 3.0)
    var cyl_b = make_trimmed_cylinder(Vec3d(0.45, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), 0.25, 3.0)

    # Boolean #1: Box - Cyl_A
    var res1 = brep_boolean_curved(box, cyl_a, BOOL_SUBTRACT)
    var solid1 = res1[0].copy()
    var rep1 = res1[1]
    assert_true(rep1.used_gpu)

    # Boolean #2: (Box - Cyl_A) - Cyl_B (feed TrimmedBRepSolid output directly into Boolean #2)
    var res2 = brep_boolean_curved(solid1, cyl_b, BOOL_SUBTRACT)
    var solid2 = res2[0].copy()
    var rep2 = res2[1]
    var mesh2 = tessellate_trimmed_brep_watertight(solid2, 0.01)

    var v_exact = 8.0 - GEOM_PI * (0.3 * 0.3 + 0.25 * 0.25) * 2.0
    var rel_err = abs(mesh2.volume - v_exact) / v_exact
    print(
        "  (Box-CylA)-CylB: used_gpu=", rep2.used_gpu,
        " ssi_curves=", rep2.ssi_curves_found,
        " max_ssi_res=", rep2.max_ssi_residual,
        " faces=", rep2.output_faces,
        " open=", mesh2.open_edges,
        " nm=", mesh2.non_manifold_edges,
        " V=", mesh2.volume,
        " exact=", v_exact,
        " rel_err=", rel_err,
    )
    assert_true(rep2.used_gpu)
    assert_true(rep2.ssi_curves_found >= 4)
    assert_true(rep2.max_ssi_residual < 1.0e-8)
    assert_equal(mesh2.open_edges, 0)
    assert_equal(mesh2.non_manifold_edges, 0)
    assert_true(mesh2.is_watertight)
    assert_true(rel_err < 0.02)

    # Verify BOTH top and bottom faces preserved Hole A AND gained Hole B (2 inner loops each!)
    var two_hole_faces = 0
    var max_sp_dev = 0.0
    for fi in range(len(solid2.faces)):
        if len(solid2.faces[fi].inner_loops) == 2:
            two_hole_faces += 1
        var sp_dev = solid2.faces[fi].same_parameter_deviation(16)
        if sp_dev > max_sp_dev:
            max_sp_dev = sp_dev
    print("  Faces with 2 inner UV hole loops:", two_hole_faces, " max_same_param_dev=", max_sp_dev)
    assert_equal(two_hole_faces, 2)
    assert_true(max_sp_dev < 1.0e-4)

    # Also torture-test overlapping chained holes: (Box - Cyl_L) - Cyl_R forming a merged figure-8 bore!
    var r_ov = 0.35
    var d_ov = 0.4
    var cyl_l = make_trimmed_cylinder(Vec3d(-0.5 * d_ov, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), r_ov, 3.0)
    var cyl_r = make_trimmed_cylinder(Vec3d(0.5 * d_ov, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), r_ov, 3.0)
    var ov1 = brep_boolean_curved(box, cyl_l, BOOL_SUBTRACT)
    var ov2 = brep_boolean_curved(ov1[0], cyl_r, BOOL_SUBTRACT)
    var solid_ov = ov2[0].copy()
    var rep_ov = ov2[1]
    var mesh_ov = tessellate_trimmed_brep_watertight(solid_ov, 0.01)
    var a_lens = 2.0 * r_ov * r_ov * acos(d_ov / (2.0 * r_ov)) - 0.5 * d_ov * sqrt(4.0 * r_ov * r_ov - d_ov * d_ov)
    var v_exact_ov = 8.0 - 2.0 * (2.0 * GEOM_PI * r_ov * r_ov - a_lens)
    var rel_err_ov = abs(mesh_ov.volume - v_exact_ov) / v_exact_ov
    print(
        "  Overlapping (Box-CylL)-CylR: used_gpu=", rep_ov.used_gpu,
        " ssi_curves=", rep_ov.ssi_curves_found,
        " faces=", rep_ov.output_faces,
        " open=", mesh_ov.open_edges,
        " nm=", mesh_ov.non_manifold_edges,
        " V=", mesh_ov.volume,
        " exact=", v_exact_ov,
        " rel_err=", rel_err_ov,
    )
    var merged_hole_faces = 0
    for fi in range(len(solid_ov.faces)):
        if len(solid_ov.faces[fi].inner_loops) == 1:
            merged_hole_faces += 1
    assert_equal(merged_hole_faces, 2)
    assert_true(rep_ov.used_gpu)
    assert_equal(mesh_ov.open_edges, 0)
    assert_equal(mesh_ov.non_manifold_edges, 0)
    assert_true(mesh_ov.is_watertight)
    assert_true(rel_err_ov < 0.02)


def test_tpipe_cylinder_minus_cylinder() raises:
    print("[8/8] Testing Cylinder - Cylinder perpendicular T-Pipe junction...")
    var R = 0.8
    var H = 3.0
    var r = 0.4
    var main_cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), R, H)

    # Subcase A: One-sided T-Pipe along +X (x in [0.0, 1.5]) — Viviani saddle crosses main cylinder seam
    var branch_x = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(1.0, 0.0, 0.0), r, 1.5)
    var res = brep_boolean_curved(main_cyl, branch_x, BOOL_SUBTRACT)
    var solid = res[0].copy()
    var rep = res[1]
    var mesh = tessellate_trimmed_brep_watertight(solid, 0.01)

    # Exact volume: V_main - V_overlap, where V_overlap = 4 * int_0^r sqrt((r^2-y^2)*(R^2-y^2)) dy
    var v_main = GEOM_PI * R * R * H
    var v_half_overlap = 4.0 * _steinmetz_overlap_integral(r, R, 1000)
    var v_exact = v_main - v_half_overlap
    var rel_err = abs(mesh.volume - v_exact) / v_exact
    var max_sp_x = 0.0
    for fi in range(len(solid.faces)):
        var dev = solid.faces[fi].same_parameter_deviation(16)
        if dev > max_sp_x:
            max_sp_x = dev
    print(
        "  T-Pipe (Cyl-Cyl +X): used_gpu=", rep.used_gpu,
        " bp_pairs=", rep.broadphase_pairs,
        " ssi_curves=", rep.ssi_curves_found,
        " max_ssi_res=", rep.max_ssi_residual,
        " max_sp_dev=", max_sp_x,
        " faces=", rep.output_faces,
        " open=", mesh.open_edges,
        " nm=", mesh.non_manifold_edges,
        " V=", mesh.volume,
        " exact=", v_exact,
        " rel_err=", rel_err,
    )
    assert_true(rep.used_gpu)
    assert_true(rep.ssi_curves_found >= 4)
    assert_true(rep.max_ssi_residual < 1.0e-6)
    assert_true(max_sp_x < 1.0e-4)
    assert_equal(mesh.open_edges, 0)
    assert_equal(mesh.non_manifold_edges, 0)
    assert_true(mesh.is_watertight)
    assert_true(rel_err < 0.02)

    # Subcase B: One-sided T-Pipe along +Y (y in [0.0, 1.5]) — closed inner Viviani saddle hole loop on cylindrical wall!
    var branch_y = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 1.0, 0.0), r, 1.5)
    var res_y = brep_boolean_curved(main_cyl, branch_y, BOOL_SUBTRACT)
    var solid_y = res_y[0].copy()
    var rep_y = res_y[1]
    var mesh_y = tessellate_trimmed_brep_watertight(solid_y, 0.01)
    var rel_err_y = abs(mesh_y.volume - v_exact) / v_exact
    var cyl_hole_faces = 0
    var y_min_saddle = 1.0e300
    var y_max_saddle = -1.0e300
    var max_sp_y = 0.0
    for fi in range(len(solid_y.faces)):
        var dev = solid_y.faces[fi].same_parameter_deviation(16)
        if dev > max_sp_y:
            max_sp_y = dev
        if len(solid_y.faces[fi].inner_loops) >= 1:
            cyl_hole_faces += 1
            var h_poly = solid_y.faces[fi].inner_loops[0].sample_polygon(32)
            for k in range(len(h_poly)):
                var p = solid_y.faces[fi].eval_point(h_poly[k].u, h_poly[k].v)
                if p.y < y_min_saddle:
                    y_min_saddle = p.y
                if p.y > y_max_saddle:
                    y_max_saddle = p.y
    var saddle_depth = y_max_saddle - y_min_saddle
    var expected_saddle = R - sqrt(R * R - r * r)
    print(
        "  T-Pipe (Cyl-Cyl +Y): used_gpu=", rep_y.used_gpu,
        " ssi_curves=", rep_y.ssi_curves_found,
        " cyl_hole_faces=", cyl_hole_faces,
        " saddle_depth=", saddle_depth,
        " expected_saddle=", expected_saddle,
        " max_sp_dev=", max_sp_y,
        " open=", mesh_y.open_edges,
        " nm=", mesh_y.non_manifold_edges,
        " V=", mesh_y.volume,
        " exact=", v_exact,
        " rel_err=", rel_err_y,
    )
    assert_true(rep_y.used_gpu)
    assert_equal(cyl_hole_faces, 1)
    assert_true(abs(saddle_depth - expected_saddle) < 0.01)
    assert_true(max_sp_y < 1.0e-4)
    assert_equal(mesh_y.open_edges, 0)
    assert_equal(mesh_y.non_manifold_edges, 0)
    assert_true(mesh_y.is_watertight)
    assert_true(rel_err_y < 0.02)

    # Subcase C: Full through-piercing perpendicular Cross-Pipe (x in [-1.5, 1.5]) — dual Viviani saddle loops!
    var branch_thru = make_trimmed_cylinder(Vec3d(-1.5, 0.0, 0.0), Vec3d(1.0, 0.0, 0.0), r, 3.0)
    var res_thru = brep_boolean_curved(main_cyl, branch_thru, BOOL_SUBTRACT)
    var solid_thru = res_thru[0].copy()
    var rep_thru = res_thru[1]
    var mesh_thru = tessellate_trimmed_brep_watertight(solid_thru, 0.01)
    var v_exact_thru = v_main - 2.0 * v_half_overlap
    var rel_err_thru = abs(mesh_thru.volume - v_exact_thru) / v_exact_thru
    print(
        "  Cross-Pipe (Cyl-Cyl thru X): used_gpu=", rep_thru.used_gpu,
        " ssi_curves=", rep_thru.ssi_curves_found,
        " faces=", rep_thru.output_faces,
        " open=", mesh_thru.open_edges,
        " nm=", mesh_thru.non_manifold_edges,
        " V=", mesh_thru.volume,
        " exact=", v_exact_thru,
        " rel_err=", rel_err_thru,
    )
    assert_true(rep_thru.used_gpu)
    assert_true(rep_thru.ssi_curves_found >= 8)
    assert_equal(mesh_thru.open_edges, 0)
    assert_equal(mesh_thru.non_manifold_edges, 0)
    assert_true(mesh_thru.is_watertight)
    assert_true(rel_err_thru < 0.02)

    # Subcase D: Welded T-Pipe UNION (main_cyl U branch_x) — exact volume V_main + V_branch - V_half_overlap
    var res_u = brep_boolean_curved(main_cyl, branch_x, BOOL_UNION)
    var solid_u = res_u[0].copy()
    var rep_u = res_u[1]
    var mesh_u = tessellate_trimmed_brep_watertight(solid_u, 0.01)
    var v_branch = GEOM_PI * r * r * 1.5
    var v_exact_u = v_main + v_branch - v_half_overlap
    var rel_err_u = abs(mesh_u.volume - v_exact_u) / v_exact_u
    print(
        "  T-Pipe UNION (Cyl U Cyl +X): used_gpu=", rep_u.used_gpu,
        " ssi_curves=", rep_u.ssi_curves_found,
        " faces=", rep_u.output_faces,
        " open=", mesh_u.open_edges,
        " nm=", mesh_u.non_manifold_edges,
        " V=", mesh_u.volume,
        " exact=", v_exact_u,
        " rel_err=", rel_err_u,
    )
    assert_true(rep_u.used_gpu)
    assert_equal(mesh_u.open_edges, 0)
    assert_equal(mesh_u.non_manifold_edges, 0)
    assert_true(mesh_u.is_watertight)
    assert_true(rel_err_u < 0.02)


def main() raises:
    test_primitives_watertight()
    test_box_minus_cylinder()
    test_box_union_cylinder()
    test_box_intersect_sphere()
    test_nurbs_saddle_minus_cylinder()
    test_blind_pocket_box_minus_cylinder()
    test_chained_box_minus_two_cylinders()
    test_tpipe_cylinder_minus_cylinder()
    print("ALL 8 UNIFIED CURVED B-REP BOOLEAN & WATERTIGHT CDT TESTS PASSED!")
