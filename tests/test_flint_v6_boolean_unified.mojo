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
  9. Cylinder - Sphere, Sphere - Cylinder (Napkin Ring), and Sphere - Sphere curved booleans.
 10. Cone & Torus primitives, rigid SE(3) `transform_trimmed_solid` tilted/rotated booleans,
     Box - Cone, and NURBS-lifted Cone - Cylinder boolean.
 11. Constructive solids (`make_trimmed_extrude`, `make_trimmed_extrude_profile`,
     `make_trimmed_revolve`, `make_trimmed_loft`), boolean cuts on constructive solids,
     T-Naming metadata persistence, and direct `orient3d_exact_batch_gpu` GPU verification.
 12. 3D RMF Sweeps & Helices (`make_trimmed_sweep_pipe`, `make_trimmed_pipe_helix`,
     `make_trimmed_sweep`) + boolean cut `SweepPipe - Box`.
 13. Coincident Curved-Face Imprinting: overlapping coaxial cylinders (`Cyl_A U Cyl_B`,
     `Cyl_A - Cyl_B`, `Cyl_A n Cyl_B`).
 14. Multi-Shell Void / Cavity Lump Hierarchy (`analyze_trimmed_solid_shells`,
     `Box - InnerSphere`, `Box U InnerSphere`, `Box n InnerSphere`).
"""

from std.collections import List
from std.math import abs, acos, atan2, cos, sin, sqrt
from std.testing import assert_equal, assert_false, assert_true

from flint.procedural.brep import Vec3d
from flint.procedural.brep_boolean_v6 import (
    BOOL_INTERSECT,
    BOOL_SUBTRACT,
    BOOL_UNION,
    CLASS_IN,
    CLASS_OUT,
    CellSolidV6,
    CellsBuilderResult,
    ProfileSeg2D,
    SolidShellInfo,
    TrimmedBRepSolid,
    analyze_trimmed_solid_shells,
    brep_boolean_curved,
    brep_cells_builder_v6,
    cells_select_by_mask,
    cells_select_intersection,
    cells_select_union,
    cells_select_xor,
    cells_total_volume,
    classify_face_vs_solid_gpu,
    compute_bishop_rmf_frames,
    make_rotation_matrix_axis_angle,
    make_trimmed_box,
    make_trimmed_cone,
    make_trimmed_cylinder,
    make_trimmed_extrude,
    make_trimmed_extrude_profile,
    make_trimmed_loft,
    make_trimmed_nurbs_slab,
    make_trimmed_pipe_helix,
    make_trimmed_revolve,
    make_trimmed_sphere,
    make_trimmed_sweep,
    make_trimmed_sweep_pipe,
    make_trimmed_torus,
    rotate_trimmed_solid,
    tessellate_trimmed_brep_watertight,
    transform_trimmed_solid,
)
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
)
from flint.procedural.ssi_solver import (
    SSI_CURVE_LINE,
    intersect_analytic_surfaces,
    intersect_parallel_cylinders_tangent,
)


def test_primitives_watertight() raises:
    print("[1/14] Testing watertightness & exact volumes of TrimmedBRepSolid primitives...")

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
    print("[2/14] Testing Box - Cylinder (through-hole subtraction)...")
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
    print("[3/14] Testing Box U Cylinder (curved union)...")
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
    print("[4/14] Testing Box n Sphere (curved intersection)...")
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
    print("[5/14] Testing NURBS Saddle Slab - Cylinder (NURBS-vs-Analytic boolean)...")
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
    print("[6/14] Testing Box - Blind Cylinder (partial-depth pocket)...")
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
    print("[7/14] Testing (Box - Cyl_A) - Cyl_B (chained 2-step curved boolean)...")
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
    print("[8/14] Testing Cylinder - Cylinder perpendicular T-Pipe junction...")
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


def test_cylinder_sphere_and_sphere_sphere() raises:
    print("[9/14] Testing Cylinder - Sphere, Sphere - Cylinder & Sphere - Sphere curved booleans...")

    # Subcase A: Cylinder - Sphere (spherical dome bowl carved into top of cylinder via Cyl-Sphere SSI)
    var rc = 0.5
    var hc = 3.0
    var rs = 0.7
    var cyl = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), rc, hc)
    var sph_top = make_trimmed_sphere(Vec3d(0.0, 0.0, 1.5), rs)
    var res_cs = brep_boolean_curved(cyl, sph_top, BOOL_SUBTRACT)
    var solid_cs = res_cs[0].copy()
    var rep_cs = res_cs[1]
    var mesh_cs = tessellate_trimmed_brep_watertight(solid_cs, 0.012)

    var h_cs = sqrt(rs * rs - rc * rc)
    var v_removed_cs = (2.0 / 3.0) * GEOM_PI * (rs * rs * rs - h_cs * h_cs * h_cs)
    var v_exact_cs = GEOM_PI * rc * rc * hc - v_removed_cs
    var rel_err_cs = abs(mesh_cs.volume - v_exact_cs) / v_exact_cs
    print(
        "  Cyl - Sphere: used_gpu=", rep_cs.used_gpu,
        " ssi_curves=", rep_cs.ssi_curves_found,
        " faces=", rep_cs.output_faces,
        " open=", mesh_cs.open_edges,
        " nm=", mesh_cs.non_manifold_edges,
        " V=", mesh_cs.volume,
        " exact=", v_exact_cs,
        " rel_err=", rel_err_cs,
    )
    assert_true(rep_cs.used_gpu)
    assert_true(rep_cs.ssi_curves_found >= 4)
    assert_equal(mesh_cs.open_edges, 0)
    assert_equal(mesh_cs.non_manifold_edges, 0)
    assert_true(mesh_cs.is_watertight)
    assert_true(rel_err_cs < 0.02)

    # Subcase B: Sphere - Cylinder (Napkin Ring: exact volume (4/3) * pi * h^3)
    var r_sph = 1.0
    var r_bore = 0.45
    var sph_main = make_trimmed_sphere(Vec3d(0.0, 0.0, 0.0), r_sph)
    var cyl_bore = make_trimmed_cylinder(Vec3d(0.0, 0.0, -1.5), Vec3d(0.0, 0.0, 1.0), r_bore, 3.0)
    var res_sc = brep_boolean_curved(sph_main, cyl_bore, BOOL_SUBTRACT)
    var solid_sc = res_sc[0].copy()
    var rep_sc = res_sc[1]
    var mesh_sc = tessellate_trimmed_brep_watertight(solid_sc, 0.012)
    var h_nr = sqrt(r_sph * r_sph - r_bore * r_bore)
    var v_exact_sc = (4.0 / 3.0) * GEOM_PI * h_nr * h_nr * h_nr
    var rel_err_sc = abs(mesh_sc.volume - v_exact_sc) / v_exact_sc
    print(
        "  Sphere - Cyl (Napkin Ring): used_gpu=", rep_sc.used_gpu,
        " ssi_curves=", rep_sc.ssi_curves_found,
        " faces=", rep_sc.output_faces,
        " open=", mesh_sc.open_edges,
        " nm=", mesh_sc.non_manifold_edges,
        " V=", mesh_sc.volume,
        " exact=", v_exact_sc,
        " rel_err=", rel_err_sc,
    )
    assert_true(rep_sc.used_gpu)
    assert_true(rep_sc.ssi_curves_found >= 8)
    assert_equal(mesh_sc.open_edges, 0)
    assert_equal(mesh_sc.non_manifold_edges, 0)
    assert_true(mesh_sc.is_watertight)
    assert_true(rel_err_sc < 0.02)

    # Subcase C: Sphere - Sphere (crescent subtraction via exact Sphere-Sphere circular SSI)
    var r1 = 1.0
    var r2 = 0.8
    var d_ss = 0.9
    var s1 = make_trimmed_sphere(Vec3d(0.0, 0.0, 0.0), r1)
    var s2 = make_trimmed_sphere(Vec3d(0.0, 0.0, d_ss), r2)
    var res_ss = brep_boolean_curved(s1, s2, BOOL_SUBTRACT)
    var solid_ss = res_ss[0].copy()
    var rep_ss = res_ss[1]
    var mesh_ss = tessellate_trimmed_brep_watertight(solid_ss, 0.012)

    var x_plane = (d_ss * d_ss + r1 * r1 - r2 * r2) / (2.0 * d_ss)
    var h1 = r1 - x_plane
    var h2 = r2 - (d_ss - x_plane)
    var v_lens = (GEOM_PI / 3.0) * h1 * h1 * (3.0 * r1 - h1) + (GEOM_PI / 3.0) * h2 * h2 * (3.0 * r2 - h2)
    var v_exact_ss = (4.0 / 3.0) * GEOM_PI * r1 * r1 * r1 - v_lens
    var rel_err_ss = abs(mesh_ss.volume - v_exact_ss) / v_exact_ss
    print(
        "  Sphere - Sphere (Z): used_gpu=", rep_ss.used_gpu,
        " ssi_curves=", rep_ss.ssi_curves_found,
        " faces=", rep_ss.output_faces,
        " open=", mesh_ss.open_edges,
        " nm=", mesh_ss.non_manifold_edges,
        " V=", mesh_ss.volume,
        " exact=", v_exact_ss,
        " rel_err=", rel_err_ss,
    )
    assert_true(rep_ss.used_gpu)
    assert_true(rep_ss.ssi_curves_found >= 4)
    assert_equal(mesh_ss.open_edges, 0)
    assert_equal(mesh_ss.non_manifold_edges, 0)
    assert_true(mesh_ss.is_watertight)
    assert_true(rel_err_ss < 0.02)


def test_cone_torus_transform_and_nurbs_lifted_booleans() raises:
    print("[10/14] Testing Cone/Torus primitives, SE(3) transforms, Box-Cone & Cone-Cylinder booleans...")

    # Subcase A: Pointed Cone, Frustum Cone & Torus watertightness and analytic volumes
    var cone_pt = make_trimmed_cone(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.8, 1.6, 0.0)
    var m_cpt = tessellate_trimmed_brep_watertight(cone_pt, 0.01)
    var v_cpt = (1.0 / 3.0) * GEOM_PI * 0.8 * 0.8 * 1.6
    print("  Pointed Cone: open=", m_cpt.open_edges, " nm=", m_cpt.non_manifold_edges, " V=", m_cpt.volume, " exact=", v_cpt)
    assert_equal(m_cpt.open_edges, 0)
    assert_equal(m_cpt.non_manifold_edges, 0)
    assert_true(abs(m_cpt.volume - v_cpt) / v_cpt < 0.015)

    var frust = make_trimmed_cone(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.9, 1.5, 0.4)
    var m_fr = tessellate_trimmed_brep_watertight(frust, 0.01)
    var v_fr = (1.0 / 3.0) * GEOM_PI * 1.5 * (0.9 * 0.9 + 0.9 * 0.4 + 0.4 * 0.4)
    print("  Cone Frustum: open=", m_fr.open_edges, " nm=", m_fr.non_manifold_edges, " V=", m_fr.volume, " exact=", v_fr)
    assert_equal(m_fr.open_edges, 0)
    assert_equal(m_fr.non_manifold_edges, 0)
    assert_true(abs(m_fr.volume - v_fr) / v_fr < 0.015)

    var torus = make_trimmed_torus(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0, 0.3)
    var m_tor = tessellate_trimmed_brep_watertight(torus, 0.012)
    var v_tor = 2.0 * GEOM_PI * GEOM_PI * 1.0 * 0.3 * 0.3
    print("  Torus: tris=", m_tor.triangle_count, " open=", m_tor.open_edges, " nm=", m_tor.non_manifold_edges, " V=", m_tor.volume, " exact=", v_tor)
    assert_equal(m_tor.open_edges, 0)
    assert_equal(m_tor.non_manifold_edges, 0)
    assert_true(abs(m_tor.volume - v_tor) / v_tor < 0.02)

    # Subcase B: `transform_trimmed_solid` — Box minus 25-degree tilted Cylinder (elliptical Plane-Cyl SSI!)
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var tilt_rad = 25.0 * GEOM_PI / 180.0
    var r_tilt = 0.32
    var cyl_raw = make_trimmed_cylinder(Vec3d(0.0, 0.0, -2.0), Vec3d(0.0, 0.0, 1.0), r_tilt, 4.0)
    var R_y = make_rotation_matrix_axis_angle(Vec3d(0.0, 1.0, 0.0), tilt_rad)
    var cyl_tilted = transform_trimmed_solid(cyl_raw, R_y, 0.0, 0.0, 0.0)
    var res_tilt = brep_boolean_curved(box, cyl_tilted, BOOL_SUBTRACT)
    var solid_tilt = res_tilt[0].copy()
    var rep_tilt = res_tilt[1]
    var mesh_tilt = tessellate_trimmed_brep_watertight(solid_tilt, 0.01)
    # Cavalieri exact volume: 8.0 - 2.0 * pi * r^2 / cos(tilt)
    var v_exact_tilt = 8.0 - 2.0 * GEOM_PI * r_tilt * r_tilt / cos(tilt_rad)
    var rel_err_tilt = abs(mesh_tilt.volume - v_exact_tilt) / v_exact_tilt
    print(
        "  Box - TiltedCyl(25deg): used_gpu=", rep_tilt.used_gpu,
        " ssi_curves=", rep_tilt.ssi_curves_found,
        " faces=", rep_tilt.output_faces,
        " open=", mesh_tilt.open_edges,
        " nm=", mesh_tilt.non_manifold_edges,
        " V=", mesh_tilt.volume,
        " exact=", v_exact_tilt,
        " rel_err=", rel_err_tilt,
    )
    assert_true(rep_tilt.used_gpu)
    assert_equal(mesh_tilt.open_edges, 0)
    assert_equal(mesh_tilt.non_manifold_edges, 0)
    assert_true(mesh_tilt.is_watertight)
    assert_true(rel_err_tilt < 0.02)

    # Subcase B2: `transform_trimmed_solid` — Box minus 45-degree rotated narrower Box (SSI-SSI corners)
    var inner_box_raw = make_trimmed_box(Vec3d(-0.5, -0.5, -1.5), Vec3d(0.5, 0.5, 1.5))
    var R_z45 = make_rotation_matrix_axis_angle(Vec3d(0.0, 0.0, 1.0), 0.25 * GEOM_PI)
    var inner_box_rot = transform_trimmed_solid(inner_box_raw, R_z45, 0.0, 0.0, 0.0)
    var res_rb = brep_boolean_curved(box, inner_box_rot, BOOL_SUBTRACT)
    var solid_rb = res_rb[0].copy()
    var rep_rb = res_rb[1]
    var mesh_rb = tessellate_trimmed_brep_watertight(solid_rb, 0.02)
    var v_exact_rb = 8.0 - 1.0 * 1.0 * 2.0
    var rel_err_rb = abs(mesh_rb.volume - v_exact_rb) / v_exact_rb
    print(
        "  Box - RotatedBox(45deg): used_gpu=", rep_rb.used_gpu,
        " ssi_curves=", rep_rb.ssi_curves_found,
        " faces=", rep_rb.output_faces,
        " open=", mesh_rb.open_edges,
        " nm=", mesh_rb.non_manifold_edges,
        " V=", mesh_rb.volume,
        " exact=", v_exact_rb,
        " rel_err=", rel_err_rb,
    )
    assert_true(rep_rb.used_gpu)
    assert_equal(mesh_rb.open_edges, 0)
    assert_equal(mesh_rb.non_manifold_edges, 0)
    assert_true(mesh_rb.is_watertight)
    assert_true(rel_err_rb < 1.0e-5)

    # Subcase C: Box - Cone (through-tapered conical hole via Plane-Cone SSI)
    var r_b = 0.65
    var r_t = 0.25
    var cone_cut = make_trimmed_cone(Vec3d(0.0, 0.0, -1.2), Vec3d(0.0, 0.0, 1.0), r_b, 2.4, r_t)
    var res_bc = brep_boolean_curved(box, cone_cut, BOOL_SUBTRACT)
    var solid_bc = res_bc[0].copy()
    var rep_bc = res_bc[1]
    var mesh_bc = tessellate_trimmed_brep_watertight(solid_bc, 0.01)
    var r_zneg = r_b + (r_t - r_b) * (0.2 / 2.4)
    var r_zpos = r_b + (r_t - r_b) * (2.2 / 2.4)
    var v_cut_cone = (GEOM_PI / 3.0) * 2.0 * (r_zneg * r_zneg + r_zneg * r_zpos + r_zpos * r_zpos)
    var v_exact_bc = 8.0 - v_cut_cone
    var rel_err_bc = abs(mesh_bc.volume - v_exact_bc) / v_exact_bc
    print(
        "  Box - Cone: used_gpu=", rep_bc.used_gpu,
        " ssi_curves=", rep_bc.ssi_curves_found,
        " faces=", rep_bc.output_faces,
        " open=", mesh_bc.open_edges,
        " nm=", mesh_bc.non_manifold_edges,
        " V=", mesh_bc.volume,
        " exact=", v_exact_bc,
        " rel_err=", rel_err_bc,
    )
    assert_true(rep_bc.used_gpu)
    assert_true(rep_bc.ssi_curves_found >= 4)
    assert_equal(mesh_bc.open_edges, 0)
    assert_equal(mesh_bc.non_manifold_edges, 0)
    assert_true(mesh_bc.is_watertight)
    assert_true(rel_err_bc < 0.02)

    # Subcase D: Cone - Cylinder (true NURBS-lifted Cone-Cylinder SSI!)
    var cone_base = make_trimmed_cone(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0, 2.0, 0.3)
    var cyl_top = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.5), Vec3d(0.0, 0.0, 1.0), 0.5, 2.0)
    var res_cc = brep_boolean_curved(cone_base, cyl_top, BOOL_SUBTRACT)
    var solid_cc = res_cc[0].copy()
    var rep_cc = res_cc[1]
    var mesh_cc = tessellate_trimmed_brep_watertight(solid_cc, 0.012)
    # Cone radius r(z) = 1.0 - 0.35*z intersects r=0.5 at z_c = 10/7
    var z_c = (1.0 - 0.5) / 0.35
    var v_lower_frust = (GEOM_PI / 3.0) * z_c * (1.0 * 1.0 + 1.0 * 0.5 + 0.5 * 0.5)
    var v_pocket = GEOM_PI * 0.5 * 0.5 * (z_c - 0.5)
    var v_exact_cc = v_lower_frust - v_pocket
    var rel_err_cc = abs(mesh_cc.volume - v_exact_cc) / v_exact_cc
    print(
        "  Cone - Cyl (NURBS-lifted SSI): used_gpu=", rep_cc.used_gpu,
        " ssi_curves=", rep_cc.ssi_curves_found,
        " max_ssi_res=", rep_cc.max_ssi_residual,
        " faces=", rep_cc.output_faces,
        " open=", mesh_cc.open_edges,
        " nm=", mesh_cc.non_manifold_edges,
        " V=", mesh_cc.volume,
        " exact=", v_exact_cc,
        " rel_err=", rel_err_cc,
    )
    assert_true(rep_cc.used_gpu)
    assert_true(rep_cc.ssi_curves_found >= 2)
    assert_true(rep_cc.max_ssi_residual < 1.0e-7)
    assert_equal(mesh_cc.open_edges, 0)
    assert_equal(mesh_cc.non_manifold_edges, 0)
    assert_true(mesh_cc.is_watertight)
    assert_true(rel_err_cc < 0.02)


def test_constructive_solids_and_gpu_orient3d() raises:
    print("[11/14] Testing Extrude/Revolve/Loft constructive solids, boolean cut & GPU orient3d...")

    # 1. `make_trimmed_extrude`: non-convex L-bracket polygon extruded H = 2.0
    var l_poly = List[Vec2d]()
    l_poly.append(Vec2d(-1.0, -1.0))
    l_poly.append(Vec2d(1.0, -1.0))
    l_poly.append(Vec2d(1.0, 0.0))
    l_poly.append(Vec2d(0.0, 0.0))
    l_poly.append(Vec2d(0.0, 1.0))
    l_poly.append(Vec2d(-1.0, 1.0))
    var ext_l = make_trimmed_extrude(l_poly, 2.0)
    var m_ext = tessellate_trimmed_brep_watertight(ext_l, 0.02)
    var v_ext_exact = 3.0 * 2.0  # Area of L-shape = 3.0, height = 2.0 -> V = 6.0
    print("  Extrude (L-bracket): faces=", len(ext_l.faces), " open=", m_ext.open_edges, " nm=", m_ext.non_manifold_edges, " V=", m_ext.volume)
    assert_equal(m_ext.open_edges, 0)
    assert_equal(m_ext.non_manifold_edges, 0)
    assert_true(m_ext.is_watertight)
    assert_true(abs(m_ext.volume - v_ext_exact) / v_ext_exact < 1.0e-6)

    # 1b. `make_trimmed_extrude_profile`: stadium / rounded-slot profile (planes + cylinders)
    var slot_segs = List[ProfileSeg2D]()
    slot_segs.append(ProfileSeg2D.line(Vec2d(-0.5, -0.4), Vec2d(0.5, -0.4)))
    slot_segs.append(ProfileSeg2D.arc(Vec2d(0.5, 0.0), 0.4, -0.5 * GEOM_PI, 0.5 * GEOM_PI))
    slot_segs.append(ProfileSeg2D.line(Vec2d(0.5, 0.4), Vec2d(-0.5, 0.4)))
    slot_segs.append(ProfileSeg2D.arc(Vec2d(-0.5, 0.0), 0.4, 0.5 * GEOM_PI, 1.5 * GEOM_PI))
    var ext_slot = make_trimmed_extrude_profile(slot_segs, 1.5)
    var m_slot = tessellate_trimmed_brep_watertight(ext_slot, 0.01)
    var v_slot_exact = (1.0 * 0.8 + GEOM_PI * 0.4 * 0.4) * 1.5
    print("  Extrude Profile (Stadium): open=", m_slot.open_edges, " nm=", m_slot.non_manifold_edges, " V=", m_slot.volume, " exact=", v_slot_exact)
    assert_equal(m_slot.open_edges, 0)
    assert_equal(m_slot.non_manifold_edges, 0)
    assert_true(m_slot.is_watertight)
    assert_true(abs(m_slot.volume - v_slot_exact) / v_slot_exact < 0.015)

    # 2. `make_trimmed_revolve`: stepped tapered shaft (exact planes + cylinders + cone)
    var shaft_rz = List[Vec2d]()
    shaft_rz.append(Vec2d(0.0, 0.0))
    shaft_rz.append(Vec2d(0.9, 0.0))
    shaft_rz.append(Vec2d(0.9, 0.5))
    shaft_rz.append(Vec2d(0.5, 1.2))
    shaft_rz.append(Vec2d(0.5, 2.0))
    shaft_rz.append(Vec2d(0.0, 2.0))
    var rev_shaft = make_trimmed_revolve(shaft_rz)
    var m_rev = tessellate_trimmed_brep_watertight(rev_shaft, 0.01)
    var v_rev_exact = (
        GEOM_PI * 0.9 * 0.9 * 0.5
        + (GEOM_PI / 3.0) * 0.7 * (0.9 * 0.9 + 0.9 * 0.5 + 0.5 * 0.5)
        + GEOM_PI * 0.5 * 0.5 * 0.8
    )
    print("  Revolve (Stepped Shaft): faces=", len(rev_shaft.faces), " open=", m_rev.open_edges, " nm=", m_rev.non_manifold_edges, " V=", m_rev.volume, " exact=", v_rev_exact)
    assert_equal(m_rev.open_edges, 0)
    assert_equal(m_rev.non_manifold_edges, 0)
    assert_true(m_rev.is_watertight)
    assert_true(abs(m_rev.volume - v_rev_exact) / v_rev_exact < 0.015)

    # 2b. `make_trimmed_revolve`: hollow flanged bushing (closed ring profile with inner bore!)
    var bush_rz = List[Vec2d]()
    bush_rz.append(Vec2d(0.3, 0.0))
    bush_rz.append(Vec2d(0.8, 0.0))
    bush_rz.append(Vec2d(0.8, 1.0))
    bush_rz.append(Vec2d(0.3, 1.0))
    var rev_bush = make_trimmed_revolve(bush_rz)
    var m_bush = tessellate_trimmed_brep_watertight(rev_bush, 0.01)
    var v_bush_exact = GEOM_PI * (0.8 * 0.8 - 0.3 * 0.3) * 1.0
    print("  Revolve (Hollow Bushing): open=", m_bush.open_edges, " nm=", m_bush.non_manifold_edges, " V=", m_bush.volume, " exact=", v_bush_exact)
    assert_equal(m_bush.open_edges, 0)
    assert_equal(m_bush.non_manifold_edges, 0)
    assert_true(m_bush.is_watertight)
    assert_true(abs(m_bush.volume - v_bush_exact) / v_bush_exact < 0.015)

    # 3. `make_trimmed_loft`: 3-station multi-section smooth closed loft (NURBS walls + planar caps)
    var loft_secs = List[List[Vec3d]]()
    var n_sec_pts = 16
    var z_vals = Array[Float64, 3](fill=0.0)
    var rx_vals = Array[Float64, 3](fill=0.0)
    var ry_vals = Array[Float64, 3](fill=0.0)
    z_vals[0] = 0.0; rx_vals[0] = 0.8; ry_vals[0] = 0.8
    z_vals[1] = 1.0; rx_vals[1] = 0.65; ry_vals[1] = 0.55
    z_vals[2] = 2.0; rx_vals[2] = 0.5; ry_vals[2] = 0.5
    for k in range(3):
        var sec = List[Vec3d]()
        for i in range(n_sec_pts):
            var th = GEOM_TAU * (Float64(i) / Float64(n_sec_pts))
            sec.append(Vec3d(rx_vals[k] * cos(th), ry_vals[k] * sin(th), z_vals[k]))
        loft_secs.append(sec^)
    var loft_solid = make_trimmed_loft(loft_secs, 2)
    var m_loft = tessellate_trimmed_brep_watertight(loft_solid, 0.015)
    # Exact Simpson integral of cross-section area pi * rx(z) * ry(z) over [0, 2]
    var v_loft_exact = (2.0 / 6.0) * GEOM_PI * (
        0.8 * 0.8 + 4.0 * 0.65 * 0.55 + 0.5 * 0.5
    )
    print("  Loft (3-Section NURBS): faces=", len(loft_solid.faces), " open=", m_loft.open_edges, " nm=", m_loft.non_manifold_edges, " V=", m_loft.volume, " exact=", v_loft_exact)
    assert_equal(m_loft.open_edges, 0)
    assert_equal(m_loft.non_manifold_edges, 0)
    assert_true(m_loft.is_watertight)
    assert_true(abs(m_loft.volume - v_loft_exact) / v_loft_exact < 0.025)

    # 4. Boolean cut on Constructive Solid: Extruded L-bracket minus through-hole Cylinder
    var bore_l = make_trimmed_cylinder(Vec3d(-0.5, -0.5, -0.5), Vec3d(0.0, 0.0, 1.0), 0.28, 3.0)
    var res_ext_cut = brep_boolean_curved(ext_l, bore_l, BOOL_SUBTRACT)
    var solid_ext_cut = res_ext_cut[0].copy()
    var rep_ext_cut = res_ext_cut[1]
    var mesh_ext_cut = tessellate_trimmed_brep_watertight(solid_ext_cut, 0.01)
    var v_ext_cut_exact = v_ext_exact - GEOM_PI * 0.28 * 0.28 * 2.0
    var rel_err_ec = abs(mesh_ext_cut.volume - v_ext_cut_exact) / v_ext_cut_exact
    print(
        "  Extrude(L) - Cyl: used_gpu=", rep_ext_cut.used_gpu,
        " faces=", rep_ext_cut.output_faces,
        " tags=", len(solid_ext_cut.face_tags),
        " origins=", len(solid_ext_cut.face_origins),
        " open=", mesh_ext_cut.open_edges,
        " nm=", mesh_ext_cut.non_manifold_edges,
        " V=", mesh_ext_cut.volume,
        " exact=", v_ext_cut_exact,
        " rel_err=", rel_err_ec,
    )
    assert_true(rep_ext_cut.used_gpu)
    assert_equal(mesh_ext_cut.open_edges, 0)
    assert_equal(mesh_ext_cut.non_manifold_edges, 0)
    assert_true(mesh_ext_cut.is_watertight)
    assert_true(rel_err_ec < 0.02)
    # Verify persistent T-Naming metadata survived boolean split & merge
    assert_equal(len(solid_ext_cut.face_tags), len(solid_ext_cut.faces))
    assert_equal(len(solid_ext_cut.face_origins), len(solid_ext_cut.faces))

    # 4b. Boolean cut on Revolved Shaft: central bore Cylinder drilled through stepped shaft
    var bore_rev = make_trimmed_cylinder(Vec3d(0.0, 0.0, -0.5), Vec3d(0.0, 0.0, 1.0), 0.25, 3.0)
    var res_rev_cut = brep_boolean_curved(rev_shaft, bore_rev, BOOL_SUBTRACT)
    var solid_rev_cut = res_rev_cut[0].copy()
    var rep_rev_cut = res_rev_cut[1]
    var mesh_rev_cut = tessellate_trimmed_brep_watertight(solid_rev_cut, 0.01)
    var v_rev_cut_exact = v_rev_exact - GEOM_PI * 0.25 * 0.25 * 2.0
    var rel_err_rc = abs(mesh_rev_cut.volume - v_rev_cut_exact) / v_rev_cut_exact
    print(
        "  Revolve(Shaft) - Cyl: used_gpu=", rep_rev_cut.used_gpu,
        " faces=", rep_rev_cut.output_faces,
        " open=", mesh_rev_cut.open_edges,
        " nm=", mesh_rev_cut.non_manifold_edges,
        " V=", mesh_rev_cut.volume,
        " exact=", v_rev_cut_exact,
        " rel_err=", rel_err_rc,
    )
    assert_true(rep_rev_cut.used_gpu)
    assert_equal(mesh_rev_cut.open_edges, 0)
    assert_equal(mesh_rev_cut.non_manifold_edges, 0)
    assert_true(mesh_rev_cut.is_watertight)
    assert_true(rel_err_rc < 0.02)
    assert_equal(len(solid_rev_cut.face_tags), len(solid_rev_cut.faces))
    assert_equal(len(solid_rev_cut.face_origins), len(solid_rev_cut.faces))

    # 5. Direct verification that `orient3d_exact_batch_gpu` ran on GPU inside `_classify_face_vs_solid`
    var probe_box = make_trimmed_box(Vec3d(-0.2, -0.2, 0.5), Vec3d(0.2, 0.2, 1.5))
    var cls_in = classify_face_vs_solid_gpu(probe_box.faces[0], rev_shaft, m_rev)
    print("  GPU orient3d_exact_batch_gpu check: cls=", cls_in[0], " used_gpu=", cls_in[1])
    assert_equal(cls_in[0], CLASS_IN)
    assert_true(cls_in[1])
    var far_box = make_trimmed_box(Vec3d(-0.2, -0.2, 0.5), Vec3d(0.2, 0.2, 1.5))
    var cls_out = classify_face_vs_solid_gpu(rev_shaft.faces[0], far_box, tessellate_trimmed_brep_watertight(far_box, 0.02))
    assert_equal(cls_out[0], CLASS_OUT)


def _curve_arc_length_3d(curve: NurbsCurve3D, n_steps: Int = 1000) -> Float64:
    """High-precision Simpson quadrature of `int ||C'(u)|| du` over `curve.domain()`."""
    var dom = curve.domain()
    var n = n_steps if (n_steps % 2 == 0) else (n_steps + 1)
    var h = (dom.v - dom.u) / Float64(n)
    var acc = 0.0
    for i in range(n + 1):
        var u = dom.u + Float64(i) * h
        var speed = curve.eval_d2(u).d1.length()
        var w: Float64
        if i == 0 or i == n:
            w = 1.0
        elif i % 2 == 1:
            w = 4.0
        else:
            w = 2.0
        acc += w * speed
    return acc * (h / 3.0)


def test_trimmed_sweep_rmf_and_helix() raises:
    print("[12/14] Testing 3D S-bend RMF sweep pipe, 3D helix pipe & SweepPipe - Box...")

    # 1. 3D S-bend cubic NURBS spine with true inflection point (where Frenet frame would flip 180 deg)
    var ctrl = List[Vec3d]()
    ctrl.append(Vec3d(0.0, 0.0, -2.0))
    ctrl.append(Vec3d(0.55, 0.35, -0.7))
    ctrl.append(Vec3d(-0.55, -0.35, 0.7))
    ctrl.append(Vec3d(0.0, 0.0, 2.0))
    var knots = make_clamped_uniform_knots(4, 3)
    var s_spine = NurbsCurve3D.from_points(3, knots, ctrl)

    # Verify Bishop RMF smoothness (zero 180-deg inflection flip)
    var rmf = compute_bishop_rmf_frames(s_spine, 24)
    assert_equal(len(rmf), 24)
    for k in range(len(rmf) - 1):
        assert_true(rmf[k].x_dir.dot(rmf[k + 1].x_dir) > 0.9)
        assert_true(rmf[k].y_dir.dot(rmf[k + 1].y_dir) > 0.9)

    var r_pipe = 0.30
    var s_pipe = make_trimmed_sweep_pipe(s_spine, r_pipe, 24)
    var m_spipe = tessellate_trimmed_brep_watertight(s_pipe, 0.008)
    var l_sbend = _curve_arc_length_3d(s_spine, 1000)
    var v_sbend_exact = GEOM_PI * r_pipe * r_pipe * l_sbend
    var rel_err_s = abs(m_spipe.volume - v_sbend_exact) / v_sbend_exact
    print(
        "  S-Bend RMF Pipe: faces=", len(s_pipe.faces),
        " tris=", m_spipe.triangle_count,
        " open=", m_spipe.open_edges,
        " nm=", m_spipe.non_manifold_edges,
        " V=", m_spipe.volume,
        " exact=", v_sbend_exact,
        " rel_err=", rel_err_s,
    )
    assert_equal(m_spipe.open_edges, 0)
    assert_equal(m_spipe.non_manifold_edges, 0)
    assert_true(m_spipe.is_watertight)
    assert_true(rel_err_s < 0.01)
    assert_equal(len(s_pipe.face_tags), len(s_pipe.faces))
    assert_equal(len(s_pipe.face_origins), len(s_pipe.faces))

    # 1b. Arbitrary 2D square profile swept along the same S-bend spine
    var sq = List[Vec2d]()
    sq.append(Vec2d(-0.2, -0.2))
    sq.append(Vec2d(0.2, -0.2))
    sq.append(Vec2d(0.2, 0.2))
    sq.append(Vec2d(-0.2, 0.2))
    var sq_sweep = make_trimmed_sweep(s_spine, sq, 20)
    var m_sq = tessellate_trimmed_brep_watertight(sq_sweep, 0.01)
    var v_sq_exact = 0.16 * l_sbend
    var rel_err_sq = abs(m_sq.volume - v_sq_exact) / v_sq_exact
    print(
        "  S-Bend Square Sweep: open=", m_sq.open_edges,
        " nm=", m_sq.non_manifold_edges,
        " V=", m_sq.volume,
        " exact=", v_sq_exact,
        " rel_err=", rel_err_sq,
    )
    assert_equal(m_sq.open_edges, 0)
    assert_equal(m_sq.non_manifold_edges, 0)
    assert_true(m_sq.is_watertight)
    assert_true(rel_err_sq < 0.015)

    # 2. 3D Helical Pipe (R=1.0, pitch=0.9, turns=1.5, r_tube=0.18)
    var r_h = 1.0
    var pitch = 0.9
    var turns = 1.5
    var r_t = 0.18
    var helix = make_trimmed_pipe_helix(r_h, pitch, turns, r_t)
    var m_helix = tessellate_trimmed_brep_watertight(helix, 0.008)
    var l_helix = turns * sqrt((GEOM_TAU * r_h) * (GEOM_TAU * r_h) + pitch * pitch)
    var v_helix_exact = GEOM_PI * r_t * r_t * l_helix
    var rel_err_h = abs(m_helix.volume - v_helix_exact) / v_helix_exact
    print(
        "  3D Helical Pipe: faces=", len(helix.faces),
        " tris=", m_helix.triangle_count,
        " open=", m_helix.open_edges,
        " nm=", m_helix.non_manifold_edges,
        " V=", m_helix.volume,
        " exact=", v_helix_exact,
        " rel_err=", rel_err_h,
    )
    assert_equal(m_helix.open_edges, 0)
    assert_equal(m_helix.non_manifold_edges, 0)
    assert_true(m_helix.is_watertight)
    assert_true(rel_err_h < 0.02)

    # 3. Boolean cut: SweepPipe - Box (cuts upper portion at z = 0.6)
    var cut_box = make_trimmed_box(Vec3d(-1.5, -1.5, 0.6), Vec3d(1.5, 1.5, 3.0))
    var res_cut = brep_boolean_curved(s_pipe, cut_box, BOOL_SUBTRACT)
    var solid_cut = res_cut[0].copy()
    var rep_cut = res_cut[1]
    var m_cut = tessellate_trimmed_brep_watertight(solid_cut, 0.01)
    print(
        "  SweepPipe - Box: used_gpu=", rep_cut.used_gpu,
        " ssi_curves=", rep_cut.ssi_curves_found,
        " max_ssi_res=", rep_cut.max_ssi_residual,
        " faces=", rep_cut.output_faces,
        " open=", m_cut.open_edges,
        " nm=", m_cut.non_manifold_edges,
        " V=", m_cut.volume,
        " V_full=", m_spipe.volume,
    )
    assert_true(rep_cut.used_gpu)
    assert_true(rep_cut.ssi_curves_found >= 2)
    assert_equal(m_cut.open_edges, 0)
    assert_equal(m_cut.non_manifold_edges, 0)
    assert_true(m_cut.is_watertight)
    assert_true(m_cut.volume > 0.5 * m_spipe.volume and m_cut.volume < 0.8 * m_spipe.volume)


def test_coincident_coaxial_cylinders() raises:
    print("[13/14] Testing Coincident Curved-Face Imprinting on overlapping coaxial cylinders...")
    var R = 0.8
    var cyl_a = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), R, 2.0)
    var cyl_b = make_trimmed_cylinder(Vec3d(0.0, 0.0, 1.0), Vec3d(0.0, 0.0, 1.0), R, 2.0)

    # 1. Cyl_A U Cyl_B -> z in [0, 3], V = pi * R^2 * 3.0
    var res_u = brep_boolean_curved(cyl_a, cyl_b, BOOL_UNION)
    var solid_u = res_u[0].copy()
    var rep_u = res_u[1]
    var mesh_u = tessellate_trimmed_brep_watertight(solid_u, 0.008)
    var v_u_exact = GEOM_PI * R * R * 3.0
    var err_u = abs(mesh_u.volume - v_u_exact) / v_u_exact
    print(
        "  Coaxial Cyl_A U Cyl_B: used_gpu=", rep_u.used_gpu,
        " ssi_curves=", rep_u.ssi_curves_found,
        " common_blocks=", rep_u.common_blocks_count,
        " faces=", rep_u.output_faces,
        " open=", mesh_u.open_edges,
        " nm=", mesh_u.non_manifold_edges,
        " V=", mesh_u.volume,
        " exact=", v_u_exact,
        " rel_err=", err_u,
    )
    assert_true(rep_u.used_gpu)
    assert_equal(mesh_u.open_edges, 0)
    assert_equal(mesh_u.non_manifold_edges, 0)
    assert_true(mesh_u.is_watertight)
    assert_true(err_u < 0.01)

    # 2. Cyl_A - Cyl_B -> z in [0, 1], V = pi * R^2 * 1.0
    var res_s = brep_boolean_curved(cyl_a, cyl_b, BOOL_SUBTRACT)
    var solid_s = res_s[0].copy()
    var rep_s = res_s[1]
    var mesh_s = tessellate_trimmed_brep_watertight(solid_s, 0.008)
    var v_s_exact = GEOM_PI * R * R * 1.0
    var err_s = abs(mesh_s.volume - v_s_exact) / v_s_exact
    print(
        "  Coaxial Cyl_A - Cyl_B: used_gpu=", rep_s.used_gpu,
        " ssi_curves=", rep_s.ssi_curves_found,
        " faces=", rep_s.output_faces,
        " open=", mesh_s.open_edges,
        " nm=", mesh_s.non_manifold_edges,
        " V=", mesh_s.volume,
        " exact=", v_s_exact,
        " rel_err=", err_s,
    )
    assert_true(rep_s.used_gpu)
    assert_equal(mesh_s.open_edges, 0)
    assert_equal(mesh_s.non_manifold_edges, 0)
    assert_true(mesh_s.is_watertight)
    assert_true(err_s < 0.01)

    # 3. Cyl_A n Cyl_B -> z in [1, 2], V = pi * R^2 * 1.0
    var res_i = brep_boolean_curved(cyl_a, cyl_b, BOOL_INTERSECT)
    var solid_i = res_i[0].copy()
    var rep_i = res_i[1]
    var mesh_i = tessellate_trimmed_brep_watertight(solid_i, 0.008)
    var v_i_exact = GEOM_PI * R * R * 1.0
    var err_i = abs(mesh_i.volume - v_i_exact) / v_i_exact
    print(
        "  Coaxial Cyl_A n Cyl_B: used_gpu=", rep_i.used_gpu,
        " ssi_curves=", rep_i.ssi_curves_found,
        " faces=", rep_i.output_faces,
        " open=", mesh_i.open_edges,
        " nm=", mesh_i.non_manifold_edges,
        " V=", mesh_i.volume,
        " exact=", v_i_exact,
        " rel_err=", err_i,
    )
    assert_true(rep_i.used_gpu)
    assert_equal(mesh_i.open_edges, 0)
    assert_equal(mesh_i.non_manifold_edges, 0)
    assert_true(mesh_i.is_watertight)
    assert_true(err_i < 0.01)

    # 4. Coincident coplanar overlapping Boxes (Box_A [0,2]x[0,2]x[0,1] U Box_B [1,3]x[0,2]x[0,1] -> V = 6.0)
    var box_ca = make_trimmed_box(Vec3d(0.0, 0.0, 0.0), Vec3d(2.0, 2.0, 1.0))
    var box_cb = make_trimmed_box(Vec3d(1.0, 0.0, 0.0), Vec3d(3.0, 2.0, 1.0))
    var res_bu = brep_boolean_curved(box_ca, box_cb, BOOL_UNION)
    var mesh_bu = tessellate_trimmed_brep_watertight(res_bu[0], 0.02)
    print(
        "  Coplanar Box_A U Box_B: open=", mesh_bu.open_edges,
        " nm=", mesh_bu.non_manifold_edges,
        " V=", mesh_bu.volume,
    )
    assert_equal(mesh_bu.open_edges, 0)
    assert_equal(mesh_bu.non_manifold_edges, 0)
    assert_true(mesh_bu.is_watertight)
    assert_true(abs(mesh_bu.volume - 6.0) / 6.0 < 1.0e-5)


def test_multishell_void_cavity() raises:
    print("[14/14] Testing Multi-Shell Void / Cavity Lump Hierarchy (Box vs InnerSphere)...")
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var r_sph = 0.5
    var inner_sph = make_trimmed_sphere(Vec3d(0.0, 0.0, 0.0), r_sph)
    var v_sph_exact = (4.0 / 3.0) * GEOM_PI * r_sph * r_sph * r_sph
    var v_cav_exact = 8.0 - v_sph_exact

    # 1. Box - InnerSphere -> 2 shells (1 outer box + 1 inverted spherical void cavity)
    var res_sub = brep_boolean_curved(box, inner_sph, BOOL_SUBTRACT)
    var solid_sub = res_sub[0].copy()
    var rep_sub = res_sub[1]
    var mesh_sub = tessellate_trimmed_brep_watertight(solid_sub, 0.004)
    var shells_sub = analyze_trimmed_solid_shells(solid_sub, 0.004)

    var n_outer = 0
    var n_void = 0
    var vol_shell_sum = 0.0
    for si in range(len(shells_sub)):
        vol_shell_sum += shells_sub[si].signed_volume
        if shells_sub[si].is_void:
            n_void += 1
        else:
            n_outer += 1
    var err_cav = abs(mesh_sub.volume - v_cav_exact) / v_cav_exact
    print(
        "  Box - InnerSphere: used_gpu=", rep_sub.used_gpu,
        " shells=", len(shells_sub),
        " outer=", n_outer,
        " void=", n_void,
        " open=", mesh_sub.open_edges,
        " nm=", mesh_sub.non_manifold_edges,
        " V=", mesh_sub.volume,
        " shell_sum=", vol_shell_sum,
        " exact=", v_cav_exact,
        " rel_err=", err_cav,
    )
    assert_true(rep_sub.used_gpu)
    assert_equal(len(shells_sub), 2)
    assert_equal(n_outer, 1)
    assert_equal(n_void, 1)
    assert_equal(mesh_sub.open_edges, 0)
    assert_equal(mesh_sub.non_manifold_edges, 0)
    assert_true(mesh_sub.is_watertight)
    assert_true(err_cav < 0.01)

    # 2. Box U InnerSphere -> 1 outer box shell (V = 8.0)
    var res_uni = brep_boolean_curved(box, inner_sph, BOOL_UNION)
    var solid_uni = res_uni[0].copy()
    var mesh_uni = tessellate_trimmed_brep_watertight(solid_uni, 0.01)
    var shells_uni = analyze_trimmed_solid_shells(solid_uni, 0.01)
    print(
        "  Box U InnerSphere: shells=", len(shells_uni),
        " open=", mesh_uni.open_edges,
        " nm=", mesh_uni.non_manifold_edges,
        " V=", mesh_uni.volume,
    )
    assert_equal(len(shells_uni), 1)
    assert_true(not shells_uni[0].is_void)
    assert_equal(mesh_uni.open_edges, 0)
    assert_equal(mesh_uni.non_manifold_edges, 0)
    assert_true(abs(mesh_uni.volume - 8.0) / 8.0 < 1.0e-6)

    # 3. Box n InnerSphere -> 1 inner sphere shell (V = 0.5236)
    var res_int = brep_boolean_curved(box, inner_sph, BOOL_INTERSECT)
    var solid_int = res_int[0].copy()
    var mesh_int = tessellate_trimmed_brep_watertight(solid_int, 0.004)
    var shells_int = analyze_trimmed_solid_shells(solid_int, 0.004)
    var err_int = abs(mesh_int.volume - v_sph_exact) / v_sph_exact
    print(
        "  Box n InnerSphere: shells=", len(shells_int),
        " open=", mesh_int.open_edges,
        " nm=", mesh_int.non_manifold_edges,
        " V=", mesh_int.volume,
        " exact=", v_sph_exact,
        " rel_err=", err_int,
    )
    assert_equal(len(shells_int), 1)
    assert_true(not shells_int[0].is_void)
    assert_equal(mesh_int.open_edges, 0)
    assert_equal(mesh_int.non_manifold_edges, 0)
    assert_true(mesh_int.is_watertight)
    assert_true(err_int < 0.01)


def _make_single_edge_cap_cylinder(
    origin: Vec3d, radius: Float64, height: Float64
) -> TrimmedBRepSolid:
    """Build a watertight cylinder whose top & bottom caps are each a SINGLE 1-edge closed 360-deg circle."""
    var solid = TrimmedBRepSolid()
    var fr_bot = Frame3d.from_origin_z(origin, Vec3d(0.0, 0.0, 1.0))
    var fr_top = Frame3d(origin + Vec3d(0.0, 0.0, height), fr_bot.x_dir, fr_bot.y_dir, fr_bot.z_dir)

    var s_cyl = AnalyticSurf3D.make_cylinder(origin, Vec3d(0.0, 0.0, 1.0), radius)
    var s_top = AnalyticSurf3D.make_plane_frame(fr_top)
    var s_bot = AnalyticSurf3D.make_plane_frame(fr_bot)

    var vb = solid.add_vertex(s_cyl.eval_point(0.0, 0.0))
    var vt = solid.add_vertex(s_cyl.eval_point(0.0, height))

    var c_bot = NurbsCurve3D.make_circle_arc(fr_bot, radius, 0.0, GEOM_TAU)
    var c_top = NurbsCurve3D.make_circle_arc(fr_top, radius, 0.0, GEOM_TAU)
    var c_seam = NurbsCurve3D.make_line(solid.vertices[vb], solid.vertices[vt])

    var e_bot = solid.add_edge(vb, vb, c_bot)
    var e_top = solid.add_edge(vt, vt, c_top)
    var e_seam = solid.add_edge(vb, vt, c_seam)

    # Top cap: 1-edge closed circle (v0 == v1 == vt)
    var f_top = TrimmedFace(s_top, True)
    var l_top = UVLoop(True)
    l_top.add_coedge(
        CoEdge(e_top, c_top, PCurve2D(NurbsCurve2D.make_circle_arc(Vec2d(0.0, 0.0), radius, 0.0, GEOM_TAU), 0.0, 1.0), True)
    )
    f_top.set_outer_loop(l_top)

    # Bottom cap: 1-edge closed circle (v0 == v1 == vb, same_sense = False => outward normal -Z)
    var f_bot = TrimmedFace(s_bot, False)
    var l_bot = UVLoop(True)
    l_bot.add_coedge(
        CoEdge(e_bot, c_bot, PCurve2D(NurbsCurve2D.make_circle_arc(Vec2d(0.0, 0.0), radius, 0.0, GEOM_TAU), 0.0, 1.0), True)
    )
    f_bot.set_outer_loop(l_bot)

    # Full 360-deg cylindrical wall face
    var f_wall = TrimmedFace(s_cyl, True)
    var l_wall = UVLoop(True)
    l_wall.add_coedge(CoEdge(e_bot, c_bot, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(GEOM_TAU, 0.0)), 0.0, 1.0), True))
    l_wall.add_coedge(CoEdge(e_seam, c_seam, PCurve2D(NurbsCurve2D.make_line(Vec2d(GEOM_TAU, 0.0), Vec2d(GEOM_TAU, height)), 0.0, 1.0), True))
    l_wall.add_coedge(CoEdge(e_top, c_top, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, height), Vec2d(GEOM_TAU, height)), 0.0, 1.0), False))
    l_wall.add_coedge(CoEdge(e_seam, c_seam, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, height)), 0.0, 1.0), False))
    f_wall.set_outer_loop(l_wall)

    solid.faces.append(f_bot^)
    solid.faces.append(f_top^)
    solid.faces.append(f_wall^)
    solid.face_tags.append(Int32(0)); solid.face_origins.append("cyl1e:bot")
    solid.face_tags.append(Int32(1)); solid.face_origins.append("cyl1e:top")
    solid.face_tags.append(Int32(2)); solid.face_origins.append("cyl1e:wall")
    solid.recompute_aabbs()
    return solid^


def test_r5_sweep_hardening_closed_oring_and_1edge_imprint() raises:
    print("[15/15] Testing R5 sharp m>6 sweeps, closed O-ring holonomy sweep & 1-edge closed circle imprint...")

    # --- (a) Sharp 8-sided Octagon & 8-vert stepped L-bracket `make_trimmed_sweep` (degree-1 flat walls!) ---
    var line_spine = NurbsCurve3D.make_line(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 2.0))

    # Regular octagon inscribed in radius R_oct = 0.6 -> Area = 2 * sqrt(2) * R_oct^2, H = 2.0
    var r_oct = 0.6
    var oct_poly = List[Vec2d]()
    for i in range(8):
        var th = GEOM_TAU * (Float64(i) / 8.0)
        oct_poly.append(Vec2d(r_oct * cos(th), r_oct * sin(th)))
    var oct_sweep = make_trimmed_sweep(line_spine, oct_poly, 10)
    var m_oct = tessellate_trimmed_brep_watertight(oct_sweep, 0.015)
    var v_oct_exact = 2.0 * sqrt(2.0) * r_oct * r_oct * 2.0
    var err_oct = abs(m_oct.volume - v_oct_exact) / v_oct_exact
    # Verify 8 crisp degree-1 ruled lateral faces + 2 planar caps = 10 faces
    assert_equal(len(oct_sweep.faces), 10)
    for fi in range(2, 10):
        assert_true(oct_sweep.faces[fi].use_nurbs)
        assert_equal(oct_sweep.faces[fi].nurbs_surf.deg_u, 1)
    assert_equal(m_oct.open_edges, 0)
    assert_equal(m_oct.non_manifold_edges, 0)
    assert_true(m_oct.is_watertight)
    assert_true(err_oct < 1.0e-5)

    # 8-vertex non-convex stepped L-bracket (m = 8 > 6) swept along straight spine
    # Area = (2.0*0.5) + (0.5*1.5) + (0.4*0.4) = 1.0 + 0.75 + 0.16 = 1.91
    var step_l = List[Vec2d]()
    step_l.append(Vec2d(0.0, 0.0))
    step_l.append(Vec2d(2.0, 0.0))
    step_l.append(Vec2d(2.0, 0.5))
    step_l.append(Vec2d(0.9, 0.5))
    step_l.append(Vec2d(0.9, 0.9))
    step_l.append(Vec2d(0.5, 0.9))
    step_l.append(Vec2d(0.5, 2.0))
    step_l.append(Vec2d(0.0, 2.0))
    var l_sweep = make_trimmed_sweep(line_spine, step_l, 10)
    var m_l = tessellate_trimmed_brep_watertight(l_sweep, 0.015)
    var v_l_exact = 1.91 * 2.0
    var err_l = abs(m_l.volume - v_l_exact) / v_l_exact
    assert_equal(len(l_sweep.faces), 10)
    for fi in range(2, 10):
        assert_equal(l_sweep.faces[fi].nurbs_surf.deg_u, 1)
    assert_equal(m_l.open_edges, 0)
    assert_equal(m_l.non_manifold_edges, 0)
    assert_true(m_l.is_watertight)
    assert_true(err_l < 1.0e-5)

    # --- (b) Closed circular O-ring spine `make_trimmed_sweep_pipe` (0 caps/bulkheads, exact torus volume) ---
    var R_oring = 1.0
    var r_oring = 0.25
    var fr_xy = Frame3d.from_origin_z(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0))
    var oring_spine = NurbsCurve3D.make_circle_arc(fr_xy, R_oring, 0.0, GEOM_TAU)
    var oring = make_trimmed_sweep_pipe(oring_spine, r_oring, 36)
    var m_oring = tessellate_trimmed_brep_watertight(oring, 0.008)
    var v_oring_exact = 2.0 * GEOM_PI * GEOM_PI * R_oring * r_oring * r_oring
    var err_oring = abs(m_oring.volume - v_oring_exact) / v_oring_exact
    assert_equal(len(oring.faces), 2)
    assert_equal(m_oring.open_edges, 0)
    assert_equal(m_oring.non_manifold_edges, 0)
    assert_true(m_oring.is_watertight)
    assert_true(err_oring < 0.015)

    # Also verify closed-spine polygonal sweep (square ring: 4 lateral faces, 0 caps/bulkheads)
    var sq_ring = List[Vec2d]()
    sq_ring.append(Vec2d(-0.15, -0.15))
    sq_ring.append(Vec2d(0.15, -0.15))
    sq_ring.append(Vec2d(0.15, 0.15))
    sq_ring.append(Vec2d(-0.15, 0.15))
    var sq_oring = make_trimmed_sweep(oring_spine, sq_ring, 36)
    var m_sq_oring = tessellate_trimmed_brep_watertight(sq_oring, 0.01)
    var v_sq_oring_exact = 0.09 * GEOM_TAU * R_oring
    var err_sq_oring = abs(m_sq_oring.volume - v_sq_oring_exact) / v_sq_oring_exact
    assert_equal(len(sq_oring.faces), 4)
    assert_equal(m_sq_oring.open_edges, 0)
    assert_equal(m_sq_oring.non_manifold_edges, 0)
    assert_true(m_sq_oring.is_watertight)
    assert_true(err_sq_oring < 0.015)

    # Verify helix parameter guards reject zero-pitch & coil-colliding helices cleanly
    var bad_helix_pitch = make_trimmed_pipe_helix(1.0, 0.0, 2.0, 0.15)
    assert_equal(len(bad_helix_pitch.faces), 0)
    var bad_helix_coil = make_trimmed_pipe_helix(1.0, 0.2, 2.0, 0.15)
    assert_equal(len(bad_helix_coil.faces), 0)

    # --- (c) Coincident 1-edge closed circle imprint (`Box - SingleEdgeCapCyl` coplanar at z=1.0) ---
    var box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var r_1e = 0.4
    var h_1e = 1.0
    var cyl_1e = _make_single_edge_cap_cylinder(Vec3d(0.0, 0.0, 0.0), r_1e, h_1e)
    var m_cyl_1e = tessellate_trimmed_brep_watertight(cyl_1e, 0.01)
    assert_equal(m_cyl_1e.open_edges, 0)
    assert_equal(len(cyl_1e.faces[1].outer_loop.coedges), 1)  # Confirm 1-edge closed circle!
    var res_1e = brep_boolean_curved(box, cyl_1e, BOOL_SUBTRACT)
    var solid_1e = res_1e[0].copy()
    var m_1e = tessellate_trimmed_brep_watertight(solid_1e, 0.01)
    var v_1e_exact = 8.0 - GEOM_PI * r_1e * r_1e * h_1e
    var err_1e = abs(m_1e.volume - v_1e_exact) / v_1e_exact
    var hole_faces_1e = 0
    for fi in range(len(solid_1e.faces)):
        if len(solid_1e.faces[fi].inner_loops) >= 1:
            hole_faces_1e += 1
    assert_equal(m_1e.open_edges, 0)
    assert_equal(m_1e.non_manifold_edges, 0)
    assert_true(m_1e.is_watertight)
    assert_equal(hole_faces_1e, 1)
    assert_true(err_1e < 0.02)

    print(
        "  Octagon sweep: faces=", len(oct_sweep.faces), " err=", err_oct,
        " | Stepped-L(8v): faces=", len(l_sweep.faces), " err=", err_l,
        " | Closed O-ring: faces=", len(oring.faces), " open=", m_oring.open_edges,
        " V=", m_oring.volume, " exact=", v_oring_exact, " err=", err_oring,
        " | 1-edge imprint: holes=", hole_faces_1e, " open=", m_1e.open_edges,
        " V=", m_1e.volume, " exact=", v_1e_exact, " err=", err_1e,
    )


def _make_ruled_nurbs_wall_between(
    bot_pts: List[Vec4d], top_pts: List[Vec4d], ku: List[Float64]
) -> NurbsSurface3D:
    """Build exact degree-(3,1) ruled NURBS wall connecting `bot_pts` (v=0) to `top_pts` (v=1)."""
    var kv = make_clamped_uniform_knots(2, 1)
    var cpts = List[Vec4d]()
    for i in range(4):
        cpts.append(bot_pts[i])
        cpts.append(top_pts[i])
    return NurbsSurface3D(3, 1, ku, kv, 4, 2, cpts)


def _make_global_saddle_nurbs_slab(
    min_xy: Vec2d,
    max_xy: Vec2d,
    z_bot_base: Float64,
    z_top_base: Float64,
    saddle_amp: Float64,
) -> TrimmedBRepSolid:
    """Build a watertight 6-face 100% NURBS solid whose top and bottom surfaces lie on the exact
    global hyperbolic paraboloids `z_top(x,y) = z_top_base + amp*(x^2 - y^2)` and
    `z_bot(x,y) = z_bot_base + amp*(x^2 - y^2)` over `[x0, x1] x [y0, y1]`.
    """
    var solid = TrimmedBRepSolid()
    var x0 = min_xy.u
    var x1 = max_xy.u
    var y0 = min_xy.v
    var y1 = max_xy.v

    # Exact cubic Bernstein coefficients of x(s)^2 on [x0, x1] and y(t)^2 on [y0, y1]
    var cx = Array[Float64, 4](fill=0.0)
    cx[0] = x0 * x0
    cx[1] = (x0 * x0 + 2.0 * x0 * x1) / 3.0
    cx[2] = (2.0 * x0 * x1 + x1 * x1) / 3.0
    cx[3] = x1 * x1

    var cy = Array[Float64, 4](fill=0.0)
    cy[0] = y0 * y0
    cy[1] = (y0 * y0 + 2.0 * y0 * y1) / 3.0
    cy[2] = (2.0 * y0 * y1 + y1 * y1) / 3.0
    cy[3] = y1 * y1

    var ku = make_clamped_uniform_knots(4, 3)
    var kv = make_clamped_uniform_knots(4, 3)
    var bot_grid = List[Vec4d]()
    var top_grid = List[Vec4d]()
    for i in range(4):
        var xi = x0 + (x1 - x0) * (Float64(i) / 3.0)
        for j in range(4):
            var yj = y0 + (y1 - y0) * (Float64(j) / 3.0)
            var s_val = saddle_amp * (cx[i] - cy[j])
            bot_grid.append(Vec4d(xi, yj, z_bot_base + s_val, 1.0))
            top_grid.append(Vec4d(xi, yj, z_top_base + s_val, 1.0))

    var s_bot = NurbsSurface3D(3, 3, ku, kv, 4, 4, bot_grid)
    var s_top = NurbsSurface3D(3, 3, ku, kv, 4, 4, top_grid)

    var vb00 = solid.add_vertex(s_bot.eval_point(0.0, 0.0))
    var vb10 = solid.add_vertex(s_bot.eval_point(1.0, 0.0))
    var vb11 = solid.add_vertex(s_bot.eval_point(1.0, 1.0))
    var vb01 = solid.add_vertex(s_bot.eval_point(0.0, 1.0))

    var vt00 = solid.add_vertex(s_top.eval_point(0.0, 0.0))
    var vt10 = solid.add_vertex(s_top.eval_point(1.0, 0.0))
    var vt11 = solid.add_vertex(s_top.eval_point(1.0, 1.0))
    var vt01 = solid.add_vertex(s_top.eval_point(0.0, 1.0))

    var cb0_pts = List[Vec4d]()
    var cb1_pts = List[Vec4d]()
    var cb2_pts = List[Vec4d]()
    var cb3_pts = List[Vec4d]()
    var ct0_pts = List[Vec4d]()
    var ct1_pts = List[Vec4d]()
    var ct2_pts = List[Vec4d]()
    var ct3_pts = List[Vec4d]()
    for k in range(4):
        cb0_pts.append(bot_grid[k * 4 + 0])
        cb1_pts.append(bot_grid[3 * 4 + k])
        cb2_pts.append(bot_grid[(3 - k) * 4 + 3])
        cb3_pts.append(bot_grid[0 * 4 + (3 - k)])
        ct0_pts.append(top_grid[k * 4 + 0])
        ct1_pts.append(top_grid[3 * 4 + k])
        ct2_pts.append(top_grid[(3 - k) * 4 + 3])
        ct3_pts.append(top_grid[0 * 4 + (3 - k)])

    var eb0_c = NurbsCurve3D(3, ku, cb0_pts)
    var eb1_c = NurbsCurve3D(3, kv, cb1_pts)
    var eb2_c = NurbsCurve3D(3, ku, cb2_pts)
    var eb3_c = NurbsCurve3D(3, kv, cb3_pts)
    var eb0 = solid.add_edge(vb00, vb10, eb0_c)
    var eb1 = solid.add_edge(vb10, vb11, eb1_c)
    var eb2 = solid.add_edge(vb11, vb01, eb2_c)
    var eb3 = solid.add_edge(vb01, vb00, eb3_c)

    var et0_c = NurbsCurve3D(3, ku, ct0_pts)
    var et1_c = NurbsCurve3D(3, kv, ct1_pts)
    var et2_c = NurbsCurve3D(3, ku, ct2_pts)
    var et3_c = NurbsCurve3D(3, kv, ct3_pts)
    var et0 = solid.add_edge(vt00, vt10, et0_c)
    var et1 = solid.add_edge(vt10, vt11, et1_c)
    var et2 = solid.add_edge(vt11, vt01, et2_c)
    var et3 = solid.add_edge(vt01, vt00, et3_c)

    var ev0_c = NurbsCurve3D.make_line(solid.vertices[vb00], solid.vertices[vt00])
    var ev1_c = NurbsCurve3D.make_line(solid.vertices[vb10], solid.vertices[vt10])
    var ev2_c = NurbsCurve3D.make_line(solid.vertices[vb11], solid.vertices[vt11])
    var ev3_c = NurbsCurve3D.make_line(solid.vertices[vb01], solid.vertices[vt01])
    var ev0 = solid.add_edge(vb00, vt00, ev0_c)
    var ev1 = solid.add_edge(vb10, vt10, ev1_c)
    var ev2 = solid.add_edge(vb11, vt11, ev2_c)
    var ev3 = solid.add_edge(vb01, vt01, ev3_c)

    # Bottom NURBS saddle face (-Z outward => same_sense = False)
    var f_bot = TrimmedFace(s_bot, False)
    var l_bot = UVLoop(True)
    l_bot.add_coedge(CoEdge(eb0, eb0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_bot.add_coedge(CoEdge(eb1, eb1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_bot.add_coedge(CoEdge(eb2, eb2_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 1.0), Vec2d(0.0, 1.0)), 0.0, 1.0), True))
    l_bot.add_coedge(CoEdge(eb3, eb3_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(0.0, 0.0)), 0.0, 1.0), True))
    f_bot.set_outer_loop(l_bot)

    # Top NURBS saddle face (+Z outward => same_sense = True)
    var f_top = TrimmedFace(s_top, True)
    var l_top = UVLoop(True)
    l_top.add_coedge(CoEdge(et0, et0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_top.add_coedge(CoEdge(et1, et1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_top.add_coedge(CoEdge(et2, et2_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 1.0), Vec2d(0.0, 1.0)), 0.0, 1.0), True))
    l_top.add_coedge(CoEdge(et3, et3_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(0.0, 0.0)), 0.0, 1.0), True))
    f_top.set_outer_loop(l_top)

    # 4 exact ruled NURBS side walls connecting bottom & top saddle edges
    var w0_surf = _make_ruled_nurbs_wall_between(cb0_pts, ct0_pts, ku)
    var f_w0 = TrimmedFace(w0_surf, True)
    var l_w0 = UVLoop(True)
    l_w0.add_coedge(CoEdge(eb0, eb0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_w0.add_coedge(CoEdge(ev1, ev1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_w0.add_coedge(CoEdge(et0, et0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(1.0, 1.0)), 0.0, 1.0), False))
    l_w0.add_coedge(CoEdge(ev0, ev0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, 1.0)), 0.0, 1.0), False))
    f_w0.set_outer_loop(l_w0)

    var w1_surf = _make_ruled_nurbs_wall_between(cb1_pts, ct1_pts, kv)
    var f_w1 = TrimmedFace(w1_surf, True)
    var l_w1 = UVLoop(True)
    l_w1.add_coedge(CoEdge(eb1, eb1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_w1.add_coedge(CoEdge(ev2, ev2_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_w1.add_coedge(CoEdge(et1, et1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(1.0, 1.0)), 0.0, 1.0), False))
    l_w1.add_coedge(CoEdge(ev1, ev1_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, 1.0)), 0.0, 1.0), False))
    f_w1.set_outer_loop(l_w1)

    var w2_surf = _make_ruled_nurbs_wall_between(cb2_pts, ct2_pts, ku)
    var f_w2 = TrimmedFace(w2_surf, True)
    var l_w2 = UVLoop(True)
    l_w2.add_coedge(CoEdge(eb2, eb2_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_w2.add_coedge(CoEdge(ev3, ev3_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_w2.add_coedge(CoEdge(et2, et2_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(1.0, 1.0)), 0.0, 1.0), False))
    l_w2.add_coedge(CoEdge(ev2, ev2_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, 1.0)), 0.0, 1.0), False))
    f_w2.set_outer_loop(l_w2)

    var w3_surf = _make_ruled_nurbs_wall_between(cb3_pts, ct3_pts, kv)
    var f_w3 = TrimmedFace(w3_surf, True)
    var l_w3 = UVLoop(True)
    l_w3.add_coedge(CoEdge(eb3, eb3_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(1.0, 0.0)), 0.0, 1.0), True))
    l_w3.add_coedge(CoEdge(ev0, ev0_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(1.0, 0.0), Vec2d(1.0, 1.0)), 0.0, 1.0), True))
    l_w3.add_coedge(CoEdge(et3, et3_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 1.0), Vec2d(1.0, 1.0)), 0.0, 1.0), False))
    l_w3.add_coedge(CoEdge(ev3, ev3_c, PCurve2D(NurbsCurve2D.make_line(Vec2d(0.0, 0.0), Vec2d(0.0, 1.0)), 0.0, 1.0), False))
    f_w3.set_outer_loop(l_w3)

    solid.faces.append(f_bot^)
    solid.faces.append(f_top^)
    solid.faces.append(f_w0^)
    solid.faces.append(f_w1^)
    solid.faces.append(f_w2^)
    solid.faces.append(f_w3^)
    solid.face_tags.append(Int32(0)); solid.face_origins.append("gslab:bot_nurbs")
    solid.face_tags.append(Int32(1)); solid.face_origins.append("gslab:top_nurbs")
    solid.face_tags.append(Int32(2)); solid.face_origins.append("gslab:wall0")
    solid.face_tags.append(Int32(3)); solid.face_origins.append("gslab:wall1")
    solid.face_tags.append(Int32(4)); solid.face_origins.append("gslab:wall2")
    solid.face_tags.append(Int32(5)); solid.face_origins.append("gslab:wall3")
    solid.recompute_aabbs()
    return solid^


def test_coincident_cone_torus_nurbs_imprinting() raises:
    print("[16/16] Testing Coincident Cone-Cone, Torus-Torus & NURBS-NURBS Face Imprinting...")

    # --- 16a: Overlapping Coaxial Cone Frustums (same apex z=3.0 & half-angle atan2(1, 3)) ---
    # Cone_A: z in [0.0, 1.5], r(0)=1.0, r(1.5)=0.5
    # Cone_B: z in [0.75, 2.25], r(0.75)=0.75, r(2.25)=0.25
    var cone_a = make_trimmed_cone(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0, 1.5, 0.5)
    var cone_b = make_trimmed_cone(Vec3d(0.0, 0.0, 0.75), Vec3d(0.0, 0.0, 1.0), 0.75, 1.5, 0.25)

    # Direct coincident analytic Cone-Cone SSI detection check
    var cone_ssi_same = intersect_analytic_surfaces(
        cone_a.faces[0].analytic_surf, cone_b.faces[0].analytic_surf, 1.0e-9
    )
    assert_true(cone_ssi_same.coincident)
    var cone_diff_apex = AnalyticSurf3D.make_cone(
        Vec3d(0.0, 0.0, 2.5), Vec3d(0.0, 0.0, -1.0), 0.25, atan2(0.5, 1.5)
    )
    var cone_ssi_diff = intersect_analytic_surfaces(
        cone_a.faces[0].analytic_surf, cone_diff_apex, 1.0e-9
    )
    assert_false(cone_ssi_diff.coincident)

    # Cone_A U Cone_B -> frustum z in [0, 2.25], r_bot = 1.0, r_top = 0.25
    var res_cu = brep_boolean_curved(cone_a, cone_b, BOOL_UNION)
    var solid_cu = res_cu[0].copy()
    var rep_cu = res_cu[1]
    var mesh_cu = tessellate_trimmed_brep_watertight(solid_cu, 0.006)
    var v_cu_exact = (GEOM_PI / 3.0) * 2.25 * (1.0 * 1.0 + 1.0 * 0.25 + 0.25 * 0.25)
    var err_cu = abs(mesh_cu.volume - v_cu_exact) / v_cu_exact
    print(
        "  16a Cone_A U Cone_B: used_gpu=", rep_cu.used_gpu,
        " ssi_curves=", rep_cu.ssi_curves_found,
        " faces=", rep_cu.output_faces,
        " open=", mesh_cu.open_edges,
        " nm=", mesh_cu.non_manifold_edges,
        " V=", mesh_cu.volume,
        " exact=", v_cu_exact,
        " rel_err=", err_cu,
    )
    assert_true(rep_cu.used_gpu)
    assert_equal(mesh_cu.open_edges, 0)
    assert_equal(mesh_cu.non_manifold_edges, 0)
    assert_true(mesh_cu.is_watertight)
    assert_true(err_cu < 0.01)

    # Cone_A - Cone_B -> frustum z in [0, 0.75], r_bot = 1.0, r_top = 0.75
    var res_cs = brep_boolean_curved(cone_a, cone_b, BOOL_SUBTRACT)
    var solid_cs = res_cs[0].copy()
    var rep_cs = res_cs[1]
    var mesh_cs = tessellate_trimmed_brep_watertight(solid_cs, 0.006)
    var v_cs_exact = (GEOM_PI / 3.0) * 0.75 * (1.0 * 1.0 + 1.0 * 0.75 + 0.75 * 0.75)
    var err_cs = abs(mesh_cs.volume - v_cs_exact) / v_cs_exact
    print(
        "  16a Cone_A - Cone_B: used_gpu=", rep_cs.used_gpu,
        " ssi_curves=", rep_cs.ssi_curves_found,
        " faces=", rep_cs.output_faces,
        " open=", mesh_cs.open_edges,
        " nm=", mesh_cs.non_manifold_edges,
        " V=", mesh_cs.volume,
        " exact=", v_cs_exact,
        " rel_err=", err_cs,
    )
    assert_true(rep_cs.used_gpu)
    assert_equal(mesh_cs.open_edges, 0)
    assert_equal(mesh_cs.non_manifold_edges, 0)
    assert_true(mesh_cs.is_watertight)
    assert_true(err_cs < 0.01)

    # --- 16b: Coincident NURBS Saddle Slabs (exact z = +-1.0 + 0.25*(x^2 - y^2), shifted in X) ---
    var slab_a = _make_global_saddle_nurbs_slab(Vec2d(-1.0, -1.0), Vec2d(1.0, 1.0), -1.0, 1.0, 0.25)
    var slab_b = _make_global_saddle_nurbs_slab(Vec2d(0.0, -1.0), Vec2d(2.0, 1.0), -1.0, 1.0, 0.25)

    # Slab_A U Slab_B -> x in [-1, 2], y in [-1, 1], height 2.0 everywhere -> exact V = 12.0
    var res_su = brep_boolean_curved(slab_a, slab_b, BOOL_UNION)
    var solid_su = res_su[0].copy()
    var rep_su = res_su[1]
    var mesh_su = tessellate_trimmed_brep_watertight(solid_su, 0.01)
    var v_su_exact = 12.0
    var err_su = abs(mesh_su.volume - v_su_exact) / v_su_exact
    print(
        "  16b NURBS Slab_A U Slab_B: used_gpu=", rep_su.used_gpu,
        " ssi_curves=", rep_su.ssi_curves_found,
        " faces=", rep_su.output_faces,
        " open=", mesh_su.open_edges,
        " nm=", mesh_su.non_manifold_edges,
        " V=", mesh_su.volume,
        " exact=", v_su_exact,
        " rel_err=", err_su,
    )
    assert_true(rep_su.used_gpu)
    assert_equal(mesh_su.open_edges, 0)
    assert_equal(mesh_su.non_manifold_edges, 0)
    assert_true(mesh_su.is_watertight)
    assert_true(err_su < 0.01)

    # Slab_A - Slab_B -> x in [-1, 0], y in [-1, 1], height 2.0 everywhere -> exact V = 4.0
    var res_ss = brep_boolean_curved(slab_a, slab_b, BOOL_SUBTRACT)
    var solid_ss = res_ss[0].copy()
    var rep_ss = res_ss[1]
    var mesh_ss = tessellate_trimmed_brep_watertight(solid_ss, 0.01)
    var v_ss_exact = 4.0
    var err_ss = abs(mesh_ss.volume - v_ss_exact) / v_ss_exact
    print(
        "  16b NURBS Slab_A - Slab_B: used_gpu=", rep_ss.used_gpu,
        " ssi_curves=", rep_ss.ssi_curves_found,
        " faces=", rep_ss.output_faces,
        " open=", mesh_ss.open_edges,
        " nm=", mesh_ss.non_manifold_edges,
        " V=", mesh_ss.volume,
        " exact=", v_ss_exact,
        " rel_err=", err_ss,
    )
    assert_true(rep_ss.used_gpu)
    assert_equal(mesh_ss.open_edges, 0)
    assert_equal(mesh_ss.non_manifold_edges, 0)
    assert_true(mesh_ss.is_watertight)
    assert_true(err_ss < 0.01)

    # --- 16c: Coincident Torus detection + identical & rotated Torus boolean imprinting ---
    var R_tor = 1.0
    var r_tor = 0.3
    var t_surf_a = AnalyticSurf3D.make_torus(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), R_tor, r_tor)
    var t_surf_same = AnalyticSurf3D.make_torus(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, -1.0), R_tor, r_tor)
    var t_surf_shift = AnalyticSurf3D.make_torus(Vec3d(0.05, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), R_tor, r_tor)
    var t_surf_tilt = AnalyticSurf3D.make_torus(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 1.0, 0.0), R_tor, r_tor)
    var t_surf_rad = AnalyticSurf3D.make_torus(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), R_tor, r_tor + 0.05)

    assert_true(intersect_analytic_surfaces(t_surf_a, t_surf_same, 1.0e-9).coincident)
    assert_false(intersect_analytic_surfaces(t_surf_a, t_surf_shift, 1.0e-9).coincident)
    assert_false(intersect_analytic_surfaces(t_surf_a, t_surf_tilt, 1.0e-9).coincident)
    assert_false(intersect_analytic_surfaces(t_surf_a, t_surf_rad, 1.0e-9).coincident)

    var tor_a = make_trimmed_torus(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), R_tor, r_tor)
    var tor_b = make_trimmed_torus(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), R_tor, r_tor)
    var v_tor_exact = 2.0 * GEOM_PI * GEOM_PI * R_tor * r_tor * r_tor

    # Identical Torus_A U Torus_B
    var res_tu = brep_boolean_curved(tor_a, tor_b, BOOL_UNION)
    var mesh_tu = tessellate_trimmed_brep_watertight(res_tu[0], 0.008)
    var err_tu = abs(mesh_tu.volume - v_tor_exact) / v_tor_exact
    print(
        "  16c Torus_A U Torus_B: used_gpu=", res_tu[1].used_gpu,
        " faces=", res_tu[1].output_faces,
        " open=", mesh_tu.open_edges,
        " nm=", mesh_tu.non_manifold_edges,
        " V=", mesh_tu.volume,
        " exact=", v_tor_exact,
        " rel_err=", err_tu,
    )
    assert_true(res_tu[1].used_gpu)
    assert_equal(mesh_tu.open_edges, 0)
    assert_equal(mesh_tu.non_manifold_edges, 0)
    assert_true(mesh_tu.is_watertight)
    assert_true(err_tu < 0.015)

    # Identical Torus_A n Torus_B
    var res_ti = brep_boolean_curved(tor_a, tor_b, BOOL_INTERSECT)
    var mesh_ti = tessellate_trimmed_brep_watertight(res_ti[0], 0.008)
    var err_ti = abs(mesh_ti.volume - v_tor_exact) / v_tor_exact
    print(
        "  16c Torus_A n Torus_B: used_gpu=", res_ti[1].used_gpu,
        " faces=", res_ti[1].output_faces,
        " open=", mesh_ti.open_edges,
        " nm=", mesh_ti.non_manifold_edges,
        " V=", mesh_ti.volume,
        " exact=", v_tor_exact,
        " rel_err=", err_ti,
    )
    assert_true(res_ti[1].used_gpu)
    assert_equal(mesh_ti.open_edges, 0)
    assert_equal(mesh_ti.non_manifold_edges, 0)
    assert_true(mesh_ti.is_watertight)
    assert_true(err_ti < 0.015)

    # Seam-offset coincident Torus_A U rotate(Torus_A, Z, pi/4) (exercises periodic u-seam imprinting!)
    var tor_rot = rotate_trimmed_solid(tor_a, Vec3d(0.0, 0.0, 1.0), 0.25 * GEOM_PI)
    var res_tr = brep_boolean_curved(tor_a, tor_rot, BOOL_UNION)
    var mesh_tr = tessellate_trimmed_brep_watertight(res_tr[0], 0.008)
    var err_tr = abs(mesh_tr.volume - v_tor_exact) / v_tor_exact
    print(
        "  16c Torus_A U RotatedTorus(45deg): used_gpu=", res_tr[1].used_gpu,
        " faces=", res_tr[1].output_faces,
        " open=", mesh_tr.open_edges,
        " nm=", mesh_tr.non_manifold_edges,
        " V=", mesh_tr.volume,
        " exact=", v_tor_exact,
        " rel_err=", err_tr,
    )
    assert_true(res_tr[1].used_gpu)
    assert_equal(mesh_tr.open_edges, 0)
    assert_equal(mesh_tr.non_manifold_edges, 0)
    assert_true(mesh_tr.is_watertight)
    assert_true(err_tr < 0.015)


def test_r7_grazing_tangent_ssi_and_cells_builder() raises:
    print("[17/17] Testing Grazing Tangent SSI + N-Solid General Fuse & Cell Decomposition...")

    # --- 17a: Grazing / Higher-Order Tangent SSI Detection ---
    # 1. Parallel Cylinder-Cylinder external tangency (d == r1 + r2)
    var c_ext1 = AnalyticSurf3D.make_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.5)
    var c_ext2 = AnalyticSurf3D.make_cylinder(Vec3d(1.2, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.7)
    var r_cc_ext = intersect_analytic_surfaces(c_ext1, c_ext2, 1.0e-9)
    assert_true(r_cc_ext.tangent)
    assert_false(r_cc_ext.coincident)
    assert_equal(len(r_cc_ext.curves), 1)
    assert_equal(r_cc_ext.curves[0].kind, SSI_CURVE_LINE)
    assert_true(len(r_cc_ext.curves[0].points) >= 2)
    assert_true((r_cc_ext.tangency_point - Vec3d(0.5, 0.0, 0.0)).length() < 1.0e-12)
    for k in range(len(r_cc_ext.curves[0].points)):
        var pt = r_cc_ext.curves[0].points[k]
        assert_true(c_ext1.distance_to_point(pt) < 1.0e-12)
        assert_true(c_ext2.distance_to_point(pt) < 1.0e-12)
    # Dedicated span helper check
    var r_cc_span = intersect_parallel_cylinders_tangent(c_ext1, c_ext2, -2.0, 3.0, 1.0e-9)
    assert_true(r_cc_span.tangent)
    assert_equal(len(r_cc_span.curves), 1)
    assert_true(abs(r_cc_span.curves[0].t_min - (-2.0)) < 1.0e-12)
    assert_true(abs(r_cc_span.curves[0].t_max - 3.0) < 1.0e-12)

    # 2. Parallel Cylinder-Cylinder internal tangency (d == |r1 - r2|, both orderings & anti-parallel axis)
    var c_int_big = AnalyticSurf3D.make_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0)
    var c_int_sml = AnalyticSurf3D.make_cylinder(Vec3d(0.6, 0.0, 0.0), Vec3d(0.0, 0.0, -1.0), 0.4)
    var r_cc_int = intersect_analytic_surfaces(c_int_big, c_int_sml, 1.0e-9)
    assert_true(r_cc_int.tangent)
    assert_equal(len(r_cc_int.curves), 1)
    assert_equal(r_cc_int.curves[0].kind, SSI_CURVE_LINE)
    assert_true((r_cc_int.tangency_point - Vec3d(1.0, 0.0, 0.0)).length() < 1.0e-12)
    for k in range(5):
        var pt = r_cc_int.curves[0].eval_point(Float64(k - 2) * 0.5)
        assert_true(c_int_big.distance_to_point(pt) < 1.0e-12)
        assert_true(c_int_sml.distance_to_point(pt) < 1.0e-12)
    var r_cc_int_rev = intersect_analytic_surfaces(c_int_sml, c_int_big, 1.0e-9)
    assert_true(r_cc_int_rev.tangent)
    assert_true((r_cc_int_rev.tangency_point - Vec3d(1.0, 0.0, 0.0)).length() < 1.0e-12)

    # 3. Tangent Plane-Cylinder (|dot(n, a)| < 1e-6, |signed_dist| == R)
    var pl_tan = AnalyticSurf3D.make_plane(Vec3d(1.0, 0.0, 0.0), Vec3d(1.0, 0.0, 0.0))
    var cyl_tan = AnalyticSurf3D.make_cylinder(Vec3d(1.5, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.5)
    var r_pc_tan = intersect_analytic_surfaces(pl_tan, cyl_tan, 1.0e-9)
    assert_true(r_pc_tan.tangent)
    assert_equal(len(r_pc_tan.curves), 1)
    assert_equal(r_pc_tan.curves[0].kind, SSI_CURVE_LINE)
    assert_true((r_pc_tan.tangency_point - Vec3d(1.0, 0.0, 0.0)).length() < 1.0e-12)
    for k in range(5):
        var pt = r_pc_tan.curves[0].eval_point(Float64(k - 2) * 0.5)
        assert_true(pl_tan.distance_to_point(pt) < 1.0e-12)
        assert_true(cyl_tan.distance_to_point(pt) < 1.0e-12)

    # 4. Tangent Plane-Sphere (||d| - R| <= tol)
    var sp_tan = AnalyticSurf3D.make_sphere(Vec3d(0.0, 0.0, 2.0), 1.0)
    var pl_sp = AnalyticSurf3D.make_plane(Vec3d(0.0, 0.0, 1.0), Vec3d(0.0, 0.0, 1.0))
    var r_ps_tan = intersect_analytic_surfaces(pl_sp, sp_tan, 1.0e-9)
    assert_true(r_ps_tan.tangent)
    assert_equal(len(r_ps_tan.curves), 0)
    assert_equal(len(r_ps_tan.isolated_points), 1)
    assert_true((r_ps_tan.tangency_point - Vec3d(0.0, 0.0, 1.0)).length() < 1.0e-12)
    assert_true(pl_sp.distance_to_point(r_ps_tan.tangency_point) < 1.0e-12)
    assert_true(sp_tan.distance_to_point(r_ps_tan.tangency_point) < 1.0e-12)

    # 5. Tangent Sphere-Sphere (external & internal)
    var sp_a = AnalyticSurf3D.make_sphere(Vec3d(0.0, 0.0, 0.0), 1.0)
    var sp_ext = AnalyticSurf3D.make_sphere(Vec3d(1.7, 0.0, 0.0), 0.7)
    var r_ss_ext = intersect_analytic_surfaces(sp_a, sp_ext, 1.0e-9)
    assert_true(r_ss_ext.tangent)
    assert_equal(len(r_ss_ext.curves), 0)
    assert_equal(len(r_ss_ext.isolated_points), 1)
    assert_true((r_ss_ext.tangency_point - Vec3d(1.0, 0.0, 0.0)).length() < 1.0e-12)

    var sp_int = AnalyticSurf3D.make_sphere(Vec3d(0.4, 0.0, 0.0), 0.6)
    var r_ss_int = intersect_analytic_surfaces(sp_a, sp_int, 1.0e-9)
    assert_true(r_ss_int.tangent)
    assert_equal(len(r_ss_int.curves), 0)
    assert_equal(len(r_ss_int.isolated_points), 1)
    assert_true((r_ss_int.tangency_point - Vec3d(1.0, 0.0, 0.0)).length() < 1.0e-12)

    # Non-tangent transversal check -> tangent must remain False
    var sp_trans = AnalyticSurf3D.make_sphere(Vec3d(1.0, 0.0, 0.0), 1.0)
    assert_false(intersect_analytic_surfaces(sp_a, sp_trans, 1.0e-9).tangent)

    # --- 17a-bool: Booleans on Externally Tangent Cylinders & Cylinder Tangent to Box ---
    # Two externally tangent cylinders touching along seam line x = 0.5, y = 0, z in [0, 2]
    var tc1 = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.5, 2.0)
    var tc2 = make_trimmed_cylinder(Vec3d(1.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.5, 2.0)
    var v_tc = GEOM_PI * 0.5 * 0.5 * 2.0

    var res_tcu = brep_boolean_curved(tc1, tc2, BOOL_UNION)
    var m_tcu = tessellate_trimmed_brep_watertight(res_tcu[0], 0.008)
    var err_tcu = abs(m_tcu.volume - 2.0 * v_tc) / (2.0 * v_tc)
    print(
        "  17a Tangent Cyl1 U Cyl2 (X-seam): open=", m_tcu.open_edges,
        " nm=", m_tcu.non_manifold_edges,
        " V=", m_tcu.volume, " exact=", 2.0 * v_tc, " rel_err=", err_tcu,
    )
    assert_equal(m_tcu.open_edges, 0)
    assert_equal(m_tcu.non_manifold_edges, 0)
    assert_true(m_tcu.is_watertight)
    assert_true(err_tcu < 0.005)

    var res_tcs = brep_boolean_curved(tc1, tc2, BOOL_SUBTRACT)
    var m_tcs = tessellate_trimmed_brep_watertight(res_tcs[0], 0.008)
    var err_tcs = abs(m_tcs.volume - v_tc) / v_tc
    print(
        "  17a Tangent Cyl1 - Cyl2 (X-seam): open=", m_tcs.open_edges,
        " nm=", m_tcs.non_manifold_edges,
        " V=", m_tcs.volume, " exact=", v_tc, " rel_err=", err_tcs,
    )
    assert_equal(m_tcs.open_edges, 0)
    assert_equal(m_tcs.non_manifold_edges, 0)
    assert_true(m_tcs.is_watertight)
    assert_true(err_tcs < 0.005)

    # Externally tangent cylinders touching mid-wall along Y (y = 0.5, x = 0)
    var tc_y = make_trimmed_cylinder(Vec3d(0.0, 1.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.5, 2.0)
    var res_tcy = brep_boolean_curved(tc1, tc_y, BOOL_UNION)
    var m_tcy = tessellate_trimmed_brep_watertight(res_tcy[0], 0.008)
    var err_tcy = abs(m_tcy.volume - 2.0 * v_tc) / (2.0 * v_tc)
    print(
        "  17a Tangent Cyl1 U CylY (Y-wall): open=", m_tcy.open_edges,
        " nm=", m_tcy.non_manifold_edges,
        " V=", m_tcy.volume, " exact=", 2.0 * v_tc, " rel_err=", err_tcy,
    )
    assert_equal(m_tcy.open_edges, 0)
    assert_equal(m_tcy.non_manifold_edges, 0)
    assert_true(m_tcy.is_watertight)
    assert_true(err_tcy < 0.005)

    # Cylinder resting tangentially on Box x = +1 face
    var t_box = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(1.0, 1.0, 1.0))
    var t_cyl = make_trimmed_cylinder(Vec3d(1.5, 0.0, -1.0), Vec3d(0.0, 0.0, 1.0), 0.5, 2.0)
    var res_tbu = brep_boolean_curved(t_box, t_cyl, BOOL_UNION)
    var m_tbu = tessellate_trimmed_brep_watertight(res_tbu[0], 0.008)
    var v_tbu_exact = 8.0 + v_tc
    var err_tbu = abs(m_tbu.volume - v_tbu_exact) / v_tbu_exact
    print(
        "  17a Tangent Box U Cyl: open=", m_tbu.open_edges,
        " nm=", m_tbu.non_manifold_edges,
        " V=", m_tbu.volume, " exact=", v_tbu_exact, " rel_err=", err_tbu,
    )
    assert_equal(m_tbu.open_edges, 0)
    assert_equal(m_tbu.non_manifold_edges, 0)
    assert_true(m_tbu.is_watertight)
    assert_true(err_tbu < 0.005)

    var res_tbs = brep_boolean_curved(t_box, t_cyl, BOOL_SUBTRACT)
    var m_tbs = tessellate_trimmed_brep_watertight(res_tbs[0], 0.008)
    assert_equal(m_tbs.open_edges, 0)
    assert_equal(m_tbs.non_manifold_edges, 0)
    assert_true(m_tbs.is_watertight)
    assert_true(abs(m_tbs.volume - 8.0) / 8.0 < 1.0e-5)

    # Internally tangent cylinders: Cyl_big (r=1.0) & Cyl_small (r=0.5) touching along x = 1.0
    var tc_big = make_trimmed_cylinder(Vec3d(0.0, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 1.0, 2.0)
    var tc_sml = make_trimmed_cylinder(Vec3d(0.5, 0.0, 0.0), Vec3d(0.0, 0.0, 1.0), 0.5, 2.0)
    var v_big_exact = GEOM_PI * 1.0 * 1.0 * 2.0
    var res_tiu = brep_boolean_curved(tc_big, tc_sml, BOOL_UNION)
    var m_tiu = tessellate_trimmed_brep_watertight(res_tiu[0], 0.008)
    var err_tiu = abs(m_tiu.volume - v_big_exact) / v_big_exact
    print(
        "  17a Internal Tangent CylBig U CylSml: open=", m_tiu.open_edges,
        " nm=", m_tiu.non_manifold_edges,
        " V=", m_tiu.volume, " exact=", v_big_exact, " rel_err=", err_tiu,
    )
    assert_equal(m_tiu.open_edges, 0)
    assert_equal(m_tiu.non_manifold_edges, 0)
    assert_true(m_tiu.is_watertight)
    assert_true(err_tiu < 0.005)

    var res_tii = brep_boolean_curved(tc_big, tc_sml, BOOL_INTERSECT)
    var m_tii = tessellate_trimmed_brep_watertight(res_tii[0], 0.008)
    var err_tii = abs(m_tii.volume - v_tc) / v_tc
    print(
        "  17a Internal Tangent CylBig n CylSml: open=", m_tii.open_edges,
        " nm=", m_tii.non_manifold_edges,
        " V=", m_tii.volume, " exact=", v_tc, " rel_err=", err_tii,
    )
    assert_equal(m_tii.open_edges, 0)
    assert_equal(m_tii.non_manifold_edges, 0)
    assert_true(m_tii.is_watertight)
    assert_true(err_tii < 0.005)

    # --- 17b: N-Solid General Fuse & Cell Decomposition (`brep_cells_builder_v6`) ---
    # 3 mutually intersecting mixed planar + curved solids (Box_A, Box_B, Cyl_C)
    # producing all 7 non-empty Venn diagram regions: 001, 010, 011, 100, 101, 110, 111
    var box_a = make_trimmed_box(Vec3d(-1.0, -1.0, -1.0), Vec3d(0.5, 0.5, 0.5))
    var box_b = make_trimmed_box(Vec3d(-0.5, -0.5, -0.5), Vec3d(1.0, 1.0, 1.0))
    var r_c = 0.35
    var cyl_c = make_trimmed_cylinder(Vec3d(0.0, 0.0, -0.8), Vec3d(0.0, 0.0, 1.0), r_c, 2.1)

    var inputs = List[TrimmedBRepSolid]()
    inputs.append(box_a^)
    inputs.append(box_b^)
    inputs.append(cyl_c^)

    var cb_res = brep_cells_builder_v6(inputs, True)
    print(
        "  17b CellsBuilder(Box_A, Box_B, Cyl_C): ok=", cb_res.ok,
        " used_gpu=", cb_res.used_gpu,
        " n_cells=", len(cb_res.cells),
        " total_V=", cb_res.total_volume,
    )
    assert_true(cb_res.ok)
    assert_true(cb_res.used_gpu)
    assert_equal(cb_res.n_inputs, 3)
    assert_equal(len(cb_res.cells), 7)

    var disk_c = GEOM_PI * r_c * r_c
    var v_a_exact = 3.375
    var v_b_exact = 3.375
    var v_c_exact = 2.1 * disk_c
    var v_union_exact = 5.75 + 0.3 * disk_c
    var v_inter_exact = 1.0 * disk_c
    var v_xor_exact = 4.75 + 0.5 * disk_c
    var v_ab_only_exact = 1.0 - 1.0 * disk_c

    var seen_mask = List[Int](length=8, fill=0)
    var sum_v = Array[Float64, 3](fill=0.0)
    var sum_all: Float64 = 0.0
    for i in range(len(cb_res.cells)):
        var cell = cb_res.cells[i].copy()
        var m = Int(cell.membership_mask)
        print(
            "    cell[", i, "] mask=", m,
            " open=", cell.open_edges,
            " nm=", cell.non_manifold_edges,
            " V=", cell.volume,
        )
        assert_true(m >= 1 and m <= 7)
        seen_mask[m] += 1
        assert_equal(cell.open_edges, 0)
        assert_equal(cell.non_manifold_edges, 0)
        assert_true(cell.volume > 1.0e-9)
        sum_all += cell.volume
        for k in range(3):
            if (cell.membership_mask & (UInt64(1) << UInt64(k))) != UInt64(0):
                sum_v[k] += cell.volume

    for m in range(1, 8):
        assert_equal(seen_mask[m], 1)

    var err_union = abs(sum_all - v_union_exact) / v_union_exact
    var err_a = abs(sum_v[0] - v_a_exact) / v_a_exact
    var err_b = abs(sum_v[1] - v_b_exact) / v_b_exact
    var err_c = abs(sum_v[2] - v_c_exact) / v_c_exact
    print(
        "  17b Inclusion-Exclusion: err_U=", err_union,
        " err_A=", err_a, " err_B=", err_b, " err_C=", err_c,
    )
    assert_true(err_union < 0.005)
    assert_true(err_a < 0.005)
    assert_true(err_b < 0.005)
    assert_true(err_c < 0.005)

    # Verify O(1) cell-selection helpers
    var sel_u = cells_select_union(cb_res)
    assert_equal(len(sel_u), 7)
    var vol_sel_u = cells_total_volume(sel_u)
    assert_true(abs(vol_sel_u - v_union_exact) / v_union_exact < 0.005)

    var sel_i = cells_select_intersection(cb_res)
    assert_equal(len(sel_i), 1)
    var vol_sel_i = cells_total_volume(sel_i)
    assert_true(abs(vol_sel_i - v_inter_exact) / v_inter_exact < 0.005)

    var sel_x = cells_select_xor(cb_res)
    assert_equal(len(sel_x), 4)
    var vol_sel_x = cells_total_volume(sel_x)
    assert_true(abs(vol_sel_x - v_xor_exact) / v_xor_exact < 0.005)

    var sel_011 = cells_select_by_mask(cb_res, UInt64(0b011))
    assert_equal(len(sel_011), 1)
    var vol_sel_011 = cells_total_volume(sel_011)
    assert_true(abs(vol_sel_011 - v_ab_only_exact) / v_ab_only_exact < 0.005)
    print(
        "  17b Selections: V(U)=", vol_sel_u,
        " V(n)=", vol_sel_i,
        " V(XOR)=", vol_sel_x,
        " V(011)=", vol_sel_011,
    )


def main() raises:
    test_primitives_watertight()
    test_box_minus_cylinder()
    test_box_union_cylinder()
    test_box_intersect_sphere()
    test_nurbs_saddle_minus_cylinder()
    test_blind_pocket_box_minus_cylinder()
    test_chained_box_minus_two_cylinders()
    test_tpipe_cylinder_minus_cylinder()
    test_cylinder_sphere_and_sphere_sphere()
    test_cone_torus_transform_and_nurbs_lifted_booleans()
    test_constructive_solids_and_gpu_orient3d()
    test_trimmed_sweep_rmf_and_helix()
    test_coincident_coaxial_cylinders()
    test_multishell_void_cavity()
    test_r5_sweep_hardening_closed_oring_and_1edge_imprint()
    test_coincident_cone_torus_nurbs_imprinting()
    test_r7_grazing_tangent_ssi_and_cells_builder()
    print("ALL 17 UNIFIED CURVED B-REP BOOLEAN & WATERTIGHT CDT TESTS PASSED!")
