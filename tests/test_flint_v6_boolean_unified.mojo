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
"""

from std.math import abs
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
    print("[1/5] Testing watertightness & exact volumes of TrimmedBRepSolid primitives...")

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
    print("[2/5] Testing Box - Cylinder (through-hole subtraction)...")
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
    print("[3/5] Testing Box U Cylinder (curved union)...")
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
    print("[4/5] Testing Box n Sphere (curved intersection)...")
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
    print("[5/5] Testing NURBS Saddle Slab - Cylinder (NURBS-vs-Analytic boolean)...")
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
    print("[6/6] Testing Box - Blind Cylinder (partial-depth pocket)...")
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


def main() raises:
    test_primitives_watertight()
    test_box_minus_cylinder()
    test_box_union_cylinder()
    test_box_intersect_sphere()
    test_nurbs_saddle_minus_cylinder()
    test_blind_pocket_box_minus_cylinder()
    print("ALL 6 UNIFIED CURVED B-REP BOOLEAN & WATERTIGHT CDT TESTS PASSED!")
