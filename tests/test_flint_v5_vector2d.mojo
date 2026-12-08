"""2D Vector CAD, SVG/NURBS, Mask Tracer, Repair & Perforated Extrusion Suite (`test_flint_v5_vector2d.mojo`).

Verifies all 4 Clipen-inspired Pure-Mojo 1.2 capabilities in `flint.procedural.vector2d`:
  1. Raster mask -> vector contour tracer (`trace_mask_to_contours`) separating CCW outer & CW hole
  2. SVG `d` path parser (`M/L/H/V/C/Q/Z`) & exact Rational NURBS circular arc evaluator (`eval_nurbs_2d`)
  3. Contour audit & 2-opt bow-tie self-intersection auto-repair (`audit_and_repair_contour`)
  4. 2D polygon offset (`offset_polygon_2d`) & watertight perforated 3D extrusion (`extrude_profile_with_holes`)
"""
from std.collections import List
from std.math import abs, sqrt
from std.testing import assert_equal, assert_true

from flint.assets.retopo_bake import inspect_mesh_topology
from flint.core.math import Vec2
from flint.procedural.vector2d import (
    audit_and_repair_contour,
    count_self_intersections,
    eval_nurbs_2d,
    extrude_profile_with_holes,
    offset_polygon_2d,
    parse_svg_path,
    signed_area_2d,
    trace_mask_to_contours,
)


def test_mask_tracer_outer_and_hole_to_watertight_3d() raises:
    # Draw a 24x24 square plate with a centered square cutout hole (hollow frame!)
    var w = 24
    var h = 24
    var mask = List[UInt8](length=w * h, fill=UInt8(0))
    for y in range(3, 21):
        for x in range(3, 21):
            if x >= 8 and x < 16 and y >= 8 and y < 16:
                continue  # Inner square hole
            mask[y * w + x] = UInt8(255)

    var traced = trace_mask_to_contours(mask, w, h, threshold=128, simplify_eps=0.5)
    assert_equal(len(traced.outers), 1)
    assert_equal(len(traced.holes), 1)
    assert_true(signed_area_2d(traced.outers[0]) > Float32(250.0))
    assert_true(signed_area_2d(traced.holes[0]) < Float32(-50.0))

    # Extrude the traced hollow frame directly into a watertight 3D mesh!
    var mesh = extrude_profile_with_holes(traced.outers[0], traced.holes, depth=2.0)
    var st = inspect_mesh_topology(mesh)
    assert_true(st.faces >= 24)
    assert_equal(st.boundary_edges, 0)
    assert_equal(st.non_manifold_edges, 0)
    assert_true(st.watertight)


def test_svg_path_parser_and_rational_nurbs_circle_arc() raises:
    # Multi-subpath SVG: outer square + inner hole + cubic Bezier curve
    var svg = "M 0 0 L 10 0 L 10 10 L 0 10 Z M 3 3 L 3 7 L 7 7 L 7 3 Z"
    var paths = parse_svg_path(svg, flatness_tol=0.05)
    assert_equal(len(paths), 2)
    assert_true(abs(signed_area_2d(paths[0]) - Float32(100.0)) < Float32(0.1))
    assert_true(abs(signed_area_2d(paths[1]) + Float32(16.0)) < Float32(0.1))

    # Cubic Bezier arch path
    var arch = parse_svg_path("M 0 0 C 0 5 10 5 10 0 L 10 -2 L 0 -2 Z", flatness_tol=0.05)
    assert_equal(len(arch), 1)
    assert_true(len(arch[0]) >= 8)

    # Exact Rational Quadratic NURBS 90-degree unit circular arc: P0=(1,0), P1=(1,1) w=sqrt(2)/2, P2=(0,1)
    var ctrl = List[Vec2]()
    ctrl.append(Vec2(1.0, 0.0)); ctrl.append(Vec2(1.0, 1.0)); ctrl.append(Vec2(0.0, 1.0))
    var wts = List[Float32]()
    wts.append(Float32(1.0)); wts.append(Float32(0.70710678)); wts.append(Float32(1.0))
    var knots = List[Float32]()
    knots.append(0.0); knots.append(0.0); knots.append(0.0)
    knots.append(1.0); knots.append(1.0); knots.append(1.0)
    var arc = eval_nurbs_2d(ctrl, wts, knots, degree=2, samples=17)
    assert_equal(len(arc), 17)
    # Every evaluated point on a rational conic arc lies at exact radius 1.0!
    for i in range(len(arc)):
        var r = sqrt(arc[i].x * arc[i].x + arc[i].y * arc[i].y)
        assert_true(abs(r - Float32(1.0)) < Float32(1.0e-3))


def test_contour_audit_repair_and_offset() raises:
    # Self-intersecting bow-tie quad with a duplicate point
    var bowtie = List[Vec2]()
    bowtie.append(Vec2(0.0, 0.0))
    bowtie.append(Vec2(0.0, 0.0))  # duplicate
    bowtie.append(Vec2(2.0, 2.0))
    bowtie.append(Vec2(2.0, 0.0))
    bowtie.append(Vec2(0.0, 2.0))
    assert_true(count_self_intersections(bowtie) >= 1)

    var fixed = audit_and_repair_contour(bowtie, expect_ccw=True)
    assert_true(fixed[1].valid)
    assert_equal(fixed[1].self_intersections, 0)
    assert_equal(fixed[1].removed_duplicates, 1)
    assert_true(abs(fixed[1].area - Float32(4.0)) < Float32(0.05))

    # Outward 2D offset of 2x2 square by +0.5 -> 3x3 square (area = 9.0)
    var expanded = offset_polygon_2d(fixed[0], delta=0.5)
    assert_true(abs(signed_area_2d(expanded) - Float32(9.0)) < Float32(0.1))

    # Perforated extrusion with TWO holes (e.g. faceplate with 2 knob cutouts!) -> 100% watertight
    var plate = List[Vec2]()
    plate.append(Vec2(0.0, 0.0)); plate.append(Vec2(10.0, 0.0))
    plate.append(Vec2(10.0, 4.0)); plate.append(Vec2(0.0, 4.0))
    var holes = List[List[Vec2]]()
    var h1 = List[Vec2]()
    h1.append(Vec2(2.0, 1.0)); h1.append(Vec2(2.0, 3.0)); h1.append(Vec2(4.0, 3.0)); h1.append(Vec2(4.0, 1.0))
    var h2 = List[Vec2]()
    h2.append(Vec2(6.0, 1.0)); h2.append(Vec2(6.0, 3.0)); h2.append(Vec2(8.0, 3.0)); h2.append(Vec2(8.0, 1.0))
    holes.append(h1^); holes.append(h2^)
    var faceplate = extrude_profile_with_holes(plate, holes, depth=0.3)
    var fst = inspect_mesh_topology(faceplate)
    assert_true(fst.watertight)
    assert_equal(fst.boundary_edges, 0)
    assert_equal(fst.non_manifold_edges, 0)


def main() raises:
    test_mask_tracer_outer_and_hole_to_watertight_3d()
    test_svg_path_parser_and_rational_nurbs_circle_arc()
    test_contour_audit_repair_and_offset()
    print("[PASS] test_flint_v5_vector2d (mask tracer, SVG/NURBS, bow-tie repair, 2D offset & watertight multi-hole extrusion verified!)")