"""Tier 2 Boundary & Negative E2E Suite: Phase 2 `flint.procedural.shapes` & `stage.scatter` (Area A2)."""
# PHASES: m2

from std.collections import List
from std.math import isfinite
from e2e_creative_3d.common.creative_test_utils import (
    CreativeSuiteRunner,
    assert_mesh_valid,
    assert_true,
    make_tmp_dir,
    rm_rf_tmp,
)
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.procedural.shapes import (
    bend,
    box,
    capsule,
    cone,
    cylinder,
    disc,
    displace,
    extrude,
    grid,
    heightfield,
    icosahedron,
    lathe,
    merge,
    recompute_normals,
    sphere,
    subdivide,
    taper,
    torus,
    torus_knot,
    tube,
    twist,
)
from flint.sketch import Stage3D, StageMaterial


def _assert_mesh_sane(
    mesh: NativeMesh,
    allow_empty: Bool = True,
    msg: String = "",
) raises:
    if len(mesh.positions) == 0:
        if not allow_empty:
            raise Error(msg + " (unexpected empty mesh)")
        assert_true(len(mesh.indices) == 0, msg + " (empty positions but non-empty indices)")
        assert_true(
            isfinite(mesh.bounds_radius) and mesh.bounds_radius >= Float32(0.0),
            msg + " (invalid bounds_radius on empty mesh)",
        )
        return
    assert_mesh_valid(
        mesh,
        min_vertices=3,
        min_triangles=1,
        require_uvs=True,
        require_normals=True,
        msg=msg,
    )


def _zero_height(_x: Float32, _z: Float32) -> Float32:
    return Float32(0.0)


def _zero_disp(pos: Vec3, _normal: Vec3) -> Vec3:
    # Matches tier3/tier4 `pos + normal * delta` contract with 0 delta; also non-degenerate if interpreted as delta.
    return pos


def case_zero_negative_primitive_dimensions() raises:
    var b0 = box(0.0, 0.0, 0.0)
    _assert_mesh_sane(b0, allow_empty=True, msg="box(0,0,0)")

    var bneg = box(-1.0, -2.0, -3.0)
    _assert_mesh_sane(bneg, allow_empty=True, msg="box(-1,-2,-3)")

    var c0 = cylinder(0.0, 0.0, 1.0)
    _assert_mesh_sane(c0, allow_empty=True, msg="cylinder(0,0,1)")

    var cn0 = cone(0.0, 1.0)
    _assert_mesh_sane(cn0, allow_empty=True, msg="cone(0,1)")

    var cap0 = capsule(0.5, 0.0)
    _assert_mesh_sane(cap0, allow_empty=True, msg="capsule(0.5,0)")

    var tor_inv = torus(1.0, 2.0)
    _assert_mesh_sane(tor_inv, allow_empty=True, msg="torus(1,2)")

    var d0 = disc(0.0)
    _assert_mesh_sane(d0, allow_empty=True, msg="disc(0)")

    var g0 = grid(0.0, 0.0)
    _assert_mesh_sane(g0, allow_empty=True, msg="grid(0,0)")


def case_segs_and_detail_clamping() raises:
    var s0 = sphere(0.5, segs=0)
    _assert_mesh_sane(s0, allow_empty=False, msg="sphere(0.5, segs=0)")

    var i0 = icosahedron(0.5, detail=0)
    _assert_mesh_sane(i0, allow_empty=False, msg="icosahedron(0.5, detail=0)")

    var i6 = icosahedron(0.5, detail=6)
    _assert_mesh_sane(i6, allow_empty=False, msg="icosahedron(0.5, detail=6)")
    assert_true(len(i6.indices) // 3 <= 250000, "icosahedron detail=6 must stay bounded without OOM")

    var i_extreme = icosahedron(0.5, detail=16)
    _assert_mesh_sane(i_extreme, allow_empty=False, msg="icosahedron(0.5, detail=16)")
    assert_true(len(i_extreme.indices) // 3 <= 250000, "icosahedron detail=16 must clamp cleanly")

    var cyl0 = cylinder(0.4, 0.6, 1.5, segs=0)
    _assert_mesh_sane(cyl0, allow_empty=False, msg="cylinder segs=0")

    var cone0 = cone(0.5, 1.2, segs=0)
    _assert_mesh_sane(cone0, allow_empty=False, msg="cone segs=0")

    var disc0 = disc(0.5, segs=0)
    _assert_mesh_sane(disc0, allow_empty=False, msg="disc segs=0")

    var grid0 = grid(2.0, 2.0, nx=0, nz=0)
    _assert_mesh_sane(grid0, allow_empty=False, msg="grid nx=0,nz=0")

    var tk0 = torus_knot(2, 3, 1.0, 0.25, segs=0, sides=0)
    _assert_mesh_sane(tk0, allow_empty=False, msg="torus_knot segs=0,sides=0")


def case_extrude_tube_lathe_degenerate_inputs() raises:
    # Extrude: <3 points, collinear points, depth <= 0
    var pts2 = List[Vec2]()
    pts2.append(Vec2(0.0, 0.0))
    pts2.append(Vec2(1.0, 0.0))
    _assert_mesh_sane(extrude(pts2, depth=1.0), allow_empty=True, msg="extrude <3 pts")

    var collinear = List[Vec2]()
    collinear.append(Vec2(0.0, 0.0))
    collinear.append(Vec2(1.0, 0.0))
    collinear.append(Vec2(2.0, 0.0))
    _assert_mesh_sane(extrude(collinear, depth=1.0), allow_empty=True, msg="extrude collinear")

    var tri = List[Vec2]()
    tri.append(Vec2(0.0, 0.0))
    tri.append(Vec2(1.0, 0.0))
    tri.append(Vec2(0.0, 1.0))
    _assert_mesh_sane(extrude(tri, depth=0.0), allow_empty=True, msg="extrude depth=0")
    _assert_mesh_sane(extrude(tri, depth=-1.0), allow_empty=True, msg="extrude depth=-1")

    # Tube: <2 points, radius <= 0
    var tube1 = List[Vec3]()
    tube1.append(Vec3(0.0, 0.0, 0.0))
    _assert_mesh_sane(tube(tube1, radius=0.2), allow_empty=True, msg="tube <2 pts")

    var tube2 = List[Vec3]()
    tube2.append(Vec3(0.0, 0.0, 0.0))
    tube2.append(Vec3(0.0, 2.0, 0.0))
    _assert_mesh_sane(tube(tube2, radius=0.0), allow_empty=True, msg="tube radius=0")
    _assert_mesh_sane(tube(tube2, radius=-0.5), allow_empty=True, msg="tube radius=-0.5")

    # Lathe: <2 points, segs=0
    var prof1 = List[Vec2]()
    prof1.append(Vec2(0.5, 0.0))
    _assert_mesh_sane(lathe(prof1, segs=12), allow_empty=True, msg="lathe <2 pts")

    var prof2 = List[Vec2]()
    prof2.append(Vec2(0.4, 0.0))
    prof2.append(Vec2(0.6, 1.0))
    _assert_mesh_sane(lathe(prof2, segs=0), allow_empty=True, msg="lathe segs=0")

    # Heightfield minimum / zero subdivisions
    var hf = heightfield(4.0, 4.0, nx=0, nz=0, height_fn=_zero_height)
    _assert_mesh_sane(hf, allow_empty=False, msg="heightfield nx=0,nz=0")


def case_extreme_bevel_gt_half_size() raises:
    var b = box(1.0, 1.0, 1.0, bevel=10.0)
    _assert_mesh_sane(b, allow_empty=False, msg="box(1,1,1, bevel=10.0)")

    var b_neg = box(1.0, 1.0, 1.0, bevel=-5.0)
    _assert_mesh_sane(b_neg, allow_empty=False, msg="box(1,1,1, bevel=-5.0)")

    var sq = List[Vec2]()
    sq.append(Vec2(-0.5, -0.5))
    sq.append(Vec2(0.5, -0.5))
    sq.append(Vec2(0.5, 0.5))
    sq.append(Vec2(-0.5, 0.5))
    var ex = extrude(sq, depth=1.0, bevel=100.0)
    _assert_mesh_sane(ex, allow_empty=False, msg="extrude(..., bevel=100.0)")


def case_subdivide_zero_and_high_levels() raises:
    var base = box(1.0, 1.0, 1.0)
    _assert_mesh_sane(base, allow_empty=False, msg="base box")

    var s0 = subdivide(base, levels=0)
    _assert_mesh_sane(s0, allow_empty=False, msg="subdivide levels=0")

    var sneg = subdivide(base, levels=-2)
    _assert_mesh_sane(sneg, allow_empty=False, msg="subdivide levels=-2")

    var shigh = subdivide(base, levels=10)
    _assert_mesh_sane(shigh, allow_empty=False, msg="subdivide levels=10")
    assert_true(len(shigh.indices) // 3 <= 500000, "subdivide levels=10 must clamp cleanly without OOM")

    _assert_mesh_sane(subdivide(NativeMesh(), levels=2), allow_empty=True, msg="subdivide empty mesh")


def case_scatter_empty_and_edge_args() raises:
    var stage = Stage3D("Scatter Bounds", width=160, height=120, headless=True)
    var proto = box(0.2, 0.4, 0.2)
    var terrain = grid(10.0, 10.0, nx=8, nz=8)
    var mat = StageMaterial.pbr(Vec3(0.4, 0.7, 0.3))
    _ = stage.add(terrain, mat)

    # Empty surface mesh
    _ = stage.scatter(proto, mat, NativeMesh(), count=10, min_dist=0.5, seed=1)
    # Empty prototype mesh
    _ = stage.scatter(NativeMesh(), mat, terrain, count=10, min_dist=0.5, seed=2)
    # Zero and negative counts
    _ = stage.scatter(proto, mat, terrain, count=0, min_dist=0.5, seed=3)
    _ = stage.scatter(proto, mat, terrain, count=-5, min_dist=0.5, seed=4)
    # Mask threshold > 1.0 and inverted scale_min > scale_max
    _ = stage.scatter(
        proto,
        mat,
        terrain,
        count=20,
        min_dist=0.5,
        seed=8,
        scale_min=2.0,
        scale_max=0.5,
        noise_mask_threshold=1.5,
    )
    # Zero, negative, and huge min_dist
    _ = stage.scatter(proto, mat, terrain, count=12, min_dist=0.0, seed=5)
    _ = stage.scatter(proto, mat, terrain, count=12, min_dist=-1.0, seed=6)
    _ = stage.scatter(proto, mat, terrain, count=12, min_dist=1000.0, seed=7)
    assert_true(stage.step(Float32(1.0 / 60.0)), "stage remains healthy after scatter edge args")
    stage.app.shutdown()


def case_recompute_normals_and_deform_merge_bounds() raises:
    var b = box(1.0, 1.0, 1.0)
    var n0 = recompute_normals(b, angle_deg=0.0)
    _assert_mesh_sane(n0, allow_empty=False, msg="recompute_normals(0 deg)")

    var n180 = recompute_normals(b, angle_deg=180.0)
    _assert_mesh_sane(n180, allow_empty=False, msg="recompute_normals(180 deg)")
    assert_true(
        n0.vertex_count() >= n180.vertex_count(),
        "0 deg hard split must have >= vertices of 180 deg welded mesh",
    )

    var n_neg = recompute_normals(b, angle_deg=-45.0)
    _assert_mesh_sane(n_neg, allow_empty=False, msg="recompute_normals(-45 deg)")
    var n_over = recompute_normals(b, angle_deg=360.0)
    _assert_mesh_sane(n_over, allow_empty=False, msg="recompute_normals(360 deg)")

    # Merge empty list and mixed empty + valid mesh
    var empty_list = List[NativeMesh]()
    _assert_mesh_sane(merge(empty_list), allow_empty=True, msg="merge([])")

    var mixed = List[NativeMesh]()
    mixed.append(NativeMesh())
    mixed.append(box(0.5, 0.5, 0.5))
    mixed.append(NativeMesh())
    _assert_mesh_sane(merge(mixed), allow_empty=False, msg="merge([empty, box, empty])")

    # Zero / extreme deforms
    _assert_mesh_sane(displace(b, _zero_disp), allow_empty=False, msg="displace identity")
    _assert_mesh_sane(twist(b, 0.0), allow_empty=False, msg="twist(0)")
    _assert_mesh_sane(bend(b, 0.0), allow_empty=False, msg="bend(0)")
    _assert_mesh_sane(taper(b, 0.0), allow_empty=False, msg="taper(0)")
    _assert_mesh_sane(taper(b, -3.0), allow_empty=False, msg="taper(-3)")


def main() raises:
    var runner = CreativeSuiteRunner("t2_m2_shapes_scatter_bounds")
    var tmp_dir = make_tmp_dir("t2_m2_shapes")

    try:
        case_zero_negative_primitive_dimensions()
        runner.pass_case("m2_zero_negative_primitive_dimensions")
    except e:
        runner.fail_case("m2_zero_negative_primitive_dimensions", String(e))

    try:
        case_segs_and_detail_clamping()
        runner.pass_case("m2_segs_and_detail_clamping")
    except e:
        runner.fail_case("m2_segs_and_detail_clamping", String(e))

    try:
        case_extrude_tube_lathe_degenerate_inputs()
        runner.pass_case("m2_extrude_tube_lathe_degenerate_inputs")
    except e:
        runner.fail_case("m2_extrude_tube_lathe_degenerate_inputs", String(e))

    try:
        case_extreme_bevel_gt_half_size()
        runner.pass_case("m2_extreme_bevel_gt_half_size")
    except e:
        runner.fail_case("m2_extreme_bevel_gt_half_size", String(e))

    try:
        case_subdivide_zero_and_high_levels()
        runner.pass_case("m2_subdivide_zero_and_high_levels")
    except e:
        runner.fail_case("m2_subdivide_zero_and_high_levels", String(e))

    try:
        case_scatter_empty_and_edge_args()
        runner.pass_case("m2_scatter_empty_and_edge_args")
    except e:
        runner.fail_case("m2_scatter_empty_and_edge_args", String(e))

    try:
        case_recompute_normals_and_deform_merge_bounds()
        runner.pass_case("m2_recompute_normals_and_deform_merge_bounds")
    except e:
        runner.fail_case("m2_recompute_normals_and_deform_merge_bounds", String(e))

    rm_rf_tmp(tmp_dir)
    runner.finish()
