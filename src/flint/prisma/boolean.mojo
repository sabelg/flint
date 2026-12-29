"""Prisma CSG using Flint's planar predicates, splitters and topology repair.

A revolved operand can require a partition per facet. Process the two sides
with a work list so deep convex solids don't lose faces at a recursion limit.
"""
from flint.procedural.brep import (
    BRepSolid,
    _BspPoly,
    _BspNode,
    _BspTree,
    _choose_split_plane,
    _solid_to_bsp_polys,
    _split_poly_by_plane,
    _weld_and_stitch_brep,
)
from flint.prisma.geometry import require


@fieldwise_init
struct Work(Movable):
    var node: Int
    var polygons: List[_BspPoly]


def partition[build: Bool](mut tree: _BspTree, var polygons: List[_BspPoly]) raises -> List[_BspPoly]:
    var jobs = List[Work]()
    jobs.append(Work(0, polygons^))
    var surviving = List[_BspPoly]()
    var remaining = 8000000
    while len(jobs):
        var job = jobs.pop()
        var i = job.node
        if not len(job.polygons):
            continue
        remaining -= len(job.polygons)
        require(remaining >= 0 and len(tree.nodes) <= 32768, "Boolean partition budget exceeded")
        comptime if build:
            if not tree.nodes[i].has_plane:
                tree.nodes[i].plane = _choose_split_plane(job.polygons)
                tree.nodes[i].has_plane = True
        var front = List[_BspPoly]()
        var back = List[_BspPoly]()
        var cf = List[_BspPoly]()
        var cb = List[_BspPoly]()
        for p in job.polygons:
            _split_poly_by_plane(tree.nodes[i].plane, p, cf, cb, front, back)
        comptime if build:
            tree.nodes[i].polys.extend(cf^)
            tree.nodes[i].polys.extend(cb^)
            if len(front) and tree.nodes[i].front_idx < 0:
                tree.nodes[i].front_idx = len(tree.nodes)
                tree.nodes.append(_BspNode())
            if len(back) and tree.nodes[i].back_idx < 0:
                tree.nodes[i].back_idx = len(tree.nodes)
                tree.nodes.append(_BspNode())
        else:
            front.extend(cf^)
            back.extend(cb^)
        if len(back) and tree.nodes[i].back_idx >= 0:
            jobs.append(Work(tree.nodes[i].back_idx, back^))
        if len(front):
            if tree.nodes[i].front_idx >= 0:
                jobs.append(Work(tree.nodes[i].front_idx, front^))
            else:
                surviving.extend(front^)
    return surviving^


def clip(mut a: _BspTree, mut b: _BspTree) raises:
    for i in range(len(a.nodes)):
        ref node = a.nodes[i]
        if len(node.polys):
            node.polys = partition[False](b, node.polys.copy())


def combine_solids(a: BRepSolid, b: BRepSolid, op: String) raises -> BRepSolid:
    var left = _BspTree()
    var right = _BspTree()
    _ = partition[True](left, _solid_to_bsp_polys(a))
    _ = partition[True](right, _solid_to_bsp_polys(b))
    if op != "union":
        left.invert()
    if op == "intersection":
        clip(right, left)
        right.invert()
        clip(left, right)
        clip(right, left)
    else:
        clip(left, right)
        clip(right, left)
        right.invert()
        clip(right, left)
        right.invert()
    _ = partition[True](left, right.all_polygons())
    if op != "union":
        left.invert()
    var polys = left.all_polygons()
    require(0 < len(polys) <= 32768, "Empty or oversized boolean")
    var built = _weld_and_stitch_brep(polys, "Boolean")
    return built[0].copy()
