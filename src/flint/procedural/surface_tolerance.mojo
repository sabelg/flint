"""Conservative directed triangle coverage with adaptive subdivision in model units."""
from std.math import isfinite
from flint.core.math import Vec3
from flint.physics.bvh import Bvh8MeshCollider
from flint.procedural.scan_registration import _nearest
from flint.procedural.surface_remesh import TriangleSurface


@fieldwise_init
struct Patch(Copyable, Movable):
    var a: Vec3
    var b: Vec3
    var c: Vec3
    var depth: Int


def covered_by_triangle(tree: Bvh8MeshCollider, p: Patch, tol: Float32) -> Bool:
    if tol <= 0:
        return False
    var hi = Vec3(max(p.a.x, p.b.x, p.c.x), max(p.a.y, p.b.y, p.c.y), max(p.a.z, p.b.z, p.c.z))
    var lo = Vec3(min(p.a.x, p.b.x, p.c.x), min(p.a.y, p.b.y, p.c.y), min(p.a.z, p.b.z, p.c.z))
    var stack: List[Int] = [tree.root_node]
    while len(stack):
        ref node = tree.nodes[stack.pop()]
        for c in range(8):
            var idx = Int(node.child_indices[c])
            var count = Int(node.child_counts[c])
            if idx == 0 and count == 0:
                continue
            if (
                hi.x > node.max_x[c] + tol
                or hi.y > node.max_y[c] + tol
                or hi.z > node.max_z[c] + tol
                or lo.x < node.min_x[c] - tol
                or lo.y < node.min_y[c] - tol
                or lo.z < node.min_z[c] - tol
            ):
                continue
            if count == 0:
                stack.append(idx)
            else:
                for i in range(-idx - 1, -idx - 1 + count):
                    ref tri = tree.triangles[i]
                    if (
                        p.a.distance_to(tri.closest_point(p.a)[0]) <= tol
                        and p.b.distance_to(tri.closest_point(p.b)[0]) <= tol
                        and p.c.distance_to(tri.closest_point(p.c)[0]) <= tol
                    ):
                        return True
    return False


def coverage(src: TriangleSurface, dst: TriangleSurface, tolerance: Float32, depth: Int) raises -> Int:
    """Return 1 for covered, 0 for a measured violation, -1 for inconclusive."""
    if not isfinite(tolerance) or tolerance <= 0 or depth < 0 or depth > 14:
        raise Error("invalid tolerance or depth")
    var ids = List[Int32]()
    for i in dst.indices:
        ids.append(Int32(i))
    var tree = Bvh8MeshCollider.build(dst.points, ids)
    if tree.root_node < 0:
        raise Error("empty reference")
    var scale = Float32(1)
    for mesh_id in range(2):
        ref points = src.points if mesh_id == 0 else dst.points
        for p in points:
            scale = max(scale, abs(p.x), abs(p.y), abs(p.z))
    var iteration_guard = scale * Float32(2e-6)
    var status = 1
    var work = 0
    var stack = List[Patch]()
    for f in range(0, len(src.indices), 3):
        stack.append(
            Patch(
                src.points[src.indices[f]],
                src.points[src.indices[f + 1]],
                src.points[src.indices[f + 2]],
                0,
            )
        )
        while len(stack):
            var p = stack.pop()
            work += 1
            if work > 2000000:
                return -1
            var center = (p.a + p.b + p.c) * Float32(1 / 3)
            var near = _nearest(tree, center)
            var dist = center.distance_to(near)
            if dist > tolerance + iteration_guard:
                return 0
            var radius = max(center.distance_to(p.a), center.distance_to(p.b), center.distance_to(p.c))
            if dist + radius + iteration_guard <= tolerance:
                continue
            # Distance to a convex triangle is convex. One common triangle
            # covering all three corners bounds every point on the patch.
            if covered_by_triangle(tree, p, tolerance - iteration_guard):
                continue
            for v in [p.a, p.b, p.c]:
                if v.distance_to(_nearest(tree, v)) > tolerance + iteration_guard:
                    return 0
            if p.depth == depth:
                status = -1
                continue
            var ab = (p.a + p.b) * 0.5
            var bc = (p.b + p.c) * 0.5
            var ca = (p.c + p.a) * 0.5
            stack.append(Patch(p.a, ab, ca, p.depth + 1))
            stack.append(Patch(ab, p.b, bc, p.depth + 1))
            stack.append(Patch(ca, bc, p.c, p.depth + 1))
            stack.append(Patch(ab, bc, ca, p.depth + 1))
    return status
