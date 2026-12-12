"""Pair convex, nearly coplanar triangles within a single indexed panel primitive."""
from std.collections import Dict
from std.math import cos, isfinite
from flint.core.detsort import MinHeap
from flint.core.math import Vec2, Vec3
from flint.procedural.subd import SubdCage
from flint.procedural.surface_remesh import TriangleSurface


def _next_corner(i: Int) -> Int:
    return i - i % 3 + (i + 1) % 3


def panel_cage(mesh: TriangleSurface, uv: List[Vec2], angle_degrees: Float32) raises -> SubdCage:
    if not mesh.indices or len(mesh.indices) % 3 != 0:
        raise Error("expected a nonempty triangle list")
    if not (angle_degrees >= 0 and angle_degrees <= 30) or (
        len(uv) != 0 and len(uv) != len(mesh.points)
    ):
        raise Error("expected a 0..30 degree planar tolerance and one UV per vertex")
    var cage = SubdCage()
    var neighbors = List[Int](length=len(mesh.indices), fill=-1)
    var first = Dict[UInt64, Int]()
    var normals = List[Vec3]()
    for i in range(len(mesh.points)):
        _ = cage.add_vert(mesh.points[i])
        if uv:
            _ = cage.add_uv(uv[i])
    for i in range(len(mesh.indices)):
        var a = mesh.indices[i]
        var b = mesh.indices[_next_corner(i)]
        var c = mesh.indices[_next_corner(_next_corner(i))]
        if min(a, b, c) < 0 or max(a, b, c) >= len(mesh.points):
            raise Error("invalid cage vertex")
        if i % 3 == 0:
            var normal = (mesh.points[b] - mesh.points[a]).cross(mesh.points[c] - mesh.points[a])
            var size = normal.length()
            if not isfinite(size) or size == 0:
                raise Error("remove degenerate faces before making a cage")
            normals.append(normal * (1 / size))
        var key = (UInt64(min(a, b)) << 32) | UInt64(max(a, b))
        if key in first:
            var other = first[key]
            if neighbors[other] >= 0 or mesh.indices[other] != b:
                raise Error("repair non-manifold edges or inconsistent winding before making a cage")
            neighbors[other] = i
            neighbors[i] = other
        else:
            first[key] = i
    var queue = MinHeap[]()
    var gate = cos(angle_degrees * Float32(0.01745329252))
    for i in range(len(neighbors)):
        var j = neighbors[i]
        var a = mesh.indices[i]
        var b = mesh.indices[_next_corner(i)]
        if j < 0 or (j > i and normals[i // 3].dot(normals[j // 3]) < gate - 1e-6):
            cage.set_edge_sharpness(a, b, 10)
            continue
        if j < i:
            continue
        var c = mesh.indices[_next_corner(_next_corner(i))]
        var d = mesh.indices[_next_corner(_next_corner(j))]
        var corners = [a, d, b, c]
        var penalty = Float32(0)
        var convex = True
        var uv_sign = Float32(0)
        for k in range(4):
            var p = mesh.points[corners[k]]
            var next = corners[(k + 1) % 4]
            var prev = corners[(k + 3) % 4]
            var u = mesh.points[next] - p
            var v = mesh.points[prev] - p
            u = u * (1 / u.length())
            v = v * (1 / v.length())
            if uv:
                var first_uv = uv[next] - uv[corners[k]]
                var second_uv = uv[prev] - uv[corners[k]]
                var turn = first_uv.x * second_uv.y - first_uv.y * second_uv.x
                if k == 0:
                    uv_sign = turn
                if turn == 0 or (turn > 0) != (uv_sign > 0):
                    convex = False
            if u.cross(v).dot(normals[i // 3]) <= 1e-6:
                convex = False
            penalty = max(penalty, abs(u.dot(v)))
        if convex:
            queue.push(Int(1e6 * penalty), i)
    var paired = List[Bool](length=len(normals), fill=False)
    while len(queue):
        var i = queue.pop().value
        var j = neighbors[i]
        if paired[i // 3] or paired[j // 3]:
            continue
        var a = mesh.indices[i]
        var b = mesh.indices[_next_corner(i)]
        var c = mesh.indices[_next_corner(_next_corner(i))]
        var d = mesh.indices[_next_corner(_next_corner(j))]
        if uv:
            cage.add_quad_uv(a, d, b, c, a, d, b, c)
        else:
            cage.add_quad(a, d, b, c)
        paired[i // 3] = True
        paired[j // 3] = True
    for f in range(len(normals)):
        if not paired[f]:
            var a = mesh.indices[3 * f]
            var b = mesh.indices[3 * f + 1]
            var c = mesh.indices[3 * f + 2]
            if uv:
                cage.face_verts.extend([a, b, c])
                cage.face_uvs.extend([a, b, c])
                cage.face_offsets.append(len(cage.face_verts))
                cage.face_group.append(0)
            else:
                cage.add_tri(a, b, c)
    return cage^
