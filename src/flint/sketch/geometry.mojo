"""World-space polylines and point clouds for a lit, depth-tested sketch scene."""
from std.math import abs, isfinite
from flint.assets.model import NativeMesh
from flint.core.math import Vec3


def _vertex(mut mesh: NativeMesh, pos: Vec3, normal: Vec3):
    mesh.positions.append(pos.x)
    mesh.positions.append(pos.y)
    mesh.positions.append(pos.z)
    mesh.normals.append(normal.x)
    mesh.normals.append(normal.y)
    mesh.normals.append(normal.z)


def _triangle(mut mesh: NativeMesh, a: Int, b: Int, c: Int):
    mesh.indices.append(a)
    mesh.indices.append(b)
    mesh.indices.append(c)


def _valid_points(points: List[Vec3], diameter: Float32) -> Bool:
    if not isfinite(diameter) or diameter <= 0:
        return False
    for p in points:
        if not isfinite(p.x) or not isfinite(p.y) or not isfinite(p.z):
            return False
    return True


def line_geometry(points: List[Vec3], width: Float32 = 0.025) -> NativeMesh:
    """Open polyline with world-space diameter. Each segment has four faces."""
    var mesh = NativeMesh()
    if len(points) < 2 or not _valid_points(points, width):
        return mesh^
    mesh.double_sided = True
    for i in range(len(points) - 1):
        var delta = points[i + 1] - points[i]
        var axis = delta.normalized() if delta.length_squared() > 1e-12 else Vec3(1, 0, 0)
        var helper = Vec3(0, 1, 0) if abs(axis.y) < 0.9 else Vec3(0, 0, 1)
        var side = axis.cross(helper).normalized()
        var up = axis.cross(side)
        var ring: Array[Vec3, 4] = [side, up, -side, -up]
        var base = mesh.vertex_count()
        for end in range(2):
            for k in range(4):
                _vertex(mesh, points[i + end] + ring[k] * (width * 0.5), ring[k])
        for k in range(4):
            var next_k = (k + 1) % 4
            _triangle(mesh, base + k, base + next_k, base + 4 + k)
            _triangle(mesh, base + next_k, base + 4 + next_k, base + 4 + k)
    return mesh^


def point_geometry(points: List[Vec3], size: Float32 = 0.05) -> NativeMesh:
    """Depth-tested octahedral markers with diameter in world units; one mesh per cloud."""
    var mesh = NativeMesh()
    if not _valid_points(points, size):
        return mesh^
    var axes: Array[Vec3, 6] = [
        Vec3(1, 0, 0), Vec3(0, 0, 1), Vec3(-1, 0, 0), Vec3(0, 0, -1),
        Vec3(0, 1, 0), Vec3(0, -1, 0),
    ]
    for p in points:
        var base = mesh.vertex_count()
        for k in range(6):
            _vertex(mesh, p + axes[k] * (size * 0.5), axes[k])
        for k in range(4):
            var next_k = (k + 1) % 4
            _triangle(mesh, base + 4, base + next_k, base + k)
            _triangle(mesh, base + 5, base + k, base + next_k)
    return mesh^
