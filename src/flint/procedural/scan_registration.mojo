"""Rigid iterative closest-surface registration and per-vertex residuals in asset units."""
from std.math import isfinite, sqrt
from flint.core.math import Quat, Vec3
from flint.physics.bvh import Bvh8MeshCollider
from flint.procedural.surface_remesh import TriangleSurface


def _nearest(tree: Bvh8MeshCollider, p: Vec3) -> Vec3:
    var stack: List[Int] = [tree.root_node]
    var best = tree.triangles[0].v0
    var best_d2 = (p - best).length_squared()
    while len(stack):
        var i = stack.pop()
        ref node = tree.nodes[i]
        for c in range(8):
            var index = Int(node.child_indices[c])
            var count = Int(node.child_counts[c])
            if index == 0 and count == 0:
                continue
            var dx = max(Float32(0), Float32(node.min_x[c]) - p.x, p.x - Float32(node.max_x[c]))
            var dy = max(Float32(0), Float32(node.min_y[c]) - p.y, p.y - Float32(node.max_y[c]))
            var dz = max(Float32(0), Float32(node.min_z[c]) - p.z, p.z - Float32(node.max_z[c]))
            if dx * dx + dy * dy + dz * dz >= best_d2:
                continue
            if count == 0:
                stack.append(index)
            else:
                for ti in range(-index - 1, -index - 1 + count):
                    var q = tree.triangles[ti].closest_point(p)[0]
                    var d2 = (q - p).length_squared()
                    if d2 < best_d2:
                        best = q
                        best_d2 = d2
    return best


@fieldwise_init
struct Registration(Movable):
    var rotation: Quat
    var translation: Vec3
    var distances: List[Float32]
    var iterations: Int


def _center(points: List[Vec3]) -> Vec3:
    var result = Vec3()
    for p in points:
        result = result + p
    return result * (1 / Float32(len(points)))


def _turn(a: Vec3, b: Vec3) -> Quat:
    var dot = max(Float32(-1), min(Float32(1), a.dot(b)))
    if dot < -0.999999:
        var axis = a.cross(Vec3(1, 0, 0))
        if axis.length_squared() < 0.001:
            axis = a.cross(Vec3(0, 1, 0))
        axis = axis.normalized()
        return Quat(axis.x, axis.y, axis.z, 0)
    var c = a.cross(b)
    return Quat(c.x, c.y, c.z, 1 + dot).normalized()


def _triplet(a: Vec3, b: Vec3, c: Vec3, x: Vec3, y: Vec3, z: Vec3) -> Quat:
    var u = (b - a).normalized()
    var v = (y - x).normalized()
    var q = _turn(u, v)
    var n = q.rotate(u.cross(c - a).normalized())
    var m = v.cross(z - x).normalized()
    var twist = _turn(n, m)
    if n.dot(m) < -0.999999:
        twist = Quat(v.x, v.y, v.z, 0)
    return (twist * q).normalized()


def coarse_pose(
    src: TriangleSurface, dst: TriangleSurface, tree: Bvh8MeshCollider, tol: Float32, pairs: List[Int]
) raises -> Tuple[Quat, Vec3]:
    """Deterministic consensus on rigid triplets, using a truncated surface cost."""
    if not isfinite(tol) or tol <= 0 or len(pairs) % 2:
        raise Error("coarse fitting needs positive finite tolerance and paired landmarks")
    for i in range(len(pairs)):
        if pairs[i] < 0 or pairs[i] >= (len(src.points) if i % 2 == 0 else len(dst.points)):
            raise Error("landmark outside scan")
    var sc = List[Int]()
    var tc = List[Int]()
    if len(pairs):
        var n = len(pairs) // 2
        if n < 3 or n > 32:
            raise Error("provide 3..32 paired landmarks")
        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    for l in [i, j, k]:
                        sc.append(pairs[2 * l])
                        tc.append(pairs[2 * l + 1])
    else:
        var fs = len(src.indices) // 3
        var ft = len(dst.indices) // 3
        # Sample the whole index range so later components can contribute matches.
        for i in range(min(fs, 24)):
            var si = 3 * (i * fs // min(fs, 24))
            var a = src.points[src.indices[si]]
            var b = src.points[src.indices[si + 1]]
            var c = src.points[src.indices[si + 2]]
            for j in range(min(ft, 64)):
                var tj = 3 * (j * ft // min(ft, 64))
                for start in range(3):
                    for turn in [1, 2]:
                        var u = dst.indices[tj + start]
                        var v = dst.indices[tj + (start + turn) % 3]
                        var w = dst.indices[tj + (start + 2 * turn) % 3]
                        if (
                            abs(a.distance_to(b) - dst.points[u].distance_to(dst.points[v])) <= 2 * tol
                            and abs(a.distance_to(c) - dst.points[u].distance_to(dst.points[w]))
                            <= 2 * tol
                            and abs(b.distance_to(c) - dst.points[v].distance_to(dst.points[w]))
                            <= 2 * tol
                        ):
                            sc.extend([src.indices[si], src.indices[si + 1], src.indices[si + 2]])
                            tc.extend([u, v, w])
    var best = Float64(1e300)
    var best_q = Quat()
    var best_t = Vec3()
    for i in range(0, len(sc), 3):
        var a = src.points[sc[i]]
        var b = src.points[sc[i + 1]]
        var c = src.points[sc[i + 2]]
        var x = dst.points[tc[i]]
        var y = dst.points[tc[i + 1]]
        var z = dst.points[tc[i + 2]]
        if (b - a).cross(c - a).length_squared() <= 1e-16 or (y - x).cross(
            z - x
        ).length_squared() <= 1e-16:
            continue
        var q = _triplet(a, b, c, x, y, z)
        var t = x - q.rotate(a)
        var cost = Float64(0)
        for j in range(0, len(src.points), max(1, (len(src.points) + 95) // 96)):
            var pt = q.rotate(src.points[j]) + t
            cost += Float64(min(tol * tol, (pt - _nearest(tree, pt)).length_squared()))
            if cost >= best:
                break
        if cost < best:
            best = cost
            best_q = q
            best_t = t
    if best == 1e300:
        raise Error("no non-collinear coarse matches; supply indexed landmark pairs")
    return (best_q, best_t)


def register_surface(
    source: TriangleSurface,
    target: TriangleSurface,
    iterations: Int,
    center_first: Bool,
    coarse: Bool = False,
    tolerance: Float32 = 0,
    pairs: List[Int] = [],
) raises -> Registration:
    var indices = List[Int32]()
    for i in target.indices:
        indices.append(Int32(i))
    var tree = Bvh8MeshCollider.build(target.points, indices)
    if tree.root_node < 0 or len(source.points) < 3:
        raise Error("registration needs a source and a triangulated target")
    var t = _center(target.points) - _center(source.points) if center_first else Vec3()
    var q = Quat()
    if coarse:
        var pose = coarse_pose(source, target, tree, tolerance, pairs)
        q = pose[0]
        t = pose[1]
    var steps = 0
    var best_q = q
    var best_t = t
    var best_error = Float64(1e300)
    # Cap fit samples but always measure every output vertex against the original surface.
    var stride = max(1, (len(source.points) + 4095) // 4096)
    for step in range(iterations + 1):
        var src = List[Vec3]()
        var dst = List[Vec3]()
        var error = Float64(0)
        for i in range(0, len(source.points), stride):
            var p = q.rotate(source.points[i]) + t
            var paired = _nearest(tree, p)
            if coarse and p.distance_to(paired) > tolerance:
                error += Float64(tolerance * tolerance)
                continue
            src.append(p)
            dst.append(paired)
            error += Float64((p - paired).length_squared())
        if coarse and len(src) < 3:
            if step == 0:
                raise Error("too few coarse inliers")
            break
        if error > best_error:
            break
        var improvement = best_error - error
        best_error = error
        best_q = q
        best_t = t
        steps = step
        if step == iterations or error == 0 or improvement <= best_error * 1e-8:
            break
        var a = _center(src)
        var b = _center(dst)
        # Small-angle least squares around the source centroid. Apply its exact
        # axis-angle rotation, retaining only steps that reduce the measured error.
        var h0 = Vec3()
        var h1 = Vec3()
        var h2 = Vec3()
        var rhs = Vec3()
        for i in range(len(src)):
            var v = src[i] - a
            h0 = h0 + Vec3(v.y * v.y + v.z * v.z, -v.x * v.y, -v.x * v.z)
            h1 = h1 + Vec3(-v.y * v.x, v.x * v.x + v.z * v.z, -v.y * v.z)
            h2 = h2 + Vec3(-v.z * v.x, -v.z * v.y, v.x * v.x + v.y * v.y)
            rhs = rhs + v.cross(dst[i] - b - v)
        var det = h0.dot(h1.cross(h2))
        var rot = Quat()
        if det > 0:
            var omega = (h1.cross(h2) * rhs.x + h2.cross(h0) * rhs.y + h0.cross(h1) * rhs.z) * (1 / det)
            var angle = omega.length()
            if angle > 1e-8:
                rot = Quat.from_axis_angle(omega * (1 / angle), min(angle, Float32(0.5)))
        t = rot.rotate(t - a) + b
        q = (rot * q).normalized()
    var residuals = List[Float32]()
    for p in source.points:
        var v = best_q.rotate(p) + best_t
        residuals.append(v.distance_to(_nearest(tree, v)))
    return Registration(best_q, best_t, residuals^, steps)


def directed_surface_distance(
    source: TriangleSurface, target: TriangleSurface, divisions: Int
) raises -> Tuple[Float64, Float64]:
    """Area-weighted mean over subdivided triangle centroids and a sampled worst distance."""
    if divisions < 1 or divisions > 32:
        raise Error("surface sampling divisions must be 1..32")
    var indices = List[Int32]()
    for i in target.indices:
        indices.append(Int32(i))
    var tree = Bvh8MeshCollider.build(target.points, indices)
    if tree.root_node < 0:
        raise Error("target has no triangles")
    var worst = Float32(0)
    for p in source.points:
        worst = max(worst, p.distance_to(_nearest(tree, p)))
    var weighted = Float64(0)
    var area_sum = Float64(0)
    for f in range(0, len(source.indices), 3):
        var a = source.points[source.indices[f]]
        var u = source.points[source.indices[f + 1]] - a
        var v = source.points[source.indices[f + 2]] - a
        var area = Float64(u.cross(v).length()) / Float64(divisions * divisions)
        if area <= 0:
            continue
        u = u * (1 / Float32(divisions))
        v = v * (1 / Float32(divisions))
        for i in range(divisions):
            for j in range(divisions - i):
                var corner = a + u * Float32(i) + v * Float32(j)
                var halves = 2 if i + j + 1 < divisions else 1
                for half in range(halves):
                    var p = corner + (u + v) * (Float32(1 + half) / 3)
                    var d = p.distance_to(_nearest(tree, p))
                    worst = max(worst, d)
                    weighted += Float64(d) * area
                    area_sum += area
    if area_sum == 0:
        raise Error("source has no nondegenerate triangles")
    return (weighted / area_sum, Float64(worst))
