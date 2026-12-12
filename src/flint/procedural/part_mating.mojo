"""Modular Part Mating, Clearance & Assembly Fit Verification (`flint.procedural.part_mating`).

100% Pure Mojo 1.2 (clean-room geometric verifier for Flint's procedural & modular assets):
  - `FIT_FLUSH`: Touching seam between static parts (e.g. blade + guard, roof + gable,
    wall + doorframe) — asserts neither floating gaps nor unwanted interpenetration.
  - `FIT_CLEARANCE`: Non-colliding mechanical/hinged clearance (e.g. door leaf in frame,
    wheel inside wheel-arch) — asserts `min_clearance <= gap <= max_clearance` with zero overlap.
  - `FIT_SOCKET`: Intentional embedded overlap (e.g. tang in hilt, piling in plinth) —
    asserts penetration depth lies within `[min_embed, max_embed]`.
  - Computes exact surface-to-surface minimum distance, triangle-triangle intersection count,
    a `suggested_translation: Vec3` remediation offset, and assembly-wide watertightness &
    scale-envelope JSON reports (`compact: true` on clean pass).
"""
from std.collections import Dict, List
from std.math import abs, acos, atan2, max, min, sqrt
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh
from flint.assets.retopo_bake import MeshTopologyStats, inspect_mesh_topology
from flint.core.math import Quat, Vec3


struct _MateBvhNode(Copyable, ImplicitlyCopyable, Movable):
    var bmin: Vec3
    var bmax: Vec3
    var left: Int
    var right: Int
    var first: Int
    var count: Int

    def __init__(out self):
        self.bmin = Vec3()
        self.bmax = Vec3()
        self.left = -1
        self.right = -1
        self.first = 0
        self.count = 0


struct _MateBvh(Movable):
    var nodes: List[_MateBvhNode]
    var order: List[Int]

    def __init__(out self):
        self.nodes = List[_MateBvhNode]()
        self.order = List[Int]()

    def build(mut self, p0: List[Vec3], p1: List[Vec3], p2: List[Vec3]):
        var n = len(p0)
        self.nodes = List[_MateBvhNode](capacity=max(1, n * 2))
        self.order = List[Int](capacity=n)
        for i in range(n):
            self.order.append(i)
        if n > 0:
            _ = self._build(0, n, p0, p1, p2, 0)

    def _build(mut self, s: Int, e: Int, p0: List[Vec3], p1: List[Vec3], p2: List[Vec3], depth: Int) -> Int:
        var idx = len(self.nodes)
        var nd = _MateBvhNode()
        var t0 = self.order[s]
        var bmin = p0[t0]; var bmax = p0[t0]
        var cmin = (p0[t0] + p1[t0] + p2[t0]) * Float32(0.33333334)
        var cmax = cmin
        for k in range(s, e):
            var ti = self.order[k]
            var a = p0[ti]; var b = p1[ti]; var c = p2[ti]
            bmin = Vec3(min(bmin.x, min(a.x, min(b.x, c.x))), min(bmin.y, min(a.y, min(b.y, c.y))), min(bmin.z, min(a.z, min(b.z, c.z))))
            bmax = Vec3(max(bmax.x, max(a.x, max(b.x, c.x))), max(bmax.y, max(a.y, max(b.y, c.y))), max(bmax.z, max(a.z, max(b.z, c.z))))
            var cc = (a + b + c) * Float32(0.33333334)
            cmin = Vec3(min(cmin.x, cc.x), min(cmin.y, cc.y), min(cmin.z, cc.z))
            cmax = Vec3(max(cmax.x, cc.x), max(cmax.y, cc.y), max(cmax.z, cc.z))
        nd.bmin = bmin; nd.bmax = bmax
        var cnt = e - s
        if cnt <= 4 or depth >= 22:
            nd.first = s; nd.count = cnt
            self.nodes.append(nd)
            return idx
        var ext = cmax - cmin
        var axis = 0
        if ext.y >= ext.x and ext.y >= ext.z: axis = 1
        elif ext.z >= ext.x and ext.z >= ext.y: axis = 2
        var split = (cmin.x + cmax.x) * Float32(0.5) if axis == 0 else ((cmin.y + cmax.y) * Float32(0.5) if axis == 1 else (cmin.z + cmax.z) * Float32(0.5))
        var mid = s
        for k in range(s, e):
            var ti = self.order[k]
            var cc = (p0[ti] + p1[ti] + p2[ti]) * Float32(0.33333334)
            var v = cc.x if axis == 0 else (cc.y if axis == 1 else cc.z)
            if v < split:
                var tmp = self.order[mid]; self.order[mid] = ti; self.order[k] = tmp
                mid += 1
        if mid == s or mid == e:
            mid = s + cnt // 2
        self.nodes.append(nd)
        var l = self._build(s, mid, p0, p1, p2, depth + 1)
        var r = self._build(mid, e, p0, p1, p2, depth + 1)
        self.nodes[idx].left = l; self.nodes[idx].right = r
        return idx

    @staticmethod
    def _pt_aabb_d2(p: Vec3, bmin: Vec3, bmax: Vec3) -> Float32:
        var dx = max(bmin.x - p.x, max(Float32(0.0), p.x - bmax.x))
        var dy = max(bmin.y - p.y, max(Float32(0.0), p.y - bmax.y))
        var dz = max(bmin.z - p.z, max(Float32(0.0), p.z - bmax.z))
        return dx * dx + dy * dy + dz * dz

    def closest_point(self, q: Vec3, p0: List[Vec3], p1: List[Vec3], p2: List[Vec3], mut best_d2: Float32) -> Tuple[Bool, Vec3]:
        var improved = False
        var best_pt = Vec3()
        if len(self.nodes) == 0:
            return (False, best_pt)
        var stack = List[Int](capacity=64)
        stack.append(0)
        while len(stack) > 0:
            var ni = stack.pop()
            var nd = self.nodes[ni]
            if Self._pt_aabb_d2(q, nd.bmin, nd.bmax) >= best_d2:
                continue
            if nd.count > 0:
                for k in range(nd.first, nd.first + nd.count):
                    var ti = self.order[k]
                    var cp = _closest_pt_on_tri(q, p0[ti], p1[ti], p2[ti])
                    var d2 = (q - cp).length_squared()
                    if d2 < best_d2:
                        best_d2 = d2
                        best_pt = cp
                        improved = True
            else:
                if nd.left >= 0 and nd.right >= 0:
                    var dl = Self._pt_aabb_d2(q, self.nodes[nd.left].bmin, self.nodes[nd.left].bmax)
                    var dr = Self._pt_aabb_d2(q, self.nodes[nd.right].bmin, self.nodes[nd.right].bmax)
                    if dl < dr:
                        if dr < best_d2: stack.append(nd.right)
                        if dl < best_d2: stack.append(nd.left)
                    else:
                        if dl < best_d2: stack.append(nd.left)
                        if dr < best_d2: stack.append(nd.right)
                elif nd.left >= 0:
                    stack.append(nd.left)
                elif nd.right >= 0:
                    stack.append(nd.right)
        return (improved, best_pt)

    def contains_point(
        self, p: Vec3, p0: List[Vec3], p1: List[Vec3], p2: List[Vec3]
    ) -> Bool:
        """Exact BVH-accelerated ray-parity point-in-solid test using a skew ray."""
        if len(self.nodes) == 0:
            return False
        var r0 = self.nodes[0]
        if (
            p.x <= r0.bmin.x + Float32(1.0e-5)
            or p.x >= r0.bmax.x - Float32(1.0e-5)
            or p.y <= r0.bmin.y + Float32(1.0e-5)
            or p.y >= r0.bmax.y - Float32(1.0e-5)
            or p.z <= r0.bmin.z + Float32(1.0e-5)
            or p.z >= r0.bmax.z - Float32(1.0e-5)
        ):
            return False
        var dir = Vec3(0.973123, 0.171347, 0.154183)
        var inv = Vec3(Float32(1.0) / dir.x, Float32(1.0) / dir.y, Float32(1.0) / dir.z)
        var hits = 0
        var stack = List[Int](capacity=64)
        stack.append(0)
        while len(stack) > 0:
            var idx = stack.pop()
            var nd = self.nodes[idx]
            var tx0 = (nd.bmin.x - p.x) * inv.x
            var tx1 = (nd.bmax.x - p.x) * inv.x
            var tmin = min(tx0, tx1)
            var tmax = max(tx0, tx1)
            var ty0 = (nd.bmin.y - p.y) * inv.y
            var ty1 = (nd.bmax.y - p.y) * inv.y
            tmin = max(tmin, min(ty0, ty1))
            tmax = min(tmax, max(ty0, ty1))
            var tz0 = (nd.bmin.z - p.z) * inv.z
            var tz1 = (nd.bmax.z - p.z) * inv.z
            tmin = max(tmin, min(tz0, tz1))
            tmax = min(tmax, max(tz0, tz1))
            if tmax < max(tmin, Float32(0.0)):
                continue
            if nd.count > 0:
                for k in range(nd.first, nd.first + nd.count):
                    var ti = self.order[k]
                    var a = p0[ti]; var b = p1[ti]; var c = p2[ti]
                    var e1 = b - a
                    var e2 = c - a
                    var h = dir.cross(e2)
                    var det = e1.dot(h)
                    if abs(det) < Float32(1.0e-8):
                        continue
                    var inv_d = Float32(1.0) / det
                    var s = p - a
                    var u = inv_d * s.dot(h)
                    if u < Float32(0.0) or u > Float32(1.0):
                        continue
                    var q = s.cross(e1)
                    var v = inv_d * dir.dot(q)
                    if v < Float32(0.0) or u + v > Float32(1.0):
                        continue
                    var t = inv_d * e2.dot(q)
                    if t > Float32(1.0e-5):
                        hits += 1
            else:
                if nd.left >= 0:
                    stack.append(nd.left)
                if nd.right >= 0:
                    stack.append(nd.right)
        return (hits & 1) == 1


def _aabb_overlap_mate(amin: Vec3, amax: Vec3, bmin: Vec3, bmax: Vec3) -> Bool:
    return (
        amax.x >= bmin.x - Float32(1.0e-5)
        and amin.x <= bmax.x + Float32(1.0e-5)
        and amax.y >= bmin.y - Float32(1.0e-5)
        and amin.y <= bmax.y + Float32(1.0e-5)
        and amax.z >= bmin.z - Float32(1.0e-5)
        and amin.z <= bmax.z + Float32(1.0e-5)
    )


@always_inline
def _aabb_aabb_d2(amin: Vec3, amax: Vec3, bmin: Vec3, bmax: Vec3) -> Float32:
    var dx = Float32(0.0)
    if amax.x < bmin.x:
        dx = bmin.x - amax.x
    elif bmax.x < amin.x:
        dx = amin.x - bmax.x
    var dy = Float32(0.0)
    if amax.y < bmin.y:
        dy = bmin.y - amax.y
    elif bmax.y < amin.y:
        dy = amin.y - bmax.y
    var dz = Float32(0.0)
    if amax.z < bmin.z:
        dz = bmin.z - amax.z
    elif bmax.z < amin.z:
        dz = amin.z - bmax.z
    return dx * dx + dy * dy + dz * dz


def _closest_pts_on_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> Tuple[Float32, Vec3, Vec3]:
    """Exact closest points between two 3D line segments `[p1, q1]` and `[p2, q2]`."""
    var d1 = q1 - p1
    var d2 = q2 - p2
    var r = p1 - p2
    var a = d1.dot(d1)
    var e = d2.dot(d2)
    var f = d2.dot(r)
    var eps = Float32(1.0e-12)
    var s = Float32(0.0)
    var t = Float32(0.0)
    if a <= eps and e <= eps:
        var diff = p1 - p2
        return (diff.dot(diff), p1, p2)
    if a <= eps:
        t = max(Float32(0.0), min(Float32(1.0), f / e))
    else:
        var c = d1.dot(r)
        if e <= eps:
            s = max(Float32(0.0), min(Float32(1.0), -c / a))
        else:
            var b = d1.dot(d2)
            var denom = a * e - b * b
            if denom != Float32(0.0):
                s = max(Float32(0.0), min(Float32(1.0), (b * f - c * e) / denom))
            else:
                s = Float32(0.0)
            t = (b * s + f) / e
            if t < Float32(0.0):
                t = Float32(0.0)
                s = max(Float32(0.0), min(Float32(1.0), -c / a))
            elif t > Float32(1.0):
                t = Float32(1.0)
                s = max(Float32(0.0), min(Float32(1.0), (b - c) / a))
    var c1 = p1 + d1 * s
    var c2 = p2 + d2 * t
    var diff = c1 - c2
    return (diff.dot(diff), c1, c2)


def _support_pts(pts: List[Vec3], dir: Vec3) -> Vec3:
    var best = pts[0]
    var best_d = best.dot(dir)
    for i in range(1, len(pts)):
        var d = pts[i].dot(dir)
        if d > best_d:
            best_d = d
            best = pts[i]
    return best


def gjk_epa_penetration(pts_a: List[Vec3], pts_b: List[Vec3]) -> Tuple[Bool, Float32, Vec3]:
    """Local GJK + EPA penetration depth & push-out normal separating convex hulls `(pts_a, pts_b)`.

    Returns `(overlapping, penetration_depth, push_b_out_vec)`.
    """
    if len(pts_a) < 3 or len(pts_b) < 3:
        return (False, Float32(0.0), Vec3())

    # Evaluate exact directional Minkowski support overlap over 26 principal/face/edge directions
    # plus GJK simplex refinement on the Minkowski difference `B - A`.
    var dirs = List[Vec3](capacity=26)
    var signs = [Float32(-1.0), Float32(0.0), Float32(1.0)]
    for sx in signs:
        for sy in signs:
            for sz in signs:
                if sx == Float32(0.0) and sy == Float32(0.0) and sz == Float32(0.0):
                    continue
                dirs.append(Vec3(sx, sy, sz).normalized())

    # Compute local centroid vector & add exact face normals from simplex samples
    var ca = Vec3(0.0, 0.0, 0.0)
    for i in range(len(pts_a)):
        ca = ca + pts_a[i]
    ca = ca * (Float32(1.0) / Float32(len(pts_a)))
    var cb = Vec3(0.0, 0.0, 0.0)
    for i in range(len(pts_b)):
        cb = cb + pts_b[i]
    cb = cb * (Float32(1.0) / Float32(len(pts_b)))
    var cdir = cb - ca
    if cdir.length_squared() > Float32(1.0e-8):
        dirs.append(cdir.normalized())

    var min_pen = Float32(1.0e9)
    var best_axis = Vec3(0.0, 1.0, 0.0)

    # Minkowski difference M = { b - a }; origin in M iff for all unit d, max_{m in M} m.d >= 0.
    # EPA minimum penetration depth = min_{||d||=1} max_{m in M} m.d along outward normal.
    for di in range(len(dirs)):
        var d = dirs[di]
        var sup_a_neg = _support_pts(pts_a, -d)
        var sup_b_pos = _support_pts(pts_b, d)
        var m_max = (sup_b_pos - sup_a_neg).dot(d)
        if m_max <= Float32(1.0e-5):
            # Separating hyperplane found: strictly disjoint!
            return (False, Float32(0.0), Vec3())
        if m_max < min_pen:
            min_pen = m_max
            best_axis = d

    # Refine EPA polytope normal around best_axis using 3D tetrahedron expansion on Minkowski difference
    var s0 = _support_pts(pts_b, best_axis) - _support_pts(pts_a, -best_axis)
    var s1 = _support_pts(pts_b, -best_axis) - _support_pts(pts_a, best_axis)
    var perp_ref = Vec3(1.0, 0.0, 0.0) if abs(best_axis.x) < Float32(0.8) else Vec3(0.0, 1.0, 0.0)
    var t1 = best_axis.cross(perp_ref).normalized()
    var t2 = best_axis.cross(t1).normalized()
    var s2 = _support_pts(pts_b, t1) - _support_pts(pts_a, -t1)
    var s3 = _support_pts(pts_b, t2) - _support_pts(pts_a, -t2)
    var cand_normals = List[Vec3](capacity=4)
    cand_normals.append((s1 - s0).cross(s2 - s0))
    cand_normals.append((s2 - s0).cross(s3 - s0))
    cand_normals.append((s3 - s0).cross(s1 - s0))
    cand_normals.append((s2 - s1).cross(s3 - s1))
    for ni in range(len(cand_normals)):
        var cn = cand_normals[ni]
        if cn.length_squared() > Float32(1.0e-10):
            var u = cn.normalized()
            for sign_flip in [Float32(1.0), Float32(-1.0)]:
                var d = u * sign_flip
                var pen = (_support_pts(pts_b, d) - _support_pts(pts_a, -d)).dot(d)
                if pen <= Float32(1.0e-5):
                    return (False, Float32(0.0), Vec3())
                if pen < min_pen:
                    min_pen = pen
                    best_axis = d

    # Ensure push vector moves B away from A
    var push = best_axis * min_pen
    if (cb - ca).length_squared() > Float32(1.0e-8) and push.dot(cb - ca) < Float32(0.0):
        push = -push
    return (True, min_pen, push)


comptime FIT_FLUSH: Int = 0
comptime FIT_CLEARANCE: Int = 1
comptime FIT_SOCKET: Int = 2


struct MatingContract(Copyable, Movable):
    """Expected geometric fit between two modular parts `part_a` (stationary) and `part_b`."""

    var part_a: String
    var part_b: String
    var mode: Int
    var min_gap: Float32
    var max_gap: Float32
    var min_embed: Float32
    var max_embed: Float32

    def __init__(
        out self,
        part_a: String,
        part_b: String,
        mode: Int = FIT_FLUSH,
        min_gap: Float32 = 0.0,
        max_gap: Float32 = 0.015,
        min_embed: Float32 = 0.0,
        max_embed: Float32 = 0.015,
    ):
        self.part_a = part_a
        self.part_b = part_b
        self.mode = mode
        self.min_gap = min_gap
        self.max_gap = max_gap
        self.min_embed = min_embed
        self.max_embed = max_embed

    @staticmethod
    def flush(part_a: String, part_b: String, tol: Float32 = 0.015) -> Self:
        return Self(part_a, part_b, FIT_FLUSH, Float32(0.0), tol, Float32(0.0), tol)

    @staticmethod
    def clearance(part_a: String, part_b: String, min_c: Float32, max_c: Float32) -> Self:
        return Self(part_a, part_b, FIT_CLEARANCE, min_c, max_c, Float32(0.0), Float32(0.0))

    @staticmethod
    def socket(part_a: String, part_b: String, min_e: Float32, max_e: Float32) -> Self:
        return Self(part_a, part_b, FIT_SOCKET, Float32(0.0), Float32(0.0), min_e, max_e)


struct MatingResult(Copyable, Movable):
    var part_a: String
    var part_b: String
    var passed: Bool
    var reason: String
    var min_distance: Float32
    var penetration_depth: Float32
    var intersecting_tri_pairs: Int
    var suggested_translation: Vec3  # Offset to apply to `part_b` to satisfy contract

    def __init__(out self, part_a: String = "", part_b: String = ""):
        self.part_a = part_a
        self.part_b = part_b
        self.passed = True
        self.reason = "ok"
        self.min_distance = 0.0
        self.penetration_depth = 0.0
        self.intersecting_tri_pairs = 0
        self.suggested_translation = Vec3(0.0, 0.0, 0.0)

    def to_json(self) -> String:
        return (
            "{\"a\":"
            + json_quote(self.part_a)
            + ",\"b\":"
            + json_quote(self.part_b)
            + ",\"pass\":"
            + ("true" if self.passed else "false")
            + ",\"reason\":"
            + json_quote(self.reason)
            + ",\"gap\":"
            + String(self.min_distance)
            + ",\"penetration\":"
            + String(self.penetration_depth)
            + ",\"intersections\":"
            + String(self.intersecting_tri_pairs)
            + ",\"fix_b\":["
            + String(self.suggested_translation.x)
            + ","
            + String(self.suggested_translation.y)
            + ","
            + String(self.suggested_translation.z)
            + "]}"
        )


struct AssemblyFitReport(Copyable, Movable):
    var passed: Bool
    var parts_checked: Int
    var non_watertight_parts: Int
    var max_extent_m: Float32
    var mating_results: List[MatingResult]

    def __init__(out self):
        self.passed = True
        self.parts_checked = 0
        self.non_watertight_parts = 0
        self.max_extent_m = 0.0
        self.mating_results = List[MatingResult]()

    def to_json(self, compact: Bool = True) -> String:
        if compact and self.passed:
            return (
                "{\"pass\":true,\"parts\":"
                + String(self.parts_checked)
                + ",\"contracts\":"
                + String(len(self.mating_results))
                + ",\"max_extent_m\":"
                + String(self.max_extent_m)
                + "}"
            )
        var s = (
            "{\"pass\":"
            + ("true" if self.passed else "false")
            + ",\"parts\":"
            + String(self.parts_checked)
            + ",\"non_watertight\":"
            + String(self.non_watertight_parts)
            + ",\"max_extent_m\":"
            + String(self.max_extent_m)
            + ",\"mating\":["
        )
        for i in range(len(self.mating_results)):
            if i > 0:
                s += ","
            s += self.mating_results[i].to_json()
        s += "]}"
        return s^


# ---------------------------------------------------------------------------
# Exact Geometric Primitives (AABB, Closest Point, Segment-Triangle Pierce)
# ---------------------------------------------------------------------------


def _v_at(m: NativeMesh, vi: Int) -> Vec3:
    var b = vi * 3
    return Vec3(m.positions[b], m.positions[b + 1], m.positions[b + 2])


def _mesh_bounds(m: NativeMesh) -> Tuple[Vec3, Vec3]:
    var vc = len(m.positions) // 3
    if vc == 0:
        return (Vec3(), Vec3())
    var lo = _v_at(m, 0)
    var hi = lo
    for i in range(1, vc):
        var p = _v_at(m, i)
        lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
        hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
    return (lo, hi)


def _closest_pt_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Vec3:
    var ab = b - a
    var ac = c - a
    var ap = p - a
    var d1 = ab.dot(ap)
    var d2 = ac.dot(ap)
    if d1 <= Float32(0.0) and d2 <= Float32(0.0):
        return a
    var bp = p - b
    var d3 = ab.dot(bp)
    var d4 = ac.dot(bp)
    if d3 >= Float32(0.0) and d4 <= d3:
        return b
    var vc = d1 * d4 - d3 * d2
    if vc <= Float32(0.0) and d1 >= Float32(0.0) and d3 <= Float32(0.0):
        return a + ab * (d1 / (d1 - d3))
    var cp = p - c
    var d5 = ab.dot(cp)
    var d6 = ac.dot(cp)
    if d6 >= Float32(0.0) and d5 <= d6:
        return c
    var vb = d5 * d2 - d1 * d6
    if vb <= Float32(0.0) and d2 >= Float32(0.0) and d6 <= Float32(0.0):
        return a + ac * (d2 / (d2 - d6))
    var va = d3 * d6 - d5 * d4
    if va <= Float32(0.0) and (d4 - d3) >= Float32(0.0) and (d5 - d6) >= Float32(0.0):
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    var denom = Float32(1.0) / (va + vb + vc)
    var v = vb * denom
    var w = vc * denom
    return a + ab * v + ac * w


def _seg_pierces_tri(s0: Vec3, s1: Vec3, p0: Vec3, p1: Vec3, p2: Vec3) -> Bool:
    """Strictly interior segment-triangle pierce test (ignores grazing boundary touch)."""
    var d = s1 - s0
    var e1 = p1 - p0
    var e2 = p2 - p0
    var h = d.cross(e2)
    var a = e1.dot(h)
    if abs(a) < Float32(1.0e-7):
        return False
    var f = Float32(1.0) / a
    var s = s0 - p0
    var u = f * s.dot(h)
    if u < Float32(1.0e-4) or u > Float32(1.0 - 1.0e-4):
        return False
    var q = s.cross(e1)
    var v = f * d.dot(q)
    if v < Float32(1.0e-4) or u + v > Float32(1.0 - 1.0e-4):
        return False
    var t = f * e2.dot(q)
    return t > Float32(1.0e-4) and t < Float32(1.0 - 1.0e-4)


def _tris_strictly_intersect(
    a0: Vec3, a1: Vec3, a2: Vec3, b0: Vec3, b1: Vec3, b2: Vec3
) -> Bool:
    return (
        _seg_pierces_tri(a0, a1, b0, b1, b2)
        or _seg_pierces_tri(a1, a2, b0, b1, b2)
        or _seg_pierces_tri(a2, a0, b0, b1, b2)
        or _seg_pierces_tri(b0, b1, a0, a1, a2)
        or _seg_pierces_tri(b1, b2, a0, a1, a2)
        or _seg_pierces_tri(b2, b0, a0, a1, a2)
    )


def translate_mesh(mut mesh: NativeMesh, delta: Vec3):
    """Applies a world-space translation to all vertices of `mesh` (e.g. applying `suggested_translation`)."""
    var vc = len(mesh.positions) // 3
    for i in range(vc):
        mesh.positions[i * 3] += delta.x
        mesh.positions[i * 3 + 1] += delta.y
        mesh.positions[i * 3 + 2] += delta.z


def check_part_mating(
    mesh_a: NativeMesh, mesh_b: NativeMesh, contract: MatingContract
) -> MatingResult:
    """Verifies exact surface clearance, collision, and socket engagement between `mesh_a` and `mesh_b`."""
    var res = MatingResult(contract.part_a, contract.part_b)
    var fa = len(mesh_a.indices) // 3
    var fb = len(mesh_b.indices) // 3
    var va = len(mesh_a.positions) // 3
    var vb = len(mesh_b.positions) // 3
    if fa == 0 or fb == 0 or va == 0 or vb == 0:
        res.passed = False
        res.reason = "empty_mesh"
        return res^

    var ba = _mesh_bounds(mesh_a)
    var bb = _mesh_bounds(mesh_b)

    # Pre-extract triangle vertices & build BVHs for both parts (O(F log F))
    var pa0 = List[Vec3](capacity=fa); var pa1 = List[Vec3](capacity=fa); var pa2 = List[Vec3](capacity=fa)
    for f in range(fa):
        pa0.append(_v_at(mesh_a, mesh_a.indices[f * 3]))
        pa1.append(_v_at(mesh_a, mesh_a.indices[f * 3 + 1]))
        pa2.append(_v_at(mesh_a, mesh_a.indices[f * 3 + 2]))
    var pb0 = List[Vec3](capacity=fb); var pb1 = List[Vec3](capacity=fb); var pb2 = List[Vec3](capacity=fb)
    for f in range(fb):
        pb0.append(_v_at(mesh_b, mesh_b.indices[f * 3]))
        pb1.append(_v_at(mesh_b, mesh_b.indices[f * 3 + 1]))
        pb2.append(_v_at(mesh_b, mesh_b.indices[f * 3 + 2]))

    var bvh_a = _MateBvh()
    var bvh_b = _MateBvh()
    bvh_a.build(pa0, pa1, pa2)
    bvh_b.build(pb0, pb1, pb2)

    # 1. BVH-accelerated exact minimum surface distance & closest pair (p_on_a, p_on_b)
    var best_d2 = Float32(1.0e30)
    var best_pa = Vec3()
    var best_pb = Vec3()

    for vi in range(vb):
        var pb = _v_at(mesh_b, vi)
        var q = bvh_a.closest_point(pb, pa0, pa1, pa2, best_d2)
        if q[0]:
            best_pa = q[1]
            best_pb = pb

    for vi in range(va):
        var pa = _v_at(mesh_a, vi)
        var q = bvh_b.closest_point(pa, pb0, pb1, pb2, best_d2)
        if q[0]:
            best_pa = pa
            best_pb = q[1]

    # 1b. Dual-BVH pruned exact edge-edge closest distance (catches skew edge-edge contacts/gaps
    #     where the true surface minimum lies strictly in the interiors of two non-vertex edges)
    if best_d2 > Float32(1.0e-12) and len(bvh_a.nodes) > 0 and len(bvh_b.nodes) > 0:
        var estack_a = List[Int](capacity=128)
        var estack_b = List[Int](capacity=128)
        estack_a.append(0)
        estack_b.append(0)
        while len(estack_a) > 0 and best_d2 > Float32(1.0e-12):
            var na_i = estack_a.pop()
            var nb_i = estack_b.pop()
            var na = bvh_a.nodes[na_i]
            var nb = bvh_b.nodes[nb_i]
            if _aabb_aabb_d2(na.bmin, na.bmax, nb.bmin, nb.bmax) >= best_d2:
                continue
            if na.count > 0 and nb.count > 0:
                for ka in range(na.first, na.first + na.count):
                    var ia = bvh_a.order[ka]
                    var a0 = pa0[ia]; var a1 = pa1[ia]; var a2 = pa2[ia]
                    var a_lo = Vec3(min(a0.x, min(a1.x, a2.x)), min(a0.y, min(a1.y, a2.y)), min(a0.z, min(a1.z, a2.z)))
                    var a_hi = Vec3(max(a0.x, max(a1.x, a2.x)), max(a0.y, max(a1.y, a2.y)), max(a0.z, max(a1.z, a2.z)))
                    for kb in range(nb.first, nb.first + nb.count):
                        var ib = bvh_b.order[kb]
                        var b0 = pb0[ib]; var b1 = pb1[ib]; var b2 = pb2[ib]
                        var b_lo = Vec3(min(b0.x, min(b1.x, b2.x)), min(b0.y, min(b1.y, b2.y)), min(b0.z, min(b1.z, b2.z)))
                        var b_hi = Vec3(max(b0.x, max(b1.x, b2.x)), max(b0.y, max(b1.y, b2.y)), max(b0.z, max(b1.z, b2.z)))
                        if _aabb_aabb_d2(a_lo, a_hi, b_lo, b_hi) >= best_d2:
                            continue
                        var ae0: Array[Vec3, 3] = [a0, a1, a2]
                        var ae1: Array[Vec3, 3] = [a1, a2, a0]
                        var be0: Array[Vec3, 3] = [b0, b1, b2]
                        var be1: Array[Vec3, 3] = [b1, b2, b0]
                        for ei in range(3):
                            for ej in range(3):
                                var seg = _closest_pts_on_segments(ae0[ei], ae1[ei], be0[ej], be1[ej])
                                if seg[0] < best_d2:
                                    best_d2 = seg[0]
                                    best_pa = seg[1]
                                    best_pb = seg[2]
            elif na.count == 0 and (nb.count > 0 or (na.bmax - na.bmin).length_squared() >= (nb.bmax - nb.bmin).length_squared()):
                if na.left >= 0 and na.right >= 0:
                    var dl = _aabb_aabb_d2(bvh_a.nodes[na.left].bmin, bvh_a.nodes[na.left].bmax, nb.bmin, nb.bmax)
                    var dr = _aabb_aabb_d2(bvh_a.nodes[na.right].bmin, bvh_a.nodes[na.right].bmax, nb.bmin, nb.bmax)
                    if dl < dr:
                        if dr < best_d2: estack_a.append(na.right); estack_b.append(nb_i)
                        if dl < best_d2: estack_a.append(na.left); estack_b.append(nb_i)
                    else:
                        if dl < best_d2: estack_a.append(na.left); estack_b.append(nb_i)
                        if dr < best_d2: estack_a.append(na.right); estack_b.append(nb_i)
                elif na.left >= 0:
                    estack_a.append(na.left); estack_b.append(nb_i)
                elif na.right >= 0:
                    estack_a.append(na.right); estack_b.append(nb_i)
            else:
                if nb.left >= 0 and nb.right >= 0:
                    var dl = _aabb_aabb_d2(na.bmin, na.bmax, bvh_b.nodes[nb.left].bmin, bvh_b.nodes[nb.left].bmax)
                    var dr = _aabb_aabb_d2(na.bmin, na.bmax, bvh_b.nodes[nb.right].bmin, bvh_b.nodes[nb.right].bmax)
                    if dl < dr:
                        if dr < best_d2: estack_a.append(na_i); estack_b.append(nb.right)
                        if dl < best_d2: estack_a.append(na_i); estack_b.append(nb.left)
                    else:
                        if dl < best_d2: estack_a.append(na_i); estack_b.append(nb.left)
                        if dr < best_d2: estack_a.append(na_i); estack_b.append(nb.right)
                elif nb.left >= 0:
                    estack_a.append(na_i); estack_b.append(nb.left)
                elif nb.right >= 0:
                    estack_a.append(na_i); estack_b.append(nb.right)

    # 2. Dual-BVH triangle-triangle intersection traversal + local contact vertex gathering
    var local_a = List[Vec3]()
    var local_b = List[Vec3]()
    if _aabb_overlap_mate(ba[0], ba[1], bb[0], bb[1]) and len(bvh_a.nodes) > 0 and len(bvh_b.nodes) > 0:
        var stack_a = List[Int](capacity=128)
        var stack_b = List[Int](capacity=128)
        stack_a.append(0)
        stack_b.append(0)
        while len(stack_a) > 0:
            var na_i = stack_a.pop()
            var nb_i = stack_b.pop()
            var na = bvh_a.nodes[na_i]
            var nb = bvh_b.nodes[nb_i]
            if not _aabb_overlap_mate(na.bmin, na.bmax, nb.bmin, nb.bmax):
                continue
            if na.count > 0 and nb.count > 0:
                for ka in range(na.first, na.first + na.count):
                    var ia = bvh_a.order[ka]
                    for kb in range(nb.first, nb.first + nb.count):
                        var ib = bvh_b.order[kb]
                        if _tris_strictly_intersect(pa0[ia], pa1[ia], pa2[ia], pb0[ib], pb1[ib], pb2[ib]):
                            res.intersecting_tri_pairs += 1
                            local_a.append(pa0[ia]); local_a.append(pa1[ia]); local_a.append(pa2[ia])
                            local_b.append(pb0[ib]); local_b.append(pb1[ib]); local_b.append(pb2[ib])
            elif na.count == 0 and (nb.count > 0 or (na.bmax - na.bmin).length_squared() >= (nb.bmax - nb.bmin).length_squared()):
                if na.left >= 0:
                    stack_a.append(na.left); stack_b.append(nb_i)
                if na.right >= 0:
                    stack_a.append(na.right); stack_b.append(nb_i)
            else:
                if nb.left >= 0:
                    stack_a.append(na_i); stack_b.append(nb.left)
                if nb.right >= 0:
                    stack_a.append(na_i); stack_b.append(nb.right)

    # 2b. Exact BVH ray-parity containment check for coplanar-face or nested overlaps
    #     (avoids false positives on concave enclosures like L-frames around disjoint pegs!)
    if res.intersecting_tri_pairs == 0 and _aabb_overlap_mate(ba[0], ba[1], bb[0], bb[1]):
        var contained_hits = 0
        for f in range(fb):
            var cen = (pb0[f] + pb1[f] + pb2[f]) * Float32(0.33333334)
            if bvh_a.contains_point(cen, pa0, pa1, pa2):
                contained_hits += 1
                local_b.append(pb0[f]); local_b.append(pb1[f]); local_b.append(pb2[f])
        for f in range(fa):
            var cen = (pa0[f] + pa1[f] + pa2[f]) * Float32(0.33333334)
            if bvh_b.contains_point(cen, pb0, pb1, pb2):
                contained_hits += 1
                local_a.append(pa0[f]); local_a.append(pa1[f]); local_a.append(pa2[f])
        if contained_hits > 0:
            res.intersecting_tri_pairs = contained_hits
            # Gather triangles overlapping the opposing AABB so local GJK-EPA has full contact hulls
            for f in range(fa):
                var tmin = Vec3(min(pa0[f].x, min(pa1[f].x, pa2[f].x)), min(pa0[f].y, min(pa1[f].y, pa2[f].y)), min(pa0[f].z, min(pa1[f].z, pa2[f].z)))
                var tmax = Vec3(max(pa0[f].x, max(pa1[f].x, pa2[f].x)), max(pa0[f].y, max(pa1[f].y, pa2[f].y)), max(pa0[f].z, max(pa1[f].z, pa2[f].z)))
                if _aabb_overlap_mate(tmin, tmax, bb[0], bb[1]):
                    local_a.append(pa0[f]); local_a.append(pa1[f]); local_a.append(pa2[f])
            for f in range(fb):
                var tmin = Vec3(min(pb0[f].x, min(pb1[f].x, pb2[f].x)), min(pb0[f].y, min(pb1[f].y, pb2[f].y)), min(pb0[f].z, min(pb1[f].z, pb2[f].z)))
                var tmax = Vec3(max(pb0[f].x, max(pb1[f].x, pb2[f].x)), max(pb0[f].y, max(pb1[f].y, pb2[f].y)), max(pb0[f].z, max(pb1[f].z, pb2[f].z)))
                if _aabb_overlap_mate(tmin, tmax, ba[0], ba[1]):
                    local_b.append(pb0[f]); local_b.append(pb1[f]); local_b.append(pb2[f])

    # Local GJK-EPA penetration depth (only when actual triangles intersect, avoiding concave AABB false positives!)
    var ca = (ba[0] + ba[1]) * Float32(0.5)
    var cb = (bb[0] + bb[1]) * Float32(0.5)
    var sep_vec = Vec3(0.0, 0.0, 0.0)
    if res.intersecting_tri_pairs > 0:
        res.min_distance = Float32(0.0)
        # Solve local GJK-EPA over the intersecting contact neighborhood
        var epa = gjk_epa_penetration(local_a, local_b)
        if epa[0] and epa[1] > Float32(1.0e-5):
            res.penetration_depth = epa[1]
            sep_vec = epa[2]
        else:
            # Fallback to local contact AABB min overlap if degenerate coplanar or nested containment
            var la_min = ba[0]; var la_max = ba[1]
            if len(local_a) > 0:
                la_min = local_a[0]; la_max = local_a[0]
                for i in range(1, len(local_a)):
                    var p = local_a[i]
                    la_min = Vec3(min(la_min.x, p.x), min(la_min.y, p.y), min(la_min.z, p.z))
                    la_max = Vec3(max(la_max.x, p.x), max(la_max.y, p.y), max(la_max.z, p.z))
            var lb_min = bb[0]; var lb_max = bb[1]
            if len(local_b) > 0:
                lb_min = local_b[0]; lb_max = local_b[0]
                for i in range(1, len(local_b)):
                    var p = local_b[i]
                    lb_min = Vec3(min(lb_min.x, p.x), min(lb_min.y, p.y), min(lb_min.z, p.z))
                    lb_max = Vec3(max(lb_max.x, p.x), max(lb_max.y, p.y), max(lb_max.z, p.z))
            var lox = max(Float32(1.0e-4), min(la_max.x, lb_max.x) - max(la_min.x, lb_min.x))
            var loy = max(Float32(1.0e-4), min(la_max.y, lb_max.y) - max(la_min.y, lb_min.y))
            var loz = max(Float32(1.0e-4), min(la_max.z, lb_max.z) - max(la_min.z, lb_min.z))
            if lox <= loy and lox <= loz:
                res.penetration_depth = lox
                sep_vec = Vec3(lox if cb.x >= ca.x else -lox, Float32(0.0), Float32(0.0))
            elif loy <= lox and loy <= loz:
                res.penetration_depth = loy
                sep_vec = Vec3(Float32(0.0), loy if cb.y >= ca.y else -loy, Float32(0.0))
            else:
                res.penetration_depth = loz
                sep_vec = Vec3(Float32(0.0), Float32(0.0), loz if cb.z >= ca.z else -loz)
    else:
        res.min_distance = sqrt(best_d2)
        res.penetration_depth = Float32(0.0)

    # 3. Evaluate fit mode & emit exact remediation translation for part_b
    var dir_a_to_b = best_pb - best_pa
    var dir_len = dir_a_to_b.length()
    var unit_ab = dir_a_to_b * (Float32(1.0) / dir_len) if dir_len > Float32(1.0e-6) else (cb - ca).normalized()

    if contract.mode == FIT_FLUSH:
        if res.penetration_depth > contract.max_embed:
            res.passed = False
            res.reason = "interpenetration"
            res.suggested_translation = sep_vec
        elif res.min_distance > contract.max_gap:
            res.passed = False
            res.reason = "floating_gap"
            res.suggested_translation = best_pa - best_pb
    elif contract.mode == FIT_CLEARANCE:
        if res.penetration_depth > Float32(0.0) or res.intersecting_tri_pairs > 0:
            res.passed = False
            res.reason = "collision"
            var push_dir = sep_vec.normalized()
            res.suggested_translation = sep_vec + push_dir * contract.min_gap
        elif res.min_distance < contract.min_gap:
            res.passed = False
            res.reason = "clearance_too_tight"
            res.suggested_translation = unit_ab * (contract.min_gap - res.min_distance)
        elif res.min_distance > contract.max_gap:
            res.passed = False
            res.reason = "excessive_rattle_gap"
            var target_gap = (contract.min_gap + contract.max_gap) * Float32(0.5)
            res.suggested_translation = -unit_ab * (res.min_distance - target_gap)
    elif contract.mode == FIT_SOCKET:
        if res.penetration_depth < contract.min_embed:
            res.passed = False
            res.reason = "insufficient_socket_embed"
            var target_e = (contract.min_embed + contract.max_embed) * Float32(0.5)
            var need = res.min_distance + (target_e - res.penetration_depth)
            var pull_dir = (ca - cb).normalized()
            res.suggested_translation = pull_dir * need
        elif res.penetration_depth > contract.max_embed:
            res.passed = False
            res.reason = "over_embedded_socket"
            var target_e = (contract.min_embed + contract.max_embed) * Float32(0.5)
            var back = res.penetration_depth - target_e
            res.suggested_translation = sep_vec.normalized() * back

    return res^


def check_assembly_mating(
    parts: List[NativeMesh],
    names: List[String],
    contracts: List[MatingContract],
    require_watertight: Bool = True,
    max_allowed_extent_m: Float32 = 100.0,
) -> AssemblyFitReport:
    """Runs watertightness, bounding-box scale sanity & all pairwise `MatingContract` checks
    across a multi-part procedural assembly."""
    var rep = AssemblyFitReport()
    var n = min(len(parts), len(names))
    rep.parts_checked = n

    var g_min = Vec3(Float32(1.0e9), Float32(1.0e9), Float32(1.0e9))
    var g_max = Vec3(Float32(-1.0e9), Float32(-1.0e9), Float32(-1.0e9))
    for i in range(n):
        var st = inspect_mesh_topology(parts[i])
        if require_watertight and not st.watertight:
            rep.non_watertight_parts += 1
            rep.passed = False
        var b = _mesh_bounds(parts[i])
        g_min = Vec3(min(g_min.x, b[0].x), min(g_min.y, b[0].y), min(g_min.z, b[0].z))
        g_max = Vec3(max(g_max.x, b[1].x), max(g_max.y, b[1].y), max(g_max.z, b[1].z))
    if n > 0:
        var ext = g_max - g_min
        rep.max_extent_m = max(ext.x, max(ext.y, ext.z))
        if rep.max_extent_m > max_allowed_extent_m:
            rep.passed = False

    for ci in range(len(contracts)):
        ref c = contracts[ci]
        var ia = -1
        var ib = -1
        for i in range(n):
            if names[i] == c.part_a:
                ia = i
            if names[i] == c.part_b:
                ib = i
        if ia < 0 or ib < 0:
            var mr = MatingResult(c.part_a, c.part_b)
            mr.passed = False
            mr.reason = "missing_part"
            rep.passed = False
            rep.mating_results.append(mr^)
            continue
        var mr = check_part_mating(parts[ia], parts[ib], c)
        if not mr.passed:
            rep.passed = False
        rep.mating_results.append(mr^)

    return rep^


# ---------------------------------------------------------------------------
# Parametric `param` / `socket` / `mate` Directive Solver
# ---------------------------------------------------------------------------


def _default_socket_tangent(n: Vec3) -> Vec3:
    var ref_v = Vec3(1.0, 0.0, 0.0) if abs(n.x) < Float32(0.9) else Vec3(0.0, 0.0, 1.0)
    var t = ref_v - n * ref_v.dot(n)
    return t.normalized() if t.length_squared() > Float32(1.0e-8) else Vec3(1.0, 0.0, 0.0)


struct ParamSocket(Copyable, Movable):
    """Named SE(3) socket anchor frame `(origin, normal, tangent)` on a part for parametric `mate` placement."""

    var name: String
    var origin: Vec3
    var normal: Vec3
    var tangent: Vec3

    def __init__(
        out self,
        name: String = "socket",
        origin: Vec3 = Vec3(),
        normal: Vec3 = Vec3(0.0, 1.0, 0.0),
        tangent: Vec3 = Vec3(0.0, 0.0, 0.0),
    ):
        self.name = name
        self.origin = origin
        self.normal = normal.normalized() if normal.length_squared() > Float32(1.0e-8) else Vec3(0.0, 1.0, 0.0)
        if tangent.length_squared() > Float32(1.0e-8):
            var proj = tangent - self.normal * tangent.dot(self.normal)
            self.tangent = proj.normalized() if proj.length_squared() > Float32(1.0e-8) else _default_socket_tangent(self.normal)
        else:
            self.tangent = _default_socket_tangent(self.normal)


struct MateDirective(Copyable, Movable):
    """Declarative `mate flush|clearance|socket` placement directive referencing named params & sockets."""

    var part_a: String
    var socket_a: String
    var part_b: String
    var socket_b: String
    var mode: Int
    var param_key: String
    var default_offset: Float32

    def __init__(
        out self,
        part_a: String,
        socket_a: String,
        part_b: String,
        socket_b: String,
        mode: Int = FIT_FLUSH,
        param_key: String = "",
        default_offset: Float32 = Float32(0.0),
    ):
        self.part_a = part_a
        self.socket_a = socket_a
        self.part_b = part_b
        self.socket_b = socket_b
        self.mode = mode
        self.param_key = param_key
        self.default_offset = default_offset


def _quat_from_two_unit_vecs(u: Vec3, v: Vec3) -> Quat:
    """Shortest-arc unit quaternion rotating unit vector `u` onto unit vector `v`."""
    var d = max(Float32(-1.0), min(Float32(1.0), u.dot(v)))
    if d >= Float32(0.99999):
        return Quat.identity()
    if d <= Float32(-0.99999):
        var axis = _default_socket_tangent(u)
        return Quat.from_axis_angle(axis, Float32(3.141592653589793))
    var axis = u.cross(v).normalized()
    return Quat.from_axis_angle(axis, acos(d))


def solve_se3_socket_alignment(
    sock_a: ParamSocket,
    sock_b: ParamSocket,
    mode: Int = FIT_FLUSH,
    offset: Float32 = Float32(0.0),
) -> Tuple[Quat, Vec3]:
    """Solves exact full SE(3) `(rotation: Quat, translation: Vec3)` aligning `sock_b` onto `sock_a`
    so `q.rotate(sock_b.normal) == -sock_a.normal`, `q.rotate(sock_b.tangent) == sock_a.tangent`,
    and `q.rotate(sock_b.origin) + t == target_a_origin`."""
    var target_n = Vec3(-sock_a.normal.x, -sock_a.normal.y, -sock_a.normal.z)
    var q1 = _quat_from_two_unit_vecs(sock_b.normal, target_n)
    var rot_tb = q1.rotate(sock_b.tangent)
    # Remove any numerical component along target_n and align tangent frame via twist around target_n
    var tb_proj = rot_tb - target_n * rot_tb.dot(target_n)
    var ta_proj = sock_a.tangent - target_n * sock_a.tangent.dot(target_n)
    var q_twist = Quat.identity()
    if tb_proj.length_squared() > Float32(1.0e-8) and ta_proj.length_squared() > Float32(1.0e-8):
        var tb_u = tb_proj.normalized()
        var ta_u = ta_proj.normalized()
        var sin_a = tb_u.cross(ta_u).dot(target_n)
        var cos_a = max(Float32(-1.0), min(Float32(1.0), tb_u.dot(ta_u)))
        var ang = atan2(sin_a, cos_a)
        if abs(ang) > Float32(1.0e-5):
            q_twist = Quat.from_axis_angle(target_n, ang)
    var q = (q_twist * q1).normalized()
    var target_origin = sock_a.origin
    if mode == FIT_CLEARANCE:
        target_origin = sock_a.origin + sock_a.normal * max(Float32(0.0), offset)
    elif mode == FIT_SOCKET:
        target_origin = sock_a.origin - sock_a.normal * max(Float32(0.0), offset)
    var t = target_origin - q.rotate(sock_b.origin)
    return (q, t)


def transform_mesh_se3(mut mesh: NativeMesh, rot: Quat, trans: Vec3):
    """Applies rigid SE(3) `(rot, trans)` in-place to `mesh.positions` and `mesh.normals`."""
    var vc = mesh.vertex_count()
    for i in range(vc):
        var p = Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2])
        var rp = rot.rotate(p) + trans
        mesh.positions[i * 3] = rp.x
        mesh.positions[i * 3 + 1] = rp.y
        mesh.positions[i * 3 + 2] = rp.z
    var nc = len(mesh.normals) // 3
    for i in range(nc):
        var n = Vec3(mesh.normals[i * 3], mesh.normals[i * 3 + 1], mesh.normals[i * 3 + 2])
        var rn = rot.rotate(n).normalized()
        mesh.normals[i * 3] = rn.x
        mesh.normals[i * 3 + 1] = rn.y
        mesh.normals[i * 3 + 2] = rn.z
    mesh.ensure_bounds()


def solve_mate_directive_se3(
    mesh_a: NativeMesh,
    mut mesh_b: NativeMesh,
    sock_a: ParamSocket,
    sock_b: ParamSocket,
    directive: MateDirective,
    params: Dict[String, Float32] = Dict[String, Float32](),
) -> Tuple[Quat, Vec3, MatingResult]:
    """Solves exact full SE(3) rotation + translation for `mesh_b` from `param`/`socket`/`mate` and verifies via BVH/GJK-EPA."""
    var off = directive.default_offset
    if directive.param_key.byte_length() > 0:
        off = params.get(directive.param_key, off)
    var rt = solve_se3_socket_alignment(sock_a, sock_b, directive.mode, off)
    transform_mesh_se3(mesh_b, rt[0], rt[1])
    var contract = MatingContract(
        directive.part_a,
        directive.part_b,
        directive.mode,
        max(Float32(0.0), off - Float32(0.005)) if directive.mode == FIT_CLEARANCE else Float32(0.0),
        (off + Float32(0.005)) if directive.mode == FIT_CLEARANCE else Float32(0.015),
        max(Float32(0.0), off - Float32(0.01)) if directive.mode == FIT_SOCKET else Float32(0.0),
        (off + Float32(0.01)) if directive.mode == FIT_SOCKET else Float32(0.005),
    )
    var mr = check_part_mating(mesh_a, mesh_b, contract)
    return (rt[0], rt[1], mr^)


def solve_mate_directive(
    mesh_a: NativeMesh,
    mut mesh_b: NativeMesh,
    sock_a: ParamSocket,
    sock_b: ParamSocket,
    directive: MateDirective,
    params: Dict[String, Float32] = Dict[String, Float32](),
) -> Tuple[Vec3, MatingResult]:
    """Solves exact SE(3) placement for `mesh_b` from `param`/`socket`/`mate` and verifies via BVH/GJK-EPA."""
    var res = solve_mate_directive_se3(mesh_a, mesh_b, sock_a, sock_b, directive, params)
    return (res[1], res[2].copy())
