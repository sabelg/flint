"""Discrete Narrowphase: SAT, GJK-EPA, and multi-point contact manifolds (v4).

Implements:
1. ContactPoint and ContactManifold (up to 4 contact points per pair, normal A -> B).
2. Sphere-Sphere, Sphere-Capsule, Sphere-Box, Capsule-Box narrowphase.
3. Capsule-Capsule narrowphase with 2-point clipped manifolds for parallel capsules.
4. Box-Box 15-axis SAT with Sutherland-Hodgman face clipping and deterministic
   topological feature IDs `(ref_face << 16) | (edge_in << 8) | edge_out`.
5. Convex-Convex GJK + EPA + Reference/Incident polygon identification +
   Sutherland-Hodgman clipping + 4-point manifold reduction (zero 1-point rocking).
"""
from std.collections import List
from std.math import sqrt, min, max, abs
from flint.core.math import Vec3
from flint.core.transform import Quat
from flint.physics.solver_bodies import Sym3


struct ContactPoint(Copyable, ImplicitlyCopyable, Movable):
    var point: Vec3        # Contact point in world space
    var normal: Vec3       # Outward normal pointing from Body A to Body B
    var depth: Float32     # Penetration depth (positive when overlapping)
    var id: UInt32

    def __init__(out self):
        self.point = Vec3()
        self.normal = Vec3(0, 1, 0)
        self.depth = 0.0
        self.id = 0

    def __init__(out self, point: Vec3, normal: Vec3, depth: Float32, id: UInt32 = 0):
        self.point = point
        self.normal = normal
        self.depth = depth
        self.id = id


struct NarrowphaseScratch(Copyable, Movable):
    """Caller-reused narrowphase scratch buffers eliminating per-query heap `List` allocations
    across `Bvh8MeshCollider`, `HeightfieldCollider`, compound child AABBs, and GJK loops (#038)."""
    var cand_tris: List[Int]
    var tri_ids: List[Int]
    var cands: List[ContactPoint]
    var tmp_cands: List[ContactPoint]
    var b_lo: List[Vec3]
    var b_hi: List[Vec3]
    var hint_a: Int
    var hint_b: Int

    def __init__(out self):
        self.cand_tris = List[Int](capacity=64)
        self.tri_ids = List[Int](capacity=64)
        self.cands = List[ContactPoint](capacity=64)
        self.tmp_cands = List[ContactPoint](capacity=32)
        self.b_lo = List[Vec3](capacity=16)
        self.b_hi = List[Vec3](capacity=16)
        self.hint_a = 0
        self.hint_b = 0

    def clear(mut self):
        self.cand_tris.clear()
        self.tri_ids.clear()
        self.cands.clear()
        self.tmp_cands.clear()
        self.b_lo.clear()
        self.b_hi.clear()


struct ContactManifold(Copyable, ImplicitlyCopyable, Movable):
    var count: Int
    var p0: ContactPoint
    var p1: ContactPoint
    var p2: ContactPoint
    var p3: ContactPoint
    var normal: Vec3
    var body_a: Int
    var body_b: Int
    var has_collision: Bool

    def __init__(out self, body_a: Int = 0, body_b: Int = 1):
        self.count = 0
        self.p0 = ContactPoint()
        self.p1 = ContactPoint()
        self.p2 = ContactPoint()
        self.p3 = ContactPoint()
        self.normal = Vec3(0, 1, 0)
        self.body_a = body_a
        self.body_b = body_b
        self.has_collision = False

    def add_point(mut self, point: Vec3, normal: Vec3, depth: Float32, id: UInt32 = 0):
        if self.count == 0:
            self.p0 = ContactPoint(point, normal, depth, id)
            self.normal = normal
            self.count = 1
            self.has_collision = True
        elif self.count == 1:
            self.p1 = ContactPoint(point, normal, depth, id)
            self.count = 2
        elif self.count == 2:
            self.p2 = ContactPoint(point, normal, depth, id)
            self.count = 3
        elif self.count == 3:
            self.p3 = ContactPoint(point, normal, depth, id)
            self.count = 4

    def get_point(self, index: Int) -> ContactPoint:
        if index == 0: return self.p0
        if index == 1: return self.p1
        if index == 2: return self.p2
        return self.p3


def reduce_manifold_candidates(mut m: ContactManifold, mut cands: List[ContactPoint]):
    """Sorts candidates descending by depth ( keeping p0 deepest ) and reduces >4 points
    to 4 maximally spread contact points for stable 3D stacking."""
    var n_cands = len(cands)
    if n_cands == 0:
        return
    for i in range(1, n_cands):
        var key = cands[i]
        var j = i - 1
        while j >= 0 and cands[j].depth < key.depth:
            cands[j + 1] = cands[j]
            j -= 1
        cands[j + 1] = key

    if n_cands <= 4:
        for k in range(n_cands):
            m.add_point(cands[k].point, cands[k].normal, cands[k].depth, cands[k].id)
        return

    # 1. p0 = deepest point
    var idx0 = 0
    # 2. p1 = furthest from p0
    var idx1 = 1
    var best_d2 = Float32(-1.0)
    for i in range(1, n_cands):
        var d2 = (cands[i].point - cands[idx0].point).length_squared()
        if d2 > best_d2:
            best_d2 = d2
            idx1 = i
    # 3. p2 = point maximizing triangle area with (p0, p1)
    var idx2 = -1
    var best_area = Float32(-1.0)
    var e01 = cands[idx1].point - cands[idx0].point
    for i in range(1, n_cands):
        if i == idx1:
            continue
        var area2 = e01.cross(cands[i].point - cands[idx0].point).length_squared()
        if area2 > best_area:
            best_area = area2
            idx2 = i
    if idx2 < 0:
        idx2 = 2 if idx1 != 2 else 1

    # 4. p3 = point maximizing minimum distance to (p0, p1, p2) / opposite side of quad
    var idx3 = -1
    var best_spread = Float32(-1.0)
    var tri_n = e01.cross(cands[idx2].point - cands[idx0].point)
    for i in range(1, n_cands):
        if i == idx1 or i == idx2:
            continue
        # Check signed side opposite to idx2 across (p0, p1), or general spread
        var cross_i = e01.cross(cands[i].point - cands[idx0].point)
        var opp_bonus = Float32(2.0) if cross_i.dot(tri_n) < Float32(0.0) else Float32(1.0)
        var d0 = (cands[i].point - cands[idx0].point).length_squared()
        var d1 = (cands[i].point - cands[idx1].point).length_squared()
        var d2 = (cands[i].point - cands[idx2].point).length_squared()
        var min_d = min(d0, min(d1, d2)) * opp_bonus
        if min_d > best_spread:
            best_spread = min_d
            idx3 = i
    if idx3 < 0:
        for i in range(1, n_cands):
            if i != idx1 and i != idx2:
                idx3 = i
                break

    m.add_point(cands[idx0].point, cands[idx0].normal, cands[idx0].depth, cands[idx0].id)
    m.add_point(cands[idx1].point, cands[idx1].normal, cands[idx1].depth, cands[idx1].id)
    m.add_point(cands[idx2].point, cands[idx2].normal, cands[idx2].depth, cands[idx2].id)
    if idx3 >= 0:
        m.add_point(cands[idx3].point, cands[idx3].normal, cands[idx3].depth, cands[idx3].id)


# =========================================================================
# 1. Sphere - Sphere, Sphere - Capsule, Sphere - Box, Capsule - Box
# =========================================================================

def collide_sphere_sphere(
    pos_a: Vec3,
    r_a: Float32,
    pos_b: Vec3,
    r_b: Float32,
    body_a: Int = 0,
    body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    var m = ContactManifold(body_a, body_b)
    var diff = pos_b - pos_a
    var dist2 = diff.length_squared()
    var total_r = r_a + r_b
    var max_d = total_r + speculative_dist
    if dist2 <= max_d * max_d:
        var dist = sqrt(dist2)
        var normal = diff * (Float32(1.0) / dist) if dist > Float32(1.0e-6) else Vec3(0, 1, 0)
        var depth = total_r - dist
        var contact_pt = pos_a + normal * (r_a - depth * Float32(0.5))
        m.add_point(contact_pt, normal, depth, 0)
    return m^


def collide_sphere_capsule(
    s_center: Vec3,
    s_radius: Float32,
    cap_a: Vec3,
    cap_b: Vec3,
    cap_radius: Float32,
    body_a: Int = 0,
    body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    var m = ContactManifold(body_a, body_b)
    var ab = cap_b - cap_a
    var l2 = ab.length_squared()
    var t = Float32(0.0)
    if l2 > 1.0e-8:
        t = max(Float32(0.0), min(Float32(1.0), (s_center - cap_a).dot(ab) / l2))
    var seg_pt = cap_a + ab * t

    var diff = seg_pt - s_center
    var dist2 = diff.length_squared()
    var total_r = s_radius + cap_radius
    var max_d = total_r + speculative_dist

    if dist2 <= max_d * max_d:
        var dist = sqrt(dist2)
        var normal = diff * (Float32(1.0) / dist) if dist > 1.0e-6 else Vec3(0, 1, 0)
        var depth = total_r - dist
        var contact_pt = s_center + normal * (s_radius - depth * Float32(0.5))
        m.add_point(contact_pt, normal, depth)
    return m^


@always_inline
def _sphere_local_aabb_contact(
    lp: Vec3,
    s_radius: Float32,
    b_pos: Vec3,
    b_rot: Quat,
    b_half: Vec3,
    id: UInt32,
    mut m: ContactManifold,
    speculative_dist: Float32 = 0.0,
):
    var cx = max(-b_half.x, min(b_half.x, lp.x))
    var cy = max(-b_half.y, min(b_half.y, lp.y))
    var cz = max(-b_half.z, min(b_half.z, lp.z))
    var cl = Vec3(cx, cy, cz)
    var diff = cl - lp  # A (sphere) -> B (box)
    var d2 = diff.length_squared()
    if d2 > Float32(1.0e-8):
        var max_d = s_radius + speculative_dist
        if d2 <= max_d * max_d:
            var dist = sqrt(d2)
            var ln = diff * (Float32(1.0) / dist)
            var wn = b_rot.rotate(ln).normalized()
            var depth = s_radius - dist
            var w_cl = b_pos + b_rot.rotate(cl)
            m.add_point(w_cl - wn * (depth * Float32(0.5)), wn, depth, id)
    else:
        # Sphere center inside Box B: push out to nearest box face (normal points A -> B)
        var dx = b_half.x - abs(lp.x)
        var dy = b_half.y - abs(lp.y)
        var dz = b_half.z - abs(lp.z)
        var surf_l: Vec3
        var ln: Vec3
        var min_d: Float32
        if dx <= dy and dx <= dz:
            min_d = dx
            var sx = Float32(1.0) if lp.x >= Float32(0.0) else Float32(-1.0)
            surf_l = Vec3(sx * b_half.x, lp.y, lp.z)
            ln = Vec3(-sx, 0.0, 0.0)
        elif dy <= dx and dy <= dz:
            min_d = dy
            var sy = Float32(1.0) if lp.y >= Float32(0.0) else Float32(-1.0)
            surf_l = Vec3(lp.x, sy * b_half.y, lp.z)
            ln = Vec3(0.0, -sy, 0.0)
        else:
            min_d = dz
            var sz = Float32(1.0) if lp.z >= Float32(0.0) else Float32(-1.0)
            surf_l = Vec3(lp.x, lp.y, sz * b_half.z)
            ln = Vec3(0.0, 0.0, -sz)
        var wn = b_rot.rotate(ln).normalized()
        var depth = s_radius + min_d
        var w_surf = b_pos + b_rot.rotate(surf_l)
        m.add_point(w_surf + wn * (depth * Float32(0.5)), wn, depth, id)


def collide_sphere_box(
    s_pos: Vec3,
    s_radius: Float32,
    b_pos: Vec3,
    b_rot: Quat,
    b_half: Vec3,
    body_a: Int = 0,
    body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    var m = ContactManifold(body_a, body_b)
    var lp = b_rot.conjugate().rotate(s_pos - b_pos)
    _sphere_local_aabb_contact(lp, s_radius, b_pos, b_rot, b_half, 0, m, speculative_dist)
    return m^


# =========================================================================
# 2. Capsule - Capsule & Capsule - Box Narrowphase
# =========================================================================

def closest_points_segments(
    p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3,
) -> Tuple[Vec3, Vec3]:
    """Finds closest points between two 3D line segments p1-q1 and p2-q2."""
    var d1 = q1 - p1
    var d2 = q2 - p2
    var r = p1 - p2
    var a = d1.length_squared()
    var e = d2.length_squared()
    var f = d2.dot(r)

    var s: Float32
    var t: Float32

    if a <= 1.0e-8 and e <= 1.0e-8:
        return (p1, p2)
    if a <= 1.0e-8:
        s = 0.0
        t = max(Float32(0.0), min(Float32(1.0), f / e))
    else:
        var c = d1.dot(r)
        if e <= 1.0e-8:
            t = 0.0
            s = max(Float32(0.0), min(Float32(1.0), -c / a))
        else:
            var b = d1.dot(d2)
            var denom = a * e - b * b
            if denom > 1.0e-8:
                s = max(Float32(0.0), min(Float32(1.0), (b * f - c * e) / denom))
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = max(Float32(0.0), min(Float32(1.0), -c / a))
            elif t > 1.0:
                t = 1.0
                s = max(Float32(0.0), min(Float32(1.0), (b - c) / a))

    var c1 = p1 + d1 * s
    var c2 = p2 + d2 * t
    return (c1, c2)


def collide_capsule_capsule(
    c1_a: Vec3,
    c1_b: Vec3,
    r1: Float32,
    c2_a: Vec3,
    c2_b: Vec3,
    r2: Float32,
    body_a: Int = 0,
    body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    var m = ContactManifold(body_a, body_b)
    var total_r = r1 + r2
    var max_d = total_r + speculative_dist
    var d1 = c1_b - c1_a
    var d2 = c2_b - c2_a
    var l1_sq = d1.length_squared()
    var l2_sq = d2.length_squared()

    # Check nearly parallel capsules (|d1_hat . d2_hat| > 0.999) for 2-point clipped manifold
    if l1_sq > Float32(1.0e-8) and l2_sq > Float32(1.0e-8):
        var l1 = sqrt(l1_sq)
        var l2 = sqrt(l2_sq)
        var u1 = d1 * (Float32(1.0) / l1)
        var u2 = d2 * (Float32(1.0) / l2)
        if abs(u1.dot(u2)) > Float32(0.999):
            var sa = (c2_a - c1_a).dot(u1)
            var sb = (c2_b - c1_a).dot(u1)
            var s_lo = max(Float32(0.0), min(sa, sb))
            var s_hi = min(l1, max(sa, sb))
            if s_hi - s_lo > Float32(1.0e-4):
                var s_vals = [s_lo, s_hi]
                for k in range(2):
                    var p1 = c1_a + u1 * s_vals[k]
                    var t_proj = max(Float32(0.0), min(Float32(1.0), (p1 - c2_a).dot(d2) / l2_sq))
                    var p2 = c2_a + d2 * t_proj
                    var diff = p2 - p1
                    var dist2 = diff.length_squared()
                    if dist2 <= max_d * max_d:
                        var dist = sqrt(dist2)
                        var normal = diff * (Float32(1.0) / dist) if dist > Float32(1.0e-6) else Vec3(0, 1, 0)
                        var depth = total_r - dist
                        var contact_pt = p1 + normal * (r1 - depth * Float32(0.5))
                        m.add_point(contact_pt, normal, depth, UInt32(k))
                if m.count > 0:
                    return m^

    var pts = closest_points_segments(c1_a, c1_b, c2_a, c2_b)
    var pt1 = pts[0]
    var pt2 = pts[1]
    var diff = pt2 - pt1
    var dist2 = diff.length_squared()

    if dist2 <= max_d * max_d:
        var dist = sqrt(dist2)
        var normal = diff * (Float32(1.0) / dist) if dist > 1.0e-6 else Vec3(0, 1, 0)
        var depth = total_r - dist
        var contact_pt = pt1 + normal * (r1 - depth * Float32(0.5))
        m.add_point(contact_pt, normal, depth, 0)
    return m^


@always_inline
def _local_aabb_signed_dist(p: Vec3, h: Vec3) -> Float32:
    var cx = max(-h.x, min(h.x, p.x))
    var cy = max(-h.y, min(h.y, p.y))
    var cz = max(-h.z, min(h.z, p.z))
    var d2 = (p - Vec3(cx, cy, cz)).length_squared()
    if d2 > Float32(1.0e-10):
        return sqrt(d2)
    var dx = h.x - abs(p.x)
    var dy = h.y - abs(p.y)
    var dz = h.z - abs(p.z)
    return -min(dx, min(dy, dz))


def collide_capsule_box(
    cap_a: Vec3,
    cap_b: Vec3,
    cap_radius: Float32,
    b_pos: Vec3,
    b_rot: Quat,
    b_half: Vec3,
    body_a: Int = 0,
    body_b: Int = 1,
) -> ContactManifold:
    var m = ContactManifold(body_a, body_b)
    var inv_q = b_rot.conjugate()
    var la = inv_q.rotate(cap_a - b_pos)
    var lb = inv_q.rotate(cap_b - b_pos)
    var ld = lb - la
    var l_len2 = ld.length_squared()

    if l_len2 < Float32(1.0e-8):
        _sphere_local_aabb_contact(la, cap_radius, b_pos, b_rot, b_half, 0, m)
        return m^

    # Check if capsule lies parallel to a box face: clip [0, 1] to box tangential bounds for 2-point support
    var l_len = sqrt(l_len2)
    var lu = ld * (Float32(1.0) / l_len)
    for face_ax in range(3):
        var ax_comp = abs(lu.x) if face_ax == 0 else (abs(lu.y) if face_ax == 1 else abs(lu.z))
        var mid_p = (la + lb) * Float32(0.5)
        var mid_coord = mid_p.x if face_ax == 0 else (mid_p.y if face_ax == 1 else mid_p.z)
        var f_half = b_half.x if face_ax == 0 else (b_half.y if face_ax == 1 else b_half.z)
        if ax_comp < Float32(0.05) and abs(mid_coord) >= f_half - cap_radius and abs(mid_coord) <= f_half + cap_radius:
            # Clip [0, 1] against the other two slab intervals
            var t0 = Float32(0.0)
            var t1 = Float32(1.0)
            var valid = True
            for oa in range(3):
                if oa == face_ax:
                    continue
                var p0_c = la.x if oa == 0 else (la.y if oa == 1 else la.z)
                var d_c = ld.x if oa == 0 else (ld.y if oa == 1 else ld.z)
                var h_c = b_half.x if oa == 0 else (b_half.y if oa == 1 else b_half.z)
                if abs(d_c) < Float32(1.0e-6):
                    if abs(p0_c) > h_c:
                        valid = False
                        break
                else:
                    var ta = (-h_c - p0_c) / d_c
                    var tb = (h_c - p0_c) / d_c
                    if ta > tb:
                        var tmp = ta; ta = tb; tb = tmp
                    t0 = max(t0, ta)
                    t1 = min(t1, tb)
                    if t0 > t1:
                        valid = False
                        break
            if valid and (t1 - t0) * l_len > Float32(1.0e-3):
                _sphere_local_aabb_contact(la + ld * t0, cap_radius, b_pos, b_rot, b_half, 0, m)
                _sphere_local_aabb_contact(la + ld * t1, cap_radius, b_pos, b_rot, b_half, 1, m)
                if m.count > 0:
                    return m^

    # General capsule-box: evaluate exact candidate parameters on segment [la, lb]
    var best_t = Float32(0.0)
    var best_sd = _local_aabb_signed_dist(la, b_half)
    var d_end = _local_aabb_signed_dist(lb, b_half)
    if d_end < best_sd:
        best_sd = d_end
        best_t = Float32(1.0)

    # Slab boundary crossings + interior midpoint
    var t_cands = List[Float32](capacity=24)
    t_cands.append(Float32(0.5))
    for ax in range(3):
        var p0_c = la.x if ax == 0 else (la.y if ax == 1 else la.z)
        var d_c = ld.x if ax == 0 else (ld.y if ax == 1 else ld.z)
        var h_c = b_half.x if ax == 0 else (b_half.y if ax == 1 else b_half.z)
        if abs(d_c) > Float32(1.0e-6):
            var ta = (-h_c - p0_c) / d_c
            var tb = (h_c - p0_c) / d_c
            if ta > Float32(0.0) and ta < Float32(1.0):
                t_cands.append(ta)
            if tb > Float32(0.0) and tb < Float32(1.0):
                t_cands.append(tb)
            var tm = max(Float32(0.0), min(Float32(1.0), (ta + tb) * Float32(0.5)))
            t_cands.append(tm)

    # 12 box edges closest points
    for s1 in range(2):
        var v1 = -Float32(1.0) if s1 == 0 else Float32(1.0)
        for s2 in range(2):
            var v2 = -Float32(1.0) if s2 == 0 else Float32(1.0)
            var ex0 = Vec3(-b_half.x, v1 * b_half.y, v2 * b_half.z)
            var ex1 = Vec3(b_half.x, v1 * b_half.y, v2 * b_half.z)
            var cpx = closest_points_segments(la, lb, ex0, ex1)
            t_cands.append(max(Float32(0.0), min(Float32(1.0), (cpx[0] - la).dot(ld) / l_len2)))

            var ey0 = Vec3(v1 * b_half.x, -b_half.y, v2 * b_half.z)
            var ey1 = Vec3(v1 * b_half.x, b_half.y, v2 * b_half.z)
            var cpy = closest_points_segments(la, lb, ey0, ey1)
            t_cands.append(max(Float32(0.0), min(Float32(1.0), (cpy[0] - la).dot(ld) / l_len2)))

            var ez0 = Vec3(v1 * b_half.x, v2 * b_half.y, -b_half.z)
            var ez1 = Vec3(v1 * b_half.x, v2 * b_half.y, b_half.z)
            var cpz = closest_points_segments(la, lb, ez0, ez1)
            t_cands.append(max(Float32(0.0), min(Float32(1.0), (cpz[0] - la).dot(ld) / l_len2)))

    for i in range(len(t_cands)):
        var tc = t_cands[i]
        var sd = _local_aabb_signed_dist(la + ld * tc, b_half)
        if sd < best_sd:
            best_sd = sd
            best_t = tc

    _sphere_local_aabb_contact(la + ld * best_t, cap_radius, b_pos, b_rot, b_half, 0, m)
    return m^


# =========================================================================
# 3. Box - Box Narrowphase (15-Axis SAT + Topological Sutherland-Hodgman)
# =========================================================================

def get_box_axes(rot: Quat) -> Tuple[Vec3, Vec3, Vec3]:
    if rot.x == 0 and rot.y == 0 and rot.z == 0 and rot.w == 1:
        return (Vec3(1, 0, 0), Vec3(0, 1, 0), Vec3(0, 0, 1))
    var u0 = rot.rotate(Vec3(1, 0, 0)).normalized()
    var u1 = rot.rotate(Vec3(0, 1, 0)).normalized()
    var u2 = rot.rotate(Vec3(0, 0, 1)).normalized()
    return (u0, u1, u2)


@fieldwise_init
struct _TopoClipVert(Copyable, ImplicitlyCopyable, Movable):
    var p: Vec3
    var edge_in: UInt8
    var edge_out: UInt8


def _clip_poly_against_plane(poly: List[Vec3], plane_pt: Vec3, plane_n: Vec3) -> List[Vec3]:
    """Sutherland-Hodgman clip keeping points in half-space (p - plane_pt).dot(plane_n) <= 0."""
    var out = List[Vec3]()
    var n = len(poly)
    if n == 0:
        return out^
    for i in range(n):
        var a = poly[i]
        var b = poly[(i + 1) % n]
        var da = (a - plane_pt).dot(plane_n)
        var db = (b - plane_pt).dot(plane_n)
        if da <= 0.0:
            out.append(a)
            if db > 0.0:
                var t = da / (da - db)
                out.append(a + (b - a) * t)
        elif db <= 0.0:
            var t = da / (da - db)
            out.append(a + (b - a) * t)
    return out^


def _clip_poly_topo(
    poly: List[_TopoClipVert], plane_pt: Vec3, plane_n: Vec3, clip_edge_id: UInt8,
) -> List[_TopoClipVert]:
    """Topological Sutherland-Hodgman clip tracking incoming/outgoing feature edge IDs."""
    var out = List[_TopoClipVert]()
    var n = len(poly)
    if n == 0:
        return out^
    for i in range(n):
        var a = poly[i]
        var b = poly[(i + 1) % n]
        var da = (a.p - plane_pt).dot(plane_n)
        var db = (b.p - plane_pt).dot(plane_n)
        if da <= 0.0:
            out.append(a)
            if db > 0.0:
                var t = da / (da - db)
                out.append(_TopoClipVert(a.p + (b.p - a.p) * t, a.edge_out, clip_edge_id))
        elif db <= 0.0:
            var t = da / (da - db)
            out.append(_TopoClipVert(a.p + (b.p - a.p) * t, clip_edge_id, b.edge_in))
    return out^


def _box_face_quad(pos: Vec3, axes: Tuple[Vec3, Vec3, Vec3], half: Vec3, dir: Vec3) -> List[Vec3]:
    """Returns 4 vertices of the box face whose outward normal has maximum dot with `dir`."""
    var u0 = axes[0]; var u1 = axes[1]; var u2 = axes[2]
    var dots = [abs(u0.dot(dir)), abs(u1.dot(dir)), abs(u2.dot(dir))]
    var best_k = 0
    if dots[1] > dots[0]:
        best_k = 1
    if dots[2] > dots[best_k]:
        best_k = 2

    var n_ax: Vec3; var n_h: Float32
    var t0: Vec3; var h0: Float32
    var t1: Vec3; var h1: Float32
    if best_k == 0:
        var s = Float32(1.0) if u0.dot(dir) >= 0.0 else Float32(-1.0)
        n_ax = u0 * s; n_h = half.x
        t0 = u1; h0 = half.y
        t1 = u2; h1 = half.z
    elif best_k == 1:
        var s = Float32(1.0) if u1.dot(dir) >= 0.0 else Float32(-1.0)
        n_ax = u1 * s; n_h = half.y
        t0 = u0; h0 = half.x
        t1 = u2; h1 = half.z
    else:
        var s = Float32(1.0) if u2.dot(dir) >= 0.0 else Float32(-1.0)
        n_ax = u2 * s; n_h = half.z
        t0 = u0; h0 = half.x
        t1 = u1; h1 = half.y

    var c = pos + n_ax * n_h
    var quad = List[Vec3](capacity=4)
    quad.append(c + t0 * h0 + t1 * h1)
    quad.append(c - t0 * h0 + t1 * h1)
    quad.append(c - t0 * h0 - t1 * h1)
    quad.append(c + t0 * h0 - t1 * h1)
    return quad^


def _box_face_quad_topo(
    pos: Vec3, axes: Tuple[Vec3, Vec3, Vec3], half: Vec3, dir: Vec3,
) -> List[_TopoClipVert]:
    """Returns 4 vertices of the incident box face tagged with deterministic incident edge IDs."""
    var u0 = axes[0]; var u1 = axes[1]; var u2 = axes[2]
    var dots = [abs(u0.dot(dir)), abs(u1.dot(dir)), abs(u2.dot(dir))]
    var best_k = 0
    if dots[1] > dots[0]:
        best_k = 1
    if dots[2] > dots[best_k]:
        best_k = 2

    var n_ax: Vec3; var n_h: Float32
    var t0: Vec3; var h0: Float32
    var t1: Vec3; var h1: Float32
    var sign_bit: UInt8
    if best_k == 0:
        var pos_s = u0.dot(dir) >= 0.0
        var s = Float32(1.0) if pos_s else Float32(-1.0)
        sign_bit = UInt8(0) if pos_s else UInt8(1)
        n_ax = u0 * s; n_h = half.x
        t0 = u1; h0 = half.y
        t1 = u2; h1 = half.z
    elif best_k == 1:
        var pos_s = u1.dot(dir) >= 0.0
        var s = Float32(1.0) if pos_s else Float32(-1.0)
        sign_bit = UInt8(0) if pos_s else UInt8(1)
        n_ax = u1 * s; n_h = half.y
        t0 = u0; h0 = half.x
        t1 = u2; h1 = half.z
    else:
        var pos_s = u2.dot(dir) >= 0.0
        var s = Float32(1.0) if pos_s else Float32(-1.0)
        sign_bit = UInt8(0) if pos_s else UInt8(1)
        n_ax = u2 * s; n_h = half.z
        t0 = u0; h0 = half.x
        t1 = u1; h1 = half.y

    var base_e = UInt8((best_k * 2 + Int(sign_bit)) * 4 + 16)
    var c = pos + n_ax * n_h
    var quad = List[_TopoClipVert](capacity=4)
    quad.append(_TopoClipVert(c + t0 * h0 + t1 * h1, base_e + 3, base_e + 0))
    quad.append(_TopoClipVert(c - t0 * h0 + t1 * h1, base_e + 0, base_e + 1))
    quad.append(_TopoClipVert(c - t0 * h0 - t1 * h1, base_e + 1, base_e + 2))
    quad.append(_TopoClipVert(c + t0 * h0 - t1 * h1, base_e + 2, base_e + 3))
    return quad^


def _box_face_quad_topo_stack(
    pos: Vec3,
    axes: Tuple[Vec3, Vec3, Vec3],
    half: Vec3,
    dir: Vec3,
    mut dst: Array[_TopoClipVert, 16],
) -> Int:
    """Zero-alloc stack version writing the 4 vertices of the incident box face into `dst`."""
    var u0 = axes[0]; var u1 = axes[1]; var u2 = axes[2]
    var d0 = abs(u0.dot(dir))
    var d1 = abs(u1.dot(dir))
    var d2 = abs(u2.dot(dir))
    var best_k = 0
    var best_d = d0
    if d1 > best_d:
        best_k = 1
        best_d = d1
    if d2 > best_d:
        best_k = 2

    var n_ax: Vec3; var n_h: Float32
    var t0: Vec3; var h0: Float32
    var t1: Vec3; var h1: Float32
    var sign_bit: UInt8
    if best_k == 0:
        var pos_s = u0.dot(dir) >= 0.0
        var s = Float32(1.0) if pos_s else Float32(-1.0)
        sign_bit = UInt8(0) if pos_s else UInt8(1)
        n_ax = u0 * s; n_h = half.x
        t0 = u1; h0 = half.y
        t1 = u2; h1 = half.z
    elif best_k == 1:
        var pos_s = u1.dot(dir) >= 0.0
        var s = Float32(1.0) if pos_s else Float32(-1.0)
        sign_bit = UInt8(0) if pos_s else UInt8(1)
        n_ax = u1 * s; n_h = half.y
        t0 = u0; h0 = half.x
        t1 = u2; h1 = half.z
    else:
        var pos_s = u2.dot(dir) >= 0.0
        var s = Float32(1.0) if pos_s else Float32(-1.0)
        sign_bit = UInt8(0) if pos_s else UInt8(1)
        n_ax = u2 * s; n_h = half.z
        t0 = u0; h0 = half.x
        t1 = u1; h1 = half.y

    var base_e = UInt8((best_k * 2 + Int(sign_bit)) * 4 + 16)
    var c = pos + n_ax * n_h
    dst[0] = _TopoClipVert(c + t0 * h0 + t1 * h1, base_e + 3, base_e + 0)
    dst[1] = _TopoClipVert(c - t0 * h0 + t1 * h1, base_e + 0, base_e + 1)
    dst[2] = _TopoClipVert(c - t0 * h0 - t1 * h1, base_e + 1, base_e + 2)
    dst[3] = _TopoClipVert(c + t0 * h0 - t1 * h1, base_e + 2, base_e + 3)
    return 4


def collide_box_box(
    pos_a: Vec3,
    rot_a: Quat,
    half_a: Vec3,
    pos_b: Vec3,
    rot_b: Quat,
    half_b: Vec3,
    body_a: Int = 0,
    body_b: Int = 1,
) -> ContactManifold:
    """Zero-allocation 15-axis SAT + stack Sutherland-Hodgman topological face clipping."""
    return _collide_box_axes(
        pos_a, get_box_axes(rot_a), half_a, pos_b, get_box_axes(rot_b), half_b, body_a, body_b,
    )


def _collide_box_axes(
    pos_a: Vec3, a_axes: Tuple[Vec3, Vec3, Vec3], half_a: Vec3,
    pos_b: Vec3, b_axes: Tuple[Vec3, Vec3, Vec3], half_b: Vec3,
    body_a: Int, body_b: Int,
) -> ContactManifold:
    var m = ContactManifold(body_a, body_b)

    var u0 = a_axes[0]; var u1 = a_axes[1]; var u2 = a_axes[2]
    var v0 = b_axes[0]; var v1 = b_axes[1]; var v2 = b_axes[2]

    var dp = pos_b - pos_a

    var c00 = u0.dot(v0); var c01 = u0.dot(v1); var c02 = u0.dot(v2)
    var c10 = u1.dot(v0); var c11 = u1.dot(v1); var c12 = u1.dot(v2)
    var c20 = u2.dot(v0); var c21 = u2.dot(v1); var c22 = u2.dot(v2)

    var min_overlap = Float32(1.0e30)
    var best_normal = Vec3(0, 1, 0)
    var best_axis_idx = 0

    # 1. Test 3 face axes of Box A (0..2)
    var d_u0 = abs(dp.dot(u0))
    var r_u0 = half_a.x + (half_b.x * abs(c00) + half_b.y * abs(c01) + half_b.z * abs(c02))
    var o_u0 = r_u0 - d_u0
    if o_u0 <= 0.0: return m^
    if o_u0 < min_overlap:
        min_overlap = o_u0
        best_normal = u0 if dp.dot(u0) >= 0.0 else -u0
        best_axis_idx = 0

    var d_u1 = abs(dp.dot(u1))
    var r_u1 = half_a.y + (half_b.x * abs(c10) + half_b.y * abs(c11) + half_b.z * abs(c12))
    var o_u1 = r_u1 - d_u1
    if o_u1 <= 0.0: return m^
    if o_u1 < min_overlap:
        min_overlap = o_u1
        best_normal = u1 if dp.dot(u1) >= 0.0 else -u1
        best_axis_idx = 1

    var d_u2 = abs(dp.dot(u2))
    var r_u2 = half_a.z + (half_b.x * abs(c20) + half_b.y * abs(c21) + half_b.z * abs(c22))
    var o_u2 = r_u2 - d_u2
    if o_u2 <= 0.0: return m^
    if o_u2 < min_overlap:
        min_overlap = o_u2
        best_normal = u2 if dp.dot(u2) >= 0.0 else -u2
        best_axis_idx = 2

    # 2. Test 3 face axes of Box B (3..5)
    var d_v0 = abs(dp.dot(v0))
    var r_v0 = (half_a.x * abs(c00) + half_a.y * abs(c10) + half_a.z * abs(c20)) + half_b.x
    var o_v0 = r_v0 - d_v0
    if o_v0 <= 0.0: return m^
    if o_v0 < min_overlap:
        min_overlap = o_v0
        best_normal = v0 if dp.dot(v0) >= 0.0 else -v0
        best_axis_idx = 3

    var d_v1 = abs(dp.dot(v1))
    var r_v1 = (half_a.x * abs(c01) + half_a.y * abs(c11) + half_a.z * abs(c21)) + half_b.y
    var o_v1 = r_v1 - d_v1
    if o_v1 <= 0.0: return m^
    if o_v1 < min_overlap:
        min_overlap = o_v1
        best_normal = v1 if dp.dot(v1) >= 0.0 else -v1
        best_axis_idx = 4

    var d_v2 = abs(dp.dot(v2))
    var r_v2 = (half_a.x * abs(c02) + half_a.y * abs(c12) + half_a.z * abs(c22)) + half_b.z
    var o_v2 = r_v2 - d_v2
    if o_v2 <= 0.0: return m^
    if o_v2 < min_overlap:
        min_overlap = o_v2
        best_normal = v2 if dp.dot(v2) >= 0.0 else -v2
        best_axis_idx = 5

    # 3. Test 9 edge-edge cross axes u_i x v_j (6..14) using stack-only arrays
    var u_arr: Array[Vec3, 3] = [u0, u1, u2]
    var v_arr: Array[Vec3, 3] = [v0, v1, v2]
    var best_edge_i = 0
    var best_edge_j = 0
    for ei in range(3):
        for ej in range(3):
            var raw_axis = u_arr[ei].cross(v_arr[ej])
            var len2 = raw_axis.length_squared()
            if len2 <= Float32(1.0e-6):
                continue
            var axis = raw_axis * (Float32(1.0) / sqrt(len2))
            var d_e = abs(dp.dot(axis))
            var ra = half_a.x * abs(u0.dot(axis)) + half_a.y * abs(u1.dot(axis)) + half_a.z * abs(u2.dot(axis))
            var rb = half_b.x * abs(v0.dot(axis)) + half_b.y * abs(v1.dot(axis)) + half_b.z * abs(v2.dot(axis))
            var ov = (ra + rb) - d_e
            if ov <= Float32(0.0):
                return m^
            if ov < min_overlap * Float32(0.995):
                min_overlap = ov
                best_normal = axis if dp.dot(axis) >= 0.0 else -axis
                best_axis_idx = 6 + ei * 3 + ej
                best_edge_i = ei
                best_edge_j = ej

    # 4. Generate contact manifold with deterministic topological feature IDs (zero heap alloc)
    if best_axis_idx < 6:
        var ref_is_a = best_axis_idx < 3
        var ref_pos = pos_a if ref_is_a else pos_b
        var ref_axes = a_axes if ref_is_a else b_axes
        var ref_half = half_a if ref_is_a else half_b
        var ref_n = best_normal if ref_is_a else -best_normal

        var inc_pos = pos_b if ref_is_a else pos_a
        var inc_axes = b_axes if ref_is_a else a_axes
        var inc_half = half_b if ref_is_a else half_a

        var local_idx = best_axis_idx if ref_is_a else (best_axis_idx - 3)
        var ref_axis_vec = ref_axes[0] if local_idx == 0 else (ref_axes[1] if local_idx == 1 else ref_axes[2])
        var ref_sign_id = 0 if ref_n.dot(ref_axis_vec) >= 0.0 else 1
        var ref_face_id = UInt32((0 if ref_is_a else 6) + local_idx * 2 + ref_sign_id + 1)

        var ref_face_h = ref_half.x if local_idx == 0 else (ref_half.y if local_idx == 1 else ref_half.z)
        var ref_face_c = ref_pos + ref_n * ref_face_h

        var t0 = ref_axes[1] if local_idx == 0 else ref_axes[0]
        var h0 = ref_half.y if local_idx == 0 else ref_half.x
        var t1 = ref_axes[2] if local_idx != 2 else ref_axes[1]
        var h1 = ref_half.z if local_idx != 2 else ref_half.y

        var clip0 = Array[_TopoClipVert, 16](fill=_TopoClipVert(Vec3(), 0, 0))
        var clip1 = Array[_TopoClipVert, 16](fill=_TopoClipVert(Vec3(), 0, 0))
        var pn = _box_face_quad_topo_stack(inc_pos, inc_axes, inc_half, -ref_n, clip0)
        pn = _clip_poly_topo_stack(clip0, pn, ref_face_c + t0 * h0, t0, UInt8(1), clip1)
        pn = _clip_poly_topo_stack(clip1, pn, ref_face_c - t0 * h0, -t0, UInt8(2), clip0)
        pn = _clip_poly_topo_stack(clip0, pn, ref_face_c + t1 * h1, t1, UInt8(3), clip1)
        pn = _clip_poly_topo_stack(clip1, pn, ref_face_c - t1 * h1, -t1, UInt8(4), clip0)

        var cands = Array[ContactPoint, 16](fill=ContactPoint())
        var n_cands = 0
        for k in range(pn):
            var cv = clip0[k]
            var pen = -(cv.p - ref_face_c).dot(ref_n)
            if pen > Float32(-1.0e-4) and n_cands < 16:
                var depth = max(Float32(0.0), pen)
                var contact_pt = cv.p + ref_n * (depth * Float32(0.5))
                var feat_id = (ref_face_id << 16) | (UInt32(cv.edge_in) << 8) | UInt32(cv.edge_out)
                cands[n_cands] = ContactPoint(contact_pt, best_normal, depth, feat_id)
                n_cands += 1

        _reduce_manifold_candidates_stack(m, cands, n_cands)

        if m.count == 0:
            var sa_off = (
                u0 * (half_a.x if u0.dot(best_normal) >= 0.0 else -half_a.x)
                + u1 * (half_a.y if u1.dot(best_normal) >= 0.0 else -half_a.y)
                + u2 * (half_a.z if u2.dot(best_normal) >= 0.0 else -half_a.z)
            )
            var c_pt = pos_a + sa_off - best_normal * (min_overlap * Float32(0.5))
            m.add_point(c_pt, best_normal, min_overlap, ref_face_id << 16)
    else:
        var ha_arr: Array[Float32, 3] = [half_a.x, half_a.y, half_a.z]
        var hb_arr: Array[Float32, 3] = [half_b.x, half_b.y, half_b.z]
        var pa_mid = pos_a
        for k in range(3):
            if k != best_edge_i:
                var s = ha_arr[k] if u_arr[k].dot(best_normal) >= 0.0 else -ha_arr[k]
                pa_mid = pa_mid + u_arr[k] * s
        var pb_mid = pos_b
        for k in range(3):
            if k != best_edge_j:
                var s = hb_arr[k] if v_arr[k].dot(-best_normal) >= 0.0 else -hb_arr[k]
                pb_mid = pb_mid + v_arr[k] * s
        var ea_dir = u_arr[best_edge_i] * ha_arr[best_edge_i]
        var eb_dir = v_arr[best_edge_j] * hb_arr[best_edge_j]
        var cps = closest_points_segments(pa_mid - ea_dir, pa_mid + ea_dir, pb_mid - eb_dir, pb_mid + eb_dir)
        var edge_feat = (UInt32(13 + best_axis_idx - 6) << 16) | (UInt32(best_edge_i + 1) << 8) | UInt32(best_edge_j + 1)
        m.add_point((cps[0] + cps[1]) * Float32(0.5), best_normal, min_overlap, edge_feat)

    return m^


# =========================================================================
# 4. Convex Hull Narrowphase (GJK + EPA + Clipped 4-Point Manifold)
# =========================================================================

struct _QhFace(Copyable, Movable):
    var i0: Int
    var i1: Int
    var i2: Int
    var n: Vec3
    var offset: Float32
    var alive: Bool
    var furthest_pt: Int
    var furthest_dist: Float32
    var outside: List[Int]

    def __init__(out self, i0: Int, i1: Int, i2: Int, n: Vec3, offset: Float32):
        self.i0 = i0
        self.i1 = i1
        self.i2 = i2
        self.n = n
        self.offset = offset
        self.alive = True
        self.furthest_pt = -1
        self.furthest_dist = Float32(-1.0)
        self.outside = List[Int]()

    def assign_point(mut self, pt_idx: Int, dist: Float32):
        self.outside.append(pt_idx)
        if dist > self.furthest_dist:
            self.furthest_dist = dist
            self.furthest_pt = pt_idx


def _make_qh_face(pts: List[Vec3], i0: Int, i1: Int, i2: Int, interior: Vec3) -> _QhFace:
    var a = pts[i0]
    var b = pts[i1]
    var c = pts[i2]
    var raw_n = (b - a).cross(c - a)
    var l2 = raw_n.length_squared()
    var n = raw_n * (Float32(1.0) / sqrt(l2)) if l2 > Float32(1.0e-16) else Vec3(0, 1, 0)
    var b_idx = i1
    var c_idx = i2
    if n.dot(a - interior) < Float32(0.0):
        n = -n
        b_idx = i2
        c_idx = i1
    return _QhFace(i0, b_idx, c_idx, n, n.dot(a))


def _quickhull_core(pts: List[Vec3], weld_eps: Float32) -> Tuple[List[Vec3], List[Int32]]:
    """Builds outward-oriented 3D convex hull `(hull_vertices, tri_indices)` from welded points."""
    var n_pts = len(pts)
    var out_v = List[Vec3]()
    var out_idx = List[Int32]()
    if n_pts == 0:
        return (out_v^, out_idx^)
    if n_pts < 4:
        for i in range(n_pts):
            out_v.append(pts[i])
        return (out_v^, out_idx^)

    # Find bounding box diagonal & 6 axis extrema for stable initial simplex
    var min_idx = [0, 0, 0]
    var max_idx = [0, 0, 0]
    var lo = pts[0]
    var hi = pts[0]
    for i in range(1, n_pts):
        var p = pts[i]
        if p.x < lo.x: lo.x = p.x; min_idx[0] = i
        if p.x > hi.x: hi.x = p.x; max_idx[0] = i
        if p.y < lo.y: lo.y = p.y; min_idx[1] = i
        if p.y > hi.y: hi.y = p.y; max_idx[1] = i
        if p.z < lo.z: lo.z = p.z; min_idx[2] = i
        if p.z > hi.z: hi.z = p.z; max_idx[2] = i

    var diag = (hi - lo).length()
    var eps = max(weld_eps, diag * Float32(1.0e-5))

    var extrema = [min_idx[0], max_idx[0], min_idx[1], max_idx[1], min_idx[2], max_idx[2]]
    var i0 = extrema[0]
    var i1 = extrema[1]
    var best_seg2 = Float32(-1.0)
    for a_i in range(6):
        for b_i in range(a_i + 1, 6):
            var d2 = (pts[extrema[b_i]] - pts[extrema[a_i]]).length_squared()
            if d2 > best_seg2:
                best_seg2 = d2
                i0 = extrema[a_i]
                i1 = extrema[b_i]
    if best_seg2 <= eps * eps:
        out_v.append(pts[0])
        return (out_v^, out_idx^)

    # Third vertex maximizing distance to line (i0, i1)
    var line_d = (pts[i1] - pts[i0]).normalized()
    var i2 = -1
    var best_line_d2 = Float32(0.0)
    for i in range(n_pts):
        if i == i0 or i == i1:
            continue
        var d2 = (pts[i] - pts[i0]).cross(line_d).length_squared()
        if d2 > best_line_d2:
            best_line_d2 = d2
            i2 = i
    if i2 < 0 or best_line_d2 <= eps * eps:
        out_v.append(pts[i0])
        out_v.append(pts[i1])
        return (out_v^, out_idx^)

    # Fourth vertex maximizing distance to plane (i0, i1, i2)
    var plane_n = (pts[i1] - pts[i0]).cross(pts[i2] - pts[i0]).normalized()
    var i3 = -1
    var best_plane_d = Float32(0.0)
    for i in range(n_pts):
        if i == i0 or i == i1 or i == i2:
            continue
        var dp = abs((pts[i] - pts[i0]).dot(plane_n))
        if dp > best_plane_d:
            best_plane_d = dp
            i3 = i
    if i3 < 0 or best_plane_d <= eps:
        # Coplanar point cloud: return unique boundary vertices without 3D volume
        for i in range(n_pts):
            out_v.append(pts[i])
        return (out_v^, out_idx^)

    var interior = (pts[i0] + pts[i1] + pts[i2] + pts[i3]) * Float32(0.25)
    var faces = List[_QhFace]()
    faces.append(_make_qh_face(pts, i0, i1, i2, interior))
    faces.append(_make_qh_face(pts, i0, i2, i3, interior))
    faces.append(_make_qh_face(pts, i0, i3, i1, interior))
    faces.append(_make_qh_face(pts, i1, i3, i2, interior))

    var on_hull = List[Bool](length=n_pts, fill=False)
    on_hull[i0] = True
    on_hull[i1] = True
    on_hull[i2] = True
    on_hull[i3] = True

    for p_i in range(n_pts):
        if on_hull[p_i]:
            continue
        var best_f = -1
        var max_sd = eps
        for f_i in range(4):
            var sd = faces[f_i].n.dot(pts[p_i]) - faces[f_i].offset
            if sd > max_sd:
                max_sd = sd
                best_f = f_i
        if best_f >= 0:
            faces[best_f].assign_point(p_i, max_sd)

    # Horizon-ridge expansion loop
    var horizon_a = List[Int]()
    var horizon_b = List[Int]()
    var orphans = List[Int]()
    var max_iters = n_pts * 2 + 8
    for _ in range(max_iters):
        var best_f = -1
        var best_d = eps
        for f_i in range(len(faces)):
            if faces[f_i].alive and faces[f_i].furthest_pt >= 0 and faces[f_i].furthest_dist > best_d:
                best_d = faces[f_i].furthest_dist
                best_f = f_i
        if best_f < 0:
            break

        var eye_idx = faces[best_f].furthest_pt
        if on_hull[eye_idx]:
            faces[best_f].furthest_pt = -1
            faces[best_f].furthest_dist = Float32(-1.0)
            continue
        on_hull[eye_idx] = True
        var eye = pts[eye_idx]

        # Collect visible conflict faces and horizon ridge edges
        horizon_a.clear()
        horizon_b.clear()
        orphans.clear()
        var vis_eps = max(Float32(1.0e-6), eps * Float32(0.05))

        for f_i in range(len(faces)):
            if not faces[f_i].alive:
                continue
            var sd = faces[f_i].n.dot(eye) - faces[f_i].offset
            if f_i == best_f or sd > vis_eps:
                faces[f_i].alive = False
                for oi in range(len(faces[f_i].outside)):
                    var op = faces[f_i].outside[oi]
                    if not on_hull[op]:
                        orphans.append(op)
                var fe: Array[Tuple[Int, Int], 3] = [
                    (faces[f_i].i0, faces[f_i].i1),
                    (faces[f_i].i1, faces[f_i].i2),
                    (faces[f_i].i2, faces[f_i].i0),
                ]
                for ei in range(3):
                    var ea = fe[ei][0]
                    var eb = fe[ei][1]
                    var cancel = -1
                    for hk in range(len(horizon_a)):
                        if horizon_a[hk] == eb and horizon_b[hk] == ea:
                            cancel = hk
                            break
                    if cancel >= 0:
                        horizon_a[cancel] = -1
                        horizon_b[cancel] = -1
                    else:
                        horizon_a.append(ea)
                        horizon_b.append(eb)

        var new_face_start = len(faces)
        for hk in range(len(horizon_a)):
            if horizon_a[hk] >= 0:
                faces.append(_make_qh_face(pts, horizon_a[hk], horizon_b[hk], eye_idx, interior))
        var new_face_end = len(faces)
        if new_face_end == new_face_start:
            break

        # Partition orphan points across newly constructed cone faces
        for oi in range(len(orphans)):
            var op = orphans[oi]
            if on_hull[op]:
                continue
            var target_f = -1
            var max_sd = eps
            for nf in range(new_face_start, new_face_end):
                var sd = faces[nf].n.dot(pts[op]) - faces[nf].offset
                if sd > max_sd:
                    max_sd = sd
                    target_f = nf
            if target_f >= 0:
                faces[target_f].assign_point(op, max_sd)

    # Remap alive face vertex indices into compact hull vertex array
    var remap = List[Int](length=n_pts, fill=-1)
    for f_i in range(len(faces)):
        if not faces[f_i].alive:
            continue
        var tri_v: Array[Int, 3] = [faces[f_i].i0, faces[f_i].i1, faces[f_i].i2]
        for k in range(3):
            var orig = tri_v[k]
            if remap[orig] < 0:
                remap[orig] = len(out_v)
                out_v.append(pts[orig])
        var r0 = remap[faces[f_i].i0]
        var r1 = remap[faces[f_i].i1]
        var r2 = remap[faces[f_i].i2]
        if r0 != r1 and r1 != r2 and r2 != r0:
            out_idx.append(Int32(r0))
            out_idx.append(Int32(r1))
            out_idx.append(Int32(r2))

    return (out_v^, out_idx^)


@fieldwise_init
struct HullFace(Copyable, ImplicitlyCopyable, Movable):
    """Persistent merged convex polygonal face on a `ConvexHull`."""
    var normal: Vec3
    var offset: Float32      # plane equation: normal . x = offset
    var vert_start: Int      # start index into ConvexHull.face_verts
    var vert_count: Int      # number of CCW boundary vertices (>= 3)
    var face_id: UInt32      # stable topological face identifier


@fieldwise_init
struct HullHalfEdge(Copyable, ImplicitlyCopyable, Movable):
    """Persistent half-edge topology record on a `ConvexHull`."""
    var origin: Int          # vertex index at start of half-edge
    var dest: Int            # vertex index at end of half-edge
    var face: Int            # owning HullFace index
    var next: Int            # next half-edge around owning face
    var twin: Int            # opposite half-edge on adjacent face (-1 if unmatched)
    var edge_id: UInt32      # stable topological edge identifier


struct ConvexHull(Copyable, Movable):
    """Convex polyhedron defined by vertex cloud, outward CCW triangle faces, and
    pre-baked persistent polygonal face / half-edge adjacency topology."""
    var vertices: List[Vec3]
    var indices: List[Int32]
    var faces: List[HullFace]
    var face_verts: List[Int]
    var half_edges: List[HullHalfEdge]
    var vert_adj_start: List[Int]
    var vert_adj_count: List[Int]
    var vert_neighbors: List[Int]
    var has_topology: Bool

    def __init__(out self):
        self.vertices = List[Vec3]()
        self.indices = List[Int32]()
        self.faces = List[HullFace]()
        self.face_verts = List[Int]()
        self.half_edges = List[HullHalfEdge]()
        self.vert_adj_start = List[Int]()
        self.vert_adj_count = List[Int]()
        self.vert_neighbors = List[Int]()
        self.has_topology = False

    def __init__(out self, vertices: List[Vec3]):
        self.vertices = vertices.copy()
        self.indices = List[Int32]()
        self.faces = List[HullFace]()
        self.face_verts = List[Int]()
        self.half_edges = List[HullHalfEdge]()
        self.vert_adj_start = List[Int]()
        self.vert_adj_count = List[Int]()
        self.vert_neighbors = List[Int]()
        self.has_topology = False

    def __init__(out self, vertices: List[Vec3], indices: List[Int32]):
        self.vertices = vertices.copy()
        self.indices = indices.copy()
        self.faces = List[HullFace]()
        self.face_verts = List[Int]()
        self.half_edges = List[HullHalfEdge]()
        self.vert_adj_start = List[Int]()
        self.vert_adj_count = List[Int]()
        self.vert_neighbors = List[Int]()
        self.has_topology = False
        if len(self.vertices) >= 4 and len(self.indices) >= 12:
            self.build_topology()

    def build_topology(mut self):
        """Merges coplanar Quickhull triangles into convex polygonal `HullFace`s with
        persistent `HullHalfEdge` adjacency and CSR vertex-neighbor lists for O(1)-amortized
        hill-climbing `support_hill_climb`."""
        self.faces.clear()
        self.face_verts.clear()
        self.half_edges.clear()
        self.vert_adj_start.clear()
        self.vert_adj_count.clear()
        self.vert_neighbors.clear()
        self.has_topology = False

        var nv = len(self.vertices)
        var n_tris = len(self.indices) // 3
        if nv < 4 or n_tris < 4:
            return

        # Compute centroid for consistent outward normal orientation
        var center = Vec3()
        for i in range(nv):
            center = center + self.vertices[i]
        center = center * (Float32(1.0) / Float32(nv))

        # Gather valid triangle normals & offsets
        var tri_n = List[Vec3](capacity=n_tris)
        var tri_d = List[Float32](capacity=n_tris)
        var tri_valid = List[Bool](length=n_tris, fill=False)
        for t in range(n_tris):
            var i0 = Int(self.indices[t * 3])
            var i1 = Int(self.indices[t * 3 + 1])
            var i2 = Int(self.indices[t * 3 + 2])
            if i0 < 0 or i0 >= nv or i1 < 0 or i1 >= nv or i2 < 0 or i2 >= nv:
                tri_n.append(Vec3(0, 1, 0))
                tri_d.append(0.0)
                continue
            var n = (self.vertices[i1] - self.vertices[i0]).cross(self.vertices[i2] - self.vertices[i0])
            var l2 = n.length_squared()
            if l2 <= Float32(1.0e-12):
                tri_n.append(Vec3(0, 1, 0))
                tri_d.append(0.0)
                continue
            n = n * (Float32(1.0) / sqrt(l2))
            if n.dot(self.vertices[i0] - center) < Float32(0.0):
                n = -n
            tri_n.append(n)
            tri_d.append(n.dot(self.vertices[i0]))
            tri_valid[t] = True

        # Group coplanar triangles into merged polygonal faces
        var tri_group = List[Int](length=n_tris, fill=-1)
        var n_groups = 0
        for t in range(n_tris):
            if not tri_valid[t] or tri_group[t] >= 0:
                continue
            var gid = n_groups
            n_groups += 1
            tri_group[t] = gid
            var gn = tri_n[t]
            var gd = tri_d[t]
            for u in range(t + 1, n_tris):
                if not tri_valid[u] or tri_group[u] >= 0:
                    continue
                if gn.dot(tri_n[u]) > Float32(0.999) and abs(gd - tri_d[u]) < Float32(1.0e-3):
                    tri_group[u] = gid

        var raw_ids = List[Int]()
        var us = List[Float32]()
        var vs = List[Float32]()
        var ord_idx = List[Int]()
        var lower = List[Int]()
        var upper = List[Int]()
        var loop = List[Int]()

        # For each coplanar group, project vertices onto face plane & order CCW convex hull
        for gid in range(n_groups):
            var gn = Vec3(0, 1, 0)
            var gd = Float32(0.0)
            raw_ids.clear()
            for t in range(n_tris):
                if tri_group[t] != gid:
                    continue
                if len(raw_ids) == 0:
                    gn = tri_n[t]
                    gd = tri_d[t]
                for c in range(3):
                    var vi = Int(self.indices[t * 3 + c])
                    var seen = False
                    for k in range(len(raw_ids)):
                        if raw_ids[k] == vi:
                            seen = True
                            break
                    if not seen:
                        raw_ids.append(vi)
            if len(raw_ids) < 3:
                continue

            # Sort raw_ids into CCW convex polygon around gn using 2D monotone chain
            var basis = _plane_basis(gn)
            var u_ax = basis[0]
            var v_ax = basis[1]
            var ref_o = self.vertices[raw_ids[0]]
            var count = len(raw_ids)
            us.clear()
            vs.clear()
            ord_idx.clear()
            for k in range(count):
                var d = self.vertices[raw_ids[k]] - ref_o
                us.append(d.dot(u_ax))
                vs.append(d.dot(v_ax))
                ord_idx.append(k)
            for i in range(1, count):
                var key = ord_idx[i]
                var j = i - 1
                while j >= 0 and (
                    us[ord_idx[j]] > us[key]
                    or (us[ord_idx[j]] == us[key] and vs[ord_idx[j]] > vs[key])
                ):
                    ord_idx[j + 1] = ord_idx[j]
                    j -= 1
                ord_idx[j + 1] = key

            lower.clear()
            for k in range(count):
                var idx = ord_idx[k]
                while len(lower) >= 2:
                    var a = lower[len(lower) - 2]
                    var b = lower[len(lower) - 1]
                    var cross2 = (us[b] - us[a]) * (vs[idx] - vs[a]) - (vs[b] - vs[a]) * (us[idx] - us[a])
                    if cross2 <= Float32(1.0e-7):
                        _ = lower.pop()
                    else:
                        break
                lower.append(idx)
            upper.clear()
            for rev in range(count - 1, -1, -1):
                var idx = ord_idx[rev]
                while len(upper) >= 2:
                    var a = upper[len(upper) - 2]
                    var b = upper[len(upper) - 1]
                    var cross2 = (us[b] - us[a]) * (vs[idx] - vs[a]) - (vs[b] - vs[a]) * (us[idx] - us[a])
                    if cross2 <= Float32(1.0e-7):
                        _ = upper.pop()
                    else:
                        break
                upper.append(idx)

            loop.clear()
            for k in range(len(lower) - 1):
                loop.append(raw_ids[lower[k]])
            for k in range(len(upper) - 1):
                loop.append(raw_ids[upper[k]])
            if len(loop) < 3:
                continue

            # Ensure loop winding matches outward gn
            var e0 = self.vertices[loop[1]] - self.vertices[loop[0]]
            var e1 = self.vertices[loop[2]] - self.vertices[loop[0]]
            if e0.cross(e1).dot(gn) < Float32(0.0):
                var n_l = len(loop)
                for k in range(n_l // 2):
                    var tmp = loop[k]
                    loop[k] = loop[n_l - 1 - k]
                    loop[n_l - 1 - k] = tmp

            var f_idx = len(self.faces)
            var v_start = len(self.face_verts)
            var v_cnt = len(loop)
            for k in range(v_cnt):
                self.face_verts.append(loop[k])
            self.faces.append(HullFace(gn, gd, v_start, v_cnt, UInt32(f_idx + 1)))

            var he_base = len(self.half_edges)
            for k in range(v_cnt):
                var orig = loop[k]
                var dst = loop[(k + 1) % v_cnt]
                var nxt = he_base + ((k + 1) % v_cnt)
                self.half_edges.append(HullHalfEdge(orig, dst, f_idx, nxt, -1, UInt32(he_base + k + 1)))

        # Link half-edge twins
        var n_he = len(self.half_edges)
        for i in range(n_he):
            if self.half_edges[i].twin >= 0:
                continue
            var oi = self.half_edges[i].origin
            var di = self.half_edges[i].dest
            for j in range(i + 1, n_he):
                if self.half_edges[j].origin == di and self.half_edges[j].dest == oi:
                    self.half_edges[i].twin = j
                    self.half_edges[j].twin = i
                    var shared_eid = self.half_edges[i].edge_id
                    self.half_edges[j].edge_id = shared_eid
                    break

        # Build CSR vertex-neighbor adjacency for O(1)-amortized hill-climbing support
        var adj_lists = List[List[Int]](capacity=nv)
        for _ in range(nv):
            adj_lists.append(List[Int]())
        for i in range(n_he):
            var a = self.half_edges[i].origin
            var b = self.half_edges[i].dest
            var dup_a = False
            for k in range(len(adj_lists[a])):
                if adj_lists[a][k] == b:
                    dup_a = True
                    break
            if not dup_a:
                adj_lists[a].append(b)
            var dup_b = False
            for k in range(len(adj_lists[b])):
                if adj_lists[b][k] == a:
                    dup_b = True
                    break
            if not dup_b:
                adj_lists[b].append(a)
        for v in range(nv):
            self.vert_adj_start.append(len(self.vert_neighbors))
            self.vert_adj_count.append(len(adj_lists[v]))
            for k in range(len(adj_lists[v])):
                self.vert_neighbors.append(adj_lists[v][k])

        self.has_topology = len(self.faces) >= 4

    def support_hill_climb(self, dir: Vec3, pos: Vec3, rot: Quat, mut hint_vert: Int) -> Vec3:
        """O(1)-amortized hill-climbing support vertex query over persistent hull vertex adjacency."""
        var nv = len(self.vertices)
        if nv == 0:
            return pos
        var inv_rot = rot.conjugate()
        var local_dir = inv_rot.rotate(dir)
        if not self.has_topology or nv <= 16:
            var best_i = 0
            var best_dot = self.vertices[0].dot(local_dir)
            for i in range(1, nv):
                var d = self.vertices[i].dot(local_dir)
                if d > best_dot:
                    best_dot = d
                    best_i = i
            hint_vert = best_i
            return pos + rot.rotate(self.vertices[best_i])
        var cur = hint_vert if (hint_vert >= 0 and hint_vert < nv) else 0
        var cur_dot = self.vertices[cur].dot(local_dir)
        for _ in range(nv):
            var start = self.vert_adj_start[cur]
            var cnt = self.vert_adj_count[cur]
            var next_v = cur
            var next_dot = cur_dot
            for k in range(cnt):
                var nb = self.vert_neighbors[start + k]
                var d = self.vertices[nb].dot(local_dir)
                if d > next_dot + Float32(1.0e-6):
                    next_dot = d
                    next_v = nb
            if next_v == cur:
                break
            cur = next_v
            cur_dot = next_dot
        hint_vert = cur
        return pos + rot.rotate(self.vertices[cur])

    def support(self, dir: Vec3, pos: Vec3, rot: Quat) -> Vec3:
        """Finds supporting vertex in direction dir (world space)."""
        if self.has_topology and len(self.vertices) > 16:
            var hint = 0
            return self.support_hill_climb(dir, pos, rot, hint)
        var inv_rot = rot.conjugate()
        var local_dir = inv_rot.rotate(dir)
        var best_dot = Float32(-1.0e30)
        var best_v = Vec3()
        for i in range(len(self.vertices)):
            var d = self.vertices[i].dot(local_dir)
            if d > best_dot:
                best_dot = d
                best_v = self.vertices[i]
        return pos + rot.rotate(best_v)

    def best_face_in_dir(self, local_dir: Vec3) -> Int:
        """Returns index of the merged `HullFace` whose outward normal best aligns with `local_dir`."""
        var best_idx = -1
        var best_dot = Float32(-1.0e30)
        for i in range(len(self.faces)):
            var d = self.faces[i].normal.dot(local_dir)
            if d > best_dot:
                best_dot = d
                best_idx = i
        return best_idx

    def face_polygon_world(self, face_idx: Int, pos: Vec3, rot: Quat) -> List[Vec3]:
        """Returns the world-space CCW vertex polygon for persistent face `face_idx`."""
        var out = List[Vec3]()
        if face_idx < 0 or face_idx >= len(self.faces):
            return out^
        var f = self.faces[face_idx]
        for k in range(f.vert_count):
            var vi = self.face_verts[f.vert_start + k]
            out.append(pos + rot.rotate(self.vertices[vi]))
        return out^

    @staticmethod
    def build_quickhull(
        points: List[Vec3],
        max_verts: Int = 64,
        weld_eps: Float32 = 1.0e-4,
    ) -> ConvexHull:
        """3D Quickhull with spatial vertex welding, horizon-ridge face expansion,
        and deterministic farthest-point vertex capping (`<= max_verts`)."""
        var welded = List[Vec3]()
        var eps2 = max(Float32(0.0), weld_eps) * max(Float32(0.0), weld_eps)
        for i in range(len(points)):
            var p = points[i]
            var dup = False
            for j in range(len(welded)):
                if (p - welded[j]).length_squared() <= eps2:
                    dup = True
                    break
            if not dup:
                welded.append(p)

        var qh = _quickhull_core(welded, max(Float32(1.0e-6), weld_eps))
        var hull_v = qh[0].copy()
        var hull_i = qh[1].copy()

        var cap = max(4, max_verts)
        if len(hull_v) > cap:
            # Farthest-point sampling seeded with 6-axis extrema to preserve bounding volume
            var m_count = len(hull_v)
            var picked = List[Bool](length=m_count, fill=False)
            var capped = List[Vec3](capacity=cap)
            var min_d2 = List[Float32](length=m_count, fill=Float32(1.0e30))

            # Seed 0: minimum X (deterministic)
            var seed0 = 0
            for i in range(1, m_count):
                if hull_v[i].x < hull_v[seed0].x:
                    seed0 = i
            picked[seed0] = True
            capped.append(hull_v[seed0])
            for i in range(m_count):
                min_d2[i] = (hull_v[i] - hull_v[seed0]).length_squared()

            # Add remaining 5 axis extrema first (if distinct and cap permits)
            var axes = [
                Vec3(1, 0, 0), Vec3(0, -1, 0), Vec3(0, 1, 0), Vec3(0, 0, -1), Vec3(0, 0, 1),
            ]
            for ax_i in range(5):
                if len(capped) >= cap:
                    break
                var best_ext = -1
                var best_proj = Float32(-1.0e30)
                for i in range(m_count):
                    var proj = hull_v[i].dot(axes[ax_i])
                    if proj > best_proj:
                        best_proj = proj
                        best_ext = i
                if best_ext >= 0 and not picked[best_ext]:
                    picked[best_ext] = True
                    var chosen = hull_v[best_ext]
                    capped.append(chosen)
                    for i in range(m_count):
                        var d2 = (hull_v[i] - chosen).length_squared()
                        if d2 < min_d2[i]:
                            min_d2[i] = d2

            while len(capped) < cap:
                var best_k = -1
                var best_dist2 = Float32(-1.0)
                for i in range(m_count):
                    if not picked[i] and min_d2[i] > best_dist2:
                        best_dist2 = min_d2[i]
                        best_k = i
                if best_k < 0:
                    break
                picked[best_k] = True
                var chosen = hull_v[best_k]
                capped.append(chosen)
                for i in range(m_count):
                    var d2 = (hull_v[i] - chosen).length_squared()
                    if d2 < min_d2[i]:
                        min_d2[i] = d2

            var qh_capped = _quickhull_core(capped, max(Float32(1.0e-6), weld_eps))
            return ConvexHull(qh_capped[0], qh_capped[1])

        return ConvexHull(hull_v, hull_i)

    def compute_polyhedral_mass_properties(
        self, density: Float32,
    ) -> Tuple[Float32, Vec3, Sym3]:
        """Computes exact `(mass, center_of_mass, inertia_tensor_about_com)` for uniform `density`
        via Mirtich/Eberly signed-tetrahedron integration."""
        var rho = max(Float32(1.0e-6), density)
        if len(self.vertices) < 4:
            return (Float32(0.0), Vec3(), Sym3())

        var verts: List[Vec3]
        var tris: List[Int32]
        if len(self.indices) >= 12:
            verts = self.vertices.copy()
            tris = self.indices.copy()
        else:
            var built = ConvexHull.build_quickhull(
                self.vertices, max_verts=max(64, len(self.vertices)), weld_eps=Float32(1.0e-5)
            )
            verts = built.vertices.copy()
            tris = built.indices.copy()

        var n_tris = len(tris) // 3
        if n_tris < 4 or len(verts) < 4:
            return (Float32(0.0), Vec3(), Sym3())

        var n_verts = len(verts)
        for t in range(n_tris):
            var i0 = Int(tris[t * 3 + 0])
            var i1 = Int(tris[t * 3 + 1])
            var i2 = Int(tris[t * 3 + 2])
            if i0 < 0 or i0 >= n_verts or i1 < 0 or i1 >= n_verts or i2 < 0 or i2 >= n_verts:
                return (Float32(0.0), Vec3(), Sym3())

        # Reference centroid to avoid floating-point cancellation far from origin
        var p_ref = Vec3()
        for i in range(len(verts)):
            p_ref = p_ref + verts[i]
        p_ref = p_ref * (Float32(1.0) / Float32(len(verts)))

        # Pass 1: exact signed volume and Center of Mass
        var det_sum = Float32(0.0)
        var com_accum = Vec3()
        for t in range(n_tris):
            var a = verts[Int(tris[t * 3 + 0])] - p_ref
            var b = verts[Int(tris[t * 3 + 1])] - p_ref
            var c = verts[Int(tris[t * 3 + 2])] - p_ref
            var det = a.dot(b.cross(c))
            det_sum += det
            com_accum = com_accum + (a + b + c) * det

        var vol = det_sum * Float32(1.0 / 6.0)
        if vol <= Float32(1.0e-12):
            if vol < Float32(-1.0e-12):
                vol = -vol
                det_sum = -det_sum
                com_accum = -com_accum
            else:
                return (Float32(0.0), p_ref, Sym3())

        var com = p_ref + com_accum * (Float32(1.0) / (Float32(4.0) * det_sum))
        var mass = rho * vol

        # Pass 2: exact canonical tetrahedron second-moment covariance matrix about CoM
        var cxx = Float32(0.0)
        var cyy = Float32(0.0)
        var czz = Float32(0.0)
        var cxy = Float32(0.0)
        var cxz = Float32(0.0)
        var cyz = Float32(0.0)

        var sign_fix = Float32(1.0) if (
            (verts[Int(tris[0])] - com).dot(
                (verts[Int(tris[1])] - com).cross(verts[Int(tris[2])] - com)
            ) >= Float32(0.0)
        ) else Float32(-1.0)

        for t in range(n_tris):
            var a = verts[Int(tris[t * 3 + 0])] - com
            var b = verts[Int(tris[t * 3 + 1])] - com
            var c = verts[Int(tris[t * 3 + 2])] - com
            var det = a.dot(b.cross(c)) * sign_fix
            var w = det * Float32(1.0 / 120.0)

            var sx = a.x + b.x + c.x
            var sy = a.y + b.y + c.y
            var sz = a.z + b.z + c.z

            cxx += w * (a.x * a.x + b.x * b.x + c.x * c.x + sx * sx)
            cyy += w * (a.y * a.y + b.y * b.y + c.y * c.y + sy * sy)
            czz += w * (a.z * a.z + b.z * b.z + c.z * c.z + sz * sz)

            cxy += w * (Float32(2.0) * (a.x * a.y + b.x * b.y + c.x * c.y) + a.x * b.y + b.x * a.y + a.x * c.y + c.x * a.y + b.x * c.y + c.x * b.y)
            cxz += w * (Float32(2.0) * (a.x * a.z + b.x * b.z + c.x * c.z) + a.x * b.z + b.x * a.z + a.x * c.z + c.x * a.z + b.x * c.z + c.x * b.z)
            cyz += w * (Float32(2.0) * (a.y * a.z + b.y * b.z + c.y * c.z) + a.y * b.z + b.y * a.z + a.y * c.z + c.y * a.z + b.y * c.z + c.y * b.z)

        var ixx = rho * (cyy + czz)
        var iyy = rho * (cxx + czz)
        var izz = rho * (cxx + cyy)
        var ixy = -rho * cxy
        var ixz = -rho * cxz
        var iyz = -rho * cyz
        return (mass, com, Sym3(ixx, iyy, izz, ixy, ixz, iyz))


@fieldwise_init
struct _MinkowskiPt(Copyable, ImplicitlyCopyable, Movable):
    var v: Vec3
    var sa: Vec3
    var sb: Vec3


@fieldwise_init
struct _EpaTri(Copyable, ImplicitlyCopyable, Movable):
    var i0: Int
    var i1: Int
    var i2: Int
    var n: Vec3
    var dist: Float32
    var alive: Bool


comptime SUPPORT_SHAPE_POINT: Int = 0
comptime SUPPORT_SHAPE_SEGMENT: Int = 1
comptime SUPPORT_SHAPE_CAPSULE: Int = 2
comptime SUPPORT_SHAPE_BOX: Int = 3
comptime SUPPORT_SHAPE_TRIANGLE: Int = 4
comptime SUPPORT_SHAPE_HULL: Int = 5


@fieldwise_init
struct SupportShape(Copyable, ImplicitlyCopyable, Movable):
    """Stack-only convex support proxy (point/sphere, segment, capsule, OBB, triangle, or
    non-owning `ConvexHull` view) for zero-allocation GJK/EPA narrowphase and RCA CCD."""
    var kind: Int
    var p0: Vec3
    var p1: Vec3
    var p2: Vec3
    var radius: Float32
    var hull_ptr: Int

    @staticmethod
    @always_inline
    def point(offset: Vec3 = Vec3()) -> Self:
        return Self(SUPPORT_SHAPE_POINT, offset, Vec3(), Vec3(), Float32(0.0), 0)

    @staticmethod
    @always_inline
    def sphere(radius: Float32, offset: Vec3 = Vec3()) -> Self:
        return Self(SUPPORT_SHAPE_POINT, offset, Vec3(), Vec3(), max(Float32(0.0), radius), 0)

    @staticmethod
    @always_inline
    def segment(a: Vec3, b: Vec3) -> Self:
        return Self(SUPPORT_SHAPE_SEGMENT, a, b, Vec3(), Float32(0.0), 0)

    @staticmethod
    @always_inline
    def capsule(half_height: Float32, radius: Float32) -> Self:
        var hh = max(Float32(0.0), half_height)
        return Self(
            SUPPORT_SHAPE_CAPSULE,
            Vec3(0.0, -hh, 0.0),
            Vec3(0.0, hh, 0.0),
            Vec3(),
            max(Float32(0.0), radius),
            0,
        )

    @staticmethod
    @always_inline
    def capsule_endpoints(a: Vec3, b: Vec3, radius: Float32) -> Self:
        return Self(SUPPORT_SHAPE_CAPSULE, a, b, Vec3(), max(Float32(0.0), radius), 0)

    @staticmethod
    @always_inline
    def box(half_extents: Vec3) -> Self:
        return Self(SUPPORT_SHAPE_BOX, half_extents, Vec3(), Vec3(), Float32(0.0), 0)

    @staticmethod
    @always_inline
    def triangle(v0: Vec3, v1: Vec3, v2: Vec3) -> Self:
        return Self(SUPPORT_SHAPE_TRIANGLE, v0, v1, v2, Float32(0.0), 0)

    @staticmethod
    @always_inline
    def hull(h: ConvexHull) -> Self:
        return Self(SUPPORT_SHAPE_HULL, Vec3(), Vec3(), Vec3(), Float32(0.0), Int(Pointer(to=h)))

    @always_inline
    def is_valid(self) -> Bool:
        if self.kind == SUPPORT_SHAPE_HULL:
            if self.hull_ptr == 0:
                return False
            ref h = Pointer[ConvexHull, origin=ImmutAnyOrigin](unsafe_from_address=self.hull_ptr)[unsafe_offset=0]
            return len(h.vertices) > 0
        return True

    @always_inline
    def max_radius(self) -> Float32:
        if self.kind == SUPPORT_SHAPE_POINT:
            return self.p0.length() + self.radius
        if self.kind == SUPPORT_SHAPE_SEGMENT or self.kind == SUPPORT_SHAPE_CAPSULE:
            return max(self.p0.length(), self.p1.length()) + self.radius
        if self.kind == SUPPORT_SHAPE_BOX:
            return self.p0.length() + self.radius
        if self.kind == SUPPORT_SHAPE_TRIANGLE:
            return max(self.p0.length(), max(self.p1.length(), self.p2.length())) + self.radius
        if self.kind == SUPPORT_SHAPE_HULL and self.hull_ptr != 0:
            ref h = Pointer[ConvexHull, origin=ImmutAnyOrigin](unsafe_from_address=self.hull_ptr)[unsafe_offset=0]
            var r2 = Float32(0.0)
            for i in range(len(h.vertices)):
                var l2 = h.vertices[i].length_squared()
                if l2 > r2:
                    r2 = l2
            return sqrt(r2) + self.radius
        return self.radius

    @always_inline
    def support_core_world(self, dir: Vec3, pos: Vec3, rot: Quat, mut hint: Int) -> Vec3:
        """World-space support point of the un-inflated core geometry with persisted hill-climb hint."""
        if self.kind == SUPPORT_SHAPE_POINT:
            return pos + rot.rotate(self.p0)
        if self.kind == SUPPORT_SHAPE_SEGMENT or self.kind == SUPPORT_SHAPE_CAPSULE:
            var ld = rot.conjugate().rotate(dir)
            var best = self.p0 if self.p0.dot(ld) >= self.p1.dot(ld) else self.p1
            return pos + rot.rotate(best)
        if self.kind == SUPPORT_SHAPE_BOX:
            var ld = rot.conjugate().rotate(dir)
            var local = Vec3(
                self.p0.x if ld.x >= Float32(0.0) else -self.p0.x,
                self.p0.y if ld.y >= Float32(0.0) else -self.p0.y,
                self.p0.z if ld.z >= Float32(0.0) else -self.p0.z,
            )
            return pos + rot.rotate(local)
        if self.kind == SUPPORT_SHAPE_TRIANGLE:
            var ld = rot.conjugate().rotate(dir)
            var d0 = self.p0.dot(ld)
            var d1 = self.p1.dot(ld)
            var d2 = self.p2.dot(ld)
            var best = self.p0
            var bd = d0
            if d1 > bd:
                bd = d1
                best = self.p1
            if d2 > bd:
                best = self.p2
            return pos + rot.rotate(best)
        if self.kind == SUPPORT_SHAPE_HULL and self.hull_ptr != 0:
            ref h = Pointer[ConvexHull, origin=ImmutAnyOrigin](unsafe_from_address=self.hull_ptr)[unsafe_offset=0]
            return h.support_hill_climb(dir, pos, rot, hint)
        return pos

    @always_inline
    def support_world(self, dir: Vec3, pos: Vec3, rot: Quat, mut hint: Int, use_margin: Bool = True) -> Vec3:
        var core = self.support_core_world(dir, pos, rot, hint)
        if use_margin and self.radius > Float32(0.0):
            var l2 = dir.length_squared()
            if l2 > Float32(1.0e-12):
                return core + dir * (self.radius / sqrt(l2))
        return core

    def extract_feature_poly_stack(
        self,
        pos: Vec3,
        rot: Quat,
        world_dir: Vec3,
        mut out_pts: Array[Vec3, 16],
    ) -> Tuple[Int, UInt32]:
        """Stack-only extraction of up to 16 CCW world-space supporting feature vertices + face ID."""
        if self.kind == SUPPORT_SHAPE_POINT:
            out_pts[0] = pos + rot.rotate(self.p0)
            return (1, UInt32(1))
        if self.kind == SUPPORT_SHAPE_SEGMENT or self.kind == SUPPORT_SHAPE_CAPSULE:
            var ld = rot.conjugate().rotate(world_dir)
            var d0 = self.p0.dot(ld)
            var d1 = self.p1.dot(ld)
            var seg_len = (self.p1 - self.p0).length()
            var tol = max(Float32(1.5e-3), seg_len * Float32(2.0e-3))
            if abs(d0 - d1) <= tol:
                out_pts[0] = pos + rot.rotate(self.p0)
                out_pts[1] = pos + rot.rotate(self.p1)
                return (2, UInt32(2))
            out_pts[0] = pos + rot.rotate(self.p0 if d0 > d1 else self.p1)
            return (1, UInt32(2))
        if self.kind == SUPPORT_SHAPE_BOX:
            var ld = rot.conjugate().rotate(world_dir)
            var ax = abs(ld.x)
            var ay = abs(ld.y)
            var az = abs(ld.z)
            var h = self.p0
            var fid: UInt32
            if ax >= ay and ax >= az:
                if ld.x >= Float32(0.0):
                    fid = UInt32(1)
                    out_pts[0] = pos + rot.rotate(Vec3(h.x, -h.y, -h.z))
                    out_pts[1] = pos + rot.rotate(Vec3(h.x, h.y, -h.z))
                    out_pts[2] = pos + rot.rotate(Vec3(h.x, h.y, h.z))
                    out_pts[3] = pos + rot.rotate(Vec3(h.x, -h.y, h.z))
                else:
                    fid = UInt32(2)
                    out_pts[0] = pos + rot.rotate(Vec3(-h.x, -h.y, -h.z))
                    out_pts[1] = pos + rot.rotate(Vec3(-h.x, -h.y, h.z))
                    out_pts[2] = pos + rot.rotate(Vec3(-h.x, h.y, h.z))
                    out_pts[3] = pos + rot.rotate(Vec3(-h.x, h.y, -h.z))
            elif ay >= az:
                if ld.y >= Float32(0.0):
                    fid = UInt32(3)
                    out_pts[0] = pos + rot.rotate(Vec3(-h.x, h.y, -h.z))
                    out_pts[1] = pos + rot.rotate(Vec3(-h.x, h.y, h.z))
                    out_pts[2] = pos + rot.rotate(Vec3(h.x, h.y, h.z))
                    out_pts[3] = pos + rot.rotate(Vec3(h.x, h.y, -h.z))
                else:
                    fid = UInt32(4)
                    out_pts[0] = pos + rot.rotate(Vec3(-h.x, -h.y, -h.z))
                    out_pts[1] = pos + rot.rotate(Vec3(h.x, -h.y, -h.z))
                    out_pts[2] = pos + rot.rotate(Vec3(h.x, -h.y, h.z))
                    out_pts[3] = pos + rot.rotate(Vec3(-h.x, -h.y, h.z))
            else:
                if ld.z >= Float32(0.0):
                    fid = UInt32(5)
                    out_pts[0] = pos + rot.rotate(Vec3(-h.x, -h.y, h.z))
                    out_pts[1] = pos + rot.rotate(Vec3(h.x, -h.y, h.z))
                    out_pts[2] = pos + rot.rotate(Vec3(h.x, h.y, h.z))
                    out_pts[3] = pos + rot.rotate(Vec3(-h.x, h.y, h.z))
                else:
                    fid = UInt32(6)
                    out_pts[0] = pos + rot.rotate(Vec3(-h.x, -h.y, -h.z))
                    out_pts[1] = pos + rot.rotate(Vec3(-h.x, h.y, -h.z))
                    out_pts[2] = pos + rot.rotate(Vec3(h.x, h.y, -h.z))
                    out_pts[3] = pos + rot.rotate(Vec3(h.x, -h.y, -h.z))
            return (4, fid)
        if self.kind == SUPPORT_SHAPE_TRIANGLE:
            var w0 = pos + rot.rotate(self.p0)
            var w1 = pos + rot.rotate(self.p1)
            var w2 = pos + rot.rotate(self.p2)
            var tn = (w1 - w0).cross(w2 - w0)
            if tn.dot(world_dir) >= Float32(0.0):
                out_pts[0] = w0
                out_pts[1] = w1
                out_pts[2] = w2
            else:
                out_pts[0] = w0
                out_pts[1] = w2
                out_pts[2] = w1
            return (3, UInt32(7))
        if self.kind == SUPPORT_SHAPE_HULL and self.hull_ptr != 0:
            ref h = Pointer[ConvexHull, origin=ImmutAnyOrigin](unsafe_from_address=self.hull_ptr)[unsafe_offset=0]
            var local_dir = rot.conjugate().rotate(world_dir)
            if h.has_topology:
                var fi = h.best_face_in_dir(local_dir)
                if fi >= 0 and h.faces[fi].normal.dot(local_dir) > Float32(0.8):
                    var face = h.faces[fi]
                    var cnt = min(16, face.vert_count)
                    for k in range(cnt):
                        out_pts[k] = pos + rot.rotate(h.vertices[h.face_verts[face.vert_start + k]])
                    return (cnt, face.face_id)
            return (_support_feature_polygon_stack(h, pos, rot, world_dir, out_pts), UInt32(0))
        return (0, UInt32(0))


def _support_minkowski_support(
    a: SupportShape, pos_a: Vec3, rot_a: Quat, mut hint_a: Int,
    b: SupportShape, pos_b: Vec3, rot_b: Quat, mut hint_b: Int,
    dir: Vec3, use_margin: Bool = True,
) -> _MinkowskiPt:
    var sa = a.support_world(dir, pos_a, rot_a, hint_a, use_margin)
    var sb = b.support_world(-dir, pos_b, rot_b, hint_b, use_margin)
    return _MinkowskiPt(sa - sb, sa, sb)


def _make_epa_tri_stack(
    verts: Array[_MinkowskiPt, 40], i0: Int, i1: Int, i2: Int, interior: Vec3
) -> _EpaTri:
    var a = verts[i0].v
    var b = verts[i1].v
    var c = verts[i2].v
    var raw_n = (b - a).cross(c - a)
    var len2 = raw_n.length_squared()
    var n = raw_n * (Float32(1.0) / sqrt(len2)) if len2 > Float32(1.0e-12) else Vec3(0, 1, 0)
    var idx1 = i1
    var idx2 = i2
    if n.dot(a - interior) < Float32(0.0):
        n = -n
        idx1 = i2
        idx2 = i1
    var dist = n.dot(a)
    if dist < Float32(0.0):
        dist = Float32(0.0)
    return _EpaTri(i0, idx1, idx2, n, dist, True)


def _clip_poly_topo_stack(
    src: Array[_TopoClipVert, 16],
    src_len: Int,
    plane_pt: Vec3,
    plane_n: Vec3,
    clip_edge_id: UInt8,
    mut dst: Array[_TopoClipVert, 16],
) -> Int:
    """Zero-alloc stack Sutherland-Hodgman clip against `dot(p - plane_pt, plane_n) <= 0`."""
    if src_len == 0:
        return 0
    var out_n = 0
    for i in range(src_len):
        var a = src[i]
        var b = src[(i + 1) % src_len]
        var da = (a.p - plane_pt).dot(plane_n)
        var db = (b.p - plane_pt).dot(plane_n)
        var in_a = da <= Float32(1.0e-5)
        var in_b = db <= Float32(1.0e-5)
        if in_a and in_b:
            if out_n < 16:
                dst[out_n] = b
                out_n += 1
        elif in_a and not in_b:
            var denom = da - db
            var t = da / denom if abs(denom) > Float32(1.0e-9) else Float32(0.0)
            var p = a.p + (b.p - a.p) * max(Float32(0.0), min(Float32(1.0), t))
            if out_n < 16:
                dst[out_n] = _TopoClipVert(p, a.edge_out, clip_edge_id)
                out_n += 1
        elif not in_a and in_b:
            var denom = da - db
            var t = da / denom if abs(denom) > Float32(1.0e-9) else Float32(0.0)
            var p = a.p + (b.p - a.p) * max(Float32(0.0), min(Float32(1.0), t))
            if out_n < 16:
                dst[out_n] = _TopoClipVert(p, clip_edge_id, b.edge_in)
                out_n += 1
            if out_n < 16:
                dst[out_n] = b
                out_n += 1
    return out_n


def _support_feature_polygon_stack(
    hull: ConvexHull, pos: Vec3, rot: Quat, world_dir: Vec3,
    mut out_pts: Array[Vec3, 16],
) -> Int:
    """Zero-alloc stack extraction of supporting vertex/edge/CCW polygon (up to 16 verts)."""
    var local_dir = rot.conjugate().rotate(world_dir)
    var max_d = Float32(-1.0e30)
    var min_d = Float32(1.0e30)
    for i in range(len(hull.vertices)):
        var d = hull.vertices[i].dot(local_dir)
        if d > max_d:
            max_d = d
        if d < min_d:
            min_d = d
    var tol = max(Float32(1.5e-3), (max_d - min_d) * Float32(2.0e-3))

    var raw = Array[Vec3, 16](fill=Vec3())
    var n_pts = 0
    for i in range(len(hull.vertices)):
        if max_d - hull.vertices[i].dot(local_dir) <= tol:
            var wp = pos + rot.rotate(hull.vertices[i])
            var dup = False
            for j in range(n_pts):
                if (wp - raw[j]).length_squared() < Float32(1.0e-8):
                    dup = True
                    break
            if not dup and n_pts < 16:
                raw[n_pts] = wp
                n_pts += 1

    if n_pts <= 2:
        for k in range(n_pts):
            out_pts[k] = raw[k]
        return n_pts

    var basis = _plane_basis(world_dir)
    var t1 = basis[0]
    var t2 = basis[1]
    var ux = Array[Float32, 16](fill=Float32(0.0))
    var uy = Array[Float32, 16](fill=Float32(0.0))
    var order = Array[Int, 16](fill=0)
    for i in range(n_pts):
        ux[i] = raw[i].dot(t1)
        uy[i] = raw[i].dot(t2)
        order[i] = i

    for i in range(1, n_pts):
        var key = order[i]
        var j = i - 1
        while j >= 0 and (
            ux[order[j]] > ux[key] or (ux[order[j]] == ux[key] and uy[order[j]] > uy[key])
        ):
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = key

    var lower = Array[Int, 16](fill=0)
    var n_lo = 0
    for idx in range(n_pts):
        var p = order[idx]
        while n_lo >= 2:
            var a = lower[n_lo - 2]
            var b = lower[n_lo - 1]
            var cross_z = (ux[b] - ux[a]) * (uy[p] - uy[a]) - (uy[b] - uy[a]) * (ux[p] - ux[a])
            if cross_z <= Float32(1.0e-7):
                n_lo -= 1
            else:
                break
        lower[n_lo] = p
        n_lo += 1

    var upper = Array[Int, 16](fill=0)
    var n_hi = 0
    var r_idx = n_pts - 1
    while r_idx >= 0:
        var p = order[r_idx]
        while n_hi >= 2:
            var a = upper[n_hi - 2]
            var b = upper[n_hi - 1]
            var cross_z = (ux[b] - ux[a]) * (uy[p] - uy[a]) - (uy[b] - uy[a]) * (ux[p] - ux[a])
            if cross_z <= Float32(1.0e-7):
                n_hi -= 1
            else:
                break
        upper[n_hi] = p
        n_hi += 1
        r_idx -= 1

    if n_lo + n_hi - 2 < 3:
        out_pts[0] = raw[order[0]]
        out_pts[1] = raw[order[n_pts - 1]]
        return 2

    var out_n = 0
    for k in range(n_lo - 1):
        if out_n < 16:
            out_pts[out_n] = raw[lower[k]]
            out_n += 1
    for k in range(n_hi - 1):
        if out_n < 16:
            out_pts[out_n] = raw[upper[k]]
            out_n += 1
    return out_n


def _reduce_manifold_candidates_stack(
    mut m: ContactManifold, cands: Array[ContactPoint, 16], n_cands: Int
):
    """Zero-alloc stack 4-point manifold reduction (deepest + farthest + max-area quad)."""
    if n_cands <= 0:
        return
    # Clipping walks the polygon, not penetration depth. Keep the deepest
    # point first even when all candidates fit, preserving tie order.
    var i0 = 0
    for i in range(1, n_cands):
        if cands[i].depth > cands[i0].depth:
            i0 = i
    if n_cands <= 4:
        m.add_point(cands[i0].point, cands[i0].normal, cands[i0].depth, cands[i0].id)
        for i in range(n_cands):
            if i != i0:
                m.add_point(cands[i].point, cands[i].normal, cands[i].depth, cands[i].id)
        return

    var i1 = 0
    var max_d2 = Float32(-1.0)
    for i in range(n_cands):
        var d2 = (cands[i].point - cands[i0].point).length_squared()
        if d2 > max_d2:
            max_d2 = d2
            i1 = i

    var nrm = cands[i0].normal
    var e01 = cands[i1].point - cands[i0].point
    var i2 = i0
    var max_a2 = Float32(-1.0)
    for i in range(n_cands):
        if i == i0 or i == i1:
            continue
        var area = abs(e01.cross(cands[i].point - cands[i0].point).dot(nrm))
        if area > max_a2:
            max_a2 = area
            i2 = i

    var i3 = i0
    var max_a3 = Float32(-1.0)
    var p0 = cands[i0].point
    var p1 = cands[i1].point
    var p2 = cands[i2].point
    for i in range(n_cands):
        if i == i0 or i == i1 or i == i2:
            continue
        var p = cands[i].point
        var a0 = abs((p1 - p0).cross(p - p0).dot(nrm))
        var a1 = abs((p2 - p1).cross(p - p1).dot(nrm))
        var a2 = abs((p0 - p2).cross(p - p2).dot(nrm))
        var best_a = max(a0, max(a1, a2))
        if best_a > max_a3:
            max_a3 = best_a
            i3 = i

    m.add_point(cands[i0].point, cands[i0].normal, cands[i0].depth, cands[i0].id)
    if i1 != i0:
        m.add_point(cands[i1].point, cands[i1].normal, cands[i1].depth, cands[i1].id)
    if i2 != i0 and i2 != i1:
        m.add_point(cands[i2].point, cands[i2].normal, cands[i2].depth, cands[i2].id)
    if i3 != i0 and i3 != i1 and i3 != i2:
        m.add_point(cands[i3].point, cands[i3].normal, cands[i3].depth, cands[i3].id)


def _support_minkowski_pt(
    hull_a: ConvexHull, pos_a: Vec3, rot_a: Quat,
    hull_b: ConvexHull, pos_b: Vec3, rot_b: Quat,
    dir: Vec3,
) -> _MinkowskiPt:
    var sa = hull_a.support(dir, pos_a, rot_a)
    var sb = hull_b.support(-dir, pos_b, rot_b)
    return _MinkowskiPt(sa - sb, sa, sb)


def support_minkowski(
    hull_a: ConvexHull, pos_a: Vec3, rot_a: Quat,
    hull_b: ConvexHull, pos_b: Vec3, rot_b: Quat,
    dir: Vec3,
) -> Vec3:
    return hull_a.support(dir, pos_a, rot_a) - hull_b.support(-dir, pos_b, rot_b)


def _make_epa_tri(verts: List[_MinkowskiPt], i0: Int, i1: Int, i2: Int, interior: Vec3) -> _EpaTri:
    var a = verts[i0].v
    var b = verts[i1].v
    var c = verts[i2].v
    var raw_n = (b - a).cross(c - a)
    var len2 = raw_n.length_squared()
    var n = raw_n * (Float32(1.0) / sqrt(len2)) if len2 > Float32(1.0e-12) else Vec3(0, 1, 0)
    var idx1 = i1
    var idx2 = i2
    if n.dot(a - interior) < Float32(0.0):
        n = -n
        idx1 = i2
        idx2 = i1
    var dist = n.dot(a)
    if dist < Float32(0.0):
        dist = Float32(0.0)
    return _EpaTri(i0, idx1, idx2, n, dist, True)


def _barycentric_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Tuple[Float32, Float32, Float32]:
    var v0 = b - a
    var v1 = c - a
    var v2 = p - a
    var d00 = v0.dot(v0)
    var d01 = v0.dot(v1)
    var d11 = v1.dot(v1)
    var d20 = v2.dot(v0)
    var d21 = v2.dot(v1)
    var denom = d00 * d11 - d01 * d01
    if abs(denom) < Float32(1.0e-10):
        return (Float32(1.0 / 3.0), Float32(1.0 / 3.0), Float32(1.0 / 3.0))
    var v = (d11 * d20 - d01 * d21) / denom
    var w = (d00 * d21 - d01 * d20) / denom
    var u = Float32(1.0) - v - w
    return (u, v, w)


def _same_dir_perp(ab: Vec3) -> Vec3:
    var cand = ab.cross(Vec3(1, 0, 0))
    if cand.length_squared() < Float32(1.0e-6):
        cand = ab.cross(Vec3(0, 1, 0))
    return cand


def _plane_basis(n: Vec3) -> Tuple[Vec3, Vec3]:
    var t1: Vec3
    if abs(n.x) >= Float32(0.57735):
        t1 = Vec3(n.y, -n.x, 0.0)
    else:
        t1 = Vec3(0.0, n.z, -n.y)
    t1 = t1.normalized()
    var t2 = n.cross(t1).normalized()
    return (t1, t2)


def _support_feature_polygon(
    hull: ConvexHull, pos: Vec3, rot: Quat, world_dir: Vec3,
) -> List[Vec3]:
    """Extracts the world-space supporting vertex, edge, or CCW convex face polygon of `hull` in `world_dir`."""
    var local_dir = rot.conjugate().rotate(world_dir)
    var max_d = Float32(-1.0e30)
    var min_d = Float32(1.0e30)
    for i in range(len(hull.vertices)):
        var d = hull.vertices[i].dot(local_dir)
        if d > max_d:
            max_d = d
        if d < min_d:
            min_d = d
    var tol = max(Float32(1.5e-3), (max_d - min_d) * Float32(2.0e-3))

    var raw = List[Vec3]()
    for i in range(len(hull.vertices)):
        if max_d - hull.vertices[i].dot(local_dir) <= tol:
            var wp = pos + rot.rotate(hull.vertices[i])
            var dup = False
            for j in range(len(raw)):
                if (wp - raw[j]).length_squared() < Float32(1.0e-8):
                    dup = True
                    break
            if not dup:
                raw.append(wp)

    if len(raw) <= 2:
        return raw^

    # 2D Andrew's Monotone Chain convex hull in the tangent plane (t1, t2) oriented CCW around world_dir
    var basis = _plane_basis(world_dir)
    var t1 = basis[0]
    var t2 = basis[1]
    var n_pts = len(raw)
    var ux = List[Float32](capacity=n_pts)
    var uy = List[Float32](capacity=n_pts)
    var order = List[Int](capacity=n_pts)
    for i in range(n_pts):
        ux.append(raw[i].dot(t1))
        uy.append(raw[i].dot(t2))
        order.append(i)

    for i in range(1, n_pts):
        var key = order[i]
        var j = i - 1
        while j >= 0 and (
            ux[order[j]] > ux[key] or (ux[order[j]] == ux[key] and uy[order[j]] > uy[key])
        ):
            order[j + 1] = order[j]
            j -= 1
        order[j + 1] = key

    var lower = List[Int]()
    for idx in range(n_pts):
        var p = order[idx]
        while len(lower) >= 2:
            var a = lower[len(lower) - 2]
            var b = lower[len(lower) - 1]
            var cross_z = (ux[b] - ux[a]) * (uy[p] - uy[a]) - (uy[b] - uy[a]) * (ux[p] - ux[a])
            if cross_z <= Float32(1.0e-7):
                _ = lower.pop()
            else:
                break
        lower.append(p)

    var upper = List[Int]()
    var r_idx = n_pts - 1
    while r_idx >= 0:
        var p = order[r_idx]
        while len(upper) >= 2:
            var a = upper[len(upper) - 2]
            var b = upper[len(upper) - 1]
            var cross_z = (ux[b] - ux[a]) * (uy[p] - uy[a]) - (uy[b] - uy[a]) * (ux[p] - ux[a])
            if cross_z <= Float32(1.0e-7):
                _ = upper.pop()
            else:
                break
        upper.append(p)
        r_idx -= 1

    var hull2d = List[Vec3]()
    if len(lower) + len(upper) - 2 < 3:
        # Collinear points: keep only endpoints
        hull2d.append(raw[order[0]])
        hull2d.append(raw[order[n_pts - 1]])
        return hull2d^

    for k in range(len(lower) - 1):
        hull2d.append(raw[lower[k]])
    for k in range(len(upper) - 1):
        hull2d.append(raw[upper[k]])
    return hull2d^


def collide_support_support(
    shape_a: SupportShape, pos_a: Vec3, rot_a: Quat,
    shape_b: SupportShape, pos_b: Vec3, rot_b: Quat,
    mut hint_a: Int,
    mut hint_b: Int,
    body_a: Int = 0, body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    """Zero-allocation stack-only GJK + EPA + persistent feature clipping between any two
    `SupportShape`s (`Point`, `Segment`, `Capsule`, `Box`, `Triangle`, `ConvexHull`) with
    persisted hill-climbing vertex hints `hint_a`/`hint_b`."""
    var m = ContactManifold(body_a, body_b)
    if not shape_a.is_valid() or not shape_b.is_valid():
        return m^

    # 1. Stack-only GJK Intersection test with persisted hill-climb hints
    var dir = Vec3(0, 1, 0)
    var diff = pos_b - pos_a
    if diff.length_squared() > Float32(1.0e-6):
        dir = diff.normalized()

    var a = _support_minkowski_support(shape_a, pos_a, rot_a, hint_a, shape_b, pos_b, rot_b, hint_b, dir)
    if a.v.dot(dir) < Float32(0.0):
        if speculative_dist > Float32(0.0):
            var gjk = gjk_distance_support(shape_a, pos_a, rot_a, shape_b, pos_b, rot_b, hint_a, hint_b)
            if not gjk.overlapping and gjk.distance < speculative_dist:
                var cp = (gjk.point_a + gjk.point_b) * Float32(0.5)
                m.add_point(cp, gjk.normal_a_to_b, -gjk.distance, 3)
        return m^

    var simplex = Array[_MinkowskiPt, 4](fill=a)
    var slen = 1
    dir = -a.v

    var enclosed = False
    for _ in range(48):
        if dir.length_squared() < Float32(1.0e-10):
            dir = Vec3(0, 1, 0)
        var p = _support_minkowski_support(shape_a, pos_a, rot_a, hint_a, shape_b, pos_b, rot_b, hint_b, dir)
        if p.v.dot(dir) < Float32(0.0):
            if speculative_dist > Float32(0.0):
                var gjk = gjk_distance_support(shape_a, pos_a, rot_a, shape_b, pos_b, rot_b, hint_a, hint_b)
                if not gjk.overlapping and gjk.distance < speculative_dist:
                    var cp = (gjk.point_a + gjk.point_b) * Float32(0.5)
                    m.add_point(cp, gjk.normal_a_to_b, -gjk.distance, 3)
            return m^
        simplex[slen] = p
        slen += 1

        if slen == 2:
            var sa_pt = simplex[1]
            var sb_pt = simplex[0]
            var ab = sb_pt.v - sa_pt.v
            var ao = -sa_pt.v
            if ab.dot(ao) > Float32(0.0):
                dir = ab.cross(ao).cross(ab)
                if dir.length_squared() < Float32(1.0e-10):
                    dir = _same_dir_perp(ab)
            else:
                simplex[0] = sa_pt
                slen = 1
                dir = ao
        elif slen == 3:
            var sa_pt = simplex[2]
            var sb_pt = simplex[1]
            var sc_pt = simplex[0]
            var ab = sb_pt.v - sa_pt.v
            var ac = sc_pt.v - sa_pt.v
            var ao = -sa_pt.v
            var abc = ab.cross(ac)
            if abc.cross(ac).dot(ao) > Float32(0.0):
                if ac.dot(ao) > Float32(0.0):
                    simplex[0] = sc_pt
                    simplex[1] = sa_pt
                    slen = 2
                    dir = ac.cross(ao).cross(ac)
                elif ab.dot(ao) > Float32(0.0):
                    simplex[0] = sb_pt
                    simplex[1] = sa_pt
                    slen = 2
                    dir = ab.cross(ao).cross(ab)
                else:
                    simplex[0] = sa_pt
                    slen = 1
                    dir = ao
            elif ab.cross(abc).dot(ao) > Float32(0.0):
                if ab.dot(ao) > Float32(0.0):
                    simplex[0] = sb_pt
                    simplex[1] = sa_pt
                    slen = 2
                    dir = ab.cross(ao).cross(ab)
                else:
                    simplex[0] = sa_pt
                    slen = 1
                    dir = ao
            else:
                if abc.dot(ao) > Float32(0.0):
                    dir = abc
                else:
                    simplex[0] = sb_pt
                    simplex[1] = sc_pt
                    dir = -abc
        elif slen == 4:
            var sa_pt = simplex[3]
            var sb_pt = simplex[2]
            var sc_pt = simplex[1]
            var sd_pt = simplex[0]
            var ab = sb_pt.v - sa_pt.v
            var ac = sc_pt.v - sa_pt.v
            var ad = sd_pt.v - sa_pt.v
            var ao = -sa_pt.v

            var n_abc = ab.cross(ac)
            if n_abc.dot(ad) > Float32(0.0):
                n_abc = -n_abc
            var n_acd = ac.cross(ad)
            if n_acd.dot(ab) > Float32(0.0):
                n_acd = -n_acd
            var n_adb = ad.cross(ab)
            if n_adb.dot(ac) > Float32(0.0):
                n_adb = -n_adb

            if n_abc.dot(ao) > Float32(0.0):
                simplex[0] = sc_pt
                simplex[1] = sb_pt
                simplex[2] = sa_pt
                slen = 3
                dir = n_abc
            elif n_acd.dot(ao) > Float32(0.0):
                simplex[0] = sd_pt
                simplex[1] = sc_pt
                simplex[2] = sa_pt
                slen = 3
                dir = n_acd
            elif n_adb.dot(ao) > Float32(0.0):
                simplex[0] = sb_pt
                simplex[1] = sd_pt
                simplex[2] = sa_pt
                slen = 3
                dir = n_adb
            else:
                enclosed = True
                break

    if not enclosed:
        if speculative_dist > Float32(0.0):
            var gjk = gjk_distance_support(shape_a, pos_a, rot_a, shape_b, pos_b, rot_b, hint_a, hint_b)
            if not gjk.overlapping and gjk.distance < speculative_dist:
                var cp = (gjk.point_a + gjk.point_b) * Float32(0.5)
                m.add_point(cp, gjk.normal_a_to_b, -gjk.distance, 3)
        return m^

    # 2. Stack-only EPA (Expanding Polytope Algorithm) — zero heap allocations
    var verts = Array[_MinkowskiPt, 40](fill=simplex[0])
    verts[0] = simplex[0]
    verts[1] = simplex[1]
    verts[2] = simplex[2]
    verts[3] = simplex[3]
    var n_verts = 4

    var interior = (verts[0].v + verts[1].v + verts[2].v + verts[3].v) * Float32(0.25)
    var faces = Array[_EpaTri, 96](fill=_EpaTri(0, 0, 0, Vec3(0, 1, 0), Float32(0.0), False))
    faces[0] = _make_epa_tri_stack(verts, 0, 1, 2, interior)
    faces[1] = _make_epa_tri_stack(verts, 0, 2, 3, interior)
    faces[2] = _make_epa_tri_stack(verts, 0, 3, 1, interior)
    faces[3] = _make_epa_tri_stack(verts, 1, 3, 2, interior)
    var n_faces = 4

    var edge_a = Array[Int, 64](fill=-1)
    var edge_b = Array[Int, 64](fill=-1)

    var best_face_idx = 0
    for _ in range(32):
        best_face_idx = -1
        var min_dist = Float32(1.0e30)
        for f_i in range(n_faces):
            if faces[f_i].alive and faces[f_i].dist < min_dist:
                min_dist = faces[f_i].dist
                best_face_idx = f_i
        if best_face_idx < 0:
            break

        var best_n = faces[best_face_idx].n
        var best_d = faces[best_face_idx].dist
        var sp = _support_minkowski_support(shape_a, pos_a, rot_a, hint_a, shape_b, pos_b, rot_b, hint_b, best_n)
        var d_new = best_n.dot(sp.v)
        if d_new - best_d < Float32(1.0e-4) or n_verts >= 40:
            break

        var n_edges = 0
        for f_i in range(n_faces):
            if not faces[f_i].alive:
                continue
            var f = faces[f_i]
            if f.n.dot(sp.v - verts[f.i0].v) > Float32(1.0e-6):
                faces[f_i].alive = False
                for ei in range(3):
                    var ea = f.i0 if ei == 0 else (f.i1 if ei == 1 else f.i2)
                    var eb = f.i1 if ei == 0 else (f.i2 if ei == 1 else f.i0)
                    var rev_idx = -1
                    for k in range(n_edges):
                        if edge_a[k] == eb and edge_b[k] == ea:
                            rev_idx = k
                            break
                    if rev_idx >= 0:
                        edge_a[rev_idx] = -1
                        edge_b[rev_idx] = -1
                    elif n_edges < 64:
                        edge_a[n_edges] = ea
                        edge_b[n_edges] = eb
                        n_edges += 1

        var new_v_idx = n_verts
        verts[n_verts] = sp
        n_verts += 1
        var added = 0
        for k in range(n_edges):
            if edge_a[k] >= 0 and n_faces < 96:
                faces[n_faces] = _make_epa_tri_stack(verts, edge_a[k], edge_b[k], new_v_idx, interior)
                n_faces += 1
                added += 1
        if added == 0:
            break

    if best_face_idx < 0:
        return m^

    var bf = faces[best_face_idx]
    var normal = bf.n
    var depth = bf.dist
    var proj_p = normal * depth
    var bcoords = _barycentric_on_tri(proj_p, verts[bf.i0].v, verts[bf.i1].v, verts[bf.i2].v)
    var pt_a = verts[bf.i0].sa * bcoords[0] + verts[bf.i1].sa * bcoords[1] + verts[bf.i2].sa * bcoords[2]
    var pt_b = verts[bf.i0].sb * bcoords[0] + verts[bf.i1].sb * bcoords[1] + verts[bf.i2].sb * bcoords[2]
    var epa_pt = (pt_a + pt_b) * Float32(0.5)

    # 3. Stack-only Feature Polygon Extraction + Sutherland-Hodgman Clipping + 4-Point Reduction
    var feat_a = Array[Vec3, 16](fill=Vec3())
    var feat_b = Array[Vec3, 16](fill=Vec3())
    var res_a = shape_a.extract_feature_poly_stack(pos_a, rot_a, normal, feat_a)
    var res_b = shape_b.extract_feature_poly_stack(pos_b, rot_b, -normal, feat_b)
    var na = res_a[0]
    var face_id_a = res_a[1]
    var nb = res_b[0]
    var face_id_b = res_b[1]

    if (na >= 3 and nb >= 2) or (nb >= 3 and na >= 2):
        var ref_is_a = True
        if na < 3:
            ref_is_a = False
        elif nb >= 3:
            var na_plane = (feat_a[1] - feat_a[0]).cross(feat_a[2] - feat_a[0]).normalized()
            var nb_plane = (feat_b[1] - feat_b[0]).cross(feat_b[2] - feat_b[0]).normalized()
            if abs(nb_plane.dot(normal)) > abs(na_plane.dot(normal)) + Float32(1.0e-3):
                ref_is_a = False

        var ref_len = na if ref_is_a else nb
        var inc_len = nb if ref_is_a else na
        var ref_n = normal if ref_is_a else -normal
        var rp0 = feat_a[0] if ref_is_a else feat_b[0]
        var rp1 = feat_a[1] if ref_is_a else feat_b[1]
        var rp2 = feat_a[2] if ref_is_a else feat_b[2]
        var geom_n = (rp1 - rp0).cross(rp2 - rp0).normalized()
        if geom_n.dot(ref_n) < Float32(0.0):
            geom_n = -geom_n
        if geom_n.length_squared() < Float32(0.5):
            geom_n = ref_n

        var ref_origin = rp0
        var clip_buf0 = Array[_TopoClipVert, 16](fill=_TopoClipVert(Vec3(), 0, 0))
        var clip_buf1 = Array[_TopoClipVert, 16](fill=_TopoClipVert(Vec3(), 0, 0))
        var clip_len = inc_len
        for i in range(inc_len):
            var prev_e = UInt8((i + inc_len - 1) % inc_len + 1)
            var next_e = UInt8(i + 1)
            var iv = feat_b[i] if ref_is_a else feat_a[i]
            clip_buf0[i] = _TopoClipVert(iv, prev_e, next_e)

        var use_buf0 = True
        for e_i in range(ref_len):
            var va = feat_a[e_i] if ref_is_a else feat_b[e_i]
            var vb = feat_a[(e_i + 1) % ref_len] if ref_is_a else feat_b[(e_i + 1) % ref_len]
            var side_n = (vb - va).cross(geom_n)
            var sl2 = side_n.length_squared()
            if sl2 > Float32(1.0e-10):
                side_n = side_n * (Float32(1.0) / sqrt(sl2))
                if use_buf0:
                    clip_len = _clip_poly_topo_stack(clip_buf0, clip_len, va, side_n, UInt8(e_i + 32), clip_buf1)
                else:
                    clip_len = _clip_poly_topo_stack(clip_buf1, clip_len, va, side_n, UInt8(e_i + 32), clip_buf0)
                use_buf0 = not use_buf0
                if clip_len == 0:
                    break

        var cands = Array[ContactPoint, 16](fill=ContactPoint())
        var n_cands = 0
        var ref_face_tag = (face_id_a if ref_is_a else face_id_b)
        var inc_face_tag = (face_id_b if ref_is_a else face_id_a)
        if ref_face_tag == 0:
            ref_face_tag = UInt32(1 if ref_is_a else 2)
        for k in range(clip_len):
            var cv = clip_buf0[k] if use_buf0 else clip_buf1[k]
            var pen = -(cv.p - ref_origin).dot(geom_n)
            if pen > Float32(-1.0e-4) and n_cands < 16:
                var d_pt = max(Float32(0.0), pen)
                var c_pt = cv.p + geom_n * (d_pt * Float32(0.5))
                var fid = (
                    ((ref_face_tag & UInt32(0xFF)) << 24)
                    | ((inc_face_tag & UInt32(0xFF)) << 16)
                    | (UInt32(cv.edge_in) << 8)
                    | UInt32(cv.edge_out)
                )
                cands[n_cands] = ContactPoint(c_pt, normal, d_pt, fid)
                n_cands += 1

        _reduce_manifold_candidates_stack(m, cands, n_cands)
        if m.count > 0:
            return m^
    elif na == 2 and nb == 2:
        var ea = feat_a[1] - feat_a[0]
        var eb = feat_b[1] - feat_b[0]
        var la = ea.length()
        var lb = eb.length()
        if la > Float32(1.0e-5) and lb > Float32(1.0e-5):
            var ua = ea * (Float32(1.0) / la)
            var ub = eb * (Float32(1.0) / lb)
            if abs(ua.dot(ub)) > Float32(0.995):
                var s0 = (feat_b[0] - feat_a[0]).dot(ua)
                var s1 = (feat_b[1] - feat_a[0]).dot(ua)
                var slo = max(Float32(0.0), min(s0, s1))
                var shi = min(la, max(s0, s1))
                if shi - slo > Float32(1.0e-4):
                    var p_lo = feat_a[0] + ua * slo - normal * (depth * Float32(0.5))
                    var p_hi = feat_a[0] + ua * shi - normal * (depth * Float32(0.5))
                    m.add_point(p_lo, normal, depth, 1)
                    m.add_point(p_hi, normal, depth, 2)
                    return m^
            var cps = closest_points_segments(feat_a[0], feat_a[1], feat_b[0], feat_b[1])
            m.add_point((cps[0] + cps[1]) * Float32(0.5), normal, depth, 3)
            return m^

    m.add_point(epa_pt, normal, depth, 0)
    return m^


def collide_convex_convex_cached(
    hull_a: ConvexHull, pos_a: Vec3, rot_a: Quat,
    hull_b: ConvexHull, pos_b: Vec3, rot_b: Quat,
    mut hint_a: Int,
    mut hint_b: Int,
    body_a: Int = 0, body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    """Zero-allocation ConvexHull vs ConvexHull narrowphase persisting GJK hill-climbing hints."""
    if len(hull_a.vertices) == 0 or len(hull_b.vertices) == 0:
        return ContactManifold(body_a, body_b)
    var sa = SupportShape.hull(hull_a)
    var sb = SupportShape.hull(hull_b)
    var m = collide_support_support(sa, pos_a, rot_a, sb, pos_b, rot_b, hint_a, hint_b, body_a, body_b, speculative_dist)
    _ = len(hull_a.vertices)
    _ = len(hull_b.vertices)
    return m^


def collide_convex_convex(
    hull_a: ConvexHull, pos_a: Vec3, rot_a: Quat,
    hull_b: ConvexHull, pos_b: Vec3, rot_b: Quat,
    body_a: Int = 0, body_b: Int = 1,
) -> ContactManifold:
    var hint_a = 0
    var hint_b = 0
    return collide_convex_convex_cached(hull_a, pos_a, rot_a, hull_b, pos_b, rot_b, hint_a, hint_b, body_a, body_b)


@fieldwise_init
struct GjkDistanceResult(Copyable, ImplicitlyCopyable, Movable):
    """Result of zero-allocation GJK closest-point distance query between two convex shapes."""
    var overlapping: Bool
    var distance: Float32
    var point_a: Vec3
    var point_b: Vec3
    var normal_a_to_b: Vec3


def _gjk_tri_closest_origin(
    a: _MinkowskiPt, b: _MinkowskiPt, c: _MinkowskiPt,
) -> Tuple[Vec3, Vec3, Vec3, Int, _MinkowskiPt, _MinkowskiPt, _MinkowskiPt]:
    var ab = b.v - a.v
    var ac = c.v - a.v
    var ap = -a.v
    var d1 = ab.dot(ap)
    var d2 = ac.dot(ap)
    if d1 <= Float32(0.0) and d2 <= Float32(0.0):
        return (a.v, a.sa, a.sb, 1, a, a, a)
    var bp = -b.v
    var d3 = ab.dot(bp)
    var d4 = ac.dot(bp)
    if d3 >= Float32(0.0) and d4 <= d3:
        return (b.v, b.sa, b.sb, 1, b, b, b)
    var vc = d1 * d4 - d3 * d2
    if vc <= Float32(0.0) and d1 >= Float32(0.0) and d3 <= Float32(0.0):
        var v = d1 / max(Float32(1.0e-12), d1 - d3)
        var om = Float32(1.0) - v
        return (a.v * om + b.v * v, a.sa * om + b.sa * v, a.sb * om + b.sb * v, 2, a, b, a)
    var cp = -c.v
    var d5 = ab.dot(cp)
    var d6 = ac.dot(cp)
    if d6 >= Float32(0.0) and d5 <= d6:
        return (c.v, c.sa, c.sb, 1, c, c, c)
    var vb = d5 * d2 - d1 * d6
    if vb <= Float32(0.0) and d2 >= Float32(0.0) and d6 <= Float32(0.0):
        var w = d2 / max(Float32(1.0e-12), d2 - d6)
        var om = Float32(1.0) - w
        return (a.v * om + c.v * w, a.sa * om + c.sa * w, a.sb * om + c.sb * w, 2, a, c, a)
    var va = d3 * d6 - d5 * d4
    if va <= Float32(0.0) and (d4 - d3) >= Float32(0.0) and (d5 - d6) >= Float32(0.0):
        var w = (d4 - d3) / max(Float32(1.0e-12), (d4 - d3) + (d5 - d6))
        var om = Float32(1.0) - w
        return (b.v * om + c.v * w, b.sa * om + c.sa * w, b.sb * om + c.sb * w, 2, b, c, a)
    var denom = Float32(1.0) / max(Float32(1.0e-12), va + vb + vc)
    var v = vb * denom
    var w = vc * denom
    var u = Float32(1.0) - v - w
    return (
        a.v * u + b.v * v + c.v * w,
        a.sa * u + b.sa * v + c.sa * w,
        a.sb * u + b.sb * v + c.sb * w,
        3, a, b, c,
    )


def gjk_distance_support(
    shape_a: SupportShape, pos_a: Vec3, rot_a: Quat,
    shape_b: SupportShape, pos_b: Vec3, rot_b: Quat,
    mut hint_a: Int,
    mut hint_b: Int,
    use_margin: Bool = True,
) -> GjkDistanceResult:
    """Zero-allocation GJK closest-point distance solver between two stack-only `SupportShape`s
    with persisted hill-climbing vertex hints `hint_a`/`hint_b`."""
    if not shape_a.is_valid() or not shape_b.is_valid():
        return GjkDistanceResult(False, Float32(1.0e30), pos_a, pos_b, Vec3(1, 0, 0))
    var dir = pos_b - pos_a
    if dir.length_squared() < Float32(1.0e-8):
        dir = Vec3(1.0, 0.0, 0.0)
    var sa0 = shape_a.support_world(dir, pos_a, rot_a, hint_a, use_margin)
    var sb0 = shape_b.support_world(-dir, pos_b, rot_b, hint_b, use_margin)
    var s0 = _MinkowskiPt(sb0 - sa0, sa0, sb0)
    var s1 = s0
    var s2 = s0
    var s3 = s0
    var n = 1
    var v = s0.v
    var ca = sa0
    var cb = sb0

    for _ in range(32):
        var d2 = v.length_squared()
        if d2 <= Float32(1.0e-10):
            return GjkDistanceResult(True, Float32(0.0), ca, cb, Vec3(0, 1, 0))
        var sa = shape_a.support_world(v, pos_a, rot_a, hint_a, use_margin)
        var sb = shape_b.support_world(-v, pos_b, rot_b, hint_b, use_margin)
        var w = sb - sa
        var gap = d2 - v.dot(w)
        if gap <= Float32(1.0e-6) * max(Float32(1.0), d2):
            var dist = sqrt(d2)
            var nrm = (cb - ca) * (Float32(1.0) / max(Float32(1.0e-8), dist))
            return GjkDistanceResult(False, dist, ca, cb, nrm)
        var dup = False
        if (s0.v - w).length_squared() < Float32(1.0e-10):
            dup = True
        elif n >= 2 and (s1.v - w).length_squared() < Float32(1.0e-10):
            dup = True
        elif n >= 3 and (s2.v - w).length_squared() < Float32(1.0e-10):
            dup = True
        if dup:
            var dist = sqrt(d2)
            var nrm = (cb - ca) * (Float32(1.0) / max(Float32(1.0e-8), dist))
            return GjkDistanceResult(False, dist, ca, cb, nrm)

        var nw = _MinkowskiPt(w, sa, sb)
        if n == 1:
            s1 = nw
            n = 2
        elif n == 2:
            s2 = nw
            n = 3
        else:
            s3 = nw
            n = 4

        if n == 2:
            var ab = s1.v - s0.v
            var l2 = ab.length_squared()
            if l2 < Float32(1.0e-12):
                n = 1
                v = s0.v; ca = s0.sa; cb = s0.sb
            else:
                var t = (-s0.v).dot(ab) / l2
                if t <= Float32(0.0):
                    n = 1; v = s0.v; ca = s0.sa; cb = s0.sb
                elif t >= Float32(1.0):
                    s0 = s1; n = 1; v = s0.v; ca = s0.sa; cb = s0.sb
                else:
                    var om = Float32(1.0) - t
                    v = s0.v * om + s1.v * t
                    ca = s0.sa * om + s1.sa * t
                    cb = s0.sb * om + s1.sb * t
        elif n == 3:
            var r = _gjk_tri_closest_origin(s0, s1, s2)
            v = r[0]; ca = r[1]; cb = r[2]; n = r[3]
            s0 = r[4]; s1 = r[5]; s2 = r[6]
        else:
            # Tetrahedron Voronoi reduction (zero heap alloc)
            var outside_any = False
            var best_d2 = Float32(1.0e38)
            var best_v = s0.v; var best_ca = s0.sa; var best_cb = s0.sb
            var best_n = 1; var b0 = s0; var b1 = s0; var b2 = s0
            for fi in range(4):
                var a_p = s0; var b_p = s1; var c_p = s2; var opp = s3
                if fi == 1:
                    a_p = s0; b_p = s2; c_p = s3; opp = s1
                elif fi == 2:
                    a_p = s0; b_p = s3; c_p = s1; opp = s2
                elif fi == 3:
                    a_p = s1; b_p = s3; c_p = s2; opp = s0
                var fn_v = (b_p.v - a_p.v).cross(c_p.v - a_p.v)
                if fn_v.dot(opp.v - a_p.v) > Float32(0.0):
                    fn_v = -fn_v
                if (-a_p.v).dot(fn_v) >= Float32(-1.0e-7):
                    outside_any = True
                    var tr = _gjk_tri_closest_origin(a_p, b_p, c_p)
                    var td2 = tr[0].length_squared()
                    if td2 < best_d2:
                        best_d2 = td2
                        best_v = tr[0]; best_ca = tr[1]; best_cb = tr[2]
                        best_n = tr[3]; b0 = tr[4]; b1 = tr[5]; b2 = tr[6]
            if not outside_any:
                return GjkDistanceResult(True, Float32(0.0), s3.sa, s3.sb, Vec3(0, 1, 0))
            v = best_v; ca = best_ca; cb = best_cb; n = best_n
            s0 = b0; s1 = b1; s2 = b2

    var dist_final = v.length()
    var nrm_final = (cb - ca) * (Float32(1.0) / max(Float32(1.0e-8), dist_final)) if dist_final > Float32(1.0e-6) else Vec3(0, 1, 0)
    return GjkDistanceResult(dist_final <= Float32(1.0e-5), dist_final, ca, cb, nrm_final)


def gjk_distance_convex_convex_cached(
    hull_a: ConvexHull, pos_a: Vec3, rot_a: Quat,
    hull_b: ConvexHull, pos_b: Vec3, rot_b: Quat,
    mut hint_a: Int,
    mut hint_b: Int,
) -> GjkDistanceResult:
    """Zero-allocation GJK closest-point distance solver persisting `hint_a`/`hint_b`."""
    if len(hull_a.vertices) == 0 or len(hull_b.vertices) == 0:
        return GjkDistanceResult(False, Float32(1.0e30), pos_a, pos_b, Vec3(1, 0, 0))
    var r = gjk_distance_support(
        SupportShape.hull(hull_a), pos_a, rot_a,
        SupportShape.hull(hull_b), pos_b, rot_b,
        hint_a, hint_b,
    )
    _ = len(hull_a.vertices)
    _ = len(hull_b.vertices)
    return r


def gjk_distance_convex_convex(
    hull_a: ConvexHull, pos_a: Vec3, rot_a: Quat,
    hull_b: ConvexHull, pos_b: Vec3, rot_b: Quat,
) -> GjkDistanceResult:
    """Zero-allocation GJK closest-point distance solver between two `ConvexHull`s."""
    var hint_a = 0
    var hint_b = 0
    return gjk_distance_convex_convex_cached(hull_a, pos_a, rot_a, hull_b, pos_b, rot_b, hint_a, hint_b)


def collide_convex_sphere_cached(
    hull: ConvexHull, pos_h: Vec3, rot_h: Quat,
    center_s: Vec3, radius_s: Float32,
    mut hint_a: Int,
    body_a: Int = 0, body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    """Zero-allocation ConvexHull vs Sphere narrowphase persisting hull hill-climbing `hint_a`."""
    var m = ContactManifold(body_a, body_b)
    if len(hull.vertices) == 0 or radius_s <= Float32(0.0):
        return m^
    var pad = max(Float32(0.0), speculative_dist)
    var hint_b = 0
    var gjk = gjk_distance_support(
        SupportShape.hull(hull), pos_h, rot_h,
        SupportShape.point(), center_s, Quat(),
        hint_a, hint_b,
    )
    _ = len(hull.vertices)
    if not gjk.overlapping:
        if gjk.distance < radius_s + pad:
            var n = gjk.normal_a_to_b
            var depth = radius_s - gjk.distance
            var cp = gjk.point_a + n * (depth * Float32(0.5))
            m.add_point(cp, n, depth, 1)
        return m^
    # Sphere center is inside the hull: find shallowest merged face plane
    var inv_r = rot_h.conjugate()
    var local_c = inv_r.rotate(center_s - pos_h)
    if hull.has_topology and len(hull.faces) > 0:
        var best_sep = Float32(-1.0e30)
        var best_n = Vec3(0, 1, 0)
        var best_fid = UInt32(1)
        for fi in range(len(hull.faces)):
            var f = hull.faces[fi]
            var sd = f.normal.dot(local_c) - f.offset
            if sd > best_sep:
                best_sep = sd
                best_n = f.normal
                best_fid = f.face_id
        var wn = rot_h.rotate(best_n).normalized()
        var depth = radius_s - best_sep
        if depth > -pad:
            m.add_point(center_s - wn * (radius_s - depth * Float32(0.5)), wn, depth, best_fid)
        return m^
    var wn = (center_s - pos_h).normalized()
    if wn.length_squared() < Float32(0.5):
        wn = Vec3(0, 1, 0)
    m.add_point(center_s, wn, radius_s, 1)
    return m^


def collide_convex_sphere(
    hull: ConvexHull, pos_h: Vec3, rot_h: Quat,
    center_s: Vec3, radius_s: Float32,
    body_a: Int = 0, body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    """Zero-allocation ConvexHull vs Sphere narrowphase using stack `SupportShape.point()`."""
    var hint_a = 0
    return collide_convex_sphere_cached(hull, pos_h, rot_h, center_s, radius_s, hint_a, body_a, body_b, speculative_dist)


def collide_convex_capsule_cached(
    hull: ConvexHull, pos_h: Vec3, rot_h: Quat,
    cap_a: Vec3, cap_b: Vec3, radius_c: Float32,
    mut hint_a: Int,
    mut hint_b: Int,
    body_a: Int = 0, body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    """Zero-allocation ConvexHull vs Capsule narrowphase persisting `hint_a`/`hint_b`."""
    var m = ContactManifold(body_a, body_b)
    if len(hull.vertices) == 0 or radius_c <= Float32(0.0):
        return m^
    var pad = max(Float32(0.0), speculative_dist)
    var mid = (cap_a + cap_b) * Float32(0.5)
    var seg = SupportShape.segment(cap_a - mid, cap_b - mid)
    var sh_hull = SupportShape.hull(hull)
    var gjk = gjk_distance_support(sh_hull, pos_h, rot_h, seg, mid, Quat(), hint_a, hint_b)
    if not gjk.overlapping:
        _ = len(hull.vertices)
        if gjk.distance < radius_c + pad:
            var n = gjk.normal_a_to_b
            var depth = radius_c - gjk.distance
            var cp = gjk.point_a + n * (depth * Float32(0.5))
            m.add_point(cp, n, depth, 2)
        return m^
    var m_epa = collide_support_support(sh_hull, pos_h, rot_h, seg, mid, Quat(), hint_a, hint_b, body_a, body_b)
    _ = len(hull.vertices)
    if m_epa.has_collision:
        for pi in range(m_epa.count):
            var cp = m_epa.get_point(pi)
            m.add_point(cp.point, cp.normal, cp.depth + radius_c, cp.id)
    return m^


def collide_convex_capsule(
    hull: ConvexHull, pos_h: Vec3, rot_h: Quat,
    cap_a: Vec3, cap_b: Vec3, radius_c: Float32,
    body_a: Int = 0, body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    """Zero-allocation ConvexHull vs Capsule narrowphase using stack `SupportShape.segment()`."""
    var hint_a = 0
    var hint_b = 0
    return collide_convex_capsule_cached(hull, pos_h, rot_h, cap_a, cap_b, radius_c, hint_a, hint_b, body_a, body_b, speculative_dist)


def collide_convex_box_cached(
    hull: ConvexHull, pos_h: Vec3, rot_h: Quat,
    pos_b: Vec3, rot_b: Quat, half_b: Vec3,
    mut hint_a: Int,
    mut hint_b: Int,
    body_a: Int = 0, body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    """Zero-allocation ConvexHull vs oriented Box narrowphase persisting `hint_a`/`hint_b`."""
    if len(hull.vertices) == 0:
        return ContactManifold(body_a, body_b)
    var m = collide_support_support(
        SupportShape.hull(hull), pos_h, rot_h,
        SupportShape.box(half_b), pos_b, rot_b,
        hint_a, hint_b, body_a, body_b, speculative_dist,
    )
    _ = len(hull.vertices)
    return m^


def collide_convex_box(
    hull: ConvexHull, pos_h: Vec3, rot_h: Quat,
    pos_b: Vec3, rot_b: Quat, half_b: Vec3,
    body_a: Int = 0, body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    """Zero-allocation ConvexHull vs oriented Box narrowphase using stack `SupportShape.box()`
    with persistent 6-face box topology and optional speculative distance margin."""
    var hint_a = 0
    var hint_b = 0
    return collide_convex_box_cached(hull, pos_h, rot_h, pos_b, rot_b, half_b, hint_a, hint_b, body_a, body_b, speculative_dist)


def collide_convex_triangle_cached(
    hull: ConvexHull, pos_h: Vec3, rot_h: Quat,
    v0: Vec3, v1: Vec3, v2: Vec3,
    mut hint_a: Int,
    mut hint_b: Int,
    body_a: Int = 0, body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    """Zero-allocation ConvexHull vs Triangle narrowphase persisting `hint_a`/`hint_b` across mesh loops."""
    if len(hull.vertices) == 0:
        return ContactManifold(body_a, body_b)
    var m = collide_support_support(
        SupportShape.hull(hull), pos_h, rot_h,
        SupportShape.triangle(v0, v1, v2), Vec3(), Quat(),
        hint_a, hint_b, body_a, body_b, speculative_dist,
    )
    _ = len(hull.vertices)
    return m^


def collide_convex_triangle(
    hull: ConvexHull, pos_h: Vec3, rot_h: Quat,
    v0: Vec3, v1: Vec3, v2: Vec3,
    body_a: Int = 0, body_b: Int = 1,
    speculative_dist: Float32 = 0.0,
) -> ContactManifold:
    """Zero-allocation ConvexHull vs world-space Triangle narrowphase using stack `SupportShape.triangle()`."""
    var hint_a = 0
    var hint_b = 0
    return collide_convex_triangle_cached(hull, pos_h, rot_h, v0, v1, v2, hint_a, hint_b, body_a, body_b, speculative_dist)
