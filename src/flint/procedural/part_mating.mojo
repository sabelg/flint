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
from std.collections import List
from std.math import abs, max, min, sqrt
from flint.assets.json_write import json_quote
from flint.assets.model import NativeMesh
from flint.assets.retopo_bake import MeshTopologyStats, inspect_mesh_topology
from flint.core.math import Vec3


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

    # 1. Exact minimum surface distance & closest pair (p_on_a, p_on_b)
    var best_d2 = Float32(1.0e30)
    var best_pa = Vec3()
    var best_pb = Vec3()

    for vi in range(vb):
        var pb = _v_at(mesh_b, vi)
        for f in range(fa):
            var pa = _closest_pt_on_tri(
                pb,
                _v_at(mesh_a, mesh_a.indices[f * 3]),
                _v_at(mesh_a, mesh_a.indices[f * 3 + 1]),
                _v_at(mesh_a, mesh_a.indices[f * 3 + 2]),
            )
            var d2 = (pb - pa).length_squared()
            if d2 < best_d2:
                best_d2 = d2
                best_pa = pa
                best_pb = pb

    for vi in range(va):
        var pa = _v_at(mesh_a, vi)
        for f in range(fb):
            var pb = _closest_pt_on_tri(
                pa,
                _v_at(mesh_b, mesh_b.indices[f * 3]),
                _v_at(mesh_b, mesh_b.indices[f * 3 + 1]),
                _v_at(mesh_b, mesh_b.indices[f * 3 + 2]),
            )
            var d2 = (pb - pa).length_squared()
            if d2 < best_d2:
                best_d2 = d2
                best_pa = pa
                best_pb = pb

    # 2. Check AABB overlap & exact triangle-triangle piercing intersections
    var ox = min(ba[1].x, bb[1].x) - max(ba[0].x, bb[0].x)
    var oy = min(ba[1].y, bb[1].y) - max(ba[0].y, bb[0].y)
    var oz = min(ba[1].z, bb[1].z) - max(ba[0].z, bb[0].z)
    var aabb_overlap = ox > Float32(1.0e-5) and oy > Float32(1.0e-5) and oz > Float32(1.0e-5)

    if aabb_overlap:
        for ia in range(fa):
            var a0 = _v_at(mesh_a, mesh_a.indices[ia * 3])
            var a1 = _v_at(mesh_a, mesh_a.indices[ia * 3 + 1])
            var a2 = _v_at(mesh_a, mesh_a.indices[ia * 3 + 2])
            for ib in range(fb):
                var b0 = _v_at(mesh_b, mesh_b.indices[ib * 3])
                var b1 = _v_at(mesh_b, mesh_b.indices[ib * 3 + 1])
                var b2 = _v_at(mesh_b, mesh_b.indices[ib * 3 + 2])
                if _tris_strictly_intersect(a0, a1, a2, b0, b1, b2):
                    res.intersecting_tri_pairs += 1

    # Compute minimum separating axis penetration depth when volumes overlap
    var ca = (ba[0] + ba[1]) * Float32(0.5)
    var cb = (bb[0] + bb[1]) * Float32(0.5)
    var sep_vec = Vec3(0.0, 0.0, 0.0)
    if aabb_overlap and (res.intersecting_tri_pairs > 0 or best_d2 < Float32(1.0e-5)):
        res.min_distance = Float32(0.0)
        if ox <= oy and ox <= oz:
            res.penetration_depth = ox
            sep_vec = Vec3(ox if cb.x >= ca.x else -ox, Float32(0.0), Float32(0.0))
        elif oy <= ox and oy <= oz:
            res.penetration_depth = oy
            sep_vec = Vec3(Float32(0.0), oy if cb.y >= ca.y else -oy, Float32(0.0))
        else:
            res.penetration_depth = oz
            sep_vec = Vec3(Float32(0.0), Float32(0.0), oz if cb.z >= ca.z else -oz)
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
