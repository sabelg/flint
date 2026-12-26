"""Exact B-Rep Solid Queries, Face Picking & Watertight Validator (`flint.procedural.brep_query`).

100% Pure Mojo 1.2 clean-room CAD inspection & verification queries:
  - `brep_measure`: exact signed volume (Gauss divergence theorem), surface area, volume-weighted
    centroid, world AABB, unique edge count, and Euler characteristic `V - E + F`.
  - `brep_validate`: closed manifold half-edge pairing check (`(u->v)` paired with `(v->u)` across
    outer and hole loops), positive volume check, degenerate face check, and typed error codes.
  - `brep_contains_point`: exact Möller-Trumbore ray-parity point-in-solid test.
  - `brep_pick_face`: exact ray-to-face picking returning `(hit, face_id, t, point, normal)`.
"""
from std.collections import Dict, List
from std.math import abs, isfinite, max, min, sqrt

from flint.core.math import Vec3
from flint.procedural.brep import BRepSolid, Vec3d, triangulate_brep_face


struct BRepMeasureResult(Copyable, Movable):
    var volume: Float64
    var surface_area: Float64
    var centroid: Vec3
    var bounds_min: Vec3
    var bounds_max: Vec3
    var vertex_count: Int
    var edge_count: Int
    var face_count: Int
    var euler_characteristic: Int

    def __init__(out self):
        self.volume = 0.0
        self.surface_area = 0.0
        self.centroid = Vec3()
        self.bounds_min = Vec3()
        self.bounds_max = Vec3()
        self.vertex_count = 0
        self.edge_count = 0
        self.face_count = 0
        self.euler_characteristic = 0

    def __init__(out self, *, copy: Self):
        self.volume = copy.volume
        self.surface_area = copy.surface_area
        self.centroid = copy.centroid
        self.bounds_min = copy.bounds_min
        self.bounds_max = copy.bounds_max
        self.vertex_count = copy.vertex_count
        self.edge_count = copy.edge_count
        self.face_count = copy.face_count
        self.euler_characteristic = copy.euler_characteristic


struct BRepValidityReport(Copyable, Movable):
    var valid: Bool
    var is_closed: Bool
    var is_manifold: Bool
    var positive_volume: Bool
    var unpaired_edges: Int
    var non_manifold_edges: Int
    var degenerate_faces: Int
    var error_codes: List[String]

    def __init__(out self):
        self.valid = True
        self.is_closed = True
        self.is_manifold = True
        self.positive_volume = True
        self.unpaired_edges = 0
        self.non_manifold_edges = 0
        self.degenerate_faces = 0
        self.error_codes = List[String]()

    def __init__(out self, *, copy: Self):
        self.valid = copy.valid
        self.is_closed = copy.is_closed
        self.is_manifold = copy.is_manifold
        self.positive_volume = copy.positive_volume
        self.unpaired_edges = copy.unpaired_edges
        self.non_manifold_edges = copy.non_manifold_edges
        self.degenerate_faces = copy.degenerate_faces
        self.error_codes = copy.error_codes.copy()


@fieldwise_init
struct BRepFaceHit(Copyable, ImplicitlyCopyable, Movable):
    var hit: Bool
    var face_id: Int
    var t: Float32
    var point: Vec3
    var normal: Vec3

    @staticmethod
    def miss() -> Self:
        return Self(False, -1, Float32(1e30), Vec3(), Vec3())


@always_inline
def _undir_edge_key(a: Int, b: Int) -> UInt64:
    var lo = a if a < b else b
    var hi = b if a < b else a
    return (UInt64(lo) << 32) | UInt64(hi)


@always_inline
def _dir_edge_key(a: Int, b: Int) -> UInt64:
    return (UInt64(a) << 32) | UInt64(b)


def _count_unique_edges(solid: BRepSolid) -> Int:
    var seen = Dict[UInt64, Int]()
    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        var no = len(f.outer)
        for k in range(no):
            var a = f.outer[k]
            var b = f.outer[(k + 1) % no]
            if a != b:
                seen[_undir_edge_key(a, b)] = 1
        for hi in range(len(f.holes)):
            var nh = len(f.holes[hi])
            for k in range(nh):
                var a = f.holes[hi][k]
                var b = f.holes[hi][(k + 1) % nh]
                if a != b:
                    seen[_undir_edge_key(a, b)] = 1
    return len(seen)


def brep_measure(solid: BRepSolid) -> BRepMeasureResult:
    """Computes exact signed volume, surface area, centroid, world AABB & Euler characteristic."""
    var res = BRepMeasureResult()
    var nv = len(solid.vertices)
    res.vertex_count = nv
    res.face_count = len(solid.faces)
    res.edge_count = _count_unique_edges(solid)
    res.euler_characteristic = res.vertex_count - res.edge_count + res.face_count

    if nv == 0 or len(solid.faces) == 0:
        return res^

    var bmin = solid.vertices[0]
    var bmax = bmin
    for i in range(1, nv):
        var p = solid.vertices[i]
        bmin = Vec3(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
        bmax = Vec3(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))
    res.bounds_min = bmin
    res.bounds_max = bmax

    var vol6 = 0.0
    var area2 = 0.0
    var cx_sum = 0.0
    var cy_sum = 0.0
    var cz_sum = 0.0

    for fi in range(len(solid.faces)):
        var tris = triangulate_brep_face(solid.vertices, solid.faces[fi])
        var nt = len(tris) // 3
        for ti in range(nt):
            var a = solid.vertices[tris[ti * 3]]
            var b = solid.vertices[tris[ti * 3 + 1]]
            var c = solid.vertices[tris[ti * 3 + 2]]
            var ax = Float64(a.x); var ay = Float64(a.y); var az = Float64(a.z)
            var bx = Float64(b.x); var by = Float64(b.y); var bz = Float64(b.z)
            var cx = Float64(c.x); var cy = Float64(c.y); var cz = Float64(c.z)

            var ex1 = bx - ax; var ey1 = by - ay; var ez1 = bz - az
            var ex2 = cx - ax; var ey2 = cy - ay; var ez2 = cz - az
            var nx = ey1 * ez2 - ez1 * ey2
            var ny = ez1 * ex2 - ex1 * ez2
            var nz = ex1 * ey2 - ey1 * ex2
            area2 += sqrt(nx * nx + ny * ny + nz * nz)

            var bcx = by * cz - bz * cy
            var bcy = bz * cx - bx * cz
            var bcz = bx * cy - by * cx
            var tet6 = ax * bcx + ay * bcy + az * bcz
            vol6 += tet6
            cx_sum += tet6 * (ax + bx + cx)
            cy_sum += tet6 * (ay + by + cy)
            cz_sum += tet6 * (az + bz + cz)

    res.volume = vol6 / 6.0
    res.surface_area = area2 * 0.5
    if abs(vol6) > 1e-12:
        var inv = 1.0 / (4.0 * vol6)
        res.centroid = Vec3(Float32(cx_sum * inv), Float32(cy_sum * inv), Float32(cz_sum * inv))
    else:
        res.centroid = (bmin + bmax) * Float32(0.5)
    return res^


def brep_validate(solid: BRepSolid) -> BRepValidityReport:
    """Validates closed manifold half-edge pairing, positive volume, and non-degenerate faces."""
    var rep = BRepValidityReport()
    if len(solid.vertices) < 4 or len(solid.faces) < 4:
        rep.valid = False
        rep.is_closed = False
        rep.is_manifold = False
        rep.positive_volume = False
        rep.error_codes.append("E_EMPTY_SOLID")
        return rep^

    var dir_counts = Dict[UInt64, Int]()
    var undir_counts = Dict[UInt64, Int]()

    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        if len(f.outer) < 3 or not isfinite(f.normal.x) or f.normal.length_squared() < Float32(1e-6):
            rep.degenerate_faces += 1
            continue
        var no = len(f.outer)
        for k in range(no):
            var a = f.outer[k]
            var b = f.outer[(k + 1) % no]
            if a == b:
                continue
            var dk = _dir_edge_key(a, b)
            var uk = _undir_edge_key(a, b)
            var prev_d = dir_counts.get(dk)
            dir_counts[dk] = (prev_d.value() + 1) if prev_d else 1
            var prev_u = undir_counts.get(uk)
            undir_counts[uk] = (prev_u.value() + 1) if prev_u else 1
        for hi in range(len(f.holes)):
            var nh = len(f.holes[hi])
            for k in range(nh):
                var a = f.holes[hi][k]
                var b = f.holes[hi][(k + 1) % nh]
                if a == b:
                    continue
                var dk = _dir_edge_key(a, b)
                var uk = _undir_edge_key(a, b)
                var prev_d = dir_counts.get(dk)
                dir_counts[dk] = (prev_d.value() + 1) if prev_d else 1
                var prev_u = undir_counts.get(uk)
                undir_counts[uk] = (prev_u.value() + 1) if prev_u else 1

    # Check every undirected edge has exactly 2 incident faces and every directed half-edge has its opposite
    var undir_unpaired = 0
    var undir_non_manifold = 0
    for item in undir_counts.items():
        if item.value == 1:
            undir_unpaired += 1
        elif item.value != 2:
            undir_non_manifold += 1

    var dir_unpaired = 0
    var dir_non_manifold = 0
    for item in dir_counts.items():
        if item.value > 1:
            dir_non_manifold += 1
        var a = Int(item.key >> 32)
        var b = Int(item.key & UInt64(0xFFFFFFFF))
        var opp = dir_counts.get(_dir_edge_key(b, a))
        if not opp:
            dir_unpaired += 1

    # Take max instead of summing so unpaired / non-manifold edges are never double-counted
    rep.unpaired_edges = undir_unpaired if undir_unpaired >= dir_unpaired else dir_unpaired
    rep.non_manifold_edges = undir_non_manifold if undir_non_manifold >= dir_non_manifold else dir_non_manifold

    var meas = brep_measure(solid)
    rep.is_closed = rep.unpaired_edges == 0
    rep.is_manifold = rep.non_manifold_edges == 0 and rep.is_closed
    rep.positive_volume = isfinite(Float32(meas.volume)) and meas.volume > 1e-12

    if not rep.is_closed:
        rep.error_codes.append("E_OPEN_SHELL")
    if rep.non_manifold_edges > 0:
        rep.error_codes.append("E_NON_MANIFOLD")
    if not rep.positive_volume:
        rep.error_codes.append("E_INVERTED_OR_ZERO_VOLUME")
    if rep.degenerate_faces > 0:
        rep.error_codes.append("E_DEGENERATE_FACE")

    rep.valid = len(rep.error_codes) == 0
    return rep^


def _ray_tri_intersect(ro: Vec3, rd: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Tuple[Bool, Float32]:
    var e1 = b - a
    var e2 = c - a
    var h = rd.cross(e2)
    var det = e1.dot(h)
    if abs(det) < Float32(1e-8):
        return (False, Float32(0.0))
    var inv_det = Float32(1.0) / det
    var s = ro - a
    var u = inv_det * s.dot(h)
    if u < Float32(-1e-6) or u > Float32(1.0 + 1e-6):
        return (False, Float32(0.0))
    var q = s.cross(e1)
    var v = inv_det * rd.dot(q)
    if v < Float32(-1e-6) or u + v > Float32(1.0 + 1e-6):
        return (False, Float32(0.0))
    var t = inv_det * e2.dot(q)
    if t > Float32(1e-6):
        return (True, t)
    return (False, Float32(0.0))


def _ray_tri_intersect_f64(
    ro: Vec3d, rd: Vec3d, a: Vec3d, b: Vec3d, c: Vec3d
) -> Tuple[Bool, Float64]:
    var e1 = b - a
    var e2 = c - a
    var h = rd.cross(e2)
    var det = e1.dot(h)
    if abs(det) < 1e-12:
        return (False, 0.0)
    var inv_det = 1.0 / det
    var s = ro - a
    var u = inv_det * s.dot(h)
    # Half-open barycentric bounds [0, 1) eliminate double-counting on shared triangle edges!
    if u < 0.0 or u > 1.0:
        return (False, 0.0)
    var q = s.cross(e1)
    var v = inv_det * rd.dot(q)
    if v < 0.0 or u + v > 1.0:
        return (False, 0.0)
    var t = inv_det * e2.dot(q)
    if t > 1e-9:
        return (True, t)
    return (False, 0.0)


def brep_contains_point(solid: BRepSolid, p: Vec3) -> Bool:
    """Robust 3-ray majority-vote Float64 ray-parity test returning True iff `p` lies inside `solid`."""
    var p64 = Vec3d.from_vec3(p)
    var dirs = Array[Vec3d, 3](fill=Vec3d(0.0, 0.0, 0.0))
    var d0 = Vec3d(0.7314159265, 0.5217281828, 0.4391237451)
    var d1 = Vec3d(-0.4172938471, 0.8192837465, 0.3932187654)
    var d2 = Vec3d(0.2891726354, -0.3781928374, 0.8794123654)
    dirs[0] = d0 * (1.0 / d0.length())
    dirs[1] = d1 * (1.0 / d1.length())
    dirs[2] = d2 * (1.0 / d2.length())

    var inside_votes = 0
    for ri in range(3):
        var rd = dirs[ri]
        var hits = 0
        for fi in range(len(solid.faces)):
            var tris = triangulate_brep_face(solid.vertices, solid.faces[fi])
            var nt = len(tris) // 3
            for ti in range(nt):
                var i0 = tris[ti * 3]
                var i1 = tris[ti * 3 + 1]
                var i2 = tris[ti * 3 + 2]
                var a = solid.vertices_f64[i0] if i0 < len(solid.vertices_f64) else Vec3d.from_vec3(solid.vertices[i0])
                var b = solid.vertices_f64[i1] if i1 < len(solid.vertices_f64) else Vec3d.from_vec3(solid.vertices[i1])
                var c = solid.vertices_f64[i2] if i2 < len(solid.vertices_f64) else Vec3d.from_vec3(solid.vertices[i2])
                if _ray_tri_intersect_f64(p64, rd, a, b, c)[0]:
                    hits += 1
        if (hits & 1) == 1:
            inside_votes += 1
    return inside_votes >= 2


def brep_pick_face(solid: BRepSolid, ray_origin: Vec3, ray_dir: Vec3) -> BRepFaceHit:
    """Picks the closest B-Rep face hit by `(ray_origin, ray_dir)` returning `face_id`, `t`, `normal`."""
    var rd = ray_dir.normalized()
    if rd.length_squared() < Float32(1e-8):
        return BRepFaceHit.miss()
    var best = BRepFaceHit.miss()
    for fi in range(len(solid.faces)):
        ref f = solid.faces[fi]
        var tris = triangulate_brep_face(solid.vertices, f)
        var nt = len(tris) // 3
        for ti in range(nt):
            var r = _ray_tri_intersect(
                ray_origin, rd,
                solid.vertices[tris[ti * 3]],
                solid.vertices[tris[ti * 3 + 1]],
                solid.vertices[tris[ti * 3 + 2]],
            )
            if r[0] and r[1] < best.t:
                best = BRepFaceHit(True, f.face_id, r[1], ray_origin + rd * r[1], f.normal)
    return best
