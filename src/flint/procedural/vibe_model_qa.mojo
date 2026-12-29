"""Pure-Mojo 1.3 Dual-Track Quad-Mesh, Rear-Profile, Pose Rigidity & Studio Camera Lock QA (`flint.procedural.vibe_model_qa`).

Clean-room Pure-Mojo implementation inspired by OpenVibeModel's dual-track aesthetic &
technical review architecture:
  1. Tri-state (`pass` / `fail` / `degraded`) Quad-Mesh Technical Auditor (`audit_quad_mesh`):
     - All 10 hard defects: `isolated_vertices`, `wire_edges`, `nonmanifold_surface_vertices`,
       `multi_face_edges`, `inconsistent_winding_edges`, `reused_vertex_set_faces`,
       `short_edges`, `tiny_faces`, per-island 3-ray parity `inverted_shells`, and
       BVH `same_island_self_intersections` vs `cross_island_intersections`.
     - Quad topology & pole valence histogram (3 / 4 / 5 / 6+ poles), quad/tri/n-gon ratio,
       bilateral X-symmetry max error, and protected-region drift audit.
     - Honest `degraded` verdict whenever triangle budget overflows or parity rays are ambiguous.
  2. Rear-Profile `+Y` Silhouette Envelope Auditor (`audit_rear_profile`):
     - Projects head + hair triangles along world Z and audits backmost `+Y` ownership across X
       stations to catch skull poke-through / bald-spot leaks.
  3. Pose, Rigidity & Contact-Interval Auditor (`audit_pose_rigidity`):
     - Single-bone rigid-island edge-drift (`--check-rigid`), contact-interval foot-slide and
       floor penetration, parent-relative joint-angle limits, and dependency-graph cycle check.
  4. Aesthetic Multi-Focal Studio & Cross-Round Camera Framing Lock (`fit_view_ndc`):
     - `300mm`/`150mm`/`120mm`/`85mm`/`50mm`/`ortho` presets, iterative vertex-accurate NDC
       `fit_view` framing (zero 3/4 AABB clipping), deterministic `parts_color` ID palette,
       bottom-aligned orthographic ground line, and `ovm-board` `workspace.json` export.
"""

from std.collections import Dict, List
from std.math import abs, cos, isfinite, sin, sqrt, tan
from std.pathlib import Path

from flint.core.math import Vec3
from flint.procedural.subd import SubdCage


comptime VIBE_PI: Float64 = 3.14159265358979323846
comptime VIBE_VERDICT_PASS: String = "pass"
comptime VIBE_VERDICT_FAIL: String = "fail"
comptime VIBE_VERDICT_DEGRADED: String = "degraded"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _vibe_undir_edge(a: Int, b: Int) -> UInt64:
    var lo = UInt64(a) if a < b else UInt64(b)
    var hi = UInt64(b) if a < b else UInt64(a)
    return (lo << 32) | hi


def _vibe_dir_edge(a: Int, b: Int) -> UInt64:
    return (UInt64(a) << 32) | UInt64(b)


def _vibe_json_bool(v: Bool) -> String:
    return "true" if v else "false"


def _vibe_json_str(s: String) -> String:
    var out = String('"')
    var n = s.byte_length()
    for i in range(n):
        var ch = String(s[byte=i])
        if ch == '"':
            out += '\\"'
        elif ch == "\\":
            out += "\\\\"
        elif ch == "\n":
            out += "\\n"
        elif ch == "\r":
            out += "\\r"
        elif ch == "\t":
            out += "\\t"
        else:
            out += ch
    out += '"'
    return out^


def _vibe_f64_str(x: Float64) -> String:
    if not isfinite(x):
        return "0.0"
    var scaled = Int(x * 100000.0 + (0.5 if x >= 0.0 else -0.5))
    var neg = scaled < 0
    var mag = -scaled if neg else scaled
    var whole = mag // 100000
    var frac = mag % 100000
    var fstr = String(frac)
    while fstr.byte_length() < 5:
        var padded = String("0") + fstr
        fstr = padded^
    var prefix = "-" if neg and (whole > 0 or frac > 0) else ""
    return prefix + String(whole) + "." + fstr


def _vibe_dot(a: Vec3, b: Vec3) -> Float64:
    return Float64(a.x) * Float64(b.x) + Float64(a.y) * Float64(b.y) + Float64(a.z) * Float64(b.z)


def _vibe_cross(a: Vec3, b: Vec3) -> Vec3:
    var ax = Float64(a.x)
    var ay = Float64(a.y)
    var az = Float64(a.z)
    var bx = Float64(b.x)
    var by = Float64(b.y)
    var bz = Float64(b.z)
    return Vec3(
        Float32(ay * bz - az * by),
        Float32(az * bx - ax * bz),
        Float32(ax * by - ay * bx),
    )


def _vibe_len(v: Vec3) -> Float64:
    return sqrt(_vibe_dot(v, v))


def _vibe_norm(v: Vec3) -> Vec3:
    var l = _vibe_len(v)
    if l <= 1e-12:
        return Vec3(0.0, 0.0, 0.0)
    var inv = Float32(1.0 / l)
    return Vec3(v.x * inv, v.y * inv, v.z * inv)


def _vibe_sort_ints(mut vals: List[Int]):
    var n = len(vals)
    for i in range(1, n):
        var key = vals[i]
        var j = i - 1
        while j >= 0 and vals[j] > key:
            vals[j + 1] = vals[j]
            j -= 1
        vals[j + 1] = key


def _vibe_sorted_face_key(verts: List[Int], start: Int, count: Int) -> String:
    var tmp = List[Int]()
    for i in range(count):
        tmp.append(verts[start + i])
    _vibe_sort_ints(tmp)
    var key = String("")
    for i in range(len(tmp)):
        if i > 0:
            key += ","
        key += String(tmp[i])
    return key^


# ---------------------------------------------------------------------------
# 1. Polygon / Quad-Mesh Container + SubdCage Bridge
# ---------------------------------------------------------------------------

struct VibePolyMesh(Copyable, Movable):
    """Arbitrary-polygon mesh (quads, tris, n-gons) with group IDs, wire edges, and protected tags."""
    var name: String
    var positions: List[Vec3]
    var face_offsets: List[Int]
    var face_verts: List[Int]
    var face_group: List[Int]
    var wire_edges: List[Int]          # flat pairs [u0, v0, u1, v1, ...]
    var protected_verts: List[Int]     # indices locked across modeling rounds

    def __init__(out self, name: String = "character_mesh"):
        self.name = name
        self.positions = List[Vec3]()
        self.face_offsets = List[Int]()
        self.face_offsets.append(0)
        self.face_verts = List[Int]()
        self.face_group = List[Int]()
        self.wire_edges = List[Int]()
        self.protected_verts = List[Int]()

    def num_verts(self) -> Int:
        return len(self.positions)

    def num_faces(self) -> Int:
        return len(self.face_group)

    def add_vert(mut self, p: Vec3) -> Int:
        var idx = len(self.positions)
        self.positions.append(p)
        return idx

    def add_tri(mut self, v0: Int, v1: Int, v2: Int, group: Int = 0):
        self.face_verts.append(v0)
        self.face_verts.append(v1)
        self.face_verts.append(v2)
        self.face_offsets.append(len(self.face_verts))
        self.face_group.append(group)

    def add_quad(mut self, v0: Int, v1: Int, v2: Int, v3: Int, group: Int = 0):
        self.face_verts.append(v0)
        self.face_verts.append(v1)
        self.face_verts.append(v2)
        self.face_verts.append(v3)
        self.face_offsets.append(len(self.face_verts))
        self.face_group.append(group)

    def add_ngon(mut self, verts: List[Int], group: Int = 0):
        for i in range(len(verts)):
            self.face_verts.append(verts[i])
        self.face_offsets.append(len(self.face_verts))
        self.face_group.append(group)

    def add_wire_edge(mut self, u: Int, v: Int):
        self.wire_edges.append(u)
        self.wire_edges.append(v)

    def mark_protected(mut self, v_idx: Int):
        self.protected_verts.append(v_idx)


def poly_mesh_from_subd_cage(cage: SubdCage, name: String = "subd_cage") -> VibePolyMesh:
    """Convert any Flint `SubdCage` directly into a `VibePolyMesh` for technical audit."""
    var m = VibePolyMesh(name)
    for i in range(len(cage.positions)):
        m.positions.append(cage.positions[i])
    m.face_offsets = cage.face_offsets.copy()
    m.face_verts = cage.face_verts.copy()
    m.face_group = cage.face_group.copy()
    return m^


def _append_closed_quad_box(
    mut mesh: VibePolyMesh,
    center: Vec3,
    half: Vec3,
    group: Int,
    invert: Bool = False,
) -> Int:
    """Append an outward-wound closed 6-quad box (or inverted if `invert=True`). Returns first vert index."""
    var b = mesh.num_verts()
    var cx = center.x
    var cy = center.y
    var cz = center.z
    var hx = half.x
    var hy = half.y
    var hz = half.z
    _ = mesh.add_vert(Vec3(cx - hx, cy - hy, cz - hz))  # 0
    _ = mesh.add_vert(Vec3(cx + hx, cy - hy, cz - hz))  # 1
    _ = mesh.add_vert(Vec3(cx + hx, cy + hy, cz - hz))  # 2
    _ = mesh.add_vert(Vec3(cx - hx, cy + hy, cz - hz))  # 3
    _ = mesh.add_vert(Vec3(cx - hx, cy - hy, cz + hz))  # 4
    _ = mesh.add_vert(Vec3(cx + hx, cy - hy, cz + hz))  # 5
    _ = mesh.add_vert(Vec3(cx + hx, cy + hy, cz + hz))  # 6
    _ = mesh.add_vert(Vec3(cx - hx, cy + hy, cz + hz))  # 7

    if not invert:
        mesh.add_quad(b + 0, b + 3, b + 2, b + 1, group)  # -Z
        mesh.add_quad(b + 4, b + 5, b + 6, b + 7, group)  # +Z
        mesh.add_quad(b + 0, b + 1, b + 5, b + 4, group)  # -Y
        mesh.add_quad(b + 3, b + 7, b + 6, b + 2, group)  # +Y
        mesh.add_quad(b + 0, b + 4, b + 7, b + 3, group)  # -X
        mesh.add_quad(b + 1, b + 2, b + 6, b + 5, group)  # +X
    else:
        mesh.add_quad(b + 0, b + 1, b + 2, b + 3, group)
        mesh.add_quad(b + 4, b + 7, b + 6, b + 5, group)
        mesh.add_quad(b + 0, b + 4, b + 5, b + 1, group)
        mesh.add_quad(b + 3, b + 2, b + 6, b + 7, group)
        mesh.add_quad(b + 0, b + 3, b + 7, b + 4, group)
        mesh.add_quad(b + 1, b + 5, b + 6, b + 2, group)
    return b


def _append_closed_quad_ellipsoid(
    mut mesh: VibePolyMesh,
    center: Vec3,
    radii: Vec3,
    subdiv_rings: Int,
    group: Int,
    invert: Bool = False,
) -> Int:
    """Append an outward-wound all-quad cube-sphere ellipsoid (clean 8-pole quad topology, bilaterally symmetric in X)."""
    var n = subdiv_rings if subdiv_rings >= 2 else 2
    var base = mesh.num_verts()
    # Map 6 cube faces with shared grid vertices via quantized lookup
    var key_to_idx = Dict[String, Int]()

    def _get_or_add(
        mut m: VibePolyMesh,
        mut table: Dict[String, Int],
        gx: Int,
        gy: Int,
        gz: Int,
        n_steps: Int,
        c: Vec3,
        r: Vec3,
    ) -> Int:
        var k = String(gx) + ":" + String(gy) + ":" + String(gz)
        var existing = table.get(k)
        if existing:
            return existing.value()
        var fx = (Float64(gx) / Float64(n_steps)) * 2.0 - 1.0
        var fy = (Float64(gy) / Float64(n_steps)) * 2.0 - 1.0
        var fz = (Float64(gz) / Float64(n_steps)) * 2.0 - 1.0
        # Spherified cube projection for uniform quad density
        var x2 = fx * fx
        var y2 = fy * fy
        var z2 = fz * fz
        var sx = fx * sqrt(max(0.0, 1.0 - y2 * 0.5 - z2 * 0.5 + (y2 * z2) / 3.0))
        var sy = fy * sqrt(max(0.0, 1.0 - z2 * 0.5 - x2 * 0.5 + (z2 * x2) / 3.0))
        var sz = fz * sqrt(max(0.0, 1.0 - x2 * 0.5 - y2 * 0.5 + (x2 * y2) / 3.0))
        var p = Vec3(
            Float32(Float64(c.x) + sx * Float64(r.x)),
            Float32(Float64(c.y) + sy * Float64(r.y)),
            Float32(Float64(c.z) + sz * Float64(r.z)),
        )
        var idx = m.add_vert(p)
        table[k] = idx
        return idx

    # 6 faces of the cube with outward CCW winding
    # Face 0: +Z (gz = n), i in X, j in Y
    for i in range(n):
        for j in range(n):
            var v0 = _get_or_add(mesh, key_to_idx, i, j, n, n, center, radii)
            var v1 = _get_or_add(mesh, key_to_idx, i + 1, j, n, n, center, radii)
            var v2 = _get_or_add(mesh, key_to_idx, i + 1, j + 1, n, n, center, radii)
            var v3 = _get_or_add(mesh, key_to_idx, i, j + 1, n, n, center, radii)
            if not invert:
                mesh.add_quad(v0, v1, v2, v3, group)
            else:
                mesh.add_quad(v0, v3, v2, v1, group)
    # Face 1: -Z (gz = 0)
    for i in range(n):
        for j in range(n):
            var v0 = _get_or_add(mesh, key_to_idx, i, j, 0, n, center, radii)
            var v1 = _get_or_add(mesh, key_to_idx, i, j + 1, 0, n, center, radii)
            var v2 = _get_or_add(mesh, key_to_idx, i + 1, j + 1, 0, n, center, radii)
            var v3 = _get_or_add(mesh, key_to_idx, i + 1, j, 0, n, center, radii)
            if not invert:
                mesh.add_quad(v0, v1, v2, v3, group)
            else:
                mesh.add_quad(v0, v3, v2, v1, group)
    # Face 2: +Y (gy = n)
    for i in range(n):
        for k in range(n):
            var v0 = _get_or_add(mesh, key_to_idx, i, n, k, n, center, radii)
            var v1 = _get_or_add(mesh, key_to_idx, i, n, k + 1, n, center, radii)
            var v2 = _get_or_add(mesh, key_to_idx, i + 1, n, k + 1, n, center, radii)
            var v3 = _get_or_add(mesh, key_to_idx, i + 1, n, k, n, center, radii)
            if not invert:
                mesh.add_quad(v0, v1, v2, v3, group)
            else:
                mesh.add_quad(v0, v3, v2, v1, group)
    # Face 3: -Y (gy = 0)
    for i in range(n):
        for k in range(n):
            var v0 = _get_or_add(mesh, key_to_idx, i, 0, k, n, center, radii)
            var v1 = _get_or_add(mesh, key_to_idx, i + 1, 0, k, n, center, radii)
            var v2 = _get_or_add(mesh, key_to_idx, i + 1, 0, k + 1, n, center, radii)
            var v3 = _get_or_add(mesh, key_to_idx, i, 0, k + 1, n, center, radii)
            if not invert:
                mesh.add_quad(v0, v1, v2, v3, group)
            else:
                mesh.add_quad(v0, v3, v2, v1, group)
    # Face 4: +X (gx = n)
    for j in range(n):
        for k in range(n):
            var v0 = _get_or_add(mesh, key_to_idx, n, j, k, n, center, radii)
            var v1 = _get_or_add(mesh, key_to_idx, n, j + 1, k, n, center, radii)
            var v2 = _get_or_add(mesh, key_to_idx, n, j + 1, k + 1, n, center, radii)
            var v3 = _get_or_add(mesh, key_to_idx, n, j, k + 1, n, center, radii)
            if not invert:
                mesh.add_quad(v0, v1, v2, v3, group)
            else:
                mesh.add_quad(v0, v3, v2, v1, group)
    # Face 5: -X (gx = 0)
    for j in range(n):
        for k in range(n):
            var v0 = _get_or_add(mesh, key_to_idx, 0, j, k, n, center, radii)
            var v1 = _get_or_add(mesh, key_to_idx, 0, j, k + 1, n, center, radii)
            var v2 = _get_or_add(mesh, key_to_idx, 0, j + 1, k + 1, n, center, radii)
            var v3 = _get_or_add(mesh, key_to_idx, 0, j + 1, k, n, center, radii)
            if not invert:
                mesh.add_quad(v0, v1, v2, v3, group)
            else:
                mesh.add_quad(v0, v3, v2, v1, group)
    return base


def build_clean_quad_character_bust() -> VibePolyMesh:
    """Build a clean, watertight, bilaterally symmetric all-quad character bust assembly:
    - Group 0: Head (spherified all-quad cranium)
    - Group 1: Hair Volume (+Y rear cap enveloping back of head cleanly)
    - Group 2: Neck & Collar Torso
    - Group 3: Rigid Emblem / Accessory Plate (separate island)
    Marks front facial vertices as protected across rounds.
    """
    var m = VibePolyMesh("flint_vibe_bust")
    # Group 0: Head centered at (0, 0, 1.55)
    var head_base = _append_closed_quad_ellipsoid(
        m, Vec3(0.0, 0.0, 1.55), Vec3(0.105, 0.120, 0.135), 4, 0, False
    )
    var head_end = m.num_verts()
    # Mark facial front (-Y) vertices as protected region
    for vi in range(head_base, head_end):
        if m.positions[vi].y < Float32(-0.04):
            m.mark_protected(vi)

    # Group 1: Hair shell positioned cleanly behind & above cranium (+Y rear silhouette coverage)
    _ = _append_closed_quad_ellipsoid(
        m, Vec3(0.0, 0.055, 1.575), Vec3(0.122, 0.095, 0.145), 4, 1, False
    )

    # Group 2: Neck + Shoulder Collar below head
    _ = _append_closed_quad_box(
        m, Vec3(0.0, 0.0, 1.32), Vec3(0.140, 0.085, 0.070), 2, False
    )

    # Group 3: Rigid chest emblem accessory cleanly separated in front (-Y)
    _ = _append_closed_quad_box(
        m, Vec3(0.0, -0.105, 1.32), Vec3(0.032, 0.008, 0.024), 3, False
    )
    return m^


# ---------------------------------------------------------------------------
# 2. Internal BVH & Ray/Triangle Geometry for Parity & Self-Intersection
# ---------------------------------------------------------------------------

struct _AuditTri(Copyable, ImplicitlyCopyable, Movable):
    var i0: Int
    var i1: Int
    var i2: Int
    var face_idx: Int
    var island_idx: Int
    var bmin: Vec3
    var bmax: Vec3
    var centroid: Vec3

    def __init__(
        out self,
        i0: Int,
        i1: Int,
        i2: Int,
        face_idx: Int,
        island_idx: Int,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
    ):
        self.i0 = i0
        self.i1 = i1
        self.i2 = i2
        self.face_idx = face_idx
        self.island_idx = island_idx
        self.bmin = Vec3(
            min(p0.x, min(p1.x, p2.x)),
            min(p0.y, min(p1.y, p2.y)),
            min(p0.z, min(p1.z, p2.z)),
        )
        self.bmax = Vec3(
            max(p0.x, max(p1.x, p2.x)),
            max(p0.y, max(p1.y, p2.y)),
            max(p0.z, max(p1.z, p2.z)),
        )
        self.centroid = Vec3(
            (p0.x + p1.x + p2.x) * Float32(1.0 / 3.0),
            (p0.y + p1.y + p2.y) * Float32(1.0 / 3.0),
            (p0.z + p1.z + p2.z) * Float32(1.0 / 3.0),
        )


struct _VibeBvhNode(Copyable, ImplicitlyCopyable, Movable):
    var bmin: Vec3
    var bmax: Vec3
    var left: Int
    var right: Int
    var start: Int
    var count: Int

    def __init__(out self):
        self.bmin = Vec3(0.0, 0.0, 0.0)
        self.bmax = Vec3(0.0, 0.0, 0.0)
        self.left = -1
        self.right = -1
        self.start = 0
        self.count = 0


struct _VibeBvh(Movable):
    var nodes: List[_VibeBvhNode]
    var order: List[Int]

    def __init__(out self):
        self.nodes = List[_VibeBvhNode]()
        self.order = List[Int]()

    def build(mut self, tris: List[_AuditTri]):
        self.nodes.clear()
        self.order.clear()
        var n = len(tris)
        if n == 0:
            return
        for i in range(n):
            self.order.append(i)
        _ = self._build_range(tris, 0, n)

    def _build_range(mut self, tris: List[_AuditTri], start: Int, count: Int) -> Int:
        var node_idx = len(self.nodes)
        var node = _VibeBvhNode()
        var first = tris[self.order[start]]
        var bmin = first.bmin
        var bmax = first.bmax
        var cmin = first.centroid
        var cmax = first.centroid
        for k in range(1, count):
            var t = tris[self.order[start + k]]
            bmin = Vec3(min(bmin.x, t.bmin.x), min(bmin.y, t.bmin.y), min(bmin.z, t.bmin.z))
            bmax = Vec3(max(bmax.x, t.bmax.x), max(bmax.y, t.bmax.y), max(bmax.z, t.bmax.z))
            cmin = Vec3(min(cmin.x, t.centroid.x), min(cmin.y, t.centroid.y), min(cmin.z, t.centroid.z))
            cmax = Vec3(max(cmax.x, t.centroid.x), max(cmax.y, t.centroid.y), max(cmax.z, t.centroid.z))
        node.bmin = bmin
        node.bmax = bmax
        self.nodes.append(node)
        if count <= 8:
            self.nodes[node_idx].start = start
            self.nodes[node_idx].count = count
            return node_idx
        var ex = cmax.x - cmin.x
        var ey = cmax.y - cmin.y
        var ez = cmax.z - cmin.z
        var axis = 0
        var mid = (cmin.x + cmax.x) * Float32(0.5)
        if ey >= ex and ey >= ez:
            axis = 1
            mid = (cmin.y + cmax.y) * Float32(0.5)
        elif ez >= ex and ez >= ey:
            axis = 2
            mid = (cmin.z + cmax.z) * Float32(0.5)

        var i = start
        var j = start + count - 1
        while i <= j:
            var c = tris[self.order[i]].centroid
            var v = c.x if axis == 0 else (c.y if axis == 1 else c.z)
            if v <= mid:
                i += 1
            else:
                var tmp = self.order[i]
                self.order[i] = self.order[j]
                self.order[j] = tmp
                j -= 1
        var left_count = i - start
        if left_count == 0 or left_count == count:
            left_count = count // 2
        var left_id = self._build_range(tris, start, left_count)
        var right_id = self._build_range(tris, start + left_count, count - left_count)
        self.nodes[node_idx].left = left_id
        self.nodes[node_idx].right = right_id
        return node_idx


def _aabb_overlap(amin: Vec3, amax: Vec3, bmin: Vec3, bmax: Vec3) -> Bool:
    return (
        amin.x <= bmax.x
        and amax.x >= bmin.x
        and amin.y <= bmax.y
        and amax.y >= bmin.y
        and amin.z <= bmax.z
        and amax.z >= bmin.z
    )


def _ray_tri_hit(
    orig: Vec3,
    dir: Vec3,
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
) -> Int:
    """Möller-Trumbore ray-triangle test returning:
    0 = miss, 1 = clean interior hit (t > 1e-6), 2 = grazing/edge-vertex ambiguous hit.
    """
    var e1 = v1 - v0
    var e2 = v2 - v0
    var h = _vibe_cross(dir, e2)
    var a = _vibe_dot(e1, h)
    if abs(a) < 1e-10:
        return 0
    var f = 1.0 / a
    var s = orig - v0
    var u = f * _vibe_dot(s, h)
    if u < -1e-6 or u > 1.0 + 1e-6:
        return 0
    var q = _vibe_cross(s, e1)
    var v = f * _vibe_dot(dir, q)
    if v < -1e-6 or u + v > 1.0 + 1e-6:
        return 0
    var t = f * _vibe_dot(e2, q)
    if t <= 1e-6:
        return 0
    if u < 1e-5 or v < 1e-5 or (u + v) > 1.0 - 1e-5:
        return 2
    return 1


def _seg_tri_intersect(a: Vec3, b: Vec3, v0: Vec3, v1: Vec3, v2: Vec3) -> Bool:
    var dir = b - a
    var e1 = v1 - v0
    var e2 = v2 - v0
    var h = _vibe_cross(dir, e2)
    var det = _vibe_dot(e1, h)
    if abs(det) < 1e-10:
        return False
    var inv = 1.0 / det
    var s = a - v0
    var u = inv * _vibe_dot(s, h)
    if u < 1e-5 or u > 1.0 - 1e-5:
        return False
    var q = _vibe_cross(s, e1)
    var v = inv * _vibe_dot(dir, q)
    if v < 1e-5 or u + v > 1.0 - 1e-5:
        return False
    var t = inv * _vibe_dot(e2, q)
    return t > 1e-5 and t < 1.0 - 1e-5


def _tris_intersect(
    p0: Vec3,
    p1: Vec3,
    p2: Vec3,
    q0: Vec3,
    q1: Vec3,
    q2: Vec3,
) -> Bool:
    if _seg_tri_intersect(p0, p1, q0, q1, q2):
        return True
    if _seg_tri_intersect(p1, p2, q0, q1, q2):
        return True
    if _seg_tri_intersect(p2, p0, q0, q1, q2):
        return True
    if _seg_tri_intersect(q0, q1, p0, p1, p2):
        return True
    if _seg_tri_intersect(q1, q2, p0, p1, p2):
        return True
    if _seg_tri_intersect(q2, q0, p0, p1, p2):
        return True
    return False


# ---------------------------------------------------------------------------
# 3. Tri-State Quad-Mesh Technical Auditor (`check_quad_mesh` parity)
# ---------------------------------------------------------------------------

struct QuadMeshAuditReport(Copyable, Movable):
    """Honest tri-state (`pass` / `fail` / `degraded`) quad-mesh technical audit report."""
    var mesh_name: String
    var verdict: String
    var degrade_reason: String
    var vertex_count: Int
    var face_count: Int
    var island_count: Int
    # Polygon distribution
    var quad_count: Int
    var tri_count: Int
    var ngon_count: Int
    var quad_ratio: Float64
    # 10 Hard Defects
    var isolated_vertices: Int
    var wire_edges: Int
    var nonmanifold_surface_vertices: Int
    var multi_face_edges: Int
    var inconsistent_winding_edges: Int
    var reused_vertex_set_faces: Int
    var short_edges: Int
    var tiny_faces: Int
    var inverted_shells: Int
    var same_island_self_intersections: Int
    # Nuanced topology & shell metrics
    var internal_cavity_shells: Int
    var cross_island_intersections: Int
    var ambiguous_parity_islands: Int
    var bvh_budget_exceeded: Bool
    var boundary_edges: Int
    # Pole valence distribution (interior manifold vertices)
    var valence_3_poles: Int
    var valence_4_regular: Int
    var valence_5_poles: Int
    var valence_6plus_poles: Int
    # Symmetry & Protected Region Lock
    var symmetry_max_error_mm: Float64
    var protected_region_drift_mm: Float64
    var hard_defect_total: Int

    def __init__(out self, mesh_name: String = ""):
        self.mesh_name = mesh_name
        self.verdict = VIBE_VERDICT_PASS
        self.degrade_reason = ""
        self.vertex_count = 0
        self.face_count = 0
        self.island_count = 0
        self.quad_count = 0
        self.tri_count = 0
        self.ngon_count = 0
        self.quad_ratio = 0.0
        self.isolated_vertices = 0
        self.wire_edges = 0
        self.nonmanifold_surface_vertices = 0
        self.multi_face_edges = 0
        self.inconsistent_winding_edges = 0
        self.reused_vertex_set_faces = 0
        self.short_edges = 0
        self.tiny_faces = 0
        self.inverted_shells = 0
        self.same_island_self_intersections = 0
        self.internal_cavity_shells = 0
        self.cross_island_intersections = 0
        self.ambiguous_parity_islands = 0
        self.bvh_budget_exceeded = False
        self.boundary_edges = 0
        self.valence_3_poles = 0
        self.valence_4_regular = 0
        self.valence_5_poles = 0
        self.valence_6plus_poles = 0
        self.symmetry_max_error_mm = 0.0
        self.protected_region_drift_mm = 0.0
        self.hard_defect_total = 0

    def to_json(self) -> String:
        return (
            '{"mesh_name":' + _vibe_json_str(self.mesh_name)
            + ',"verdict":' + _vibe_json_str(self.verdict)
            + ',"degrade_reason":' + _vibe_json_str(self.degrade_reason)
            + ',"vertex_count":' + String(self.vertex_count)
            + ',"face_count":' + String(self.face_count)
            + ',"island_count":' + String(self.island_count)
            + ',"quad_count":' + String(self.quad_count)
            + ',"tri_count":' + String(self.tri_count)
            + ',"ngon_count":' + String(self.ngon_count)
            + ',"quad_ratio":' + _vibe_f64_str(self.quad_ratio)
            + ',"hard_defects":{'
            + '"isolated_vertices":' + String(self.isolated_vertices)
            + ',"wire_edges":' + String(self.wire_edges)
            + ',"nonmanifold_surface_vertices":' + String(self.nonmanifold_surface_vertices)
            + ',"multi_face_edges":' + String(self.multi_face_edges)
            + ',"inconsistent_winding_edges":' + String(self.inconsistent_winding_edges)
            + ',"reused_vertex_set_faces":' + String(self.reused_vertex_set_faces)
            + ',"short_edges":' + String(self.short_edges)
            + ',"tiny_faces":' + String(self.tiny_faces)
            + ',"inverted_shells":' + String(self.inverted_shells)
            + ',"same_island_self_intersections":' + String(self.same_island_self_intersections)
            + '},"hard_defect_total":' + String(self.hard_defect_total)
            + ',"internal_cavity_shells":' + String(self.internal_cavity_shells)
            + ',"cross_island_intersections":' + String(self.cross_island_intersections)
            + ',"ambiguous_parity_islands":' + String(self.ambiguous_parity_islands)
            + ',"bvh_budget_exceeded":' + _vibe_json_bool(self.bvh_budget_exceeded)
            + ',"boundary_edges":' + String(self.boundary_edges)
            + ',"poles":{'
            + '"valence_3":' + String(self.valence_3_poles)
            + ',"valence_4_regular":' + String(self.valence_4_regular)
            + ',"valence_5":' + String(self.valence_5_poles)
            + ',"valence_6plus":' + String(self.valence_6plus_poles)
            + '},"symmetry_max_error_mm":' + _vibe_f64_str(self.symmetry_max_error_mm)
            + ',"protected_region_drift_mm":' + _vibe_f64_str(self.protected_region_drift_mm)
            + "}"
        )


def audit_quad_mesh(
    mesh: VibePolyMesh,
    short_edge_tol: Float64 = 1e-4,
    tiny_face_tol: Float64 = 1e-8,
    bvh_tri_budget: Int = 60000,
    min_island_verts: Int = 4,
    reference_positions: List[Vec3] = List[Vec3](),
) -> QuadMeshAuditReport:
    """Run OpenVibeModel-parity tri-state technical quad-mesh audit on `mesh`."""
    var rep = QuadMeshAuditReport(mesh.name)
    var nv = mesh.num_verts()
    var nf = mesh.num_faces()
    rep.vertex_count = nv
    rep.face_count = nf
    if nv == 0 or nf == 0:
        rep.verdict = VIBE_VERDICT_DEGRADED
        rep.degrade_reason = "empty_mesh"
        return rep^

    # 1. Per-vertex usage, edge incidence, face vertex sets, short edges, tiny faces
    var vert_in_face = List[Int](length=nv, fill=0)
    var vert_in_wire = List[Int](length=nv, fill=0)
    var vert_faces = List[List[Int]]()
    for _ in range(nv):
        vert_faces.append(List[Int]())

    var edge_face_list = Dict[UInt64, List[Int]]()
    var dir_edge_count = Dict[UInt64, Int]()
    var unique_edges = Dict[UInt64, Int]()
    var seen_face_sets = Dict[String, Int]()

    for f in range(nf):
        var s = mesh.face_offsets[f]
        var e = mesh.face_offsets[f + 1]
        var deg = e - s
        if deg == 4:
            rep.quad_count += 1
        elif deg == 3:
            rep.tri_count += 1
        elif deg > 4:
            rep.ngon_count += 1

        # Reused vertex-set faces
        var fkey = _vibe_sorted_face_key(mesh.face_verts, s, deg)
        var fcnt = seen_face_sets.get(fkey)
        if fcnt:
            rep.reused_vertex_set_faces += 1
            seen_face_sets[fkey] = fcnt.value() + 1
        else:
            seen_face_sets[fkey] = 1

        # Polygon area via fan from v0
        var area = Float64(0.0)
        if deg >= 3:
            var p0 = mesh.positions[mesh.face_verts[s]]
            for k in range(1, deg - 1):
                var p1 = mesh.positions[mesh.face_verts[s + k]]
                var p2 = mesh.positions[mesh.face_verts[s + k + 1]]
                area += 0.5 * _vibe_len(_vibe_cross(p1 - p0, p2 - p0))
        if area < tiny_face_tol:
            rep.tiny_faces += 1

        for k in range(deg):
            var u = mesh.face_verts[s + k]
            var v = mesh.face_verts[s + ((k + 1) % deg)]
            vert_in_face[u] += 1
            vert_faces[u].append(f)

            var ukey = _vibe_undir_edge(u, v)
            if not unique_edges.get(ukey):
                unique_edges[ukey] = 1
                var elen = _vibe_len(mesh.positions[v] - mesh.positions[u])
                if elen < short_edge_tol:
                    rep.short_edges += 1

            var flist_opt = edge_face_list.get(ukey)
            if flist_opt:
                var flist = flist_opt.value().copy()
                flist.append(f)
                edge_face_list[ukey] = flist^
            else:
                var flist = List[Int]()
                flist.append(f)
                edge_face_list[ukey] = flist^

            var dkey = _vibe_dir_edge(u, v)
            var dcnt = dir_edge_count.get(dkey)
            dir_edge_count[dkey] = (dcnt.value() + 1) if dcnt else 1

    rep.quad_ratio = Float64(rep.quad_count) / Float64(nf)

    # Wire edges (loose edges not belonging to any face)
    var nw = len(mesh.wire_edges) // 2
    for wi in range(nw):
        var wu = mesh.wire_edges[wi * 2]
        var wv = mesh.wire_edges[wi * 2 + 1]
        if wu >= 0 and wu < nv:
            vert_in_wire[wu] += 1
        if wv >= 0 and wv < nv:
            vert_in_wire[wv] += 1
        if not unique_edges.get(_vibe_undir_edge(wu, wv)):
            rep.wire_edges += 1

    # Isolated vertices
    for vi in range(nv):
        if vert_in_face[vi] == 0 and vert_in_wire[vi] == 0:
            rep.isolated_vertices += 1

    # Multi-face edges, boundary edges, and inconsistent winding edges
    var vert_unique_deg = List[Int](length=nv, fill=0)
    var vert_on_boundary = List[Bool](length=nv, fill=False)
    for item in edge_face_list.items():
        var ukey = item.key
        var flist = item.value.copy()
        var u = Int(ukey >> 32)
        var v = Int(ukey & UInt64(0xFFFFFFFF))
        vert_unique_deg[u] += 1
        vert_unique_deg[v] += 1
        if len(flist) == 1:
            rep.boundary_edges += 1
            vert_on_boundary[u] = True
            vert_on_boundary[v] = True
        elif len(flist) > 2:
            rep.multi_face_edges += 1
        elif len(flist) == 2:
            var c_uv = dir_edge_count.get(_vibe_dir_edge(u, v))
            var c_vu = dir_edge_count.get(_vibe_dir_edge(v, u))
            var nuv = c_uv.value() if c_uv else 0
            var nvu = c_vu.value() if c_vu else 0
            if nuv == 2 or nvu == 2:
                rep.inconsistent_winding_edges += 1

    # Non-manifold surface vertices (incident faces fail to form a single edge-connected fan)
    for vi in range(nv):
        var inc = vert_faces[vi].copy()
        if len(inc) <= 1:
            continue
        # BFS over incident faces connected by an edge touching vi
        var visited = List[Bool](length=len(inc), fill=False)
        var queue = List[Int]()
        visited[0] = True
        queue.append(0)
        var head = 0
        while head < len(queue):
            var cur_idx = queue[head]
            head += 1
            var f_cur = inc[cur_idx]
            var s0 = mesh.face_offsets[f_cur]
            var e0 = mesh.face_offsets[f_cur + 1]
            var d0 = e0 - s0
            for k in range(d0):
                var a = mesh.face_verts[s0 + k]
                var b = mesh.face_verts[s0 + ((k + 1) % d0)]
                if a != vi and b != vi:
                    continue
                var flist_opt = edge_face_list.get(_vibe_undir_edge(a, b))
                if not flist_opt:
                    continue
                var flist = flist_opt.value().copy()
                for fi in range(len(flist)):
                    var nb_f = flist[fi]
                    for m_idx in range(len(inc)):
                        if not visited[m_idx] and inc[m_idx] == nb_f:
                            visited[m_idx] = True
                            queue.append(m_idx)
        if len(queue) < len(inc):
            rep.nonmanifold_surface_vertices += 1
        elif not vert_on_boundary[vi]:
            var deg = vert_unique_deg[vi]
            if deg == 3:
                rep.valence_3_poles += 1
            elif deg == 4:
                rep.valence_4_regular += 1
            elif deg == 5:
                rep.valence_5_poles += 1
            elif deg >= 6:
                rep.valence_6plus_poles += 1

    # 2. Extract edge-connected face islands
    var face_island = List[Int](length=nf, fill=-1)
    var island_faces = List[List[Int]]()
    var island_vert_counts = List[Int]()
    var island_is_closed = List[Bool]()

    for seed in range(nf):
        if face_island[seed] != -1:
            continue
        var isl_id = len(island_faces)
        var q = List[Int]()
        q.append(seed)
        face_island[seed] = isl_id
        var qh = 0
        var f_group = List[Int]()
        var iverts = Dict[Int, Int]()
        var closed = True
        while qh < len(q):
            var f = q[qh]
            qh += 1
            f_group.append(f)
            var s = mesh.face_offsets[f]
            var e = mesh.face_offsets[f + 1]
            var d = e - s
            for k in range(d):
                var u = mesh.face_verts[s + k]
                var v = mesh.face_verts[s + ((k + 1) % d)]
                iverts[u] = 1
                var flist_opt = edge_face_list.get(_vibe_undir_edge(u, v))
                if not flist_opt:
                    closed = False
                    continue
                var flist = flist_opt.value().copy()
                if len(flist) != 2:
                    closed = False
                for fi in range(len(flist)):
                    var nb = flist[fi]
                    if face_island[nb] == -1:
                        face_island[nb] = isl_id
                        q.append(nb)
        island_faces.append(f_group^)
        island_vert_counts.append(len(iverts))
        island_is_closed.append(closed)

    rep.island_count = len(island_faces)

    # 3. Fan-triangulate all faces for per-island signed volume, parity rays, and BVH self-intersection
    var tris = List[_AuditTri]()
    var island_signed_vol = List[Float64](length=rep.island_count, fill=0.0)
    for f in range(nf):
        var s = mesh.face_offsets[f]
        var e = mesh.face_offsets[f + 1]
        var d = e - s
        if d < 3:
            continue
        var isl = face_island[f]
        var i0 = mesh.face_verts[s]
        var p0 = mesh.positions[i0]
        for k in range(1, d - 1):
            var i1 = mesh.face_verts[s + k]
            var i2 = mesh.face_verts[s + k + 1]
            var p1 = mesh.positions[i1]
            var p2 = mesh.positions[i2]
            tris.append(_AuditTri(i0, i1, i2, f, isl, p0, p1, p2))
            island_signed_vol[isl] += _vibe_dot(p0, _vibe_cross(p1, p2)) / 6.0

    # 4. Per-island 3-ray parity check for inverted shells vs deliberate internal cavities
    var parity_rays = List[Vec3]()
    parity_rays.append(_vibe_norm(Vec3(1.0, 0.13191, 0.07137)))
    parity_rays.append(_vibe_norm(Vec3(0.08373, 1.0, 0.11719)))
    parity_rays.append(_vibe_norm(Vec3(0.10931, 0.06197, 1.0)))

    for isl in range(rep.island_count):
        if not island_is_closed[isl]:
            continue
        if island_signed_vol[isl] >= -1e-12:
            continue
        # Negative signed volume on a closed shell: determine if nested inside another closed shell
        # Pick sample point slightly offset inward from first triangle centroid of this island
        var sample_pt = Vec3(0.0, 0.0, 0.0)
        var found_sample = False
        for ti in range(len(tris)):
            if tris[ti].island_idx == isl:
                sample_pt = tris[ti].centroid
                found_sample = True
                break
        if not found_sample:
            continue

        var enclosed_by_outer = False
        var any_ambiguous = False
        for other_isl in range(rep.island_count):
            if other_isl == isl:
                continue
            if not island_is_closed[other_isl]:
                continue
            if island_signed_vol[other_isl] <= 1e-12:
                continue
            var odd_votes = 0
            var even_votes = 0
            var ambiguous_rays = 0
            for r_idx in range(len(parity_rays)):
                var rdir = parity_rays[r_idx]
                var hits = 0
                var ray_ambig = False
                for ti in range(len(tris)):
                    var t = tris[ti]
                    if t.island_idx != other_isl:
                        continue
                    var h = _ray_tri_hit(
                        sample_pt,
                        rdir,
                        mesh.positions[t.i0],
                        mesh.positions[t.i1],
                        mesh.positions[t.i2],
                    )
                    if h == 1:
                        hits += 1
                    elif h == 2:
                        ray_ambig = True
                        break
                if ray_ambig:
                    ambiguous_rays += 1
                elif (hits % 2) == 1:
                    odd_votes += 1
                else:
                    even_votes += 1
            if ambiguous_rays >= 2 or (odd_votes == even_votes):
                any_ambiguous = True
            elif odd_votes > even_votes:
                enclosed_by_outer = True
                break

        if enclosed_by_outer:
            # Enclosed inside a positive-volume outer shell -> deliberate hollow internal cavity
            rep.internal_cavity_shells += 1
        elif any_ambiguous:
            rep.ambiguous_parity_islands += 1
        else:
            # Exterior shell with inverted normals -> HARD DEFECT
            rep.inverted_shells += 1

    # 5. BVH self-intersection split: same_island vs cross_island (with honest budget guard)
    if len(tris) > bvh_tri_budget:
        rep.bvh_budget_exceeded = True
    elif len(tris) > 1:
        var bvh = _VibeBvh()
        bvh.build(tris)
        var stack = List[Int]()
        for ti in range(len(tris)):
            var a = tris[ti]
            stack.clear()
            stack.append(0)
            while len(stack) > 0:
                var nid = stack.pop()
                var nd = bvh.nodes[nid]
                if not _aabb_overlap(a.bmin, a.bmax, nd.bmin, nd.bmax):
                    continue
                if nd.count > 0:
                    for k in range(nd.count):
                        var tj = bvh.order[nd.start + k]
                        if tj <= ti:
                            continue
                        var b = tris[tj]
                        # Skip triangles sharing any vertex or from same face
                        if a.face_idx == b.face_idx:
                            continue
                        if (
                            a.i0 == b.i0 or a.i0 == b.i1 or a.i0 == b.i2
                            or a.i1 == b.i0 or a.i1 == b.i1 or a.i1 == b.i2
                            or a.i2 == b.i0 or a.i2 == b.i1 or a.i2 == b.i2
                        ):
                            continue
                        if not _aabb_overlap(a.bmin, a.bmax, b.bmin, b.bmax):
                            continue
                        if _tris_intersect(
                            mesh.positions[a.i0],
                            mesh.positions[a.i1],
                            mesh.positions[a.i2],
                            mesh.positions[b.i0],
                            mesh.positions[b.i1],
                            mesh.positions[b.i2],
                        ):
                            if a.island_idx == b.island_idx:
                                rep.same_island_self_intersections += 1
                            else:
                                if (
                                    island_vert_counts[a.island_idx] >= min_island_verts
                                    and island_vert_counts[b.island_idx] >= min_island_verts
                                ):
                                    rep.cross_island_intersections += 1
                else:
                    if nd.left >= 0:
                        stack.append(nd.left)
                    if nd.right >= 0:
                        stack.append(nd.right)

    # 6. Bilateral X-symmetry deviation (in mm)
    var max_sym_m = Float64(0.0)
    for vi in range(nv):
        var p = mesh.positions[vi]
        if p.x <= Float32(1e-5):
            continue
        var mirrored = Vec3(-p.x, p.y, p.z)
        var best_d2 = Float64(1e30)
        for vj in range(nv):
            var q = mesh.positions[vj]
            var d = q - mirrored
            var d2 = _vibe_dot(d, d)
            if d2 < best_d2:
                best_d2 = d2
        var dist = sqrt(best_d2)
        if dist > max_sym_m:
            max_sym_m = dist
    rep.symmetry_max_error_mm = max_sym_m * 1000.0

    # 7. Protected-region lock drift check (mm)
    var max_prot_m = Float64(0.0)
    if len(reference_positions) == nv and len(mesh.protected_verts) > 0:
        for pi in range(len(mesh.protected_verts)):
            var vi = mesh.protected_verts[pi]
            if vi >= 0 and vi < nv:
                var dr = _vibe_len(mesh.positions[vi] - reference_positions[vi])
                if dr > max_prot_m:
                    max_prot_m = dr
    rep.protected_region_drift_mm = max_prot_m * 1000.0

    # 8. Strict tri-state verdict
    rep.hard_defect_total = (
        rep.isolated_vertices
        + rep.wire_edges
        + rep.nonmanifold_surface_vertices
        + rep.multi_face_edges
        + rep.inconsistent_winding_edges
        + rep.reused_vertex_set_faces
        + rep.short_edges
        + rep.tiny_faces
        + rep.inverted_shells
        + rep.same_island_self_intersections
    )
    if rep.hard_defect_total > 0:
        rep.verdict = VIBE_VERDICT_FAIL
    elif rep.bvh_budget_exceeded:
        rep.verdict = VIBE_VERDICT_DEGRADED
        rep.degrade_reason = "bvh_tri_budget_exceeded"
    elif rep.ambiguous_parity_islands > 0:
        rep.verdict = VIBE_VERDICT_DEGRADED
        rep.degrade_reason = "ambiguous_parity_rays"
    else:
        rep.verdict = VIBE_VERDICT_PASS

    return rep^


# ---------------------------------------------------------------------------
# 4. Rear-Profile `+Y` Silhouette Envelope Auditor (`rear_profile.py` parity)
# ---------------------------------------------------------------------------

struct RearProfileReport(Copyable, Movable):
    """Audits the backmost `+Y` silhouette across world X stations looking down Z."""
    var verdict: String
    var degrade_reason: String
    var station_count: Int
    var hair_owned_stations: Int
    var exposed_head_stations: Int
    var uncovered_stations: Int
    var hair_coverage_pct: Float64
    var max_head_protrusion_mm: Float64

    def __init__(out self):
        self.verdict = VIBE_VERDICT_PASS
        self.degrade_reason = ""
        self.station_count = 0
        self.hair_owned_stations = 0
        self.exposed_head_stations = 0
        self.uncovered_stations = 0
        self.hair_coverage_pct = 0.0
        self.max_head_protrusion_mm = 0.0

    def to_json(self) -> String:
        return (
            '{"verdict":' + _vibe_json_str(self.verdict)
            + ',"degrade_reason":' + _vibe_json_str(self.degrade_reason)
            + ',"station_count":' + String(self.station_count)
            + ',"hair_owned_stations":' + String(self.hair_owned_stations)
            + ',"exposed_head_stations":' + String(self.exposed_head_stations)
            + ',"uncovered_stations":' + String(self.uncovered_stations)
            + ',"hair_coverage_pct":' + _vibe_f64_str(self.hair_coverage_pct)
            + ',"max_head_protrusion_mm":' + _vibe_f64_str(self.max_head_protrusion_mm)
            + "}"
        )


def audit_rear_profile(
    mesh: VibePolyMesh,
    head_group: Int = 0,
    hair_group: Int = 1,
    num_stations: Int = 41,
) -> RearProfileReport:
    """Sample backmost `+Y` silhouette of head vs hair groups across X stations looking down world Z."""
    var rep = RearProfileReport()
    if num_stations < 3 or mesh.num_faces() == 0:
        rep.verdict = VIBE_VERDICT_DEGRADED
        rep.degrade_reason = "insufficient_stations_or_faces"
        return rep^

    # Find X span of head_group faces
    var head_xmin = Float64(1e30)
    var head_xmax = Float64(-1e30)
    var has_head = False
    var has_hair = False
    for f in range(mesh.num_faces()):
        var g = mesh.face_group[f]
        if g == head_group:
            has_head = True
            var s = mesh.face_offsets[f]
            var e = mesh.face_offsets[f + 1]
            for k in range(s, e):
                var px = Float64(mesh.positions[mesh.face_verts[k]].x)
                if not isfinite(px):
                    rep.verdict = VIBE_VERDICT_DEGRADED
                    rep.degrade_reason = "non_finite_vertex"
                    return rep^
                if px < head_xmin:
                    head_xmin = px
                if px > head_xmax:
                    head_xmax = px
        elif g == hair_group:
            has_hair = True

    if not has_head or not has_hair or head_xmax <= head_xmin + 1e-6:
        rep.verdict = VIBE_VERDICT_DEGRADED
        rep.degrade_reason = "missing_head_or_hair_group"
        return rep^

    var xs = List[Float64]()
    for si in range(num_stations):
        var t = Float64(si) / Float64(num_stations - 1)
        # Inset slightly (2%..98%) to sample interior head silhouette cleanly
        var frac = 0.02 + 0.96 * t
        xs.append(head_xmin + frac * (head_xmax - head_xmin))

    var head_max_y = List[Float64](length=num_stations, fill=-1e30)
    var hair_max_y = List[Float64](length=num_stations, fill=-1e30)

    # Project triangle edges of head and hair onto (X, Y)
    for f in range(mesh.num_faces()):
        var g = mesh.face_group[f]
        if g != head_group and g != hair_group:
            continue
        var s = mesh.face_offsets[f]
        var e = mesh.face_offsets[f + 1]
        var deg = e - s
        if deg < 3:
            continue
        var i0 = mesh.face_verts[s]
        for k in range(1, deg - 1):
            var i1 = mesh.face_verts[s + k]
            var i2 = mesh.face_verts[s + k + 1]
            var tri_edges = List[Int]()
            tri_edges.append(i0)
            tri_edges.append(i1)
            tri_edges.append(i1)
            tri_edges.append(i2)
            tri_edges.append(i2)
            tri_edges.append(i0)
            for ei in range(3):
                var pa = mesh.positions[tri_edges[ei * 2]]
                var pb = mesh.positions[tri_edges[ei * 2 + 1]]
                var x0 = Float64(pa.x)
                var y0 = Float64(pa.y)
                var x1 = Float64(pb.x)
                var y1 = Float64(pb.y)
                if x0 > x1:
                    var tx = x0
                    var ty = y0
                    x0 = x1
                    y0 = y1
                    x1 = tx
                    y1 = ty
                for si in range(num_stations):
                    var x = xs[si]
                    if x < x0 - 1e-9 or x > x1 + 1e-9:
                        continue
                    var y = max(y0, y1) if abs(x1 - x0) < 1e-12 else (y0 + (x - x0) / (x1 - x0) * (y1 - y0))
                    if g == head_group:
                        if y > head_max_y[si]:
                            head_max_y[si] = y
                    else:
                        if y > hair_max_y[si]:
                            hair_max_y[si] = y

    rep.station_count = num_stations
    var active = 0
    for si in range(num_stations):
        var hy = head_max_y[si]
        var ry = hair_max_y[si]
        if hy <= -1e20 and ry <= -1e20:
            rep.uncovered_stations += 1
            continue
        active += 1
        if ry >= hy - 1e-6:
            rep.hair_owned_stations += 1
        else:
            rep.exposed_head_stations += 1
            var protr_mm = (hy - ry) * 1000.0 if ry > -1e20 else 999.0
            if protr_mm > rep.max_head_protrusion_mm:
                rep.max_head_protrusion_mm = protr_mm

    if active > 0:
        rep.hair_coverage_pct = (Float64(rep.hair_owned_stations) / Float64(active)) * 100.0
    if rep.exposed_head_stations > 0:
        rep.verdict = VIBE_VERDICT_FAIL
    elif active == 0:
        rep.verdict = VIBE_VERDICT_DEGRADED
        rep.degrade_reason = "no_active_stations"
    else:
        rep.verdict = VIBE_VERDICT_PASS
    return rep^


# ---------------------------------------------------------------------------
# 5. Pose, Rigidity & Contact-Interval Auditor (`pose_audit.py` parity)
# ---------------------------------------------------------------------------

struct PoseFrameSample(Copyable, Movable):
    """Per-frame evaluated rig state for contact-interval, joint-limit, and rigid-island audits."""
    var frame_idx: Int
    var foot_l_pos: Vec3
    var foot_r_pos: Vec3
    var foot_l_contact: Bool
    var foot_r_contact: Bool
    var joint_angles_deg: List[Float64]
    var rigid_edge_lengths_m: List[Float64]

    def __init__(out self, frame_idx: Int = 0):
        self.frame_idx = frame_idx
        self.foot_l_pos = Vec3(0.0, 0.0, 0.0)
        self.foot_r_pos = Vec3(0.0, 0.0, 0.0)
        self.foot_l_contact = False
        self.foot_r_contact = False
        self.joint_angles_deg = List[Float64]()
        self.rigid_edge_lengths_m = List[Float64]()


struct PoseAuditReport(Copyable, Movable):
    """Honest tri-state (`pass` / `fail` / `degraded`) pose, rigidity, contact & cycle audit report."""
    var verdict: String
    var degrade_reason: String
    var frame_count: Int
    var max_foot_slide_mm: Float64
    var max_floor_penetration_mm: Float64
    var max_rigid_edge_drift_mm: Float64
    var rigid_violations: Int
    var joint_limit_violations: Int
    var max_joint_overshoot_deg: Float64
    var dep_cycles: Int

    def __init__(out self):
        self.verdict = VIBE_VERDICT_PASS
        self.degrade_reason = ""
        self.frame_count = 0
        self.max_foot_slide_mm = 0.0
        self.max_floor_penetration_mm = 0.0
        self.max_rigid_edge_drift_mm = 0.0
        self.rigid_violations = 0
        self.joint_limit_violations = 0
        self.max_joint_overshoot_deg = 0.0
        self.dep_cycles = 0

    def to_json(self) -> String:
        return (
            '{"verdict":' + _vibe_json_str(self.verdict)
            + ',"degrade_reason":' + _vibe_json_str(self.degrade_reason)
            + ',"frame_count":' + String(self.frame_count)
            + ',"max_foot_slide_mm":' + _vibe_f64_str(self.max_foot_slide_mm)
            + ',"max_floor_penetration_mm":' + _vibe_f64_str(self.max_floor_penetration_mm)
            + ',"max_rigid_edge_drift_mm":' + _vibe_f64_str(self.max_rigid_edge_drift_mm)
            + ',"rigid_violations":' + String(self.rigid_violations)
            + ',"joint_limit_violations":' + String(self.joint_limit_violations)
            + ',"max_joint_overshoot_deg":' + _vibe_f64_str(self.max_joint_overshoot_deg)
            + ',"dep_cycles":' + String(self.dep_cycles)
            + "}"
        )


def detect_depsgraph_cycles(num_nodes: Int, edges_src: List[Int], edges_dst: List[Int]) -> Int:
    """Detect directed cycles in a rig/constraint dependency graph via Kahn's algorithm.
    Returns the number of nodes participating in or blocked by cycles (0 means acyclic DAG)."""
    if num_nodes <= 0:
        return 0
    var indeg = List[Int](length=num_nodes, fill=0)
    var adj = List[List[Int]]()
    for _ in range(num_nodes):
        adj.append(List[Int]())
    var ne = min(len(edges_src), len(edges_dst))
    for i in range(ne):
        var u = edges_src[i]
        var v = edges_dst[i]
        if u >= 0 and u < num_nodes and v >= 0 and v < num_nodes:
            adj[u].append(v)
            indeg[v] += 1
    var q = List[Int]()
    for i in range(num_nodes):
        if indeg[i] == 0:
            q.append(i)
    var qh = 0
    while qh < len(q):
        var u = q[qh]
        qh += 1
        var nbs = adj[u].copy()
        for k in range(len(nbs)):
            var v = nbs[k]
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return num_nodes - len(q)


def audit_pose_rigidity(
    frames: List[PoseFrameSample],
    rest_rigid_edge_lengths_m: List[Float64],
    joint_min_deg: List[Float64],
    joint_max_deg: List[Float64],
    dep_num_nodes: Int,
    dep_edges_src: List[Int],
    dep_edges_dst: List[Int],
    ground_y: Float64 = 0.0,
    foot_slide_tol_mm: Float64 = 1.5,
    floor_pen_tol_mm: Float64 = 1.0,
    rigid_drift_tol_mm: Float64 = 0.05,
) -> PoseAuditReport:
    """Run OpenVibeModel-parity pose, contact-interval, rigid-island edge-drift & cycle audit."""
    var rep = PoseAuditReport()
    rep.frame_count = len(frames)
    if len(frames) == 0:
        rep.verdict = VIBE_VERDICT_DEGRADED
        rep.degrade_reason = "no_pose_frames"
        return rep^

    rep.dep_cycles = detect_depsgraph_cycles(dep_num_nodes, dep_edges_src, dep_edges_dst)

    var prev_l_contact = False
    var prev_r_contact = False
    var prev_l_pos = Vec3(0.0, 0.0, 0.0)
    var prev_r_pos = Vec3(0.0, 0.0, 0.0)

    for fi in range(len(frames)):
        var fr = frames[fi].copy()
        # Contact-interval foot slide & floor penetration
        if fr.foot_l_contact:
            var pen = (ground_y - Float64(fr.foot_l_pos.y)) * 1000.0
            if pen > rep.max_floor_penetration_mm:
                rep.max_floor_penetration_mm = pen
            if prev_l_contact:
                var dx = Float64(fr.foot_l_pos.x - prev_l_pos.x)
                var dz = Float64(fr.foot_l_pos.z - prev_l_pos.z)
                var slide = sqrt(dx * dx + dz * dz) * 1000.0
                if slide > rep.max_foot_slide_mm:
                    rep.max_foot_slide_mm = slide
        if fr.foot_r_contact:
            var pen = (ground_y - Float64(fr.foot_r_pos.y)) * 1000.0
            if pen > rep.max_floor_penetration_mm:
                rep.max_floor_penetration_mm = pen
            if prev_r_contact:
                var dx = Float64(fr.foot_r_pos.x - prev_r_pos.x)
                var dz = Float64(fr.foot_r_pos.z - prev_r_pos.z)
                var slide = sqrt(dx * dx + dz * dz) * 1000.0
                if slide > rep.max_foot_slide_mm:
                    rep.max_foot_slide_mm = slide
        prev_l_contact = fr.foot_l_contact
        prev_r_contact = fr.foot_r_contact
        prev_l_pos = fr.foot_l_pos
        prev_r_pos = fr.foot_r_pos

        # Parent-relative joint range audit
        var nj = min(len(fr.joint_angles_deg), min(len(joint_min_deg), len(joint_max_deg)))
        for ji in range(nj):
            var ang = fr.joint_angles_deg[ji]
            if ang < joint_min_deg[ji]:
                rep.joint_limit_violations += 1
                var ov = joint_min_deg[ji] - ang
                if ov > rep.max_joint_overshoot_deg:
                    rep.max_joint_overshoot_deg = ov
            elif ang > joint_max_deg[ji]:
                rep.joint_limit_violations += 1
                var ov = ang - joint_max_deg[ji]
                if ov > rep.max_joint_overshoot_deg:
                    rep.max_joint_overshoot_deg = ov

        # Dynamic rigid-island edge-drift audit (--check-rigid)
        var nr = min(len(fr.rigid_edge_lengths_m), len(rest_rigid_edge_lengths_m))
        for ri in range(nr):
            var drift_mm = abs(fr.rigid_edge_lengths_m[ri] - rest_rigid_edge_lengths_m[ri]) * 1000.0
            if drift_mm > rep.max_rigid_edge_drift_mm:
                rep.max_rigid_edge_drift_mm = drift_mm
            if drift_mm > rigid_drift_tol_mm:
                rep.rigid_violations += 1

    if (
        rep.dep_cycles > 0
        or rep.rigid_violations > 0
        or rep.joint_limit_violations > 0
        or rep.max_foot_slide_mm > foot_slide_tol_mm
        or rep.max_floor_penetration_mm > floor_pen_tol_mm
    ):
        rep.verdict = VIBE_VERDICT_FAIL
    else:
        rep.verdict = VIBE_VERDICT_PASS
    return rep^


# ---------------------------------------------------------------------------
# 6. Aesthetic Multi-Focal Studio & Cross-Round Camera Framing Lock
# ---------------------------------------------------------------------------

struct StudioCameraLock(Copyable, Movable):
    """Cross-round locked camera framing specification (`view_studio.py --lock` parity)."""
    var preset_name: String
    var focal_mm: Float64
    var is_ortho: Bool
    var azimuth_deg: Float64
    var elevation_deg: Float64
    var aspect: Float64
    var target: Vec3
    var eye: Vec3
    var distance: Float64
    var ortho_scale: Float64
    var ortho_align_bottom_y: Float64
    var ndc_fill_x: Float64
    var ndc_fill_y: Float64
    var clipped_verts: Int
    var fit_iterations: Int

    def __init__(out self, preset_name: String = "85mm"):
        self.preset_name = preset_name
        self.focal_mm = 85.0
        self.is_ortho = False
        self.azimuth_deg = 25.0
        self.elevation_deg = 8.0
        self.aspect = 1.0
        self.target = Vec3(0.0, 0.0, 0.0)
        self.eye = Vec3(0.0, -1.0, 0.0)
        self.distance = 1.0
        self.ortho_scale = 1.0
        self.ortho_align_bottom_y = 0.0
        self.ndc_fill_x = 0.0
        self.ndc_fill_y = 0.0
        self.clipped_verts = 0
        self.fit_iterations = 0

    def to_json(self) -> String:
        return (
            '{"preset":' + _vibe_json_str(self.preset_name)
            + ',"focal_mm":' + _vibe_f64_str(self.focal_mm)
            + ',"is_ortho":' + _vibe_json_bool(self.is_ortho)
            + ',"azimuth_deg":' + _vibe_f64_str(self.azimuth_deg)
            + ',"elevation_deg":' + _vibe_f64_str(self.elevation_deg)
            + ',"aspect":' + _vibe_f64_str(self.aspect)
            + ',"target":[' + _vibe_f64_str(Float64(self.target.x)) + ',' + _vibe_f64_str(Float64(self.target.y)) + ',' + _vibe_f64_str(Float64(self.target.z)) + ']'
            + ',"eye":[' + _vibe_f64_str(Float64(self.eye.x)) + ',' + _vibe_f64_str(Float64(self.eye.y)) + ',' + _vibe_f64_str(Float64(self.eye.z)) + ']'
            + ',"distance":' + _vibe_f64_str(self.distance)
            + ',"ortho_scale":' + _vibe_f64_str(self.ortho_scale)
            + ',"ortho_align_bottom_y":' + _vibe_f64_str(self.ortho_align_bottom_y)
            + ',"ndc_fill_x":' + _vibe_f64_str(self.ndc_fill_x)
            + ',"ndc_fill_y":' + _vibe_f64_str(self.ndc_fill_y)
            + ',"clipped_verts":' + String(self.clipped_verts)
            + ',"fit_iterations":' + String(self.fit_iterations)
            + "}"
        )


def _focal_preset_mm(preset: String) -> Tuple[Float64, Bool]:
    if preset == "ortho":
        return (0.0, True)
    if preset == "300mm":
        return (300.0, False)
    if preset == "150mm":
        return (150.0, False)
    if preset == "120mm":
        return (120.0, False)
    if preset == "50mm":
        return (50.0, False)
    return (85.0, False)


def fit_view_ndc(
    mesh: VibePolyMesh,
    preset: String = "85mm",
    azimuth_deg: Float64 = 28.0,
    elevation_deg: Float64 = 10.0,
    aspect: Float64 = 1.0,
    target_fill: Float64 = 0.86,
) -> StudioCameraLock:
    """Iterative vertex-accurate NDC `fit_view` framing eliminating 3/4 AABB clipping."""
    var cam = StudioCameraLock(preset)
    var fp = _focal_preset_mm(preset)
    cam.focal_mm = fp[0]
    cam.is_ortho = fp[1]
    cam.azimuth_deg = azimuth_deg
    cam.elevation_deg = elevation_deg
    cam.aspect = aspect if aspect > 0.1 else 1.0

    var nv = mesh.num_verts()
    if nv == 0:
        return cam^

    # Compute AABB center and bottom ground line (Z-up in character space -> Z is height)
    var bmin = mesh.positions[0]
    var bmax = mesh.positions[0]
    for i in range(1, nv):
        var p = mesh.positions[i]
        bmin = Vec3(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
        bmax = Vec3(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))

    cam.target = Vec3(
        (bmin.x + bmax.x) * Float32(0.5),
        (bmin.y + bmax.y) * Float32(0.5),
        (bmin.z + bmax.z) * Float32(0.5),
    )
    cam.ortho_align_bottom_y = Float64(bmin.z)

    # Camera basis looking from -Y front rotated by azimuth around Z and elevation up
    var az = azimuth_deg * VIBE_PI / 180.0
    var el = elevation_deg * VIBE_PI / 180.0
    var dir_to_cam = _vibe_norm(
        Vec3(
            Float32(sin(az) * cos(el)),
            Float32(-cos(az) * cos(el)),
            Float32(sin(el)),
        )
    )
    var fwd = Vec3(-dir_to_cam.x, -dir_to_cam.y, -dir_to_cam.z)
    var world_up = Vec3(0.0, 0.0, 1.0)
    var right = _vibe_norm(_vibe_cross(fwd, world_up))
    var up = _vibe_norm(_vibe_cross(right, fwd))

    var radius = _vibe_len(bmax - bmin) * 0.5
    if radius < 1e-4:
        radius = 0.5

    if cam.is_ortho:
        var max_rx = Float64(0.0)
        var max_ry = Float64(0.0)
        for i in range(nv):
            var rel = mesh.positions[i] - cam.target
            var rx = abs(_vibe_dot(rel, right))
            var ry = abs(_vibe_dot(rel, up))
            if rx > max_rx:
                max_rx = rx
            if ry > max_ry:
                max_ry = ry
        var half_h = max(max_ry, max_rx / cam.aspect) / target_fill
        cam.ortho_scale = half_h * 2.0
        cam.distance = radius * 4.0
        cam.eye = cam.target + dir_to_cam * Float32(cam.distance)
        cam.ndc_fill_x = min(1.0, max_rx / max(1e-9, half_h * cam.aspect))
        cam.ndc_fill_y = min(1.0, max_ry / max(1e-9, half_h))
        cam.clipped_verts = 0
        cam.fit_iterations = 1
        return cam^

    # Perspective 36mm sensor width -> horizontal/vertical tan half-FOV
    var sensor_w = 36.0
    var tan_half_x = (sensor_w * 0.5) / cam.focal_mm
    var tan_half_y = tan_half_x / cam.aspect
    var dist = max(radius * 2.5, radius / max(1e-5, min(tan_half_x, tan_half_y)))

    var max_ndc_x = Float64(0.0)
    var max_ndc_y = Float64(0.0)
    var clipped = 0
    for it in range(12):
        cam.fit_iterations = it + 1
        var eye = cam.target + dir_to_cam * Float32(dist)
        max_ndc_x = 0.0
        max_ndc_y = 0.0
        clipped = 0
        for i in range(nv):
            var rel = mesh.positions[i] - eye
            var z_cam = _vibe_dot(rel, fwd)
            if z_cam <= 1e-4:
                clipped += 1
                max_ndc_x = 2.0
                max_ndc_y = 2.0
                continue
            var x_cam = abs(_vibe_dot(rel, right))
            var y_cam = abs(_vibe_dot(rel, up))
            var nx = x_cam / (z_cam * tan_half_x)
            var ny = y_cam / (z_cam * tan_half_y)
            if nx > max_ndc_x:
                max_ndc_x = nx
            if ny > max_ndc_y:
                max_ndc_y = ny
            if nx > 1.0 or ny > 1.0:
                clipped += 1
        var cur_max = max(max_ndc_x, max_ndc_y)
        if abs(cur_max - target_fill) < 0.002 and clipped == 0:
            break
        var scale = cur_max / target_fill
        dist *= max(0.35, min(3.0, scale))

    cam.distance = dist
    cam.eye = cam.target + dir_to_cam * Float32(dist)
    cam.ndc_fill_x = max_ndc_x
    cam.ndc_fill_y = max_ndc_y
    cam.clipped_verts = clipped
    return cam^


def parts_color_palette_json(num_groups: Int) -> String:
    """Generate a deterministic high-contrast `parts_color` ID palette for multi-part meshes."""
    var hexes = List[String]()
    hexes.append("#3B82F6")  # 0: Head / Cranium (cobalt)
    hexes.append("#F59E0B")  # 1: Hair Volume (amber)
    hexes.append("#10B981")  # 2: Neck / Wardrobe (emerald)
    hexes.append("#EF4444")  # 3: Rigid Accessory / Emblem (crimson)
    hexes.append("#8B5CF6")  # 4: Eye / Optical Orbit (violet)
    hexes.append("#EC4899")  # 5: Lip / Muzzle Loop (magenta)
    hexes.append("#06B6D4")  # 6: Secondary Trim (cyan)
    hexes.append("#84CC16")  # 7: Fastener / Hardware (lime)
    var n = num_groups if num_groups > 0 else 4
    var out = String("[")
    for i in range(n):
        if i > 0:
            out += ","
        out += (
            '{"group":' + String(i)
            + ',"hex":' + _vibe_json_str(hexes[i % len(hexes)]) + "}"
        )
    out += "]"
    return out^


# ---------------------------------------------------------------------------
# 7. High-Level CLI & Studio MCP v2 Suites
# ---------------------------------------------------------------------------

def run_vibe_quad_audit_demo() -> String:
    """Run clean bust + 3 adversarial defect verification checks (inverted outer shell, hollow cavity, same-vs-cross BVH)."""
    var clean = build_clean_quad_character_bust()
    var ref_pos = clean.positions.copy()
    var rep_clean = audit_quad_mesh(clean, reference_positions=ref_pos)

    # Case B: Hollow inner cavity inside outer head -> must PASS (internal_cavity_shells == 1, inverted_shells == 0)
    var hollow = build_clean_quad_character_bust()
    _ = _append_closed_quad_box(hollow, Vec3(0.0, 0.0, 1.55), Vec3(0.03, 0.03, 0.03), 4, True)
    var rep_hollow = audit_quad_mesh(hollow)

    # Case C: Inverted exterior shell (even while total mesh signed volume remains positive!) -> must FAIL
    var inv_ext = build_clean_quad_character_bust()
    _ = _append_closed_quad_box(inv_ext, Vec3(0.35, 0.0, 1.55), Vec3(0.03, 0.03, 0.03), 5, True)
    var rep_inv = audit_quad_mesh(inv_ext)

    # Case D: Budget overflow -> must return honest DEGRADED verdict (never pass!)
    var rep_deg = audit_quad_mesh(clean, bvh_tri_budget=10)

    var all_ok = (
        rep_clean.verdict == VIBE_VERDICT_PASS
        and rep_clean.quad_ratio > 0.99
        and rep_clean.symmetry_max_error_mm < 0.01
        and rep_clean.protected_region_drift_mm < 1e-6
        and rep_hollow.verdict == VIBE_VERDICT_PASS
        and rep_hollow.internal_cavity_shells == 1
        and rep_hollow.inverted_shells == 0
        and rep_inv.verdict == VIBE_VERDICT_FAIL
        and rep_inv.inverted_shells == 1
        and rep_deg.verdict == VIBE_VERDICT_DEGRADED
        and rep_deg.bvh_budget_exceeded
    )
    return (
        '{"clean":' + rep_clean.to_json()
        + ',"hollow_cavity":' + rep_hollow.to_json()
        + ',"inverted_outer":' + rep_inv.to_json()
        + ',"budget_degraded":' + rep_deg.to_json()
        + ',"all_ok":' + _vibe_json_bool(all_ok) + "}"
    )


def run_vibe_rear_profile_demo() -> String:
    """Run rear-profile +Y silhouette audit on clean hair coverage + deliberate bald-spot poke-through."""
    var clean = build_clean_quad_character_bust()
    var rep_clean = audit_rear_profile(clean, head_group=0, hair_group=1, num_stations=41)

    # Deliberately shift hair forward (-Y) so back of skull pokes through +Y silhouette
    var exposed = build_clean_quad_character_bust()
    for f in range(exposed.num_faces()):
        if exposed.face_group[f] == 1:
            var s = exposed.face_offsets[f]
            var e = exposed.face_offsets[f + 1]
            for k in range(s, e):
                var vi = exposed.face_verts[k]
                var p = exposed.positions[vi]
                if p.y > Float32(0.0):
                    exposed.positions[vi] = Vec3(p.x, Float32(0.02), p.z)
    var rep_exposed = audit_rear_profile(exposed, head_group=0, hair_group=1, num_stations=41)

    var all_ok = (
        rep_clean.verdict == VIBE_VERDICT_PASS
        and rep_clean.exposed_head_stations == 0
        and rep_clean.hair_coverage_pct >= 99.9
        and rep_exposed.verdict == VIBE_VERDICT_FAIL
        and rep_exposed.exposed_head_stations > 0
    )
    return (
        '{"clean":' + rep_clean.to_json()
        + ',"exposed_defect":' + rep_exposed.to_json()
        + ',"all_ok":' + _vibe_json_bool(all_ok) + "}"
    )


def run_vibe_pose_audit_demo() -> String:
    """Run pose rigidity, contact-interval foot-pinning, joint-limit & depsgraph cycle audit."""
    var rest_edges = List[Float64]()
    rest_edges.append(0.064)
    rest_edges.append(0.048)
    rest_edges.append(0.080)

    var jmin = List[Float64]()
    var jmax = List[Float64]()
    jmin.append(-45.0)
    jmax.append(135.0)
    jmin.append(-30.0)
    jmax.append(90.0)

    var src = List[Int]()
    var dst = List[Int]()
    src.append(0)
    dst.append(1)
    src.append(1)
    dst.append(2)

    var clean_frames = List[PoseFrameSample]()
    for fi in range(8):
        var fr = PoseFrameSample(fi)
        fr.foot_l_pos = Vec3(-0.12, 0.0, 0.0)
        fr.foot_r_pos = Vec3(0.12, 0.0, 0.0)
        fr.foot_l_contact = True
        fr.foot_r_contact = True
        fr.joint_angles_deg.append(Float64(fi) * 12.0)
        fr.joint_angles_deg.append(Float64(fi) * 8.0)
        fr.rigid_edge_lengths_m = rest_edges.copy()
        clean_frames.append(fr^)

    var rep_clean = audit_pose_rigidity(clean_frames, rest_edges, jmin, jmax, 3, src, dst)

    # Defect case: rigid emblem stretches by 2.5 mm + foot slides 9 mm + cycle 2->0
    var bad_frames = clean_frames.copy()
    bad_frames[4].rigid_edge_lengths_m[0] = 0.0665
    bad_frames[4].foot_l_pos = Vec3(-0.111, -0.004, 0.0)
    var cyc_src = src.copy()
    var cyc_dst = dst.copy()
    cyc_src.append(2)
    cyc_dst.append(0)
    var rep_bad = audit_pose_rigidity(bad_frames, rest_edges, jmin, jmax, 3, cyc_src, cyc_dst)

    var all_ok = (
        rep_clean.verdict == VIBE_VERDICT_PASS
        and rep_clean.max_foot_slide_mm < 1e-6
        and rep_clean.max_rigid_edge_drift_mm < 1e-6
        and rep_clean.dep_cycles == 0
        and rep_bad.verdict == VIBE_VERDICT_FAIL
        and rep_bad.rigid_violations >= 1
        and rep_bad.dep_cycles == 3
    )
    return (
        '{"clean":' + rep_clean.to_json()
        + ',"defect_check":' + rep_bad.to_json()
        + ',"all_ok":' + _vibe_json_bool(all_ok) + "}"
    )


def run_vibe_studio_lock_demo(out_dir: String = "") -> String:
    """Compute multi-focal NDC `fit_view` camera locks (`85mm`, `150mm`, `ortho`) + optional `workspace.json` export."""
    var mesh = build_clean_quad_character_bust()
    var cam_85 = fit_view_ndc(mesh, "85mm", 28.0, 10.0, 1.0, 0.86)
    var cam_150 = fit_view_ndc(mesh, "150mm", 0.0, 2.0, 1.0, 0.86)
    var cam_ortho = fit_view_ndc(mesh, "ortho", 90.0, 0.0, 1.0, 0.86)
    var palette = parts_color_palette_json(4)

    var exported_path = String("")
    if out_dir.byte_length() > 0:
        var ws_json = (
            '{"schema":"flint.ovm-board.v1","baseline_z":0.0,'
            + '"mesh_name":' + _vibe_json_str(mesh.name)
            + ',"cameras":[' + cam_85.to_json() + ',' + cam_150.to_json() + ',' + cam_ortho.to_json() + ']'
            + ',"parts_palette":' + palette + "}"
        )
        var target = out_dir + "/workspace.json"
        try:
            Path(target).write_text(ws_json)
            exported_path = target
        except:
            exported_path = ""

    var all_ok = (
        cam_85.clipped_verts == 0
        and cam_150.clipped_verts == 0
        and cam_ortho.clipped_verts == 0
        and cam_85.ndc_fill_y > 0.70
        and cam_85.ndc_fill_y <= 0.90
        and cam_ortho.is_ortho
    )
    return (
        '{"cam_85mm":' + cam_85.to_json()
        + ',"cam_150mm":' + cam_150.to_json()
        + ',"cam_ortho":' + cam_ortho.to_json()
        + ',"parts_palette":' + palette
        + ',"workspace_json":' + _vibe_json_str(exported_path)
        + ',"all_ok":' + _vibe_json_bool(all_ok) + "}"
    )


def run_vibe_model_full_suite(out_dir: String = "") -> String:
    """Run all 4 dual-track OpenVibeModel-parity Pure-Mojo QA engines and return unified JSON."""
    var quad = run_vibe_quad_audit_demo()
    var rear = run_vibe_rear_profile_demo()
    var pose = run_vibe_pose_audit_demo()
    var studio = run_vibe_studio_lock_demo(out_dir)
    var all_ok = (
        ('"all_ok":true' in quad)
        and ('"all_ok":true' in rear)
        and ('"all_ok":true' in pose)
        and ('"all_ok":true' in studio)
    )
    return (
        '{"quad_audit":' + quad
        + ',"rear_profile":' + rear
        + ',"pose_audit":' + pose
        + ',"studio_lock":' + studio
        + ',"all_ok":' + _vibe_json_bool(all_ok) + "}"
    )
