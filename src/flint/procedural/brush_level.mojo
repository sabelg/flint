"""Convex Half-Space CSG Brush Whitebox Level Builder & Invariant Auditor (`flint.procedural.brush_level`).

100% Pure Mojo 1.2 (MIT/Apache-2.0 clean-room algorithms, zero C/C++/Rust dependencies):
  - Convex half-space CSG brush solids (`BrushPlane`, `BrushSolid`, `BrushLevel`):
      * Exact Sutherland-Hodgman 3D plane-intersection polygonizer (`compile_brush_to_mesh`)
      * High-level builders: `add_box`, `add_hollow_room`, `carve_opening`, `add_ramp`,
        `add_arch`, `add_stair_shaft`, and 1-line competitive symmetry `mirror(axis, pivot)`
      * Valve 220 `.map` text serializer (`to_valve220_map`) for external level interchange
  - Automated Level-Design Invariant Verification:
      * `audit_level_leaks`: 3D voxel flood-fill from interior seeds to exterior void with
        exact 3D polyline witness path (`List[Vec3]`) pinpointing any skybox/void leak
      * `audit_navigation_and_flanks`: player-capsule cleared A* reachability + iterative
        corridor-separated vertex-disjoint flank route counting
      * `audit_sightlines_and_cover`: exact analytic ray-vs-convex-brush slab LOS &
        eye/chest-height radial cover-ratio auditing
"""
from std.collections import List
from std.math import abs, cos, floor, max, min, sin, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec3


comptime _PI: Float32 = 3.14159265
comptime _PLANE_EPS: Float32 = 1.0e-4


# ---------------------------------------------------------------------------
# 1. Convex Half-Space Brush Data Structures
# ---------------------------------------------------------------------------


struct BrushPlane(Copyable, Movable):
    """Outward-facing half-space plane: points inside satisfy `dot(normal, p) <= dist`.

    Optionally stores Valve 220 UV projection axes (`[ ux uy uz uoff ] [ vx vy vz voff ] rot scale_u scale_v`)
    and per-face `material` / `face_color` tags.
    """

    var normal: Vec3
    var dist: Float32
    var material: String
    var u_axis: Vec3
    var u_offset: Float32
    var v_axis: Vec3
    var v_offset: Float32
    var uv_rot_deg: Float32
    var u_scale: Float32
    var v_scale: Float32
    var has_explicit_uv: Bool
    var face_color: UInt32

    def __init__(
        out self,
        normal: Vec3,
        dist: Float32,
        material: String = "stone",
        u_axis: Vec3 = Vec3(),
        u_offset: Float32 = Float32(0.0),
        v_axis: Vec3 = Vec3(),
        v_offset: Float32 = Float32(0.0),
        uv_rot_deg: Float32 = Float32(0.0),
        u_scale: Float32 = Float32(1.0),
        v_scale: Float32 = Float32(1.0),
        has_explicit_uv: Bool = False,
        face_color: UInt32 = 0,
    ):
        var n = normal.normalized()
        if n.length_squared() < Float32(1.0e-8):
            n = Vec3(0, 1, 0)
        self.normal = n
        self.dist = dist
        self.material = material
        self.u_axis = u_axis
        self.u_offset = u_offset
        self.v_axis = v_axis
        self.v_offset = v_offset
        self.uv_rot_deg = uv_rot_deg
        self.u_scale = u_scale if abs(u_scale) > Float32(1.0e-5) else Float32(1.0)
        self.v_scale = v_scale if abs(v_scale) > Float32(1.0e-5) else Float32(1.0)
        self.has_explicit_uv = has_explicit_uv
        self.face_color = face_color

    @staticmethod
    def from_point_normal(point: Vec3, normal: Vec3, material: String = "stone") -> Self:
        var n = normal.normalized()
        return Self(n, n.dot(point), material)


struct BrushSolid(Copyable, Movable):
    """A convex solid defined by the intersection of outward half-space planes."""

    var planes: List[BrushPlane]
    var entity_class: String
    var brush_id: Int
    var color: UInt32
    var is_solid: Bool

    def __init__(
        out self,
        brush_id: Int = 0,
        entity_class: String = "worldspawn",
        color: UInt32 = 0xFFD2CCC0,
        is_solid: Bool = True,
    ):
        self.planes = List[BrushPlane]()
        self.entity_class = entity_class
        self.brush_id = brush_id
        self.color = color
        self.is_solid = is_solid

    def add_plane(mut self, normal: Vec3, dist: Float32, material: String = "stone"):
        self.planes.append(BrushPlane(normal, dist, material))

    def contains_point(self, p: Vec3, margin: Float32 = Float32(0.0)) -> Bool:
        """Returns True iff `p` is inside (or within `margin` of) the convex brush."""
        if len(self.planes) < 4:
            return False
        for i in range(len(self.planes)):
            ref pl = self.planes[i]
            if pl.normal.dot(p) > pl.dist + margin:
                return False
        return True

    def intersect_ray(self, origin: Vec3, dir: Vec3, t_max: Float32) -> Float32:
        """Exact Kay-Kajiya slab intersection with convex half-spaces.

        Returns hit distance in `[0, t_max]` or `-1.0` if no hit.
        """
        if len(self.planes) < 4:
            return Float32(-1.0)
        var t_enter = Float32(0.0)
        var t_exit = t_max
        for i in range(len(self.planes)):
            ref pl = self.planes[i]
            var denom = pl.normal.dot(dir)
            var numer = pl.dist - pl.normal.dot(origin)
            if abs(denom) < Float32(1.0e-7):
                if numer < Float32(0.0):
                    return Float32(-1.0)
            else:
                var t = numer / denom
                if denom < Float32(0.0):
                    # Ray entering half-space
                    if t > t_enter:
                        t_enter = t
                else:
                    # Ray exiting half-space
                    if t < t_exit:
                        t_exit = t
                if t_enter > t_exit:
                    return Float32(-1.0)
        if t_enter <= t_exit and t_exit >= Float32(0.0) and t_enter <= t_max:
            return max(Float32(0.0), t_enter)
        return Float32(-1.0)

    def mirrored(self, axis: Int, pivot: Float32, new_id: Int) -> BrushSolid:
        """Returns an exact mirrored copy of this brush across `axis` (0=X, 1=Y, 2=Z),
        preserving and mirroring Valve 220 UV projection axes/offsets/rotation/scales and `face_color`."""
        var out = BrushSolid(new_id, self.entity_class, self.color, self.is_solid)
        for i in range(len(self.planes)):
            ref pl = self.planes[i]
            var pt = pl.normal * pl.dist
            var mn: Vec3
            var mp: Vec3
            var mu_ax = pl.u_axis
            var mv_ax = pl.v_axis
            var u_off = pl.u_offset
            var v_off = pl.v_offset
            var su = pl.u_scale if abs(pl.u_scale) > Float32(1.0e-5) else Float32(1.0)
            var sv = pl.v_scale if abs(pl.v_scale) > Float32(1.0e-5) else Float32(1.0)
            if axis == 0:
                mn = Vec3(-pl.normal.x, pl.normal.y, pl.normal.z)
                mp = Vec3(Float32(2.0) * pivot - pt.x, pt.y, pt.z)
                if pl.has_explicit_uv:
                    mu_ax = Vec3(-pl.u_axis.x, pl.u_axis.y, pl.u_axis.z)
                    mv_ax = Vec3(-pl.v_axis.x, pl.v_axis.y, pl.v_axis.z)
                    u_off = pl.u_offset + Float32(2.0) * pivot * pl.u_axis.x / su
                    v_off = pl.v_offset + Float32(2.0) * pivot * pl.v_axis.x / sv
            elif axis == 1:
                mn = Vec3(pl.normal.x, -pl.normal.y, pl.normal.z)
                mp = Vec3(pt.x, Float32(2.0) * pivot - pt.y, pt.z)
                if pl.has_explicit_uv:
                    mu_ax = Vec3(pl.u_axis.x, -pl.u_axis.y, pl.u_axis.z)
                    mv_ax = Vec3(pl.v_axis.x, -pl.v_axis.y, pl.v_axis.z)
                    u_off = pl.u_offset + Float32(2.0) * pivot * pl.u_axis.y / su
                    v_off = pl.v_offset + Float32(2.0) * pivot * pl.v_axis.y / sv
            else:
                mn = Vec3(pl.normal.x, pl.normal.y, -pl.normal.z)
                mp = Vec3(pt.x, pt.y, Float32(2.0) * pivot - pt.z)
                if pl.has_explicit_uv:
                    mu_ax = Vec3(pl.u_axis.x, pl.u_axis.y, -pl.u_axis.z)
                    mv_ax = Vec3(pl.v_axis.x, pl.v_axis.y, -pl.v_axis.z)
                    u_off = pl.u_offset + Float32(2.0) * pivot * pl.u_axis.z / su
                    v_off = pl.v_offset + Float32(2.0) * pivot * pl.v_axis.z / sv
            var mrot = -pl.uv_rot_deg if pl.has_explicit_uv else pl.uv_rot_deg
            var n_norm = mn.normalized()
            out.planes.append(
                BrushPlane(
                    n_norm,
                    n_norm.dot(mp),
                    pl.material,
                    mu_ax,
                    u_off,
                    mv_ax,
                    v_off,
                    mrot,
                    pl.u_scale,
                    pl.v_scale,
                    pl.has_explicit_uv,
                    pl.face_color,
                )
            )
        return out^


struct LevelEntity(Copyable, Movable):
    """Named point entity (spawn, objective, light, interior seed)."""

    var kind: String
    var name: String
    var pos: Vec3
    var yaw_deg: Float32

    def __init__(
        out self,
        kind: String,
        pos: Vec3,
        name: String = "",
        yaw_deg: Float32 = Float32(0.0),
    ):
        self.kind = kind
        self.name = name if name.byte_length() > 0 else kind
        self.pos = pos
        self.yaw_deg = yaw_deg


# ---------------------------------------------------------------------------
# 2. Exact Sutherland-Hodgman 3D Half-Space Polygonizer
# ---------------------------------------------------------------------------


def _tangent_basis(n: Vec3) -> Tuple[Vec3, Vec3]:
    var ref_v = Vec3(0, 1, 0) if abs(n.y) < Float32(0.9) else Vec3(1, 0, 0)
    var u = ref_v.cross(n).normalized()
    var v = n.cross(u).normalized()
    return (u, v)


def _clip_polygon_by_plane(poly: List[Vec3], plane: BrushPlane) -> List[Vec3]:
    var out = List[Vec3]()
    var n = len(poly)
    if n < 3:
        return out^
    for i in range(n):
        var a = poly[i]
        var b = poly[(i + 1) % n]
        var da = plane.normal.dot(a) - plane.dist
        var db = plane.normal.dot(b) - plane.dist
        var a_in = da <= _PLANE_EPS
        var b_in = db <= _PLANE_EPS
        if a_in and b_in:
            out.append(b)
        elif a_in and not b_in:
            var denom = da - db
            if abs(denom) > Float32(1.0e-8):
                var t = da / denom
                out.append(a + (b - a) * max(Float32(0.0), min(Float32(1.0), t)))
        elif (not a_in) and b_in:
            var denom = da - db
            if abs(denom) > Float32(1.0e-8):
                var t = da / denom
                out.append(a + (b - a) * max(Float32(0.0), min(Float32(1.0), t)))
            out.append(b)
    # Remove near-duplicate consecutive vertices
    var clean = List[Vec3]()
    for i in range(len(out)):
        var cur = out[i]
        if len(clean) == 0 or (cur - clean[len(clean) - 1]).length_squared() > Float32(1.0e-7):
            clean.append(cur)
    if len(clean) >= 2 and (clean[0] - clean[len(clean) - 1]).length_squared() <= Float32(1.0e-7):
        _ = clean.pop()
    return clean^


def _material_color_for_face(material: String, fallback_color: UInt32, face_color: UInt32) -> UInt32:
    """Resolves a deterministic per-face ARGB color from `face_color` or `BrushPlane.material`."""
    if face_color != 0:
        return face_color
    if material.byte_length() == 0 or material == "stone":
        return fallback_color
    if material == "brick" or material == "red_brick":
        return 0xFFB85C48
    if material == "wood" or material == "oak" or material == "timber":
        return 0xFF9C7248
    if material == "metal" or material == "steel" or material == "iron":
        return 0xFF8C96A2
    if material == "concrete":
        return 0xFFB8B8B4
    if material == "ashlar":
        return 0xFFD8D0C2
    if material == "glass":
        return 0xFF88BCD4
    if material == "grass" or material == "moss":
        return 0xFF5D8A48
    if material == "trim" or material == "gold":
        return 0xFFD4B064
    if material == "cut":
        return 0xFFBEB6AA
    # Deterministic FNV-1a tint for arbitrary custom material names
    var h = UInt32(2166136261)
    for b in material.as_bytes():
        h = (h ^ UInt32(b)) * UInt32(16777619)
    var r = 96 + Int(h & UInt32(0x7F))
    var g = 96 + Int((h >> 8) & UInt32(0x7F))
    var bl = 96 + Int((h >> 16) & UInt32(0x7F))
    return (UInt32(0xFF) << 24) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(bl)


def _eval_face_uv(pi: BrushPlane, p: Vec3, fallback_u: Vec3, fallback_v: Vec3, uv_scale: Float32) -> Tuple[Float32, Float32]:
    """Evaluates Valve 220 explicit UV projection (axes, offsets, rotation, scales) or fallback tangent projection."""
    if pi.has_explicit_uv:
        var ua = pi.u_axis if pi.u_axis.length_squared() > Float32(1.0e-8) else fallback_u
        var va = pi.v_axis if pi.v_axis.length_squared() > Float32(1.0e-8) else fallback_v
        var su = pi.u_scale if abs(pi.u_scale) > Float32(1.0e-5) else Float32(1.0)
        var sv = pi.v_scale if abs(pi.v_scale) > Float32(1.0e-5) else Float32(1.0)
        var u0 = p.dot(ua) / su
        var v0 = p.dot(va) / sv
        if abs(pi.uv_rot_deg) > Float32(1.0e-4):
            var rad = pi.uv_rot_deg * (_PI / Float32(180.0))
            var cr = cos(rad)
            var sr = sin(rad)
            var ru = u0 * cr - v0 * sr
            var rv = u0 * sr + v0 * cr
            u0 = ru
            v0 = rv
        return ((u0 + pi.u_offset) * uv_scale, (v0 + pi.v_offset) * uv_scale)
    return (p.dot(fallback_u) * uv_scale, p.dot(fallback_v) * uv_scale)


def compile_brush_to_mesh(
    brush: BrushSolid,
    mut mesh: NativeMesh,
    uv_scale: Float32 = Float32(0.5),
    material_filter: String = "",
) -> Int:
    """Polygonizes a convex half-space `BrushSolid` and appends its triangles to `mesh`.

    Honors per-face `BrushPlane.material` colors/filters and Valve 220 explicit UV projection tokens.
    Returns the number of triangles appended.
    """
    var np = len(brush.planes)
    if np < 4:
        return 0
    var has_filter = material_filter.byte_length() > 0
    var tris_added = 0
    var huge = Float32(4096.0)

    for i in range(np):
        ref pi = brush.planes[i]
        if has_filter and pi.material != material_filter:
            continue
        var basis = _tangent_basis(pi.normal)
        var u_ax = basis[0]
        var v_ax = basis[1]
        var center = pi.normal * pi.dist
        # Build CCW quad when viewed from outside (+pi.normal): u x v == pi.normal
        var poly = List[Vec3]()
        poly.append(center - u_ax * huge - v_ax * huge)
        poly.append(center + u_ax * huge - v_ax * huge)
        poly.append(center + u_ax * huge + v_ax * huge)
        poly.append(center - u_ax * huge + v_ax * huge)

        for j in range(np):
            if j == i:
                continue
            poly = _clip_polygon_by_plane(poly, brush.planes[j])
            if len(poly) < 3:
                break
        if len(poly) < 3:
            continue

        # Verify polygon winding aligns with outward normal
        var face_n = Vec3(0, 0, 0)
        for k in range(1, len(poly) - 1):
            face_n = face_n + (poly[k] - poly[0]).cross(poly[k + 1] - poly[0])
        if face_n.length_squared() < Float32(1.0e-10):
            continue
        var flip = face_n.dot(pi.normal) < Float32(0.0)

        var fc = _material_color_for_face(pi.material, brush.color, pi.face_color)
        var r = UInt8((fc >> 16) & 255)
        var g = UInt8((fc >> 8) & 255)
        var b = UInt8(fc & 255)
        var a = UInt8((fc >> 24) & 255)

        var base_v = mesh.vertex_count()
        for k in range(len(poly)):
            var p = poly[k]
            var uv = _eval_face_uv(pi, p, u_ax, v_ax, uv_scale)
            mesh.positions.append(p.x)
            mesh.positions.append(p.y)
            mesh.positions.append(p.z)
            mesh.normals.append(pi.normal.x)
            mesh.normals.append(pi.normal.y)
            mesh.normals.append(pi.normal.z)
            mesh.texcoords.append(uv[0])
            mesh.texcoords.append(uv[1])
            mesh.colors.append(r)
            mesh.colors.append(g)
            mesh.colors.append(b)
            mesh.colors.append(a)
            mesh.ao.append(UInt8(255))

        for k in range(1, len(poly) - 1):
            if not flip:
                mesh.indices.append(base_v)
                mesh.indices.append(base_v + k)
                mesh.indices.append(base_v + k + 1)
            else:
                mesh.indices.append(base_v)
                mesh.indices.append(base_v + k + 1)
                mesh.indices.append(base_v + k)
            tris_added += 1
    return tris_added


def compile_level_meshes_by_material(
    level: BrushLevel,
    uv_scale: Float32 = Float32(0.5),
) -> List[Tuple[String, NativeMesh]]:
    """Compiles CSG-evaluated level solids into separate per-material `(material_name, NativeMesh)` buckets."""
    var solids = level.compile_csg_solids()
    var mats = List[String]()
    for si in range(len(solids)):
        ref sb = solids[si]
        for pi in range(len(sb.planes)):
            var mname = sb.planes[pi].material
            var seen = False
            for mi in range(len(mats)):
                if mats[mi] == mname:
                    seen = True
                    break
            if not seen:
                mats.append(mname)
    var out = List[Tuple[String, NativeMesh]]()
    for mi in range(len(mats)):
        var mesh = NativeMesh()
        for si in range(len(solids)):
            _ = compile_brush_to_mesh(solids[si], mesh, uv_scale, mats[mi])
        if mesh.triangle_count() > 0:
            mesh.ensure_bounds()
            out.append((mats[mi], mesh^))
    return out^


def make_box_brush(
    min_p: Vec3,
    max_p: Vec3,
    brush_id: Int = 0,
    material: String = "stone",
    entity_class: String = "worldspawn",
    color: UInt32 = 0xFFD2CCC0,
    is_solid: Bool = True,
) -> BrushSolid:
    var lo = Vec3(min(min_p.x, max_p.x), min(min_p.y, max_p.y), min(min_p.z, max_p.z))
    var hi = Vec3(max(min_p.x, max_p.x), max(min_p.y, max_p.y), max(min_p.z, max_p.z))
    var b = BrushSolid(brush_id, entity_class, color, is_solid)
    b.add_plane(Vec3(1, 0, 0), hi.x, material)
    b.add_plane(Vec3(-1, 0, 0), -lo.x, material)
    b.add_plane(Vec3(0, 1, 0), hi.y, material)
    b.add_plane(Vec3(0, -1, 0), -lo.y, material)
    b.add_plane(Vec3(0, 0, 1), hi.z, material)
    b.add_plane(Vec3(0, 0, -1), -lo.z, material)
    return b^


# ---------------------------------------------------------------------------
# 3. BrushLevel Builder & Valve 220 .map Exporter
# ---------------------------------------------------------------------------


struct BrushLevel(Copyable, Movable):
    """Declarative convex-brush whitebox level with symmetry, CSG carving, and `.map` export."""

    var name: String
    var brushes: List[BrushSolid]
    var entities: List[LevelEntity]
    var next_id: Int

    def __init__(out self, name: String = "level"):
        self.name = name
        self.brushes = List[BrushSolid]()
        self.entities = List[LevelEntity]()
        self.next_id = 1

    def _alloc_id(mut self) -> Int:
        var bid = self.next_id
        self.next_id += 1
        return bid

    def add_brush(mut self, var brush: BrushSolid) -> Int:
        var bid = self._alloc_id()
        brush.brush_id = bid
        self.brushes.append(brush^)
        return bid

    def add_box(
        mut self,
        min_p: Vec3,
        max_p: Vec3,
        material: String = "stone",
        entity_class: String = "worldspawn",
        color: UInt32 = 0xFFD2CCC0,
        is_solid: Bool = True,
    ) -> Int:
        var bid = self._alloc_id()
        self.brushes.append(make_box_brush(min_p, max_p, bid, material, entity_class, color, is_solid))
        return bid

    def add_hollow_room(
        mut self,
        inner_min: Vec3,
        inner_max: Vec3,
        wall_t: Float32 = Float32(0.5),
        material: String = "stone",
        color: UInt32 = 0xFFC8C2B6,
    ):
        """Adds 6 sealing brushes (floor, ceiling, 4 walls) enclosing `[inner_min, inner_max]`."""
        var t = max(Float32(0.05), wall_t)
        # Floor & ceiling span full outer footprint to prevent corner diagonal leaks
        _ = self.add_box(
            Vec3(inner_min.x - t, inner_min.y - t, inner_min.z - t),
            Vec3(inner_max.x + t, inner_min.y, inner_max.z + t),
            material,
            "worldspawn",
            color,
        )
        _ = self.add_box(
            Vec3(inner_min.x - t, inner_max.y, inner_min.z - t),
            Vec3(inner_max.x + t, inner_max.y + t, inner_max.z + t),
            material,
            "worldspawn",
            color,
        )
        # -X and +X walls
        _ = self.add_box(
            Vec3(inner_min.x - t, inner_min.y, inner_min.z - t),
            Vec3(inner_min.x, inner_max.y, inner_max.z + t),
            material,
            "worldspawn",
            color,
        )
        _ = self.add_box(
            Vec3(inner_max.x, inner_min.y, inner_min.z - t),
            Vec3(inner_max.x + t, inner_max.y, inner_max.z + t),
            material,
            "worldspawn",
            color,
        )
        # -Z and +Z walls
        _ = self.add_box(
            Vec3(inner_min.x, inner_min.y, inner_min.z - t),
            Vec3(inner_max.x, inner_max.y, inner_min.z),
            material,
            "worldspawn",
            color,
        )
        _ = self.add_box(
            Vec3(inner_min.x, inner_min.y, inner_max.z),
            Vec3(inner_max.x, inner_max.y, inner_max.z + t),
            material,
            "worldspawn",
            color,
        )

    def add_wall_with_opening(
        mut self,
        wall_min: Vec3,
        wall_max: Vec3,
        open_min: Vec3,
        open_max: Vec3,
        material: String = "stone",
        color: UInt32 = 0xFFC8C2B6,
    ):
        """Splits a box wall around a rectangular doorway/window opening into up to 4 leak-free brushes."""
        var wlo = Vec3(min(wall_min.x, wall_max.x), min(wall_min.y, wall_max.y), min(wall_min.z, wall_max.z))
        var whi = Vec3(max(wall_min.x, wall_max.x), max(wall_min.y, wall_max.y), max(wall_min.z, wall_max.z))
        var olo = Vec3(
            max(wlo.x, min(open_min.x, open_max.x)),
            max(wlo.y, min(open_min.y, open_max.y)),
            max(wlo.z, min(open_min.z, open_max.z)),
        )
        var ohi = Vec3(
            min(whi.x, max(open_min.x, open_max.x)),
            min(whi.y, max(open_min.y, open_max.y)),
            min(whi.z, max(open_min.z, open_max.z)),
        )
        var thin_x = (whi.x - wlo.x) <= (whi.z - wlo.z)
        if thin_x:
            # Wall spans Z and Y; opening cuts Z and Y
            if olo.z > wlo.z + Float32(1.0e-3):
                _ = self.add_box(wlo, Vec3(whi.x, whi.y, olo.z), material, "worldspawn", color)
            if ohi.z < whi.z - Float32(1.0e-3):
                _ = self.add_box(Vec3(wlo.x, wlo.y, ohi.z), whi, material, "worldspawn", color)
            if ohi.y < whi.y - Float32(1.0e-3):
                _ = self.add_box(Vec3(wlo.x, ohi.y, olo.z), Vec3(whi.x, whi.y, ohi.z), material, "worldspawn", color)
            if olo.y > wlo.y + Float32(1.0e-3):
                _ = self.add_box(Vec3(wlo.x, wlo.y, olo.z), Vec3(whi.x, olo.y, ohi.z), material, "worldspawn", color)
        else:
            # Wall spans X and Y; opening cuts X and Y
            if olo.x > wlo.x + Float32(1.0e-3):
                _ = self.add_box(wlo, Vec3(olo.x, whi.y, whi.z), material, "worldspawn", color)
            if ohi.x < whi.x - Float32(1.0e-3):
                _ = self.add_box(Vec3(ohi.x, wlo.y, wlo.z), whi, material, "worldspawn", color)
            if ohi.y < whi.y - Float32(1.0e-3):
                _ = self.add_box(Vec3(olo.x, ohi.y, wlo.z), Vec3(ohi.x, whi.y, whi.z), material, "worldspawn", color)
            if olo.y > wlo.y + Float32(1.0e-3):
                _ = self.add_box(Vec3(olo.x, wlo.y, wlo.z), Vec3(ohi.x, olo.y, whi.z), material, "worldspawn", color)

    def add_ramp(
        mut self,
        min_p: Vec3,
        max_p: Vec3,
        rise_dir: Int = 0,
        material: String = "stone",
        color: UInt32 = 0xFFB8B0A0,
    ) -> Int:
        """Adds a 5-plane convex wedge ramp.

        `rise_dir`: `0` = rises toward `+X`, `1` = `-X`, `2` = `+Z`, `3` = `-Z`.
        """
        var lo = Vec3(min(min_p.x, max_p.x), min(min_p.y, max_p.y), min(min_p.z, max_p.z))
        var hi = Vec3(max(min_p.x, max_p.x), max(min_p.y, max_p.y), max(min_p.z, max_p.z))
        var dx = max(Float32(1.0e-3), hi.x - lo.x)
        var dy = max(Float32(1.0e-3), hi.y - lo.y)
        var dz = max(Float32(1.0e-3), hi.z - lo.z)
        var b = BrushSolid(self._alloc_id(), "worldspawn", color, True)
        b.add_plane(Vec3(0, -1, 0), -lo.y, material)
        if rise_dir == 0:
            b.add_plane(Vec3(1, 0, 0), hi.x, material)
            b.add_plane(Vec3(0, 0, 1), hi.z, material)
            b.add_plane(Vec3(0, 0, -1), -lo.z, material)
            var slope_n = Vec3(-dy, dx, 0).normalized()
            b.planes.append(BrushPlane.from_point_normal(Vec3(lo.x, lo.y, lo.z), slope_n, material))
        elif rise_dir == 1:
            b.add_plane(Vec3(-1, 0, 0), -lo.x, material)
            b.add_plane(Vec3(0, 0, 1), hi.z, material)
            b.add_plane(Vec3(0, 0, -1), -lo.z, material)
            var slope_n = Vec3(dy, dx, 0).normalized()
            b.planes.append(BrushPlane.from_point_normal(Vec3(hi.x, lo.y, lo.z), slope_n, material))
        elif rise_dir == 2:
            b.add_plane(Vec3(0, 0, 1), hi.z, material)
            b.add_plane(Vec3(1, 0, 0), hi.x, material)
            b.add_plane(Vec3(-1, 0, 0), -lo.x, material)
            var slope_n = Vec3(0, dz, -dy).normalized()
            b.planes.append(BrushPlane.from_point_normal(Vec3(lo.x, lo.y, lo.z), slope_n, material))
        else:
            b.add_plane(Vec3(0, 0, -1), -lo.z, material)
            b.add_plane(Vec3(1, 0, 0), hi.x, material)
            b.add_plane(Vec3(-1, 0, 0), -lo.x, material)
            var slope_n = Vec3(0, dz, dy).normalized()
            b.planes.append(BrushPlane.from_point_normal(Vec3(lo.x, lo.y, hi.z), slope_n, material))
        var bid = b.brush_id
        self.brushes.append(b^)
        return bid

    def add_arch(
        mut self,
        center: Vec3,
        inner_radius: Float32,
        ring_thickness: Float32,
        depth: Float32,
        segments: Int = 6,
        span_along_x: Bool = True,
        material: String = "ashlar",
        color: UInt32 = 0xFFD8D0C2,
    ):
        """Adds `segments` convex voussoir brushes forming a 180-degree semicircular arch."""
        var segs = max(3, segments)
        var r_in = max(Float32(0.1), inner_radius)
        var r_out = r_in + max(Float32(0.1), ring_thickness)
        var hd = max(Float32(0.05), depth * Float32(0.5))
        for i in range(segs):
            var a0 = _PI * Float32(i) / Float32(segs)
            var a1 = _PI * Float32(i + 1) / Float32(segs)
            var am = Float32(0.5) * (a0 + a1)
            var b = BrushSolid(self._alloc_id(), "worldspawn", color, True)
            # Radial normal at midpoint: outward at r_out, inward at r_in
            var c_mid = cos(am)
            var s_mid = sin(am)
            var c0 = cos(a0)
            var s0 = sin(a0)
            var c1 = cos(a1)
            var s1 = sin(a1)
            if span_along_x:
                b.add_plane(Vec3(0, 0, 1), center.z + hd, material)
                b.add_plane(Vec3(0, 0, -1), -(center.z - hd), material)
                # Outer chord plane at r_out
                b.planes.append(
                    BrushPlane.from_point_normal(
                        Vec3(center.x + c_mid * r_out, center.y + s_mid * r_out, center.z),
                        Vec3(c_mid, s_mid, 0),
                        material,
                    )
                )
                # Inner chord plane at r_in * cos(half_step)
                var r_in_chord = r_in * cos(Float32(0.5) * (a1 - a0))
                b.planes.append(
                    BrushPlane.from_point_normal(
                        Vec3(center.x + c_mid * r_in_chord, center.y + s_mid * r_in_chord, center.z),
                        Vec3(-c_mid, -s_mid, 0),
                        material,
                    )
                )
                # Side radial cut planes at a0 and a1
                b.planes.append(BrushPlane.from_point_normal(center, Vec3(s0, -c0, 0), material))
                b.planes.append(BrushPlane.from_point_normal(center, Vec3(-s1, c1, 0), material))
            else:
                b.add_plane(Vec3(1, 0, 0), center.x + hd, material)
                b.add_plane(Vec3(-1, 0, 0), -(center.x - hd), material)
                b.planes.append(
                    BrushPlane.from_point_normal(
                        Vec3(center.x, center.y + s_mid * r_out, center.z + c_mid * r_out),
                        Vec3(0, s_mid, c_mid),
                        material,
                    )
                )
                var r_in_chord = r_in * cos(Float32(0.5) * (a1 - a0))
                b.planes.append(
                    BrushPlane.from_point_normal(
                        Vec3(center.x, center.y + s_mid * r_in_chord, center.z + c_mid * r_in_chord),
                        Vec3(0, -s_mid, -c_mid),
                        material,
                    )
                )
                b.planes.append(BrushPlane.from_point_normal(center, Vec3(0, -c0, s0), material))
                b.planes.append(BrushPlane.from_point_normal(center, Vec3(0, c1, -s1), material))
            self.brushes.append(b^)

    def add_stair_shaft(
        mut self,
        origin: Vec3,
        width: Float32,
        step_count: Int,
        step_rise: Float32 = Float32(0.25),
        step_run: Float32 = Float32(0.45),
        along_x: Bool = True,
        material: String = "stone",
        color: UInt32 = 0xFFC0B8A8,
    ):
        """Adds `step_count` stacked solid convex step brushes rising from `origin`."""
        var steps = max(1, step_count)
        for s in range(steps):
            var y0 = origin.y + Float32(s) * step_rise
            var y1 = origin.y + Float32(s + 1) * step_rise
            if along_x:
                var x0 = origin.x + Float32(s) * step_run
                var x1 = origin.x + Float32(steps) * step_run
                _ = self.add_box(
                    Vec3(x0, y0, origin.z),
                    Vec3(x1, y1, origin.z + width),
                    material,
                    "worldspawn",
                    color,
                )
            else:
                var z0 = origin.z + Float32(s) * step_run
                var z1 = origin.z + Float32(steps) * step_run
                _ = self.add_box(
                    Vec3(origin.x, y0, z0),
                    Vec3(origin.x + width, y1, z1),
                    material,
                    "worldspawn",
                    color,
                )

    def add_entity(mut self, kind: String, pos: Vec3, name: String = "", yaw_deg: Float32 = Float32(0.0)):
        self.entities.append(LevelEntity(kind, pos, name, yaw_deg))

    def mirror(mut self, axis: Int = 0, pivot: Float32 = Float32(0.0), suffix: String = "_mirrored"):
        """1-line competitive map symmetry: mirrors all current brushes and entities across `axis`."""
        var orig_b = len(self.brushes)
        for i in range(orig_b):
            var bid = self._alloc_id()
            self.brushes.append(self.brushes[i].mirrored(axis, pivot, bid))
        var orig_e = len(self.entities)
        for i in range(orig_e):
            ref ent = self.entities[i]
            var mp: Vec3
            var myaw = ent.yaw_deg
            if axis == 0:
                mp = Vec3(Float32(2.0) * pivot - ent.pos.x, ent.pos.y, ent.pos.z)
                myaw = Float32(180.0) - ent.yaw_deg
            elif axis == 1:
                mp = Vec3(ent.pos.x, Float32(2.0) * pivot - ent.pos.y, ent.pos.z)
            else:
                mp = Vec3(ent.pos.x, ent.pos.y, Float32(2.0) * pivot - ent.pos.z)
                myaw = -ent.yaw_deg
            self.entities.append(LevelEntity(ent.kind, mp, ent.name + suffix, myaw))

    def add_subtractive_box(
        mut self,
        min_p: Vec3,
        max_p: Vec3,
        material: String = "void",
    ) -> Int:
        """Adds a subtractive (`is_solid=False`) convex carving box that carves all prior solid brushes."""
        var lo = Vec3(min(min_p.x, max_p.x), min(min_p.y, max_p.y), min(min_p.z, max_p.z))
        var hi = Vec3(max(min_p.x, max_p.x), max(min_p.y, max_p.y), max(min_p.z, max_p.z))
        var b = BrushSolid(self._alloc_id(), "worldspawn", 0xFFFF6666, False)
        b.add_plane(Vec3(1, 0, 0), hi.x, material)
        b.add_plane(Vec3(-1, 0, 0), -lo.x, material)
        b.add_plane(Vec3(0, 1, 0), hi.y, material)
        b.add_plane(Vec3(0, -1, 0), -lo.y, material)
        b.add_plane(Vec3(0, 0, 1), hi.z, material)
        b.add_plane(Vec3(0, 0, -1), -lo.z, material)
        var bid = b.brush_id
        self.brushes.append(b^)
        return bid

    def compile_csg_solids(self) -> List[BrushSolid]:
        """Evaluates additive and subtractive (`!is_solid`) brushes in order via `brush_subtract`."""
        var active = List[BrushSolid]()
        var next_id = self.next_id + 10000
        for i in range(len(self.brushes)):
            ref b = self.brushes[i]
            if b.is_solid:
                active.append(b.copy())
            else:
                var next_active = List[BrushSolid]()
                for ai in range(len(active)):
                    var frags = brush_subtract(active[ai], b, next_id)
                    next_id += max(1, len(frags))
                    for fi in range(len(frags)):
                        next_active.append(frags[fi].copy())
                active = next_active^
        return active^

    def build_mesh(self, uv_scale: Float32 = Float32(0.5)) -> NativeMesh:
        """Compiles all CSG-evaluated solid brushes (applying subtractive `!is_solid` carvers) into a `NativeMesh`."""
        var has_subtractive = False
        for i in range(len(self.brushes)):
            if not self.brushes[i].is_solid:
                has_subtractive = True
                break
        var mesh = NativeMesh()
        if not has_subtractive:
            for i in range(len(self.brushes)):
                if self.brushes[i].is_solid:
                    _ = compile_brush_to_mesh(self.brushes[i], mesh, uv_scale)
            return mesh^
        var solids = self.compile_csg_solids()
        for i in range(len(solids)):
            _ = compile_brush_to_mesh(solids[i], mesh, uv_scale)
        return mesh^

    def compute_bounds(self) -> Tuple[Vec3, Vec3]:
        """Computes tight world AABB across compiled geometry and entities."""
        var mesh = self.build_mesh()
        var has_any = False
        var lo = Vec3(0, 0, 0)
        var hi = Vec3(0, 0, 0)
        var vc = mesh.vertex_count()
        for i in range(vc):
            var p = Vec3(mesh.positions[i * 3], mesh.positions[i * 3 + 1], mesh.positions[i * 3 + 2])
            if not has_any:
                lo = p
                hi = p
                has_any = True
            else:
                lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
                hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
        for i in range(len(self.entities)):
            var p = self.entities[i].pos
            if not has_any:
                lo = p
                hi = p
                has_any = True
            else:
                lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
                hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
        return (lo, hi)

    def to_valve220_map(self) -> String:
        """Exports the level in standard Valve 220 `.map` format (Quake/TrenchBroom/Godot/Unreal)."""
        var s = String("// Game: Flint\n// Format: Valve\n{\n\"classname\" \"worldspawn\"\n")
        for bi in range(len(self.brushes)):
            ref b = self.brushes[bi]
            if b.entity_class != "worldspawn":
                continue
            s += "// brush " + String(b.brush_id) + "\n{\n"
            for pi in range(len(b.planes)):
                ref pl = b.planes[pi]
                var basis = _tangent_basis(pl.normal)
                var u = pl.u_axis if (pl.has_explicit_uv and pl.u_axis.length_squared() > Float32(1.0e-8)) else basis[0]
                var v = pl.v_axis if (pl.has_explicit_uv and pl.v_axis.length_squared() > Float32(1.0e-8)) else basis[1]
                var uoff = pl.u_offset if pl.has_explicit_uv else Float32(0.0)
                var voff = pl.v_offset if pl.has_explicit_uv else Float32(0.0)
                var urot = pl.uv_rot_deg if pl.has_explicit_uv else Float32(0.0)
                var uscl = pl.u_scale if pl.has_explicit_uv else Float32(1.0)
                var vscl = pl.v_scale if pl.has_explicit_uv else Float32(1.0)
                var p0 = pl.normal * pl.dist
                var p1 = p0 + basis[1] * Float32(64.0)
                var p2 = p0 + basis[0] * Float32(64.0)
                s += (
                    "( "
                    + String(Float64(p0.x)) + " " + String(Float64(p0.y)) + " " + String(Float64(p0.z))
                    + " ) ( "
                    + String(Float64(p1.x)) + " " + String(Float64(p1.y)) + " " + String(Float64(p1.z))
                    + " ) ( "
                    + String(Float64(p2.x)) + " " + String(Float64(p2.y)) + " " + String(Float64(p2.z))
                    + " ) " + pl.material + " [ "
                    + String(Float64(u.x)) + " " + String(Float64(u.y)) + " " + String(Float64(u.z))
                    + " " + String(Float64(uoff)) + " ] [ "
                    + String(Float64(v.x)) + " " + String(Float64(v.y)) + " " + String(Float64(v.z))
                    + " " + String(Float64(voff)) + " ] "
                    + String(Float64(urot)) + " " + String(Float64(uscl)) + " " + String(Float64(vscl)) + "\n"
                )
            s += "}\n"
        s += "}\n"
        for ei in range(len(self.entities)):
            ref ent = self.entities[ei]
            s += "{\n\"classname\" \"" + ent.kind + "\"\n\"targetname\" \"" + ent.name + "\"\n"
            s += (
                "\"origin\" \""
                + String(Float64(ent.pos.x)) + " "
                + String(Float64(ent.pos.y)) + " "
                + String(Float64(ent.pos.z)) + "\"\n"
            )
            s += "\"angle\" \"" + String(Float64(ent.yaw_deg)) + "\"\n}\n"
        return s^


# ---------------------------------------------------------------------------
# 4. Voxel Occupancy Grid & 3D Leak Flood-Fill Witness Path Auditor
# ---------------------------------------------------------------------------


struct LevelVoxelGrid(Copyable, Movable):
    """3D solid-occupancy grid with a 1-voxel exterior void shell for leak & nav verification."""

    var origin: Vec3
    var voxel_size: Float32
    var nx: Int
    var ny: Int
    var nz: Int
    var solid: List[UInt8]

    def __init__(out self, origin: Vec3, voxel_size: Float32, nx: Int, ny: Int, nz: Int):
        self.origin = origin
        self.voxel_size = max(Float32(0.05), voxel_size)
        self.nx = max(3, nx)
        self.ny = max(3, ny)
        self.nz = max(3, nz)
        self.solid = List[UInt8](length=self.nx * self.ny * self.nz, fill=UInt8(0))

    @always_inline
    def idx(self, x: Int, y: Int, z: Int) -> Int:
        return (y * self.nz + z) * self.nx + x

    @always_inline
    def in_bounds(self, x: Int, y: Int, z: Int) -> Bool:
        return x >= 0 and x < self.nx and y >= 0 and y < self.ny and z >= 0 and z < self.nz

    @always_inline
    def is_border(self, x: Int, y: Int, z: Int) -> Bool:
        return x == 0 or y == 0 or z == 0 or x == self.nx - 1 or y == self.ny - 1 or z == self.nz - 1

    def world_to_voxel(self, p: Vec3) -> Tuple[Int, Int, Int]:
        var vx = Int(floor((p.x - self.origin.x) / self.voxel_size))
        var vy = Int(floor((p.y - self.origin.y) / self.voxel_size))
        var vz = Int(floor((p.z - self.origin.z) / self.voxel_size))
        return (
            max(0, min(self.nx - 1, vx)),
            max(0, min(self.ny - 1, vy)),
            max(0, min(self.nz - 1, vz)),
        )

    def voxel_center(self, x: Int, y: Int, z: Int) -> Vec3:
        return Vec3(
            self.origin.x + (Float32(x) + Float32(0.5)) * self.voxel_size,
            self.origin.y + (Float32(y) + Float32(0.5)) * self.voxel_size,
            self.origin.z + (Float32(z) + Float32(0.5)) * self.voxel_size,
        )


def rasterize_level_voxels(level: BrushLevel, voxel_size: Float32 = Float32(0.5)) -> LevelVoxelGrid:
    """Rasterizes CSG-compiled solid convex brushes (`compile_csg_solids`) into a padded 3D voxel occupancy grid."""
    var vs = max(Float32(0.1), voxel_size)
    var bounds = level.compute_bounds()
    var lo = bounds[0] - Vec3(vs * Float32(2.0), vs * Float32(2.0), vs * Float32(2.0))
    var hi = bounds[1] + Vec3(vs * Float32(2.0), vs * Float32(2.0), vs * Float32(2.0))
    var nx = max(4, Int(floor((hi.x - lo.x) / vs)) + 1)
    var ny = max(4, Int(floor((hi.y - lo.y) / vs)) + 1)
    var nz = max(4, Int(floor((hi.z - lo.z) / vs)) + 1)
    var grid = LevelVoxelGrid(lo, vs, nx, ny, nz)
    var half_margin = vs * Float32(0.05)
    var solids = level.compile_csg_solids()

    for y in range(ny):
        var wy = lo.y + (Float32(y) + Float32(0.5)) * vs
        for z in range(nz):
            var wz = lo.z + (Float32(z) + Float32(0.5)) * vs
            for x in range(nx):
                var wx = lo.x + (Float32(x) + Float32(0.5)) * vs
                var p = Vec3(wx, wy, wz)
                for bi in range(len(solids)):
                    ref br = solids[bi]
                    if br.is_solid and br.contains_point(p, half_margin):
                        grid.solid[grid.idx(x, y, z)] = UInt8(1)
                        break
    return grid^


struct LeakAuditResult(Copyable, Movable):
    """Result of 3D interior-to-void flood-fill leak verification."""

    var is_sealed: Bool
    var leaking_seeds: Int
    var leaking_seed_name: String
    var witness_path: List[Vec3]

    def __init__(out self):
        self.is_sealed = True
        self.leaking_seeds = 0
        self.leaking_seed_name = ""
        self.witness_path = List[Vec3]()


def audit_level_leaks(
    level: BrushLevel,
    voxel_size: Float32 = Float32(0.5),
) -> LeakAuditResult:
    """BFS flood-fill from every entity position; detects any escape path to the exterior void.

    If a leak exists, `witness_path` holds the exact shortest 3D polyline from the
    interior seed through the unsealed opening to the exterior void shell.
    """
    var res = LeakAuditResult()
    if len(level.entities) == 0:
        return res^
    var grid = rasterize_level_voxels(level, voxel_size)
    var total = grid.nx * grid.ny * grid.nz
    var dx_list: List[Int] = [1, -1, 0, 0, 0, 0]
    var dy_list: List[Int] = [0, 0, 1, -1, 0, 0]
    var dz_list: List[Int] = [0, 0, 0, 0, 1, -1]

    for ei in range(len(level.entities)):
        ref ent = level.entities[ei]
        var sv = grid.world_to_voxel(ent.pos)
        var sidx = grid.idx(sv[0], sv[1], sv[2])
        if grid.solid[sidx] != 0:
            # Entity embedded in solid geometry counts as unsealed placement issue
            res.is_sealed = False
            res.leaking_seeds += 1
            if res.leaking_seed_name.byte_length() == 0:
                res.leaking_seed_name = ent.name
                res.witness_path.append(ent.pos)
            continue

        var parent = List[Int](length=total, fill=-2)
        var queue = List[Int]()
        parent[sidx] = -1
        queue.append(sidx)
        var head = 0
        var escaped = -1

        while head < len(queue):
            var cur = queue[head]
            head += 1
            var cx = cur % grid.nx
            var rem = cur // grid.nx
            var cz = rem % grid.nz
            var cy = rem // grid.nz
            if grid.is_border(cx, cy, cz):
                escaped = cur
                break
            for d in range(6):
                var nx_i = cx + dx_list[d]
                var ny_i = cy + dy_list[d]
                var nz_i = cz + dz_list[d]
                if not grid.in_bounds(nx_i, ny_i, nz_i):
                    continue
                var nidx = grid.idx(nx_i, ny_i, nz_i)
                if grid.solid[nidx] != 0 or parent[nidx] != -2:
                    continue
                parent[nidx] = cur
                queue.append(nidx)

        if escaped >= 0:
            res.is_sealed = False
            res.leaking_seeds += 1
            if len(res.witness_path) == 0:
                res.leaking_seed_name = ent.name
                var rev = List[Vec3]()
                var walk = escaped
                while walk >= 0:
                    var wx = walk % grid.nx
                    var wrem = walk // grid.nx
                    var wz = wrem % grid.nz
                    var wy = wrem // grid.nz
                    rev.append(grid.voxel_center(wx, wy, wz))
                    walk = parent[walk]
                for k in range(len(rev) - 1, -1, -1):
                    res.witness_path.append(rev[k])
    return res^


# ---------------------------------------------------------------------------
# 5. Capsule-Cleared A* Navigation & Disjoint Flank Route Auditor
# ---------------------------------------------------------------------------


struct NavFlankAuditResult(Copyable, Movable):
    """Player-capsule A* reachability and corridor-disjoint flank route report."""

    var reachable: Bool
    var shortest_path_length_m: Float32
    var flank_route_count: Int
    var shortest_path: List[Vec3]

    def __init__(out self):
        self.reachable = False
        self.shortest_path_length_m = Float32(0.0)
        self.flank_route_count = 0
        self.shortest_path = List[Vec3]()


def _is_walkable_cell(
    grid: LevelVoxelGrid,
    x: Int,
    y: Int,
    z: Int,
    radius_vox: Int,
    height_vox: Int,
) -> Bool:
    if x < radius_vox or x >= grid.nx - radius_vox or z < radius_vox or z >= grid.nz - radius_vox:
        return False
    if y <= 0 or y + height_vox >= grid.ny:
        return False
    # Solid floor directly below (x, y, z)
    if grid.solid[grid.idx(x, y - 1, z)] == 0:
        return False
    # Capsule volume must be empty
    for dy in range(height_vox):
        for dz in range(-radius_vox, radius_vox + 1):
            for dx in range(-radius_vox, radius_vox + 1):
                if dx * dx + dz * dz <= radius_vox * radius_vox:
                    if grid.solid[grid.idx(x + dx, y + dy, z + dz)] != 0:
                        return False
    return True


def _run_walkable_astar(
    grid: LevelVoxelGrid,
    walkable: List[UInt8],
    blocked: List[UInt8],
    start_idx: Int,
    goal_idx: Int,
    max_step_vox: Int,
) -> List[Int]:
    var total = grid.nx * grid.ny * grid.nz
    var g_score = List[Float32](length=total, fill=Float32(1.0e18))
    var parent = List[Int](length=total, fill=-1)
    var closed = List[UInt8](length=total, fill=UInt8(0))

    var gx = goal_idx % grid.nx
    var grem = goal_idx // grid.nx
    var gz = grem % grid.nz
    var gy = grem // grid.nz

    var open_nodes = List[Int]()
    var open_f = List[Float32]()
    g_score[start_idx] = Float32(0.0)
    open_nodes.append(start_idx)
    open_f.append(Float32(0.0))

    var dxs: List[Int] = [1, -1, 0, 0, 1, 1, -1, -1]
    var dzs: List[Int] = [0, 0, 1, -1, 1, -1, 1, -1]
    var dcosts: List[Float32] = [
        Float32(1.0), Float32(1.0), Float32(1.0), Float32(1.0),
        Float32(1.4142135), Float32(1.4142135), Float32(1.4142135), Float32(1.4142135),
    ]

    while len(open_nodes) > 0:
        # Pop minimum-f node
        var best_pos = 0
        var best_f = open_f[0]
        for i in range(1, len(open_nodes)):
            if open_f[i] < best_f:
                best_f = open_f[i]
                best_pos = i
        var cur = open_nodes[best_pos]
        var last_i = len(open_nodes) - 1
        open_nodes[best_pos] = open_nodes[last_i]
        open_f[best_pos] = open_f[last_i]
        _ = open_nodes.pop()
        _ = open_f.pop()

        if closed[cur] != 0:
            continue
        closed[cur] = UInt8(1)
        if cur == goal_idx:
            var rev = List[Int]()
            var w = cur
            while w >= 0:
                rev.append(w)
                w = parent[w]
            var path = List[Int]()
            for k in range(len(rev) - 1, -1, -1):
                path.append(rev[k])
            return path^

        var cx = cur % grid.nx
        var crem = cur // grid.nx
        var cz = crem % grid.nz
        var cy = crem // grid.nz

        for d in range(8):
            var nx_i = cx + dxs[d]
            var nz_i = cz + dzs[d]
            if nx_i < 0 or nx_i >= grid.nx or nz_i < 0 or nz_i >= grid.nz:
                continue
            for dy in range(-max_step_vox, max_step_vox + 1):
                var ny_i = cy + dy
                if ny_i < 0 or ny_i >= grid.ny:
                    continue
                var nidx = grid.idx(nx_i, ny_i, nz_i)
                if walkable[nidx] == 0 or closed[nidx] != 0:
                    continue
                if blocked[nidx] != 0 and nidx != start_idx and nidx != goal_idx:
                    continue
                var step_c = dcosts[d] + Float32(abs(dy)) * Float32(0.5)
                var ng = g_score[cur] + step_c
                if ng < g_score[nidx]:
                    g_score[nidx] = ng
                    parent[nidx] = cur
                    var hdx = Float32(nx_i - gx)
                    var hdy = Float32(ny_i - gy)
                    var hdz = Float32(nz_i - gz)
                    var h = sqrt(hdx * hdx + hdy * hdy + hdz * hdz)
                    open_nodes.append(nidx)
                    open_f.append(ng + h)
    return List[Int]()


def _snap_to_walkable(grid: LevelVoxelGrid, walkable: List[UInt8], pos: Vec3) -> Int:
    var v = grid.world_to_voxel(pos)
    var best_idx = -1
    var best_d2 = 1_000_000_000
    for dy in range(-3, 4):
        for dz in range(-2, 3):
            for dx in range(-2, 3):
                var x = v[0] + dx
                var y = v[1] + dy
                var z = v[2] + dz
                if grid.in_bounds(x, y, z):
                    var idx = grid.idx(x, y, z)
                    if walkable[idx] != 0:
                        var d2 = dx * dx + dy * dy + dz * dz
                        if d2 < best_d2:
                            best_d2 = d2
                            best_idx = idx
    return best_idx


def audit_navigation_and_flanks(
    level: BrushLevel,
    start_pos: Vec3,
    goal_pos: Vec3,
    voxel_size: Float32 = Float32(0.5),
    capsule_radius: Float32 = Float32(0.35),
    capsule_height: Float32 = Float32(1.75),
    max_step_height: Float32 = Float32(0.5),
    flank_separation_m: Float32 = Float32(1.5),
    max_flanks: Int = 4,
) -> NavFlankAuditResult:
    """Verifies capsule-cleared A* reachability and counts corridor-disjoint flank routes."""
    var res = NavFlankAuditResult()
    var grid = rasterize_level_voxels(level, voxel_size)
    var total = grid.nx * grid.ny * grid.nz
    var r_vox = max(0, Int(floor(capsule_radius / grid.voxel_size)))
    var h_vox = max(1, Int(floor(capsule_height / grid.voxel_size + Float32(0.5))))
    var step_vox = max(1, Int(floor(max_step_height / grid.voxel_size + Float32(0.5))))

    var walkable = List[UInt8](length=total, fill=UInt8(0))
    for y in range(1, grid.ny - h_vox):
        for z in range(r_vox, grid.nz - r_vox):
            for x in range(r_vox, grid.nx - r_vox):
                if _is_walkable_cell(grid, x, y, z, r_vox, h_vox):
                    walkable[grid.idx(x, y, z)] = UInt8(1)

    var start_idx = _snap_to_walkable(grid, walkable, start_pos)
    var goal_idx = _snap_to_walkable(grid, walkable, goal_pos)
    if start_idx < 0 or goal_idx < 0:
        return res^

    var blocked = List[UInt8](length=total, fill=UInt8(0))
    var sep_vox = max(1, Int(floor(flank_separation_m / grid.voxel_size + Float32(0.5))))
    var end_guard = max(2, sep_vox + 1)

    var sx = start_idx % grid.nx
    var srem = start_idx // grid.nx
    var sz = srem % grid.nz
    var gx = goal_idx % grid.nx
    var grem = goal_idx // grid.nx
    var gz = grem % grid.nz

    for attempt in range(max(1, max_flanks)):
        var path_idx = _run_walkable_astar(grid, walkable, blocked, start_idx, goal_idx, step_vox)
        if len(path_idx) == 0:
            break
        res.flank_route_count += 1
        if attempt == 0:
            res.reachable = True
            var plen = Float32(0.0)
            for k in range(len(path_idx)):
                var pidx = path_idx[k]
                var px = pidx % grid.nx
                var prem = pidx // grid.nx
                var pz = prem % grid.nz
                var py = prem // grid.nz
                var wp = grid.voxel_center(px, py, pz)
                if k > 0:
                    plen += (wp - res.shortest_path[k - 1]).length()
                res.shortest_path.append(wp)
            res.shortest_path_length_m = plen
        # Mask out the interior corridor of this route to test for a disjoint flank
        var masked_any = False
        for k in range(len(path_idx)):
            var pidx = path_idx[k]
            var px = pidx % grid.nx
            var prem = pidx // grid.nx
            var pz = prem % grid.nz
            var py = prem // grid.nz
            var ds2 = (px - sx) * (px - sx) + (pz - sz) * (pz - sz)
            var dg2 = (px - gx) * (px - gx) + (pz - gz) * (pz - gz)
            if ds2 <= end_guard * end_guard or dg2 <= end_guard * end_guard:
                continue
            masked_any = True
            for by in range(max(0, py - 2), min(grid.ny, py + 3)):
                for bz in range(max(0, pz - sep_vox), min(grid.nz, pz + sep_vox + 1)):
                    for bx in range(max(0, px - sep_vox), min(grid.nx, px + sep_vox + 1)):
                        if (bx - px) * (bx - px) + (bz - pz) * (bz - pz) <= sep_vox * sep_vox:
                            blocked[grid.idx(bx, by, bz)] = UInt8(1)
        if not masked_any:
            break
    return res^


# ---------------------------------------------------------------------------
# 6. Analytic Ray-vs-Brush Sightline & Cover-Ratio Auditor
# ---------------------------------------------------------------------------


struct SightlineCoverAuditResult(Copyable, Movable):
    """Combat sightline and hard-cover verification metrics."""

    var direct_los: Bool
    var los_blocked_distance_m: Float32
    var cover_ratio: Float32
    var longest_sightline_m: Float32

    def __init__(out self):
        self.direct_los = False
        self.los_blocked_distance_m = Float32(0.0)
        self.cover_ratio = Float32(0.0)
        self.longest_sightline_m = Float32(0.0)


def raycast_level_brushes(level: BrushLevel, origin: Vec3, dir: Vec3, max_dist: Float32) -> Float32:
    """Exact analytic raycast against all CSG-evaluated solid convex brushes. Returns nearest hit `t` or `-1.0`."""
    var d = dir.normalized()
    var best_t = max_dist
    var hit = False
    var has_subtractive = False
    for i in range(len(level.brushes)):
        if not level.brushes[i].is_solid:
            has_subtractive = True
            break
    if not has_subtractive:
        for i in range(len(level.brushes)):
            ref br = level.brushes[i]
            if not br.is_solid:
                continue
            var t = br.intersect_ray(origin, d, best_t)
            if t >= Float32(1.0e-4) and t < best_t:
                best_t = t
                hit = True
        return best_t if hit else Float32(-1.0)
    var solids = level.compile_csg_solids()
    for i in range(len(solids)):
        var t = solids[i].intersect_ray(origin, d, best_t)
        if t >= Float32(1.0e-4) and t < best_t:
            best_t = t
            hit = True
    return best_t if hit else Float32(-1.0)


def audit_sightlines_and_cover(
    level: BrushLevel,
    observer_pos: Vec3,
    target_pos: Vec3,
    eye_height: Float32 = Float32(1.55),
    chest_height: Float32 = Float32(1.1),
    cover_radius_m: Float32 = Float32(4.0),
    radial_rays: Int = 16,
    max_sightline_m: Float32 = Float32(40.0),
) -> SightlineCoverAuditResult:
    """Checks direct spawn/observer-to-target LOS and samples radial hard-cover ratio."""
    var res = SightlineCoverAuditResult()
    var eye_a = observer_pos + Vec3(0, eye_height, 0)
    var eye_b = target_pos + Vec3(0, eye_height, 0)
    var delta = eye_b - eye_a
    var dist = delta.length()
    if dist < Float32(1.0e-4):
        res.direct_los = True
    else:
        var hit_t = raycast_level_brushes(level, eye_a, delta * (Float32(1.0) / dist), dist)
        if hit_t < Float32(0.0):
            res.direct_los = True
            res.los_blocked_distance_m = dist
        else:
            res.direct_los = False
            res.los_blocked_distance_m = hit_t

    var n_rays = max(4, radial_rays)
    var chest_o = observer_pos + Vec3(0, chest_height, 0)
    var covered = 0
    var max_s = Float32(0.0)
    for k in range(n_rays):
        var ang = Float32(2.0) * _PI * Float32(k) / Float32(n_rays)
        var rdir = Vec3(cos(ang), Float32(0.0), sin(ang))
        var t_cover = raycast_level_brushes(level, chest_o, rdir, cover_radius_m)
        if t_cover >= Float32(0.0):
            covered += 1
        var t_sight = raycast_level_brushes(level, eye_a, rdir, max_sightline_m)
        var s_len = t_sight if t_sight >= Float32(0.0) else max_sightline_m
        if s_len > max_s:
            max_s = s_len
    res.cover_ratio = Float32(covered) / Float32(n_rays)
    res.longest_sightline_m = max_s
    return res^


# ---------------------------------------------------------------------------
# 7. Exact Convex Subtractive CSG (`brush_subtract`), `.map` Import & Audit Overlay
# ---------------------------------------------------------------------------


def _brush_has_nonempty_volume(brush: BrushSolid) -> Bool:
    """Returns True iff the convex half-space intersection of `brush` has positive interior volume."""
    var np = len(brush.planes)
    if np < 4:
        return False
    var valid_faces = 0
    var huge = Float32(4096.0)
    var min_p = Vec3(Float32(1.0e9), Float32(1.0e9), Float32(1.0e9))
    var max_p = Vec3(Float32(-1.0e9), Float32(-1.0e9), Float32(-1.0e9))

    for i in range(np):
        ref pi = brush.planes[i]
        var basis = _tangent_basis(pi.normal)
        var u_ax = basis[0]
        var v_ax = basis[1]
        var center = pi.normal * pi.dist
        var poly = List[Vec3]()
        poly.append(center - u_ax * huge - v_ax * huge)
        poly.append(center + u_ax * huge - v_ax * huge)
        poly.append(center + u_ax * huge + v_ax * huge)
        poly.append(center - u_ax * huge + v_ax * huge)
        for j in range(np):
            if j == i:
                continue
            poly = _clip_polygon_by_plane(poly, brush.planes[j])
            if len(poly) < 3:
                break
        if len(poly) >= 3:
            # Compute polygon area to discard degenerate slivers
            var area2 = Float32(0.0)
            for k in range(1, len(poly) - 1):
                area2 += (poly[k] - poly[0]).cross(poly[k + 1] - poly[0]).length()
            if area2 > Float32(1.0e-5):
                valid_faces += 1
                for k in range(len(poly)):
                    var pt = poly[k]
                    min_p = Vec3(min(min_p.x, pt.x), min(min_p.y, pt.y), min(min_p.z, pt.z))
                    max_p = Vec3(max(max_p.x, pt.x), max(max_p.y, pt.y), max(max_p.z, pt.z))

    if valid_faces < 4:
        return False
    var ext = max_p - min_p
    return ext.x > Float32(1.0e-3) and ext.y > Float32(1.0e-3) and ext.z > Float32(1.0e-3)


def brush_subtract(
    solid: BrushSolid,
    cutter: BrushSolid,
    next_id_start: Int = 1000,
) -> List[BrushSolid]:
    """Exact convex half-space CSG subtraction `solid \\ cutter`.

    Decomposes `solid` into disjoint convex `BrushSolid` fragments strictly outside
    `cutter` by iteratively splitting the remaining core against each plane of `cutter`.
    Returns `[solid]` unchanged if `solid` and `cutter` do not overlap.
    """
    var out = List[BrushSolid]()
    if len(solid.planes) < 4:
        return out^
    if len(cutter.planes) < 4:
        out.append(solid.copy())
        return out^

    # Fast overlap test: check whether `solid ∩ cutter` has non-empty volume
    var inter = solid.copy()
    for ci in range(len(cutter.planes)):
        inter.planes.append(cutter.planes[ci].copy())
    if not _brush_has_nonempty_volume(inter):
        out.append(solid.copy())
        return out^

    # Iteratively peel off outside fragments along each cutter plane
    var rem = solid.copy()
    var cur_id = next_id_start
    for ci in range(len(cutter.planes)):
        ref cpl = cutter.planes[ci]
        # Fragment outside cutter plane `cpl`: add inverted half-space `dot(-n, p) <= -d`
        var outside = rem.copy()
        outside.brush_id = cur_id
        var flip_n = Vec3(-cpl.normal.x, -cpl.normal.y, -cpl.normal.z)
        var cut_mat = cpl.material if (cpl.material.byte_length() > 0 and cpl.material != "void") else "cut"
        outside.planes.append(BrushPlane(flip_n, -cpl.dist, cut_mat))
        if _brush_has_nonempty_volume(outside):
            out.append(outside^)
            cur_id += 1
        # Clip remaining core to inside of `cpl` for subsequent planes
        rem.planes.append(cpl.copy())
        if not _brush_has_nonempty_volume(rem):
            break

    return out^


def _parse_f32_token(tok: String, fallback: Float32 = Float32(0.0)) -> Float32:
    var b = tok.as_bytes()
    var n = len(b)
    if n == 0:
        return fallback
    var i = 0
    var neg = False
    if b[0] == 45:  # '-'
        neg = True
        i = 1
    elif b[0] == 43:  # '+'
        i = 1
    var int_part = Float64(0.0)
    var frac_part = Float64(0.0)
    var frac_div = Float64(1.0)
    var in_frac = False
    var has_digit = False
    var exp_val = 0
    var exp_neg = False
    var in_exp = False
    while i < n:
        var c = b[i]
        if c >= 48 and c <= 57:
            has_digit = True
            var d = Int(c - 48)
            if in_exp:
                exp_val = exp_val * 10 + d
            elif in_frac:
                frac_part = frac_part * Float64(10.0) + Float64(d)
                frac_div *= Float64(10.0)
            else:
                int_part = int_part * Float64(10.0) + Float64(d)
        elif c == 46 and not in_frac and not in_exp:  # '.'
            in_frac = True
        elif (c == 101 or c == 69) and not in_exp:  # 'e' or 'E'
            in_exp = True
            if i + 1 < n and b[i + 1] == 45:
                exp_neg = True
                i += 1
            elif i + 1 < n and b[i + 1] == 43:
                i += 1
        else:
            break
        i += 1
    if not has_digit:
        return fallback
    var val = int_part + frac_part / frac_div
    if in_exp and exp_val > 0:
        var p10 = Float64(1.0)
        for _ in range(min(30, exp_val)):
            p10 *= Float64(10.0)
        val = (val / p10) if exp_neg else (val * p10)
    if neg:
        val = -val
    return Float32(val)


def _split_ws_tokens(line: String) -> List[String]:
    var out = List[String]()
    var b = line.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        while i < n and (b[i] == 32 or b[i] == 9 or b[i] == 13 or b[i] == 10):
            i += 1
        if i >= n:
            break
        if b[i] == 34:  # quoted string
            i += 1
            var start = i
            while i < n and b[i] != 34:
                i += 1
            var s = String("")
            for k in range(start, i):
                s += chr(Int(b[k]))
            out.append(s^)
            if i < n:
                i += 1
        else:
            var start = i
            while i < n and b[i] != 32 and b[i] != 9 and b[i] != 13 and b[i] != 10:
                i += 1
            var s = String("")
            for k in range(start, i):
                s += chr(Int(b[k]))
            out.append(s^)
    return out^


def import_quake_map_brushes(map_text: String, level_name: String = "imported_map") -> BrushLevel:
    """Parses Quake / TrenchBroom Valve 220 `.map` text into a `BrushLevel` (brushes + entities).

    Supports both Valve 220 `[ ux uy uz uoff ] [ vx vy vz voff ]` and standard Quake plane
    definitions, preserving per-face `BrushPlane.material` names and point entities.
    """
    var lvl = BrushLevel(level_name)
    var b = map_text.as_bytes()
    var n = len(b)

    var depth = 0
    var cur_class = String("worldspawn")
    var cur_targetname = String("")
    var cur_origin = Vec3()
    var cur_has_origin = False
    var cur_angle = Float32(0.0)
    var cur_brush = BrushSolid()
    var in_brush = False

    var line_start = 0
    while line_start < n:
        var line_end = line_start
        while line_end < n and b[line_end] != 10:
            line_end += 1
        var line = String("")
        for k in range(line_start, line_end):
            if b[k] != 13:
                line += chr(Int(b[k]))
        line_start = line_end + 1

        var toks = _split_ws_tokens(line)
        if len(toks) == 0:
            continue
        if toks[0].byte_length() >= 2 and toks[0].as_bytes()[0] == 47 and toks[0].as_bytes()[1] == 47:
            continue  # '//' comment

        if toks[0] == "{":
            depth += 1
            if depth == 1:
                cur_class = "worldspawn"
                cur_targetname = ""
                cur_origin = Vec3()
                cur_has_origin = False
                cur_angle = Float32(0.0)
            elif depth == 2:
                in_brush = True
                cur_brush = BrushSolid(lvl._alloc_id(), cur_class, 0xFFD2CCC0, True)
        elif toks[0] == "}":
            if depth == 2 and in_brush:
                if len(cur_brush.planes) >= 4:
                    lvl.brushes.append(cur_brush.copy())
                in_brush = False
            elif depth == 1:
                if cur_has_origin and cur_class != "worldspawn":
                    lvl.add_entity(cur_class, cur_origin, cur_targetname, cur_angle)
            depth = max(0, depth - 1)
        elif depth == 2 and in_brush and toks[0] == "(" and len(toks) >= 16:
            # Plane line:
            #   Valve 220: ( x0 y0 z0 ) ( x1 y1 z1 ) ( x2 y2 z2 ) MAT [ ux uy uz uoff ] [ vx vy vz voff ] rot su sv
            #   Quake 1:   ( x0 y0 z0 ) ( x1 y1 z1 ) ( x2 y2 z2 ) MAT uoff voff rot su sv
            var p0 = Vec3(_parse_f32_token(toks[1]), _parse_f32_token(toks[2]), _parse_f32_token(toks[3]))
            var p1 = Vec3(_parse_f32_token(toks[6]), _parse_f32_token(toks[7]), _parse_f32_token(toks[8]))
            var p2 = Vec3(_parse_f32_token(toks[11]), _parse_f32_token(toks[12]), _parse_f32_token(toks[13]))
            var mat = toks[15]
            # Standard Quake / Valve 220 CW face winding: (p2 - p0) x (p1 - p0) points outward
            var raw_n = (p2 - p0).cross(p1 - p0)
            if raw_n.length_squared() > Float32(1.0e-8):
                var nrm = raw_n.normalized()
                var dist = nrm.dot(p0)
                if len(toks) >= 31 and toks[16] == "[" and toks[21] == "]" and toks[22] == "[" and toks[27] == "]":
                    var u_ax = Vec3(
                        _parse_f32_token(toks[17]),
                        _parse_f32_token(toks[18]),
                        _parse_f32_token(toks[19]),
                    )
                    var u_off = _parse_f32_token(toks[20], Float32(0.0))
                    var v_ax = Vec3(
                        _parse_f32_token(toks[23]),
                        _parse_f32_token(toks[24]),
                        _parse_f32_token(toks[25]),
                    )
                    var v_off = _parse_f32_token(toks[26], Float32(0.0))
                    var uv_rot = _parse_f32_token(toks[28], Float32(0.0))
                    var u_sc = _parse_f32_token(toks[29], Float32(1.0))
                    var v_sc = _parse_f32_token(toks[30], Float32(1.0))
                    cur_brush.planes.append(
                        BrushPlane(nrm, dist, mat, u_ax, u_off, v_ax, v_off, uv_rot, u_sc, v_sc, True, 0)
                    )
                elif len(toks) >= 21 and toks[16] != "[":
                    var basis = _tangent_basis(nrm)
                    var u_off = _parse_f32_token(toks[16], Float32(0.0))
                    var v_off = _parse_f32_token(toks[17], Float32(0.0))
                    var uv_rot = _parse_f32_token(toks[18], Float32(0.0))
                    var u_sc = _parse_f32_token(toks[19], Float32(1.0))
                    var v_sc = _parse_f32_token(toks[20], Float32(1.0))
                    cur_brush.planes.append(
                        BrushPlane(nrm, dist, mat, basis[0], u_off, basis[1], v_off, uv_rot, u_sc, v_sc, True, 0)
                    )
                else:
                    cur_brush.planes.append(BrushPlane.from_point_normal(p0, nrm, mat))
        elif depth == 1 and len(toks) >= 2:
            var key = toks[0]
            var val = toks[1]
            if key == "classname":
                cur_class = val
            elif key == "targetname":
                cur_targetname = val
            elif key == "angle":
                cur_angle = _parse_f32_token(val, Float32(0.0))
            elif key == "origin":
                var otoks = _split_ws_tokens(val)
                if len(otoks) >= 3:
                    cur_origin = Vec3(
                        _parse_f32_token(otoks[0]),
                        _parse_f32_token(otoks[1]),
                        _parse_f32_token(otoks[2]),
                    )
                    cur_has_origin = True

    return lvl^


struct BrushAuditOverlaySummary(Copyable, Movable):
    """Combined sightline, cover, and clearance summary for Studio CSG brush overlay visualization."""

    var direct_los: Bool
    var los_blocked_distance_m: Float32
    var cover_ratio: Float32
    var longest_sightline_m: Float32
    var clearance_ok: Bool
    var solid_brush_count: Int
    var subtractive_brush_count: Int
    var observer_pos: Vec3
    var target_pos: Vec3

    def __init__(out self):
        self.direct_los = False
        self.los_blocked_distance_m = Float32(0.0)
        self.cover_ratio = Float32(0.0)
        self.longest_sightline_m = Float32(0.0)
        self.clearance_ok = False
        self.solid_brush_count = 0
        self.subtractive_brush_count = 0
        self.observer_pos = Vec3()
        self.target_pos = Vec3()


def audit_brush_sightline_and_clearance(
    level: BrushLevel,
    observer_pos: Vec3,
    target_pos: Vec3,
    capsule_radius: Float32 = Float32(0.4),
    capsule_height: Float32 = Float32(1.8),
) -> BrushAuditOverlaySummary:
    """Evaluates CSG-compiled brushes for sightline LOS, hard cover ratio, and observer capsule clearance."""
    var res = BrushAuditOverlaySummary()
    res.observer_pos = observer_pos
    res.target_pos = target_pos
    for i in range(len(level.brushes)):
        if level.brushes[i].is_solid:
            res.solid_brush_count += 1
        else:
            res.subtractive_brush_count += 1

    # Evaluate CSG subtractions first so carved doorways/windows are open to rays and clearance checks!
    var csg_level = BrushLevel(level.name)
    csg_level.brushes = level.compile_csg_solids()
    var sl = audit_sightlines_and_cover(csg_level, observer_pos, target_pos)
    res.direct_los = sl.direct_los
    res.los_blocked_distance_m = sl.los_blocked_distance_m
    res.cover_ratio = sl.cover_ratio
    res.longest_sightline_m = sl.longest_sightline_m

    # Verify standing capsule clearance at observer_pos and target_pos (head & chest probes)
    var clear = True
    var probe_y0 = Float32(0.35)
    var probe_y1 = max(Float32(0.8), capsule_height - Float32(0.15))
    for si in range(len(csg_level.brushes)):
        ref sb = csg_level.brushes[si]
        if sb.contains_point(observer_pos + Vec3(0.0, probe_y0, 0.0), capsule_radius * Float32(0.5)):
            clear = False
            break
        if sb.contains_point(observer_pos + Vec3(0.0, probe_y1, 0.0), capsule_radius * Float32(0.5)):
            clear = False
            break
        if sb.contains_point(target_pos + Vec3(0.0, probe_y0, 0.0), capsule_radius * Float32(0.5)):
            clear = False
            break
        if sb.contains_point(target_pos + Vec3(0.0, probe_y1, 0.0), capsule_radius * Float32(0.5)):
            clear = False
            break
    res.clearance_ok = clear
    return res^

