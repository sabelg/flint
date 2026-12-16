"""Tearable XPBD Cloth & Grapple Ropes (`flint.physics.xpbd_tear`, v5).

Deterministic pure-Mojo 1.2 XPBD cloth and grapple-rope solvers supporting:
  - Per-edge strain-threshold tearing (`max_stretch_ratio`) and blade/blast
    segment slicing (`slice_segment`) with real topology splitting and vertex
    duplication (preserving UVs and mass conservation with zero NaN explosions).
  - Wind drag/gust impulses, radial blast impulses, floor bounce/friction, and
    pinned / rigid-body attachment anchors.
  - Grapple-rope reeling (`reel_length`), snap-on-overstrain into two independent
    free-swinging strands, and live `NativeMesh` extraction for `render_world.mojo`
    (`ScalableRenderer.register_mesh` / `update_mesh`).

100% Pure Mojo 1.2 — zero C/C++ wrapper libraries, zero ML imports.
"""
from std.collections import Dict, List
from std.utils import StaticTuple
from std.math import abs, floor, isfinite, max, min, sqrt
from flint.assets.model import NativeMesh
from flint.core.detmath import PI, det_atan2, det_cos, det_sin
from flint.core.math import Quat, Vec2, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.physics.solver_bodies import SolverBodies
from flint.physics.xpbd import (
    ChainCollider,
    RigidAttachment,
    _collide_particle_with_collider,
    _project_rigid_attachment,
)

comptime XPBD_TEAR_CLOTH_TAG: UInt32 = fourcc("XTCL")
comptime XPBD_TEAR_ROPE_TAG: UInt32 = fourcc("XTRP")
comptime XPBD_TEAR_TET_TAG: UInt32 = fourcc("XTET")
comptime XPBD_TEAR_BLOB_VERSION: Int = 3

comptime _MAX_PARTICLE_SPEED: Float32 = 85.0
comptime _MIN_DENOM: Float32 = 1.0e-7


@always_inline
def _safe_f32(v: Float32, fallback: Float32 = 0.0) -> Float32:
    return v if isfinite(v) else fallback


@always_inline
def _safe_vec3(v: Vec3, fallback: Vec3 = Vec3()) -> Vec3:
    if isfinite(v.x) and isfinite(v.y) and isfinite(v.z):
        return v
    return fallback


@always_inline
def _clamp_vel(v: Vec3) -> Vec3:
    var sv = _safe_vec3(v)
    var l2 = sv.length_squared()
    var max2 = _MAX_PARTICLE_SPEED * _MAX_PARTICLE_SPEED
    if l2 > max2 and l2 > Float32(1.0e-8):
        return sv * (_MAX_PARTICLE_SPEED / sqrt(l2))
    return sv


@always_inline
def _perp_unit(v: Vec3) -> Vec3:
    var u = v.normalized()
    var h = Vec3(Float32(0.0), Float32(1.0), Float32(0.0)) if abs(u.y) < Float32(0.9) else Vec3(Float32(1.0), Float32(0.0), Float32(0.0))
    var c = u.cross(h)
    var cl2 = c.length_squared()
    if cl2 <= Float32(1.0e-8):
        return Vec3(Float32(1.0), Float32(0.0), Float32(0.0))
    return c * (Float32(1.0) / sqrt(cl2))


@always_inline
def _seg_seg_dist_sq(p0: Vec3, p1: Vec3, q0: Vec3, q1: Vec3) -> Float32:
    """Computes squared minimum distance between two 3D segments `[p0, p1]` and `[q0, q1]`."""
    var u = p1 - p0
    var v = q1 - q0
    var w = p0 - q0
    var a = u.dot(u)
    var b = u.dot(v)
    var c = v.dot(v)
    var d = u.dot(w)
    var e = v.dot(w)
    var denom = a * c - b * b
    var sc: Float32
    var tc: Float32
    if denom < Float32(1.0e-7):
        sc = Float32(0.0)
        tc = (e / c) if c > Float32(1.0e-7) else Float32(0.0)
    else:
        sc = (b * e - c * d) / denom
        tc = (a * e - b * d) / denom
    sc = max(Float32(0.0), min(Float32(1.0), sc))
    tc = max(Float32(0.0), min(Float32(1.0), tc))
    # Re-project one endpoint against the clamped parameter for tighter bound
    var pc = p0 + u * sc
    var qc = q0 + v * tc
    return (pc - qc).length_squared()


@always_inline
def _closest_point_on_triangle(
    p: Vec3, a: Vec3, b: Vec3, c: Vec3
) -> Tuple[Vec3, Float32, Float32, Float32]:
    """Exact Voronoi-region closest point on triangle `(a, b, c)` to `p`, returning
    `(closest_pt, u, v, w)` with `closest_pt = u*a + v*b + w*c` and `u+v+w = 1`."""
    var ab = b - a
    var ac = c - a
    var ap = p - a
    var d1 = ab.dot(ap)
    var d2 = ac.dot(ap)
    if d1 <= Float32(0.0) and d2 <= Float32(0.0):
        return (a, Float32(1.0), Float32(0.0), Float32(0.0))

    var bp = p - b
    var d3 = ab.dot(bp)
    var d4 = ac.dot(bp)
    if d3 >= Float32(0.0) and d4 <= d3:
        return (b, Float32(0.0), Float32(1.0), Float32(0.0))

    var vc = d1 * d4 - d3 * d2
    if vc <= Float32(0.0) and d1 >= Float32(0.0) and d3 <= Float32(0.0):
        var v = d1 / max(Float32(1.0e-12), d1 - d3)
        return (a + ab * v, Float32(1.0) - v, v, Float32(0.0))

    var cp = p - c
    var d5 = ab.dot(cp)
    var d6 = ac.dot(cp)
    if d6 >= Float32(0.0) and d5 <= d6:
        return (c, Float32(0.0), Float32(0.0), Float32(1.0))

    var vb = d5 * d2 - d1 * d6
    if vb <= Float32(0.0) and d2 >= Float32(0.0) and d6 <= Float32(0.0):
        var w = d2 / max(Float32(1.0e-12), d2 - d6)
        return (a + ac * w, Float32(1.0) - w, Float32(0.0), w)

    var va = d3 * d6 - d5 * d4
    if va <= Float32(0.0) and (d4 - d3) >= Float32(0.0) and (d5 - d6) >= Float32(0.0):
        var denom_bc = max(Float32(1.0e-12), (d4 - d3) + (d5 - d6))
        var w = (d4 - d3) / denom_bc
        return (b + (c - b) * w, Float32(0.0), Float32(1.0) - w, w)

    var denom = Float32(1.0) / max(Float32(1.0e-12), va + vb + vc)
    var v = vb * denom
    var w = vc * denom
    var u = max(Float32(0.0), Float32(1.0) - v - w)
    return (a * u + b * v + c * w, u, v, w)


def _finalize_tear_mesh_bounds(mut nm: NativeMesh):
    var vc = nm.vertex_count()
    if vc <= 0:
        nm.bounds_center = Vec3()
        nm.bounds_radius = Float32(0.0)
        nm.bounds_verts = 0
        return
    var bmin = Vec3(nm.positions[0], nm.positions[1], nm.positions[2])
    var bmax = bmin
    for i in range(1, vc):
        var px = nm.positions[i * 3 + 0]
        var py = nm.positions[i * 3 + 1]
        var pz = nm.positions[i * 3 + 2]
        bmin = Vec3(min(bmin.x, px), min(bmin.y, py), min(bmin.z, pz))
        bmax = Vec3(max(bmax.x, px), max(bmax.y, py), max(bmax.z, pz))
    var cen = (bmin + bmax) * Float32(0.5)
    var rad = max(Float32(0.05), (bmax - cen).length() + Float32(0.02))
    nm.bounds_center = cen
    nm.bounds_radius = rad
    nm.bounds_verts = vc


@fieldwise_init
struct TearEdge(Copyable, ImplicitlyCopyable, Movable):
    """XPBD distance constraint with strain-threshold tearing."""
    var a: Int
    var b: Int
    var rest: Float32
    var compliance: Float32
    var max_stretch_ratio: Float32
    var lam: Float32
    var broken: Bool
    var is_structural: Bool


@fieldwise_init
struct ClothTriangle(Copyable, ImplicitlyCopyable, Movable):
    """Triangle face referencing particle indices (updated automatically on vertex split)."""
    var v0: Int
    var v1: Int
    var v2: Int
    var active: Bool


@fieldwise_init
struct ClothAnchor(Copyable, ImplicitlyCopyable, Movable):
    """Pinned or entity/body-bound attachment anchor for a cloth or rope vertex."""
    var particle: Int
    var body_id: Int
    var world_pos: Vec3
    var local_offset: Vec3
    var active: Bool


@fieldwise_init
struct ClothBendConstraint(Copyable, ImplicitlyCopyable, Movable):
    """Dihedral bending constraint across two triangles `(i0, i1, opp_a)` and `(i1, i0, opp_b)`."""
    var i0: Int
    var i1: Int
    var opp_a: Int
    var opp_b: Int
    var rest_dist: Float32   # isometric rest distance between opposite vertices (or rest dihedral)
    var rest_angle: Float32
    var compliance: Float32
    var lam: Float32
    var active: Bool


struct TearableCloth(Copyable, Movable):
    """Deterministic tearable XPBD cloth mesh with strain-threshold topology splitting,
    dihedral bending constraints, spatial-hash self-collision, two-way `RigidAttachment`
    impulse coupling, wind/blast impulses, and live `NativeMesh` extraction."""
    var position: List[Vec3]
    var previous: List[Vec3]
    var velocity: List[Vec3]
    var inv_mass: List[Float32]
    var uv: List[Vec2]
    var edges: List[TearEdge]
    var triangles: List[ClothTriangle]
    var anchors: List[ClothAnchor]
    var bends: List[ClothBendConstraint]
    var rigid_attachments: List[RigidAttachment]
    var damping: Float32
    var wind_drag: Float32
    var gravity: Float32
    var floor_y: Float32
    var friction: Float32
    var bend_compliance: Float32
    var self_collision_radius: Float32
    var enable_self_collision: Bool
    var max_vertices: Int
    var torn_edge_count: Int
    var split_vertex_count: Int
    var steps_run: Int
    var active: Bool

    def __init__(out self, max_vertices: Int = 2048):
        self.position = List[Vec3]()
        self.previous = List[Vec3]()
        self.velocity = List[Vec3]()
        self.inv_mass = List[Float32]()
        self.uv = List[Vec2]()
        self.edges = List[TearEdge]()
        self.triangles = List[ClothTriangle]()
        self.anchors = List[ClothAnchor]()
        self.bends = List[ClothBendConstraint]()
        self.rigid_attachments = List[RigidAttachment]()
        self.damping = Float32(0.85)
        self.wind_drag = Float32(2.4)
        self.gravity = Float32(9.81)
        self.floor_y = Float32(-1.0e6)
        self.friction = Float32(0.35)
        self.bend_compliance = Float32(0.02)
        self.self_collision_radius = Float32(0.03)
        self.enable_self_collision = False
        self.max_vertices = max(64, max_vertices)
        self.torn_edge_count = 0
        self.split_vertex_count = 0
        self.steps_run = 0
        self.active = True

    @staticmethod
    def create_banner(
        origin: Vec3,
        width: Float32 = 1.2,
        height: Float32 = 2.4,
        cols: Int = 7,
        rows: Int = 10,
        particle_mass: Float32 = 0.12,
        compliance: Float32 = 0.0004,
        max_stretch_ratio: Float32 = 1.45,
        pin_top_row: Bool = True,
    ) -> TearableCloth:
        """Creates a hanging rectangular battle banner with structural + shear edges and top anchors."""
        var cloth = TearableCloth(max_vertices=max(512, cols * rows * 4))
        var nc = max(2, cols)
        var nr = max(2, rows)
        var w = max(Float32(0.1), width)
        var h = max(Float32(0.1), height)
        var dx = w / Float32(nc - 1)
        var dy = h / Float32(nr - 1)
        var inv_m = Float32(1.0) / max(Float32(1.0e-3), particle_mass)

        for r in range(nr):
            for c in range(nc):
                var p = Vec3(
                    origin.x + Float32(c) * dx,
                    origin.y - Float32(r) * dy,
                    origin.z,
                )
                var is_top = pin_top_row and (r == 0)
                var im = Float32(0.0) if is_top else inv_m
                var u = Float32(c) / Float32(nc - 1)
                var v = Float32(r) / Float32(nr - 1)
                var idx = cloth.add_particle(p, im, Vec2(u, v))
                if is_top:
                    cloth.add_anchor(idx, p)

        for r in range(nr):
            for c in range(nc):
                var idx = r * nc + c
                if c + 1 < nc:
                    cloth.add_edge(idx, idx + 1, compliance, max_stretch_ratio, True)
                if r + 1 < nr:
                    cloth.add_edge(idx, idx + nc, compliance, max_stretch_ratio, True)
                if c + 1 < nc and r + 1 < nr:
                    var i00 = idx
                    var i10 = idx + 1
                    var i01 = idx + nc
                    var i11 = idx + nc + 1
                    cloth.add_edge(i00, i11, compliance * Float32(2.0), max_stretch_ratio * Float32(1.15), False)
                    cloth.add_edge(i10, i01, compliance * Float32(2.0), max_stretch_ratio * Float32(1.15), False)
                    cloth.triangles.append(ClothTriangle(i00, i01, i10, True))
                    cloth.triangles.append(ClothTriangle(i10, i01, i11, True))

        cloth.build_bending_constraints()
        return cloth^

    def vertex_count(self) -> Int:
        return len(self.position)

    def edge_count(self) -> Int:
        return len(self.edges)

    def active_triangle_count(self) -> Int:
        var cnt = 0
        for i in range(len(self.triangles)):
            if self.triangles[i].active:
                cnt += 1
        return cnt

    def add_particle(mut self, pos: Vec3, inv_mass: Float32, uv: Vec2 = Vec2()) -> Int:
        var sp = _safe_vec3(pos)
        var im = max(Float32(0.0), _safe_f32(inv_mass, Float32(1.0)))
        self.position.append(sp)
        self.previous.append(sp)
        self.velocity.append(Vec3())
        self.inv_mass.append(im)
        self.uv.append(uv)
        return len(self.position) - 1

    def add_edge(
        mut self,
        a: Int,
        b: Int,
        compliance: Float32 = 0.0004,
        max_stretch_ratio: Float32 = 1.45,
        is_structural: Bool = True,
    ):
        if a < 0 or b < 0 or a >= len(self.position) or b >= len(self.position) or a == b:
            return
        var rest = max(Float32(1.0e-4), (self.position[b] - self.position[a]).length())
        self.edges.append(
            TearEdge(
                a,
                b,
                rest,
                max(Float32(0.0), compliance),
                max(Float32(1.02), max_stretch_ratio),
                Float32(0.0),
                False,
                is_structural,
            )
        )

    def add_anchor(mut self, particle: Int, world_pos: Vec3, body_id: Int = -1, local_offset: Vec3 = Vec3()):
        if particle < 0 or particle >= len(self.position):
            return
        var sp = _safe_vec3(world_pos)
        self.inv_mass[particle] = Float32(0.0)
        self.position[particle] = sp
        self.previous[particle] = sp
        self.velocity[particle] = Vec3()
        self.anchors.append(ClothAnchor(particle, body_id, sp, local_offset, True))

    def set_anchor_position(mut self, anchor_idx: Int, world_pos: Vec3):
        if anchor_idx < 0 or anchor_idx >= len(self.anchors):
            return
        var sp = _safe_vec3(world_pos)
        self.anchors[anchor_idx].world_pos = sp
        var p = self.anchors[anchor_idx].particle
        if p >= 0 and p < len(self.position) and self.anchors[anchor_idx].active:
            self.position[p] = sp
            self.previous[p] = sp
            self.velocity[p] = Vec3()

    def apply_wind_impulse(mut self, wind_vel: Vec3, dt: Float32 = 0.016666668):
        """Applies aerodynamic wind drag impulse across all unpinned cloth particles."""
        var wv = _safe_vec3(wind_vel)
        var alpha = min(Float32(0.85), max(Float32(0.0), self.wind_drag * max(Float32(0.0), dt)))
        for i in range(len(self.position)):
            if self.inv_mass[i] <= Float32(0.0):
                continue
            self.velocity[i] = _clamp_vel(self.velocity[i] + (wv - self.velocity[i]) * alpha)

    def apply_blast_impulse(mut self, origin: Vec3, radius: Float32, impulse: Float32):
        """Applies a radial shockwave impulse that can organically over-strain and tear cloth."""
        var r = max(Float32(0.1), _safe_f32(radius, Float32(1.0)))
        var imp = _safe_f32(impulse, Float32(0.0))
        for i in range(len(self.position)):
            if self.inv_mass[i] <= Float32(0.0):
                continue
            var d = self.position[i] - origin
            var dist = d.length()
            if dist >= r:
                continue
            var falloff = Float32(1.0) - dist / r
            var dir = (d * (Float32(1.0) / dist)) if dist > Float32(1.0e-5) else Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
            self.velocity[i] = _clamp_vel(self.velocity[i] + dir * (imp * falloff * self.inv_mass[i]))

    def _split_vertex_across_plane(mut self, v_idx: Int, plane_pt: Vec3, plane_n: Vec3) -> Int:
        """Duplicates vertex `v_idx` along a tear plane, reassigning triangles & edges on the
        `+plane_n` side to the duplicate vertex while conserving mass & UVs with zero NaNs."""
        if v_idx < 0 or v_idx >= len(self.position):
            return -1
        if len(self.position) >= self.max_vertices:
            return -1
        # Never split a pinned anchor vertex (splitting frees unpinned side cleanly instead)
        if self.inv_mass[v_idx] <= Float32(0.0):
            return -1

        var n = plane_n.normalized()
        if n.length_squared() < Float32(0.25):
            n = Vec3(Float32(1.0), Float32(0.0), Float32(0.0))

        # Count incident active triangles on each side of the tear plane
        var pos_tris = List[Int]()
        var neg_tris = List[Int]()
        for ti in range(len(self.triangles)):
            ref tr = self.triangles[ti]
            if not tr.active:
                continue
            if tr.v0 != v_idx and tr.v1 != v_idx and tr.v2 != v_idx:
                continue
            var cent = (self.position[tr.v0] + self.position[tr.v1] + self.position[tr.v2]) * Float32(0.33333334)
            var side = (cent - plane_pt).dot(n)
            if side >= Float32(0.0):
                pos_tris.append(ti)
            else:
                neg_tris.append(ti)

        if len(pos_tris) == 0 or len(neg_tris) == 0:
            return -1

        # Duplicate vertex with half mass on each side (2x inv_mass clamped safely)
        # Preserve exact `(position - previous)` momentum across the split on BOTH halves (#043)
        var orig_pos = self.position[v_idx]
        var orig_prev = self.previous[v_idx]
        var orig_im = self.inv_mass[v_idx]
        var half_im = min(Float32(100.0), orig_im * Float32(2.0))
        self.inv_mass[v_idx] = half_im
        var eps_sep = n * Float32(0.004)
        var dup_pos = _safe_vec3(orig_pos + eps_sep)
        var dup_prev = _safe_vec3(orig_prev + eps_sep, dup_pos)
        var dup_vel = _clamp_vel(self.velocity[v_idx])
        var dup_idx = len(self.position)
        self.position.append(dup_pos)
        self.previous.append(dup_prev)
        self.velocity.append(dup_vel)
        self.inv_mass.append(half_im)
        self.uv.append(self.uv[v_idx])
        self.position[v_idx] = _safe_vec3(orig_pos - eps_sep)
        self.previous[v_idx] = _safe_vec3(orig_prev - eps_sep, self.position[v_idx])

        # Re-index triangles on the +side to the duplicated vertex
        for pi in range(len(pos_tris)):
            var ti = pos_tris[pi]
            if self.triangles[ti].v0 == v_idx:
                self.triangles[ti].v0 = dup_idx
            if self.triangles[ti].v1 == v_idx:
                self.triangles[ti].v1 = dup_idx
            if self.triangles[ti].v2 == v_idx:
                self.triangles[ti].v2 = dup_idx

        # Re-index surviving edges whose other endpoint lies on the +side to `dup_idx`
        for ei in range(len(self.edges)):
            if self.edges[ei].broken:
                continue
            if self.edges[ei].a == v_idx:
                var other = self.edges[ei].b
                if (self.position[other] - plane_pt).dot(n) > Float32(0.0):
                    self.edges[ei].a = dup_idx
            elif self.edges[ei].b == v_idx:
                var other = self.edges[ei].a
                if (self.position[other] - plane_pt).dot(n) > Float32(0.0):
                    self.edges[ei].b = dup_idx

        # Re-index or deactivate dihedral bending constraints across the split plane
        for bi in range(len(self.bends)):
            if not self.bends[bi].active:
                continue
            var b0 = self.bends[bi].i0
            var b1 = self.bends[bi].i1
            var b2 = self.bends[bi].opp_a
            var b3 = self.bends[bi].opp_b
            if b0 != v_idx and b1 != v_idx and b2 != v_idx and b3 != v_idx:
                continue
            var p0 = orig_pos if b0 == v_idx else self.position[b0]
            var p1 = orig_pos if b1 == v_idx else self.position[b1]
            var p2 = orig_pos if b2 == v_idx else self.position[b2]
            var p3 = orig_pos if b3 == v_idx else self.position[b3]
            var cent_a = (p0 + p1 + p2) * Float32(0.33333334)
            var cent_b = (p0 + p1 + p3) * Float32(0.33333334)
            var pos_a = (cent_a - plane_pt).dot(n) >= Float32(0.0)
            var pos_b = (cent_b - plane_pt).dot(n) >= Float32(0.0)
            if pos_a != pos_b:
                # Two triangles are now on opposite sides of the tear plane: sever hinge!
                self.bends[bi].active = False
                self.bends[bi].lam = Float32(0.0)
            elif pos_a:
                if b0 == v_idx:
                    self.bends[bi].i0 = dup_idx
                if b1 == v_idx:
                    self.bends[bi].i1 = dup_idx
                if b2 == v_idx:
                    self.bends[bi].opp_a = dup_idx
                if b3 == v_idx:
                    self.bends[bi].opp_b = dup_idx

        self.split_vertex_count += 1
        return dup_idx

    def tear_edge(mut self, edge_idx: Int) -> Bool:
        """Tears a single edge and triggers topological vertex splitting on its endpoints."""
        if edge_idx < 0 or edge_idx >= len(self.edges):
            return False
        if self.edges[edge_idx].broken:
            return False
        var a = self.edges[edge_idx].a
        var b = self.edges[edge_idx].b
        self.edges[edge_idx].broken = True
        self.edges[edge_idx].lam = Float32(0.0)
        self.torn_edge_count += 1

        # Deactivate any bending constraint hinged directly across the torn edge `(a, b)`
        for bi in range(len(self.bends)):
            if not self.bends[bi].active:
                continue
            var b0 = self.bends[bi].i0
            var b1 = self.bends[bi].i1
            if (b0 == a and b1 == b) or (b0 == b and b1 == a):
                self.bends[bi].active = False
                self.bends[bi].lam = Float32(0.0)

        var pa = self.position[a]
        var pb = self.position[b]
        var mid = (pa + pb) * Float32(0.5)
        var diff = pb - pa
        var n = diff.normalized() if diff.length_squared() > Float32(1.0e-8) else Vec3(Float32(1.0), Float32(0.0), Float32(0.0))

        # Try splitting endpoints so cloth opens a genuine physical rip
        _ = self._split_vertex_across_plane(a, mid, n)
        _ = self._split_vertex_across_plane(b, mid, n)

        # Deactivate any degenerate triangle spanning the broken structural edge without splitting
        for ti in range(len(self.triangles)):
            ref tr = self.triangles[ti]
            if not tr.active:
                continue
            if (tr.v0 == a and tr.v1 == b) or (tr.v1 == a and tr.v0 == b) or (tr.v1 == a and tr.v2 == b) or (tr.v2 == a and tr.v1 == b) or (tr.v2 == a and tr.v0 == b) or (tr.v0 == a and tr.v2 == b):
                if self.edges[edge_idx].is_structural:
                    var spans_broken = (
                        (tr.v0 == a or tr.v1 == a or tr.v2 == a)
                        and (tr.v0 == b or tr.v1 == b or tr.v2 == b)
                    )
                    if spans_broken:
                        tr.active = False
                        # Also deactivate any bend constraint attached to this deactivated triangle
                        for bi in range(len(self.bends)):
                            if not self.bends[bi].active:
                                continue
                            var b0 = self.bends[bi].i0
                            var b1 = self.bends[bi].i1
                            var b2 = self.bends[bi].opp_a
                            var b3 = self.bends[bi].opp_b
                            var ta_has_ab = (b0 == a or b1 == a or b2 == a) and (b0 == b or b1 == b or b2 == b)
                            var tb_has_ab = (b0 == a or b1 == a or b3 == a) and (b0 == b or b1 == b or b3 == b)
                            if ta_has_ab or tb_has_ab:
                                self.bends[bi].active = False
                                self.bends[bi].lam = Float32(0.0)
        return True

    def slice_segment(mut self, seg_a: Vec3, seg_b: Vec3, radius: Float32 = 0.14) -> Int:
        """Cuts all cloth edges intersected by a blade/projectile segment `[seg_a, seg_b]`."""
        var r2 = max(Float32(1.0e-4), radius * radius)
        var cut_indices = List[Int]()
        for ei in range(len(self.edges)):
            if self.edges[ei].broken:
                continue
            var pa = self.position[self.edges[ei].a]
            var pb = self.position[self.edges[ei].b]
            if _seg_seg_dist_sq(seg_a, seg_b, pa, pb) <= r2:
                cut_indices.append(ei)
        var cuts = 0
        for ci in range(len(cut_indices)):
            if self.tear_edge(cut_indices[ci]):
                cuts += 1
        return cuts

    def step(
        mut self,
        dt: Float32,
        substeps: Int = 4,
        iterations: Int = 3,
        wind_vel: Vec3 = Vec3(),
        colliders: List[ChainCollider] = List[ChainCollider](),
    ) -> Int:
        """Advances the tearable XPBD cloth deterministically and returns edges torn this step."""
        if not isfinite(dt) or dt <= Float32(1.0e-7):
            return 0
        var n_sub = max(1, min(32, substeps))
        var n_iter = max(1, min(32, iterations))
        var h = min(dt, Float32(0.1)) / Float32(n_sub)
        var inv_h2 = Float32(1.0) / max(_MIN_DENOM, h * h)
        var wv = _safe_vec3(wind_vel)
        var torn_now = 0

        for _ in range(n_sub):
            # Enforce attachment anchors
            for ai in range(len(self.anchors)):
                ref anc = self.anchors[ai]
                if anc.active and anc.particle >= 0 and anc.particle < len(self.position):
                    self.inv_mass[anc.particle] = Float32(0.0)
                    self.position[anc.particle] = _safe_vec3(anc.world_pos)
                    self.previous[anc.particle] = self.position[anc.particle]
                    self.velocity[anc.particle] = Vec3()

            # Reset Lagrange multipliers for this substep
            for ei in range(len(self.edges)):
                self.edges[ei].lam = Float32(0.0)
            for bi in range(len(self.bends)):
                self.bends[bi].lam = Float32(0.0)

            # Semi-implicit Euler prediction with wind drag & gravity
            var drag_a = min(Float32(0.9), max(Float32(0.0), self.wind_drag * h))
            var damp_k = max(Float32(0.0), Float32(1.0) - self.damping * h)
            for i in range(len(self.position)):
                self.position[i] = _safe_vec3(self.position[i])
                self.previous[i] = self.position[i]
                if self.inv_mass[i] <= Float32(0.0):
                    continue
                var v = _clamp_vel(self.velocity[i])
                v.y -= self.gravity * h
                if drag_a > Float32(0.0):
                    v = v + (wv - v) * drag_a
                v = _clamp_vel(v * damp_k)
                self.velocity[i] = v
                self.position[i] = _safe_vec3(self.position[i] + v * h, self.previous[i])

            # Gauss-Seidel XPBD distance projections
            for _ in range(n_iter):
                for ei in range(len(self.edges)):
                    if self.edges[ei].broken:
                        continue
                    var a = self.edges[ei].a
                    var b = self.edges[ei].b
                    var wa = self.inv_mass[a]
                    var wb = self.inv_mass[b]
                    var w_sum = wa + wb
                    if w_sum <= Float32(0.0):
                        continue
                    var d = self.position[b] - self.position[a]
                    var dist = d.length()
                    if not isfinite(dist) or dist <= Float32(1.0e-6):
                        continue
                    var c = dist - self.edges[ei].rest
                    var alpha_t = self.edges[ei].compliance * inv_h2
                    var denom = w_sum + alpha_t
                    if denom <= _MIN_DENOM:
                        continue
                    var dl = (-c - alpha_t * self.edges[ei].lam) / denom
                    if not isfinite(dl):
                        continue
                    self.edges[ei].lam += dl
                    var n_dir = d * (Float32(1.0) / dist)
                    if wa > Float32(0.0):
                        self.position[a] = _safe_vec3(self.position[a] - n_dir * (dl * wa), self.position[a])
                    if wb > Float32(0.0):
                        self.position[b] = _safe_vec3(self.position[b] + n_dir * (dl * wb), self.position[b])
                if len(self.bends) > 0:
                    self._project_bending(inv_h2)

            # Evaluate strain-threshold tearing AFTER projection (real over-strain causes rip)
            var overstrained = List[Int]()
            for ei in range(len(self.edges)):
                if self.edges[ei].broken:
                    continue
                var rest = max(Float32(1.0e-4), self.edges[ei].rest)
                var dist = (self.position[self.edges[ei].b] - self.position[self.edges[ei].a]).length()
                if not isfinite(dist):
                    overstrained.append(ei)
                elif dist > rest * self.edges[ei].max_stretch_ratio:
                    overstrained.append(ei)
            for oi in range(len(overstrained)):
                if self.tear_edge(overstrained[oi]):
                    torn_now += 1

            if self.enable_self_collision:
                _ = self._resolve_self_collision()

            # Collider & floor push-out + velocity update
            var inv_h = Float32(1.0) / max(_MIN_DENOM, h)
            for i in range(len(self.position)):
                if self.inv_mass[i] <= Float32(0.0):
                    continue
                for ci in range(len(colliders)):
                    var cp = colliders[ci].closest_axis_point(self.position[i])
                    var diff = self.position[i] - cp
                    var d = diff.length()
                    var reach = colliders[ci].radius + Float32(0.03)
                    if d < reach:
                        var n = (diff * (Float32(1.0) / d)) if d > Float32(1.0e-5) else Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
                        self.position[i] = cp + n * reach
                var on_floor = False
                if self.position[i].y < self.floor_y:
                    self.position[i].y = self.floor_y
                    on_floor = True
                var v = _clamp_vel((self.position[i] - self.previous[i]) * inv_h)
                if on_floor:
                    var keep = max(Float32(0.0), Float32(1.0) - self.friction)
                    v = Vec3(v.x * keep, max(Float32(0.0), v.y), v.z * keep)
                self.velocity[i] = v

        self.steps_run += 1
        return torn_now

    def has_any_nan(self) -> Bool:
        for i in range(len(self.position)):
            if not (isfinite(self.position[i].x) and isfinite(self.position[i].y) and isfinite(self.position[i].z)):
                return True
            if not (isfinite(self.velocity[i].x) and isfinite(self.velocity[i].y) and isfinite(self.velocity[i].z)):
                return True
        return False

    def to_native_mesh(self) -> NativeMesh:
        """Extracts a double-sided smooth-normal `NativeMesh` for `render_world.mojo`."""
        var nm = NativeMesh()
        nm.double_sided = True
        var nv = len(self.position)
        if nv < 3 or len(self.triangles) == 0:
            return nm^

        var nrm_acc = List[Vec3](length=nv, fill=Vec3())
        for ti in range(len(self.triangles)):
            ref tr = self.triangles[ti]
            if not tr.active:
                continue
            if tr.v0 >= nv or tr.v1 >= nv or tr.v2 >= nv:
                continue
            var p0 = self.position[tr.v0]
            var p1 = self.position[tr.v1]
            var p2 = self.position[tr.v2]
            var face_n = (p1 - p0).cross(p2 - p0)
            nrm_acc[tr.v0] = nrm_acc[tr.v0] + face_n
            nrm_acc[tr.v1] = nrm_acc[tr.v1] + face_n
            nrm_acc[tr.v2] = nrm_acc[tr.v2] + face_n

        nm.positions.reserve(nv * 6)
        nm.normals.reserve(nv * 6)
        nm.texcoords.reserve(nv * 4)
        for side in range(2):
            var sgn = Float32(1.0) if side == 0 else Float32(-1.0)
            for i in range(nv):
                var p = _safe_vec3(self.position[i])
                var na = nrm_acc[i]
                var l2 = na.length_squared()
                var n = (na * (Float32(1.0) / sqrt(l2))) if l2 > Float32(1.0e-10) else Vec3(Float32(0.0), Float32(0.0), Float32(1.0))
                n = n * sgn
                nm.positions.append(p.x)
                nm.positions.append(p.y)
                nm.positions.append(p.z)
                nm.normals.append(n.x)
                nm.normals.append(n.y)
                nm.normals.append(n.z)
                nm.texcoords.append(self.uv[i].x)
                nm.texcoords.append(self.uv[i].y)

        for ti in range(len(self.triangles)):
            ref tr = self.triangles[ti]
            if not tr.active:
                continue
            if tr.v0 >= nv or tr.v1 >= nv or tr.v2 >= nv:
                continue
            # Front face
            nm.indices.append(tr.v0)
            nm.indices.append(tr.v1)
            nm.indices.append(tr.v2)
            # Back face
            nm.indices.append(nv + tr.v0)
            nm.indices.append(nv + tr.v2)
            nm.indices.append(nv + tr.v1)

        _finalize_tear_mesh_bounds(nm)
        return nm^

    def serialize(self, mut w: BlobWriter):
        w.begin(XPBD_TEAR_CLOTH_TAG, XPBD_TEAR_BLOB_VERSION)
        w.integer(len(self.position))
        for i in range(len(self.position)):
            w.vec3(self.position[i])
            w.vec3(self.velocity[i])
            w.f32(self.inv_mass[i])
            w.f32(self.uv[i].x)
            w.f32(self.uv[i].y)
        w.integer(len(self.edges))
        for ei in range(len(self.edges)):
            ref e = self.edges[ei]
            w.integer(e.a); w.integer(e.b); w.f32(e.rest); w.f32(e.compliance)
            w.f32(e.max_stretch_ratio); w.boolean(e.broken); w.boolean(e.is_structural)
        w.integer(len(self.triangles))
        for ti in range(len(self.triangles)):
            ref t = self.triangles[ti]
            w.integer(t.v0); w.integer(t.v1); w.integer(t.v2); w.boolean(t.active)
        w.integer(self.torn_edge_count)
        w.integer(self.split_vertex_count)
        # v2: full state for bit-exact PhysicsWorld rollback
        w.f32(self.damping)
        w.f32(self.wind_drag)
        w.f32(self.gravity)
        w.f32(self.floor_y)
        w.f32(self.friction)
        w.f32(self.bend_compliance)
        w.f32(self.self_collision_radius)
        w.boolean(self.enable_self_collision)
        w.integer(self.max_vertices)
        w.integer(self.steps_run)
        w.boolean(self.active)
        w.integer(len(self.anchors))
        for ai in range(len(self.anchors)):
            ref a = self.anchors[ai]
            w.integer(a.particle); w.integer(a.body_id)
            w.vec3(a.world_pos); w.vec3(a.local_offset); w.boolean(a.active)
        w.integer(len(self.bends))
        for bi in range(len(self.bends)):
            ref b = self.bends[bi]
            w.integer(b.i0); w.integer(b.i1); w.integer(b.opp_a); w.integer(b.opp_b)
            w.f32(b.rest_dist); w.f32(b.rest_angle); w.f32(b.compliance); w.f32(b.lam); w.boolean(b.active)
        w.integer(len(self.rigid_attachments))
        for ri in range(len(self.rigid_attachments)):
            self.rigid_attachments[ri].serialize(w)
        w.end()

    @staticmethod
    def deserialize(mut r: BlobReader) raises -> TearableCloth:
        var ver = r.enter(XPBD_TEAR_CLOTH_TAG, XPBD_TEAR_BLOB_VERSION)
        var cloth = TearableCloth()
        var nv = r.integer()
        if r.failed or nv < 0 or nv > 65536:
            raise Error("TearableCloth.deserialize: invalid vertex count")
        for _ in range(nv):
            var p = r.vec3()
            var v = r.vec3()
            var im = r.f32()
            var ux = r.f32()
            var uy = r.f32()
            var idx = cloth.add_particle(p, im, Vec2(ux, uy))
            cloth.velocity[idx] = v
        var ne = r.integer()
        if r.failed or ne < 0 or ne > 262144:
            raise Error("TearableCloth.deserialize: invalid edge count")
        for _ in range(ne):
            var a = r.integer(); var b = r.integer()
            var rest = r.f32(); var comp = r.f32(); var msr = r.f32()
            var brk = r.boolean(); var st = r.boolean()
            cloth.edges.append(TearEdge(a, b, rest, comp, msr, Float32(0.0), brk, st))
        var nt = r.integer()
        if r.failed or nt < 0 or nt > 262144:
            raise Error("TearableCloth.deserialize: invalid triangle count")
        for _ in range(nt):
            var v0 = r.integer(); var v1 = r.integer(); var v2 = r.integer()
            var act = r.boolean()
            cloth.triangles.append(ClothTriangle(v0, v1, v2, act))
        cloth.torn_edge_count = r.integer()
        cloth.split_vertex_count = r.integer()
        if ver >= 2:
            cloth.damping = r.f32()
            cloth.wind_drag = r.f32()
            cloth.gravity = r.f32()
            cloth.floor_y = r.f32()
            cloth.friction = r.f32()
            cloth.bend_compliance = r.f32()
            cloth.self_collision_radius = r.f32()
            cloth.enable_self_collision = r.boolean()
            cloth.max_vertices = max(64, r.integer())
            cloth.steps_run = r.integer()
            cloth.active = r.boolean()
            var na = r.integer()
            if r.failed or na < 0 or na > 65536:
                raise Error("TearableCloth.deserialize: invalid anchor count")
            for _ in range(na):
                var pt = r.integer(); var bid = r.integer()
                var wp = r.vec3(); var lo = r.vec3(); var act = r.boolean()
                cloth.anchors.append(ClothAnchor(pt, bid, wp, lo, act))
            var nb = r.integer()
            if r.failed or nb < 0 or nb > 262144:
                raise Error("TearableCloth.deserialize: invalid bend count")
            for _ in range(nb):
                var i0 = r.integer(); var i1 = r.integer(); var oa = r.integer(); var ob = r.integer()
                var rd = r.f32(); var ra_ang = r.f32(); var bc = r.f32(); var blam = r.f32(); var act = r.boolean()
                cloth.bends.append(ClothBendConstraint(i0, i1, oa, ob, rd, ra_ang, bc, blam, act))
            var nra = r.integer()
            if r.failed or nra < 0 or nra > 65536:
                raise Error("TearableCloth.deserialize: invalid rigid attachment count")
            for _ in range(nra):
                var ra = RigidAttachment(0, -1, Vec3())
                ra.deserialize(r)
                cloth.rigid_attachments.append(ra)
        r.leave()
        return cloth^

    def attach_to_rigid_body(
        mut self,
        particle: Int,
        solver_body: Int,
        local_anchor: Vec3,
        compliance: Float32 = 0.0,
        body_id: Int = -1,
    ):
        """Creates a two-way XPBD `RigidAttachment` coupling cloth vertex `particle` to a
        dynamic `SolverBodies` row (or persistent `PhysicsWorld` body id) with real impulse feedback."""
        if particle >= 0 and particle < len(self.position):
            if self.inv_mass[particle] <= Float32(0.0):
                self.inv_mass[particle] = Float32(1.0)
            self.rigid_attachments.append(
                RigidAttachment(particle, solver_body, local_anchor, compliance, Float32(0.0), body_id)
            )

    def build_bending_constraints(mut self, compliance: Float32 = -1.0):
        """Builds dihedral bending constraints across every pair of active triangles sharing an edge
        in `O(T)` time via an edge-keyed `Dict[Int64, Int]` (#043)."""
        self.bends.clear()
        var comp = compliance if compliance >= Float32(0.0) else self.bend_compliance
        var nt = len(self.triangles)
        var edge_opp = Dict[Int64, Int]()
        for ti in range(nt):
            ref tr = self.triangles[ti]
            if not tr.active:
                continue
            var vs = StaticTuple[Int, 3](tr.v0, tr.v1, tr.v2)
            comptime for ek in range(3):
                var ea = vs[ek]
                var eb = vs[(ek + 1) % 3]
                var opp = vs[(ek + 2) % 3]
                var lo = ea if ea < eb else eb
                var hi = eb if ea < eb else ea
                var key = (Int64(lo) << 32) | (Int64(hi) & Int64(0xFFFFFFFF))
                var prev_opp = edge_opp.get(key, -1)
                if prev_opp == -1:
                    edge_opp[key] = opp
                elif prev_opp >= 0 and prev_opp != opp:
                    edge_opp[key] = -2  # paired manifold hinge; ignore non-manifold >2 tri edges
                    var opp_a = prev_opp
                    var opp_b = opp
                    var p0 = self.position[lo]
                    var p1 = self.position[hi]
                    var p2 = self.position[opp_a]
                    var p3 = self.position[opp_b]
                    var e = p1 - p0
                    var e_len = e.length()
                    var n1_raw = e.cross(p2 - p0)
                    var n2_raw = (p3 - p0).cross(e)
                    var l1 = n1_raw.length()
                    var l2 = n2_raw.length()
                    var rest_ang = Float32(0.0)
                    if e_len > Float32(1.0e-6) and l1 > Float32(1.0e-6) and l2 > Float32(1.0e-6):
                        var e_hat = e * (Float32(1.0) / e_len)
                        var n1 = n1_raw * (Float32(1.0) / l1)
                        var n2 = n2_raw * (Float32(1.0) / l2)
                        rest_ang = det_atan2(-(n1.cross(n2)).dot(e_hat), n1.dot(n2))
                    var rdist = (p3 - p2).length()
                    self.bends.append(
                        ClothBendConstraint(lo, hi, opp_a, opp_b, rdist, rest_ang, comp, Float32(0.0), True)
                    )

    def _project_bending(mut self, inv_h2: Float32):
        """Projects true XPBD signed-dihedral `rest_angle` bending constraints across all 4 hinge
        vertices `(i0, i1, opp_a, opp_b)` without singularity at flat sheets (#043)."""
        var nv = len(self.position)
        for bi in range(len(self.bends)):
            if not self.bends[bi].active:
                continue
            var i0 = self.bends[bi].i0
            var i1 = self.bends[bi].i1
            var oa = self.bends[bi].opp_a
            var ob = self.bends[bi].opp_b
            if i0 < 0 or i0 >= nv or i1 < 0 or i1 >= nv or oa < 0 or oa >= nv or ob < 0 or ob >= nv:
                continue
            var w0 = self.inv_mass[i0]
            var w1 = self.inv_mass[i1]
            var w2 = self.inv_mass[oa]
            var w3 = self.inv_mass[ob]
            if (w0 + w1 + w2 + w3) <= Float32(0.0):
                continue
            var p0 = self.position[i0]
            var p1 = self.position[i1]
            var p2 = self.position[oa]
            var p3 = self.position[ob]
            var e = p1 - p0
            var e_len = e.length()
            if not isfinite(e_len) or e_len <= Float32(1.0e-6):
                continue
            var n1_raw = e.cross(p2 - p0)
            var n2_raw = (p3 - p0).cross(e)
            var l1 = n1_raw.length()
            var l2 = n2_raw.length()
            if not isfinite(l1) or not isfinite(l2) or l1 <= Float32(1.0e-6) or l2 <= Float32(1.0e-6):
                continue
            var inv_el = Float32(1.0) / e_len
            var inv_l1 = Float32(1.0) / l1
            var inv_l2 = Float32(1.0) / l2
            var e_hat = e * inv_el
            var n1 = n1_raw * inv_l1
            var n2 = n2_raw * inv_l2
            var phi = det_atan2(-(n1.cross(n2)).dot(e_hat), n1.dot(n2))
            var c_val = phi - self.bends[bi].rest_angle
            if not isfinite(c_val):
                continue
            # Exact Bridson/XPBD dihedral angle gradients (g0 + g1 + g2 + g3 == 0, net torque == 0)
            var g2 = n1 * (e_len * inv_l1)
            var g3 = n2 * (e_len * inv_l2)
            var g0 = n1 * (((p2 - p1).dot(e)) * inv_el * inv_l1) + n2 * (((p3 - p1).dot(e)) * inv_el * inv_l2)
            var g1 = n1 * (-((p2 - p0).dot(e)) * inv_el * inv_l1) + n2 * (-((p3 - p0).dot(e)) * inv_el * inv_l2)
            var denom_w = (
                w0 * g0.length_squared()
                + w1 * g1.length_squared()
                + w2 * g2.length_squared()
                + w3 * g3.length_squared()
            )
            var alpha = self.bends[bi].compliance * inv_h2
            var denom = denom_w + alpha
            if not isfinite(denom) or denom <= _MIN_DENOM:
                continue
            var dl = (-c_val - alpha * self.bends[bi].lam) / denom
            if not isfinite(dl):
                continue
            self.bends[bi].lam += dl
            if w0 > Float32(0.0):
                self.position[i0] = _safe_vec3(p0 + g0 * (w0 * dl), p0)
            if w1 > Float32(0.0):
                self.position[i1] = _safe_vec3(p1 + g1 * (w1 * dl), p1)
            if w2 > Float32(0.0):
                self.position[oa] = _safe_vec3(p2 + g2 * (w2 * dl), p2)
            if w3 > Float32(0.0):
                self.position[ob] = _safe_vec3(p3 + g3 * (w3 * dl), p3)

    def _resolve_self_collision(mut self) -> Int:
        """27-cell spatial-hash particle-particle self-collision separation with exact cell-coordinate
        filtering and 1-ring topological edge-neighbor exclusion (#043)."""
        var n = len(self.position)
        var r = max(Float32(1.0e-3), self.self_collision_radius)
        var min_d = Float32(2.0) * r
        var min_d2 = min_d * min_d
        if n < 2:
            return 0
        # Build compact 1-ring topological edge-neighbor CSR from active (unbroken) edges
        var deg = List[Int](length=n, fill=0)
        for ei in range(len(self.edges)):
            if self.edges[ei].broken:
                continue
            var ea = self.edges[ei].a
            var eb = self.edges[ei].b
            if ea >= 0 and ea < n and eb >= 0 and eb < n:
                deg[ea] += 1
                deg[eb] += 1
        var adj_off = List[Int](length=n + 1, fill=0)
        for i in range(n):
            adj_off[i + 1] = adj_off[i] + deg[i]
        var adj_nbr = List[Int](length=max(1, adj_off[n]), fill=-1)
        var adj_cur = adj_off.copy()
        for ei in range(len(self.edges)):
            if self.edges[ei].broken:
                continue
            var ea = self.edges[ei].a
            var eb = self.edges[ei].b
            if ea >= 0 and ea < n and eb >= 0 and eb < n:
                adj_nbr[adj_cur[ea]] = eb
                adj_cur[ea] += 1
                adj_nbr[adj_cur[eb]] = ea
                adj_cur[eb] += 1

        var cell_size = max(Float32(0.02), min_d)
        var inv_cs = Float32(1.0) / cell_size
        comptime _HASH_BUCKETS: Int = 1024
        var heads = List[Int](length=_HASH_BUCKETS, fill=-1)
        var next_v = List[Int](length=n, fill=-1)
        var cxs = List[Int](capacity=n)
        var cys = List[Int](capacity=n)
        var czs = List[Int](capacity=n)
        for i in range(n):
            var cx = Int(floor(self.position[i].x * inv_cs))
            var cy = Int(floor(self.position[i].y * inv_cs))
            var cz = Int(floor(self.position[i].z * inv_cs))
            cxs.append(cx); cys.append(cy); czs.append(cz)
            var h = ((cx * 73856093) ^ (cy * 19349663) ^ (cz * 83492791)) & (_HASH_BUCKETS - 1)
            next_v[i] = heads[h]
            heads[h] = i

        var resolved = 0
        for i in range(n):
            var wi = self.inv_mass[i]
            var pi = self.position[i]
            var cxi = cxs[i]; var cyi = cys[i]; var czi = czs[i]
            var nb_start = adj_off[i]
            var nb_end = adj_off[i + 1]
            for dx in range(-1, 2):
                var nx = cxi + dx
                for dy in range(-1, 2):
                    var ny = cyi + dy
                    for dz in range(-1, 2):
                        var nz = czi + dz
                        var h = ((nx * 73856093) ^ (ny * 19349663) ^ (nz * 83492791)) & (_HASH_BUCKETS - 1)
                        var j = heads[h]
                        while j >= 0:
                            if j > i and cxs[j] == nx and cys[j] == ny and czs[j] == nz:
                                var wj = self.inv_mass[j]
                                var wsum = wi + wj
                                if wsum > Float32(0.0):
                                    var is_nbr = False
                                    for nk in range(nb_start, nb_end):
                                        if adj_nbr[nk] == j:
                                            is_nbr = True
                                            break
                                    if not is_nbr:
                                        var d = self.position[j] - pi
                                        var d2 = d.length_squared()
                                        if d2 > Float32(1.0e-10) and d2 < min_d2:
                                            var dist = sqrt(d2)
                                            var corr = (min_d - dist) / wsum
                                            var nrm = d * (Float32(1.0) / dist)
                                            if wi > Float32(0.0):
                                                pi = pi - nrm * (wi * corr)
                                                self.position[i] = pi
                                            if wj > Float32(0.0):
                                                self.position[j] = self.position[j] + nrm * (wj * corr)
                                            resolved += 1
                            j = next_v[j]
        return resolved

    def step_coupled_substep(
        mut self,
        h: Float32,
        sub_t: Float32,
        wind_vel: Vec3,
        colliders: List[ChainCollider],
        mut bodies: SolverBodies,
        iterations: Int = 3,
        per_particle_wind: List[Vec3] = List[Vec3](),
        bodies_live: Bool = False,
    ) -> Int:
        """Single closed-loop XPBD substep coupled two-way with `SolverBodies` via
        `RigidAttachment` and `ChainCollider`, plus dihedral bending and spatial-hash self-collision."""
        if not self.active or not isfinite(h) or h <= Float32(1.0e-7):
            return 0
        var safe_h = min(h, Float32(0.05))
        var inv_h2 = Float32(1.0) / max(_MIN_DENOM, safe_h * safe_h)
        var extrap_t = Float32(0.0) if bodies_live else (sub_t if isfinite(sub_t) else Float32(0.0))
        var wv = _safe_vec3(wind_vel)
        var has_pp_wind = len(per_particle_wind) == len(self.position)
        var torn_now = 0

        for ai in range(len(self.anchors)):
            ref anc = self.anchors[ai]
            if anc.active and anc.particle >= 0 and anc.particle < len(self.position):
                if (not bodies_live) and anc.body_id >= 0 and anc.body_id < bodies.count:
                    # Sync anchor position to moving rigid body pose (standalone caller)
                    var b = anc.body_id
                    var q = Quat(bodies.qx[b], bodies.qy[b], bodies.qz[b], bodies.qw[b])
                    anc.world_pos = bodies.center(b) + q.rotate(anc.local_offset)
                self.inv_mass[anc.particle] = Float32(0.0)
                self.position[anc.particle] = _safe_vec3(anc.world_pos)
                self.previous[anc.particle] = self.position[anc.particle]
                self.velocity[anc.particle] = Vec3()

        for ei in range(len(self.edges)):
            self.edges[ei].lam = Float32(0.0)
        for bi in range(len(self.bends)):
            self.bends[bi].lam = Float32(0.0)

        var drag_a = min(Float32(0.9), max(Float32(0.0), self.wind_drag * safe_h))
        var damp_k = max(Float32(0.0), Float32(1.0) - self.damping * safe_h)
        for i in range(len(self.position)):
            self.position[i] = _safe_vec3(self.position[i])
            self.previous[i] = self.position[i]
            if self.inv_mass[i] <= Float32(0.0):
                continue
            var v = _clamp_vel(self.velocity[i])
            v.y -= self.gravity * safe_h
            if drag_a > Float32(0.0):
                var wi = _safe_vec3(per_particle_wind[i]) if has_pp_wind else wv
                v = v + (wi - v) * drag_a
            v = _clamp_vel(v * damp_k)
            self.velocity[i] = v
            self.position[i] = _safe_vec3(self.position[i] + v * safe_h, self.previous[i])

        for _ in range(max(1, min(16, iterations))):
            for ei in range(len(self.edges)):
                if self.edges[ei].broken:
                    continue
                var a = self.edges[ei].a
                var b = self.edges[ei].b
                var wa = self.inv_mass[a]
                var wb = self.inv_mass[b]
                var w_sum = wa + wb
                if w_sum <= Float32(0.0):
                    continue
                var d = self.position[b] - self.position[a]
                var dist = d.length()
                if not isfinite(dist) or dist <= Float32(1.0e-6):
                    continue
                var rest = self.edges[ei].rest
                var c_val = dist - rest
                var alpha = self.edges[ei].compliance * inv_h2
                var dl = (-c_val - alpha * self.edges[ei].lam) / max(_MIN_DENOM, w_sum + alpha)
                if not isfinite(dl):
                    continue
                self.edges[ei].lam += dl
                var n = d * (Float32(1.0) / dist)
                if wa > Float32(0.0):
                    self.position[a] = _safe_vec3(self.position[a] - n * (wa * dl), self.position[a])
                if wb > Float32(0.0):
                    self.position[b] = _safe_vec3(self.position[b] + n * (wb * dl), self.position[b])
            if len(self.bends) > 0:
                self._project_bending(inv_h2)
            for ri in range(len(self.rigid_attachments)):
                _project_rigid_attachment(
                    self.position, self.inv_mass, self.rigid_attachments[ri], bodies, safe_h, extrap_t
                )

        # Defer over-strain tearing until AFTER Gauss-Seidel constraint iterations converge (#043)
        var overstrained = List[Int]()
        for ei in range(len(self.edges)):
            if self.edges[ei].broken:
                continue
            var msr = self.edges[ei].max_stretch_ratio
            if msr <= Float32(1.0):
                continue
            var rest = max(Float32(1.0e-4), self.edges[ei].rest)
            var dist = (self.position[self.edges[ei].b] - self.position[self.edges[ei].a]).length()
            if not isfinite(dist) or dist > rest * msr:
                overstrained.append(ei)
        for oi in range(len(overstrained)):
            if self.tear_edge(overstrained[oi]):
                torn_now += 1

        if self.enable_self_collision:
            _ = self._resolve_self_collision()

        var inv_h = Float32(1.0) / max(_MIN_DENOM, safe_h)
        for i in range(len(self.position)):
            if self.inv_mass[i] <= Float32(0.0):
                continue
            for ci in range(len(colliders)):
                var p_i = self.position[i]
                if _collide_particle_with_collider(p_i, Float32(0.01), self.inv_mass[i], colliders[ci], bodies, safe_h, extrap_t):
                    self.position[i] = p_i
            var on_floor = False
            if self.position[i].y < self.floor_y:
                self.position[i].y = self.floor_y
                on_floor = True
            var v = _clamp_vel((self.position[i] - self.previous[i]) * inv_h)
            if on_floor:
                var keep = max(Float32(0.0), Float32(1.0) - self.friction)
                v = Vec3(v.x * keep, max(Float32(0.0), v.y), v.z * keep)
            self.velocity[i] = v

        self.steps_run += 1
        return torn_now


struct TearableGrappleRope(Copyable, Movable):
    """Deterministic tearable XPBD grapple rope with strain snapping, vertex duplication into
    independent swinging strands, winch reeling, wind impulses, and live `NativeMesh` tubes."""
    var position: List[Vec3]
    var previous: List[Vec3]
    var velocity: List[Vec3]
    var inv_mass: List[Float32]
    var edges: List[TearEdge]
    var anchors: List[ClothAnchor]
    var rigid_attachments: List[RigidAttachment]
    var radius: Float32
    var damping: Float32
    var wind_drag: Float32
    var gravity: Float32
    var floor_y: Float32
    var friction: Float32
    var torn_segment_count: Int
    var split_vertex_count: Int
    var steps_run: Int
    var active: Bool

    def __init__(out self, radius: Float32 = 0.045):
        self.position = List[Vec3]()
        self.previous = List[Vec3]()
        self.velocity = List[Vec3]()
        self.inv_mass = List[Float32]()
        self.edges = List[TearEdge]()
        self.anchors = List[ClothAnchor]()
        self.rigid_attachments = List[RigidAttachment]()
        self.radius = max(Float32(0.005), radius)
        self.damping = Float32(0.65)
        self.wind_drag = Float32(1.4)
        self.gravity = Float32(9.81)
        self.floor_y = Float32(-1.0e6)
        self.friction = Float32(0.35)
        self.torn_segment_count = 0
        self.split_vertex_count = 0
        self.steps_run = 0
        self.active = True

    def attach_rigid_body(
        mut self,
        particle: Int,
        body_id: Int,
        local_offset: Vec3 = Vec3(),
        compliance: Float32 = 0.0001,
    ):
        """Couples rope vertex `particle` two-way to rigid body `body_id` at `local_offset`."""
        if particle >= 0 and particle < len(self.position) and body_id >= 0:
            self.rigid_attachments.append(
                RigidAttachment(particle, -1, local_offset, max(Float32(0.0), compliance), Float32(0.0), body_id)
            )

    @staticmethod
    def create_between(
        start: Vec3,
        end: Vec3,
        segments: Int = 12,
        radius: Float32 = 0.045,
        particle_mass: Float32 = 0.15,
        compliance: Float32 = 0.0002,
        max_stretch_ratio: Float32 = 1.50,
        pin_start: Bool = True,
        pin_end: Bool = True,
    ) -> TearableGrappleRope:
        var rope = TearableGrappleRope(radius)
        var segs = max(2, min(128, segments))
        var inv_m = Float32(1.0) / max(Float32(1.0e-3), particle_mass)
        for i in range(segs + 1):
            var t = Float32(i) / Float32(segs)
            var p = start + (end - start) * t
            var pinned = (i == 0 and pin_start) or (i == segs and pin_end)
            var im = Float32(0.0) if pinned else inv_m
            rope.position.append(p)
            rope.previous.append(p)
            rope.velocity.append(Vec3())
            rope.inv_mass.append(im)
            if pinned:
                rope.anchors.append(ClothAnchor(i, -1, p, Vec3(), True))
        for i in range(segs):
            var rest = max(Float32(0.01), (rope.position[i + 1] - rope.position[i]).length())
            rope.edges.append(
                TearEdge(i, i + 1, rest, max(Float32(0.0), compliance), max(Float32(1.02), max_stretch_ratio), Float32(0.0), False, True)
            )
        return rope^

    def vertex_count(self) -> Int:
        return len(self.position)

    def intact_segment_count(self) -> Int:
        var cnt = 0
        for i in range(len(self.edges)):
            if not self.edges[i].broken:
                cnt += 1
        return cnt

    def total_rest_length(self) -> Float32:
        var tot = Float32(0.0)
        for i in range(len(self.edges)):
            if not self.edges[i].broken:
                tot += self.edges[i].rest
        return tot

    def reel(mut self, delta_total_length: Float32, min_segment_rest: Float32 = 0.08):
        """Reels the grapple rope in (`delta < 0`) or out (`delta > 0`) uniformly across intact segments."""
        var intact = self.intact_segment_count()
        if intact <= 0 or not isfinite(delta_total_length):
            return
        var per_seg = delta_total_length / Float32(intact)
        for i in range(len(self.edges)):
            if not self.edges[i].broken:
                self.edges[i].rest = max(min_segment_rest, self.edges[i].rest + per_seg)

    def set_anchor_position(mut self, anchor_idx: Int, world_pos: Vec3):
        if anchor_idx < 0 or anchor_idx >= len(self.anchors):
            return
        var sp = _safe_vec3(world_pos)
        self.anchors[anchor_idx].world_pos = sp
        var p = self.anchors[anchor_idx].particle
        if p >= 0 and p < len(self.position) and self.anchors[anchor_idx].active:
            self.position[p] = sp
            self.previous[p] = sp
            self.velocity[p] = Vec3()

    def sever_segment(mut self, edge_idx: Int) -> Bool:
        """Snaps edge `edge_idx` and duplicates the split vertex so both halves swing freely."""
        if edge_idx < 0 or edge_idx >= len(self.edges):
            return False
        if self.edges[edge_idx].broken:
            return False
        var a = self.edges[edge_idx].a
        var b = self.edges[edge_idx].b
        self.edges[edge_idx].broken = True
        self.edges[edge_idx].lam = Float32(0.0)
        self.torn_segment_count += 1

        # Duplicate endpoint `b` if `b` is not pinned so the right strand detaches cleanly
        var split_target = b if self.inv_mass[b] > Float32(0.0) else (a if self.inv_mass[a] > Float32(0.0) else -1)
        if split_target >= 0:
            var dir = (self.position[b] - self.position[a]).normalized()
            if dir.length_squared() < Float32(0.25):
                dir = Vec3(Float32(0.0), Float32(-1.0), Float32(0.0))
            var dup_idx = len(self.position)
            var sep = dir * Float32(0.01)
            var dup_pos = _safe_vec3(self.position[split_target] + sep)
            # Preserve exact `(position - previous)` momentum across rope sever (#043)
            var dup_prev = _safe_vec3(self.previous[split_target] + sep, dup_pos)
            self.position.append(dup_pos)
            self.previous.append(dup_prev)
            self.velocity.append(_clamp_vel(self.velocity[split_target]))
            self.inv_mass.append(self.inv_mass[split_target])
            # Rebind downstream edges after `edge_idx` from `split_target` to `dup_idx`
            for ei in range(edge_idx + 1, len(self.edges)):
                if self.edges[ei].a == split_target:
                    self.edges[ei].a = dup_idx
                if self.edges[ei].b == split_target:
                    self.edges[ei].b = dup_idx
            self.split_vertex_count += 1
        return True

    def slice_segment(mut self, seg_a: Vec3, seg_b: Vec3, radius: Float32 = 0.16) -> Int:
        var r2 = max(Float32(1.0e-4), radius * radius)
        var hits = List[Int]()
        for ei in range(len(self.edges)):
            if self.edges[ei].broken:
                continue
            var pa = self.position[self.edges[ei].a]
            var pb = self.position[self.edges[ei].b]
            if _seg_seg_dist_sq(seg_a, seg_b, pa, pb) <= r2:
                hits.append(ei)
        var severed = 0
        for hi in range(len(hits)):
            if self.sever_segment(hits[hi]):
                severed += 1
        return severed

    def step(
        mut self,
        dt: Float32,
        substeps: Int = 4,
        iterations: Int = 3,
        wind_vel: Vec3 = Vec3(),
    ) -> Int:
        if not isfinite(dt) or dt <= Float32(1.0e-7):
            return 0
        var n_sub = max(1, min(32, substeps))
        var n_iter = max(1, min(32, iterations))
        var h = min(dt, Float32(0.1)) / Float32(n_sub)
        var inv_h2 = Float32(1.0) / max(_MIN_DENOM, h * h)
        var wv = _safe_vec3(wind_vel)
        var snapped_now = 0

        for _ in range(n_sub):
            for ai in range(len(self.anchors)):
                ref anc = self.anchors[ai]
                if anc.active and anc.particle >= 0 and anc.particle < len(self.position):
                    self.inv_mass[anc.particle] = Float32(0.0)
                    self.position[anc.particle] = _safe_vec3(anc.world_pos)
                    self.previous[anc.particle] = self.position[anc.particle]
                    self.velocity[anc.particle] = Vec3()

            for ei in range(len(self.edges)):
                self.edges[ei].lam = Float32(0.0)

            var drag_a = min(Float32(0.9), max(Float32(0.0), self.wind_drag * h))
            var damp_k = max(Float32(0.0), Float32(1.0) - self.damping * h)
            for i in range(len(self.position)):
                self.position[i] = _safe_vec3(self.position[i])
                self.previous[i] = self.position[i]
                if self.inv_mass[i] <= Float32(0.0):
                    continue
                var v = _clamp_vel(self.velocity[i])
                v.y -= self.gravity * h
                if drag_a > Float32(0.0):
                    v = v + (wv - v) * drag_a
                v = _clamp_vel(v * damp_k)
                self.velocity[i] = v
                self.position[i] = _safe_vec3(self.position[i] + v * h, self.previous[i])

            for _ in range(n_iter):
                for ei in range(len(self.edges)):
                    if self.edges[ei].broken:
                        continue
                    var a = self.edges[ei].a
                    var b = self.edges[ei].b
                    var wa = self.inv_mass[a]
                    var wb = self.inv_mass[b]
                    var w_sum = wa + wb
                    if w_sum <= Float32(0.0):
                        continue
                    var d = self.position[b] - self.position[a]
                    var dist = d.length()
                    if not isfinite(dist) or dist <= Float32(1.0e-6):
                        continue
                    var c = dist - self.edges[ei].rest
                    var alpha_t = self.edges[ei].compliance * inv_h2
                    var denom = w_sum + alpha_t
                    if denom <= _MIN_DENOM:
                        continue
                    var dl = (-c - alpha_t * self.edges[ei].lam) / denom
                    if not isfinite(dl):
                        continue
                    self.edges[ei].lam += dl
                    var n_dir = d * (Float32(1.0) / dist)
                    if wa > Float32(0.0):
                        self.position[a] = _safe_vec3(self.position[a] - n_dir * (dl * wa), self.position[a])
                    if wb > Float32(0.0):
                        self.position[b] = _safe_vec3(self.position[b] + n_dir * (dl * wb), self.position[b])

            var over = List[Int]()
            for ei in range(len(self.edges)):
                if self.edges[ei].broken:
                    continue
                var rest = max(Float32(1.0e-4), self.edges[ei].rest)
                var dist = (self.position[self.edges[ei].b] - self.position[self.edges[ei].a]).length()
                if not isfinite(dist) or dist > rest * self.edges[ei].max_stretch_ratio:
                    over.append(ei)
            for oi in range(len(over)):
                if self.sever_segment(over[oi]):
                    snapped_now += 1

            var inv_h = Float32(1.0) / max(_MIN_DENOM, h)
            for i in range(len(self.position)):
                if self.inv_mass[i] <= Float32(0.0):
                    continue
                var on_floor = False
                if self.position[i].y < self.floor_y:
                    self.position[i].y = self.floor_y
                    on_floor = True
                var v = _clamp_vel((self.position[i] - self.previous[i]) * inv_h)
                if on_floor:
                    var keep = max(Float32(0.0), Float32(1.0) - self.friction)
                    v = Vec3(v.x * keep, max(Float32(0.0), v.y), v.z * keep)
                self.velocity[i] = v

        self.steps_run += 1
        return snapped_now

    def has_any_nan(self) -> Bool:
        for i in range(len(self.position)):
            if not (isfinite(self.position[i].x) and isfinite(self.position[i].y) and isfinite(self.position[i].z)):
                return True
            if not (isfinite(self.velocity[i].x) and isfinite(self.velocity[i].y) and isfinite(self.velocity[i].z)):
                return True
        return False

    def to_native_mesh(self, sides: Int = 6) -> NativeMesh:
        """Sweeps closed cylindrical tube segments for every intact strand of the grapple rope
        (skipping broken segments cleanly) for `render_world.mojo`."""
        var nm = NativeMesh()
        var segs = max(4, min(16, sides))
        var r = self.radius
        var step_ang = Float32(2.0) * PI / Float32(segs)
        var inv_s = Float32(1.0) / Float32(segs)

        for ei in range(len(self.edges)):
            if self.edges[ei].broken:
                continue
            var pa = _safe_vec3(self.position[self.edges[ei].a])
            var pb = _safe_vec3(self.position[self.edges[ei].b])
            var d = pb - pa
            var dl = d.length()
            if dl < Float32(1.0e-5):
                continue
            var tang = d * (Float32(1.0) / dl)
            var n0 = _perp_unit(tang)
            var b0 = tang.cross(n0).normalized()
            var base_v = nm.vertex_count()

            for end_i in range(2):
                var center = pa if end_i == 0 else pb
                var v_coord = Float32(ei + end_i) / Float32(max(1, len(self.edges)))
                for s in range(segs):
                    var a = Float32(s) * step_ang
                    var rn = (n0 * det_cos(a) + b0 * det_sin(a)).normalized()
                    var vp = center + rn * r
                    nm.positions.append(vp.x)
                    nm.positions.append(vp.y)
                    nm.positions.append(vp.z)
                    nm.normals.append(rn.x)
                    nm.normals.append(rn.y)
                    nm.normals.append(rn.z)
                    nm.texcoords.append(Float32(s) * inv_s)
                    nm.texcoords.append(v_coord)

            var row0 = base_v
            var row1 = base_v + segs
            for s in range(segs):
                var sn = (s + 1) % segs
                nm.indices.append(row0 + s); nm.indices.append(row1 + s); nm.indices.append(row1 + sn)
                nm.indices.append(row0 + s); nm.indices.append(row1 + sn); nm.indices.append(row0 + sn)

        _finalize_tear_mesh_bounds(nm)
        return nm^

    def step_coupled_substep(
        mut self,
        h: Float32,
        sub_t: Float32,
        wind_vel: Vec3,
        colliders: List[ChainCollider],
        mut attachments: List[RigidAttachment],
        mut bodies: SolverBodies,
        iterations: Int = 3,
        per_particle_wind: List[Vec3] = List[Vec3](),
        bodies_live: Bool = False,
    ) -> Int:
        """Single closed-loop substep of `TearableGrappleRope` coupled two-way with `SolverBodies`."""
        if not self.active or not isfinite(h) or h <= Float32(1.0e-7):
            return 0
        var safe_h = min(h, Float32(0.05))
        var inv_h2 = Float32(1.0) / max(_MIN_DENOM, safe_h * safe_h)
        var extrap_t = Float32(0.0) if bodies_live else (sub_t if isfinite(sub_t) else Float32(0.0))
        var wv = _safe_vec3(wind_vel)
        var has_pp_wind = len(per_particle_wind) == len(self.position)
        var snapped = 0
        for ai in range(len(self.anchors)):
            ref anc = self.anchors[ai]
            if anc.active and anc.particle >= 0 and anc.particle < len(self.position):
                if (not bodies_live) and anc.body_id >= 0 and anc.body_id < bodies.count:
                    var b = anc.body_id
                    var q = Quat(bodies.qx[b], bodies.qy[b], bodies.qz[b], bodies.qw[b])
                    anc.world_pos = bodies.center(b) + q.rotate(anc.local_offset)
                self.inv_mass[anc.particle] = Float32(0.0)
                self.position[anc.particle] = _safe_vec3(anc.world_pos)
                self.previous[anc.particle] = self.position[anc.particle]
                self.velocity[anc.particle] = Vec3()
        for ei in range(len(self.edges)):
            self.edges[ei].lam = Float32(0.0)
        var drag_a = min(Float32(0.9), max(Float32(0.0), self.wind_drag * safe_h))
        var damp_k = max(Float32(0.0), Float32(1.0) - self.damping * safe_h)
        for i in range(len(self.position)):
            self.previous[i] = self.position[i]
            if self.inv_mass[i] <= Float32(0.0):
                continue
            var v = _clamp_vel(self.velocity[i])
            v.y -= self.gravity * safe_h
            if drag_a > Float32(0.0):
                var wi = _safe_vec3(per_particle_wind[i]) if has_pp_wind else wv
                v = v + (wi - v) * drag_a
            v = _clamp_vel(v * damp_k)
            self.velocity[i] = v
            self.position[i] = _safe_vec3(self.position[i] + v * safe_h, self.previous[i])
        for _ in range(max(1, min(16, iterations))):
            for ei in range(len(self.edges)):
                if self.edges[ei].broken:
                    continue
                var a = self.edges[ei].a
                var b = self.edges[ei].b
                var wa = self.inv_mass[a]; var wb = self.inv_mass[b]
                var wsum = wa + wb
                if wsum <= Float32(0.0):
                    continue
                var d = self.position[b] - self.position[a]
                var dist = d.length()
                if not isfinite(dist) or dist <= Float32(1.0e-6):
                    continue
                var err = dist - self.edges[ei].rest
                var alpha = self.edges[ei].compliance * inv_h2
                var dl = (-err - alpha * self.edges[ei].lam) / max(_MIN_DENOM, wsum + alpha)
                if not isfinite(dl):
                    continue
                self.edges[ei].lam += dl
                var n = d * (Float32(1.0) / dist)
                if wa > Float32(0.0):
                    self.position[a] = _safe_vec3(self.position[a] - n * (wa * dl), self.position[a])
                if wb > Float32(0.0):
                    self.position[b] = _safe_vec3(self.position[b] + n * (wb * dl), self.position[b])
            for ri in range(len(attachments)):
                _project_rigid_attachment(
                    self.position, self.inv_mass, attachments[ri], bodies, safe_h, extrap_t
                )

        # Defer over-strain segment severing until AFTER Gauss-Seidel constraint iterations converge (#043)
        var over = List[Int]()
        for ei in range(len(self.edges)):
            if self.edges[ei].broken:
                continue
            var msr = self.edges[ei].max_stretch_ratio
            if msr <= Float32(1.0):
                continue
            var rest = max(Float32(1.0e-4), self.edges[ei].rest)
            var dist = (self.position[self.edges[ei].b] - self.position[self.edges[ei].a]).length()
            if not isfinite(dist) or dist > rest * msr:
                over.append(ei)
        for oi in range(len(over)):
            if self.sever_segment(over[oi]):
                snapped += 1

        var inv_h = Float32(1.0) / max(_MIN_DENOM, safe_h)
        for i in range(len(self.position)):
            if self.inv_mass[i] <= Float32(0.0):
                continue
            for ci in range(len(colliders)):
                var p_i = self.position[i]
                if _collide_particle_with_collider(p_i, self.radius, self.inv_mass[i], colliders[ci], bodies, safe_h, extrap_t):
                    self.position[i] = p_i
            var on_floor = False
            if self.position[i].y < self.floor_y:
                self.position[i].y = self.floor_y
                on_floor = True
            var v = _clamp_vel((self.position[i] - self.previous[i]) * inv_h)
            if on_floor:
                var keep = max(Float32(0.0), Float32(1.0) - self.friction)
                v = Vec3(v.x * keep, max(Float32(0.0), v.y), v.z * keep)
            self.velocity[i] = v
        self.steps_run += 1
        return snapped

    def serialize(self, mut w: BlobWriter):
        w.begin(XPBD_TEAR_ROPE_TAG, XPBD_TEAR_BLOB_VERSION)
        w.f32(self.radius)
        w.f32(self.damping)
        w.f32(self.wind_drag)
        w.f32(self.gravity)
        w.f32(self.floor_y)
        w.integer(self.torn_segment_count)
        w.integer(self.steps_run)
        w.boolean(self.active)
        w.integer(len(self.position))
        for i in range(len(self.position)):
            w.vec3(self.position[i])
            w.vec3(self.velocity[i])
            w.f32(self.inv_mass[i])
        w.integer(len(self.edges))
        for ei in range(len(self.edges)):
            ref e = self.edges[ei]
            w.integer(e.a); w.integer(e.b); w.f32(e.rest); w.f32(e.compliance)
            w.f32(e.max_stretch_ratio); w.f32(e.lam); w.boolean(e.broken); w.boolean(e.is_structural)
        w.integer(len(self.anchors))
        for ai in range(len(self.anchors)):
            ref a = self.anchors[ai]
            w.integer(a.particle); w.integer(a.body_id)
            w.vec3(a.world_pos); w.vec3(a.local_offset); w.boolean(a.active)
        w.integer(len(self.rigid_attachments))
        for ri in range(len(self.rigid_attachments)):
            self.rigid_attachments[ri].serialize(w)
        # v3: persist floor friction & split vertex counter
        w.f32(self.friction)
        w.integer(self.split_vertex_count)
        w.end()

    @staticmethod
    def deserialize(mut r: BlobReader) raises -> TearableGrappleRope:
        var ver = r.enter(XPBD_TEAR_ROPE_TAG, XPBD_TEAR_BLOB_VERSION)
        var rope = TearableGrappleRope(r.f32())
        rope.damping = r.f32()
        rope.wind_drag = r.f32()
        rope.gravity = r.f32()
        rope.floor_y = r.f32()
        rope.torn_segment_count = r.integer()
        rope.steps_run = r.integer()
        rope.active = r.boolean()
        var nv = r.integer()
        if r.failed or nv < 0 or nv > 65536:
            raise Error("TearableGrappleRope.deserialize: invalid vertex count")
        for _ in range(nv):
            var p = r.vec3(); var v = r.vec3(); var im = r.f32()
            rope.position.append(p); rope.previous.append(p); rope.velocity.append(v); rope.inv_mass.append(im)
        var ne = r.integer()
        if r.failed or ne < 0 or ne > 65536:
            raise Error("TearableGrappleRope.deserialize: invalid edge count")
        for _ in range(ne):
            var a = r.integer(); var b = r.integer(); var rest = r.f32(); var comp = r.f32()
            var msr = r.f32(); var lam = r.f32(); var brk = r.boolean(); var st = r.boolean()
            rope.edges.append(TearEdge(a, b, rest, comp, msr, lam, brk, st))
        var na = r.integer()
        if r.failed or na < 0 or na > 65536:
            raise Error("TearableGrappleRope.deserialize: invalid anchor count")
        for _ in range(na):
            var pt = r.integer(); var bid = r.integer()
            var wp = r.vec3(); var lo = r.vec3(); var act = r.boolean()
            rope.anchors.append(ClothAnchor(pt, bid, wp, lo, act))
        var nra = r.integer()
        if r.failed or nra < 0 or nra > 65536:
            raise Error("TearableGrappleRope.deserialize: invalid rigid attachment count")
        for _ in range(nra):
            var ra = RigidAttachment(0, -1, Vec3())
            ra.deserialize(r)
            rope.rigid_attachments.append(ra)
        if ver >= 3:
            rope.friction = r.f32()
            rope.split_vertex_count = r.integer()
        r.leave()
        return rope^


# =========================================================================
# 3. XPBD Neo-Hookean Volumetric Soft-Body Solver (`TetMesh`, Macklin 2021)
# =========================================================================

@fieldwise_init
struct TetElement(Copyable, ImplicitlyCopyable, Movable):
    """Single tetrahedral finite element storing rest inverse shape matrix `Dm_inv` (3x3),
    rest volume `V0`, Lamé parameters `mu`/`lam_lame`, and XPBD Lagrange multipliers."""
    var i0: Int
    var i1: Int
    var i2: Int
    var i3: Int
    var dm_inv: StaticTuple[Float32, 9]
    var rest_volume: Float32
    var mu: Float32
    var lam_lame: Float32
    var tear_strain: Float32     # maximum Frobenius distortion before tetrahedral fracture (0 disables)
    var lam_dev: Float32
    var lam_hyd: Float32
    var broken: Bool


def _mat3_inv_cols(c0: Vec3, c1: Vec3, c2: Vec3) -> Tuple[Bool, Float32, StaticTuple[Float32, 9]]:
    """Inverts 3x3 matrix `[c0 c1 c2]` (column-vectors) and returns `(ok, det, row_major_inv)`."""
    var a00 = c0.x; var a01 = c1.x; var a02 = c2.x
    var a10 = c0.y; var a11 = c1.y; var a12 = c2.y
    var a20 = c0.z; var a21 = c1.z; var a22 = c2.z
    var co00 = a11 * a22 - a12 * a21
    var co01 = -(a10 * a22 - a12 * a20)
    var co02 = a10 * a21 - a11 * a20
    var det = a00 * co00 + a01 * co01 + a02 * co02
    var inv = StaticTuple[Float32, 9](fill=0.0)
    if abs(det) <= Float32(1.0e-12):
        return (False, Float32(0.0), inv)
    var idet = Float32(1.0) / det
    var co10 = -(a01 * a22 - a02 * a21)
    var co11 = a00 * a22 - a02 * a20
    var co12 = -(a00 * a21 - a01 * a20)
    var co20 = a01 * a12 - a02 * a11
    var co21 = -(a00 * a12 - a02 * a10)
    var co22 = a00 * a11 - a01 * a10
    inv[0] = co00 * idet; inv[1] = co10 * idet; inv[2] = co20 * idet
    inv[3] = co01 * idet; inv[4] = co11 * idet; inv[5] = co21 * idet
    inv[6] = co02 * idet; inv[7] = co12 * idet; inv[8] = co22 * idet
    return (True, det, inv)


struct TetMesh(Copyable, Movable):
    """Pure-Mojo 1.2 XPBD Neo-Hookean volumetric tetrahedral soft-body solver
    (Macklin & Müller 2021) with hydrostatic volume preservation, deviatoric shear
    elasticity, strain-based tetrahedral fracture, and two-way rigid-body coupling."""
    var position: List[Vec3]
    var previous: List[Vec3]
    var velocity: List[Vec3]
    var inv_mass: List[Float32]
    var tets: List[TetElement]
    var attachments: List[RigidAttachment]
    var gravity: Float32
    var damping: Float32
    var floor_y: Float32
    var friction: Float32
    var plastic_yield: Float32       # > 0 enables ductile rest-shape creep when deviatoric strain > plastic_yield
    var plastic_creep: Float32       # blend rate in [0, 1] per substep for ductile deformation
    var enable_vertex_split: Bool    # splits broken tet vertices across fracture plane
    var torn_tets: Int
    var split_vertices: Int
    var steps_run: Int
    var active: Bool
    var _cached_boundary_tris: List[Int]
    var _cached_torn_tets: Int
    var _cached_tet_count: Int

    def __init__(out self):
        self.position = List[Vec3]()
        self.previous = List[Vec3]()
        self.velocity = List[Vec3]()
        self.inv_mass = List[Float32]()
        self.tets = List[TetElement]()
        self.attachments = List[RigidAttachment]()
        self.gravity = Float32(9.81)
        self.damping = Float32(0.6)
        self.floor_y = Float32(0.0)
        self.friction = Float32(0.45)
        self.plastic_yield = Float32(0.0)
        self.plastic_creep = Float32(0.15)
        self.enable_vertex_split = True
        self.torn_tets = 0
        self.split_vertices = 0
        self.steps_run = 0
        self.active = True
        self._cached_boundary_tris = List[Int]()
        self._cached_torn_tets = -1
        self._cached_tet_count = -1

    def add_vertex(mut self, pos: Vec3, inv_mass: Float32 = 1.0) -> Int:
        var idx = len(self.position)
        self.position.append(pos)
        self.previous.append(pos)
        self.velocity.append(Vec3())
        self.inv_mass.append(max(Float32(0.0), inv_mass))
        return idx

    def add_tet(
        mut self,
        i0: Int,
        i1: Int,
        i2: Int,
        i3: Int,
        youngs_modulus: Float32 = 2.0e4,
        poisson_ratio: Float32 = 0.35,
        tear_strain: Float32 = 0.0,
    ) -> Bool:
        var p0 = self.position[i0]
        var p1 = self.position[i1]
        var p2 = self.position[i2]
        var p3 = self.position[i3]
        var d0 = p1 - p0
        var d1 = p2 - p0
        var d2 = p3 - p0
        var inv_res = _mat3_inv_cols(d0, d1, d2)
        var det = inv_res[1]
        var a0 = i0; var a1 = i1; var a2 = i2; var a3 = i3
        if det < Float32(0.0):
            # Swap i1 and i2 to ensure positive oriented volume
            a1 = i2; a2 = i1
            inv_res = _mat3_inv_cols(p2 - p0, p1 - p0, p3 - p0)
            det = inv_res[1]
        if not inv_res[0] or det <= Float32(1.0e-9):
            return False
        var v0 = det * Float32(1.0 / 6.0)
        var nu = max(Float32(0.01), min(Float32(0.49), poisson_ratio))
        var E = max(Float32(10.0), youngs_modulus)
        var mu = E / (Float32(2.0) * (Float32(1.0) + nu))
        var lam = (E * nu) / ((Float32(1.0) + nu) * (Float32(1.0) - Float32(2.0) * nu))
        self.tets.append(
            TetElement(a0, a1, a2, a3, inv_res[2], v0, mu, lam, max(Float32(0.0), tear_strain), Float32(0.0), Float32(0.0), False)
        )
        self._cached_tet_count = -1
        return True

    @staticmethod
    def create_box_grid(
        origin: Vec3,
        size: Vec3,
        nx: Int = 2,
        ny: Int = 2,
        nz: Int = 2,
        total_mass: Float32 = 4.0,
        youngs_modulus: Float32 = 2.5e4,
        poisson_ratio: Float32 = 0.38,
        tear_strain: Float32 = 0.0,
    ) -> TetMesh:
        """Builds a watertight volumetric box divided into `nx * ny * nz * 5` tetrahedra."""
        var mesh = TetMesh()
        var cx = max(1, nx); var cy = max(1, ny); var cz = max(1, nz)
        var vx = cx + 1; var vy = cy + 1; var vz = cz + 1
        var n_verts = vx * vy * vz
        var inv_m = Float32(n_verts) / max(Float32(1.0e-3), total_mass)
        for ix in range(vx):
            for iy in range(vy):
                for iz in range(vz):
                    var p = Vec3(
                        origin.x + size.x * (Float32(ix) / Float32(cx)),
                        origin.y + size.y * (Float32(iy) / Float32(cy)),
                        origin.z + size.z * (Float32(iz) / Float32(cz)),
                    )
                    _ = mesh.add_vertex(p, inv_m)
        for ix in range(cx):
            for iy in range(cy):
                for iz in range(cz):
                    var v000 = (ix * vy + iy) * vz + iz
                    var v100 = ((ix + 1) * vy + iy) * vz + iz
                    var v010 = (ix * vy + (iy + 1)) * vz + iz
                    var v110 = ((ix + 1) * vy + (iy + 1)) * vz + iz
                    var v001 = (ix * vy + iy) * vz + (iz + 1)
                    var v101 = ((ix + 1) * vy + iy) * vz + (iz + 1)
                    var v011 = (ix * vy + (iy + 1)) * vz + (iz + 1)
                    var v111 = ((ix + 1) * vy + (iy + 1)) * vz + (iz + 1)
                    # 5-tet alternating parity decomposition so adjacent faces match conformally
                    if ((ix + iy + iz) & 1) == 0:
                        _ = mesh.add_tet(v000, v100, v110, v101, youngs_modulus, poisson_ratio, tear_strain)
                        _ = mesh.add_tet(v000, v110, v010, v011, youngs_modulus, poisson_ratio, tear_strain)
                        _ = mesh.add_tet(v000, v001, v101, v011, youngs_modulus, poisson_ratio, tear_strain)
                        _ = mesh.add_tet(v111, v110, v101, v011, youngs_modulus, poisson_ratio, tear_strain)
                        _ = mesh.add_tet(v000, v110, v101, v011, youngs_modulus, poisson_ratio, tear_strain)
                    else:
                        _ = mesh.add_tet(v100, v110, v010, v111, youngs_modulus, poisson_ratio, tear_strain)
                        _ = mesh.add_tet(v100, v010, v000, v001, youngs_modulus, poisson_ratio, tear_strain)
                        _ = mesh.add_tet(v100, v001, v101, v111, youngs_modulus, poisson_ratio, tear_strain)
                        _ = mesh.add_tet(v011, v010, v001, v111, youngs_modulus, poisson_ratio, tear_strain)
                        _ = mesh.add_tet(v100, v010, v001, v111, youngs_modulus, poisson_ratio, tear_strain)
        mesh.ensure_boundary_cache()
        return mesh^

    @staticmethod
    def _point_inside_tris(
        pt: Vec3,
        verts: List[Vec3],
        tris: List[Int],
    ) -> Bool:
        """Odd-even ray-cast parity test along a slightly tilted +X ray to avoid grazing edges."""
        var dir = Vec3(Float32(1.0), Float32(0.000137), Float32(0.000293)).normalized()
        var hits = 0
        var nt = len(tris) // 3
        for ti in range(nt):
            var p0 = verts[tris[ti * 3 + 0]]
            var p1 = verts[tris[ti * 3 + 1]]
            var p2 = verts[tris[ti * 3 + 2]]
            var e1 = p1 - p0
            var e2 = p2 - p0
            var h = dir.cross(e2)
            var a = e1.dot(h)
            if abs(a) < Float32(1.0e-8):
                continue
            var f = Float32(1.0) / a
            var s = pt - p0
            var u = f * s.dot(h)
            if u < Float32(0.0) or u > Float32(1.0):
                continue
            var q = s.cross(e1)
            var v = f * dir.dot(q)
            if v < Float32(0.0) or u + v > Float32(1.0):
                continue
            var t = f * e2.dot(q)
            if t > Float32(1.0e-6):
                hits += 1
        return (hits & 1) == 1

    @staticmethod
    def create_from_native_mesh(
        src: NativeMesh,
        total_mass: Float32 = 4.0,
        youngs_modulus: Float32 = 2.5e4,
        poisson_ratio: Float32 = 0.38,
        tear_strain: Float32 = 0.0,
        grid_res: Int = 3,
    ) -> TetMesh:
        """Builds a valid volumetric `TetMesh` from an arbitrary `NativeMesh` (#043).
        Welds split-normal surface vertices and uses exact surface-conforming star
        tetrahedralization around the centroid for closed star-shaped/convex meshes,
        falling back to an interior-filtered conformal 5-tet voxel grid for concave meshes."""
        var mesh = TetMesh()
        var raw_vc = src.vertex_count()
        var raw_nt = len(src.indices) // 3
        if raw_vc < 4 or raw_nt < 4:
            return mesh^

        # Compute AABB across source vertices
        var bmin = Vec3(src.positions[0], src.positions[1], src.positions[2])
        var bmax = bmin
        for i in range(1, raw_vc):
            var p = Vec3(src.positions[i * 3 + 0], src.positions[i * 3 + 1], src.positions[i * 3 + 2])
            bmin = Vec3(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
            bmax = Vec3(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))
        var ext = bmax - bmin
        var max_ext = max(Float32(1.0e-4), max(ext.x, max(ext.y, ext.z)))
        var q_scale = Float32(100000.0) / max_ext

        # Weld coincident vertices (e.g. box meshes with 24 split-normal verts -> 8 corners)
        var weld_map = Dict[Int64, Int]()
        var remap = List[Int](length=raw_vc, fill=-1)
        var w_verts = List[Vec3]()
        for i in range(raw_vc):
            var p = _safe_vec3(Vec3(src.positions[i * 3 + 0], src.positions[i * 3 + 1], src.positions[i * 3 + 2]))
            var qx = Int64(max(0, min(1048575, Int(floor((p.x - bmin.x) * q_scale + Float32(0.5))))))
            var qy = Int64(max(0, min(1048575, Int(floor((p.y - bmin.y) * q_scale + Float32(0.5))))))
            var qz = Int64(max(0, min(1048575, Int(floor((p.z - bmin.z) * q_scale + Float32(0.5))))))
            var key = (qx << 40) | (qy << 20) | qz
            var existing = weld_map.get(key, -1)
            if existing >= 0:
                remap[i] = existing
            else:
                var ni = len(w_verts)
                w_verts.append(p)
                weld_map[key] = ni
                remap[i] = ni

        var w_tris = List[Int](capacity=raw_nt * 3)
        var signed_vol = Float32(0.0)
        for ti in range(raw_nt):
            var a = src.indices[ti * 3 + 0]
            var b = src.indices[ti * 3 + 1]
            var c = src.indices[ti * 3 + 2]
            if a < 0 or a >= raw_vc or b < 0 or b >= raw_vc or c < 0 or c >= raw_vc:
                continue
            var wa = remap[a]; var wb = remap[b]; var wc = remap[c]
            if wa == wb or wb == wc or wc == wa:
                continue
            var p0 = w_verts[wa]; var p1 = w_verts[wb]; var p2 = w_verts[wc]
            if (p1 - p0).cross(p2 - p0).length_squared() <= Float32(1.0e-12):
                continue
            w_tris.append(wa); w_tris.append(wb); w_tris.append(wc)
            signed_vol += p0.dot(p1.cross(p2)) * Float32(1.0 / 6.0)

        var clean_nt = len(w_tris) // 3
        if len(w_verts) < 4 or clean_nt < 4:
            return mesh^

        # Normalize triangle winding outward if source mesh had inverted winding
        var flip_winding = signed_vol < Float32(0.0)
        if flip_winding:
            signed_vol = -signed_vol
            for ti in range(clean_nt):
                var tmp = w_tris[ti * 3 + 1]
                w_tris[ti * 3 + 1] = w_tris[ti * 3 + 2]
                w_tris[ti * 3 + 2] = tmp

        # Check if mesh is closed & star-shaped around its vertex centroid
        var cen = Vec3()
        for i in range(len(w_verts)):
            cen = cen + w_verts[i]
        cen = cen * (Float32(1.0) / Float32(len(w_verts)))

        var all_star_pos = signed_vol > Float32(1.0e-7)
        var star_vol_acc = Float32(0.0)
        if all_star_pos:
            for ti in range(clean_nt):
                var p0 = w_verts[w_tris[ti * 3 + 0]]
                var p1 = w_verts[w_tris[ti * 3 + 1]]
                var p2 = w_verts[w_tris[ti * 3 + 2]]
                var tri_v = (p1 - p0).cross(p2 - p0).dot(p0 - cen) * Float32(1.0 / 6.0)
                if tri_v <= Float32(1.0e-9):
                    all_star_pos = False
                    break
                star_vol_acc += tri_v
            if all_star_pos and abs(star_vol_acc - signed_vol) > max(Float32(1.0e-4), signed_vol * Float32(0.15)):
                all_star_pos = False

        if all_star_pos:
            for i in range(len(w_verts)):
                _ = mesh.add_vertex(w_verts[i], Float32(1.0))
            var c_idx = mesh.add_vertex(cen, Float32(1.0))
            for ti in range(clean_nt):
                _ = mesh.add_tet(
                    w_tris[ti * 3 + 0],
                    w_tris[ti * 3 + 1],
                    w_tris[ti * 3 + 2],
                    c_idx,
                    youngs_modulus,
                    poisson_ratio,
                    tear_strain,
                )
        else:
            # Concave / open mesh fallback: conformal 5-tet grid filtered by interior ray-cast
            var res = max(1, min(10, grid_res))
            var safe_size = Vec3(
                max(Float32(0.05), ext.x),
                max(Float32(0.05), ext.y),
                max(Float32(0.05), ext.z),
            )
            var full_grid = TetMesh.create_box_grid(
                bmin, safe_size, res, res, res, total_mass, youngs_modulus, poisson_ratio, tear_strain
            )
            var keep_tet = List[Bool](length=len(full_grid.tets), fill=False)
            var kept_cnt = 0
            for ti in range(len(full_grid.tets)):
                ref t = full_grid.tets[ti]
                var tc = (
                    full_grid.position[t.i0]
                    + full_grid.position[t.i1]
                    + full_grid.position[t.i2]
                    + full_grid.position[t.i3]
                ) * Float32(0.25)
                if Self._point_inside_tris(tc, w_verts, w_tris):
                    keep_tet[ti] = True
                    kept_cnt += 1
            if kept_cnt == 0:
                return full_grid^
            var used_v = List[Int](length=len(full_grid.position), fill=-1)
            for ti in range(len(full_grid.tets)):
                if not keep_tet[ti]:
                    continue
                ref t = full_grid.tets[ti]
                var vs = StaticTuple[Int, 4](t.i0, t.i1, t.i2, t.i3)
                var mapped = StaticTuple[Int, 4](0, 0, 0, 0)
                comptime for k in range(4):
                    var orig = vs[k]
                    if used_v[orig] < 0:
                        used_v[orig] = mesh.add_vertex(full_grid.position[orig], Float32(1.0))
                    mapped[k] = used_v[orig]
                _ = mesh.add_tet(
                    mapped[0], mapped[1], mapped[2], mapped[3],
                    youngs_modulus, poisson_ratio, tear_strain,
                )

        # Assign volume-weighted vertex inverse masses summing to `total_mass`
        var nv = len(mesh.position)
        var v_vol = List[Float32](length=nv, fill=Float32(0.0))
        var tot_vol = Float32(0.0)
        for ti in range(len(mesh.tets)):
            ref t = mesh.tets[ti]
            var qv = t.rest_volume * Float32(0.25)
            v_vol[t.i0] += qv
            v_vol[t.i1] += qv
            v_vol[t.i2] += qv
            v_vol[t.i3] += qv
            tot_vol += t.rest_volume
        var safe_mass = max(Float32(1.0e-3), total_mass)
        if tot_vol > Float32(1.0e-9):
            var density = safe_mass / tot_vol
            for i in range(nv):
                var vm = v_vol[i] * density
                mesh.inv_mass[i] = (Float32(1.0) / vm) if vm > Float32(1.0e-6) else Float32(0.0)
        mesh.ensure_boundary_cache()
        return mesh^

    def total_rest_volume(self) -> Float32:
        var v = Float32(0.0)
        for i in range(len(self.tets)):
            if not self.tets[i].broken:
                v += self.tets[i].rest_volume
        return v

    def total_current_volume(self) -> Float32:
        var v = Float32(0.0)
        for i in range(len(self.tets)):
            if self.tets[i].broken:
                continue
            ref t = self.tets[i]
            var d0 = self.position[t.i1] - self.position[t.i0]
            var d1 = self.position[t.i2] - self.position[t.i0]
            var d2 = self.position[t.i3] - self.position[t.i0]
            v += d0.dot(d1.cross(d2)) * Float32(1.0 / 6.0)
        return v

    def _solve_tet_neohookean(mut self, ti: Int, inv_h2: Float32):
        ref t = self.tets[ti]
        if t.broken:
            return
        var p0 = self.position[t.i0]
        var p1 = self.position[t.i1]
        var p2 = self.position[t.i2]
        var p3 = self.position[t.i3]
        var w0 = self.inv_mass[t.i0]
        var w1 = self.inv_mass[t.i1]
        var w2 = self.inv_mass[t.i2]
        var w3 = self.inv_mass[t.i3]
        if (w0 + w1 + w2 + w3) <= Float32(0.0):
            return

        # Current shape matrix Ds = [p1-p0, p2-p0, p3-p0] and deformation gradient F = Ds * Dm_inv
        var d0 = p1 - p0; var d1 = p2 - p0; var d2 = p3 - p0
        var dm = t.dm_inv
        var f0 = d0 * dm[0] + d1 * dm[3] + d2 * dm[6]
        var f1 = d0 * dm[1] + d1 * dm[4] + d2 * dm[7]
        var f2 = d0 * dm[2] + d1 * dm[5] + d2 * dm[8]

        # Deviatoric constraint: C_D = sqrt(tr(F^T F)) = sqrt(|f0|^2 + |f1|^2 + |f2|^2)
        var r2 = f0.length_squared() + f1.length_squared() + f2.length_squared()
        var c_d = sqrt(max(Float32(1.0e-10), r2))
        if t.tear_strain > Float32(0.0) and c_d > t.tear_strain:
            var v0 = t.i0
            var v1 = t.i1
            var v2 = t.i2
            var v3 = t.i3
            t.broken = True
            self.torn_tets += 1
            if self.enable_vertex_split:
                # True fracture-plane vertex splitting across neighboring intact tets:
                # 1. Principal tensile fracture normal along the most-stretched column of F
                var n_frac = f0
                if f1.length_squared() > n_frac.length_squared():
                    n_frac = f1
                if f2.length_squared() > n_frac.length_squared():
                    n_frac = f2
                var nf_len = n_frac.length()
                if nf_len > Float32(1.0e-6):
                    n_frac = n_frac * (Float32(1.0) / nf_len)
                else:
                    n_frac = Vec3(0.0, 1.0, 0.0)
                var c_tet = (p0 + p1 + p2 + p3) * Float32(0.25)
                var tet_verts = StaticTuple[Int, 4](v0, v1, v2, v3)
                var did_plane_split = False
                for vi_k in range(4):
                    var orig_v = tet_verts[vi_k]
                    var pos_tets = List[Int]()
                    var neg_tets = List[Int]()
                    for nti in range(len(self.tets)):
                        if self.tets[nti].broken:
                            continue
                        ref nt = self.tets[nti]
                        if nt.i0 != orig_v and nt.i1 != orig_v and nt.i2 != orig_v and nt.i3 != orig_v:
                            continue
                        var nc = (
                            self.position[nt.i0]
                            + self.position[nt.i1]
                            + self.position[nt.i2]
                            + self.position[nt.i3]
                        ) * Float32(0.25)
                        if (nc - c_tet).dot(n_frac) >= Float32(0.0):
                            pos_tets.append(nti)
                        else:
                            neg_tets.append(nti)
                    if len(pos_tets) > 0 and len(neg_tets) > 0:
                        var new_idx = len(self.position)
                        var split_im = self.inv_mass[orig_v] * Float32(2.0) if self.inv_mass[orig_v] > Float32(0.0) else Float32(0.0)
                        if split_im > Float32(0.0):
                            self.inv_mass[orig_v] = split_im
                        var eps_sep = n_frac * Float32(0.001)
                        self.position.append(self.position[orig_v] + eps_sep)
                        self.previous.append(self.previous[orig_v] + eps_sep)
                        self.velocity.append(self.velocity[orig_v])
                        self.inv_mass.append(split_im)
                        self.position[orig_v] = self.position[orig_v] - eps_sep
                        self.previous[orig_v] = self.previous[orig_v] - eps_sep
                        for pi in range(len(pos_tets)):
                            var pt = pos_tets[pi]
                            if self.tets[pt].i0 == orig_v:
                                self.tets[pt].i0 = new_idx
                            if self.tets[pt].i1 == orig_v:
                                self.tets[pt].i1 = new_idx
                            if self.tets[pt].i2 == orig_v:
                                self.tets[pt].i2 = new_idx
                            if self.tets[pt].i3 == orig_v:
                                self.tets[pt].i3 = new_idx
                        self.split_vertices += 1
                        did_plane_split = True
                if not did_plane_split:
                    # Isolated / boundary tet fallback: duplicate vertex v3 cleanly
                    var new_idx = len(self.position)
                    var split_im = self.inv_mass[v3] * Float32(2.0) if self.inv_mass[v3] > Float32(0.0) else Float32(0.0)
                    if split_im > Float32(0.0):
                        self.inv_mass[v3] = split_im
                    self.position.append(self.position[v3])
                    self.previous.append(self.previous[v3])
                    self.velocity.append(self.velocity[v3])
                    self.inv_mass.append(split_im)
                    self.tets[ti].i3 = new_idx
                    self.split_vertices += 1
            return

        # Optional ductile plasticity: permanently relax rest shape Dm_inv toward deformed shape Ds
        if self.plastic_yield > Float32(0.0) and c_d > self.plastic_yield:
            var cur_inv = _mat3_inv_cols(d0, d1, d2)
            if cur_inv[0] and cur_inv[1] > Float32(1.0e-6):
                var alpha_p = max(Float32(0.0), min(Float32(0.5), self.plastic_creep))
                var omt_p = Float32(1.0) - alpha_p
                var next_dm = t.dm_inv
                for k in range(9):
                    next_dm[k] = omt_p * t.dm_inv[k] + alpha_p * cur_inv[2][k]
                t.dm_inv = next_dm
                dm = next_dm
                f0 = d0 * dm[0] + d1 * dm[3] + d2 * dm[6]
                f1 = d0 * dm[1] + d1 * dm[4] + d2 * dm[7]
                f2 = d0 * dm[2] + d1 * dm[5] + d2 * dm[8]
                r2 = f0.length_squared() + f1.length_squared() + f2.length_squared()
                c_d = sqrt(max(Float32(1.0e-10), r2))

        # Gradient of C_D wrt F is (1/c_d) * F; push through Dm_inv^T to vertices p1,p2,p3,p0
        var inv_cd = Float32(1.0) / c_d
        var pf0 = f0 * inv_cd; var pf1 = f1 * inv_cd; var pf2 = f2 * inv_cd
        var g1 = pf0 * dm[0] + pf1 * dm[1] + pf2 * dm[2]
        var g2 = pf0 * dm[3] + pf1 * dm[4] + pf2 * dm[5]
        var g3 = pf0 * dm[6] + pf1 * dm[7] + pf2 * dm[8]
        var g0 = -(g1 + g2 + g3)
        var denom_d = w0 * g0.length_squared() + w1 * g1.length_squared() + w2 * g2.length_squared() + w3 * g3.length_squared()
        var alpha_d = (Float32(1.0) / max(Float32(1.0e-6), t.mu * t.rest_volume)) * inv_h2
        if denom_d + alpha_d > _MIN_DENOM:
            var dl_d = (-c_d - alpha_d * t.lam_dev) / (denom_d + alpha_d)
            t.lam_dev += dl_d
            p0 = p0 + g0 * (w0 * dl_d)
            p1 = p1 + g1 * (w1 * dl_d)
            p2 = p2 + g2 * (w2 * dl_d)
            p3 = p3 + g3 * (w3 * dl_d)

        # Recompute F after deviatoric update for exact hydrostatic volume constraint:
        # C_H = det(F) - (1 + mu / lam)
        d0 = p1 - p0; d1 = p2 - p0; d2 = p3 - p0
        f0 = d0 * dm[0] + d1 * dm[3] + d2 * dm[6]
        f1 = d0 * dm[1] + d1 * dm[4] + d2 * dm[7]
        f2 = d0 * dm[2] + d1 * dm[5] + d2 * dm[8]
        var det_f = f0.dot(f1.cross(f2))
        var gamma = Float32(1.0) + t.mu / max(Float32(1.0e-4), t.lam_lame)
        var c_h = det_f - gamma
        # d(det F)/dF = cofactor(F) = [f1 x f2, f2 x f0, f0 x f1]
        var cf0 = f1.cross(f2)
        var cf1 = f2.cross(f0)
        var cf2 = f0.cross(f1)
        var h1 = cf0 * dm[0] + cf1 * dm[1] + cf2 * dm[2]
        var h2 = cf0 * dm[3] + cf1 * dm[4] + cf2 * dm[5]
        var h3 = cf0 * dm[6] + cf1 * dm[7] + cf2 * dm[8]
        var h0 = -(h1 + h2 + h3)
        var denom_h = w0 * h0.length_squared() + w1 * h1.length_squared() + w2 * h2.length_squared() + w3 * h3.length_squared()
        var alpha_h = (Float32(1.0) / max(Float32(1.0e-6), t.lam_lame * t.rest_volume)) * inv_h2
        if denom_h + alpha_h > _MIN_DENOM:
            var dl_h = (-c_h - alpha_h * t.lam_hyd) / (denom_h + alpha_h)
            t.lam_hyd += dl_h
            p0 = p0 + h0 * (w0 * dl_h)
            p1 = p1 + h1 * (w1 * dl_h)
            p2 = p2 + h2 * (w2 * dl_h)
            p3 = p3 + h3 * (w3 * dl_h)

        self.position[t.i0] = _safe_vec3(p0, self.position[t.i0])
        self.position[t.i1] = _safe_vec3(p1, self.position[t.i1])
        self.position[t.i2] = _safe_vec3(p2, self.position[t.i2])
        self.position[t.i3] = _safe_vec3(p3, self.position[t.i3])

    def step_substep(
        mut self,
        h: Float32,
        sub_t: Float32,
        colliders: List[ChainCollider],
        mut bodies: SolverBodies,
        iterations: Int = 3,
        bodies_live: Bool = False,
    ):
        """Advances one XPBD Neo-Hookean substep coupled two-way with `SolverBodies`."""
        if not self.active or not isfinite(h) or h <= Float32(1.0e-7):
            return
        var safe_h = min(h, Float32(0.05))
        var inv_h2 = Float32(1.0) / max(_MIN_DENOM, safe_h * safe_h)
        var extrap_t = Float32(0.0) if bodies_live else (sub_t if isfinite(sub_t) else Float32(0.0))
        var damp_k = max(Float32(0.0), Float32(1.0) - self.damping * safe_h)
        for i in range(len(self.tets)):
            self.tets[i].lam_dev = Float32(0.0)
            self.tets[i].lam_hyd = Float32(0.0)
        for i in range(len(self.position)):
            self.previous[i] = self.position[i]
            if self.inv_mass[i] <= Float32(0.0):
                continue
            var v = _clamp_vel(self.velocity[i])
            v.y -= self.gravity * safe_h
            v = _clamp_vel(v * damp_k)
            self.velocity[i] = v
            self.position[i] = _safe_vec3(self.position[i] + v * safe_h, self.previous[i])
        for _ in range(max(1, min(16, iterations))):
            for ti in range(len(self.tets)):
                self._solve_tet_neohookean(ti, inv_h2)
            for ri in range(len(self.attachments)):
                _project_rigid_attachment(
                    self.position, self.inv_mass, self.attachments[ri], bodies, safe_h, extrap_t
                )
        if self._cached_torn_tets != self.torn_tets or self._cached_tet_count != len(self.tets):
            self.ensure_boundary_cache()

        # Project cached outward boundary triangles against `colliders` so mid-face hits
        # cannot poke between vertices, with exact barycentric XPBD two-way impulse exchange (#043)
        if len(colliders) > 0 and len(self._cached_boundary_tris) >= 3:
            var n_btri = len(self._cached_boundary_tris) // 3
            var nv_cur = len(self.position)
            for ti in range(n_btri):
                var a = self._cached_boundary_tris[ti * 3 + 0]
                var b = self._cached_boundary_tris[ti * 3 + 1]
                var c = self._cached_boundary_tris[ti * 3 + 2]
                if a < 0 or a >= nv_cur or b < 0 or b >= nv_cur or c < 0 or c >= nv_cur:
                    continue
                var wa = self.inv_mass[a]
                var wb = self.inv_mass[b]
                var wc = self.inv_mass[c]
                if (wa + wb + wc) <= Float32(0.0):
                    continue
                for ci in range(len(colliders)):
                    ref col = colliders[ci]
                    var sb_c = col.solver_body
                    var shift_c = bodies.velocity(sb_c) * extrap_t if (sb_c >= 0 and sb_c < bodies.count) else Vec3()
                    var c_start = col.center + shift_c
                    var c_end = col.end + shift_c
                    var pa = self.position[a]
                    var pb = self.position[b]
                    var pc = self.position[c]
                    var q_col = c_start
                    if col.is_capsule:
                        var tri_cent = (pa + pb + pc) * Float32(0.33333334)
                        var ab_c = c_end - c_start
                        var ab_c2 = ab_c.length_squared()
                        if ab_c2 > Float32(1.0e-10):
                            var tc = max(Float32(0.0), min(Float32(1.0), (tri_cent - c_start).dot(ab_c) / ab_c2))
                            q_col = c_start + ab_c * tc
                    var cp_res = _closest_point_on_triangle(q_col, pa, pb, pc)
                    var q_tri = cp_res[0]
                    var bu = cp_res[1]; var bv = cp_res[2]; var bw = cp_res[3]
                    if col.is_capsule:
                        var ab_c = c_end - c_start
                        var ab_c2 = ab_c.length_squared()
                        if ab_c2 > Float32(1.0e-10):
                            var tc2 = max(Float32(0.0), min(Float32(1.0), (q_tri - c_start).dot(ab_c) / ab_c2))
                            q_col = c_start + ab_c * tc2
                            cp_res = _closest_point_on_triangle(q_col, pa, pb, pc)
                            q_tri = cp_res[0]
                            bu = cp_res[1]; bv = cp_res[2]; bw = cp_res[3]
                    var w_eff = bu * bu * wa + bv * bv * wb + bw * bw * wc
                    if w_eff <= Float32(1.0e-10):
                        continue
                    var q_new = q_tri
                    if _collide_particle_with_collider(q_new, Float32(0.01), w_eff, col, bodies, safe_h, extrap_t):
                        var dp = q_new - q_tri
                        var inv_w = Float32(1.0) / w_eff
                        if wa > Float32(0.0):
                            self.position[a] = _safe_vec3(pa + dp * (bu * wa * inv_w), pa)
                        if wb > Float32(0.0):
                            self.position[b] = _safe_vec3(pb + dp * (bv * wb * inv_w), pb)
                        if wc > Float32(0.0):
                            self.position[c] = _safe_vec3(pc + dp * (bw * wc * inv_w), pc)

        for i in range(len(self.position)):
            if self.inv_mass[i] <= Float32(0.0):
                continue
            for ci in range(len(colliders)):
                var p_i = self.position[i]
                if _collide_particle_with_collider(p_i, Float32(0.01), self.inv_mass[i], colliders[ci], bodies, safe_h, extrap_t):
                    self.position[i] = p_i
            if self.position[i].y < self.floor_y:
                self.position[i].y = self.floor_y
                var dx = self.position[i].x - self.previous[i].x
                var dz = self.position[i].z - self.previous[i].z
                var keep_t = max(Float32(0.0), Float32(1.0) - self.friction)
                self.position[i].x = self.previous[i].x + dx * keep_t
                self.position[i].z = self.previous[i].z + dz * keep_t
            self.velocity[i] = _clamp_vel((self.position[i] - self.previous[i]) * (Float32(1.0) / safe_h))
        self.steps_run += 1
        if self._cached_torn_tets != self.torn_tets or self._cached_tet_count != len(self.tets):
            self.ensure_boundary_cache()

    def step(mut self, dt: Float32, substeps: Int = 4, iterations: Int = 3):
        """Standalone convenience stepper when not coupled to `PhysicsWorld`."""
        var n_sub = max(1, min(32, substeps))
        var h = min(dt, Float32(0.1)) / Float32(n_sub)
        var empty_colliders = List[ChainCollider]()
        var empty_bodies = SolverBodies()
        for sub in range(n_sub):
            self.step_substep(h, Float32(sub) * h, empty_colliders, empty_bodies, iterations)

    def _build_boundary_tris_on(self) -> List[Int]:
        """O(N) hash-paired extraction of outward-oriented boundary triangles for all intact tets."""
        var nt = len(self.tets)
        var f_a = List[Int](capacity=nt * 4)
        var f_b = List[Int](capacity=nt * 4)
        var f_c = List[Int](capacity=nt * 4)
        var is_interior = List[Bool](capacity=nt * 4)
        var seen = Dict[UInt64, Int]()

        for ti in range(nt):
            ref t = self.tets[ti]
            if t.broken:
                continue
            var faces = StaticTuple[StaticTuple[Int, 3], 4](
                StaticTuple[Int, 3](t.i0, t.i2, t.i1),
                StaticTuple[Int, 3](t.i0, t.i1, t.i3),
                StaticTuple[Int, 3](t.i1, t.i2, t.i3),
                StaticTuple[Int, 3](t.i2, t.i0, t.i3),
            )
            comptime for fi in range(4):
                var a = faces[fi][0]
                var b = faces[fi][1]
                var c = faces[fi][2]
                var s0 = a; var s1 = b; var s2 = c
                if s0 > s1:
                    var tmp = s0; s0 = s1; s1 = tmp
                if s1 > s2:
                    var tmp = s1; s1 = s2; s2 = tmp
                if s0 > s1:
                    var tmp = s0; s0 = s1; s1 = tmp
                var key = (UInt64(s0) << 42) | (UInt64(s1) << 21) | UInt64(s2)
                var cur_idx = len(f_a)
                f_a.append(a); f_b.append(b); f_c.append(c)
                var prev_idx = seen.get(key, -1)
                if prev_idx >= 0:
                    is_interior[prev_idx] = True
                    is_interior.append(True)
                    seen[key] = -2
                elif prev_idx == -2:
                    is_interior.append(True)
                else:
                    is_interior.append(False)
                    seen[key] = cur_idx

        var out = List[Int](capacity=nt * 3)
        for i in range(len(f_a)):
            if not is_interior[i]:
                out.append(f_a[i])
                out.append(f_b[i])
                out.append(f_c[i])
        return out^

    def ensure_boundary_cache(mut self):
        """Rebuilds cached boundary faces in O(N) only when topology changed (`torn_tets` or tet count)."""
        if self._cached_torn_tets == self.torn_tets and self._cached_tet_count == len(self.tets):
            return
        self._cached_boundary_tris = self._build_boundary_tris_on()
        self._cached_torn_tets = self.torn_tets
        self._cached_tet_count = len(self.tets)

    def to_native_mesh(self, name: String = "tet_softbody") -> NativeMesh:
        """Extracts outward-oriented boundary triangles of all intact tetrahedra into a
        render-ready `NativeMesh` with smooth vertex normals in O(N) using cached boundary hashes."""
        var mesh = NativeMesh()
        mesh.name = name
        var nv = len(self.position)
        if nv == 0 or len(self.tets) == 0:
            return mesh^

        var use_cache = (self._cached_torn_tets == self.torn_tets and self._cached_tet_count == len(self.tets))
        var fallback_tris = List[Int]()
        if not use_cache:
            fallback_tris = self._build_boundary_tris_on()

        var accum_n = List[Vec3](length=nv, fill=Vec3())
        var tri_count = (len(self._cached_boundary_tris) if use_cache else len(fallback_tris)) // 3
        for ti in range(tri_count):
            var a = self._cached_boundary_tris[ti * 3] if use_cache else fallback_tris[ti * 3]
            var b = self._cached_boundary_tris[ti * 3 + 1] if use_cache else fallback_tris[ti * 3 + 1]
            var c = self._cached_boundary_tris[ti * 3 + 2] if use_cache else fallback_tris[ti * 3 + 2]
            mesh.indices.append(a)
            mesh.indices.append(b)
            mesh.indices.append(c)
            var fnrm = (self.position[b] - self.position[a]).cross(self.position[c] - self.position[a])
            accum_n[a] = accum_n[a] + fnrm
            accum_n[b] = accum_n[b] + fnrm
            accum_n[c] = accum_n[c] + fnrm

        for i in range(nv):
            var p = self.position[i]
            mesh.positions.append(p.x)
            mesh.positions.append(p.y)
            mesh.positions.append(p.z)
            var n = accum_n[i]
            var nl2 = n.length_squared()
            var nn = n * (Float32(1.0) / sqrt(nl2)) if nl2 > Float32(1.0e-10) else Vec3(0.0, 1.0, 0.0)
            mesh.normals.append(nn.x)
            mesh.normals.append(nn.y)
            mesh.normals.append(nn.z)
            mesh.texcoords.append(p.x)
            mesh.texcoords.append(p.z)
        mesh.ensure_bounds()
        return mesh^

    def serialize(self, mut w: BlobWriter):
        w.begin(XPBD_TEAR_TET_TAG, XPBD_TEAR_BLOB_VERSION)
        w.f32(self.gravity)
        w.f32(self.damping)
        w.f32(self.floor_y)
        w.f32(self.friction)
        w.f32(self.plastic_yield)
        w.f32(self.plastic_creep)
        w.boolean(self.enable_vertex_split)
        w.integer(self.torn_tets)
        w.integer(self.split_vertices)
        w.integer(self.steps_run)
        w.boolean(self.active)
        w.integer(len(self.position))
        for i in range(len(self.position)):
            w.vec3(self.position[i])
            w.vec3(self.velocity[i])
            w.f32(self.inv_mass[i])
        w.integer(len(self.tets))
        for ti in range(len(self.tets)):
            ref t = self.tets[ti]
            w.integer(t.i0); w.integer(t.i1); w.integer(t.i2); w.integer(t.i3)
            for k in range(9):
                w.f32(t.dm_inv[k])
            w.f32(t.rest_volume); w.f32(t.mu); w.f32(t.lam_lame)
            w.f32(t.tear_strain); w.f32(t.lam_dev); w.f32(t.lam_hyd); w.boolean(t.broken)
        w.integer(len(self.attachments))
        for ai in range(len(self.attachments)):
            self.attachments[ai].serialize(w)
        w.end()

    @staticmethod
    def deserialize(mut r: BlobReader) raises -> TetMesh:
        _ = r.enter(XPBD_TEAR_TET_TAG, XPBD_TEAR_BLOB_VERSION)
        var tm = TetMesh()
        tm.gravity = r.f32()
        tm.damping = r.f32()
        tm.floor_y = r.f32()
        tm.friction = r.f32()
        tm.plastic_yield = r.f32()
        tm.plastic_creep = r.f32()
        tm.enable_vertex_split = r.boolean()
        tm.torn_tets = r.integer()
        tm.split_vertices = r.integer()
        tm.steps_run = r.integer()
        tm.active = r.boolean()
        var nv = r.integer()
        if r.failed or nv < 0 or nv > 65536:
            raise Error("TetMesh.deserialize: invalid vertex count")
        for _ in range(nv):
            var p = r.vec3(); var v = r.vec3(); var im = r.f32()
            tm.position.append(p); tm.previous.append(p); tm.velocity.append(v); tm.inv_mass.append(im)
        var nt = r.integer()
        if r.failed or nt < 0 or nt > 262144:
            raise Error("TetMesh.deserialize: invalid tet count")
        for _ in range(nt):
            var i0 = r.integer(); var i1 = r.integer(); var i2 = r.integer(); var i3 = r.integer()
            var dm = StaticTuple[Float32, 9](fill=Float32(0.0))
            for k in range(9):
                dm[k] = r.f32()
            var rv = r.f32(); var mu = r.f32(); var lam_l = r.f32()
            var ts = r.f32(); var ld = r.f32(); var lh = r.f32(); var brk = r.boolean()
            tm.tets.append(TetElement(i0, i1, i2, i3, dm, rv, mu, lam_l, ts, ld, lh, brk))
        var na = r.integer()
        if r.failed or na < 0 or na > 65536:
            raise Error("TetMesh.deserialize: invalid attachment count")
        for _ in range(na):
            var ra = RigidAttachment(0, -1, Vec3())
            ra.deserialize(r)
            tm.attachments.append(ra)
        r.leave()
        return tm^
