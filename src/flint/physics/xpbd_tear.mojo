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
from flint.core.detmath import PI, det_acos, det_cos, det_sin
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
comptime XPBD_TEAR_BLOB_VERSION: Int = 2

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
        var orig_pos = self.position[v_idx]
        var orig_im = self.inv_mass[v_idx]
        var half_im = min(Float32(100.0), orig_im * Float32(2.0))
        self.inv_mass[v_idx] = half_im
        var eps_sep = n * Float32(0.004)
        var dup_pos = _safe_vec3(orig_pos + eps_sep)
        var dup_vel = _clamp_vel(self.velocity[v_idx])
        var dup_idx = len(self.position)
        self.position.append(dup_pos)
        self.previous.append(dup_pos)
        self.velocity.append(dup_vel)
        self.inv_mass.append(half_im)
        self.uv.append(self.uv[v_idx])
        self.position[v_idx] = _safe_vec3(orig_pos - eps_sep)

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
        """Builds dihedral bending constraints across every pair of active triangles sharing an edge."""
        self.bends.clear()
        var comp = compliance if compliance >= Float32(0.0) else self.bend_compliance
        var nt = len(self.triangles)
        for i in range(nt):
            if not self.triangles[i].active:
                continue
            var ta = StaticTuple[Int, 3](self.triangles[i].v0, self.triangles[i].v1, self.triangles[i].v2)
            for j in range(i + 1, nt):
                if not self.triangles[j].active:
                    continue
                var tb = StaticTuple[Int, 3](self.triangles[j].v0, self.triangles[j].v1, self.triangles[j].v2)
                var shared_a = -1
                var shared_b = -1
                var opp_a = -1
                var opp_b = -1
                for a_k in range(3):
                    var va = ta[a_k]
                    var in_b = (va == tb[0] or va == tb[1] or va == tb[2])
                    if in_b:
                        if shared_a < 0:
                            shared_a = va
                        elif shared_b < 0:
                            shared_b = va
                    else:
                        opp_a = va
                if shared_a >= 0 and shared_b >= 0 and opp_a >= 0:
                    for b_k in range(3):
                        var vb = tb[b_k]
                        if vb != shared_a and vb != shared_b:
                            opp_b = vb
                            break
                    if opp_b >= 0:
                        var p0 = self.position[shared_a]
                        var p1 = self.position[shared_b]
                        var p2 = self.position[opp_a]
                        var p3 = self.position[opp_b]
                        var n1 = (p1 - p0).cross(p2 - p0)
                        var n2 = (p0 - p1).cross(p3 - p1)
                        var l1 = n1.length()
                        var l2 = n2.length()
                        var rest_ang = Float32(0.0)
                        if l1 > Float32(1.0e-6) and l2 > Float32(1.0e-6):
                            var d_cos = max(Float32(-1.0), min(Float32(1.0), (n1 * (Float32(1.0) / l1)).dot(n2 * (Float32(1.0) / l2))))
                            rest_ang = det_acos(d_cos)
                        var rdist = (p3 - p2).length()
                        self.bends.append(
                            ClothBendConstraint(shared_a, shared_b, opp_a, opp_b, rdist, rest_ang, comp, Float32(0.0), True)
                        )

    def _project_bending(mut self, inv_h2: Float32):
        """Projects XPBD dihedral/isometric bending constraints between adjacent cloth triangles."""
        for bi in range(len(self.bends)):
            if not self.bends[bi].active:
                continue
            var oa = self.bends[bi].opp_a
            var ob = self.bends[bi].opp_b
            if oa < 0 or oa >= len(self.position) or ob < 0 or ob >= len(self.position):
                continue
            var wa = self.inv_mass[oa]
            var wb = self.inv_mass[ob]
            var w_sum = wa + wb
            if w_sum <= Float32(0.0):
                continue
            var d = self.position[ob] - self.position[oa]
            var dist = d.length()
            if dist <= Float32(1.0e-6):
                continue
            var err = dist - self.bends[bi].rest_dist
            var alpha = self.bends[bi].compliance * inv_h2
            var dl = (-err - alpha * self.bends[bi].lam) / max(_MIN_DENOM, w_sum + alpha)
            self.bends[bi].lam += dl
            var n = d * (Float32(1.0) / dist)
            if wa > Float32(0.0):
                self.position[oa] = self.position[oa] - n * (wa * dl)
            if wb > Float32(0.0):
                self.position[ob] = self.position[ob] + n * (wb * dl)

    def _resolve_self_collision(mut self) -> Int:
        """Spatial-hash particle-particle self-collision separation for non-adjacent cloth vertices."""
        var n = len(self.position)
        var r = max(Float32(1.0e-3), self.self_collision_radius)
        var min_d = Float32(2.0) * r
        var min_d2 = min_d * min_d
        if n < 2:
            return 0
        var cell_size = max(Float32(0.02), min_d * Float32(1.5))
        var inv_cs = Float32(1.0) / cell_size
        comptime _HASH_BUCKETS: Int = 256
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
            var h = ((cxs[i] * 73856093) ^ (cys[i] * 19349663) ^ (czs[i] * 83492791)) & (_HASH_BUCKETS - 1)
            var j = heads[h]
            while j >= 0:
                if j > i:
                    var wj = self.inv_mass[j]
                    var wsum = wi + wj
                    if wsum > Float32(0.0):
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
                if self.edges[ei].max_stretch_ratio > Float32(1.0) and dist > rest * self.edges[ei].max_stretch_ratio:
                    if self.tear_edge(ei):
                        torn_now += 1
                    continue
                var c_val = dist - rest
                var alpha = self.edges[ei].compliance * inv_h2
                var dl = (-c_val - alpha * self.edges[ei].lam) / max(_MIN_DENOM, w_sum + alpha)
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

        if self.enable_self_collision:
            _ = self._resolve_self_collision()

        for i in range(len(self.position)):
            if self.inv_mass[i] <= Float32(0.0):
                continue
            for ci in range(len(colliders)):
                var p_i = self.position[i]
                if _collide_particle_with_collider(p_i, Float32(0.01), self.inv_mass[i], colliders[ci], bodies, safe_h, extrap_t):
                    self.position[i] = p_i
            if self.position[i].y < self.floor_y:
                self.position[i].y = self.floor_y
            self.velocity[i] = _clamp_vel((self.position[i] - self.previous[i]) * (Float32(1.0) / safe_h))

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
            var dup_pos = _safe_vec3(self.position[split_target] + dir * Float32(0.01))
            self.position.append(dup_pos)
            self.previous.append(dup_pos)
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
                if self.position[i].y < self.floor_y:
                    self.position[i].y = self.floor_y
                self.velocity[i] = _clamp_vel((self.position[i] - self.previous[i]) * inv_h)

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
                if dist <= Float32(1.0e-6):
                    continue
                if self.edges[ei].max_stretch_ratio > Float32(1.0) and dist > self.edges[ei].rest * self.edges[ei].max_stretch_ratio:
                    if self.sever_segment(ei):
                        snapped += 1
                    continue
                var err = dist - self.edges[ei].rest
                var alpha = self.edges[ei].compliance * inv_h2
                var dl = (-err - alpha * self.edges[ei].lam) / max(_MIN_DENOM, wsum + alpha)
                self.edges[ei].lam += dl
                var n = d * (Float32(1.0) / dist)
                if wa > Float32(0.0):
                    self.position[a] = self.position[a] - n * (wa * dl)
                if wb > Float32(0.0):
                    self.position[b] = self.position[b] + n * (wb * dl)
            for ri in range(len(attachments)):
                _project_rigid_attachment(
                    self.position, self.inv_mass, attachments[ri], bodies, safe_h, extrap_t
                )
        for i in range(len(self.position)):
            if self.inv_mass[i] <= Float32(0.0):
                continue
            for ci in range(len(colliders)):
                var p_i = self.position[i]
                if _collide_particle_with_collider(p_i, self.radius, self.inv_mass[i], colliders[ci], bodies, safe_h, extrap_t):
                    self.position[i] = p_i
            if self.position[i].y < self.floor_y:
                self.position[i].y = self.floor_y
            self.velocity[i] = _clamp_vel((self.position[i] - self.previous[i]) * (Float32(1.0) / safe_h))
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
        w.end()

    @staticmethod
    def deserialize(mut r: BlobReader) raises -> TearableGrappleRope:
        _ = r.enter(XPBD_TEAR_ROPE_TAG, XPBD_TEAR_BLOB_VERSION)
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
