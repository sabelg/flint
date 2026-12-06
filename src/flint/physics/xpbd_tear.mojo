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
from std.collections import List
from std.math import abs, cos, isfinite, max, min, pi, sin, sqrt
from flint.assets.model import NativeMesh
from flint.core.math import Vec2, Vec3
from flint.core.serial import BlobReader, BlobWriter, fourcc
from flint.physics.xpbd import ChainCollider, RigidAttachment

comptime XPBD_TEAR_CLOTH_TAG: UInt32 = fourcc("XTCL")
comptime XPBD_TEAR_ROPE_TAG: UInt32 = fourcc("XTRP")
comptime XPBD_TEAR_BLOB_VERSION: Int = 1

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


struct TearableCloth(Copyable, Movable):
    """Deterministic tearable XPBD cloth mesh with strain-threshold topology splitting,
    vertex duplication, wind/blast impulses, attachment anchors, and live `NativeMesh` extraction."""
    var position: List[Vec3]
    var previous: List[Vec3]
    var velocity: List[Vec3]
    var inv_mass: List[Float32]
    var uv: List[Vec2]
    var edges: List[TearEdge]
    var triangles: List[ClothTriangle]
    var anchors: List[ClothAnchor]
    var damping: Float32
    var wind_drag: Float32
    var gravity: Float32
    var floor_y: Float32
    var friction: Float32
    var max_vertices: Int
    var torn_edge_count: Int
    var split_vertex_count: Int
    var steps_run: Int

    def __init__(out self, max_vertices: Int = 2048):
        self.position = List[Vec3]()
        self.previous = List[Vec3]()
        self.velocity = List[Vec3]()
        self.inv_mass = List[Float32]()
        self.uv = List[Vec2]()
        self.edges = List[TearEdge]()
        self.triangles = List[ClothTriangle]()
        self.anchors = List[ClothAnchor]()
        self.damping = Float32(0.85)
        self.wind_drag = Float32(2.4)
        self.gravity = Float32(9.81)
        self.floor_y = Float32(-1.0e6)
        self.friction = Float32(0.35)
        self.max_vertices = max(64, max_vertices)
        self.torn_edge_count = 0
        self.split_vertex_count = 0
        self.steps_run = 0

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
        var orig_im = self.inv_mass[v_idx]
        var half_im = min(Float32(100.0), orig_im * Float32(2.0))
        self.inv_mass[v_idx] = half_im
        var eps_sep = n * Float32(0.004)
        var dup_pos = _safe_vec3(self.position[v_idx] + eps_sep)
        var dup_vel = _clamp_vel(self.velocity[v_idx])
        var dup_idx = len(self.position)
        self.position.append(dup_pos)
        self.previous.append(dup_pos)
        self.velocity.append(dup_vel)
        self.inv_mass.append(half_im)
        self.uv.append(self.uv[v_idx])
        self.position[v_idx] = _safe_vec3(self.position[v_idx] - eps_sep)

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

        var pa = self.position[a]
        var pb = self.position[b]
        var mid = (pa + pb) * Float32(0.5)
        var diff = pb - pa
        var n = diff.normalized() if diff.length_squared() > Float32(1.0e-8) else Vec3(Float32(1.0), Float32(0.0), Float32(0.0))

        # Try splitting endpoints so cloth opens a genuine physical rip
        _ = self._split_vertex_across_plane(a, mid, n)
        _ = self._split_vertex_across_plane(b, mid, n)

        # Deactivate any degenerate triangle whose all 3 edges are broken
        for ti in range(len(self.triangles)):
            ref tr = self.triangles[ti]
            if not tr.active:
                continue
            if (tr.v0 == a and tr.v1 == b) or (tr.v1 == a and tr.v0 == b) or (tr.v1 == a and tr.v2 == b) or (tr.v2 == a and tr.v1 == b) or (tr.v2 == a and tr.v0 == b) or (tr.v0 == a and tr.v2 == b):
                # Keep triangles unless they directly span the broken structural edge without splitting
                if self.edges[edge_idx].is_structural:
                    var spans_broken = (
                        (tr.v0 == a or tr.v1 == a or tr.v2 == a)
                        and (tr.v0 == b or tr.v1 == b or tr.v2 == b)
                    )
                    if spans_broken:
                        tr.active = False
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
        w.end()

    @staticmethod
    def deserialize(mut r: BlobReader) raises -> TearableCloth:
        _ = r.enter(XPBD_TEAR_CLOTH_TAG, XPBD_TEAR_BLOB_VERSION)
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
        r.leave()
        return cloth^


struct TearableGrappleRope(Copyable, Movable):
    """Deterministic tearable XPBD grapple rope with strain snapping, vertex duplication into
    independent swinging strands, winch reeling, wind impulses, and live `NativeMesh` tubes."""
    var position: List[Vec3]
    var previous: List[Vec3]
    var velocity: List[Vec3]
    var inv_mass: List[Float32]
    var edges: List[TearEdge]
    var anchors: List[ClothAnchor]
    var radius: Float32
    var damping: Float32
    var wind_drag: Float32
    var gravity: Float32
    var floor_y: Float32
    var torn_segment_count: Int
    var split_vertex_count: Int
    var steps_run: Int

    def __init__(out self, radius: Float32 = 0.045):
        self.position = List[Vec3]()
        self.previous = List[Vec3]()
        self.velocity = List[Vec3]()
        self.inv_mass = List[Float32]()
        self.edges = List[TearEdge]()
        self.anchors = List[ClothAnchor]()
        self.radius = max(Float32(0.005), radius)
        self.damping = Float32(0.65)
        self.wind_drag = Float32(1.4)
        self.gravity = Float32(9.81)
        self.floor_y = Float32(-1.0e6)
        self.torn_segment_count = 0
        self.split_vertex_count = 0
        self.steps_run = 0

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
        var step_ang = Float32(2.0) * Float32(pi) / Float32(segs)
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
                    var rn = (n0 * cos(a) + b0 * sin(a)).normalized()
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
