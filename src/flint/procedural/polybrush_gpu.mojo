"""Flint Polybrush — Pure-Mojo 1.3 + MAX 26.8 GPU Mesh Sculpting, Painting & Scattering Engine.

Clean-room Pure-Mojo 1.3 + MAX 26.8 GPU implementation of all 5 Unity Polybrush workflows:
  1. Sculpt (`SCULPT_PUSH_PULL`, `SCULPT_FLATTEN`, `SCULPT_INFLATE`, `SCULPT_PINCH`, `SCULPT_NOISE`)
     with custom falloff curves (`SMOOTH`, `LINEAR`, `SHARP`, `FLAT`), pinned-boundary locks,
     and X/Y/Z multi-axis symmetry mirroring on GPU (`_gpu_polybrush_sculpt_kernel`).
  2. Volume-Preserving Taubin Smooth (`lambda = +0.5`, `mu = -0.53`) via CSR 1-ring adjacency
     on GPU (`_gpu_polybrush_taubin_kernel`) preventing Laplacian shrinkage.
  3. Vertex Color Painting (RGBA brush + channel mask + flood fill) on GPU.
  4. 4-Channel Normalized Texture Splat Painting (`R+G+B+A == 1.0` strictly enforced on GPU)
     + physical 4-layer HeightLerp PBR material evaluator (`eval_heightlerp_4ch`).
  5. Surface Raycast (Möller-Trumbore) + Brush-Radius Poisson-Disk Prefab Scattering with
     slope filtering, symmetry mirroring, brush erase, and automatic surface re-snapping
     (`resnap_scatter_to_mesh`) after subsequent sculpt/smooth strokes.
  6. Full multi-level Stroke Undo/Redo Stack + Wavefront `.obj` & Binary glTF 2.0 `.glb` export.
"""

from std.collections import List
from std.math import abs, cos, max, min, sin, sqrt
from std.memory import bitcast
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from flint.core.math import Vec2, Vec3
from flint.platform.max_context import try_create_max_context


@fieldwise_init
struct Vec4(Copyable, ImplicitlyCopyable, Movable):
    var x: Float32
    var y: Float32
    var z: Float32
    var w: Float32

# ============================================================================
# Constants & GPU Pointer Aliases
# ============================================================================

comptime FP32 = Pointer[Float32, MutAnyOrigin]
comptime IP32 = Pointer[Int32, MutAnyOrigin]
comptime PB_PI: Float32 = 3.141592653589793
comptime PB_GPU_BLK: Int = 256

# Brush Modes
comptime POLY_MODE_SCULPT: Int32 = 0
comptime POLY_MODE_SMOOTH: Int32 = 1
comptime POLY_MODE_COLOR: Int32 = 2
comptime POLY_MODE_TEXTURE: Int32 = 3
comptime POLY_MODE_SCATTER: Int32 = 4

# Sculpt Sub-Operations
comptime SCULPT_PUSH_PULL: Int32 = 0
comptime SCULPT_FLATTEN: Int32 = 1
comptime SCULPT_INFLATE: Int32 = 2
comptime SCULPT_PINCH: Int32 = 3
comptime SCULPT_NOISE: Int32 = 4

# Falloff Curves
comptime FALLOFF_SMOOTH: Int32 = 0
comptime FALLOFF_LINEAR: Int32 = 1
comptime FALLOFF_SHARP: Int32 = 2
comptime FALLOFF_FLAT: Int32 = 3

# Symmetry Mirror Bitmask
comptime MIRROR_NONE: Int32 = 0
comptime MIRROR_X: Int32 = 1
comptime MIRROR_Y: Int32 = 2
comptime MIRROR_Z: Int32 = 4


@always_inline
def _f32_dptr(buf: DeviceBuffer[DType.float32]) -> FP32:
    return FP32(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _f32_hptr(buf: HostBuffer[DType.float32]) -> FP32:
    return FP32(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _i32_dptr(buf: DeviceBuffer[DType.int32]) -> IP32:
    return IP32(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _i32_hptr(buf: HostBuffer[DType.int32]) -> IP32:
    return IP32(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _eval_falloff(dist: Float32, radius: Float32, curve: Int32) -> Float32:
    if radius <= Float32(1.0e-7) or dist >= radius:
        return Float32(0.0)
    var t = Float32(1.0) - dist / radius
    if curve == FALLOFF_LINEAR:
        return t
    if curve == FALLOFF_SHARP:
        var t2 = t * t
        return t2 * t2
    if curve == FALLOFF_FLAT:
        return Float32(1.0) if t > Float32(0.25) else t * Float32(4.0)
    # Smooth cubic Hermite (default)
    return t * t * (Float32(3.0) - Float32(2.0) * t)


@always_inline
def _hash_signed(seed: Int32) -> Float32:
    var x = UInt32(seed) * UInt32(747796405) + UInt32(2891336453)
    x = ((x >> ((x >> UInt32(28)) + UInt32(4))) ^ x) * UInt32(277803737)
    x = (x >> UInt32(22)) ^ x
    return (Float32(x & UInt32(0xFFFF)) / Float32(32767.5)) - Float32(1.0)


@always_inline
def _hash01(seed: Int32) -> Float32:
    var x = UInt32(seed) * UInt32(747796405) + UInt32(2891336453)
    x = ((x >> ((x >> UInt32(28)) + UInt32(4))) ^ x) * UInt32(277803737)
    x = (x >> UInt32(22)) ^ x
    return Float32(x & UInt32(0xFFFF)) / Float32(65535.0)


# ============================================================================
# Core Data Structures
# ============================================================================


@fieldwise_init
struct PolybrushSettings(Copyable, Movable):
    var mode: Int32
    var sculpt_op: Int32
    var falloff_curve: Int32
    var radius: Float32
    var strength: Float32
    var mirror_mask: Int32
    var target_color: Vec4
    var color_channel_mask: Int32  # bit 0..3 = RGBA
    var splat_channel: Int32       # 0..3
    var taubin_iters: Int32
    var taubin_lambda: Float32
    var taubin_mu: Float32
    var scatter_prefab_id: Int32
    var scatter_min_spacing: Float32
    var scatter_max_slope_deg: Float32
    var scatter_count_per_stroke: Int32
    var scatter_scale_min: Float32
    var scatter_scale_max: Float32
    var seed: Int32

    @staticmethod
    def defaults() -> Self:
        return Self(
            POLY_MODE_SCULPT,
            SCULPT_PUSH_PULL,
            FALLOFF_SMOOTH,
            Float32(1.2),
            Float32(0.35),
            MIRROR_NONE,
            Vec4(Float32(0.90), Float32(0.25), Float32(0.18), Float32(1.0)),
            Int32(0xF),
            Int32(1),
            Int32(4),
            Float32(0.50),
            Float32(-0.53),
            Int32(0),
            Float32(0.25),
            Float32(45.0),
            Int32(12),
            Float32(0.80),
            Float32(1.30),
            Int32(1337),
        )


@fieldwise_init
struct PolybrushHit(Copyable, Movable):
    var hit: Bool
    var t: Float32
    var tri_idx: Int
    var pos: Vec3
    var normal: Vec3
    var bary_u: Float32
    var bary_v: Float32

    @staticmethod
    def miss() -> Self:
        return Self(False, Float32(1.0e30), -1, Vec3(), Vec3(0.0, 1.0, 0.0), Float32(0.0), Float32(0.0))


@fieldwise_init
struct PolybrushInstance(Copyable, ImplicitlyCopyable, Movable):
    var prefab_id: Int32
    var tri_idx: Int
    var bary_u: Float32
    var bary_v: Float32
    var pos: Vec3
    var normal: Vec3
    var rot_y: Float32
    var scale: Float32


@fieldwise_init
struct PolybrushStrokeReport(Copyable, Movable):
    var used_gpu: Bool
    var symmetry_passes: Int
    var verts_modified: Int
    var instances_added: Int
    var instances_removed: Int
    var max_displacement: Float32
    var ok: Bool


struct PolybrushSnapshot(Copyable, Movable):
    var pos: List[Vec3]
    var color: List[Vec4]
    var splat: List[Vec4]
    var instances: List[PolybrushInstance]

    def __init__(
        out self,
        pos: List[Vec3],
        color: List[Vec4],
        splat: List[Vec4],
        instances: List[PolybrushInstance],
    ):
        self.pos = pos.copy()
        self.color = color.copy()
        self.splat = splat.copy()
        self.instances = instances.copy()

    def __init__(out self, *, copy: Self):
        self.pos = copy.pos.copy()
        self.color = copy.color.copy()
        self.splat = copy.splat.copy()
        self.instances = copy.instances.copy()


@fieldwise_init
struct PbrSplatLayer(Copyable, Movable):
    var name: String
    var albedo: Vec3
    var roughness: Float32
    var metallic: Float32
    var height_bias: Float32


@fieldwise_init
struct HeightLerpResult(Copyable, Movable):
    var albedo: Vec3
    var roughness: Float32
    var metallic: Float32
    var dominant_layer: Int


struct PolybrushMesh(Copyable, Movable):
    var pos: List[Vec3]
    var nrm: List[Vec3]
    var uv: List[Vec2]
    var color: List[Vec4]
    var splat: List[Vec4]
    var pinned: List[Int32]
    var indices: List[Int32]

    # CSR 1-ring vertex adjacency for fast GPU/CPU Taubin smoothing
    var adj_offsets: List[Int32]
    var adj_neighbors: List[Int32]

    # Surface-scattered prefab instances
    var instances: List[PolybrushInstance]

    # Multi-level undo/redo stroke history
    var undo_stack: List[PolybrushSnapshot]
    var redo_stack: List[PolybrushSnapshot]

    def __init__(out self):
        self.pos = List[Vec3]()
        self.nrm = List[Vec3]()
        self.uv = List[Vec2]()
        self.color = List[Vec4]()
        self.splat = List[Vec4]()
        self.pinned = List[Int32]()
        self.indices = List[Int32]()
        self.adj_offsets = List[Int32]()
        self.adj_neighbors = List[Int32]()
        self.instances = List[PolybrushInstance]()
        self.undo_stack = List[PolybrushSnapshot]()
        self.redo_stack = List[PolybrushSnapshot]()

    def __init__(out self, *, copy: Self):
        self.pos = copy.pos.copy()
        self.nrm = copy.nrm.copy()
        self.uv = copy.uv.copy()
        self.color = copy.color.copy()
        self.splat = copy.splat.copy()
        self.pinned = copy.pinned.copy()
        self.indices = copy.indices.copy()
        self.adj_offsets = copy.adj_offsets.copy()
        self.adj_neighbors = copy.adj_neighbors.copy()
        self.instances = copy.instances.copy()
        self.undo_stack = copy.undo_stack.copy()
        self.redo_stack = copy.redo_stack.copy()

    def build_adjacency(mut self):
        """Build deduplicated CSR 1-ring vertex adjacency in O(V + F)."""
        var nv = len(self.pos)
        var nbrs = List[List[Int32]]()
        for _ in range(nv):
            nbrs.append(List[Int32]())

        var nt = len(self.indices) // 3
        for t in range(nt):
            var i0 = Int(self.indices[t * 3 + 0])
            var i1 = Int(self.indices[t * 3 + 1])
            var i2 = Int(self.indices[t * 3 + 2])
            _add_unique_nbr(nbrs[i0], Int32(i1))
            _add_unique_nbr(nbrs[i0], Int32(i2))
            _add_unique_nbr(nbrs[i1], Int32(i0))
            _add_unique_nbr(nbrs[i1], Int32(i2))
            _add_unique_nbr(nbrs[i2], Int32(i0))
            _add_unique_nbr(nbrs[i2], Int32(i1))

        self.adj_offsets = List[Int32](length=nv + 1, fill=Int32(0))
        self.adj_neighbors = List[Int32]()
        var cursor: Int32 = 0
        for v in range(nv):
            self.adj_offsets[v] = cursor
            for k in range(len(nbrs[v])):
                self.adj_neighbors.append(nbrs[v][k])
                cursor += 1
        self.adj_offsets[nv] = cursor

    def recompute_normals(mut self):
        """Exact area-weighted smooth vertex normal recomputation."""
        var nv = len(self.pos)
        var acc = List[Vec3](length=nv, fill=Vec3(0.0, 0.0, 0.0))
        var nt = len(self.indices) // 3
        for t in range(nt):
            var i0 = Int(self.indices[t * 3 + 0])
            var i1 = Int(self.indices[t * 3 + 1])
            var i2 = Int(self.indices[t * 3 + 2])
            var a = self.pos[i0]
            var b = self.pos[i1]
            var c = self.pos[i2]
            var e1 = Vec3(b.x - a.x, b.y - a.y, b.z - a.z)
            var e2 = Vec3(c.x - a.x, c.y - a.y, c.z - a.z)
            var fnrm = Vec3(
                e1.y * e2.z - e1.z * e2.y,
                e1.z * e2.x - e1.x * e2.z,
                e1.x * e2.y - e1.y * e2.x,
            )
            acc[i0] = Vec3(acc[i0].x + fnrm.x, acc[i0].y + fnrm.y, acc[i0].z + fnrm.z)
            acc[i1] = Vec3(acc[i1].x + fnrm.x, acc[i1].y + fnrm.y, acc[i1].z + fnrm.z)
            acc[i2] = Vec3(acc[i2].x + fnrm.x, acc[i2].y + fnrm.y, acc[i2].z + fnrm.z)

        self.nrm = List[Vec3](length=nv, fill=Vec3(0.0, 1.0, 0.0))
        for v in range(nv):
            var n = acc[v]
            var l = sqrt(n.x * n.x + n.y * n.y + n.z * n.z)
            if l > Float32(1.0e-8):
                self.nrm[v] = Vec3(n.x / l, n.y / l, n.z / l)

    def push_undo(mut self):
        """Record a snapshot before a brush stroke and clear redo history."""
        self.undo_stack.append(PolybrushSnapshot(self.pos, self.color, self.splat, self.instances))
        self.redo_stack.clear()

    def undo(mut self) -> Bool:
        if len(self.undo_stack) == 0:
            return False
        self.redo_stack.append(PolybrushSnapshot(self.pos, self.color, self.splat, self.instances))
        var snap = self.undo_stack.pop()
        self.pos = snap.pos.copy()
        self.color = snap.color.copy()
        self.splat = snap.splat.copy()
        self.instances = snap.instances.copy()
        self.recompute_normals()
        return True

    def redo(mut self) -> Bool:
        if len(self.redo_stack) == 0:
            return False
        self.undo_stack.append(PolybrushSnapshot(self.pos, self.color, self.splat, self.instances))
        var snap = self.redo_stack.pop()
        self.pos = snap.pos.copy()
        self.color = snap.color.copy()
        self.splat = snap.splat.copy()
        self.instances = snap.instances.copy()
        self.recompute_normals()
        return True

    def resnap_scatter_to_mesh(mut self):
        """Re-project every scattered instance onto its deformed parent triangle & normal."""
        var nt = len(self.indices) // 3
        for k in range(len(self.instances)):
            var ti = self.instances[k].tri_idx
            if ti < 0 or ti >= nt:
                continue
            var i0 = Int(self.indices[ti * 3 + 0])
            var i1 = Int(self.indices[ti * 3 + 1])
            var i2 = Int(self.indices[ti * 3 + 2])
            var a = self.pos[i0]
            var b = self.pos[i1]
            var c = self.pos[i2]
            var u = self.instances[k].bary_u
            var v = self.instances[k].bary_v
            var w = Float32(1.0) - u - v
            self.instances[k].pos = Vec3(
                w * a.x + u * b.x + v * c.x,
                w * a.y + u * b.y + v * c.y,
                w * a.z + u * b.z + v * c.z,
            )
            var e1 = Vec3(b.x - a.x, b.y - a.y, b.z - a.z)
            var e2 = Vec3(c.x - a.x, c.y - a.y, c.z - a.z)
            var nx = e1.y * e2.z - e1.z * e2.y
            var ny = e1.z * e2.x - e1.x * e2.z
            var nz = e1.x * e2.y - e1.y * e2.x
            var nl = sqrt(nx * nx + ny * ny + nz * nz)
            if nl > Float32(1.0e-8):
                self.instances[k].normal = Vec3(nx / nl, ny / nl, nz / nl)


def _add_unique_nbr(mut row: List[Int32], idx: Int32):
    for i in range(len(row)):
        if row[i] == idx:
            return
    row.append(idx)


# ============================================================================
# Built-In Sculptable Mesh Generators (Terrain Grid & Sculpt Sphere)
# ============================================================================


def make_polybrush_terrain(
    grid_n: Int = 64,
    span_m: Float32 = Float32(10.0),
    pin_border: Bool = True,
) -> PolybrushMesh:
    """Create a high-resolution `grid_n x grid_n` XZ terrain mesh ready for Polybrush."""
    var m = PolybrushMesh()
    var n = max(4, grid_n)
    var half = span_m * Float32(0.5)
    var inv = Float32(1.0) / Float32(n - 1)
    for iz in range(n):
        var v = Float32(iz) * inv
        var z = -half + v * span_m
        for ix in range(n):
            var u = Float32(ix) * inv
            var x = -half + u * span_m
            m.pos.append(Vec3(x, Float32(0.0), z))
            m.nrm.append(Vec3(Float32(0.0), Float32(1.0), Float32(0.0)))
            m.uv.append(Vec2(u, v))
            m.color.append(Vec4(Float32(0.72), Float32(0.76), Float32(0.80), Float32(1.0)))
            m.splat.append(Vec4(Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0)))
            var is_b = pin_border and (ix == 0 or ix == n - 1 or iz == 0 or iz == n - 1)
            m.pinned.append(Int32(1) if is_b else Int32(0))

    for iz in range(n - 1):
        for ix in range(n - 1):
            var i00 = Int32(iz * n + ix)
            var i10 = Int32(iz * n + ix + 1)
            var i01 = Int32((iz + 1) * n + ix)
            var i11 = Int32((iz + 1) * n + ix + 1)
            # CCW looking from +Y -> outward +Y normal
            m.indices.append(i00)
            m.indices.append(i01)
            m.indices.append(i11)
            m.indices.append(i00)
            m.indices.append(i11)
            m.indices.append(i10)

    m.build_adjacency()
    m.recompute_normals()
    return m^


def make_polybrush_sphere(
    seg_u: Int = 48,
    seg_v: Int = 32,
    radius: Float32 = Float32(2.0),
) -> PolybrushMesh:
    """Create a closed watertight UV-sphere mesh for 3D clay sculpting & vertex painting."""
    var m = PolybrushMesh()
    var nu = max(8, seg_u)
    var nv = max(6, seg_v)

    # Top pole (idx 0)
    m.pos.append(Vec3(Float32(0.0), radius, Float32(0.0)))
    m.nrm.append(Vec3(Float32(0.0), Float32(1.0), Float32(0.0)))
    m.uv.append(Vec2(Float32(0.5), Float32(0.0)))
    m.color.append(Vec4(Float32(0.76), Float32(0.74), Float32(0.72), Float32(1.0)))
    m.splat.append(Vec4(Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0)))
    m.pinned.append(Int32(0))

    for iv in range(1, nv):
        var phi = PB_PI * Float32(iv) / Float32(nv)
        var sp = sin(phi)
        var cp = cos(phi)
        for iu in range(nu):
            var theta = Float32(2.0) * PB_PI * Float32(iu) / Float32(nu)
            var nx = sp * cos(theta)
            var ny = cp
            var nz = sp * sin(theta)
            m.pos.append(Vec3(nx * radius, ny * radius, nz * radius))
            m.nrm.append(Vec3(nx, ny, nz))
            m.uv.append(Vec2(Float32(iu) / Float32(nu), Float32(iv) / Float32(nv)))
            m.color.append(Vec4(Float32(0.76), Float32(0.74), Float32(0.72), Float32(1.0)))
            m.splat.append(Vec4(Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0)))
            m.pinned.append(Int32(0))

    # Bottom pole
    var bot_idx = Int32(len(m.pos))
    m.pos.append(Vec3(Float32(0.0), -radius, Float32(0.0)))
    m.nrm.append(Vec3(Float32(0.0), Float32(-1.0), Float32(0.0)))
    m.uv.append(Vec2(Float32(0.5), Float32(1.0)))
    m.color.append(Vec4(Float32(0.76), Float32(0.74), Float32(0.72), Float32(1.0)))
    m.splat.append(Vec4(Float32(1.0), Float32(0.0), Float32(0.0), Float32(0.0)))
    m.pinned.append(Int32(0))

    # Top cap triangles
    for iu in range(nu):
        var i1 = Int32(1 + iu)
        var i2 = Int32(1 + ((iu + 1) % nu))
        m.indices.append(Int32(0))
        m.indices.append(i2)
        m.indices.append(i1)

    # Interior rings
    for iv in range(nv - 2):
        var r0 = 1 + iv * nu
        var r1 = 1 + (iv + 1) * nu
        for iu in range(nu):
            var iu1 = (iu + 1) % nu
            var a = Int32(r0 + iu)
            var b = Int32(r0 + iu1)
            var c = Int32(r1 + iu1)
            var d = Int32(r1 + iu)
            m.indices.append(a)
            m.indices.append(b)
            m.indices.append(c)
            m.indices.append(a)
            m.indices.append(c)
            m.indices.append(d)

    # Bottom cap
    var last_ring = 1 + (nv - 2) * nu
    for iu in range(nu):
        var i1 = Int32(last_ring + iu)
        var i2 = Int32(last_ring + ((iu + 1) % nu))
        m.indices.append(bot_idx)
        m.indices.append(i1)
        m.indices.append(i2)

    m.build_adjacency()
    m.recompute_normals()
    return m^


# ============================================================================
# Symmetry Helper (Generates 1..8 Mirrored Brush Strokes)
# ============================================================================


def _expand_symmetry_strokes(
    center: Vec3, normal: Vec3, mirror_mask: Int32
) -> Tuple[List[Vec3], List[Vec3]]:
    var cs = List[Vec3]()
    var ns = List[Vec3]()
    cs.append(center)
    ns.append(normal)

    if (mirror_mask & MIRROR_X) != 0:
        var cur_n = len(cs)
        for i in range(cur_n):
            cs.append(Vec3(-cs[i].x, cs[i].y, cs[i].z))
            ns.append(Vec3(-ns[i].x, ns[i].y, ns[i].z))
    if (mirror_mask & MIRROR_Y) != 0:
        var cur_n = len(cs)
        for i in range(cur_n):
            cs.append(Vec3(cs[i].x, -cs[i].y, cs[i].z))
            ns.append(Vec3(ns[i].x, -ns[i].y, ns[i].z))
    if (mirror_mask & MIRROR_Z) != 0:
        var cur_n = len(cs)
        for i in range(cur_n):
            cs.append(Vec3(cs[i].x, cs[i].y, -cs[i].z))
            ns.append(Vec3(ns[i].x, ns[i].y, -ns[i].z))
    return (cs^, ns^)


# ============================================================================
# Shared Bit-Identical Vertex Kernels (CPU Reference & MAX 26.8 GPU)
# ============================================================================


@always_inline
def _sculpt_vertex_op(
    px: Float32, py: Float32, pz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    pinned: Int32,
    cx: Float32, cy: Float32, cz: Float32,
    bnx: Float32, bny: Float32, bnz: Float32,
    radius: Float32, strength: Float32,
    sculpt_op: Int32, falloff_curve: Int32,
    seed: Int32, v_idx: Int32,
) -> Tuple[Float32, Float32, Float32]:
    if pinned != Int32(0):
        return (px, py, pz)
    var dx = px - cx
    var dy = py - cy
    var dz = pz - cz
    var dist = sqrt(dx * dx + dy * dy + dz * dz)
    var w = _eval_falloff(dist, radius, falloff_curve)
    if w <= Float32(0.0):
        return (px, py, pz)

    var amt = w * strength
    if sculpt_op == SCULPT_PUSH_PULL:
        return (px + bnx * amt, py + bny * amt, pz + bnz * amt)
    if sculpt_op == SCULPT_INFLATE:
        return (px + nx * amt, py + ny * amt, pz + nz * amt)
    if sculpt_op == SCULPT_FLATTEN:
        # Project vertex toward tangent plane `(center, brush_normal)`
        var signed_h = dx * bnx + dy * bny + dz * bnz
        var k = _clamp01(abs(amt))
        return (px - bnx * signed_h * k, py - bny * signed_h * k, pz - bnz * signed_h * k)
    if sculpt_op == SCULPT_PINCH:
        var k = max(Float32(-0.85), min(Float32(0.85), amt))
        return (px - dx * k, py - dy * k, pz - dz * k)
    # SCULPT_NOISE: deterministic hash displacement along brush normal
    var h = _hash_signed(v_idx * Int32(1973) + seed * Int32(9277) + Int32(17))
    return (px + bnx * (amt * h), py + bny * (amt * h), pz + bnz * (amt * h))


def _gpu_polybrush_sculpt_kernel(
    pos_init: FP32,
    pos_accum: FP32,
    nrm_in: FP32,
    pinned_in: IP32,
    n_verts: Int32,
    cx: Float32, cy: Float32, cz: Float32,
    bnx: Float32, bny: Float32, bnz: Float32,
    radius: Float32, strength: Float32,
    sculpt_op: Int32, falloff_curve: Int32,
    seed: Int32,
):
    var idx = Int32(block_idx.x) * Int32(PB_GPU_BLK) + Int32(thread_idx.x)
    if idx >= n_verts:
        return
    var o = Int(idx) * 3
    var px = pos_init.unsafe_offset(o + 0).unsafe_load()
    var py = pos_init.unsafe_offset(o + 1).unsafe_load()
    var pz = pos_init.unsafe_offset(o + 2).unsafe_load()
    var nx = nrm_in.unsafe_offset(o + 0).unsafe_load()
    var ny = nrm_in.unsafe_offset(o + 1).unsafe_load()
    var nz = nrm_in.unsafe_offset(o + 2).unsafe_load()
    var pin = pinned_in.unsafe_offset(Int(idx)).unsafe_load()
    var res = _sculpt_vertex_op(
        px, py, pz, nx, ny, nz, pin,
        cx, cy, cz, bnx, bny, bnz,
        radius, strength, sculpt_op, falloff_curve, seed, idx,
    )
    var ax = pos_accum.unsafe_offset(o + 0).unsafe_load() + (res[0] - px)
    var ay = pos_accum.unsafe_offset(o + 1).unsafe_load() + (res[1] - py)
    var az = pos_accum.unsafe_offset(o + 2).unsafe_load() + (res[2] - pz)
    pos_accum.unsafe_offset(o + 0).unsafe_store(ax)
    pos_accum.unsafe_offset(o + 1).unsafe_store(ay)
    pos_accum.unsafe_offset(o + 2).unsafe_store(az)


def _gpu_polybrush_taubin_kernel(
    pos_in: FP32,
    pinned_in: IP32,
    adj_off: IP32,
    adj_nbr: IP32,
    pos_out: FP32,
    n_verts: Int32,
    cx: Float32, cy: Float32, cz: Float32,
    radius: Float32, step_weight: Float32,
    falloff_curve: Int32,
):
    var idx = Int32(block_idx.x) * Int32(PB_GPU_BLK) + Int32(thread_idx.x)
    if idx >= n_verts:
        return
    var o = Int(idx) * 3
    var px = pos_in.unsafe_offset(o + 0).unsafe_load()
    var py = pos_in.unsafe_offset(o + 1).unsafe_load()
    var pz = pos_in.unsafe_offset(o + 2).unsafe_load()
    var pin = pinned_in.unsafe_offset(Int(idx)).unsafe_load()
    if pin != Int32(0):
        pos_out.unsafe_offset(o + 0).unsafe_store(px)
        pos_out.unsafe_offset(o + 1).unsafe_store(py)
        pos_out.unsafe_offset(o + 2).unsafe_store(pz)
        return

    var dx = px - cx
    var dy = py - cy
    var dz = pz - cz
    var dist = sqrt(dx * dx + dy * dy + dz * dz)
    var fw = _eval_falloff(dist, radius, falloff_curve)
    if fw <= Float32(0.0):
        pos_out.unsafe_offset(o + 0).unsafe_store(px)
        pos_out.unsafe_offset(o + 1).unsafe_store(py)
        pos_out.unsafe_offset(o + 2).unsafe_store(pz)
        return

    var b0 = Int(adj_off.unsafe_offset(Int(idx)).unsafe_load())
    var b1 = Int(adj_off.unsafe_offset(Int(idx) + 1).unsafe_load())
    var deg = b1 - b0
    if deg <= 0:
        pos_out.unsafe_offset(o + 0).unsafe_store(px)
        pos_out.unsafe_offset(o + 1).unsafe_store(py)
        pos_out.unsafe_offset(o + 2).unsafe_store(pz)
        return

    var ax: Float32 = 0.0
    var ay: Float32 = 0.0
    var az: Float32 = 0.0
    for k in range(b0, b1):
        var ni = Int(adj_nbr.unsafe_offset(k).unsafe_load()) * 3
        ax += pos_in.unsafe_offset(ni + 0).unsafe_load()
        ay += pos_in.unsafe_offset(ni + 1).unsafe_load()
        az += pos_in.unsafe_offset(ni + 2).unsafe_load()
    var inv_d = Float32(1.0) / Float32(deg)
    var lx = ax * inv_d - px
    var ly = ay * inv_d - py
    var lz = az * inv_d - pz
    var fac = step_weight * fw
    pos_out.unsafe_offset(o + 0).unsafe_store(px + lx * fac)
    pos_out.unsafe_offset(o + 1).unsafe_store(py + ly * fac)
    pos_out.unsafe_offset(o + 2).unsafe_store(pz + lz * fac)


def _gpu_polybrush_paint_kernel(
    pos_in: FP32,
    attr_in: FP32,
    attr_out: FP32,
    n_verts: Int32,
    cx: Float32, cy: Float32, cz: Float32,
    radius: Float32, strength: Float32,
    falloff_curve: Int32,
    is_splat: Int32,
    splat_ch: Int32,
    ch_mask: Int32,
    tr: Float32, tg: Float32, tb: Float32, ta: Float32,
):
    var idx = Int32(block_idx.x) * Int32(PB_GPU_BLK) + Int32(thread_idx.x)
    if idx >= n_verts:
        return
    var po = Int(idx) * 3
    var ao = Int(idx) * 4
    var px = pos_in.unsafe_offset(po + 0).unsafe_load()
    var py = pos_in.unsafe_offset(po + 1).unsafe_load()
    var pz = pos_in.unsafe_offset(po + 2).unsafe_load()
    var r = attr_in.unsafe_offset(ao + 0).unsafe_load()
    var g = attr_in.unsafe_offset(ao + 1).unsafe_load()
    var b = attr_in.unsafe_offset(ao + 2).unsafe_load()
    var a = attr_in.unsafe_offset(ao + 3).unsafe_load()

    var dx = px - cx
    var dy = py - cy
    var dz = pz - cz
    var dist = sqrt(dx * dx + dy * dy + dz * dz)
    var fw = _eval_falloff(dist, radius, falloff_curve)
    if fw <= Float32(0.0):
        attr_out.unsafe_offset(ao + 0).unsafe_store(r)
        attr_out.unsafe_offset(ao + 1).unsafe_store(g)
        attr_out.unsafe_offset(ao + 2).unsafe_store(b)
        attr_out.unsafe_offset(ao + 3).unsafe_store(a)
        return

    var t = _clamp01(fw * abs(strength))
    if is_splat != Int32(0):
        # 4-channel normalized texture splat weight painting: boost target channel & renormalize to 1.0
        var tr_s = Float32(1.0) if splat_ch == Int32(0) else Float32(0.0)
        var tg_s = Float32(1.0) if splat_ch == Int32(1) else Float32(0.0)
        var tb_s = Float32(1.0) if splat_ch == Int32(2) else Float32(0.0)
        var ta_s = Float32(1.0) if splat_ch == Int32(3) else Float32(0.0)
        r = max(Float32(0.0), r + (tr_s - r) * t)
        g = max(Float32(0.0), g + (tg_s - g) * t)
        b = max(Float32(0.0), b + (tb_s - b) * t)
        a = max(Float32(0.0), a + (ta_s - a) * t)
        var sum_w = r + g + b + a
        if sum_w > Float32(1.0e-7):
            var inv_s = Float32(1.0) / sum_w
            r *= inv_s; g *= inv_s; b *= inv_s; a *= inv_s
        else:
            r = Float32(1.0); g = Float32(0.0); b = Float32(0.0); a = Float32(0.0)
    else:
        if (ch_mask & Int32(1)) != Int32(0):
            r = _clamp01(r + (tr - r) * t)
        if (ch_mask & Int32(2)) != Int32(0):
            g = _clamp01(g + (tg - g) * t)
        if (ch_mask & Int32(4)) != Int32(0):
            b = _clamp01(b + (tb - b) * t)
        if (ch_mask & Int32(8)) != Int32(0):
            a = _clamp01(a + (ta - a) * t)

    attr_out.unsafe_offset(ao + 0).unsafe_store(r)
    attr_out.unsafe_offset(ao + 1).unsafe_store(g)
    attr_out.unsafe_offset(ao + 2).unsafe_store(b)
    attr_out.unsafe_offset(ao + 3).unsafe_store(a)


# ============================================================================
# Sculpt, Smooth, Color & Texture Splat Dispatchers (MAX 26.8 GPU + Exact CPU)
# ============================================================================


def polybrush_sculpt_stroke(
    mut mesh: PolybrushMesh,
    center: Vec3,
    normal: Vec3,
    settings: PolybrushSettings,
    use_gpu: Bool = True,
    record_undo: Bool = True,
) raises -> PolybrushStrokeReport:
    """Apply a Polybrush sculpt stroke (with optional X/Y/Z symmetry) on MAX 26.8 GPU or CPU."""
    var nv = len(mesh.pos)
    if nv == 0:
        return PolybrushStrokeReport(False, 0, 0, 0, 0, Float32(0.0), False)
    if record_undo:
        mesh.push_undo()

    var nl = sqrt(normal.x * normal.x + normal.y * normal.y + normal.z * normal.z)
    var n_unit = Vec3(normal.x / nl, normal.y / nl, normal.z / nl) if nl > Float32(1.0e-7) else Vec3(0.0, 1.0, 0.0)
    var sym = _expand_symmetry_strokes(center, n_unit, settings.mirror_mask)
    var centers = sym[0].copy()
    var normals = sym[1].copy()
    var n_sym = len(centers)

    var prev_pos = mesh.pos.copy()
    var ran_gpu = False

    if use_gpu:
        var opt = try_create_max_context()
        if opt:
            var c = opt.take()
            var h_pos = c.enqueue_create_host_buffer[DType.float32](nv * 3)
            var h_nrm = c.enqueue_create_host_buffer[DType.float32](nv * 3)
            var h_pin = c.enqueue_create_host_buffer[DType.int32](nv)
            var pp = _f32_hptr(h_pos)
            var pn = _f32_hptr(h_nrm)
            var pk = _i32_hptr(h_pin)
            for i in range(nv):
                pp.unsafe_offset(i * 3 + 0).unsafe_store(mesh.pos[i].x)
                pp.unsafe_offset(i * 3 + 1).unsafe_store(mesh.pos[i].y)
                pp.unsafe_offset(i * 3 + 2).unsafe_store(mesh.pos[i].z)
                pn.unsafe_offset(i * 3 + 0).unsafe_store(mesh.nrm[i].x)
                pn.unsafe_offset(i * 3 + 1).unsafe_store(mesh.nrm[i].y)
                pn.unsafe_offset(i * 3 + 2).unsafe_store(mesh.nrm[i].z)
                pk.unsafe_offset(i).unsafe_store(mesh.pinned[i])

            var d_pos_init = c.enqueue_create_buffer[DType.float32](nv * 3)
            var d_pos_acc = c.enqueue_create_buffer[DType.float32](nv * 3)
            var d_nrm = c.enqueue_create_buffer[DType.float32](nv * 3)
            var d_pin = c.enqueue_create_buffer[DType.int32](nv)
            c.enqueue_copy(d_pos_init, h_pos)
            c.enqueue_copy(d_pos_acc, h_pos)
            c.enqueue_copy(d_nrm, h_nrm)
            c.enqueue_copy(d_pin, h_pin)

            var grid = (nv + PB_GPU_BLK - 1) // PB_GPU_BLK
            for s_idx in range(n_sym):
                var sc = centers[s_idx]
                var sn = normals[s_idx]
                c.enqueue_function[_gpu_polybrush_sculpt_kernel](
                    _f32_dptr(d_pos_init), _f32_dptr(d_pos_acc), _f32_dptr(d_nrm), _i32_dptr(d_pin),
                    Int32(nv), sc.x, sc.y, sc.z, sn.x, sn.y, sn.z,
                    settings.radius, settings.strength, settings.sculpt_op, settings.falloff_curve,
                    settings.seed + Int32(s_idx * 97),
                    grid_dim=grid, block_dim=PB_GPU_BLK,
                )

            c.enqueue_copy(h_pos, d_pos_acc)
            c.synchronize()

            for i in range(nv):
                mesh.pos[i] = Vec3(
                    pp.unsafe_offset(i * 3 + 0).unsafe_load(),
                    pp.unsafe_offset(i * 3 + 1).unsafe_load(),
                    pp.unsafe_offset(i * 3 + 2).unsafe_load(),
                )
            ran_gpu = True

    if not ran_gpu:
        for s_idx in range(n_sym):
            var sc = centers[s_idx]
            var sn = normals[s_idx]
            for i in range(nv):
                var p0 = prev_pos[i]
                var n = mesh.nrm[i]
                var out = _sculpt_vertex_op(
                    p0.x, p0.y, p0.z, n.x, n.y, n.z, mesh.pinned[i],
                    sc.x, sc.y, sc.z, sn.x, sn.y, sn.z,
                    settings.radius, settings.strength, settings.sculpt_op, settings.falloff_curve,
                    settings.seed + Int32(s_idx * 97), Int32(i),
                )
                mesh.pos[i] = Vec3(
                    mesh.pos[i].x + (out[0] - p0.x),
                    mesh.pos[i].y + (out[1] - p0.y),
                    mesh.pos[i].z + (out[2] - p0.z),
                )

    mesh.recompute_normals()
    mesh.resnap_scatter_to_mesh()

    var mod_cnt = 0
    var max_disp: Float32 = 0.0
    for i in range(nv):
        var dx = mesh.pos[i].x - prev_pos[i].x
        var dy = mesh.pos[i].y - prev_pos[i].y
        var dz = mesh.pos[i].z - prev_pos[i].z
        var d = sqrt(dx * dx + dy * dy + dz * dz)
        if d > Float32(1.0e-7):
            mod_cnt += 1
            if d > max_disp:
                max_disp = d
    return PolybrushStrokeReport(ran_gpu, n_sym, mod_cnt, 0, 0, max_disp, True)


def polybrush_taubin_smooth_stroke(
    mut mesh: PolybrushMesh,
    center: Vec3,
    settings: PolybrushSettings,
    use_gpu: Bool = True,
    record_undo: Bool = True,
) raises -> PolybrushStrokeReport:
    """Volume-preserving Taubin (lambda, mu) smoothing stroke on MAX 26.8 GPU or CPU."""
    var nv = len(mesh.pos)
    if nv == 0:
        return PolybrushStrokeReport(False, 0, 0, 0, 0, Float32(0.0), False)
    if len(mesh.adj_offsets) != nv + 1:
        mesh.build_adjacency()
    if record_undo:
        mesh.push_undo()

    var sym = _expand_symmetry_strokes(center, Vec3(0.0, 1.0, 0.0), settings.mirror_mask)
    var centers = sym[0].copy()
    var n_sym = len(centers)
    var iters = max(1, Int(settings.taubin_iters))
    var lam = settings.taubin_lambda * _clamp01(abs(settings.strength))
    var mu = settings.taubin_mu * _clamp01(abs(settings.strength))

    var prev_pos = mesh.pos.copy()
    var ran_gpu = False

    if use_gpu:
        var opt = try_create_max_context()
        if opt:
            var c = opt.take()
            var n_nbr = max(1, len(mesh.adj_neighbors))
            var h_pos = c.enqueue_create_host_buffer[DType.float32](nv * 3)
            var h_pin = c.enqueue_create_host_buffer[DType.int32](nv)
            var h_off = c.enqueue_create_host_buffer[DType.int32](nv + 1)
            var h_nbr = c.enqueue_create_host_buffer[DType.int32](n_nbr)
            var pp = _f32_hptr(h_pos)
            var pk = _i32_hptr(h_pin)
            var po = _i32_hptr(h_off)
            var pn = _i32_hptr(h_nbr)
            for i in range(nv):
                pp.unsafe_offset(i * 3 + 0).unsafe_store(mesh.pos[i].x)
                pp.unsafe_offset(i * 3 + 1).unsafe_store(mesh.pos[i].y)
                pp.unsafe_offset(i * 3 + 2).unsafe_store(mesh.pos[i].z)
                pk.unsafe_offset(i).unsafe_store(mesh.pinned[i])
                po.unsafe_offset(i).unsafe_store(mesh.adj_offsets[i])
            po.unsafe_offset(nv).unsafe_store(mesh.adj_offsets[nv])
            for k in range(len(mesh.adj_neighbors)):
                pn.unsafe_offset(k).unsafe_store(mesh.adj_neighbors[k])

            var d_pos_a = c.enqueue_create_buffer[DType.float32](nv * 3)
            var d_pos_b = c.enqueue_create_buffer[DType.float32](nv * 3)
            var d_pin = c.enqueue_create_buffer[DType.int32](nv)
            var d_off = c.enqueue_create_buffer[DType.int32](nv + 1)
            var d_nbr = c.enqueue_create_buffer[DType.int32](n_nbr)
            c.enqueue_copy(d_pos_a, h_pos)
            c.enqueue_copy(d_pin, h_pin)
            c.enqueue_copy(d_off, h_off)
            c.enqueue_copy(d_nbr, h_nbr)

            var grid = (nv + PB_GPU_BLK - 1) // PB_GPU_BLK
            for s_idx in range(n_sym):
                var sc = centers[s_idx]
                for _ in range(iters):
                    # Pass 1: shrink (+lambda) A -> B
                    c.enqueue_function[_gpu_polybrush_taubin_kernel](
                        _f32_dptr(d_pos_a), _i32_dptr(d_pin), _i32_dptr(d_off), _i32_dptr(d_nbr), _f32_dptr(d_pos_b),
                        Int32(nv), sc.x, sc.y, sc.z, settings.radius, lam, settings.falloff_curve,
                        grid_dim=grid, block_dim=PB_GPU_BLK,
                    )
                    # Pass 2: inflate (mu < 0) B -> A
                    c.enqueue_function[_gpu_polybrush_taubin_kernel](
                        _f32_dptr(d_pos_b), _i32_dptr(d_pin), _i32_dptr(d_off), _i32_dptr(d_nbr), _f32_dptr(d_pos_a),
                        Int32(nv), sc.x, sc.y, sc.z, settings.radius, mu, settings.falloff_curve,
                        grid_dim=grid, block_dim=PB_GPU_BLK,
                    )
            c.enqueue_copy(h_pos, d_pos_a)
            c.synchronize()
            for i in range(nv):
                mesh.pos[i] = Vec3(
                    pp.unsafe_offset(i * 3 + 0).unsafe_load(),
                    pp.unsafe_offset(i * 3 + 1).unsafe_load(),
                    pp.unsafe_offset(i * 3 + 2).unsafe_load(),
                )
            ran_gpu = True

    if not ran_gpu:
        var tmp = mesh.pos.copy()
        for s_idx in range(n_sym):
            var sc = centers[s_idx]
            for _ in range(iters):
                for pass_k in range(2):
                    var step_w = lam if pass_k == 0 else mu
                    for i in range(nv):
                        var p = mesh.pos[i]
                        if mesh.pinned[i] != Int32(0):
                            tmp[i] = p
                            continue
                        var dx = p.x - sc.x; var dy = p.y - sc.y; var dz = p.z - sc.z
                        var fw = _eval_falloff(sqrt(dx * dx + dy * dy + dz * dz), settings.radius, settings.falloff_curve)
                        var b0 = Int(mesh.adj_offsets[i])
                        var b1 = Int(mesh.adj_offsets[i + 1])
                        var deg = b1 - b0
                        if fw <= Float32(0.0) or deg <= 0:
                            tmp[i] = p
                            continue
                        var ax: Float32 = 0.0; var ay: Float32 = 0.0; var az: Float32 = 0.0
                        for k in range(b0, b1):
                            var np = mesh.pos[Int(mesh.adj_neighbors[k])]
                            ax += np.x; ay += np.y; az += np.z
                        var inv_d = Float32(1.0) / Float32(deg)
                        var fac = step_w * fw
                        tmp[i] = Vec3(
                            p.x + (ax * inv_d - p.x) * fac,
                            p.y + (ay * inv_d - p.y) * fac,
                            p.z + (az * inv_d - p.z) * fac,
                        )
                    for i in range(nv):
                        mesh.pos[i] = tmp[i]

    mesh.recompute_normals()
    mesh.resnap_scatter_to_mesh()

    var mod_cnt = 0
    var max_disp: Float32 = 0.0
    for i in range(nv):
        var dx = mesh.pos[i].x - prev_pos[i].x
        var dy = mesh.pos[i].y - prev_pos[i].y
        var dz = mesh.pos[i].z - prev_pos[i].z
        var d = sqrt(dx * dx + dy * dy + dz * dz)
        if d > Float32(1.0e-7):
            mod_cnt += 1
            if d > max_disp:
                max_disp = d
    return PolybrushStrokeReport(ran_gpu, n_sym, mod_cnt, 0, 0, max_disp, True)


def polybrush_paint_stroke(
    mut mesh: PolybrushMesh,
    center: Vec3,
    settings: PolybrushSettings,
    is_splat: Bool = False,
    use_gpu: Bool = True,
    record_undo: Bool = True,
) raises -> PolybrushStrokeReport:
    """Paint vertex colors (`is_splat=False`) or 4-channel normalized texture splats (`is_splat=True`) on GPU/CPU."""
    var nv = len(mesh.pos)
    if nv == 0:
        return PolybrushStrokeReport(False, 0, 0, 0, 0, Float32(0.0), False)
    if record_undo:
        mesh.push_undo()

    var sym = _expand_symmetry_strokes(center, Vec3(0.0, 1.0, 0.0), settings.mirror_mask)
    var centers = sym[0].copy()
    var n_sym = len(centers)
    var prev_attr = mesh.splat.copy() if is_splat else mesh.color.copy()
    var is_splat_i = Int32(1) if is_splat else Int32(0)
    var ran_gpu = False

    if use_gpu:
        var opt = try_create_max_context()
        if opt:
            var c = opt.take()
            var h_pos = c.enqueue_create_host_buffer[DType.float32](nv * 3)
            var h_attr = c.enqueue_create_host_buffer[DType.float32](nv * 4)
            var pp = _f32_hptr(h_pos)
            var pa = _f32_hptr(h_attr)
            for i in range(nv):
                pp.unsafe_offset(i * 3 + 0).unsafe_store(mesh.pos[i].x)
                pp.unsafe_offset(i * 3 + 1).unsafe_store(mesh.pos[i].y)
                pp.unsafe_offset(i * 3 + 2).unsafe_store(mesh.pos[i].z)
                var av = prev_attr[i]
                pa.unsafe_offset(i * 4 + 0).unsafe_store(av.x)
                pa.unsafe_offset(i * 4 + 1).unsafe_store(av.y)
                pa.unsafe_offset(i * 4 + 2).unsafe_store(av.z)
                pa.unsafe_offset(i * 4 + 3).unsafe_store(av.w)

            var d_pos = c.enqueue_create_buffer[DType.float32](nv * 3)
            var d_a = c.enqueue_create_buffer[DType.float32](nv * 4)
            var d_b = c.enqueue_create_buffer[DType.float32](nv * 4)
            c.enqueue_copy(d_pos, h_pos)
            c.enqueue_copy(d_a, h_attr)

            var grid = (nv + PB_GPU_BLK - 1) // PB_GPU_BLK
            var ping_a = True
            for s_idx in range(n_sym):
                var sc = centers[s_idx]
                if ping_a:
                    c.enqueue_function[_gpu_polybrush_paint_kernel](
                        _f32_dptr(d_pos), _f32_dptr(d_a), _f32_dptr(d_b), Int32(nv),
                        sc.x, sc.y, sc.z, settings.radius, settings.strength, settings.falloff_curve,
                        is_splat_i, settings.splat_channel, settings.color_channel_mask,
                        settings.target_color.x, settings.target_color.y, settings.target_color.z, settings.target_color.w,
                        grid_dim=grid, block_dim=PB_GPU_BLK,
                    )
                else:
                    c.enqueue_function[_gpu_polybrush_paint_kernel](
                        _f32_dptr(d_pos), _f32_dptr(d_b), _f32_dptr(d_a), Int32(nv),
                        sc.x, sc.y, sc.z, settings.radius, settings.strength, settings.falloff_curve,
                        is_splat_i, settings.splat_channel, settings.color_channel_mask,
                        settings.target_color.x, settings.target_color.y, settings.target_color.z, settings.target_color.w,
                        grid_dim=grid, block_dim=PB_GPU_BLK,
                    )
                ping_a = not ping_a

            if ping_a:
                c.enqueue_copy(h_attr, d_a)
            else:
                c.enqueue_copy(h_attr, d_b)
            c.synchronize()

            for i in range(nv):
                var out_v = Vec4(
                    pa.unsafe_offset(i * 4 + 0).unsafe_load(),
                    pa.unsafe_offset(i * 4 + 1).unsafe_load(),
                    pa.unsafe_offset(i * 4 + 2).unsafe_load(),
                    pa.unsafe_offset(i * 4 + 3).unsafe_load(),
                )
                if is_splat:
                    mesh.splat[i] = out_v
                else:
                    mesh.color[i] = out_v
            ran_gpu = True

    if not ran_gpu:
        for s_idx in range(n_sym):
            var sc = centers[s_idx]
            for i in range(nv):
                var p = mesh.pos[i]
                var dx = p.x - sc.x; var dy = p.y - sc.y; var dz = p.z - sc.z
                var fw = _eval_falloff(sqrt(dx * dx + dy * dy + dz * dz), settings.radius, settings.falloff_curve)
                if fw <= Float32(0.0):
                    continue
                var t = _clamp01(fw * abs(settings.strength))
                if is_splat:
                    var av = mesh.splat[i]
                    var tr_s = Float32(1.0) if settings.splat_channel == Int32(0) else Float32(0.0)
                    var tg_s = Float32(1.0) if settings.splat_channel == Int32(1) else Float32(0.0)
                    var tb_s = Float32(1.0) if settings.splat_channel == Int32(2) else Float32(0.0)
                    var ta_s = Float32(1.0) if settings.splat_channel == Int32(3) else Float32(0.0)
                    var r = max(Float32(0.0), av.x + (tr_s - av.x) * t)
                    var g = max(Float32(0.0), av.y + (tg_s - av.y) * t)
                    var b = max(Float32(0.0), av.z + (tb_s - av.z) * t)
                    var a = max(Float32(0.0), av.w + (ta_s - av.w) * t)
                    var sum_w = r + g + b + a
                    if sum_w > Float32(1.0e-7):
                        var inv_s = Float32(1.0) / sum_w
                        mesh.splat[i] = Vec4(r * inv_s, g * inv_s, b * inv_s, a * inv_s)
                else:
                    var av = mesh.color[i]
                    var r = _clamp01(av.x + (settings.target_color.x - av.x) * t) if (settings.color_channel_mask & Int32(1)) != 0 else av.x
                    var g = _clamp01(av.y + (settings.target_color.y - av.y) * t) if (settings.color_channel_mask & Int32(2)) != 0 else av.y
                    var b = _clamp01(av.z + (settings.target_color.z - av.z) * t) if (settings.color_channel_mask & Int32(4)) != 0 else av.z
                    var a = _clamp01(av.w + (settings.target_color.w - av.w) * t) if (settings.color_channel_mask & Int32(8)) != 0 else av.w
                    mesh.color[i] = Vec4(r, g, b, a)

    var mod_cnt = 0
    var max_delta: Float32 = 0.0
    for i in range(nv):
        var cur = mesh.splat[i] if is_splat else mesh.color[i]
        var prv = prev_attr[i]
        var d = abs(cur.x - prv.x) + abs(cur.y - prv.y) + abs(cur.z - prv.z) + abs(cur.w - prv.w)
        if d > Float32(1.0e-6):
            mod_cnt += 1
            if d > max_delta:
                max_delta = d
    return PolybrushStrokeReport(ran_gpu, n_sym, mod_cnt, 0, 0, max_delta, True)


def polybrush_flood_fill_color(mut mesh: PolybrushMesh, color: Vec4, ch_mask: Int32 = Int32(0xF)):
    """Flood-fill vertex colors with channel mask and undo support."""
    mesh.push_undo()
    for i in range(len(mesh.color)):
        var c = mesh.color[i]
        mesh.color[i] = Vec4(
            color.x if (ch_mask & Int32(1)) != 0 else c.x,
            color.y if (ch_mask & Int32(2)) != 0 else c.y,
            color.z if (ch_mask & Int32(4)) != 0 else c.z,
            color.w if (ch_mask & Int32(8)) != 0 else c.w,
        )


# ============================================================================
# 4-Channel Physical HeightLerp PBR Splat Evaluator
# ============================================================================


def eval_heightlerp_4ch(
    splat: Vec4,
    heights: Vec4,
    l0: PbrSplatLayer,
    l1: PbrSplatLayer,
    l2: PbrSplatLayer,
    l3: PbrSplatLayer,
    contrast_delta: Float32 = Float32(0.18),
) -> HeightLerpResult:
    """Unity Polybrush / Substance 4-layer HeightLerp material blender."""
    var d = max(Float32(0.01), contrast_delta)
    var h0 = (heights.x + l0.height_bias) * splat.x + splat.x
    var h1 = (heights.y + l1.height_bias) * splat.y + splat.y
    var h2 = (heights.z + l2.height_bias) * splat.z + splat.z
    var h3 = (heights.w + l3.height_bias) * splat.w + splat.w
    var hmax = max(max(h0, h1), max(h2, h3))
    var thresh = hmax - d

    var w0 = max(Float32(0.0), h0 - thresh) * (Float32(1.0) if splat.x > Float32(1.0e-5) else Float32(0.0))
    var w1 = max(Float32(0.0), h1 - thresh) * (Float32(1.0) if splat.y > Float32(1.0e-5) else Float32(0.0))
    var w2 = max(Float32(0.0), h2 - thresh) * (Float32(1.0) if splat.z > Float32(1.0e-5) else Float32(0.0))
    var w3 = max(Float32(0.0), h3 - thresh) * (Float32(1.0) if splat.w > Float32(1.0e-5) else Float32(0.0))
    var ws = w0 + w1 + w2 + w3
    if ws <= Float32(1.0e-7):
        w0 = splat.x; w1 = splat.y; w2 = splat.z; w3 = splat.w
        ws = max(Float32(1.0e-7), w0 + w1 + w2 + w3)
    var inv = Float32(1.0) / ws
    w0 *= inv; w1 *= inv; w2 *= inv; w3 *= inv

    var alb = Vec3(
        w0 * l0.albedo.x + w1 * l1.albedo.x + w2 * l2.albedo.x + w3 * l3.albedo.x,
        w0 * l0.albedo.y + w1 * l1.albedo.y + w2 * l2.albedo.y + w3 * l3.albedo.y,
        w0 * l0.albedo.z + w1 * l1.albedo.z + w2 * l2.albedo.z + w3 * l3.albedo.z,
    )
    var rough = w0 * l0.roughness + w1 * l1.roughness + w2 * l2.roughness + w3 * l3.roughness
    var met = w0 * l0.metallic + w1 * l1.metallic + w2 * l2.metallic + w3 * l3.metallic
    var dom = 0
    var bw = w0
    if w1 > bw:
        bw = w1; dom = 1
    if w2 > bw:
        bw = w2; dom = 2
    if w3 > bw:
        dom = 3
    return HeightLerpResult(alb, rough, met, dom)


# ============================================================================
# Möller-Trumbore Raycast & Brush-Radius Poisson-Disk Prefab Scattering
# ============================================================================


def polybrush_raycast_mesh(mesh: PolybrushMesh, ray_orig: Vec3, ray_dir: Vec3) -> PolybrushHit:
    """Exact Möller-Trumbore closest ray-triangle hit on a PolybrushMesh."""
    var dl = sqrt(ray_dir.x * ray_dir.x + ray_dir.y * ray_dir.y + ray_dir.z * ray_dir.z)
    if dl < Float32(1.0e-8):
        return PolybrushHit.miss()
    var dir = Vec3(ray_dir.x / dl, ray_dir.y / dl, ray_dir.z / dl)

    var best = PolybrushHit.miss()
    var nt = len(mesh.indices) // 3
    for t in range(nt):
        var a = mesh.pos[Int(mesh.indices[t * 3 + 0])]
        var b = mesh.pos[Int(mesh.indices[t * 3 + 1])]
        var c = mesh.pos[Int(mesh.indices[t * 3 + 2])]
        var e1 = Vec3(b.x - a.x, b.y - a.y, b.z - a.z)
        var e2 = Vec3(c.x - a.x, c.y - a.y, c.z - a.z)
        var px = dir.y * e2.z - dir.z * e2.y
        var py = dir.z * e2.x - dir.x * e2.z
        var pz = dir.x * e2.y - dir.y * e2.x
        var det = e1.x * px + e1.y * py + e1.z * pz
        if abs(det) < Float32(1.0e-7):
            continue
        var inv_det = Float32(1.0) / det
        var tx = ray_orig.x - a.x
        var ty = ray_orig.y - a.y
        var tz = ray_orig.z - a.z
        var u = (tx * px + ty * py + tz * pz) * inv_det
        if u < Float32(0.0) or u > Float32(1.0):
            continue
        var qx = ty * e1.z - tz * e1.y
        var qy = tz * e1.x - tx * e1.z
        var qz = tx * e1.y - ty * e1.x
        var v = (dir.x * qx + dir.y * qy + dir.z * qz) * inv_det
        if v < Float32(0.0) or u + v > Float32(1.0):
            continue
        var hit_t = (e2.x * qx + e2.y * qy + e2.z * qz) * inv_det
        if hit_t > Float32(1.0e-5) and hit_t < best.t:
            var nx = e1.y * e2.z - e1.z * e2.y
            var ny = e1.z * e2.x - e1.x * e2.z
            var nz = e1.x * e2.y - e1.y * e2.x
            var nl = sqrt(nx * nx + ny * ny + nz * nz)
            var nrm = Vec3(nx / nl, ny / nl, nz / nl) if nl > Float32(1.0e-8) else Vec3(0.0, 1.0, 0.0)
            best = PolybrushHit(
                True, hit_t, t,
                Vec3(ray_orig.x + dir.x * hit_t, ray_orig.y + dir.y * hit_t, ray_orig.z + dir.z * hit_t),
                nrm, u, v,
            )
    return best^


def polybrush_scatter_stroke(
    mut mesh: PolybrushMesh,
    center: Vec3,
    settings: PolybrushSettings,
    record_undo: Bool = True,
) -> PolybrushStrokeReport:
    """Brush-radius Poisson-disk surface prop scattering with slope filter & symmetry."""
    if record_undo:
        mesh.push_undo()
    var sym = _expand_symmetry_strokes(center, Vec3(0.0, 1.0, 0.0), settings.mirror_mask)
    var centers = sym[0].copy()
    var n_sym = len(centers)
    var min_sp2 = settings.scatter_min_spacing * settings.scatter_min_spacing
    var min_ny = cos(settings.scatter_max_slope_deg * PB_PI / Float32(180.0))
    var nt = len(mesh.indices) // 3
    var r2 = settings.radius * settings.radius
    var added = 0

    for s_idx in range(n_sym):
        var sc = centers[s_idx]
        # Gather candidate triangles whose centroid lies within brush radius
        var cand_tris = List[Int]()
        for t in range(nt):
            var a = mesh.pos[Int(mesh.indices[t * 3 + 0])]
            var b = mesh.pos[Int(mesh.indices[t * 3 + 1])]
            var c = mesh.pos[Int(mesh.indices[t * 3 + 2])]
            var mx = (a.x + b.x + c.x) * Float32(0.33333334)
            var my = (a.y + b.y + c.y) * Float32(0.33333334)
            var mz = (a.z + b.z + c.z) * Float32(0.33333334)
            var dx = mx - sc.x; var dy = my - sc.y; var dz = mz - sc.z
            if dx * dx + dy * dy + dz * dz <= r2:
                cand_tris.append(t)
        if len(cand_tris) == 0:
            continue

        var target_n = max(1, Int(settings.scatter_count_per_stroke))
        var max_attempts = target_n * 16
        var placed_here = 0
        for att in range(max_attempts):
            if placed_here >= target_n:
                break
            var sd = settings.seed + Int32(s_idx * 4099 + att * 131 + len(mesh.instances) * 17)
            var t_pick = cand_tris[Int(_hash01(sd) * Float32(len(cand_tris))) % len(cand_tris)]
            var r1 = _hash01(sd + Int32(1))
            var r2_b = _hash01(sd + Int32(2))
            if r1 + r2_b > Float32(1.0):
                r1 = Float32(1.0) - r1
                r2_b = Float32(1.0) - r2_b
            var w = Float32(1.0) - r1 - r2_b
            var a = mesh.pos[Int(mesh.indices[t_pick * 3 + 0])]
            var b = mesh.pos[Int(mesh.indices[t_pick * 3 + 1])]
            var c = mesh.pos[Int(mesh.indices[t_pick * 3 + 2])]
            var px = w * a.x + r1 * b.x + r2_b * c.x
            var py = w * a.y + r1 * b.y + r2_b * c.y
            var pz = w * a.z + r1 * b.z + r2_b * c.z

            var dx = px - sc.x; var dy = py - sc.y; var dz = pz - sc.z
            if dx * dx + dy * dy + dz * dz > r2:
                continue

            var e1 = Vec3(b.x - a.x, b.y - a.y, b.z - a.z)
            var e2 = Vec3(c.x - a.x, c.y - a.y, c.z - a.z)
            var nx = e1.y * e2.z - e1.z * e2.y
            var ny = e1.z * e2.x - e1.x * e2.z
            var nz = e1.x * e2.y - e1.y * e2.x
            var nl = sqrt(nx * nx + ny * ny + nz * nz)
            if nl < Float32(1.0e-7):
                continue
            nx /= nl; ny /= nl; nz /= nl
            if ny < min_ny:
                continue

            # Poisson-disk minimum spacing check
            var too_close = False
            for j in range(len(mesh.instances)):
                var q = mesh.instances[j].pos
                var qx = px - q.x; var qy = py - q.y; var qz = pz - q.z
                if qx * qx + qy * qy + qz * qz < min_sp2:
                    too_close = True
                    break
            if too_close:
                continue

            var rot_y = _hash01(sd + Int32(3)) * Float32(2.0) * PB_PI
            var sc_v = settings.scatter_scale_min + _hash01(sd + Int32(4)) * (settings.scatter_scale_max - settings.scatter_scale_min)
            mesh.instances.append(PolybrushInstance(
                settings.scatter_prefab_id, t_pick, r1, r2_b,
                Vec3(px, py, pz), Vec3(nx, ny, nz), rot_y, sc_v,
            ))
            placed_here += 1
            added += 1

    return PolybrushStrokeReport(False, n_sym, 0, added, 0, Float32(0.0), True)


def polybrush_erase_scatter(
    mut mesh: PolybrushMesh,
    center: Vec3,
    radius: Float32,
    mirror_mask: Int32 = MIRROR_NONE,
    record_undo: Bool = True,
) -> PolybrushStrokeReport:
    """Erase scattered prefab instances inside brush radius (with optional symmetry)."""
    if record_undo:
        mesh.push_undo()
    var sym = _expand_symmetry_strokes(center, Vec3(0.0, 1.0, 0.0), mirror_mask)
    var centers = sym[0].copy()
    var r2 = radius * radius
    var kept = List[PolybrushInstance]()
    var removed = 0
    for i in range(len(mesh.instances)):
        var p = mesh.instances[i].pos
        var hit = False
        for s_idx in range(len(centers)):
            var c = centers[s_idx]
            var dx = p.x - c.x; var dy = p.y - c.y; var dz = p.z - c.z
            if dx * dx + dy * dy + dz * dz <= r2:
                hit = True
                break
        if hit:
            removed += 1
        else:
            kept.append(mesh.instances[i].copy())
    mesh.instances = kept^
    return PolybrushStrokeReport(False, len(centers), 0, 0, removed, Float32(0.0), True)


# ============================================================================
# Wavefront .OBJ & Binary glTF 2.0 .GLB Exporters
# ============================================================================


def export_polybrush_obj(mesh: PolybrushMesh, name: String = "FlintPolybrush") -> String:
    """Export sculpted, vertex-colored Polybrush mesh to Wavefront .OBJ."""
    var out = String("# Flint Polybrush Wavefront OBJ (" + name + ")\n")
    out += "# Vertices: " + String(len(mesh.pos)) + " | Tris: " + String(len(mesh.indices) // 3) + " | Instances: " + String(len(mesh.instances)) + "\n"
    for i in range(len(mesh.pos)):
        var p = mesh.pos[i]
        var c = mesh.color[i]
        out += "v " + String(p.x) + " " + String(p.y) + " " + String(p.z) + " " + String(c.x) + " " + String(c.y) + " " + String(c.z) + "\n"
    for i in range(len(mesh.nrm)):
        var n = mesh.nrm[i]
        out += "vn " + String(n.x) + " " + String(n.y) + " " + String(n.z) + "\n"
    for i in range(len(mesh.uv)):
        var u = mesh.uv[i]
        out += "vt " + String(u.x) + " " + String(u.y) + "\n"
    var nt = len(mesh.indices) // 3
    for t in range(nt):
        var a = Int(mesh.indices[t * 3 + 0]) + 1
        var b = Int(mesh.indices[t * 3 + 1]) + 1
        var c = Int(mesh.indices[t * 3 + 2]) + 1
        out += "f " + String(a) + "/" + String(a) + "/" + String(a) + " " + String(b) + "/" + String(b) + "/" + String(b) + " " + String(c) + "/" + String(c) + "/" + String(c) + "\n"
    return out


def _push_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


def _push_f32_le(mut out: List[UInt8], v: Float32):
    _push_u32_le(out, bitcast[DType.uint32](v))


def export_polybrush_glb(mesh: PolybrushMesh, name: String = "FlintPolybrush") -> List[UInt8]:
    """Export sculpted, vertex-colored mesh (+ scatter instance nodes) to binary glTF 2.0 (.glb)."""
    var nv = len(mesh.pos)
    var ni = len(mesh.indices)
    var mnx: Float32 = 1.0e9; var mny: Float32 = 1.0e9; var mnz: Float32 = 1.0e9
    var mxx: Float32 = -1.0e9; var mxy: Float32 = -1.0e9; var mxz: Float32 = -1.0e9

    var bin_data = List[UInt8]()
    # BufferView 0: POSITION (nv * 12 bytes)
    var pos_len = nv * 12
    for i in range(nv):
        var p = mesh.pos[i]
        _push_f32_le(bin_data, p.x); _push_f32_le(bin_data, p.y); _push_f32_le(bin_data, p.z)
        if p.x < mnx: mnx = p.x
        if p.y < mny: mny = p.y
        if p.z < mnz: mnz = p.z
        if p.x > mxx: mxx = p.x
        if p.y > mxy: mxy = p.y
        if p.z > mxz: mxz = p.z
    if nv == 0:
        mnx = 0.0; mny = 0.0; mnz = 0.0; mxx = 0.0; mxy = 0.0; mxz = 0.0

    # BufferView 1: NORMAL (nv * 12 bytes)
    var nrm_off = pos_len
    var nrm_len = nv * 12
    for i in range(nv):
        var n = mesh.nrm[i]
        _push_f32_le(bin_data, n.x); _push_f32_le(bin_data, n.y); _push_f32_le(bin_data, n.z)

    # BufferView 2: COLOR_0 (nv * 16 bytes RGBA)
    var col_off = nrm_off + nrm_len
    var col_len = nv * 16
    for i in range(nv):
        var c = mesh.color[i]
        _push_f32_le(bin_data, c.x); _push_f32_le(bin_data, c.y); _push_f32_le(bin_data, c.z); _push_f32_le(bin_data, c.w)

    # BufferView 3: INDICES (ni * 4 bytes uint32)
    var idx_off = col_off + col_len
    var idx_len = ni * 4
    for i in range(ni):
        _push_u32_le(bin_data, UInt32(mesh.indices[i]))

    while len(bin_data) % 4 != 0:
        bin_data.append(UInt8(0))

    # Build nodes JSON: node 0 = sculpted mesh, nodes 1..K = scatter instance anchors
    var nodes_json = String('{"mesh":0,"name":"') + name + '"}'
    var scene_nodes = String("0")
    for k in range(len(mesh.instances)):
        var inst = mesh.instances[k]
        nodes_json += (
            ',{"name":"scatter_' + String(k) + '_p' + String(inst.prefab_id)
            + '","translation":[' + String(inst.pos.x) + ',' + String(inst.pos.y) + ',' + String(inst.pos.z) + ']'
            + ',"scale":[' + String(inst.scale) + ',' + String(inst.scale) + ',' + String(inst.scale) + ']}'
        )
        scene_nodes += "," + String(k + 1)

    var json_str = (
        '{"asset":{"version":"2.0","generator":"Flint Polybrush GPU"},'
        + '"scene":0,"scenes":[{"nodes":[' + scene_nodes + ']}],'
        + '"nodes":[' + nodes_json + '],'
        + '"materials":[{"pbrMetallicRoughness":{"metallicFactor":0.15,"roughnessFactor":0.65}}],'
        + '"meshes":[{"primitives":[{"mode":4,"material":0,"indices":3,"attributes":{"POSITION":0,"NORMAL":1,"COLOR_0":2}}]}],'
        + '"buffers":[{"byteLength":' + String(len(bin_data)) + '}],'
        + '"bufferViews":['
        + '{"buffer":0,"byteOffset":0,"byteLength":' + String(pos_len) + ',"target":34962},'
        + '{"buffer":0,"byteOffset":' + String(nrm_off) + ',"byteLength":' + String(nrm_len) + ',"target":34962},'
        + '{"buffer":0,"byteOffset":' + String(col_off) + ',"byteLength":' + String(col_len) + ',"target":34962},'
        + '{"buffer":0,"byteOffset":' + String(idx_off) + ',"byteLength":' + String(idx_len) + ',"target":34963}],'
        + '"accessors":['
        + '{"bufferView":0,"componentType":5126,"count":' + String(nv) + ',"type":"VEC3","min":[' + String(mnx) + ',' + String(mny) + ',' + String(mnz) + '],"max":[' + String(mxx) + ',' + String(mxy) + ',' + String(mxz) + ']},'
        + '{"bufferView":1,"componentType":5126,"count":' + String(nv) + ',"type":"VEC3"},'
        + '{"bufferView":2,"componentType":5126,"count":' + String(nv) + ',"type":"VEC4"},'
        + '{"bufferView":3,"componentType":5125,"count":' + String(ni) + ',"type":"SCALAR"}]}'
    )
    var json_bytes = List[UInt8]()
    for i in range(json_str.byte_length()):
        json_bytes.append(json_str.as_bytes()[i])
    while len(json_bytes) % 4 != 0:
        json_bytes.append(UInt8(0x20))

    var total_len = UInt32(12 + 8 + len(json_bytes) + 8 + len(bin_data))
    var out = List[UInt8]()
    _push_u32_le(out, UInt32(0x46546C67))  # "glTF"
    _push_u32_le(out, UInt32(2))
    _push_u32_le(out, total_len)
    _push_u32_le(out, UInt32(len(json_bytes)))
    _push_u32_le(out, UInt32(0x4E4F534A))  # "JSON"
    for i in range(len(json_bytes)):
        out.append(json_bytes[i])
    _push_u32_le(out, UInt32(len(bin_data)))
    _push_u32_le(out, UInt32(0x004E4942))  # "BIN\0"
    for i in range(len(bin_data)):
        out.append(bin_data[i])
    return out^
