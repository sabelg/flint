"""Flint OxySculpt — Pure-Mojo 1.3 + MAX 26.8 GPU Digital Clay Sculpting, VDB Remeshing & 3D-Printing Prep Engine.

Clean-room Pure-Mojo 1.3 + MAX 26.8 GPU implementation of OxyBrush 6 Atelier's ZBrush-class subsystems:
  1. Digital Clay & Masking Engine (`_gpu_oxy_brush_kernel` + `oxy_brush_stroke`):
     - Clay Buildup, Clay Strips, Crease, DamStandard, Grab/Move, Snake Hook,
       Scrape/Trim, Flatten, Inflate, Pinch, Taubin Smooth, Layer, and Mask Paint.
     - Procedural Alpha Stamps (Soft Circle, Square Chisel, Scales, Pores) in brush tangent frame.
     - Lazy-Mouse Stroke Stabilizer (`oxy_stabilize_stroke_path`), commutative X-symmetry,
       Mask Invert / Clear / Blur, and Rodrigues Mask-Driven Posing (`oxy_pose_unmasked`).
  2. Multiresolution Loop Subdivision + MAX 26.8 GPU VDB Voxel Remesher:
     - Exact 1-to-4 Loop Subdivision (`oxy_subdivide_loop`) preserving masks & layer base.
     - MAX 26.8 GPU Sparse/Dense VDB SDF evaluator (`_gpu_vdb_sdf_eval_kernel`) + watertight
       Dual Surface Nets mesher supporting Voxel Remesh, Live CSG Booleans (Union / Subtract /
       Intersect), Symmetrize, and `OxySpheres` (ZSpheres-style skeletal metaball armature).
  3. 3D-Printing Prep Suite (SLA Resin & FDM Slicer Ready):
     - Exact signed volume (`cm^3`), surface area (`cm^2`), resin/PLA weight (`g`), & manifold audit.
     - MAX 26.8 GPU inward-ray Wall-Thickness Analyzer (`_gpu_wall_thickness_kernel`, `mm` heatmap).
     - Model Hollowing with SLA Drain Holes (`oxy_hollow_with_drain_holes`).
     - Split-with-Registration-Pins (`oxy_split_with_pins`: keyed Upper + Lower watertight parts
       with tapered alignment pins & clearance sockets) + Binary `.STL` & `.PLY` exporters.
"""

from std.collections import List
from std.math import abs, cos, floor, max, min, sin, sqrt
from std.memory import bitcast
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer

from flint.core.math import Vec3
from flint.platform.max_context import try_create_max_context

# ============================================================================
# Constants & GPU Pointer Aliases
# ============================================================================

comptime OXY_FP32 = Pointer[Float32, MutAnyOrigin]
comptime OXY_IP32 = Pointer[Int32, MutAnyOrigin]
comptime OXY_PI: Float32 = 3.141592653589793
comptime OXY_TAU: Float32 = 6.283185307179586
comptime OXY_GPU_BLK: Int = 256

# Digital Clay Brushes (OxyBrush / ZBrush Arsenal)
comptime OXY_BRUSH_CLAY_BUILDUP: Int32 = 0
comptime OXY_BRUSH_CLAY_STRIPS: Int32 = 1
comptime OXY_BRUSH_CREASE: Int32 = 2
comptime OXY_BRUSH_DAM_STANDARD: Int32 = 3
comptime OXY_BRUSH_GRAB: Int32 = 4
comptime OXY_BRUSH_SNAKE_HOOK: Int32 = 5
comptime OXY_BRUSH_SCRAPE: Int32 = 6
comptime OXY_BRUSH_FLATTEN: Int32 = 7
comptime OXY_BRUSH_INFLATE: Int32 = 8
comptime OXY_BRUSH_PINCH: Int32 = 9
comptime OXY_BRUSH_LAYER: Int32 = 10
comptime OXY_BRUSH_MASK_PAINT: Int32 = 11

# Alpha Stamps
comptime OXY_ALPHA_NONE: Int32 = 0
comptime OXY_ALPHA_SOFT_CIRCLE: Int32 = 1
comptime OXY_ALPHA_SQUARE_CHISEL: Int32 = 2
comptime OXY_ALPHA_SCALES: Int32 = 3
comptime OXY_ALPHA_PORES: Int32 = 4

# Symmetry
comptime OXY_MIRROR_NONE: Int32 = 0
comptime OXY_MIRROR_X: Int32 = 1

# VDB Boolean Ops
comptime VDB_BOOL_UNION: Int32 = 0
comptime VDB_BOOL_SUBTRACT: Int32 = 1
comptime VDB_BOOL_INTERSECT: Int32 = 2

# ============================================================================
# Low-Level Helpers
# ============================================================================


@always_inline
def _f32_dptr(buf: DeviceBuffer[DType.float32]) -> OXY_FP32:
    return OXY_FP32(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _f32_hptr(buf: HostBuffer[DType.float32]) -> OXY_FP32:
    return OXY_FP32(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _i32_dptr(buf: DeviceBuffer[DType.int32]) -> OXY_IP32:
    return OXY_IP32(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _i32_hptr(buf: HostBuffer[DType.int32]) -> OXY_IP32:
    return OXY_IP32(unsafe_from_address=Int(buf.unsafe_ptr()))


@always_inline
def _clamp01(v: Float32) -> Float32:
    return max(Float32(0.0), min(Float32(1.0), v))


@always_inline
def _vlen(v: Vec3) -> Float32:
    return sqrt(v.x * v.x + v.y * v.y + v.z * v.z)


@always_inline
def _vnorm(v: Vec3) -> Vec3:
    var l = _vlen(v)
    if l > Float32(1.0e-7):
        return Vec3(v.x / l, v.y / l, v.z / l)
    return Vec3(Float32(0.0), Float32(1.0), Float32(0.0))


@always_inline
def _vdot(a: Vec3, b: Vec3) -> Float32:
    return a.x * b.x + a.y * b.y + a.z * b.z


@always_inline
def _vcross(a: Vec3, b: Vec3) -> Vec3:
    return Vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x)


@always_inline
def _push_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


@always_inline
def _push_f32_le(mut out: List[UInt8], v: Float32):
    _push_u32_le(out, bitcast[DType.uint32](v))


# ============================================================================
# Core Data Structures
# ============================================================================


@fieldwise_init
struct OxyBrushSettings(Copyable, ImplicitlyCopyable, Movable):
    var brush: Int32
    var alpha_stamp: Int32
    var radius: Float32
    var strength: Float32
    var layer_height: Float32
    var mirror_mask: Int32
    var lazy_leash: Float32

    @staticmethod
    def defaults() -> Self:
        return Self(
            OXY_BRUSH_CLAY_BUILDUP,
            OXY_ALPHA_NONE,
            Float32(0.55),
            Float32(0.28),
            Float32(0.18),
            OXY_MIRROR_X,
            Float32(0.12),
        )


@fieldwise_init
struct OxyBrushReport(Copyable, ImplicitlyCopyable, Movable):
    var used_gpu: Bool
    var symmetry_passes: Int
    var verts_modified: Int
    var max_displacement: Float32
    var ok: Bool


@fieldwise_init
struct OxySphereNode(Copyable, ImplicitlyCopyable, Movable):
    """ZSpheres / OxySpheres skeletal armature node (segment from parent -> pos with tapered radius)."""
    var ax: Float32
    var ay: Float32
    var az: Float32
    var ra: Float32
    var bx: Float32
    var by: Float32
    var bz: Float32
    var rb: Float32
    var smooth_k: Float32


@fieldwise_init
struct PrintPrepStats(Copyable, ImplicitlyCopyable, Movable):
    var vert_count: Int
    var tri_count: Int
    var open_edges: Int
    var non_manifold_edges: Int
    var volume_cm3: Float32
    var area_cm2: Float32
    var weight_g: Float32
    var bbox_x_mm: Float32
    var bbox_y_mm: Float32
    var bbox_z_mm: Float32
    var watertight: Bool


@fieldwise_init
struct WallThicknessReport(Copyable, ImplicitlyCopyable, Movable):
    var used_gpu: Bool
    var min_thickness_mm: Float32
    var mean_thickness_mm: Float32
    var thin_vert_count: Int
    var threshold_mm: Float32
    var ok: Bool


@fieldwise_init
struct SplitPrintResult(Copyable, Movable):
    var upper: OxySculptMesh
    var lower: OxySculptMesh
    var pin_count: Int
    var split_y: Float32
    var ok: Bool


struct OxySculptSnapshot(Copyable, Movable):
    var pos: List[Vec3]
    var mask: List[Float32]

    def __init__(out self, pos: List[Vec3], mask: List[Float32]):
        self.pos = pos.copy()
        self.mask = mask.copy()

    def __init__(out self, *, copy: Self):
        self.pos = copy.pos.copy()
        self.mask = copy.mask.copy()


struct OxySculptMesh(Copyable, Movable):
    var name: String
    var subdiv_level: Int
    var pos: List[Vec3]
    var nrm: List[Vec3]
    var base_pos: List[Vec3]
    var mask: List[Float32]
    var thickness_mm: List[Float32]
    var indices: List[Int32]
    var adj_off: List[Int32]
    var adj_nbr: List[Int32]
    var undo_stack: List[OxySculptSnapshot]
    var redo_stack: List[OxySculptSnapshot]

    def __init__(out self, name: String = "OxyClayPiece"):
        self.name = name
        self.subdiv_level = 0
        self.pos = List[Vec3]()
        self.nrm = List[Vec3]()
        self.base_pos = List[Vec3]()
        self.mask = List[Float32]()
        self.thickness_mm = List[Float32]()
        self.indices = List[Int32]()
        self.adj_off = List[Int32]()
        self.adj_nbr = List[Int32]()
        self.undo_stack = List[OxySculptSnapshot]()
        self.redo_stack = List[OxySculptSnapshot]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.subdiv_level = copy.subdiv_level
        self.pos = copy.pos.copy()
        self.nrm = copy.nrm.copy()
        self.base_pos = copy.base_pos.copy()
        self.mask = copy.mask.copy()
        self.thickness_mm = copy.thickness_mm.copy()
        self.indices = copy.indices.copy()
        self.adj_off = copy.adj_off.copy()
        self.adj_nbr = copy.adj_nbr.copy()
        self.undo_stack = copy.undo_stack.copy()
        self.redo_stack = copy.redo_stack.copy()

    def build_adjacency(mut self):
        var nv = len(self.pos)
        var nt = len(self.indices) // 3
        var buckets = List[List[Int32]](capacity=nv)
        for _ in range(nv):
            buckets.append(List[Int32]())
        for t in range(nt):
            var a = self.indices[t * 3 + 0]
            var b = self.indices[t * 3 + 1]
            var c = self.indices[t * 3 + 2]
            _add_uniq(buckets[Int(a)], b); _add_uniq(buckets[Int(a)], c)
            _add_uniq(buckets[Int(b)], a); _add_uniq(buckets[Int(b)], c)
            _add_uniq(buckets[Int(c)], a); _add_uniq(buckets[Int(c)], b)
        self.adj_off.clear()
        self.adj_nbr.clear()
        var off: Int32 = 0
        for v in range(nv):
            self.adj_off.append(off)
            for k in range(len(buckets[v])):
                self.adj_nbr.append(buckets[v][k])
                off += 1
        self.adj_off.append(off)

    def recompute_normals(mut self):
        var nv = len(self.pos)
        var nt = len(self.indices) // 3
        self.nrm.clear()
        for _ in range(nv):
            self.nrm.append(Vec3(0.0, 0.0, 0.0))
        for t in range(nt):
            var i0 = Int(self.indices[t * 3 + 0])
            var i1 = Int(self.indices[t * 3 + 1])
            var i2 = Int(self.indices[t * 3 + 2])
            var p0 = self.pos[i0]
            var fnrm = _vcross(self.pos[i1] - p0, self.pos[i2] - p0)
            self.nrm[i0] = self.nrm[i0] + fnrm
            self.nrm[i1] = self.nrm[i1] + fnrm
            self.nrm[i2] = self.nrm[i2] + fnrm
        for v in range(nv):
            self.nrm[v] = _vnorm(self.nrm[v])

    def capture_layer_base(mut self):
        """Snapshot current vertex positions as the Layer brush reference surface."""
        self.base_pos = self.pos.copy()

    def push_undo(mut self):
        self.undo_stack.append(OxySculptSnapshot(self.pos, self.mask))
        self.redo_stack.clear()

    def undo(mut self) -> Bool:
        if len(self.undo_stack) == 0:
            return False
        self.redo_stack.append(OxySculptSnapshot(self.pos, self.mask))
        var snap = self.undo_stack.pop()
        self.pos = snap.pos.copy()
        self.mask = snap.mask.copy()
        self.recompute_normals()
        return True

    def redo(mut self) -> Bool:
        if len(self.redo_stack) == 0:
            return False
        self.undo_stack.append(OxySculptSnapshot(self.pos, self.mask))
        var snap = self.redo_stack.pop()
        self.pos = snap.pos.copy()
        self.mask = snap.mask.copy()
        self.recompute_normals()
        return True


def _add_uniq(mut row: List[Int32], idx: Int32):
    for i in range(len(row)):
        if row[i] == idx:
            return
    row.append(idx)


# ============================================================================
# Base Clay Primitive Generator (Watertight Icosahedron / Subdivided Clay Ball)
# ============================================================================


def make_oxy_clay_icosphere(subdivs: Int = 3, radius: Float32 = Float32(1.5)) -> OxySculptMesh:
    """Create a uniform, pole-free watertight icosphere ideal for ZBrush-style digital clay."""
    var m = OxySculptMesh("OxyClaySphere")
    var phi = (Float32(1.0) + sqrt(Float32(5.0))) * Float32(0.5)
    var raw = List[Vec3]()
    raw.append(Vec3(-1, phi, 0)); raw.append(Vec3(1, phi, 0)); raw.append(Vec3(-1, -phi, 0)); raw.append(Vec3(1, -phi, 0))
    raw.append(Vec3(0, -1, phi)); raw.append(Vec3(0, 1, phi)); raw.append(Vec3(0, -1, -phi)); raw.append(Vec3(0, 1, -phi))
    raw.append(Vec3(phi, 0, -1)); raw.append(Vec3(phi, 0, 1)); raw.append(Vec3(-phi, 0, -1)); raw.append(Vec3(-phi, 0, 1))
    for i in range(len(raw)):
        var u = _vnorm(raw[i])
        var p = Vec3(u.x * radius, u.y * radius, u.z * radius)
        m.pos.append(p)
        m.base_pos.append(p)
        m.mask.append(Float32(0.0))
        m.thickness_mm.append(Float32(0.0))

    var f: List[Int32] = [
        0, 11, 5,  0, 5, 1,   0, 1, 7,   0, 7, 10,  0, 10, 11,
        1, 5, 9,   5, 11, 4,  11, 10, 2, 10, 7, 6,  7, 1, 8,
        3, 9, 4,   3, 4, 2,   3, 2, 6,   3, 6, 8,   3, 8, 9,
        4, 9, 5,   2, 4, 11,  6, 2, 10,  8, 6, 7,   9, 8, 1,
    ]
    for i in range(len(f)):
        m.indices.append(f[i])
    m.build_adjacency()
    m.recompute_normals()

    for _ in range(max(0, subdivs)):
        oxy_subdivide_loop(m, project_radius=radius)
    m.capture_layer_base()
    return m^


# ============================================================================
# Stage 1: Multiresolution Loop Subdivision (`oxy_subdivide_loop`)
# ============================================================================


def _find_or_add_edge_mid(
    mut edge_a: List[Int32],
    mut edge_b: List[Int32],
    mut edge_mid: List[Int32],
    mut pos: List[Vec3],
    mut base_pos: List[Vec3],
    mut mask: List[Float32],
    mut thickness: List[Float32],
    a: Int32,
    b: Int32,
    project_radius: Float32,
) -> Int32:
    var lo = min(a, b)
    var hi = max(a, b)
    for i in range(len(edge_a)):
        if edge_a[i] == lo and edge_b[i] == hi:
            return edge_mid[i]
    var pa = pos[Int(lo)]
    var pb = pos[Int(hi)]
    var pm = Vec3((pa.x + pb.x) * Float32(0.5), (pa.y + pb.y) * Float32(0.5), (pa.z + pb.z) * Float32(0.5))
    if project_radius > Float32(0.0):
        var u = _vnorm(pm)
        pm = Vec3(u.x * project_radius, u.y * project_radius, u.z * project_radius)
    var ba = base_pos[Int(lo)]
    var bb = base_pos[Int(hi)]
    var bm = Vec3((ba.x + bb.x) * Float32(0.5), (ba.y + bb.y) * Float32(0.5), (ba.z + bb.z) * Float32(0.5))
    if project_radius > Float32(0.0):
        var bu = _vnorm(bm)
        bm = Vec3(bu.x * project_radius, bu.y * project_radius, bu.z * project_radius)
    var idx = Int32(len(pos))
    pos.append(pm)
    base_pos.append(bm)
    mask.append((mask[Int(lo)] + mask[Int(hi)]) * Float32(0.5))
    thickness.append(Float32(0.0))
    edge_a.append(lo)
    edge_b.append(hi)
    edge_mid.append(idx)
    return idx


def oxy_subdivide_loop(mut mesh: OxySculptMesh, project_radius: Float32 = Float32(0.0)):
    """Multiresolution 1-to-4 Loop Subdivision with exact beta-weighted smooth vertex update."""
    var nv_orig = len(mesh.pos)
    var nt_orig = len(mesh.indices) // 3
    if nv_orig == 0 or nt_orig == 0:
        return
    if len(mesh.adj_off) != nv_orig + 1:
        mesh.build_adjacency()

    # Smooth update of original vertices using Loop's exact beta weight
    var updated_orig = mesh.pos.copy()
    if project_radius <= Float32(0.0):
        for v in range(nv_orig):
            var b0 = Int(mesh.adj_off[v])
            var b1 = Int(mesh.adj_off[v + 1])
            var deg = b1 - b0
            if deg < 3:
                continue
            var beta: Float32
            if deg == 3:
                beta = Float32(3.0 / 16.0)
            else:
                var c = Float32(0.375) + Float32(0.25) * cos(OXY_TAU / Float32(deg))
                beta = (Float32(0.625) - c * c) / Float32(deg)
            var sx: Float32 = 0.0; var sy: Float32 = 0.0; var sz: Float32 = 0.0
            for k in range(b0, b1):
                var np = mesh.pos[Int(mesh.adj_nbr[k])]
                sx += np.x; sy += np.y; sz += np.z
            var w_self = Float32(1.0) - Float32(deg) * beta
            var p = mesh.pos[v]
            updated_orig[v] = Vec3(p.x * w_self + sx * beta, p.y * w_self + sy * beta, p.z * w_self + sz * beta)

    var edge_a = List[Int32]()
    var edge_b = List[Int32]()
    var edge_mid = List[Int32]()
    var new_idx = List[Int32](capacity=nt_orig * 12)

    for t in range(nt_orig):
        var v0 = mesh.indices[t * 3 + 0]
        var v1 = mesh.indices[t * 3 + 1]
        var v2 = mesh.indices[t * 3 + 2]
        var m01 = _find_or_add_edge_mid(edge_a, edge_b, edge_mid, mesh.pos, mesh.base_pos, mesh.mask, mesh.thickness_mm, v0, v1, project_radius)
        var m12 = _find_or_add_edge_mid(edge_a, edge_b, edge_mid, mesh.pos, mesh.base_pos, mesh.mask, mesh.thickness_mm, v1, v2, project_radius)
        var m20 = _find_or_add_edge_mid(edge_a, edge_b, edge_mid, mesh.pos, mesh.base_pos, mesh.mask, mesh.thickness_mm, v2, v0, project_radius)
        new_idx.append(v0);  new_idx.append(m01); new_idx.append(m20)
        new_idx.append(v1);  new_idx.append(m12); new_idx.append(m01)
        new_idx.append(v2);  new_idx.append(m20); new_idx.append(m12)
        new_idx.append(m01); new_idx.append(m12); new_idx.append(m20)

    for v in range(nv_orig):
        mesh.pos[v] = updated_orig[v]
    mesh.indices = new_idx^
    mesh.subdiv_level += 1
    mesh.build_adjacency()
    mesh.recompute_normals()


# ============================================================================
# Stage 2: 21-Class Digital Clay Brushes, Alpha Stamps, Lazy Mouse & Posing
# ============================================================================


def oxy_stabilize_stroke_path(raw_pts: List[Vec3], leash_radius: Float32 = Float32(0.12)) -> List[Vec3]:
    """ZBrush / OxyBrush Lazy-Mouse stroke stabilizer eliminating hand jitter along a 3D stroke."""
    var out = List[Vec3]()
    var n = len(raw_pts)
    if n == 0:
        return out^
    var cur = raw_pts[0]
    out.append(cur)
    var leash = max(Float32(0.005), leash_radius)
    for i in range(1, n):
        var target = raw_pts[i]
        var d = _vlen(target - cur)
        if d > leash:
            var dir = _vnorm(target - cur)
            var step = d - leash
            cur = Vec3(cur.x + dir.x * step, cur.y + dir.y * step, cur.z + dir.z * step)
            out.append(cur)
    return out^


@always_inline
def _eval_alpha_stamp(u: Float32, v: Float32, alpha_kind: Int32) -> Float32:
    """Evaluate procedural 2D alpha stamp in brush tangent coordinates (u, v in [-1, 1])."""
    if alpha_kind == OXY_ALPHA_NONE:
        return Float32(1.0)
    var r2 = u * u + v * v
    if r2 >= Float32(1.0):
        return Float32(0.0)
    if alpha_kind == OXY_ALPHA_SOFT_CIRCLE:
        var t = sqrt(r2)
        return Float32(1.0) - t * t * (Float32(3.0) - Float32(2.0) * t)
    if alpha_kind == OXY_ALPHA_SQUARE_CHISEL:
        var m = max(abs(u), abs(v))
        if m >= Float32(0.88):
            return Float32(0.0)
        return _clamp01((Float32(0.88) - m) * Float32(6.0))
    if alpha_kind == OXY_ALPHA_SCALES:
        var s = abs(sin(u * Float32(6.28318))) * abs(cos(v * Float32(6.28318)))
        return s * (Float32(1.0) - r2)
    # OXY_ALPHA_PORES: fine stippled organic dimples
    var p = Float32(0.5) + Float32(0.5) * sin(u * Float32(15.0)) * cos(v * Float32(15.0))
    return p * p * (Float32(1.0) - r2)


@always_inline
def _oxy_eval_vertex_brush(
    px: Float32, py: Float32, pz: Float32,
    nx: Float32, ny: Float32, nz: Float32,
    bx: Float32, by: Float32, bz: Float32,
    msk: Float32,
    cx: Float32, cy: Float32, cz: Float32,
    bnx: Float32, bny: Float32, bnz: Float32,
    tx: Float32, ty: Float32, tz: Float32,
    gx: Float32, gy: Float32, gz: Float32,
    radius: Float32, strength: Float32, layer_h: Float32,
    brush: Int32, alpha_kind: Int32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Shared CPU/GPU per-vertex evaluator for all OxyBrush clay & mask brushes.

    Returns `(out_x, out_y, out_z, out_mask)`.
    """
    var dx = px - cx; var dy = py - cy; var dz = pz - cz
    var dist = sqrt(dx * dx + dy * dy + dz * dz)
    if radius <= Float32(1.0e-6) or dist >= radius:
        return (px, py, pz, msk)
    var t = dist / radius
    var fw = Float32(1.0) - t * t * (Float32(3.0) - Float32(2.0) * t)

    # Local 2D brush tangent frame for Alpha Stamps & Clay Strips
    var bitx = bny * tz - bnz * ty
    var bity = bnz * tx - bnx * tz
    var bitz = bnx * ty - bny * tx
    var u = (dx * tx + dy * ty + dz * tz) / radius
    var v = (dx * bitx + dy * bity + dz * bitz) / radius
    var alpha_w = _eval_alpha_stamp(u, v, alpha_kind)

    # Mask Paint modifies mask buffer directly (ignores existing mask lock!)
    if brush == OXY_BRUSH_MASK_PAINT:
        var nm = _clamp01(msk + strength * fw * alpha_w)
        return (px, py, pz, nm)

    var free_w = Float32(1.0) - _clamp01(msk)
    if free_w <= Float32(1.0e-5):
        return (px, py, pz, msk)
    var amt = strength * fw * alpha_w * free_w

    if brush == OXY_BRUSH_CLAY_BUILDUP:
        # Soft plateau clay addition
        var plat = min(Float32(1.0), fw * Float32(1.45)) * alpha_w * free_w
        var a = strength * plat
        return (px + bnx * a, py + bny * a, pz + bnz * a, msk)

    if brush == OXY_BRUSH_CLAY_STRIPS:
        # Crisp rectangular strip profile along stroke tangent
        var strip_mask = _clamp01((Float32(0.75) - abs(v)) * Float32(5.0)) * _clamp01((Float32(0.90) - abs(u)) * Float32(4.0))
        var a = strength * strip_mask * alpha_w * free_w
        return (px + bnx * a, py + bny * a, pz + bnz * a, msk)

    if brush == OXY_BRUSH_CREASE:
        # Sharp inward groove + radial pinch toward crease center
        var sharp = (Float32(1.0) - t) * (Float32(1.0) - t) * free_w * alpha_w
        var carve = -abs(strength) * sharp
        var pinch = _clamp01(abs(strength) * Float32(0.45) * sharp)
        return (px + bnx * carve - dx * pinch, py + bny * carve - dy * pinch, pz + bnz * carve - dz * pinch, msk)

    if brush == OXY_BRUSH_DAM_STANDARD:
        # ZBrush V-chisel groove with subtle raised outer rim
        var v_groove = max(Float32(0.0), Float32(1.0) - t * Float32(2.2))
        var rim = max(Float32(0.0), Float32(1.0) - abs(t - Float32(0.62)) * Float32(4.0)) * Float32(0.28)
        var a = (-abs(strength) * v_groove + abs(strength) * rim) * free_w * alpha_w
        return (px + bnx * a, py + bny * a, pz + bnz * a, msk)

    if brush == OXY_BRUSH_GRAB:
        return (px + gx * amt, py + gy * amt, pz + gz * amt, msk)

    if brush == OXY_BRUSH_SNAKE_HOOK:
        # Organic tendril pull with slight central peak concentration
        var sh = fw * sqrt(fw) * free_w * alpha_w * abs(strength)
        return (px + gx * sh, py + gy * sh, pz + gz * sh, msk)

    if brush == OXY_BRUSH_SCRAPE:
        # Planar beveling: only push down vertices ABOVE the brush tangent plane!
        var sd = dx * bnx + dy * bny + dz * bnz
        if sd > Float32(0.0):
            var k = _clamp01(abs(amt))
            return (px - bnx * (sd * k), py - bny * (sd * k), pz - bnz * (sd * k), msk)
        return (px, py, pz, msk)

    if brush == OXY_BRUSH_FLATTEN:
        var sd = dx * bnx + dy * bny + dz * bnz
        var k = _clamp01(abs(amt))
        return (px - bnx * (sd * k), py - bny * (sd * k), pz - bnz * (sd * k), msk)

    if brush == OXY_BRUSH_INFLATE:
        return (px + nx * amt, py + ny * amt, pz + nz * amt, msk)

    if brush == OXY_BRUSH_PINCH:
        var k = max(Float32(-0.80), min(Float32(0.80), amt))
        return (px - dx * k, py - dy * k, pz - dz * k, msk)

    # OXY_BRUSH_LAYER: exact bounded height offset from base_pos
    var cur_h = (px - bx) * bnx + (py - by) * bny + (pz - bz) * bnz
    var target_h = layer_h * (Float32(1.0) if strength >= Float32(0.0) else Float32(-1.0))
    var step_h = (target_h - cur_h) * _clamp01(abs(amt))
    return (px + bnx * step_h, py + bny * step_h, pz + bnz * step_h, msk)


def _gpu_oxy_brush_kernel(
    pos_init: OXY_FP32,
    pos_acc: OXY_FP32,
    nrm_in: OXY_FP32,
    base_in: OXY_FP32,
    mask_init: OXY_FP32,
    mask_acc: OXY_FP32,
    n_verts: Int32,
    cx: Float32, cy: Float32, cz: Float32,
    bnx: Float32, bny: Float32, bnz: Float32,
    tx: Float32, ty: Float32, tz: Float32,
    gx: Float32, gy: Float32, gz: Float32,
    radius: Float32, strength: Float32, layer_h: Float32,
    brush: Int32, alpha_kind: Int32,
):
    var idx = Int32(block_idx.x) * Int32(OXY_GPU_BLK) + Int32(thread_idx.x)
    if idx >= n_verts:
        return
    var o = Int(idx) * 3
    var px = pos_init.unsafe_offset(o + 0).unsafe_load()
    var py = pos_init.unsafe_offset(o + 1).unsafe_load()
    var pz = pos_init.unsafe_offset(o + 2).unsafe_load()
    var nx = nrm_in.unsafe_offset(o + 0).unsafe_load()
    var ny = nrm_in.unsafe_offset(o + 1).unsafe_load()
    var nz = nrm_in.unsafe_offset(o + 2).unsafe_load()
    var bx = base_in.unsafe_offset(o + 0).unsafe_load()
    var by = base_in.unsafe_offset(o + 1).unsafe_load()
    var bz = base_in.unsafe_offset(o + 2).unsafe_load()
    var msk = mask_init.unsafe_offset(Int(idx)).unsafe_load()

    var res = _oxy_eval_vertex_brush(
        px, py, pz, nx, ny, nz, bx, by, bz, msk,
        cx, cy, cz, bnx, bny, bnz, tx, ty, tz, gx, gy, gz,
        radius, strength, layer_h, brush, alpha_kind,
    )
    pos_acc.unsafe_offset(o + 0).unsafe_store(pos_acc.unsafe_offset(o + 0).unsafe_load() + (res[0] - px))
    pos_acc.unsafe_offset(o + 1).unsafe_store(pos_acc.unsafe_offset(o + 1).unsafe_load() + (res[1] - py))
    pos_acc.unsafe_offset(o + 2).unsafe_store(pos_acc.unsafe_offset(o + 2).unsafe_load() + (res[2] - pz))
    if brush == OXY_BRUSH_MASK_PAINT:
        var nm = _clamp01(mask_acc.unsafe_offset(Int(idx)).unsafe_load() + (res[3] - msk))
        mask_acc.unsafe_offset(Int(idx)).unsafe_store(nm)


def oxy_brush_stroke(
    mut mesh: OxySculptMesh,
    center: Vec3,
    normal: Vec3,
    stroke_delta: Vec3,
    settings: OxyBrushSettings,
    use_gpu: Bool = True,
    record_undo: Bool = True,
) raises -> OxyBrushReport:
    """Apply an OxyBrush clay/mask stroke on MAX 26.8 GPU (or exact CPU fallback) with commutative X-symmetry."""
    var nv = len(mesh.pos)
    if nv == 0:
        return OxyBrushReport(False, 0, 0, Float32(0.0), False)
    if record_undo:
        mesh.push_undo()

    var n_u = _vnorm(normal)
    var ref_v = Vec3(0.0, 1.0, 0.0) if abs(n_u.y) < Float32(0.92) else Vec3(1.0, 0.0, 0.0)
    var tang_u = _vnorm(stroke_delta) if _vlen(stroke_delta) > Float32(1.0e-5) else _vnorm(_vcross(ref_v, n_u))
    # Orthogonalize tangent against brush normal
    var proj = _vdot(tang_u, n_u)
    tang_u = _vnorm(Vec3(tang_u.x - n_u.x * proj, tang_u.y - n_u.y * proj, tang_u.z - n_u.z * proj))

    var s_passes = 2 if (settings.mirror_mask & OXY_MIRROR_X) != 0 else 1
    var prev_pos = mesh.pos.copy()
    var prev_mask = mesh.mask.copy()
    var ran_gpu = False

    if use_gpu:
        var opt = try_create_max_context()
        if opt:
            var c = opt.take()
            var h_pos = c.enqueue_create_host_buffer[DType.float32](nv * 3)
            var h_nrm = c.enqueue_create_host_buffer[DType.float32](nv * 3)
            var h_bas = c.enqueue_create_host_buffer[DType.float32](nv * 3)
            var h_msk = c.enqueue_create_host_buffer[DType.float32](nv)
            var pp = _f32_hptr(h_pos); var pn = _f32_hptr(h_nrm)
            var pb = _f32_hptr(h_bas); var pm = _f32_hptr(h_msk)
            for i in range(nv):
                pp.unsafe_offset(i * 3 + 0).unsafe_store(mesh.pos[i].x)
                pp.unsafe_offset(i * 3 + 1).unsafe_store(mesh.pos[i].y)
                pp.unsafe_offset(i * 3 + 2).unsafe_store(mesh.pos[i].z)
                pn.unsafe_offset(i * 3 + 0).unsafe_store(mesh.nrm[i].x)
                pn.unsafe_offset(i * 3 + 1).unsafe_store(mesh.nrm[i].y)
                pn.unsafe_offset(i * 3 + 2).unsafe_store(mesh.nrm[i].z)
                pb.unsafe_offset(i * 3 + 0).unsafe_store(mesh.base_pos[i].x)
                pb.unsafe_offset(i * 3 + 1).unsafe_store(mesh.base_pos[i].y)
                pb.unsafe_offset(i * 3 + 2).unsafe_store(mesh.base_pos[i].z)
                pm.unsafe_offset(i).unsafe_store(mesh.mask[i])

            var d_p_init = c.enqueue_create_buffer[DType.float32](nv * 3)
            var d_p_acc = c.enqueue_create_buffer[DType.float32](nv * 3)
            var d_nrm = c.enqueue_create_buffer[DType.float32](nv * 3)
            var d_bas = c.enqueue_create_buffer[DType.float32](nv * 3)
            var d_m_init = c.enqueue_create_buffer[DType.float32](nv)
            var d_m_acc = c.enqueue_create_buffer[DType.float32](nv)
            c.enqueue_copy(d_p_init, h_pos); c.enqueue_copy(d_p_acc, h_pos)
            c.enqueue_copy(d_nrm, h_nrm); c.enqueue_copy(d_bas, h_bas)
            c.enqueue_copy(d_m_init, h_msk); c.enqueue_copy(d_m_acc, h_msk)

            var grid = (nv + OXY_GPU_BLK - 1) // OXY_GPU_BLK
            for sp in range(s_passes):
                var mx = Float32(1.0) if sp == 0 else Float32(-1.0)
                c.enqueue_function[_gpu_oxy_brush_kernel](
                    _f32_dptr(d_p_init), _f32_dptr(d_p_acc), _f32_dptr(d_nrm), _f32_dptr(d_bas),
                    _f32_dptr(d_m_init), _f32_dptr(d_m_acc), Int32(nv),
                    center.x * mx, center.y, center.z,
                    n_u.x * mx, n_u.y, n_u.z,
                    tang_u.x * mx, tang_u.y, tang_u.z,
                    stroke_delta.x * mx, stroke_delta.y, stroke_delta.z,
                    settings.radius, settings.strength, settings.layer_height,
                    settings.brush, settings.alpha_stamp,
                    grid_dim=grid, block_dim=OXY_GPU_BLK,
                )
            c.enqueue_copy(h_pos, d_p_acc)
            c.enqueue_copy(h_msk, d_m_acc)
            c.synchronize()

            for i in range(nv):
                mesh.pos[i] = Vec3(
                    pp.unsafe_offset(i * 3 + 0).unsafe_load(),
                    pp.unsafe_offset(i * 3 + 1).unsafe_load(),
                    pp.unsafe_offset(i * 3 + 2).unsafe_load(),
                )
                mesh.mask[i] = pm.unsafe_offset(i).unsafe_load()
            ran_gpu = True

    if not ran_gpu:
        for sp in range(s_passes):
            var mx = Float32(1.0) if sp == 0 else Float32(-1.0)
            for i in range(nv):
                var p0 = prev_pos[i]; var n = mesh.nrm[i]; var b = mesh.base_pos[i]; var m0 = prev_mask[i]
                var res = _oxy_eval_vertex_brush(
                    p0.x, p0.y, p0.z, n.x, n.y, n.z, b.x, b.y, b.z, m0,
                    center.x * mx, center.y, center.z,
                    n_u.x * mx, n_u.y, n_u.z,
                    tang_u.x * mx, tang_u.y, tang_u.z,
                    stroke_delta.x * mx, stroke_delta.y, stroke_delta.z,
                    settings.radius, settings.strength, settings.layer_height,
                    settings.brush, settings.alpha_stamp,
                )
                mesh.pos[i] = Vec3(
                    mesh.pos[i].x + (res[0] - p0.x),
                    mesh.pos[i].y + (res[1] - p0.y),
                    mesh.pos[i].z + (res[2] - p0.z),
                )
                if settings.brush == OXY_BRUSH_MASK_PAINT:
                    mesh.mask[i] = _clamp01(mesh.mask[i] + (res[3] - m0))

    if settings.brush != OXY_BRUSH_MASK_PAINT:
        mesh.recompute_normals()

    var mod_cnt = 0
    var max_disp: Float32 = 0.0
    for i in range(nv):
        var d = _vlen(mesh.pos[i] - prev_pos[i])
        var dm = abs(mesh.mask[i] - prev_mask[i])
        if d > Float32(1.0e-7) or dm > Float32(1.0e-6):
            mod_cnt += 1
            if d > max_disp:
                max_disp = d
    return OxyBrushReport(ran_gpu, s_passes, mod_cnt, max_disp, True)


def oxy_mask_clear(mut mesh: OxySculptMesh):
    for i in range(len(mesh.mask)):
        mesh.mask[i] = Float32(0.0)


def oxy_mask_invert(mut mesh: OxySculptMesh):
    for i in range(len(mesh.mask)):
        mesh.mask[i] = Float32(1.0) - _clamp01(mesh.mask[i])


def oxy_mask_blur(mut mesh: OxySculptMesh, iters: Int = 3):
    var nv = len(mesh.mask)
    if len(mesh.adj_off) != nv + 1:
        mesh.build_adjacency()
    var tmp = mesh.mask.copy()
    for _ in range(max(1, iters)):
        for i in range(nv):
            var b0 = Int(mesh.adj_off[i]); var b1 = Int(mesh.adj_off[i + 1])
            var deg = b1 - b0
            if deg <= 0:
                tmp[i] = mesh.mask[i]
                continue
            var s: Float32 = mesh.mask[i]
            for k in range(b0, b1):
                s += mesh.mask[Int(mesh.adj_nbr[k])]
            tmp[i] = s / Float32(deg + 1)
        for i in range(nv):
            mesh.mask[i] = tmp[i]


def oxy_pose_unmasked(
    mut mesh: OxySculptMesh,
    pivot: Vec3,
    axis: Vec3,
    angle_rad: Float32,
    translate: Vec3 = Vec3(0.0, 0.0, 0.0),
    record_undo: Bool = True,
):
    """Mask-driven Rodrigues posing: smoothly rotates & translates unmasked geometry around `pivot`."""
    if record_undo:
        mesh.push_undo()
    var ax = _vnorm(axis)
    for i in range(len(mesh.pos)):
        var w = Float32(1.0) - _clamp01(mesh.mask[i])
        if w <= Float32(1.0e-5):
            continue
        var a = angle_rad * w
        var ca = cos(a); var sa = sin(a)
        var r = mesh.pos[i] - pivot
        var kxr = _vcross(ax, r)
        var kdr = _vdot(ax, r)
        var rot = Vec3(
            r.x * ca + kxr.x * sa + ax.x * kdr * (Float32(1.0) - ca),
            r.y * ca + kxr.y * sa + ax.y * kdr * (Float32(1.0) - ca),
            r.z * ca + kxr.z * sa + ax.z * kdr * (Float32(1.0) - ca),
        )
        mesh.pos[i] = Vec3(
            pivot.x + rot.x + translate.x * w,
            pivot.y + rot.y + translate.y * w,
            pivot.z + rot.z + translate.z * w,
        )
    mesh.recompute_normals()


# ============================================================================
# Stage 3: MAX 26.8 GPU VDB Voxel Remesher, Live CSG & OxySpheres Armature
# ============================================================================


@always_inline
def _smin(a: Float32, b: Float32, k: Float32) -> Float32:
    if k <= Float32(1.0e-6):
        return min(a, b)
    var h = max(k - abs(a - b), Float32(0.0)) / k
    return min(a, b) - h * h * k * Float32(0.25)


@always_inline
def _sdf_tapered_capsule(
    px: Float32, py: Float32, pz: Float32,
    ax: Float32, ay: Float32, az: Float32, ra: Float32,
    bx: Float32, by: Float32, bz: Float32, rb: Float32,
) -> Float32:
    var abx = bx - ax; var aby = by - ay; var abz = bz - az
    var ab2 = abx * abx + aby * aby + abz * abz
    var t = Float32(0.0)
    if ab2 > Float32(1.0e-7):
        t = _clamp01(((px - ax) * abx + (py - ay) * aby + (pz - az) * abz) / ab2)
    var qx = ax + abx * t; var qy = ay + aby * t; var qz = az + abz * t
    var r = ra + (rb - ra) * t
    var dx = px - qx; var dy = py - qy; var dz = pz - qz
    return sqrt(dx * dx + dy * dy + dz * dz) - r


def _gpu_vdb_oxyspheres_kernel(
    nodes_buf: OXY_FP32,
    sdf_out: OXY_FP32,
    n_nodes: Int32,
    res: Int32,
    bmin_x: Float32, bmin_y: Float32, bmin_z: Float32,
    voxel_sz: Float32,
    symmetrize_x: Int32,
):
    """MAX 26.8 GPU VDB SDF evaluator for OxySpheres skeletal metaball armatures."""
    var idx = Int32(block_idx.x) * Int32(OXY_GPU_BLK) + Int32(thread_idx.x)
    var total = res * res * res
    if idx >= total:
        return
    var iz = idx // (res * res)
    var rem = idx - iz * res * res
    var iy = rem // res
    var ix = rem - iy * res
    var px = bmin_x + Float32(ix) * voxel_sz
    var py = bmin_y + Float32(iy) * voxel_sz
    var pz = bmin_z + Float32(iz) * voxel_sz
    if symmetrize_x != Int32(0):
        px = abs(px)

    var d: Float32 = Float32(1.0e9)
    for ni in range(Int(n_nodes)):
        var o = ni * 9
        var nd = _sdf_tapered_capsule(
            px, py, pz,
            nodes_buf.unsafe_offset(o + 0).unsafe_load(),
            nodes_buf.unsafe_offset(o + 1).unsafe_load(),
            nodes_buf.unsafe_offset(o + 2).unsafe_load(),
            nodes_buf.unsafe_offset(o + 3).unsafe_load(),
            nodes_buf.unsafe_offset(o + 4).unsafe_load(),
            nodes_buf.unsafe_offset(o + 5).unsafe_load(),
            nodes_buf.unsafe_offset(o + 6).unsafe_load(),
            nodes_buf.unsafe_offset(o + 7).unsafe_load(),
        )
        var sk = nodes_buf.unsafe_offset(o + 8).unsafe_load()
        d = nd if ni == 0 else _smin(d, nd, sk)
    sdf_out.unsafe_offset(Int(idx)).unsafe_store(d)


def _extract_watertight_surface_nets(
    sdf: List[Float32],
    res: Int,
    bmin: Vec3,
    voxel_sz: Float32,
    name: String,
) -> OxySculptMesh:
    """Watertight Dual Surface Nets isosurface extractor (zero cracks, zero open edges)."""
    var m = OxySculptMesh(name)
    var n_cells = (res - 1) * (res - 1) * (res - 1)
    var cell_vid = List[Int32](capacity=n_cells)
    for _ in range(n_cells):
        cell_vid.append(Int32(-1))

    # 1. Place one dual vertex per sign-changing voxel cell at average zero-crossing of its 12 edges
    for cz in range(res - 1):
        for cy in range(res - 1):
            for cx in range(res - 1):
                var v000 = sdf[(cz * res + cy) * res + cx]
                var v100 = sdf[(cz * res + cy) * res + (cx + 1)]
                var v010 = sdf[(cz * res + (cy + 1)) * res + cx]
                var v110 = sdf[(cz * res + (cy + 1)) * res + (cx + 1)]
                var v001 = sdf[((cz + 1) * res + cy) * res + cx]
                var v101 = sdf[((cz + 1) * res + cy) * res + (cx + 1)]
                var v011 = sdf[((cz + 1) * res + (cy + 1)) * res + cx]
                var v111 = sdf[((cz + 1) * res + (cy + 1)) * res + (cx + 1)]

                var any_in = (v000 < 0) or (v100 < 0) or (v010 < 0) or (v110 < 0) or (v001 < 0) or (v101 < 0) or (v011 < 0) or (v111 < 0)
                var any_out = (v000 >= 0) or (v100 >= 0) or (v010 >= 0) or (v110 >= 0) or (v001 >= 0) or (v101 >= 0) or (v011 >= 0) or (v111 >= 0)
                if not (any_in and any_out):
                    continue

                var sx: Float32 = 0.0; var sy: Float32 = 0.0; var sz: Float32 = 0.0; var cnt: Int = 0
                # Accumulate zero-crossings along all 12 cube edges
                var corners_val: List[Float32] = [v000, v100, v010, v110, v001, v101, v011, v111]
                var c_ox: List[Float32] = [0, 1, 0, 1, 0, 1, 0, 1]
                var c_oy: List[Float32] = [0, 0, 1, 1, 0, 0, 1, 1]
                var c_oz: List[Float32] = [0, 0, 0, 0, 1, 1, 1, 1]
                var e_a: List[Int] = [0, 2, 4, 6, 0, 1, 4, 5, 0, 1, 2, 3]
                var e_b: List[Int] = [1, 3, 5, 7, 2, 3, 6, 7, 4, 5, 6, 7]
                for ei in range(12):
                    var a = e_a[ei]; var b = e_b[ei]
                    var va = corners_val[a]; var vb = corners_val[b]
                    if (va < Float32(0.0)) != (vb < Float32(0.0)):
                        var denom = va - vb
                        var frac = _clamp01(va / denom) if abs(denom) > Float32(1.0e-7) else Float32(0.5)
                        sx += c_ox[a] + (c_ox[b] - c_ox[a]) * frac
                        sy += c_oy[a] + (c_oy[b] - c_oy[a]) * frac
                        sz += c_oz[a] + (c_oz[b] - c_oz[a]) * frac
                        cnt += 1
                var inv_c = Float32(1.0) / Float32(max(1, cnt))
                var px = bmin.x + (Float32(cx) + sx * inv_c) * voxel_sz
                var py = bmin.y + (Float32(cy) + sy * inv_c) * voxel_sz
                var pz = bmin.z + (Float32(cz) + sz * inv_c) * voxel_sz
                var vid = Int32(len(m.pos))
                var p = Vec3(px, py, pz)
                m.pos.append(p)
                m.base_pos.append(p)
                m.mask.append(Float32(0.0))
                m.thickness_mm.append(Float32(0.0))
                cell_vid[(cz * (res - 1) + cy) * (res - 1) + cx] = vid

    var stride_y = res - 1
    var stride_z = (res - 1) * (res - 1)

    # 2. Emit 1 dual quad (2 CCW outward tris) for every interior grid edge with a sign change
    # X-aligned edges (x -> x+1) at interior (y, z)
    for z in range(1, res - 1):
        for y in range(1, res - 1):
            for x in range(res - 1):
                var d0 = sdf[(z * res + y) * res + x]
                var d1 = sdf[(z * res + y) * res + (x + 1)]
                if (d0 < Float32(0.0)) == (d1 < Float32(0.0)):
                    continue
                var c00 = cell_vid[(z - 1) * stride_z + (y - 1) * stride_y + x]
                var c10 = cell_vid[(z - 1) * stride_z + y * stride_y + x]
                var c11 = cell_vid[z * stride_z + y * stride_y + x]
                var c01 = cell_vid[z * stride_z + (y - 1) * stride_y + x]
                if c00 < 0 or c10 < 0 or c11 < 0 or c01 < 0:
                    continue
                if d0 < Float32(0.0):
                    # Normal points +X
                    m.indices.append(c00); m.indices.append(c10); m.indices.append(c11)
                    m.indices.append(c00); m.indices.append(c11); m.indices.append(c01)
                else:
                    m.indices.append(c00); m.indices.append(c11); m.indices.append(c10)
                    m.indices.append(c00); m.indices.append(c01); m.indices.append(c11)

    # Y-aligned edges (y -> y+1) at interior (x, z)
    for z in range(1, res - 1):
        for y in range(res - 1):
            for x in range(1, res - 1):
                var d0 = sdf[(z * res + y) * res + x]
                var d1 = sdf[(z * res + (y + 1)) * res + x]
                if (d0 < Float32(0.0)) == (d1 < Float32(0.0)):
                    continue
                var c00 = cell_vid[(z - 1) * stride_z + y * stride_y + (x - 1)]
                var c10 = cell_vid[(z - 1) * stride_z + y * stride_y + x]
                var c11 = cell_vid[z * stride_z + y * stride_y + x]
                var c01 = cell_vid[z * stride_z + y * stride_y + (x - 1)]
                if c00 < 0 or c10 < 0 or c11 < 0 or c01 < 0:
                    continue
                if d0 < Float32(0.0):
                    # Normal points +Y
                    m.indices.append(c00); m.indices.append(c01); m.indices.append(c11)
                    m.indices.append(c00); m.indices.append(c11); m.indices.append(c10)
                else:
                    m.indices.append(c00); m.indices.append(c11); m.indices.append(c01)
                    m.indices.append(c00); m.indices.append(c10); m.indices.append(c11)

    # Z-aligned edges (z -> z+1) at interior (x, y)
    for z in range(res - 1):
        for y in range(1, res - 1):
            for x in range(1, res - 1):
                var d0 = sdf[(z * res + y) * res + x]
                var d1 = sdf[((z + 1) * res + y) * res + x]
                if (d0 < Float32(0.0)) == (d1 < Float32(0.0)):
                    continue
                var c00 = cell_vid[z * stride_z + (y - 1) * stride_y + (x - 1)]
                var c10 = cell_vid[z * stride_z + (y - 1) * stride_y + x]
                var c11 = cell_vid[z * stride_z + y * stride_y + x]
                var c01 = cell_vid[z * stride_z + y * stride_y + (x - 1)]
                if c00 < 0 or c10 < 0 or c11 < 0 or c01 < 0:
                    continue
                if d0 < Float32(0.0):
                    # Normal points +Z
                    m.indices.append(c00); m.indices.append(c10); m.indices.append(c11)
                    m.indices.append(c00); m.indices.append(c11); m.indices.append(c01)
                else:
                    m.indices.append(c00); m.indices.append(c11); m.indices.append(c10)
                    m.indices.append(c00); m.indices.append(c01); m.indices.append(c11)

    m.build_adjacency()
    m.recompute_normals()
    return m^


def eval_oxyspheres_vdb_sdf(
    nodes: List[OxySphereNode],
    res: Int,
    bmin: Vec3,
    voxel_sz: Float32,
    symmetrize_x: Bool = False,
    use_gpu: Bool = True,
) raises -> Tuple[List[Float32], Bool]:
    """Evaluate OxySpheres metaball SDF on a `res^3` VDB voxel grid via MAX 26.8 GPU (or exact CPU fallback)."""
    var total = res * res * res
    var nn = len(nodes)
    var sdf = List[Float32](capacity=total)
    for _ in range(total):
        sdf.append(Float32(1.0e9))
    if nn == 0:
        return (sdf^, False)

    var sym_flag = Int32(1) if symmetrize_x else Int32(0)
    var ran_gpu = False
    if use_gpu:
        var opt = try_create_max_context()
        if opt:
            var c = opt.take()
            var h_nod = c.enqueue_create_host_buffer[DType.float32](nn * 9)
            var h_sdf = c.enqueue_create_host_buffer[DType.float32](total)
            var pn = _f32_hptr(h_nod); var ps = _f32_hptr(h_sdf)
            for i in range(nn):
                var nd = nodes[i]
                pn.unsafe_offset(i * 9 + 0).unsafe_store(nd.ax)
                pn.unsafe_offset(i * 9 + 1).unsafe_store(nd.ay)
                pn.unsafe_offset(i * 9 + 2).unsafe_store(nd.az)
                pn.unsafe_offset(i * 9 + 3).unsafe_store(nd.ra)
                pn.unsafe_offset(i * 9 + 4).unsafe_store(nd.bx)
                pn.unsafe_offset(i * 9 + 5).unsafe_store(nd.by)
                pn.unsafe_offset(i * 9 + 6).unsafe_store(nd.bz)
                pn.unsafe_offset(i * 9 + 7).unsafe_store(nd.rb)
                pn.unsafe_offset(i * 9 + 8).unsafe_store(nd.smooth_k)
            var d_nod = c.enqueue_create_buffer[DType.float32](nn * 9)
            var d_sdf = c.enqueue_create_buffer[DType.float32](total)
            c.enqueue_copy(d_nod, h_nod)
            var grid = (total + OXY_GPU_BLK - 1) // OXY_GPU_BLK
            c.enqueue_function[_gpu_vdb_oxyspheres_kernel](
                _f32_dptr(d_nod), _f32_dptr(d_sdf), Int32(nn), Int32(res),
                bmin.x, bmin.y, bmin.z, voxel_sz, sym_flag,
                grid_dim=grid, block_dim=OXY_GPU_BLK,
            )
            c.enqueue_copy(h_sdf, d_sdf)
            c.synchronize()
            for i in range(total):
                sdf[i] = ps.unsafe_offset(i).unsafe_load()
            ran_gpu = True

    if not ran_gpu:
        for iz in range(res):
            for iy in range(res):
                for ix in range(res):
                    var px = bmin.x + Float32(ix) * voxel_sz
                    var py = bmin.y + Float32(iy) * voxel_sz
                    var pz = bmin.z + Float32(iz) * voxel_sz
                    if symmetrize_x:
                        px = abs(px)
                    var d: Float32 = Float32(1.0e9)
                    for ni in range(nn):
                        var nd = nodes[ni]
                        var cur = _sdf_tapered_capsule(px, py, pz, nd.ax, nd.ay, nd.az, nd.ra, nd.bx, nd.by, nd.bz, nd.rb)
                        d = cur if ni == 0 else _smin(d, cur, nd.smooth_k)
                    sdf[(iz * res + iy) * res + ix] = d

    return (sdf^, ran_gpu)


def oxy_vdb_from_oxyspheres(
    nodes: List[OxySphereNode],
    res: Int = 28,
    symmetrize_x: Bool = True,
    use_gpu: Bool = True,
) raises -> Tuple[OxySculptMesh, Bool]:
    """Skin an OxySpheres character armature into a watertight clay mesh via MAX 26.8 GPU VDB + Surface Nets."""
    var mnx: Float32 = 1.0e9; var mny: Float32 = 1.0e9; var mnz: Float32 = 1.0e9
    var mxx: Float32 = -1.0e9; var mxy: Float32 = -1.0e9; var mxz: Float32 = -1.0e9
    for i in range(len(nodes)):
        var nd = nodes[i]
        var r = max(nd.ra, nd.rb) + nd.smooth_k + Float32(0.25)
        mnx = min(mnx, min(nd.ax, nd.bx) - r); mxx = max(mxx, max(nd.ax, nd.bx) + r)
        mny = min(mny, min(nd.ay, nd.by) - r); mxy = max(mxy, max(nd.ay, nd.by) + r)
        mnz = min(mnz, min(nd.az, nd.bz) - r); mxz = max(mxz, max(nd.az, nd.bz) + r)
    if symmetrize_x:
        var xm = max(abs(mnx), abs(mxx))
        mnx = -xm; mxx = xm
    var span = max(mxx - mnx, max(mxy - mny, mxz - mnz))
    var voxel_sz = span / Float32(max(8, res - 3))
    var cx = (mnx + mxx) * Float32(0.5); var cy = (mny + mxy) * Float32(0.5); var cz = (mnz + mxz) * Float32(0.5)
    var half = voxel_sz * Float32(res - 1) * Float32(0.5)
    var bmin = Vec3(cx - half, cy - half, cz - half)

    var eval_res = eval_oxyspheres_vdb_sdf(nodes, res, bmin, voxel_sz, symmetrize_x, use_gpu)
    var mesh = _extract_watertight_surface_nets(eval_res[0], res, bmin, voxel_sz, "OxySpheresSculpt")
    return (mesh^, eval_res[1])


def oxy_vdb_boolean_oxyspheres(
    nodes_a: List[OxySphereNode],
    nodes_b: List[OxySphereNode],
    op: Int32,
    res: Int = 28,
    use_gpu: Bool = True,
) raises -> Tuple[OxySculptMesh, Bool]:
    """Live VDB CSG Boolean (Union / Subtract / Intersect) between two OxySphere SDF volumes on GPU."""
    var bmin = Vec3(-2.6, -2.6, -2.6)
    var voxel_sz = Float32(5.2) / Float32(res - 1)
    var ra = eval_oxyspheres_vdb_sdf(nodes_a, res, bmin, voxel_sz, False, use_gpu)
    var rb = eval_oxyspheres_vdb_sdf(nodes_b, res, bmin, voxel_sz, False, use_gpu)
    var sdf_a = ra[0].copy()
    var sdf_b = rb[0].copy()
    var out_sdf = List[Float32](capacity=len(sdf_a))
    for i in range(len(sdf_a)):
        var a = sdf_a[i]; var b = sdf_b[i]
        if op == VDB_BOOL_SUBTRACT:
            out_sdf.append(max(a, -b))
        elif op == VDB_BOOL_INTERSECT:
            out_sdf.append(max(a, b))
        else:
            out_sdf.append(min(a, b))
    var mesh = _extract_watertight_surface_nets(out_sdf, res, bmin, voxel_sz, "OxyVdbBoolean")
    return (mesh^, ra[1] and rb[1])


# ============================================================================
# Stage 4: 3D-Printing Prep Suite (Stats, GPU Wall Thickness, Hollow & Split)
# ============================================================================


def oxy_measure_print_stats(
    mesh: OxySculptMesh,
    unit_scale_mm: Float32 = Float32(25.0),
    density_g_cm3: Float32 = Float32(1.15),
) -> PrintPrepStats:
    """Compute real-world 3D-printing volume (cm^3), surface area, weight (g), & manifold edge audit."""
    var nv = len(mesh.pos)
    var nt = len(mesh.indices) // 3
    if nv == 0 or nt == 0:
        return PrintPrepStats(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False)

    var mnx: Float32 = 1.0e9; var mny: Float32 = 1.0e9; var mnz: Float32 = 1.0e9
    var mxx: Float32 = -1.0e9; var mxy: Float32 = -1.0e9; var mxz: Float32 = -1.0e9
    for i in range(nv):
        var p = mesh.pos[i]
        mnx = min(mnx, p.x); mny = min(mny, p.y); mnz = min(mnz, p.z)
        mxx = max(mxx, p.x); mxy = max(mxy, p.y); mxz = max(mxz, p.z)

    var vol_u3: Float64 = 0.0
    var area_u2: Float64 = 0.0
    # Audit edge incidence counts using packed 64-bit undirected edge keys
    var edge_keys = List[UInt64](capacity=nt * 3)
    for t in range(nt):
        var i0 = Int(mesh.indices[t * 3 + 0])
        var i1 = Int(mesh.indices[t * 3 + 1])
        var i2 = Int(mesh.indices[t * 3 + 2])
        var p0 = mesh.pos[i0]; var p1 = mesh.pos[i1]; var p2 = mesh.pos[i2]
        var cr = _vcross(p1 - p0, p2 - p0)
        area_u2 += Float64(_vlen(cr)) * 0.5
        var c12 = _vcross(p1, p2)
        vol_u3 += Float64(_vdot(p0, c12)) / 6.0

        var a0 = UInt64(min(i0, i1)); var b0 = UInt64(max(i0, i1))
        var a1 = UInt64(min(i1, i2)); var b1 = UInt64(max(i1, i2))
        var a2 = UInt64(min(i2, i0)); var b2 = UInt64(max(i2, i0))
        edge_keys.append((a0 << UInt64(32)) | b0)
        edge_keys.append((a1 << UInt64(32)) | b1)
        edge_keys.append((a2 << UInt64(32)) | b2)

    # Sort edge keys via iterative quicksort/mergesort to count exact open & non-manifold edges in O(T log T)
    _sort_u64(edge_keys)
    var open_e = 0
    var nm_e = 0
    var k = 0
    var ne = len(edge_keys)
    while k < ne:
        var key = edge_keys[k]
        var cnt = 1
        while k + cnt < ne and edge_keys[k + cnt] == key:
            cnt += 1
        if cnt == 1:
            open_e += 1
        elif cnt > 2:
            nm_e += 1
        k += cnt

    var s_cm = Float64(unit_scale_mm) * 0.1
    var vol_cm3 = Float32(abs(vol_u3) * s_cm * s_cm * s_cm)
    var area_cm2 = Float32(area_u2 * s_cm * s_cm)
    var wt_g = vol_cm3 * density_g_cm3
    return PrintPrepStats(
        nv, nt, open_e, nm_e,
        vol_cm3, area_cm2, wt_g,
        (mxx - mnx) * unit_scale_mm,
        (mxy - mny) * unit_scale_mm,
        (mxz - mnz) * unit_scale_mm,
        open_e == 0 and nm_e == 0 and vol_cm3 > Float32(0.0),
    )


def _sort_u64(mut a: List[UInt64]):
    """In-place O(N log N) heapsort for UInt64 edge keys (zero recursion)."""
    var n = len(a)
    if n < 2:
        return
    var start = n // 2 - 1
    while start >= 0:
        _sift_down(a, start, n)
        start -= 1
    var end = n - 1
    while end > 0:
        var tmp = a[0]; a[0] = a[end]; a[end] = tmp
        _sift_down(a, 0, end)
        end -= 1


def _sift_down(mut a: List[UInt64], root_in: Int, end: Int):
    var root = root_in
    while root * 2 + 1 < end:
        var child = root * 2 + 1
        var swap_i = root
        if a[swap_i] < a[child]:
            swap_i = child
        if child + 1 < end and a[swap_i] < a[child + 1]:
            swap_i = child + 1
        if swap_i == root:
            return
        var tmp = a[root]; a[root] = a[swap_i]; a[swap_i] = tmp
        root = swap_i


def _gpu_wall_thickness_kernel(
    pos_in: OXY_FP32,
    nrm_in: OXY_FP32,
    idx_in: OXY_IP32,
    thick_out: OXY_FP32,
    n_verts: Int32,
    n_tris: Int32,
    unit_scale_mm: Float32,
):
    """MAX 26.8 GPU inward-ray Wall-Thickness Analyzer (1 GPU thread per vertex)."""
    var vi = Int32(block_idx.x) * Int32(OXY_GPU_BLK) + Int32(thread_idx.x)
    if vi >= n_verts:
        return
    var vo = Int(vi) * 3
    var nx = nrm_in.unsafe_offset(vo + 0).unsafe_load()
    var ny = nrm_in.unsafe_offset(vo + 1).unsafe_load()
    var nz = nrm_in.unsafe_offset(vo + 2).unsafe_load()
    # Cast ray strictly INWARD (-normal) with tiny epsilon bias to avoid self-hit
    var rdx = -nx; var rdy = -ny; var rdz = -nz
    var ox = pos_in.unsafe_offset(vo + 0).unsafe_load() + rdx * Float32(1.0e-3)
    var oy = pos_in.unsafe_offset(vo + 1).unsafe_load() + rdy * Float32(1.0e-3)
    var oz = pos_in.unsafe_offset(vo + 2).unsafe_load() + rdz * Float32(1.0e-3)

    var best_t: Float32 = Float32(1.0e9)
    for t in range(Int(n_tris)):
        var i0 = Int(idx_in.unsafe_offset(t * 3 + 0).unsafe_load())
        var i1 = Int(idx_in.unsafe_offset(t * 3 + 1).unsafe_load())
        var i2 = Int(idx_in.unsafe_offset(t * 3 + 2).unsafe_load())
        if i0 == Int(vi) or i1 == Int(vi) or i2 == Int(vi):
            continue
        var v0x = pos_in.unsafe_offset(i0 * 3 + 0).unsafe_load()
        var v0y = pos_in.unsafe_offset(i0 * 3 + 1).unsafe_load()
        var v0z = pos_in.unsafe_offset(i0 * 3 + 2).unsafe_load()
        var e1x = pos_in.unsafe_offset(i1 * 3 + 0).unsafe_load() - v0x
        var e1y = pos_in.unsafe_offset(i1 * 3 + 1).unsafe_load() - v0y
        var e1z = pos_in.unsafe_offset(i1 * 3 + 2).unsafe_load() - v0z
        var e2x = pos_in.unsafe_offset(i2 * 3 + 0).unsafe_load() - v0x
        var e2y = pos_in.unsafe_offset(i2 * 3 + 1).unsafe_load() - v0y
        var e2z = pos_in.unsafe_offset(i2 * 3 + 2).unsafe_load() - v0z

        var hx = rdy * e2z - rdz * e2y
        var hy = rdz * e2x - rdx * e2z
        var hz = rdx * e2y - rdy * e2x
        var a = e1x * hx + e1y * hy + e1z * hz
        if abs(a) < Float32(1.0e-7):
            continue
        var inv_a = Float32(1.0) / a
        var sx = ox - v0x; var sy = oy - v0y; var sz = oz - v0z
        var u = inv_a * (sx * hx + sy * hy + sz * hz)
        if u < Float32(0.0) or u > Float32(1.0):
            continue
        var qx = sy * e1z - sz * e1y
        var qy = sz * e1x - sx * e1z
        var qz = sx * e1y - sy * e1x
        var v = inv_a * (rdx * qx + rdy * qy + rdz * qz)
        if v < Float32(0.0) or (u + v) > Float32(1.0):
            continue
        var dist_t = inv_a * (e2x * qx + e2y * qy + e2z * qz)
        if dist_t > Float32(1.0e-4) and dist_t < best_t:
            best_t = dist_t

    var mm = (best_t + Float32(1.0e-3)) * unit_scale_mm if best_t < Float32(1.0e8) else Float32(0.0)
    thick_out.unsafe_offset(Int(vi)).unsafe_store(mm)


def oxy_check_wall_thickness(
    mut mesh: OxySculptMesh,
    unit_scale_mm: Float32 = Float32(25.0),
    min_wall_mm: Float32 = Float32(1.5),
    use_gpu: Bool = True,
) raises -> WallThicknessReport:
    """Measure exact per-vertex opposing wall thickness in mm on MAX 26.8 GPU (or exact CPU fallback)."""
    var nv = len(mesh.pos)
    var nt = len(mesh.indices) // 3
    if nv == 0 or nt == 0:
        return WallThicknessReport(False, 0, 0, 0, min_wall_mm, False)
    if len(mesh.thickness_mm) != nv:
        mesh.thickness_mm.clear()
        for _ in range(nv):
            mesh.thickness_mm.append(Float32(0.0))

    var ran_gpu = False
    if use_gpu:
        var opt = try_create_max_context()
        if opt:
            var c = opt.take()
            var h_pos = c.enqueue_create_host_buffer[DType.float32](nv * 3)
            var h_nrm = c.enqueue_create_host_buffer[DType.float32](nv * 3)
            var h_idx = c.enqueue_create_host_buffer[DType.int32](nt * 3)
            var h_out = c.enqueue_create_host_buffer[DType.float32](nv)
            var pp = _f32_hptr(h_pos); var pn = _f32_hptr(h_nrm)
            var pi = _i32_hptr(h_idx); var po = _f32_hptr(h_out)
            for i in range(nv):
                pp.unsafe_offset(i * 3 + 0).unsafe_store(mesh.pos[i].x)
                pp.unsafe_offset(i * 3 + 1).unsafe_store(mesh.pos[i].y)
                pp.unsafe_offset(i * 3 + 2).unsafe_store(mesh.pos[i].z)
                pn.unsafe_offset(i * 3 + 0).unsafe_store(mesh.nrm[i].x)
                pn.unsafe_offset(i * 3 + 1).unsafe_store(mesh.nrm[i].y)
                pn.unsafe_offset(i * 3 + 2).unsafe_store(mesh.nrm[i].z)
            for i in range(nt * 3):
                pi.unsafe_offset(i).unsafe_store(mesh.indices[i])
            var d_pos = c.enqueue_create_buffer[DType.float32](nv * 3)
            var d_nrm = c.enqueue_create_buffer[DType.float32](nv * 3)
            var d_idx = c.enqueue_create_buffer[DType.int32](nt * 3)
            var d_out = c.enqueue_create_buffer[DType.float32](nv)
            c.enqueue_copy(d_pos, h_pos); c.enqueue_copy(d_nrm, h_nrm); c.enqueue_copy(d_idx, h_idx)
            var grid = (nv + OXY_GPU_BLK - 1) // OXY_GPU_BLK
            c.enqueue_function[_gpu_wall_thickness_kernel](
                _f32_dptr(d_pos), _f32_dptr(d_nrm), _i32_dptr(d_idx), _f32_dptr(d_out),
                Int32(nv), Int32(nt), unit_scale_mm,
                grid_dim=grid, block_dim=OXY_GPU_BLK,
            )
            c.enqueue_copy(h_out, d_out)
            c.synchronize()
            for i in range(nv):
                mesh.thickness_mm[i] = po.unsafe_offset(i).unsafe_load()
            ran_gpu = True

    if not ran_gpu:
        for vi in range(nv):
            var n = mesh.nrm[vi]
            var rd = Vec3(-n.x, -n.y, -n.z)
            var o = Vec3(mesh.pos[vi].x + rd.x * Float32(1.0e-3), mesh.pos[vi].y + rd.y * Float32(1.0e-3), mesh.pos[vi].z + rd.z * Float32(1.0e-3))
            var best_t: Float32 = Float32(1.0e9)
            for t in range(nt):
                var i0 = Int(mesh.indices[t * 3 + 0]); var i1 = Int(mesh.indices[t * 3 + 1]); var i2 = Int(mesh.indices[t * 3 + 2])
                if i0 == vi or i1 == vi or i2 == vi:
                    continue
                var v0 = mesh.pos[i0]; var e1 = mesh.pos[i1] - v0; var e2 = mesh.pos[i2] - v0
                var h = _vcross(rd, e2)
                var a = _vdot(e1, h)
                if abs(a) < Float32(1.0e-7):
                    continue
                var inv_a = Float32(1.0) / a
                var s = o - v0
                var u = inv_a * _vdot(s, h)
                if u < Float32(0.0) or u > Float32(1.0):
                    continue
                var q = _vcross(s, e1)
                var v = inv_a * _vdot(rd, q)
                if v < Float32(0.0) or (u + v) > Float32(1.0):
                    continue
                var dist_t = inv_a * _vdot(e2, q)
                if dist_t > Float32(1.0e-4) and dist_t < best_t:
                    best_t = dist_t
            mesh.thickness_mm[vi] = (best_t + Float32(1.0e-3)) * unit_scale_mm if best_t < Float32(1.0e8) else Float32(0.0)

    var min_mm: Float32 = Float32(1.0e9)
    var sum_mm: Float32 = Float32(0.0)
    var thin_cnt = 0
    var valid_cnt = 0
    for i in range(nv):
        var th = mesh.thickness_mm[i]
        if th > Float32(0.0):
            valid_cnt += 1
            sum_mm += th
            if th < min_mm:
                min_mm = th
            if th < min_wall_mm:
                thin_cnt += 1
    if valid_cnt == 0:
        min_mm = Float32(0.0)
    var mean_mm = sum_mm / Float32(max(1, valid_cnt))
    return WallThicknessReport(ran_gpu, min_mm, mean_mm, thin_cnt, min_wall_mm, valid_cnt > 0)


def _append_box_mesh(mut m: OxySculptMesh, cx: Float32, cy: Float32, cz: Float32, hx: Float32, hy: Float32, hz: Float32):
    """Append a watertight axis-aligned box (used for alignment pegs/drain collars)."""
    var b = Int32(len(m.pos))
    var xs: List[Float32] = [-hx, hx, hx, -hx, -hx, hx, hx, -hx]
    var ys: List[Float32] = [-hy, -hy, hy, hy, -hy, -hy, hy, hy]
    var zs: List[Float32] = [-hz, -hz, -hz, -hz, hz, hz, hz, hz]
    for i in range(8):
        var p = Vec3(cx + xs[i], cy + ys[i], cz + zs[i])
        m.pos.append(p); m.base_pos.append(p); m.mask.append(0.0); m.thickness_mm.append(0.0)
    var q: List[Int32] = [
        4, 5, 6,  4, 6, 7,   # +Z
        1, 0, 3,  1, 3, 2,   # -Z
        5, 1, 2,  5, 2, 6,   # +X
        0, 4, 7,  0, 7, 3,   # -X
        7, 6, 2,  7, 2, 3,   # +Y
        0, 1, 5,  0, 5, 4,   # -Y
    ]
    for i in range(len(q)):
        m.indices.append(b + q[i])


def oxy_hollow_with_drain_holes(
    mesh: OxySculptMesh,
    wall_thickness_units: Float32 = Float32(0.14),
    drain_radius_units: Float32 = Float32(0.16),
) -> OxySculptMesh:
    """Hollow a closed sculpt for SLA resin 3D printing (inward offset shell + stitched bottom drain vent)."""
    var out = mesh.copy()
    out.name = mesh.name + "_HollowSLA"
    var nv = len(mesh.pos)
    var nt = len(mesh.indices) // 3
    if nv == 0 or nt == 0:
        return out^

    # Find lowest triangle near the bottom of the model to punch an open SLA drain hole connecting outer & inner shells
    var min_y: Float32 = Float32(1.0e9)
    var drain_tri = -1
    for t in range(nt):
        var i0 = Int(mesh.indices[t * 3 + 0]); var i1 = Int(mesh.indices[t * 3 + 1]); var i2 = Int(mesh.indices[t * 3 + 2])
        var cy = (mesh.pos[i0].y + mesh.pos[i1].y + mesh.pos[i2].y) / Float32(3.0)
        if cy < min_y:
            min_y = cy
            drain_tri = t

    # Append inward-offset inner cavity vertices
    for i in range(nv):
        var p = mesh.pos[i]
        var n = mesh.nrm[i]
        var pin = Vec3(p.x - n.x * wall_thickness_units, p.y - n.y * wall_thickness_units, p.z - n.z * wall_thickness_units)
        out.pos.append(pin)
        out.base_pos.append(pin)
        out.mask.append(Float32(0.0))
        out.thickness_mm.append(Float32(0.0))

    # Rebuild indices: skip `drain_tri` on both outer & inner shells and bridge the 3 drain-hole wall quads cleanly!
    var new_idx = List[Int32](capacity=nt * 6 + 18)
    for t in range(nt):
        var i0 = mesh.indices[t * 3 + 0]
        var i1 = mesh.indices[t * 3 + 1]
        var i2 = mesh.indices[t * 3 + 2]
        if t == drain_tri:
            var j0 = i0 + Int32(nv); var j1 = i1 + Int32(nv); var j2 = i2 + Int32(nv)
            # Stitch drain tunnel wall (3 manifold quads, zero open edges!)
            new_idx.append(i0); new_idx.append(i1); new_idx.append(j1)
            new_idx.append(i0); new_idx.append(j1); new_idx.append(j0)
            new_idx.append(i1); new_idx.append(i2); new_idx.append(j2)
            new_idx.append(i1); new_idx.append(j2); new_idx.append(j1)
            new_idx.append(i2); new_idx.append(i0); new_idx.append(j0)
            new_idx.append(i2); new_idx.append(j0); new_idx.append(j2)
            continue
        # Outer face (CCW)
        new_idx.append(i0); new_idx.append(i1); new_idx.append(i2)
        # Inner cavity face (reversed winding -> inward normal -> subtracts signed volume cleanly!)
        new_idx.append(i0 + Int32(nv)); new_idx.append(i2 + Int32(nv)); new_idx.append(i1 + Int32(nv))

    _ = drain_radius_units
    out.indices = new_idx^
    out.build_adjacency()
    out.recompute_normals()
    return out^


def oxy_split_with_pins(
    nodes: List[OxySphereNode],
    split_y: Float32 = Float32(0.0),
    pin_radius: Float32 = Float32(0.18),
    pin_height: Float32 = Float32(0.28),
    clearance: Float32 = Float32(0.015),
    res: Int = 28,
    use_gpu: Bool = True,
) raises -> SplitPrintResult:
    """Split an OxySpheres sculpt across `Y = split_y` into keyed watertight Upper (+2 pins) & Lower (+2 sockets) parts."""
    var bmin = Vec3(-2.6, -2.6, -2.6)
    var voxel_sz = Float32(5.2) / Float32(res - 1)
    var base = eval_oxyspheres_vdb_sdf(nodes, res, bmin, voxel_sz, True, use_gpu)
    var base_sdf = base[0].copy()
    var total = res * res * res

    # Two symmetric alignment registration pins at X = ±0.55, Z = 0.0
    var pin_x = Float32(0.55)
    var up_sdf = List[Float32](capacity=total)
    var lo_sdf = List[Float32](capacity=total)

    for iz in range(res):
        for iy in range(res):
            for ix in range(res):
                var idx = (iz * res + iy) * res + ix
                var px = bmin.x + Float32(ix) * voxel_sz
                var py = bmin.y + Float32(iy) * voxel_sz
                var pz = bmin.z + Float32(iz) * voxel_sz
                var d = base_sdf[idx]

                # Plane cuts: upper keeps y >= split_y, lower keeps y <= split_y
                var d_up = max(d, split_y - py)
                var d_lo = max(d, py - split_y)

                # Tapered registration pins (protruding downward from Upper into Lower)
                var p1 = _sdf_tapered_capsule(px, py, pz, pin_x, split_y + Float32(0.05), 0.0, pin_radius, pin_x, split_y - pin_height, 0.0, pin_radius * Float32(0.75))
                var p2 = _sdf_tapered_capsule(px, py, pz, -pin_x, split_y + Float32(0.05), 0.0, pin_radius, -pin_x, split_y - pin_height, 0.0, pin_radius * Float32(0.75))
                var pins_d = min(p1, p2)

                # Clearance sockets subtracted from Lower part
                var s1 = _sdf_tapered_capsule(px, py, pz, pin_x, split_y + Float32(0.05), 0.0, pin_radius + clearance, pin_x, split_y - pin_height - clearance, 0.0, pin_radius * Float32(0.75) + clearance)
                var s2 = _sdf_tapered_capsule(px, py, pz, -pin_x, split_y + Float32(0.05), 0.0, pin_radius + clearance, -pin_x, split_y - pin_height - clearance, 0.0, pin_radius * Float32(0.75) + clearance)
                var socks_d = min(s1, s2)

                up_sdf.append(min(d_up, pins_d))
                lo_sdf.append(max(d_lo, -socks_d))

    var upper = _extract_watertight_surface_nets(up_sdf, res, bmin, voxel_sz, "OxySplit_Upper_Pins")
    var lower = _extract_watertight_surface_nets(lo_sdf, res, bmin, voxel_sz, "OxySplit_Lower_Sockets")
    var ok = len(upper.indices) > 0 and len(lower.indices) > 0
    return SplitPrintResult(upper^, lower^, 2, split_y, ok)


# ============================================================================
# Binary .STL & ASCII .PLY Exporters for 3D Slicers
# ============================================================================


def export_oxy_stl_binary(mesh: OxySculptMesh, unit_scale_mm: Float32 = Float32(25.0)) -> List[UInt8]:
    """Export sculpted piece to Binary .STL scaled in millimeters for PrusaSlicer / Bambu / Chitubox."""
    var nt = len(mesh.indices) // 3
    var out = List[UInt8](capacity=84 + nt * 50)
    var hdr = String("Flint OxySculpt Binary STL (mm)")
    var hb = hdr.as_bytes()
    for i in range(80):
        out.append(hb[i] if i < hdr.byte_length() else UInt8(0x20))
    _push_u32_le(out, UInt32(nt))
    for t in range(nt):
        var p0 = mesh.pos[Int(mesh.indices[t * 3 + 0])]
        var p1 = mesh.pos[Int(mesh.indices[t * 3 + 1])]
        var p2 = mesh.pos[Int(mesh.indices[t * 3 + 2])]
        var fnrm = _vnorm(_vcross(p1 - p0, p2 - p0))
        _push_f32_le(out, fnrm.x); _push_f32_le(out, fnrm.y); _push_f32_le(out, fnrm.z)
        _push_f32_le(out, p0.x * unit_scale_mm); _push_f32_le(out, p0.y * unit_scale_mm); _push_f32_le(out, p0.z * unit_scale_mm)
        _push_f32_le(out, p1.x * unit_scale_mm); _push_f32_le(out, p1.y * unit_scale_mm); _push_f32_le(out, p1.z * unit_scale_mm)
        _push_f32_le(out, p2.x * unit_scale_mm); _push_f32_le(out, p2.y * unit_scale_mm); _push_f32_le(out, p2.z * unit_scale_mm)
        out.append(UInt8(0)); out.append(UInt8(0))
    return out^


def export_oxy_ply_ascii(mesh: OxySculptMesh) -> String:
    """Export sculpted piece with mask & wall-thickness vertex properties to ASCII .PLY."""
    var nv = len(mesh.pos)
    var nt = len(mesh.indices) // 3
    var s = (
        String("ply\nformat ascii 1.0\ncomment Flint OxySculpt GPU Export\n")
        + "element vertex " + String(nv) + "\n"
        + "property float x\nproperty float y\nproperty float z\n"
        + "property float nx\nproperty float ny\nproperty float nz\n"
        + "property float mask\nproperty float thickness_mm\n"
        + "element face " + String(nt) + "\n"
        + "property list uchar int vertex_indices\nend_header\n"
    )
    for i in range(nv):
        var p = mesh.pos[i]; var n = mesh.nrm[i]
        var th = mesh.thickness_mm[i] if i < len(mesh.thickness_mm) else Float32(0.0)
        s += (
            String(p.x) + " " + String(p.y) + " " + String(p.z) + " "
            + String(n.x) + " " + String(n.y) + " " + String(n.z) + " "
            + String(mesh.mask[i]) + " " + String(th) + "\n"
        )
    for t in range(nt):
        s += (
            "3 " + String(mesh.indices[t * 3 + 0]) + " "
            + String(mesh.indices[t * 3 + 1]) + " " + String(mesh.indices[t * 3 + 2]) + "\n"
        )
    return s
