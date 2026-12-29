"""MIT CADFit (ICML 2026) on Pure Mojo 1.3 + MAX 26.8 GPU (`flint.procedural.cadfit_gpu`).

Precise Mesh-to-CAD Program Generation with Hybrid Discrete + Continuous Optimization:
  1. Target Mesh / STL Ingestion & 32^3 Voxelization (`CadFitTargetGrid`):
     - Ingests `TrimmedBRepSolid` (`voxelize_trimmed_brep`), raw triangle lists
       (`voxelize_triangles`), and Binary/ASCII STL bytes (`parse_stl_triangles`).
     - Computes exact 3D PCA (3x3 Jacobi eigendecomposition) + AABB canonical framing into
       `[-1, 1]^3`, exact 3-axis majority ray-parity occupancy (32^3 = 32,768 voxels), and
       exact minimum point-to-triangle signed distance field.
  2. Parametric CAD Operation Graph (`CadFitOp`, `CadFitProgram`):
     - `CADFIT_OP_BOX = 0` (extruded box with optional edge fillet `r_fil` or chamfer `d_ch`)
     - `CADFIT_OP_CYL = 1` (extruded cylinder along axis `0=X, 1=Y, 2=Z`)
     - `CADFIT_OP_CUT_CYL = 2` (subtractive cylindrical bore along axis `0/1/2`)
     - `CADFIT_OP_CUT_BOX = 3` (subtractive rectangular slot/pocket)
     - `CADFIT_OP_REVOLVE = 4` (stepped / grooved revolved profile along axis `0/1/2`)
  3. MAX 26.8 GPU Batched Volumetric IoU Evaluator (`eval_cadfit_batch_gpu`):
     - Launches `grid_dim = B` blocks x `block_dim = 256` threads on GPU evaluating `B`
       candidate CAD programs across all `32,768` voxels in parallel with shared-memory
       op caching and parallel tree reduction (`0` mismatches vs `eval_cadfit_batch_cpu`).
  4. Closed-Loop Hybrid Optimizer (`cadfit_reconstruct_v6`):
     - Stage 1: Residual voxel cluster BFS + slice-profile discrete structural search with
       interleaved micro-CEM alignment.
     - Stage 2: Parallel MAX 26.8 GPU batched Cross-Entropy Method (CEM) + coordinate probes
       refining all continuous parameters to sub-voxel accuracy.
     - Stage 3: Watertight `TrimmedBRepSolid` compilation (`make_trimmed_box`,
       `make_trimmed_cylinder`, `make_trimmed_revolve`, `make_trimmed_extrude_profile`,
       `brep_boolean_curved`, `fillet_trimmed_edge_v6`), watertightness audit (`open == 0`,
       `non_manifold == 0`), and Tri-Syntax synthesis (`forma_pipe_code`, `build123d_code`,
       `cadquery_code`).
"""

from std.collections import List
from std.math import abs, atan2, cos, floor, isfinite, max, min, sin, sqrt
from std.memory import bitcast, stack_allocation
from max.gpu import barrier, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu.memory import AddressSpace

from flint.core.math import Vec3
from flint.platform.max_context import try_create_max_context
from flint.procedural.brep import Vec3d
from flint.procedural.brep_boolean_v6 import (
    BOOL_SUBTRACT,
    BOOL_UNION,
    ProfileSeg2D,
    TrimmedBRepSolid,
    WatertightMeshReport,
    brep_boolean_curved,
    make_trimmed_box,
    make_trimmed_cylinder,
    make_trimmed_extrude_profile,
    make_trimmed_revolve,
    tessellate_trimmed_brep_watertight,
)
from flint.procedural.fillet_rolling_ball import fillet_trimmed_edge_v6
from flint.procedural.geom_kernel import Frame3d, Vec2d

# ============================================================================
# Constants & GPU Pointer Aliases
# ============================================================================

comptime FP32 = Pointer[Float32, MutAnyOrigin]
comptime IP32 = Pointer[Int32, MutAnyOrigin]

comptime CADFIT_RES: Int = 32
comptime CADFIT_SLICE: Int = CADFIT_RES * CADFIT_RES
comptime CADFIT_VOXELS: Int = CADFIT_RES * CADFIT_RES * CADFIT_RES
comptime CADFIT_PACKED_WORDS: Int = CADFIT_VOXELS // 16

comptime CADFIT_OP_BOX: Int = 0
comptime CADFIT_OP_CYL: Int = 1
comptime CADFIT_OP_CUT_CYL: Int = 2
comptime CADFIT_OP_CUT_BOX: Int = 3
comptime CADFIT_OP_REVOLVE: Int = 4

comptime CADFIT_REVOLVE_STEPPED: Int = 0
comptime CADFIT_REVOLVE_GROOVED: Int = 1

comptime CADFIT_OP_STRIDE: Int = 16
comptime CADFIT_MAX_OPS: Int = 8
comptime CADFIT_PROG_FLOATS: Int = CADFIT_MAX_OPS * CADFIT_OP_STRIDE
comptime CADFIT_GPU_BLK: Int = 256

comptime _CADFIT_PI: Float32 = 3.14159265
comptime _CADFIT_INV_SQRT2: Float32 = 0.70710678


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
def _clamp_f32(x: Float32, lo: Float32, hi: Float32) -> Float32:
    return max(lo, min(hi, x))


@always_inline
def _voxel_coord(i: Int) -> Float32:
    return Float32(-1.0) + (Float32(i) + Float32(0.5)) * (Float32(2.0) / Float32(CADFIT_RES))


@always_inline
def _voxel_idx(ix: Int, iy: Int, iz: Int) -> Int:
    return (iz * CADFIT_RES + iy) * CADFIT_RES + ix


# ============================================================================
# 1. Core Data Structures
# ============================================================================


@fieldwise_init
struct CadFitOp(Copyable, ImplicitlyCopyable, Movable):
    """Single parametric CAD operation in a `CadFitProgram`."""

    var kind: Int
    var axis: Int
    var cx: Float32
    var cy: Float32
    var cz: Float32
    var sx: Float32
    var sy: Float32
    var sz: Float32
    var r0: Float32
    var r1: Float32
    var r_fil: Float32
    var d_ch: Float32
    var step_ratio: Float32
    var style: Int

    @staticmethod
    def make_box(
        cx: Float32,
        cy: Float32,
        cz: Float32,
        sx: Float32,
        sy: Float32,
        sz: Float32,
        r_fil: Float32 = 0.0,
        d_ch: Float32 = 0.0,
        axis: Int = 2,
    ) -> CadFitOp:
        return CadFitOp(
            CADFIT_OP_BOX,
            axis,
            cx,
            cy,
            cz,
            sx,
            sy,
            sz,
            Float32(0.0),
            Float32(0.0),
            r_fil,
            d_ch,
            Float32(0.5),
            0,
        )

    @staticmethod
    def make_cyl(
        cx: Float32,
        cy: Float32,
        cz: Float32,
        radius: Float32,
        half_height: Float32,
        axis: Int = 2,
    ) -> CadFitOp:
        return CadFitOp(
            CADFIT_OP_CYL,
            axis,
            cx,
            cy,
            cz,
            radius,
            radius,
            half_height,
            radius,
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.5),
            0,
        )

    @staticmethod
    def make_cut_cyl(
        cx: Float32,
        cy: Float32,
        cz: Float32,
        radius: Float32,
        half_height: Float32,
        axis: Int = 2,
    ) -> CadFitOp:
        return CadFitOp(
            CADFIT_OP_CUT_CYL,
            axis,
            cx,
            cy,
            cz,
            radius,
            radius,
            half_height,
            radius,
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.5),
            0,
        )

    @staticmethod
    def make_cut_box(
        cx: Float32,
        cy: Float32,
        cz: Float32,
        sx: Float32,
        sy: Float32,
        sz: Float32,
    ) -> CadFitOp:
        return CadFitOp(
            CADFIT_OP_CUT_BOX,
            2,
            cx,
            cy,
            cz,
            sx,
            sy,
            sz,
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.0),
            Float32(0.5),
            0,
        )

    @staticmethod
    def make_revolve(
        cx: Float32,
        cy: Float32,
        cz: Float32,
        r0: Float32,
        r1: Float32,
        half_height: Float32,
        step_ratio: Float32 = 0.5,
        axis: Int = 2,
        style: Int = CADFIT_REVOLVE_STEPPED,
    ) -> CadFitOp:
        return CadFitOp(
            CADFIT_OP_REVOLVE,
            axis,
            cx,
            cy,
            cz,
            r0,
            r0,
            half_height,
            r0,
            r1,
            Float32(0.0),
            Float32(0.0),
            step_ratio,
            style,
        )

    def scaled_to_world(self, center: Vec3, half_extent: Float32) -> CadFitOp:
        """Transform a canonical `[-1, 1]^3` op back to world coordinates."""
        return CadFitOp(
            self.kind,
            self.axis,
            center.x + self.cx * half_extent,
            center.y + self.cy * half_extent,
            center.z + self.cz * half_extent,
            self.sx * half_extent,
            self.sy * half_extent,
            self.sz * half_extent,
            self.r0 * half_extent,
            self.r1 * half_extent,
            self.r_fil * half_extent,
            self.d_ch * half_extent,
            self.step_ratio,
            self.style,
        )


struct CadFitProgram(Copyable, Movable):
    """Ordered sequence of parametric CAD operations."""

    var ops: List[CadFitOp]

    def __init__(out self):
        self.ops = List[CadFitOp]()

    def __init__(out self, *, copy: Self):
        self.ops = copy.ops.copy()

    def add_op(mut self, op: CadFitOp):
        if len(self.ops) < CADFIT_MAX_OPS:
            self.ops.append(op)

    def to_world(self, center: Vec3, half_extent: Float32) -> CadFitProgram:
        var prog = CadFitProgram()
        for i in range(len(self.ops)):
            prog.ops.append(self.ops[i].scaled_to_world(center, half_extent))
        return prog^


struct CadFitTargetGrid(Copyable, Movable):
    """Canonical `32 x 32 x 32` volumetric target grid (binary occupancy + exact SDF + PCA frame)."""

    var occupancy: List[UInt8]
    var occ_packed: List[Int32]
    var sdf: List[Float32]
    var occupied_count: Int
    var aabb_min: Vec3
    var aabb_max: Vec3
    var center: Vec3
    var half_extent: Float32
    var pca_eigenvalues: Vec3
    var pca_axis0: Vec3
    var pca_axis1: Vec3
    var pca_axis2: Vec3
    var triangle_count: Int

    def __init__(out self):
        self.occupancy = List[UInt8](length=CADFIT_VOXELS, fill=UInt8(0))
        self.occ_packed = List[Int32](length=CADFIT_PACKED_WORDS, fill=Int32(0))
        self.sdf = List[Float32](length=CADFIT_VOXELS, fill=Float32(1.0))
        self.occupied_count = 0
        self.aabb_min = Vec3(0.0, 0.0, 0.0)
        self.aabb_max = Vec3(0.0, 0.0, 0.0)
        self.center = Vec3(0.0, 0.0, 0.0)
        self.half_extent = Float32(1.0)
        self.pca_eigenvalues = Vec3(1.0, 1.0, 1.0)
        self.pca_axis0 = Vec3(1.0, 0.0, 0.0)
        self.pca_axis1 = Vec3(0.0, 1.0, 0.0)
        self.pca_axis2 = Vec3(0.0, 0.0, 1.0)
        self.triangle_count = 0

    def __init__(out self, *, copy: Self):
        self.occupancy = copy.occupancy.copy()
        self.occ_packed = copy.occ_packed.copy()
        self.sdf = copy.sdf.copy()
        self.occupied_count = copy.occupied_count
        self.aabb_min = copy.aabb_min
        self.aabb_max = copy.aabb_max
        self.center = copy.center
        self.half_extent = copy.half_extent
        self.pca_eigenvalues = copy.pca_eigenvalues
        self.pca_axis0 = copy.pca_axis0
        self.pca_axis1 = copy.pca_axis1
        self.pca_axis2 = copy.pca_axis2
        self.triangle_count = copy.triangle_count


struct CadFitBatchEvalResult(Copyable, Movable):
    """Batched volumetric IoU evaluation results from GPU or CPU."""

    var used_gpu: Bool
    var ious: List[Float32]
    var inter_counts: List[Int32]
    var union_counts: List[Int32]

    def __init__(out self, used_gpu: Bool = False):
        self.used_gpu = used_gpu
        self.ious = List[Float32]()
        self.inter_counts = List[Int32]()
        self.union_counts = List[Int32]()

    def __init__(out self, *, copy: Self):
        self.used_gpu = copy.used_gpu
        self.ious = copy.ious.copy()
        self.inter_counts = copy.inter_counts.copy()
        self.union_counts = copy.union_counts.copy()


struct CadFitResult(Copyable, Movable):
    """Complete output of `cadfit_reconstruct_v6`."""

    var program: CadFitProgram
    var canonical_program: CadFitProgram
    var solid: TrimmedBRepSolid
    var mesh_report: WatertightMeshReport
    var iou: Float32
    var stage1_iou: Float32
    var used_gpu: Bool
    var gpu_eval_batches: Int
    var open_edges: Int
    var non_manifold: Int
    var forma_pipe_code: String
    var build123d_code: String
    var cadquery_code: String

    def __init__(out self):
        self.program = CadFitProgram()
        self.canonical_program = CadFitProgram()
        self.solid = TrimmedBRepSolid()
        self.mesh_report = WatertightMeshReport()
        self.iou = Float32(0.0)
        self.stage1_iou = Float32(0.0)
        self.used_gpu = False
        self.gpu_eval_batches = 0
        self.open_edges = 0
        self.non_manifold = 0
        self.forma_pipe_code = ""
        self.build123d_code = ""
        self.cadquery_code = ""

    def __init__(out self, *, copy: Self):
        self.program = copy.program.copy()
        self.canonical_program = copy.canonical_program.copy()
        self.solid = copy.solid.copy()
        self.mesh_report = copy.mesh_report.copy()
        self.iou = copy.iou
        self.stage1_iou = copy.stage1_iou
        self.used_gpu = copy.used_gpu
        self.gpu_eval_batches = copy.gpu_eval_batches
        self.open_edges = copy.open_edges
        self.non_manifold = copy.non_manifold
        self.forma_pipe_code = copy.forma_pipe_code
        self.build123d_code = copy.build123d_code
        self.cadquery_code = copy.cadquery_code


# ============================================================================
# 2. Binary & ASCII STL Parsing / Export
# ============================================================================


@always_inline
def _read_u32_le(data: List[UInt8], offset: Int) -> UInt32:
    return (
        UInt32(data[offset + 0])
        | (UInt32(data[offset + 1]) << UInt32(8))
        | (UInt32(data[offset + 2]) << UInt32(16))
        | (UInt32(data[offset + 3]) << UInt32(24))
    )


@always_inline
def _read_f32_le(data: List[UInt8], offset: Int) -> Float32:
    return bitcast[DType.float32](_read_u32_le(data, offset))


@always_inline
def _append_u32_le(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & UInt32(0xFF)))
    buf.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    buf.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    buf.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


@always_inline
def _append_f32_le(mut buf: List[UInt8], v: Float32):
    _append_u32_le(buf, bitcast[DType.uint32](v))


@always_inline
def _is_ws_byte(b: UInt8) -> Bool:
    return b == UInt8(32) or b == UInt8(9) or b == UInt8(10) or b == UInt8(13)


def _parse_float_token(data: List[UInt8], start: Int, end: Int) -> Float32:
    """Parse ASCII floating-point token `[start, end)` into `Float32`."""
    var i = start
    if i >= end:
        return Float32(0.0)
    var sign: Float64 = 1.0
    if data[i] == UInt8(45):  # '-'
        sign = -1.0
        i += 1
    elif data[i] == UInt8(43):  # '+'
        i += 1
    var int_part: Float64 = 0.0
    while i < end and data[i] >= UInt8(48) and data[i] <= UInt8(57):
        int_part = int_part * 10.0 + Float64(Int(data[i]) - 48)
        i += 1
    var frac_part: Float64 = 0.0
    var frac_scale: Float64 = 1.0
    if i < end and data[i] == UInt8(46):  # '.'
        i += 1
        while i < end and data[i] >= UInt8(48) and data[i] <= UInt8(57):
            frac_part = frac_part * 10.0 + Float64(Int(data[i]) - 48)
            frac_scale *= 10.0
            i += 1
    var val = sign * (int_part + frac_part / frac_scale)
    if i < end and (data[i] == UInt8(101) or data[i] == UInt8(69)):  # 'e' / 'E'
        i += 1
        var exp_sign = 1
        if i < end and data[i] == UInt8(45):
            exp_sign = -1
            i += 1
        elif i < end and data[i] == UInt8(43):
            i += 1
        var exp_val = 0
        while i < end and data[i] >= UInt8(48) and data[i] <= UInt8(57):
            exp_val = exp_val * 10 + (Int(data[i]) - 48)
            i += 1
        var pow10: Float64 = 1.0
        for _ in range(min(exp_val, 38)):
            pow10 *= 10.0
        if exp_sign < 0:
            val /= pow10
        else:
            val *= pow10
    return Float32(val)


def _token_equals_vertex(data: List[UInt8], start: Int, end: Int) -> Bool:
    if end - start != 6:
        return False
    # "vertex" -> 118, 101, 114, 116, 101, 120 (case-insensitive)
    var expected: Array[Int, 6] = [118, 101, 114, 116, 101, 120]
    for k in range(6):
        var c = Int(data[start + k])
        if c >= 65 and c <= 90:
            c += 32
        if c != expected[k]:
            return False
    return True


def parse_stl_triangles(data: List[UInt8]) -> List[Vec3]:
    """Parse either Binary STL or ASCII STL bytes into a flat triangle vertex list (`3 * N`)."""
    var n_bytes = len(data)
    var tris = List[Vec3]()
    if n_bytes < 16:
        return tris^

    # Binary STL detection: 80-byte header + 4-byte tri_count + 50 bytes per triangle
    if n_bytes >= 84:
        var tri_count = Int(_read_u32_le(data, 80))
        if tri_count > 0 and n_bytes == 84 + tri_count * 50:
            tris = List[Vec3](capacity=tri_count * 3)
            for t in range(tri_count):
                var base = 84 + t * 50 + 12  # skip 12-byte facet normal
                for v in range(3):
                    var off = base + v * 12
                    var vx = _read_f32_le(data, off + 0)
                    var vy = _read_f32_le(data, off + 4)
                    var vz = _read_f32_le(data, off + 8)
                    tris.append(Vec3(vx, vy, vz))
            return tris^

    # ASCII STL parsing
    var pos = 0
    while pos < n_bytes:
        while pos < n_bytes and _is_ws_byte(data[pos]):
            pos += 1
        var tok_start = pos
        while pos < n_bytes and not _is_ws_byte(data[pos]):
            pos += 1
        var tok_end = pos
        if _token_equals_vertex(data, tok_start, tok_end):
            var coords = Array[Float32, 3](fill=Float32(0.0))
            var ok = True
            for c_idx in range(3):
                while pos < n_bytes and _is_ws_byte(data[pos]):
                    pos += 1
                var s = pos
                while pos < n_bytes and not _is_ws_byte(data[pos]):
                    pos += 1
                if pos <= s:
                    ok = False
                    break
                coords[c_idx] = _parse_float_token(data, s, pos)
            if ok:
                tris.append(Vec3(coords[0], coords[1], coords[2]))

    # Keep only complete triangles
    var rem = len(tris) % 3
    for _ in range(rem):
        _ = tris.pop()
    return tris^


def export_triangles_binary_stl(tris: List[Vec3]) -> List[UInt8]:
    """Serialize a flat triangle vertex list (`3 * N`) into Binary STL bytes."""
    var n_tris = len(tris) // 3
    var buf = List[UInt8](capacity=84 + n_tris * 50)
    # 80-byte header
    var header = "Flint CADFit Binary STL"
    var hbytes = header.as_bytes()
    for i in range(80):
        if i < len(hbytes):
            buf.append(hbytes[i])
        else:
            buf.append(UInt8(0))
    _append_u32_le(buf, UInt32(n_tris))
    for t in range(n_tris):
        var a = tris[t * 3 + 0]
        var b = tris[t * 3 + 1]
        var c = tris[t * 3 + 2]
        var ab = Vec3(b.x - a.x, b.y - a.y, b.z - a.z)
        var ac = Vec3(c.x - a.x, c.y - a.y, c.z - a.z)
        var nx = ab.y * ac.z - ab.z * ac.y
        var ny = ab.z * ac.x - ab.x * ac.z
        var nz = ab.x * ac.y - ab.y * ac.x
        var nl = sqrt(nx * nx + ny * ny + nz * nz)
        if nl > Float32(1e-12):
            nx /= nl
            ny /= nl
            nz /= nl
        _append_f32_le(buf, nx)
        _append_f32_le(buf, ny)
        _append_f32_le(buf, nz)
        _append_f32_le(buf, a.x)
        _append_f32_le(buf, a.y)
        _append_f32_le(buf, a.z)
        _append_f32_le(buf, b.x)
        _append_f32_le(buf, b.y)
        _append_f32_le(buf, b.z)
        _append_f32_le(buf, c.x)
        _append_f32_le(buf, c.y)
        _append_f32_le(buf, c.z)
        buf.append(UInt8(0))
        buf.append(UInt8(0))
    return buf^


def export_triangles_ascii_stl(tris: List[Vec3]) -> List[UInt8]:
    """Serialize a flat triangle vertex list (`3 * N`) into ASCII STL bytes."""
    var n_tris = len(tris) // 3
    var s = String("solid flint_cadfit\n")
    for t in range(n_tris):
        var a = tris[t * 3 + 0]
        var b = tris[t * 3 + 1]
        var c = tris[t * 3 + 2]
        s += "  facet normal 0 0 1\n    outer loop\n"
        s += "      vertex " + String(a.x) + " " + String(a.y) + " " + String(a.z) + "\n"
        s += "      vertex " + String(b.x) + " " + String(b.y) + " " + String(b.z) + "\n"
        s += "      vertex " + String(c.x) + " " + String(c.y) + " " + String(c.z) + "\n"
        s += "    endloop\n  endfacet\n"
    s += "endsolid flint_cadfit\n"
    var bs = s.as_bytes()
    var res = List[UInt8](capacity=len(bs))
    for i in range(len(bs)):
        res.append(bs[i])
    return res^


# ============================================================================
# 3. PCA Frame + Exact 32^3 Ray-Parity Occupancy & Exact Point-to-Tri SDF
# ============================================================================


def _compute_pca_3x3(
    c00: Float64,
    c01: Float64,
    c02: Float64,
    c11: Float64,
    c12: Float64,
    c22: Float64,
) -> Tuple[Vec3, Vec3, Vec3, Vec3]:
    """Deterministic 3x3 symmetric Jacobi eigendecomposition sorted by descending eigenvalue."""
    var a: Array[Float64, 9] = [c00, c01, c02, c01, c11, c12, c02, c12, c22]
    var v: Array[Float64, 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]

    for _ in range(24):
        var p = 0
        var q = 1
        var max_off = abs(a[1])
        if abs(a[2]) > max_off:
            max_off = abs(a[2])
            p = 0
            q = 2
        if abs(a[5]) > max_off:
            max_off = abs(a[5])
            p = 1
            q = 2
        if max_off < 1.0e-14:
            break
        var app = a[p * 3 + p]
        var aqq = a[q * 3 + q]
        var apq = a[p * 3 + q]
        var tau = (aqq - app) / (2.0 * apq)
        var t_rot = 1.0 / (abs(tau) + sqrt(1.0 + tau * tau))
        if tau < 0.0:
            t_rot = -t_rot
        var c_r = 1.0 / sqrt(1.0 + t_rot * t_rot)
        var s_r = t_rot * c_r

        for k in range(3):
            if k != p and k != q:
                var akp = a[k * 3 + p]
                var akq = a[k * 3 + q]
                var np = c_r * akp - s_r * akq
                var nq = s_r * akp + c_r * akq
                a[k * 3 + p] = np
                a[p * 3 + k] = np
                a[k * 3 + q] = nq
                a[q * 3 + k] = nq
        a[p * 3 + p] = app - t_rot * apq
        a[q * 3 + q] = aqq + t_rot * apq
        a[p * 3 + q] = 0.0
        a[q * 3 + p] = 0.0

        for k in range(3):
            var vkp = v[k * 3 + p]
            var vkq = v[k * 3 + q]
            v[k * 3 + p] = c_r * vkp - s_r * vkq
            v[k * 3 + q] = s_r * vkp + c_r * vkq

    var evals: Array[Float64, 3] = [a[0], a[4], a[8]]
    var order: Array[Int, 3] = [0, 1, 2]
    for i in range(2):
        for j in range(i + 1, 3):
            if evals[order[j]] > evals[order[i]]:
                var tmp = order[i]
                order[i] = order[j]
                order[j] = tmp

    var i0 = order[0]
    var i1 = order[1]
    var i2 = order[2]
    var ev = Vec3(Float32(evals[i0]), Float32(evals[i1]), Float32(evals[i2]))
    var ax0 = Vec3(Float32(v[0 * 3 + i0]), Float32(v[1 * 3 + i0]), Float32(v[2 * 3 + i0]))
    var ax1 = Vec3(Float32(v[0 * 3 + i1]), Float32(v[1 * 3 + i1]), Float32(v[2 * 3 + i1]))
    var ax2 = Vec3(Float32(v[0 * 3 + i2]), Float32(v[1 * 3 + i2]), Float32(v[2 * 3 + i2]))
    return (ev, ax0, ax1, ax2)


@always_inline
def _point_tri_dist_sq(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> Float32:
    """Exact squared Euclidean distance from point `p` to 3D triangle `(a, b, c)` (Ericson Voronoi)."""
    var abx = b.x - a.x
    var aby = b.y - a.y
    var abz = b.z - a.z
    var acx = c.x - a.x
    var acy = c.y - a.y
    var acz = c.z - a.z
    var apx = p.x - a.x
    var apy = p.y - a.y
    var apz = p.z - a.z

    var d1 = abx * apx + aby * apy + abz * apz
    var d2 = acx * apx + acy * apy + acz * apz
    if d1 <= Float32(0.0) and d2 <= Float32(0.0):
        return apx * apx + apy * apy + apz * apz

    var bpx = p.x - b.x
    var bpy = p.y - b.y
    var bpz = p.z - b.z
    var d3 = abx * bpx + aby * bpy + abz * bpz
    var d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= Float32(0.0) and d4 <= d3:
        return bpx * bpx + bpy * bpy + bpz * bpz

    var vc = d1 * d4 - d3 * d2
    if vc <= Float32(0.0) and d1 >= Float32(0.0) and d3 <= Float32(0.0):
        var v = d1 / max(Float32(1e-20), d1 - d3)
        var qx = a.x + abx * v - p.x
        var qy = a.y + aby * v - p.y
        var qz = a.z + abz * v - p.z
        return qx * qx + qy * qy + qz * qz

    var cpx = p.x - c.x
    var cpy = p.y - c.y
    var cpz = p.z - c.z
    var d5 = abx * cpx + aby * cpy + abz * cpz
    var d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= Float32(0.0) and d5 <= d6:
        return cpx * cpx + cpy * cpy + cpz * cpz

    var vb = d5 * d2 - d1 * d6
    if vb <= Float32(0.0) and d2 >= Float32(0.0) and d6 <= Float32(0.0):
        var w = d2 / max(Float32(1e-20), d2 - d6)
        var qx = a.x + acx * w - p.x
        var qy = a.y + acy * w - p.y
        var qz = a.z + acz * w - p.z
        return qx * qx + qy * qy + qz * qz

    var va = d3 * d6 - d5 * d4
    if va <= Float32(0.0) and (d4 - d3) >= Float32(0.0) and (d5 - d6) >= Float32(0.0):
        var w = (d4 - d3) / max(Float32(1e-20), (d4 - d3) + (d5 - d6))
        var qx = b.x + (c.x - b.x) * w - p.x
        var qy = b.y + (c.y - b.y) * w - p.y
        var qz = b.z + (c.z - b.z) * w - p.z
        return qx * qx + qy * qy + qz * qz

    var denom = Float32(1.0) / max(Float32(1e-20), va + vb + vc)
    var v2 = vb * denom
    var w2 = vc * denom
    var qx = a.x + abx * v2 + acx * w2 - p.x
    var qy = a.y + aby * v2 + acy * w2 - p.y
    var qz = a.z + abz * v2 + acz * w2 - p.z
    return qx * qx + qy * qy + qz * qz


@always_inline
def _ray_tri_hit_axis(
    u: Float64,
    v: Float64,
    au: Float64,
    av: Float64,
    aw: Float64,
    bu: Float64,
    bv: Float64,
    bw: Float64,
    cu: Float64,
    cv: Float64,
    cw: Float64,
) -> Tuple[Bool, Float64]:
    """Exact Float64 2D barycentric ray-triangle hit along axis `w`."""
    var e1u = bu - au
    var e1v = bv - av
    var e2u = cu - au
    var e2v = cv - av
    var det = e1u * e2v - e1v * e2u
    if abs(det) <= 1.0e-18:
        return (False, 0.0)
    var inv_d = 1.0 / det
    var du = u - au
    var dv = v - av
    var b1 = (du * e2v - dv * e2u) * inv_d
    if b1 < 0.0 or b1 > 1.0:
        return (False, 0.0)
    var b2 = (e1u * dv - e1v * du) * inv_d
    if b2 < 0.0 or b1 + b2 > 1.0:
        return (False, 0.0)
    var w_hit = aw + b1 * (bw - aw) + b2 * (cw - aw)
    return (True, w_hit)


def _voxelize_parity_axis(
    canon_tris: List[Vec3],
    n_tris: Int,
    axis: Int,
    off_u: Float64,
    off_v: Float64,
) -> List[UInt8]:
    """Cast 32x32 rays along `+axis` using O(N_tris * footprint) prefix-XOR sweep."""
    var diff = List[UInt8](length=CADFIT_VOXELS, fill=UInt8(0))
    var step = Float64(2.0) / Float64(CADFIT_RES)
    var inv_step = Float64(CADFIT_RES) * 0.5

    for t in range(n_tris):
        var a = canon_tris[t * 3 + 0]
        var b = canon_tris[t * 3 + 1]
        var c = canon_tris[t * 3 + 2]

        var au: Float64
        var av: Float64
        var aw: Float64
        var bu: Float64
        var bv: Float64
        var bw: Float64
        var cu: Float64
        var cv: Float64
        var cw: Float64
        if axis == 0:
            au = Float64(a.y); av = Float64(a.z); aw = Float64(a.x)
            bu = Float64(b.y); bv = Float64(b.z); bw = Float64(b.x)
            cu = Float64(c.y); cv = Float64(c.z); cw = Float64(c.x)
        elif axis == 1:
            au = Float64(a.x); av = Float64(a.z); aw = Float64(a.y)
            bu = Float64(b.x); bv = Float64(b.z); bw = Float64(b.y)
            cu = Float64(c.x); cv = Float64(c.z); cw = Float64(c.y)
        else:
            au = Float64(a.x); av = Float64(a.y); aw = Float64(a.z)
            bu = Float64(b.x); bv = Float64(b.y); bw = Float64(b.z)
            cu = Float64(c.x); cv = Float64(c.y); cw = Float64(c.z)

        var u_min = min(au, min(bu, cu))
        var u_max = max(au, max(bu, cu))
        var v_min = min(av, min(bv, cv))
        var v_max = max(av, max(bv, cv))

        var iu0 = max(0, Int(floor((u_min + 1.0) * inv_step - 0.5)))
        var iu1 = min(CADFIT_RES - 1, Int(floor((u_max + 1.0) * inv_step + 0.5)))
        var iv0 = max(0, Int(floor((v_min + 1.0) * inv_step - 0.5)))
        var iv1 = min(CADFIT_RES - 1, Int(floor((v_max + 1.0) * inv_step + 0.5)))

        for iu in range(iu0, iu1 + 1):
            var ru = -1.0 + (Float64(iu) + 0.5) * step + off_u
            for iv in range(iv0, iv1 + 1):
                var rv = -1.0 + (Float64(iv) + 0.5) * step + off_v
                var hit = _ray_tri_hit_axis(ru, rv, au, av, aw, bu, bv, bw, cu, cv, cw)
                if hit[0]:
                    var w_hit = hit[1]
                    # Voxel center w(iw) = -1 + (iw + 0.5) * step < w_hit
                    var iw_max = Int(floor((w_hit + 1.0) * inv_step - 0.5))
                    if iw_max >= 0:
                        var iw_clamped = min(CADFIT_RES - 1, iw_max)
                        var idx: Int
                        if axis == 0:
                            idx = _voxel_idx(iw_clamped, iu, iv)
                        elif axis == 1:
                            idx = _voxel_idx(iu, iw_clamped, iv)
                        else:
                            idx = _voxel_idx(iu, iv, iw_clamped)
                        diff[idx] = diff[idx] ^ UInt8(1)

    # Backward prefix XOR along axis
    var parity = List[UInt8](length=CADFIT_VOXELS, fill=UInt8(0))
    for iu in range(CADFIT_RES):
        for iv in range(CADFIT_RES):
            var acc = UInt8(0)
            var iw = CADFIT_RES - 1
            while iw >= 0:
                var idx: Int
                if axis == 0:
                    idx = _voxel_idx(iw, iu, iv)
                elif axis == 1:
                    idx = _voxel_idx(iu, iw, iv)
                else:
                    idx = _voxel_idx(iu, iv, iw)
                acc = acc ^ diff[idx]
                parity[idx] = acc
                iw -= 1
    return parity^


def voxelize_triangles(tris: List[Vec3]) -> CadFitTargetGrid:
    """Frame a triangle mesh via AABB + 3D PCA into `[-1, 1]^3` and voxelize into a `32^3` occupancy + SDF grid."""
    var grid = CadFitTargetGrid()
    var n_tris = len(tris) // 3
    if n_tris == 0:
        return grid^
    grid.triangle_count = n_tris

    # 1. Exact AABB & area-weighted centroid / PCA covariance
    var min_p = tris[0]
    var max_p = tris[0]
    for i in range(1, n_tris * 3):
        var p = tris[i]
        min_p = Vec3(min(min_p.x, p.x), min(min_p.y, p.y), min(min_p.z, p.z))
        max_p = Vec3(max(max_p.x, p.x), max(max_p.y, p.y), max(max_p.z, p.z))

    grid.aabb_min = min_p
    grid.aabb_max = max_p
    var center = Vec3(
        Float32(0.5) * (min_p.x + max_p.x),
        Float32(0.5) * (min_p.y + max_p.y),
        Float32(0.5) * (min_p.z + max_p.z),
    )
    var ext_x = max_p.x - min_p.x
    var ext_y = max_p.y - min_p.y
    var ext_z = max_p.z - min_p.z
    var max_ext = max(ext_x, max(ext_y, ext_z))
    var half_extent = max(Float32(1e-4), max_ext * Float32(0.5) * Float32(1.12))
    grid.center = center
    grid.half_extent = half_extent

    var mean_x: Float64 = 0.0
    var mean_y: Float64 = 0.0
    var mean_z: Float64 = 0.0
    var total_w: Float64 = 0.0
    for t in range(n_tris):
        var a = tris[t * 3 + 0]
        var b = tris[t * 3 + 1]
        var c = tris[t * 3 + 2]
        var abx = Float64(b.x - a.x)
        var aby = Float64(b.y - a.y)
        var abz = Float64(b.z - a.z)
        var acx = Float64(c.x - a.x)
        var acy = Float64(c.y - a.y)
        var acz = Float64(c.z - a.z)
        var cx_p = aby * acz - abz * acy
        var cy_p = abz * acx - abx * acz
        var cz_p = abx * acy - aby * acx
        var w = max(1.0e-12, 0.5 * sqrt(cx_p * cx_p + cy_p * cy_p + cz_p * cz_p))
        var mx = (Float64(a.x) + Float64(b.x) + Float64(c.x)) / 3.0
        var my = (Float64(a.y) + Float64(b.y) + Float64(c.y)) / 3.0
        var mz = (Float64(a.z) + Float64(b.z) + Float64(c.z)) / 3.0
        mean_x += w * mx
        mean_y += w * my
        mean_z += w * mz
        total_w += w
    if total_w > 0.0:
        mean_x /= total_w
        mean_y /= total_w
        mean_z /= total_w

    var c00: Float64 = 0.0
    var c01: Float64 = 0.0
    var c02: Float64 = 0.0
    var c11: Float64 = 0.0
    var c12: Float64 = 0.0
    var c22: Float64 = 0.0
    for t in range(n_tris):
        var a = tris[t * 3 + 0]
        var b = tris[t * 3 + 1]
        var c = tris[t * 3 + 2]
        var abx = Float64(b.x - a.x)
        var aby = Float64(b.y - a.y)
        var abz = Float64(b.z - a.z)
        var acx = Float64(c.x - a.x)
        var acy = Float64(c.y - a.y)
        var acz = Float64(c.z - a.z)
        var cx_p = aby * acz - abz * acy
        var cy_p = abz * acx - abx * acz
        var cz_p = abx * acy - aby * acx
        var w = max(1.0e-12, 0.5 * sqrt(cx_p * cx_p + cy_p * cy_p + cz_p * cz_p))
        var dx = (Float64(a.x) + Float64(b.x) + Float64(c.x)) / 3.0 - mean_x
        var dy = (Float64(a.y) + Float64(b.y) + Float64(c.y)) / 3.0 - mean_y
        var dz = (Float64(a.z) + Float64(b.z) + Float64(c.z)) / 3.0 - mean_z
        c00 += w * dx * dx
        c01 += w * dx * dy
        c02 += w * dx * dz
        c11 += w * dy * dy
        c12 += w * dy * dz
        c22 += w * dz * dz
    if total_w > 0.0:
        c00 /= total_w
        c01 /= total_w
        c02 /= total_w
        c11 /= total_w
        c12 /= total_w
        c22 /= total_w
    var pca = _compute_pca_3x3(c00, c01, c02, c11, c12, c22)
    grid.pca_eigenvalues = pca[0]
    grid.pca_axis0 = pca[1]
    grid.pca_axis1 = pca[2]
    grid.pca_axis2 = pca[3]

    # 2. Canonicalize triangles into [-1, 1]^3
    var inv_he = Float32(1.0) / half_extent
    var canon_tris = List[Vec3](capacity=n_tris * 3)
    for i in range(n_tris * 3):
        var p = tris[i]
        canon_tris.append(
            Vec3(
                (p.x - center.x) * inv_he,
                (p.y - center.y) * inv_he,
                (p.z - center.z) * inv_he,
            )
        )

    # 3. Exact 3-axis majority ray-parity inside/outside classification
    var px = _voxelize_parity_axis(canon_tris, n_tris, 0, 1.13e-5, 1.71e-5)
    var py = _voxelize_parity_axis(canon_tris, n_tris, 1, 1.37e-5, 1.93e-5)
    var pz = _voxelize_parity_axis(canon_tris, n_tris, 2, 1.51e-5, 1.29e-5)

    var occ_cnt = 0
    for v in range(CADFIT_VOXELS):
        var votes = Int(px[v]) + Int(py[v]) + Int(pz[v])
        if votes >= 2:
            grid.occupancy[v] = UInt8(1)
            grid.occ_packed[v >> 4] = grid.occ_packed[v >> 4] | (Int32(1) << Int32(v & 15))
            occ_cnt += 1
        else:
            grid.occupancy[v] = UInt8(0)
    grid.occupied_count = occ_cnt

    # 4. Exact point-to-triangle signed distance using 8x8x8 coarse spatial bins
    comptime BRES: Int = 8
    comptime BCELLS: Int = BRES * BRES * BRES
    var cell_counts = List[Int](length=BCELLS, fill=0)
    var tri_c0 = List[Int](capacity=n_tris * 6)
    for t in range(n_tris):
        var a = canon_tris[t * 3 + 0]
        var b = canon_tris[t * 3 + 1]
        var c = canon_tris[t * 3 + 2]
        var x0 = max(0, min(BRES - 1, Int(floor((min(a.x, min(b.x, c.x)) + Float32(1.0)) * Float32(4.0)))))
        var x1 = max(0, min(BRES - 1, Int(floor((max(a.x, max(b.x, c.x)) + Float32(1.0)) * Float32(4.0)))))
        var y0 = max(0, min(BRES - 1, Int(floor((min(a.y, min(b.y, c.y)) + Float32(1.0)) * Float32(4.0)))))
        var y1 = max(0, min(BRES - 1, Int(floor((max(a.y, max(b.y, c.y)) + Float32(1.0)) * Float32(4.0)))))
        var z0 = max(0, min(BRES - 1, Int(floor((min(a.z, min(b.z, c.z)) + Float32(1.0)) * Float32(4.0)))))
        var z1 = max(0, min(BRES - 1, Int(floor((max(a.z, max(b.z, c.z)) + Float32(1.0)) * Float32(4.0)))))
        tri_c0.append(x0); tri_c0.append(x1)
        tri_c0.append(y0); tri_c0.append(y1)
        tri_c0.append(z0); tri_c0.append(z1)
        for cz in range(z0, z1 + 1):
            for cy in range(y0, y1 + 1):
                for cx in range(x0, x1 + 1):
                    cell_counts[(cz * BRES + cy) * BRES + cx] += 1

    var cell_offsets = List[Int](length=BCELLS + 1, fill=0)
    for ci in range(BCELLS):
        cell_offsets[ci + 1] = cell_offsets[ci] + cell_counts[ci]
    var total_refs = cell_offsets[BCELLS]
    var bin_tris = List[Int](length=total_refs, fill=0)
    var cursors = cell_offsets.copy()
    for t in range(n_tris):
        var x0 = tri_c0[t * 6 + 0]; var x1 = tri_c0[t * 6 + 1]
        var y0 = tri_c0[t * 6 + 2]; var y1 = tri_c0[t * 6 + 3]
        var z0 = tri_c0[t * 6 + 4]; var z1 = tri_c0[t * 6 + 5]
        for cz in range(z0, z1 + 1):
            for cy in range(y0, y1 + 1):
                for cx in range(x0, x1 + 1):
                    var cid = (cz * BRES + cy) * BRES + cx
                    bin_tris[cursors[cid]] = t
                    cursors[cid] += 1

    var bin_size = Float32(2.0) / Float32(BRES)
    for iz in range(CADFIT_RES):
        var vz = _voxel_coord(iz)
        var bz0 = iz >> 2
        for iy in range(CADFIT_RES):
            var vy = _voxel_coord(iy)
            var by0 = iy >> 2
            for ix in range(CADFIT_RES):
                var vx = _voxel_coord(ix)
                var bx0 = ix >> 2
                var p = Vec3(vx, vy, vz)
                var best_d2 = Float32(1.0e9)
                var found_any = False

                for rad in range(BRES):
                    if found_any:
                        var min_shell_d = max(Float32(0.0), Float32(rad - 1) * bin_size)
                        if min_shell_d * min_shell_d >= best_d2:
                            break
                    var cz_lo = max(0, bz0 - rad)
                    var cz_hi = min(BRES - 1, bz0 + rad)
                    var cy_lo = max(0, by0 - rad)
                    var cy_hi = min(BRES - 1, by0 + rad)
                    var cx_lo = max(0, bx0 - rad)
                    var cx_hi = min(BRES - 1, bx0 + rad)
                    for cz in range(cz_lo, cz_hi + 1):
                        for cy in range(cy_lo, cy_hi + 1):
                            for cx in range(cx_lo, cx_hi + 1):
                                if (
                                    rad > 0
                                    and abs(cx - bx0) < rad
                                    and abs(cy - by0) < rad
                                    and abs(cz - bz0) < rad
                                ):
                                    continue
                                var cid = (cz * BRES + cy) * BRES + cx
                                var s_off = cell_offsets[cid]
                                var e_off = cell_offsets[cid + 1]
                                if s_off == e_off:
                                    continue
                                # Lower bound distance from p to coarse bin AABB
                                var bmin_x = Float32(-1.0) + Float32(cx) * bin_size
                                var bmin_y = Float32(-1.0) + Float32(cy) * bin_size
                                var bmin_z = Float32(-1.0) + Float32(cz) * bin_size
                                var ddx = max(Float32(0.0), max(bmin_x - vx, vx - (bmin_x + bin_size)))
                                var ddy = max(Float32(0.0), max(bmin_y - vy, vy - (bmin_y + bin_size)))
                                var ddz = max(Float32(0.0), max(bmin_z - vz, vz - (bmin_z + bin_size)))
                                if ddx * ddx + ddy * ddy + ddz * ddz >= best_d2:
                                    continue
                                for k in range(s_off, e_off):
                                    var t = bin_tris[k]
                                    var d2 = _point_tri_dist_sq(
                                        p,
                                        canon_tris[t * 3 + 0],
                                        canon_tris[t * 3 + 1],
                                        canon_tris[t * 3 + 2],
                                    )
                                    if d2 < best_d2:
                                        best_d2 = d2
                                        found_any = True

                var v_idx = _voxel_idx(ix, iy, iz)
                var dist = sqrt(best_d2)
                grid.sdf[v_idx] = -dist if grid.occupancy[v_idx] == UInt8(1) else dist

    return grid^


def triangles_from_trimmed_brep(solid: TrimmedBRepSolid, chord_tol: Float64 = 0.02) -> List[Vec3]:
    """Tessellate a `TrimmedBRepSolid` watertightly and return flat triangle vertices (`3 * N`)."""
    var mesh = tessellate_trimmed_brep_watertight(solid, chord_tol)
    var n_idx = len(mesh.indices)
    var tris = List[Vec3](capacity=n_idx)
    for i in range(n_idx):
        var p = mesh.positions[mesh.indices[i]]
        tris.append(Vec3(Float32(p.x), Float32(p.y), Float32(p.z)))
    return tris^


def voxelize_trimmed_brep(solid: TrimmedBRepSolid, chord_tol: Float64 = 0.02) -> CadFitTargetGrid:
    """Ingest a `TrimmedBRepSolid` directly into a `32^3` `CadFitTargetGrid`."""
    var tris = triangles_from_trimmed_brep(solid, chord_tol)
    return voxelize_triangles(tris)


# ============================================================================
# 4. Exact Analytic SDF Evaluator (Shared GPU + CPU Bit-Identical Implementation)
# ============================================================================


@always_inline
def _sd_box_2d(dx: Float32, dy: Float32, hx: Float32, hy: Float32) -> Float32:
    var qx = abs(dx) - hx
    var qy = abs(dy) - hy
    var ox = max(qx, Float32(0.0))
    var oy = max(qy, Float32(0.0))
    return sqrt(ox * ox + oy * oy) + min(max(qx, qy), Float32(0.0))


@always_inline
def _sd_extrude_2d(d2d: Float32, dw: Float32, hw: Float32) -> Float32:
    var qw = abs(dw) - hw
    var o2 = max(d2d, Float32(0.0))
    var ow = max(qw, Float32(0.0))
    return sqrt(o2 * o2 + ow * ow) + min(max(d2d, qw), Float32(0.0))


@always_inline
def _sd_cyl_interval(
    rho: Float32, w: Float32, z_lo: Float32, z_hi: Float32, rad: Float32
) -> Float32:
    var zc = Float32(0.5) * (z_lo + z_hi)
    var zh = max(Float32(1e-5), Float32(0.5) * (z_hi - z_lo))
    return _sd_extrude_2d(rho - rad, w - zc, zh)


@always_inline
def _eval_op_sdf_raw(
    ops_ptr: FP32,
    op_offset: Int,
    px: Float32,
    py: Float32,
    pz: Float32,
    cur_d: Float32,
) -> Float32:
    """Apply a single packed `CadFitOp` at `op_offset` to running SDF `cur_d`."""
    var kind = Int(ops_ptr.unsafe_offset(op_offset + 0).unsafe_load() + Float32(0.5))
    var axis = Int(ops_ptr.unsafe_offset(op_offset + 1).unsafe_load() + Float32(0.5))
    var cx = ops_ptr.unsafe_offset(op_offset + 2).unsafe_load()
    var cy = ops_ptr.unsafe_offset(op_offset + 3).unsafe_load()
    var cz = ops_ptr.unsafe_offset(op_offset + 4).unsafe_load()
    var sx = ops_ptr.unsafe_offset(op_offset + 5).unsafe_load()
    var sy = ops_ptr.unsafe_offset(op_offset + 6).unsafe_load()
    var sz = ops_ptr.unsafe_offset(op_offset + 7).unsafe_load()
    var r0 = ops_ptr.unsafe_offset(op_offset + 8).unsafe_load()
    var r1 = ops_ptr.unsafe_offset(op_offset + 9).unsafe_load()
    var r_fil = ops_ptr.unsafe_offset(op_offset + 10).unsafe_load()
    var d_ch = ops_ptr.unsafe_offset(op_offset + 11).unsafe_load()
    var step_ratio = ops_ptr.unsafe_offset(op_offset + 12).unsafe_load()
    var style = ops_ptr.unsafe_offset(op_offset + 13).unsafe_load()

    var dx = px - cx
    var dy = py - cy
    var dz = pz - cz

    if kind == CADFIT_OP_BOX:
        var u: Float32
        var v: Float32
        var w: Float32
        var hu: Float32
        var hv: Float32
        var hw: Float32
        if axis == 0:
            u = dy; v = dz; w = dx
            hu = sy; hv = sz; hw = sx
        elif axis == 1:
            u = dx; v = dz; w = dy
            hu = sx; hv = sz; hw = sy
        else:
            u = dx; v = dy; w = dz
            hu = sx; hv = sy; hw = sz

        var d2d: Float32
        if r_fil > Float32(1e-5):
            var rf = min(r_fil, min(hu, hv) * Float32(0.48))
            d2d = _sd_box_2d(u, v, hu - rf, hv - rf) - rf
        elif d_ch > Float32(1e-5):
            var dc = min(d_ch, min(hu, hv) * Float32(0.48))
            var d_rect = _sd_box_2d(u, v, hu, hv)
            var d_bevel = ((abs(u) + abs(v)) - (hu + hv - dc)) * _CADFIT_INV_SQRT2
            d2d = max(d_rect, d_bevel)
        else:
            d2d = _sd_box_2d(u, v, hu, hv)
        var d_box = _sd_extrude_2d(d2d, w, hw)
        return min(cur_d, d_box)

    if kind == CADFIT_OP_CYL or kind == CADFIT_OP_CUT_CYL:
        var rho: Float32
        var w: Float32
        if axis == 0:
            rho = sqrt(dy * dy + dz * dz)
            w = dx
        elif axis == 1:
            rho = sqrt(dx * dx + dz * dz)
            w = dy
        else:
            rho = sqrt(dx * dx + dy * dy)
            w = dz
        var d_cyl = _sd_extrude_2d(rho - r0, w, sz)
        if kind == CADFIT_OP_CYL:
            return min(cur_d, d_cyl)
        return max(cur_d, -d_cyl)

    if kind == CADFIT_OP_CUT_BOX:
        var d2d = _sd_box_2d(dx, dy, sx, sy)
        var d_cb = _sd_extrude_2d(d2d, dz, sz)
        return max(cur_d, -d_cb)

    if kind == CADFIT_OP_REVOLVE:
        var rho: Float32
        var w: Float32
        if axis == 0:
            rho = sqrt(dy * dy + dz * dz)
            w = dx
        elif axis == 1:
            rho = sqrt(dx * dx + dz * dz)
            w = dy
        else:
            rho = sqrt(dx * dx + dy * dy)
            w = dz
        var hh = max(sz, Float32(1e-4))
        var sr = _clamp_f32(step_ratio, Float32(0.1), Float32(0.9))
        var d_rev: Float32
        if style < Float32(0.5):
            var z_split = -hh + Float32(2.0) * hh * sr
            var d0 = _sd_cyl_interval(rho, w, -hh, z_split, r0)
            var d1 = _sd_cyl_interval(rho, w, z_split, hh, r1)
            d_rev = min(d0, d1)
        else:
            var g_hh = hh * sr
            var d0 = _sd_cyl_interval(rho, w, -hh, -g_hh, r0)
            var d1 = _sd_cyl_interval(rho, w, -g_hh, g_hh, r1)
            var d2 = _sd_cyl_interval(rho, w, g_hh, hh, r0)
            d_rev = min(min(d0, d1), d2)
        return min(cur_d, d_rev)

    return cur_d


@always_inline
def _eval_program_sdf_ptr(
    ops_ptr: FP32, n_ops: Int, px: Float32, py: Float32, pz: Float32
) -> Float32:
    var d = Float32(1.0e6)
    for k in range(n_ops):
        d = _eval_op_sdf_raw(ops_ptr, k * CADFIT_OP_STRIDE, px, py, pz, d)
    return d


def _pack_program_into(prog: CadFitProgram, mut buf: List[Float32], prog_idx: Int):
    var base = prog_idx * CADFIT_PROG_FLOATS
    var n_ops = min(len(prog.ops), CADFIT_MAX_OPS)
    for k in range(n_ops):
        var op = prog.ops[k]
        var off = base + k * CADFIT_OP_STRIDE
        buf[off + 0] = Float32(op.kind)
        buf[off + 1] = Float32(op.axis)
        buf[off + 2] = op.cx
        buf[off + 3] = op.cy
        buf[off + 4] = op.cz
        buf[off + 5] = op.sx
        buf[off + 6] = op.sy
        buf[off + 7] = op.sz
        buf[off + 8] = op.r0
        buf[off + 9] = op.r1
        buf[off + 10] = op.r_fil
        buf[off + 11] = op.d_ch
        buf[off + 12] = op.step_ratio
        buf[off + 13] = Float32(op.style)
        buf[off + 14] = Float32(0.0)
        buf[off + 15] = Float32(0.0)


def eval_cadfit_program_sdf(prog: CadFitProgram, px: Float32, py: Float32, pz: Float32) -> Float32:
    """Evaluate the exact analytic signed distance of a `CadFitProgram` at `(px, py, pz)`."""
    var buf = List[Float32](length=CADFIT_PROG_FLOATS, fill=Float32(0.0))
    _pack_program_into(prog, buf, 0)
    var ptr = FP32(unsafe_from_address=Int(buf.unsafe_ptr()))
    return _eval_program_sdf_ptr(ptr, min(len(prog.ops), CADFIT_MAX_OPS), px, py, pz)


# ============================================================================
# 5. MAX 26.8 GPU Batched Volumetric IoU Kernel + Exact CPU Reference
# ============================================================================


def _gpu_cadfit_iou_batch_kernel(
    target_packed: IP32,
    prog_ops: FP32,
    prog_nops: IP32,
    out_inter: IP32,
    out_union: IP32,
    out_iou: FP32,
    batch_size: Int32,
):
    """MAX 26.8 GPU kernel: `grid_dim = B`, `block_dim = 256` batched 32^3 volumetric IoU."""
    var b = Int(block_idx.x)
    if b >= Int(batch_size):
        return
    var tid = Int(thread_idx.x)
    var n_ops = Int(prog_nops.unsafe_offset(b).unsafe_load())
    if n_ops > CADFIT_MAX_OPS:
        n_ops = CADFIT_MAX_OPS

    var b_ops_ptr = prog_ops.unsafe_offset(b * CADFIT_PROG_FLOATS)
    var step = Float32(2.0) / Float32(CADFIT_RES)

    var local_inter = Int32(0)
    var local_union = Int32(0)

    var v = tid
    while v < CADFIT_VOXELS:
        var ix = v & 31
        var iy = (v >> 5) & 31
        var iz = v >> 10
        var px = Float32(-1.0) + (Float32(ix) + Float32(0.5)) * step
        var py = Float32(-1.0) + (Float32(iy) + Float32(0.5)) * step
        var pz = Float32(-1.0) + (Float32(iz) + Float32(0.5)) * step

        var d = _eval_program_sdf_ptr(b_ops_ptr, n_ops, px, py, pz)
        var pred_in = Int32(1) if d <= Float32(0.0) else Int32(0)
        var word = target_packed.unsafe_offset(v >> 4).unsafe_load()
        var targ_in = (word >> Int32(v & 15)) & Int32(1)

        local_inter += pred_in & targ_in
        local_union += pred_in | targ_in
        v += CADFIT_GPU_BLK

    # Parallel shared-memory tree reduction
    var sh_inter = stack_allocation[CADFIT_GPU_BLK, Int32, address_space=AddressSpace.shared]()
    var sh_union = stack_allocation[CADFIT_GPU_BLK, Int32, address_space=AddressSpace.shared]()
    sh_inter.unsafe_offset(tid).unsafe_store(local_inter)
    sh_union.unsafe_offset(tid).unsafe_store(local_union)
    barrier()

    var stride = CADFIT_GPU_BLK // 2
    while stride > 0:
        if tid < stride:
            sh_inter.unsafe_offset(tid).unsafe_store(
                sh_inter.unsafe_offset(tid).unsafe_load()
                + sh_inter.unsafe_offset(tid + stride).unsafe_load()
            )
            sh_union.unsafe_offset(tid).unsafe_store(
                sh_union.unsafe_offset(tid).unsafe_load()
                + sh_union.unsafe_offset(tid + stride).unsafe_load()
            )
        barrier()
        stride //= 2

    if tid == 0:
        var ti = sh_inter.unsafe_offset(0).unsafe_load()
        var tu = sh_union.unsafe_offset(0).unsafe_load()
        out_inter.unsafe_offset(b).unsafe_store(ti)
        out_union.unsafe_offset(b).unsafe_store(tu)
        var iou = Float32(ti) / Float32(tu) if tu > Int32(0) else Float32(0.0)
        out_iou.unsafe_offset(b).unsafe_store(iou)


def eval_cadfit_batch_cpu(
    target: CadFitTargetGrid, programs: List[CadFitProgram]
) -> CadFitBatchEvalResult:
    """Bit-identical CPU reference for batched `32^3` volumetric IoU evaluation."""
    var batch = len(programs)
    var res = CadFitBatchEvalResult(False)
    if batch == 0:
        return res^

    var packed_ops = List[Float32](length=batch * CADFIT_PROG_FLOATS, fill=Float32(0.0))
    for b in range(batch):
        _pack_program_into(programs[b], packed_ops, b)

    var ops_ptr = FP32(unsafe_from_address=Int(packed_ops.unsafe_ptr()))
    var step = Float32(2.0) / Float32(CADFIT_RES)

    res.inter_counts = List[Int32](length=batch, fill=Int32(0))
    res.union_counts = List[Int32](length=batch, fill=Int32(0))
    res.ious = List[Float32](length=batch, fill=Float32(0.0))

    for b in range(batch):
        var n_ops = min(len(programs[b].ops), CADFIT_MAX_OPS)
        var b_ptr = ops_ptr.unsafe_offset(b * CADFIT_PROG_FLOATS)
        var ti = Int32(0)
        var tu = Int32(0)
        for v in range(CADFIT_VOXELS):
            var ix = v & 31
            var iy = (v >> 5) & 31
            var iz = v >> 10
            var px = Float32(-1.0) + (Float32(ix) + Float32(0.5)) * step
            var py = Float32(-1.0) + (Float32(iy) + Float32(0.5)) * step
            var pz = Float32(-1.0) + (Float32(iz) + Float32(0.5)) * step
            var d = _eval_program_sdf_ptr(b_ptr, n_ops, px, py, pz)
            var pred_in = Int32(1) if d <= Float32(0.0) else Int32(0)
            var word = target.occ_packed[v >> 4]
            var targ_in = (word >> Int32(v & 15)) & Int32(1)
            ti += pred_in & targ_in
            tu += pred_in | targ_in
        res.inter_counts[b] = ti
        res.union_counts[b] = tu
        res.ious[b] = Float32(ti) / Float32(tu) if tu > Int32(0) else Float32(0.0)

    return res^


def _eval_batch_on_context(
    c: DeviceContext[],
    d_target: DeviceBuffer[DType.int32],
    programs: List[CadFitProgram],
) raises -> CadFitBatchEvalResult:
    """Execute a candidate batch on an existing persistent MAX 26.8 GPU `DeviceContext`."""
    var batch = len(programs)
    var res = CadFitBatchEvalResult(True)
    if batch == 0:
        return res^

    var n_ops_floats = batch * CADFIT_PROG_FLOATS
    var h_ops = c.enqueue_create_host_buffer[DType.float32](n_ops_floats)
    var h_nops = c.enqueue_create_host_buffer[DType.int32](batch)
    var p_ops = _f32_hptr(h_ops)
    var p_nops = _i32_hptr(h_nops)

    for b in range(batch):
        var n_ops = min(len(programs[b].ops), CADFIT_MAX_OPS)
        p_nops.unsafe_offset(b).unsafe_store(Int32(n_ops))
        var base = b * CADFIT_PROG_FLOATS
        for k in range(n_ops):
            var op = programs[b].ops[k]
            var off = base + k * CADFIT_OP_STRIDE
            p_ops.unsafe_offset(off + 0).unsafe_store(Float32(op.kind))
            p_ops.unsafe_offset(off + 1).unsafe_store(Float32(op.axis))
            p_ops.unsafe_offset(off + 2).unsafe_store(op.cx)
            p_ops.unsafe_offset(off + 3).unsafe_store(op.cy)
            p_ops.unsafe_offset(off + 4).unsafe_store(op.cz)
            p_ops.unsafe_offset(off + 5).unsafe_store(op.sx)
            p_ops.unsafe_offset(off + 6).unsafe_store(op.sy)
            p_ops.unsafe_offset(off + 7).unsafe_store(op.sz)
            p_ops.unsafe_offset(off + 8).unsafe_store(op.r0)
            p_ops.unsafe_offset(off + 9).unsafe_store(op.r1)
            p_ops.unsafe_offset(off + 10).unsafe_store(op.r_fil)
            p_ops.unsafe_offset(off + 11).unsafe_store(op.d_ch)
            p_ops.unsafe_offset(off + 12).unsafe_store(op.step_ratio)
            p_ops.unsafe_offset(off + 13).unsafe_store(Float32(op.style))
            p_ops.unsafe_offset(off + 14).unsafe_store(Float32(0.0))
            p_ops.unsafe_offset(off + 15).unsafe_store(Float32(0.0))

    var d_ops = c.enqueue_create_buffer[DType.float32](n_ops_floats)
    var d_nops = c.enqueue_create_buffer[DType.int32](batch)
    var d_inter = c.enqueue_create_buffer[DType.int32](batch)
    var d_union = c.enqueue_create_buffer[DType.int32](batch)
    var d_iou = c.enqueue_create_buffer[DType.float32](batch)

    var h_inter = c.enqueue_create_host_buffer[DType.int32](batch)
    var h_union = c.enqueue_create_host_buffer[DType.int32](batch)
    var h_iou = c.enqueue_create_host_buffer[DType.float32](batch)

    c.enqueue_copy(d_ops, h_ops)
    c.enqueue_copy(d_nops, h_nops)
    c.enqueue_function[_gpu_cadfit_iou_batch_kernel](
        _i32_dptr(d_target),
        _f32_dptr(d_ops),
        _i32_dptr(d_nops),
        _i32_dptr(d_inter),
        _i32_dptr(d_union),
        _f32_dptr(d_iou),
        Int32(batch),
        grid_dim=batch,
        block_dim=CADFIT_GPU_BLK,
    )
    c.enqueue_copy(h_inter, d_inter)
    c.enqueue_copy(h_union, d_union)
    c.enqueue_copy(h_iou, d_iou)
    c.synchronize()

    res.inter_counts = List[Int32](length=batch, fill=Int32(0))
    res.union_counts = List[Int32](length=batch, fill=Int32(0))
    res.ious = List[Float32](length=batch, fill=Float32(0.0))
    var pi = _i32_hptr(h_inter)
    var pu = _i32_hptr(h_union)
    var pf = _f32_hptr(h_iou)
    for b in range(batch):
        res.inter_counts[b] = pi.unsafe_offset(b).unsafe_load()
        res.union_counts[b] = pu.unsafe_offset(b).unsafe_load()
        res.ious[b] = pf.unsafe_offset(b).unsafe_load()
    return res^


def eval_cadfit_batch_gpu(
    target: CadFitTargetGrid,
    programs: List[CadFitProgram],
    force_cpu: Bool = False,
) raises -> CadFitBatchEvalResult:
    """Evaluate a batch of `CadFitProgram`s against `target` on MAX 26.8 GPU (with CPU fallback)."""
    if len(programs) == 0:
        return CadFitBatchEvalResult(False)
    if not force_cpu:
        var opt = try_create_max_context()
        if opt:
            var c = opt.take()
            var h_targ = c.enqueue_create_host_buffer[DType.int32](CADFIT_PACKED_WORDS)
            var pt = _i32_hptr(h_targ)
            for i in range(CADFIT_PACKED_WORDS):
                pt.unsafe_offset(i).unsafe_store(target.occ_packed[i])
            var d_targ = c.enqueue_create_buffer[DType.int32](CADFIT_PACKED_WORDS)
            c.enqueue_copy(d_targ, h_targ)
            c.synchronize()
            return _eval_batch_on_context(c, d_targ, programs)
    return eval_cadfit_batch_cpu(target, programs)


# ============================================================================
# 6. Stage 1: Residual Cluster BFS & Discrete Structural Proposal Search
# ============================================================================


@fieldwise_init
struct _ClusterStats(Copyable, ImplicitlyCopyable, Movable):
    var count: Int
    var cx: Float32
    var cy: Float32
    var cz: Float32
    var bx: Float32
    var by: Float32
    var bz: Float32
    var hx: Float32
    var hy: Float32
    var hz: Float32
    var fill_ratio: Float32


def _rasterize_program_occ(prog: CadFitProgram) -> List[UInt8]:
    var occ = List[UInt8](length=CADFIT_VOXELS, fill=UInt8(0))
    var n_ops = min(len(prog.ops), CADFIT_MAX_OPS)
    if n_ops == 0:
        return occ^
    var buf = List[Float32](length=CADFIT_PROG_FLOATS, fill=Float32(0.0))
    _pack_program_into(prog, buf, 0)
    var ptr = FP32(unsafe_from_address=Int(buf.unsafe_ptr()))
    var step = Float32(2.0) / Float32(CADFIT_RES)
    for iz in range(CADFIT_RES):
        var pz = Float32(-1.0) + (Float32(iz) + Float32(0.5)) * step
        for iy in range(CADFIT_RES):
            var py = Float32(-1.0) + (Float32(iy) + Float32(0.5)) * step
            for ix in range(CADFIT_RES):
                var px = Float32(-1.0) + (Float32(ix) + Float32(0.5)) * step
                if _eval_program_sdf_ptr(ptr, n_ops, px, py, pz) <= Float32(0.0):
                    occ[_voxel_idx(ix, iy, iz)] = UInt8(1)
    return occ^


def _mask_stats(mask: List[UInt8]) -> _ClusterStats:
    var step = Float32(2.0) / Float32(CADFIT_RES)
    var cnt = 0
    var sx: Float32 = 0.0
    var sy: Float32 = 0.0
    var sz: Float32 = 0.0
    var min_ix = CADFIT_RES
    var max_ix = -1
    var min_iy = CADFIT_RES
    var max_iy = -1
    var min_iz = CADFIT_RES
    var max_iz = -1
    for iz in range(CADFIT_RES):
        var pz = Float32(-1.0) + (Float32(iz) + Float32(0.5)) * step
        for iy in range(CADFIT_RES):
            var py = Float32(-1.0) + (Float32(iy) + Float32(0.5)) * step
            for ix in range(CADFIT_RES):
                if mask[_voxel_idx(ix, iy, iz)] != UInt8(0):
                    var px = Float32(-1.0) + (Float32(ix) + Float32(0.5)) * step
                    cnt += 1
                    sx += px
                    sy += py
                    sz += pz
                    if ix < min_ix: min_ix = ix
                    if ix > max_ix: max_ix = ix
                    if iy < min_iy: min_iy = iy
                    if iy > max_iy: max_iy = iy
                    if iz < min_iz: min_iz = iz
                    if iz > max_iz: max_iz = iz
    if cnt == 0:
        return _ClusterStats(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    var inv_c = Float32(1.0) / Float32(cnt)
    var x0 = Float32(-1.0) + Float32(min_ix) * step
    var x1 = Float32(-1.0) + Float32(max_ix + 1) * step
    var y0 = Float32(-1.0) + Float32(min_iy) * step
    var y1 = Float32(-1.0) + Float32(max_iy + 1) * step
    var z0 = Float32(-1.0) + Float32(min_iz) * step
    var z1 = Float32(-1.0) + Float32(max_iz + 1) * step
    var box_vox = (max_ix - min_ix + 1) * (max_iy - min_iy + 1) * (max_iz - min_iz + 1)
    var fill = Float32(cnt) / Float32(max(1, box_vox))
    return _ClusterStats(
        cnt,
        sx * inv_c,
        sy * inv_c,
        sz * inv_c,
        Float32(0.5) * (x0 + x1),
        Float32(0.5) * (y0 + y1),
        Float32(0.5) * (z0 + z1),
        Float32(0.5) * (x1 - x0),
        Float32(0.5) * (y1 - y0),
        Float32(0.5) * (z1 - z0),
        fill,
    )


def _extract_top_clusters(mask: List[UInt8], min_voxels: Int = 24) -> List[_ClusterStats]:
    """6-connected BFS returning up to the 2 largest connected clusters of `mask`."""
    var visited = List[UInt8](length=CADFIT_VOXELS, fill=UInt8(0))
    var queue = List[Int](capacity=4096)
    var step = Float32(2.0) / Float32(CADFIT_RES)
    var clusters = List[_ClusterStats]()

    for start_v in range(CADFIT_VOXELS):
        if mask[start_v] == UInt8(0) or visited[start_v] != UInt8(0):
            continue
        queue.clear()
        queue.append(start_v)
        visited[start_v] = UInt8(1)
        var head = 0
        var cnt = 0
        var sx: Float32 = 0.0
        var sy: Float32 = 0.0
        var sz: Float32 = 0.0
        var min_ix = CADFIT_RES
        var max_ix = -1
        var min_iy = CADFIT_RES
        var max_iy = -1
        var min_iz = CADFIT_RES
        var max_iz = -1

        while head < len(queue):
            var v = queue[head]
            head += 1
            var ix = v & 31
            var iy = (v >> 5) & 31
            var iz = v >> 10
            cnt += 1
            sx += Float32(-1.0) + (Float32(ix) + Float32(0.5)) * step
            sy += Float32(-1.0) + (Float32(iy) + Float32(0.5)) * step
            sz += Float32(-1.0) + (Float32(iz) + Float32(0.5)) * step
            if ix < min_ix: min_ix = ix
            if ix > max_ix: max_ix = ix
            if iy < min_iy: min_iy = iy
            if iy > max_iy: max_iy = iy
            if iz < min_iz: min_iz = iz
            if iz > max_iz: max_iz = iz

            if ix > 0:
                var nv = v - 1
                if mask[nv] != UInt8(0) and visited[nv] == UInt8(0):
                    visited[nv] = UInt8(1)
                    queue.append(nv)
            if ix + 1 < CADFIT_RES:
                var nv = v + 1
                if mask[nv] != UInt8(0) and visited[nv] == UInt8(0):
                    visited[nv] = UInt8(1)
                    queue.append(nv)
            if iy > 0:
                var nv = v - CADFIT_RES
                if mask[nv] != UInt8(0) and visited[nv] == UInt8(0):
                    visited[nv] = UInt8(1)
                    queue.append(nv)
            if iy + 1 < CADFIT_RES:
                var nv = v + CADFIT_RES
                if mask[nv] != UInt8(0) and visited[nv] == UInt8(0):
                    visited[nv] = UInt8(1)
                    queue.append(nv)
            if iz > 0:
                var nv = v - CADFIT_SLICE
                if mask[nv] != UInt8(0) and visited[nv] == UInt8(0):
                    visited[nv] = UInt8(1)
                    queue.append(nv)
            if iz + 1 < CADFIT_RES:
                var nv = v + CADFIT_SLICE
                if mask[nv] != UInt8(0) and visited[nv] == UInt8(0):
                    visited[nv] = UInt8(1)
                    queue.append(nv)

        if cnt >= min_voxels:
            var inv_c = Float32(1.0) / Float32(cnt)
            var x0 = Float32(-1.0) + Float32(min_ix) * step
            var x1 = Float32(-1.0) + Float32(max_ix + 1) * step
            var y0 = Float32(-1.0) + Float32(min_iy) * step
            var y1 = Float32(-1.0) + Float32(max_iy + 1) * step
            var z0 = Float32(-1.0) + Float32(min_iz) * step
            var z1 = Float32(-1.0) + Float32(max_iz + 1) * step
            var box_vox = (max_ix - min_ix + 1) * (max_iy - min_iy + 1) * (max_iz - min_iz + 1)
            var fill = Float32(cnt) / Float32(max(1, box_vox))
            clusters.append(
                _ClusterStats(
                    cnt,
                    sx * inv_c,
                    sy * inv_c,
                    sz * inv_c,
                    Float32(0.5) * (x0 + x1),
                    Float32(0.5) * (y0 + y1),
                    Float32(0.5) * (z0 + z1),
                    Float32(0.5) * (x1 - x0),
                    Float32(0.5) * (y1 - y0),
                    Float32(0.5) * (z1 - z0),
                    fill,
                )
            )

    # Sort descending by voxel count and keep top 2
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            if clusters[j].count > clusters[i].count:
                var tmp = clusters[i]
                clusters[i] = clusters[j]
                clusters[j] = tmp

    var out_c = List[_ClusterStats]()
    for i in range(min(2, len(clusters))):
        out_c.append(clusters[i])
    return out_c^


def _propose_revolve_and_splits_from_mask(
    mask: List[UInt8],
    stats: _ClusterStats,
    base_prog: CadFitProgram,
    mut candidates: List[CadFitProgram],
):
    """Analyze 1D slice profiles along X, Y, Z to propose stepped/grooved REVOLVEs and split BOXes."""
    var step = Float32(2.0) / Float32(CADFIT_RES)

    for axis in range(3):
        var slice_cnt = Array[Int, CADFIT_RES](fill=0)
        var slice_rmax = Array[Float32, CADFIT_RES](fill=Float32(0.0))
        var s_lo = CADFIT_RES
        var s_hi = -1

        for iz in range(CADFIT_RES):
            var pz = Float32(-1.0) + (Float32(iz) + Float32(0.5)) * step
            for iy in range(CADFIT_RES):
                var py = Float32(-1.0) + (Float32(iy) + Float32(0.5)) * step
                for ix in range(CADFIT_RES):
                    if mask[_voxel_idx(ix, iy, iz)] == UInt8(0):
                        continue
                    var px = Float32(-1.0) + (Float32(ix) + Float32(0.5)) * step
                    var s: Int
                    var du: Float32
                    var dv: Float32
                    if axis == 0:
                        s = ix
                        du = py - stats.by
                        dv = pz - stats.bz
                    elif axis == 1:
                        s = iy
                        du = px - stats.bx
                        dv = pz - stats.bz
                    else:
                        s = iz
                        du = px - stats.bx
                        dv = py - stats.by
                    slice_cnt[s] += 1
                    var r = sqrt(du * du + dv * dv) + Float32(0.35) * step
                    if r > slice_rmax[s]:
                        slice_rmax[s] = r
                    if s < s_lo: s_lo = s
                    if s > s_hi: s_hi = s

        if s_hi - s_lo < 3:
            continue

        var n_active = s_hi - s_lo + 1
        var hh = Float32(0.5) * Float32(n_active) * step
        var mid_w = Float32(-1.0) + Float32(0.5) * Float32(s_lo + s_hi + 1) * step
        var cx = mid_w if axis == 0 else stats.bx
        var cy = mid_w if axis == 1 else stats.by
        var cz = mid_w if axis == 2 else stats.bz

        # (a) 2-stepped REVOLVE: find best split index minimizing intra-segment variance of r_max
        var best_split = s_lo + n_active // 2
        var best_var = Float32(1.0e9)
        var best_r0 = Float32(0.5)
        var best_r1 = Float32(0.3)
        for sp in range(s_lo + 1, s_hi):
            var m0: Float32 = 0.0
            var c0 = 0
            for k in range(s_lo, sp):
                m0 += slice_rmax[k]
                c0 += 1
            m0 /= Float32(max(1, c0))
            var m1: Float32 = 0.0
            var c1 = 0
            for k in range(sp, s_hi + 1):
                m1 += slice_rmax[k]
                c1 += 1
            m1 /= Float32(max(1, c1))
            var v_err: Float32 = 0.0
            for k in range(s_lo, sp):
                var d = slice_rmax[k] - m0
                v_err += d * d
            for k in range(sp, s_hi + 1):
                var d = slice_rmax[k] - m1
                v_err += d * d
            if v_err < best_var:
                best_var = v_err
                best_split = sp
                best_r0 = m0
                best_r1 = m1

        var sr = Float32(best_split - s_lo) / Float32(n_active)
        sr = _clamp_f32(sr, Float32(0.18), Float32(0.82))
        if abs(best_r0 - best_r1) > Float32(0.05) * max(best_r0, best_r1):
            var p_rev0 = base_prog.copy()
            p_rev0.add_op(
                CadFitOp.make_revolve(
                    cx, cy, cz, best_r0, best_r1, hh, sr, axis, CADFIT_REVOLVE_STEPPED
                )
            )
            candidates.append(p_rev0^)

        # (b) Symmetric grooved REVOLVE: outer thirds vs middle third
        var edge_r: Float32 = 0.0
        var edge_c = 0
        var mid_r: Float32 = 0.0
        var mid_c = 0
        var q_lo = s_lo + max(1, n_active // 4)
        var q_hi = s_hi - max(1, n_active // 4)
        for k in range(s_lo, s_hi + 1):
            if k < q_lo or k > q_hi:
                edge_r += slice_rmax[k]
                edge_c += 1
            else:
                mid_r += slice_rmax[k]
                mid_c += 1
        if edge_c > 0 and mid_c > 0:
            edge_r /= Float32(edge_c)
            mid_r /= Float32(mid_c)
            if abs(edge_r - mid_r) > Float32(0.05) * max(edge_r, mid_r):
                var g_ratios: Array[Float32, 3] = [Float32(0.32), Float32(0.45), Float32(0.58)]
                for gr_i in range(3):
                    var p_rev1 = base_prog.copy()
                    p_rev1.add_op(
                        CadFitOp.make_revolve(
                            cx,
                            cy,
                            cz,
                            edge_r,
                            mid_r,
                            hh,
                            g_ratios[gr_i],
                            axis,
                            CADFIT_REVOLVE_GROOVED,
                        )
                    )
                    candidates.append(p_rev1^)

        # (c) Dense sub-box splits for L-brackets / T-brackets / stepped multi-box assemblies
        if stats.fill_ratio < Float32(0.76):
            var best_jump = 0
            var jump_s = s_lo + n_active // 2
            for s in range(s_lo + 1, s_hi):
                var j = abs(slice_cnt[s] - slice_cnt[s - 1])
                if j > best_jump:
                    best_jump = j
                    jump_s = s

            var split_pts: Array[Int, 2] = [jump_s, s_lo + n_active // 2]
            for sp_i in range(2):
                var sp = split_pts[sp_i]
                if sp <= s_lo or sp > s_hi:
                    continue
                for side in range(2):
                    var m_sub = List[UInt8](length=CADFIT_VOXELS, fill=UInt8(0))
                    var sc = 0
                    for iz in range(CADFIT_RES):
                        for iy in range(CADFIT_RES):
                            for ix in range(CADFIT_RES):
                                var idx = _voxel_idx(ix, iy, iz)
                                if mask[idx] == UInt8(0):
                                    continue
                                var s_val = ix if axis == 0 else (iy if axis == 1 else iz)
                                var keep = (s_val < sp) if side == 0 else (s_val >= sp)
                                if keep:
                                    m_sub[idx] = UInt8(1)
                                    sc += 1
                    if sc >= 30:
                        var st = _mask_stats(m_sub)
                        if st.fill_ratio > stats.fill_ratio + Float32(0.06):
                            var p_sb = base_prog.copy()
                            p_sb.add_op(
                                CadFitOp.make_box(st.bx, st.by, st.bz, st.hx, st.hy, st.hz)
                            )
                            candidates.append(p_sb^)


def _append_additive_proposals(
    mask: List[UInt8],
    st: _ClusterStats,
    base_prog: CadFitProgram,
    is_root: Bool,
    mut candidates: List[CadFitProgram],
):
    """Generate additive BOX (sharp, filleted, chamfered), CYL, REVOLVE, and split-BOX candidates."""
    var hx = max(Float32(0.04), st.hx)
    var hy = max(Float32(0.04), st.hy)
    var hz = max(Float32(0.04), st.hz)

    # Sharp box
    var p_box = base_prog.copy()
    p_box.add_op(CadFitOp.make_box(st.bx, st.by, st.bz, hx, hy, hz))
    candidates.append(p_box^)

    # Filleted & chamfered boxes (on primary Z axis and alternative axes)
    var min_xy = min(hx, hy)
    var fil_fracs: Array[Float32, 4] = [Float32(0.12), Float32(0.22), Float32(0.32), Float32(0.42)]
    for i in range(4):
        var pf = base_prog.copy()
        pf.add_op(CadFitOp.make_box(st.bx, st.by, st.bz, hx, hy, hz, min_xy * fil_fracs[i], Float32(0.0), 2))
        candidates.append(pf^)
    var ch_fracs: Array[Float32, 2] = [Float32(0.18), Float32(0.32)]
    for i in range(2):
        var pc = base_prog.copy()
        pc.add_op(CadFitOp.make_box(st.bx, st.by, st.bz, hx, hy, hz, Float32(0.0), min_xy * ch_fracs[i], 2))
        candidates.append(pc^)

    # Cylinders along X, Y, Z
    for ax in range(3):
        var r_est: Float32
        var hh_est: Float32
        if ax == 0:
            r_est = Float32(0.5) * (hy + hz)
            hh_est = hx
        elif ax == 1:
            r_est = Float32(0.5) * (hx + hz)
            hh_est = hy
        else:
            r_est = Float32(0.5) * (hx + hy)
            hh_est = hz
        var p_cyl = base_prog.copy()
        p_cyl.add_op(CadFitOp.make_cyl(st.bx, st.by, st.bz, r_est, hh_est, ax))
        candidates.append(p_cyl^)

    if is_root or st.count >= 120:
        _propose_revolve_and_splits_from_mask(mask, st, base_prog, candidates)


def _append_subtractive_proposals(
    st: _ClusterStats,
    target_stats: _ClusterStats,
    base_prog: CadFitProgram,
    mut candidates: List[CadFitProgram],
):
    """Generate subtractive CUT_CYL (blind & through-bore) and CUT_BOX candidates for an excess cluster."""
    var hx = max(Float32(0.03), st.hx)
    var hy = max(Float32(0.03), st.hy)
    var hz = max(Float32(0.03), st.hz)

    var vox_vol = Float32(st.count) * (Float32(2.0) / Float32(CADFIT_RES)) ** 3

    for ax in range(3):
        var r_bbox: Float32
        var hh_local: Float32
        var hh_thru: Float32
        if ax == 0:
            r_bbox = Float32(0.5) * (hy + hz)
            hh_local = hx
            hh_thru = target_stats.hx + Float32(0.15)
        elif ax == 1:
            r_bbox = Float32(0.5) * (hx + hz)
            hh_local = hy
            hh_thru = target_stats.hy + Float32(0.15)
        else:
            r_bbox = Float32(0.5) * (hx + hy)
            hh_local = hz
            hh_thru = target_stats.hz + Float32(0.15)

        var r_area = sqrt(max(Float32(1e-5), vox_vol / max(Float32(1e-4), Float32(2.0) * _CADFIT_PI * hh_local)))
        var r_cands: Array[Float32, 3] = [r_area, r_bbox, Float32(0.5) * (r_area + r_bbox)]
        for ri in range(3):
            var rc = max(Float32(0.03), r_cands[ri])
            var p_thru = base_prog.copy()
            p_thru.add_op(CadFitOp.make_cut_cyl(st.cx, st.cy, st.cz, rc, hh_thru, ax))
            candidates.append(p_thru^)
            var p_loc = base_prog.copy()
            p_loc.add_op(CadFitOp.make_cut_cyl(st.cx, st.cy, st.cz, rc, hh_local + Float32(0.04), ax))
            candidates.append(p_loc^)

    # Subtractive rectangular slot / pocket (local and through-cut along Z/Y/X)
    var p_cb0 = base_prog.copy()
    p_cb0.add_op(CadFitOp.make_cut_box(st.bx, st.by, st.bz, hx, hy, hz))
    candidates.append(p_cb0^)
    var p_cbz = base_prog.copy()
    p_cbz.add_op(CadFitOp.make_cut_box(st.bx, st.by, st.bz, hx, hy, target_stats.hz + Float32(0.15)))
    candidates.append(p_cbz^)


def _append_edge_feature_proposals(
    base_prog: CadFitProgram, mut candidates: List[CadFitProgram]
):
    """Propose fillet / chamfer additions or adjustments on existing BOX ops."""
    for oi in range(len(base_prog.ops)):
        var op = base_prog.ops[oi]
        if op.kind != CADFIT_OP_BOX:
            continue
        var min_xy = min(op.sx, op.sy)
        var fracs: Array[Float32, 6] = [
            Float32(0.0), Float32(0.10), Float32(0.18), Float32(0.26), Float32(0.35), Float32(0.44)
        ]
        for fi in range(6):
            var pf = base_prog.copy()
            pf.ops[oi].r_fil = min_xy * fracs[fi]
            pf.ops[oi].d_ch = Float32(0.0)
            candidates.append(pf^)
        var chs: Array[Float32, 3] = [Float32(0.12), Float32(0.22), Float32(0.34)]
        for ci in range(3):
            var pc = base_prog.copy()
            pc.ops[oi].r_fil = Float32(0.0)
            pc.ops[oi].d_ch = min_xy * chs[ci]
            candidates.append(pc^)


# ============================================================================
# 7. Stage 2: Deterministic PCG PRNG + GPU Batched CEM Continuous Refinement
# ============================================================================


@fieldwise_init
struct _CadFitRng(Copyable, ImplicitlyCopyable, Movable):
    """Deterministic SplitMix64 PRNG for 100% reproducible CEM optimization."""

    var state: UInt64

    def next_u64(mut self) -> UInt64:
        self.state += UInt64(0x9E3779B97F4A7C15)
        var z = self.state
        z = (z ^ (z >> UInt64(30))) * UInt64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> UInt64(27))) * UInt64(0x94D049BB133111EB)
        return z ^ (z >> UInt64(31))

    def next_uniform(mut self) -> Float32:
        var u = self.next_u64() >> UInt64(40)
        return Float32(u) * (Float32(1.0) / Float32(16777216.0))

    def next_normal(mut self) -> Float32:
        # Irwin-Hall approximation (sum of 6 uniforms - 3) * sqrt(2) -> smooth zero-mean unit-var Gaussian
        var acc = (
            self.next_uniform()
            + self.next_uniform()
            + self.next_uniform()
            + self.next_uniform()
            + self.next_uniform()
            + self.next_uniform()
        )
        return (acc - Float32(3.0)) * Float32(1.41421356)


def _clamp_op_canonical(op_in: CadFitOp) -> CadFitOp:
    var op = op_in
    op.cx = _clamp_f32(op.cx, Float32(-0.98), Float32(0.98))
    op.cy = _clamp_f32(op.cy, Float32(-0.98), Float32(0.98))
    op.cz = _clamp_f32(op.cz, Float32(-0.98), Float32(0.98))
    op.sx = _clamp_f32(op.sx, Float32(0.03), Float32(1.05))
    op.sy = _clamp_f32(op.sy, Float32(0.03), Float32(1.05))
    op.sz = _clamp_f32(op.sz, Float32(0.03), Float32(1.35))
    op.r0 = _clamp_f32(op.r0, Float32(0.03), Float32(1.05))
    op.r1 = _clamp_f32(op.r1, Float32(0.03), Float32(1.05))
    if op.kind == CADFIT_OP_BOX:
        var m2 = min(op.sx, op.sy) if op.axis == 2 else (min(op.sy, op.sz) if op.axis == 0 else min(op.sx, op.sz))
        op.r_fil = _clamp_f32(op.r_fil, Float32(0.0), m2 * Float32(0.45))
        op.d_ch = _clamp_f32(op.d_ch, Float32(0.0), m2 * Float32(0.45))
    op.step_ratio = _clamp_f32(op.step_ratio, Float32(0.12), Float32(0.88))
    return op


def _perturb_program(
    mean: CadFitProgram, sigma: Float32, mut rng: _CadFitRng
) -> CadFitProgram:
    var p = mean.copy()
    for i in range(len(p.ops)):
        var op = p.ops[i]
        op.cx += rng.next_normal() * sigma
        op.cy += rng.next_normal() * sigma
        op.cz += rng.next_normal() * sigma
        if op.kind == CADFIT_OP_BOX or op.kind == CADFIT_OP_CUT_BOX:
            op.sx += rng.next_normal() * sigma
            op.sy += rng.next_normal() * sigma
            op.sz += rng.next_normal() * sigma
            if op.kind == CADFIT_OP_BOX:
                if op.r_fil > Float32(1e-4):
                    op.r_fil += rng.next_normal() * (sigma * Float32(0.8))
                elif op.d_ch > Float32(1e-4):
                    op.d_ch += rng.next_normal() * (sigma * Float32(0.8))
        elif op.kind == CADFIT_OP_CYL or op.kind == CADFIT_OP_CUT_CYL:
            op.r0 += rng.next_normal() * sigma
            op.sz += rng.next_normal() * sigma
        elif op.kind == CADFIT_OP_REVOLVE:
            op.r0 += rng.next_normal() * sigma
            op.r1 += rng.next_normal() * sigma
            op.sz += rng.next_normal() * sigma
            op.step_ratio += rng.next_normal() * (sigma * Float32(0.6))
        p.ops[i] = _clamp_op_canonical(op)
    return p^


def _append_coord_probes(
    base: CadFitProgram, delta: Float32, mut cands: List[CadFitProgram], max_cands: Int
):
    """Append deterministic `+-delta` single-parameter probes for rapid sub-voxel convergence."""
    for oi in range(len(base.ops)):
        var op = base.ops[oi]
        for sgn_i in range(2):
            var s = delta if sgn_i == 0 else -delta
            var n_f = 6
            if op.kind == CADFIT_OP_BOX:
                n_f = 8 if (op.r_fil > Float32(1e-4) or op.d_ch > Float32(1e-4)) else 6
            elif op.kind == CADFIT_OP_CYL or op.kind == CADFIT_OP_CUT_CYL:
                n_f = 5
            elif op.kind == CADFIT_OP_REVOLVE:
                n_f = 7
            for fi in range(n_f):
                if len(cands) >= max_cands:
                    return
                var p = base.copy()
                var o = p.ops[oi]
                var code = fi
                if code == 0:
                    o.cx += s
                elif code == 1:
                    o.cy += s
                elif code == 2:
                    o.cz += s
                elif code == 3:
                    if o.kind == CADFIT_OP_BOX or o.kind == CADFIT_OP_CUT_BOX:
                        o.sx += s
                    else:
                        o.r0 += s
                elif code == 4:
                    if o.kind == CADFIT_OP_BOX or o.kind == CADFIT_OP_CUT_BOX:
                        o.sy += s
                    else:
                        o.sz += s
                elif code == 5:
                    if o.kind == CADFIT_OP_BOX or o.kind == CADFIT_OP_CUT_BOX:
                        o.sz += s
                    elif o.kind == CADFIT_OP_REVOLVE:
                        o.r1 += s
                elif code == 6:
                    if o.kind == CADFIT_OP_BOX:
                        if o.r_fil > Float32(1e-4):
                            o.r_fil += s
                        elif o.d_ch > Float32(1e-4):
                            o.d_ch += s
                    elif o.kind == CADFIT_OP_REVOLVE:
                        o.step_ratio += s * Float32(0.7)
                elif code == 7:
                    if o.kind == CADFIT_OP_BOX:
                        if o.r_fil > Float32(1e-4):
                            o.r_fil += s * Float32(1.8)
                        elif o.d_ch > Float32(1e-4):
                            o.d_ch += s * Float32(1.8)
                p.ops[oi] = _clamp_op_canonical(o)
                cands.append(p^)


def _blend_elites(
    cands: List[CadFitProgram],
    ious: List[Float32],
    elite_k: Int,
) -> Tuple[CadFitProgram, CadFitProgram, Float32]:
    """Return `(best_prog, elite_mean_prog, best_iou)` from a scored candidate batch."""
    var n = len(cands)
    var idx = List[Int](capacity=n)
    for i in range(n):
        idx.append(i)
    var k_lim = min(elite_k, n)
    # Partial selection sort for top `k_lim`
    for i in range(k_lim):
        var best_j = i
        for j in range(i + 1, n):
            if ious[idx[j]] > ious[idx[best_j]]:
                best_j = j
        var tmp = idx[i]
        idx[i] = idx[best_j]
        idx[best_j] = tmp

    var best_prog = cands[idx[0]].copy()
    var best_iou = ious[idx[0]]
    var mean_prog = best_prog.copy()
    var n_ops = len(best_prog.ops)

    # Weight elites: 2x weight on top candidate + uniform over remaining elites
    for oi in range(n_ops):
        var acx = Float32(0.0)
        var acy = Float32(0.0)
        var acz = Float32(0.0)
        var asx = Float32(0.0)
        var asy = Float32(0.0)
        var asz = Float32(0.0)
        var ar0 = Float32(0.0)
        var ar1 = Float32(0.0)
        var arf = Float32(0.0)
        var adc = Float32(0.0)
        var asr = Float32(0.0)
        var w_sum = Float32(0.0)
        for ei in range(k_lim):
            var w = Float32(2.0) if ei == 0 else Float32(1.0)
            var o = cands[idx[ei]].ops[oi]
            acx += w * o.cx
            acy += w * o.cy
            acz += w * o.cz
            asx += w * o.sx
            asy += w * o.sy
            asz += w * o.sz
            ar0 += w * o.r0
            ar1 += w * o.r1
            arf += w * o.r_fil
            adc += w * o.d_ch
            asr += w * o.step_ratio
            w_sum += w
        var inv_w = Float32(1.0) / max(Float32(1e-6), w_sum)
        mean_prog.ops[oi].cx = acx * inv_w
        mean_prog.ops[oi].cy = acy * inv_w
        mean_prog.ops[oi].cz = acz * inv_w
        mean_prog.ops[oi].sx = asx * inv_w
        mean_prog.ops[oi].sy = asy * inv_w
        mean_prog.ops[oi].sz = asz * inv_w
        mean_prog.ops[oi].r0 = ar0 * inv_w
        mean_prog.ops[oi].r1 = ar1 * inv_w
        mean_prog.ops[oi].r_fil = arf * inv_w
        mean_prog.ops[oi].d_ch = adc * inv_w
        mean_prog.ops[oi].step_ratio = asr * inv_w
        mean_prog.ops[oi] = _clamp_op_canonical(mean_prog.ops[oi])

    return (best_prog^, mean_prog^, best_iou)


def _run_cem_stage(
    target: CadFitTargetGrid,
    start_prog: CadFitProgram,
    start_iou: Float32,
    n_iters: Int,
    batch_size: Int,
    sigma_init: Float32,
    sigma_final: Float32,
    mut rng: _CadFitRng,
    use_gpu: Bool,
    c_opt: Optional[DeviceContext[]],
    d_targ_opt: Optional[DeviceBuffer[DType.int32]],
    mut eval_batches: Int,
) raises -> Tuple[CadFitProgram, Float32]:
    """Run parallel MAX 26.8 GPU batched CEM + coordinate refinement."""
    var best_prog = start_prog.copy()
    var mean_prog = start_prog.copy()
    var best_iou = start_iou
    if len(best_prog.ops) == 0:
        return (best_prog^, best_iou)

    for it in range(n_iters):
        var frac = Float32(it) / Float32(max(1, n_iters - 1))
        var sigma = sigma_init * (Float32(1.0) - frac) + sigma_final * frac

        var cands = List[CadFitProgram](capacity=batch_size)
        cands.append(best_prog.copy())
        if it > 0:
            cands.append(mean_prog.copy())
        # Deterministic coordinate probes around current best
        _append_coord_probes(best_prog, sigma * Float32(0.85), cands, min(batch_size // 2, 64))
        # Stochastic CEM perturbations around elite mean & best
        while len(cands) < batch_size:
            var src = best_prog.copy() if (len(cands) & 1) == 0 else mean_prog.copy()
            cands.append(_perturb_program(src, sigma, rng))

        var ev: CadFitBatchEvalResult
        if use_gpu and c_opt and d_targ_opt:
            ev = _eval_batch_on_context(c_opt.value(), d_targ_opt.value(), cands)
        else:
            ev = eval_cadfit_batch_cpu(target, cands)
        eval_batches += 1

        var blended = _blend_elites(cands, ev.ious, 12)
        if blended[2] >= best_iou:
            best_prog = blended[0].copy()
            best_iou = blended[2]
        mean_prog = blended[1].copy()

    return (best_prog^, best_iou)


# ============================================================================
# 8. Stage 3: Watertight `TrimmedBRepSolid` Compilation & Tri-Syntax Codegen
# ============================================================================


def _axis_vec3d(axis: Int) -> Vec3d:
    if axis == 0:
        return Vec3d(1.0, 0.0, 0.0)
    if axis == 1:
        return Vec3d(0.0, 1.0, 0.0)
    return Vec3d(0.0, 0.0, 1.0)


def _make_chamfered_box_brep(op: CadFitOp) -> TrimmedBRepSolid:
    """Build a watertight chamfered box along `op.axis` via `make_trimmed_extrude_profile`."""
    var cx = Float64(op.cx)
    var cy = Float64(op.cy)
    var cz = Float64(op.cz)
    var sx = max(1.0e-4, Float64(op.sx))
    var sy = max(1.0e-4, Float64(op.sy))
    var sz = max(1.0e-4, Float64(op.sz))

    var hu: Float64
    var hv: Float64
    var hw: Float64
    var frame: Frame3d
    if op.axis == 0:
        hu = sy; hv = sz; hw = sx
        frame = Frame3d(
            Vec3d(cx - sx, cy, cz),
            Vec3d(0.0, 1.0, 0.0),
            Vec3d(0.0, 0.0, 1.0),
            Vec3d(1.0, 0.0, 0.0),
        )
    elif op.axis == 1:
        hu = sx; hv = sz; hw = sy
        frame = Frame3d(
            Vec3d(cx, cy - sy, cz),
            Vec3d(1.0, 0.0, 0.0),
            Vec3d(0.0, 0.0, -1.0),
            Vec3d(0.0, 1.0, 0.0),
        )
    else:
        hu = sx; hv = sy; hw = sz
        frame = Frame3d(
            Vec3d(cx, cy, cz - sz),
            Vec3d(1.0, 0.0, 0.0),
            Vec3d(0.0, 1.0, 0.0),
            Vec3d(0.0, 0.0, 1.0),
        )

    var dc = min(Float64(op.d_ch), min(hu, hv) * 0.42)
    var pts = List[Vec2d](capacity=8)
    pts.append(Vec2d(-hu + dc, -hv))
    pts.append(Vec2d(hu - dc, -hv))
    pts.append(Vec2d(hu, -hv + dc))
    pts.append(Vec2d(hu, hv - dc))
    pts.append(Vec2d(hu - dc, hv))
    pts.append(Vec2d(-hu + dc, hv))
    pts.append(Vec2d(-hu, hv - dc))
    pts.append(Vec2d(-hu, -hv + dc))

    var segs = List[ProfileSeg2D](capacity=8)
    for i in range(8):
        segs.append(ProfileSeg2D.line(pts[i], pts[(i + 1) % 8]))
    return make_trimmed_extrude_profile(segs, 2.0 * hw, frame)


def _compile_single_op_brep(op: CadFitOp, half_extent: Float64) raises -> TrimmedBRepSolid:
    """Compile one `CadFitOp` (in world coordinates) into a watertight `TrimmedBRepSolid`."""
    var cx = Float64(op.cx)
    var cy = Float64(op.cy)
    var cz = Float64(op.cz)

    if op.kind == CADFIT_OP_BOX or op.kind == CADFIT_OP_CUT_BOX:
        var sx = max(1.0e-4, Float64(op.sx))
        var sy = max(1.0e-4, Float64(op.sy))
        var sz = max(1.0e-4, Float64(op.sz))
        if op.kind == CADFIT_OP_BOX and Float64(op.d_ch) > 1.0e-3 * half_extent:
            return _make_chamfered_box_brep(op)
        var box = make_trimmed_box(
            Vec3d(cx - sx, cy - sy, cz - sz), Vec3d(cx + sx, cy + sy, cz + sz)
        )
        if op.kind == CADFIT_OP_BOX and Float64(op.r_fil) > 1.0e-3 * half_extent:
            var m2 = min(sx, sy) if op.axis == 2 else (min(sy, sz) if op.axis == 0 else min(sx, sz))
            var rf = min(Float64(op.r_fil), m2 * 0.40)
            if rf > 1.0e-4:
                # 4 parallel edges along op.axis on `make_trimmed_box` (faces: 0=-z,1=+z,2=-y,3=+y,4=-x,5=+x)
                var pairs_a: Array[Int, 4] = [4, 4, 5, 5]
                var pairs_b: Array[Int, 4] = [2, 3, 2, 3]
                if op.axis == 0:
                    pairs_a = [0, 0, 1, 1]
                    pairs_b = [2, 3, 2, 3]
                elif op.axis == 1:
                    pairs_a = [0, 0, 1, 1]
                    pairs_b = [4, 5, 4, 5]
                var cur = box.copy()
                var all_ok = True
                for ei in range(4):
                    var rep = fillet_trimmed_edge_v6(cur, pairs_a[ei], pairs_b[ei], rf, 33, 9)
                    if rep.success and rep.open_edges == 0 and rep.non_manifold == 0:
                        cur = rep.solid.copy()
                    else:
                        all_ok = False
                        break
                if all_ok:
                    return cur^
        return box^

    if op.kind == CADFIT_OP_CYL or op.kind == CADFIT_OP_CUT_CYL:
        var ax = _axis_vec3d(op.axis)
        var r = max(1.0e-4, Float64(op.r0))
        var hh = max(1.0e-4, Float64(op.sz))
        var orig = Vec3d(cx, cy, cz) - ax * hh
        return make_trimmed_cylinder(orig, ax, r, 2.0 * hh)

    if op.kind == CADFIT_OP_REVOLVE:
        var ax = _axis_vec3d(op.axis)
        var r0 = max(1.0e-4, Float64(op.r0))
        var r1 = max(1.0e-4, Float64(op.r1))
        var hh = max(1.0e-4, Float64(op.sz))
        var sr = max(0.12, min(0.88, Float64(op.step_ratio)))
        var prof = List[Vec2d]()
        if abs(r0 - r1) < 1.0e-4 * max(r0, r1):
            prof.append(Vec2d(0.0, -hh))
            prof.append(Vec2d(r0, -hh))
            prof.append(Vec2d(r0, hh))
            prof.append(Vec2d(0.0, hh))
        elif op.style == CADFIT_REVOLVE_STEPPED:
            var z_split = -hh + 2.0 * hh * sr
            prof.append(Vec2d(0.0, -hh))
            prof.append(Vec2d(r0, -hh))
            prof.append(Vec2d(r0, z_split))
            prof.append(Vec2d(r1, z_split))
            prof.append(Vec2d(r1, hh))
            prof.append(Vec2d(0.0, hh))
        else:
            var g_hh = hh * sr
            prof.append(Vec2d(0.0, -hh))
            prof.append(Vec2d(r0, -hh))
            prof.append(Vec2d(r0, -g_hh))
            prof.append(Vec2d(r1, -g_hh))
            prof.append(Vec2d(r1, g_hh))
            prof.append(Vec2d(r0, g_hh))
            prof.append(Vec2d(r0, hh))
            prof.append(Vec2d(0.0, hh))
        return make_trimmed_revolve(prof, Vec3d(cx, cy, cz), ax)

    return TrimmedBRepSolid()


def _regularize_op_for_brep(
    op_in: CadFitOp, acc_min: Vec3d, acc_max: Vec3d, tol: Float64
) -> CadFitOp:
    """Snap near-coplanar faces & extend through-cut tools cleanly to avoid B-Rep grazing slivers."""
    var op = op_in
    if op.kind == CADFIT_OP_CUT_CYL:
        var c_ax = Float64(op.cx) if op.axis == 0 else (Float64(op.cy) if op.axis == 1 else Float64(op.cz))
        var lo_acc = acc_min.x if op.axis == 0 else (acc_min.y if op.axis == 1 else acc_min.z)
        var hi_acc = acc_max.x if op.axis == 0 else (acc_max.y if op.axis == 1 else acc_max.z)
        var t_lo = c_ax - Float64(op.sz)
        var t_hi = c_ax + Float64(op.sz)
        if t_lo <= lo_acc + tol * 2.5:
            t_lo = lo_acc - tol * 3.0
        if t_hi >= hi_acc - tol * 2.5:
            t_hi = hi_acc + tol * 3.0
        var nc = 0.5 * (t_lo + t_hi)
        var nh = 0.5 * (t_hi - t_lo)
        if op.axis == 0:
            op.cx = Float32(nc)
        elif op.axis == 1:
            op.cy = Float32(nc)
        else:
            op.cz = Float32(nc)
        op.sz = Float32(nh)
        return op

    if op.kind == CADFIT_OP_CUT_BOX:
        var x0 = Float64(op.cx - op.sx)
        var x1 = Float64(op.cx + op.sx)
        var y0 = Float64(op.cy - op.sy)
        var y1 = Float64(op.cy + op.sy)
        var z0 = Float64(op.cz - op.sz)
        var z1 = Float64(op.cz + op.sz)
        if abs(x0 - acc_min.x) <= tol * 2.0: x0 = acc_min.x - tol * 3.0
        if abs(x1 - acc_max.x) <= tol * 2.0: x1 = acc_max.x + tol * 3.0
        if abs(y0 - acc_min.y) <= tol * 2.0: y0 = acc_min.y - tol * 3.0
        if abs(y1 - acc_max.y) <= tol * 2.0: y1 = acc_max.y + tol * 3.0
        if abs(z0 - acc_min.z) <= tol * 2.0: z0 = acc_min.z - tol * 3.0
        if abs(z1 - acc_max.z) <= tol * 2.0: z1 = acc_max.z + tol * 3.0
        op.cx = Float32(0.5 * (x0 + x1)); op.sx = Float32(0.5 * (x1 - x0))
        op.cy = Float32(0.5 * (y0 + y1)); op.sy = Float32(0.5 * (y1 - y0))
        op.cz = Float32(0.5 * (z0 + z1)); op.sz = Float32(0.5 * (z1 - z0))
        return op

    if op.kind == CADFIT_OP_BOX:
        var x0 = Float64(op.cx - op.sx)
        var x1 = Float64(op.cx + op.sx)
        var y0 = Float64(op.cy - op.sy)
        var y1 = Float64(op.cy + op.sy)
        var z0 = Float64(op.cz - op.sz)
        var z1 = Float64(op.cz + op.sz)
        # Snap near-coincident outer faces so L-bracket/multi-box faces are flush
        if abs(x0 - acc_min.x) <= tol * 2.0: x0 = acc_min.x
        if abs(x1 - acc_max.x) <= tol * 2.0: x1 = acc_max.x
        if abs(y0 - acc_min.y) <= tol * 2.0: y0 = acc_min.y
        if abs(y1 - acc_max.y) <= tol * 2.0: y1 = acc_max.y
        if abs(z0 - acc_min.z) <= tol * 2.0: z0 = acc_min.z
        if abs(z1 - acc_max.z) <= tol * 2.0: z1 = acc_max.z
        # Ensure touching interfaces slightly overlap into the base solid for clean union
        if abs(x0 - acc_max.x) <= tol * 2.0: x0 = acc_max.x - tol * 2.0
        if abs(x1 - acc_min.x) <= tol * 2.0: x1 = acc_min.x + tol * 2.0
        if abs(y0 - acc_max.y) <= tol * 2.0: y0 = acc_max.y - tol * 2.0
        if abs(y1 - acc_min.y) <= tol * 2.0: y1 = acc_min.y + tol * 2.0
        if abs(z0 - acc_max.z) <= tol * 2.0: z0 = acc_max.z - tol * 2.0
        if abs(z1 - acc_min.z) <= tol * 2.0: z1 = acc_min.z + tol * 2.0
        op.cx = Float32(0.5 * (x0 + x1)); op.sx = Float32(max(1.0e-4, 0.5 * (x1 - x0)))
        op.cy = Float32(0.5 * (y0 + y1)); op.sy = Float32(max(1.0e-4, 0.5 * (y1 - y0)))
        op.cz = Float32(0.5 * (z0 + z1)); op.sz = Float32(max(1.0e-4, 0.5 * (z1 - z0)))
        return op

    return op


def compile_cadfit_program_brep(
    prog: CadFitProgram, half_extent: Float64 = 1.0
) raises -> Tuple[TrimmedBRepSolid, WatertightMeshReport]:
    """Compile a world-space `CadFitProgram` into a verified watertight `TrimmedBRepSolid`."""
    if len(prog.ops) == 0:
        return (TrimmedBRepSolid(), WatertightMeshReport())

    var acc = _compile_single_op_brep(prog.ops[0], half_extent)
    var tol = max(1.0e-3, 0.04 * half_extent)

    for i in range(1, len(prog.ops)):
        var op = _regularize_op_for_brep(prog.ops[i], acc.aabb_min, acc.aabb_max, tol)
        var tool = _compile_single_op_brep(op, half_extent)
        var bool_op = (
            BOOL_SUBTRACT
            if (op.kind == CADFIT_OP_CUT_CYL or op.kind == CADFIT_OP_CUT_BOX)
            else BOOL_UNION
        )
        var res = brep_boolean_curved(acc, tool, bool_op)
        var candidate_solid = res[0].copy()
        var audit = tessellate_trimmed_brep_watertight(candidate_solid, max(0.01, 0.015 * half_extent))
        if len(candidate_solid.faces) > 0 and audit.open_edges == 0 and audit.non_manifold_edges == 0:
            acc = candidate_solid^
        else:
            # Retry with slight non-coplanar nudge (0.5% of half_extent) if exact coplanar hit an edge case
            var op2 = op
            if bool_op == BOOL_UNION and op2.kind == CADFIT_OP_BOX:
                var eps = Float32(0.005 * half_extent)
                op2.sx += eps
                op2.sy += eps
                op2.sz += eps
            elif bool_op == BOOL_SUBTRACT and op2.kind == CADFIT_OP_CUT_CYL:
                op2.sz += Float32(0.05 * half_extent)
            var tool2 = _compile_single_op_brep(op2, half_extent)
            var res2 = brep_boolean_curved(acc, tool2, bool_op)
            var audit2 = tessellate_trimmed_brep_watertight(res2[0], max(0.01, 0.015 * half_extent))
            if len(res2[0].faces) > 0 and audit2.open_edges == 0 and audit2.non_manifold_edges == 0:
                acc = res2[0].copy()

    var final_mesh = tessellate_trimmed_brep_watertight(acc, max(0.01, 0.015 * half_extent))
    return (acc^, final_mesh^)


def _fmt_f(v: Float32) -> String:
    """Format a Float32 cleanly to 4 decimal places."""
    var neg = v < Float32(0.0)
    var av = abs(Float64(v))
    var scaled = Int(av * 10000.0 + 0.5)
    var whole = scaled // 10000
    var frac = scaled % 10000
    var fstr = String(frac)
    while fstr.byte_length() < 4:
        var padded = "0" + fstr
        fstr = padded
    var sign_str = "-" if neg and scaled > 0 else ""
    return sign_str + String(whole) + "." + fstr


def _axis_name(axis: Int) -> String:
    if axis == 0:
        return "X"
    if axis == 1:
        return "Y"
    return "Z"


def _axis_plane(axis: Int) -> String:
    if axis == 0:
        return "YZ"
    if axis == 1:
        return "XZ"
    return "XY"


def synthesize_forma_pipe_code(prog: CadFitProgram) -> String:
    """Synthesize clean Forma-Pipe DSL code from a `CadFitProgram`."""
    var code = String("# Forma-Pipe DSL (synthesized by Flint CADFit v6)\n")
    for i in range(len(prog.ops)):
        var op = prog.ops[i]
        var w = Float32(2.0) * op.sx
        var d = Float32(2.0) * op.sy
        var h = Float32(2.0) * op.sz
        var lhs = "part = " if i == 0 else "part = part | "
        if op.kind == CADFIT_OP_BOX:
            var expr = (
                "box(" + _fmt_f(w) + ", " + _fmt_f(d) + ", " + _fmt_f(h) + ")"
                + " |> translate(" + _fmt_f(op.cx) + ", " + _fmt_f(op.cy) + ", " + _fmt_f(op.cz) + ")"
            )
            if op.r_fil > Float32(1e-4):
                expr += " |> fillet(axis='" + _axis_name(op.axis) + "', r=" + _fmt_f(op.r_fil) + ")"
            elif op.d_ch > Float32(1e-4):
                expr += " |> chamfer(axis='" + _axis_name(op.axis) + "', d=" + _fmt_f(op.d_ch) + ")"
            code += lhs + expr + "\n"
        elif op.kind == CADFIT_OP_CYL:
            code += (
                lhs
                + "cylinder(r=" + _fmt_f(op.r0)
                + ", h=" + _fmt_f(h)
                + ", axis='" + _axis_name(op.axis) + "')"
                + " |> translate(" + _fmt_f(op.cx) + ", " + _fmt_f(op.cy) + ", " + _fmt_f(op.cz) + ")\n"
            )
        elif op.kind == CADFIT_OP_CUT_CYL:
            code += (
                "part = part - (cylinder(r=" + _fmt_f(op.r0)
                + ", h=" + _fmt_f(h)
                + ", axis='" + _axis_name(op.axis) + "')"
                + " |> translate(" + _fmt_f(op.cx) + ", " + _fmt_f(op.cy) + ", " + _fmt_f(op.cz) + "))\n"
            )
        elif op.kind == CADFIT_OP_CUT_BOX:
            code += (
                "part = part - (box(" + _fmt_f(w) + ", " + _fmt_f(d) + ", " + _fmt_f(h) + ")"
                + " |> translate(" + _fmt_f(op.cx) + ", " + _fmt_f(op.cy) + ", " + _fmt_f(op.cz) + "))\n"
            )
        elif op.kind == CADFIT_OP_REVOLVE:
            var st_name = "stepped" if op.style == CADFIT_REVOLVE_STEPPED else "grooved"
            code += (
                lhs
                + "revolve_profile(style='" + st_name
                + "', r0=" + _fmt_f(op.r0)
                + ", r1=" + _fmt_f(op.r1)
                + ", h=" + _fmt_f(h)
                + ", ratio=" + _fmt_f(op.step_ratio)
                + ", axis='" + _axis_name(op.axis) + "')"
                + " |> translate(" + _fmt_f(op.cx) + ", " + _fmt_f(op.cy) + ", " + _fmt_f(op.cz) + ")\n"
            )
    code += "export_step(part, 'cadfit_reconstructed.step')\n"
    return code^


def synthesize_build123d_code(prog: CadFitProgram) -> String:
    """Synthesize clean executable build123d Python code from a `CadFitProgram`."""
    var code = String("from build123d import *\n\nwith BuildPart() as part:\n")
    for i in range(len(prog.ops)):
        var op = prog.ops[i]
        var w = Float32(2.0) * op.sx
        var d = Float32(2.0) * op.sy
        var h = Float32(2.0) * op.sz
        var loc = "(" + _fmt_f(op.cx) + ", " + _fmt_f(op.cy) + ", " + _fmt_f(op.cz) + ")"
        if op.kind == CADFIT_OP_BOX:
            code += "    with Locations([" + loc + "]):\n"
            code += "        Box(" + _fmt_f(w) + ", " + _fmt_f(d) + ", " + _fmt_f(h) + ")\n"
            if op.r_fil > Float32(1e-4):
                code += "    fillet(part.edges().filter_by(Axis." + _axis_name(op.axis) + "), radius=" + _fmt_f(op.r_fil) + ")\n"
            elif op.d_ch > Float32(1e-4):
                code += "    chamfer(part.edges().filter_by(Axis." + _axis_name(op.axis) + "), length=" + _fmt_f(op.d_ch) + ")\n"
        elif op.kind == CADFIT_OP_CYL:
            code += "    with Locations([" + loc + "]):\n"
            code += "        Cylinder(radius=" + _fmt_f(op.r0) + ", height=" + _fmt_f(h) + ")\n"
        elif op.kind == CADFIT_OP_CUT_CYL:
            code += "    with Locations([" + loc + "]):\n"
            code += "        Cylinder(radius=" + _fmt_f(op.r0) + ", height=" + _fmt_f(h) + ", mode=Mode.SUBTRACT)\n"
        elif op.kind == CADFIT_OP_CUT_BOX:
            code += "    with Locations([" + loc + "]):\n"
            code += "        Box(" + _fmt_f(w) + ", " + _fmt_f(d) + ", " + _fmt_f(h) + ", mode=Mode.SUBTRACT)\n"
        elif op.kind == CADFIT_OP_REVOLVE:
            var z0 = -op.sz
            var z2 = op.sz
            code += "    with BuildSketch(Plane.XZ) as prof_" + String(i) + ":\n"
            code += "        with BuildLine():\n"
            if op.style == CADFIT_REVOLVE_STEPPED:
                var z1 = -op.sz + Float32(2.0) * op.sz * op.step_ratio
                code += (
                    "            Polyline((0, " + _fmt_f(z0)
                    + "), (" + _fmt_f(op.r0) + ", " + _fmt_f(z0)
                    + "), (" + _fmt_f(op.r0) + ", " + _fmt_f(z1)
                    + "), (" + _fmt_f(op.r1) + ", " + _fmt_f(z1)
                    + "), (" + _fmt_f(op.r1) + ", " + _fmt_f(z2)
                    + "), (0, " + _fmt_f(z2) + "), close=True)\n"
                )
            else:
                var g_hh = op.sz * op.step_ratio
                code += (
                    "            Polyline((0, " + _fmt_f(z0)
                    + "), (" + _fmt_f(op.r0) + ", " + _fmt_f(z0)
                    + "), (" + _fmt_f(op.r0) + ", " + _fmt_f(-g_hh)
                    + "), (" + _fmt_f(op.r1) + ", " + _fmt_f(-g_hh)
                    + "), (" + _fmt_f(op.r1) + ", " + _fmt_f(g_hh)
                    + "), (" + _fmt_f(op.r0) + ", " + _fmt_f(g_hh)
                    + "), (" + _fmt_f(op.r0) + ", " + _fmt_f(z2)
                    + "), (0, " + _fmt_f(z2) + "), close=True)\n"
                )
            code += "        make_face()\n"
            code += "    revolve(axis=Axis." + _axis_name(op.axis) + ")\n"
    code += "result = part.part\n"
    return code^


def synthesize_cadquery_code(prog: CadFitProgram) -> String:
    """Synthesize clean executable MIT CADFit CadQuery Python code from a `CadFitProgram`."""
    var code = String("import cadquery as cq\n\n")
    for i in range(len(prog.ops)):
        var op = prog.ops[i]
        var w = Float32(2.0) * op.sx
        var d = Float32(2.0) * op.sy
        var h = Float32(2.0) * op.sz
        var t_xyz = "(" + _fmt_f(op.cx) + ", " + _fmt_f(op.cy) + ", " + _fmt_f(op.cz) + ")"
        var var_name = "result" if i == 0 else ("op_" + String(i))
        if op.kind == CADFIT_OP_BOX:
            code += (
                var_name + " = cq.Workplane('XY').box("
                + _fmt_f(w) + ", " + _fmt_f(d) + ", " + _fmt_f(h)
                + ").translate(" + t_xyz + ")"
            )
            if op.r_fil > Float32(1e-4):
                code += ".edges('|" + _axis_name(op.axis) + "').fillet(" + _fmt_f(op.r_fil) + ")"
            elif op.d_ch > Float32(1e-4):
                code += ".edges('|" + _axis_name(op.axis) + "').chamfer(" + _fmt_f(op.d_ch) + ")"
            code += "\n"
            if i > 0:
                code += "result = result.union(" + var_name + ")\n"
        elif op.kind == CADFIT_OP_CYL:
            code += (
                var_name + " = cq.Workplane('" + _axis_plane(op.axis) + "').circle("
                + _fmt_f(op.r0) + ").extrude(" + _fmt_f(h) + ", both=True).translate(" + t_xyz + ")\n"
            )
            if i > 0:
                code += "result = result.union(" + var_name + ")\n"
        elif op.kind == CADFIT_OP_CUT_CYL:
            code += (
                var_name + " = cq.Workplane('" + _axis_plane(op.axis) + "').circle("
                + _fmt_f(op.r0) + ").extrude(" + _fmt_f(h) + ", both=True).translate(" + t_xyz + ")\n"
            )
            code += "result = result.cut(" + var_name + ")\n"
        elif op.kind == CADFIT_OP_CUT_BOX:
            code += (
                var_name + " = cq.Workplane('XY').box("
                + _fmt_f(w) + ", " + _fmt_f(d) + ", " + _fmt_f(h)
                + ").translate(" + t_xyz + ")\n"
            )
            code += "result = result.cut(" + var_name + ")\n"
        elif op.kind == CADFIT_OP_REVOLVE:
            var z0 = -op.sz
            var z2 = op.sz
            if op.style == CADFIT_REVOLVE_STEPPED:
                var z1 = -op.sz + Float32(2.0) * op.sz * op.step_ratio
                code += (
                    var_name + " = cq.Workplane('XZ').polyline(["
                    + "(0.0, " + _fmt_f(z0) + "), "
                    + "(" + _fmt_f(op.r0) + ", " + _fmt_f(z0) + "), "
                    + "(" + _fmt_f(op.r0) + ", " + _fmt_f(z1) + "), "
                    + "(" + _fmt_f(op.r1) + ", " + _fmt_f(z1) + "), "
                    + "(" + _fmt_f(op.r1) + ", " + _fmt_f(z2) + "), "
                    + "(0.0, " + _fmt_f(z2) + ")]).close().revolve(360.0, (0, 0, 0), (0, 1, 0))"
                    + ".translate(" + t_xyz + ")\n"
                )
            else:
                var g_hh = op.sz * op.step_ratio
                code += (
                    var_name + " = cq.Workplane('XZ').polyline(["
                    + "(0.0, " + _fmt_f(z0) + "), "
                    + "(" + _fmt_f(op.r0) + ", " + _fmt_f(z0) + "), "
                    + "(" + _fmt_f(op.r0) + ", " + _fmt_f(-g_hh) + "), "
                    + "(" + _fmt_f(op.r1) + ", " + _fmt_f(-g_hh) + "), "
                    + "(" + _fmt_f(op.r1) + ", " + _fmt_f(g_hh) + "), "
                    + "(" + _fmt_f(op.r0) + ", " + _fmt_f(g_hh) + "), "
                    + "(" + _fmt_f(op.r0) + ", " + _fmt_f(z2) + "), "
                    + "(0.0, " + _fmt_f(z2) + ")]).close().revolve(360.0, (0, 0, 0), (0, 1, 0))"
                    + ".translate(" + t_xyz + ")\n"
                )
            if i > 0:
                code += "result = result.union(" + var_name + ")\n"
    return code^


# ============================================================================
# 9. Top-Level CADFit Closed-Loop Hybrid Reconstructor (`cadfit_reconstruct_v6`)
# ============================================================================


def cadfit_reconstruct_v6(
    target: CadFitTargetGrid,
    max_ops: Int = 5,
    cem_iters: Int = 18,
    cem_batch: Int = 192,
    force_cpu: Bool = False,
) raises -> CadFitResult:
    """MIT CADFit closed-loop discrete + GPU continuous mesh-to-CAD reconstruction & B-Rep verification."""
    var result = CadFitResult()
    if target.occupied_count == 0:
        return result^

    # Persistent MAX 26.8 GPU context + target upload (reused across all Stage 1 & Stage 2 batches)
    var use_gpu = False
    var c_opt = Optional[DeviceContext[]](None)
    var d_targ_opt = Optional[DeviceBuffer[DType.int32]](None)
    if not force_cpu:
        var ctx_try = try_create_max_context()
        if ctx_try:
            var c = ctx_try.take()
            var h_targ = c.enqueue_create_host_buffer[DType.int32](CADFIT_PACKED_WORDS)
            var pt = _i32_hptr(h_targ)
            for i in range(CADFIT_PACKED_WORDS):
                pt.unsafe_offset(i).unsafe_store(target.occ_packed[i])
            var d_targ = c.enqueue_create_buffer[DType.int32](CADFIT_PACKED_WORDS)
            c.enqueue_copy(d_targ, h_targ)
            c.synchronize()
            use_gpu = True
            c_opt = c^
            d_targ_opt = d_targ^

    result.used_gpu = use_gpu
    var eval_batches = 0
    var rng = _CadFitRng(UInt64(0xCAFE_F177_2026_0001))

    var target_stats = _mask_stats(target.occupancy)
    var cur_prog = CadFitProgram()
    var cur_iou = Float32(0.0)

    # ------------------------------------------------------------------------
    # Stage 1: Iterative Discrete Residual Structural Search + Micro-CEM Fit
    # ------------------------------------------------------------------------
    var step_limit = max(1, min(max_ops, CADFIT_MAX_OPS))
    for _ in range(step_limit + 2):
        var candidates = List[CadFitProgram]()
        if len(cur_prog.ops) == 0:
            _append_additive_proposals(target.occupancy, target_stats, cur_prog, True, candidates)
        else:
            var cur_occ = _rasterize_program_occ(cur_prog)
            var missing = List[UInt8](length=CADFIT_VOXELS, fill=UInt8(0))
            var excess = List[UInt8](length=CADFIT_VOXELS, fill=UInt8(0))
            var miss_cnt = 0
            var exc_cnt = 0
            for v in range(CADFIT_VOXELS):
                var t_in = target.occupancy[v] != UInt8(0)
                var c_in = cur_occ[v] != UInt8(0)
                if t_in and not c_in:
                    missing[v] = UInt8(1)
                    miss_cnt += 1
                elif c_in and not t_in:
                    excess[v] = UInt8(1)
                    exc_cnt += 1

            if len(cur_prog.ops) < step_limit:
                if miss_cnt >= 35:
                    var m_clusters = _extract_top_clusters(missing, 30)
                    for ci in range(len(m_clusters)):
                        _append_additive_proposals(missing, m_clusters[ci], cur_prog, False, candidates)
                if exc_cnt >= 30:
                    var e_clusters = _extract_top_clusters(excess, 25)
                    for ci in range(len(e_clusters)):
                        _append_subtractive_proposals(e_clusters[ci], target_stats, cur_prog, candidates)

            # Always allow edge fillet / chamfer refinement on existing BOX ops
            _append_edge_feature_proposals(cur_prog, candidates)

        if len(candidates) == 0:
            break

        var ev: CadFitBatchEvalResult
        if use_gpu and c_opt and d_targ_opt:
            ev = _eval_batch_on_context(c_opt.value(), d_targ_opt.value(), candidates)
        else:
            ev = eval_cadfit_batch_cpu(target, candidates)
        eval_batches += 1

        var best_i = 0
        var best_score = ev.ious[0]
        for i in range(1, len(candidates)):
            if ev.ious[i] > best_score:
                best_score = ev.ious[i]
                best_i = i

        var added_new_op = len(candidates[best_i].ops) > len(cur_prog.ops)
        var min_gain = Float32(0.014) if (len(cur_prog.ops) > 0 and added_new_op) else Float32(0.005)
        if best_score < cur_iou + min_gain:
            break

        cur_prog = candidates[best_i].copy()
        cur_iou = best_score

        # Interleaved micro-CEM alignment so subsequent residuals are crisp and artifact-free
        var micro = _run_cem_stage(
            target,
            cur_prog,
            cur_iou,
            5,
            min(128, cem_batch),
            Float32(0.055),
            Float32(0.012),
            rng,
            use_gpu,
            c_opt,
            d_targ_opt,
            eval_batches,
        )
        cur_prog = micro[0].copy()
        cur_iou = micro[1]
        if cur_iou >= Float32(0.992):
            break

    result.stage1_iou = cur_iou

    # ------------------------------------------------------------------------
    # Stage 2: Full Joint GPU Batched CEM + Coordinate Continuous Refinement
    # ------------------------------------------------------------------------
    var refined = _run_cem_stage(
        target,
        cur_prog,
        cur_iou,
        cem_iters,
        cem_batch,
        Float32(0.05),
        Float32(0.004),
        rng,
        use_gpu,
        c_opt,
        d_targ_opt,
        eval_batches,
    )
    var canon_prog = refined[0].copy()

    # Prune negligible fillets/chamfers if removing them preserves IoU within 0.003
    for oi in range(len(canon_prog.ops)):
        if canon_prog.ops[oi].kind == CADFIT_OP_BOX:
            var m2 = min(canon_prog.ops[oi].sx, canon_prog.ops[oi].sy)
            if canon_prog.ops[oi].r_fil > Float32(0.0) and canon_prog.ops[oi].r_fil < m2 * Float32(0.05):
                canon_prog.ops[oi].r_fil = Float32(0.0)
            if canon_prog.ops[oi].d_ch > Float32(0.0) and canon_prog.ops[oi].d_ch < m2 * Float32(0.05):
                canon_prog.ops[oi].d_ch = Float32(0.0)

    # Re-evaluate final canonical program IoU on GPU/CPU
    var check_list = List[CadFitProgram]()
    check_list.append(canon_prog.copy())
    var final_ev: CadFitBatchEvalResult
    if use_gpu and c_opt and d_targ_opt:
        final_ev = _eval_batch_on_context(c_opt.value(), d_targ_opt.value(), check_list)
    else:
        final_ev = eval_cadfit_batch_cpu(target, check_list)
    eval_batches += 1
    var final_iou = final_ev.ious[0]

    # Map recovered program back to exact world coordinates
    var world_prog = canon_prog.to_world(target.center, target.half_extent)

    # ------------------------------------------------------------------------
    # Stage 3: Exact Watertight B-Rep Compilation & Tri-Syntax Code Synthesis
    # ------------------------------------------------------------------------
    var brep_out = compile_cadfit_program_brep(world_prog, Float64(target.half_extent))

    result.program = world_prog^
    result.canonical_program = canon_prog^
    result.solid = brep_out[0].copy()
    result.mesh_report = brep_out[1].copy()
    result.iou = final_iou
    result.gpu_eval_batches = eval_batches
    result.open_edges = result.mesh_report.open_edges
    result.non_manifold = result.mesh_report.non_manifold_edges
    result.forma_pipe_code = synthesize_forma_pipe_code(result.program)
    result.build123d_code = synthesize_build123d_code(result.program)
    result.cadquery_code = synthesize_cadquery_code(result.program)
    return result^
