"""Native 3D Gaussian Splatting (`flint.render.aaa_3dgs`) for Vulkan & CPU.

Pure-Mojo 1.2 + Vulkan 1.3 SPIR-V compute pipeline for 3D Gaussian Splatting:
  1. `GaussianSplat3D`: world/local position, linear scale (>= 1e-5), unit quaternion
     rot `(x, y, z, w)`, linear opacity `[0, 1]`, `sh_dc`, `sh_rest` (45 interleaved
     floats for SH degrees 1..3), and `sh_degree` (`0..3`).
  2. Pure-Mojo parsers `parse_3dgs_ply(data, max_sh_degree=3)` (supporting both
     `binary_little_endian 1.0` and `ascii 1.0` INRIA `.ply` headers + variable
     `f_rest_*` + `red/green/blue` fallback) and `parse_3dgs_splat(data)`
     (standard 32-byte `.splat` format), resilient to empty/corrupt/truncated inputs.
  3. Dedicated non-colliding Vulkan descriptor layout (`GS3D_STORAGE_COUNT = 10`)
     with dynamic capacity SSBOs (`4096 -> 65536 -> 500k+`) and per-cloud `Mat4`
     world transforms (`BIND_3DGS_CLOUDS`).
  4. `gs3d_project_shader()`: per-cloud transform, 3D covariance `Sigma = M * M^T`,
     EWA 2D Jacobian + conic inverse + 3-sigma pixel AABB, SH degree 0..3 color
     evaluation (+ optional sRGB-to-linear), and 32-bit back-to-front depth sort
     keys (`vz.bitcast_u32() ^ 0xFFFFFFFF`).
  5. Stable 32-bit GPU subgroup 4-bit radix sort (8 passes, `GS3D_RADIX_BLOCK = 128`,
     `subgroup_elect` + `subgroup_add_u32`).
  6. `gs3d_raster_shader()`: 16x16 cooperative shared-memory tile-filtered compute
     rasterizer depth-interleaved (`z_splat < z_scene`) into `BIND_3DGS_HDR_OUT`
     with back-to-front Porter-Duff alpha blending.
"""

from std.collections import Dict, List
from std.math import abs, exp, floor, isfinite, max, min, sqrt
from std.memory import bitcast
from flint.assets.image import crc32, inflate_zlib
from flint.assets.ktx2 import decompress_zstd
from flint.core.math import Mat4, Vec3
from flint.core.transform import Quat
from flint.render.spirv import MODEL_GL_COMPUTE
from flint.render.shader_dsl import (
    BufferRef,
    GpuBool,
    GpuF32,
    GpuU32,
    GpuVec3,
    ShaderDsl,
    abs_f,
    clamp_f,
    dot,
    exp2_f,
    floor_f,
    max_f,
    min_f,
    normalize,
    pow_f,
    select_f,
    select_u,
    sqrt_f,
)
from flint.render.aaa_visbuffer import AAA_ORTHO_HEIGHT_WORD, AAA_PUSH_WORDS
from flint.render.gpu_tile_sort import (
    TILE_SORT_EARLY_OUT_T,
    pack_tile_depth_key,
    quantize_depth_u16,
    tile_binned_radix_sort_cpu,
)

# ---------------------------------------------------------------------------
# Constants & Dedicated Non-Colliding 3DGS Descriptor Layout
# ---------------------------------------------------------------------------

comptime GS3D_SH_REST_FLOATS: Int = 45
comptime GS3D_GPU_WORDS: Int = 60        # 240 B/splat: pos(3)+op(1)+rot(4)+scale(3)+meta(1)+sh_dc(3)+sh_rest(45)
comptime GS3D_CLOUD_WORDS: Int = 20      # 80 B/cloud: mat4(16)+visible(1)+max_sh_deg(1)+pad(2)
comptime GS3D_PROJ_WORDS: Int = 16       # 64 B/projected splat
comptime GS3D_RADIX_BLOCK: Int = 128
comptime GS3D_RADIX_BUCKETS: Int = 16
comptime GS3D_META_WORDS: Int = 64       # [0] = visible_count, [1] = expanded_keys, [2..4] = VkDispatchIndirectCommand
comptime GS3D_META_EXPANDED_KEYS_WORD: Int = 1
comptime GS3D_META_INDIRECT_DISPATCH_WORD: Int = 2
# Indirect dispatch dimensions for the global depth sort when the tile-key buffer is full.
comptime GS3D_GLOBAL_SORT_DISPATCH: Int = 5
comptime GS3D_GLOBAL_SCAN_DISPATCH: Int = 8
comptime GS3D_GLOBAL_RASTER_DISPATCH: Int = 11
comptime GS3D_FLAG_SH16_PACKED: UInt32 = 2
comptime GS3D_DEFAULT_MAX_COUNT: Int = 4096
comptime GS3D_TILE_SIZE: Int = 16
comptime GS3D_TILE_BATCH: Int = 128

comptime GS3D_STORAGE_COUNT: Int = 10
comptime BIND_3DGS_SPLATS: Int = 0
comptime BIND_3DGS_CLOUDS: Int = 1
comptime BIND_3DGS_PROJ: Int = 2
comptime BIND_3DGS_KEYS_A: Int = 3
comptime BIND_3DGS_VALS_A: Int = 4
comptime BIND_3DGS_KEYS_B: Int = 5
comptime BIND_3DGS_VALS_B: Int = 6
comptime BIND_3DGS_META: Int = 7
comptime BIND_3DGS_GLOBALS: Int = 8
comptime BIND_3DGS_HDR_OUT: Int = 9

comptime SH_C0: Float32 = 0.28209479177387814
comptime SH_C1: Float32 = 0.4886025119029199
comptime SH_C2_0: Float32 = 1.0925484305920792
comptime SH_C2_1: Float32 = -1.0925484305920792
comptime SH_C2_2: Float32 = 0.31539156525252005
comptime SH_C2_3: Float32 = -1.0925484305920792
comptime SH_C2_4: Float32 = 0.5462742152960396
comptime SH_C3_0: Float32 = -0.5900435899266435
comptime SH_C3_1: Float32 = 2.890611442640554
comptime SH_C3_2: Float32 = -0.4570457994644658
comptime SH_C3_3: Float32 = 0.3731763325901154
comptime SH_C3_4: Float32 = -0.4570457994644658
comptime SH_C3_5: Float32 = 1.445305721320277
comptime SH_C3_6: Float32 = -0.5900435899266435


# ---------------------------------------------------------------------------
# Core Data Type
# ---------------------------------------------------------------------------

struct ShRest45(Copyable, ImplicitlyCopyable, Movable):
    """45 interleaved SH coefficients (`15 RGB bases`) stored in `ImplicitlyCopyable` SIMD lanes."""

    var v0: SIMD[DType.float32, 16]
    var v1: SIMD[DType.float32, 16]
    var v2: SIMD[DType.float32, 16]

    def __init__(out self, fill: Float32 = Float32(0.0)):
        self.v0 = SIMD[DType.float32, 16](fill)
        self.v1 = SIMD[DType.float32, 16](fill)
        self.v2 = SIMD[DType.float32, 16](fill)

    @implicit
    def __init__(out self, arr: Array[Float32, 45]):
        self.v0 = SIMD[DType.float32, 16](0.0)
        self.v1 = SIMD[DType.float32, 16](0.0)
        self.v2 = SIMD[DType.float32, 16](0.0)
        for i in range(16):
            self.v0[i] = arr[i]
            self.v1[i] = arr[16 + i]
            if 32 + i < 45:
                self.v2[i] = arr[32 + i]

    @always_inline
    def __getitem__(self, idx: Int) -> Float32:
        if idx < 16:
            return self.v0[idx]
        if idx < 32:
            return self.v1[idx - 16]
        return self.v2[idx - 32]

    @always_inline
    def __setitem__(mut self, idx: Int, val: Float32):
        if idx < 16:
            self.v0[idx] = val
        elif idx < 32:
            self.v1[idx - 16] = val
        else:
            self.v2[idx - 32] = val


struct GaussianSplat3D(Copyable, ImplicitlyCopyable, Movable):
    """3D Gaussian Splat primitive with linear scale, unit quaternion, opacity & SH0..3."""

    var pos: Vec3
    var scale: Vec3
    var rot: Quat
    var opacity: Float32
    var sh_dc: Vec3
    var sh_rest: ShRest45
    var sh_degree: Int

    def __init__(
        out self,
        pos: Vec3 = Vec3(0.0, 0.0, 0.0),
        scale: Vec3 = Vec3(0.05, 0.05, 0.05),
        rot: Quat = Quat(0.0, 0.0, 0.0, 1.0),
        opacity: Float32 = 1.0,
        sh_dc: Vec3 = Vec3(0.0, 0.0, 0.0),
        sh_rest: ShRest45 = ShRest45(Float32(0.0)),
        sh_degree: Int = 0,
    ):
        self.pos = pos
        self.scale = Vec3(
            max(Float32(1.0e-5), scale.x) if isfinite(scale.x) else Float32(0.01),
            max(Float32(1.0e-5), scale.y) if isfinite(scale.y) else Float32(0.01),
            max(Float32(1.0e-5), scale.z) if isfinite(scale.z) else Float32(0.01),
        )
        var q = rot.normalized()
        if not (isfinite(q.x) and isfinite(q.y) and isfinite(q.z) and isfinite(q.w)):
            q = Quat(0.0, 0.0, 0.0, 1.0)
        self.rot = q
        self.opacity = max(Float32(0.0), min(Float32(1.0), opacity)) if isfinite(opacity) else Float32(0.0)
        self.sh_dc = sh_dc
        self.sh_rest = sh_rest
        self.sh_degree = max(0, min(3, sh_degree))

    def base_color(self) -> Vec3:
        """Evaluate view-independent degree-0 sRGB color in `[0, +inf)`."""
        return Vec3(
            max(Float32(0.0), Float32(0.5) + SH_C0 * self.sh_dc.x),
            max(Float32(0.0), Float32(0.5) + SH_C0 * self.sh_dc.y),
            max(Float32(0.0), Float32(0.5) + SH_C0 * self.sh_dc.z),
        )

    def eval_sh_color(self, view_dir: Vec3, max_degree: Int = 3) -> Vec3:
        """Evaluate view-dependent SH color (degree 0..3) in sRGB space `[0, +inf)`."""
        var r = Float32(0.5) + SH_C0 * self.sh_dc.x
        var g = Float32(0.5) + SH_C0 * self.sh_dc.y
        var b = Float32(0.5) + SH_C0 * self.sh_dc.z
        var deg = min(self.sh_degree, max(0, min(3, max_degree)))
        if deg >= 1:
            var d = view_dir.normalized()
            var x = d.x
            var y = d.y
            var z = d.z
            r = r - SH_C1 * y * self.sh_rest[0] + SH_C1 * z * self.sh_rest[3] - SH_C1 * x * self.sh_rest[6]
            g = g - SH_C1 * y * self.sh_rest[1] + SH_C1 * z * self.sh_rest[4] - SH_C1 * x * self.sh_rest[7]
            b = b - SH_C1 * y * self.sh_rest[2] + SH_C1 * z * self.sh_rest[5] - SH_C1 * x * self.sh_rest[8]
            if deg >= 2:
                var xx = x * x
                var yy = y * y
                var zz = z * z
                var xy = x * y
                var yz = y * z
                var xz = x * z
                var b3 = Float32(2.0) * zz - xx - yy
                var b4 = xx - yy
                r += (
                    SH_C2_0 * xy * self.sh_rest[9]
                    + SH_C2_1 * yz * self.sh_rest[12]
                    + SH_C2_2 * b3 * self.sh_rest[15]
                    + SH_C2_3 * xz * self.sh_rest[18]
                    + SH_C2_4 * b4 * self.sh_rest[21]
                )
                g += (
                    SH_C2_0 * xy * self.sh_rest[10]
                    + SH_C2_1 * yz * self.sh_rest[13]
                    + SH_C2_2 * b3 * self.sh_rest[16]
                    + SH_C2_3 * xz * self.sh_rest[19]
                    + SH_C2_4 * b4 * self.sh_rest[22]
                )
                b += (
                    SH_C2_0 * xy * self.sh_rest[11]
                    + SH_C2_1 * yz * self.sh_rest[14]
                    + SH_C2_2 * b3 * self.sh_rest[17]
                    + SH_C2_3 * xz * self.sh_rest[20]
                    + SH_C2_4 * b4 * self.sh_rest[23]
                )
                if deg >= 3:
                    var w0 = SH_C3_0 * y * (Float32(3.0) * xx - yy)
                    var w1 = SH_C3_1 * xy * z
                    var w2 = SH_C3_2 * y * (Float32(4.0) * zz - xx - yy)
                    var w3 = SH_C3_3 * z * (Float32(2.0) * zz - Float32(3.0) * xx - Float32(3.0) * yy)
                    var w4 = SH_C3_4 * x * (Float32(4.0) * zz - xx - yy)
                    var w5 = SH_C3_5 * z * (xx - yy)
                    var w6 = SH_C3_6 * x * (xx - Float32(3.0) * yy)
                    r += (
                        w0 * self.sh_rest[24]
                        + w1 * self.sh_rest[27]
                        + w2 * self.sh_rest[30]
                        + w3 * self.sh_rest[33]
                        + w4 * self.sh_rest[36]
                        + w5 * self.sh_rest[39]
                        + w6 * self.sh_rest[42]
                    )
                    g += (
                        w0 * self.sh_rest[25]
                        + w1 * self.sh_rest[28]
                        + w2 * self.sh_rest[31]
                        + w3 * self.sh_rest[34]
                        + w4 * self.sh_rest[37]
                        + w5 * self.sh_rest[40]
                        + w6 * self.sh_rest[43]
                    )
                    b += (
                        w0 * self.sh_rest[26]
                        + w1 * self.sh_rest[29]
                        + w2 * self.sh_rest[32]
                        + w3 * self.sh_rest[35]
                        + w4 * self.sh_rest[38]
                        + w5 * self.sh_rest[41]
                        + w6 * self.sh_rest[44]
                    )
        return Vec3(max(Float32(0.0), r), max(Float32(0.0), g), max(Float32(0.0), b))

    def pack_into(self, mut dst: List[Float32], cloud_id: Int = 0):
        """Append `GS3D_GPU_WORDS` (60) Float32 words matching `BIND_3DGS_SPLATS` SSBO layout."""
        var q = Quat(
            self.rot.x if isfinite(self.rot.x) else Float32(0.0),
            self.rot.y if isfinite(self.rot.y) else Float32(0.0),
            self.rot.z if isfinite(self.rot.z) else Float32(0.0),
            self.rot.w if isfinite(self.rot.w) else Float32(1.0),
        )
        var ql2 = q.length_squared()
        if not isfinite(ql2) or ql2 < Float32(1.0e-12):
            q = Quat(0.0, 0.0, 0.0, 1.0)
        else:
            q = q.normalized()
        var op_f = self.opacity if isfinite(self.opacity) else Float32(0.0)
        var op = max(Float32(0.0), min(Float32(1.0), op_f))
        var sx = max(Float32(1.0e-5), min(Float32(10000.0), self.scale.x if isfinite(self.scale.x) else Float32(0.01)))
        var sy = max(Float32(1.0e-5), min(Float32(10000.0), self.scale.y if isfinite(self.scale.y) else Float32(0.01)))
        var sz = max(Float32(1.0e-5), min(Float32(10000.0), self.scale.z if isfinite(self.scale.z) else Float32(0.01)))
        var px = self.pos.x if isfinite(self.pos.x) else Float32(0.0)
        var py = self.pos.y if isfinite(self.pos.y) else Float32(0.0)
        var pz = self.pos.z if isfinite(self.pos.z) else Float32(0.0)
        var meta_u = (UInt32(max(0, cloud_id)) << UInt32(8)) | UInt32(max(0, min(3, self.sh_degree)))
        dst.append(px)
        dst.append(py)
        dst.append(pz)
        dst.append(op)
        dst.append(q.x)
        dst.append(q.y)
        dst.append(q.z)
        dst.append(q.w)
        dst.append(sx)
        dst.append(sy)
        dst.append(sz)
        dst.append(bitcast[DType.float32](meta_u))
        dst.append(self.sh_dc.x if isfinite(self.sh_dc.x) else Float32(0.0))
        dst.append(self.sh_dc.y if isfinite(self.sh_dc.y) else Float32(0.0))
        dst.append(self.sh_dc.z if isfinite(self.sh_dc.z) else Float32(0.0))
        for i in range(GS3D_SH_REST_FLOATS):
            var sr = self.sh_rest[i]
            dst.append(sr if isfinite(sr) else Float32(0.0))


def pack_3dgs_splats_flat(splats: List[GaussianSplat3D], cloud_id: Int = 0) -> List[Float32]:
    """Pack a list of 3DGS splats into contiguous `GS3D_GPU_WORDS`-strided Float32 words."""
    var out = List[Float32](capacity=len(splats) * GS3D_GPU_WORDS)
    for i in range(len(splats)):
        splats[i].pack_into(out, cloud_id)
    return out^


def compute_3dgs_bounds(splats: List[GaussianSplat3D]) -> Tuple[Vec3, Vec3]:
    """Compute a tight conservative world/local AABB enclosing all splat 3-sigma extents."""
    if len(splats) == 0:
        return (Vec3(-0.5, -0.5, -0.5), Vec3(0.5, 0.5, 0.5))
    var bmin = Vec3(Float32(1.0e30), Float32(1.0e30), Float32(1.0e30))
    var bmax = Vec3(Float32(-1.0e30), Float32(-1.0e30), Float32(-1.0e30))
    var any_ok = False
    for i in range(len(splats)):
        ref s = splats[i]
        if not (isfinite(s.pos.x) and isfinite(s.pos.y) and isfinite(s.pos.z)):
            continue
        any_ok = True
        var r = Float32(3.0) * max(s.scale.x, max(s.scale.y, s.scale.z))
        if not isfinite(r):
            r = Float32(0.05)
        bmin.x = min(bmin.x, s.pos.x - r)
        bmin.y = min(bmin.y, s.pos.y - r)
        bmin.z = min(bmin.z, s.pos.z - r)
        bmax.x = max(bmax.x, s.pos.x + r)
        bmax.y = max(bmax.y, s.pos.y + r)
        bmax.z = max(bmax.z, s.pos.z + r)
    if not any_ok:
        return (Vec3(-0.5, -0.5, -0.5), Vec3(0.5, 0.5, 0.5))
    return (bmin, bmax)


def gs3d_num_radix_blocks(count: Int) -> Int:
    return max(1, (max(1, count) + GS3D_RADIX_BLOCK - 1) // GS3D_RADIX_BLOCK)


# ---------------------------------------------------------------------------
# Pure-Mojo Binary/ASCII INRIA `.ply` & `.splat` Parsers
# ---------------------------------------------------------------------------

comptime _PLY_PTYPE_FLOAT32: Int = 1
comptime _PLY_PTYPE_FLOAT64: Int = 2
comptime _PLY_PTYPE_UINT8: Int = 3
comptime _PLY_PTYPE_INT8: Int = 4
comptime _PLY_PTYPE_UINT16: Int = 5
comptime _PLY_PTYPE_INT16: Int = 6
comptime _PLY_PTYPE_UINT32: Int = 7
comptime _PLY_PTYPE_INT32: Int = 8


@always_inline
def _read_u16_le(data: List[UInt8], off: Int) -> UInt16:
    return UInt16(data[off]) | (UInt16(data[off + 1]) << UInt16(8))


@always_inline
def _read_u32_le(data: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << UInt32(8))
        | (UInt32(data[off + 2]) << UInt32(16))
        | (UInt32(data[off + 3]) << UInt32(24))
    )


@always_inline
def _read_f32_le(data: List[UInt8], off: Int) -> Float32:
    return bitcast[DType.float32](_read_u32_le(data, off))


@always_inline
def _read_f64_le(data: List[UInt8], off: Int) -> Float64:
    var lo = UInt64(_read_u32_le(data, off))
    var hi = UInt64(_read_u32_le(data, off + 4))
    return bitcast[DType.float64](lo | (hi << UInt64(32)))


def _ply_type_code(name: String) -> Tuple[Int, Int]:
    var t = name.lower()
    if t == "float" or t == "float32":
        return (_PLY_PTYPE_FLOAT32, 4)
    if t == "double" or t == "float64":
        return (_PLY_PTYPE_FLOAT64, 8)
    if t == "uchar" or t == "uint8":
        return (_PLY_PTYPE_UINT8, 1)
    if t == "char" or t == "int8":
        return (_PLY_PTYPE_INT8, 1)
    if t == "ushort" or t == "uint16":
        return (_PLY_PTYPE_UINT16, 2)
    if t == "short" or t == "int16":
        return (_PLY_PTYPE_INT16, 2)
    if t == "uint" or t == "uint32":
        return (_PLY_PTYPE_UINT32, 4)
    if t == "int" or t == "int32":
        return (_PLY_PTYPE_INT32, 4)
    return (0, 0)


def _decode_ply_prop_bin(data: List[UInt8], off: Int, ptype: Int) -> Float32:
    if ptype == _PLY_PTYPE_FLOAT32:
        return _read_f32_le(data, off)
    if ptype == _PLY_PTYPE_FLOAT64:
        return Float32(_read_f64_le(data, off))
    if ptype == _PLY_PTYPE_UINT8:
        return Float32(data[off])
    if ptype == _PLY_PTYPE_INT8:
        var v = Int(data[off])
        return Float32(v - 256 if v >= 128 else v)
    if ptype == _PLY_PTYPE_UINT16:
        return Float32(_read_u16_le(data, off))
    if ptype == _PLY_PTYPE_INT16:
        var v = Int(_read_u16_le(data, off))
        return Float32(v - 65536 if v >= 32768 else v)
    if ptype == _PLY_PTYPE_UINT32:
        return Float32(_read_u32_le(data, off))
    if ptype == _PLY_PTYPE_INT32:
        return Float32(bitcast[DType.int32](_read_u32_le(data, off)))
    return Float32(0.0)


def _parse_int_ascii(s: String) -> Tuple[Bool, Int]:
    var n = s.byte_length()
    if n == 0:
        return (False, 0)
    var i = 0
    var neg = False
    if s[byte=0] == "-":
        neg = True
        i = 1
    elif s[byte=0] == "+":
        i = 1
    if i >= n:
        return (False, 0)
    var acc: Int64 = 0
    while i < n:
        var c = Int(s.as_bytes()[i])
        if c < 48 or c > 57:
            return (False, 0)
        acc = acc * 10 + Int64(c - 48)
        if acc > Int64(2_000_000_000):
            return (False, 0)
        i += 1
    return (True, Int(-acc if neg else acc))


def _parse_f32_bytes(data: List[UInt8], start: Int, end: Int) -> Tuple[Bool, Float32]:
    if start >= end:
        return (False, Float32(0.0))
    var s = String(unsafe_from_utf8=data[start:end])
    try:
        var v = Float32(atof(s))
        return (isfinite(v), v)
    except:
        return (False, Float32(0.0))


def _split_ascii_ws(line: String) -> List[String]:
    var out = List[String]()
    var b = line.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        while i < n and (b[i] == UInt8(32) or b[i] == UInt8(9) or b[i] == UInt8(13)):
            i += 1
        if i >= n:
            break
        var j = i
        while j < n and b[j] != UInt8(32) and b[j] != UInt8(9) and b[j] != UInt8(13):
            j += 1
        out.append(String(line[byte=i:j]))
        i = j
    return out^


@always_inline
def _sigmoid_f32(x: Float32) -> Float32:
    if not isfinite(x):
        return Float32(0.0)
    var cx = max(Float32(-20.0), min(Float32(20.0), x))
    return Float32(1.0) / (Float32(1.0) + exp(-cx))


@always_inline
def _exp_scale_f32(x: Float32) -> Float32:
    if not isfinite(x):
        return Float32(0.01)
    var cx = max(Float32(-12.0), min(Float32(8.0), x))
    return max(Float32(1.0e-5), exp(cx))


def _parse_rest_idx(pname: String) -> Int:
    if not pname.startswith("f_rest_"):
        return -1
    var sub = String(pname[byte=7:])
    var ok = _parse_int_ascii(sub)
    if not ok[0] or ok[1] < 0 or ok[1] >= GS3D_SH_REST_FLOATS:
        return -1
    return ok[1]


def is_valid_3dgs_ply_header(data: List[UInt8]) -> Bool:
    if len(data) < 4:
        return False
    return data[0] == UInt8(112) and data[1] == UInt8(108) and data[2] == UInt8(121) and (
        data[3] == UInt8(10) or data[3] == UInt8(13)
    )


def detect_3dgs_format(path: String, data: List[UInt8]) -> Int:
    """Returns `1` for `.ply`, `2` for `.splat`, `3` for `.spz`, or `0` if unrecognized/empty."""
    if len(data) == 0:
        return 0
    if is_valid_3dgs_ply_header(data):
        return 1
    var lp = path.lower()
    if lp.endswith(".spz") or (len(data)>=4 and _read_u32_le(data,0)==0x5053474e):
        return 3
    if lp.endswith(".ply"):
        return 1
    if lp.endswith(".splat"):
        return 2
    if len(data) >= 32 and (len(data) % 32) == 0:
        return 2
    return 0


def parse_3dgs_ply(data: List[UInt8], max_sh_degree: Int = 3) -> List[GaussianSplat3D]:
    """Parse INRIA 3DGS `.ply` bytes (`binary_little_endian 1.0` or `ascii 1.0`).

    Handles missing optional fields, RGB fallback (`red`/`green`/`blue`), channel-major
    `f_rest_*` conversion to interleaved SH basis order, log-scale `exp`, logit-opacity
    `sigmoid`, `(w, x, y, z)` -> normalized `Quat(x, y, z, w)`, and corrupt/truncated
    inputs safely without crashing or out-of-bounds reads.
    """
    var out = List[GaussianSplat3D]()
    var n_bytes = len(data)
    if n_bytes < 16 or not is_valid_3dgs_ply_header(data):
        return out^

    # Byte-level scan for header lines up to `end_header` (cap at 64 KiB)
    var header_limit = min(n_bytes, 65536)
    var cursor = 0
    var line_idx = 0
    var payload_offset = -1
    var is_ascii = False
    var has_format = False
    var vertex_count = -1
    var in_vertex = False
    var vertex_stride = 0

    var prop_types = List[Int]()
    var prop_offsets = List[Int]()
    var prop_is_u8_col = List[Bool]()
    var prop_names = List[String]()

    while cursor < header_limit:
        var line_end = cursor
        while line_end < header_limit and data[line_end] != UInt8(10):
            line_end += 1
        if line_end >= header_limit and (line_end >= n_bytes or data[line_end] != UInt8(10)):
            return out^
        var trim_end = line_end
        if trim_end > cursor and data[trim_end - 1] == UInt8(13):
            trim_end -= 1
        var line = String(unsafe_from_utf8=data[cursor:trim_end])
        cursor = line_end + 1

        var toks = _split_ascii_ws(line)
        if len(toks) == 0:
            line_idx += 1
            continue
        if line_idx == 0:
            if toks[0] != "ply":
                return out^
            line_idx += 1
            continue
        line_idx += 1

        var kw = toks[0]
        if kw == "end_header":
            payload_offset = cursor
            break
        elif kw == "comment" or kw == "obj_info":
            continue
        elif kw == "format":
            if len(toks) < 3:
                return out^
            if toks[1] == "ascii" and toks[2] == "1.0":
                is_ascii = True
                has_format = True
            elif toks[1] == "binary_little_endian" and toks[2] == "1.0":
                is_ascii = False
                has_format = True
            else:
                return out^
        elif kw == "element":
            if len(toks) < 3:
                return out^
            if toks[1] == "vertex":
                var parsed_cnt = _parse_int_ascii(toks[2])
                if not parsed_cnt[0] or parsed_cnt[1] < 0:
                    return out^
                vertex_count = parsed_cnt[1]
                in_vertex = True
            else:
                in_vertex = False
        elif kw == "property":
            if not in_vertex:
                continue
            if len(toks) < 3 or toks[1] == "list":
                return out^
            var tc = _ply_type_code(toks[1])
            if tc[0] == 0:
                return out^
            prop_types.append(tc[0])
            prop_offsets.append(vertex_stride)
            prop_is_u8_col.append(tc[0] == _PLY_PTYPE_UINT8)
            prop_names.append(toks[2])
            vertex_stride += tc[1]

    if not has_format or payload_offset < 0 or vertex_count < 0:
        return out^
    if vertex_count == 0:
        return out^
    if payload_offset >= n_bytes:
        return out^
    var n_props = len(prop_names)
    if n_props < 3:
        return out^

    # Map property indices
    var idx_x = -1
    var idx_y = -1
    var idx_z = -1
    var idx_op = -1
    var idx_s0 = -1
    var idx_s1 = -1
    var idx_s2 = -1
    var idx_r0 = -1
    var idx_r1 = -1
    var idx_r2 = -1
    var idx_r3 = -1
    var idx_dc0 = -1
    var idx_dc1 = -1
    var idx_dc2 = -1
    var idx_red = -1
    var idx_green = -1
    var idx_blue = -1
    var idx_rest = Array[Int, 45](fill=-1)
    var max_rest_idx = -1

    for pi in range(n_props):
        var pn = prop_names[pi]
        if pn == "x":
            idx_x = pi
        elif pn == "y":
            idx_y = pi
        elif pn == "z":
            idx_z = pi
        elif pn == "opacity":
            idx_op = pi
        elif pn == "scale_0":
            idx_s0 = pi
        elif pn == "scale_1":
            idx_s1 = pi
        elif pn == "scale_2":
            idx_s2 = pi
        elif pn == "rot_0":
            idx_r0 = pi
        elif pn == "rot_1":
            idx_r1 = pi
        elif pn == "rot_2":
            idx_r2 = pi
        elif pn == "rot_3":
            idx_r3 = pi
        elif pn == "f_dc_0":
            idx_dc0 = pi
        elif pn == "f_dc_1":
            idx_dc1 = pi
        elif pn == "f_dc_2":
            idx_dc2 = pi
        elif pn == "red":
            idx_red = pi
        elif pn == "green":
            idx_green = pi
        elif pn == "blue":
            idx_blue = pi
        else:
            var ri = _parse_rest_idx(pn)
            if ri >= 0:
                idx_rest[ri] = pi
                if ri > max_rest_idx:
                    max_rest_idx = ri

    if idx_x < 0 or idx_y < 0 or idx_z < 0:
        return out^

    var n_rest_present = max_rest_idx + 1 if max_rest_idx >= 0 else 0
    var k_per_chan = n_rest_present // 3
    var file_sh_deg = 0
    if k_per_chan >= 15:
        file_sh_deg = 3
    elif k_per_chan >= 8:
        file_sh_deg = 2
    elif k_per_chan >= 3:
        file_sh_deg = 1
    var eff_sh_deg = min(file_sh_deg, max(0, min(3, max_sh_degree)))
    var eff_bases = 0
    if eff_sh_deg == 1:
        eff_bases = 3
    elif eff_sh_deg == 2:
        eff_bases = 8
    elif eff_sh_deg == 3:
        eff_bases = 15

    var has_dc = idx_dc0 >= 0 and idx_dc1 >= 0 and idx_dc2 >= 0
    var has_rgb = idx_red >= 0 and idx_green >= 0 and idx_blue >= 0
    var has_scale = idx_s0 >= 0 and idx_s1 >= 0 and idx_s2 >= 0
    var has_rot = idx_r0 >= 0 and idx_r1 >= 0 and idx_r2 >= 0 and idx_r3 >= 0

    if not is_ascii:
        if vertex_stride <= 0:
            return out^
        var avail = (n_bytes - payload_offset) // vertex_stride
        var actual_count = min(vertex_count, avail)
        if actual_count <= 0:
            return out^
        out.reserve(actual_count)
        for vi in range(actual_count):
            var rec = payload_offset + vi * vertex_stride
            var px = _decode_ply_prop_bin(data, rec + prop_offsets[idx_x], prop_types[idx_x])
            var py = _decode_ply_prop_bin(data, rec + prop_offsets[idx_y], prop_types[idx_y])
            var pz = _decode_ply_prop_bin(data, rec + prop_offsets[idx_z], prop_types[idx_z])
            if not (isfinite(px) and isfinite(py) and isfinite(pz)):
                continue

            var op = Float32(1.0)
            if idx_op >= 0:
                op = _sigmoid_f32(_decode_ply_prop_bin(data, rec + prop_offsets[idx_op], prop_types[idx_op]))

            var scale = Vec3(Float32(0.01), Float32(0.01), Float32(0.01))
            if has_scale:
                scale = Vec3(
                    _exp_scale_f32(_decode_ply_prop_bin(data, rec + prop_offsets[idx_s0], prop_types[idx_s0])),
                    _exp_scale_f32(_decode_ply_prop_bin(data, rec + prop_offsets[idx_s1], prop_types[idx_s1])),
                    _exp_scale_f32(_decode_ply_prop_bin(data, rec + prop_offsets[idx_s2], prop_types[idx_s2])),
                )

            var rot = Quat(0.0, 0.0, 0.0, 1.0)
            if has_rot:
                var rw = _decode_ply_prop_bin(data, rec + prop_offsets[idx_r0], prop_types[idx_r0])
                var rx = _decode_ply_prop_bin(data, rec + prop_offsets[idx_r1], prop_types[idx_r1])
                var ry = _decode_ply_prop_bin(data, rec + prop_offsets[idx_r2], prop_types[idx_r2])
                var rz = _decode_ply_prop_bin(data, rec + prop_offsets[idx_r3], prop_types[idx_r3])
                if isfinite(rw) and isfinite(rx) and isfinite(ry) and isfinite(rz):
                    var q_len2 = rx * rx + ry * ry + rz * rz + rw * rw
                    if q_len2 > Float32(1.0e-12):
                        rot = Quat(rx, ry, rz, rw).normalized()

            var sh_dc = Vec3(0.0, 0.0, 0.0)
            if has_dc:
                var d0 = _decode_ply_prop_bin(data, rec + prop_offsets[idx_dc0], prop_types[idx_dc0])
                var d1 = _decode_ply_prop_bin(data, rec + prop_offsets[idx_dc1], prop_types[idx_dc1])
                var d2 = _decode_ply_prop_bin(data, rec + prop_offsets[idx_dc2], prop_types[idx_dc2])
                sh_dc = Vec3(
                    d0 if isfinite(d0) else Float32(0.0),
                    d1 if isfinite(d1) else Float32(0.0),
                    d2 if isfinite(d2) else Float32(0.0),
                )
            elif has_rgb:
                var cr = _decode_ply_prop_bin(data, rec + prop_offsets[idx_red], prop_types[idx_red])
                var cg = _decode_ply_prop_bin(data, rec + prop_offsets[idx_green], prop_types[idx_green])
                var cb = _decode_ply_prop_bin(data, rec + prop_offsets[idx_blue], prop_types[idx_blue])
                if prop_is_u8_col[idx_red]:
                    cr /= Float32(255.0)
                if prop_is_u8_col[idx_green]:
                    cg /= Float32(255.0)
                if prop_is_u8_col[idx_blue]:
                    cb /= Float32(255.0)
                if not isfinite(cr):
                    cr = Float32(0.5)
                if not isfinite(cg):
                    cg = Float32(0.5)
                if not isfinite(cb):
                    cb = Float32(0.5)
                sh_dc = Vec3((cr - Float32(0.5)) / SH_C0, (cg - Float32(0.5)) / SH_C0, (cb - Float32(0.5)) / SH_C0)

            var sh_rest = Array[Float32, 45](fill=Float32(0.0))
            if eff_bases > 0 and k_per_chan > 0:
                for j in range(min(eff_bases, k_per_chan)):
                    for c in range(3):
                        var fidx = c * k_per_chan + j
                        if fidx < GS3D_SH_REST_FLOATS:
                            var pi_r = idx_rest[fidx]
                            if pi_r >= 0:
                                var val = _decode_ply_prop_bin(data, rec + prop_offsets[pi_r], prop_types[pi_r])
                                if isfinite(val):
                                    sh_rest[j * 3 + c] = val

            out.append(GaussianSplat3D(Vec3(px, py, pz), scale, rot, op, sh_dc, sh_rest, eff_sh_deg))
        return out^

    # ASCII `.ply` parsing
    var pos_byte = payload_offset
    var parsed_rows = 0
    var tok_starts = List[Int](capacity=64)
    var tok_ends = List[Int](capacity=64)
    while pos_byte < n_bytes and parsed_rows < vertex_count:
        var line_end = pos_byte
        while line_end < n_bytes and data[line_end] != UInt8(10):
            line_end += 1
        var trim_end = line_end
        if trim_end > pos_byte and data[trim_end - 1] == UInt8(13):
            trim_end -= 1
        tok_starts.clear()
        tok_ends.clear()
        var k = pos_byte
        while k < trim_end:
            while k < trim_end and (data[k] == UInt8(32) or data[k] == UInt8(9)):
                k += 1
            if k >= trim_end:
                break
            var ts = k
            while k < trim_end and data[k] != UInt8(32) and data[k] != UInt8(9):
                k += 1
            tok_starts.append(ts)
            tok_ends.append(k)
        pos_byte = line_end + 1
        if len(tok_starts) == 0:
            continue
        if len(tok_starts) < n_props:
            break
        parsed_rows += 1

        var px_r = _parse_f32_bytes(data, tok_starts[idx_x], tok_ends[idx_x])
        var py_r = _parse_f32_bytes(data, tok_starts[idx_y], tok_ends[idx_y])
        var pz_r = _parse_f32_bytes(data, tok_starts[idx_z], tok_ends[idx_z])
        if not (px_r[0] and py_r[0] and pz_r[0]):
            continue

        var op = Float32(1.0)
        if idx_op >= 0:
            var op_r = _parse_f32_bytes(data, tok_starts[idx_op], tok_ends[idx_op])
            op = _sigmoid_f32(op_r[1]) if op_r[0] else Float32(0.0)

        var scale = Vec3(Float32(0.01), Float32(0.01), Float32(0.01))
        if has_scale:
            var s0_r = _parse_f32_bytes(data, tok_starts[idx_s0], tok_ends[idx_s0])
            var s1_r = _parse_f32_bytes(data, tok_starts[idx_s1], tok_ends[idx_s1])
            var s2_r = _parse_f32_bytes(data, tok_starts[idx_s2], tok_ends[idx_s2])
            scale = Vec3(
                _exp_scale_f32(s0_r[1]) if s0_r[0] else Float32(0.01),
                _exp_scale_f32(s1_r[1]) if s1_r[0] else Float32(0.01),
                _exp_scale_f32(s2_r[1]) if s2_r[0] else Float32(0.01),
            )

        var rot = Quat(0.0, 0.0, 0.0, 1.0)
        if has_rot:
            var r0_r = _parse_f32_bytes(data, tok_starts[idx_r0], tok_ends[idx_r0])
            var r1_r = _parse_f32_bytes(data, tok_starts[idx_r1], tok_ends[idx_r1])
            var r2_r = _parse_f32_bytes(data, tok_starts[idx_r2], tok_ends[idx_r2])
            var r3_r = _parse_f32_bytes(data, tok_starts[idx_r3], tok_ends[idx_r3])
            if r0_r[0] and r1_r[0] and r2_r[0] and r3_r[0]:
                var q_len2 = r1_r[1] * r1_r[1] + r2_r[1] * r2_r[1] + r3_r[1] * r3_r[1] + r0_r[1] * r0_r[1]
                if q_len2 > Float32(1.0e-12):
                    rot = Quat(r1_r[1], r2_r[1], r3_r[1], r0_r[1]).normalized()

        var sh_dc = Vec3(0.0, 0.0, 0.0)
        if has_dc:
            var d0_r = _parse_f32_bytes(data, tok_starts[idx_dc0], tok_ends[idx_dc0])
            var d1_r = _parse_f32_bytes(data, tok_starts[idx_dc1], tok_ends[idx_dc1])
            var d2_r = _parse_f32_bytes(data, tok_starts[idx_dc2], tok_ends[idx_dc2])
            sh_dc = Vec3(
                d0_r[1] if d0_r[0] else Float32(0.0),
                d1_r[1] if d1_r[0] else Float32(0.0),
                d2_r[1] if d2_r[0] else Float32(0.0),
            )
        elif has_rgb:
            var cr_r = _parse_f32_bytes(data, tok_starts[idx_red], tok_ends[idx_red])
            var cg_r = _parse_f32_bytes(data, tok_starts[idx_green], tok_ends[idx_green])
            var cb_r = _parse_f32_bytes(data, tok_starts[idx_blue], tok_ends[idx_blue])
            var cr = cr_r[1] if cr_r[0] else Float32(0.5)
            var cg = cg_r[1] if cg_r[0] else Float32(0.5)
            var cb = cb_r[1] if cb_r[0] else Float32(0.5)
            if prop_is_u8_col[idx_red]:
                cr /= Float32(255.0)
            if prop_is_u8_col[idx_green]:
                cg /= Float32(255.0)
            if prop_is_u8_col[idx_blue]:
                cb /= Float32(255.0)
            sh_dc = Vec3((cr - Float32(0.5)) / SH_C0, (cg - Float32(0.5)) / SH_C0, (cb - Float32(0.5)) / SH_C0)

        var sh_rest = Array[Float32, 45](fill=Float32(0.0))
        if eff_bases > 0 and k_per_chan > 0:
            for j in range(min(eff_bases, k_per_chan)):
                for c in range(3):
                    var fidx = c * k_per_chan + j
                    if fidx < GS3D_SH_REST_FLOATS:
                        var pi_r = idx_rest[fidx]
                        if pi_r >= 0:
                            var vr = _parse_f32_bytes(data, tok_starts[pi_r], tok_ends[pi_r])
                            if vr[0]:
                                sh_rest[j * 3 + c] = vr[1]

        out.append(GaussianSplat3D(Vec3(px_r[1], py_r[1], pz_r[1]), scale, rot, op, sh_dc, sh_rest, eff_sh_deg))
    return out^


def parse_3dgs_splat(data: List[UInt8]) -> List[GaussianSplat3D]:
    """Parse standard 32-byte `.splat` binary records (`3xF32 pos, 3xF32 scale, 4xU8 RGBA, 4xU8 rot`)."""
    var out = List[GaussianSplat3D]()
    var n = len(data) // 32
    if n <= 0:
        return out^
    out.reserve(n)
    for i in range(n):
        var off = i * 32
        var px = _read_f32_le(data, off + 0)
        var py = _read_f32_le(data, off + 4)
        var pz = _read_f32_le(data, off + 8)
        if not (isfinite(px) and isfinite(py) and isfinite(pz)):
            continue
        var sx_raw = _read_f32_le(data, off + 12)
        var sy_raw = _read_f32_le(data, off + 16)
        var sz_raw = _read_f32_le(data, off + 20)
        var sx = max(Float32(1.0e-5), sx_raw) if isfinite(sx_raw) else Float32(0.01)
        var sy = max(Float32(1.0e-5), sy_raw) if isfinite(sy_raw) else Float32(0.01)
        var sz = max(Float32(1.0e-5), sz_raw) if isfinite(sz_raw) else Float32(0.01)

        var r = Float32(data[off + 24]) / Float32(255.0)
        var g = Float32(data[off + 25]) / Float32(255.0)
        var b = Float32(data[off + 26]) / Float32(255.0)
        var op = Float32(data[off + 27]) / Float32(255.0)
        var sh_dc = Vec3((r - Float32(0.5)) / SH_C0, (g - Float32(0.5)) / SH_C0, (b - Float32(0.5)) / SH_C0)

        var rw = (Float32(data[off + 28]) - Float32(128.0)) / Float32(128.0)
        var rx = (Float32(data[off + 29]) - Float32(128.0)) / Float32(128.0)
        var ry = (Float32(data[off + 30]) - Float32(128.0)) / Float32(128.0)
        var rz = (Float32(data[off + 31]) - Float32(128.0)) / Float32(128.0)
        var rot = Quat(0.0, 0.0, 0.0, 1.0)
        if rx * rx + ry * ry + rz * rz + rw * rw > Float32(1.0e-12):
            rot = Quat(rx, ry, rz, rw).normalized()

        out.append(GaussianSplat3D(Vec3(px, py, pz), Vec3(sx, sy, sz), rot, op, sh_dc, Array[Float32, 45](fill=Float32(0.0)), 0))
    return out^


def _spz_gunzip(data: List[UInt8]) -> List[UInt8]:
    """Unwrap RFC 1952 and reuse Flint's bounded DEFLATE decoder."""
    var n = len(data)
    if n < 19 or data[0] != 31 or data[1] != 139 or data[2] != 8 or data[3] & 224 != 0:
        return List[UInt8]()
    var size = Int(_read_u32_le(data, n-4))
    if size < 16 or size > 256*1024*1024:
        return List[UInt8]()
    var p = 10
    var flags = Int(data[3])
    if flags & 4:
        if p+2 > n-8: return List[UInt8]()
        p += 2 + Int(_read_u16_le(data,p))
    for flag in [8,16]:
        if flags & flag:
            while p < n-8 and data[p] != 0: p += 1
            p += 1
    if flags & 2:
        if p+2 > n-8 or UInt16(crc32(data,0,p) & 65535) != _read_u16_le(data,p):
            return List[UInt8]()
        p += 2
    if p >= n-8: return List[UInt8]()
    # The shared inflater consumes an RFC 1950 header plus four trailer bytes.
    # Integrity here is checked against the actual gzip CRC and length.
    var framed = List[UInt8](capacity=n-p)
    framed.append(120)
    framed.append(156)
    for i in range(p,n-4): framed.append(data[i])
    var raw = inflate_zlib(framed,0,size)
    if len(raw) != size or crc32(raw,0,len(raw)) != _read_u32_le(data,n-8):
        return List[UInt8]()
    return raw^


def parse_3dgs_spz(data: List[UInt8], max_sh_degree: Int = 3) -> List[GaussianSplat3D]:
    """Niantic SPZ core streams, native RUB axes. Reject unsupported extension layouts."""
    var legacy = len(data)>=2 and data[0]==31 and data[1]==139
    var inflated = List[UInt8]()
    if legacy: inflated = _spz_gunzip(data)
    ref header = inflated if legacy else data
    if len(header)<16 or _read_u32_le(header,0)!=0x5053474e:
        return List[GaussianSplat3D]()
    var version = Int(_read_u32_le(header,4))
    var n = Int(_read_u32_le(header,8))
    var degree = Int(header[12])
    var frac = Int(header[13])
    if version<1 or version>4 or legacy!=(version<4) or degree>4 or n<1 or n>2_000_000 or frac>30 or header[14]>1:
        return List[GaussianSplat3D]()
    var sh_width = 3*((degree+1)*(degree+1)-1)
    var pos_width = 6 if version==1 else 9
    var rot_width = 3 if version<3 else 4
    var widths = [pos_width,1,3,3,rot_width,sh_width]
    var base = 16 if legacy else 0
    var starts = List[Int]()
    var end = base
    for width in widths:
        starts.append(end)
        end += width*n
    var streams = List[UInt8]()
    if legacy:
        if end != len(inflated): return List[GaussianSplat3D]()
    else:
        var count = 5 if sh_width==0 else 6
        if len(data)<32+16*count or Int(data[15])!=count or _read_u32_le(data,16)!=32:
            return List[GaussianSplat3D]()
        var off = 32+16*count
        for k in range(count):
            var e = 32+16*k
            var compressed = Int(_read_u32_le(data,e))
            var size = widths[k]*n
            if _read_u32_le(data,e+4)!=0 or _read_u32_le(data,e+12)!=0 or Int(_read_u32_le(data,e+8))!=size or compressed<=0 or compressed>len(data)-off:
                return List[GaussianSplat3D]()
            var decoded = decompress_zstd(data,off,compressed,size)
            if not decoded[0] or len(decoded[1])!=size: return List[GaussianSplat3D]()
            for b in decoded[1]: streams.append(b)
            off += compressed
        if off != len(data): return List[GaussianSplat3D]()
    ref raw = inflated if legacy else streams
    var result = List[GaussianSplat3D](capacity=n)
    var denom = Float32(1 << frac)
    var kept = max(0,min(3,min(degree,max_sh_degree)))
    for i in range(n):
        var xyz = SIMD[DType.float32,4](0)
        var scales = SIMD[DType.float32,4](0)
        var colors = SIMD[DType.float32,4](0)
        for k in range(3):
            var off = starts[0]+i*pos_width
            if version==1:
                xyz[k] = Float32(bitcast[DType.float16](_read_u16_le(raw,off+2*k)))
                if not isfinite(xyz[k]): return List[GaussianSplat3D]()
            else:
                off += 3*k
                var v = Int(raw[off]) | (Int(raw[off+1])<<8) | (Int(raw[off+2])<<16)
                if v>=0x800000: v -= 0x1000000
                xyz[k] = Float32(v)/denom
            scales[k] = exp(Float32(raw[starts[3]+3*i+k])/16-10)
            colors[k] = (Float32(raw[starts[2]+3*i+k])/255-.5)/.15
        var q = SIMD[DType.float32,4](0)
        var qr = starts[4]+i*rot_width
        var missing = 3
        if version < 3:
            for k in range(3): q[k]=Float32(raw[qr+k])/127.5-1
        else:
            var bits = Int(_read_u32_le(raw,qr))
            missing = bits>>30
            for j in range(4):
                var k=3-j
                if k==missing: continue
                q[k]=Float32(bits & 511)*Float32(.7071067811865476/511)
                if bits & 512: q[k] = -q[k]
                bits >>= 10
        q[missing]=sqrt(max(Float32(0),Float32(1)-(q*q).reduce_add()))
        var sh=ShRest45()
        for k in range(3*((kept+1)*(kept+1)-1)):
            sh[k]=(Float32(raw[starts[5]+sh_width*i+k])-128)/128
        result.append(GaussianSplat3D(Vec3(xyz[0],xyz[1],xyz[2]),Vec3(scales[0],scales[1],scales[2]),Quat(q[0],q[1],q[2],q[3]),Float32(raw[starts[1]+i])/255,Vec3(colors[0],colors[1],colors[2]),sh,kept))
    return result^


def parse_3dgs_auto(path: String, data: List[UInt8], max_sh_degree: Int = 3) -> List[GaussianSplat3D]:
    var fmt = detect_3dgs_format(path, data)
    if fmt == 1:
        return parse_3dgs_ply(data, max_sh_degree)
    if fmt == 3:
        return parse_3dgs_spz(data, max_sh_degree)
    if fmt == 2:
        return parse_3dgs_splat(data)
    return List[GaussianSplat3D]()


# ---------------------------------------------------------------------------
# Vulkan SPIR-V Compute Shaders (Project -> 32-bit Radix Sort -> 16x16 Tile Raster)
# ---------------------------------------------------------------------------

def _emit_quat_basis(
    mut dsl: ShaderDsl,
    qx: GpuF32,
    qy: GpuF32,
    qz: GpuF32,
    qw: GpuF32,
) -> Tuple[GpuVec3, GpuVec3, GpuVec3]:
    var one = dsl.f32(1.0)
    var two = dsl.f32(2.0)
    var xx = qx * qx
    var yy = qy * qy
    var zz = qz * qz
    var xy = qx * qy
    var xz = qx * qz
    var yz = qy * qz
    var wx = qw * qx
    var wy = qw * qy
    var wz = qw * qz
    var c0 = GpuVec3(one - two * (yy + zz), two * (xy + wz), two * (xz - wy))
    var c1 = GpuVec3(two * (xy - wz), one - two * (xx + zz), two * (yz + wx))
    var c2 = GpuVec3(two * (xz + wy), two * (yz - wx), one - two * (xx + yy))
    return (c0, c1, c2)


def _emit_srgb_to_linear_ch(mut dsl: ShaderDsl, c: GpuF32) -> GpuF32:
    var clamped = max_f(c, Float32(0.0))
    var low = clamped / dsl.f32(12.92)
    var high = pow_f((clamped + dsl.f32(0.055)) / dsl.f32(1.055), Float32(2.4))
    return select_f(clamped.le(Float32(0.04045)), low, high)


def _emit_unpack_sh_q16_lane(mut dsl: ShaderDsl, packed: GpuU32, hi_lane: Bool) -> GpuF32:
    """Decode signed 16-bit fixed-point SH/quat coefficient in `[-GS3D_SH16_RANGE, +GS3D_SH16_RANGE]`."""
    var bits = (packed >> UInt32(16)) if hi_lane else (packed & UInt32(0xFFFF))
    var raw_f = bits.to_f32()
    var signed_f = select_f(bits.ge(UInt32(32768)), raw_f - dsl.f32(65536.0), raw_f)
    return signed_f * dsl.f32(GS3D_SH16_RANGE / Float32(32767.0))


def _emit_load_splat_sh_rest(
    mut dsl: ShaderDsl,
    b_splats: BufferRef[1],
    sbase: GpuU32,
    is_sh16: GpuBool,
    rest_idx: Int,
) -> GpuF32:
    """Load `sh_rest[rest_idx]` from either uncompressed `GS3D_GPU_WORDS` (60) or packed `GS3D_SH16_GPU_WORDS` (36)."""
    var packed_w = b_splats.load_u32(sbase + UInt32(13 + (rest_idx // 2)))
    var sh16_val = _emit_unpack_sh_q16_lane(dsl, packed_w, (rest_idx & 1) != 0)
    var fp32_val = b_splats.load_f32(sbase + UInt32(15 + rest_idx))
    return select_f(is_sh16, sh16_val, fp32_val)


def gs3d_project_shader() -> List[UInt32]:
    """GPU Compute Shader (`group=128x1`, subgroups): transforms splats by per-cloud Mat4,
    computes 3D covariance, EWA 2D Jacobian + conic inverse + 3-sigma pixel AABB, evaluates
    SH degree 0..3 (supporting both 60-word FP32 and 36-word `GS3D_SH16_GPU_WORDS` packed splats),
    and emits 32-bit back-to-front depth sort keys into `BIND_3DGS_KEYS_A`/`_VALS_A`.

    Push[0]=splat_count, [1]=render_w, [2]=render_h, [3]=max_sh_degree,
    [4]=flags (bit0: srgb_to_linear, bit1: `GS3D_FLAG_SH16_PACKED` 36-word SH16),
    [5]=cloud_count, [6]=near_z_bits (F32).
    """
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=GS3D_RADIX_BLOCK,
        group_height=1,
        push_words=AAA_PUSH_WORDS,
        enable_subgroups=True,
         ir_only=False,
    )
    var b_splats = dsl.buffer(BIND_3DGS_SPLATS)
    var b_clouds = dsl.buffer(BIND_3DGS_CLOUDS)
    var b_proj = dsl.buffer(BIND_3DGS_PROJ)
    var b_keys_a = dsl.buffer(BIND_3DGS_KEYS_A)
    var b_vals_a = dsl.buffer(BIND_3DGS_VALS_A)
    var b_meta = dsl.buffer(BIND_3DGS_META)
    var b_globals = dsl.buffer(BIND_3DGS_GLOBALS)

    var splat_count = dsl.push_u32(0)
    var render_w = dsl.push_u32(1)
    var render_h = dsl.push_u32(2)
    var push_sh_deg = dsl.push_u32(3)
    var flags = dsl.push_u32(4)
    var cloud_count = dsl.push_u32(5)
    var near_z = dsl.push_f32(6)

    var gid = dsl.global_id_x()
    dsl.return_if(gid.ge(splat_count))

    var is_sh16 = (flags & UInt32(GS3D_FLAG_SH16_PACKED)).ne(UInt32(0))
    var sbase = select_u(is_sh16, gid * UInt32(GS3D_SH16_GPU_WORDS), gid * UInt32(GS3D_GPU_WORDS))
    var meta_u = select_u(is_sh16, b_splats.load_u32(sbase + UInt32(9)), b_splats.load_u32(sbase + UInt32(11)))
    var cid = meta_u >> UInt32(8)
    var splat_sh_deg = meta_u & UInt32(3)
    dsl.return_if(cid.ge(cloud_count))

    var cbase = cid * UInt32(GS3D_CLOUD_WORDS)
    var c_vis = b_clouds.load_f32(cbase + UInt32(16))
    dsl.return_if(c_vis.le(Float32(0.5)))

    var op = b_splats.load_f32(sbase + UInt32(3))
    dsl.return_if(op.le(Float32(0.004)))

    var lpos = GpuVec3(
        b_splats.load_f32(sbase + UInt32(0)),
        b_splats.load_f32(sbase + UInt32(1)),
        b_splats.load_f32(sbase + UInt32(2)),
    )
    var m0 = GpuVec3(b_clouds.load_f32(cbase + UInt32(0)), b_clouds.load_f32(cbase + UInt32(1)), b_clouds.load_f32(cbase + UInt32(2)))
    var m1 = GpuVec3(b_clouds.load_f32(cbase + UInt32(4)), b_clouds.load_f32(cbase + UInt32(5)), b_clouds.load_f32(cbase + UInt32(6)))
    var m2 = GpuVec3(b_clouds.load_f32(cbase + UInt32(8)), b_clouds.load_f32(cbase + UInt32(9)), b_clouds.load_f32(cbase + UInt32(10)))
    var m3 = GpuVec3(b_clouds.load_f32(cbase + UInt32(12)), b_clouds.load_f32(cbase + UInt32(13)), b_clouds.load_f32(cbase + UInt32(14)))
    var wpos = m0 * lpos.x() + m1 * lpos.y() + m2 * lpos.z() + m3

    var is_ortho = b_globals.load_f32(dsl.u32(UInt32(AAA_ORTHO_HEIGHT_WORD))).gt(Float32(0.0))
    var cam_eye = GpuVec3(
        b_globals.load_f32(dsl.u32(32)),
        b_globals.load_f32(dsl.u32(33)),
        b_globals.load_f32(dsl.u32(34)),
    )
    var cam_fwd = GpuVec3(
        b_globals.load_f32(dsl.u32(36)),
        b_globals.load_f32(dsl.u32(37)),
        b_globals.load_f32(dsl.u32(38)),
    )
    var tan_hx = max_f(abs_f(b_globals.load_f32(dsl.u32(39))), Float32(1.0e-4))
    var cam_right = GpuVec3(
        b_globals.load_f32(dsl.u32(40)),
        b_globals.load_f32(dsl.u32(41)),
        b_globals.load_f32(dsl.u32(42)),
    )
    var tan_hy = max_f(abs_f(b_globals.load_f32(dsl.u32(43))), Float32(1.0e-4))
    var cam_up = GpuVec3(
        b_globals.load_f32(dsl.u32(44)),
        b_globals.load_f32(dsl.u32(45)),
        b_globals.load_f32(dsl.u32(46)),
    )

    var rel = wpos - cam_eye
    var vx = dot(rel, cam_right)
    var vy = dot(rel, cam_up)
    var vz = dot(rel, cam_fwd)
    var min_z = max_f(near_z, Float32(0.05))
    dsl.return_if(vz.le(min_z))

    # 3D covariance columns: M_world = mat3(world) * R(q) * diag(scale) -> M_cam = W * M_world
    var rot_w4 = b_splats.load_u32(sbase + UInt32(4))
    var rot_w5 = b_splats.load_u32(sbase + UInt32(5))
    var qx = select_f(is_sh16, _emit_unpack_sh_q16_lane(dsl, rot_w4, False), b_splats.load_f32(sbase + UInt32(4)))
    var qy = select_f(is_sh16, _emit_unpack_sh_q16_lane(dsl, rot_w4, True), b_splats.load_f32(sbase + UInt32(5)))
    var qz = select_f(is_sh16, _emit_unpack_sh_q16_lane(dsl, rot_w5, False), b_splats.load_f32(sbase + UInt32(6)))
    var qw = select_f(is_sh16, _emit_unpack_sh_q16_lane(dsl, rot_w5, True), b_splats.load_f32(sbase + UInt32(7)))
    var sx = max_f(select_f(is_sh16, b_splats.load_f32(sbase + UInt32(6)), b_splats.load_f32(sbase + UInt32(8))), Float32(1.0e-5))
    var sy = max_f(select_f(is_sh16, b_splats.load_f32(sbase + UInt32(7)), b_splats.load_f32(sbase + UInt32(9))), Float32(1.0e-5))
    var sz = max_f(select_f(is_sh16, b_splats.load_f32(sbase + UInt32(8)), b_splats.load_f32(sbase + UInt32(10))), Float32(1.0e-5))

    var basis = _emit_quat_basis(dsl, qx, qy, qz, qw)
    var l0 = basis[0] * sx
    var l1 = basis[1] * sy
    var l2 = basis[2] * sz
    var w0 = m0 * l0.x() + m1 * l0.y() + m2 * l0.z()
    var w1 = m0 * l1.x() + m1 * l1.y() + m2 * l1.z()
    var w2 = m0 * l2.x() + m1 * l2.y() + m2 * l2.z()

    var c0x = dot(w0, cam_right)
    var c0y = dot(w0, cam_up)
    var c0z = dot(w0, cam_fwd)
    var c1x = dot(w1, cam_right)
    var c1y = dot(w1, cam_up)
    var c1z = dot(w1, cam_fwd)
    var c2x = dot(w2, cam_right)
    var c2y = dot(w2, cam_up)
    var c2z = dot(w2, cam_fwd)

    # EWA 2D Jacobian in Vulkan pixel space (+px right, +py down -> J_y negates cam_up)
    var w_f = render_w.to_f32()
    var h_f = render_h.to_f32()
    var fx = w_f * dsl.f32(0.5) / tan_hx
    var fy = h_f * dsl.f32(0.5) / tan_hy
    var lim_x = dsl.f32(1.3) * tan_hx
    var lim_y = dsl.f32(1.3) * tan_hy
    var inv_vz = dsl.f32(1.0) / vz
    var u_clamp = clamp_f(vx * inv_vz, -lim_x, lim_x)
    var v_clamp = clamp_f(vy * inv_vz, -lim_y, lim_y)

    var jx0 = select_f(is_ortho, fx, fx * inv_vz)
    var jx2 = select_f(is_ortho, dsl.f32(0.0), -fx * u_clamp * inv_vz)
    var jy1 = select_f(is_ortho, -fy, -fy * inv_vz)
    var jy2 = select_f(is_ortho, dsl.f32(0.0), fy * v_clamp * inv_vz)

    var jc0x = jx0 * c0x + jx2 * c0z
    var jc0y = jy1 * c0y + jy2 * c0z
    var jc1x = jx0 * c1x + jx2 * c1z
    var jc1y = jy1 * c1y + jy2 * c1z
    var jc2x = jx0 * c2x + jx2 * c2z
    var jc2y = jy1 * c2y + jy2 * c2z

    var cov_xx = jc0x * jc0x + jc1x * jc1x + jc2x * jc2x + dsl.f32(0.3)
    var cov_xy = jc0x * jc0y + jc1x * jc1y + jc2x * jc2y
    var cov_yy = jc0y * jc0y + jc1y * jc1y + jc2y * jc2y + dsl.f32(0.3)
    var det = cov_xx * cov_yy - cov_xy * cov_xy
    dsl.return_if(det.le(Float32(1.0e-6)))

    var inv_det = dsl.f32(1.0) / det
    var cxx = cov_yy * inv_det
    var cxy = -cov_xy * inv_det
    var cyy = cov_xx * inv_det

    var proj_inv_z = select_f(is_ortho, dsl.f32(1.0), inv_vz)
    var mean_px = (vx * proj_inv_z / tan_hx + dsl.f32(1.0)) * dsl.f32(0.5) * w_f
    var mean_py = (dsl.f32(1.0) - vy * proj_inv_z / tan_hy) * dsl.f32(0.5) * h_f

    var ext_x = min_f(dsl.f32(3.0) * sqrt_f(max_f(cov_xx, Float32(0.0))), w_f)
    var ext_y = min_f(dsl.f32(3.0) * sqrt_f(max_f(cov_yy, Float32(0.0))), h_f)
    var off_screen = (
        (mean_px + ext_x).lt(Float32(0.0))
        | (mean_px - ext_x).ge(w_f)
        | (mean_py + ext_y).lt(Float32(0.0))
        | (mean_py - ext_y).ge(h_f)
    )
    dsl.return_if(off_screen)

    var min_px_f = clamp_f(floor_f(mean_px - ext_x), dsl.f32(0.0), w_f - dsl.f32(1.0))
    var max_px_f = clamp_f(floor_f(mean_px + ext_x), dsl.f32(0.0), w_f - dsl.f32(1.0))
    var min_py_f = clamp_f(floor_f(mean_py - ext_y), dsl.f32(0.0), h_f - dsl.f32(1.0))
    var max_py_f = clamp_f(floor_f(mean_py + ext_y), dsl.f32(0.0), h_f - dsl.f32(1.0))
    var mod = dsl.raw_module()
    var min_px_u = GpuU32(dsl.mod_addr, mod[].uint_from_float(min_px_f.id))
    var max_px_u = GpuU32(dsl.mod_addr, mod[].uint_from_float(max_px_f.id))
    var min_py_u = GpuU32(dsl.mod_addr, mod[].uint_from_float(min_py_f.id))
    var max_py_u = GpuU32(dsl.mod_addr, mod[].uint_from_float(max_py_f.id))
    dsl.return_if(max_px_u.lt(min_px_u) | max_py_u.lt(min_py_u))

    # View-dependent SH degree 0..3 color evaluation
    var cloud_sh_deg = b_clouds.load_u32(cbase + UInt32(17))
    var tmp_deg = select_u(splat_sh_deg.lt(push_sh_deg), splat_sh_deg, push_sh_deg)
    var eff_deg = select_u(tmp_deg.lt(cloud_sh_deg), tmp_deg, cloud_sh_deg)

    var dc_r = select_f(is_sh16, b_splats.load_f32(sbase + UInt32(10)), b_splats.load_f32(sbase + UInt32(12)))
    var dc_g = select_f(is_sh16, b_splats.load_f32(sbase + UInt32(11)), b_splats.load_f32(sbase + UInt32(13)))
    var dc_b = select_f(is_sh16, b_splats.load_f32(sbase + UInt32(12)), b_splats.load_f32(sbase + UInt32(14)))
    var acc_r = dsl.var_f32(dsl.f32(0.5) + dsl.f32(SH_C0) * dc_r)
    var acc_g = dsl.var_f32(dsl.f32(0.5) + dsl.f32(SH_C0) * dc_g)
    var acc_b = dsl.var_f32(dsl.f32(0.5) + dsl.f32(SH_C0) * dc_b)

    dsl.if_then(eff_deg.ge(UInt32(1)))
    var dir_w = normalize(rel)
    var d_loc = normalize(GpuVec3(dot(m0, dir_w), dot(m1, dir_w), dot(m2, dir_w)))
    var dx = d_loc.x()
    var dy = d_loc.y()
    var dz = d_loc.z()
    var c1 = dsl.f32(SH_C1)
    acc_r.set(
        acc_r.get()
        - c1 * dy * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 0)
        + c1 * dz * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 3)
        - c1 * dx * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 6)
    )
    acc_g.set(
        acc_g.get()
        - c1 * dy * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 1)
        + c1 * dz * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 4)
        - c1 * dx * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 7)
    )
    acc_b.set(
        acc_b.get()
        - c1 * dy * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 2)
        + c1 * dz * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 5)
        - c1 * dx * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 8)
    )
    dsl.if_then(eff_deg.ge(UInt32(2)))
    var xx = dx * dx
    var yy = dy * dy
    var zz = dz * dz
    var xy = dx * dy
    var yz = dy * dz
    var xz = dx * dz
    var b20 = dsl.f32(SH_C2_0) * xy
    var b21 = dsl.f32(SH_C2_1) * yz
    var b22 = dsl.f32(SH_C2_2) * (dsl.f32(2.0) * zz - xx - yy)
    var b23 = dsl.f32(SH_C2_3) * xz
    var b24 = dsl.f32(SH_C2_4) * (xx - yy)
    acc_r.set(
        acc_r.get()
        + b20 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 9)
        + b21 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 12)
        + b22 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 15)
        + b23 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 18)
        + b24 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 21)
    )
    acc_g.set(
        acc_g.get()
        + b20 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 10)
        + b21 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 13)
        + b22 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 16)
        + b23 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 19)
        + b24 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 22)
    )
    acc_b.set(
        acc_b.get()
        + b20 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 11)
        + b21 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 14)
        + b22 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 17)
        + b23 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 20)
        + b24 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 23)
    )
    dsl.if_then(eff_deg.ge(UInt32(3)))
    var w30 = dsl.f32(SH_C3_0) * dy * (dsl.f32(3.0) * xx - yy)
    var w31 = dsl.f32(SH_C3_1) * xy * dz
    var w32 = dsl.f32(SH_C3_2) * dy * (dsl.f32(4.0) * zz - xx - yy)
    var w33 = dsl.f32(SH_C3_3) * dz * (dsl.f32(2.0) * zz - dsl.f32(3.0) * xx - dsl.f32(3.0) * yy)
    var w34 = dsl.f32(SH_C3_4) * dx * (dsl.f32(4.0) * zz - xx - yy)
    var w35 = dsl.f32(SH_C3_5) * dz * (xx - yy)
    var w36 = dsl.f32(SH_C3_6) * dx * (xx - dsl.f32(3.0) * yy)
    acc_r.set(
        acc_r.get()
        + w30 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 24)
        + w31 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 27)
        + w32 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 30)
        + w33 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 33)
        + w34 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 36)
        + w35 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 39)
        + w36 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 42)
    )
    acc_g.set(
        acc_g.get()
        + w30 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 25)
        + w31 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 28)
        + w32 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 31)
        + w33 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 34)
        + w34 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 37)
        + w35 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 40)
        + w36 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 43)
    )
    acc_b.set(
        acc_b.get()
        + w30 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 26)
        + w31 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 29)
        + w32 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 32)
        + w33 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 35)
        + w34 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 38)
        + w35 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 41)
        + w36 * _emit_load_splat_sh_rest(dsl, b_splats, sbase, is_sh16, 44)
    )
    dsl.end_if()
    dsl.end_if()
    dsl.end_if()

    var rgb_r = max_f(acc_r.get(), Float32(0.0))
    var rgb_g = max_f(acc_g.get(), Float32(0.0))
    var rgb_b = max_f(acc_b.get(), Float32(0.0))
    var use_srgb_lin = (flags & UInt32(1)).ne(UInt32(0))
    var lin_r = select_f(use_srgb_lin, _emit_srgb_to_linear_ch(dsl, rgb_r), rgb_r)
    var lin_g = select_f(use_srgb_lin, _emit_srgb_to_linear_ch(dsl, rgb_g), rgb_g)
    var lin_b = select_f(use_srgb_lin, _emit_srgb_to_linear_ch(dsl, rgb_b), rgb_b)

    # All following passes consume the compact visible prefix, including when
    # the visible splats are the last entries in a mostly off-screen cloud.
    var slot = b_meta.atomic_add(dsl.u32(0), dsl.u32(1))
    var pbase = slot * UInt32(GS3D_PROJ_WORDS)
    b_proj.store_f32(pbase + UInt32(0), mean_px)
    b_proj.store_f32(pbase + UInt32(1), mean_py)
    b_proj.store_f32(pbase + UInt32(2), cxx)
    b_proj.store_f32(pbase + UInt32(3), cxy)
    b_proj.store_f32(pbase + UInt32(4), cyy)
    b_proj.store_f32(pbase + UInt32(5), lin_r)
    b_proj.store_f32(pbase + UInt32(6), lin_g)
    b_proj.store_f32(pbase + UInt32(7), lin_b)
    b_proj.store_f32(pbase + UInt32(8), op)
    b_proj.store_f32(pbase + UInt32(9), vz)
    # Aligned with `gs3d_tile_count_and_expand_shader` & `gpu_tile_sort`:
    #   [10..13] = 16x16 tile AABB `(min_tx, min_ty, max_tx, max_ty)`
    #   [14..15] = packed pixel AABB `(min_px | min_py<<16, max_px | max_py<<16)`
    b_proj.store_u32(pbase + UInt32(10), min_px_u >> UInt32(4))
    b_proj.store_u32(pbase + UInt32(11), min_py_u >> UInt32(4))
    b_proj.store_u32(pbase + UInt32(12), max_px_u >> UInt32(4))
    b_proj.store_u32(pbase + UInt32(13), max_py_u >> UInt32(4))
    b_proj.store_u32(pbase + UInt32(14), min_px_u | (min_py_u << UInt32(16)))
    b_proj.store_u32(pbase + UInt32(15), max_px_u | (max_py_u << UInt32(16)))

    # Emit 32-bit back-to-front key (`vz.bitcast_u32() ^ 0xFFFFFFFF`: largest vz sorts first at index 0)
    var key_u = vz.bitcast_u32() ^ UInt32(0xFFFFFFFF)
    b_keys_a.store_u32(slot, key_u)
    b_vals_a.store_u32(slot, slot)

    return dsl.finish()


def gs3d_radix_hist_shader() -> List[UInt32]:
    """Pass 1 of 32-bit subgroup 4-bit radix sort (`group=128x1`): per-workgroup 16-bucket histogram.

    Push[0]=ping_pong_dir (0: read KEYS_A, 1: read KEYS_B), Push[1]=bit_shift (0..28).
    """
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=GS3D_RADIX_BLOCK,
        group_height=1,
        push_words=AAA_PUSH_WORDS,
        enable_subgroups=True,
         ir_only=False,
    )
    var b_keys_a = dsl.buffer(BIND_3DGS_KEYS_A)
    var b_keys_b = dsl.buffer(BIND_3DGS_KEYS_B)
    var b_meta = dsl.buffer(BIND_3DGS_META)

    var dir_flag = dsl.push_u32(0)
    var bit_shift = dsl.push_u32(1)

    var m = dsl.raw_module()
    var gid = dsl.global_id_x()
    var lid = GpuU32(dsl.mod_addr, m[].local_axis(0))
    var wgid = GpuU32(dsl.mod_addr, m[].workgroup_axis(0))

    var sh_hist = dsl.shared_array_u32[GS3D_RADIX_BUCKETS]()
    dsl.if_then(lid.lt(UInt32(GS3D_RADIX_BUCKETS)))
    sh_hist.store(lid, dsl.u32(0))
    dsl.end_if()
    dsl.workgroup_barrier()

    var vis_n = b_meta.load_u32(dsl.u32(0))
    var active = gid.lt(vis_n)
    var safe_gid = select_u(active, gid, dsl.u32(0))
    var key_a = b_keys_a.load_u32(safe_gid)
    var key_b = b_keys_b.load_u32(safe_gid)
    var key = select_u(active, select_u(dir_flag.eq(UInt32(0)), key_a, key_b), dsl.u32(0))
    var digit = (key >> bit_shift) & UInt32(0xF)

    var elected = dsl.subgroup_elect()
    for b_idx in range(GS3D_RADIX_BUCKETS):
        var match_b = active & digit.eq(UInt32(b_idx))
        var sub_cnt = dsl.subgroup_add_u32(select_u(match_b, dsl.u32(1), dsl.u32(0)))
        dsl.if_then(elected & sub_cnt.ne(UInt32(0)))
        _ = sh_hist.atomic_add(dsl.u32(UInt32(b_idx)), sub_cnt)
        dsl.end_if()

    dsl.workgroup_barrier()
    dsl.if_then(lid.lt(UInt32(GS3D_RADIX_BUCKETS)))
    var dst_idx = dsl.u32(UInt32(GS3D_META_WORDS)) + wgid * UInt32(GS3D_RADIX_BUCKETS) + lid
    b_meta.store_u32(dst_idx, sh_hist.load(lid))
    dsl.end_if()

    return dsl.finish()


def gs3d_radix_scan_shader() -> List[UInt32]:
    """Pass 2 of 32-bit subgroup 4-bit radix sort (`group=16x1`): exclusive prefix scan over blocks.

    Push[0]=max_blocks. Reads `b_meta[64 ..]`, writes `b_meta[64 + max_blocks*16 ..]`.
    """
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=GS3D_RADIX_BUCKETS,
        group_height=1,
        push_words=AAA_PUSH_WORDS,
        enable_subgroups=True,
         ir_only=False,
    )
    var b_meta = dsl.buffer(BIND_3DGS_META)
    var max_blocks = dsl.push_u32(0)

    var m = dsl.raw_module()
    var d = GpuU32(dsl.mod_addr, m[].local_axis(0))
    dsl.return_if(d.ge(UInt32(GS3D_RADIX_BUCKETS)))

    var vis_n = b_meta.load_u32(dsl.u32(0))
    var raw_blocks = (vis_n + UInt32(GS3D_RADIX_BLOCK - 1)) // UInt32(GS3D_RADIX_BLOCK)
    var n_blocks = select_u(raw_blocks.lt(max_blocks), raw_blocks, max_blocks)
    var bhist_off = dsl.u32(UInt32(GS3D_META_WORDS))
    var boff_off = bhist_off + max_blocks * UInt32(GS3D_RADIX_BUCKETS)

    var sh_totals = dsl.shared_array_u32[GS3D_RADIX_BUCKETS]()
    var sh_prefix = dsl.shared_array_u32[GS3D_RADIX_BUCKETS]()

    var running = dsl.var_u32(dsl.u32(0))
    var wg = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var wcur = wg.get()
    dsl.break_if(wcur.ge(n_blocks))
    var idx = wcur * UInt32(GS3D_RADIX_BUCKETS) + d
    var cnt = b_meta.load_u32(bhist_off + idx)
    var rcur = running.get()
    b_meta.store_u32(boff_off + idx, rcur)
    running.set(rcur + cnt)
    wg.set(wcur + UInt32(1))
    dsl.end_loop()

    sh_totals.store(d, running.get())
    dsl.workgroup_barrier()

    var base_acc = dsl.var_u32(dsl.u32(0))
    var j = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var jcur = j.get()
    dsl.break_if(jcur.ge(d))
    base_acc.set(base_acc.get() + sh_totals.load(jcur))
    j.set(jcur + UInt32(1))
    dsl.end_loop()
    sh_prefix.store(d, base_acc.get())
    dsl.workgroup_barrier()

    var dig_base = sh_prefix.load(d)
    var wg2 = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var wcur2 = wg2.get()
    dsl.break_if(wcur2.ge(n_blocks))
    var idx2 = wcur2 * UInt32(GS3D_RADIX_BUCKETS) + d
    var loc_off = b_meta.load_u32(boff_off + idx2)
    b_meta.store_u32(boff_off + idx2, dig_base + loc_off)
    wg2.set(wcur2 + UInt32(1))
    dsl.end_loop()

    return dsl.finish()


def gs3d_radix_scatter_shader() -> List[UInt32]:
    """Pass 3 of 32-bit subgroup 4-bit radix sort (`group=128x1`): deterministic stable scatter.

    Push[0]=ping_pong_dir (0: A->B, 1: B->A), Push[1]=bit_shift (0..28), Push[2]=max_blocks.
    """
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=GS3D_RADIX_BLOCK,
        group_height=1,
        push_words=AAA_PUSH_WORDS,
        enable_subgroups=True,
         ir_only=False,
    )
    var b_keys_a = dsl.buffer(BIND_3DGS_KEYS_A)
    var b_vals_a = dsl.buffer(BIND_3DGS_VALS_A)
    var b_keys_b = dsl.buffer(BIND_3DGS_KEYS_B)
    var b_vals_b = dsl.buffer(BIND_3DGS_VALS_B)
    var b_meta = dsl.buffer(BIND_3DGS_META)

    var dir_flag = dsl.push_u32(0)
    var bit_shift = dsl.push_u32(1)
    var max_blocks = dsl.push_u32(2)

    var m = dsl.raw_module()
    var gid = dsl.global_id_x()
    var lid = GpuU32(dsl.mod_addr, m[].local_axis(0))
    var wgid = GpuU32(dsl.mod_addr, m[].workgroup_axis(0))

    var sh_digits = dsl.shared_array_u32[GS3D_RADIX_BLOCK]()
    var vis_n = b_meta.load_u32(dsl.u32(0))
    var active = gid.lt(vis_n)
    var safe_gid = select_u(active, gid, dsl.u32(0))
    var from_a = dir_flag.eq(UInt32(0))
    var key = select_u(
        active,
        select_u(from_a, b_keys_a.load_u32(safe_gid), b_keys_b.load_u32(safe_gid)),
        dsl.u32(0),
    )
    var val = select_u(
        active,
        select_u(from_a, b_vals_a.load_u32(safe_gid), b_vals_b.load_u32(safe_gid)),
        dsl.u32(0),
    )
    var digit = select_u(active, (key >> bit_shift) & UInt32(0xF), dsl.u32(255))

    sh_digits.store(lid, digit)
    dsl.workgroup_barrier()

    dsl.if_then(active)
    var rank = dsl.var_u32(dsl.u32(0))
    var k = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var kcur = k.get()
    dsl.break_if(kcur.ge(lid))
    var eq_d = sh_digits.load(kcur).eq(digit)
    rank.set(rank.get() + select_u(eq_d, dsl.u32(1), dsl.u32(0)))
    k.set(kcur + UInt32(1))
    dsl.end_loop()

    var boff_off = dsl.u32(UInt32(GS3D_META_WORDS)) + max_blocks * UInt32(GS3D_RADIX_BUCKETS)
    var dst = b_meta.load_u32(boff_off + wgid * UInt32(GS3D_RADIX_BUCKETS) + digit) + rank.get()
    dsl.if_then(from_a)
    b_keys_b.store_u32(dst, key)
    b_vals_b.store_u32(dst, val)
    dsl.else_branch()
    b_keys_a.store_u32(dst, key)
    b_vals_a.store_u32(dst, val)
    dsl.end_if()
    dsl.end_if()

    return dsl.finish()


def gs3d_raster_shader() -> List[UInt32]:
    """16x16 cooperative shared-memory tile-filtered 3DGS compute rasterizer (`group=16x16`).

    Reads back-to-front sorted splat IDs from `BIND_3DGS_VALS_A` and projected 2D ellipses
    from `BIND_3DGS_PROJ`, depth-interleaves against `BIND_3DGS_HDR_OUT` (`b_hdr[+3]`),
    and applies back-to-front Porter-Duff alpha blending into `b_hdr[+0..2]`.

    Push[0]=render_w, Push[1]=render_h.
    """
    var dsl = ShaderDsl(
        MODEL_GL_COMPUTE,
        group_width=GS3D_TILE_SIZE,
        group_height=GS3D_TILE_SIZE,
        push_words=AAA_PUSH_WORDS,
         ir_only=False,
    )
    var b_proj = dsl.buffer(BIND_3DGS_PROJ)
    var b_vals_a = dsl.buffer(BIND_3DGS_VALS_A)
    var b_meta = dsl.buffer(BIND_3DGS_META)
    var b_hdr = dsl.buffer(BIND_3DGS_HDR_OUT)

    var w = dsl.push_u32(0)
    var h = dsl.push_u32(1)

    var vis_n = b_meta.load_u32(dsl.u32(0))
    dsl.return_if(vis_n.eq(UInt32(0)))

    var m = dsl.raw_module()
    var gx = dsl.global_id_x()
    var gy = dsl.global_id_y()
    var lx = GpuU32(dsl.mod_addr, m[].local_axis(0))
    var ly = GpuU32(dsl.mod_addr, m[].local_axis(1))
    var wgx = GpuU32(dsl.mod_addr, m[].workgroup_axis(0))
    var wgy = GpuU32(dsl.mod_addr, m[].workgroup_axis(1))
    var lid_flat = ly * UInt32(GS3D_TILE_SIZE) + lx

    var tile_x0 = wgx * UInt32(GS3D_TILE_SIZE)
    var tile_y0 = wgy * UInt32(GS3D_TILE_SIZE)
    var tile_x1 = tile_x0 + UInt32(GS3D_TILE_SIZE - 1)
    var tile_y1 = tile_y0 + UInt32(GS3D_TILE_SIZE - 1)

    var active_pix = gx.lt(w) & gy.lt(h)
    var safe_gx = select_u(active_pix, gx, dsl.u32(0))
    var safe_gy = select_u(active_pix, gy, dsl.u32(0))
    var hdr_base = (safe_gy * w + safe_gx) * UInt32(8)

    var acc_r = dsl.var_f32(b_hdr.load_f32(hdr_base + UInt32(0)))
    var acc_g = dsl.var_f32(b_hdr.load_f32(hdr_base + UInt32(1)))
    var acc_b = dsl.var_f32(b_hdr.load_f32(hdr_base + UInt32(2)))
    var z_scene = b_hdr.load_f32(hdr_base + UInt32(3))
    var has_scene_z = z_scene.gt(Float32(0.001)) & z_scene.lt(Float32(5000.0))
    var alpha_acc = dsl.var_f32_const(0.0)
    var z_acc = dsl.var_f32_const(0.0)

    var px_c = gx.to_f32() + dsl.f32(0.5)
    var py_c = gy.to_f32() + dsl.f32(0.5)

    var sh_scan = dsl.shared_array_u32[GS3D_TILE_BATCH]()
    var sh_sdata = dsl.shared_array_f32[GS3D_TILE_BATCH * 10]()
    var keep_v = dsl.var_u32(dsl.u32(0))
    var pbase_v = dsl.var_u32(dsl.u32(0))
    var scan_tmp = dsl.var_u32(dsl.u32(0))

    var batch_start = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var bcur = batch_start.get()
    dsl.break_if(bcur.ge(vis_n))

    keep_v.set(dsl.u32(0))
    pbase_v.set(dsl.u32(0))
    var s_idx = bcur + lid_flat
    dsl.if_then(lid_flat.lt(UInt32(GS3D_TILE_BATCH)))
    dsl.if_then(s_idx.lt(vis_n))
    var sid = b_vals_a.load_u32(s_idx)
    var pbase = sid * UInt32(GS3D_PROJ_WORDS)
    var bmin_pk = b_proj.load_u32(pbase + UInt32(14))
    var bmax_pk = b_proj.load_u32(pbase + UInt32(15))
    var s_min_x = bmin_pk & UInt32(0xFFFF)
    var s_min_y = bmin_pk >> UInt32(16)
    var s_max_x = bmax_pk & UInt32(0xFFFF)
    var s_max_y = bmax_pk >> UInt32(16)
    var overlaps = (
        ~s_max_x.lt(tile_x0)
        & ~tile_x1.lt(s_min_x)
        & ~s_max_y.lt(tile_y0)
        & ~tile_y1.lt(s_min_y)
    )
    var kv = select_u(overlaps, dsl.u32(1), dsl.u32(0))
    keep_v.set(kv)
    pbase_v.set(pbase)
    sh_scan.store(lid_flat, kv)
    dsl.else_branch()
    sh_scan.store(lid_flat, dsl.u32(0))
    dsl.end_if()
    dsl.end_if()

    dsl.workgroup_barrier()

    # Deterministic 7-step inclusive prefix sum over sh_scan[0..127] preserving strict s_idx order.
    for step_i in range(7):
        var stride = UInt32(1 << step_i)
        dsl.if_then(lid_flat.lt(UInt32(GS3D_TILE_BATCH)))
        var cur_s = sh_scan.load(lid_flat)
        dsl.if_then(lid_flat.ge(stride))
        scan_tmp.set(cur_s + sh_scan.load(lid_flat - stride))
        dsl.else_branch()
        scan_tmp.set(cur_s)
        dsl.end_if()
        dsl.end_if()
        dsl.workgroup_barrier()
        dsl.if_then(lid_flat.lt(UInt32(GS3D_TILE_BATCH)))
        sh_scan.store(lid_flat, scan_tmp.get())
        dsl.end_if()
        dsl.workgroup_barrier()

    var tile_n = sh_scan.load(dsl.u32(UInt32(GS3D_TILE_BATCH - 1)))

    dsl.if_then(lid_flat.lt(UInt32(GS3D_TILE_BATCH)) & keep_v.get().ne(UInt32(0)))
    var slot_k = sh_scan.load(lid_flat) - UInt32(1)
    var sh_base = slot_k * UInt32(10)
    var pb = pbase_v.get()
    for f_i in range(10):
        sh_sdata.store(sh_base + UInt32(f_i), b_proj.load_f32(pb + UInt32(f_i)))
    dsl.end_if()

    dsl.workgroup_barrier()

    dsl.if_then(active_pix)
    var k = dsl.var_u32(dsl.u32(0))
    dsl.begin_loop()
    var kcur = k.get()
    dsl.break_if(kcur.ge(tile_n))
    var sb = kcur * UInt32(10)
    var z_splat = sh_sdata.load(sb + UInt32(9))
    var occluded = has_scene_z & z_splat.ge(z_scene)
    dsl.if_then(~occluded)
    var mx = sh_sdata.load(sb + UInt32(0))
    var my = sh_sdata.load(sb + UInt32(1))
    var cxx = sh_sdata.load(sb + UInt32(2))
    var cxy = sh_sdata.load(sb + UInt32(3))
    var cyy = sh_sdata.load(sb + UInt32(4))
    var dx = px_c - mx
    var dy = py_c - my
    var power = dsl.f32(-0.5) * (cxx * dx * dx + dsl.f32(2.0) * cxy * dx * dy + cyy * dy * dy)
    dsl.if_then(power.le(Float32(0.0)) & power.gt(Float32(-4.5)))
    var op = sh_sdata.load(sb + UInt32(8))
    var alpha = min_f(op * exp2_f(power * dsl.f32(1.44269504)), Float32(0.99))
    dsl.if_then(alpha.gt(Float32(0.0039)))
    var sr = sh_sdata.load(sb + UInt32(5))
    var sg = sh_sdata.load(sb + UInt32(6))
    var sb_c = sh_sdata.load(sb + UInt32(7))
    var one_m_a = dsl.f32(1.0) - alpha
    acc_r.set(sr * alpha + acc_r.get() * one_m_a)
    acc_g.set(sg * alpha + acc_g.get() * one_m_a)
    acc_b.set(sb_c * alpha + acc_b.get() * one_m_a)
    alpha_acc.set(alpha + alpha_acc.get() * one_m_a)
    z_acc.set(z_splat * alpha + z_acc.get() * one_m_a)
    dsl.end_if()
    dsl.end_if()
    dsl.end_if()
    k.set(kcur + UInt32(1))
    dsl.end_loop()
    dsl.end_if()

    dsl.workgroup_barrier()
    batch_start.set(bcur + UInt32(GS3D_TILE_BATCH))
    dsl.end_loop()

    var eff_a = alpha_acc.get()
    dsl.if_then(active_pix & eff_a.gt(Float32(0.004)))
    b_hdr.store_f32(hdr_base + UInt32(0), acc_r.get())
    b_hdr.store_f32(hdr_base + UInt32(1), acc_g.get())
    b_hdr.store_f32(hdr_base + UInt32(2), acc_b.get())
    dsl.if_then(eff_a.ge(Float32(0.5)))
    b_hdr.store_f32(hdr_base + UInt32(3), min_f(z_scene, z_acc.get() / eff_a))
    dsl.end_if()
    dsl.end_if()

    return dsl.finish()


# ============================================================================
# Flint v6: Compressed SH16 Packing & Tile-Binned 100K+ Front-to-Back 3DGS
# ============================================================================

comptime GS3D_SH16_GPU_WORDS: Int = 36        # 144 B/splat vs 240 B/splat (40% VRAM savings!)
comptime GS3D_V6_DEFAULT_CAPACITY: Int = 131072  # 128K+ default tile-binned capacity
comptime GS3D_SH16_RANGE: Float32 = 4.0       # Quantization range [-4.0, +4.0] -> 16-bit snorm


@always_inline
def pack_sh_q16_pair(a: Float32, b: Float32) -> UInt32:
    """Packs two SH coefficients in `[-4, +4]` into two 16-bit signed fixed-point lanes (32 bits total)."""
    var ca = max(Float32(-GS3D_SH16_RANGE), min(Float32(GS3D_SH16_RANGE), a))
    var cb = max(Float32(-GS3D_SH16_RANGE), min(Float32(GS3D_SH16_RANGE), b))
    var qa = Int(ca * (Float32(32767.0) / GS3D_SH16_RANGE) + (Float32(0.5) if ca >= Float32(0.0) else Float32(-0.5)))
    var qb = Int(cb * (Float32(32767.0) / GS3D_SH16_RANGE) + (Float32(0.5) if cb >= Float32(0.0) else Float32(-0.5)))
    var ua = UInt32(qa & 0xFFFF)
    var ub = UInt32(qb & 0xFFFF)
    return ua | (ub << UInt32(16))


@always_inline
def unpack_sh_q16_pair(word: UInt32) -> Tuple[Float32, Float32]:
    """Unpacks two quantized 16-bit SH coefficients packed by `pack_sh_q16_pair`."""
    var lo = Int(word & UInt32(0xFFFF))
    if lo >= 32768:
        lo -= 65536
    var hi = Int((word >> UInt32(16)) & UInt32(0xFFFF))
    if hi >= 32768:
        hi -= 65536
    var scale = GS3D_SH16_RANGE / Float32(32767.0)
    return (Float32(lo) * scale, Float32(hi) * scale)


def pack_splat_sh16(splat: GaussianSplat3D, cloud_id: Int = 0) -> List[UInt32]:
    """Packs a `GaussianSplat3D` into `GS3D_SH16_GPU_WORDS = 36` words (144 B vs 240 B uncompressed).
    Layout:
      [0..2]: pos.xyz (f32), [3]: opacity (f32),
      [4..5]: rot.xy & rot.zw (q16x2 in [-1, 1] scaled by 1/4 range),
      [6..8]: scale.xyz (f32), [9]: `sh_degree | (cloud_id << 8)` (u32),
      [10..12]: sh_dc.rgb (f32),
      [13..35]: 45 SH rest floats packed into 23 `q16x2` words.
    """
    var out = List[UInt32](capacity=GS3D_SH16_GPU_WORDS)
    out.append(bitcast[DType.uint32](splat.pos.x))
    out.append(bitcast[DType.uint32](splat.pos.y))
    out.append(bitcast[DType.uint32](splat.pos.z))
    out.append(bitcast[DType.uint32](splat.opacity))
    out.append(pack_sh_q16_pair(splat.rot.x, splat.rot.y))
    out.append(pack_sh_q16_pair(splat.rot.z, splat.rot.w))
    out.append(bitcast[DType.uint32](splat.scale.x))
    out.append(bitcast[DType.uint32](splat.scale.y))
    out.append(bitcast[DType.uint32](splat.scale.z))
    out.append(UInt32(max(0, min(3, splat.sh_degree))) | (UInt32(max(0, cloud_id)) << UInt32(8)))
    out.append(bitcast[DType.uint32](splat.sh_dc.x))
    out.append(bitcast[DType.uint32](splat.sh_dc.y))
    out.append(bitcast[DType.uint32](splat.sh_dc.z))
    for p in range(23):
        var i0 = p * 2
        var i1 = i0 + 1
        var v0 = splat.sh_rest[i0] if i0 < GS3D_SH_REST_FLOATS else Float32(0.0)
        var v1 = splat.sh_rest[i1] if i1 < GS3D_SH_REST_FLOATS else Float32(0.0)
        out.append(pack_sh_q16_pair(v0, v1))
    return out^


def unpack_splat_sh16(words: List[UInt32], offset: Int = 0) -> GaussianSplat3D:
    """Decodes a `GaussianSplat3D` from `GS3D_SH16_GPU_WORDS` packed words."""
    var rxy = unpack_sh_q16_pair(words[offset + 4])
    var rzw = unpack_sh_q16_pair(words[offset + 5])
    var sh_r = ShRest45(Float32(0.0))
    for p in range(23):
        var pair = unpack_sh_q16_pair(words[offset + 13 + p])
        var i0 = p * 2
        var i1 = i0 + 1
        if i0 < GS3D_SH_REST_FLOATS:
            sh_r[i0] = pair[0]
        if i1 < GS3D_SH_REST_FLOATS:
            sh_r[i1] = pair[1]
    return GaussianSplat3D(
        pos=Vec3(
            bitcast[DType.float32](words[offset + 0]),
            bitcast[DType.float32](words[offset + 1]),
            bitcast[DType.float32](words[offset + 2]),
        ),
        scale=Vec3(
            bitcast[DType.float32](words[offset + 6]),
            bitcast[DType.float32](words[offset + 7]),
            bitcast[DType.float32](words[offset + 8]),
        ),
        rot=Quat(rxy[0], rxy[1], rzw[0], rzw[1]).normalized(),
        opacity=bitcast[DType.float32](words[offset + 3]),
        sh_dc=Vec3(
            bitcast[DType.float32](words[offset + 10]),
            bitcast[DType.float32](words[offset + 11]),
            bitcast[DType.float32](words[offset + 12]),
        ),
        sh_rest=sh_r,
        sh_degree=Int(words[offset + 9] & UInt32(3)),
    )


def gs3d_tile_touch_count_shader() -> List[UInt32]:
    """SPIR-V 1.5 compute shader on 10-binding `gs3d_pipe_layout`: writes per-splat 16x16 screen-tile
    touch count `(max_tx - min_tx + 1) * (max_ty - min_ty + 1)` into `BIND_3DGS_META[counts_off + gid]`,
    and initializes indirect key sizing dispatch args in `b_meta[1..4]`.
    Bindings: `BIND_3DGS_PROJ (2)`, `BIND_3DGS_META (7)`.
    Push[0]=max_vis_n, Push[1]=counts_off."""
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=256, group_height=1, push_words=AAA_PUSH_WORDS)
    var b_proj = dsl.buffer(BIND_3DGS_PROJ)
    var b_meta = dsl.buffer(BIND_3DGS_META)
    var gid = dsl.global_id_x()
    var vis_n = b_meta.load_u32(dsl.u32(0))
    var max_n = dsl.push_u32(0)
    var counts_off = dsl.push_u32(1)
    dsl.return_if(gid.ge(max_n))
    dsl.if_then(gid.eq(UInt32(0)))
    b_meta.store_u32(dsl.u32(UInt32(GS3D_META_EXPANDED_KEYS_WORD)), dsl.u32(0))
    b_meta.store_u32(dsl.u32(UInt32(GS3D_META_INDIRECT_DISPATCH_WORD)), dsl.u32(1))
    b_meta.store_u32(dsl.u32(UInt32(GS3D_META_INDIRECT_DISPATCH_WORD + 1)), dsl.u32(1))
    b_meta.store_u32(dsl.u32(UInt32(GS3D_META_INDIRECT_DISPATCH_WORD + 2)), dsl.u32(1))
    dsl.end_if()
    var cnt = dsl.var_u32(dsl.u32(0))
    dsl.if_then(gid.lt(vis_n))
    var pb = gid * UInt32(GS3D_PROJ_WORDS)
    var min_tx = b_proj.load_u32(pb + UInt32(10))
    var min_ty = b_proj.load_u32(pb + UInt32(11))
    var max_tx = b_proj.load_u32(pb + UInt32(12))
    var max_ty = b_proj.load_u32(pb + UInt32(13))
    dsl.if_then(max_tx.ge(min_tx) & max_ty.ge(min_ty))
    cnt.set((max_tx - min_tx + UInt32(1)) * (max_ty - min_ty + UInt32(1)))
    dsl.end_if()
    dsl.end_if()
    b_meta.store_u32(counts_off + gid, cnt.get())
    return dsl.finish()


def gs3d_tile_count_and_expand_shader() -> List[UInt32]:
    """SPIR-V 1.5 compute shader on 10-binding `gs3d_pipe_layout`: emits per-splat `(tile_id, front_to_back_depth16)`
    keys using Blelloch-scanned `BIND_3DGS_META[offsets_off + gid]` so `100K+` splats scatter in `O(1)` per tile touch,
    and writes exact indirect key sizing (`total_keys` + `VkDispatchIndirectCommand`) into `b_meta[1..4]`.
    Bindings (`GS3D_STORAGE_COUNT = 10` parity):
      `BIND_3DGS_PROJ (2)`   = proj (`GS3D_PROJ_WORDS` per visible splat; `[9]=z_view, [10..13]=min_tx..max_ty`)
      `BIND_3DGS_KEYS_A (3)` = keys_out (`u32[]` packed `(tile_id << 16) | depth16`)
      `BIND_3DGS_VALS_A (4)` = vals_out (`u32[]` visible splat index)
      `BIND_3DGS_META (7)`   = `[0]=vis_n`, `[1]=expanded_keys`, `[2..4]=dispatch_indirect`, `[offsets_off + gid]=exclusive prefix sum`
    Push[0]=max_vis_n, Push[1]=tiles_x, Push[2]=max_expanded_keys, Push[3]=z_far_bits, Push[4]=offsets_off.
    """
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=256, group_height=1, push_words=AAA_PUSH_WORDS, ir_only=False)
    var b_proj = dsl.buffer(BIND_3DGS_PROJ)
    var b_keys = dsl.buffer(BIND_3DGS_KEYS_A)
    var b_vals = dsl.buffer(BIND_3DGS_VALS_A)
    var b_meta = dsl.buffer(BIND_3DGS_META)

    var gid = dsl.global_id_x()
    var vis_n = b_meta.load_u32(dsl.u32(0))
    var max_vis_n = dsl.push_u32(0)
    var eff_vis = select_u(vis_n.lt(max_vis_n), vis_n, max_vis_n)
    var tiles_x = dsl.push_u32(1)
    var max_keys = dsl.push_u32(2)
    var z_far = max_f(dsl.push_f32(3), Float32(1.0))
    var offsets_off = dsl.push_u32(4)
    dsl.return_if(gid.ge(eff_vis))

    # All workgroups see the completed prefix scan. On overflow preserve the
    # global depth keys from projection and leave the tile ranges empty.
    var last = eff_vis - UInt32(1)
    var counts_off = dsl.push_u32(5)
    var total = b_meta.load_u32(offsets_off + last) + b_meta.load_u32(counts_off + last)
    var overflow = max_keys.lt(total)
    dsl.if_then(overflow & gid.eq(UInt32(0)))
    var groups = (eff_vis + UInt32(GS3D_RADIX_BLOCK - 1)) >> UInt32(7)
    b_meta.store_u32(dsl.u32(UInt32(GS3D_GLOBAL_SORT_DISPATCH)), groups)
    b_meta.store_u32(dsl.u32(UInt32(GS3D_GLOBAL_SORT_DISPATCH + 1)), dsl.u32(1))
    b_meta.store_u32(dsl.u32(UInt32(GS3D_GLOBAL_SORT_DISPATCH + 2)), dsl.u32(1))
    for i in range(3):
        b_meta.store_u32(dsl.u32(UInt32(GS3D_GLOBAL_SCAN_DISPATCH + i)), dsl.u32(1))
    b_meta.store_u32(dsl.u32(UInt32(GS3D_GLOBAL_RASTER_DISPATCH)), tiles_x)
    b_meta.store_u32(dsl.u32(UInt32(GS3D_GLOBAL_RASTER_DISPATCH + 1)), dsl.push_u32(6))
    b_meta.store_u32(dsl.u32(UInt32(GS3D_GLOBAL_RASTER_DISPATCH + 2)), dsl.u32(1))
    dsl.end_if()
    dsl.return_if(overflow)

    var pb = gid * UInt32(GS3D_PROJ_WORDS)
    var z_view = b_proj.load_f32(pb + UInt32(9))
    var min_tx = b_proj.load_u32(pb + UInt32(10))
    var min_ty = b_proj.load_u32(pb + UInt32(11))
    var max_tx = b_proj.load_u32(pb + UInt32(12))
    var max_ty = b_proj.load_u32(pb + UInt32(13))

    var z_norm = clamp_f(z_view / z_far, Float32(0.0), Float32(1.0))
    var d16_raw = GpuU32(dsl.mod_addr, dsl.raw_module()[].uint_from_float((z_norm * dsl.f32(65535.0)).id))
    var d16 = d16_raw & UInt32(0xFFFF)

    var cursor = dsl.var_u32(b_meta.load_u32(offsets_off + gid))
    var ty = dsl.var_u32(min_ty)
    dsl.begin_loop()
    var ty_c = ty.get()
    dsl.break_if(max_ty.lt(ty_c))
    var tx = dsl.var_u32(min_tx)
    dsl.begin_loop()
    var tx_c = tx.get()
    dsl.break_if(max_tx.lt(tx_c))
    var dst = cursor.get()
    dsl.if_then(dst.lt(max_keys))
    var tile_id = ty_c * tiles_x + tx_c
    var key = ((tile_id & UInt32(0xFFFF)) << UInt32(16)) | d16
    b_keys.store_u32(dst, key)
    b_vals.store_u32(dst, gid)
    dsl.end_if()
    cursor.set(dst + UInt32(1))
    tx.set(tx_c + UInt32(1))
    dsl.end_loop()
    ty.set(ty_c + UInt32(1))
    dsl.end_loop()

    # Final visible splat records exact indirect key count + dispatch group count `(total_keys + 255) / 256`
    dsl.if_then((gid + UInt32(1)).eq(eff_vis))
    var end_c = cursor.get()
    var clamped_tot = select_u(end_c.lt(max_keys), end_c, max_keys)
    b_meta.store_u32(dsl.u32(UInt32(GS3D_META_EXPANDED_KEYS_WORD)), clamped_tot)
    var disp_x = select_u(
        clamped_tot.ne(UInt32(0)),
        (clamped_tot + UInt32(255)) >> UInt32(8),
        dsl.u32(1),
    )
    b_meta.store_u32(dsl.u32(UInt32(GS3D_META_INDIRECT_DISPATCH_WORD)), disp_x)
    b_meta.store_u32(dsl.u32(UInt32(GS3D_META_INDIRECT_DISPATCH_WORD + 1)), dsl.u32(1))
    b_meta.store_u32(dsl.u32(UInt32(GS3D_META_INDIRECT_DISPATCH_WORD + 2)), dsl.u32(1))
    dsl.end_if()
    return dsl.finish()


def gs3d_tile_binned_raster_shader() -> List[UInt32]:
    """Flint v7 tile-binned 16x16 3DGS compute rasterizer (`O(tile_splats)` per tile, NOT `O(vis_n)`!)
    with full 10-binding `gs3d_pipe_layout` parity (`BIND_3DGS_*`) and `b_hdr[+3]` depth writeback.
    Streams ONLY the splats in `BIND_3DGS_META[ranges_off + tile_id * 2 .. +1]` front-to-back with early
    transmittance termination (`T < 0.004`), depth-interleaved against the opaque scene Z.
    Bindings (`GS3D_STORAGE_COUNT = 10` parity):
      `BIND_3DGS_PROJ (2)`, `BIND_3DGS_VALS_A (4)`, `BIND_3DGS_META (7)`, `BIND_3DGS_HDR_OUT (9)`.
    Push[0] = width, Push[1] = height, Push[2] = tiles_x, Push[3] = ranges_off.
    """
    var dsl = ShaderDsl(MODEL_GL_COMPUTE, group_width=GS3D_TILE_SIZE, group_height=GS3D_TILE_SIZE, push_words=AAA_PUSH_WORDS)
    var b_proj = dsl.buffer(BIND_3DGS_PROJ)
    var b_vals = dsl.buffer(BIND_3DGS_VALS_A)
    var b_ranges = dsl.buffer(BIND_3DGS_META)
    var b_hdr = dsl.buffer(BIND_3DGS_HDR_OUT)

    var px = dsl.global_id_x()
    var py = dsl.global_id_y()
    var w = dsl.push_u32(0)
    var h = dsl.push_u32(1)
    var tiles_x = dsl.push_u32(2)
    var ranges_off = dsl.push_u32(3)
    var active = px.lt(w) & py.lt(h)
    dsl.return_if(~active)

    var tx = px >> UInt32(4)
    var ty = py >> UInt32(4)
    var tile_id = ty * tiles_x + tx
    var r_start = b_ranges.load_u32(ranges_off + tile_id * UInt32(2))
    var r_end = b_ranges.load_u32(ranges_off + tile_id * UInt32(2) + UInt32(1))
    dsl.return_if(r_start.ge(r_end))

    var pix = py * w + px
    var hdr_base = pix * UInt32(8)
    var bg_r = b_hdr.load_f32(hdr_base + UInt32(0))
    var bg_g = b_hdr.load_f32(hdr_base + UInt32(1))
    var bg_b = b_hdr.load_f32(hdr_base + UInt32(2))
    var z_scene = b_hdr.load_f32(hdr_base + UInt32(3))
    var has_z = z_scene.gt(Float32(0.0)) & z_scene.lt(Float32(1e15))

    var px_c = px.to_f32() + dsl.f32(0.5)
    var py_c = py.to_f32() + dsl.f32(0.5)
    var acc_r = dsl.var_f32(dsl.f32(0.0))
    var acc_g = dsl.var_f32(dsl.f32(0.0))
    var acc_b = dsl.var_f32(dsl.f32(0.0))
    var z_acc = dsl.var_f32(dsl.f32(0.0))
    var w_acc = dsl.var_f32(dsl.f32(0.0))
    var T = dsl.var_f32(dsl.f32(1.0))

    var idx = dsl.var_u32(r_start)
    dsl.begin_loop()
    var cur = idx.get()
    dsl.break_if(cur.ge(r_end))
    var t_val = T.get()
    # Front-to-back early ray termination when transmittance drops below 0.004!
    dsl.break_if(t_val.lt(Float32(TILE_SORT_EARLY_OUT_T)))

    var splat_idx = b_vals.load_u32(cur)
    var pb = splat_idx * UInt32(GS3D_PROJ_WORDS)
    var z_splat = b_proj.load_f32(pb + UInt32(9))
    var occluded = has_z & z_splat.ge(z_scene)
    dsl.if_then(~occluded)
    var mx = b_proj.load_f32(pb + UInt32(0))
    var my = b_proj.load_f32(pb + UInt32(1))
    var cxx = b_proj.load_f32(pb + UInt32(2))
    var cxy = b_proj.load_f32(pb + UInt32(3))
    var cyy = b_proj.load_f32(pb + UInt32(4))
    var dx = px_c - mx
    var dy = py_c - my
    var power = dsl.f32(-0.5) * (cxx * dx * dx + dsl.f32(2.0) * cxy * dx * dy + cyy * dy * dy)
    dsl.if_then(power.le(Float32(0.0)) & power.gt(Float32(-4.5)))
    var op = b_proj.load_f32(pb + UInt32(8))
    var alpha = min_f(op * exp2_f(power * dsl.f32(1.44269504)), Float32(0.99))
    dsl.if_then(alpha.gt(Float32(0.0039)))
    var sr = b_proj.load_f32(pb + UInt32(5))
    var sg = b_proj.load_f32(pb + UInt32(6))
    var sb = b_proj.load_f32(pb + UInt32(7))
    var wt = t_val * alpha
    acc_r.set(acc_r.get() + wt * sr)
    acc_g.set(acc_g.get() + wt * sg)
    acc_b.set(acc_b.get() + wt * sb)
    z_acc.set(z_acc.get() + wt * z_splat)
    w_acc.set(w_acc.get() + wt)
    T.set(t_val * (dsl.f32(1.0) - alpha))
    dsl.end_if()
    dsl.end_if()
    dsl.end_if()
    idx.set(cur + UInt32(1))
    dsl.end_loop()

    var t_final = T.get()
    b_hdr.store_f32(hdr_base + UInt32(0), acc_r.get() + t_final * bg_r)
    b_hdr.store_f32(hdr_base + UInt32(1), acc_g.get() + t_final * bg_g)
    b_hdr.store_f32(hdr_base + UInt32(2), acc_b.get() + t_final * bg_b)
    var eff_w = w_acc.get()
    dsl.if_then(eff_w.gt(Float32(0.05)))
    var z_gs = z_acc.get() / eff_w
    b_hdr.store_f32(hdr_base + UInt32(3), select_f(has_z, min_f(z_scene, z_gs), z_gs))
    dsl.end_if()
    return dsl.finish()


@fieldwise_init
struct Gs3dTileBinResult(Copyable, Movable):
    """Summary of CPU/GPU tile-binned 3DGS sort & early-out verification."""
    var splat_count: Int
    var expanded_key_count: Int
    var non_empty_tiles: Int
    var max_splats_in_tile: Int
    var sorted_monotonic: Bool
    var early_out_steps: Int


def gs3d_tile_bin_and_sort_cpu(
    tile_ids: List[UInt32],
    depths: List[Float32],
    num_tiles: Int,
    z_far: Float32 = 100.0,
) -> Gs3dTileBinResult:
    """Bins and front-to-back sorts `N` splat tile-touches (100K+ scale) via `tile_binned_radix_sort_cpu`,
    verifying monotonic `(tile_id, depth16)` ordering and front-to-back `T < 0.004` early termination."""
    var n = min(len(tile_ids), len(depths))
    var keys = List[UInt32](capacity=n)
    var vals = List[UInt32](capacity=n)
    for i in range(n):
        var d16 = quantize_depth_u16(depths[i], Float32(0.05), z_far, front_to_back=True)
        keys.append(pack_tile_depth_key(tile_ids[i], d16))
        vals.append(UInt32(i))

    var sorted = tile_binned_radix_sort_cpu(keys, vals, num_tiles)
    ref sk = sorted[0]
    ref starts = sorted[2]
    ref ends = sorted[3]

    var monotonic = True
    for i in range(1, len(sk)):
        if sk[i] < sk[i - 1]:
            monotonic = False
            break

    var non_empty = 0
    var max_in_tile = 0
    for t in range(len(starts)):
        var cnt = Int(ends[t]) - Int(starts[t])
        if cnt > 0:
            non_empty += 1
            if cnt > max_in_tile:
                max_in_tile = cnt

    # Verify early-out step count for opaque front-to-back stack (alpha=0.5 per splat -> 8 splats hits T<0.004)
    var T = Float32(1.0)
    var steps = 0
    for _ in range(max_in_tile):
        if T < TILE_SORT_EARLY_OUT_T:
            break
        T *= Float32(0.5)
        steps += 1

    return Gs3dTileBinResult(n, len(sk), non_empty, max_in_tile, monotonic, steps)
