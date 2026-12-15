"""3D-Hilbert Spatial Packer & Static Byte-Range `.flvm` Virtual-Mesh Container (`flint.assets.virtual_mesh_pack`).

100% Pure Mojo 1.2:
  - Exact Skilling (2004) 3D Hilbert curve encoder (`hilbert3d_encode`) ordering
    DAG clusters for maximum HTTP/2 `206 Partial Content` spatial coalescing.
  - Cluster-local 14-bit quantized positions (`6 B/vert`) + Cigolle octahedral
    `snorm8x2` normals (`2 B/vert`) + compact local indices (`3 B/tri`).
  - 4 KB-aligned `.flvm` container (`pack_flvm`, `parse_flvm_toc`,
    `decode_flvm_cluster_range`) streamable directly from plain static storage.
"""
from std.collections import List
from std.ffi import external_call
from std.math import abs, floor, max, min, sqrt
from std.memory import bitcast
from flint.assets.meshlet import (
    FLVM_PAGE_HEADER_WORDS,
    PACKED_VERTEX_BYTES,
    PackedMeshletBuffer,
    clusterize_triangles,
    pack_clusterized_meshlets,
    weld_positions,
)
from flint.assets.model import NativeMesh
from flint.assets.virtual_mesh_dag import VirtualCluster, VirtualMeshDag
from flint.core.lz4 import lz4_pack, lz4_unpack
from flint.core.math import Vec3
from flint.platform.os import EINTR, close_fd, last_errno, open_read


comptime FLVM_MAGIC: String = "FLVM"
comptime FLVM_VERSION: UInt32 = 3
comptime FLVM_PAGE_BYTES: Int = 4096
comptime _QUANT14_MAX: Float32 = 16383.0
comptime _FLVM_FLAG_HAS_UV: UInt8 = 0x01
comptime _FLMP_CLUSTER_HDR_BYTES: Int = 36


# ---------------------------------------------------------------------------
# 1. Exact 3D Hilbert Space-Filling Curve (Skilling 2004, bits=10 -> 30-bit key)
# ---------------------------------------------------------------------------


def hilbert3d_encode(x_in: Int, y_in: Int, z_in: Int, bits: Int = 10) -> UInt64:
    """Maps 3D integer coordinates `[0, 2^bits - 1]^3` to a 3D Hilbert curve index."""
    var b = max(1, min(16, bits))
    var mask = (UInt32(1) << UInt32(b)) - UInt32(1)
    var x0 = UInt32(max(0, x_in)) & mask
    var x1 = UInt32(max(0, y_in)) & mask
    var x2 = UInt32(max(0, z_in)) & mask
    var M = UInt32(1) << UInt32(b - 1)
    var Q = M
    while Q > 1:
        var P = Q - 1
        # i = 0
        if (x0 & Q) != 0:
            x0 ^= P
        # i = 1
        if (x1 & Q) != 0:
            x0 ^= P
        else:
            var t1 = (x0 ^ x1) & P
            x0 ^= t1
            x1 ^= t1
        # i = 2
        if (x2 & Q) != 0:
            x0 ^= P
        else:
            var t2 = (x0 ^ x2) & P
            x0 ^= t2
            x2 ^= t2
        Q >>= 1
    x1 ^= x0
    x2 ^= x1
    var t: UInt32 = 0
    Q = M
    while Q > 1:
        if (x2 & Q) != 0:
            t ^= Q - 1
        Q >>= 1
    x0 ^= t
    x1 ^= t
    x2 ^= t

    # Interleave transpose bits into linear 3*b-bit Hilbert index
    var idx = UInt64(0)
    for k in range(b - 1, -1, -1):
        var bit0 = UInt64((x0 >> UInt32(k)) & UInt32(1))
        var bit1 = UInt64((x1 >> UInt32(k)) & UInt32(1))
        var bit2 = UInt64((x2 >> UInt32(k)) & UInt32(1))
        idx = (idx << 3) | (bit0 << 2) | (bit1 << 1) | bit2
    return idx


# ---------------------------------------------------------------------------
# 2. Octahedral `snorm8x2` Normals & Cluster-Local 14-Bit Quantization
# ---------------------------------------------------------------------------


def encode_oct_snorm8(n_in: Vec3) -> Tuple[UInt8, UInt8]:
    """Encodes a unit 3D normal into 2 bytes via Cigolle octahedral mapping."""
    var l = sqrt(n_in.x * n_in.x + n_in.y * n_in.y + n_in.z * n_in.z)
    var n = Vec3(n_in.x / l, n_in.y / l, n_in.z / l) if l > Float32(1e-8) else Vec3(0.0, 1.0, 0.0)
    var l1 = abs(n.x) + abs(n.y) + abs(n.z)
    var ox = n.x / l1
    var oy = n.y / l1
    if n.z < Float32(0.0):
        var fx = (Float32(1.0) - abs(oy)) * (Float32(1.0) if ox >= Float32(0.0) else Float32(-1.0))
        var fy = (Float32(1.0) - abs(ox)) * (Float32(1.0) if oy >= Float32(0.0) else Float32(-1.0))
        ox = fx; oy = fy
    var qx = max(-127, min(127, Int(floor(ox * Float32(127.0) + Float32(0.5)))))
    var qy = max(-127, min(127, Int(floor(oy * Float32(127.0) + Float32(0.5)))))
    return (UInt8(qx & 0xFF), UInt8(qy & 0xFF))


def decode_oct_snorm8(bx: UInt8, by: UInt8) -> Vec3:
    var sx = Int(bx) - 256 if bx >= 128 else Int(bx)
    var sy = Int(by) - 256 if by >= 128 else Int(by)
    var ox = max(Float32(-1.0), min(Float32(1.0), Float32(sx) / Float32(127.0)))
    var oy = max(Float32(-1.0), min(Float32(1.0), Float32(sy) / Float32(127.0)))
    var oz = Float32(1.0) - abs(ox) - abs(oy)
    var x = ox
    var y = oy
    if oz < Float32(0.0):
        x = (Float32(1.0) - abs(oy)) * (Float32(1.0) if ox >= Float32(0.0) else Float32(-1.0))
        y = (Float32(1.0) - abs(ox)) * (Float32(1.0) if oy >= Float32(0.0) else Float32(-1.0))
    var l = sqrt(x * x + y * y + oz * oz)
    if l <= Float32(1e-8):
        return Vec3(0.0, 1.0, 0.0)
    return Vec3(x / l, y / l, oz / l)


def _put_u16(mut buf: List[UInt8], v: UInt16):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))


def _put_u32(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))
    buf.append(UInt8((v >> 16) & 0xFF))
    buf.append(UInt8((v >> 24) & 0xFF))


def _put_i32(mut buf: List[UInt8], v: Int):
    _put_u32(buf, UInt32(v))


def _put_u64(mut buf: List[UInt8], v: UInt64):
    _put_u32(buf, UInt32(v & 0xFFFFFFFF))
    _put_u32(buf, UInt32((v >> 32) & 0xFFFFFFFF))


def _put_f32(mut buf: List[UInt8], v: Float32):
    _put_u32(buf, bitcast[DType.uint32](v))


def _get_u16(buf: List[UInt8], off: Int) -> UInt16:
    return UInt16(buf[off]) | (UInt16(buf[off + 1]) << 8)


def _get_u32(buf: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(buf[off])
        | (UInt32(buf[off + 1]) << 8)
        | (UInt32(buf[off + 2]) << 16)
        | (UInt32(buf[off + 3]) << 24)
    )


def _get_i32(buf: List[UInt8], off: Int) -> Int:
    var u = _get_u32(buf, off)
    var s = bitcast[DType.int32](u)
    return Int(s)


def _get_u64(buf: List[UInt8], off: Int) -> UInt64:
    return UInt64(_get_u32(buf, off)) | (UInt64(_get_u32(buf, off + 4)) << 32)


def _get_f32(buf: List[UInt8], off: Int) -> Float32:
    return bitcast[DType.float32](_get_u32(buf, off))


def quantize_cluster_payload(c: VirtualCluster) -> List[UInt8]:
    """Packs a cluster into 14-bit quantized positions, octahedral snorm8x2 normals, compact indices, and optional Float32 UVs."""
    var nv = c.vertex_count()
    var nt = c.triangle_count()
    var wide_idx = nv > 255
    var has_uv = len(c.texcoords) >= nv * 2 and nv > 0
    var buf = List[UInt8](capacity=8 + nv * 8 + nt * (6 if wide_idx else 3) + (nv * 8 if has_uv else 0))
    _put_u16(buf, UInt16(nv))
    _put_u16(buf, UInt16(nt))
    buf.append(UInt8(1 if wide_idx else 0))
    buf.append(_FLVM_FLAG_HAS_UV if has_uv else UInt8(0))

    var span = c.bounds_max - c.bounds_min
    var inv_x = _QUANT14_MAX / max(Float32(1e-6), span.x)
    var inv_y = _QUANT14_MAX / max(Float32(1e-6), span.y)
    var inv_z = _QUANT14_MAX / max(Float32(1e-6), span.z)

    for vi in range(nv):
        var b = vi * 3
        var qx = UInt16(max(0, min(16383, Int(floor((c.positions[b] - c.bounds_min.x) * inv_x + Float32(0.5))))))
        var qy = UInt16(max(0, min(16383, Int(floor((c.positions[b + 1] - c.bounds_min.y) * inv_y + Float32(0.5))))))
        var qz = UInt16(max(0, min(16383, Int(floor((c.positions[b + 2] - c.bounds_min.z) * inv_z + Float32(0.5))))))
        _put_u16(buf, qx); _put_u16(buf, qy); _put_u16(buf, qz)
        var oct = encode_oct_snorm8(Vec3(c.normals[b], c.normals[b + 1], c.normals[b + 2]))
        buf.append(oct[0]); buf.append(oct[1])

    for k in range(nt * 3):
        var idx = c.indices[k]
        if wide_idx:
            _put_u16(buf, UInt16(idx))
        else:
            buf.append(UInt8(idx & 0xFF))

    if has_uv:
        for vi in range(nv):
            _put_f32(buf, c.texcoords[vi * 2])
            _put_f32(buf, c.texcoords[vi * 2 + 1])
    return buf^


def _pack_f16_le_flmp(v: Float32) -> Tuple[UInt8, UInt8]:
    var h = Float16(v)
    var bits = bitcast[DType.uint16, 1](SIMD[DType.float16, 1](h))[0]
    return (UInt8(bits & UInt16(0xFF)), UInt8((bits >> UInt16(8)) & UInt16(0xFF)))


def _unpack_f16_le_flmp(lo: UInt8, hi: UInt8) -> Float32:
    var bits = UInt16(lo) | (UInt16(hi) << UInt16(8))
    var h = bitcast[DType.float16, 1](SIMD[DType.uint16, 1](bits))[0]
    return Float32(h)


def pack_cluster_flmp_payload(c: VirtualCluster) -> List[UInt8]:
    """Cooks a `VirtualCluster` (`<=255v/255t`) offline into an LZ4-compressed GPU-ready `FLMP`
    page-words payload (`FLVM_PAGE_HEADER_WORDS` + `3 B/tri` micro-indices + `12 B/vert` quantized
    vertices + normal cone), eliminating runtime pack+unpack churn during streaming (#003/#065)."""
    var nv = c.vertex_count()
    var nt = c.triangle_count()
    if nv <= 0 or nt <= 0 or nv > 255 or nt > 255:
        return quantize_cluster_payload(c)
    var has_n = len(c.normals) >= nv * 3
    var has_uv = len(c.texcoords) >= nv * 2

    var aabb_min = Vec3(1.0e30, 1.0e30, 1.0e30)
    var aabb_max = Vec3(-1.0e30, -1.0e30, -1.0e30)
    for vi in range(nv):
        var b = vi * 3
        var px = c.positions[b]
        var py = c.positions[b + 1]
        var pz = c.positions[b + 2]
        aabb_min = Vec3(min(aabb_min.x, px), min(aabb_min.y, py), min(aabb_min.z, pz))
        aabb_max = Vec3(max(aabb_max.x, px), max(aabb_max.y, py), max(aabb_max.z, pz))
    var ext = aabb_max - aabb_min
    var inv_x = Float32(65535.0) / max(Float32(1.0e-6), ext.x)
    var inv_y = Float32(65535.0) / max(Float32(1.0e-6), ext.y)
    var inv_z = Float32(65535.0) / max(Float32(1.0e-6), ext.z)

    var nb_i = nt * 3
    var mi_words = (nb_i + 3) // 4
    var nb_v = nv * PACKED_VERTEX_BYTES
    var vtx_words = (nb_v + 3) // 4
    var mi_byte_off = FLVM_PAGE_HEADER_WORDS * 4
    var vtx_word_off = FLVM_PAGE_HEADER_WORDS + mi_words
    var total_words = FLVM_PAGE_HEADER_WORDS + mi_words + vtx_words

    # Build exact GPU page bytes (8-word header + micro-indices + 12 B/vert quantized vertices)
    var raw = List[UInt8](capacity=total_words * 4)
    _put_f32(raw, aabb_min.x)
    _put_f32(raw, aabb_min.y)
    _put_f32(raw, aabb_min.z)
    _put_f32(raw, ext.x)
    _put_f32(raw, ext.y)
    _put_f32(raw, ext.z)
    _put_u32(raw, UInt32(vtx_word_off))
    _put_u32(raw, UInt32(mi_byte_off))
    for k in range(nb_i):
        raw.append(UInt8(c.indices[k] & 0xFF))
    while len(raw) < vtx_word_off * 4:
        raw.append(UInt8(0))
    for vi in range(nv):
        var b = vi * 3
        var qx = UInt16(max(0, min(65535, Int(floor((c.positions[b] - aabb_min.x) * inv_x + Float32(0.5))))))
        var qy = UInt16(max(0, min(65535, Int(floor((c.positions[b + 1] - aabb_min.y) * inv_y + Float32(0.5))))))
        var qz = UInt16(max(0, min(65535, Int(floor((c.positions[b + 2] - aabb_min.z) * inv_z + Float32(0.5))))))
        _put_u16(raw, qx); _put_u16(raw, qy); _put_u16(raw, qz)
        var nrm = Vec3(c.normals[b], c.normals[b + 1], c.normals[b + 2]) if has_n else Vec3(0.0, 1.0, 0.0)
        var oct = encode_oct_snorm8(nrm)
        raw.append(oct[0]); raw.append(oct[1])
        var u = c.texcoords[vi * 2] if has_uv else Float32(0.0)
        var v = c.texcoords[vi * 2 + 1] if has_uv else Float32(0.0)
        var hu = _pack_f16_le_flmp(u)
        var hv = _pack_f16_le_flmp(v)
        raw.append(hu[0]); raw.append(hu[1])
        raw.append(hv[0]); raw.append(hv[1])
    while len(raw) < total_words * 4:
        raw.append(UInt8(0))

    # Compute cluster normal cone (axis, sin(half_angle)) for GPU cone culling (#003/#065)
    var tri_normals = List[Vec3](capacity=nt)
    var n_sum = Vec3(0.0, 0.0, 0.0)
    for ti in range(nt):
        var i0 = c.indices[ti * 3]
        var i1 = c.indices[ti * 3 + 1]
        var i2 = c.indices[ti * 3 + 2]
        var p0 = Vec3(c.positions[i0 * 3], c.positions[i0 * 3 + 1], c.positions[i0 * 3 + 2])
        var p1 = Vec3(c.positions[i1 * 3], c.positions[i1 * 3 + 1], c.positions[i1 * 3 + 2])
        var p2 = Vec3(c.positions[i2 * 3], c.positions[i2 * 3 + 1], c.positions[i2 * 3 + 2])
        var cr = (p1 - p0).cross(p2 - p0)
        var tn = cr.normalized() if cr.length_squared() > Float32(1.0e-12) else Vec3(0.0, 1.0, 0.0)
        tri_normals.append(tn)
        n_sum = n_sum + tn
    var cone_axis = Vec3(0.0, 1.0, 0.0)
    var cone_sin = Float32(2.0)
    if n_sum.length_squared() > Float32(1.0e-6):
        cone_axis = n_sum.normalized()
        var mindp = Float32(1.0)
        for ti in range(nt):
            mindp = min(mindp, cone_axis.dot(tri_normals[ti]))
        cone_sin = (
            sqrt(max(Float32(0.0), Float32(1.0) - mindp * mindp))
            if mindp > Float32(0.0)
            else Float32(2.0)
        )

    var comp = lz4_pack(raw)
    var out = List[UInt8](capacity=_FLMP_CLUSTER_HDR_BYTES + len(comp))
    out.append(UInt8(70)); out.append(UInt8(76)); out.append(UInt8(77)); out.append(UInt8(80))  # "FLMP"
    _put_u16(out, UInt16(nv))
    _put_u16(out, UInt16(nt))
    out.append(_FLVM_FLAG_HAS_UV if has_uv else UInt8(0))
    out.append(UInt8(0))
    _put_u16(out, UInt16(0))
    _put_u32(out, UInt32(total_words))
    _put_u32(out, UInt32(len(comp)))
    _put_f32(out, cone_axis.x)
    _put_f32(out, cone_axis.y)
    _put_f32(out, cone_axis.z)
    _put_f32(out, cone_sin)
    for bi in range(len(comp)):
        out.append(comp[bi])
    return out^


# ---------------------------------------------------------------------------
# 3. 4 KB-Aligned Static Byte-Range `.flvm` Container
# ---------------------------------------------------------------------------


@fieldwise_init
struct FlvmClusterTocEntry(Copyable, ImplicitlyCopyable, Movable):
    var cluster_id: Int
    var hilbert_key: UInt64
    var lod_level: Int
    var group_id: Int
    var parent_group_id: Int
    var byte_offset: Int
    var byte_length: Int
    var page_count: Int
    var vert_count: Int
    var tri_count: Int
    var bounds_center: Vec3
    var bounds_radius: Float32
    var self_error: Float32
    var parent_error: Float32
    var parent_center: Vec3
    var parent_radius: Float32
    var aabb_min: Vec3
    var aabb_max: Vec3
    var material_id: Int


struct FlvmArchiveToc(Copyable, Movable):
    var version: UInt32
    var page_size: Int
    var max_lod: Int
    var total_lod0_tris: Int
    var payload_offset: Int
    var total_bytes: Int
    var bounds_min: Vec3
    var bounds_max: Vec3
    var entries: List[FlvmClusterTocEntry]
    var id_to_toc_idx: List[Int]

    def __init__(out self):
        self.version = FLVM_VERSION
        self.page_size = FLVM_PAGE_BYTES
        self.max_lod = 0
        self.total_lod0_tris = 0
        self.payload_offset = 0
        self.total_bytes = 0
        self.bounds_min = Vec3()
        self.bounds_max = Vec3()
        self.entries = List[FlvmClusterTocEntry]()
        self.id_to_toc_idx = List[Int]()


# Fixed TOC entry wire size: 112 bytes
comptime _FLVM_HEADER_BYTES: Int = 56
comptime _FLVM_TOC_ENTRY_BYTES: Int = 112


def pack_flvm(dag: VirtualMeshDag) -> List[UInt8]:
    """Packs a `VirtualMeshDag` into a 3D-Hilbert-ordered, 4 KB-aligned `.flvm` byte-range archive."""
    var nc = len(dag.clusters)
    var g_span = dag.bounds_max - dag.bounds_min
    var inv_x = Float32(1023.0) / max(Float32(1e-6), g_span.x)
    var inv_y = Float32(1023.0) / max(Float32(1e-6), g_span.y)
    var inv_z = Float32(1023.0) / max(Float32(1e-6), g_span.z)

    # Sort clusters by (lod_level DESC so roots sit together at front, then 3D Hilbert key ASC)
    var order = List[Int](capacity=nc)
    var hkeys = List[UInt64](capacity=nc)
    var sort_keys = List[UInt64](capacity=nc)
    for i in range(nc):
        ref c = dag.clusters[i]
        var qx = Int(max(Float32(0.0), min(Float32(1023.0), (c.bounds_center.x - dag.bounds_min.x) * inv_x)))
        var qy = Int(max(Float32(0.0), min(Float32(1023.0), (c.bounds_center.y - dag.bounds_min.y) * inv_y)))
        var qz = Int(max(Float32(0.0), min(Float32(1023.0), (c.bounds_center.z - dag.bounds_min.z) * inv_z)))
        var hk = hilbert3d_encode(qx, qy, qz, 10)
        order.append(i)
        hkeys.append(hk)
        var lod_rev = UInt64(max(0, 15 - c.lod_level))
        sort_keys.append((lod_rev << 32) | hk)

    var gap = nc // 2
    while gap > 0:
        for i in range(gap, nc):
            var oi = order[i]; var hi = hkeys[i]; var si = sort_keys[i]
            var j = i
            while j >= gap and sort_keys[j - gap] > si:
                order[j] = order[j - gap]; hkeys[j] = hkeys[j - gap]; sort_keys[j] = sort_keys[j - gap]
                j -= gap
            order[j] = oi; hkeys[j] = hi; sort_keys[j] = si
        gap //= 2

    # Cook GPU-ready `FLMP` page-words payloads offline in Hilbert order (#003/#065)
    var payloads = List[List[UInt8]](capacity=nc)
    var toc_bytes = _FLVM_HEADER_BYTES + nc * _FLVM_TOC_ENTRY_BYTES
    var payload_start = ((toc_bytes + FLVM_PAGE_BYTES - 1) // FLVM_PAGE_BYTES) * FLVM_PAGE_BYTES
    var cur_off = payload_start
    var offsets = List[Int](capacity=nc)
    for k in range(nc):
        var p = pack_cluster_flmp_payload(dag.clusters[order[k]])
        offsets.append(cur_off)
        cur_off += len(p)
        payloads.append(p^)
    var total_bytes = ((cur_off + FLVM_PAGE_BYTES - 1) // FLVM_PAGE_BYTES) * FLVM_PAGE_BYTES

    var out = List[UInt8](capacity=total_bytes)
    # Header (56 bytes)
    out.append(UInt8(70)); out.append(UInt8(76)); out.append(UInt8(86)); out.append(UInt8(77))  # "FLVM"
    _put_u32(out, FLVM_VERSION)
    _put_u32(out, UInt32(FLVM_PAGE_BYTES))
    _put_u32(out, UInt32(nc))
    _put_u32(out, UInt32(dag.max_lod))
    _put_u32(out, UInt32(dag.total_lod0_tris))
    _put_u32(out, UInt32(payload_start))
    _put_u32(out, UInt32(total_bytes))
    _put_f32(out, dag.bounds_min.x); _put_f32(out, dag.bounds_min.y); _put_f32(out, dag.bounds_min.z)
    _put_f32(out, dag.bounds_max.x); _put_f32(out, dag.bounds_max.y); _put_f32(out, dag.bounds_max.z)

    # TOC entries (112 bytes each)
    for k in range(nc):
        ref c = dag.clusters[order[k]]
        var plen = len(payloads[k])
        var pages = max(1, (plen + FLVM_PAGE_BYTES - 1) // FLVM_PAGE_BYTES)
        _put_i32(out, c.id)
        _put_u64(out, hkeys[k])
        _put_i32(out, c.lod_level)
        _put_i32(out, c.group_id)
        _put_i32(out, c.parent_group_id)
        _put_i32(out, offsets[k])
        _put_i32(out, plen)
        _put_i32(out, pages)
        _put_i32(out, c.vertex_count())
        _put_i32(out, c.triangle_count())
        _put_f32(out, c.bounds_center.x); _put_f32(out, c.bounds_center.y); _put_f32(out, c.bounds_center.z)
        _put_f32(out, c.bounds_radius)
        _put_f32(out, c.self_error)
        _put_f32(out, c.parent_error)
        _put_f32(out, c.parent_bounds_center.x); _put_f32(out, c.parent_bounds_center.y); _put_f32(out, c.parent_bounds_center.z)
        _put_f32(out, c.parent_bounds_radius)
        _put_f32(out, c.bounds_min.x); _put_f32(out, c.bounds_min.y); _put_f32(out, c.bounds_min.z)
        _put_f32(out, c.bounds_max.x); _put_f32(out, c.bounds_max.y); _put_f32(out, c.bounds_max.z)
        _put_i32(out, c.material_id)  # 4-byte material_id -> 112-byte (16-byte aligned) TOC entry

    while len(out) < payload_start:
        out.append(UInt8(0))
    for k in range(nc):
        ref p = payloads[k]
        for bi in range(len(p)):
            out.append(p[bi])
    while len(out) < total_bytes:
        out.append(UInt8(0))
    return out^


def _parse_flvm_toc_checked(data: List[UInt8], archive_size: Int) -> Tuple[Bool, FlvmArchiveToc]:
    """Parses and bounds-checks `.flvm` header and cluster TOC against `archive_size`."""
    var toc = FlvmArchiveToc()
    if len(data) < _FLVM_HEADER_BYTES:
        return (False, toc^)
    if data[0] != 70 or data[1] != 76 or data[2] != 86 or data[3] != 77:
        return (False, toc^)
    toc.version = _get_u32(data, 4)
    if toc.version != 1 and toc.version != 2 and toc.version != 3:
        return (False, toc^)
    toc.page_size = Int(_get_u32(data, 8))
    var nc = Int(_get_u32(data, 12))
    if nc < 0 or nc > 4_000_000:
        return (False, toc^)
    toc.max_lod = Int(_get_u32(data, 16))
    if toc.max_lod < 0 or toc.max_lod > 64:
        return (False, toc^)
    toc.total_lod0_tris = Int(_get_u32(data, 20))
    toc.payload_offset = Int(_get_u32(data, 24))
    toc.total_bytes = Int(_get_u32(data, 28))
    toc.bounds_min = Vec3(_get_f32(data, 32), _get_f32(data, 36), _get_f32(data, 40))
    toc.bounds_max = Vec3(_get_f32(data, 44), _get_f32(data, 48), _get_f32(data, 52))
    var toc_size = _FLVM_HEADER_BYTES + nc * _FLVM_TOC_ENTRY_BYTES
    if len(data) < toc_size:
        return (False, toc^)
    if toc.total_bytes < toc_size or toc.total_bytes > archive_size:
        return (False, toc^)

    var max_allowed_id = min(4_000_000, max(nc * 16, 65536))
    var max_id = -1
    for k in range(nc):
        var o = _FLVM_HEADER_BYTES + k * _FLVM_TOC_ENTRY_BYTES
        var cid = _get_i32(data, o)
        var hilbert_key = _get_u64(data, o + 4)
        var lod_level = _get_i32(data, o + 12)
        var grp_id = _get_i32(data, o + 16)
        var pgrp_id = _get_i32(data, o + 20)
        var byte_off = _get_i32(data, o + 24)
        var byte_len = _get_i32(data, o + 28)
        if (
            cid < 0
            or cid > max_allowed_id
            or lod_level < 0
            or lod_level > 64
            or grp_id < -1
            or grp_id > max_allowed_id
            or pgrp_id < -1
            or pgrp_id > max_allowed_id
            or byte_off < 0
            or byte_len < 0
            or byte_off > toc.total_bytes
            or byte_len > toc.total_bytes - byte_off
        ):
            return (False, FlvmArchiveToc())
        if cid > max_id:
            max_id = cid
        var mat_id = _get_i32(data, o + 108) if toc.version >= 2 else 0
        var ent = FlvmClusterTocEntry(
            cid,
            hilbert_key,
            lod_level,
            grp_id,
            pgrp_id,
            byte_off,
            byte_len,
            _get_i32(data, o + 32),
            _get_i32(data, o + 36),
            _get_i32(data, o + 40),
            Vec3(_get_f32(data, o + 44), _get_f32(data, o + 48), _get_f32(data, o + 52)),
            _get_f32(data, o + 56),
            _get_f32(data, o + 60),
            _get_f32(data, o + 64),
            Vec3(_get_f32(data, o + 68), _get_f32(data, o + 72), _get_f32(data, o + 76)),
            _get_f32(data, o + 80),
            Vec3(_get_f32(data, o + 84), _get_f32(data, o + 88), _get_f32(data, o + 92)),
            Vec3(_get_f32(data, o + 96), _get_f32(data, o + 100), _get_f32(data, o + 104)),
            mat_id,
        )
        toc.entries.append(ent)

    if max_id > max_allowed_id:
        return (False, FlvmArchiveToc())
    toc.id_to_toc_idx = List[Int](length=max(0, max_id + 1), fill=-1)
    for k in range(nc):
        var cid = toc.entries[k].cluster_id
        if cid >= 0 and cid < len(toc.id_to_toc_idx):
            toc.id_to_toc_idx[cid] = k
    return (True, toc^)


def parse_flvm_toc(data: List[UInt8]) -> Tuple[Bool, FlvmArchiveToc]:
    """Parses the resident `.flvm` header and Hilbert-ordered cluster TOC (supports v1 and v2)."""
    return _parse_flvm_toc_checked(data, len(data))


def read_flvm_range(path: String, offset: Int, count: Int) -> List[UInt8]:
    """Reads `count` bytes from `offset` via `lseek`+`read` without loading the entire `.flvm` file."""
    if count <= 0 or offset < 0:
        return List[UInt8]()
    var fd = open_read(path)
    if fd < 0:
        return List[UInt8]()
    var fsize = Int(external_call["lseek", Int64](Int32(fd), Int64(0), Int32(2)))  # SEEK_END
    if fsize <= 0 or offset >= fsize or count > fsize - offset:
        close_fd(fd)
        return List[UInt8]()
    if external_call["lseek", Int64](Int32(fd), Int64(offset), Int32(0)) != Int64(offset):
        close_fd(fd)
        return List[UInt8]()
    var data = List[UInt8](capacity=count)
    data.resize(unsafe_uninit_length=count)
    var done = 0
    while done < count:
        var got = Int(
            external_call["read", Int64](
                Int32(fd), data.unsafe_ptr().unsafe_offset(done), Int64(count - done)
            )
        )
        if got < 0 and last_errno() == EINTR:
            continue
        if got <= 0:
            close_fd(fd)
            return List[UInt8]()
        done += got
    close_fd(fd)
    return data^


def parse_flvm_toc_from_file(flvm_path: String) -> Tuple[Bool, FlvmArchiveToc]:
    """Reads ONLY the `.flvm` header and TOC via range I/O without loading cluster payloads."""
    var fd = open_read(flvm_path)
    if fd < 0:
        return (False, FlvmArchiveToc())
    var fsize = Int(external_call["lseek", Int64](Int32(fd), Int64(0), Int32(2)))  # SEEK_END
    close_fd(fd)
    if fsize < _FLVM_HEADER_BYTES:
        return (False, FlvmArchiveToc())
    var hdr = read_flvm_range(flvm_path, 0, _FLVM_HEADER_BYTES)
    if len(hdr) < _FLVM_HEADER_BYTES:
        return (False, FlvmArchiveToc())
    if hdr[0] != 70 or hdr[1] != 76 or hdr[2] != 86 or hdr[3] != 77:
        return (False, FlvmArchiveToc())
    var ver = _get_u32(hdr, 4)
    if ver != 1 and ver != 2 and ver != 3:
        return (False, FlvmArchiveToc())
    var nc = Int(_get_u32(hdr, 12))
    if nc < 0 or nc > 4_000_000:
        return (False, FlvmArchiveToc())
    var toc_size = _FLVM_HEADER_BYTES + nc * _FLVM_TOC_ENTRY_BYTES
    if toc_size > fsize:
        return (False, FlvmArchiveToc())
    var toc_bytes = read_flvm_range(flvm_path, 0, toc_size)
    if len(toc_bytes) < toc_size:
        return (False, FlvmArchiveToc())
    return _parse_flvm_toc_checked(toc_bytes, fsize)


def decode_flvm_page_words_slice(
    buf: List[UInt8],
    local_off: Int,
    entry: FlvmClusterTocEntry,
) -> Tuple[Bool, List[UInt32], Int, Int, Int, Vec3, Float32]:
    """Zero-repack decoder for offline-cooked `FLMP` GPU page payloads (#003/#065).
    Returns `(ok, page_words, tri_count, vert_count, compressed_bytes, cone_axis, cone_sin)`."""
    var empty = List[UInt32]()
    if (
        local_off < 0
        or local_off > len(buf)
        or entry.byte_length < _FLMP_CLUSTER_HDR_BYTES
        or entry.byte_length > len(buf) - local_off
    ):
        return (False, empty^, 0, 0, 0, Vec3(0.0, 1.0, 0.0), Float32(2.0))
    if (
        buf[local_off] != UInt8(70)
        or buf[local_off + 1] != UInt8(76)
        or buf[local_off + 2] != UInt8(77)
        or buf[local_off + 3] != UInt8(80)
    ):
        return (False, empty^, 0, 0, 0, Vec3(0.0, 1.0, 0.0), Float32(2.0))
    var nv = Int(_get_u16(buf, local_off + 4))
    var nt = Int(_get_u16(buf, local_off + 6))
    var total_words = Int(_get_u32(buf, local_off + 12))
    var comp_len = Int(_get_u32(buf, local_off + 16))
    if (
        nv <= 0
        or nt <= 0
        or total_words < FLVM_PAGE_HEADER_WORDS
        or comp_len <= 0
        or _FLMP_CLUSTER_HDR_BYTES + comp_len != entry.byte_length
    ):
        return (False, empty^, 0, 0, 0, Vec3(0.0, 1.0, 0.0), Float32(2.0))
    var cone_axis = Vec3(
        _get_f32(buf, local_off + 20),
        _get_f32(buf, local_off + 24),
        _get_f32(buf, local_off + 28),
    )
    var cone_sin = _get_f32(buf, local_off + 32)
    var comp = List[UInt8](capacity=comp_len)
    var c0 = local_off + _FLMP_CLUSTER_HDR_BYTES
    for bi in range(comp_len):
        comp.append(buf[c0 + bi])
    var raw = lz4_unpack(comp)
    if len(raw) < total_words * 4:
        return (False, empty^, 0, 0, 0, Vec3(0.0, 1.0, 0.0), Float32(2.0))
    var words = List[UInt32](capacity=total_words)
    for wi in range(total_words):
        words.append(_get_u32(raw, wi * 4))
    return (True, words^, nt, nv, comp_len, cone_axis, cone_sin)


def decode_flvm_cluster_slice(
    buf: List[UInt8],
    local_off: Int,
    entry: FlvmClusterTocEntry,
) -> Tuple[Bool, List[Float32], List[Float32], List[Float32], List[Int]]:
    """Decodes one quantized cluster (offline `FLMP` v3 or legacy 14-bit v1/v2) from a buffer slice."""
    var pos = List[Float32]()
    var nrm = List[Float32]()
    var uvs = List[Float32]()
    var idx = List[Int]()
    if local_off < 0 or local_off > len(buf) or entry.byte_length < 6 or entry.byte_length > len(buf) - local_off:
        return (False, pos^, nrm^, uvs^, idx^)

    # v3 offline-cooked `FLMP` GPU page payload path
    if (
        entry.byte_length >= _FLMP_CLUSTER_HDR_BYTES
        and buf[local_off] == UInt8(70)
        and buf[local_off + 1] == UInt8(76)
        and buf[local_off + 2] == UInt8(77)
        and buf[local_off + 3] == UInt8(80)
    ):
        var dec_p = decode_flvm_page_words_slice(buf, local_off, entry)
        if dec_p[0]:
            ref words = dec_p[1]
            var nt_p = dec_p[2]
            var nv_p = dec_p[3]
            var has_uv_p = (buf[local_off + 8] & _FLVM_FLAG_HAS_UV) != 0
            var min_x = bitcast[DType.float32](words[0])
            var min_y = bitcast[DType.float32](words[1])
            var min_z = bitcast[DType.float32](words[2])
            var ext_x = bitcast[DType.float32](words[3])
            var ext_y = bitcast[DType.float32](words[4])
            var ext_z = bitcast[DType.float32](words[5])
            var v_off = Int(words[6])
            var mi_off = Int(words[7])
            if v_off + nv_p * 3 > len(words) or ((mi_off + nt_p * 3 + 3) >> 2) > len(words):
                return (False, pos^, nrm^, uvs^, idx^)
            var inv16 = Float32(1.0 / 65535.0)
            pos = List[Float32](capacity=nv_p * 3)
            nrm = List[Float32](capacity=nv_p * 3)
            if has_uv_p:
                uvs = List[Float32](capacity=nv_p * 2)
            for vi in range(nv_p):
                var vw = v_off + vi * 3
                var w0 = words[vw]
                var w1 = words[vw + 1]
                var w2 = words[vw + 2]
                var qx = Float32(Int(w0 & UInt32(0xFFFF))) * inv16
                var qy = Float32(Int(w0 >> UInt32(16))) * inv16
                var qz = Float32(Int(w1 & UInt32(0xFFFF))) * inv16
                pos.append(min_x + qx * ext_x)
                pos.append(min_y + qy * ext_y)
                pos.append(min_z + qz * ext_z)
                var bx = UInt8((w1 >> UInt32(16)) & UInt32(0xFF))
                var by = UInt8((w1 >> UInt32(24)) & UInt32(0xFF))
                var n = decode_oct_snorm8(bx, by)
                nrm.append(n.x); nrm.append(n.y); nrm.append(n.z)
                if has_uv_p:
                    uvs.append(_unpack_f16_le_flmp(UInt8(w2 & UInt32(0xFF)), UInt8((w2 >> UInt32(8)) & UInt32(0xFF))))
                    uvs.append(_unpack_f16_le_flmp(UInt8((w2 >> UInt32(16)) & UInt32(0xFF)), UInt8((w2 >> UInt32(24)) & UInt32(0xFF))))
            idx = List[Int](capacity=nt_p * 3)
            for k in range(nt_p * 3):
                var bpos = mi_off + k
                var wi = bpos >> 2
                var v_idx = Int((words[wi] >> UInt32((bpos & 3) * 8)) & UInt32(0xFF))
                if v_idx < 0 or v_idx >= nv_p:
                    return (False, List[Float32](), List[Float32](), List[Float32](), List[Int]())
                idx.append(v_idx)
            return (True, pos^, nrm^, uvs^, idx^)

    var nv = Int(_get_u16(buf, local_off))
    var nt = Int(_get_u16(buf, local_off + 2))
    if nv <= 0 or nt <= 0:
        return (False, pos^, nrm^, uvs^, idx^)
    var wide = buf[local_off + 4] != 0
    var has_uv = (buf[local_off + 5] & _FLVM_FLAG_HAS_UV) != 0
    var need = 6 + nv * 8 + nt * (6 if wide else 3) + (nv * 8 if has_uv else 0)
    if entry.byte_length < need:
        return (False, pos^, nrm^, uvs^, idx^)

    var span = entry.aabb_max - entry.aabb_min
    var sx = span.x / _QUANT14_MAX
    var sy = span.y / _QUANT14_MAX
    var sz = span.z / _QUANT14_MAX

    pos = List[Float32](capacity=nv * 3)
    nrm = List[Float32](capacity=nv * 3)
    var cur = local_off + 6
    for _ in range(nv):
        var qx = Float32(_get_u16(buf, cur))
        var qy = Float32(_get_u16(buf, cur + 2))
        var qz = Float32(_get_u16(buf, cur + 4))
        pos.append(entry.aabb_min.x + qx * sx)
        pos.append(entry.aabb_min.y + qy * sy)
        pos.append(entry.aabb_min.z + qz * sz)
        var n = decode_oct_snorm8(buf[cur + 6], buf[cur + 7])
        nrm.append(n.x); nrm.append(n.y); nrm.append(n.z)
        cur += 8

    idx = List[Int](capacity=nt * 3)
    for _ in range(nt * 3):
        var v_idx: Int
        if wide:
            v_idx = Int(_get_u16(buf, cur))
            cur += 2
        else:
            v_idx = Int(buf[cur])
            cur += 1
        if v_idx < 0 or v_idx >= nv:
            return (False, List[Float32](), List[Float32](), List[Float32](), List[Int]())
        idx.append(v_idx)

    if has_uv:
        uvs = List[Float32](capacity=nv * 2)
        for _ in range(nv):
            uvs.append(_get_f32(buf, cur))
            uvs.append(_get_f32(buf, cur + 4))
            cur += 8

    return (True, pos^, nrm^, uvs^, idx^)


def decode_flvm_cluster_range_ex(
    archive: List[UInt8],
    entry: FlvmClusterTocEntry,
) -> Tuple[Bool, List[Float32], List[Float32], List[Float32], List[Int]]:
    """Decodes one quantized cluster including optional Float32 UVs from `archive`."""
    return decode_flvm_cluster_slice(archive, entry.byte_offset, entry)


def decode_flvm_cluster_range(
    archive: List[UInt8],
    entry: FlvmClusterTocEntry,
) -> Tuple[Bool, List[Float32], List[Float32], List[Int]]:
    """Decodes one quantized cluster directly from its byte range `[byte_offset : byte_offset + byte_length]`."""
    var dec = decode_flvm_cluster_slice(archive, entry.byte_offset, entry)
    return (dec[0], dec[1].copy(), dec[2].copy(), dec[4].copy())


struct FlvmPackedMeshletArchive(Copyable, Movable):
    """Delta+LZ4 compressed `<=64v/124t` packed meshlet stream (`3 B/tri` + `12 B/vert`)."""

    var meshlet_count: Int
    var raw_payload_bytes: Int
    var compressed_bytes: List[UInt8]
    var compression_ratio: Float32

    def __init__(out self):
        self.meshlet_count = 0
        self.raw_payload_bytes = 0
        self.compressed_bytes = List[UInt8]()
        self.compression_ratio = Float32(1.0)


def pack_flvm_meshlets_compressed(mesh: NativeMesh) -> FlvmPackedMeshletArchive:
    """Clusterize via canonical `clusterize_triangles` into `<=64v/124t` `PackedMeshletBuffer`
    (`12 B/vert` + `3 B/tri` uint8 micro-indices) and delta+LZ4 compress as `FLMP`."""
    var res = FlvmPackedMeshletArchive()
    var vc = mesh.vertex_count()
    if vc == 0 or len(mesh.indices) < 3:
        return res^
    var welded = weld_positions(mesh)
    var vstamp = List[Int](length=vc, fill=0)
    var stamp_base = 0
    var clusters = clusterize_triangles(mesh, welded[0], welded[1], mesh.indices, vstamp, stamp_base)
    var packed = pack_clusterized_meshlets(mesh, clusters)
    res.meshlet_count = len(packed.meshlets)
    if res.meshlet_count == 0:
        return res^
    var raw = List[UInt8]()
    # Header: magic "FLMP", meshlet_count, n_verts_bytes, n_idx_bytes
    raw.append(UInt8(70)); raw.append(UInt8(76)); raw.append(UInt8(77)); raw.append(UInt8(80))
    for v in [res.meshlet_count, len(packed.quantized_vertices), len(packed.micro_indices)]:
        raw.append(UInt8(v & 0xFF))
        raw.append(UInt8((v >> 8) & 0xFF))
        raw.append(UInt8((v >> 16) & 0xFF))
        raw.append(UInt8((v >> 24) & 0xFF))
    # Delta-encode quantized vertex stream + micro-index stream for higher LZ4 compression
    var prev_v = UInt8(0)
    for i in range(len(packed.quantized_vertices)):
        var b = packed.quantized_vertices[i]
        raw.append(UInt8((Int(b) - Int(prev_v)) & 0xFF))
        prev_v = b
    var prev_i = UInt8(0)
    for i in range(len(packed.micro_indices)):
        var b = packed.micro_indices[i]
        raw.append(UInt8((Int(b) - Int(prev_i)) & 0xFF))
        prev_i = b
    res.raw_payload_bytes = len(raw)
    res.compressed_bytes = lz4_pack(raw)
    res.compression_ratio = Float32(res.raw_payload_bytes) / Float32(max(1, len(res.compressed_bytes)))
    return res^


def unpack_flvm_meshlets_compressed(
    compressed: List[UInt8],
) -> Tuple[Bool, Int, List[UInt8], List[UInt8]]:
    """Decompresses a `FlvmPackedMeshletArchive` back to `(ok, meshlet_count, quant_verts, micro_indices)`."""
    var raw = lz4_unpack(compressed)
    if len(raw) < 16 or raw[0] != UInt8(70) or raw[1] != UInt8(76) or raw[2] != UInt8(77) or raw[3] != UInt8(80):
        return (False, 0, List[UInt8](), List[UInt8]())
    var mcnt = Int(raw[4]) | (Int(raw[5]) << 8) | (Int(raw[6]) << 16) | (Int(raw[7]) << 24)
    var vbytes = Int(raw[8]) | (Int(raw[9]) << 8) | (Int(raw[10]) << 16) | (Int(raw[11]) << 24)
    var ibytes = Int(raw[12]) | (Int(raw[13]) << 8) | (Int(raw[14]) << 16) | (Int(raw[15]) << 24)
    if 16 + vbytes + ibytes > len(raw):
        return (False, 0, List[UInt8](), List[UInt8]())
    var qv = List[UInt8](capacity=vbytes)
    var acc_v = UInt8(0)
    for i in range(vbytes):
        acc_v = UInt8((Int(acc_v) + Int(raw[16 + i])) & 0xFF)
        qv.append(acc_v)
    var mi = List[UInt8](capacity=ibytes)
    var acc_i = UInt8(0)
    for i in range(ibytes):
        acc_i = UInt8((Int(acc_i) + Int(raw[16 + vbytes + i])) & 0xFF)
        mi.append(acc_i)
    return (True, mcnt, qv^, mi^)
