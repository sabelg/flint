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
from std.math import abs, floor, max, min, sqrt
from std.memory import bitcast
from flint.assets.virtual_mesh_dag import VirtualCluster, VirtualMeshDag
from flint.core.math import Vec3


comptime FLVM_MAGIC: String = "FLVM"
comptime FLVM_VERSION: UInt32 = 1
comptime FLVM_PAGE_BYTES: Int = 4096
comptime _QUANT14_MAX: Float32 = 16383.0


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
    """Packs a cluster into 14-bit quantized positions, octahedral snorm8x2 normals, and compact indices."""
    var nv = c.vertex_count()
    var nt = c.triangle_count()
    var wide_idx = nv > 255
    var buf = List[UInt8](capacity=8 + nv * 8 + nt * (6 if wide_idx else 3))
    _put_u16(buf, UInt16(nv))
    _put_u16(buf, UInt16(nt))
    buf.append(UInt8(1 if wide_idx else 0))
    buf.append(UInt8(0))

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
    return buf^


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

    # Quantize payloads in Hilbert order
    var payloads = List[List[UInt8]](capacity=nc)
    var toc_bytes = _FLVM_HEADER_BYTES + nc * _FLVM_TOC_ENTRY_BYTES
    var payload_start = ((toc_bytes + FLVM_PAGE_BYTES - 1) // FLVM_PAGE_BYTES) * FLVM_PAGE_BYTES
    var cur_off = payload_start
    var offsets = List[Int](capacity=nc)
    for k in range(nc):
        var p = quantize_cluster_payload(dag.clusters[order[k]])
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
        _put_u32(out, UInt32(0))  # 4-byte pad -> 112-byte (16-byte aligned) TOC entry

    while len(out) < payload_start:
        out.append(UInt8(0))
    for k in range(nc):
        ref p = payloads[k]
        for bi in range(len(p)):
            out.append(p[bi])
    while len(out) < total_bytes:
        out.append(UInt8(0))
    return out^


def parse_flvm_toc(data: List[UInt8]) -> Tuple[Bool, FlvmArchiveToc]:
    """Parses the resident `.flvm` header and Hilbert-ordered cluster TOC."""
    var toc = FlvmArchiveToc()
    if len(data) < _FLVM_HEADER_BYTES:
        return (False, toc^)
    if data[0] != 70 or data[1] != 76 or data[2] != 86 or data[3] != 77:
        return (False, toc^)
    toc.version = _get_u32(data, 4)
    toc.page_size = Int(_get_u32(data, 8))
    var nc = Int(_get_u32(data, 12))
    toc.max_lod = Int(_get_u32(data, 16))
    toc.total_lod0_tris = Int(_get_u32(data, 20))
    toc.payload_offset = Int(_get_u32(data, 24))
    toc.total_bytes = Int(_get_u32(data, 28))
    toc.bounds_min = Vec3(_get_f32(data, 32), _get_f32(data, 36), _get_f32(data, 40))
    toc.bounds_max = Vec3(_get_f32(data, 44), _get_f32(data, 48), _get_f32(data, 52))
    if len(data) < _FLVM_HEADER_BYTES + nc * _FLVM_TOC_ENTRY_BYTES:
        return (False, toc^)

    var max_id = -1
    for k in range(nc):
        var o = _FLVM_HEADER_BYTES + k * _FLVM_TOC_ENTRY_BYTES
        var cid = _get_i32(data, o)
        if cid > max_id:
            max_id = cid
        var ent = FlvmClusterTocEntry(
            cid,
            _get_u64(data, o + 4),
            _get_i32(data, o + 12),
            _get_i32(data, o + 16),
            _get_i32(data, o + 20),
            _get_i32(data, o + 24),
            _get_i32(data, o + 28),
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
        )
        toc.entries.append(ent)

    toc.id_to_toc_idx = List[Int](length=max(0, max_id + 1), fill=-1)
    for k in range(nc):
        var cid = toc.entries[k].cluster_id
        if cid >= 0 and cid < len(toc.id_to_toc_idx):
            toc.id_to_toc_idx[cid] = k
    return (True, toc^)


def decode_flvm_cluster_range(
    archive: List[UInt8],
    entry: FlvmClusterTocEntry,
) -> Tuple[Bool, List[Float32], List[Float32], List[Int]]:
    """Decodes one quantized cluster directly from its byte range `[byte_offset : byte_offset + byte_length]`."""
    var pos = List[Float32]()
    var nrm = List[Float32]()
    var idx = List[Int]()
    var off = entry.byte_offset
    var end = off + entry.byte_length
    if off < 0 or end > len(archive) or entry.byte_length < 6:
        return (False, pos^, nrm^, idx^)

    var nv = Int(_get_u16(archive, off))
    var nt = Int(_get_u16(archive, off + 2))
    var wide = archive[off + 4] != 0
    var need = 6 + nv * 8 + nt * (6 if wide else 3)
    if entry.byte_length < need:
        return (False, pos^, nrm^, idx^)

    var span = entry.aabb_max - entry.aabb_min
    var sx = span.x / _QUANT14_MAX
    var sy = span.y / _QUANT14_MAX
    var sz = span.z / _QUANT14_MAX

    pos = List[Float32](capacity=nv * 3)
    nrm = List[Float32](capacity=nv * 3)
    var cur = off + 6
    for _ in range(nv):
        var qx = Float32(_get_u16(archive, cur))
        var qy = Float32(_get_u16(archive, cur + 2))
        var qz = Float32(_get_u16(archive, cur + 4))
        pos.append(entry.aabb_min.x + qx * sx)
        pos.append(entry.aabb_min.y + qy * sy)
        pos.append(entry.aabb_min.z + qz * sz)
        var n = decode_oct_snorm8(archive[cur + 6], archive[cur + 7])
        nrm.append(n.x); nrm.append(n.y); nrm.append(n.z)
        cur += 8

    idx = List[Int](capacity=nt * 3)
    for _ in range(nt * 3):
        if wide:
            idx.append(Int(_get_u16(archive, cur)))
            cur += 2
        else:
            idx.append(Int(archive[cur]))
            cur += 1
    return (True, pos^, nrm^, idx^)
