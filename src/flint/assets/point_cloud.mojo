"""Clean-Room Pure-Mojo 1.2 Point Cloud I/O, Sampling & Spatial Hash (`flint.assets.point_cloud`).

100% Pure Mojo 1.2 (Apache-2.0 clean-room implementation, zero external C/C++/Node/Python deps):
  - `PointCloud` storage with positions, optional normals, optional linear RGB colors, AABB & centroid.
  - PLY (`ascii 1.0` and `binary_little_endian 1.0`) parser & encoders (`parse_ply_bytes`,
    `encode_ply_ascii`, `encode_ply_binary_le`).
  - PCD (`v0.7`, `DATA ascii` and `DATA binary`) parser & encoder (`parse_pcd_bytes`, `encode_pcd_ascii`).
  - Area-weighted deterministic surface sampler (`point_cloud_from_mesh`) for scanned GLB/NativeMesh assets.
  - Deterministic voxel grid downsampling (`voxel_downsample`) and uniform spatial hash (`PointCloudGrid`)
    supporting nearest-point, ray-cone picking, AABB, OBB, and sphere membership queries.
  - Built-in deterministic real-world-style demo scans (`gabled_building`, `room_scan`, `mechanical_bracket`).
"""
from std.collections import Dict, List
from std.math import abs, cos, floor, isfinite, max, min, sin, sqrt
from std.memory import bitcast

from flint.assets.model import NativeMesh
from flint.core.math import Vec3


comptime _PI: Float32 = 3.14159265
comptime _TAU: Float32 = 6.28318530


# ---------------------------------------------------------------------------
# Deterministic Hash & Little-Endian Binary Helpers
# ---------------------------------------------------------------------------


@always_inline
def _lcg_next(mut state: UInt64) -> UInt64:
    state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
    return state


@always_inline
def _lcg_f32(mut state: UInt64) -> Float32:
    var v = (_lcg_next(state) >> UInt64(40)) & UInt64(0xFFFFFF)
    return Float32(v) / Float32(16777216.0)


@always_inline
def _pack_cell_key(ix: Int64, iy: Int64, iz: Int64) -> UInt64:
    var ux = UInt64(ix + Int64(1 << 20)) & UInt64(0x1FFFFF)
    var uy = UInt64(iy + Int64(1 << 20)) & UInt64(0x1FFFFF)
    var uz = UInt64(iz + Int64(1 << 20)) & UInt64(0x1FFFFF)
    return (ux << UInt64(42)) | (uy << UInt64(21)) | uz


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
def _read_u64_le(data: List[UInt8], off: Int) -> UInt64:
    var lo = UInt64(_read_u32_le(data, off))
    var hi = UInt64(_read_u32_le(data, off + 4))
    return lo | (hi << UInt64(32))


@always_inline
def _read_f32_le(data: List[UInt8], off: Int) -> Float32:
    return bitcast[DType.float32](_read_u32_le(data, off))


@always_inline
def _read_f64_le(data: List[UInt8], off: Int) -> Float64:
    return bitcast[DType.float64](_read_u64_le(data, off))


@always_inline
def _append_f32_le(mut out: List[UInt8], value: Float32):
    var u = bitcast[DType.uint32](value)
    out.append(UInt8(u & UInt32(0xFF)))
    out.append(UInt8((u >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((u >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((u >> UInt32(24)) & UInt32(0xFF)))


def _trim_ws(s: String) -> String:
    var b = s.as_bytes()
    var lo = 0
    var hi = len(b)
    while lo < hi and (b[lo] == 32 or b[lo] == 9 or b[lo] == 13 or b[lo] == 10):
        lo += 1
    while hi > lo and (b[hi - 1] == 32 or b[hi - 1] == 9 or b[hi - 1] == 13 or b[hi - 1] == 10):
        hi -= 1
    return String(s[byte=lo:hi])


def _split_ws(s: String) -> List[String]:
    var out = List[String]()
    var b = s.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        while i < n and (b[i] == 32 or b[i] == 9 or b[i] == 13 or b[i] == 10):
            i += 1
        var start = i
        while i < n and b[i] != 32 and b[i] != 9 and b[i] != 13 and b[i] != 10:
            i += 1
        if i > start:
            out.append(String(s[byte=start:i]))
    return out^


def _parse_int_safe(s: String, fallback: Int = 0) -> Int:
    var t = _trim_ws(s)
    if t.byte_length() == 0:
        return fallback
    try:
        return Int(t)
    except:
        return fallback


def _parse_f32_safe(s: String, fallback: Float32 = Float32(0.0)) -> Float32:
    var t = _trim_ws(s)
    if t.byte_length() == 0:
        return fallback
    try:
        var v = Float32(Float64(t))
        return v if isfinite(v) else fallback
    except:
        return fallback


def _read_header_line(data: List[UInt8], mut cursor: Int) -> Tuple[Bool, String]:
    var n = len(data)
    if cursor >= n:
        return (False, String(""))
    var start = cursor
    while cursor < n and data[cursor] != 10:
        cursor += 1
    var end = cursor
    if end > start and data[end - 1] == 13:
        end -= 1
    if cursor < n and data[cursor] == 10:
        cursor += 1
    var raw = List[UInt8](capacity=max(0, end - start))
    for i in range(start, end):
        raw.append(data[i])
    return (True, String(unsafe_from_utf8=raw))


# ---------------------------------------------------------------------------
# PointCloud Core Container
# ---------------------------------------------------------------------------


struct PointCloud(Copyable, Movable):
    """Pure-Mojo 3D point cloud in Flint Y-up metres."""

    var name: String
    var positions: List[Vec3]
    var normals: List[Vec3]
    var colors: List[Vec3]
    var has_normals: Bool
    var has_colors: Bool
    var bounds_min: Vec3
    var bounds_max: Vec3
    var centroid: Vec3
    var ok: Bool
    var error: String

    def __init__(out self, name: String = "scan"):
        self.name = name
        self.positions = List[Vec3]()
        self.normals = List[Vec3]()
        self.colors = List[Vec3]()
        self.has_normals = False
        self.has_colors = False
        self.bounds_min = Vec3()
        self.bounds_max = Vec3()
        self.centroid = Vec3()
        self.ok = True
        self.error = ""

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.positions = copy.positions.copy()
        self.normals = copy.normals.copy()
        self.colors = copy.colors.copy()
        self.has_normals = copy.has_normals
        self.has_colors = copy.has_colors
        self.bounds_min = copy.bounds_min
        self.bounds_max = copy.bounds_max
        self.centroid = copy.centroid
        self.ok = copy.ok
        self.error = copy.error

    @always_inline
    def count(self) -> Int:
        return len(self.positions)

    def append_point(
        mut self,
        pos: Vec3,
        normal: Vec3 = Vec3(0.0, 1.0, 0.0),
        color: Vec3 = Vec3(0.75, 0.78, 0.82),
    ):
        self.positions.append(pos)
        self.normals.append(normal)
        self.colors.append(color)

    def recompute_bounds(mut self):
        var n = len(self.positions)
        if n == 0:
            self.bounds_min = Vec3()
            self.bounds_max = Vec3()
            self.centroid = Vec3()
            return
        var lo = self.positions[0]
        var hi = self.positions[0]
        var sx = Float64(0.0)
        var sy = Float64(0.0)
        var sz = Float64(0.0)
        for i in range(n):
            var p = self.positions[i]
            lo = Vec3(min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z))
            hi = Vec3(max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z))
            sx += Float64(p.x)
            sy += Float64(p.y)
            sz += Float64(p.z)
        self.bounds_min = lo
        self.bounds_max = hi
        var inv = Float64(1.0) / Float64(n)
        self.centroid = Vec3(Float32(sx * inv), Float32(sy * inv), Float32(sz * inv))

    def diagonal_length(self) -> Float32:
        return (self.bounds_max - self.bounds_min).length()


# ---------------------------------------------------------------------------
# Spatial Hash Accelerator (`PointCloudGrid`)
# ---------------------------------------------------------------------------


struct PointPickHit(Copyable, ImplicitlyCopyable, Movable):
    var hit: Bool
    var point_index: Int
    var position: Vec3
    var normal: Vec3
    var color: Vec3
    var ray_t: Float32
    var perp_distance: Float32

    def __init__(out self):
        self.hit = False
        self.point_index = -1
        self.position = Vec3()
        self.normal = Vec3(0.0, 1.0, 0.0)
        self.color = Vec3(0.8, 0.8, 0.8)
        self.ray_t = Float32(0.0)
        self.perp_distance = Float32(0.0)


struct PointCloudGrid(Copyable, Movable):
    """Deterministic uniform spatial hash for point-cloud picking and neighborhood queries."""

    var cell_size: Float32
    var inv_cell_size: Float32
    var buckets: Dict[UInt64, List[Int]]

    def __init__(out self, cell_size: Float32 = Float32(0.25)):
        self.cell_size = max(Float32(1e-3), cell_size)
        self.inv_cell_size = Float32(1.0) / self.cell_size
        self.buckets = Dict[UInt64, List[Int]]()

    def __init__(out self, *, copy: Self):
        self.cell_size = copy.cell_size
        self.inv_cell_size = copy.inv_cell_size
        self.buckets = Dict[UInt64, List[Int]]()
        for entry in copy.buckets.items():
            self.buckets[entry.key] = entry.value.copy()

    @staticmethod
    def build(cloud: PointCloud, cell_size: Float32 = Float32(0.0)) -> Self:
        var cs = cell_size
        if cs <= Float32(0.0):
            var diag = cloud.diagonal_length()
            cs = max(Float32(0.02), diag / Float32(32.0)) if diag > Float32(1e-4) else Float32(0.1)
        var grid = Self(cs)
        var inv = grid.inv_cell_size
        for i in range(cloud.count()):
            var p = cloud.positions[i]
            var ix = Int64(floor(p.x * inv))
            var iy = Int64(floor(p.y * inv))
            var iz = Int64(floor(p.z * inv))
            var key = _pack_cell_key(ix, iy, iz)
            if key in grid.buckets:
                try:
                    grid.buckets[key].append(i)
                except:
                    pass
            else:
                var lst = List[Int]()
                lst.append(i)
                grid.buckets[key] = lst^
        return grid^

    def nearest_point(
        self,
        cloud: PointCloud,
        query: Vec3,
        excluded: List[Bool],
        max_radius: Float32 = Float32(1e6),
    ) -> Tuple[Int, Float32]:
        var n = cloud.count()
        if n == 0:
            return (-1, Float32(0.0))
        var inv = self.inv_cell_size
        var qx = Int64(floor(query.x * inv))
        var qy = Int64(floor(query.y * inv))
        var qz = Int64(floor(query.z * inv))
        var best_idx = -1
        var best_d2 = max_radius * max_radius
        var max_ring = min(6, Int(ceil_f32(max_radius * inv)) + 1)
        for ring in range(max_ring + 1):
            var found_in_ring = False
            for dx in range(-ring, ring + 1):
                for dy in range(-ring, ring + 1):
                    for dz in range(-ring, ring + 1):
                        if ring > 0 and abs(dx) < ring and abs(dy) < ring and abs(dz) < ring:
                            continue
                        var key = _pack_cell_key(qx + Int64(dx), qy + Int64(dy), qz + Int64(dz))
                        if key in self.buckets:
                            try:
                                ref bucket = self.buckets[key]
                                for bi in range(len(bucket)):
                                    var pid = bucket[bi]
                                    if pid < len(excluded) and excluded[pid]:
                                        continue
                                    var d2 = (cloud.positions[pid] - query).length_squared()
                                    if d2 < best_d2:
                                        best_d2 = d2
                                        best_idx = pid
                                        found_in_ring = True
                            except:
                                pass
            if best_idx >= 0 and not found_in_ring and Float32(ring) * self.cell_size > sqrt(best_d2):
                break
        if best_idx < 0:
            # Fallback full scan if outside local grid rings
            for i in range(n):
                if i < len(excluded) and excluded[i]:
                    continue
                var d2 = (cloud.positions[i] - query).length_squared()
                if d2 < best_d2:
                    best_d2 = d2
                    best_idx = i
        if best_idx < 0:
            return (-1, Float32(0.0))
        return (best_idx, sqrt(best_d2))


@always_inline
def ceil_f32(v: Float32) -> Float32:
    var f = floor(v)
    return f + Float32(1.0) if v > f else f


def ray_pick_point_cloud(
    cloud: PointCloud,
    ray_origin: Vec3,
    ray_dir: Vec3,
    excluded: List[Bool],
    cone_tan: Float32 = Float32(0.03),
    max_dist: Float32 = Float32(1000.0),
    min_dist: Float32 = Float32(0.01),
) -> PointPickHit:
    """Picks the nearest visible point inside a narrow angular cone along `(ray_origin, ray_dir)`."""
    var hit = PointPickHit()
    var n = cloud.count()
    if n == 0:
        return hit
    var rd = ray_dir.normalized()
    if rd.length_squared() < Float32(1e-8):
        return hit
    var best_score = Float32(1e30)
    var best_idx = -1
    var best_t = Float32(0.0)
    var best_perp = Float32(0.0)
    var ct = max(Float32(0.002), cone_tan)
    for i in range(n):
        if i < len(excluded) and excluded[i]:
            continue
        var rel = cloud.positions[i] - ray_origin
        var t = rel.dot(rd)
        if t < min_dist or t > max_dist:
            continue
        var perp_v = rel - rd * t
        var perp = perp_v.length()
        var allowed = max(Float32(0.015), t * ct)
        if perp <= allowed:
            # Prefer closer points while penalizing radial offset inside the cone
            var score = t + perp * Float32(8.0)
            if score < best_score:
                best_score = score
                best_idx = i
                best_t = t
                best_perp = perp
    if best_idx >= 0:
        hit.hit = True
        hit.point_index = best_idx
        hit.position = cloud.positions[best_idx]
        if best_idx < len(cloud.normals):
            hit.normal = cloud.normals[best_idx]
        if best_idx < len(cloud.colors):
            hit.color = cloud.colors[best_idx]
        hit.ray_t = best_t
        hit.perp_distance = best_perp
    return hit


def query_points_in_aabb(cloud: PointCloud, lo: Vec3, hi: Vec3) -> List[Int]:
    var out = List[Int]()
    for i in range(cloud.count()):
        var p = cloud.positions[i]
        if p.x >= lo.x and p.x <= hi.x and p.y >= lo.y and p.y <= hi.y and p.z >= lo.z and p.z <= hi.z:
            out.append(i)
    return out^


def query_points_in_sphere(cloud: PointCloud, center: Vec3, radius: Float32) -> List[Int]:
    var out = List[Int]()
    var r2 = max(Float32(0.0), radius) * max(Float32(0.0), radius)
    for i in range(cloud.count()):
        if (cloud.positions[i] - center).length_squared() <= r2:
            out.append(i)
    return out^


def query_points_in_obb(
    cloud: PointCloud,
    center: Vec3,
    axis_x: Vec3,
    axis_y: Vec3,
    axis_z: Vec3,
    half_extents: Vec3,
) -> List[Int]:
    var out = List[Int]()
    var ax = axis_x.normalized()
    var ay = axis_y.normalized()
    var az = axis_z.normalized()
    for i in range(cloud.count()):
        var d = cloud.positions[i] - center
        if (
            abs(d.dot(ax)) <= half_extents.x
            and abs(d.dot(ay)) <= half_extents.y
            and abs(d.dot(az)) <= half_extents.z
        ):
            out.append(i)
    return out^


def voxel_downsample(cloud: PointCloud, voxel_size_m: Float32) -> PointCloud:
    """Deterministic centroid-averaging voxel downsample."""
    var out = PointCloud(cloud.name)
    out.has_normals = cloud.has_normals
    out.has_colors = cloud.has_colors
    var n = cloud.count()
    if n == 0 or voxel_size_m <= Float32(1e-5):
        return cloud.copy()
    var inv = Float32(1.0) / voxel_size_m
    var key_to_slot = Dict[UInt64, Int]()
    var sum_p = List[Vec3]()
    var sum_n = List[Vec3]()
    var sum_c = List[Vec3]()
    var counts = List[Int]()
    for i in range(n):
        var p = cloud.positions[i]
        var ix = Int64(floor(p.x * inv))
        var iy = Int64(floor(p.y * inv))
        var iz = Int64(floor(p.z * inv))
        var key = _pack_cell_key(ix, iy, iz)
        var pn = cloud.normals[i] if i < len(cloud.normals) else Vec3(0.0, 1.0, 0.0)
        var pc = cloud.colors[i] if i < len(cloud.colors) else Vec3(0.75, 0.78, 0.82)
        if key in key_to_slot:
            try:
                var slot = key_to_slot[key]
                sum_p[slot] = sum_p[slot] + p
                sum_n[slot] = sum_n[slot] + pn
                sum_c[slot] = sum_c[slot] + pc
                counts[slot] += 1
            except:
                pass
        else:
            var slot = len(counts)
            key_to_slot[key] = slot
            sum_p.append(p)
            sum_n.append(pn)
            sum_c.append(pc)
            counts.append(1)
    for s in range(len(counts)):
        var inv_c = Float32(1.0) / Float32(max(1, counts[s]))
        var nn = sum_n[s].normalized() if sum_n[s].length_squared() > Float32(1e-8) else Vec3(0.0, 1.0, 0.0)
        out.append_point(sum_p[s] * inv_c, nn, sum_c[s] * inv_c)
    out.recompute_bounds()
    return out^


# ---------------------------------------------------------------------------
# PLY Parser & Encoders (ASCII + Binary Little-Endian)
# ---------------------------------------------------------------------------


comptime _PLY_TYPE_I8: Int = 1
comptime _PLY_TYPE_U8: Int = 2
comptime _PLY_TYPE_I16: Int = 3
comptime _PLY_TYPE_U16: Int = 4
comptime _PLY_TYPE_I32: Int = 5
comptime _PLY_TYPE_U32: Int = 6
comptime _PLY_TYPE_F32: Int = 7
comptime _PLY_TYPE_F64: Int = 8


def _ply_type_code(name: String) -> Tuple[Int, Int]:
    if name == "char" or name == "int8":
        return (_PLY_TYPE_I8, 1)
    if name == "uchar" or name == "uint8":
        return (_PLY_TYPE_U8, 1)
    if name == "short" or name == "int16":
        return (_PLY_TYPE_I16, 2)
    if name == "ushort" or name == "uint16":
        return (_PLY_TYPE_U16, 2)
    if name == "int" or name == "int32":
        return (_PLY_TYPE_I32, 4)
    if name == "uint" or name == "uint32":
        return (_PLY_TYPE_U32, 4)
    if name == "float" or name == "float32":
        return (_PLY_TYPE_F32, 4)
    if name == "double" or name == "float64":
        return (_PLY_TYPE_F64, 8)
    return (0, 0)


def _ply_read_scalar_f32(data: List[UInt8], off: Int, tcode: Int) -> Float32:
    if tcode == _PLY_TYPE_F32:
        return _read_f32_le(data, off)
    if tcode == _PLY_TYPE_F64:
        return Float32(_read_f64_le(data, off))
    if tcode == _PLY_TYPE_U8:
        return Float32(Int(data[off]))
    if tcode == _PLY_TYPE_I8:
        var v = Int(data[off])
        return Float32(v - 256 if v >= 128 else v)
    if tcode == _PLY_TYPE_U16:
        return Float32(Int(_read_u16_le(data, off)))
    if tcode == _PLY_TYPE_I16:
        var v = Int(_read_u16_le(data, off))
        return Float32(v - 65536 if v >= 32768 else v)
    if tcode == _PLY_TYPE_U32:
        return Float32(Int(_read_u32_le(data, off)))
    if tcode == _PLY_TYPE_I32:
        return Float32(Int(bitcast[DType.int32](_read_u32_le(data, off))))
    return Float32(0.0)


def parse_ply_bytes(data: List[UInt8], name: String = "ply_scan", max_points: Int = 500000) -> PointCloud:
    """Parses ASCII or binary_little_endian PLY 1.0 vertex clouds into `PointCloud`."""
    var cloud = PointCloud(name)
    if len(data) < 12:
        cloud.ok = False
        cloud.error = "PLY buffer too short"
        return cloud^

    var cursor = 0
    var first = _read_header_line(data, cursor)
    if not first[0] or _trim_ws(first[1]) != "ply":
        cloud.ok = False
        cloud.error = "Missing 'ply' magic header"
        return cloud^

    var fmt = String("")
    var in_vertex = False
    var vertex_count = 0
    var prop_names = List[String]()
    var prop_codes = List[Int]()
    var prop_sizes = List[Int]()
    var header_done = False

    while cursor < len(data):
        var lr = _read_header_line(data, cursor)
        if not lr[0]:
            break
        var line = _trim_ws(lr[1])
        if line == "end_header":
            header_done = True
            break
        if line.byte_length() == 0 or line.startswith("comment"):
            continue
        var toks = _split_ws(line)
        if len(toks) == 0:
            continue
        if toks[0] == "format" and len(toks) >= 2:
            fmt = toks[1]
        elif toks[0] == "element" and len(toks) >= 3:
            if toks[1] == "vertex":
                in_vertex = True
                vertex_count = _parse_int_safe(toks[2], 0)
            else:
                in_vertex = False
        elif toks[0] == "property" and in_vertex:
            if len(toks) >= 3 and toks[1] != "list":
                var tc = _ply_type_code(toks[1])
                if tc[0] == 0:
                    cloud.ok = False
                    cloud.error = "Unsupported PLY vertex property type: " + toks[1]
                    return cloud^
                prop_codes.append(tc[0])
                prop_sizes.append(tc[1])
                prop_names.append(toks[2])

    if not header_done:
        cloud.ok = False
        cloud.error = "PLY header missing end_header"
        return cloud^
    if vertex_count <= 0:
        cloud.ok = False
        cloud.error = "PLY contains zero vertices"
        return cloud^

    var ix = -1
    var iy = -1
    var iz = -1
    var inx = -1
    var iny = -1
    var inz = -1
    var ir = -1
    var ig = -1
    var ib = -1
    var prop_offsets = List[Int]()
    var stride = 0
    for i in range(len(prop_names)):
        prop_offsets.append(stride)
        stride += prop_sizes[i]
        var pn = prop_names[i]
        if pn == "x":
            ix = i
        elif pn == "y":
            iy = i
        elif pn == "z":
            iz = i
        elif pn == "nx":
            inx = i
        elif pn == "ny":
            iny = i
        elif pn == "nz":
            inz = i
        elif pn == "red" or pn == "r" or pn == "diffuse_red":
            ir = i
        elif pn == "green" or pn == "g" or pn == "diffuse_green":
            ig = i
        elif pn == "blue" or pn == "b" or pn == "diffuse_blue":
            ib = i

    if ix < 0 or iy < 0 or iz < 0:
        cloud.ok = False
        cloud.error = "PLY vertex element missing x/y/z properties"
        return cloud^

    cloud.has_normals = inx >= 0 and iny >= 0 and inz >= 0
    cloud.has_colors = ir >= 0 and ig >= 0 and ib >= 0
    var n_read = min(vertex_count, max(1, max_points))
    var color_is_u8 = (
        cloud.has_colors
        and (prop_codes[ir] == _PLY_TYPE_U8 or prop_codes[ir] == _PLY_TYPE_U16 or prop_codes[ir] == _PLY_TYPE_I32)
    )

    if fmt == "ascii":
        for _ in range(n_read):
            var lr = _read_header_line(data, cursor)
            if not lr[0]:
                break
            var toks = _split_ws(lr[1])
            if len(toks) < len(prop_names):
                continue
            var px = _parse_f32_safe(toks[ix])
            var py = _parse_f32_safe(toks[iy])
            var pz = _parse_f32_safe(toks[iz])
            var nrm = Vec3(0.0, 1.0, 0.0)
            if cloud.has_normals:
                nrm = Vec3(
                    _parse_f32_safe(toks[inx]),
                    _parse_f32_safe(toks[iny]),
                    _parse_f32_safe(toks[inz]),
                ).normalized()
            var col = Vec3(0.75, 0.78, 0.82)
            if cloud.has_colors:
                var cr = _parse_f32_safe(toks[ir])
                var cg = _parse_f32_safe(toks[ig])
                var cb = _parse_f32_safe(toks[ib])
                if color_is_u8 or cr > Float32(1.0) or cg > Float32(1.0) or cb > Float32(1.0):
                    cr /= Float32(255.0)
                    cg /= Float32(255.0)
                    cb /= Float32(255.0)
                col = Vec3(
                    max(Float32(0.0), min(Float32(1.0), cr)),
                    max(Float32(0.0), min(Float32(1.0), cg)),
                    max(Float32(0.0), min(Float32(1.0), cb)),
                )
            cloud.append_point(Vec3(px, py, pz), nrm, col)
    elif fmt == "binary_little_endian":
        if stride <= 0:
            cloud.ok = False
            cloud.error = "Invalid binary PLY vertex stride"
            return cloud^
        for _ in range(n_read):
            if cursor + stride > len(data):
                break
            var px = _ply_read_scalar_f32(data, cursor + prop_offsets[ix], prop_codes[ix])
            var py = _ply_read_scalar_f32(data, cursor + prop_offsets[iy], prop_codes[iy])
            var pz = _ply_read_scalar_f32(data, cursor + prop_offsets[iz], prop_codes[iz])
            var nrm = Vec3(0.0, 1.0, 0.0)
            if cloud.has_normals:
                var nx = _ply_read_scalar_f32(data, cursor + prop_offsets[inx], prop_codes[inx])
                var ny = _ply_read_scalar_f32(data, cursor + prop_offsets[iny], prop_codes[iny])
                var nz = _ply_read_scalar_f32(data, cursor + prop_offsets[inz], prop_codes[inz])
                nrm = Vec3(nx, ny, nz).normalized()
            var col = Vec3(0.75, 0.78, 0.82)
            if cloud.has_colors:
                var cr = _ply_read_scalar_f32(data, cursor + prop_offsets[ir], prop_codes[ir])
                var cg = _ply_read_scalar_f32(data, cursor + prop_offsets[ig], prop_codes[ig])
                var cb = _ply_read_scalar_f32(data, cursor + prop_offsets[ib], prop_codes[ib])
                if color_is_u8 or cr > Float32(1.0) or cg > Float32(1.0) or cb > Float32(1.0):
                    cr /= Float32(255.0)
                    cg /= Float32(255.0)
                    cb /= Float32(255.0)
                col = Vec3(
                    max(Float32(0.0), min(Float32(1.0), cr)),
                    max(Float32(0.0), min(Float32(1.0), cg)),
                    max(Float32(0.0), min(Float32(1.0), cb)),
                )
            if isfinite(px) and isfinite(py) and isfinite(pz):
                cloud.append_point(Vec3(px, py, pz), nrm, col)
            cursor += stride
    else:
        cloud.ok = False
        cloud.error = "Unsupported PLY format: " + fmt
        return cloud^

    cloud.recompute_bounds()
    if cloud.count() == 0:
        cloud.ok = False
        cloud.error = "No valid vertices decoded from PLY"
    return cloud^


def encode_ply_ascii(cloud: PointCloud) -> String:
    var out = String("ply\nformat ascii 1.0\ncomment Flint Pure-Mojo PointCloud\n")
    out += "element vertex " + String(cloud.count()) + "\n"
    out += "property float x\nproperty float y\nproperty float z\n"
    if cloud.has_normals:
        out += "property float nx\nproperty float ny\nproperty float nz\n"
    if cloud.has_colors:
        out += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    out += "end_header\n"
    for i in range(cloud.count()):
        var p = cloud.positions[i]
        out += String(Float64(p.x)) + " " + String(Float64(p.y)) + " " + String(Float64(p.z))
        if cloud.has_normals:
            var n = cloud.normals[i] if i < len(cloud.normals) else Vec3(0.0, 1.0, 0.0)
            out += " " + String(Float64(n.x)) + " " + String(Float64(n.y)) + " " + String(Float64(n.z))
        if cloud.has_colors:
            var c = cloud.colors[i] if i < len(cloud.colors) else Vec3(0.75, 0.78, 0.82)
            var r = max(0, min(255, Int(c.x * Float32(255.0) + Float32(0.5))))
            var g = max(0, min(255, Int(c.y * Float32(255.0) + Float32(0.5))))
            var b = max(0, min(255, Int(c.z * Float32(255.0) + Float32(0.5))))
            out += " " + String(r) + " " + String(g) + " " + String(b)
        out += "\n"
    return out^


def encode_ply_binary_le(cloud: PointCloud) -> List[UInt8]:
    var hdr = String("ply\nformat binary_little_endian 1.0\ncomment Flint Pure-Mojo PointCloud\n")
    hdr += "element vertex " + String(cloud.count()) + "\n"
    hdr += "property float x\nproperty float y\nproperty float z\n"
    if cloud.has_normals:
        hdr += "property float nx\nproperty float ny\nproperty float nz\n"
    if cloud.has_colors:
        hdr += "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    hdr += "end_header\n"
    var out = List[UInt8](capacity=hdr.byte_length() + cloud.count() * 27)
    for b in hdr.as_bytes():
        out.append(b)
    for i in range(cloud.count()):
        var p = cloud.positions[i]
        _append_f32_le(out, p.x)
        _append_f32_le(out, p.y)
        _append_f32_le(out, p.z)
        if cloud.has_normals:
            var n = cloud.normals[i] if i < len(cloud.normals) else Vec3(0.0, 1.0, 0.0)
            _append_f32_le(out, n.x)
            _append_f32_le(out, n.y)
            _append_f32_le(out, n.z)
        if cloud.has_colors:
            var c = cloud.colors[i] if i < len(cloud.colors) else Vec3(0.75, 0.78, 0.82)
            out.append(UInt8(max(0, min(255, Int(c.x * Float32(255.0) + Float32(0.5))))))
            out.append(UInt8(max(0, min(255, Int(c.y * Float32(255.0) + Float32(0.5))))))
            out.append(UInt8(max(0, min(255, Int(c.z * Float32(255.0) + Float32(0.5))))))
    return out^


# ---------------------------------------------------------------------------
# PCD Parser & Encoder (PCL v0.7 ASCII + Binary)
# ---------------------------------------------------------------------------


def parse_pcd_bytes(data: List[UInt8], name: String = "pcd_scan", max_points: Int = 500000) -> PointCloud:
    """Parses PCL PCD v0.7 (`DATA ascii` or `DATA binary`) point clouds."""
    var cloud = PointCloud(name)
    if len(data) < 16:
        cloud.ok = False
        cloud.error = "PCD buffer too short"
        return cloud^

    var cursor = 0
    var fields = List[String]()
    var sizes = List[Int]()
    var types = List[String]()
    var counts = List[Int]()
    var num_points = 0
    var data_mode = String("")

    while cursor < len(data):
        var lr = _read_header_line(data, cursor)
        if not lr[0]:
            break
        var line = _trim_ws(lr[1])
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        var toks = _split_ws(line)
        if len(toks) < 2:
            continue
        var key = toks[0]
        if key == "FIELDS":
            fields.clear()
            for i in range(1, len(toks)):
                fields.append(toks[i])
        elif key == "SIZE":
            sizes.clear()
            for i in range(1, len(toks)):
                sizes.append(_parse_int_safe(toks[i], 4))
        elif key == "TYPE":
            types.clear()
            for i in range(1, len(toks)):
                types.append(toks[i])
        elif key == "COUNT":
            counts.clear()
            for i in range(1, len(toks)):
                counts.append(max(1, _parse_int_safe(toks[i], 1)))
        elif key == "POINTS":
            num_points = _parse_int_safe(toks[1], 0)
        elif key == "DATA":
            data_mode = toks[1]
            break

    if len(fields) == 0 or data_mode.byte_length() == 0:
        cloud.ok = False
        cloud.error = "Malformed PCD header (missing FIELDS or DATA)"
        return cloud^

    var ix = -1
    var iy = -1
    var iz = -1
    var inx = -1
    var iny = -1
    var inz = -1
    var irgb = -1
    var ir = -1
    var ig = -1
    var ib = -1
    var offsets = List[Int]()
    var stride = 0
    for i in range(len(fields)):
        offsets.append(stride)
        var sz = sizes[i] if i < len(sizes) else 4
        var cnt = counts[i] if i < len(counts) else 1
        stride += sz * cnt
        var fname = fields[i]
        if fname == "x":
            ix = i
        elif fname == "y":
            iy = i
        elif fname == "z":
            iz = i
        elif fname == "normal_x" or fname == "nx":
            inx = i
        elif fname == "normal_y" or fname == "ny":
            iny = i
        elif fname == "normal_z" or fname == "nz":
            inz = i
        elif fname == "rgb" or fname == "rgba":
            irgb = i
        elif fname == "r" or fname == "red":
            ir = i
        elif fname == "g" or fname == "green":
            ig = i
        elif fname == "b" or fname == "blue":
            ib = i

    if ix < 0 or iy < 0 or iz < 0:
        cloud.ok = False
        cloud.error = "PCD FIELDS missing x/y/z"
        return cloud^

    cloud.has_normals = inx >= 0 and iny >= 0 and inz >= 0
    cloud.has_colors = irgb >= 0 or (ir >= 0 and ig >= 0 and ib >= 0)
    var limit = min(num_points if num_points > 0 else max_points, max(1, max_points))

    if data_mode == "ascii":
        var read_n = 0
        while cursor < len(data) and read_n < limit:
            var lr = _read_header_line(data, cursor)
            if not lr[0]:
                break
            var toks = _split_ws(lr[1])
            if len(toks) < len(fields):
                continue
            var px = _parse_f32_safe(toks[ix])
            var py = _parse_f32_safe(toks[iy])
            var pz = _parse_f32_safe(toks[iz])
            var nrm = Vec3(0.0, 1.0, 0.0)
            if cloud.has_normals:
                nrm = Vec3(
                    _parse_f32_safe(toks[inx]),
                    _parse_f32_safe(toks[iny]),
                    _parse_f32_safe(toks[inz]),
                ).normalized()
            var col = Vec3(0.75, 0.78, 0.82)
            if irgb >= 0:
                var packed = UInt32(_parse_int_safe(toks[irgb], 0))
                if irgb < len(types) and types[irgb] == "F":
                    packed = bitcast[DType.uint32](_parse_f32_safe(toks[irgb]))
                col = Vec3(
                    Float32((packed >> UInt32(16)) & UInt32(0xFF)) / Float32(255.0),
                    Float32((packed >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0),
                    Float32(packed & UInt32(0xFF)) / Float32(255.0),
                )
            elif ir >= 0 and ig >= 0 and ib >= 0:
                var cr = _parse_f32_safe(toks[ir])
                var cg = _parse_f32_safe(toks[ig])
                var cb = _parse_f32_safe(toks[ib])
                if cr > Float32(1.0) or cg > Float32(1.0) or cb > Float32(1.0):
                    cr /= Float32(255.0)
                    cg /= Float32(255.0)
                    cb /= Float32(255.0)
                col = Vec3(cr, cg, cb)
            cloud.append_point(Vec3(px, py, pz), nrm, col)
            read_n += 1
    elif data_mode == "binary":
        if stride <= 0:
            cloud.ok = False
            cloud.error = "Invalid binary PCD stride"
            return cloud^
        for _ in range(limit):
            if cursor + stride > len(data):
                break
            var px = (
                Float32(_read_f64_le(data, cursor + offsets[ix]))
                if (ix < len(sizes) and sizes[ix] == 8)
                else _read_f32_le(data, cursor + offsets[ix])
            )
            var py = (
                Float32(_read_f64_le(data, cursor + offsets[iy]))
                if (iy < len(sizes) and sizes[iy] == 8)
                else _read_f32_le(data, cursor + offsets[iy])
            )
            var pz = (
                Float32(_read_f64_le(data, cursor + offsets[iz]))
                if (iz < len(sizes) and sizes[iz] == 8)
                else _read_f32_le(data, cursor + offsets[iz])
            )
            var nrm = Vec3(0.0, 1.0, 0.0)
            if cloud.has_normals:
                nrm = Vec3(
                    _read_f32_le(data, cursor + offsets[inx]),
                    _read_f32_le(data, cursor + offsets[iny]),
                    _read_f32_le(data, cursor + offsets[inz]),
                ).normalized()
            var col = Vec3(0.75, 0.78, 0.82)
            if irgb >= 0:
                var packed = _read_u32_le(data, cursor + offsets[irgb])
                col = Vec3(
                    Float32((packed >> UInt32(16)) & UInt32(0xFF)) / Float32(255.0),
                    Float32((packed >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0),
                    Float32(packed & UInt32(0xFF)) / Float32(255.0),
                )
            if isfinite(px) and isfinite(py) and isfinite(pz):
                cloud.append_point(Vec3(px, py, pz), nrm, col)
            cursor += stride
    else:
        cloud.ok = False
        cloud.error = "Unsupported PCD DATA mode: " + data_mode
        return cloud^

    cloud.recompute_bounds()
    if cloud.count() == 0:
        cloud.ok = False
        cloud.error = "No valid points decoded from PCD"
    return cloud^


def encode_pcd_ascii(cloud: PointCloud) -> String:
    var out = String("# .PCD v0.7 - Flint Pure-Mojo PointCloud\nVERSION 0.7\n")
    if cloud.has_normals and cloud.has_colors:
        out += "FIELDS x y z normal_x normal_y normal_z rgb\nSIZE 4 4 4 4 4 4 4\nTYPE F F F F F F U\nCOUNT 1 1 1 1 1 1 1\n"
    elif cloud.has_normals:
        out += "FIELDS x y z normal_x normal_y normal_z\nSIZE 4 4 4 4 4 4\nTYPE F F F F F F\nCOUNT 1 1 1 1 1 1\n"
    elif cloud.has_colors:
        out += "FIELDS x y z rgb\nSIZE 4 4 4 4\nTYPE F F F U\nCOUNT 1 1 1 1\n"
    else:
        out += "FIELDS x y z\nSIZE 4 4 4\nTYPE F F F\nCOUNT 1 1 1\n"
    var n = cloud.count()
    out += "WIDTH " + String(n) + "\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS " + String(n) + "\nDATA ascii\n"
    for i in range(n):
        var p = cloud.positions[i]
        out += String(Float64(p.x)) + " " + String(Float64(p.y)) + " " + String(Float64(p.z))
        if cloud.has_normals:
            var nm = cloud.normals[i] if i < len(cloud.normals) else Vec3(0.0, 1.0, 0.0)
            out += " " + String(Float64(nm.x)) + " " + String(Float64(nm.y)) + " " + String(Float64(nm.z))
        if cloud.has_colors:
            var c = cloud.colors[i] if i < len(cloud.colors) else Vec3(0.75, 0.78, 0.82)
            var r = UInt32(max(0, min(255, Int(c.x * Float32(255.0) + Float32(0.5)))))
            var g = UInt32(max(0, min(255, Int(c.y * Float32(255.0) + Float32(0.5)))))
            var b = UInt32(max(0, min(255, Int(c.z * Float32(255.0) + Float32(0.5)))))
            var packed = (r << UInt32(16)) | (g << UInt32(8)) | b
            out += " " + String(Int(packed))
        out += "\n"
    return out^


# ---------------------------------------------------------------------------
# Area-Weighted Mesh-to-PointCloud Sampler
# ---------------------------------------------------------------------------


def point_cloud_from_mesh(
    mesh: NativeMesh,
    target_points: Int = 4096,
    seed: UInt64 = 1337,
) -> PointCloud:
    """Deterministically samples surface points, normals, and colors from any `NativeMesh`."""
    var cloud = PointCloud(mesh.name if mesh.name.byte_length() > 0 else "mesh_scan")
    cloud.has_normals = True
    cloud.has_colors = True
    var n_verts = len(mesh.positions) // 3
    var n_tris = len(mesh.indices) // 3
    if n_verts <= 0 or n_tris <= 0 or target_points <= 0:
        cloud.ok = False
        cloud.error = "Mesh has zero triangles"
        return cloud^

    var cdf = List[Float64](capacity=n_tris)
    var total_area = Float64(0.0)
    for t in range(n_tris):
        var i0 = mesh.indices[t * 3]
        var i1 = mesh.indices[t * 3 + 1]
        var i2 = mesh.indices[t * 3 + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
            cdf.append(total_area)
            continue
        var v0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var v1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var v2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var area = Float64((v1 - v0).cross(v2 - v0).length()) * 0.5
        total_area += area
        cdf.append(total_area)

    if total_area <= 1e-12:
        cloud.ok = False
        cloud.error = "Mesh has zero surface area"
        return cloud^

    var base_r = Float32((mesh.base_color >> UInt32(16)) & UInt32(0xFF)) / Float32(255.0)
    var base_g = Float32((mesh.base_color >> UInt32(8)) & UInt32(0xFF)) / Float32(255.0)
    var base_b = Float32(mesh.base_color & UInt32(0xFF)) / Float32(255.0)
    if base_r + base_g + base_b < Float32(0.01):
        base_r = Float32(0.76)
        base_g = Float32(0.79)
        base_b = Float32(0.84)
    var has_vcol = len(mesh.colors) >= n_verts * 4
    var has_vnrm = len(mesh.normals) >= n_verts * 3

    var rng = seed if seed != 0 else UInt64(1337)
    for _ in range(target_points):
        var u = Float64(_lcg_f32(rng)) * total_area
        var lo = 0
        var hi = n_tris - 1
        while lo < hi:
            var mid = (lo + hi) // 2
            if cdf[mid] < u:
                lo = mid + 1
            else:
                hi = mid
        var t = lo
        var i0 = mesh.indices[t * 3]
        var i1 = mesh.indices[t * 3 + 1]
        var i2 = mesh.indices[t * 3 + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_verts or i1 >= n_verts or i2 >= n_verts:
            continue
        var r1 = sqrt(_lcg_f32(rng))
        var r2 = _lcg_f32(rng)
        var w0 = Float32(1.0) - r1
        var w1 = r1 * (Float32(1.0) - r2)
        var w2 = r1 * r2
        var v0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var v1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var v2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var p = v0 * w0 + v1 * w1 + v2 * w2
        var nrm = (v1 - v0).cross(v2 - v0).normalized()
        if has_vnrm:
            var n0 = Vec3(mesh.normals[i0 * 3], mesh.normals[i0 * 3 + 1], mesh.normals[i0 * 3 + 2])
            var n1 = Vec3(mesh.normals[i1 * 3], mesh.normals[i1 * 3 + 1], mesh.normals[i1 * 3 + 2])
            var n2 = Vec3(mesh.normals[i2 * 3], mesh.normals[i2 * 3 + 1], mesh.normals[i2 * 3 + 2])
            var interp = n0 * w0 + n1 * w1 + n2 * w2
            if interp.length_squared() > Float32(1e-6):
                nrm = interp.normalized()
        var col = Vec3(base_r, base_g, base_b)
        if has_vcol:
            var c0 = Vec3(Float32(mesh.colors[i0 * 4]), Float32(mesh.colors[i0 * 4 + 1]), Float32(mesh.colors[i0 * 4 + 2])) * (Float32(1.0) / Float32(255.0))
            var c1 = Vec3(Float32(mesh.colors[i1 * 4]), Float32(mesh.colors[i1 * 4 + 1]), Float32(mesh.colors[i1 * 4 + 2])) * (Float32(1.0) / Float32(255.0))
            var c2 = Vec3(Float32(mesh.colors[i2 * 4]), Float32(mesh.colors[i2 * 4 + 1]), Float32(mesh.colors[i2 * 4 + 2])) * (Float32(1.0) / Float32(255.0))
            col = c0 * w0 + c1 * w1 + c2 * w2
        cloud.append_point(p, nrm, col)

    cloud.recompute_bounds()
    return cloud^


# ---------------------------------------------------------------------------
# Built-In Deterministic Scan Demos
# ---------------------------------------------------------------------------


def _sample_quad_points(
    mut cloud: PointCloud,
    origin: Vec3,
    u_vec: Vec3,
    v_vec: Vec3,
    normal: Vec3,
    color: Vec3,
    nu: Int,
    nv: Int,
    noise_m: Float32,
    mut rng: UInt64,
    hole_u0: Float32 = Float32(-1.0),
    hole_u1: Float32 = Float32(-1.0),
    hole_v0: Float32 = Float32(-1.0),
    hole_v1: Float32 = Float32(-1.0),
):
    var n = normal.normalized()
    for iu in range(nu):
        var fu = (Float32(iu) + Float32(0.5)) / Float32(max(1, nu))
        for iv in range(nv):
            var fv = (Float32(iv) + Float32(0.5)) / Float32(max(1, nv))
            if hole_u1 > hole_u0 and hole_v1 > hole_v0:
                if fu >= hole_u0 and fu <= hole_u1 and fv >= hole_v0 and fv <= hole_v1:
                    continue
            var jitter = (_lcg_f32(rng) - Float32(0.5)) * Float32(2.0) * noise_m
            var p = origin + u_vec * fu + v_vec * fv + n * jitter
            var shade = Float32(0.92) + Float32(0.14) * _lcg_f32(rng)
            var c = Vec3(
                min(Float32(1.0), color.x * shade),
                min(Float32(1.0), color.y * shade),
                min(Float32(1.0), color.z * shade),
            )
            cloud.append_point(p, n, c)


def demo_gabled_building_cloud(noise_m: Float32 = Float32(0.004)) -> PointCloud:
    """Deterministic 6m x 4m x 3.8m gabled building scan with doorway, window, and pitched roof."""
    var cloud = PointCloud("gabled_building")
    cloud.has_normals = True
    cloud.has_colors = True
    var rng = UInt64(104729)
    var wall_col = Vec3(0.78, 0.74, 0.68)
    var roof_col = Vec3(0.56, 0.28, 0.22)
    var ground_col = Vec3(0.45, 0.48, 0.42)

    # Ground pad (8m x 6m at y=0)
    _sample_quad_points(cloud, Vec3(-4.0, 0.0, -3.0), Vec3(8.0, 0.0, 0.0), Vec3(0.0, 0.0, 6.0), Vec3(0.0, 1.0, 0.0), ground_col, 24, 18, noise_m, rng)
    # Front wall (z=+2.0, x in [-3,3], y in [0, 2.6]) with doorway opening
    _sample_quad_points(cloud, Vec3(-3.0, 0.0, 2.0), Vec3(6.0, 0.0, 0.0), Vec3(0.0, 2.6, 0.0), Vec3(0.0, 0.0, 1.0), wall_col, 28, 14, noise_m, rng, Float32(0.42), Float32(0.58), Float32(0.0), Float32(0.78))
    # Back wall (z=-2.0) with window opening
    _sample_quad_points(cloud, Vec3(-3.0, 0.0, -2.0), Vec3(6.0, 0.0, 0.0), Vec3(0.0, 2.6, 0.0), Vec3(0.0, 0.0, -1.0), wall_col, 28, 14, noise_m, rng, Float32(0.35), Float32(0.65), Float32(0.38), Float32(0.74))
    # Left & Right walls (x=-3.0, x=+3.0)
    _sample_quad_points(cloud, Vec3(-3.0, 0.0, -2.0), Vec3(0.0, 0.0, 4.0), Vec3(0.0, 2.6, 0.0), Vec3(-1.0, 0.0, 0.0), wall_col, 20, 14, noise_m, rng)
    _sample_quad_points(cloud, Vec3(3.0, 0.0, -2.0), Vec3(0.0, 0.0, 4.0), Vec3(0.0, 2.6, 0.0), Vec3(1.0, 0.0, 0.0), wall_col, 20, 14, noise_m, rng)
    # Pitched roof front slope: z=+2.0,y=2.6 -> z=0.0,y=3.8
    var n_front_roof = Vec3(0.0, 2.0, 1.2).normalized()
    _sample_quad_points(cloud, Vec3(-3.1, 2.6, 2.1), Vec3(6.2, 0.0, 0.0), Vec3(0.0, 1.2, -2.1), n_front_roof, roof_col, 28, 14, noise_m, rng)
    # Pitched roof back slope: z=-2.0,y=2.6 -> z=0.0,y=3.8
    var n_back_roof = Vec3(0.0, 2.0, -1.2).normalized()
    _sample_quad_points(cloud, Vec3(-3.1, 2.6, -2.1), Vec3(6.2, 0.0, 0.0), Vec3(0.0, 1.2, 2.1), n_back_roof, roof_col, 28, 14, noise_m, rng)

    cloud.recompute_bounds()
    return cloud^


def demo_room_scan_cloud(noise_m: Float32 = Float32(0.003)) -> PointCloud:
    """Deterministic 5m x 4m x 2.8m interior room scan with floor, 4 walls, doorway, and equipment crate."""
    var cloud = PointCloud("room_scan")
    cloud.has_normals = True
    cloud.has_colors = True
    var rng = UInt64(224737)
    var floor_col = Vec3(0.58, 0.50, 0.42)
    var wall_col = Vec3(0.84, 0.84, 0.80)
    var crate_col = Vec3(0.32, 0.54, 0.72)

    # Floor (5m x 4m at y=0)
    _sample_quad_points(cloud, Vec3(-2.5, 0.0, -2.0), Vec3(5.0, 0.0, 0.0), Vec3(0.0, 0.0, 4.0), Vec3(0.0, 1.0, 0.0), floor_col, 26, 22, noise_m, rng)
    # North wall (z=-2.0, facing +Z)
    _sample_quad_points(cloud, Vec3(-2.5, 0.0, -2.0), Vec3(5.0, 0.0, 0.0), Vec3(0.0, 2.8, 0.0), Vec3(0.0, 0.0, 1.0), wall_col, 26, 15, noise_m, rng)
    # South wall (z=+2.0, facing -Z) with doorway notch
    _sample_quad_points(cloud, Vec3(-2.5, 0.0, 2.0), Vec3(5.0, 0.0, 0.0), Vec3(0.0, 2.8, 0.0), Vec3(0.0, 0.0, -1.0), wall_col, 26, 15, noise_m, rng, Float32(0.40), Float32(0.60), Float32(0.0), Float32(0.75))
    # West & East walls
    _sample_quad_points(cloud, Vec3(-2.5, 0.0, -2.0), Vec3(0.0, 0.0, 4.0), Vec3(0.0, 2.8, 0.0), Vec3(1.0, 0.0, 0.0), wall_col, 20, 15, noise_m, rng)
    _sample_quad_points(cloud, Vec3(2.5, 0.0, -2.0), Vec3(0.0, 0.0, 4.0), Vec3(0.0, 2.8, 0.0), Vec3(-1.0, 0.0, 0.0), wall_col, 20, 15, noise_m, rng)
    # Equipment cabinet inside room (1.2m x 0.9m x 0.8m at x=0.8, z=-0.6)
    _sample_quad_points(cloud, Vec3(0.2, 0.9, -1.0), Vec3(1.2, 0.0, 0.0), Vec3(0.0, 0.0, 0.8), Vec3(0.0, 1.0, 0.0), crate_col, 12, 10, noise_m, rng)
    _sample_quad_points(cloud, Vec3(0.2, 0.0, -0.2), Vec3(1.2, 0.0, 0.0), Vec3(0.0, 0.9, 0.0), Vec3(0.0, 0.0, 1.0), crate_col, 12, 10, noise_m, rng)
    _sample_quad_points(cloud, Vec3(0.2, 0.0, -1.0), Vec3(0.0, 0.0, 0.8), Vec3(0.0, 0.9, 0.0), Vec3(-1.0, 0.0, 0.0), crate_col, 10, 10, noise_m, rng)

    cloud.recompute_bounds()
    return cloud^


def demo_mechanical_bracket_cloud(noise_m: Float32 = Float32(0.0005)) -> PointCloud:
    """Deterministic precision mechanical scan: base plate + vertical flange + cylindrical boss."""
    var cloud = PointCloud("mechanical_bracket")
    cloud.has_normals = True
    cloud.has_colors = True
    var rng = UInt64(350377)
    var metal_col = Vec3(0.68, 0.73, 0.78)
    var boss_col = Vec3(0.82, 0.62, 0.34)

    # Horizontal base plate (0.40m x 0.04m x 0.24m)
    _sample_quad_points(cloud, Vec3(-0.20, 0.04, -0.12), Vec3(0.40, 0.0, 0.0), Vec3(0.0, 0.0, 0.24), Vec3(0.0, 1.0, 0.0), metal_col, 24, 16, noise_m, rng)
    _sample_quad_points(cloud, Vec3(-0.20, 0.0, -0.12), Vec3(0.40, 0.0, 0.0), Vec3(0.0, 0.0, 0.24), Vec3(0.0, -1.0, 0.0), metal_col, 20, 14, noise_m, rng)
    _sample_quad_points(cloud, Vec3(-0.20, 0.0, 0.12), Vec3(0.40, 0.0, 0.0), Vec3(0.0, 0.04, 0.0), Vec3(0.0, 0.0, 1.0), metal_col, 20, 5, noise_m, rng)
    _sample_quad_points(cloud, Vec3(-0.20, 0.0, -0.12), Vec3(0.40, 0.0, 0.0), Vec3(0.0, 0.04, 0.0), Vec3(0.0, 0.0, -1.0), metal_col, 20, 5, noise_m, rng)
    # Cylindrical boss centered at (0.08, 0.04..0.18, 0.0), radius 0.05m
    var r = Float32(0.05)
    var h0 = Float32(0.04)
    var h1 = Float32(0.18)
    for ia in range(36):
        var ang = _TAU * Float32(ia) / Float32(36.0)
        var ca = cos(ang)
        var sa = sin(ang)
        var nrm = Vec3(ca, Float32(0.0), sa)
        for ih in range(12):
            var y = h0 + (h1 - h0) * (Float32(ih) + Float32(0.5)) / Float32(12.0)
            var jit = (_lcg_f32(rng) - Float32(0.5)) * Float32(2.0) * noise_m
            var p = Vec3(Float32(0.08) + ca * (r + jit), y, sa * (r + jit))
            cloud.append_point(p, nrm, boss_col)

    cloud.recompute_bounds()
    return cloud^


def demo_scan_names() -> List[String]:
    var out = List[String]()
    out.append("gabled_building")
    out.append("room_scan")
    out.append("mechanical_bracket")
    return out^


def demo_scan_by_name(name: String) -> PointCloud:
    if name == "room_scan":
        return demo_room_scan_cloud()
    if name == "mechanical_bracket":
        return demo_mechanical_bracket_cloud()
    return demo_gabled_building_cloud()
