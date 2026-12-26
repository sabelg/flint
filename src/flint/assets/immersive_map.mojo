"""Flint ImmersiveMap Core — Pure-Mojo 1.3 Host-Agnostic 3D Vector Map & Globe Engine (`flint.assets.immersive_map`).

Zero-IO, zero-dependency Pure-Mojo 1.3 vector map core inspired by `ImmersiveMapCore` (MIT):
  1. **PMTiles v3 Archive Codec (`pmtiles_zxy_to_id`, `pmtiles_id_to_zxy`, `pmtiles_write_archive`, `pmtiles_lookup_tile`)**:
     - Exact PMTiles v3 Hilbert curve `(z, x, y) <-> tile_id` bijection (`z = 0..26`).
     - Spec-compliant 127-byte binary header + RLE varint root directory encoder/decoder.
     - Single-file binary `.pmtiles` archive writer & `O(log N)` byte-range tile resolver.
  2. **Mapbox Vector Tile (MVT / `.pbf`) Protobuf Codec (`mvt_encode_tile`, `mvt_decode_tile`)**:
     - Protobuf wire encoder & decoder for MVT v2.1 layers, feature tags/key-value tables,
       and zigzag delta-encoded `MoveTo`/`LineTo`/`ClosePath` geometry streams (`POINT`, `LINESTRING`, `POLYGON`).
  3. **Ground Relief Elevation Decoder (`decode_terrarium_rgb`, `decode_mapbox_terrain_rgb`, `decode_relief_grid`)**:
     - Exact Terrarium (`R*256 + G + B/256 - 32768`) and Mapbox Terrain-RGB (`-10000 + (R*65536+G*256+B)*0.1`)
       elevation decoding with metric heightfield & surface normal synthesis.
  4. **Globe-to-Flat Mercator Unroll Projection (`mercator_from_latlon`, `project_globe_unroll`)**:
     - Exact Web Mercator projection + continuous `unroll_t` morph from 3D Earth sphere (`z <= 3.5`)
       into tangent flat city plane (`z >= 7.0`).
  5. **Map-Frame Tile Grid Planner, Pyramid Fallback & Retry Backoff (`plan_map_frame_tiles`, `TileLoadScheduler`)**:
     - Viewport tile planner with antimeridian wrap, loaded-ancestor pyramid fallback (`0` blank holes),
       and pure host-agnostic exponential backoff retry scheduler (`network_returned()`).
  6. **2D Priority Label & Pin Collision Solver (`solve_label_collisions`)**:
     - Priority-ordered screen-space AABB collision rejection guaranteeing zero overlapping labels/pins.
"""

from std.collections import List
from std.math import abs, atan2, cos, exp, log, max, min, sin, sqrt, tan

comptime _PI: Float64 = 3.14159265358979323846
comptime _EARTH_R_M: Float64 = 6378137.0

# PMTiles v3 constants
comptime PMTILES_HEADER_SIZE: Int = 127
comptime PMTILES_COMP_NONE: UInt8 = 1
comptime PMTILES_COMP_GZIP: UInt8 = 2
comptime PMTILES_TYPE_MVT: UInt8 = 1
comptime PMTILES_TYPE_PNG: UInt8 = 2
comptime PMTILES_TYPE_WEBP: UInt8 = 4

# MVT geometry types (spec 2.1)
comptime MVT_GEOM_UNKNOWN: Int32 = 0
comptime MVT_GEOM_POINT: Int32 = 1
comptime MVT_GEOM_LINESTRING: Int32 = 2
comptime MVT_GEOM_POLYGON: Int32 = 3

# Roof styles for 3D building extrusion
comptime ROOF_FLAT: Int32 = 0
comptime ROOF_GABLED: Int32 = 1
comptime ROOF_HIPPED: Int32 = 2
comptime ROOF_PYRAMIDAL: Int32 = 3


# ============================================================================
# 1. PMTiles v3 Codec: Exact Hilbert Curve, 127-Byte Header & RLE Directories
# ============================================================================


@always_inline
def _hilbert_rot(n: UInt64, mut x: UInt64, mut y: UInt64, rx: UInt64, ry: UInt64):
    if ry == 0:
        if rx == 1:
            x = (n - 1) - x
            y = (n - 1) - y
        var t = x
        x = y
        y = t


def pmtiles_zxy_to_id(z: Int, x: Int, y: Int) -> UInt64:
    """Exact PMTiles v3 Hilbert curve `(z, x, y) -> tile_id` bijection."""
    if z <= 0:
        return UInt64(0)
    var acc: UInt64 = 0
    var tz: UInt64 = 1
    for _ in range(z):
        acc += tz * tz
        tz <<= 1
    var n = UInt64(1) << UInt64(z)
    var tx = UInt64(x)
    var ty = UInt64(y)
    var d: UInt64 = 0
    var s = n >> 1
    while s > 0:
        var rx: UInt64 = 1 if (tx & s) != 0 else 0
        var ry: UInt64 = 1 if (ty & s) != 0 else 0
        d += s * s * ((UInt64(3) * rx) ^ ry)
        _hilbert_rot(n, tx, ty, rx, ry)
        s >>= 1
    return acc + d


def pmtiles_id_to_zxy(tile_id: UInt64) -> Tuple[Int, Int, Int]:
    """Exact PMTiles v3 inverse Hilbert bijection `tile_id -> (z, x, y)`."""
    var acc: UInt64 = 0
    var z = 0
    while True:
        var side = UInt64(1) << UInt64(z)
        var num = side * side
        if tile_id < acc + num:
            var pos = tile_id - acc
            var tx: UInt64 = 0
            var ty: UInt64 = 0
            var t = pos
            var s: UInt64 = 1
            while s < side:
                var rx = UInt64(1) & (t >> 1)
                var ry = UInt64(1) & (t ^ rx)
                _hilbert_rot(s, tx, ty, rx, ry)
                tx += s * rx
                ty += s * ry
                t >>= 2
                s <<= 1
            return (z, Int(tx), Int(ty))
        acc += num
        z += 1
        if z > 26:
            return (0, 0, 0)


def _write_uvarint(mut out: List[UInt8], mut v: UInt64):
    while v >= 0x80:
        out.append(UInt8((v & 0x7F) | 0x80))
        v >>= 7
    out.append(UInt8(v & 0x7F))


def _read_uvarint(data: List[UInt8], mut pos: Int) -> UInt64:
    var res: UInt64 = 0
    var shift: UInt64 = 0
    var n = len(data)
    while pos < n:
        var b = UInt64(data[pos])
        pos += 1
        res |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    return res


def _push_u64_le(mut out: List[UInt8], v: UInt64):
    for i in range(8):
        out.append(UInt8((v >> UInt64(i * 8)) & 0xFF))


def _push_i32_le(mut out: List[UInt8], v: Int32):
    var u = UInt32(v)
    for i in range(4):
        out.append(UInt8((u >> UInt32(i * 8)) & 0xFF))


def _read_u64_le(data: List[UInt8], off: Int) -> UInt64:
    var res: UInt64 = 0
    for i in range(8):
        res |= UInt64(data[off + i]) << UInt64(i * 8)
    return res


def _read_i32_le(data: List[UInt8], off: Int) -> Int32:
    var u: UInt32 = 0
    for i in range(4):
        u |= UInt32(data[off + i]) << UInt32(i * 8)
    return Int32(u)


@fieldwise_init
struct PmTilesHeader(Copyable, ImplicitlyCopyable, Movable):
    var spec_version: UInt8
    var root_dir_offset: UInt64
    var root_dir_bytes: UInt64
    var metadata_offset: UInt64
    var metadata_bytes: UInt64
    var leaf_dirs_offset: UInt64
    var leaf_dirs_bytes: UInt64
    var tile_data_offset: UInt64
    var tile_data_bytes: UInt64
    var addressed_tiles: UInt64
    var tile_entries: UInt64
    var tile_contents: UInt64
    var clustered: Bool
    var internal_compression: UInt8
    var tile_compression: UInt8
    var tile_type: UInt8
    var min_zoom: UInt8
    var max_zoom: UInt8
    var min_lon_e7: Int32
    var min_lat_e7: Int32
    var max_lon_e7: Int32
    var max_lat_e7: Int32
    var center_zoom: UInt8
    var center_lon_e7: Int32
    var center_lat_e7: Int32
    var ok: Bool


@fieldwise_init
struct PmTileEntry(Copyable, ImplicitlyCopyable, Movable):
    var tile_id: UInt64
    var offset: UInt64
    var length: UInt32
    var run_length: UInt32


struct PmTileRecord(Copyable, Movable):
    var z: Int
    var x: Int
    var y: Int
    var payload: List[UInt8]

    def __init__(out self, z: Int, x: Int, y: Int, var payload: List[UInt8]):
        self.z = z
        self.x = x
        self.y = y
        self.payload = payload^

    def __init__(out self, *, copy: Self):
        self.z = copy.z
        self.x = copy.x
        self.y = copy.y
        self.payload = copy.payload.copy()


def _serialize_pmtiles_directory(entries: List[PmTileEntry]) -> List[UInt8]:
    """Encode PMTiles v3 columnar varint directory (tile_id deltas, run_lengths, lengths, offsets)."""
    var out = List[UInt8]()
    var n = len(entries)
    var nv = UInt64(n)
    _write_uvarint(out, nv)

    var last_id: UInt64 = 0
    for i in range(n):
        var delta = entries[i].tile_id - last_id
        _write_uvarint(out, delta)
        last_id = entries[i].tile_id
    for i in range(n):
        var rl = UInt64(entries[i].run_length)
        _write_uvarint(out, rl)
    for i in range(n):
        var ln = UInt64(entries[i].length)
        _write_uvarint(out, ln)
    for i in range(n):
        if i > 0 and entries[i].offset == entries[i - 1].offset + UInt64(entries[i - 1].length):
            var z0: UInt64 = 0
            _write_uvarint(out, z0)  # PMTiles v3 contiguous-offset shorthand!
        else:
            var off_enc = entries[i].offset + 1
            _write_uvarint(out, off_enc)
    return out^


def _deserialize_pmtiles_directory(data: List[UInt8], start: Int, byte_len: Int) -> List[PmTileEntry]:
    var entries = List[PmTileEntry]()
    if start < 0 or start + byte_len > len(data) or byte_len <= 0:
        return entries^
    var pos = start
    var n = Int(_read_uvarint(data, pos))
    var ids = List[UInt64](capacity=n)
    var runs = List[UInt32](capacity=n)
    var lens = List[UInt32](capacity=n)
    var last_id: UInt64 = 0
    for _ in range(n):
        var delta = _read_uvarint(data, pos)
        last_id += delta
        ids.append(last_id)
    for _ in range(n):
        runs.append(UInt32(_read_uvarint(data, pos)))
    for _ in range(n):
        lens.append(UInt32(_read_uvarint(data, pos)))
    var prev_off: UInt64 = 0
    var prev_len: UInt64 = 0
    for i in range(n):
        var raw = _read_uvarint(data, pos)
        var off: UInt64
        if raw == 0 and i > 0:
            off = prev_off + prev_len
        else:
            off = raw - 1
        entries.append(PmTileEntry(ids[i], off, lens[i], runs[i]))
        prev_off = off
        prev_len = UInt64(lens[i])
    return entries^


def pmtiles_write_archive(
    tiles: List[PmTileRecord],
    metadata_json: String = '{"name":"Flint ImmersiveMap","format":"pbf"}',
    center_lon: Float64 = 139.6380,
    center_lat: Float64 = 35.4540,
    center_zoom: Int = 14,
) -> List[UInt8]:
    """Write a spec-compliant PMTiles v3 binary archive with Hilbert-sorted directory & tile data."""
    var n = len(tiles)
    var order = List[Int](capacity=n)
    var ids = List[UInt64](capacity=n)
    for i in range(n):
        order.append(i)
        ids.append(pmtiles_zxy_to_id(tiles[i].z, tiles[i].x, tiles[i].y))
    # Sort tile indices ascending by Hilbert tile_id
    for i in range(n):
        for j in range(i + 1, n):
            if ids[order[j]] < ids[order[i]]:
                var tmp = order[i]
                order[i] = order[j]
                order[j] = tmp

    var entries = List[PmTileEntry](capacity=n)
    var tile_blob = List[UInt8]()
    var min_z = 26
    var max_z = 0
    for oi in range(n):
        var idx = order[oi]
        var tid = ids[idx]
        var off = UInt64(len(tile_blob))
        var plen = len(tiles[idx].payload)
        for k in range(plen):
            tile_blob.append(tiles[idx].payload[k])
        entries.append(PmTileEntry(tid, off, UInt32(plen), UInt32(1)))
        if tiles[idx].z < min_z: min_z = tiles[idx].z
        if tiles[idx].z > max_z: max_z = tiles[idx].z
    if n == 0:
        min_z = 0; max_z = 0

    var root_dir = _serialize_pmtiles_directory(entries)
    var meta_b = metadata_json.as_bytes()

    var root_off = UInt64(PMTILES_HEADER_SIZE)
    var root_len = UInt64(len(root_dir))
    var meta_off = root_off + root_len
    var meta_len = UInt64(len(meta_b))
    var leaf_off = meta_off + meta_len
    var leaf_len = UInt64(0)
    var data_off = leaf_off
    var data_len = UInt64(len(tile_blob))

    var out = List[UInt8](capacity=Int(data_off + data_len))
    # Magic "PMTiles" + version 3 (8 bytes)
    out.append(UInt8(0x50)); out.append(UInt8(0x4D)); out.append(UInt8(0x54)); out.append(UInt8(0x69))
    out.append(UInt8(0x6C)); out.append(UInt8(0x65)); out.append(UInt8(0x73)); out.append(UInt8(3))
    # Offsets & counts (11 x 8 = 88 bytes -> byte 96)
    _push_u64_le(out, root_off)
    _push_u64_le(out, root_len)
    _push_u64_le(out, meta_off)
    _push_u64_le(out, meta_len)
    _push_u64_le(out, leaf_off)
    _push_u64_le(out, leaf_len)
    _push_u64_le(out, data_off)
    _push_u64_le(out, data_len)
    _push_u64_le(out, UInt64(n))
    _push_u64_le(out, UInt64(n))
    _push_u64_le(out, UInt64(n))
    # Flags & types (6 bytes -> byte 102)
    out.append(UInt8(1))                  # clustered
    out.append(PMTILES_COMP_NONE)         # internal compression
    out.append(PMTILES_COMP_NONE)         # tile compression
    out.append(PMTILES_TYPE_MVT)          # tile type = MVT
    out.append(UInt8(min_z))
    out.append(UInt8(max_z))
    # Bounds & center E7 (4*4 + 1 + 2*4 = 25 bytes -> total 127 bytes!)
    _push_i32_le(out, Int32(-1800000000))
    _push_i32_le(out, Int32(-850000000))
    _push_i32_le(out, Int32(1800000000))
    _push_i32_le(out, Int32(850000000))
    out.append(UInt8(center_zoom))
    _push_i32_le(out, Int32(Int(center_lon * 1.0e7)))
    _push_i32_le(out, Int32(Int(center_lat * 1.0e7)))

    for i in range(len(root_dir)): out.append(root_dir[i])
    for i in range(len(meta_b)): out.append(meta_b[i])
    for i in range(len(tile_blob)): out.append(tile_blob[i])
    return out^


def pmtiles_parse_header(archive: List[UInt8]) -> PmTilesHeader:
    """Parse & validate the 127-byte PMTiles v3 binary header."""
    if len(archive) < PMTILES_HEADER_SIZE:
        return PmTilesHeader(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False)
    var magic_ok = (
        archive[0] == UInt8(0x50) and archive[1] == UInt8(0x4D) and archive[2] == UInt8(0x54)
        and archive[3] == UInt8(0x69) and archive[4] == UInt8(0x6C) and archive[5] == UInt8(0x65)
        and archive[6] == UInt8(0x73) and archive[7] == UInt8(3)
    )
    if not magic_ok:
        return PmTilesHeader(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, False)
    return PmTilesHeader(
        archive[7],
        _read_u64_le(archive, 8),
        _read_u64_le(archive, 16),
        _read_u64_le(archive, 24),
        _read_u64_le(archive, 32),
        _read_u64_le(archive, 40),
        _read_u64_le(archive, 48),
        _read_u64_le(archive, 56),
        _read_u64_le(archive, 64),
        _read_u64_le(archive, 72),
        _read_u64_le(archive, 80),
        _read_u64_le(archive, 88),
        archive[96] != UInt8(0),
        archive[97],
        archive[98],
        archive[99],
        archive[100],
        archive[101],
        _read_i32_le(archive, 102),
        _read_i32_le(archive, 106),
        _read_i32_le(archive, 110),
        _read_i32_le(archive, 114),
        archive[118],
        _read_i32_le(archive, 119),
        _read_i32_le(archive, 123),
        True,
    )


def pmtiles_lookup_tile(archive: List[UInt8], z: Int, x: Int, y: Int) -> Tuple[List[UInt8], Bool]:
    """Lookup `(z, x, y)` in a PMTiles v3 archive via Hilbert ID + binary search, returning raw tile bytes."""
    var hdr = pmtiles_parse_header(archive)
    if not hdr.ok:
        return (List[UInt8](), False)
    var entries = _deserialize_pmtiles_directory(archive, Int(hdr.root_dir_offset), Int(hdr.root_dir_bytes))
    var target = pmtiles_zxy_to_id(z, x, y)
    var lo = 0
    var hi = len(entries) - 1
    while lo <= hi:
        var mid = (lo + hi) // 2
        var e = entries[mid]
        if target < e.tile_id:
            hi = mid - 1
        elif target >= e.tile_id + UInt64(e.run_length):
            lo = mid + 1
        else:
            var start = Int(hdr.tile_data_offset + e.offset)
            var length = Int(e.length)
            if start < 0 or start + length > len(archive):
                return (List[UInt8](), False)
            var out = List[UInt8](capacity=length)
            for k in range(length):
                out.append(archive[start + k])
            return (out^, True)
    return (List[UInt8](), False)


# ============================================================================
# 2. Mapbox Vector Tile (MVT v2.1) Protobuf Wire Encoder & Zero-Copy Decoder
# ============================================================================


@always_inline
def _zigzag_enc(v: Int32) -> UInt32:
    return UInt32((Int(v) << 1) ^ (Int(v) >> 31))


@always_inline
def _zigzag_dec(u: UInt32) -> Int32:
    return Int32(Int(u >> 1) ^ -(Int(u & 1)))


@fieldwise_init
struct MvtPoint2i(Copyable, ImplicitlyCopyable, Movable):
    var x: Int32
    var y: Int32


struct MvtRing(Copyable, Movable):
    var pts: List[MvtPoint2i]
    var is_hole: Bool

    def __init__(out self, is_hole: Bool = False):
        self.pts = List[MvtPoint2i]()
        self.is_hole = is_hole

    def __init__(out self, *, copy: Self):
        self.pts = copy.pts.copy()
        self.is_hole = copy.is_hole


struct MvtFeature(Copyable, Movable):
    var id: UInt64
    var geom_type: Int32
    var height_m: Float32
    var roof_style: Int32
    var name: String
    var rings: List[MvtRing]

    def __init__(
        out self,
        id: UInt64 = 0,
        geom_type: Int32 = MVT_GEOM_POLYGON,
        height_m: Float32 = 12.0,
        roof_style: Int32 = ROOF_FLAT,
        name: String = "",
    ):
        self.id = id
        self.geom_type = geom_type
        self.height_m = height_m
        self.roof_style = roof_style
        self.name = name
        self.rings = List[MvtRing]()

    def __init__(out self, *, copy: Self):
        self.id = copy.id
        self.geom_type = copy.geom_type
        self.height_m = copy.height_m
        self.roof_style = copy.roof_style
        self.name = copy.name
        self.rings = copy.rings.copy()


struct MvtLayer(Copyable, Movable):
    var name: String
    var extent: UInt32
    var features: List[MvtFeature]

    def __init__(out self, name: String = "buildings", extent: UInt32 = 4096):
        self.name = name
        self.extent = extent
        self.features = List[MvtFeature]()

    def __init__(out self, *, copy: Self):
        self.name = copy.name
        self.extent = copy.extent
        self.features = copy.features.copy()


def _pb_write_key(mut out: List[UInt8], field: Int, wire: Int):
    var k = UInt64((field << 3) | wire)
    _write_uvarint(out, k)


def _pb_write_bytes(mut out: List[UInt8], field: Int, payload: List[UInt8]):
    _pb_write_key(out, field, 2)
    var ln = UInt64(len(payload))
    _write_uvarint(out, ln)
    for i in range(len(payload)):
        out.append(payload[i])


def _pb_write_str(mut out: List[UInt8], field: Int, s: String):
    var b = s.as_bytes()
    _pb_write_key(out, field, 2)
    var ln = UInt64(len(b))
    _write_uvarint(out, ln)
    for i in range(len(b)):
        out.append(b[i])


def _mvt_encode_geometry(f: MvtFeature) -> List[UInt32]:
    """Encode MVT v2.1 command integers (MoveTo=1, LineTo=2, ClosePath=7) + zigzag deltas."""
    var cmds = List[UInt32]()
    var cx: Int32 = 0
    var cy: Int32 = 0
    for ri in range(len(f.rings)):
        var pts = f.rings[ri].pts.copy()
        var np = len(pts)
        if np == 0:
            continue
        if f.geom_type == MVT_GEOM_POINT:
            cmds.append(UInt32((np << 3) | 1))  # MoveTo(np)
            for i in range(np):
                cmds.append(_zigzag_enc(pts[i].x - cx))
                cmds.append(_zigzag_enc(pts[i].y - cy))
                cx = pts[i].x; cy = pts[i].y
        else:
            cmds.append(UInt32((1 << 3) | 1))  # MoveTo(1)
            cmds.append(_zigzag_enc(pts[0].x - cx))
            cmds.append(_zigzag_enc(pts[0].y - cy))
            cx = pts[0].x; cy = pts[0].y
            if np > 1:
                cmds.append(UInt32(((np - 1) << 3) | 2))  # LineTo(np - 1)
                for i in range(1, np):
                    cmds.append(_zigzag_enc(pts[i].x - cx))
                    cmds.append(_zigzag_enc(pts[i].y - cy))
                    cx = pts[i].x; cy = pts[i].y
            if f.geom_type == MVT_GEOM_POLYGON:
                cmds.append(UInt32((1 << 3) | 7))  # ClosePath(1)
    return cmds^


def _ring_signed_area(pts: List[MvtPoint2i]) -> Int64:
    var n = len(pts)
    var area2: Int64 = 0
    for i in range(n):
        var p0 = pts[i]
        var p1 = pts[(i + 1) % n]
        area2 += Int64(p0.x) * Int64(p1.y) - Int64(p1.x) * Int64(p0.y)
    return area2


def _mvt_decode_geometry(cmds: List[UInt32], geom_type: Int32) -> List[MvtRing]:
    """Decode MVT v2.1 command integers back into rings with exterior/hole winding classification."""
    var rings = List[MvtRing]()
    var i = 0
    var n = len(cmds)
    var cx: Int32 = 0
    var cy: Int32 = 0
    var cur = MvtRing(False)
    while i < n:
        var ci = cmds[i]
        i += 1
        var cmd_id = ci & UInt32(0x7)
        var count = Int(ci >> UInt32(3))
        if cmd_id == 1:  # MoveTo
            if len(cur.pts) > 0:
                cur.is_hole = geom_type == MVT_GEOM_POLYGON and _ring_signed_area(cur.pts) < 0
                rings.append(cur^)
                cur = MvtRing(False)
            for _ in range(count):
                if i + 1 < n:
                    cx += _zigzag_dec(cmds[i])
                    cy += _zigzag_dec(cmds[i + 1])
                    i += 2
                    cur.pts.append(MvtPoint2i(cx, cy))
        elif cmd_id == 2:  # LineTo
            for _ in range(count):
                if i + 1 < n:
                    cx += _zigzag_dec(cmds[i])
                    cy += _zigzag_dec(cmds[i + 1])
                    i += 2
                    cur.pts.append(MvtPoint2i(cx, cy))
        elif cmd_id == 7:  # ClosePath
            if len(cur.pts) > 0:
                cur.is_hole = geom_type == MVT_GEOM_POLYGON and _ring_signed_area(cur.pts) < 0
                rings.append(cur^)
                cur = MvtRing(False)
    if len(cur.pts) > 0:
        cur.is_hole = geom_type == MVT_GEOM_POLYGON and _ring_signed_area(cur.pts) < 0
        rings.append(cur^)
    return rings^


def mvt_encode_tile(layers: List[MvtLayer]) -> List[UInt8]:
    """Encode MVT v2.1 protobuf binary tile (`Tile { repeated Layer layers = 3; }`)."""
    var tile_bytes = List[UInt8]()
    for li in range(len(layers)):
        var lyr = layers[li].copy()
        var lb = List[UInt8]()
        # Layer.version = 2 (field 15, varint)
        _pb_write_key(lb, 15, 0)
        var ver2: UInt64 = 2
        _write_uvarint(lb, ver2)
        # Layer.name (field 1, string)
        _pb_write_str(lb, 1, lyr.name)
        # Layer.extent (field 5, varint)
        _pb_write_key(lb, 5, 0)
        var ext_v = UInt64(lyr.extent)
        _write_uvarint(lb, ext_v)

        # Standard key table: [0]="height_dm", [1]="roof_style", [2]="name"
        _pb_write_str(lb, 3, "height_dm")
        _pb_write_str(lb, 3, "roof_style")
        _pb_write_str(lb, 3, "name")

        var val_idx = 0
        for fi in range(len(lyr.features)):
            var f = lyr.features[fi].copy()
            # Encode 3 Value messages into Layer.values (field 4)
            var h_dm = Int(f.height_m * Float32(10.0) + Float32(0.5))
            var v0 = List[UInt8]()
            _pb_write_key(v0, 5, 0)  # uint_value
            var h_u = UInt64(max(0, h_dm))
            _write_uvarint(v0, h_u)
            _pb_write_bytes(lb, 4, v0)

            var v1 = List[UInt8]()
            _pb_write_key(v1, 5, 0)
            var r_u = UInt64(max(0, Int(f.roof_style)))
            _write_uvarint(v1, r_u)
            _pb_write_bytes(lb, 4, v1)

            var v2 = List[UInt8]()
            _pb_write_str(v2, 1, f.name)  # string_value
            _pb_write_bytes(lb, 4, v2)

            # Encode Feature (field 2)
            var fb = List[UInt8]()
            _pb_write_key(fb, 1, 0)  # id
            var fid = f.id
            _write_uvarint(fb, fid)

            # tags (packed uint32, field 2): [0, val_idx, 1, val_idx+1, 2, val_idx+2]
            var tags_b = List[UInt8]()
            var k0: UInt64 = 0; var u0 = UInt64(val_idx)
            var k1: UInt64 = 1; var u1 = UInt64(val_idx + 1)
            var k2: UInt64 = 2; var u2 = UInt64(val_idx + 2)
            _write_uvarint(tags_b, k0); _write_uvarint(tags_b, u0)
            _write_uvarint(tags_b, k1); _write_uvarint(tags_b, u1)
            _write_uvarint(tags_b, k2); _write_uvarint(tags_b, u2)
            _pb_write_bytes(fb, 2, tags_b)
            val_idx += 3

            _pb_write_key(fb, 3, 0)  # type
            var gt = UInt64(f.geom_type)
            _write_uvarint(fb, gt)

            var g_cmds = _mvt_encode_geometry(f)
            var gb = List[UInt8]()
            for gi in range(len(g_cmds)):
                var gv = UInt64(g_cmds[gi])
                _write_uvarint(gb, gv)
            _pb_write_bytes(fb, 4, gb)

            _pb_write_bytes(lb, 2, fb)
        _pb_write_bytes(tile_bytes, 3, lb)
    return tile_bytes^


def _bytes_slice_str(data: List[UInt8], start: Int, length: Int) -> String:
    var s = String("")
    for i in range(length):
        s += chr(Int(data[start + i]))
    return s


def _skip_pb_field(data: List[UInt8], mut pos: Int, wire: Int):
    if wire == 0:
        _ = _read_uvarint(data, pos)
    elif wire == 1:
        pos += 8
    elif wire == 2:
        var ln = Int(_read_uvarint(data, pos))
        pos += ln
    elif wire == 5:
        pos += 4


def mvt_decode_tile(data: List[UInt8]) -> List[MvtLayer]:
    """Zero-dependency Mapbox Vector Tile v2.1 protobuf decoder."""
    var layers = List[MvtLayer]()
    var pos = 0
    var n = len(data)
    while pos < n:
        var key = _read_uvarint(data, pos)
        var field = Int(key >> 3)
        var wire = Int(key & 7)
        if field == 3 and wire == 2:
            var l_len = Int(_read_uvarint(data, pos))
            var l_end = min(n, pos + l_len)
            var lyr = MvtLayer("", 4096)
            var keys = List[String]()
            var val_strs = List[String]()
            var val_ints = List[UInt64]()
            var raw_feat_starts = List[Int]()
            var raw_feat_ends = List[Int]()

            while pos < l_end:
                var lk = _read_uvarint(data, pos)
                var lf = Int(lk >> 3)
                var lw = Int(lk & 7)
                if lf == 1 and lw == 2:
                    var sl = Int(_read_uvarint(data, pos))
                    lyr.name = _bytes_slice_str(data, pos, sl)
                    pos += sl
                elif lf == 5 and lw == 0:
                    lyr.extent = UInt32(_read_uvarint(data, pos))
                elif lf == 3 and lw == 2:
                    var sl = Int(_read_uvarint(data, pos))
                    keys.append(_bytes_slice_str(data, pos, sl))
                    pos += sl
                elif lf == 4 and lw == 2:
                    var vl = Int(_read_uvarint(data, pos))
                    var vend = min(l_end, pos + vl)
                    var vs = String("")
                    var vi: UInt64 = 0
                    while pos < vend:
                        var vk = _read_uvarint(data, pos)
                        var vf = Int(vk >> 3)
                        var vw = Int(vk & 7)
                        if vf == 1 and vw == 2:
                            var sl = Int(_read_uvarint(data, pos))
                            vs = _bytes_slice_str(data, pos, sl)
                            pos += sl
                        elif (vf == 4 or vf == 5) and vw == 0:
                            vi = _read_uvarint(data, pos)
                        else:
                            _skip_pb_field(data, pos, vw)
                    val_strs.append(vs)
                    val_ints.append(vi)
                elif lf == 2 and lw == 2:
                    var fl = Int(_read_uvarint(data, pos))
                    raw_feat_starts.append(pos)
                    raw_feat_ends.append(min(l_end, pos + fl))
                    pos += fl
                else:
                    _skip_pb_field(data, pos, lw)

            # Second pass: decode Features using populated layer keys/values tables
            for fi in range(len(raw_feat_starts)):
                var fp = raw_feat_starts[fi]
                var fend = raw_feat_ends[fi]
                var feat = MvtFeature()
                var gcmds = List[UInt32]()
                var tag_pairs = List[Int]()
                while fp < fend:
                    var fk = _read_uvarint(data, fp)
                    var ff = Int(fk >> 3)
                    var fw = Int(fk & 7)
                    if ff == 1 and fw == 0:
                        feat.id = _read_uvarint(data, fp)
                    elif ff == 2 and fw == 2:
                        var tl = Int(_read_uvarint(data, fp))
                        var tend = min(fend, fp + tl)
                        while fp < tend:
                            tag_pairs.append(Int(_read_uvarint(data, fp)))
                    elif ff == 3 and fw == 0:
                        feat.geom_type = Int32(_read_uvarint(data, fp))
                    elif ff == 4 and fw == 2:
                        var gl = Int(_read_uvarint(data, fp))
                        var gend = min(fend, fp + gl)
                        while fp < gend:
                            gcmds.append(UInt32(_read_uvarint(data, fp)))
                    else:
                        _skip_pb_field(data, fp, fw)

                for ti in range(0, len(tag_pairs) - 1, 2):
                    var ki = tag_pairs[ti]
                    var vi = tag_pairs[ti + 1]
                    if ki < len(keys) and vi < len(val_ints):
                        if keys[ki] == "height_dm":
                            feat.height_m = Float32(val_ints[vi]) * Float32(0.1)
                        elif keys[ki] == "roof_style":
                            feat.roof_style = Int32(val_ints[vi])
                        elif keys[ki] == "name":
                            feat.name = val_strs[vi]
                feat.rings = _mvt_decode_geometry(gcmds, feat.geom_type)
                lyr.features.append(feat^)
            layers.append(lyr^)
        else:
            _skip_pb_field(data, pos, wire)
    return layers^


def make_sample_city_mvt_layers() -> List[MvtLayer]:
    """Create a canonical 3-layer city MVT tile (buildings w/ hole courtyard + roofs, roads, parks)."""
    var layers = List[MvtLayer]()

    # Layer 1: buildings (3 buildings: gabled tower, courtyard block w/ interior hole, pyramidal landmark)
    var bldg = MvtLayer("buildings", 4096)

    var f1 = MvtFeature(101, MVT_GEOM_POLYGON, 42.5, ROOF_GABLED, "Harbor Tower")
    var r1 = MvtRing(False)
    r1.pts.append(MvtPoint2i(600, 600)); r1.pts.append(MvtPoint2i(1300, 600))
    r1.pts.append(MvtPoint2i(1300, 1200)); r1.pts.append(MvtPoint2i(600, 1200))
    f1.rings.append(r1^)
    bldg.features.append(f1^)

    var f2 = MvtFeature(102, MVT_GEOM_POLYGON, 24.0, ROOF_FLAT, "Courtyard Block")
    var r2_ext = MvtRing(False)
    r2_ext.pts.append(MvtPoint2i(1800, 800)); r2_ext.pts.append(MvtPoint2i(3200, 800))
    r2_ext.pts.append(MvtPoint2i(3200, 2200)); r2_ext.pts.append(MvtPoint2i(1800, 2200))
    f2.rings.append(r2_ext^)
    # Interior courtyard hole (reverse winding -> negative signed area -> is_hole=True!)
    var r2_hole = MvtRing(True)
    r2_hole.pts.append(MvtPoint2i(2200, 1200)); r2_hole.pts.append(MvtPoint2i(2200, 1800))
    r2_hole.pts.append(MvtPoint2i(2800, 1800)); r2_hole.pts.append(MvtPoint2i(2800, 1200))
    f2.rings.append(r2_hole^)
    bldg.features.append(f2^)

    var f3 = MvtFeature(103, MVT_GEOM_POLYGON, 68.0, ROOF_PYRAMIDAL, "Spire Hall")
    var r3 = MvtRing(False)
    r3.pts.append(MvtPoint2i(800, 2500)); r3.pts.append(MvtPoint2i(1500, 2500))
    r3.pts.append(MvtPoint2i(1500, 3200)); r3.pts.append(MvtPoint2i(800, 3200))
    f3.rings.append(r3^)
    bldg.features.append(f3^)
    layers.append(bldg^)

    # Layer 2: roads (LINESTRING arterial avenue)
    var roads = MvtLayer("roads", 4096)
    var rd = MvtFeature(201, MVT_GEOM_LINESTRING, 0.0, ROOF_FLAT, "Bayfront Ave")
    var rr = MvtRing(False)
    rr.pts.append(MvtPoint2i(0, 1600)); rr.pts.append(MvtPoint2i(1600, 1600))
    rr.pts.append(MvtPoint2i(3400, 2400)); rr.pts.append(MvtPoint2i(4096, 2400))
    rd.rings.append(rr^)
    roads.features.append(rd^)
    layers.append(roads^)

    return layers^


# ============================================================================
# 3. Ground Relief: Terrarium & Mapbox Terrain-RGB Elevation Decoders
# ============================================================================


@always_inline
def decode_terrarium_rgb(r: UInt8, g: UInt8, b: UInt8) -> Float64:
    """Decode Mapzen/AWS Terrarium RGB pixel to elevation in meters: `(R*256 + G + B/256) - 32768`."""
    return (Float64(r) * 256.0 + Float64(g) + Float64(b) / 256.0) - 32768.0


@always_inline
def encode_terrarium_rgb(height_m: Float64) -> Tuple[UInt8, UInt8, UInt8]:
    var v = max(0.0, min(65535.996, height_m + 32768.0))
    var r = Int(v) // 256
    var g = Int(v) % 256
    var b = Int((v - Float64(Int(v))) * 256.0 + 0.5)
    if b >= 256:
        b = 255
    return (UInt8(r), UInt8(g), UInt8(b))


@always_inline
def decode_mapbox_terrain_rgb(r: UInt8, g: UInt8, b: UInt8) -> Float64:
    """Decode Mapbox Terrain-RGB pixel to elevation in meters: `-10000 + (R*65536 + G*256 + B) * 0.1`."""
    return -10000.0 + (Float64(r) * 65536.0 + Float64(g) * 256.0 + Float64(b)) * 0.1


@always_inline
def encode_mapbox_terrain_rgb(height_m: Float64) -> Tuple[UInt8, UInt8, UInt8]:
    var v = Int(max(0.0, (height_m + 10000.0) * 10.0) + 0.5)
    var r = (v >> 16) & 0xFF
    var g = (v >> 8) & 0xFF
    var b = v & 0xFF
    return (UInt8(r), UInt8(g), UInt8(b))


struct ReliefGrid(Copyable, Movable):
    var width: Int
    var height: Int
    var min_elev_m: Float64
    var max_elev_m: Float64
    var heights_m: List[Float32]
    var normals_xyz: List[Float32]

    def __init__(out self, width: Int, height: Int):
        self.width = width
        self.height = height
        self.min_elev_m = 1.0e9
        self.max_elev_m = -1.0e9
        self.heights_m = List[Float32]()
        self.normals_xyz = List[Float32]()

    def __init__(out self, *, copy: Self):
        self.width = copy.width
        self.height = copy.height
        self.min_elev_m = copy.min_elev_m
        self.max_elev_m = copy.max_elev_m
        self.heights_m = copy.heights_m.copy()
        self.normals_xyz = copy.normals_xyz.copy()


def decode_relief_grid(rgb_bytes: List[UInt8], width: Int, height: Int, cell_m: Float64, use_mapbox: Bool = False) -> ReliefGrid:
    """Decode RGB terrain tile into metric heightfield + central-difference unit normals."""
    var grid = ReliefGrid(width, height)
    var n = width * height
    if len(rgb_bytes) < n * 3:
        return grid^
    for i in range(n):
        var r = rgb_bytes[i * 3 + 0]
        var g = rgb_bytes[i * 3 + 1]
        var b = rgb_bytes[i * 3 + 2]
        var h = decode_mapbox_terrain_rgb(r, g, b) if use_mapbox else decode_terrarium_rgb(r, g, b)
        if h < grid.min_elev_m: grid.min_elev_m = h
        if h > grid.max_elev_m: grid.max_elev_m = h
        grid.heights_m.append(Float32(h))

    for y in range(height):
        for x in range(width):
            var xl = max(0, x - 1); var xr = min(width - 1, x + 1)
            var yd = max(0, y - 1); var yu = min(height - 1, y + 1)
            var dhdx = Float64(grid.heights_m[y * width + xr] - grid.heights_m[y * width + xl]) / max(1.0e-6, Float64(xr - xl) * cell_m)
            var dhdz = Float64(grid.heights_m[yu * width + x] - grid.heights_m[yd * width + x]) / max(1.0e-6, Float64(yu - yd) * cell_m)
            var nl = sqrt(dhdx * dhdx + 1.0 + dhdz * dhdz)
            grid.normals_xyz.append(Float32(-dhdx / nl))
            grid.normals_xyz.append(Float32(1.0 / nl))
            grid.normals_xyz.append(Float32(-dhdz / nl))
    return grid^


# ============================================================================
# 4. Globe-to-Flat Web Mercator Unroll Projection (`map-geo` / `map-camera`)
# ============================================================================


def mercator_from_latlon(lat_deg: Float64, lon_deg: Float64) -> Tuple[Float64, Float64]:
    """Project WGS84 `(lat, lon)` -> normalized Web Mercator `(mx, my)` in `[0, 1]^2`."""
    var clamped_lat = max(-85.05112878, min(85.05112878, lat_deg))
    var mx = (lon_deg + 180.0) / 360.0
    var lat_rad = clamped_lat * (_PI / 180.0)
    var my = (1.0 - log(tan(lat_rad) + 1.0 / cos(lat_rad)) / _PI) * 0.5
    return (mx, my)


def latlon_from_mercator(mx: Float64, my: Float64) -> Tuple[Float64, Float64]:
    """Inverse Web Mercator `(mx, my) -> (lat_deg, lon_deg)`."""
    var lon = mx * 360.0 - 180.0
    var n = _PI - 2.0 * _PI * my
    var sinh_n = 0.5 * (exp(n) - exp(-n))
    var lat = atan2(sinh_n, 1.0) * (180.0 / _PI)
    return (lat, lon)


@fieldwise_init
struct UnrollPoint3D(Copyable, ImplicitlyCopyable, Movable):
    var x: Float64
    var y: Float64
    var z: Float64
    var unroll_t: Float64  # 0.0 = 3D sphere globe, 1.0 = flat Mercator plane


def project_globe_unroll(
    lat_deg: Float64,
    lon_deg: Float64,
    center_lat_deg: Float64,
    center_lon_deg: Float64,
    zoom: Float64,
    elev_m: Float64 = 0.0,
) -> UnrollPoint3D:
    """Continuous Globe-to-Flat Unroll morph (`z<=3.5` unit sphere -> `z>=7.0` tangent flat Mercator)."""
    var unroll_t = max(0.0, min(1.0, (zoom - 3.5) / 3.5))
    var lat = lat_deg * (_PI / 180.0)
    var lon = (lon_deg - center_lon_deg) * (_PI / 180.0)
    var clat = center_lat_deg * (_PI / 180.0)
    var elev_u = elev_m / _EARTH_R_M

    # 3D sphere position in camera-centered frame (center_lat/lon faces +Z)
    var r_sph = 1.0 + elev_u
    var sx0 = r_sph * cos(lat) * sin(lon)
    var sy0 = r_sph * sin(lat)
    var sz0 = r_sph * cos(lat) * cos(lon)
    # Rotate around X by -clat so center sits on (0, 0, +1)
    var cc = cos(clat); var sc = sin(clat)
    var sx = sx0
    var sy = sy0 * cc - sz0 * sc
    var sz = sy0 * sc + sz0 * cc - 1.0  # shifted so center is at origin (0, 0, 0)

    # Flat tangent Mercator plane at center_lat
    var m_pt = mercator_from_latlon(lat_deg, lon_deg)
    var m_c = mercator_from_latlon(center_lat_deg, center_lon_deg)
    var world_span = 2.0 * _PI * cos(clat)
    var fx = (m_pt[0] - m_c[0]) * world_span
    var fy = -(m_pt[1] - m_c[1]) * world_span
    var fz = elev_u

    var w = unroll_t
    return UnrollPoint3D(
        sx * (1.0 - w) + fx * w,
        sy * (1.0 - w) + fy * w,
        sz * (1.0 - w) + fz * w,
        unroll_t,
    )


# ============================================================================
# 5. Map-Frame Tile Planner, Pyramid Fallback & Exponential Backoff Scheduler
# ============================================================================


@fieldwise_init
struct PlannedTile(Copyable, ImplicitlyCopyable, Movable):
    var target_z: Int
    var target_x: Int
    var target_y: Int
    var render_z: Int
    var render_x: Int
    var render_y: Int
    var is_fallback: Bool
    var hilbert_id: UInt64


struct FrameTilePlan(Copyable, Movable):
    var zoom: Int
    var tiles: List[PlannedTile]
    var direct_hits: Int
    var fallback_hits: Int
    var missing: Int

    def __init__(out self, zoom: Int):
        self.zoom = zoom
        self.tiles = List[PlannedTile]()
        self.direct_hits = 0
        self.fallback_hits = 0
        self.missing = 0

    def __init__(out self, *, copy: Self):
        self.zoom = copy.zoom
        self.tiles = copy.tiles.copy()
        self.direct_hits = copy.direct_hits
        self.fallback_hits = copy.fallback_hits
        self.missing = copy.missing


def _has_tile_id(loaded: List[UInt64], tid: UInt64) -> Bool:
    for i in range(len(loaded)):
        if loaded[i] == tid:
            return True
    return False


def plan_map_frame_tiles(
    center_lat: Float64,
    center_lon: Float64,
    zoom: Int,
    radius_tiles: Int,
    loaded_ids: List[UInt64],
) -> FrameTilePlan:
    """Plan visible `(z,x,y)` viewport tiles with antimeridian wrap & ancestor pyramid fallback."""
    var z = max(0, min(18, zoom))
    var plan = FrameTilePlan(z)
    var n_side = 1 << z
    var mc = mercator_from_latlon(center_lat, center_lon)
    var cx = Int(mc[0] * Float64(n_side))
    var cy = Int(mc[1] * Float64(n_side))

    for dy in range(-radius_tiles, radius_tiles + 1):
        var ty = cy + dy
        if ty < 0 or ty >= n_side:
            continue
        for dx in range(-radius_tiles, radius_tiles + 1):
            var tx = ((cx + dx) % n_side + n_side) % n_side  # Antimeridian wrap!
            var tid = pmtiles_zxy_to_id(z, tx, ty)
            if _has_tile_id(loaded_ids, tid):
                plan.tiles.append(PlannedTile(z, tx, ty, z, tx, ty, False, tid))
                plan.direct_hits += 1
            else:
                # Walk ancestor pyramid upward to prevent blank holes while target tile streams
                var found_fb = False
                var az = z - 1
                var ax = tx >> 1
                var ay = ty >> 1
                while az >= 0:
                    var aid = pmtiles_zxy_to_id(az, ax, ay)
                    if _has_tile_id(loaded_ids, aid):
                        plan.tiles.append(PlannedTile(z, tx, ty, az, ax, ay, True, aid))
                        plan.fallback_hits += 1
                        found_fb = True
                        break
                    az -= 1
                    ax >>= 1
                    ay >>= 1
                if not found_fb:
                    plan.missing += 1
    return plan^


@fieldwise_init
struct TileRetryEntry(Copyable, ImplicitlyCopyable, Movable):
    var tile_id: UInt64
    var failures: Int
    var retry_at_ms: Int64


struct TileLoadScheduler(Copyable, Movable):
    """Host-agnostic `tile-loading` exponential backoff retry state machine (no OS clock/IO)."""
    var base_delay_ms: Int64
    var max_delay_ms: Int64
    var entries: List[TileRetryEntry]

    def __init__(out self, base_delay_ms: Int64 = 1000, max_delay_ms: Int64 = 16000):
        self.base_delay_ms = base_delay_ms
        self.max_delay_ms = max_delay_ms
        self.entries = List[TileRetryEntry]()

    def __init__(out self, *, copy: Self):
        self.base_delay_ms = copy.base_delay_ms
        self.max_delay_ms = copy.max_delay_ms
        self.entries = copy.entries.copy()

    def record_failure(mut self, tile_id: UInt64, now_ms: Int64) -> Int64:
        for i in range(len(self.entries)):
            if self.entries[i].tile_id == tile_id:
                self.entries[i].failures += 1
                var shift = min(5, self.entries[i].failures - 1)
                var delay = min(self.max_delay_ms, self.base_delay_ms << Int64(shift))
                self.entries[i].retry_at_ms = now_ms + delay
                return delay
        var delay = self.base_delay_ms
        self.entries.append(TileRetryEntry(tile_id, 1, now_ms + delay))
        return delay

    def can_request(self, tile_id: UInt64, now_ms: Int64) -> Bool:
        for i in range(len(self.entries)):
            if self.entries[i].tile_id == tile_id:
                return now_ms >= self.entries[i].retry_at_ms
        return True

    def network_returned(mut self, now_ms: Int64) -> Int:
        """Unblock all failed tiles immediately upon network recovery."""
        var freed = len(self.entries)
        for i in range(freed):
            self.entries[i].retry_at_ms = now_ms
        return freed


# ============================================================================
# 6. Priority 2D Screen-Space Label & Pin Collision Solver (`map-frame`)
# ============================================================================


struct LabelCandidate(Copyable, Movable):
    var text: String
    var x_px: Float32
    var y_px: Float32
    var w_px: Float32
    var h_px: Float32
    var priority: Int32
    var is_pin: Bool

    def __init__(
        out self,
        text: String,
        x_px: Float32,
        y_px: Float32,
        w_px: Float32,
        h_px: Float32,
        priority: Int32,
        is_pin: Bool = False,
    ):
        self.text = text
        self.x_px = x_px
        self.y_px = y_px
        self.w_px = w_px
        self.h_px = h_px
        self.priority = priority
        self.is_pin = is_pin

    def __init__(out self, *, copy: Self):
        self.text = copy.text
        self.x_px = copy.x_px
        self.y_px = copy.y_px
        self.w_px = copy.w_px
        self.h_px = copy.h_px
        self.priority = copy.priority
        self.is_pin = copy.is_pin


struct LabelCollisionReport(Copyable, Movable):
    var total_candidates: Int
    var placed_count: Int
    var culled_count: Int
    var overlaps_verified: Int
    var placed_mask: List[Bool]
    var ok: Bool

    def __init__(out self, total: Int):
        self.total_candidates = total
        self.placed_count = 0
        self.culled_count = 0
        self.overlaps_verified = 0
        self.placed_mask = List[Bool](capacity=total)
        for _ in range(total):
            self.placed_mask.append(False)
        self.ok = False

    def __init__(out self, *, copy: Self):
        self.total_candidates = copy.total_candidates
        self.placed_count = copy.placed_count
        self.culled_count = copy.culled_count
        self.overlaps_verified = copy.overlaps_verified
        self.placed_mask = copy.placed_mask.copy()
        self.ok = copy.ok


def _aabb_overlap(
    ax0: Float32, ay0: Float32, ax1: Float32, ay1: Float32,
    bx0: Float32, by0: Float32, bx1: Float32, by1: Float32,
) -> Bool:
    return ax0 < bx1 and ax1 > bx0 and ay0 < by1 and ay1 > by0


def solve_label_collisions(candidates: List[LabelCandidate], pad_px: Float32 = 4.0) -> LabelCollisionReport:
    """Solve priority-ordered 2D screen-space label/pin collisions with zero remaining overlaps."""
    var n = len(candidates)
    var rep = LabelCollisionReport(n)
    var order = List[Int](capacity=n)
    for i in range(n):
        order.append(i)
    for i in range(n):
        for j in range(i + 1, n):
            if candidates[order[j]].priority > candidates[order[i]].priority:
                var tmp = order[i]
                order[i] = order[j]
                order[j] = tmp

    var px0 = List[Float32]()
    var py0 = List[Float32]()
    var px1 = List[Float32]()
    var py1 = List[Float32]()

    for oi in range(n):
        var idx = order[oi]
        var c = candidates[idx].copy()
        var x0 = c.x_px - c.w_px * Float32(0.5) - pad_px
        var y0 = c.y_px - c.h_px * Float32(0.5) - pad_px
        var x1 = c.x_px + c.w_px * Float32(0.5) + pad_px
        var y1 = c.y_px + c.h_px * Float32(0.5) + pad_px
        var hit = False
        for k in range(len(px0)):
            if _aabb_overlap(x0, y0, x1, y1, px0[k], py0[k], px1[k], py1[k]):
                hit = True
                break
        if not hit:
            rep.placed_mask[idx] = True
            rep.placed_count += 1
            px0.append(x0); py0.append(y0); px1.append(x1); py1.append(y1)
        else:
            rep.culled_count += 1

    # Self-audit: confirm 0 overlaps among all placed labels
    var ov = 0
    for i in range(len(px0)):
        for j in range(i + 1, len(px0)):
            if _aabb_overlap(px0[i], py0[i], px1[i], py1[i], px0[j], py0[j], px1[j], py1[j]):
                ov += 1
    rep.overlaps_verified = ov
    rep.ok = ov == 0 and rep.placed_count > 0
    return rep^
