"""Real-World GIS / MLIT PLATEAU City Importer: WGS84->ENU, GeoJSON, CityGML & 3D Tiles (`flint.assets.city_gis`).

100% Pure Mojo 1.2 (zero GDAL/libxml2/proj C dependencies):
  - Exact WGS84 ellipsoid geodetic projection (`wgs84_to_enu`, `enu_to_wgs84`) mapping
    `(lat_deg, lon_deg, alt_m)` into Flint's local metric Y-up frame (`+X East, +Y Up, -Z North`).
  - Pure-Mojo **GeoJSON** `FeatureCollection` building footprint & height parser (`parse_geojson_buildings`).
  - Pure-Mojo **CityGML / MLIT PLATEAU** XML parser (`parse_citygml_buildings`) reading
    `bldg:Building`, `bldg:measuredHeight`, `bldg:storeysAboveGround`, and `gml:posList`.
  - OGC **3D Tiles** `tileset.json` content URI extractor (`parse_3dtiles_tileset_uris`).
  - Built-in Yokohama Minato Mirai-inspired twilight waterfront city generator
    (`build_yokohama_bay_demo_city`, scalable to 2,559+ buildings).
"""
from std.collections import List
from std.math import abs, atan2, cos, isfinite, max, min, sin, sqrt, tan
from std.memory import bitcast

from flint.assets.glb_native import parse_native_glb_with_rtc
from flint.assets.json import JsonDocument, parse_json
from flint.assets.mesh_builder import MeshBuilder
from flint.assets.model import NativeMesh, NativeModel, NativeNode
from flint.core.math import Mat4, Quat, Vec2, Vec3
from flint.core.transform import trs
from flint.platform.os import parent_directory, read_bytes, real_path


comptime _WGS84_A: Float64 = 6378137.0
comptime _WGS84_F: Float64 = 1.0 / 298.257223563
comptime _WGS84_E2: Float64 = _WGS84_F * (2.0 - _WGS84_F)
comptime _DEG2RAD: Float64 = 0.017453292519943295
comptime _RAD2DEG: Float64 = 57.29577951308232


# ---------------------------------------------------------------------------
# 1. Exact WGS84 Geodetic <-> Local Flint ENU Metric Projection
# ---------------------------------------------------------------------------


def _wgs84_to_ecef(lat_deg: Float64, lon_deg: Float64, alt_m: Float64) -> Tuple[Float64, Float64, Float64]:
    var lat = lat_deg * _DEG2RAD
    var lon = lon_deg * _DEG2RAD
    var sl = sin(lat); var cl = cos(lat)
    var so = sin(lon); var co = cos(lon)
    var n = _WGS84_A / sqrt(1.0 - _WGS84_E2 * sl * sl)
    var x = (n + alt_m) * cl * co
    var y = (n + alt_m) * cl * so
    var z = (n * (1.0 - _WGS84_E2) + alt_m) * sl
    return (x, y, z)


def _ecef_to_wgs84(x: Float64, y: Float64, z: Float64) -> Tuple[Float64, Float64, Float64]:
    var lon = atan2(y, x)
    var p = sqrt(x * x + y * y)
    if p < 1.0e-10 and abs(z) < 1.0e-10:
        return (0.0, 0.0, -_WGS84_A)
    var lat = atan2(z, p * (1.0 - _WGS84_E2))
    # 4 Bowring/Newton iterations for sub-millimeter latitude convergence
    for _ in range(4):
        var s = sin(lat)
        var n = _WGS84_A / sqrt(1.0 - _WGS84_E2 * s * s)
        lat = atan2(z + _WGS84_E2 * n * s, p)
    var sl_f = sin(lat); var cl_f = cos(lat)
    var n_f = _WGS84_A / sqrt(1.0 - _WGS84_E2 * sl_f * sl_f)
    var alt = (p / cl_f - n_f) if abs(cl_f) > 1e-6 else (abs(z) / max(1e-12, abs(sl_f)) - n_f * (1.0 - _WGS84_E2))
    return (lat * _RAD2DEG, lon * _RAD2DEG, alt)


@always_inline
def _ecef_delta_to_enu_f64(
    dx: Float64,
    dy: Float64,
    dz: Float64,
    origin_lat: Float64,
    origin_lon: Float64,
) -> Tuple[Float64, Float64, Float64]:
    var lat0 = origin_lat * _DEG2RAD
    var lon0 = origin_lon * _DEG2RAD
    var sl = sin(lat0); var cl = cos(lat0)
    var so = sin(lon0); var co = cos(lon0)
    var east = -so * dx + co * dy
    var north = -sl * co * dx - sl * so * dy + cl * dz
    var up = cl * co * dx + cl * so * dy + sl * dz
    return (east, up, -north)


def ecef_to_enu_pos(
    ecef_x: Float64,
    ecef_y: Float64,
    ecef_z: Float64,
    origin_lat: Float64,
    origin_lon: Float64,
    origin_alt: Float64 = 0.0,
) -> Vec3:
    """Projects ECEF `(x, y, z)` meters into Flint Y-up ENU meters `(+East, +Up, -North)`."""
    var o = _wgs84_to_ecef(origin_lat, origin_lon, origin_alt)
    var e = _ecef_delta_to_enu_f64(
        ecef_x - o[0], ecef_y - o[1], ecef_z - o[2], origin_lat, origin_lon
    )
    return Vec3(Float32(e[0]), Float32(e[1]), Float32(e[2]))


def ecef_to_enu_dir(
    dx: Float64,
    dy: Float64,
    dz: Float64,
    origin_lat: Float64,
    origin_lon: Float64,
) -> Vec3:
    """Rotates an ECEF direction vector into normalized Flint ENU `(+East, +Up, -North)`."""
    var e = _ecef_delta_to_enu_f64(dx, dy, dz, origin_lat, origin_lon)
    var l2 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2]
    if not isfinite(l2) or l2 <= 1.0e-24:
        return Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
    var inv = 1.0 / sqrt(l2)
    return Vec3(Float32(e[0] * inv), Float32(e[1] * inv), Float32(e[2] * inv))


def wgs84_to_enu(
    lat_deg: Float64,
    lon_deg: Float64,
    alt_m: Float64,
    origin_lat: Float64,
    origin_lon: Float64,
    origin_alt: Float64 = 0.0,
) -> Vec3:
    """Projects WGS84 `(lat, lon, alt)` into Flint Y-up meters: `X = +East, Y = +Up, Z = -North`."""
    var p = _wgs84_to_ecef(lat_deg, lon_deg, alt_m)
    return ecef_to_enu_pos(p[0], p[1], p[2], origin_lat, origin_lon, origin_alt)


def enu_to_wgs84(
    pos_flint: Vec3,
    origin_lat: Float64,
    origin_lon: Float64,
    origin_alt: Float64 = 0.0,
) -> Tuple[Float64, Float64, Float64]:
    """Inverse of `wgs84_to_enu`: maps Flint metric `(east, up, -north)` back to `(lat, lon, alt)`."""
    var east = Float64(pos_flint.x)
    var up = Float64(pos_flint.y)
    var north = Float64(-pos_flint.z)

    var o = _wgs84_to_ecef(origin_lat, origin_lon, origin_alt)
    var lat0 = origin_lat * _DEG2RAD
    var lon0 = origin_lon * _DEG2RAD
    var sl = sin(lat0); var cl = cos(lat0)
    var so = sin(lon0); var co = cos(lon0)

    var x = o[0] + (-so * east - sl * co * north + cl * co * up)
    var y = o[1] + (co * east - sl * so * north + cl * so * up)
    var z = o[2] + (cl * north + sl * up)

    return _ecef_to_wgs84(x, y, z)


# ---------------------------------------------------------------------------
# 2. Urban Dataset Structures
# ---------------------------------------------------------------------------


comptime ROOF_FLAT: Int = 0
comptime ROOF_STEPPED_TOWER: Int = 1
comptime ROOF_SAIL_CURVE: Int = 2


struct CityBuilding(Copyable, Movable):
    var id: String
    var name: String
    var usage: String
    var footprint_xz: List[Vec2]
    var base_y_m: Float32
    var height_m: Float32
    var roof_style: Int
    var stories: Int
    var has_beacon: Bool
    var color_hint: Vec3

    def __init__(
        out self,
        id: String = "bldg_0",
        name: String = "",
        usage: String = "commercial",
        base_y_m: Float32 = Float32(0.0),
        height_m: Float32 = Float32(24.0),
        roof_style: Int = ROOF_FLAT,
        stories: Int = 6,
    ):
        self.id = id
        self.name = name
        self.usage = usage
        self.footprint_xz = List[Vec2]()
        self.base_y_m = base_y_m
        self.height_m = max(Float32(3.0), height_m)
        self.roof_style = roof_style
        self.stories = max(1, stories)
        self.has_beacon = self.height_m >= Float32(60.0)
        self.color_hint = Vec3(0.42, 0.46, 0.54)


struct CityDataset(Copyable, Movable):
    var name: String
    var origin_lat: Float64
    var origin_lon: Float64
    var origin_alt: Float64
    var water_level_m: Float32
    var buildings: List[CityBuilding]

    def __init__(
        out self,
        name: String = "city",
        origin_lat: Float64 = 35.4549,
        origin_lon: Float64 = 139.6314,
        origin_alt: Float64 = 0.0,
    ):
        self.name = name
        self.origin_lat = origin_lat
        self.origin_lon = origin_lon
        self.origin_alt = origin_alt
        self.water_level_m = Float32(0.0)
        self.buildings = List[CityBuilding]()

    def total_footprint_vertices(self) -> Int:
        var s = 0
        for i in range(len(self.buildings)):
            s += len(self.buildings[i].footprint_xz)
        return s


# ---------------------------------------------------------------------------
# 3. Pure-Mojo GeoJSON & 3D Tiles Parsers
# ---------------------------------------------------------------------------


def _parse_json_str(text: String) -> JsonDocument:
    var b = text.as_bytes()
    var buf = List[UInt8](capacity=len(b))
    for i in range(len(b)):
        buf.append(b[i])
    return parse_json(buf)


def parse_geojson_buildings(
    text: String,
    origin_lat: Float64 = 0.0,
    origin_lon: Float64 = 0.0,
    name: String = "geojson_city",
) -> CityDataset:
    """Parses a GeoJSON `FeatureCollection` of Polygon/MultiPolygon building footprints into ENU meters."""
    var ds = CityDataset(name, origin_lat, origin_lon, 0.0)
    var doc = _parse_json_str(text)
    if not doc.valid or doc.root < 0:
        return ds^
    var feats = doc.object_get(doc.root, "features")
    if feats < 0 or doc.nodes[feats].kind != 4:
        return ds^

    var o_lat = origin_lat
    var o_lon = origin_lon
    var auto_origin = (abs(o_lat) < 1e-6 and abs(o_lon) < 1e-6)
    var nf = doc.array_size(feats)

    for fi in range(nf):
        var f = doc.at(feats, fi)
        if f < 0 or doc.nodes[f].kind != 5:
            continue
        var geom = doc.object_get(f, "geometry")
        if geom < 0 or doc.nodes[geom].kind != 5:
            continue
        var gtype = doc.text(doc.object_get(geom, "type"), "")
        var coords = doc.object_get(geom, "coordinates")
        if coords < 0 or doc.nodes[coords].kind != 4 or doc.array_size(coords) == 0:
            continue

        var ring_node = -1
        if gtype == "Polygon":
            ring_node = doc.at(coords, 0)
        elif gtype == "MultiPolygon":
            var poly0 = doc.at(coords, 0)
            if poly0 >= 0 and doc.array_size(poly0) > 0:
                ring_node = doc.at(poly0, 0)
        if ring_node < 0 or doc.nodes[ring_node].kind != 4:
            continue

        var props = doc.object_get(f, "properties")
        var bid = "bldg_" + String(fi)
        var bname = String("")
        var usage = String("commercial")
        var height = Float32(18.0)
        var stories = 5
        if props >= 0 and doc.nodes[props].kind == 5:
            bid = doc.text(doc.object_get(props, "id"), bid)
            bname = doc.text(doc.object_get(props, "name"), "")
            usage = doc.text(doc.object_get(props, "usage"), "commercial")
            var mh = doc.number(doc.object_get(props, "measuredHeight"), -1.0)
            if mh <= 0.0:
                mh = doc.number(doc.object_get(props, "height"), -1.0)
            var lv = doc.integer(doc.object_get(props, "levels"), -1)
            if lv <= 0:
                lv = doc.integer(doc.object_get(props, "storeysAboveGround"), -1)
            if mh > 0.0:
                height = Float32(mh)
                stories = max(1, Int(height / Float32(3.5) + Float32(0.5)))
            elif lv > 0:
                stories = lv
                height = Float32(lv) * Float32(3.5)

        var b = CityBuilding(bid, bname, usage, Float32(0.0), height, ROOF_FLAT, stories)
        var npts = doc.array_size(ring_node)
        for pi in range(npts):
            var pt = doc.at(ring_node, pi)
            if pt < 0 or doc.array_size(pt) < 2:
                continue
            var x_raw = doc.number(doc.at(pt, 0), 0.0)
            var y_raw = doc.number(doc.at(pt, 1), 0.0)
            # GeoJSON coordinates are [lon, lat] when within geographic bounds; otherwise local meters
            var looks_wgs84 = (abs(x_raw) <= 180.0 and abs(y_raw) <= 90.0) and (abs(x_raw) > 1.0 or abs(y_raw) > 1.0)
            if looks_wgs84:
                if auto_origin:
                    o_lon = x_raw
                    o_lat = y_raw
                    ds.origin_lat = o_lat
                    ds.origin_lon = o_lon
                    auto_origin = False
                var enu = wgs84_to_enu(y_raw, x_raw, 0.0, o_lat, o_lon, 0.0)
                b.footprint_xz.append(Vec2(enu.x, enu.z))
            else:
                b.footprint_xz.append(Vec2(Float32(x_raw), Float32(y_raw)))
        # Drop closing duplicate vertex if present
        if len(b.footprint_xz) >= 4:
            var f0 = b.footprint_xz[0]
            var fl = b.footprint_xz[len(b.footprint_xz) - 1]
            if abs(f0.x - fl.x) < Float32(1e-3) and abs(f0.y - fl.y) < Float32(1e-3):
                _ = b.footprint_xz.pop()
        if len(b.footprint_xz) >= 3:
            ds.buildings.append(b^)

    return ds^


def _collect_tileset_uris(doc: JsonDocument, node: Int, mut out: List[String]):
    if node < 0 or node >= len(doc.nodes):
        return
    if doc.nodes[node].kind == 5:
        var content = doc.object_get(node, "content")
        if content >= 0 and doc.nodes[content].kind == 5:
            var uri = doc.text(doc.object_get(content, "uri"), "")
            if uri.byte_length() == 0:
                uri = doc.text(doc.object_get(content, "url"), "")
            if uri.byte_length() > 0:
                out.append(uri)
        var root_n = doc.object_get(node, "root")
        if root_n >= 0:
            _collect_tileset_uris(doc, root_n, out)
        var children = doc.object_get(node, "children")
        if children >= 0 and doc.nodes[children].kind == 4:
            for i in range(doc.array_size(children)):
                _collect_tileset_uris(doc, doc.at(children, i), out)


def parse_3dtiles_tileset_uris(json_text: String) -> List[String]:
    """Extracts all `.b3dm` / `.glb` / child `tileset.json` content URIs from an OGC 3D Tiles manifest."""
    var out = List[String]()
    var doc = _parse_json_str(json_text)
    if doc.valid and doc.root >= 0:
        _collect_tileset_uris(doc, doc.root, out)
    return out^


# ---------------------------------------------------------------------------
# 4. Pure-Mojo CityGML / MLIT PLATEAU XML Building Parser
# ---------------------------------------------------------------------------


def _find_tag_inner(xml: String, open_prefix: String, close_tag: String, start_pos: Int) -> Tuple[Bool, String, Int]:
    var p = xml.find(open_prefix, start_pos)
    if p < 0:
        return (False, "", start_pos)
    var gt = xml.find(">", p + open_prefix.byte_length())
    if gt < 0:
        return (False, "", start_pos)
    var c = xml.find(close_tag, gt + 1)
    if c < 0:
        return (False, "", start_pos)
    var inner = String(xml[byte=gt + 1 : c])
    return (True, inner^, c + close_tag.byte_length())


def _split_floats(text: String) -> List[Float64]:
    var out = List[Float64]()
    var b = text.as_bytes()
    var n = len(b)
    var i = 0
    while i < n:
        while i < n and (b[i] == 32 or b[i] == 9 or b[i] == 10 or b[i] == 13):
            i += 1
        if i >= n:
            break
        var s = i
        while i < n and b[i] != 32 and b[i] != 9 and b[i] != 10 and b[i] != 13:
            i += 1
        var tok = String(text[byte=s:i])
        try:
            out.append(Float64(tok))
        except:
            pass
    return out^


def parse_citygml_buildings(
    xml_text: String,
    origin_lat: Float64 = 0.0,
    origin_lon: Float64 = 0.0,
    name: String = "plateau_citygml",
) -> CityDataset:
    """Parses MLIT PLATEAU CityGML (`bldg:Building`, `bldg:measuredHeight`, `gml:posList`) into ENU meters."""
    var ds = CityDataset(name, origin_lat, origin_lon, 0.0)
    var o_lat = origin_lat
    var o_lon = origin_lon
    var auto_origin = (abs(o_lat) < 1e-6 and abs(o_lon) < 1e-6)
    var cursor = 0
    var b_idx = 0

    while True:
        var blk = _find_tag_inner(xml_text, "<bldg:Building", "</bldg:Building>", cursor)
        if not blk[0]:
            break
        cursor = blk[2]
        var body = blk[1]

        var h_m = Float32(15.0)
        var mh = _find_tag_inner(body, "<bldg:measuredHeight", "</bldg:measuredHeight>", 0)
        if mh[0]:
            var vals = _split_floats(mh[1])
            if len(vals) > 0 and vals[0] > 0.5:
                h_m = Float32(vals[0])

        var stories = max(1, Int(h_m / Float32(3.5) + Float32(0.5)))
        var st = _find_tag_inner(body, "<bldg:storeysAboveGround", "</bldg:storeysAboveGround>", 0)
        if st[0]:
            var svals = _split_floats(st[1])
            if len(svals) > 0 and svals[0] >= 1.0:
                stories = Int(svals[0] + 0.5)

        var pl = _find_tag_inner(body, "<gml:posList", "</gml:posList>", 0)
        if not pl[0]:
            continue
        var nums = _split_floats(pl[1])
        var n_triples = len(nums) // 3
        if n_triples < 3:
            continue

        var b = CityBuilding("plateau_" + String(b_idx), "", "urban", Float32(0.0), h_m, ROOF_FLAT, stories)
        for ti in range(n_triples):
            var a = nums[ti * 3]
            var c = nums[ti * 3 + 1]
            var alt = nums[ti * 3 + 2]
            # PLATEAU CityGML posList uses WGS84 (lat, lon, alt) order
            var looks_wgs84 = (abs(a) <= 90.0 and abs(c) <= 180.0) and (abs(a) > 1.0 or abs(c) > 1.0)
            if looks_wgs84:
                if auto_origin:
                    o_lat = a
                    o_lon = c
                    ds.origin_lat = o_lat
                    ds.origin_lon = o_lon
                    auto_origin = False
                var enu = wgs84_to_enu(a, c, alt, o_lat, o_lon, 0.0)
                b.footprint_xz.append(Vec2(enu.x, enu.z))
            else:
                b.footprint_xz.append(Vec2(Float32(a), Float32(c)))

        if len(b.footprint_xz) >= 4:
            var f0 = b.footprint_xz[0]
            var fl = b.footprint_xz[len(b.footprint_xz) - 1]
            if abs(f0.x - fl.x) < Float32(1e-3) and abs(f0.y - fl.y) < Float32(1e-3):
                _ = b.footprint_xz.pop()
        if len(b.footprint_xz) >= 3:
            ds.buildings.append(b^)
            b_idx += 1

    return ds^


# ---------------------------------------------------------------------------
# 5. Built-In Yokohama Minato Mirai-Inspired Waterfront Skyline Dataset
# ---------------------------------------------------------------------------


def _make_rect_bldg(
    id: String,
    name: String,
    cx: Float32,
    cz: Float32,
    w: Float32,
    d: Float32,
    h: Float32,
    roof_style: Int = ROOF_FLAT,
    col: Vec3 = Vec3(0.40, 0.44, 0.52),
) -> CityBuilding:
    var b = CityBuilding(id, name, "waterfront", Float32(0.0), h, roof_style, max(1, Int(h / Float32(3.6))))
    b.color_hint = col
    var hw = w * Float32(0.5)
    var hd = d * Float32(0.5)
    b.footprint_xz.append(Vec2(cx - hw, cz - hd))
    b.footprint_xz.append(Vec2(cx + hw, cz - hd))
    b.footprint_xz.append(Vec2(cx + hw, cz + hd))
    b.footprint_xz.append(Vec2(cx - hw, cz + hd))
    return b^


def build_yokohama_bay_demo_city(building_count: Int = 256) -> CityDataset:
    """Generates a real-scale Yokohama Minato Mirai-inspired twilight waterfront skyline (up to 2,559+ buildings)."""
    var ds = CityDataset("yokohama_minato_mirai_demo", 35.4549, 139.6314, 0.0)
    ds.water_level_m = Float32(0.0)

    # Hero Waterfront Landmarks along Z <= -80m (bay water sits in Z > -30m toward +Z camera!)
    # 1. Landmark-style 296m tapered tower
    ds.buildings.append(_make_rect_bldg("LM_01", "Bay Landmark Tower", -135.0, -210.0, 56.0, 56.0, 296.0, ROOF_STEPPED_TOWER, Vec3(0.46, 0.50, 0.58)))
    # 2. Queen's Square-style stepped trio
    ds.buildings.append(_make_rect_bldg("QS_01", "Harbor Tower A", -45.0, -195.0, 42.0, 34.0, 172.0, ROOF_STEPPED_TOWER, Vec3(0.42, 0.48, 0.56)))
    ds.buildings.append(_make_rect_bldg("QS_02", "Harbor Tower B", 5.0, -200.0, 38.0, 32.0, 138.0, ROOF_STEPPED_TOWER, Vec3(0.42, 0.48, 0.56)))
    ds.buildings.append(_make_rect_bldg("QS_03", "Harbor Tower C", 52.0, -205.0, 36.0, 30.0, 109.0, ROOF_FLAT, Vec3(0.42, 0.48, 0.56)))
    # 3. InterContinental-style sail hotel on the right headland
    ds.buildings.append(_make_rect_bldg("IC_01", "Grand Sail Hotel", 245.0, -165.0, 68.0, 30.0, 140.0, ROOF_SAIL_CURVE, Vec3(0.56, 0.58, 0.64)))
    # 4. Red Brick waterfront pavilions
    ds.buildings.append(_make_rect_bldg("RB_01", "Red Brick Pier 1", -110.0, -85.0, 48.0, 22.0, 16.0, ROOF_FLAT, Vec3(0.62, 0.22, 0.18)))
    ds.buildings.append(_make_rect_bldg("RB_02", "Red Brick Pier 2", -45.0, -82.0, 48.0, 22.0, 16.0, ROOF_FLAT, Vec3(0.62, 0.22, 0.18)))

    # Fill dense urban blocks inland (Z = -260 .. -850m, X = -550 .. +550m) deterministically
    var target = max(7, building_count)
    var idx = 0
    while len(ds.buildings) < target:
        var h1 = (UInt32(idx) * UInt32(2654435761)) ^ UInt32(0x9E3779B9)
        var h2 = (UInt32(idx + 17) * UInt32(2246822519)) ^ UInt32(0x85EBCA6B)
        var h3 = (UInt32(idx + 53) * UInt32(3266489917)) ^ UInt32(0xC2B2AE35)
        var fx = Float32(h1 & 1023) / Float32(1023.0)
        var fz = Float32(h2 & 1023) / Float32(1023.0)
        var fh = Float32(h3 & 1023) / Float32(1023.0)

        var cx = Float32(-520.0) + fx * Float32(1040.0)
        var cz = Float32(-140.0) - fz * Float32(620.0)
        var bw = Float32(14.0) + Float32((h1 >> 10) & 31)
        var bd = Float32(14.0) + Float32((h2 >> 10) & 31)
        # Cluster mid-to-high-rise towers near waterfront center, mid-rise inland
        var dist_center = abs(cx) / Float32(520.0)
        var bh = Float32(14.0) + (Float32(1.0) - dist_center * Float32(0.55)) * fh * fh * Float32(145.0)
        ds.buildings.append(_make_rect_bldg("BLK_" + String(idx), "", cx, cz, bw, bd, bh))
        idx += 1

    return ds^


# ---------------------------------------------------------------------------
# 6. OGC 3D Tiles `.b3dm` Binary Unwrapper/Packer & CityGML LOD2 Surfaces
# ---------------------------------------------------------------------------


@always_inline
def _read_u32_le(data: List[UInt8], off: Int) -> Int:
    return (
        Int(data[off])
        | (Int(data[off + 1]) << 8)
        | (Int(data[off + 2]) << 16)
        | (Int(data[off + 3]) << 24)
    )


@always_inline
def _append_u32_le(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


def pack_b3dm(
    glb_bytes: List[UInt8],
    feature_table_json: String = '{"BATCH_LENGTH":0}',
    batch_table_json: String = "",
) -> List[UInt8]:
    """Packs a binary glTF 2.0 (`.glb`) payload into an OGC 3D Tiles `.b3dm` v1 container."""
    var ft = feature_table_json
    while (28 + ft.byte_length()) % 8 != 0:
        ft += " "
    var bt = batch_table_json
    while bt.byte_length() > 0 and (bt.byte_length() % 8) != 0:
        bt += " "

    var total_len = 28 + ft.byte_length() + bt.byte_length() + len(glb_bytes)
    var out = List[UInt8](capacity=total_len)
    # Magic "b3dm"
    out.append(UInt8(98)); out.append(UInt8(51)); out.append(UInt8(100)); out.append(UInt8(109))
    _append_u32_le(out, 1)                  # version
    _append_u32_le(out, total_len)          # byteLength
    _append_u32_le(out, ft.byte_length())   # featureTableJSONByteLength
    _append_u32_le(out, 0)                  # featureTableBinaryByteLength
    _append_u32_le(out, bt.byte_length())   # batchTableJSONByteLength
    _append_u32_le(out, 0)                  # batchTableBinaryByteLength

    for b in ft.as_bytes():
        out.append(b)
    for b in bt.as_bytes():
        out.append(b)
    for i in range(len(glb_bytes)):
        out.append(glb_bytes[i])
    return out^


def _extract_feature_table_rtc(
    ft_str: String,
    ref data: List[UInt8],
    ft_bin_off: Int,
    ft_bin_len: Int,
) -> Tuple[Bool, Float64, Float64, Float64]:
    if ft_str.byte_length() == 0:
        return (False, 0.0, 0.0, 0.0)
    var doc = _parse_json_str(ft_str)
    if not doc.valid or doc.root < 0:
        return (False, 0.0, 0.0, 0.0)
    var rtc = doc.object_get(doc.root, "RTC_CENTER")
    if rtc < 0:
        return (False, 0.0, 0.0, 0.0)
    if doc.nodes[rtc].kind == 4 and doc.array_size(rtc) == 3:
        var n0 = doc.at(rtc, 0)
        var n1 = doc.at(rtc, 1)
        var n2 = doc.at(rtc, 2)
        if (
            n0 < 0 or doc.nodes[n0].kind != 2
            or n1 < 0 or doc.nodes[n1].kind != 2
            or n2 < 0 or doc.nodes[n2].kind != 2
        ):
            return (False, 0.0, 0.0, 0.0)
        var x = doc.number(n0, 0.0)
        var y = doc.number(n1, 0.0)
        var z = doc.number(n2, 0.0)
        if not isfinite(x) or not isfinite(y) or not isfinite(z):
            return (False, 0.0, 0.0, 0.0)
        return (True, x, y, z)
    if doc.nodes[rtc].kind == 5:
        var off = doc.integer(doc.object_get(rtc, "byteOffset"), -1)
        if off < 0 or off % 4 != 0:
            return (False, 0.0, 0.0, 0.0)
        if ft_bin_len >= 12 and off <= ft_bin_len - 12:
            var pos = ft_bin_off + off
            if pos >= 0 and pos <= len(data) - 12:
                var x = Float64(bitcast[DType.float32](UInt32(_read_u32_le(data, pos))))
                var y = Float64(bitcast[DType.float32](UInt32(_read_u32_le(data, pos + 4))))
                var z = Float64(bitcast[DType.float32](UInt32(_read_u32_le(data, pos + 8))))
                if isfinite(x) and isfinite(y) and isfinite(z):
                    return (True, x, y, z)
    return (False, 0.0, 0.0, 0.0)


def _resolve_b3dm_rtc(
    ft_rtc: Tuple[Bool, Float64, Float64, Float64],
    gltf_rtc: Tuple[Bool, Float64, Float64, Float64],
) -> Tuple[Bool, Float64, Float64, Float64]:
    var ft_l2 = ft_rtc[1] * ft_rtc[1] + ft_rtc[2] * ft_rtc[2] + ft_rtc[3] * ft_rtc[3]
    var gl_l2 = gltf_rtc[1] * gltf_rtc[1] + gltf_rtc[2] * gltf_rtc[2] + gltf_rtc[3] * gltf_rtc[3]
    var ft_ok = ft_rtc[0] and isfinite(ft_l2) and ft_l2 > 1.0
    var gl_ok = gltf_rtc[0] and isfinite(gl_l2) and gl_l2 > 1.0
    if not ft_ok and not gl_ok:
        return (False, 0.0, 0.0, 0.0)
    if ft_ok and not gl_ok:
        return (True, ft_rtc[1], ft_rtc[2], ft_rtc[3])
    if gl_ok and not ft_ok:
        return (True, gltf_rtc[1], gltf_rtc[2], gltf_rtc[3])
    var dx = ft_rtc[1] - gltf_rtc[1]
    var dy = ft_rtc[2] - gltf_rtc[2]
    var dz = ft_rtc[3] - gltf_rtc[3]
    if dx * dx + dy * dy + dz * dz < 1.0:
        return (True, ft_rtc[1], ft_rtc[2], ft_rtc[3])
    if (ft_l2 > 1.0e12 and gl_l2 <= 1.0e12) or (gl_l2 > 1.0e12 and ft_l2 <= 1.0e12):
        return (True, ft_rtc[1] + gltf_rtc[1], ft_rtc[2] + gltf_rtc[2], ft_rtc[3] + gltf_rtc[3])
    return (True, ft_rtc[1], ft_rtc[2], ft_rtc[3])


def _mat4_to_quat(m: Mat4) -> Quat:
    var r00 = m.at(0, 0); var r01 = m.at(0, 1); var r02 = m.at(0, 2)
    var r10 = m.at(1, 0); var r11 = m.at(1, 1); var r12 = m.at(1, 2)
    var r20 = m.at(2, 0); var r21 = m.at(2, 1); var r22 = m.at(2, 2)
    var trace = r00 + r11 + r22
    var q: Quat
    if trace > Float32(0.0):
        var s = sqrt(trace + Float32(1.0)) * Float32(2.0)
        q = Quat((r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s, Float32(0.25) * s).normalized()
    elif r00 > r11 and r00 > r22:
        var s = sqrt(max(Float32(1.0e-6), Float32(1.0) + r00 - r11 - r22)) * Float32(2.0)
        q = Quat(Float32(0.25) * s, (r01 + r10) / s, (r02 + r20) / s, (r21 - r12) / s).normalized()
    elif r11 > r22:
        var s = sqrt(max(Float32(1.0e-6), Float32(1.0) + r11 - r00 - r22)) * Float32(2.0)
        q = Quat((r01 + r10) / s, Float32(0.25) * s, (r12 + r21) / s, (r02 - r20) / s).normalized()
    else:
        var s = sqrt(max(Float32(1.0e-6), Float32(1.0) + r22 - r00 - r11)) * Float32(2.0)
        q = Quat((r02 + r20) / s, (r12 + r21) / s, Float32(0.25) * s, (r10 - r01) / s).normalized()
    return q


def _gltf_to_enu_rot(origin_lat: Float64, origin_lon: Float64) -> Tuple[Mat4, Mat4, Quat]:
    var c0 = _ecef_delta_to_enu_f64(1.0, 0.0, 0.0, origin_lat, origin_lon)
    var c1 = _ecef_delta_to_enu_f64(0.0, 0.0, 1.0, origin_lat, origin_lon)
    var c2 = _ecef_delta_to_enu_f64(0.0, -1.0, 0.0, origin_lat, origin_lon)
    var r = Mat4()
    r.set(0, 0, Float32(c0[0])); r.set(1, 0, Float32(c0[1])); r.set(2, 0, Float32(c0[2]))
    r.set(0, 1, Float32(c1[0])); r.set(1, 1, Float32(c1[1])); r.set(2, 1, Float32(c1[2]))
    r.set(0, 2, Float32(c2[0])); r.set(1, 2, Float32(c2[1])); r.set(2, 2, Float32(c2[2]))
    var rt = Mat4()
    for row in range(3):
        for col in range(3):
            rt.set(row, col, r.at(col, row))
    var q = _mat4_to_quat(r)
    return (r^, rt^, q)


def _ensure_default_root_node(mut mdl: NativeModel):
    if len(mdl.meshes) > 0 and len(mdl.nodes) == 0:
        var root = NativeNode()
        root.name = "b3dm_root"
        root.mesh = 0
        for mi in range(len(mdl.meshes)):
            root.mesh_indices.append(mi)
        mdl.nodes.append(root^)
        if len(mdl.roots) == 0:
            mdl.roots.append(0)


def _apply_b3dm_rtc_to_model(
    mut mdl: NativeModel,
    rtc_x: Float64,
    rtc_y: Float64,
    rtc_z: Float64,
    origin_lat: Float64,
    origin_lon: Float64,
    origin_alt: Float64,
):
    var o = _wgs84_to_ecef(origin_lat, origin_lon, origin_alt)
    for mi in range(len(mdl.meshes)):
        ref mesh = mdl.meshes[mi]
        var vc = len(mesh.positions) // 3
        for vi in range(vc):
            var lx = Float64(mesh.positions[vi * 3])
            var ly = Float64(mesh.positions[vi * 3 + 1])
            var lz = Float64(mesh.positions[vi * 3 + 2])
            var dx = (rtc_x + lx) - o[0]
            var dy = (rtc_y - lz) - o[1]
            var dz = (rtc_z + ly) - o[2]
            var e = _ecef_delta_to_enu_f64(dx, dy, dz, origin_lat, origin_lon)
            mesh.positions[vi * 3] = Float32(e[0])
            mesh.positions[vi * 3 + 1] = Float32(e[1])
            mesh.positions[vi * 3 + 2] = Float32(e[2])

        if len(mesh.normals) == vc * 3:
            for vi in range(vc):
                var nx = Float64(mesh.normals[vi * 3])
                var ny = Float64(mesh.normals[vi * 3 + 1])
                var nz = Float64(mesh.normals[vi * 3 + 2])
                var n_enu = ecef_to_enu_dir(nx, -nz, ny, origin_lat, origin_lon)
                mesh.normals[vi * 3] = n_enu.x
                mesh.normals[vi * 3 + 1] = n_enu.y
                mesh.normals[vi * 3 + 2] = n_enu.z

        if len(mesh.tangents) == vc * 4:
            for vi in range(vc):
                var tx = Float64(mesh.tangents[vi * 4])
                var ty = Float64(mesh.tangents[vi * 4 + 1])
                var tz = Float64(mesh.tangents[vi * 4 + 2])
                var t_enu = ecef_to_enu_dir(tx, -tz, ty, origin_lat, origin_lon)
                mesh.tangents[vi * 4] = t_enu.x
                mesh.tangents[vi * 4 + 1] = t_enu.y
                mesh.tangents[vi * 4 + 2] = t_enu.z

        for k in range(len(mesh.morph_positions) // 3):
            var dx = Float64(mesh.morph_positions[k * 3])
            var dy = Float64(mesh.morph_positions[k * 3 + 1])
            var dz = Float64(mesh.morph_positions[k * 3 + 2])
            var me = _ecef_delta_to_enu_f64(dx, -dz, dy, origin_lat, origin_lon)
            mesh.morph_positions[k * 3] = Float32(me[0])
            mesh.morph_positions[k * 3 + 1] = Float32(me[1])
            mesh.morph_positions[k * 3 + 2] = Float32(me[2])

        for k in range(len(mesh.morph_normals) // 3):
            var dx = Float64(mesh.morph_normals[k * 3])
            var dy = Float64(mesh.morph_normals[k * 3 + 1])
            var dz = Float64(mesh.morph_normals[k * 3 + 2])
            var mne = _ecef_delta_to_enu_f64(dx, -dz, dy, origin_lat, origin_lon)
            mesh.morph_normals[k * 3] = Float32(mne[0])
            mesh.morph_normals[k * 3 + 1] = Float32(mne[1])
            mesh.morph_normals[k * 3 + 2] = Float32(mne[2])

        mesh.bounds_verts = 0
        mesh.ensure_bounds()

    _ensure_default_root_node(mdl)
    var c_vec = ecef_to_enu_pos(rtc_x, rtc_y, rtc_z, origin_lat, origin_lon, origin_alt)
    var rot_mats = _gltf_to_enu_rot(origin_lat, origin_lon)
    ref r_mat = rot_mats[0]
    ref r_mat_t = rot_mats[1]
    var q_rot = rot_mats[2]
    var q_rot_inv = q_rot.conjugate()
    for ni in range(len(mdl.nodes)):
        ref node = mdl.nodes[ni]
        var has_t = (
            node.translation.length_squared() > Float32(1.0e-12)
            or node.base_translation.length_squared() > Float32(1.0e-12)
        )
        var has_r = (
            abs(node.rotation.x) > Float32(1.0e-6)
            or abs(node.rotation.y) > Float32(1.0e-6)
            or abs(node.rotation.z) > Float32(1.0e-6)
            or abs(node.rotation.w - Float32(1.0)) > Float32(1.0e-6)
        )
        var has_s = (
            abs(node.scale.x - Float32(1.0)) > Float32(1.0e-6)
            or abs(node.scale.y - Float32(1.0)) > Float32(1.0e-6)
            or abs(node.scale.z - Float32(1.0)) > Float32(1.0e-6)
        )
        if node.has_matrix or has_t or has_r or has_s:
            var orig_t = node.translation
            var orig_r = node.rotation
            var orig_s = node.scale
            var q_enu = (
                q_rot.multiply(orig_r).multiply(q_rot_inv).normalized()
                if has_r
                else Quat()
            )
            var base_q_enu = q_rot.multiply(node.base_rotation).multiply(q_rot_inv).normalized()
            var non_uniform_s = (
                abs(orig_s.x - orig_s.y) > Float32(1.0e-5)
                or abs(orig_s.y - orig_s.z) > Float32(1.0e-5)
            )
            if node.has_matrix or non_uniform_s:
                var orig_m = node.matrix.copy() if node.has_matrix else trs(orig_t, orig_r, orig_s)
                var m_enu = r_mat.multiply(orig_m).multiply(r_mat_t)
                var delta = c_vec - m_enu.transform_vector(c_vec)
                m_enu.set(0, 3, m_enu.at(0, 3) + delta.x)
                m_enu.set(1, 3, m_enu.at(1, 3) + delta.y)
                m_enu.set(2, 3, m_enu.at(2, 3) + delta.z)
                node.matrix = m_enu^
                node.has_matrix = True
                node.translation = Vec3(node.matrix.at(0, 3), node.matrix.at(1, 3), node.matrix.at(2, 3))
                node.base_translation = node.translation
                node.rotation = q_enu
                node.base_rotation = base_q_enu
            else:
                var te = _ecef_delta_to_enu_f64(
                    Float64(orig_t.x),
                    Float64(-orig_t.z),
                    Float64(orig_t.y),
                    origin_lat,
                    origin_lon,
                )
                var bte = _ecef_delta_to_enu_f64(
                    Float64(node.base_translation.x),
                    Float64(-node.base_translation.z),
                    Float64(node.base_translation.y),
                    origin_lat,
                    origin_lon,
                )
                var s = orig_s.x
                var pivot_shift = (
                    c_vec - q_enu.rotate(c_vec) * s
                    if has_r
                    else c_vec * (Float32(1.0) - s)
                )
                node.translation = Vec3(Float32(te[0]), Float32(te[1]), Float32(te[2])) + pivot_shift
                node.base_translation = Vec3(Float32(bte[0]), Float32(bte[1]), Float32(bte[2])) + pivot_shift
                node.rotation = q_enu
                node.base_rotation = base_q_enu
    mdl.transforms_revision += 1
    mdl.compute_bounds()


def tileset_ecef_transform_to_enu_mat4(
    tf: List[Float64],
    origin_lat: Float64,
    origin_lon: Float64,
    origin_alt: Float64 = 0.0,
) -> Mat4:
    """Converts a 3D Tiles 4x4 column-major ECEF transform for a glTF Y-up asset into a Flint ENU `Mat4`."""
    var out = Mat4()
    if len(tf) != 16:
        return out^
    var p_enu = ecef_to_enu_pos(tf[12], tf[13], tf[14], origin_lat, origin_lon, origin_alt)
    # glTF Y-up (x, y, z) -> 3D Tiles Z-up (x, -z, y) -> ECEF tf -> Flint ENU (+East, +Up, -North)
    var e0 = _ecef_delta_to_enu_f64(tf[0], tf[1], tf[2], origin_lat, origin_lon)
    var e1 = _ecef_delta_to_enu_f64(tf[8], tf[9], tf[10], origin_lat, origin_lon)
    var e2 = _ecef_delta_to_enu_f64(-tf[4], -tf[5], -tf[6], origin_lat, origin_lon)
    out.set(0, 0, Float32(e0[0])); out.set(1, 0, Float32(e0[1])); out.set(2, 0, Float32(e0[2]))
    out.set(0, 1, Float32(e1[0])); out.set(1, 1, Float32(e1[1])); out.set(2, 1, Float32(e1[2]))
    out.set(0, 2, Float32(e2[0])); out.set(1, 2, Float32(e2[1])); out.set(2, 2, Float32(e2[2]))
    out.set(0, 3, p_enu.x); out.set(1, 3, p_enu.y); out.set(2, 3, p_enu.z)
    return out^


def _parse_b3dm_glb_payload_impl(
    data: List[UInt8],
    source_path: String,
    use_explicit_origin: Bool,
    origin_lat: Float64,
    origin_lon: Float64,
    origin_alt: Float64,
) -> Tuple[Bool, NativeModel, String, String, Bool]:
    var empty_mdl = NativeModel()
    if use_explicit_origin and (
        not isfinite(origin_lat) or not isfinite(origin_lon) or not isfinite(origin_alt)
    ):
        return (False, empty_mdl^, "", "", False)
    if len(data) < 28:
        return (False, empty_mdl^, "", "", False)
    if data[0] != 98 or data[1] != 51 or data[2] != 100 or data[3] != 109:  # "b3dm"
        return (False, empty_mdl^, "", "", False)
    var ver = _read_u32_le(data, 4)
    if ver != 1:
        return (False, empty_mdl^, "", "", False)
    var byte_len = _read_u32_le(data, 8)
    var ft_json_len = _read_u32_le(data, 12)
    var ft_bin_len = _read_u32_le(data, 16)
    var bt_json_len = _read_u32_le(data, 20)
    var bt_bin_len = _read_u32_le(data, 24)
    if byte_len != len(data):
        return (False, empty_mdl^, "", "", False)
    if ft_json_len < 0 or ft_bin_len < 0 or bt_json_len < 0 or bt_bin_len < 0:
        return (False, empty_mdl^, "", "", False)
    if (28 + ft_json_len) % 8 != 0:
        return (False, empty_mdl^, "", "", False)
    if (
        ft_json_len > len(data) - 28
        or ft_bin_len > len(data) - 28 - ft_json_len
        or bt_json_len > len(data) - 28 - ft_json_len - ft_bin_len
        or bt_bin_len > len(data) - 28 - ft_json_len - ft_bin_len - bt_json_len
    ):
        return (False, empty_mdl^, "", "", False)
    var glb_off = 28 + ft_json_len + ft_bin_len + bt_json_len + bt_bin_len
    if glb_off < 28 or glb_off + 12 > len(data) or byte_len < glb_off + 12:
        return (False, empty_mdl^, "", "", False)

    var ft_bytes = List[UInt8](capacity=ft_json_len)
    for i in range(ft_json_len):
        ft_bytes.append(data[28 + i])
    var ft_str = String(unsafe_from_utf8=ft_bytes)

    var bt_off = 28 + ft_json_len + ft_bin_len
    var bt_bytes = List[UInt8](capacity=bt_json_len)
    for i in range(bt_json_len):
        bt_bytes.append(data[bt_off + i])
    var bt_str = String(unsafe_from_utf8=bt_bytes)

    var glb_len = len(data) - glb_off
    var glb_slice = List[UInt8](capacity=glb_len)
    for i in range(glb_len):
        glb_slice.append(data[glb_off + i])
    var parsed = parse_native_glb_with_rtc(glb_slice, source_path)
    var mdl = parsed[0].copy()
    var ok = len(mdl.meshes) > 0
    var applied_rtc = False
    if ok:
        var ft_rtc = _extract_feature_table_rtc(ft_str, data, 28 + ft_json_len, ft_bin_len)
        var gltf_rtc = (parsed[1], parsed[2], parsed[3], parsed[4])
        var rtc = _resolve_b3dm_rtc(ft_rtc, gltf_rtc)
        if rtc[0]:
            applied_rtc = True
            var o_lat = origin_lat
            var o_lon = origin_lon
            var o_alt = origin_alt
            if not use_explicit_origin:
                var wgs = _ecef_to_wgs84(rtc[1], rtc[2], rtc[3])
                o_lat = wgs[0]
                o_lon = wgs[1]
                o_alt = 0.0
            _apply_b3dm_rtc_to_model(mdl, rtc[1], rtc[2], rtc[3], o_lat, o_lon, o_alt)
        else:
            _ensure_default_root_node(mdl)
            for mi in range(len(mdl.meshes)):
                mdl.meshes[mi].bounds_verts = 0
                mdl.meshes[mi].ensure_bounds()
            mdl.compute_bounds()
    return (ok, mdl^, ft_str^, bt_str^, applied_rtc)


def parse_b3dm_glb_payload(
    data: List[UInt8],
    source_path: String = "tile.b3dm",
) -> Tuple[Bool, NativeModel, String, String]:
    """Unwraps an OGC 3D Tiles `.b3dm` tile, decodes its embedded `.glb`, and converts `RTC_CENTER` / `CESIUM_RTC` ECEF into ENU.

    Returns `(ok, native_model, feature_table_json, batch_table_json)`.
    """
    var r = _parse_b3dm_glb_payload_impl(data, source_path, False, 0.0, 0.0, 0.0)
    return (r[0], r[1].copy(), r[2], r[3])


def parse_b3dm_glb_payload_with_origin(
    data: List[UInt8],
    origin_lat: Float64,
    origin_lon: Float64,
    origin_alt: Float64 = 0.0,
    source_path: String = "tile.b3dm",
) -> Tuple[Bool, NativeModel, String, String]:
    """Unwraps an OGC 3D Tiles `.b3dm` tile and transforms `RTC_CENTER` / `CESIUM_RTC` relative to an explicit geodetic origin."""
    var r = _parse_b3dm_glb_payload_impl(data, source_path, True, origin_lat, origin_lon, origin_alt)
    return (r[0], r[1].copy(), r[2], r[3])


def parse_b3dm_glb_payload_ex(
    data: List[UInt8],
    source_path: String = "tile.b3dm",
) -> Tuple[Bool, NativeModel, String, String, Bool]:
    """Unwraps `.b3dm` and returns `(ok, native_model, feature_table_json, batch_table_json, applied_rtc)`."""
    return _parse_b3dm_glb_payload_impl(data, source_path, False, 0.0, 0.0, 0.0)


def parse_b3dm_glb_payload_with_origin_ex(
    data: List[UInt8],
    origin_lat: Float64,
    origin_lon: Float64,
    origin_alt: Float64 = 0.0,
    source_path: String = "tile.b3dm",
) -> Tuple[Bool, NativeModel, String, String, Bool]:
    """Unwraps `.b3dm` with explicit geodetic origin and returns `(ok, native_model, ft_json, bt_json, applied_rtc)`."""
    return _parse_b3dm_glb_payload_impl(data, source_path, True, origin_lat, origin_lon, origin_alt)


def _append_lod2_surface_blocks(
    mut mb: MeshBuilder,
    xml_text: String,
    open_prefix: String,
    close_tag: String,
    mut o_lat: Float64,
    mut o_lon: Float64,
    mut auto_origin: Bool,
) -> Int:
    var cursor = 0
    var added_polys = 0
    while True:
        var blk = _find_tag_inner(xml_text, open_prefix, close_tag, cursor)
        if not blk[0]:
            break
        cursor = blk[2]
        var body = blk[1]
        var p_cur = 0
        while True:
            var pl = _find_tag_inner(body, "<gml:posList", "</gml:posList>", p_cur)
            if not pl[0]:
                break
            p_cur = pl[2]
            var nums = _split_floats(pl[1])
            var n_triples = len(nums) // 3
            if n_triples < 3:
                continue
            var pts = List[Vec3](capacity=n_triples)
            for ti in range(n_triples):
                var a = nums[ti * 3]
                var c = nums[ti * 3 + 1]
                var alt = nums[ti * 3 + 2]
                var looks_wgs84 = (abs(a) <= 90.0 and abs(c) <= 180.0) and (abs(a) > 1.0 or abs(c) > 1.0)
                if looks_wgs84:
                    if auto_origin:
                        o_lat = a
                        o_lon = c
                        auto_origin = False
                    pts.append(wgs84_to_enu(a, c, alt, o_lat, o_lon, 0.0))
                else:
                    pts.append(Vec3(Float32(a), Float32(alt), Float32(c)))
            # Drop closing duplicate vertex
            if len(pts) >= 4:
                var d = pts[len(pts) - 1] - pts[0]
                if sqrt(d.x * d.x + d.y * d.y + d.z * d.z) < Float32(1e-3):
                    _ = pts.pop()
            if len(pts) < 3:
                continue
            # Compute Newell polygon normal
            var nx = Float32(0.0); var ny = Float32(0.0); var nz = Float32(0.0)
            var m = len(pts)
            for i in range(m):
                var p0 = pts[i]
                var p1 = pts[(i + 1) % m]
                nx += (p0.y - p1.y) * (p0.z + p1.z)
                ny += (p0.z - p1.z) * (p0.x + p1.x)
                nz += (p0.x - p1.x) * (p0.y + p1.y)
            var nl = max(Float32(1e-6), sqrt(nx * nx + ny * ny + nz * nz))
            var nrm = Vec3(nx / nl, ny / nl, nz / nl)
            var vids = List[Int](capacity=m)
            for i in range(m):
                var u = (pts[i].x + pts[i].z) / Float32(18.0)
                var v = pts[i].y / Float32(36.0)
                vids.append(mb.add_vertex(pts[i], nrm, u, v))
            for i in range(1, m - 1):
                mb.add_tri(vids[0], vids[i], vids[i + 1])
            added_polys += 1
    return added_polys


def parse_citygml_lod2_surfaces(
    xml_text: String,
    origin_lat: Float64 = 0.0,
    origin_lon: Float64 = 0.0,
) -> Tuple[NativeMesh, Int]:
    """Parses exact 3D MLIT PLATEAU CityGML LOD2 `bldg:WallSurface` & `bldg:RoofSurface` polygons."""
    var mb = MeshBuilder()
    var o_lat = origin_lat
    var o_lon = origin_lon
    var auto_origin = (abs(o_lat) < 1e-6 and abs(o_lon) < 1e-6)
    var n_walls = _append_lod2_surface_blocks(mb, xml_text, "<bldg:WallSurface", "</bldg:WallSurface>", o_lat, o_lon, auto_origin)
    var n_roofs = _append_lod2_surface_blocks(mb, xml_text, "<bldg:RoofSurface", "</bldg:RoofSurface>", o_lat, o_lon, auto_origin)
    return (mb^.finish(), n_walls + n_roofs)


# ---------------------------------------------------------------------------
# 6. OGC 3D Tiles Hierarchy (`tileset.json`) & Screen-Space Error (SSE) Cut
# ---------------------------------------------------------------------------


comptime TILESET_BV_NONE: Int = 0
comptime TILESET_BV_BOX: Int = 1
comptime TILESET_BV_SPHERE: Int = 2
comptime TILESET_BV_REGION: Int = 3

comptime TILESET_REFINE_REPLACE: Int = 0
comptime TILESET_REFINE_ADD: Int = 1

comptime _MAX_TILESET_JSON_DEPTH: Int = 16
comptime _MAX_TILESET_NODES: Int = 16384


def _identity_mat4_f64() -> List[Float64]:
    var m = List[Float64](length=16, fill=0.0)
    m[0] = 1.0
    m[5] = 1.0
    m[10] = 1.0
    m[15] = 1.0
    return m^


def _mul_mat4_f64(a: List[Float64], b: List[Float64]) -> List[Float64]:
    var out = List[Float64](length=16, fill=0.0)
    for col in range(4):
        var cb = col * 4
        for row in range(4):
            out[cb + row] = (
                a[0 + row] * b[cb + 0]
                + a[4 + row] * b[cb + 1]
                + a[8 + row] * b[cb + 2]
                + a[12 + row] * b[cb + 3]
            )
    return out^


@always_inline
def _transform_pt_f64(m: List[Float64], x: Float64, y: Float64, z: Float64) -> Tuple[Float64, Float64, Float64]:
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )


@always_inline
def _transform_dir_f64(m: List[Float64], x: Float64, y: Float64, z: Float64) -> Tuple[Float64, Float64, Float64]:
    return (
        m[0] * x + m[4] * y + m[8] * z,
        m[1] * x + m[5] * y + m[9] * z,
        m[2] * x + m[6] * y + m[10] * z,
    )


struct TilesetNode(Copyable, Movable):
    var id: Int
    var parent: Int
    var children: List[Int]
    var depth: Int

    var geometric_error: Float64
    var refine: Int
    var has_explicit_refine: Bool

    var raw_uri: String
    var resolved_uri: String
    var has_content: Bool
    var is_external_tileset: Bool

    var transform_f64: List[Float64]
    var bv_kind: Int
    var raw_bv: List[Float64]

    var enu_aabb_min: Vec3
    var enu_aabb_max: Vec3
    var enu_center: Vec3
    var enu_radius: Float32
    var enu_obb_hx: Vec3
    var enu_obb_hy: Vec3
    var enu_obb_hz: Vec3
    var bounds_valid: Bool

    def __init__(out self, id: Int = -1, parent: Int = -1, depth: Int = 0):
        self.id = id
        self.parent = parent
        self.children = List[Int]()
        self.depth = depth
        self.geometric_error = 0.0
        self.refine = TILESET_REFINE_REPLACE
        self.has_explicit_refine = False
        self.raw_uri = ""
        self.resolved_uri = ""
        self.has_content = False
        self.is_external_tileset = False
        self.transform_f64 = _identity_mat4_f64()
        self.bv_kind = TILESET_BV_NONE
        self.raw_bv = List[Float64]()
        self.enu_aabb_min = Vec3()
        self.enu_aabb_max = Vec3()
        self.enu_center = Vec3()
        self.enu_radius = Float32(0.0)
        self.enu_obb_hx = Vec3()
        self.enu_obb_hy = Vec3()
        self.enu_obb_hz = Vec3()
        self.bounds_valid = False


struct TilesetTree(Copyable, Movable):
    var valid: Bool
    var root: Int
    var base_dir: String
    var asset_version: String
    var geometric_error: Float64
    var has_geo_origin: Bool
    var origin_lat: Float64
    var origin_lon: Float64
    var origin_alt: Float64
    var nodes: List[TilesetNode]

    def __init__(out self, base_dir: String = ""):
        self.valid = False
        self.root = -1
        self.base_dir = base_dir
        self.asset_version = ""
        self.geometric_error = 0.0
        self.has_geo_origin = False
        self.origin_lat = 0.0
        self.origin_lon = 0.0
        self.origin_alt = 0.0
        self.nodes = List[TilesetNode]()


@fieldwise_init
struct TilesetSelection(Copyable, Movable):
    var node_id: Int
    var resolved_uri: String
    var sse_px: Float32
    var distance_m: Float32
    var depth: Int
    var geometric_error: Float64
    var refine: Int
    var is_fallback: Bool


struct TilesetSseReport(Copyable, Movable):
    var active: List[TilesetSelection]
    var to_load: List[Int]
    var to_evict: List[Int]
    var skipped_nodes: List[Int]
    var max_depth_visited: Int

    def __init__(out self):
        self.active = List[TilesetSelection]()
        self.to_load = List[Int]()
        self.to_evict = List[Int]()
        self.skipped_nodes = List[Int]()
        self.max_depth_visited = 0


def _strip_uri_query(uri: String) -> String:
    var b = uri.as_bytes()
    var end = len(b)
    for i in range(len(b)):
        if b[i] == 63 or b[i] == 35:  # '?' or '#'
            end = i
            break
    if end == len(b):
        return uri
    return String(uri[byte=0:end])


def _normalize_posix_path(path: String) -> String:
    if path.byte_length() == 0:
        return ""
    var is_abs = path.startswith("/")
    var bytes = path.as_bytes()
    var segs = List[String]()
    var seg_start = 0
    for i in range(len(bytes) + 1):
        var is_sep = (i == len(bytes)) or (bytes[i] == 47)
        if is_sep:
            if i > seg_start:
                var seg = String(path[byte=seg_start:i])
                if seg == ".":
                    pass
                elif seg == "..":
                    if len(segs) > 0 and segs[len(segs) - 1] != "..":
                        _ = segs.pop()
                    elif not is_abs:
                        segs.append("..")
                else:
                    segs.append(seg)
            seg_start = i + 1
    if len(segs) == 0:
        return "/" if is_abs else "."
    var out = String("/" if is_abs else "")
    for i in range(len(segs)):
        if i > 0:
            out += "/"
        out += segs[i]
    return out


def resolve_3dtiles_uri(base_dir: String, raw_uri: String) -> String:
    """Resolves a 3D Tiles content URI against `base_dir`, preserving leading-`/` absolute paths and URL schemes."""
    if raw_uri.byte_length() == 0:
        return ""
    var low = raw_uri.lower()
    if low.startswith("http://") or low.startswith("https://") or low.startswith("data:"):
        return raw_uri
    var p = raw_uri
    if low.startswith("file://localhost/"):
        p = String(raw_uri[byte=16:raw_uri.byte_length()])
    elif low.startswith("file://"):
        p = String(raw_uri[byte=7:raw_uri.byte_length()])
    p = _strip_uri_query(p)
    if p.byte_length() == 0:
        return ""
    if p.startswith("/"):
        return _normalize_posix_path(p)
    if base_dir.byte_length() > 0 and base_dir != ".":
        return _normalize_posix_path(base_dir + "/" + p)
    return _normalize_posix_path(p)


def _is_tileset_json_uri(uri: String) -> Bool:
    var clean = _strip_uri_query(uri).lower()
    return clean.endswith(".json")


def _fnv1a64_bytes(data: List[UInt8]) -> UInt64:
    var h: UInt64 = 14695981039346656037
    for i in range(len(data)):
        h ^= UInt64(data[i])
        h *= 1099511628211
    return h


def _fnv1a64_str(text: String) -> UInt64:
    var b = text.as_bytes()
    var h: UInt64 = 14695981039346656037
    for i in range(len(b)):
        h ^= UInt64(b[i])
        h *= 1099511628211
    return h


def _contains_str(lst: List[String], val: String) -> Bool:
    for i in range(len(lst)):
        if lst[i] == val:
            return True
    return False


def _contains_u64(lst: List[UInt64], val: UInt64) -> Bool:
    for i in range(len(lst)):
        if lst[i] == val:
            return True
    return False


def _read_f64_array(doc: JsonDocument, arr_node: Int, expected_len: Int) -> Tuple[Bool, List[Float64]]:
    var out = List[Float64]()
    if arr_node < 0 or arr_node >= len(doc.nodes) or doc.nodes[arr_node].kind != 4:
        return (False, out^)
    if doc.array_size(arr_node) != expected_len:
        return (False, out^)
    out.reserve(expected_len)
    for i in range(expected_len):
        var elem = doc.at(arr_node, i)
        if elem < 0 or doc.nodes[elem].kind != 2:
            return (False, List[Float64]())
        var v = doc.nodes[elem].number
        if not isfinite(v):
            return (False, List[Float64]())
        out.append(v)
    return (True, out^)


def _parse_tileset_node(
    mut tree: TilesetTree,
    doc: JsonDocument,
    jnode: Int,
    cur_base_dir: String,
    parent_id: Int,
    depth: Int,
    parent_world_tf: List[Float64],
    parent_refine: Int,
    nest_depth: Int,
    mut active_paths: List[String],
    mut active_hashes: List[UInt64],
) -> Int:
    if jnode < 0 or jnode >= len(doc.nodes) or doc.nodes[jnode].kind != 5:
        return -1
    if len(tree.nodes) >= _MAX_TILESET_NODES:
        return -1

    var nid = len(tree.nodes)
    tree.nodes.append(TilesetNode(nid, parent_id, depth))

    var raw_ge = doc.number(doc.object_get(jnode, "geometricError"), 0.0)
    var safe_ge = raw_ge if (isfinite(raw_ge) and raw_ge >= 0.0) else 0.0

    var ref_str = doc.text(doc.object_get(jnode, "refine"), "")
    var node_refine = parent_refine
    var has_explicit_ref = False
    if ref_str == "ADD" or ref_str == "add":
        node_refine = TILESET_REFINE_ADD
        has_explicit_ref = True
    elif ref_str == "REPLACE" or ref_str == "replace":
        node_refine = TILESET_REFINE_REPLACE
        has_explicit_ref = True

    var tf_res = _read_f64_array(doc, doc.object_get(jnode, "transform"), 16)
    var world_tf = _mul_mat4_f64(parent_world_tf, tf_res[1]) if tf_res[0] else parent_world_tf.copy()

    var bv_kind = TILESET_BV_NONE
    var raw_bv = List[Float64]()
    var bv_node = doc.object_get(jnode, "boundingVolume")
    if bv_node >= 0 and doc.nodes[bv_node].kind == 5:
        var reg = _read_f64_array(doc, doc.object_get(bv_node, "region"), 6)
        if reg[0]:
            bv_kind = TILESET_BV_REGION
            raw_bv = reg[1].copy()
        else:
            var bx = _read_f64_array(doc, doc.object_get(bv_node, "box"), 12)
            if bx[0]:
                bv_kind = TILESET_BV_BOX
                raw_bv = bx[1].copy()
            else:
                var sph = _read_f64_array(doc, doc.object_get(bv_node, "sphere"), 4)
                if sph[0] and sph[1][3] >= 0.0:
                    bv_kind = TILESET_BV_SPHERE
                    raw_bv = sph[1].copy()

    var raw_uri = String("")
    var resolved_uri = String("")
    var cobj = doc.object_get(jnode, "content")
    if cobj >= 0 and doc.nodes[cobj].kind == 5:
        raw_uri = doc.text(doc.object_get(cobj, "uri"), "")
        if raw_uri.byte_length() == 0:
            raw_uri = doc.text(doc.object_get(cobj, "url"), "")
        resolved_uri = resolve_3dtiles_uri(cur_base_dir, raw_uri)
    var has_content = resolved_uri.byte_length() > 0
    var is_ext = has_content and _is_tileset_json_uri(resolved_uri)

    tree.nodes[nid].geometric_error = safe_ge
    tree.nodes[nid].refine = node_refine
    tree.nodes[nid].has_explicit_refine = has_explicit_ref
    tree.nodes[nid].transform_f64 = world_tf.copy()
    tree.nodes[nid].bv_kind = bv_kind
    tree.nodes[nid].raw_bv = raw_bv^
    tree.nodes[nid].raw_uri = raw_uri
    tree.nodes[nid].resolved_uri = resolved_uri
    tree.nodes[nid].has_content = has_content
    tree.nodes[nid].is_external_tileset = is_ext

    # External nested tileset.json (with cycle + depth guards)
    var low_resolved = resolved_uri.lower()
    if is_ext and nest_depth < _MAX_TILESET_JSON_DEPTH and not (
        low_resolved.startswith("http://") or low_resolved.startswith("https://") or low_resolved.startswith("data:")
    ):
        var rp = real_path(resolved_uri)
        var canon = rp[1] if rp[0] else resolved_uri
        if not _contains_str(active_paths, canon):
            var raw_bytes = read_bytes(resolved_uri)
            if len(raw_bytes) > 0:
                var sub_hash = _fnv1a64_bytes(raw_bytes)
                if not _contains_u64(active_hashes, sub_hash):
                    var sub_doc = parse_json(raw_bytes)
                    if sub_doc.valid and sub_doc.root >= 0 and sub_doc.nodes[sub_doc.root].kind == 5:
                        var sub_root = sub_doc.object_get(sub_doc.root, "root")
                        if sub_root >= 0 and sub_doc.nodes[sub_root].kind == 5:
                            var sub_base = parent_directory(resolved_uri)
                            active_paths.append(canon)
                            active_hashes.append(sub_hash)
                            var sub_nid = _parse_tileset_node(
                                tree,
                                sub_doc,
                                sub_root,
                                sub_base,
                                nid,
                                depth + 1,
                                world_tf,
                                node_refine,
                                nest_depth + 1,
                                active_paths,
                                active_hashes,
                            )
                            _ = active_hashes.pop()
                            _ = active_paths.pop()
                            if sub_nid >= 0:
                                tree.nodes[nid].children.append(sub_nid)

    # Inline children array
    var children_arr = doc.object_get(jnode, "children")
    if children_arr >= 0 and doc.nodes[children_arr].kind == 4:
        var n_ch = doc.array_size(children_arr)
        for ci in range(n_ch):
            var child_j = doc.at(children_arr, ci)
            var ch_nid = _parse_tileset_node(
                tree,
                doc,
                child_j,
                cur_base_dir,
                nid,
                depth + 1,
                world_tf,
                node_refine,
                nest_depth,
                active_paths,
                active_hashes,
            )
            if ch_nid >= 0:
                tree.nodes[nid].children.append(ch_nid)

    return nid


def _finalize_tree_enu_bounds(mut tree: TilesetTree):
    # 1. Establish a single shared ENU origin if any node uses WGS84 region or ECEF box/sphere
    if not tree.has_geo_origin:
        for i in range(len(tree.nodes)):
            ref n = tree.nodes[i]
            if n.bv_kind == TILESET_BV_REGION and len(n.raw_bv) == 6:
                var w = n.raw_bv[0]
                var s = n.raw_bv[1]
                var e = n.raw_bv[2]
                var nr = n.raw_bv[3]
                tree.origin_lat = ((s + nr) * 0.5) * _RAD2DEG
                tree.origin_lon = ((w + e) * 0.5) * _RAD2DEG
                tree.origin_alt = 0.0
                tree.has_geo_origin = True
                break
    if not tree.has_geo_origin:
        for i in range(len(tree.nodes)):
            ref n = tree.nodes[i]
            if (n.bv_kind == TILESET_BV_BOX and len(n.raw_bv) == 12) or (
                n.bv_kind == TILESET_BV_SPHERE and len(n.raw_bv) == 4
            ):
                var cw = _transform_pt_f64(n.transform_f64, n.raw_bv[0], n.raw_bv[1], n.raw_bv[2])
                var mag = sqrt(cw[0] * cw[0] + cw[1] * cw[1] + cw[2] * cw[2])
                if mag > 1.0e6:
                    var wgs = _ecef_to_wgs84(cw[0], cw[1], cw[2])
                    tree.origin_lat = wgs[0]
                    tree.origin_lon = wgs[1]
                    tree.origin_alt = 0.0
                    tree.has_geo_origin = True
                    break

    # 2. Project every node's boundingVolume into shared Flint Y-up ENU (+East, +Up, -North)
    for i in range(len(tree.nodes)):
        ref n = tree.nodes[i]
        if n.bv_kind == TILESET_BV_REGION and len(n.raw_bv) == 6:
            var w_deg = n.raw_bv[0] * _RAD2DEG
            var s_deg = n.raw_bv[1] * _RAD2DEG
            var e_deg = n.raw_bv[2] * _RAD2DEG
            var n_deg = n.raw_bv[3] * _RAD2DEG
            var min_h = n.raw_bv[4]
            var max_h = n.raw_bv[5]
            var mid_lat = (s_deg + n_deg) * 0.5
            var mid_lon = (w_deg + e_deg) * 0.5
            var lats: Array[Float64, 3] = [s_deg, mid_lat, n_deg]
            var lons: Array[Float64, 3] = [w_deg, mid_lon, e_deg]
            var alts: Array[Float64, 2] = [min_h, max_h]
            var bmin = Vec3(Float32(1.0e30), Float32(1.0e30), Float32(1.0e30))
            var bmax = Vec3(Float32(-1.0e30), Float32(-1.0e30), Float32(-1.0e30))
            var pts = List[Vec3](capacity=18)
            for ia in range(2):
                for il in range(3):
                    for io in range(3):
                        var p = wgs84_to_enu(lats[il], lons[io], alts[ia], tree.origin_lat, tree.origin_lon, tree.origin_alt)
                        pts.append(p)
                        bmin = Vec3(min(bmin.x, p.x), min(bmin.y, p.y), min(bmin.z, p.z))
                        bmax = Vec3(max(bmax.x, p.x), max(bmax.y, p.y), max(bmax.z, p.z))
            var center = (bmin + bmax) * Float32(0.5)
            var r2 = Float32(0.0)
            for pi in range(len(pts)):
                var d = pts[pi] - center
                var d2 = d.x * d.x + d.y * d.y + d.z * d.z
                if d2 > r2:
                    r2 = d2
            n.enu_aabb_min = bmin
            n.enu_aabb_max = bmax
            n.enu_center = center
            n.enu_radius = sqrt(r2)
            n.bounds_valid = True
        elif n.bv_kind == TILESET_BV_BOX and len(n.raw_bv) == 12:
            var cw = _transform_pt_f64(n.transform_f64, n.raw_bv[0], n.raw_bv[1], n.raw_bv[2])
            var hxw = _transform_dir_f64(n.transform_f64, n.raw_bv[3], n.raw_bv[4], n.raw_bv[5])
            var hyw = _transform_dir_f64(n.transform_f64, n.raw_bv[6], n.raw_bv[7], n.raw_bv[8])
            var hzw = _transform_dir_f64(n.transform_f64, n.raw_bv[9], n.raw_bv[10], n.raw_bv[11])
            var mag = sqrt(cw[0] * cw[0] + cw[1] * cw[1] + cw[2] * cw[2])
            var center: Vec3
            var hx: Vec3
            var hy: Vec3
            var hz: Vec3
            if mag > 1.0e6:
                center = ecef_to_enu_pos(cw[0], cw[1], cw[2], tree.origin_lat, tree.origin_lon, tree.origin_alt)
                var ex = _ecef_delta_to_enu_f64(hxw[0], hxw[1], hxw[2], tree.origin_lat, tree.origin_lon)
                var ey = _ecef_delta_to_enu_f64(hyw[0], hyw[1], hyw[2], tree.origin_lat, tree.origin_lon)
                var ez = _ecef_delta_to_enu_f64(hzw[0], hzw[1], hzw[2], tree.origin_lat, tree.origin_lon)
                hx = Vec3(Float32(ex[0]), Float32(ex[1]), Float32(ex[2]))
                hy = Vec3(Float32(ey[0]), Float32(ey[1]), Float32(ey[2]))
                hz = Vec3(Float32(ez[0]), Float32(ez[1]), Float32(ez[2]))
            else:
                center = Vec3(Float32(cw[0]), Float32(cw[1]), Float32(cw[2]))
                hx = Vec3(Float32(hxw[0]), Float32(hxw[1]), Float32(hxw[2]))
                hy = Vec3(Float32(hyw[0]), Float32(hyw[1]), Float32(hyw[2]))
                hz = Vec3(Float32(hzw[0]), Float32(hzw[1]), Float32(hzw[2]))
            var ext = Vec3(
                abs(hx.x) + abs(hy.x) + abs(hz.x),
                abs(hx.y) + abs(hy.y) + abs(hz.y),
                abs(hx.z) + abs(hy.z) + abs(hz.z),
            )
            var c0 = hx + hy + hz
            var c1 = hx + hy - hz
            var c2 = hx - hy + hz
            var c3 = hx - hy - hz
            var r2 = max(
                max(c0.x * c0.x + c0.y * c0.y + c0.z * c0.z, c1.x * c1.x + c1.y * c1.y + c1.z * c1.z),
                max(c2.x * c2.x + c2.y * c2.y + c2.z * c2.z, c3.x * c3.x + c3.y * c3.y + c3.z * c3.z),
            )
            n.enu_aabb_min = center - ext
            n.enu_aabb_max = center + ext
            n.enu_center = center
            n.enu_radius = sqrt(r2)
            n.enu_obb_hx = hx
            n.enu_obb_hy = hy
            n.enu_obb_hz = hz
            n.bounds_valid = True
        elif n.bv_kind == TILESET_BV_SPHERE and len(n.raw_bv) == 4:
            var cw = _transform_pt_f64(n.transform_f64, n.raw_bv[0], n.raw_bv[1], n.raw_bv[2])
            var s0 = sqrt(n.transform_f64[0] * n.transform_f64[0] + n.transform_f64[1] * n.transform_f64[1] + n.transform_f64[2] * n.transform_f64[2])
            var s1 = sqrt(n.transform_f64[4] * n.transform_f64[4] + n.transform_f64[5] * n.transform_f64[5] + n.transform_f64[6] * n.transform_f64[6])
            var s2 = sqrt(n.transform_f64[8] * n.transform_f64[8] + n.transform_f64[9] * n.transform_f64[9] + n.transform_f64[10] * n.transform_f64[10])
            var max_s = max(s0, max(s1, s2))
            var rad = Float32(max(0.0, n.raw_bv[3] * max_s))
            var mag = sqrt(cw[0] * cw[0] + cw[1] * cw[1] + cw[2] * cw[2])
            var center = (
                ecef_to_enu_pos(cw[0], cw[1], cw[2], tree.origin_lat, tree.origin_lon, tree.origin_alt)
                if mag > 1.0e6
                else Vec3(Float32(cw[0]), Float32(cw[1]), Float32(cw[2]))
            )
            var rv = Vec3(rad, rad, rad)
            n.enu_aabb_min = center - rv
            n.enu_aabb_max = center + rv
            n.enu_center = center
            n.enu_radius = rad
            n.bounds_valid = True


def _parse_3dtiles_tileset_impl(
    json_text: String,
    base_dir: String,
    seed_path: String,
) -> TilesetTree:
    var tree = TilesetTree(base_dir)
    if json_text.byte_length() == 0:
        return tree^
    var doc = _parse_json_str(json_text)
    if not doc.valid or doc.root < 0 or doc.nodes[doc.root].kind != 5:
        return tree^
    var root_obj = doc.object_get(doc.root, "root")
    if root_obj < 0 or doc.nodes[root_obj].kind != 5:
        return tree^

    var asset_obj = doc.object_get(doc.root, "asset")
    if asset_obj >= 0 and doc.nodes[asset_obj].kind == 5:
        tree.asset_version = doc.text(doc.object_get(asset_obj, "version"), "")
    var top_ge = doc.number(doc.object_get(doc.root, "geometricError"), 0.0)
    tree.geometric_error = top_ge if (isfinite(top_ge) and top_ge >= 0.0) else 0.0

    var active_paths = List[String]()
    if seed_path.byte_length() > 0:
        active_paths.append(seed_path)
    var active_hashes = List[UInt64]()
    active_hashes.append(_fnv1a64_str(json_text))

    var ident = _identity_mat4_f64()
    var root_id = _parse_tileset_node(
        tree,
        doc,
        root_obj,
        base_dir,
        -1,
        0,
        ident,
        TILESET_REFINE_REPLACE,
        0,
        active_paths,
        active_hashes,
    )
    if root_id >= 0:
        tree.valid = True
        tree.root = root_id
        _finalize_tree_enu_bounds(tree)
    return tree^


def parse_3dtiles_tileset(json_text: String, base_dir: String = "") -> TilesetTree:
    """Parses an OGC 3D Tiles `tileset.json` hierarchy into a flat-arena `TilesetTree` with shared ENU bounds."""
    return _parse_3dtiles_tileset_impl(json_text, base_dir, "")


def load_3dtiles_tileset(tileset_path: String) -> TilesetTree:
    """Loads an OGC 3D Tiles `tileset.json` file from disk, seeding `real_path` cycle protection and `base_dir`."""
    var raw = read_bytes(tileset_path)
    if len(raw) == 0:
        return TilesetTree(parent_directory(tileset_path))
    var rp = real_path(tileset_path)
    var seed = rp[1] if rp[0] else tileset_path
    var txt = String(unsafe_from_utf8=raw)
    return _parse_3dtiles_tileset_impl(txt, parent_directory(tileset_path), seed)


@always_inline
def _dist_to_aabb(p: Vec3, mn: Vec3, mx: Vec3) -> Float32:
    var dx = max(Float32(0.0), max(mn.x - p.x, p.x - mx.x))
    var dy = max(Float32(0.0), max(mn.y - p.y, p.y - mx.y))
    var dz = max(Float32(0.0), max(mn.z - p.z, p.z - mx.z))
    return sqrt(dx * dx + dy * dy + dz * dz)


def _dist_to_node_bv(cam_pos: Vec3, node: TilesetNode) -> Float32:
    if not node.bounds_valid:
        return Float32(0.0)
    if node.bv_kind == TILESET_BV_SPHERE:
        var d = cam_pos - node.enu_center
        return max(Float32(0.0), sqrt(d.x * d.x + d.y * d.y + d.z * d.z) - node.enu_radius)
    if node.bv_kind == TILESET_BV_BOX:
        var lx = sqrt(node.enu_obb_hx.x * node.enu_obb_hx.x + node.enu_obb_hx.y * node.enu_obb_hx.y + node.enu_obb_hx.z * node.enu_obb_hx.z)
        var ly = sqrt(node.enu_obb_hy.x * node.enu_obb_hy.x + node.enu_obb_hy.y * node.enu_obb_hy.y + node.enu_obb_hy.z * node.enu_obb_hy.z)
        var lz = sqrt(node.enu_obb_hz.x * node.enu_obb_hz.x + node.enu_obb_hz.y * node.enu_obb_hz.y + node.enu_obb_hz.z * node.enu_obb_hz.z)
        if lx > Float32(1e-5) and ly > Float32(1e-5) and lz > Float32(1e-5):
            var ux = node.enu_obb_hx * (Float32(1.0) / lx)
            var uy = node.enu_obb_hy * (Float32(1.0) / ly)
            var uz = node.enu_obb_hz * (Float32(1.0) / lz)
            var dxy = abs(ux.x * uy.x + ux.y * uy.y + ux.z * uy.z)
            var dyz = abs(uy.x * uz.x + uy.y * uz.y + uy.z * uz.z)
            var dzx = abs(uz.x * ux.x + uz.y * ux.y + uz.z * ux.z)
            if dxy < Float32(1e-3) and dyz < Float32(1e-3) and dzx < Float32(1e-3):
                var d = cam_pos - node.enu_center
                var px = d.x * ux.x + d.y * ux.y + d.z * ux.z
                var py = d.x * uy.x + d.y * uy.y + d.z * uy.z
                var pz = d.x * uz.x + d.y * uz.y + d.z * uz.z
                var ex = max(Float32(0.0), abs(px) - lx)
                var ey = max(Float32(0.0), abs(py) - ly)
                var ez = max(Float32(0.0), abs(pz) - lz)
                return sqrt(ex * ex + ey * ey + ez * ez)
        return _dist_to_aabb(cam_pos, node.enu_aabb_min, node.enu_aabb_max)
    if node.bv_kind == TILESET_BV_REGION:
        return _dist_to_aabb(cam_pos, node.enu_aabb_min, node.enu_aabb_max)
    return Float32(0.0)


@always_inline
def _compute_node_sse(node: TilesetNode, cam_pos: Vec3, vh: Int, denom_tan: Float32) -> Tuple[Float32, Float32]:
    var raw_d = _dist_to_node_bv(cam_pos, node)
    var dist = max(Float32(1.0e-3), raw_d) if isfinite(raw_d) else Float32(1.0e-3)
    if node.geometric_error <= 0.0 or not isfinite(node.geometric_error):
        return (Float32(0.0), dist)
    var sse = (Float32(node.geometric_error) * Float32(vh)) / (dist * denom_tan)
    if not isfinite(sse):
        sse = Float32(1.0e20)
    return (sse, dist)


def _normalize_sse_params(fov_y_rad: Float32, viewport_h: Int, sse_threshold_px: Float32) -> Tuple[Int, Float32, Float32]:
    var fov_in = fov_y_rad if (isfinite(fov_y_rad) and fov_y_rad > Float32(0.0)) else Float32(1.04719755)
    var fov_rad = fov_in * Float32(0.017453292519943295) if fov_in > Float32(3.14159265) else fov_in
    fov_rad = max(Float32(0.05), min(Float32(3.05), fov_rad))
    var vh = max(1, viewport_h)
    var thresh = sse_threshold_px if (isfinite(sse_threshold_px) and sse_threshold_px > Float32(1.0e-4)) else Float32(16.0)
    var denom_tan = max(Float32(1.0e-4), Float32(2.0) * tan(fov_rad * Float32(0.5)))
    return (vh, thresh, denom_tan)


def _select_sse_recurse(
    tree: TilesetTree,
    nid: Int,
    cam_pos: Vec3,
    vh: Int,
    thresh: Float32,
    denom_tan: Float32,
    mut out: List[TilesetSelection],
):
    if nid < 0 or nid >= len(tree.nodes):
        return
    ref node = tree.nodes[nid]
    var sd = _compute_node_sse(node, cam_pos, vh, denom_tan)
    var sse = sd[0]
    var dist = sd[1]
    var can_render = node.has_content and not node.is_external_tileset
    var should_refine = len(node.children) > 0 and sse > thresh

    if node.refine == TILESET_REFINE_ADD:
        if can_render:
            out.append(
                TilesetSelection(nid, node.resolved_uri, sse, dist, node.depth, node.geometric_error, node.refine, False)
            )
        if should_refine:
            for ci in range(len(node.children)):
                _select_sse_recurse(tree, node.children[ci], cam_pos, vh, thresh, denom_tan, out)
    else:
        if not should_refine:
            if can_render:
                out.append(
                    TilesetSelection(nid, node.resolved_uri, sse, dist, node.depth, node.geometric_error, node.refine, False)
                )
        else:
            var before = len(out)
            for ci in range(len(node.children)):
                _select_sse_recurse(tree, node.children[ci], cam_pos, vh, thresh, denom_tan, out)
            if len(out) == before and can_render:
                out.append(
                    TilesetSelection(nid, node.resolved_uri, sse, dist, node.depth, node.geometric_error, node.refine, True)
                )


def select_3dtiles_sse(
    tree: TilesetTree,
    cam_pos: Vec3,
    fov_y_rad: Float32,
    viewport_h: Int,
    sse_threshold_px: Float32 = Float32(16.0),
) -> List[TilesetSelection]:
    """Selects active OGC 3D Tiles nodes for `cam_pos` using screen-space error (SSE) traversal."""
    var out = List[TilesetSelection]()
    if not tree.valid or tree.root < 0 or tree.root >= len(tree.nodes):
        return out^
    var p = _normalize_sse_params(fov_y_rad, viewport_h, sse_threshold_px)
    _select_sse_recurse(tree, tree.root, cam_pos, p[0], p[1], p[2], out)
    return out^


def _append_unique_int(mut lst: List[Int], val: Int):
    for i in range(len(lst)):
        if lst[i] == val:
            return
    lst.append(val)


def _select_sse_report_recurse(
    tree: TilesetTree,
    nid: Int,
    cam_pos: Vec3,
    vh: Int,
    thresh: Float32,
    denom_tan: Float32,
    resident_mask: List[Bool],
    mut keep_mask: List[Bool],
    mut report: TilesetSseReport,
) -> Bool:
    if nid < 0 or nid >= len(tree.nodes):
        return False
    ref node = tree.nodes[nid]
    if node.depth > report.max_depth_visited:
        report.max_depth_visited = node.depth
    var sd = _compute_node_sse(node, cam_pos, vh, denom_tan)
    var sse = sd[0]
    var dist = sd[1]
    var can_render = node.has_content and not node.is_external_tileset
    var should_refine = len(node.children) > 0 and sse > thresh
    var is_res = (nid < len(resident_mask)) and resident_mask[nid]

    if node.refine == TILESET_REFINE_ADD:
        var missing_any = False
        if can_render:
            if not is_res:
                _append_unique_int(report.to_load, nid)
                missing_any = True
            report.active.append(
                TilesetSelection(nid, node.resolved_uri, sse, dist, node.depth, node.geometric_error, node.refine, False)
            )
        if should_refine:
            for ci in range(len(node.children)):
                if _select_sse_report_recurse(tree, node.children[ci], cam_pos, vh, thresh, denom_tan, resident_mask, keep_mask, report):
                    missing_any = True
        return missing_any
    else:
        if not should_refine:
            if can_render:
                if not is_res:
                    _append_unique_int(report.to_load, nid)
                    report.active.append(
                        TilesetSelection(nid, node.resolved_uri, sse, dist, node.depth, node.geometric_error, node.refine, False)
                    )
                    return True
                report.active.append(
                    TilesetSelection(nid, node.resolved_uri, sse, dist, node.depth, node.geometric_error, node.refine, False)
                )
            else:
                report.skipped_nodes.append(nid)
            return False
        else:
            var before = len(report.active)
            var child_missing = False
            for ci in range(len(node.children)):
                if _select_sse_report_recurse(tree, node.children[ci], cam_pos, vh, thresh, denom_tan, resident_mask, keep_mask, report):
                    child_missing = True
            if child_missing and can_render and is_res:
                while len(report.active) > before:
                    var popped = report.active.pop()
                    if popped.node_id >= 0 and popped.node_id < len(keep_mask):
                        keep_mask[popped.node_id] = True
                report.active.append(
                    TilesetSelection(nid, node.resolved_uri, sse, dist, node.depth, node.geometric_error, node.refine, True)
                )
                return False
            if len(report.active) == before and can_render:
                if not is_res:
                    _append_unique_int(report.to_load, nid)
                report.active.append(
                    TilesetSelection(nid, node.resolved_uri, sse, dist, node.depth, node.geometric_error, node.refine, True)
                )
                return not is_res
            return child_missing


def select_3dtiles_sse_report(
    tree: TilesetTree,
    cam_pos: Vec3,
    fov_y_rad: Float32,
    viewport_h: Int,
    sse_threshold_px: Float32,
    resident_mask: List[Bool],
) -> TilesetSseReport:
    """Residency-aware OGC 3D Tiles SSE traversal with ghost-bypass fallback and eviction diffing."""
    var report = TilesetSseReport()
    if not tree.valid or tree.root < 0 or tree.root >= len(tree.nodes):
        return report^
    var p = _normalize_sse_params(fov_y_rad, viewport_h, sse_threshold_px)
    var keep_mask = List[Bool](length=len(tree.nodes), fill=False)
    _ = _select_sse_report_recurse(tree, tree.root, cam_pos, p[0], p[1], p[2], resident_mask, keep_mask, report)
    var active_mask = List[Bool](length=len(tree.nodes), fill=False)
    for i in range(len(report.active)):
        var nid = report.active[i].node_id
        if nid >= 0 and nid < len(active_mask):
            active_mask[nid] = True
    for i in range(min(len(resident_mask), len(tree.nodes))):
        if resident_mask[i] and not active_mask[i] and not keep_mask[i]:
            report.to_evict.append(i)
    return report^
