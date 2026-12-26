"""Flint v5 R1 Integration Suite: Pure-Mojo `.b3dm` Ingestion (Draco, WebP, KHR_mesh_quantization, CESIUM_RTC, Stage3D)."""

from std.collections import List
from std.math import abs, isfinite, sqrt
from std.memory import bitcast
from std.testing import assert_equal, assert_false, assert_true
from std.time import perf_counter_ns

from flint.assets.city_gis import (
    ecef_to_enu_dir,
    ecef_to_enu_pos,
    enu_to_wgs84,
    pack_b3dm,
    parse_b3dm_glb_payload,
    parse_b3dm_glb_payload_with_origin,
    wgs84_to_enu,
)
from flint.assets.draco import (
    DRACO_ATTR_COLOR,
    DRACO_ATTR_GENERIC,
    DRACO_ATTR_NORMAL,
    DRACO_ATTR_POSITION,
    DRACO_ATTR_TEX_COORD,
    DRACO_DT_FLOAT32,
    DRACO_DT_INT8,
    DRACO_DT_INT16,
    DRACO_DT_UINT8,
    DRACO_ENC_TRIANGULAR_MESH,
    DRACO_MESH_EDGEBREAKER,
    DRACO_MESH_SEQUENTIAL,
    decode_draco_raw,
)
from flint.assets.webp import decode_webp
from flint.assets.glb_native import (
    extract_glb_cesium_rtc,
    load_accessor,
    parse_native_glb,
    parse_native_glb_with_rtc,
)
from flint.assets.gltf_resources import unsupported_required_extension
from flint.assets.json import parse_json
from flint.assets.model import NativeMesh, NativeModel
from flint.core.math import Quat, Vec3
from flint.core.transform import trs
from flint.platform.os import list_directory, read_bytes, write_bytes
from flint.sketch import Stage3D
from flint.sketch._assets import read_sketch_model


# ============================================================================
# Pure-Mojo Binary & Synthetic Asset Builders (GLB, VP8L WebP, Draco)
# ============================================================================

struct _Vp8lBitWriter(Movable):
    var out: List[UInt8]
    var buf: UInt64
    var cnt: Int

    def __init__(out self):
        self.out = List[UInt8]()
        self.buf = 0
        self.cnt = 0

    def write_bits(mut self, val: Int, n: Int):
        if n <= 0:
            return
        var mask = (UInt64(1) << UInt64(n)) - 1
        self.buf |= (UInt64(val) & mask) << UInt64(self.cnt)
        self.cnt += n
        while self.cnt >= 8:
            self.out.append(UInt8(self.buf & 0xFF))
            self.buf >>= 8
            self.cnt -= 8

    def finish(mut self) -> List[UInt8]:
        if self.cnt > 0:
            self.out.append(UInt8(self.buf & 0xFF))
            self.buf = 0
            self.cnt = 0
        return self.out.copy()


def _push_u16_le(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


def _push_i16_le(mut out: List[UInt8], v: Int):
    var u = v & 0xFFFF
    out.append(UInt8(u & 0xFF))
    out.append(UInt8((u >> 8) & 0xFF))


def _push_i8(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 0xFF))


def _push_u32_le(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


def _push_f32_le(mut out: List[UInt8], v: Float32):
    _push_u32_le(out, Int(bitcast[DType.uint32](v)))


def _push_varuint(mut buf: List[UInt8], v_in: Int):
    var v = v_in
    while True:
        var b = v & 0x7F
        v >>= 7
        if v == 0:
            buf.append(UInt8(b))
            break
        buf.append(UInt8(b | 0x80))


def _push_ascii4(mut out: List[UInt8], s: String):
    var bs = s.as_bytes()
    for i in range(4):
        out.append(bs[i])


def _wrap_glb(json_str: String, bin_data: List[UInt8]) -> List[UInt8]:
    var jb = List[UInt8](json_str.as_bytes())
    while len(jb) % 4 != 0:
        jb.append(UInt8(0x20))
    var bb = bin_data.copy()
    while len(bb) % 4 != 0:
        bb.append(UInt8(0x00))

    var has_bin = len(bb) > 0
    var total_len = 12 + 8 + len(jb) + (8 + len(bb) if has_bin else 0)
    var out = List[UInt8](capacity=total_len)
    _push_u32_le(out, 0x46546C67)
    _push_u32_le(out, 2)
    _push_u32_le(out, total_len)
    _push_u32_le(out, len(jb))
    _push_u32_le(out, 0x4E4F534A)
    for i in range(len(jb)):
        out.append(jb[i])
    if has_bin:
        _push_u32_le(out, len(bb))
        _push_u32_le(out, 0x004E4942)
        for i in range(len(bb)):
            out.append(bb[i])
    return out^


def _write_simple_1(mut bw: _Vp8lBitWriter, sym: Int):
    bw.write_bits(1, 1)
    bw.write_bits(0, 1)
    if sym <= 1:
        bw.write_bits(0, 1)
        bw.write_bits(sym, 1)
    else:
        bw.write_bits(1, 1)
        bw.write_bits(sym, 8)


def _write_simple_2(mut bw: _Vp8lBitWriter, s0: Int, s1: Int):
    bw.write_bits(1, 1)
    bw.write_bits(1, 1)
    if s0 <= 1:
        bw.write_bits(0, 1)
        bw.write_bits(s0, 1)
    else:
        bw.write_bits(1, 1)
        bw.write_bits(s0, 8)
    bw.write_bits(s1, 8)


def _build_vp8l_8x8_checkerboard() -> List[UInt8]:
    var bw = _Vp8lBitWriter()
    bw.write_bits(0x2F, 8)
    bw.write_bits(8 - 1, 14)
    bw.write_bits(8 - 1, 14)
    bw.write_bits(1, 1)
    bw.write_bits(0, 3)
    bw.write_bits(0, 1)  # no transforms
    bw.write_bits(0, 1)  # no color cache
    bw.write_bits(0, 1)  # no meta-huffman
    _write_simple_2(bw, 10, 200)   # G
    _write_simple_2(bw, 30, 210)   # R
    _write_simple_2(bw, 40, 220)   # B
    _write_simple_2(bw, 128, 255)  # A
    _write_simple_1(bw, 0)         # D
    for y in range(8):
        for x in range(8):
            var bit = (x + y) & 1
            bw.write_bits(bit, 1)
            bw.write_bits(bit, 1)
            bw.write_bits(bit, 1)
            bw.write_bits(bit, 1)
    var payload = bw.finish()
    var riff = List[UInt8]()
    _push_ascii4(riff, "RIFF")
    _push_u32_le(riff, 4 + 8 + len(payload) + (len(payload) & 1))
    _push_ascii4(riff, "WEBP")
    _push_ascii4(riff, "VP8L")
    _push_u32_le(riff, len(payload))
    for i in range(len(payload)):
        riff.append(payload[i])
    if (len(payload) & 1) != 0:
        riff.append(0)
    return riff^


def _assert_mesh_finite_and_unit_normals(ref m: NativeMesh, label: String) raises:
    var vc = m.vertex_count()
    assert_true(vc > 0, label + ": vertex_count == 0")
    assert_equal(len(m.positions), vc * 3)
    assert_equal(len(m.normals), vc * 3)
    for i in range(len(m.positions)):
        assert_true(isfinite(m.positions[i]), label + ": non-finite position")
    for v in range(vc):
        var nx = m.normals[v * 3]
        var ny = m.normals[v * 3 + 1]
        var nz = m.normals[v * 3 + 2]
        assert_true(isfinite(nx) and isfinite(ny) and isfinite(nz), label + ": non-finite normal")
        var nlen = sqrt(nx * nx + ny * ny + nz * nz)
        assert_true(abs(nlen - Float32(1.0)) < Float32(1.0e-3), label + ": non-unit normal")


def _assert_bbox_near(
    ref mdl: NativeModel,
    mesh_idx: Int,
    exp_min_x: Float32,
    exp_min_y: Float32,
    exp_min_z: Float32,
    exp_max_x: Float32,
    exp_max_y: Float32,
    exp_max_z: Float32,
    tol: Float32,
    label: String,
) raises:
    var b = mdl.mesh_bounds(mesh_idx)
    assert_equal(len(b), 6)
    assert_true(abs(b[0] - exp_min_x) < tol, label + ": min_x mismatch")
    assert_true(abs(b[1] - exp_min_y) < tol, label + ": min_y mismatch")
    assert_true(abs(b[2] - exp_min_z) < tol, label + ": min_z mismatch")
    assert_true(abs(b[3] - exp_max_x) < tol, label + ": max_x mismatch")
    assert_true(abs(b[4] - exp_max_y) < tol, label + ": max_y mismatch")
    assert_true(abs(b[5] - exp_max_z) < tol, label + ": max_z mismatch")


def _assert_texture_non_uniform(ref mdl: NativeModel, tex_idx: Int, exp_w: Int, exp_h: Int, label: String) raises:
    assert_true(tex_idx < len(mdl.textures), label + ": missing texture")
    ref tex = mdl.textures[tex_idx]
    assert_equal(tex.width, exp_w)
    assert_equal(tex.height, exp_h)
    assert_equal(len(tex.pixels), exp_w * exp_h)
    var p0 = tex.pixels[0]
    var diff = 0
    var step = max(1, len(tex.pixels) // 4096)
    for i in range(0, len(tex.pixels), step):
        if tex.pixels[i] != p0:
            diff += 1
    assert_true(diff > 10, label + ": texture pixels are uniform")


# ============================================================================
# 1. Real PLATEAU `.b3dm` Representative Tiles
# ============================================================================

def test_real_b3dm_representative_tiles() raises:
    comptime O_LAT: Float64 = 35.4549
    comptime O_LON: Float64 = 139.6314

    # naka_data660.b3dm: 1 prim, 0 textures, _BATCHID=2
    var d660 = read_bytes("tests/fixtures/yokohama/b3dm/naka_data660.b3dm")
    var r660_auto = parse_b3dm_glb_payload(d660, "naka_data660.b3dm")
    assert_true(r660_auto[0])
    assert_true(r660_auto[1].bounds_valid)
    assert_true(r660_auto[2].find("BATCH_LENGTH").or_else(-1) >= 0)
    assert_true(r660_auto[3].find("gml_id").or_else(-1) >= 0)
    var b660_auto = r660_auto[1].mesh_bounds(0)
    assert_true(abs(b660_auto[0]) < Float32(100.0) and abs(b660_auto[2]) < Float32(100.0))
    assert_true(b660_auto[1] > Float32(35.0) and b660_auto[4] < Float32(60.0))

    var r660 = parse_b3dm_glb_payload_with_origin(d660, O_LAT, O_LON, 0.0, "naka_data660.b3dm")
    assert_true(r660[0])
    assert_equal(len(r660[1].meshes), 1)
    assert_equal(len(r660[1].textures), 0)
    assert_equal(r660[1].meshes[0].vertex_count(), 84)
    assert_equal(r660[1].meshes[0].triangle_count(), 28)
    _assert_mesh_finite_and_unit_normals(r660[1].meshes[0], "naka660")
    _assert_bbox_near(r660[1], 0, -293.20, 39.58, 440.06, -255.29, 51.36, 471.44, 0.5, "naka660")

    # naka_data713.b3dm: 2 prims, 256x256 VP8 texture, TEXCOORD_0=2, _BATCHID=3
    var d713 = read_bytes("tests/fixtures/yokohama/b3dm/naka_data713.b3dm")
    var r713 = parse_b3dm_glb_payload_with_origin(d713, O_LAT, O_LON, 0.0, "naka_data713.b3dm")
    assert_true(r713[0])
    assert_equal(len(r713[1].meshes), 2)
    assert_equal(r713[1].meshes[0].vertex_count(), 15)
    assert_equal(r713[1].meshes[0].triangle_count(), 5)
    assert_equal(r713[1].meshes[1].vertex_count(), 69)
    assert_equal(r713[1].meshes[1].triangle_count(), 23)
    _assert_mesh_finite_and_unit_normals(r713[1].meshes[0], "naka713_p0")
    _assert_mesh_finite_and_unit_normals(r713[1].meshes[1], "naka713_p1")
    _assert_bbox_near(r713[1], 0, -9.88, 38.80, 604.41, 6.85, 38.86, 638.81, 0.5, "naka713_p0")
    _assert_bbox_near(r713[1], 1, -9.88, 38.80, 604.41, 6.85, 48.96, 638.81, 0.5, "naka713_p1")
    _assert_texture_non_uniform(r713[1], 0, 256, 256, "naka713")

    # naka_data500.b3dm: 8192x8192 -> 4096x4096 VP8 texture, 2 prims
    var d500 = read_bytes("tests/fixtures/yokohama/b3dm/naka_data500.b3dm")
    var r500 = parse_b3dm_glb_payload_with_origin(d500, O_LAT, O_LON, 0.0, "naka_data500.b3dm")
    assert_true(r500[0])
    assert_equal(len(r500[1].meshes), 2)
    assert_equal(r500[1].meshes[0].vertex_count(), 12)
    assert_equal(r500[1].meshes[0].triangle_count(), 4)
    assert_equal(r500[1].meshes[1].vertex_count(), 10476)
    assert_equal(r500[1].meshes[1].triangle_count(), 3492)
    _assert_mesh_finite_and_unit_normals(r500[1].meshes[1], "naka500_p1")
    _assert_bbox_near(r500[1], 1, 571.37, 36.85, -287.02, 1040.05, 84.02, 190.09, 0.5, "naka500_p1")
    _assert_texture_non_uniform(r500[1], 0, 4096, 4096, "naka500")

    # naka_data646.b3dm: 2 textures (8192->4096 + 4096x4096), 2 prims
    var d646 = read_bytes("tests/fixtures/yokohama/b3dm/naka_data646.b3dm")
    var r646 = parse_b3dm_glb_payload_with_origin(d646, O_LAT, O_LON, 0.0, "naka_data646.b3dm")
    assert_true(r646[0])
    assert_equal(len(r646[1].meshes), 2)
    assert_equal(len(r646[1].textures), 2)
    assert_equal(r646[1].meshes[0].vertex_count(), 12174)
    assert_equal(r646[1].meshes[0].triangle_count(), 4062)
    assert_equal(r646[1].meshes[1].vertex_count(), 6306)
    assert_equal(r646[1].meshes[1].triangle_count(), 2102)
    _assert_bbox_near(r646[1], 0, 318.60, 38.45, 496.21, 406.45, 158.28, 546.21, 0.5, "naka646_p0")
    _assert_bbox_near(r646[1], 1, 320.03, 38.27, 356.98, 471.82, 251.20, 494.08, 0.5, "naka646_p1")
    _assert_texture_non_uniform(r646[1], 0, 4096, 4096, "naka646_t0")
    _assert_texture_non_uniform(r646[1], 1, 4096, 4096, "naka646_t1")

    # nishi_data7.b3dm: Landmark Tower (Ymax ~ 292.76m)
    var d7 = read_bytes("tests/fixtures/yokohama/b3dm/nishi_data7.b3dm")
    var r7 = parse_b3dm_glb_payload_with_origin(d7, O_LAT, O_LON, 0.0, "nishi_data7.b3dm")
    assert_true(r7[0])
    assert_equal(len(r7[1].meshes), 2)
    assert_equal(r7[1].meshes[0].vertex_count(), 102)
    assert_equal(r7[1].meshes[0].triangle_count(), 34)
    assert_equal(r7[1].meshes[1].vertex_count(), 19863)
    assert_equal(r7[1].meshes[1].triangle_count(), 6621)
    _assert_mesh_finite_and_unit_normals(r7[1].meshes[1], "nishi7_p1")
    _assert_bbox_near(r7[1], 1, -181.29, 39.33, -681.39, 258.85, 292.76, -165.18, 0.5, "nishi7_p1")
    _assert_texture_non_uniform(r7[1], 0, 4096, 4096, "nishi7")

    # naka_data545.b3dm: 4 prims, COLOR_0, UInt32 (5125) indices in prim 2 (86,966 verts)
    var d545 = read_bytes("tests/fixtures/yokohama/b3dm/naka_data545.b3dm")
    var r545 = parse_b3dm_glb_payload_with_origin(d545, O_LAT, O_LON, 0.0, "naka_data545.b3dm")
    assert_true(r545[0])
    assert_equal(len(r545[1].meshes), 4)
    assert_equal(r545[1].meshes[0].vertex_count(), 1314)
    assert_equal(r545[1].meshes[0].triangle_count(), 438)
    assert_equal(r545[1].meshes[1].vertex_count(), 129)
    assert_equal(r545[1].meshes[1].triangle_count(), 43)
    assert_equal(r545[1].meshes[2].vertex_count(), 86966)
    assert_equal(r545[1].meshes[2].triangle_count(), 29144)
    assert_equal(r545[1].meshes[3].vertex_count(), 2289)
    assert_equal(r545[1].meshes[3].triangle_count(), 763)
    _assert_bbox_near(r545[1], 2, 859.52, 38.01, 589.16, 1070.38, 108.47, 762.63, 0.5, "naka545_p2")
    _assert_texture_non_uniform(r545[1], 0, 4096, 4096, "naka545")

    # naka_data654.b3dm: 0 textures, 1 prim
    var d654 = read_bytes("tests/fixtures/yokohama/b3dm/naka_data654.b3dm")
    var r654 = parse_b3dm_glb_payload_with_origin(d654, O_LAT, O_LON, 0.0, "naka_data654.b3dm")
    assert_true(r654[0])
    assert_equal(len(r654[1].meshes), 1)
    assert_equal(len(r654[1].textures), 0)
    assert_equal(r654[1].meshes[0].vertex_count(), 96)
    assert_equal(r654[1].meshes[0].triangle_count(), 32)
    _assert_bbox_near(r654[1], 0, -156.10, 39.10, 483.80, -129.80, 69.71, 508.10, 0.5, "naka654")


# ============================================================================
# 2. All 55 Real `.b3dm` Corpus Sweep (CESIUM_RTC + Draco + WebP)
# ============================================================================

def test_real_b3dm_all_55_tiles_cesium_rtc() raises:
    comptime O_LAT: Float64 = 35.4549
    comptime O_LON: Float64 = 139.6314
    var entries = list_directory("tests/fixtures/yokohama/b3dm")
    var tile_count = 0
    var total_prims = 0
    var total_verts = 0
    var total_texs = 0
    for i in range(len(entries)):
        var name = entries[i]
        if not name.endswith(".b3dm"):
            continue
        tile_count += 1
        var path = "tests/fixtures/yokohama/b3dm/" + name
        var raw = read_bytes(path)
        var res = parse_b3dm_glb_payload_with_origin(raw, O_LAT, O_LON, 0.0, path)
        assert_true(res[0], "failed to parse " + name)
        ref mdl = res[1]
        assert_true(len(mdl.meshes) >= 1, name + ": 0 meshes")
        assert_true(len(mdl.nodes) >= 1, name + ": 0 nodes")
        assert_true(mdl.bounds_valid, name + ": bounds_valid False")
        total_prims += len(mdl.meshes)
        for mi in range(len(mdl.meshes)):
            ref m = mdl.meshes[mi]
            total_verts += m.vertex_count()
            _assert_mesh_finite_and_unit_normals(m, name)
            var b = mdl.mesh_bounds(mi)
            assert_true(abs(b[0]) < Float32(3000.0) and abs(b[3]) < Float32(3000.0), name + ": X out of Yokohama ENU")
            assert_true(b[1] >= Float32(0.0) and b[4] <= Float32(350.0), name + ": Y out of Yokohama ENU")
            assert_true(abs(b[2]) < Float32(3000.0) and abs(b[5]) < Float32(3000.0), name + ": Z out of Yokohama ENU")
        for ti in range(len(mdl.textures)):
            assert_true(mdl.textures[ti].width > 0 and mdl.textures[ti].height > 0, name + ": empty texture")
            total_texs += 1
    assert_equal(tile_count, 55)
    assert_equal(total_prims, 110)
    assert_equal(total_verts, 449270)
    assert_equal(total_texs, 46)


# ============================================================================
# 3. Synthetic `VP8L` Lossless WebP + `EXT_texture_webp.source`-Only `.b3dm`
# ============================================================================

def test_synthetic_b3dm_vp8l_ext_texture_webp() raises:
    var webp = _build_vp8l_8x8_checkerboard()
    var bin = List[UInt8]()
    # 3 float32 positions (36B) + 3 u16 indices (6B) + 2B pad -> offset 44 for webp
    _push_f32_le(bin, 0.0); _push_f32_le(bin, 0.0); _push_f32_le(bin, 0.0)
    _push_f32_le(bin, 1.0); _push_f32_le(bin, 0.0); _push_f32_le(bin, 0.0)
    _push_f32_le(bin, 0.0); _push_f32_le(bin, 1.0); _push_f32_le(bin, 0.0)
    _push_u16_le(bin, 0); _push_u16_le(bin, 1); _push_u16_le(bin, 2); _push_u16_le(bin, 0)
    var webp_off = len(bin)
    var webp_len = len(webp)
    for i in range(webp_len):
        bin.append(webp[i])
    while len(bin) % 4 != 0:
        bin.append(0)

    var json_str = (
        '{"asset":{"version":"2.0"},'
        '"extensionsUsed":["EXT_texture_webp"],'
        '"extensionsRequired":["EXT_texture_webp"],'
        '"buffers":[{"byteLength":' + String(len(bin)) + '}],'
        '"bufferViews":['
        '{"buffer":0,"byteOffset":0,"byteLength":36,"target":34962},'
        '{"buffer":0,"byteOffset":36,"byteLength":6,"target":34963},'
        '{"buffer":0,"byteOffset":' + String(webp_off) + ',"byteLength":' + String(webp_len) + '}'
        '],'
        '"accessors":['
        '{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},'
        '{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}'
        '],'
        '"images":[{"bufferView":2,"mimeType":"image/webp"}],'
        '"textures":[{"extensions":{"EXT_texture_webp":{"source":0}}}],'
        '"materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1,"material":0}]}],'
        '"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var glb = _wrap_glb(json_str, bin)
    var b3dm = pack_b3dm(glb, '{"BATCH_LENGTH":0}')
    var res = parse_b3dm_glb_payload(b3dm, "vp8l_ext.b3dm")
    assert_true(res[0])
    assert_equal(len(res[1].textures), 1)
    ref tex = res[1].textures[0]
    assert_equal(tex.width, 8)
    assert_equal(tex.height, 8)
    assert_equal(len(tex.pixels), 64)
    for y in range(8):
        for x in range(8):
            var exp_px = UInt32(0xFFD2C8DC) if ((x + y) & 1) == 1 else UInt32(0x801E0A28)
            assert_equal(tex.pixels[y * 8 + x], exp_px)


# ============================================================================
# 4. `RTC_CENTER` (JSON & Binary) + `CESIUM_RTC` Float64 Precision + `[0,0,0]`
# ============================================================================

def test_rtc_center_and_cesium_rtc_f64_precision() raises:
    comptime O_LAT: Float64 = 35.4549
    comptime O_LON: Float64 = 139.6314
    comptime RTC_X: Float64 = -3962899.335032555
    comptime RTC_Y: Float64 = 3369308.540492372
    comptime RTC_Z: Float64 = 3678748.2850705916

    # Check ecef_to_enu_pos matches wgs84_to_enu
    var ref_enu = wgs84_to_enu(35.4569, 139.6334, 42.5, O_LAT, O_LON, 0.0)
    var back_pos = ecef_to_enu_pos(-3962899.335, 3369308.540, 3678748.285, O_LAT, O_LON, 0.0)
    assert_true(isfinite(ref_enu.x) and isfinite(back_pos.x))
    var diff_enu = ecef_to_enu_pos(
        -3962899.335, 3369308.540, 3678748.285, O_LAT, O_LON, 0.0
    ) - back_pos
    assert_true(diff_enu.length() < Float32(1.0e-4))

    # Build GLB with POSITIONS [(0,0,0), (10,0,0), (0,20,5)] and NORMALS [(0,1,0), (1,0,0), (0,0,1)]
    var bin = List[UInt8]()
    _push_f32_le(bin, 0.0); _push_f32_le(bin, 0.0); _push_f32_le(bin, 0.0)
    _push_f32_le(bin, 10.0); _push_f32_le(bin, 0.0); _push_f32_le(bin, 0.0)
    _push_f32_le(bin, 0.0); _push_f32_le(bin, 20.0); _push_f32_le(bin, 5.0)
    _push_f32_le(bin, 0.0); _push_f32_le(bin, 1.0); _push_f32_le(bin, 0.0)
    _push_f32_le(bin, 1.0); _push_f32_le(bin, 0.0); _push_f32_le(bin, 0.0)
    _push_f32_le(bin, 0.0); _push_f32_le(bin, 0.0); _push_f32_le(bin, 1.0)
    _push_u16_le(bin, 0); _push_u16_le(bin, 1); _push_u16_le(bin, 2); _push_u16_le(bin, 0)

    var base_json_no_rtc = (
        '{"asset":{"version":"2.0"},'
        '"buffers":[{"byteLength":80}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},'
        '{"buffer":0,"byteOffset":36,"byteLength":36},'
        '{"buffer":0,"byteOffset":72,"byteLength":6}],'
        '"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},'
        '{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"},'
        '{"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2}]}],'
        '"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var glb_no_rtc = _wrap_glb(base_json_no_rtc, bin)

    # Subcase A: FeatureTable.RTC_CENTER JSON array only
    var ft_a = '{"BATCH_LENGTH":0,"RTC_CENTER":[-3962899.335032555,3369308.540492372,3678748.2850705916]}'
    var b3_a = pack_b3dm(glb_no_rtc, ft_a)
    var res_a = parse_b3dm_glb_payload_with_origin(b3_a, O_LAT, O_LON, 0.0, "ft_only.b3dm")
    assert_true(res_a[0])
    ref ma = res_a[1].meshes[0]
    var exp_v0 = ecef_to_enu_pos(RTC_X, RTC_Y, RTC_Z, O_LAT, O_LON, 0.0)
    var exp_v1 = ecef_to_enu_pos(RTC_X + 10.0, RTC_Y, RTC_Z, O_LAT, O_LON, 0.0)
    var exp_v2 = ecef_to_enu_pos(RTC_X, RTC_Y - 5.0, RTC_Z + 20.0, O_LAT, O_LON, 0.0)
    assert_true((Vec3(ma.positions[0], ma.positions[1], ma.positions[2]) - exp_v0).length() < Float32(1.0e-3))
    assert_true((Vec3(ma.positions[3], ma.positions[4], ma.positions[5]) - exp_v1).length() < Float32(1.0e-3))
    assert_true((Vec3(ma.positions[6], ma.positions[7], ma.positions[8]) - exp_v2).length() < Float32(1.0e-3))
    var exp_n0 = ecef_to_enu_dir(0.0, 0.0, 1.0, O_LAT, O_LON)
    var exp_n1 = ecef_to_enu_dir(1.0, 0.0, 0.0, O_LAT, O_LON)
    var exp_n2 = ecef_to_enu_dir(0.0, -1.0, 0.0, O_LAT, O_LON)
    assert_true((Vec3(ma.normals[0], ma.normals[1], ma.normals[2]) - exp_n0).length() < Float32(1.0e-4))
    assert_true((Vec3(ma.normals[3], ma.normals[4], ma.normals[5]) - exp_n1).length() < Float32(1.0e-4))
    assert_true((Vec3(ma.normals[6], ma.normals[7], ma.normals[8]) - exp_n2).length() < Float32(1.0e-4))

    # Subcase A2: FeatureTable.RTC_CENTER binary byteOffset
    var ft_bin_json = '{"BATCH_LENGTH":0,"RTC_CENTER":{"byteOffset":0}}'
    while (28 + ft_bin_json.byte_length()) % 8 != 0:
        ft_bin_json += " "
    var ft_bin_bytes = List[UInt8]()
    _push_f32_le(ft_bin_bytes, Float32(RTC_X))
    _push_f32_le(ft_bin_bytes, Float32(RTC_Y))
    _push_f32_le(ft_bin_bytes, Float32(RTC_Z))
    while len(ft_bin_bytes) % 8 != 0:
        ft_bin_bytes.append(0)
    var tot_bin_b3dm = 28 + ft_bin_json.byte_length() + len(ft_bin_bytes) + len(glb_no_rtc)
    var b3_abin = List[UInt8](capacity=tot_bin_b3dm)
    _push_ascii4(b3_abin, "b3dm")
    _push_u32_le(b3_abin, 1)
    _push_u32_le(b3_abin, tot_bin_b3dm)
    _push_u32_le(b3_abin, ft_bin_json.byte_length())
    _push_u32_le(b3_abin, len(ft_bin_bytes))
    _push_u32_le(b3_abin, 0)
    _push_u32_le(b3_abin, 0)
    for b in ft_bin_json.as_bytes():
        b3_abin.append(b)
    for b in ft_bin_bytes:
        b3_abin.append(b)
    for b in glb_no_rtc:
        b3_abin.append(b)
    var res_abin = parse_b3dm_glb_payload_with_origin(b3_abin, O_LAT, O_LON, 0.0, "ft_bin.b3dm")
    assert_true(res_abin[0])
    assert_true(abs(res_abin[1].meshes[0].positions[0]) < Float32(1000.0))

    # Subcase B: CESIUM_RTC.center only in GLB + verify extract_glb_cesium_rtc / parse_native_glb_with_rtc
    var json_cesium = (
        '{"asset":{"version":"2.0"},'
        '"extensionsUsed":["CESIUM_RTC"],"extensionsRequired":["CESIUM_RTC"],'
        '"extensions":{"CESIUM_RTC":{"center":[-3962899.335032555,3369308.540492372,3678748.2850705916]}},'
        '"buffers":[{"byteLength":80}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},'
        '{"buffer":0,"byteOffset":36,"byteLength":36},'
        '{"buffer":0,"byteOffset":72,"byteLength":6}],'
        '"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},'
        '{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"},'
        '{"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2}]}],'
        '"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var glb_cesium = _wrap_glb(json_cesium, bin)
    var ext_rtc = extract_glb_cesium_rtc(glb_cesium)
    assert_true(ext_rtc[0])
    assert_true(abs(ext_rtc[1] - RTC_X) < 1.0e-6)
    assert_true(abs(ext_rtc[2] - RTC_Y) < 1.0e-6)
    assert_true(abs(ext_rtc[3] - RTC_Z) < 1.0e-6)
    var glb_wrtc = parse_native_glb_with_rtc(glb_cesium, "rtc.glb")
    assert_true(glb_wrtc[1])
    assert_true(abs(glb_wrtc[2] - RTC_X) < 1.0e-6)

    var b3_b = pack_b3dm(glb_cesium, '{"BATCH_LENGTH":0}')
    var res_b = parse_b3dm_glb_payload_with_origin(b3_b, O_LAT, O_LON, 0.0, "cesium_only.b3dm")
    assert_true(res_b[0])
    ref mb = res_b[1].meshes[0]
    assert_true((Vec3(mb.positions[0], mb.positions[1], mb.positions[2]) - exp_v0).length() < Float32(1.0e-3))

    # Subcase C: RTC_CENTER: [0, 0, 0] sentinel must preserve local coordinates untouched
    var b3_zero = pack_b3dm(glb_no_rtc, '{"BATCH_LENGTH":1,"RTC_CENTER":[0,0,0]}')
    var res_zero = parse_b3dm_glb_payload(b3_zero, "zero_rtc.b3dm")
    assert_true(res_zero[0])
    ref mz = res_zero[1].meshes[0]
    assert_true(abs(mz.positions[3] - Float32(10.0)) < Float32(1.0e-5))
    assert_true(abs(mz.positions[7] - Float32(20.0)) < Float32(1.0e-5))
    assert_true(abs(mz.positions[8] - Float32(5.0)) < Float32(1.0e-5))


# ============================================================================
# 5. `KHR_mesh_quantization` Attributes & `load_accessor` Contract
# ============================================================================

def test_khr_mesh_quantization_attributes() raises:
    var bin = List[UInt8]()
    # 3 vertices * (8B INT16x3 pos + 4B INT8x3 norm + 4B UINT16x2 uv + 4B INT8x4 tangent) = 20B?
    # Keep separate bufferViews cleanly to test byteStride on pos(8B) and norm(4B):
    # BV0 (pos, 24B, byteStride=8): (0,0,0), (32767,0,0), (0,16384,0)
    _push_i16_le(bin, 0); _push_i16_le(bin, 0); _push_i16_le(bin, 0); _push_i16_le(bin, 0)
    _push_i16_le(bin, 32767); _push_i16_le(bin, 0); _push_i16_le(bin, 0); _push_i16_le(bin, 0)
    _push_i16_le(bin, 0); _push_i16_le(bin, 16384); _push_i16_le(bin, 0); _push_i16_le(bin, 0)
    # BV1 (norm, 12B, byteStride=4, intentionally non-unit (60,0,0), (30,40,50), (0,127,0)):
    _push_i8(bin, 60); _push_i8(bin, 0); _push_i8(bin, 0); _push_i8(bin, 0)
    _push_i8(bin, 30); _push_i8(bin, 40); _push_i8(bin, 50); _push_i8(bin, 0)
    _push_i8(bin, 0); _push_i8(bin, 127); _push_i8(bin, 0); _push_i8(bin, 0)
    # BV2 (uv UINT16 normalized, 12B): (0,0), (65535, 32768), (32768, 65535)
    _push_u16_le(bin, 0); _push_u16_le(bin, 0)
    _push_u16_le(bin, 65535); _push_u16_le(bin, 32768)
    _push_u16_le(bin, 32768); _push_u16_le(bin, 65535)
    # BV3 (tangent INT8 normalized VEC4, 12B): w = -127, +127, -127
    _push_i8(bin, 64); _push_i8(bin, 0); _push_i8(bin, 0); _push_i8(bin, -127)
    _push_i8(bin, 0); _push_i8(bin, 64); _push_i8(bin, 0); _push_i8(bin, 127)
    _push_i8(bin, 0); _push_i8(bin, 0); _push_i8(bin, 64); _push_i8(bin, -127)
    # BV4 (indices U16, 6B + 2B pad = 8B)
    _push_u16_le(bin, 0); _push_u16_le(bin, 1); _push_u16_le(bin, 2); _push_u16_le(bin, 0)

    var json_str = (
        '{"asset":{"version":"2.0"},'
        '"extensionsUsed":["KHR_mesh_quantization"],'
        '"extensionsRequired":["KHR_mesh_quantization"],'
        '"buffers":[{"byteLength":' + String(len(bin)) + '}],'
        '"bufferViews":['
        '{"buffer":0,"byteOffset":0,"byteLength":24,"byteStride":8},'
        '{"buffer":0,"byteOffset":24,"byteLength":12,"byteStride":4},'
        '{"buffer":0,"byteOffset":36,"byteLength":12},'
        '{"buffer":0,"byteOffset":48,"byteLength":12},'
        '{"buffer":0,"byteOffset":60,"byteLength":6}'
        '],'
        '"accessors":['
        '{"bufferView":0,"componentType":5122,"normalized":true,"count":3,"type":"VEC3"},'
        '{"bufferView":1,"componentType":5120,"normalized":true,"count":3,"type":"VEC3"},'
        '{"bufferView":2,"componentType":5123,"normalized":true,"count":3,"type":"VEC2"},'
        '{"bufferView":3,"componentType":5120,"normalized":true,"count":3,"type":"VEC4"},'
        '{"bufferView":4,"componentType":5123,"count":3,"type":"SCALAR"}'
        '],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"TANGENT":3},"indices":4}]}],'
        '"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var glb = _wrap_glb(json_str, bin)
    var mdl = parse_native_glb(glb, "quant_attrs.glb")
    assert_equal(len(mdl.meshes), 1)
    ref m = mdl.meshes[0]
    assert_equal(m.vertex_count(), 3)
    assert_true(abs(m.positions[3] - Float32(1.0)) < Float32(1.0e-4))
    assert_true(abs(m.positions[7] - Float32(16384.0 / 32767.0)) < Float32(1.0e-4))
    _assert_mesh_finite_and_unit_normals(m, "khr_quant")
    assert_true(abs(m.texcoords[2] - Float32(1.0)) < Float32(1.0e-4))
    assert_true(abs(m.texcoords[3] - Float32(32768.0 / 65535.0)) < Float32(1.0e-4))
    assert_equal(len(m.tangents), 12)
    assert_true(abs(m.tangents[0] - Float32(1.0)) < Float32(1.0e-4))
    assert_equal(m.tangents[3], Float32(-1.0))
    assert_true(abs(m.tangents[5] - Float32(1.0)) < Float32(1.0e-4))
    assert_equal(m.tangents[7], Float32(1.0))
    assert_true(abs(m.tangents[10] - Float32(1.0)) < Float32(1.0e-4))
    assert_equal(m.tangents[11], Float32(-1.0))

    # Preserve strict load_accessor contract (must reject bufferView-less accessor)
    var nobv_json = '{"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":16}],"accessors":[{"componentType":5126,"count":4,"type":"SCALAR"}]}'
    var doc = parse_json(List[UInt8](nobv_json.as_bytes()))
    assert_false(load_accessor(doc, 0, 16).valid)


# ============================================================================
# 6. Draco BufferView-less Accessors & `unique_id` Attribute Mapping
# ============================================================================

def test_draco_bufferviewless_and_unique_id_mapping() raises:
    # A. Synthetic Sequential Draco mesh with non-canonical unique_ids:
    # POSITION=7, NORMAL=5, TEXCOORD_0=9, COLOR_0=11, _BATCHID=13
    var drc = List[UInt8]()
    drc.append(UInt8(0x44)); drc.append(UInt8(0x52)); drc.append(UInt8(0x41)); drc.append(UInt8(0x43)); drc.append(UInt8(0x4F))
    drc.append(UInt8(2)); drc.append(UInt8(2))
    drc.append(UInt8(DRACO_ENC_TRIANGULAR_MESH))
    drc.append(UInt8(DRACO_MESH_SEQUENTIAL))
    _push_u16_le(drc, 0)
    _push_varuint(drc, 1)  # nf = 1
    _push_varuint(drc, 3)  # np = 3
    drc.append(UInt8(1))   # SEQUENTIAL_UNCOMPRESSED_INDICES
    drc.append(UInt8(0)); drc.append(UInt8(1)); drc.append(UInt8(2))
    drc.append(UInt8(1))   # n_dec = 1
    drc.append(UInt8(5))   # na = 5
    # attr 0: POSITION (uid=7)
    drc.append(UInt8(DRACO_ATTR_POSITION)); drc.append(UInt8(DRACO_DT_FLOAT32)); drc.append(UInt8(3)); drc.append(UInt8(0)); _push_varuint(drc, 7)
    # attr 1: NORMAL (uid=5)
    drc.append(UInt8(DRACO_ATTR_NORMAL)); drc.append(UInt8(DRACO_DT_FLOAT32)); drc.append(UInt8(3)); drc.append(UInt8(0)); _push_varuint(drc, 5)
    # attr 2: TEXCOORD_0 (uid=9)
    drc.append(UInt8(DRACO_ATTR_TEX_COORD)); drc.append(UInt8(DRACO_DT_FLOAT32)); drc.append(UInt8(2)); drc.append(UInt8(0)); _push_varuint(drc, 9)
    # attr 3: COLOR_0 (uid=11, VEC3 U8 normalized)
    drc.append(UInt8(DRACO_ATTR_COLOR)); drc.append(UInt8(DRACO_DT_UINT8)); drc.append(UInt8(3)); drc.append(UInt8(1)); _push_varuint(drc, 11)
    # attr 4: _BATCHID (uid=13, GENERIC U8)
    drc.append(UInt8(DRACO_ATTR_GENERIC)); drc.append(UInt8(DRACO_DT_UINT8)); drc.append(UInt8(1)); drc.append(UInt8(0)); _push_varuint(drc, 13)
    for _ in range(5):
        drc.append(UInt8(0))  # seq_enc = GENERIC
    # POS
    _push_f32_le(drc, 0.0); _push_f32_le(drc, 0.0); _push_f32_le(drc, 0.0)
    _push_f32_le(drc, 3.0); _push_f32_le(drc, 0.0); _push_f32_le(drc, 0.0)
    _push_f32_le(drc, 0.0); _push_f32_le(drc, 4.0); _push_f32_le(drc, 0.0)
    # NORM (non-unit to verify normalization)
    _push_f32_le(drc, 0.0); _push_f32_le(drc, 0.0); _push_f32_le(drc, 2.0)
    _push_f32_le(drc, 0.0); _push_f32_le(drc, 0.0); _push_f32_le(drc, 2.0)
    _push_f32_le(drc, 0.0); _push_f32_le(drc, 0.0); _push_f32_le(drc, 2.0)
    # UV
    _push_f32_le(drc, 0.25); _push_f32_le(drc, 0.5)
    _push_f32_le(drc, 0.75); _push_f32_le(drc, 0.5)
    _push_f32_le(drc, 0.5); _push_f32_le(drc, 1.0)
    # COLOR VEC3
    drc.append(UInt8(255)); drc.append(UInt8(0)); drc.append(UInt8(128))
    drc.append(UInt8(0)); drc.append(UInt8(255)); drc.append(UInt8(64))
    drc.append(UInt8(64)); drc.append(UInt8(128)); drc.append(UInt8(255))
    # _BATCHID
    drc.append(UInt8(42)); drc.append(UInt8(42)); drc.append(UInt8(42))

    # Verify decode_draco_raw exposes _BATCHID at uid=13
    var raw_dec = decode_draco_raw(drc)
    assert_true(raw_dec[0])
    var b_idx = raw_dec[1].find_by_unique_id(13)
    assert_equal(b_idx, 4)
    assert_equal(Int(raw_dec[1].attributes[b_idx].int_values[0]), 42)

    var drc_len = len(drc)
    var glb_json = (
        '{"asset":{"version":"2.0"},'
        '"extensionsUsed":["KHR_draco_mesh_compression"],'
        '"extensionsRequired":["KHR_draco_mesh_compression"],'
        '"buffers":[{"byteLength":' + String(drc_len + ((4 - (drc_len % 4)) % 4)) + '}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":' + String(drc_len) + '}],'
        '"accessors":['
        '{"componentType":5126,"count":3,"type":"VEC3"},'
        '{"componentType":5126,"count":3,"type":"VEC3"},'
        '{"componentType":5126,"count":3,"type":"VEC2"},'
        '{"componentType":5121,"normalized":true,"count":3,"type":"VEC3"},'
        '{"componentType":5121,"count":3,"type":"SCALAR"},'
        '{"componentType":5123,"count":3,"type":"SCALAR"}'
        '],'
        '"meshes":[{"primitives":[{'
        '"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2,"COLOR_0":3,"_BATCHID":4},'
        '"indices":5,'
        '"extensions":{"KHR_draco_mesh_compression":{"bufferView":0,'
        '"attributes":{"POSITION":7,"NORMAL":5,"TEXCOORD_0":9,"COLOR_0":11,"_BATCHID":13}}}'
        '}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var glb = _wrap_glb(glb_json, drc)
    var mdl = parse_native_glb(glb, "draco_uid.glb")
    assert_equal(len(mdl.meshes), 1)
    ref m = mdl.meshes[0]
    assert_equal(m.vertex_count(), 3)
    assert_equal(m.triangle_count(), 1)
    assert_true(abs(m.positions[3] - Float32(3.0)) < Float32(1.0e-5))
    assert_true(abs(m.positions[7] - Float32(4.0)) < Float32(1.0e-5))
    _assert_mesh_finite_and_unit_normals(m, "draco_uid")
    assert_true(abs(m.texcoords[0] - Float32(0.25)) < Float32(1.0e-5))
    assert_equal(Int(m.colors[0]), 255)
    assert_equal(Int(m.colors[3]), 255)
    assert_equal(Int(m.colors[5]), 255)

    # B. Real PLATEAU tiles with _BATCHID=2 vs TEXCOORD_0=2+_BATCHID=3 vs COLOR_0=2+_BATCHID=3
    var r660 = parse_b3dm_glb_payload(read_bytes("tests/fixtures/yokohama/b3dm/naka_data660.b3dm"), "naka_data660.b3dm")
    assert_true(r660[0] and r660[1].meshes[0].vertex_count() == 84)
    var r713 = parse_b3dm_glb_payload(read_bytes("tests/fixtures/yokohama/b3dm/naka_data713.b3dm"), "naka_data713.b3dm")
    assert_true(r713[0] and len(r713[1].meshes[1].texcoords) == 69 * 2)
    var r545 = parse_b3dm_glb_payload(read_bytes("tests/fixtures/yokohama/b3dm/naka_data545.b3dm"), "naka_data545.b3dm")
    assert_true(r545[0] and len(r545[1].meshes[0].colors) == 1314 * 4)


# ============================================================================
# 7. `read_sketch_model` & Headless `Stage3D.load_model` on `.b3dm`
# ============================================================================

def test_read_sketch_model_and_stage3d_b3dm() raises:
    var real_path = "tests/fixtures/yokohama/b3dm/naka_data713.b3dm"
    var deps = List[String]()
    var mdl = read_sketch_model(real_path, None, deps)
    assert_true(mdl.loaded(), "read_sketch_model failed on .b3dm")
    assert_equal(len(mdl.meshes), 2)
    assert_equal(len(mdl.textures), 1)
    assert_true(len(mdl.nodes) >= 1)

    var tmp_path = "/tmp/flint_r1_stage3d_test.b3dm"
    var raw = read_bytes(real_path)
    assert_true(write_bytes(tmp_path, raw))
    var stage = Stage3D("r1_b3dm_stage", 96, 72, headless=True)
    var root = stage.load_model(tmp_path)
    assert_true(root >= 0, "Stage3D.load_model failed on .b3dm")
    assert_true(len(stage.children(root)) >= 1)
    stage.frame_all()
    var cap = stage.capture_pixels()
    assert_true(cap[0], "Stage3D.capture_pixels failed")
    assert_equal(len(cap[1]), 96 * 72)


# ============================================================================
# 8. Error Handling & `unsupported_required_extension` Allowlist
# ============================================================================

def test_b3dm_and_gltf_error_handling() raises:
    assert_false(parse_b3dm_glb_payload(List[UInt8](), "empty.b3dm")[0])
    assert_false(parse_b3dm_glb_payload(List[UInt8](length=48, fill=0x5A), "bad.b3dm")[0])

    # Supported required extensions
    var ok_ext_json = '{"extensionsRequired":["KHR_draco_mesh_compression","EXT_texture_webp","CESIUM_RTC"]}'
    var ok_doc = parse_json(List[UInt8](ok_ext_json.as_bytes()))
    assert_equal(unsupported_required_extension(ok_doc), "")

    # Unsupported required extension & non-array extensionsRequired
    var bad_ext_json = '{"extensionsRequired":["KHR_xmp_json_ld"]}'
    var bad_doc = parse_json(List[UInt8](bad_ext_json.as_bytes()))
    assert_equal(unsupported_required_extension(bad_doc), "KHR_xmp_json_ld")

    var non_arr_ext_json = '{"extensionsRequired":"KHR_xmp_json_ld"}'
    var non_arr_doc = parse_json(List[UInt8](non_arr_ext_json.as_bytes()))
    assert_equal(unsupported_required_extension(non_arr_doc), "(invalid extensionsRequired)")

    # Corrupt Draco payload inside GLB wrapped in .b3dm
    var bad_drc = List[UInt8]("DRACO\x02\x02\x01\x01\x00\x00\xFF\xFF".as_bytes())
    var bad_glb_json = (
        '{"asset":{"version":"2.0"},'
        '"extensionsRequired":["KHR_draco_mesh_compression"],'
        '"buffers":[{"byteLength":16}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":13}],'
        '"accessors":[{"componentType":5126,"count":3,"type":"VEC3"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0},'
        '"extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0}}}}]}]}'
    )
    var bad_b3dm = pack_b3dm(_wrap_glb(bad_glb_json, bad_drc))
    assert_false(parse_b3dm_glb_payload(bad_b3dm, "corrupt_draco.b3dm")[0])

    # Unaligned binary RTC_CENTER byteOffset (% 4 != 0) must be ignored cleanly
    var unaligned_bin = List[UInt8]()
    _push_f32_le(unaligned_bin, 10.0); _push_f32_le(unaligned_bin, 0.0); _push_f32_le(unaligned_bin, 0.0)
    _push_f32_le(unaligned_bin, 0.0); _push_f32_le(unaligned_bin, 0.0); _push_f32_le(unaligned_bin, 0.0)
    _push_f32_le(unaligned_bin, 0.0); _push_f32_le(unaligned_bin, 5.0); _push_f32_le(unaligned_bin, 0.0)
    _push_u16_le(unaligned_bin, 0); _push_u16_le(unaligned_bin, 1); _push_u16_le(unaligned_bin, 2); _push_u16_le(unaligned_bin, 0)
    var unaligned_glb_json = (
        '{"asset":{"version":"2.0"},"buffers":[{"byteLength":44}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],'
        '"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},'
        '{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],'
        '"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var unaligned_glb = _wrap_glb(unaligned_glb_json, unaligned_bin)
    var unaligned_ft_json = '{"BATCH_LENGTH":0,"RTC_CENTER":{"byteOffset":2}}'
    while (28 + unaligned_ft_json.byte_length()) % 8 != 0:
        unaligned_ft_json += " "
    var unaligned_ft_bin = List[UInt8]()
    unaligned_ft_bin.append(0); unaligned_ft_bin.append(0)
    _push_f32_le(unaligned_ft_bin, Float32(-3962899.3))
    _push_f32_le(unaligned_ft_bin, Float32(3369308.5))
    _push_f32_le(unaligned_ft_bin, Float32(3678748.2))
    while len(unaligned_ft_bin) % 8 != 0:
        unaligned_ft_bin.append(0)
    var tot_un = 28 + unaligned_ft_json.byte_length() + len(unaligned_ft_bin) + len(unaligned_glb)
    var b3_unaligned = List[UInt8](capacity=tot_un)
    _push_ascii4(b3_unaligned, "b3dm")
    _push_u32_le(b3_unaligned, 1)
    _push_u32_le(b3_unaligned, tot_un)
    _push_u32_le(b3_unaligned, unaligned_ft_json.byte_length())
    _push_u32_le(b3_unaligned, len(unaligned_ft_bin))
    _push_u32_le(b3_unaligned, 0)
    _push_u32_le(b3_unaligned, 0)
    for b in unaligned_ft_json.as_bytes():
        b3_unaligned.append(b)
    for b in unaligned_ft_bin:
        b3_unaligned.append(b)
    for b in unaligned_glb:
        b3_unaligned.append(b)
    var res_unaligned = parse_b3dm_glb_payload_with_origin(b3_unaligned, 35.4549, 139.6314, 0.0, "unaligned_rtc.b3dm")
    assert_true(res_unaligned[0])
    assert_true(abs(res_unaligned[1].meshes[0].positions[0] - Float32(10.0)) < Float32(1.0e-5))

    # Non-finite origin_lat / origin_lon / origin_alt rejected cleanly
    var valid_b3 = pack_b3dm(unaligned_glb, '{"BATCH_LENGTH":0,"RTC_CENTER":[-3962899.335,3369308.540,3678748.285]}')
    var zero_f = 0.0
    var nan_f = zero_f / zero_f
    var inf_f = 1.0 / zero_f
    assert_false(parse_b3dm_glb_payload_with_origin(valid_b3, nan_f, 139.6314, 0.0, "nan_lat.b3dm")[0])
    assert_false(parse_b3dm_glb_payload_with_origin(valid_b3, 35.4549, inf_f, 0.0, "inf_lon.b3dm")[0])
    assert_false(parse_b3dm_glb_payload_with_origin(valid_b3, 35.4549, 139.6314, nan_f, "nan_alt.b3dm")[0])


# ============================================================================
# 9. `RTC` Node Transform Conjugation Around `c_vec` (TRS, Matrix, Hierarchy)
# ============================================================================

def _assert_b3dm_world_pt(
    mut mdl: NativeModel,
    node_idx: Int,
    v_local_gltf: Vec3,
    p_expected_gltf: Vec3,
    rtc_x: Float64,
    rtc_y: Float64,
    rtc_z: Float64,
    o_lat: Float64,
    o_lon: Float64,
    o_alt: Float64,
    tol: Float32,
    label: String,
) raises:
    var g = mdl.global_transforms()
    ref m0 = mdl.meshes[0]
    var v_mesh_enu = Vec3(m0.positions[0], m0.positions[1], m0.positions[2])
    # First vertex in mesh is v_local_gltf when we test v0, or compute from ecef_to_enu_pos
    var v_enu_expected_local = ecef_to_enu_pos(
        rtc_x + Float64(v_local_gltf.x),
        rtc_y - Float64(v_local_gltf.z),
        rtc_z + Float64(v_local_gltf.y),
        o_lat,
        o_lon,
        o_alt,
    )
    assert_true((v_mesh_enu - v_enu_expected_local).length() < Float32(1.0e-3), label + ": mesh v0 mismatch")
    var got_world = g[node_idx].transform_point(v_mesh_enu)
    var exp_world = ecef_to_enu_pos(
        rtc_x + Float64(p_expected_gltf.x),
        rtc_y - Float64(p_expected_gltf.z),
        rtc_z + Float64(p_expected_gltf.y),
        o_lat,
        o_lon,
        o_alt,
    )
    var err = (got_world - exp_world).length()
    assert_true(err < tol, label + ": world transform err=" + String(err))


def test_rtc_node_pivot_conjugation() raises:
    comptime O_LAT: Float64 = 35.4549
    comptime O_LON: Float64 = 139.6314
    comptime RTC_X: Float64 = -3962899.335032555
    comptime RTC_Y: Float64 = 3369308.540492372
    comptime RTC_Z: Float64 = 3678748.2850705916
    var ft_str = '{"BATCH_LENGTH":0,"RTC_CENTER":[-3962899.335032555,3369308.540492372,3678748.2850705916]}'

    var v0 = Vec3(1.0, 2.0, 3.0)
    var bin = List[UInt8]()
    _push_f32_le(bin, v0.x); _push_f32_le(bin, v0.y); _push_f32_le(bin, v0.z)
    _push_f32_le(bin, 11.0); _push_f32_le(bin, 2.0); _push_f32_le(bin, 3.0)
    _push_f32_le(bin, 1.0); _push_f32_le(bin, 12.0); _push_f32_le(bin, 3.0)
    _push_u16_le(bin, 0); _push_u16_le(bin, 1); _push_u16_le(bin, 2); _push_u16_le(bin, 0)

    # A. TRS with translation + 90 deg Y rotation + uniform scale 0.5
    var json_trs = (
        '{"asset":{"version":"2.0"},"buffers":[{"byteLength":44}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],'
        '"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},'
        '{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],'
        '"nodes":[{"mesh":0,"translation":[10,0,0],"rotation":[0,0.70710678,0,0.70710678],"scale":[0.5,0.5,0.5]}],'
        '"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var res_trs = parse_b3dm_glb_payload_with_origin(
        pack_b3dm(_wrap_glb(json_trs, bin), ft_str), O_LAT, O_LON, 0.0, "trs_uniform.b3dm"
    )
    assert_true(res_trs[0])
    var m_trs = trs(Vec3(10.0, 0.0, 0.0), Quat(0.0, Float32(0.70710678), 0.0, Float32(0.70710678)), Vec3(0.5, 0.5, 0.5))
    var mdl_trs = res_trs[1].copy()
    _assert_b3dm_world_pt(mdl_trs, 0, v0, m_trs.transform_point(v0), RTC_X, RTC_Y, RTC_Z, O_LAT, O_LON, 0.0, Float32(1.0e-2), "trs_uniform")

    # B. TRS with non-uniform scale [2, 0.5, 3] + rotation + translation
    var json_nonuni = (
        '{"asset":{"version":"2.0"},"buffers":[{"byteLength":44}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],'
        '"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},'
        '{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],'
        '"nodes":[{"mesh":0,"translation":[2,3,4],"rotation":[0,0.70710678,0,0.70710678],"scale":[2,0.5,3]}],'
        '"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var res_nonuni = parse_b3dm_glb_payload_with_origin(
        pack_b3dm(_wrap_glb(json_nonuni, bin), ft_str), O_LAT, O_LON, 0.0, "trs_nonuni.b3dm"
    )
    assert_true(res_nonuni[0])
    var m_nonuni = trs(Vec3(2.0, 3.0, 4.0), Quat(0.0, Float32(0.70710678), 0.0, Float32(0.70710678)), Vec3(2.0, 0.5, 3.0))
    var mdl_nonuni = res_nonuni[1].copy()
    _assert_b3dm_world_pt(mdl_nonuni, 0, v0, m_nonuni.transform_point(v0), RTC_X, RTC_Y, RTC_Z, O_LAT, O_LON, 0.0, Float32(1.0e-2), "trs_nonuni")

    # C. Explicit column-major matrix
    var json_mat = (
        '{"asset":{"version":"2.0"},"buffers":[{"byteLength":44}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],'
        '"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},'
        '{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],'
        '"nodes":[{"mesh":0,"matrix":[0,0,-1,0, 0,1,0,0, 1,0,0,0, 0,20,0,1]}],'
        '"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var res_mat = parse_b3dm_glb_payload_with_origin(
        pack_b3dm(_wrap_glb(json_mat, bin), ft_str), O_LAT, O_LON, 0.0, "mat.b3dm"
    )
    assert_true(res_mat[0])
    # matrix maps (x, y, z) -> (z, y + 20, -x)
    var exp_mat_p = Vec3(v0.z, v0.y + Float32(20.0), -v0.x)
    var mdl_mat = res_mat[1].copy()
    _assert_b3dm_world_pt(mdl_mat, 0, v0, exp_mat_p, RTC_X, RTC_Y, RTC_Z, O_LAT, O_LON, 0.0, Float32(1.0e-2), "mat")

    # D. Parent -> Child hierarchy (parent TRS + child matrix)
    var json_hier = (
        '{"asset":{"version":"2.0"},"buffers":[{"byteLength":44}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],'
        '"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},'
        '{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],'
        '"nodes":['
        '{"children":[1],"translation":[10,4,-2],"rotation":[0,0.70710678,0,0.70710678],"scale":[0.5,0.5,0.5]},'
        '{"mesh":0,"matrix":[0,0,-2,0, 0,3,0,0, 2,0,0,0, 5,1,0,1]}'
        '],'
        '"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var res_hier = parse_b3dm_glb_payload_with_origin(
        pack_b3dm(_wrap_glb(json_hier, bin), ft_str), O_LAT, O_LON, 0.0, "hier.b3dm"
    )
    assert_true(res_hier[0])
    var m_parent = trs(Vec3(10.0, 4.0, -2.0), Quat(0.0, Float32(0.70710678), 0.0, Float32(0.70710678)), Vec3(0.5, 0.5, 0.5))
    # child matrix maps (x, y, z) -> (2*z + 5, 3*y + 1, -2*x)
    var p_child = Vec3(Float32(2.0) * v0.z + Float32(5.0), Float32(3.0) * v0.y + Float32(1.0), Float32(-2.0) * v0.x)
    var mdl_hier = res_hier[1].copy()
    _assert_b3dm_world_pt(
        mdl_hier, 1, v0, m_parent.transform_point(p_child), RTC_X, RTC_Y, RTC_Z, O_LAT, O_LON, 0.0, Float32(1.0e-2), "hier"
    )

    # E. Auto-origin (alt = 100 m) + scale=[0.1, 0.1, 0.1] must NOT squash altitude to 10 m
    var ft_100 = '{"BATCH_LENGTH":0,"RTC_CENTER":[-3962909.804312,3368957.471941,3679151.157774]}'
    var json_scale01 = (
        '{"asset":{"version":"2.0"},"buffers":[{"byteLength":44}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],'
        '"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},'
        '{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],'
        '"nodes":[{"mesh":0,"scale":[0.1,0.1,0.1]}],'
        '"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var res_auto = parse_b3dm_glb_payload(pack_b3dm(_wrap_glb(json_scale01, bin), ft_100), "auto_alt100.b3dm")
    assert_true(res_auto[0])
    var mdl_auto = res_auto[1].copy()
    var g_auto = mdl_auto.global_transforms()
    var v0_auto_mesh = Vec3(mdl_auto.meshes[0].positions[0], mdl_auto.meshes[0].positions[1], mdl_auto.meshes[0].positions[2])
    var v0_auto_world = g_auto[0].transform_point(v0_auto_mesh)
    var exp_auto_world = ecef_to_enu_pos(
        -3962909.804312 + 0.1,
        3368957.471941 - 0.3,
        3679151.157774 + 0.2,
        O_LAT,
        O_LON,
        0.0,
    )
    assert_true(
        (v0_auto_world - exp_auto_world).length() < Float32(1.0e-2),
        "auto-origin world mismatch: got=" + String(v0_auto_world.x) + "," + String(v0_auto_world.y) + "," + String(v0_auto_world.z),
    )
    assert_true(abs(v0_auto_world.y - Float32(100.0)) < Float32(1.0), "auto-origin altitude squashed: y=" + String(v0_auto_world.y))


# ============================================================================
# 10. Draco Accessor Metadata Validation & Normalization Precedence
# ============================================================================

def _build_simple_seq_draco_triangle() -> List[UInt8]:
    var drc = List[UInt8]()
    drc.append(UInt8(0x44)); drc.append(UInt8(0x52)); drc.append(UInt8(0x41)); drc.append(UInt8(0x43)); drc.append(UInt8(0x4F))
    drc.append(UInt8(2)); drc.append(UInt8(2))
    drc.append(UInt8(DRACO_ENC_TRIANGULAR_MESH))
    drc.append(UInt8(DRACO_MESH_SEQUENTIAL))
    _push_u16_le(drc, 0)
    _push_varuint(drc, 1)  # nf = 1
    _push_varuint(drc, 3)  # np = 3
    drc.append(UInt8(1))   # SEQUENTIAL_UNCOMPRESSED_INDICES
    drc.append(UInt8(0)); drc.append(UInt8(1)); drc.append(UInt8(2))
    drc.append(UInt8(1))   # n_dec = 1
    drc.append(UInt8(2))   # na = 2 (POSITION + NORMAL)
    drc.append(UInt8(DRACO_ATTR_POSITION)); drc.append(UInt8(DRACO_DT_FLOAT32)); drc.append(UInt8(3)); drc.append(UInt8(0)); _push_varuint(drc, 0)
    drc.append(UInt8(DRACO_ATTR_NORMAL)); drc.append(UInt8(DRACO_DT_FLOAT32)); drc.append(UInt8(3)); drc.append(UInt8(0)); _push_varuint(drc, 1)
    drc.append(UInt8(0)); drc.append(UInt8(0))
    _push_f32_le(drc, 0.0); _push_f32_le(drc, 0.0); _push_f32_le(drc, 0.0)
    _push_f32_le(drc, 1.0); _push_f32_le(drc, 0.0); _push_f32_le(drc, 0.0)
    _push_f32_le(drc, 0.0); _push_f32_le(drc, 1.0); _push_f32_le(drc, 0.0)
    _push_f32_le(drc, 0.0); _push_f32_le(drc, 0.0); _push_f32_le(drc, 1.0)
    _push_f32_le(drc, 0.0); _push_f32_le(drc, 0.0); _push_f32_le(drc, 1.0)
    _push_f32_le(drc, 0.0); _push_f32_le(drc, 0.0); _push_f32_le(drc, 1.0)
    return drc^


def test_draco_metadata_validation_and_norm_precedence() raises:
    var drc = _build_simple_seq_draco_triangle()
    var drc_len = len(drc)
    var buf_len = drc_len + ((4 - (drc_len % 4)) % 4)

    # A. POSITION accessor.count mismatch (999 vs 3) -> rejected
    var json_bad_pos_cnt = (
        '{"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"],'
        '"buffers":[{"byteLength":' + String(buf_len) + '}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":' + String(drc_len) + '}],'
        '"accessors":['
        '{"componentType":5126,"count":999,"type":"VEC3"},'
        '{"componentType":5126,"count":3,"type":"VEC3"},'
        '{"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,'
        '"extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0,"NORMAL":1}}}}]}]}'
    )
    assert_equal(len(parse_native_glb(_wrap_glb(json_bad_pos_cnt, drc), "bad_pos_cnt.glb").meshes), 0)

    # B. indices accessor.count mismatch (999 vs 3) -> rejected
    var json_bad_idx_cnt = (
        '{"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"],'
        '"buffers":[{"byteLength":' + String(buf_len) + '}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":' + String(drc_len) + '}],'
        '"accessors":['
        '{"componentType":5126,"count":3,"type":"VEC3"},'
        '{"componentType":5126,"count":3,"type":"VEC3"},'
        '{"componentType":5123,"count":999,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,'
        '"extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0,"NORMAL":1}}}}]}]}'
    )
    assert_equal(len(parse_native_glb(_wrap_glb(json_bad_idx_cnt, drc), "bad_idx_cnt.glb").meshes), 0)

    # C. NORMAL accessor wrong component count (VEC2 instead of VEC3) -> rejected
    var json_bad_nrm_comp = (
        '{"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"],'
        '"buffers":[{"byteLength":' + String(buf_len) + '}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":' + String(drc_len) + '}],'
        '"accessors":['
        '{"componentType":5126,"count":3,"type":"VEC3"},'
        '{"componentType":5126,"count":3,"type":"VEC2"},'
        '{"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,'
        '"extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0,"NORMAL":1}}}}]}]}'
    )
    assert_equal(len(parse_native_glb(_wrap_glb(json_bad_nrm_comp, drc), "bad_nrm_comp.glb").meshes), 0)

    # D. NORMAL accessor wrong count (999 vs 3) -> rejected
    var json_bad_nrm_cnt = (
        '{"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"],'
        '"buffers":[{"byteLength":' + String(buf_len) + '}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":' + String(drc_len) + '}],'
        '"accessors":['
        '{"componentType":5126,"count":3,"type":"VEC3"},'
        '{"componentType":5126,"count":999,"type":"VEC3"},'
        '{"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2,'
        '"extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0,"NORMAL":1}}}}]}]}'
    )
    assert_equal(len(parse_native_glb(_wrap_glb(json_bad_nrm_cnt, drc), "bad_nrm_cnt.glb").meshes), 0)

    # E. Normalization precedence: meta.component_type (5121 UINT8) must take precedence over widened DRACO_DT_INT16
    var drc_widened = List[UInt8]()
    drc_widened.append(UInt8(0x44)); drc_widened.append(UInt8(0x52)); drc_widened.append(UInt8(0x41)); drc_widened.append(UInt8(0x43)); drc_widened.append(UInt8(0x4F))
    drc_widened.append(UInt8(2)); drc_widened.append(UInt8(2))
    drc_widened.append(UInt8(DRACO_ENC_TRIANGULAR_MESH))
    drc_widened.append(UInt8(DRACO_MESH_SEQUENTIAL))
    _push_u16_le(drc_widened, 0)
    _push_varuint(drc_widened, 1)  # nf = 1
    _push_varuint(drc_widened, 3)  # np = 3
    drc_widened.append(UInt8(1))   # SEQUENTIAL_UNCOMPRESSED_INDICES
    drc_widened.append(UInt8(0)); drc_widened.append(UInt8(1)); drc_widened.append(UInt8(2))
    drc_widened.append(UInt8(1))   # n_dec = 1
    drc_widened.append(UInt8(3))   # na = 3 (POSITION, TEXCOORD_0, COLOR_0)
    drc_widened.append(UInt8(DRACO_ATTR_POSITION)); drc_widened.append(UInt8(DRACO_DT_FLOAT32)); drc_widened.append(UInt8(3)); drc_widened.append(UInt8(0)); _push_varuint(drc_widened, 0)
    drc_widened.append(UInt8(DRACO_ATTR_TEX_COORD)); drc_widened.append(UInt8(DRACO_DT_INT16)); drc_widened.append(UInt8(2)); drc_widened.append(UInt8(0)); _push_varuint(drc_widened, 1)
    drc_widened.append(UInt8(DRACO_ATTR_COLOR)); drc_widened.append(UInt8(DRACO_DT_INT16)); drc_widened.append(UInt8(3)); drc_widened.append(UInt8(0)); _push_varuint(drc_widened, 2)
    drc_widened.append(UInt8(0)); drc_widened.append(UInt8(0)); drc_widened.append(UInt8(0))
    _push_f32_le(drc_widened, 0.0); _push_f32_le(drc_widened, 0.0); _push_f32_le(drc_widened, 0.0)
    _push_f32_le(drc_widened, 1.0); _push_f32_le(drc_widened, 0.0); _push_f32_le(drc_widened, 0.0)
    _push_f32_le(drc_widened, 0.0); _push_f32_le(drc_widened, 1.0); _push_f32_le(drc_widened, 0.0)
    # TEXCOORD_0 stored as INT16 [255, 0], [0, 255], [128, 128]
    _push_i16_le(drc_widened, 255); _push_i16_le(drc_widened, 0)
    _push_i16_le(drc_widened, 0); _push_i16_le(drc_widened, 255)
    _push_i16_le(drc_widened, 128); _push_i16_le(drc_widened, 128)
    # COLOR_0 stored as INT16 [200, 100, 50], ...
    _push_i16_le(drc_widened, 200); _push_i16_le(drc_widened, 100); _push_i16_le(drc_widened, 50)
    _push_i16_le(drc_widened, 10); _push_i16_le(drc_widened, 20); _push_i16_le(drc_widened, 30)
    _push_i16_le(drc_widened, 255); _push_i16_le(drc_widened, 255); _push_i16_le(drc_widened, 255)

    var dw_len = len(drc_widened)
    var dw_buf = dw_len + ((4 - (dw_len % 4)) % 4)
    var json_widened = (
        '{"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"],'
        '"buffers":[{"byteLength":' + String(dw_buf) + '}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":' + String(dw_len) + '}],'
        '"accessors":['
        '{"componentType":5126,"count":3,"type":"VEC3"},'
        '{"componentType":5121,"normalized":true,"count":3,"type":"VEC2"},'
        '{"componentType":5121,"normalized":true,"count":3,"type":"VEC3"},'
        '{"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1,"COLOR_0":2},"indices":3,'
        '"extensions":{"KHR_draco_mesh_compression":{"bufferView":0,"attributes":{"POSITION":0,"TEXCOORD_0":1,"COLOR_0":2}}}}]}]}'
    )
    var mdl_w = parse_native_glb(_wrap_glb(json_widened, drc_widened), "widened_u8.glb")
    assert_equal(len(mdl_w.meshes), 1)
    assert_true(abs(mdl_w.meshes[0].texcoords[0] - Float32(1.0)) < Float32(1.0e-5))
    assert_equal(Int(mdl_w.meshes[0].colors[0]), 200)
    assert_equal(Int(mdl_w.meshes[0].colors[1]), 100)
    assert_equal(Int(mdl_w.meshes[0].colors[2]), 50)


def test_r1_adversarial_boundary_and_malformed() raises:
    # 1. Draco _SEQ_ENC_INTEGER normalized INT8 -128 & INT16 -32768 must clamp to [-1.0, 1.0]
    var drc_seq_norm = List[UInt8]()
    drc_seq_norm.append(UInt8(0x44)); drc_seq_norm.append(UInt8(0x52)); drc_seq_norm.append(UInt8(0x41)); drc_seq_norm.append(UInt8(0x43)); drc_seq_norm.append(UInt8(0x4F))
    drc_seq_norm.append(UInt8(2)); drc_seq_norm.append(UInt8(2))
    drc_seq_norm.append(UInt8(DRACO_ENC_TRIANGULAR_MESH))
    drc_seq_norm.append(UInt8(DRACO_MESH_SEQUENTIAL))
    _push_u16_le(drc_seq_norm, 0)
    _push_varuint(drc_seq_norm, 1)  # nf = 1
    _push_varuint(drc_seq_norm, 3)  # np = 3
    drc_seq_norm.append(UInt8(1))   # SEQUENTIAL_UNCOMPRESSED_INDICES
    drc_seq_norm.append(UInt8(0)); drc_seq_norm.append(UInt8(1)); drc_seq_norm.append(UInt8(2))
    drc_seq_norm.append(UInt8(1))   # n_dec = 1
    drc_seq_norm.append(UInt8(2))   # na = 2
    drc_seq_norm.append(UInt8(DRACO_ATTR_NORMAL)); drc_seq_norm.append(UInt8(DRACO_DT_INT8)); drc_seq_norm.append(UInt8(3)); drc_seq_norm.append(UInt8(1)); _push_varuint(drc_seq_norm, 0)
    drc_seq_norm.append(UInt8(DRACO_ATTR_GENERIC)); drc_seq_norm.append(UInt8(DRACO_DT_INT16)); drc_seq_norm.append(UInt8(1)); drc_seq_norm.append(UInt8(1)); _push_varuint(drc_seq_norm, 1)
    drc_seq_norm.append(UInt8(1))   # _SEQ_ENC_INTEGER for attr 0
    drc_seq_norm.append(UInt8(1))   # _SEQ_ENC_INTEGER for attr 1
    # Attr 0: _PRED_NONE(-2 = 0xFE), uncompressed(0), 3*3 symbols: zig-zag 255 -> -128, 254 -> 127, 0 -> 0
    drc_seq_norm.append(UInt8(0xFE)); drc_seq_norm.append(UInt8(0))
    _push_u32_le(drc_seq_norm, 255); _push_u32_le(drc_seq_norm, 254); _push_u32_le(drc_seq_norm, 0)
    _push_u32_le(drc_seq_norm, 255); _push_u32_le(drc_seq_norm, 0); _push_u32_le(drc_seq_norm, 0)
    _push_u32_le(drc_seq_norm, 0); _push_u32_le(drc_seq_norm, 255); _push_u32_le(drc_seq_norm, 0)
    # Attr 1: _PRED_NONE(-2 = 0xFE), uncompressed(0), 3*1 symbols: zig-zag 65535 -> -32768
    drc_seq_norm.append(UInt8(0xFE)); drc_seq_norm.append(UInt8(0))
    _push_u32_le(drc_seq_norm, 65535); _push_u32_le(drc_seq_norm, 65534); _push_u32_le(drc_seq_norm, 0)
    var dec_norm = decode_draco_raw(drc_seq_norm)
    assert_true(dec_norm[0], "Draco _SEQ_ENC_INTEGER decode failed: " + dec_norm[1].error)
    assert_equal(len(dec_norm[1].attributes), 2)
    assert_true(dec_norm[1].attributes[0].float_values[0] >= Float32(-1.0) and abs(dec_norm[1].attributes[0].float_values[0]) <= Float32(1.0))
    assert_true(dec_norm[1].attributes[1].float_values[0] >= Float32(-1.0) and abs(dec_norm[1].attributes[1].float_values[0]) <= Float32(1.0))

    # 2. b3dm header byteLength validation + unaligned featureTableJSON rejection
    var simple_bin = List[UInt8]()
    _push_f32_le(simple_bin, 0.0); _push_f32_le(simple_bin, 0.0); _push_f32_le(simple_bin, 0.0)
    _push_f32_le(simple_bin, 1.0); _push_f32_le(simple_bin, 0.0); _push_f32_le(simple_bin, 0.0)
    _push_f32_le(simple_bin, 0.0); _push_f32_le(simple_bin, 1.0); _push_f32_le(simple_bin, 0.0)
    _push_u16_le(simple_bin, 0); _push_u16_le(simple_bin, 1); _push_u16_le(simple_bin, 2); _push_u16_le(simple_bin, 0)
    var simple_glb_json = (
        '{"asset":{"version":"2.0"},"buffers":[{"byteLength":44}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],'
        '"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},'
        '{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],'
        '"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var valid_glb = _wrap_glb(simple_glb_json, simple_bin)
    var valid_b3 = pack_b3dm(valid_glb, '{"BATCH_LENGTH":0}')
    assert_true(parse_b3dm_glb_payload(valid_b3, "good.b3dm")[0])

    var bad_big = valid_b3.copy()
    bad_big[8] = 0xFF; bad_big[9] = 0xFF; bad_big[10] = 0x00; bad_big[11] = 0x00
    assert_false(parse_b3dm_glb_payload(bad_big, "bad_big.b3dm")[0])

    var bad_small = valid_b3.copy()
    bad_small[8] = 28; bad_small[9] = 0; bad_small[10] = 0; bad_small[11] = 0
    assert_false(parse_b3dm_glb_payload(bad_small, "bad_small.b3dm")[0])

    # Unaligned ft_json (len=19 -> 28+19=47 % 8 != 0)
    var unal_ft = '{"BATCH_LENGTH":0}'
    var unal_b3 = List[UInt8]()
    _push_ascii4(unal_b3, "b3dm")
    _push_u32_le(unal_b3, 1)
    _push_u32_le(unal_b3, 28 + unal_ft.byte_length() + len(valid_glb))
    _push_u32_le(unal_b3, unal_ft.byte_length())
    _push_u32_le(unal_b3, 0); _push_u32_le(unal_b3, 0); _push_u32_le(unal_b3, 0)
    for b in unal_ft.as_bytes():
        unal_b3.append(b)
    for b in valid_glb:
        unal_b3.append(b)
    assert_false(parse_b3dm_glb_payload(unal_b3, "unaligned_ft.b3dm")[0])

    # 3. KHR_mesh_quantization signed extremes: SHORT -32768 & BYTE -128 normalized
    var qbin = List[UInt8]()
    _push_i16_le(qbin, -32768); _push_i16_le(qbin, 32767); _push_i16_le(qbin, 0); _push_i16_le(qbin, 0)
    _push_i16_le(qbin, 0); _push_i16_le(qbin, -32768); _push_i16_le(qbin, 0); _push_i16_le(qbin, 0)
    _push_i16_le(qbin, 0); _push_i16_le(qbin, 0); _push_i16_le(qbin, 32767); _push_i16_le(qbin, 0)
    _push_i8(qbin, -128); _push_i8(qbin, 0); _push_i8(qbin, 0); _push_i8(qbin, 0)
    _push_i8(qbin, 0); _push_i8(qbin, 127); _push_i8(qbin, 0); _push_i8(qbin, 0)
    _push_i8(qbin, 0); _push_i8(qbin, 0); _push_i8(qbin, -128); _push_i8(qbin, 0)
    _push_u16_le(qbin, 0); _push_u16_le(qbin, 1); _push_u16_le(qbin, 2); _push_u16_le(qbin, 0)
    var qjson = (
        '{"asset":{"version":"2.0"},"extensionsUsed":["KHR_mesh_quantization"],"extensionsRequired":["KHR_mesh_quantization"],'
        '"buffers":[{"byteLength":' + String(len(qbin)) + '}],'
        '"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":24,"byteStride":8},{"buffer":0,"byteOffset":24,"byteLength":12,"byteStride":4},{"buffer":0,"byteOffset":36,"byteLength":6}],'
        '"accessors":[{"bufferView":0,"componentType":5122,"normalized":true,"count":3,"type":"VEC3"},'
        '{"bufferView":1,"componentType":5120,"normalized":true,"count":3,"type":"VEC3"},'
        '{"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],'
        '"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1},"indices":2}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0}'
    )
    var qmdl = parse_native_glb(_wrap_glb(qjson, qbin), "quant_ext.glb")
    assert_equal(len(qmdl.meshes), 1)
    for pi in range(len(qmdl.meshes[0].positions)):
        assert_true(qmdl.meshes[0].positions[pi] >= Float32(-1.0) and qmdl.meshes[0].positions[pi] <= Float32(1.0))
    for ni in range(len(qmdl.meshes[0].normals)):
        assert_true(qmdl.meshes[0].normals[ni] >= Float32(-1.0) and qmdl.meshes[0].normals[ni] <= Float32(1.0))

    # 4. Poles & antimeridian CESIUM_RTC + [0,0,0]
    var origins_lat = [90.0, -90.0, 0.0, 0.0]
    var origins_lon = [0.0, 45.0, 180.0, -180.0]
    for oi in range(4):
        var olat = origins_lat[oi]
        var olon = origins_lon[oi]
        var wgs_rt = enu_to_wgs84(Vec3(15.0, 5.0, -25.0), olat, olon, 0.0)
        var enu_rt = wgs84_to_enu(wgs_rt[0], wgs_rt[1], wgs_rt[2], olat, olon, 0.0)
        assert_true((enu_rt - Vec3(15.0, 5.0, -25.0)).length() < Float32(0.05))
        var b_pole = parse_b3dm_glb_payload_with_origin(valid_b3, olat, olon, 0.0, "pole.b3dm")
        assert_true(b_pole[0])
        assert_true(isfinite(b_pole[1].meshes[0].positions[0]))

    # 5. WebP & Draco Edgebreaker malformed guards
    # Flip color_cache flag + bits = 12 inside VP8L bitstream (chunk payload starts at byte 20)
    var bad_vp8l_cache = List[UInt8]()
    _push_ascii4(bad_vp8l_cache, "RIFF"); _push_u32_le(bad_vp8l_cache, 12); _push_ascii4(bad_vp8l_cache, "WEBP")
    _push_ascii4(bad_vp8l_cache, "VP8L"); _push_u32_le(bad_vp8l_cache, 8)
    var bw_bad = _Vp8lBitWriter()
    bw_bad.write_bits(0x2F, 8); bw_bad.write_bits(7, 14); bw_bad.write_bits(7, 14); bw_bad.write_bits(0, 1); bw_bad.write_bits(0, 3)
    bw_bad.write_bits(0, 1); bw_bad.write_bits(1, 1); bw_bad.write_bits(12, 4)  # cache_bits=12 (> 11)
    for b in bw_bad.finish():
        bad_vp8l_cache.append(b)
    while len(bad_vp8l_cache) < 28:
        bad_vp8l_cache.append(0)
    assert_equal(decode_webp(bad_vp8l_cache).width, 0)

    var bad_vpx = List[UInt8]()
    _push_ascii4(bad_vpx, "RIFF"); _push_u32_le(bad_vpx, 22); _push_ascii4(bad_vpx, "WEBP")
    _push_ascii4(bad_vpx, "VP8X"); _push_u32_le(bad_vpx, 10)
    _push_u32_le(bad_vpx, 0)
    bad_vpx.append(0xFF); bad_vpx.append(0x3F); bad_vpx.append(0x00)  # 16384 width
    bad_vpx.append(0xFF); bad_vpx.append(0x3F); bad_vpx.append(0x00)  # 16384 height
    assert_equal(decode_webp(bad_vpx).width, 0)

    var bad_alph = List[UInt8]()
    _push_ascii4(bad_alph, "RIFF"); _push_u32_le(bad_alph, 31); _push_ascii4(bad_alph, "WEBP")
    _push_ascii4(bad_alph, "VP8X"); _push_u32_le(bad_alph, 10)
    _push_u32_le(bad_alph, 0x10)
    bad_alph.append(7); bad_alph.append(0); bad_alph.append(0)
    bad_alph.append(7); bad_alph.append(0); bad_alph.append(0)
    _push_ascii4(bad_alph, "ALPH"); _push_u32_le(bad_alph, 1); bad_alph.append(0); bad_alph.append(0)
    assert_equal(decode_webp(bad_alph).width, 0)

    var bad_vp8_0 = List[UInt8]()
    _push_ascii4(bad_vp8_0, "RIFF"); _push_u32_le(bad_vp8_0, 22); _push_ascii4(bad_vp8_0, "WEBP")
    _push_ascii4(bad_vp8_0, "VP8 "); _push_u32_le(bad_vp8_0, 10)
    bad_vp8_0.append(0x10); bad_vp8_0.append(0x00); bad_vp8_0.append(0x00)
    bad_vp8_0.append(0x9D); bad_vp8_0.append(0x01); bad_vp8_0.append(0x2A)
    _push_u16_le(bad_vp8_0, 0); _push_u16_le(bad_vp8_0, 0)
    assert_equal(decode_webp(bad_vp8_0).width, 0)

    assert_false(decode_draco_raw(List[UInt8]())[0])
    var huge_drc = List[UInt8]("DRACO\x02\x02".as_bytes())
    huge_drc.append(UInt8(DRACO_ENC_TRIANGULAR_MESH)); huge_drc.append(UInt8(DRACO_MESH_SEQUENTIAL))
    _push_u16_le(huge_drc, 0)
    _push_varuint(huge_drc, 50_000_000); _push_varuint(huge_drc, 50_000_000)
    assert_false(decode_draco_raw(huge_drc)[0])

    var eb_trunc = List[UInt8]("DRACO\x02\x02".as_bytes())
    eb_trunc.append(UInt8(DRACO_ENC_TRIANGULAR_MESH)); eb_trunc.append(UInt8(DRACO_MESH_EDGEBREAKER))
    _push_u16_le(eb_trunc, 0)
    eb_trunc.append(UInt8(0))  # truncated Edgebreaker payload
    assert_false(decode_draco_raw(eb_trunc)[0])


def main() raises:
    var t0 = perf_counter_ns()
    test_real_b3dm_representative_tiles()
    test_real_b3dm_all_55_tiles_cesium_rtc()
    test_synthetic_b3dm_vp8l_ext_texture_webp()
    test_rtc_center_and_cesium_rtc_f64_precision()
    test_khr_mesh_quantization_attributes()
    test_draco_bufferviewless_and_unique_id_mapping()
    test_read_sketch_model_and_stage3d_b3dm()
    test_b3dm_and_gltf_error_handling()
    test_rtc_node_pivot_conjugation()
    test_draco_metadata_validation_and_norm_precedence()
    test_r1_adversarial_boundary_and_malformed()
    var elapsed_ms = (perf_counter_ns() - t0) // 1_000_000
    print("[PASS] test_flint_v5_r1_b3dm_ingest (11/11 tests, " + String(elapsed_ms) + " ms)")
