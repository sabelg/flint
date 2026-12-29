"""Flint v5 Regression Suite: Pure-Mojo Draco v2.x Decoder (`src/flint/assets/draco.mojo`)."""

from std.math import abs, isfinite, sqrt
from std.testing import assert_equal, assert_false, assert_true
from std.time import perf_counter_ns

from flint.assets.draco import (
    DRACO_ATTR_COLOR,
    DRACO_ATTR_GENERIC,
    DRACO_ATTR_NORMAL,
    DRACO_ATTR_POSITION,
    DRACO_ATTR_TEX_COORD,
    DRACO_DT_FLOAT32,
    DRACO_DT_INT32,
    DRACO_DT_UINT8,
    DRACO_ENC_POINT_CLOUD,
    DRACO_ENC_TRIANGULAR_MESH,
    DRACO_MESH_EDGEBREAKER,
    DRACO_MESH_SEQUENTIAL,
    DracoDecodedMesh,
    decode_draco_mesh,
    decode_draco_raw,
    is_draco_magic,
)
from flint.assets.json import parse_json
from flint.assets.model import NativeMesh
from flint.platform.os import file_size, list_directory, read_bytes


def _u32_le(ref data: List[UInt8], off: Int) -> Int:
    if off < 0 or off + 4 > len(data):
        return -1
    return (
        Int(data[off])
        | (Int(data[off + 1]) << 8)
        | (Int(data[off + 2]) << 16)
        | (Int(data[off + 3]) << 24)
    )


def _push_u16_le(mut buf: List[UInt8], v: Int):
    buf.append(UInt8(v & 0xFF))
    buf.append(UInt8((v >> 8) & 0xFF))


def _push_u32_le(mut buf: List[UInt8], v: UInt32):
    buf.append(UInt8(v & UInt32(0xFF)))
    buf.append(UInt8((v >> 8) & UInt32(0xFF)))
    buf.append(UInt8((v >> 16) & UInt32(0xFF)))
    buf.append(UInt8((v >> 24) & UInt32(0xFF)))


def _hex_nibble(b: UInt8) -> Int:
    if b >= UInt8(48) and b <= UInt8(57):
        return Int(b - UInt8(48))
    if b >= UInt8(97) and b <= UInt8(102):
        return Int(b - UInt8(97)) + 10
    if b >= UInt8(65) and b <= UInt8(70):
        return Int(b - UInt8(65)) + 10
    return 0


def _hex_to_bytes(s: String) -> List[UInt8]:
    var n = s.byte_length()
    var out = List[UInt8](capacity=n // 2)
    var bytes = s.as_bytes()
    var i = 0
    while i + 1 < n:
        var hi = _hex_nibble(bytes[i])
        var lo = _hex_nibble(bytes[i + 1])
        out.append(UInt8((hi << 4) | lo))
        i += 2
    return out^


def _push_f32_le(mut buf: List[UInt8], v: Float32):
    from std.memory import bitcast
    _push_u32_le(buf, bitcast[DType.uint32](v))


def _push_varuint(mut buf: List[UInt8], v_in: Int):
    var v = v_in
    while True:
        var b = v & 0x7F
        v >>= 7
        if v == 0:
            buf.append(UInt8(b))
            break
        buf.append(UInt8(b | 0x80))


def _push_draco_header(
    mut buf: List[UInt8],
    major: Int,
    minor: Int,
    enc_type: Int,
    enc_method: Int,
    flags: Int = 0,
):
    buf.append(UInt8(0x44))  # D
    buf.append(UInt8(0x52))  # R
    buf.append(UInt8(0x41))  # A
    buf.append(UInt8(0x43))  # C
    buf.append(UInt8(0x4F))  # O
    buf.append(UInt8(major))
    buf.append(UInt8(minor))
    buf.append(UInt8(enc_type))
    buf.append(UInt8(enc_method))
    _push_u16_le(buf, flags)


def _append_rans_sym_single_zero_stream(mut buf: List[UInt8], num_syms: Int = 1):
    """Appends a valid 12-bit RAW rANS symbol block emitting symbol 0 every time (`prob[0]=4096`)."""
    buf.append(UInt8(1))  # scheme = RAW
    buf.append(UInt8(1))  # max_bit_length = 1 -> prec_bits = 12, prec = 4096
    _push_varuint(buf, num_syms)
    # prob[0] = 4096 encoded with tok=1 (2 bytes: ((4096 << 2) | 1) = 0x4001)
    buf.append(UInt8(0x01))
    buf.append(UInt8(0x40))
    for _ in range(1, num_syms):
        buf.append(UInt8(0x00))  # prob = 0
    _push_varuint(buf, 1)  # ans_size = 1
    buf.append(UInt8(0x00))  # x=0, raw=0 -> state=0x4000, always emits sym 0


def test_magic_and_malformed_inputs() raises:
    assert_false(is_draco_magic(List[UInt8]()))
    var short_magic = List[UInt8]()
    short_magic.append(0x44)
    short_magic.append(0x52)
    short_magic.append(0x41)
    short_magic.append(0x43)
    assert_false(is_draco_magic(short_magic))

    var valid_magic = List[UInt8]()
    _push_draco_header(valid_magic, 2, 2, DRACO_ENC_TRIANGULAR_MESH, DRACO_MESH_EDGEBREAKER)
    assert_true(is_draco_magic(valid_magic))

    # Empty & truncated header
    var r0 = decode_draco_raw(List[UInt8]())
    assert_false(r0[0])
    var m0 = decode_draco_mesh(List[UInt8]())
    assert_false(m0[0])

    # Bad magic
    var bad_magic = List[UInt8](length=32, fill=UInt8(0xAA))
    assert_false(decode_draco_raw(bad_magic)[0])

    # Unsupported major version
    var bad_ver = List[UInt8]()
    _push_draco_header(bad_ver, 3, 0, DRACO_ENC_TRIANGULAR_MESH, DRACO_MESH_SEQUENTIAL)
    assert_false(decode_draco_raw(bad_ver)[0])

    # Invalid encoder type / method
    var bad_et = List[UInt8]()
    _push_draco_header(bad_et, 2, 2, 7, 0)
    assert_false(decode_draco_raw(bad_et)[0])

    # Truncated just after header
    assert_false(decode_draco_raw(valid_magic)[0])

    # Corrupt varint (> 5 continuation bytes for num_faces)
    var bad_varint = List[UInt8]()
    _push_draco_header(bad_varint, 2, 2, DRACO_ENC_TRIANGULAR_MESH, DRACO_MESH_SEQUENTIAL)
    for _ in range(8):
        bad_varint.append(UInt8(0x80))
    assert_false(decode_draco_raw(bad_varint)[0])

    # Oversized num_faces (> 10_000_000)
    var huge_faces = List[UInt8]()
    _push_draco_header(huge_faces, 2, 2, DRACO_ENC_TRIANGULAR_MESH, DRACO_MESH_SEQUENTIAL)
    _push_varuint(huge_faces, 50_000_000)
    _push_varuint(huge_faces, 3)
    huge_faces.append(UInt8(1))
    assert_false(decode_draco_raw(huge_faces)[0])

    # Corrupt RAnsBitDecoder (prob_zero == 0) in Edgebreaker
    var bad_rans_bit = List[UInt8]()
    _push_draco_header(bad_rans_bit, 2, 2, DRACO_ENC_TRIANGULAR_MESH, DRACO_MESH_EDGEBREAKER)
    bad_rans_bit.append(UInt8(0))  # eb_trav = STANDARD
    _push_varuint(bad_rans_bit, 3)  # nv
    _push_varuint(bad_rans_bit, 1)  # nf
    bad_rans_bit.append(UInt8(0))  # n_ad
    _push_varuint(bad_rans_bit, 1)  # n_sym
    _push_varuint(bad_rans_bit, 0)  # n_split
    _push_varuint(bad_rans_bit, 0)  # n_top
    _push_varuint(bad_rans_bit, 1)  # eb_sz
    bad_rans_bit.append(UInt8(0x07))  # TOPOLOGY_E
    bad_rans_bit.append(UInt8(0))  # INVALID sf_prob_zero = 0!
    _push_varuint(bad_rans_bit, 1)
    bad_rans_bit.append(UInt8(0))
    assert_false(decode_draco_raw(bad_rans_bit)[0])

    # Corrupt RAnsSymbolDecoder (sum(probs) != 4096)
    var bad_rans_sym = List[UInt8]()
    _push_draco_header(bad_rans_sym, 2, 2, DRACO_ENC_TRIANGULAR_MESH, DRACO_MESH_SEQUENTIAL)
    _push_varuint(bad_rans_sym, 1)  # nf
    _push_varuint(bad_rans_sym, 3)  # np
    bad_rans_sym.append(UInt8(0))  # SEQUENTIAL_COMPRESSED_INDICES
    bad_rans_sym.append(UInt8(1))  # RAW
    bad_rans_sym.append(UInt8(1))  # max_bl
    _push_varuint(bad_rans_sym, 1)  # num_syms = 1
    bad_rans_sym.append(UInt8(0x04))  # prob[0] = 1 != 4096!
    _push_varuint(bad_rans_sym, 1)
    bad_rans_sym.append(UInt8(0))
    assert_false(decode_draco_raw(bad_rans_sym)[0])


def test_synthetic_point_cloud_and_sequential_meshes() raises:
    # 1. Synthetic Point Cloud Sequential (enc_type=0, enc_method=0)
    var pc = List[UInt8]()
    _push_draco_header(pc, 2, 2, DRACO_ENC_POINT_CLOUD, 0)
    _push_varuint(pc, 2)  # num_points = 2
    pc.append(UInt8(1))  # n_dec = 1
    pc.append(UInt8(1))  # na = 1
    pc.append(UInt8(DRACO_ATTR_POSITION))
    pc.append(UInt8(DRACO_DT_FLOAT32))
    pc.append(UInt8(3))
    pc.append(UInt8(0))
    _push_varuint(pc, 7)  # unique_id = 7
    pc.append(UInt8(0))  # seq_enc = GENERIC
    _push_f32_le(pc, Float32(1.5))
    _push_f32_le(pc, Float32(-2.25))
    _push_f32_le(pc, Float32(3.75))
    _push_f32_le(pc, Float32(4.0))
    _push_f32_le(pc, Float32(5.0))
    _push_f32_le(pc, Float32(-6.0))

    var pc_res = decode_draco_raw(pc)
    assert_true(pc_res[0], pc_res[1].error)
    assert_equal(pc_res[1].encoder_type, DRACO_ENC_POINT_CLOUD)
    assert_equal(pc_res[1].num_vertices, 2)
    assert_equal(pc_res[1].num_faces, 0)
    var pc_pos_idx = pc_res[1].find_by_unique_id(7)
    assert_equal(pc_pos_idx, 0)
    assert_true(abs(pc_res[1].attributes[0].float_values[1] - Float32(-2.25)) < Float32(1e-6))
    assert_true(abs(pc_res[1].attributes[0].float_values[5] - Float32(-6.0)) < Float32(1e-6))

    # 2. Synthetic Sequential Mesh with uncompressed U8 indices + generic FLOAT32 pos + UINT8 norm color
    var sq = List[UInt8]()
    _push_draco_header(sq, 2, 2, DRACO_ENC_TRIANGULAR_MESH, DRACO_MESH_SEQUENTIAL)
    _push_varuint(sq, 1)  # nf = 1
    _push_varuint(sq, 3)  # np = 3
    sq.append(UInt8(1))  # SEQUENTIAL_UNCOMPRESSED_INDICES
    sq.append(UInt8(0))
    sq.append(UInt8(1))
    sq.append(UInt8(2))
    sq.append(UInt8(1))  # n_dec = 1
    sq.append(UInt8(2))  # na = 2
    # attr 0: POSITION (uid=10)
    sq.append(UInt8(DRACO_ATTR_POSITION))
    sq.append(UInt8(DRACO_DT_FLOAT32))
    sq.append(UInt8(3))
    sq.append(UInt8(0))
    _push_varuint(sq, 10)
    # attr 1: COLOR (uid=20, U8 normalized VEC3)
    sq.append(UInt8(DRACO_ATTR_COLOR))
    sq.append(UInt8(DRACO_DT_UINT8))
    sq.append(UInt8(3))
    sq.append(UInt8(1))
    _push_varuint(sq, 20)
    # seq_enc for both: GENERIC (0)
    sq.append(UInt8(0))
    sq.append(UInt8(0))
    # Position payload: (0,0,0), (2,0,0), (0,2,0)
    _push_f32_le(sq, Float32(0.0))
    _push_f32_le(sq, Float32(0.0))
    _push_f32_le(sq, Float32(0.0))
    _push_f32_le(sq, Float32(2.0))
    _push_f32_le(sq, Float32(0.0))
    _push_f32_le(sq, Float32(0.0))
    _push_f32_le(sq, Float32(0.0))
    _push_f32_le(sq, Float32(2.0))
    _push_f32_le(sq, Float32(0.0))
    # Color payload: RGB U8
    sq.append(UInt8(255))
    sq.append(UInt8(0))
    sq.append(UInt8(128))
    sq.append(UInt8(0))
    sq.append(UInt8(255))
    sq.append(UInt8(64))
    sq.append(UInt8(32))
    sq.append(UInt8(64))
    sq.append(UInt8(255))

    var sq_mesh_res = decode_draco_mesh(sq, pos_id=10, color_id=20)
    assert_true(sq_mesh_res[0])
    var sq_m = sq_mesh_res[1].copy()
    assert_equal(sq_m.vertex_count(), 3)
    assert_equal(sq_m.triangle_count(), 1)
    assert_equal(len(sq_m.normals), 9)  # flat normals computed cleanly
    assert_true(abs(sq_m.normals[2] - Float32(1.0)) < Float32(1e-4))
    assert_equal(len(sq_m.colors), 12)  # RGBA8 with 255 alpha
    assert_equal(Int(sq_m.colors[0]), 255)
    assert_equal(Int(sq_m.colors[3]), 255)
    assert_equal(Int(sq_m.colors[5]), 255)

    # 3. Synthetic Sequential Mesh with compressed indices + QUANTIZATION + DIFFERENCE + WRAP
    var sqc = List[UInt8]()
    _push_draco_header(sqc, 2, 2, DRACO_ENC_TRIANGULAR_MESH, DRACO_MESH_SEQUENTIAL)
    _push_varuint(sqc, 1)  # nf = 1
    _push_varuint(sqc, 3)  # np = 3
    sqc.append(UInt8(0))  # SEQUENTIAL_COMPRESSED_INDICES
    # Index deltas: [0, +1, +1] -> zigzag: [0, 2, 2], uncompressed? No, use RAW rANS with 3 probs [1365, 0, 2731] or simple symbol 0 -> all 0s?
    # Let's encode [0, 1, 2] using TAGGED? Even simpler: use RAW with 3 symbols where prob[2]=4096? No, index 0 must be 0 -> let's use compressed=1 with RAW 2 symbols? Wait: 0, 2, 2 -> let's use [0, 0, 0] (degenerate triangle 0,0,0) just to test compressed index pipeline, OR valid [0,1,2] via TAGGED!
    # Actually let's encode [0, 1, 2] cleanly: zigzag([0, 1, 1]) = [0, 2, 2], max_bl=2 -> TAGGED with tags [0, 2, 2]!
    # Instead, let's test `compressed=1` with `RAW` prob[0]=4096 -> [0, 0, 0], AND `QUANTIZATION` with `compressed=0` (raw int32) + DIFFERENCE + WRAP!
    _append_rans_sym_single_zero_stream(sqc, 1)  # emits [0, 0, 0]
    sqc.append(UInt8(1))  # n_dec = 1
    sqc.append(UInt8(1))  # na = 1
    sqc.append(UInt8(DRACO_ATTR_POSITION))
    sqc.append(UInt8(DRACO_DT_FLOAT32))
    sqc.append(UInt8(3))
    sqc.append(UInt8(0))
    _push_varuint(sqc, 0)
    sqc.append(UInt8(2))  # seq_enc = QUANTIZATION
    sqc.append(UInt8(0))  # pred = DIFFERENCE
    sqc.append(UInt8(1))  # trans = WRAP
    sqc.append(UInt8(0))  # compressed = 0 (raw uint32 symbols)
    # 3 verts * 3 comps = 9 uint32 zigzag deltas:
    # v0 = [0, 0, 0], v1 = [255, 0, 0] -> zz=[510, 0, 0], v2 = [0, 255, 0] -> delta=[-255, +255, 0] -> zz=[509, 510, 0]
    _push_u32_le(sqc, UInt32(0))
    _push_u32_le(sqc, UInt32(0))
    _push_u32_le(sqc, UInt32(0))
    _push_u32_le(sqc, UInt32(510))
    _push_u32_le(sqc, UInt32(0))
    _push_u32_le(sqc, UInt32(0))
    _push_u32_le(sqc, UInt32(509))
    _push_u32_le(sqc, UInt32(510))
    _push_u32_le(sqc, UInt32(0))
    _push_u32_le(sqc, UInt32(0))    # wrap min = 0
    _push_u32_le(sqc, UInt32(255))  # wrap max = 255
    _push_f32_le(sqc, Float32(-1.0))  # min_x
    _push_f32_le(sqc, Float32(-1.0))  # min_y
    _push_f32_le(sqc, Float32(-1.0))  # min_z
    _push_f32_le(sqc, Float32(2.0))   # range
    sqc.append(UInt8(8))              # 8 bits -> 0..255 -> [-1.0 .. +1.0]

    var sqc_res = decode_draco_raw(sqc)
    assert_true(sqc_res[0], sqc_res[1].error)
    assert_equal(sqc_res[1].num_faces, 1)
    assert_equal(sqc_res[1].num_vertices, 3)
    var qpos = sqc_res[1].attributes[0].float_values.copy()
    assert_true(abs(qpos[0] - Float32(-1.0)) < Float32(1e-4))
    assert_true(abs(qpos[3] - Float32(1.0)) < Float32(1e-4))
    assert_true(abs(qpos[6] - Float32(-1.0)) < Float32(1e-4))
    assert_true(abs(qpos[7] - Float32(1.0)) < Float32(1e-4))

    # Also test truncation robustness at multiple cutoffs of sqc
    for cut in range(1, len(sqc) - 1, 7):
        var trunc = List[UInt8](capacity=cut)
        for j in range(cut):
            trunc.append(sqc[j])
        assert_false(decode_draco_raw(trunc)[0])

    # 4. Synthetic Edgebreaker (E, L) 2-triangle mesh with QUANTIZATION + TAGGED + PARALLELOGRAM + TEX_COORD
    var eb2_bytes: List[UInt8] = [
        0x44, 0x52, 0x41, 0x43, 0x4F, 0x02, 0x02, 0x01, 0x01, 0x00, 0x00, 0x00, 0x04, 0x02, 0x01, 0x02,
        0x00, 0x00, 0x01, 0x1F, 0xFF, 0x01, 0x11, 0xFF, 0x01, 0x11, 0x02, 0xFF, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x01, 0x00, 0x09, 0x03, 0x00, 0x00, 0x02, 0x01, 0x03, 0x09, 0x02, 0x00, 0x01, 0x02, 0x01,
        0x01, 0x01, 0x00, 0x03, 0x03, 0x01, 0x30, 0x01, 0x10, 0x03, 0x00, 0x24, 0x82, 0x4A, 0x04, 0x00,
        0x00, 0x00, 0x00, 0xFF, 0x3F, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3F, 0x0E, 0x01, 0x01, 0x01, 0x00, 0x03, 0x03, 0x01, 0x30,
        0x01, 0x10, 0x03, 0x00, 0x24, 0x82, 0xA6, 0x00, 0x00, 0x00, 0x00, 0x00, 0xFF, 0x0F, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x3F, 0x0C,
    ]
    var eb2_res = decode_draco_mesh(eb2_bytes)
    assert_true(eb2_res[0], "Synthetic Edgebreaker 2-tri UV mesh failed")
    var eb2 = eb2_res[1].copy()
    assert_equal(eb2.vertex_count(), 4)
    assert_equal(eb2.triangle_count(), 2)
    assert_equal(len(eb2.texcoords), 8)
    for k in range(len(eb2.positions)):
        assert_true(isfinite(eb2.positions[k]))
    for k in range(len(eb2.texcoords)):
        assert_true(isfinite(eb2.texcoords[k]) and eb2.texcoords[k] >= Float32(-0.01) and eb2.texcoords[k] <= Float32(1.01))


def test_real_plateau_b3dm_all_110_primitives() raises:
    var b3dm_dir = "tests/fixtures/yokohama/b3dm"
    var entries = list_directory(b3dm_dir)
    var b3dm_files = List[String]()
    for i in range(len(entries)):
        if entries[i].endswith(".b3dm"):
            b3dm_files.append(entries[i])
    assert_equal(len(b3dm_files), 55, "Expected all 55 real PLATEAU .b3dm files")

    var total_primitives = 0
    var total_vertices = 0
    var total_faces = 0
    var checked_ref = 0

    for fi in range(len(b3dm_files)):
        var fname = b3dm_files[fi]
        var fbytes = read_bytes(b3dm_dir + "/" + fname)
        assert_true(len(fbytes) > 28)
        var ft_json_len = _u32_le(fbytes, 12)
        var ft_bin_len = _u32_le(fbytes, 16)
        var bt_json_len = _u32_le(fbytes, 20)
        var bt_bin_len = _u32_le(fbytes, 24)
        var glb_off = 28 + ft_json_len + ft_bin_len + bt_json_len + bt_bin_len
        assert_true(glb_off >= 28 and glb_off + 20 < len(fbytes))

        # Parse GLB JSON + BIN chunk directly in Pure Mojo
        var json_len = _u32_le(fbytes, glb_off + 12)
        assert_true(json_len > 0)
        var json_bytes = List[UInt8](length=json_len, fill=UInt8(0))
        for j in range(json_len):
            json_bytes[j] = fbytes[glb_off + 20 + j]
        var doc = parse_json(json_bytes)
        assert_true(doc.valid)

        var bin_hdr = glb_off + 20 + json_len
        var bin_len = _u32_le(fbytes, bin_hdr)
        var bin_start = bin_hdr + 8
        assert_true(bin_len > 0 and bin_start + bin_len <= len(fbytes))

        var buffer_views = doc.object_get(doc.root, "bufferViews")
        var accessors = doc.object_get(doc.root, "accessors")
        var meshes = doc.object_get(doc.root, "meshes")

        for mi in range(doc.array_size(meshes)):
            var prims = doc.object_get(doc.at(meshes, mi), "primitives")
            for pi in range(doc.array_size(prims)):
                total_primitives += 1
                var prim = doc.at(prims, pi)
                var ext = doc.object_get(prim, "extensions")
                var dr = doc.object_get(ext, "KHR_draco_mesh_compression")
                assert_true(dr >= 0, "Expected KHR_draco_mesh_compression on " + fname)
                var bv_idx = doc.integer(doc.object_get(dr, "bufferView"), -1)
                var bv = doc.at(buffer_views, bv_idx)
                var bv_off = doc.integer(doc.object_get(bv, "byteOffset"), 0)
                var bv_len = doc.integer(doc.object_get(bv, "byteLength"), 0)
                assert_true(bv_len > 11 and bin_start + bv_off + bv_len <= len(fbytes))

                var draco_buf = List[UInt8](capacity=bv_len)
                for k in range(bv_len):
                    draco_buf.append(fbytes[bin_start + bv_off + k])
                assert_true(is_draco_magic(draco_buf))

                var dr_attrs = doc.object_get(dr, "attributes")
                var pos_id = doc.integer(doc.object_get(dr_attrs, "POSITION"), -1)
                var nrm_id = doc.integer(doc.object_get(dr_attrs, "NORMAL"), -1)
                var uv_id = doc.integer(doc.object_get(dr_attrs, "TEXCOORD_0"), -1)
                var col_id = doc.integer(doc.object_get(dr_attrs, "COLOR_0"), -1)
                var bid_id = doc.integer(doc.object_get(dr_attrs, "_BATCHID"), -1)

                var raw_res = decode_draco_raw(draco_buf)
                assert_true(raw_res[0], fname + " decode_draco_raw failed: " + raw_res[1].error)
                var raw = raw_res[1].copy()
                assert_true(raw.num_vertices > 0 and raw.num_faces > 0)
                assert_equal(len(raw.indices), raw.num_faces * 3)
                total_vertices += raw.num_vertices
                total_faces += raw.num_faces

                # Verify glTF accessor counts match decoded Draco vertex/index counts
                var prim_attrs = doc.object_get(prim, "attributes")
                var pos_acc = doc.integer(doc.object_get(prim_attrs, "POSITION"), -1)
                if pos_acc >= 0:
                    var acc_cnt = doc.integer(doc.object_get(doc.at(accessors, pos_acc), "count"), -1)
                    assert_equal(raw.num_vertices, acc_cnt)
                var idx_acc = doc.integer(doc.object_get(prim, "indices"), -1)
                if idx_acc >= 0:
                    var idx_cnt = doc.integer(doc.object_get(doc.at(accessors, idx_acc), "count"), -1)
                    assert_equal(len(raw.indices), idx_cnt)

                # Decode into NativeMesh via decode_draco_mesh
                var mesh_res = decode_draco_mesh(draco_buf, pos_id, nrm_id, uv_id, col_id, bid_id)
                assert_true(mesh_res[0], fname + " decode_draco_mesh failed")
                var m = mesh_res[1].copy()
                assert_equal(m.vertex_count(), raw.num_vertices)
                assert_equal(m.triangle_count(), raw.num_faces)
                assert_equal(len(m.colors), raw.num_vertices * 4)
                assert_equal(len(m.texcoords), raw.num_vertices * 2)

                # Validate indices, finite positions, unit normals
                for idx_i in range(len(m.indices)):
                    assert_true(m.indices[idx_i] >= 0 and m.indices[idx_i] < raw.num_vertices)
                for p_i in range(len(m.positions)):
                    assert_true(isfinite(m.positions[p_i]))
                for v_i in range(raw.num_vertices):
                    var nx = m.normals[v_i * 3]
                    var ny = m.normals[v_i * 3 + 1]
                    var nz = m.normals[v_i * 3 + 2]
                    var nlen = sqrt(nx * nx + ny * ny + nz * nz)
                    assert_true(isfinite(nlen) and abs(nlen - Float32(1.0)) < Float32(0.05))

                # Verify Explorer 2 §1.4 reference values on representative tiles
                if fname == "naka_data660.b3dm" and mi == 0 and pi == 0:
                    checked_ref += 1
                    assert_equal(raw.num_vertices, 84)
                    assert_equal(raw.num_faces, 28)
                    assert_true(abs(m.positions[0] - Float32(7.309013)) < Float32(1e-4))
                    assert_true(abs(m.positions[1] - Float32(1.759243)) < Float32(1e-4))
                    assert_true(abs(m.positions[2] - Float32(-18.647032)) < Float32(1e-4))
                    assert_true(abs(m.normals[0] - Float32(-0.620665)) < Float32(1e-4))
                    assert_true(abs(m.normals[1] - Float32(0.579994)) < Float32(1e-4))
                    assert_true(abs(m.normals[2] - Float32(-0.527619)) < Float32(1e-4))
                    var bi = raw.find_by_unique_id(bid_id)
                    assert_true(bi >= 0)
                    assert_equal(Int(raw.attributes[bi].int_values[0]), 0)
                elif fname == "naka_data537.b3dm" and mi == 0 and pi == 0:
                    checked_ref += 1
                    assert_equal(raw.num_vertices, 12)
                    assert_equal(raw.num_faces, 4)
                    assert_true(abs(m.positions[0] - Float32(-92.184525)) < Float32(1e-4))
                    var bi = raw.find_by_unique_id(bid_id)
                    assert_equal(Int(raw.attributes[bi].int_values[0]), 1)
                elif fname == "naka_data500.b3dm" and mi == 0 and pi == 0:
                    checked_ref += 1
                    assert_equal(raw.num_vertices, 12)
                    assert_equal(raw.num_faces, 4)
                    assert_true(abs(m.positions[0] - Float32(27.712643)) < Float32(1e-4))
                    var bi = raw.find_by_unique_id(bid_id)
                    assert_equal(Int(raw.attributes[bi].int_values[0]), 12)
                    # Regression: byte 351 ^= 0x02 forces scalar+octahedral, must reject cleanly (no SIGTRAP)
                    var mut_500 = draco_buf.copy()
                    mut_500[351] ^= UInt8(0x02)
                    var oob_res = decode_draco_raw(mut_500)
                    assert_false(oob_res[0], "Scalar+octahedral bitflip on naka_data500 must fail cleanly")
                elif fname == "naka_data498.b3dm" and mi == 0 and pi == 1:
                    checked_ref += 1
                    assert_equal(raw.num_vertices, 447)
                    assert_equal(raw.num_faces, 149)
                    assert_true(abs(m.positions[0] - Float32(-23.666862)) < Float32(1e-4))
                    assert_true(abs(m.texcoords[0] - Float32(0.103595)) < Float32(1e-4))
                    assert_true(abs(m.texcoords[1] - Float32(0.532950)) < Float32(1e-4))
                    var bi = raw.find_by_unique_id(bid_id)
                    assert_equal(Int(raw.attributes[bi].int_values[0]), 1)
                elif fname == "naka_data545.b3dm" and mi == 0 and pi == 0:
                    checked_ref += 1
                    assert_equal(raw.num_vertices, 1314)
                    assert_equal(raw.num_faces, 438)
                    assert_true(abs(m.positions[0] - Float32(64.134178)) < Float32(1e-4))
                    assert_equal(Int(m.colors[0]), 204)
                    assert_equal(Int(m.colors[3]), 255)
                    var bi = raw.find_by_unique_id(bid_id)
                    assert_equal(Int(raw.attributes[bi].int_values[0]), 7)
                elif fname == "naka_data545.b3dm" and mi == 0 and pi == 2:
                    checked_ref += 1
                    assert_equal(raw.num_vertices, 86966)
                    assert_equal(raw.num_faces, 29144)
                    assert_true(abs(m.positions[0] - Float32(10.541387)) < Float32(1e-4))
                    assert_true(abs(m.texcoords[0] - Float32(0.610929)) < Float32(1e-4))
                    assert_true(abs(m.texcoords[1] - Float32(0.901224)) < Float32(1e-4))
                    var bi = raw.find_by_unique_id(bid_id)
                    assert_equal(Int(raw.attributes[bi].int_values[0]), 7)
                elif fname == "naka_data646.b3dm" and mi == 0 and pi == 0:
                    checked_ref += 1
                    assert_equal(raw.num_vertices, 12174)
                    assert_equal(raw.num_faces, 4062)
                    assert_true(abs(m.positions[0] - Float32(19.094076)) < Float32(1e-4))
                    assert_true(abs(m.texcoords[0] - Float32(0.202545)) < Float32(1e-4))
                    assert_true(abs(m.texcoords[1] - Float32(0.255325)) < Float32(1e-4))
                    var bi = raw.find_by_unique_id(bid_id)
                    assert_equal(Int(raw.attributes[bi].int_values[0]), 3)
                elif fname == "nishi_data39.b3dm" and mi == 0 and pi == 1:
                    checked_ref += 1
                    assert_equal(raw.num_vertices, 11574)
                    assert_equal(raw.num_faces, 3858)
                    assert_true(abs(m.positions[0] - Float32(-58.617683)) < Float32(1e-4))
                    var bi = raw.find_by_unique_id(bid_id)
                    assert_equal(Int(raw.attributes[bi].int_values[0]), 201)

    assert_equal(total_primitives, 110)
    assert_equal(total_vertices, 449270)
    assert_equal(total_faces, 149916)
    assert_equal(checked_ref, 8)


def test_bunny_drc_quantized_and_octahedral_normals() raises:
    var bunny_path = "build/yokohama_real_data/node_tmp/node_modules/draco3dgltf/bunny.drc"
    if file_size(bunny_path) <= 0:
        return
    var bdata = read_bytes(bunny_path)
    assert_true(is_draco_magic(bdata))

    var raw_res = decode_draco_raw(bdata)
    assert_true(raw_res[0], "bunny.drc decode_draco_raw failed: " + raw_res[1].error)
    var raw = raw_res[1].copy()
    assert_equal(raw.num_vertices, 34834)
    assert_equal(raw.num_faces, 69451)
    assert_equal(len(raw.indices), 69451 * 3)

    var mesh_res = decode_draco_mesh(bdata)
    assert_true(mesh_res[0], "bunny.drc decode_draco_mesh failed")
    var m = mesh_res[1].copy()
    assert_equal(m.vertex_count(), 34834)
    assert_equal(m.triangle_count(), 69451)

    var min_x = m.positions[0]
    var max_x = m.positions[0]
    var min_y = m.positions[1]
    var max_y = m.positions[1]
    var min_z = m.positions[2]
    var max_z = m.positions[2]
    for i in range(m.vertex_count()):
        var px = m.positions[i * 3]
        var py = m.positions[i * 3 + 1]
        var pz = m.positions[i * 3 + 2]
        assert_true(isfinite(px) and isfinite(py) and isfinite(pz))
        if px < min_x:
            min_x = px
        if px > max_x:
            max_x = px
        if py < min_y:
            min_y = py
        if py > max_y:
            max_y = py
        if pz < min_z:
            min_z = pz
        if pz > max_z:
            max_z = pz
        var nx = m.normals[i * 3]
        var ny = m.normals[i * 3 + 1]
        var nz = m.normals[i * 3 + 2]
        var nlen = sqrt(nx * nx + ny * ny + nz * nz)
        assert_true(isfinite(nlen) and abs(nlen - Float32(1.0)) < Float32(1e-3))

    assert_true(abs(min_x - Float32(-0.094690)) < Float32(1e-4))
    assert_true(abs(max_x - Float32(0.061009)) < Float32(1e-4))
    assert_true(abs(min_y - Float32(0.032987)) < Float32(1e-4))
    assert_true(abs(max_y - Float32(0.187317)) < Float32(1e-4))
    assert_true(abs(min_z - Float32(-0.061874)) < Float32(1e-4))
    assert_true(abs(max_z - Float32(0.058804)) < Float32(1e-4))

    # Verify outward CCW winding consistency against decoded vertex normals across all 69,451 faces
    var positive_winding = 0
    for f in range(m.triangle_count()):
        var i0 = m.indices[f * 3]
        var i1 = m.indices[f * 3 + 1]
        var i2 = m.indices[f * 3 + 2]
        var p0x = m.positions[i0 * 3]
        var p0y = m.positions[i0 * 3 + 1]
        var p0z = m.positions[i0 * 3 + 2]
        var ux = m.positions[i1 * 3] - p0x
        var uy = m.positions[i1 * 3 + 1] - p0y
        var uz = m.positions[i1 * 3 + 2] - p0z
        var vx = m.positions[i2 * 3] - p0x
        var vy = m.positions[i2 * 3 + 1] - p0y
        var vz = m.positions[i2 * 3 + 2] - p0z
        var fx = uy * vz - uz * vy
        var fy = uz * vx - ux * vz
        var fz = ux * vy - uy * vx
        var flen = sqrt(fx * fx + fy * fy + fz * fz)
        if flen > Float32(1e-12):
            var nx = (m.normals[i0 * 3] + m.normals[i1 * 3] + m.normals[i2 * 3])
            var ny = (m.normals[i0 * 3 + 1] + m.normals[i1 * 3 + 1] + m.normals[i2 * 3 + 1])
            var nz = (m.normals[i0 * 3 + 2] + m.normals[i1 * 3 + 2] + m.normals[i2 * 3 + 2])
            var dot_v = fx * nx + fy * ny + fz * nz
            if dot_v > Float32(0.0):
                positive_winding += 1
    assert_true(positive_winding >= 69449, "Expected 0 flipped normals on bunny.drc (69449/69451)")

    # Global normal sum & exact sample vertex normal checks against draco3dgltf
    var snx = 0.0
    var sny = 0.0
    var snz = 0.0
    for i in range(m.vertex_count()):
        snx += Float64(m.normals[i * 3])
        sny += Float64(m.normals[i * 3 + 1])
        snz += Float64(m.normals[i * 3 + 2])
    assert_true(abs(snx - 107.294718) < 1e-2)
    assert_true(abs(sny - 1164.478004) < 1e-2)
    assert_true(abs(snz - 709.323185) < 1e-2)
    var c0 = m.indices[0]
    var c1 = m.indices[1]
    assert_true(abs(m.normals[c0 * 3] - Float32(-0.312741)) < Float32(1e-4))
    assert_true(abs(m.normals[c0 * 3 + 1] - Float32(-0.946108)) < Float32(1e-4))
    assert_true(abs(m.normals[c0 * 3 + 2] - Float32(0.084098)) < Float32(1e-4))
    assert_true(abs(m.normals[c1 * 3] - Float32(-0.294644)) < Float32(1e-4))
    assert_true(abs(m.normals[c1 * 3 + 1] - Float32(-0.951725)) < Float32(1e-4))
    assert_true(abs(m.normals[c1 * 3 + 2] - Float32(0.086046)) < Float32(1e-4))


def test_general_draco_multi_attr_seams_and_predictors() raises:
    # 1. Multi-attribute MESH_SEQUENTIAL quantized (POSITION + NORMAL + TEX_COORD)
    var cube_seq_q_hex = String("")
        + "445241434f0202010000000c180100010200020304050604060708090a080a0b0c0d0e0c0e0f101112101213141516141617"
        + "01030009030000010903000103090200020203020001010101030128710c910b0ebc83750f0d98b8bb6148335e63aa000000"
        + "00ff0700000003010102ff01a936fff70104ad02fff3ad0207db843d7d05cbb1ff0000007f00000000010101010355210110"
        + "ad0e0b976d9e426e9e426e3c739c00000000ff030000000080bf000080bf000080bf000000400b0800000000000000000000"
        + "803f0a"
    var csq = decode_draco_mesh(_hex_to_bytes(cube_seq_q_hex))
    assert_true(csq[0], "cube_seq_q decode failed")
    assert_equal(csq[1].vertex_count(), 24)
    assert_equal(csq[1].triangle_count(), 12)
    assert_true(abs(csq[1].positions[0] - Float32(-1.0)) < Float32(1e-3))
    assert_true(abs(csq[1].positions[1] - Float32(-1.0)) < Float32(1e-3))
    assert_true(abs(csq[1].positions[2] - Float32(1.0)) < Float32(1e-3))
    assert_true(abs(csq[1].normals[0]) < Float32(1e-3) and abs(csq[1].normals[1]) < Float32(1e-3) and abs(csq[1].normals[2] - Float32(1.0)) < Float32(1e-3))
    assert_true(abs(csq[1].texcoords[0]) < Float32(1e-3) and abs(csq[1].texcoords[1]) < Float32(1e-3))
    # Verify all 6 axis normals (+/-X, +/-Y, +/-Z) are present without drift
    var seen_px = False
    var seen_nx = False
    var seen_py = False
    var seen_ny = False
    var seen_pz = False
    var seen_nz = False
    for vi in range(24):
        var nx = csq[1].normals[vi * 3]
        var ny = csq[1].normals[vi * 3 + 1]
        var nz = csq[1].normals[vi * 3 + 2]
        if nx > Float32(0.99):
            seen_px = True
        elif nx < Float32(-0.99):
            seen_nx = True
        elif ny > Float32(0.99):
            seen_py = True
        elif ny < Float32(-0.99):
            seen_ny = True
        elif nz > Float32(0.99):
            seen_pz = True
        elif nz < Float32(-0.99):
            seen_nz = True
    assert_true(seen_px and seen_nx and seen_py and seen_ny and seen_pz and seen_nz)

    # 2. Closed-mesh Edgebreaker with E start face + C/S (box_noseam_s5)
    var box_noseam_s5_hex = String("")
        + "445241434f02020101000000080c000b0000036fb51401011001ff00000100090300000201010100030301280118030084b0"
        + "4a0492840000000000ff070000000080bf000080bf000080bf000000400b"
    var bns = decode_draco_raw(_hex_to_bytes(box_noseam_s5_hex))
    assert_true(bns[0], "box_noseam_s5 decode failed: " + bns[1].error)
    assert_equal(bns[1].num_vertices, 8)
    assert_equal(bns[1].num_faces, 12)
    ref bns_pos = bns[1].attributes[bns[1].find_by_type(DRACO_ATTR_POSITION)]
    assert_true(abs(bns_pos.float_values[0] - Float32(-1.0)) < Float32(1e-3))
    assert_true(abs(bns_pos.float_values[1] - Float32(-1.0)) < Float32(1e-3))
    assert_true(abs(bns_pos.float_values[2] - Float32(-1.0)) < Float32(1e-3))

    # 3. Closed Edgebreaker + AttributeCornerTable seams + dec_types gating (cube_s5_5 & sphere_s5_5)
    var cube_s5_5_hex = String("")
        + "445241434f02020101000000080c020b0000036fb5140101105504d753f6465504d753f64603ff0000000100010100010009"
        + "03000002010109030001030103090200020201010100030301280118030084b04a0492840000000000ff070000000080bf00"
        + "0080bf000080bf000000400b00030101018101ad36fff7010455050776cf6a85d1bc82ff0000007f00000008010101010103"
        + "01205511ad0e0b2842565374243c52f9f44a00000000ff03000000000000000000000000803f0a"
    var c5 = decode_draco_mesh(_hex_to_bytes(cube_s5_5_hex))
    assert_true(c5[0], "cube_s5_5 decode failed")
    assert_equal(c5[1].triangle_count(), 12)
    assert_true(abs(c5[1].positions[0] - Float32(-1.0)) < Float32(1e-3))
    assert_true(abs(c5[1].normals[0]) < Float32(1e-3) and abs(c5[1].normals[1]) < Float32(1e-3) and abs(c5[1].normals[2] - Float32(-1.0)) < Float32(1e-3))
    assert_true(abs(c5[1].texcoords[0] - Float32(1.0)) < Float32(1e-3) and abs(c5[1].texcoords[1]) < Float32(1e-3))

    var sphere_s5_5_hex = String("")
        + "445241434f020201010000008c01f30102f3010700415fd7755dd775ed53555555d5ea5355555555adea5355555555d5aaea"
        + "535555555555adaaea535555555555d5aaaaea43a150545555f5a9aaaaaaaaaaaa6a555515ff0111ff02aa6ff70c01020308"
        + "07e808afca0c8a8003ff000000000001010001000903000002010109030001030103090200020201010101058010110f3901"
        + "2350504fecec371101ec1774033503f50328839c744fd50107c457ec9c27e50239012774283503e5027428a7500b28287750"
        + "287d036904747b28281f11019c99024902ffff9b7474ffff377474ffb32828e328ffffffffffffffffffffffffffffffffff"
        + "ffffbf50ee01b066d38d2734727b2b012a07112b23758131b600e7082b154afd12a2d4037284482286f033b8be3e6c8c481e"
        + "f37f866a5d755bdbc3099dc127670e87a684aa9c4492b60c7dc1ecb3d12b8e2375468e94537bfbd8791dc1423fa86b96d3e2"
        + "af4272f878aa1294bbfecccf4828f184ea1b9988d883fd04e67927889c6b972ef713a21f229b676138892ae1eea4d542ac96"
        + "d93edebbaa589d69be6e8f7e2b83aac41e3adb7b56504a512a8bc5c1f35ab8ac2706a13a1bccd9c1b120048f2ba265b76413"
        + "7f658262238bf0dd8e67323836ea40b415da3c94eeed1bdff81ee118d43e1baf0c80608876e8cfc9fff36f8300000000ff07"
        + "0000000080bf000080bf000080bf000000400b000301000903d50107090551071d0474452d1c436812ccef76c708118e7184"
        + "2407220c164a0aad2bd37c232ead948180ffb7e7a7634b8863cc775803685b93fe61bf7701b88460ffc2c63d06fec7f63e38"
        + "c177a3cb3c467c87ebe5fddc0eda2500da1a6c50a23d2fde5feec05d88b2d07fbf818f61ff917ebabd788134c8cb79ffc27d"
        + "c30608eab29680364039003980360000d88248632f0674d3364803686b0334484b376040436380484b8394686b97b47c4b83"
        + "bc9c4363b4c84b3794803600903fc2baac06e39f036897681bbef1bd8e50c18ddd20fd62f7fdfaf725da608bb2d07fbf818f"
        + "c13f38877d3a443fc5bd4502effdf1f7f2d8e218f31df10ee20ce7f1fdf3f6f6f32ef318ac97a5c1b8807a3f7b7ebab11fe9"
        + "16e0e9f9f9e9e49703680300ff0000007f0000000801010101038008693be501b101ffef3434fff734ffffffff34ffffffff"
        + "fffffff73416a99832b1cc6dbd6acdafa886178ab8c2e2d4f6ec9faa00000000ff03000000000000000000000000803f0a"
    var s5 = decode_draco_mesh(_hex_to_bytes(sphere_s5_5_hex))
    assert_true(s5[0], "sphere_s5_5 decode failed")
    assert_equal(s5[1].triangle_count(), 243)
    assert_true(abs(s5[1].positions[0] - Float32(0.0004885)) < Float32(1e-3))
    assert_true(abs(s5[1].positions[1] - Float32(0.382511)) < Float32(1e-3))
    assert_true(abs(s5[1].positions[2] - Float32(0.923791)) < Float32(1e-3))
    assert_true(abs(s5[1].normals[0]) < Float32(1e-3) and abs(s5[1].normals[1] - Float32(0.380233)) < Float32(1e-3) and abs(s5[1].normals[2] - Float32(0.924891)) < Float32(1e-3))
    assert_true(abs(s5[1].texcoords[0] - Float32(0.250244)) < Float32(1e-3) and abs(s5[1].texcoords[1] - Float32(0.375367)) < Float32(1e-3))

    # 4. PREDICTION_DEGREE + CONSTRAINED_MULTI_PARALLELOGRAM + TEX_COORDS_PORTABLE + GEOMETRIC_NORMAL
    var cube_s3_3_hex = String("")
        + "445241434f02020101000000080c020b0000036fb5140101105504d753f6465504d753f64603ff0000000100010100010009"
        + "03000002010109030001030103090200020201010100030301280118030084b04a0492840000000000ff070000000080bf00"
        + "0080bf000080bf000000400b06030101010101400100ff0000007f000000ff02a141080501010102035529010cad0a0abb02"
        + "d3f178da8910fc8d0c0000001503ecdc8100000000ff03000000000000000000000000803f0a"
    var c3 = decode_draco_mesh(_hex_to_bytes(cube_s3_3_hex))
    assert_true(c3[0], "cube_s3_3 decode failed")
    assert_equal(c3[1].triangle_count(), 12)
    assert_true(abs(c3[1].positions[0] - Float32(-1.0)) < Float32(1e-3))
    assert_true(abs(c3[1].normals[0]) < Float32(1e-3) and abs(c3[1].normals[1]) < Float32(1e-3) and abs(c3[1].normals[2] - Float32(-1.0)) < Float32(1e-3))
    assert_true(abs(c3[1].texcoords[0] - Float32(1.0)) < Float32(1e-3) and abs(c3[1].texcoords[1]) < Float32(1e-3))
    for ci in range(36):
        var vi = c3[1].indices[ci]
        var nx = c3[1].normals[vi * 3]
        var ny = c3[1].normals[vi * 3 + 1]
        var nz = c3[1].normals[vi * 3 + 2]
        var l1 = abs(nx) + abs(ny) + abs(nz)
        assert_true(abs(l1 - Float32(1.0)) < Float32(1e-3), "cube_s3_3 non-axis normal")

    var sphere_s0_0_hex = String("")
        + "445241434f020201010000008c01f30102f3010700415fd7755dd775ed53555555d5ea5355555555adea5355555555d5aaea"
        + "535555555555adaaea535555555555d5aaaaea43a150545555f5a9aaaaaaaaaaaa6a555515ff0111ff02aa6ff70c01020308"
        + "07e808afca0c8a8003ff0001000000010100010009030000020101090300010301030902000202040101010880101d175023"
        + "11011101032813282f2502490237490225021fbd0249022883c4ec4f28072857ad01890127c4282b283103bd020328a774ec"
        + "875028bd02090328a3500389011101ffffffffdf50ffb32828e328ffffffffffffffffffffffffffffffffffffffbf50cf01"
        + "9ce2157480d069016eb32b630c3223eef67e38a94c372f1bc53b1913b4802890f1dbdf3a62c93c7ba4b44f0a70294c0ebac0"
        + "1e940ca4b8122d7ef0b4c162db04cba63d5d5ac0ee31f30d989f5a68b7007c6e597d80b6c9e5b8a506b585795e6c9091fc41"
        + "2846658e57a5f655369910704a37c314e3041ef018abaff0626febd176124cfa7c9f1abd6d79cc2fb317743c8faeebf02268"
        + "2ea40dfb968c74ff0fdd4b6c6f61eac1fa207a6662c5ae27d1d9c6ab17d7fa6c861beeba44d0f3cdcfff0a8bac8c6b325151"
        + "e9cfd2edf3afa820b80690096cab9680d2017b1c85eda29ff3f19d4ff885f4e27b8081135a2359727133b02ff9f445650000"
        + "00000000ff070000000080bf000080bf000080bf000000400b0603010108ff01bd0a09056d03110235038502110203747403"
        + "3c25013c25010374ec74076101ffa73cff87d501ec03d5012b74037474033c2501a903748502f9022d06cd049a012118241b"
        + "acbe5e4c073921644a5fc316db4ba020add8a1251c75354aadfb55de90e18e860466c17689eaba2d65105c75ce701dc51ba0"
        + "bec7ccc704df1e00b5ba827f8ef18fa2204d6e87c6669a4052d02da415dd7287c7afce4275cdf24f784cf67f86d32ce99653"
        + "94492d943466016f96fbdde0268d9f8cae91ca8ca78300ba9ea8f81466ce0cd979ad8ebf783db8e248dfe16e55179082a081"
        + "ff0000007f0000000102524b08050101000b13e5053514391c4509036c25d7c8af5ecaa21cc1f11b8eac93caf5eeeceb9a5b"
        + "af4dbfc48c2a723c1dfae1c6f98ef66f8200fe0ff86fdf90fa4c1d5d06fb00a0fa40dcd937a4ee59821008c5c8d165b00f00"
        + "36f0746447ca157187df90ba670904fc019fd25e0f4200edf5010400df071000601e5d00fbd037f0cf78037f911b2748fc00"
        + "2000180102801120001801028011208018010280112080180102f8e807801120001801028011208018010280112000180102"
        + "8011200080491780a4720588137786bf7d43ea5ae859f62004d05e0f4000edf50104c85e1f40c01fd0a9ed487b3d0801b4d7"
        + "0710607b7b00017dc0d165b00ffc0d7cbcc5dbbbcd5bbcc55bbcbd5bbc2957c41d7eb3356c0d5bc3d6b03506fcc09fbeac2f"
        + "e94bfa92bea42fc41da082a082a082a082102004009600000041121dbd3dc9cfd4ecc0d2daa588ae2592724b8000000000ff"
        + "03000000000000000000000000803f0a"
    var s0 = decode_draco_mesh(_hex_to_bytes(sphere_s0_0_hex))
    assert_true(s0[0], "sphere_s0_0 decode failed")
    assert_equal(s0[1].triangle_count(), 243)
    assert_true(abs(s0[1].positions[0] - Float32(0.0004885)) < Float32(1e-3))
    assert_true(abs(s0[1].positions[1] - Float32(0.382511)) < Float32(1e-3))
    assert_true(abs(s0[1].positions[2] - Float32(0.923791)) < Float32(1e-3))
    assert_true(abs(s0[1].normals[0]) < Float32(1e-3) and abs(s0[1].normals[1] - Float32(0.380233)) < Float32(1e-3) and abs(s0[1].normals[2] - Float32(0.924891)) < Float32(1e-3))
    assert_true(abs(s0[1].texcoords[0] - Float32(0.250244)) < Float32(1e-3) and abs(s0[1].texcoords[1] - Float32(0.375367)) < Float32(1e-3))
    # Verify degenerate south-pole corner 597 normal == (0, -1, 0)
    var c597_vi = s0[1].indices[597]
    assert_true(abs(s0[1].normals[c597_vi * 3]) < Float32(1e-3) and abs(s0[1].normals[c597_vi * 3 + 1] - Float32(-1.0)) < Float32(1e-3) and abs(s0[1].normals[c597_vi * 3 + 2]) < Float32(1e-3))

    var sphere_s3_3_hex = String("")
        + "445241434f020201010000008c01f30102f3010700415fd7755dd775ed53555555d5ea5355555555adea5355555555d5aaea"
        + "535555555555adaaea535555555555d5aaaaea43a150545555f5a9aaaaaaaaaaaa6a555515ff0111ff02aa6ff70c01020308"
        + "07e808afca0c8a8003ff000000000001010001000903000002010109030001030103090200020201010101068010110f3901"
        + "2350504fecec371101ec1774033503f50328839c744fd50107c457ec9c27e50239012774283503e5027428a7500b28287750"
        + "287d036904747b28281f11019c99024902ffff9b7474ffff377474ffb32828e328ffffffffffffffffffffffffffffffffff"
        + "ffffbf50ee01b066d38d2734727b2b012a07112b23758131b600e7082b154afd12a2d4037284482286f033b8be3e6c8c481e"
        + "f37f866a5d755bdbc3099dc127670e87a684aa9c4492b60c7dc1ecb3d12b8e2375468e94537bfbd8791dc1423fa86b96d3e2"
        + "af4272f878aa1294bbfecccf4828f184ea1b9988d883fd04e67927889c6b972ef713a21f229b676138892ae1eea4d542ac96"
        + "d93edebbaa589d69be6e8f7e2b83aac41e3adb7b56504a512a8bc5c1f35ab8ac2706a13a1bccd9c1b120048f2ba265b76413"
        + "7f658262238bf0dd8e67323836ea40b415da3c94eeed1bdff81ee118d43e1baf0c80608876e8cfc9fff36f8300000000ff07"
        + "0000000080bf000080bf000080bf000000400b0603010106ff01bd0a09056d031102350385021102037474033c25013c2501"
        + "0374ec74076101ffa73cff87d501ec03d5012b74037474033c2501a903748502f9022d06cd049a012118241bacbe5e4c0739"
        + "21644a5fc316db4ba020add8a1251c75354aadfb55de90e18e860466c17689eaba2d65105c75ce701dc51ba0bec7ccc704df"
        + "1e00b5ba827f8ef18fa2204d6e87c6669a4052d02da415dd7287c7afce4275cdf24f784cf67f86d32ce9965394492d943466"
        + "016f96fbdde0268d9f8cae91ca8ca78300ba9ea8f81466ce0cd979ad8ebf783db8e248dfe16e55179082a081ff0000007f00"
        + "00000102524b08050101000b13e5053514391c4509036c25d7c8af5ecaa21cc1f11b8eac93caf5eeeceb9a5baf4dbfc48c2a"
        + "723c1dfae1c6f98ef66f8200fe0ff86fdf90fa4c1d5d06fb00a0fa40dcd937a4ee59821008c5c8d165b00f0036f0746447ca"
        + "157187df90ba670904fc019fd25e0f4200edf5010400df071000601e5d00fbd037f0cf78037f911b2748fc00200018010280"
        + "1120001801028011208018010280112080180102f8e807801120001801028011208018010280112000180102801120008049"
        + "1780a4720588137786bf7d43ea5ae859f62004d05e0f4000edf50104c85e1f40c01fd0a9ed487b3d0801b4d70710607b7b00"
        + "017dc0d165b00ffc0d7cbcc5dbbbcd5bbcc55bbcbd5bbc2957c41d7eb3356c0d5bc3d6b03506fcc09fbeac2fe94bfa92bea4"
        + "2fc41da082a082a082a082102004009600000041121dbd3dc9cfd4ecc0d2daa588ae2592724b8000000000ff030000000000"
        + "00000000000000803f0a"
    var s3 = decode_draco_mesh(_hex_to_bytes(sphere_s3_3_hex))
    assert_true(s3[0], "sphere_s3_3 decode failed")
    assert_equal(s3[1].triangle_count(), 243)
    assert_true(abs(s3[1].texcoords[0] - Float32(0.250244)) < Float32(1e-3) and abs(s3[1].texcoords[1] - Float32(0.375367)) < Float32(1e-3))
    var s3_c597_vi = s3[1].indices[597]
    assert_true(abs(s3[1].normals[s3_c597_vi * 3]) < Float32(1e-3) and abs(s3[1].normals[s3_c597_vi * 3 + 1] - Float32(-1.0)) < Float32(1e-3) and abs(s3[1].normals[s3_c597_vi * 3 + 2]) < Float32(1e-3))


def _assert_mesh_corner(
    m: NativeMesh,
    ci: Int,
    px: Float32,
    py: Float32,
    pz: Float32,
    nx: Float32,
    ny: Float32,
    nz: Float32,
    u: Float32,
    v: Float32,
    eps: Float32,
    label: String,
) raises:
    var vi = m.indices[ci]
    assert_true(
        abs(m.positions[vi * 3] - px) < eps
        and abs(m.positions[vi * 3 + 1] - py) < eps
        and abs(m.positions[vi * 3 + 2] - pz) < eps,
        label + " pos mismatch",
    )
    assert_true(
        abs(m.normals[vi * 3] - nx) < eps
        and abs(m.normals[vi * 3 + 1] - ny) < eps
        and abs(m.normals[vi * 3 + 2] - nz) < eps,
        label + " normal mismatch",
    )
    assert_true(
        abs(m.texcoords[vi * 2] - u) < eps
        and abs(m.texcoords[vi * 2 + 1] - v) < eps,
        label + " uv mismatch",
    )


def _assert_raw_attr3(
    raw: DracoDecodedMesh,
    attr_idx: Int,
    ci: Int,
    x: Float32,
    y: Float32,
    z: Float32,
    eps: Float32,
    label: String,
) raises:
    var vi = raw.attributes[attr_idx].corner_to_value[ci] if len(raw.attributes[attr_idx].corner_to_value) > 0 else raw.indices[ci]
    var base = vi * 3
    assert_true(
        abs(raw.attributes[attr_idx].float_values[base] - x) < eps
        and abs(raw.attributes[attr_idx].float_values[base + 1] - y) < eps
        and abs(raw.attributes[attr_idx].float_values[base + 2] - z) < eps,
        label + " attr3 mismatch",
    )


def _assert_raw_attr2(
    raw: DracoDecodedMesh,
    attr_idx: Int,
    ci: Int,
    u: Float32,
    v: Float32,
    eps: Float32,
    label: String,
) raises:
    var vi = raw.attributes[attr_idx].corner_to_value[ci] if len(raw.attributes[attr_idx].corner_to_value) > 0 else raw.indices[ci]
    var base = vi * 2
    assert_true(
        abs(raw.attributes[attr_idx].float_values[base] - u) < eps
        and abs(raw.attributes[attr_idx].float_values[base + 1] - v) < eps,
        label + " attr2 mismatch",
    )


def _assert_raw_attr4(
    raw: DracoDecodedMesh,
    attr_idx: Int,
    ci: Int,
    r: Float32,
    g: Float32,
    b: Float32,
    a: Float32,
    eps: Float32,
    label: String,
) raises:
    var vi = raw.attributes[attr_idx].corner_to_value[ci] if len(raw.attributes[attr_idx].corner_to_value) > 0 else raw.indices[ci]
    var base = vi * 4
    assert_true(
        abs(raw.attributes[attr_idx].float_values[base] - r) < eps
        and abs(raw.attributes[attr_idx].float_values[base + 1] - g) < eps
        and abs(raw.attributes[attr_idx].float_values[base + 2] - b) < eps
        and abs(raw.attributes[attr_idx].float_values[base + 3] - a) < eps,
        label + " attr4 mismatch",
    )


def test_iter2_parity_and_metadata_regressions() raises:
    # 1. Interior seam grids (multi-E start corners in _traverse_depth_first & _traverse_prediction_degree)
    var seam_grid_s5_hex = String("")
        + "445241434f020201010000002432023205000f5ffb54ab4fd553d5a7aa5a557daa0aff0111ec0528167a925bec0528167a92"
        + "5b03ff00000001000101000100090300000201010903000103010309020002020101010103e80c4d2855056102ff973101ff"
        + "135505ffa3ed05ffffffffffffff2798ff2f310198ffffffffffffffffffffffffcf31011d5990e6ca4777df871aa6e76719"
        + "cd8e42b94771cb5333ff4733e3bb2f8200000000ff0700000000000000000000000000000000803f0b000301000b03f13c1b"
        + "8901890104f45e1f8be5f802000000000083680c00000000ff030000ff0100000a010101000b031926c510130d030d030d03"
        + "0b502f31b21413b81549df809bcdbc2c333300220208224808d83f00cd323b0320a02080220000000000ff03000000000000"
        + "000000000000803f0a"
    var sg5 = decode_draco_mesh(_hex_to_bytes(seam_grid_s5_hex))
    assert_true(sg5[0], "seam_grid_s5 decode failed")
    assert_equal(sg5[1].triangle_count(), 50)
    _assert_mesh_corner(sg5[1], 0, 0.599902, 0.400098, 0.180752, 0.300595, 0.401816, 0.864978, 0.799609, 0.399805, 1e-3, "sg5_c0")
    _assert_mesh_corner(sg5[1], 36, 0.800195, 0.199805, 0.068881, 0.300595, 0.401816, 0.864978, 0.900293, 0.200391, 1e-3, "sg5_c36")
    _assert_mesh_corner(sg5[1], 72, 0.0, 0.599902, 0.0, 0.0, 0.0, 1.0, 0.0, 0.600196, 1e-3, "sg5_c72")
    _assert_mesh_corner(sg5[1], 147, 0.199805, 0.199805, 0.068881, 0.0, 0.0, 1.0, 0.099707, 0.200391, 1e-3, "sg5_c147")
    _assert_mesh_corner(sg5[1], 149, 0.199805, 0.0, 0.0, 0.0, 0.0, 1.0, 0.099707, 0.0, 1e-3, "sg5_c149")

    var seam_grid_s0_hex = String("")
        + "445241434f020201010000002432023205000f5ffb54ab4fd553d5a7aa5a557daa0aff0111ec0528167a925bec0528167a92"
        + "5b03ff00010001000101000100090300000201010903000103010309020002020401010106e80c9130310131017731014331"
        + "01d331018331018b9103ffa33101ffffffffffffff2798ff2f310198ffffffffffffffffffffffffcf310118a4c6ac18e8f9"
        + "2d17bbf5d675e402db32f0f2504521ff4f9711ff02234120c805a884822d43000000000000ff070000000000000000000000"
        + "0000000000803f0b060301000b0389010fa10703b90d190609230c5291aba48aacff62f26dce80b7bf117b3b46fc24e38b87"
        + "2e74be10f9e23da63de65a3ef8a2f9d2ea3248f90f94fbf0fc0fbd8fc1f8cb4fbba44fbbdb1b82c2d75963803510594f8135"
        + "064803a042d274ecbc45d294207d45df2bf4cd0549f71d04d68f248d08d2b700ff030000ff010000ff02f2420a050101000b"
        + "1389010d03dd16791e0d030d030cb0c0f8cac7d9a1a0c3634f829bcdbc2c73b90cd0fbcd02bc56979d26dd2cc002ca00d888"
        + "7600ea748400e65c3a80b6980bcc81656a02609d00bdfd03d02c733aeef00c3c802080ba05335c8c610be60229000d500d70"
        + "fdcdf6665493260000000703fa318600000000ff03000000000000000000000000803f0a"
    var sg0 = decode_draco_mesh(_hex_to_bytes(seam_grid_s0_hex))
    assert_true(sg0[0], "seam_grid_s0 decode failed")
    assert_equal(sg0[1].triangle_count(), 50)
    _assert_mesh_corner(sg0[1], 0, 0.599902, 0.400098, 0.180752, 0.300595, 0.401816, 0.864978, 0.799609, 0.399805, 1e-3, "sg0_c0")
    _assert_mesh_corner(sg0[1], 36, 0.800195, 0.199805, 0.068881, 0.300595, 0.401816, 0.864978, 0.900293, 0.200391, 1e-3, "sg0_c36")
    _assert_mesh_corner(sg0[1], 72, 0.0, 0.599902, 0.0, 0.0, 0.0, 1.0, 0.0, 0.600196, 1e-3, "sg0_c72")
    _assert_mesh_corner(sg0[1], 147, 0.199805, 0.199805, 0.068881, 0.0, 0.0, 1.0, 0.099707, 0.200391, 1e-3, "sg0_c147")
    _assert_mesh_corner(sg0[1], 149, 0.199805, 0.0, 0.0, 0.0, 0.0, 1.0, 0.099707, 0.0, 1e-3, "sg0_c149")

    var seam_slit_s5_hex = String("")
        + "445241434f020201010000002432023205000f5ffb54ab4fd553d5a7aa5a557daa0aff0111d10868553e9a12a2ce81d10868"
        + "553e9a12a2ce8103ff00000001000101000100090300000201010903000103010309020002020101010103e80c4d28550561"
        + "02ffff0f3101ff435505ffff1bed05ffffffffffffff3b310198ffab98ffffffffffffffffffffff1f31011d5990e6ca4777"
        + "df871aa6e76719cd8e42b94771cb5333d921a5d3bb2f8200000000ff0700000000000000000000000000000000803f0b0003"
        + "01000b03593d1b5501550104717e1f8eb228030000006b340d0000000000000000ff030000ff0100000a0101010102eb05f9"
        + "39ffffffffffc7ad02acacffffdbacffffebacac0ab0d6fa052db1ba773fb500000000ff0300000000000000000000cdcc8c"
        + "3f0a"
    var ss5 = decode_draco_mesh(_hex_to_bytes(seam_slit_s5_hex))
    assert_true(ss5[0], "seam_slit_s5 decode failed")
    assert_equal(ss5[1].triangle_count(), 50)
    var ss5_c0 = ss5[1].indices[0]
    var ss5_c36 = ss5[1].indices[36]
    var ss5_c72 = ss5[1].indices[72]
    assert_true(abs(ss5[1].normals[ss5_c0 * 3] - 0.19893) < 1e-3 and abs(ss5[1].texcoords[ss5_c0 * 2] - 0.9) < 1e-3 and abs(ss5[1].texcoords[ss5_c0 * 2 + 1] - 0.5) < 1e-3, "ss5_c0")
    assert_true(abs(ss5[1].normals[ss5_c36 * 3 + 2] - 0.93303) < 1e-3 and abs(ss5[1].texcoords[ss5_c36 * 2] - 1.1) < 1e-3 and abs(ss5[1].texcoords[ss5_c36 * 2 + 1] - 0.3) < 1e-3, "ss5_c36")
    assert_true(abs(ss5[1].normals[ss5_c72 * 3 + 2] - 1.0) < 1e-3 and abs(ss5[1].texcoords[ss5_c72 * 2]) < 1e-3 and abs(ss5[1].texcoords[ss5_c72 * 2 + 1] - 0.6) < 1e-3, "ss5_c72")

    var seam_slit_s0_hex = String("")
        + "445241434f020201010000002432023205000f5ffb54ab4fd553d5a7aa5a557daa0aff0111d10868553e9a12a2ce81d10868"
        + "553e9a12a2ce8103ff00010001000101000100090300000201010903000103010309020002020401010106e80c9130310131"
        + "018f31016b3101ff0b31019b3101a39103ffff1b3101ffffffffffffff3b310198ffab98ffffffffffffffffffffff1f3101"
        + "18a4c6ac18e8f92d17bbf5d675e402db32f0f2505ba9ef4f9711ff02234120c805a884822d43000000000000ff0700000000"
        + "000000000000000000000000803f0b060301000b03ad020f550103ad0203553906afaf2dd38e9ad9a300fe3d18b8bc0fa5b9"
        + "46bc3fa339f426c17ff8b113103f2df18b23304cbcea96ab5ebaee4773e133076537e173292edfd2b2341f1fe3f22d29af61"
        + "b61966cf80cb1a7c9c41cb0068e032073e737174136597e2f32d2e4bd3f2311fdfe2f21a299b61f60c66a381cb197cdc3200"
        + "2e6b00ff030000ff010000ff026a430a050101000b030104070108ad0a511dad0603ad02ad0210388d346bca4c04bbb1cea8"
        + "7b59b79f9175a53b772e003991870320105aa1caf0f900fe3de4be2daa3b1700e81250230a10012ac0c310183cc0fb0a8028"
        + "aa00e2e100f81d99e517049c5fde760f3960ef0720f89d2c0000000603fe2f8700000000ff0300000000000000000000cdcc"
        + "8c3f0a"
    var ss0 = decode_draco_mesh(_hex_to_bytes(seam_slit_s0_hex))
    assert_true(ss0[0], "seam_slit_s0 decode failed")
    assert_equal(ss0[1].triangle_count(), 50)
    var ss0_c0 = ss0[1].indices[0]
    var ss0_c36 = ss0[1].indices[36]
    var ss0_c72 = ss0[1].indices[72]
    assert_true(abs(ss0[1].normals[ss0_c0 * 3] - 0.19893) < 1e-3 and abs(ss0[1].texcoords[ss0_c0 * 2] - 0.9) < 1e-3 and abs(ss0[1].texcoords[ss0_c0 * 2 + 1] - 0.5) < 1e-3, "ss0_c0")
    assert_true(abs(ss0[1].normals[ss0_c36 * 3 + 2] - 0.93303) < 1e-3 and abs(ss0[1].texcoords[ss0_c36 * 2] - 1.1) < 1e-3 and abs(ss0[1].texcoords[ss0_c36 * 2 + 1] - 0.3) < 1e-3, "ss0_c36")
    assert_true(abs(ss0[1].normals[ss0_c72 * 3 + 2] - 1.0) < 1e-3 and abs(ss0[1].texcoords[ss0_c72 * 2]) < 1e-3 and abs(ss0[1].texcoords[ss0_c72 * 2 + 1] - 0.6) < 1e-3, "ss0_c72")

    # 2. GEOMETRIC_NORMAL + OCTAHEDRON_CANONICALIZED ULP & nz == 0 equator
    var cube_q14_s3_3_hex = String("")
        + "445241434f02020101000000080c020b0000035f4b1501011055048aaca4468e0402d6e06703ff0000000100010100010009"
        + "03000002010109030001030103090200020201010100030301200120030050438e08140a0800000000ff3f0000000080bf00"
        + "0080bf000080bf000000400e06030101010101400100ff030000ff010000ff02a1410a05010101020301360106010405003b"
        + "37de6c0c0000002b0391e38d00000000ff0f000000000000000000000000803f0c"
    var cq14 = decode_draco_mesh(_hex_to_bytes(cube_q14_s3_3_hex))
    assert_true(cq14[0], "cube_q14_s3_3 decode failed")
    assert_equal(cq14[1].triangle_count(), 12)
    for ci in range(36):
        var vi = cq14[1].indices[ci]
        var nx = abs(cq14[1].normals[vi * 3])
        var ny = abs(cq14[1].normals[vi * 3 + 1])
        var nz = abs(cq14[1].normals[vi * 3 + 2])
        var l1 = nx + ny + nz
        var mx = nx if nx >= ny else ny
        if nz > mx:
            mx = nz
        assert_true(abs(l1 - Float32(1.0)) < Float32(1e-4) and mx > Float32(0.9999), "cube_q14_s3_3 normal drift")
    _assert_mesh_corner(cq14[1], 0, -1.0, 1.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1e-4, "cq14_c0")
    _assert_mesh_corner(cq14[1], 6, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1e-4, "cq14_c6")
    _assert_mesh_corner(cq14[1], 12, -1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 1.0, 1e-4, "cq14_c12")
    _assert_mesh_corner(cq14[1], 18, -1.0, -1.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1e-4, "cq14_c18")
    _assert_mesh_corner(cq14[1], 24, 1.0, 1.0, -1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1e-4, "cq14_c24")
    _assert_mesh_corner(cq14[1], 30, 1.0, -1.0, 1.0, 0.0, -1.0, 0.0, 1.0, 1.0, 1e-4, "cq14_c30")
    _assert_mesh_corner(cq14[1], 35, -1.0, -1.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1e-4, "cq14_c35")

    var ico_s3_3_hex = String("")
        + "445241434f02020101000000a201c00202bf020100506fabad56ab55ad56b5aa55adaaa76a6da96a55b5aa5a555a555a2d55"
        + "5555555555a555a5552d5555555555555a555a552d5555555555a555a5aaaa5455555555a92a5555aa54952a55aa4aa9524a"
        + "1505010110ff037a5b80ff037a5b8003ff000000000001000001000903000002010109030001030103090200020201010100"
        + "0c07cc643101037d09b128450a03cc6423ac1532a632bc66f428915d60cf0561608cad60c81aacdb2db8b20af7a5f1d3defb"
        + "ff81cb93c9ff0b1c0700a59899b0748f0054930301f4c1812c79f7e2afa3931254b614b742549bda0958930302352044ad39"
        + "083d3675a3c28caca90dd3e16fa63610c7c3cf506d18aacd296e99eed1481be0b1b63a9e3d865acb32d4f8506be1d63208d2"
        + "616a0b855bcea7cc9423395d4c31e3d17ebc1789476f3c7c1354c67be1e7d10c53ec2239738937fff162c44ccffda633275d"
        + "93b203603401eaf63031fc786f01db773c2d8ff3305d98c7da628aa93690610617d596f1f03936d014b22108e6692266eb72"
        + "866b9829c6df6e8b944dc0fa7c20cc8c971b39f71c0f02503b050235bfe3d1919c42900d541b48dc5a4265a50cae421b68aa"
        + "00d4cd5a68aa9155f88c95c2aee5b4060abb98d31ac8b514b73a4e44000deb58f91c0f2e604eca0d80e404acdda3bcf0dbb5"
        + "65a6ad6518d6691e02e74787a0da67dad973a6b54c33472a3d659c0e9fe9686507b2a4a35b4bb16ee47411d30950a30f019a"
        + "e9f89c8eacf44cba39d9616cd4cc2dc3ae6e661c9a94cbf658865b98a96dd3e1536b20b1cb49ad85c4ae25685ae32ad4e074"
        + "f6c1d74d8033dc323d65d41ac6991b35043daa9b00b33d0000000000ff070000000080bf000080bf000080bf000000400b06"
        + "03010104ff07b108b90681072903f503250531016102ffffffffffffffffffffffffffffffbf6102f901c5026102bd04bd04"
        + "550699010c3933673c9c0e1965a1ee6d70ba3f3cb2d72ad17e7a9285c919cacb747cb8d7be8f85d9936db6ae284ca351099a"
        + "50c2d72fc6dab4f5f6c71ddb7fae82cc6f48ef857d5561fe88561b1c6f8b81366a8d9d7e66c50bd0e570114ab8e3d88c1a5c"
        + "7b4fbfb020c6dab2e71274505a0676516bb86abe76439078fda45b783520928de933967d69ff4951899f97b9f842e4f020d2"
        + "099db40a496296ff030000ff010000ff029a4e0a050101000b0b64950159042116451bf50364f5032cc3809af9cfb6d9700b"
        + "c5f4163f72e0fa700b381609dff8aaba87270b4aa80ce7c526619477341e3bafaaff80c8a705403ba4f7a22300685702a821"
        + "1dc295acc45ab814356cf2d02dc08952bc202bb1e4b7c09770e03e76e8193ece450fa9c770d8a3fb99b5b5433fd01670850b"
        + "321dc6031ff12b1ed897dc9c15e856f068be7ec4a7740df6d82fdd383bc2127fc2864c81762005a8bb73215d0033fb7bfc0a"
        + "7cd1bb6b4805b0b96b092bca867cca5c413b962373c1256005b0a657a00c48374088f0d4c094fecb86aea756006bb296aaa1"
        + "7afba770e3680a0d468554005a3a1d4c02534066e95dc0139fca8aae21f853059ea5a8e8e57e93d5714bec4a3c8529e284d4"
        + "21f500abb052433794236709ce3e65193a73b9157bdc9184eb6c6b404e7c2670e36822f77c5935028c651688d2f3476071ff"
        + "08222d361b0da00000001e0df4fafc5eabc2b5e3e8e4160b8100000000ff0300000996dc3c000000000000803f0a"
    var ico3 = decode_draco_mesh(_hex_to_bytes(ico_s3_3_hex))
    assert_true(ico3[0], "ico_s3_3 decode failed")
    assert_equal(ico3[1].triangle_count(), 320)
    var eq_cnt = 0
    for ci in range(960):
        var vi = ico3[1].indices[ci]
        var nx = ico3[1].normals[vi * 3]
        var ny = ico3[1].normals[vi * 3 + 1]
        var nz = ico3[1].normals[vi * 3 + 2]
        var nlen = sqrt(nx * nx + ny * ny + nz * nz)
        assert_true(abs(nlen - Float32(1.0)) < Float32(1e-3), "ico_s3_3 unit normal")
        if abs(nz) < Float32(1e-6):
            eq_cnt += 1
    assert_equal(eq_cnt, 92)
    var eq_c1 = ico3[1].indices[1]
    var eq_c2 = ico3[1].indices[2]
    assert_true(abs(ico3[1].normals[eq_c1 * 3] - 0.525149) < 1e-3 and abs(ico3[1].normals[eq_c1 * 3 + 1] - Float32(-0.851010)) < 1e-3 and abs(ico3[1].normals[eq_c1 * 3 + 2]) < 1e-5, "ico equator c1")
    assert_true(abs(ico3[1].normals[eq_c2 * 3] - 0.273125) < 1e-3 and abs(ico3[1].normals[eq_c2 * 3 + 1] - Float32(-0.961979)) < 1e-3 and abs(ico3[1].normals[eq_c2 * 3 + 2]) < 1e-5, "ico equator c2")

    # 3. CONSTRAINED_MULTI_PARALLELOGRAM + TEX_COORDS_PORTABLE across 6-attr multi-island meshes
    var multi_s0_0_hex = String("")
        + "445241434f02020101000000539d01059b01070290010b05610328ffd3a7faae6baad2aaaad2aaaad2aaaad2aaaad2475595"
        + "ea53aa4a55aa54a952aa94528ac2d7520555037f5c80f30b015507030cce171b5c2e81f7090105c70339bfa44080f7090105"
        + "c70339bfa44080f30b015507030cce171b5c2e81ff02b95806ff000100010001010002010003010004000001000903000002"
        + "0101090300010301030902000202010309020003020102020401040101040501000501040101000c0315030fb5074109511d"
        + "090a510251021a2161bf582d46840c740da485f2bf49c5ccf03c20882a6170af83b8b32600b6730700603b80383605eef3f3"
        + "00467bf89f8800460ac0c842002a5502380405981401b60d50bcde1785de3f020800f204003901142700c8327cc8900134ea"
        + "03fc4302a03c02508e008a116036035a29eeb701008a4c011e4f00200104f0880240d3000a24c0ff23800409283502388104"
        + "a8dc0780c407986d80ae81c77b007b06469a010020f10170040000790ff0780f602380a26300240500f90ff0880f509c008c"
        + "14c0e3c700f01f01681a9867e01e12a0ae01f56c0048807b8f00003802e03702e077040000a711008e3600461b80ae81d906"
        + "ee1f01e60e406ae10e0000b703703b6ebf1d000012f203d0e882524e0bfa8ede3bb1c7137b852f4a1b4205bc70eec2841855"
        + "0507e6d9ef8300000000ff070000000080bf666626c0000080c09a9909410b0603010107ff076913350491034d01a4f1014d"
        + "01134d0195020b9103e902ffffffffffffffffffffffffffffff5b950203a4a44d01034d014d014d0107a4a44d014d0107a4"
        + "9d0154d1056244aa079be80751ba02d9685f8782a8275d7d4cc4d543e3c09728264fa148618bb5e579cd018ea207134ae2b6"
        + "8f274cbafe8661cb90160d06f2408bcc39dc90725840cdcb6c78799be551dff96991981b8cd45e9d62b763508226b0966736"
        + "a06e5252ff030000ff010000ff02cf470a050101000b038d0a1d020fa105ed17410b8d0a1d156c0363bc5e8e103523af9f12"
        + "d0db16f729684e76a29160e7f39e808019abfc9f0a40916cb487d3ff809c4aa4a90f7ba2998aaa1ee3e45f896f0504eaf447"
        + "207798a7b2024dcb78593d9dc93cc0712aab0cff4e8ee164184e8e61a52c04eaf447287798a73a0f603eabf558f30ff9f14f"
        + "67324f710c105eff4afc2cf3afcc850fd971cfe7722f913cb3cfcd4091d373e14166fcd399ccb7cffc5d3e4ed78dffd8714f"
        + "e74f21c9fc5fe5e3f45c78901d8f87f5d3f963c7ac52150018020053000000410b39b39aa9b101f4595cbd8000000000ff03"
        + "000000000000000000000000803f0a050101000b038d0a1d020fa105ed17410b8d0a1d156c0363bc5e8e103523af9f12d0db"
        + "16f729684e76a29160e7f39e808019abfc9f0a40916cb487d3ff809c4aa4a90f7ba2998aaa1ee3e45f896f0504eaf4472077"
        + "98a7b2024dcb78593d9dc93cc0712aab0cff4e8ee164184e8e61a52c04eaf447287798a73a0f603eabf558f30ff9f14f6732"
        + "4f710c105eff4afc2cf3afcc850fd971cfe7722f913cb3cfcd4091d373e14166fcd399ccb7cffc5d3e4ed78dffd8714fe74f"
        + "21c9fc5fe5e3f45c78901d8f87f5d3f963c7ac52150018020053000000410b39b39aa9b101f4595cbd8000000000ff030000"
        + "cdcccc3dcdcccc3dcccc4c3f0a04010100090361294d010b95024d01751113ff5df4c1b511d5f9220012f1b24f68fe3efe83"
        + "6fc864010042369c002900008029000080002e00000002000002fd0000002a000000000010000000fdfd00002a0000000000"
        + "000000002000000001000000000000d06fee039014190e30c9cd034039590890e9ed0040b9bd03a024290e30c9cd03303439"
        + "0bd0ad540a40b9bd039014190ea0d9dd0030c9cd03e09d640a40b9bd03b0206c014991e10093dc3c004a923b0012058a0093"
        + "dc3c004a92e20094db3b001bd105073c7c578042ca083ec398d8a500e454185505a73682e9831c4005803c1e898600000000"
        + "ff000000040101010402b13d510205f040e22f811801028941440102bc44180102894120010213420000000002000000"
    var mr0 = decode_draco_raw(_hex_to_bytes(multi_s0_0_hex))
    assert_true(mr0[0], "multi_s0_0 raw failed")
    assert_equal(mr0[1].num_faces, 157)
    assert_equal(len(mr0[1].attributes), 6)
    _assert_raw_attr3(mr0[1], 0, 0, -0.0001, 0.00059, -4.0, 1e-3, "m0_pos_c0")
    _assert_raw_attr3(mr0[1], 0, 100, 4.302, -1.21358, -0.00039, 1e-3, "m0_pos_c100")
    _assert_raw_attr3(mr0[1], 1, 100, 0.49988, 0.8661, 0.0, 1e-3, "m0_norm_c100")
    _assert_raw_attr2(mr0[1], 2, 100, 0.66667, 0.50049, 1e-3, "m0_uv0_c100")
    _assert_raw_attr2(mr0[1], 3, 100, 0.63333, 0.50039, 1e-3, "m0_uv1_c100")
    _assert_raw_attr2(mr0[1], 3, 470, 0.1, 0.1, 1e-3, "m0_uv1_c470")
    _assert_raw_attr4(mr0[1], 4, 0, 0.78431, 0.39216, 0.19608, 1.0, 1e-3, "m0_col_c0")
    _assert_raw_attr4(mr0[1], 4, 100, 0.66667, 0.49804, 0.50196, 1.0, 1e-3, "m0_col_c100")
    _assert_raw_attr4(mr0[1], 4, 470, 0.0, 0.0, 0.50196, 1.0, 1e-3, "m0_col_c470")
    var b_vi0 = mr0[1].attributes[5].corner_to_value[0] if len(mr0[1].attributes[5].corner_to_value) > 0 else mr0[1].indices[0]
    var b_vi100 = mr0[1].attributes[5].corner_to_value[100] if len(mr0[1].attributes[5].corner_to_value) > 0 else mr0[1].indices[100]
    assert_equal(Int(mr0[1].attributes[5].int_values[b_vi0]), 2)
    assert_equal(Int(mr0[1].attributes[5].int_values[b_vi100]), 1)

    var multi_s3_3_hex = String("")
        + "445241434f02020101000000539d01059b01070290010b05610328ffd3a7faae6baad2aaaad2aaaad2aaaad2aaaad2475595"
        + "ea53aa4a55aa54a952aa94528ac2d7520555037f5c80f30b015507030cce171b5c2e81f7090105c70339bfa44080f7090105"
        + "c70339bfa44080f30b015507030cce171b5c2e81ff02b95806ff000000010001010002010003010004000001000903000002"
        + "0101090300010301030902000202010309020003020102020401040101040501000501010101000c038d010f2d06e10dad18"
        + "910bdd0351021bc7463d3b97fa3c6a849c0582e296679780ba311abee07c48cacf80b8b32600b6730700603b80383605eef3"
        + "f300467bf89f8800460ac0c8420023d20087a00093228061110014aff7f98e008f0002803c01404e00471602802cc31f4012"
        + "40a33ec03f2400ca2300e50860880480d9e37d2bc5fd360040912980179800ec19409701740d0c07032085e27f810900801b"
        + "a0d408e0651700740d98cf007b06848901448fee431e01909e0df06526802305809c002047008c138011860006840400f90f"
        + "f03802509c008c14002409009202002d049867e07c06d43560db001a0d40fc049020019123a0e411605204508c00ff478012"
        + "48809a06f80d596ae10e0000b703703b6ebffd76dc7efbed0000703b00000000ff070000000080bf666626c0000080c09a99"
        + "09410b0603010105ff076913350491034d01a4f1014d01134d0195020b9103e902ffffffffffffffffffffffffffffff5b95"
        + "0203a4a44d01034d014d014d0107a4a44d014d0107a49d0154d1056244aa079be80751ba02d9685f8782a8275d7d4cc4d543"
        + "e3c09728264fa148618bb5e579cd018ea207134ae2b68f274cbafe8661cb90160d06f2408bcc39dc90725840cdcb6c78799b"
        + "e551dff96991981b8cd45e9d62b763508226b0966736a06e5252ff030000ff010000ff02cf470a050101000b038d0a1d020f"
        + "a105ed17410b8d0a1d156c0363bc5e8e103523af9f12d0db16f729684e76a29160e7f39e808019abfc9f0a40916cb487d3ff"
        + "809c4aa4a90f7ba2998aaa1ee3e45f896f0504eaf447207798a7b2024dcb78593d9dc93cc0712aab0cff4e8ee164184e8e61"
        + "a52c04eaf447287798a73a0f603eabf558f30ff9f14f67324f710c105eff4afc2cf3afcc850fd971cfe7722f913cb3cfcd40"
        + "91d373e14166fcd399ccb7cffc5d3e4ed78dffd8714fe74f21c9fc5fe5e3f45c78901d8f87f5d3f963c7ac52150018020053"
        + "000000410b39b39aa9b101f4595cbd8000000000ff03000000000000000000000000803f0a050101000b038d0a1d020fa105"
        + "ed17410b8d0a1d156c0363bc5e8e103523af9f12d0db16f729684e76a29160e7f39e808019abfc9f0a40916cb487d3ff809c"
        + "4aa4a90f7ba2998aaa1ee3e45f896f0504eaf447207798a7b2024dcb78593d9dc93cc0712aab0cff4e8ee164184e8e61a52c"
        + "04eaf447287798a73a0f603eabf558f30ff9f14f67324f710c105eff4afc2cf3afcc850fd971cfe7722f913cb3cfcd4091d3"
        + "73e14166fcd399ccb7cffc5d3e4ed78dffd8714fe74f21c9fc5fe5e3f45c78901d8f87f5d3f963c7ac521500180200530000"
        + "00410b39b39aa9b101f4595cbd8000000000ff030000cdcccc3dcdcccc3dcccc4c3f0a010101000903dd242d05f101079502"
        + "4d01291017dac51cd0e8dbbbd4f60219f5e82d084afb3760bc676e6e6fc864010042369c0029000080290000800004000802"
        + "00802040002a0000000802000100080204a00200000080202a0000000000082000000001000000000000d06fee039014190e"
        + "30c9cd034039590890e9ed0040b9bd03a024290eb0a8cd063034390bd0ad540a40b9bd0340b9bd03a0d9dd0030c9cd03e09d"
        + "640a40b9bd03b0206c014991e10093dc3c004a923b0012058a0093dc3c004a92e200a8e1500000000000ff00000001010101"
        + "0202b13d510205f040e22f810000000002000000"
    var mr3 = decode_draco_raw(_hex_to_bytes(multi_s3_3_hex))
    assert_true(mr3[0], "multi_s3_3 raw failed")
    assert_equal(mr3[1].num_faces, 157)
    assert_equal(len(mr3[1].attributes), 6)
    _assert_raw_attr3(mr3[1], 0, 100, 4.302, -1.21358, -0.00039, 1e-3, "m3_pos_c100")
    _assert_raw_attr3(mr3[1], 1, 100, 0.49988, 0.8661, 0.0, 1e-3, "m3_norm_c100")
    _assert_raw_attr2(mr3[1], 2, 100, 0.66667, 0.50049, 1e-3, "m3_uv0_c100")
    _assert_raw_attr2(mr3[1], 3, 100, 0.63333, 0.50039, 1e-3, "m3_uv1_c100")
    _assert_raw_attr2(mr3[1], 3, 470, 0.1, 0.1, 1e-3, "m3_uv1_c470")
    _assert_raw_attr4(mr3[1], 4, 0, 0.78431, 0.39216, 0.19608, 1.0, 1e-3, "m3_col_c0")
    _assert_raw_attr4(mr3[1], 4, 100, 0.66667, 0.49804, 0.50196, 1.0, 1e-3, "m3_col_c100")

    var m2_11_11_hex = String("")
        + "445241434f0202010100000061ad0105ac010a029a01100746032dffd3a7fa54f5cf9aaaeaba549f525555aafa54a9aa5255"
        + "a92a55a5aa54a92a55aa54a952aa94528ac2f7d4d71ac003408980fa07cc01730169864dfa07cc01730169864dfa07cc0173"
        + "0169864dfa07cc01730169864dff02bc5b06ff00000001000101000201000301000400000100090300000201010903000103"
        + "01030902000202010309020003020102020401040101040501000501010101000c034d030f890cdd0f390b890c5101410721"
        + "45278089d830070ee612e01f528fa7ba5c3f86afb0c50525c0665f330414a2efbc1ae423001a64100000160420be875a3e46"
        + "922e4fa1b94c0e28086c6bd6079003003000004c02aca00820d818a06901c70598ed7657d0e5b7128004cd00bc4300370830"
        + "37a07a0740cb6e02560114c308a0a81b00a236c059818605f8abf6c8da651fd09e0500f0621b005496009c1620ad01a436c0"
        + "6981c416008240373a00cc089a012c110a60241b00811f01e01601e020c0dc809203004dda44da2ef7ad765709a0a5190061"
        + "71007cb700e0b840d302a33560d406342b90c802906cbb054b02c0780d00804101788d005303ca0ce81601db20a0dc802a1d"
        + "80ec220018005e008803005e43978075bbdc05001dd16490063108800c02000000009c320864f082000000063508800b0200"
        + "1ac4a00601800b6a1000000000ff070000000080bfdafe0bc0000080c09a99f9400b0603010106ff078512ad051902983501"
        + "8101cd01190203cd01cd0135010735010b3501073501079898ffffffffffffffffffffffffffffff0b350135010335010335"
        + "0103989837989898810181013501650203983501c504726fa1f471f471f471f4710c39a2eb10c56cfb81a2faf6e814b94331"
        + "cc8e4a6116d2334bd0fd3561d2965ceb402cb3af71a2d00fbeeadc2059d26d68adca1656bbf22b3e9cfedfff2ccf63228aa1"
        + "1d7d4b2581ed4066aed49b715ed588439b3013e2b5de83d01cc7b1131a6edc53d88e607283ff030000ff010000e3091b1412"
        + "0f979fa289840a050101000c039506fd0565029807983501511d9506c50a22cfeb8b536da9166a746c63105b5a463659fb91"
        + "b3f4d37c4db1e429e96772c276108419e4ccfe0fe07fe63f953ad2b88ac0d0f0f0084660059e9921e9581255329e0ffa99a9"
        + "8fe2ae440784d102f130cac32318821578bed09a1936c95173bf6a3b3276fd57ea08e0ea58003a480cdc6f00f71bc63d0716"
        + "b43e8cf2f0088660059f2fb49ed09bd9feebf1d350ff6cd4403d86e6e8d8f55fe9238daa00eafe01cdfccf99fff3ffff98f9"
        + "3fb0fb6bc5ac0fa43c3882215881670cad08448dfeaae94f1b27c3a8138c052d0fa33c3c822158c127b952c90cb015b33e88"
        + "aac80b2031671a9c19c030abc6a4808f21830c335b000000300a8025ae5600b4d5ee3b8900000000ff070000000000000000"
        + "00000000803f0b050101000c039506fd0565029807983501511d9506c50a22cfeb8b536da9166a746c63105b5a463659fb91"
        + "b3f4d37c4db1e429e96772c276108419e4ccfe0fe07fe63f953ad2b88ac0d0f0f0084660059e9921e9581255329e0ffa99a9"
        + "8fe2ae440784d102f130cac32318821578bed09a1936c95173bf6a3b3276fd57ea08e0ea58003a480cdc6f00f71bc63d0716"
        + "b43e8cf2f0088660059f2fb49ed09bd9feebf1d350ff6cd4403d86e6e8d8f55fe9238daa00eafe01cdfccf99fff3ffff98f9"
        + "3fb0fb6bc5ac0fa43c3882215881670cad08448dfeaae94f1b27c3a8138c052d0fa33c3c822158c127b952c90cb015b33e88"
        + "aac80b2031671a9c19c030abc6a4808f21830c335b000000300a8025ae5600b4d5ee3b8900000000ff070000cdcccc3dcdcc"
        + "cc3dcccc4c3f0b01010101058002fd36f101e403740b285335014b980b280f4c59010728281328734c1f280328c328974ca3"
        + "4c2f283d1e8848589128b4077d01dd9d82ff7a45e330fbe681d3ffba7145636c38385d2489f0e64b3aa612495eedb2afe328"
        + "e5553e8f33b6a515c33aaad1c30f8400000000ff000000010101010202053efd0105c208e9ff810000000002000000"
    var m2 = decode_draco_raw(_hex_to_bytes(m2_11_11_hex))
    assert_true(m2[0], "m2_11_11 raw failed")
    assert_equal(m2[1].num_faces, 173)
    _assert_raw_attr2(m2[1], 3, 72, 0.660039, 0.300098, 1e-3, "m2_uv1_c72")
    _assert_raw_attr2(m2[1], 3, 147, 0.579922, 0.500195, 1e-3, "m2_uv1_c147")
    _assert_raw_attr4(m2[1], 4, 147, 0.6, 0.498039, 0.392157, 1.0, 1e-3, "m2_col_c147")
    _assert_raw_attr4(m2[1], 4, 518, 0.0, 0.0, 0.392157, 1.0, 1e-3, "m2_col_c518")

    # 4. Large ULEB128 metadata entry (>255 bytes, flags & 0x8000)
    var meta_large_s5_5_hex = String("")
        + "445241434f0202010100800001096c6f6e675f626c6f62ac0258585858585858585858585858585858585858585858585858"
        + "5858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858"
        + "5858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858"
        + "5858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858"
        + "5858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858"
        + "5858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858"
        + "585858585858585858585858585858585858585858585858580000080c020b0000035f4b1501011055048aaca4468e0402d6"
        + "e06703ff000000010001010001000903000002010109030001030103090200020201010100030301200120030050438e0814"
        + "0a0800000000ff070000000080bf000080bf000080bf000000400b000301000b0301301b5505ad0a0625103a4a4d80ff0100"
        + "ff0108fc0720e0ff7f00000002ff0100ff030000ff0100000a010101000303012c0114040054da92a6288ae1cc0000000000"
        + "ff03000000000000000000000000803f0a"
    var ml = decode_draco_mesh(_hex_to_bytes(meta_large_s5_5_hex))
    assert_true(ml[0], "meta_large_s5_5 decode failed")
    assert_equal(ml[1].triangle_count(), 12)
    assert_true(abs(ml[1].normals[0]) < 1e-3 and abs(ml[1].normals[1] - 1.0) < 1e-3 and abs(ml[1].normals[2]) < 1e-3, "meta_large_s5_5 normal")


def test_iter4_traversal_metadata_uv_and_normal_regressions() raises:
    # 1. Open-manifold boundary strips & cylinders (TraverseFromCorner(3 * fid0))
    var cyl_sp0_hex = String("")
        + "445241434f020201010000000c0c020c01010b0b0105efbaaeeb02ff0111ff02cc40ff02cc4003ff00010000000100000100"
        + "09030000020101090300010301030902000202010101000c03ad1a55051bad0a551505042f3fec8a01607700c0ffad3b00e8"
        + "1f0000000076030000140000e0ff88000000000000ff070000000080bfd7b35dbf000080bf000000400b0603010105cd0703"
        + "fd1fd3ad0a67ad0affffffffffffffffffffffffffe3ad0a08b1c3af1b9800b481ff030000ff0100000102c0400a05010100"
        + "0d03550555051fad0aad2a0592a429418022ab0200230200aa0280210611ab0200220e91aa0200220e91550160d520020a00"
        + "00001a037e8b8100000000ff0f000000000000000000000000803f0c"
    var r_cyl_sp0 = decode_draco_mesh(_hex_to_bytes(cyl_sp0_hex))
    assert_true(r_cyl_sp0[0], "cyl_sp0 decode failed")
    assert_equal(r_cyl_sp0[1].triangle_count(), 12)
    _assert_mesh_corner(r_cyl_sp0[1], 0, Float32(0.499756), Float32(-0.866025), Float32(1), Float32(0.499877), Float32(-0.866097), Float32(0), Float32(0.833456), Float32(1), Float32(1e-3), "cyl_sp0_c0")
    _assert_mesh_corner(r_cyl_sp0[1], 18, Float32(-0.499756), Float32(0.866266), Float32(1), Float32(-0.499877), Float32(0.866097), Float32(0), Float32(0.333333), Float32(1), Float32(1e-3), "cyl_sp0_c18")
    _assert_mesh_corner(r_cyl_sp0[1], 35, Float32(0.499756), Float32(-0.866025), Float32(-1), Float32(0.499877), Float32(-0.866097), Float32(0), Float32(0.833456), Float32(0), Float32(1e-3), "cyl_sp0_c35")

    var cyl_sp5_hex = String("")
        + "445241434f020201010000000c0c020c01010b0b0105efbaaeeb02ff0111ff02cc40ff02cc4003ff00000000000100000100"
        + "09030000020101090300010301030902000202010101000c03ad1a55051bad0a551505042f3fec8a01607700c0ffad3b00e8"
        + "1f0000000076030000140000e0ff88000000000000ff070000000080bfd7b35dbf000080bf000000400b000301000b030120"
        + "1b011001100500b05cca80ffffb32b00104d34440140140044130dff030000ff0100000a010101000d03592501101f550555"
        + "05050aa859348162550340aa0200420800000000ff0f000000000000000000000000803f0c"
    var r_cyl_sp5 = decode_draco_mesh(_hex_to_bytes(cyl_sp5_hex))
    assert_true(r_cyl_sp5[0], "cyl_sp5 decode failed")
    assert_equal(r_cyl_sp5[1].triangle_count(), 12)
    _assert_mesh_corner(r_cyl_sp5[1], 0, Float32(0.499756), Float32(-0.866025), Float32(1), Float32(0.499877), Float32(-0.866097), Float32(0), Float32(0.833456), Float32(1), Float32(1e-3), "cyl_sp5_c0")
    _assert_mesh_corner(r_cyl_sp5[1], 18, Float32(-0.499756), Float32(0.866266), Float32(1), Float32(-0.499877), Float32(0.866097), Float32(0), Float32(0.333333), Float32(1), Float32(1e-3), "cyl_sp5_c18")
    _assert_mesh_corner(r_cyl_sp5[1], 35, Float32(0.499756), Float32(-0.866025), Float32(-1), Float32(0.499877), Float32(-0.866097), Float32(0), Float32(0.833456), Float32(0), Float32(1e-3), "cyl_sp5_c35")

    var cyl_uvseam_s0_hex = String("")
        + "445241434f020201010000000e0c020c0000055fd7755d07ff0111ff02bb40ff02bb4003ff00010000000100000100090300"
        + "00020101090300010301030902000202010101000c036d1b1f2509711b05e86db2cf8401603700feb7ee000090dd0040ff00"
        + "000000b01b0000a0000000ff470400006837000000000000ff070000000080bfd7b35dbf000080bf000000400b0603010105"
        + "cd07030120d32509679504ff9f2509ffffffffffffffffffffffff3f250909d01e59a36ba8b5bda7ff030000ff0100000102"
        + "e0400a050101000d03250923dd1601200525b446d2834d3500003022220e11aa0280210611ab0200220e91aa0200220e9155"
        + "0160d520028021020c0000000102c04000000000ff0f000000000000000000000000803f0c"
    var r_cyl_uvseam_s0 = decode_draco_mesh(_hex_to_bytes(cyl_uvseam_s0_hex))
    assert_true(r_cyl_uvseam_s0[0], "cyl_uvseam_s0 decode failed")
    assert_equal(r_cyl_uvseam_s0[1].triangle_count(), 12)
    _assert_mesh_corner(r_cyl_uvseam_s0[1], 0, Float32(1), Float32(-0.000368), Float32(1), Float32(1), Float32(0), Float32(0), Float32(1), Float32(1), Float32(1e-3), "cyl_uvseam_s0_c0")
    _assert_mesh_corner(r_cyl_uvseam_s0[1], 18, Float32(-1), Float32(-0.000368), Float32(1), Float32(-1), Float32(0), Float32(0), Float32(0.500122), Float32(1), Float32(1e-3), "cyl_uvseam_s0_c18")
    _assert_mesh_corner(r_cyl_uvseam_s0[1], 35, Float32(1), Float32(-0.000368), Float32(1), Float32(1), Float32(0), Float32(0), Float32(0), Float32(1), Float32(1e-3), "cyl_uvseam_s0_c35")

    var strip_s0_hex = String("")
        + "445241434f0202010100000008060206010003ffba00ff0111ff025540ff02554003ff000100000001000001000903000002"
        + "0101090300010301030902000202010101000c0301181f010801200400945382a02a55113155001c22539daa66a80a80cc20"
        + "0000560500000000ff070000000000000000000000000000000040400b060301000b2701400100d103303c00d103903800c3"
        + "03903800ef03603b00ff030000ff010000ff0288400a050101000d03011027013003005098a86a000000b096aa0200005b2b"
        + "ae5eabaa0000040000004003c0868000000000ff0f000000000000000000000000803f0c"
    var r_strip_s0 = decode_draco_mesh(_hex_to_bytes(strip_s0_hex))
    assert_true(r_strip_s0[0], "strip_s0 decode failed")
    assert_equal(r_strip_s0[1].triangle_count(), 6)
    _assert_mesh_corner(r_strip_s0[1], 0, Float32(0), Float32(0.999511), Float32(0), Float32(0), Float32(0), Float32(1), Float32(0), Float32(1), Float32(1e-3), "strip_s0_c0")
    _assert_mesh_corner(r_strip_s0[1], 9, Float32(2.000489), Float32(0), Float32(0.30044), Float32(0), Float32(0), Float32(1), Float32(0.666667), Float32(0), Float32(1e-3), "strip_s0_c9")
    _assert_mesh_corner(r_strip_s0[1], 17, Float32(0.999511), Float32(0), Float32(0.099658), Float32(0), Float32(0), Float32(1), Float32(0.333333), Float32(0), Float32(1e-3), "strip_s0_c17")

    var strip_s7_hex = String("")
        + "445241434f0202010100000008060006010003ffba00ff011101ff0000030009030000010903000103090200020203020101"
        + "01000c0301181f010801200400945382a02a55113155001c22539daa66a80a80cc200000560500000000ff07000000030100"
        + "0a0301381b010803008e8400fe0300ff030000ff010000010101000d0301202701200300d840a86a00a42a0094aa02a0aa00"
        + "0000000000ff0f0000000000000000000000000000000040400b0a00000000000000000000803f0c"
    var r_strip_s7 = decode_draco_mesh(_hex_to_bytes(strip_s7_hex))
    assert_true(r_strip_s7[0], "strip_s7 decode failed")
    assert_equal(r_strip_s7[1].triangle_count(), 6)
    _assert_mesh_corner(r_strip_s7[1], 0, Float32(0), Float32(0.999511), Float32(0), Float32(0), Float32(0), Float32(1), Float32(0), Float32(1), Float32(1e-3), "strip_s7_c0")
    _assert_mesh_corner(r_strip_s7[1], 9, Float32(2.000489), Float32(0), Float32(0.30044), Float32(0), Float32(0), Float32(1), Float32(0.666667), Float32(0), Float32(1e-3), "strip_s7_c9")
    _assert_mesh_corner(r_strip_s7[1], 17, Float32(0.999511), Float32(0), Float32(0.099658), Float32(0), Float32(0), Float32(1), Float32(0.333333), Float32(0), Float32(1e-3), "strip_s7_c17")

    var multi_sp0_hex = String("")
        + "445241434f02020101000000252c022c05012b0b010fefbaaeebf2b54f3dd5a7aa557daa00ff0122ff02ba43ff02ba4303ff"
        + "000100000001000001000903000002010109030001030103090200020201010101078010c12794c33105e502ff2709042901"
        + "fff7942901ffcf94ffff232901072901fffffffb94ffc729012901ffff1394ffffdb94ffffffffffffffffffffffffff27bd"
        + "01226a0df612f973f235be06b5abb59426e532c26fec97c6bc6c3e175ef7fc15e632fb4900000000ff07000000000000d7b3"
        + "5dbf000080bf000080400b060301000b03bd010fa908ed061d0c7503211f0c60892d50fdb82d7f3924838401a934c07c0077"
        + "7007cc07200d04a401301fdcc11d00f310583d7bf669b48c3decee877d0be583477391730514b48c83d571584dd555e41c0b"
        + "0f8e13824eb0f3d0f3ec960f4e5cf24c46fe41f43b00ff030000ff010000ad065f262f2d34610a050101000d033105bd010b"
        + "bd01a908d90d1d0c03750349110fe073e0b4356849791d34268b259180a2ab0200240280aa0280210e91a9020021fe10a902"
        + "8020fe90550160d521aacaff03a0ffa9a946007401c00ee05df2160032003800af590500d778006fa93700576276000acd00"
        + "68d35403802e80362100000017044df89e8500000000ff0f000000000000000000000000803f0c"
    var r_multi_sp0 = decode_draco_mesh(_hex_to_bytes(multi_sp0_hex))
    assert_true(r_multi_sp0[0], "multi_sp0 decode failed")
    assert_equal(r_multi_sp0[1].triangle_count(), 44)
    _assert_mesh_corner(r_multi_sp0[1], 0, Float32(3.499756), Float32(-0.866025), Float32(1.000977), Float32(0.499877), Float32(-0.866097), Float32(0), Float32(0.833456), Float32(1), Float32(1e-3), "multi_sp0_c0")
    _assert_mesh_corner(r_multi_sp0[1], 66, Float32(0), Float32(0.249754), Float32(0.000489), Float32(0), Float32(0), Float32(1), Float32(0), Float32(0.250061), Float32(1e-3), "multi_sp0_c66")
    _assert_mesh_corner(r_multi_sp0[1], 131, Float32(0.250122), Float32(-0.000368), Float32(0.000489), Float32(0), Float32(0), Float32(1), Float32(0.250061), Float32(0), Float32(1e-3), "multi_sp0_c131")

    var multi_sp5_hex = String("")
        + "445241434f02020101000000252c022c05012b0b010fefbaaeebf2b54f3dd5a7aa557daa00ff0122ff02ba43ff02ba4303ff"
        + "000000000001000001000903000002010109030001030103090200020201010101048010c52794c331057503ff2775032901"
        + "fff7942901ffcf94ffff232901072901fffffffb94ffc729012901ffff1394ffffdb94ffffffffffffffffffffffffff27bd"
        + "0122d79cce5d27a83fa2a4134be0df2d79f62bbb8fdc14d9dfed348883c33cedd9fef65900000000ff07000000000000d7b3"
        + "5dbf000080bf000080400b0003010103c506d92dffff075504ff839902ff779902ffffe7bd01dcffffe7dcff77bd01a37503"
        + "127454731f0695851b715053f52d4decdc4d81ff030000ff0100000a010101000d038529d90d1f7503310509870ccadb1ad6"
        + "bf268462550340aa02004208aaf2ff00e87fff0700060a200021800800000000ff0f000000000000000000000000803f0c"
    var r_multi_sp5 = decode_draco_mesh(_hex_to_bytes(multi_sp5_hex))
    assert_true(r_multi_sp5[0], "multi_sp5 decode failed")
    assert_equal(r_multi_sp5[1].triangle_count(), 44)
    _assert_mesh_corner(r_multi_sp5[1], 0, Float32(3.499756), Float32(-0.866025), Float32(1.000977), Float32(0.499877), Float32(-0.866097), Float32(0), Float32(0.833456), Float32(1), Float32(1e-3), "multi_sp5_c0")
    _assert_mesh_corner(r_multi_sp5[1], 66, Float32(0), Float32(0.249754), Float32(0.000489), Float32(0), Float32(0), Float32(1), Float32(0), Float32(0.250061), Float32(1e-3), "multi_sp5_c66")
    _assert_mesh_corner(r_multi_sp5[1], 131, Float32(0.250122), Float32(-0.000368), Float32(0.000489), Float32(0), Float32(0), Float32(1), Float32(0.250061), Float32(0), Float32(1e-3), "multi_sp5_c131")

    # 2. Closed-manifold PREDICTION_DEGREE & nz == -0.0 equator flip
    var oct_s0_hex = String("")
        + "445241434f02020101000000060802070000026f15010110ff02cc40ff02cc4003ff00010000000100000100090300000201"
        + "01090300010301030902000202010101000c2b01400100ffff3f0000f0ffffffffff00f8ffff01f07f00f41f00fdff3f0000"
        + "0000ff070000000080bf000080bf000080bf000000400b06030101030101400100ff030000ff010000ff0266400a05010100"
        + "0d2b012001200300f88fffffff00f0ff230280d7bdae89fcff7f140104000000800300f58000000000ff0f00000000000000"
        + "0000000000803f0c"
    var r_oct_s0 = decode_draco_mesh(_hex_to_bytes(oct_s0_hex))
    assert_true(r_oct_s0[0], "oct_s0 decode failed")
    assert_equal(r_oct_s0[1].triangle_count(), 8)
    _assert_mesh_corner(r_oct_s0[1], 0, Float32(-1), Float32(0.000489), Float32(0.000489), Float32(-1), Float32(0), Float32(0), Float32(0), Float32(0.500122), Float32(1e-3), "oct_s0_c0")
    _assert_mesh_corner(r_oct_s0[1], 12, Float32(0.000489), Float32(1), Float32(0.000489), Float32(0), Float32(1), Float32(0), Float32(0.500122), Float32(1), Float32(1e-3), "oct_s0_c12")
    _assert_mesh_corner(r_oct_s0[1], 23, Float32(1), Float32(0.000489), Float32(0.000489), Float32(1), Float32(0), Float32(0), Float32(1), Float32(0.500122), Float32(1e-3), "oct_s0_c23")

    var equator_q8_s0_hex = String("")
        + "445241434f02020101000000274a0249000013dfb66ddbb66ddbb66ddbb66d6b010000005401010110ff02f948ff02f94803"
        + "ff0001000000010000010009030000020101090300010301030902000202010101000c2b014001007da0eaff13afaaff8b3f"
        + "2bff37fd53feaf7fad00c0f800e8bfe9a1f27fa95baaffc856deff150ccefe8394baff9720a7fb4f2e9aff5f3496ef3f1584"
        + "ffff7ec8beff4562fbffffe6eefe77d2c7ffdfac57fbff662cfe7fe232ebffe0e9f3ffdea3a2ffbd4fc5ff075f9ffe4f7c66"
        + "ff7f7316fbbfd9affebf933feeffdfdefdff22b5bdfffd98fdffa930fcfe8be6f2ff2757cdfb2fc14eff1fa4d3edbf82c7f9"
        + "7f00000000ff070000e8137fbff3c47fbf000080bf000000400b0603010104ff010d128d1dffffffef69101169ffa7d5741f"
        + "12f42fbecfb2cba67fb8beff0000007f000000ff02b94208050101000d237139a50103ed040571f5d18f8dbbf1ff43feffdd"
        + "a8a3fbdac9e6295f979c1c72efc8af1f8b7e6cf971e2c67b19bb650c76f154c54613e744bc12b1c7c4110f132c8470504542"
        + "2309c114d433d052405801950524d70f603e8df968de735a0f6d3ec4f1384fb734022500000015042beddd8700000000ff0f"
        + "000000000000000000000000803f0c"
    var r_equator_q8_s0 = decode_draco_mesh(_hex_to_bytes(equator_q8_s0_hex))
    assert_true(r_equator_q8_s0[0], "equator_q8_s0 decode failed")
    assert_equal(r_equator_q8_s0[1].triangle_count(), 74)
    _assert_mesh_corner(r_equator_q8_s0[1], 0, Float32(0.986016), Float32(-0.168615), Float32(0.000489), Float32(0.984875), Float32(-0.173265), Float32(0), Float32(0.972894), Float32(0.500122), Float32(1e-3), "equator_q8_s0_c0")
    _assert_mesh_corner(r_equator_q8_s0[1], 111, Float32(0.660662), Float32(0.750779), Float32(0.000489), Float32(0.655353), Float32(0.755322), Float32(0), Float32(0.135043), Float32(0.500122), Float32(1e-3), "equator_q8_s0_c111")
    _assert_mesh_corner(r_equator_q8_s0[1], 221, Float32(0.000183), Float32(0.000413), Float32(1), Float32(0), Float32(0), Float32(1), Float32(0.500122), Float32(1), Float32(1e-3), "equator_q8_s0_c221")

    var equator_flip_q8_s3_hex = String("")
        + "445241434f02020101000000274a0249000013dfb66ddbb66ddbb66ddbb66d6b010000005401010110ff02f948ff02f94803"
        + "ff0000000000010000010009030000020101090300010301030902000202010101000c2b014001000dd9e0fff35d3eff2b5e"
        + "55fd97baa5fa6f7aa8f4dff800e8bfe99fd27fa95faaffc83e5eff153ccefe8374bafd9760a7fb4fae9af75f3497ef3f1586"
        + "dfff7eccbeff456a7bfffff6eefe77f2c7fddfec57fbffe62cf67fe233ebffe0ebd3ffdea7a2ffbd4745ff074f9ffe4f5c66"
        + "fd7f3316fbbf59aff6bf933eeeffdfdcddff22b1bdfffd907dffa920fcfe8bc6f2fd2717cdfb2f414ef71fa4d4edbffeff1f"
        + "0000000000ff070000e8137fbff3c47fbf000080bf000000400b0603010102ff010d128d1dffffffef6910117fc06303a2aa"
        + "39eed3b39c2c5bf3591eb4ff0000007f0000000d04c873978008050101000d237139a50103ed04057171145f8e98f2ff68fd"
        + "fff6747ba30e007eb9cdb17cadf232c9bc26c7923c2ab2a5c8891eef71ecc63198c653181b599c43f10ac51e1447483ce050"
        + "8242160c8d301483908f414b0665115446d01c4081fe34faa3a9cfa93eb4f808f3333202250000000e04fad5868000000000"
        + "ff0f000000000000000000000000803f0c"
    var r_equator_flip_q8_s3 = decode_draco_mesh(_hex_to_bytes(equator_flip_q8_s3_hex))
    assert_true(r_equator_flip_q8_s3[0], "equator_flip_q8_s3 decode failed")
    assert_equal(r_equator_flip_q8_s3[1].triangle_count(), 74)
    _assert_mesh_corner(r_equator_flip_q8_s3[1], 0, Float32(0.943026), Float32(0.333583), Float32(0.000489), Float32(-0.943545), Float32(-0.331244), Float32(0), Float32(0.053968), Float32(0.500122), Float32(1e-3), "equator_flip_q8_s3_c0")
    _assert_mesh_corner(r_equator_flip_q8_s3[1], 111, Float32(0.777906), Float32(-0.627824), Float32(0.000489), Float32(-0.775436), Float32(0.631426), Float32(0), Float32(0.891819), Float32(0.500122), Float32(1e-3), "equator_flip_q8_s3_c111")
    _assert_mesh_corner(r_equator_flip_q8_s3[1], 221, Float32(0.000183), Float32(0.000413), Float32(-1), Float32(0), Float32(0), Float32(-1), Float32(0.500122), Float32(1), Float32(1e-3), "equator_flip_q8_s3_c221")

    # 3. Half-inverted cube (S-symbol + du==0&&dv==0 + nz==-0.0)
    var m2_14_12_invcube_s0_hex = String("")
        + "445241434f02020101000000100c020c020005dffafc5d03ff0122ff02aa40ff02aa4003ff00010000000100000100090300"
        + "000201010903000103010309020002020101010104035529ad0a010c0a1d7e3891cfe489ec899200000000ff070000000080"
        + "bf000080bf000080bf000000400b060301000b03010413010403010801300500f6b5c481000710c00104e07fa00a80ea0003"
        + "003000ff040800e07f0057a5fa3f01feffb7fad4ff0600ff030000ff0100004004804af2810a050101000d030120010c2301"
        + "1405007a3a63b10800fddfffffdfff03000240ffabe0f0ff0000080000006003c02b8c00000000ff0f000000000000000000"
        + "000000803f0c"
    var r_m2_14_12_invcube_s0 = decode_draco_mesh(_hex_to_bytes(m2_14_12_invcube_s0_hex))
    assert_true(r_m2_14_12_invcube_s0[0], "m2_14_12_invcube_s0 decode failed")
    assert_equal(r_m2_14_12_invcube_s0[1].triangle_count(), 12)
    _assert_mesh_corner(r_m2_14_12_invcube_s0[1], 0, Float32(-1), Float32(-1), Float32(1), Float32(-0.707104), Float32(-0.707104), Float32(0.002773), Float32(0), Float32(0), Float32(1e-3), "m2_14_12_invcube_s0_c0")
    _assert_mesh_corner(r_m2_14_12_invcube_s0[1], 18, Float32(-1), Float32(1), Float32(-1), Float32(0.708489), Float32(-0.705722), Float32(0), Float32(0), Float32(1), Float32(1e-3), "m2_14_12_invcube_s0_c18")
    _assert_mesh_corner(r_m2_14_12_invcube_s0[1], 35, Float32(1), Float32(-1), Float32(-1), Float32(-0.705722), Float32(0.708489), Float32(0), Float32(1), Float32(0), Float32(1e-3), "m2_14_12_invcube_s0_c35")

    var m2_14_12_welded_s0_hex = String("")
        + "445241434f02020101000000080c020b0000036fad14010110ff023541ff02354103ff000100000001000001000903000002"
        + "0101090300010301030902000202010101000303012001200300f0409c0022420100000000ff070000000080bf000080bf00"
        + "0080bf000000400b060301000b270140010001fd6db633cc9fc10cf37e071288ffaaafb28aeaff030000ff01000001028040"
        + "0a050101000d030128010823011004006a09810c0800fd0f00fc3f050000009a03b2be8100000000ff0f0000000000000000"
        + "00000000803f0c"
    var r_m2_14_12_welded_s0 = decode_draco_mesh(_hex_to_bytes(m2_14_12_welded_s0_hex))
    assert_true(r_m2_14_12_welded_s0[0], "m2_14_12_welded_s0 decode failed")
    assert_equal(r_m2_14_12_welded_s0[1].triangle_count(), 12)
    _assert_mesh_corner(r_m2_14_12_welded_s0[1], 0, Float32(-1), Float32(1), Float32(1), Float32(0.708489), Float32(-0.705722), Float32(0), Float32(0), Float32(1), Float32(1e-3), "m2_14_12_welded_s0_c0")
    _assert_mesh_corner(r_m2_14_12_welded_s0[1], 18, Float32(-1), Float32(1), Float32(-1), Float32(0.708489), Float32(-0.705722), Float32(0), Float32(0), Float32(1), Float32(1e-3), "m2_14_12_welded_s0_c18")
    _assert_mesh_corner(r_m2_14_12_welded_s0[1], 35, Float32(-1), Float32(-1), Float32(-1), Float32(0.708489), Float32(0.705722), Float32(0), Float32(0), Float32(0), Float32(1e-3), "m2_14_12_welded_s0_c35")

    var m2_14_12_welded_s3_hex = String("")
        + "445241434f02020101000000080c020b0000036fad14010110ff023541ff02354103ff000000000001000001000903000002"
        + "0101090300010301030902000202010101010203552d0108ad0a068c35750a338300000000ff070000000080bf000080bf00"
        + "0080bf000000400b060301000b270140010001fd6db633cc9fc10cf37e071288ffaaafb28aeaff030000ff01000001028040"
        + "0a050101000d030128010823011004006a09810c0800fd0f00fc3f050000009a03b2be8100000000ff0f0000000000000000"
        + "00000000803f0c"
    var r_m2_14_12_welded_s3 = decode_draco_mesh(_hex_to_bytes(m2_14_12_welded_s3_hex))
    assert_true(r_m2_14_12_welded_s3[0], "m2_14_12_welded_s3 decode failed")
    assert_equal(r_m2_14_12_welded_s3[1].triangle_count(), 12)
    _assert_mesh_corner(r_m2_14_12_welded_s3[1], 0, Float32(-1), Float32(1), Float32(1), Float32(0.708489), Float32(-0.705722), Float32(0), Float32(0), Float32(1), Float32(1e-3), "m2_14_12_welded_s3_c0")
    _assert_mesh_corner(r_m2_14_12_welded_s3[1], 18, Float32(-1), Float32(1), Float32(-1), Float32(0.708489), Float32(-0.705722), Float32(0), Float32(0), Float32(1), Float32(1e-3), "m2_14_12_welded_s3_c18")
    _assert_mesh_corner(r_m2_14_12_welded_s3[1], 35, Float32(-1), Float32(-1), Float32(-1), Float32(0.708489), Float32(0.705722), Float32(0), Float32(0), Float32(0), Float32(1e-3), "m2_14_12_welded_s3_c35")

    # 4. Multi-handle / genus-2+ / topology splits (n_top > 0)
    var genus2_clean_s0_hex = String("")
        + "445241434f0202010100000060c40102c3010d045b09162c2a14031a0f32dfdad653ad3ea5d5375aea4ffbe8a2545549a594"
        + "bea9a7b45094aa2a2ddaada9a7942e4a55a956b54a158a52a55429a51405010110ff02a463ff02a46303ff00010000000100"
        + "000100090300000201010903000103010309020002020401010105b506ad3801029101ffffffffffffffffffffffffb70102"
        + "1d0138701ee3047527d841e942b00bc6f7b91d8f82a7fd98f489889000e6fea09e3a4e17d3049293288a66b70db616f863fa"
        + "ddc4a9d654f10d8f1eb3066a792c1b4c8024c0068091898d508200000000ff0700000000000000000000000000000000a040"
        + "0b0603010106ff07ad22010a2fad0227ad021f5501c7acacffffffffffffffffffffffffffd7550117550155010755015355"
        + "013bad043cebfbed33e45eb1de5daa687ac441855625bae770d05c4f8c857bd0ee48781d5d245dbfa841cde966761ac30ff4"
        + "60476c31f378aebb0899f254153181ff030000ff010000ff0287470a0501010107b015b11c54ffffffffffffffff77ac03ad"
        + "020355010b5501ffffffff1755010355070101ac540354ffffffff1b01010354075501ac01011754ffffffff07ac03ad0101"
        + "01ac075454ffffffff23ac0b0103ffffffffffffffffffffffffffffffffebac1bad0155020f545335eaa5bb1af721d06360"
        + "7eb11c6f3d7c216a2b73f3cbafc390e6742bf5142dd15a0d66be4b6cf9091ad0e669b0ba7d37341bfb8e69274ec5152a4fa1"
        + "4f2534b5aa62d28674689eb624de023488d54bb72f8784520000004b0b5f1eb1c55c433127dc198a00000000ff0f00000000"
        + "0000000000000000803f0c"
    var r_genus2_clean_s0 = decode_draco_mesh(_hex_to_bytes(genus2_clean_s0_hex))
    assert_true(r_genus2_clean_s0[0], "genus2_clean_s0 decode failed")
    assert_equal(r_genus2_clean_s0[1].triangle_count(), 196)
    _assert_mesh_corner(r_genus2_clean_s0[1], 0, Float32(5), Float32(0.999023), Float32(2.000489), Float32(1), Float32(0), Float32(0), Float32(1), Float32(0.333333), Float32(1e-3), "genus2_clean_s0_c0")
    _assert_mesh_corner(r_genus2_clean_s0[1], 294, Float32(4.000977), Float32(0), Float32(2.999512), Float32(0), Float32(-0.705722), Float32(0.708489), Float32(0.8), Float32(0), Float32(1e-3), "genus2_clean_s0_c294")
    _assert_mesh_corner(r_genus2_clean_s0[1], 587, Float32(0), Float32(0), Float32(0), Float32(-0.576218), Float32(-0.576218), Float32(-0.579608), Float32(0), Float32(0), Float32(1e-3), "genus2_clean_s0_c587")

    var genus2_seam_s0_hex = String("")
        + "445241434f0202010100000060c40102c3010d045b09162c2a14031a0f32dfdad653ad3ea5d5375aea4ffbe8a2545549a594"
        + "bea9a7b45094aa2a2ddaada9a7942e4a55a956b54a158a52a55429a51405010110b7221120385aa5131f71d41bfb794ee489"
        + "bb3083c495c08f7353f03ad82e7a9471bfb88355243d036d98a95cabc1989634a61cb63d8ae75a485f0d08792d8cc58c62fe"
        + "1a17bbaeb3998403ff00010001000101000100090300000201010903000103010309020002020401010105b506ad38010291"
        + "01ffffffffffffffffffffffffb701021d0138701ee3047527d841e942b00bc6f7b91d8f82a7fd98f489889000e6fea09e3a"
        + "4e17d3049293288a66b70db616f863faddc4a9d654f10d8f1eb3066a792c1b4c8024c0068091898d508200000000ff070000"
        + "0000000000000000000000000000a0400b06030101030101400100ff030000ff010000ff0279520a050101010515e121ed07"
        + "0d0e27ad03071504140754bb01ce1c216838bb42e1c75d63b9b340767d79270e350f52b6ea4af2e9ca8498bd7e09602a7a79"
        + "c2bbdf77c1f9f98f6d663ba03405feab278ac0c3f95707cea6becb17f4f49f4449ce4106aa626279588ba48e47cdcf496a1f"
        + "50db0921ba97a5f908cd7b05e2942894ac340f52b6ea17545652f8203481f6af223f502cd539e91952f3911b77860aa6bac4"
        + "93159a362c67c7f3e4f93361d38acaf9f33c6bdedd7e44c4c5f9f7a1b4a1e85156261e49169a815af9ec5f543cba2e8db680"
        + "c40000000103c2ff5100000000ff0f000000000000000000000000803f0c"
    var r_genus2_seam_s0 = decode_draco_mesh(_hex_to_bytes(genus2_seam_s0_hex))
    assert_true(r_genus2_seam_s0[0], "genus2_seam_s0 decode failed")
    assert_equal(r_genus2_seam_s0[1].triangle_count(), 196)
    _assert_mesh_corner(r_genus2_seam_s0[1], 0, Float32(5), Float32(0.999023), Float32(2.000489), Float32(1), Float32(0), Float32(0), Float32(0), Float32(1), Float32(1e-3), "genus2_seam_s0_c0")
    _assert_mesh_corner(r_genus2_seam_s0[1], 294, Float32(4.000977), Float32(0), Float32(2.999512), Float32(0), Float32(0), Float32(1), Float32(1), Float32(0), Float32(1e-3), "genus2_seam_s0_c294")
    _assert_mesh_corner(r_genus2_seam_s0[1], 587, Float32(0), Float32(0), Float32(0), Float32(-1), Float32(0), Float32(0), Float32(0), Float32(0), Float32(1e-3), "genus2_seam_s0_c587")

    var genus2_seam_s7_hex = String("")
        + "445241434f020201010000008803c40100c40100004adff77ddff77ddff77ddff77ddff77ddff77ddff77ddff77ddff77ddf"
        + "f77ddff77ddff77ddff77ddff77ddff77ddff77ddff77ddff77ddff77ddff77ddff77ddff77ddff77ddff77ddf07ff02b747"
        + "01ff0000030009030000010903000103090200020203020101010102e90c9925ffffffffffffffffffffffffbfbd07d90741"
        + "048504ffffffffffffffffffffffffbf250170601c9e02a415fb194356f58daae8da83e26a726b61f20c5e900415197c715f"
        + "75688306fcea608baea07bee147efbe0a7b1a8ae554845f67dd0b16ba7cbc34196ffcb7f62bab02611c23e012f0464bfd024"
        + "8db54dc1863430ca66706650c8df49c7745ea9971fa65628b5de845419e443bbe7340cac1ae856d18a53455cf7ee3d5062bf"
        + "7aec7feadcb2e09c2b4280124bd9367013ca1eb98b9ded1edcd5a64d8e3b80104146817d38b269d5f42168bd38f482f89bc7"
        + "7d7e6201c516e0502a492bd543dc5ab7c434f3e6d7a8cc03c5b9b3e7c01c7bb6b321fcd22af8bbd440e625d993694a1a2b07"
        + "527d10658e012481e5f9a4b98b9dbb471941d1a451870d4f5ea1ccdb155abb94f5dbf278355e4fdc188435db0a1a0eee409d"
        + "4abcdb0e9ce4dc6a5d00000000ff0700000003010101ff071534fffffffffffffff799078902fffffffffffffff3cd015eb4"
        + "5e6338e497741753f79b4c1c9292e853a3d82a58c61693e4ab3ffa233c0a83e4ab3ffa233c68771962a99c4851eddf720e56"
        + "af6d32b4fe64d2b709c155c461b0aeb99c617704e97f26b6bf832d8b6ded3ac7458b93f4de1cf2c08ca390ff030000ff0100"
        + "0001010101010315200110ed0f95014f2d2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c"
        + "2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc"
        + "2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2ebc2c2e"
        + "bc2c2ebc2c2ebc2c2ebc2c88339f00000000ff0f00000000000000000000000000000000a0400b0a00000000000000000000"
        + "803f0c"
    var r_genus2_seam_s7 = decode_draco_mesh(_hex_to_bytes(genus2_seam_s7_hex))
    assert_true(r_genus2_seam_s7[0], "genus2_seam_s7 decode failed")
    assert_equal(r_genus2_seam_s7[1].triangle_count(), 196)
    _assert_mesh_corner(r_genus2_seam_s7[1], 0, Float32(4.000977), Float32(2.999512), Float32(2.999512), Float32(0), Float32(0), Float32(1), Float32(0), Float32(1), Float32(1e-3), "genus2_seam_s7_c0")
    _assert_mesh_corner(r_genus2_seam_s7[1], 294, Float32(2.999512), Float32(0.999023), Float32(2.000489), Float32(1), Float32(0), Float32(0), Float32(0), Float32(1), Float32(1e-3), "genus2_seam_s7_c294")
    _assert_mesh_corner(r_genus2_seam_s7[1], 587, Float32(0), Float32(0.999023), Float32(0.999023), Float32(-1), Float32(0), Float32(0), Float32(1), Float32(1), Float32(1e-3), "genus2_seam_s7_c587")

    var punct_g2_seam_s0_hex = String("")
        + "445241434f0202010100000060c20102c1010f055b09162c2a14031a0c2b1f335fdf3cd5ea53a57da3a5feb48f2e4a55d552"
        + "a935faa69ed24251aaaab468b7a69e52ba2855a55ad52a55284a9552a594521400010110b7211120385aa5131f71d41bfb79"
        + "4ee489bb3083c495c08f7353f03ad88d5c46a0b74c5623364a82334254cfc2487c464990ccad5eb98c174c8c879e442afb49"
        + "72d7bb9ff33deb7403ff00010001000101000100090300000201010903000103010309020002020401010105b506e5387102"
        + "1d01ffffffffffffffffffffffffb79101e470ac1e788a0eb54c906d868111c5f06e7f17c0c8e2e1fab788204bf2ce8a8cee"
        + "8712c7041f3b53837cc40e308bd26e7589a7a716052d077058185505089fa40b84144004009d934200000000ff0700000000"
        + "000000000000000000000000a0400b06030101030101400100ff030000ff010000ff0279520a05010101051529215508310e"
        + "27cd03072104140754bb017d3d4ab55b990d2af9d7b48e371ab22fd1f8118128aadd0a3e4fb9e799cc703b3798d12ca5701c"
        + "f1f31199ab2de214ca18e4bea036da8aa0a9c4fe4bc9ffc1422da530780f7b809e695da6147ed254b65984632ae7ff0c1846"
        + "f4effbf71a1d60531e97448ffcdb0ff5305095d21fdbf4ba55a785828d74f92d51f3d4abf2be2e8c6504d5f5148af4e76d6b"
        + "00aad864ba3aabf70cfd19a291a554cbe928aa3d2f62b6f230ca87dc377cd40d626b5e97f0d6560e2b84585d7adff787c200"
        + "0000010380ff5100000000ff0f000000000000000000000000803f0c"
    var r_punct_g2_seam_s0 = decode_draco_mesh(_hex_to_bytes(punct_g2_seam_s0_hex))
    assert_true(r_punct_g2_seam_s0[0], "punct_g2_seam_s0 decode failed")
    assert_equal(r_punct_g2_seam_s0[1].triangle_count(), 194)
    _assert_mesh_corner(r_punct_g2_seam_s0[1], 0, Float32(5), Float32(0.999023), Float32(2.000489), Float32(1), Float32(0), Float32(0), Float32(0), Float32(1), Float32(1e-3), "punct_g2_seam_s0_c0")
    _assert_mesh_corner(r_punct_g2_seam_s0[1], 291, Float32(2.999512), Float32(0), Float32(2.999512), Float32(0), Float32(0), Float32(1), Float32(0), Float32(0), Float32(1e-3), "punct_g2_seam_s0_c291")
    _assert_mesh_corner(r_punct_g2_seam_s0[1], 581, Float32(0), Float32(0), Float32(0), Float32(-1), Float32(0), Float32(0), Float32(0), Float32(0), Float32(1e-3), "punct_g2_seam_s0_c581")

    # 5. Metadata uint8_t keys >= 128B + nested sub-metadata
    var meta_large_key_s5_5_hex = String("")
        + "445241434f020201010080010001b44141414141414141414141414141414141414141414141414141414141414141414141"
        + "4141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141"
        + "4141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141"
        + "414141414141414141414141414141414141414141414141414141414141414141414141414141414141414141dc01424242"
        + "4242424242424242424242424242424242424242424242424242424242424242424242424242424242424242424242424242"
        + "4242424242424242424242424242424242424242424242424242424242424242424242424242424242424242424242424242"
        + "4242424242424242424242424242424242424242424242424242424242424242424242424242424242424242424242424242"
        + "4242424242424242424242424242424242424242424242424242424242424242424242424242424242424242424242424242"
        + "42424242424242424242424242424242420001c8474747474747474747474747474747474747474747474747474747474747"
        + "4747474747474747474747474747474747474747474747474747474747474747474747474747474747474747474747474747"
        + "4747474747474747474747474747474747474747474747474747474747474747474747474747474747474747474747474747"
        + "4747474747474747474747474747474747474747474747474747474747474747474747474747474747474747474747474747"
        + "4747474747474747474747474747474747474747fa0156565656565656565656565656565656565656565656565656565656"
        + "5656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656"
        + "5656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656"
        + "5656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656"
        + "5656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656"
        + "565656565656565656565656565656565656565656560000080c020b0000036fad14010110ff023541ff02354103ff000000"
        + "0000010000010009030000020101090300010301030902000202010101010103552d0108ad0a068c35750a338300000000ff"
        + "070000000080bf000080bf000080bf000000400b000301000b0301081b011801200400ac1382ff01f6fb6f40ff020c5080ff"
        + "00fcaf7f00ff030000ff0100000a01010100030301300110030028962c200000000000ff0f00000000000000000000000080"
        + "3f0c"
    var r_meta_large_key_s5_5 = decode_draco_mesh(_hex_to_bytes(meta_large_key_s5_5_hex))
    assert_true(r_meta_large_key_s5_5[0], "meta_large_key_s5_5 decode failed")
    assert_equal(r_meta_large_key_s5_5[1].triangle_count(), 12)
    _assert_mesh_corner(r_meta_large_key_s5_5[1], 0, Float32(-1), Float32(1), Float32(1), Float32(0.708489), Float32(-0.705722), Float32(0), Float32(0), Float32(1), Float32(1e-3), "meta_large_key_s5_5_c0")
    _assert_mesh_corner(r_meta_large_key_s5_5[1], 18, Float32(-1), Float32(1), Float32(-1), Float32(0.708489), Float32(-0.705722), Float32(0), Float32(0), Float32(1), Float32(1e-3), "meta_large_key_s5_5_c18")
    _assert_mesh_corner(r_meta_large_key_s5_5[1], 35, Float32(-1), Float32(-1), Float32(-1), Float32(0.708489), Float32(0.705722), Float32(0), Float32(0), Float32(0), Float32(1e-3), "meta_large_key_s5_5_c35")

    var meta_nested_large_s5_5_hex = String("")
        + "445241434f02020101008000018c474747474747474747474747474747474747474747474747474747474747474747474747"
        + "4747474747474747474747474747474747474747474747474747474747474747474747474747474747474747474747474747"
        + "4747474747474747474747474747474747474747474747474747474747474747474747474747474747474747474747474747"
        + "47474747be015858585858585858585858585858585858585858585858585858585858585858585858585858585858585858"
        + "5858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858"
        + "5858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585858"
        + "5858585858585858585858585858585858585858585858585858585858585858585858585858585858585858585801874e4e"
        + "4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e"
        + "4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e"
        + "4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e4e01964c4c4c4c4c4c4c4c4c4c4c4c4c4c4c"
        + "4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c"
        + "4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c"
        + "4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4c4cd20157575757575757575757575757"
        + "5757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757"
        + "5757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757"
        + "5757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757"
        + "575757575757575757575757575757575757575757575757575757575757575757575757575757575757575757575701a053"
        + "5353535353535353535353535353535353535353535353535353535353535353535353535353535353535353535353535353"
        + "5353535353535353535353535353535353535353535353535353535353535353535353535353535353535353535353535353"
        + "5353535353535353535353535353535353535353535353535353535353535353535353535353535353535353535353535353"
        + "53535353535353535301b44b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b"
        + "4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b"
        + "4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b"
        + "4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b4b840256565656565656"
        + "5656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656"
        + "5656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656"
        + "5656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656"
        + "5656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656"
        + "5656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656565656"
        + "5656560000080c020b0000036fad14010110ff023541ff02354103ff00000000000100000100090300000201010903000103"
        + "01030902000202010101010103552d0108ad0a068c35750a338300000000ff070000000080bf000080bf000080bf00000040"
        + "0b000301000b0301081b011801200400ac1382ff01f6fb6f40ff020c5080ff00fcaf7f00ff030000ff0100000a0101010003"
        + "0301300110030028962c200000000000ff0f000000000000000000000000803f0c"
    var r_meta_nested_large_s5_5 = decode_draco_mesh(_hex_to_bytes(meta_nested_large_s5_5_hex))
    assert_true(r_meta_nested_large_s5_5[0], "meta_nested_large_s5_5 decode failed")
    assert_equal(r_meta_nested_large_s5_5[1].triangle_count(), 12)
    _assert_mesh_corner(r_meta_nested_large_s5_5[1], 0, Float32(-1), Float32(1), Float32(1), Float32(0.708489), Float32(-0.705722), Float32(0), Float32(0), Float32(1), Float32(1e-3), "meta_nested_large_s5_5_c0")
    _assert_mesh_corner(r_meta_nested_large_s5_5[1], 18, Float32(-1), Float32(1), Float32(-1), Float32(0.708489), Float32(-0.705722), Float32(0), Float32(0), Float32(1), Float32(1e-3), "meta_nested_large_s5_5_c18")
    _assert_mesh_corner(r_meta_nested_large_s5_5[1], 35, Float32(-1), Float32(-1), Float32(-1), Float32(0.708489), Float32(0.705722), Float32(0), Float32(0), Float32(0), Float32(1e-3), "meta_nested_large_s5_5_c35")

    # 6. Portable UV edge cases & uv_nonsq_q16 (du==0&&dv==0, lu2==0, lu2 > 0xFFFFFFFF)
    var prism_du0_s3_hex = String("")
        + "445241434f02020101000000060802070000026f15010110ff02cc40ff02cc4003ff00000000000100000100090300000201"
        + "01090300010301030902000202010101000303012001200300a0908c810a0200000000ff0700000000000000000000000000"
        + "000000803f0b060301000b13ad0a0f5535030d9883ada34fa9e553a75f511aad53703dff030000ff010000ff0266400a0501"
        + "01000d03551523ad0a012003a111659c99669a9966050c009c09000203000000ff013300000000ff0f000000000000000000"
        + "000000803f0c"
    var r_prism_du0_s3 = decode_draco_mesh(_hex_to_bytes(prism_du0_s3_hex))
    assert_true(r_prism_du0_s3[0], "prism_du0_s3 decode failed")
    assert_equal(r_prism_du0_s3[1].triangle_count(), 8)
    _assert_mesh_corner(r_prism_du0_s3[1], 0, Float32(0), Float32(1), Float32(1), Float32(-0.501672), Float32(0.702341), Float32(0.505017), Float32(0.2), Float32(0.900122), Float32(1e-3), "prism_du0_s3_c0")
    _assert_mesh_corner(r_prism_du0_s3[1], 12, Float32(0), Float32(1), Float32(0), Float32(-0.501672), Float32(0.702341), Float32(-0.505017), Float32(0), Float32(1), Float32(1e-3), "prism_du0_s3_c12")
    _assert_mesh_corner(r_prism_du0_s3[1], 23, Float32(0), Float32(0), Float32(0), Float32(-0.501336), Float32(-0.501336), Float32(-0.705212), Float32(0), Float32(0), Float32(1e-3), "prism_du0_s3_c23")

    var quant_lu2_0_s3_hex = String("")
        + "445241434f02020101000000060502050000025f0bff0111ff025540ff02554003ff00000000000100000100090300000201"
        + "010903000103010309020002020101010103ad01711cffff9fad0a390e1d0791030737967527c44a8400000000ff00000000"
        + "0000bf00000000000000000000c03f08060301000b23ad0a5535039465838003a07a15000350350055ab02e03fff030000ff"
        + "010000ab03a3c5820a050101000d03ad0a1f551503012003cd6d7000c0aade5f8e03e0f8718eabea5f0304000000800380f4"
        + "8000000000ff0f000000000000000000006666663f0c"
    var r_quant_lu2_0_s3 = decode_draco_mesh(_hex_to_bytes(quant_lu2_0_s3_hex))
    assert_true(r_quant_lu2_0_s3[0], "quant_lu2_0_s3 decode failed")
    assert_equal(r_quant_lu2_0_s3[1].triangle_count(), 5)
    _assert_mesh_corner(r_quant_lu2_0_s3[1], 0, Float32(-0.5), Float32(0.5), Float32(0.5), Float32(0), Float32(0), Float32(1), Float32(0.2), Float32(0.8), Float32(1e-3), "quant_lu2_0_s3_c0")
    _assert_mesh_corner(r_quant_lu2_0_s3[1], 7, Float32(1), Float32(0), Float32(0), Float32(0), Float32(0), Float32(1), Float32(0.6), Float32(0.1), Float32(1e-3), "quant_lu2_0_s3_c7")
    _assert_mesh_corner(r_quant_lu2_0_s3[1], 14, Float32(0), Float32(0), Float32(0), Float32(0), Float32(0), Float32(1), Float32(0.85011), Float32(0.1), Float32(1e-3), "quant_lu2_0_s3_c14")

    var uv_nonsq_q16_s3_hex = String("")
        + "445241434f02020101000000050602050000026f01010110ff029940ff02994003ff00000000000100000100090300000201"
        + "010903000103010309020002020101010011039919cd0c339d1903ac64b053e4ffefff7f66f6ff0f0080660600000000ffff"
        + "00000000000000000000000000000000c84210060301000b03cd0c1f35330352d682c576d249b1ff044880ff00ff030000ff"
        + "0100009a0332c5810a05010100110799192fcd0c9d190357a1b169fdfffdffffff00004770000003000000ab03ec5b800000"
        + "0000ffff000000000000000000000000fa4310"
    var r_uv_nonsq_q16_s3 = decode_draco_mesh(_hex_to_bytes(uv_nonsq_q16_s3_hex))
    assert_true(r_uv_nonsq_q16_s3[0], "uv_nonsq_q16_s3 decode failed")
    assert_equal(r_uv_nonsq_q16_s3[1].triangle_count(), 6)
    _assert_mesh_corner(r_uv_nonsq_q16_s3[1], 0, Float32(0), Float32(100), Float32(0), Float32(0), Float32(0), Float32(1), Float32(0), Float32(0.00763), Float32(1e-3), "uv_nonsq_q16_s3_c0")
    _assert_mesh_corner(r_uv_nonsq_q16_s3[1], 9, Float32(100), Float32(100), Float32(0), Float32(0), Float32(0), Float32(1), Float32(500), Float32(0.00763), Float32(1e-3), "uv_nonsq_q16_s3_c9")
    _assert_mesh_corner(r_uv_nonsq_q16_s3[1], 17, Float32(0), Float32(0), Float32(0), Float32(0), Float32(0), Float32(1), Float32(0), Float32(0), Float32(1e-3), "uv_nonsq_q16_s3_c17")


def _make_valid_eb_bomb(nf: Int, n_ad: Int, n_dec: Int, na: Int, trav_m: Int) -> List[UInt8]:
    var b = List[UInt8]()
    _push_draco_header(b, 2, 2, DRACO_ENC_TRIANGULAR_MESH, DRACO_MESH_EDGEBREAKER, 0)
    b.append(UInt8(0))  # eb_trav = 0
    _push_varuint(b, nf + 2)
    _push_varuint(b, nf)
    b.append(UInt8(n_ad))
    _push_varuint(b, nf)
    _push_varuint(b, 0)
    _push_varuint(b, 0)
    var total_bits = 3 * nf
    var eb_bytes = (total_bits + 7) // 8
    _push_varuint(b, eb_bytes)
    var cur_byte = 0
    var bit_pos = 0
    for s in range(nf):
        var bits = 0b111 if s == 0 else 0b011
        for k in range(3):
            if ((bits >> k) & 1) != 0:
                cur_byte |= (1 << bit_pos)
            bit_pos += 1
            if bit_pos == 8:
                b.append(UInt8(cur_byte))
                cur_byte = 0
                bit_pos = 0
    if bit_pos > 0:
        b.append(UInt8(cur_byte))
    b.append(UInt8(255))
    _push_varuint(b, 1)
    b.append(UInt8(0x01))
    for _ in range(n_ad):
        b.append(UInt8(255))
        _push_varuint(b, 1)
        b.append(UInt8(0x01))
    b.append(UInt8(n_dec))
    for d in range(n_dec):
        b.append(UInt8(d if d < n_ad else 255))
        b.append(UInt8(1 if d < n_ad else 0))
        b.append(UInt8(trav_m))
    for _ in range(n_dec):
        b.append(UInt8(na))
        for ai in range(na):
            b.append(UInt8(DRACO_ATTR_POSITION))
            b.append(UInt8(DRACO_DT_FLOAT32))
            b.append(UInt8(3))
            b.append(UInt8(0))
            _push_varuint(b, ai)
        for _ in range(na):
            b.append(UInt8(0))
    return b^


def _make_cpu_mod_max_multi(n_pts: Int) -> List[UInt8]:
    var b = List[UInt8]()
    _push_draco_header(b, 2, 2, DRACO_ENC_POINT_CLOUD, 0, 0)
    _push_varuint(b, n_pts)
    b.append(UInt8(1))
    b.append(UInt8(1))
    b.append(UInt8(DRACO_ATTR_NORMAL))
    b.append(UInt8(DRACO_DT_FLOAT32))
    b.append(UInt8(3))
    b.append(UInt8(0))
    _push_varuint(b, 0)
    b.append(UInt8(3))  # SEQ_ENC_NORMALS
    b.append(UInt8(0))  # DIFFERENCE
    b.append(UInt8(2))  # OCTAHEDRON
    b.append(UInt8(0))  # uncompressed
    for _ in range(n_pts * 2):
        _push_u32_le(b, UInt32(0x7FFFFFFF))
    _push_u32_le(b, UInt32(2))
    b.append(UInt8(8))
    return b^


def _make_cpu_rans_20bit(n_dec: Int, na: Int) -> List[UInt8]:
    var b = List[UInt8]()
    _push_draco_header(b, 2, 2, DRACO_ENC_POINT_CLOUD, 0, 0)
    _push_varuint(b, 1)
    b.append(UInt8(n_dec))
    for d in range(n_dec):
        b.append(UInt8(na))
        for a in range(na):
            b.append(UInt8(DRACO_ATTR_POSITION))
            b.append(UInt8(DRACO_DT_INT32))
            b.append(UInt8(1))
            b.append(UInt8(0))
            _push_varuint(b, d * na + a)
        for _ in range(na):
            b.append(UInt8(1))
    for _ in range(n_dec * na):
        b.append(UInt8(0))
        b.append(UInt8(0))
        b.append(UInt8(1))
        b.append(UInt8(1))
        b.append(UInt8(14))
        _push_varuint(b, 1)
        b.append(UInt8(0x02))
        b.append(UInt8(0x00))
        b.append(UInt8(0x40))
        _push_varuint(b, 1)
        b.append(UInt8(0x00))
    return b^


def test_security_oob_and_oom_regressions() raises:
    # 1. Scalar + octahedral OOB SIGTRAP regressions
    var oob_geom_oct_hex = String("")
        + "445241434f02020000000001010105010100000106020000000000ff000000800100"
    var r_go = decode_draco_raw(_hex_to_bytes(oob_geom_oct_hex))
    assert_false(r_go[0], "oob_geom_oct must fail cleanly")

    var oob_oct_hex = String("")
        + "445241434f02020000000001010105010100000100020000000000ff000000"
    var r_o = decode_draco_raw(_hex_to_bytes(oob_oct_hex))
    assert_false(r_o[0], "oob_oct must fail cleanly")

    # 2. OOM DoS amplification regressions (all must reject cleanly without multi-GB alloc)
    var oom_tagged_pc_hex = String("")
        + "445241434f02020000000080dac4090110050504000005050400010505040002050504000305050400040505040005050504"
        + "0006050504000705050400080505040009050504000a050504000b050504000c050504000d050504000e050504000f010101"
        + "0101010101010101010101010100000100010140010000000100010140010000000100010140010000000100010140010000"
        + "0001000101400100000001000101400100000001000101400100000001000101400100000001000101400100000001000101"
        + "4001000000010001014001000000010001014001000000010001014001000000010001014001000000010001014001000000"
        + "01000101400100"
    var r_oom1 = decode_draco_raw(_hex_to_bytes(oom_tagged_pc_hex))
    assert_false(r_oom1[0], "oom_tagged_pc must fail cleanly")

    var oom_constrained_mp_hex = String("")
        + "445241434f02020000000001010100090300000104000000000000000000000000000080dac40980010080dac40980010080"
        + "dac40980010080dac409800100"
    var r_oom2 = decode_draco_raw(_hex_to_bytes(oom_constrained_mp_hex))
    assert_false(r_oom2[0], "oom_constrained_mp must fail cleanly")

    var oom_eb_ct_hex = String("")
        + "445241434f0202010100000080dac40980ade204000100000107800100"
    var r_oom3 = decode_draco_raw(_hex_to_bytes(oom_eb_ct_hex))
    assert_false(r_oom3[0], "oom_eb_ct must fail cleanly")

    var oom_seq_indices_hex = String("")
        + "445241434f020201000000aaf3960380dac40900000101400100"
    var r_oom4 = decode_draco_raw(_hex_to_bytes(oom_seq_indices_hex))
    assert_false(r_oom4[0], "oom_seq_indices must fail cleanly")

    # 3. Iteration 2 OOM bypass & algorithmic CPU regressions
    var r_eb_64dec = decode_draco_raw(_make_valid_eb_bomb(580_000, 0, 64, 1, 1))
    assert_false(r_eb_64dec[0], "eb_64dec must fail cleanly within memory budget")

    var r_eb_64seams = decode_draco_raw(_make_valid_eb_bomb(500_000, 64, 64, 1, 1))
    assert_false(r_eb_64seams[0], "eb_64seams must fail cleanly within memory budget")

    var r_eb_400k_na0 = decode_draco_raw(_make_valid_eb_bomb(400_000, 64, 64, 0, 1))
    assert_false(r_eb_400k_na0[0], "eb_400k_na0 must reject na == 0 cleanly")

    var mod_max_payload = _make_cpu_mod_max_multi(2000)
    var t_mod0 = perf_counter_ns()
    var r_mod_max = decode_draco_raw(mod_max_payload)
    var t_mod1 = perf_counter_ns()
    assert_true(r_mod_max[0], "cpu_mod_max_multi must decode cleanly in O(1)")
    assert_true(Float64(t_mod1 - t_mod0) < 1e8, "cpu_mod_max_multi exceeded 100ms budget")

    var rans_4096_payload = _make_cpu_rans_20bit(64, 64)
    var t_r0 = perf_counter_ns()
    var r_rans_4096 = decode_draco_raw(rans_4096_payload)
    var t_r1 = perf_counter_ns()
    assert_false(r_rans_4096[0], "cpu_rans_20bit_4096 must reject cumulative attr/LUT budget")
    assert_true(Float64(t_r1 - t_r0) < 5e8, "cpu_rans_20bit_4096 exceeded 500ms budget")

    var rans_256_payload = _make_cpu_rans_20bit(4, 64)
    var t_r2 = perf_counter_ns()
    var r_rans_256 = decode_draco_raw(rans_256_payload)
    var t_r3 = perf_counter_ns()
    assert_false(r_rans_256[0], "cpu_rans_20bit_256 must reject cumulative rANS LUT work budget")
    assert_true(Float64(t_r3 - t_r2) < 5e8, "cpu_rans_20bit_256 exceeded 500ms budget")

    # 4. Metadata recursion depth limit (`meta_d33`, depth > 32) & truncated uint8_t key OOB
    var meta_d33 = List[UInt8]()
    _push_draco_header(meta_d33, 2, 2, DRACO_ENC_POINT_CLOUD, 0, 0x8000)
    meta_d33.append(UInt8(0))  # num_att_meta = 0
    for _ in range(34):
        meta_d33.append(UInt8(0))  # num_entries = 0
        meta_d33.append(UInt8(1))  # num_sub = 1
        meta_d33.append(UInt8(1))  # sub_key_sz = 1
        meta_d33.append(UInt8(0x61))  # 'a'
    meta_d33.append(UInt8(0))
    meta_d33.append(UInt8(0))
    var r_meta_d33 = decode_draco_raw(meta_d33)
    assert_false(r_meta_d33[0], "meta_d33 must reject recursion depth > 32")

    var meta_key_oob = List[UInt8]()
    _push_draco_header(meta_key_oob, 2, 2, DRACO_ENC_POINT_CLOUD, 0, 0x8000)
    meta_key_oob.append(UInt8(0))    # num_att_meta = 0
    meta_key_oob.append(UInt8(1))    # num_entries = 1
    meta_key_oob.append(UInt8(255))  # uint8_t key_sz = 255 (> remaining)
    meta_key_oob.append(UInt8(0x41))
    var r_meta_oob = decode_draco_raw(meta_key_oob)
    assert_false(r_meta_oob[0], "meta_key_oob must reject truncated uint8_t key")


def main() raises:
    test_magic_and_malformed_inputs()
    test_synthetic_point_cloud_and_sequential_meshes()
    test_real_plateau_b3dm_all_110_primitives()
    test_bunny_drc_quantized_and_octahedral_normals()
    test_general_draco_multi_attr_seams_and_predictors()
    test_iter2_parity_and_metadata_regressions()
    test_iter4_traversal_metadata_uv_and_normal_regressions()
    test_security_oob_and_oom_regressions()
    print("[PASS] test_flint_v5_r1_draco (110 PLATEAU .b3dm primitives + bunny.drc + general Draco + iter2/iter4 regressions + OOB/OOM/CPU regressions)")
