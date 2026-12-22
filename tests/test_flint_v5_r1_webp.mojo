"""Flint v5 Regression Suite: Pure-Mojo WebP Decoder (`VP8 `, `VP8L`, `VP8X`/`ALPH`) & Real `.b3dm` Textures."""

from std.testing import assert_equal, assert_false, assert_true
from flint.assets.image import NativeImage
from flint.assets.jpeg import decode_image_auto
from flint.assets.json import parse_json
from flint.assets.webp import decode_webp, is_webp_magic
from flint.platform.os import read_bytes


# ============================================================================
# Pure-Mojo Synthetic WebP / VP8L Test Encoder Helpers
# ============================================================================

struct _TestBitWriter(Movable):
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

    def write_rev_bits(mut self, msb_code: Int, n: Int):
        for i in range(n):
            self.write_bits((msb_code >> (n - 1 - i)) & 1, 1)

    def finish(mut self) -> List[UInt8]:
        if self.cnt > 0:
            self.out.append(UInt8(self.buf & 0xFF))
            self.buf = 0
            self.cnt = 0
        return self.out.copy()


def _append_u16_le(mut dst: List[UInt8], v: Int):
    dst.append(UInt8(v & 0xFF))
    dst.append(UInt8((v >> 8) & 0xFF))


def _append_u24_le(mut dst: List[UInt8], v: Int):
    dst.append(UInt8(v & 0xFF))
    dst.append(UInt8((v >> 8) & 0xFF))
    dst.append(UInt8((v >> 16) & 0xFF))


def _append_u32_le(mut dst: List[UInt8], v: Int):
    dst.append(UInt8(v & 0xFF))
    dst.append(UInt8((v >> 8) & 0xFF))
    dst.append(UInt8((v >> 16) & 0xFF))
    dst.append(UInt8((v >> 24) & 0xFF))


def _append_ascii4(mut dst: List[UInt8], s: String):
    var bs = s.as_bytes()
    for i in range(4):
        dst.append(bs[i])


def _append_chunk(mut dst: List[UInt8], fourcc: String, payload: List[UInt8]):
    _append_ascii4(dst, fourcc)
    _append_u32_le(dst, len(payload))
    for i in range(len(payload)):
        dst.append(payload[i])
    if (len(payload) & 1) != 0:
        dst.append(0)


def _wrap_riff_chunks(body: List[UInt8]) -> List[UInt8]:
    var out = List[UInt8]()
    _append_ascii4(out, "RIFF")
    _append_u32_le(out, 4 + len(body))
    _append_ascii4(out, "WEBP")
    for i in range(len(body)):
        out.append(body[i])
    return out^


def _wrap_single_chunk(fourcc: String, payload: List[UInt8]) -> List[UInt8]:
    var body = List[UInt8]()
    _append_chunk(body, fourcc, payload)
    return _wrap_riff_chunks(body)


def _write_vp8l_header(mut bw: _TestBitWriter, w: Int, h: Int, alpha_used: Int = 1):
    bw.write_bits(0x2F, 8)
    bw.write_bits(w - 1, 14)
    bw.write_bits(h - 1, 14)
    bw.write_bits(alpha_used, 1)
    bw.write_bits(0, 3)


def _write_simple_1(mut bw: _TestBitWriter, sym: Int):
    bw.write_bits(1, 1)  # is_simple
    bw.write_bits(0, 1)  # num_syms - 1 = 0
    if sym <= 1:
        bw.write_bits(0, 1)  # 1-bit first symbol
        bw.write_bits(sym, 1)
    else:
        bw.write_bits(1, 1)  # 8-bit first symbol
        bw.write_bits(sym, 8)


def _write_simple_2(mut bw: _TestBitWriter, s0: Int, s1: Int):
    bw.write_bits(1, 1)  # is_simple
    bw.write_bits(1, 1)  # num_syms - 1 = 1
    if s0 <= 1:
        bw.write_bits(0, 1)
        bw.write_bits(s0, 1)
    else:
        bw.write_bits(1, 1)
        bw.write_bits(s0, 8)
    bw.write_bits(s1, 8)


def _write_normal_single_leaf(mut bw: _TestBitWriter, sym: Int):
    # Normal code with a single nonzero symbol of length 1 (must consume 0 bits on decode)
    # cl_lens[17]=2, cl_lens[18]=2, cl_lens[0]=2, cl_lens[1]=2 -> Kraft = 4*(1<<(15-2)) = 32768
    bw.write_bits(0, 1)  # normal
    bw.write_bits(0, 4)  # num_cl = 4 (order: 17, 18, 0, 1)
    bw.write_bits(2, 3)  # cl_lens[17] = 2 (code 00)
    bw.write_bits(2, 3)  # cl_lens[18] = 2 (code 01)
    bw.write_bits(2, 3)  # cl_lens[0]  = 2 (code 10)
    bw.write_bits(2, 3)  # cl_lens[1]  = 2 (code 11)
    bw.write_bits(1, 1)  # has_max = 1
    bw.write_bits(3, 3)  # len_nbits = 2 + 2*3 = 8
    var tokens = List[Int]()
    var bits_extra = List[Int]()
    var nbits_extra = List[Int]()
    var rem = sym
    while rem > 0:
        if rem >= 11:
            var take = min(138, rem)
            tokens.append(3)  # cl=18 -> code 11 (canonical: 0->00, 1->01, 17->10, 18->11)
            bits_extra.append(take - 11)
            nbits_extra.append(7)
            rem -= take
        elif rem >= 3:
            var take = min(10, rem)
            tokens.append(2)  # cl=17 -> code 10
            bits_extra.append(take - 3)
            nbits_extra.append(3)
            rem -= take
        else:
            tokens.append(0)  # cl=0 -> code 00
            bits_extra.append(0)
            nbits_extra.append(0)
            rem -= 1
    tokens.append(1)  # cl=1 -> code 01
    bits_extra.append(0)
    nbits_extra.append(0)
    if len(tokens) < 2:
        tokens.append(0)  # trailing cl=0 so max_sym >= 2
        bits_extra.append(0)
        nbits_extra.append(0)
    bw.write_bits(len(tokens) - 2, 8)
    for i in range(len(tokens)):
        bw.write_rev_bits(tokens[i], 2)
        if nbits_extra[i] > 0:
            bw.write_bits(bits_extra[i], nbits_extra[i])


def _write_normal_with_cl0(
    mut bw: _TestBitWriter,
    syms: List[Int],
    L: Int,
    use_rle16: Bool = False,
    use_has_max: Bool = False,
):
    # Complete cl_lens: {0: 3, L: 3, 16: 2, 17: 2, 18: 2} -> Kraft = 32768
    # Sorted order:
    # len 2: 16 -> 00 (0), 17 -> 01 (1), 18 -> 10 (2)
    # len 3: 0 -> 110 (6), L -> 111 (7)
    var order: Array[Int, 19] = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    var cl_lens = List[Int](length=19, fill=0)
    cl_lens[0] = 3
    cl_lens[L] = 3
    cl_lens[16] = 2
    cl_lens[17] = 2
    cl_lens[18] = 2
    var num_cl = 4
    for idx in range(19):
        if cl_lens[order[idx]] > 0 and idx + 1 > num_cl:
            num_cl = idx + 1

    bw.write_bits(0, 1)  # normal
    bw.write_bits(num_cl - 4, 4)
    for i in range(num_cl):
        bw.write_bits(cl_lens[order[i]], 3)

    var tokens = List[Int]()
    var t_bits = List[Int]()
    var e_val = List[Int]()
    var e_nb = List[Int]()
    var cur = 0
    var max_s = syms[len(syms) - 1]
    var si = 0
    while cur <= max_s:
        var target = syms[si]
        var gap = target - cur
        while gap > 0:
            if gap >= 11:
                var take = min(138, gap)
                tokens.append(2); t_bits.append(2)  # cl=18 (10)
                e_val.append(take - 11); e_nb.append(7)
                gap -= take; cur += take
            elif gap >= 3:
                var take = min(10, gap)
                tokens.append(1); t_bits.append(2)  # cl=17 (01)
                e_val.append(take - 3); e_nb.append(3)
                gap -= take; cur += take
            else:
                tokens.append(6); t_bits.append(3)  # cl=0 (110)
                e_val.append(0); e_nb.append(0)
                gap -= 1; cur += 1
        var run = 1
        while use_rle16 and si + run < len(syms) and syms[si + run] == cur + run and run < 7:
            run += 1
        tokens.append(7); t_bits.append(3)  # cl=L (111)
        e_val.append(0); e_nb.append(0)
        cur += 1; si += 1
        if use_rle16 and run >= 4:
            var rep = min(6, run - 1)
            tokens.append(0); t_bits.append(2)  # cl=16 (00)
            e_val.append(rep - 3); e_nb.append(2)
            cur += rep; si += rep

    if use_has_max:
        bw.write_bits(1, 1)  # has_max = 1
        bw.write_bits(3, 3)  # len_nbits = 8
        bw.write_bits(len(tokens) - 2, 8)
    else:
        bw.write_bits(0, 1)  # has_max = 0
        # Pad remaining symbols up to? No, if not has_max, wait: decoder loops while sym < alpha_size!
        # Let caller pass alpha_size or pad trailing 0s if use_has_max is False!
    for i in range(len(tokens)):
        bw.write_rev_bits(tokens[i], t_bits[i])
        if e_nb[i] > 0:
            bw.write_bits(e_val[i], e_nb[i])


def _hex_to_bytes(hex_str: String) -> List[UInt8]:
    var bs = hex_str.as_bytes()
    var out = List[UInt8](capacity=len(bs) // 2)
    for i in range(0, len(bs), 2):
        var hi = Int(bs[i])
        var lo = Int(bs[i + 1])
        var h = hi - 48 if hi <= 57 else (hi - 87 if hi >= 97 else hi - 55)
        var l = lo - 48 if lo <= 57 else (lo - 87 if lo >= 97 else lo - 55)
        out.append(UInt8((h << 4) | l))
    return out^


def _extract_b3dm_webp_images(path: String) raises -> List[List[UInt8]]:
    var data = read_bytes(path)
    assert_true(len(data) >= 28, "b3dm too short: " + path)
    assert_equal(Int(data[0]), 98)
    assert_equal(Int(data[1]), 51)
    assert_equal(Int(data[2]), 100)
    assert_equal(Int(data[3]), 109)
    var ft_json = Int(data[12]) | (Int(data[13]) << 8) | (Int(data[14]) << 16) | (Int(data[15]) << 24)
    var ft_bin = Int(data[16]) | (Int(data[17]) << 8) | (Int(data[18]) << 16) | (Int(data[19]) << 24)
    var bt_json = Int(data[20]) | (Int(data[21]) << 8) | (Int(data[22]) << 16) | (Int(data[23]) << 24)
    var bt_bin = Int(data[24]) | (Int(data[25]) << 8) | (Int(data[26]) << 16) | (Int(data[27]) << 24)
    var glb_off = 28 + ft_json + ft_bin + bt_json + bt_bin
    assert_true(glb_off + 20 <= len(data))

    var json_len = (
        Int(data[glb_off + 12])
        | (Int(data[glb_off + 13]) << 8)
        | (Int(data[glb_off + 14]) << 16)
        | (Int(data[glb_off + 15]) << 24)
    )
    var json_bytes = List[UInt8](capacity=json_len)
    for i in range(json_len):
        json_bytes.append(data[glb_off + 20 + i])
    var doc = parse_json(json_bytes)
    assert_true(doc.valid, "invalid glTF JSON in " + path)

    var bin_hdr = glb_off + 20 + json_len
    var bin_start = bin_hdr + 8
    var images_node = doc.object_get(doc.root, "images")
    var bvs_node = doc.object_get(doc.root, "bufferViews")
    var n_imgs = doc.array_size(images_node)

    var out = List[List[UInt8]]()
    for i in range(n_imgs):
        var img_obj = doc.at(images_node, i)
        var bv_idx = Int(doc.number(doc.object_get(img_obj, "bufferView"), -1.0))
        assert_true(bv_idx >= 0)
        var bv_obj = doc.at(bvs_node, bv_idx)
        var boff = Int(doc.number(doc.object_get(bv_obj, "byteOffset"), 0.0))
        var blen = Int(doc.number(doc.object_get(bv_obj, "byteLength"), 0.0))
        assert_true(blen > 12 and bin_start + boff + blen <= len(data))
        var slice = List[UInt8](capacity=blen)
        for k in range(blen):
            slice.append(data[bin_start + boff + k])
        out.append(slice^)
    return out^


def _check_non_blank_variance(img: NativeImage, label: String) raises:
    assert_true(img.valid, label + " not valid")
    assert_equal(len(img.pixels), img.width * img.height)
    var first = img.pixels[0]
    var diff_count = 0
    for i in range(0, len(img.pixels), max(1, len(img.pixels) // 4096)):
        if img.pixels[i] != first:
            diff_count += 1
    assert_true(diff_count > 10, label + " has near-zero pixel variance")


# ============================================================================
# Test Cases
# ============================================================================

def test_real_b3dm_and_art_gallery_webp() raises:
    # 1. Real PLATEAU .b3dm VP8 lossy textures (including 4096x512 and 8192x8192 -> 4096x4096)
    var imgs713 = _extract_b3dm_webp_images("tests/fixtures/yokohama/b3dm/naka_data713.b3dm")
    assert_equal(len(imgs713), 1)
    assert_true(is_webp_magic(imgs713[0]))
    var d713 = decode_image_auto(imgs713[0], 4096)
    assert_true(d713.valid)
    assert_equal(d713.width, 256)
    assert_equal(d713.height, 256)
    assert_equal(Int((d713.pixels[0] >> 24) & 0xFF), 255)
    assert_equal(Int((d713.pixels[0] >> 16) & 0xFF), 0)
    assert_equal(Int((d713.pixels[0] >> 8) & 0xFF), 0)
    assert_equal(Int(d713.pixels[0] & 0xFF), 0)
    _check_non_blank_variance(d713, "naka_data713")

    var imgs821 = _extract_b3dm_webp_images("tests/fixtures/yokohama/b3dm/naka_data821.b3dm")
    var d821 = decode_webp(imgs821[0], 4096)
    assert_true(d821.valid)
    assert_equal(d821.width, 512)
    assert_equal(d821.height, 512)
    _check_non_blank_variance(d821, "naka_data821")

    var imgs642 = _extract_b3dm_webp_images("tests/fixtures/yokohama/b3dm/naka_data642.b3dm")
    var d642 = decode_webp(imgs642[0], 4096)
    assert_true(d642.valid)
    assert_equal(d642.width, 512)
    assert_equal(d642.height, 512)
    _check_non_blank_variance(d642, "naka_data642")

    var imgs536 = _extract_b3dm_webp_images("tests/fixtures/yokohama/b3dm/naka_data536.b3dm")
    var d536 = decode_webp(imgs536[0], 4096)
    assert_true(d536.valid)
    assert_equal(d536.width, 1024)
    assert_equal(d536.height, 1024)
    _check_non_blank_variance(d536, "naka_data536")

    var imgs498 = _extract_b3dm_webp_images("tests/fixtures/yokohama/b3dm/naka_data498.b3dm")
    var d498 = decode_webp(imgs498[0], 4096)
    assert_true(d498.valid)
    assert_equal(d498.width, 4096)
    assert_equal(d498.height, 512)
    _check_non_blank_variance(d498, "naka_data498")

    # 8192x8192 -> box-filter downscaled to 4096x4096 with maximum_size=4096
    var imgs500 = _extract_b3dm_webp_images("tests/fixtures/yokohama/b3dm/naka_data500.b3dm")
    var d500 = decode_image_auto(imgs500[0], 4096)
    assert_true(d500.valid)
    assert_equal(d500.width, 4096)
    assert_equal(d500.height, 4096)
    _check_non_blank_variance(d500, "naka_data500")

    # Multi-texture .b3dm (8192x8192 + 4096x4096)
    var imgs646 = _extract_b3dm_webp_images("tests/fixtures/yokohama/b3dm/naka_data646.b3dm")
    assert_equal(len(imgs646), 2)
    var d646_0 = decode_webp(imgs646[0], 4096)
    var d646_1 = decode_webp(imgs646[1], 4096)
    assert_true(d646_0.valid and d646_1.valid)
    assert_equal(d646_0.width, 4096)
    assert_equal(d646_0.height, 4096)
    assert_equal(d646_1.width, 4096)
    assert_equal(d646_1.height, 4096)

    # 2. In-repo WebP files (odd/non-16-aligned, VP8X+ICCP+VP8, VP8X+ALPH+VP8)
    var fern = decode_image_auto(read_bytes("examples/art_gallery/thumbs/fern-exchange.webp"), 4096)
    assert_true(fern.valid)
    assert_equal(fern.width, 900)
    assert_equal(fern.height, 579)
    assert_equal(Int((fern.pixels[0] >> 24) & 0xFF), 255)
    _check_non_blank_variance(fern, "fern-exchange")

    var work_light = decode_image_auto(read_bytes("examples/art_gallery/thumbs/work-light.webp"), 4096)
    assert_true(work_light.valid)
    assert_equal(work_light.width, 800)
    assert_equal(work_light.height, 440)
    _check_non_blank_variance(work_light, "work-light")

    var view0 = decode_image_auto(read_bytes("examples/art_gallery/scan/sample/view-0.webp"), 4096)
    assert_true(view0.valid)
    assert_equal(view0.width, 512)
    assert_equal(view0.height, 512)
    var saw_zero_a = False
    var saw_full_a = False
    for i in range(len(view0.pixels)):
        var a = Int((view0.pixels[i] >> 24) & 0xFF)
        if a == 0:
            saw_zero_a = True
        elif a == 255:
            saw_full_a = True
    assert_true(saw_zero_a and saw_full_a, "view-0.webp should have varying ALPH alpha")


def test_libwebp_verified_hex_fixtures() raises:
    # Fixture 1: 4x4 VP8L (96 bytes)
    var f1_bytes = _hex_to_bytes(
        "5249464658000000574542505650384c4c0000002f03c000107f40906d53b0e1dfec1206d9462ad8"
        + "813dd8230ccc20db484732922779fc921048dabcb92cf9cbc06e95a4c4c8dd86a79490fc034100c4"
        + "8209071e1d98f0a4444844ff0366d41d"
    )
    var f1 = decode_webp(f1_bytes)
    assert_true(f1.valid, "Fixture 1 VP8L failed")
    assert_equal(f1.width, 4)
    assert_equal(f1.height, 4)
    var expected_f1 = [
        UInt32(0xFF000000), UInt32(0x803C001E), UInt32(0xFF78003C), UInt32(0x80B4005A),
        UInt32(0x80003C1E), UInt32(0xFF3C3C3C), UInt32(0x80783C5A), UInt32(0xFFB43C78),
        UInt32(0xFF00783C), UInt32(0x803C785A), UInt32(0xFF787878), UInt32(0x80B47896),
        UInt32(0x8000B45A), UInt32(0xFF3CB478), UInt32(0x8078B496), UInt32(0xFFB4B4B4),
    ]
    for i in range(16):
        assert_equal(f1.pixels[i], expected_f1[i])

    # Fixture 2: 4x4 VP8X + ALPH (C=1, F=0) + VP8 (108 bytes)
    var f2_bytes = _hex_to_bytes(
        "524946466400000057454250565038580a00000010000000030000030000414c50480e000000010f"
        + "f0c0ff8888f0868788fe87035650382030000000f001009d012a0400040001402625a00274ba01f8"
        + "00044c0000feec70dffd26cf136789b3e491ffcec1b12ed780000000"
    )
    var f2 = decode_webp(f2_bytes)
    assert_true(f2.valid, "Fixture 2 VP8X+ALPH+VP8 failed")
    assert_equal(f2.width, 4)
    assert_equal(f2.height, 4)
    for i in range(16):
        var a = Int((f2.pixels[i] >> 24) & 0xFF)
        assert_equal(a, 255 if i == 1 else 128)
        var r = Int((f2.pixels[i] >> 16) & 0xFF)
        var g = Int((f2.pixels[i] >> 8) & 0xFF)
        var b = Int(f2.pixels[i] & 0xFF)
        assert_true(r > 20 and r < 60)
        assert_true(g > 100 and g < 140)
        assert_true(b > 180 and b < 220)

    # Fixture 3: 32x32 VP8L generated by libwebp (lossless=1, method=6, 90 bytes)
    # Left half (x < 16) uses Predictor mode 9 (Average2(T, TR));
    # Right half (x >= 16) uses Predictor mode 10 (Average2(Average2(L, TL), Average2(T, TR))).
    var f3_bytes = _hex_to_bytes(
        "5249464652000000574542505650384c460000002f1fc0070001b16072377feb0422fa1f55f08401"
        + "4010ffc71e0c4421fa9fba444900344c0c149a12f4ef86de8da0a06d1b16f66f0281340411c07cc7"
        + "0418e3a5f57d9a56be00"
    )
    var f3 = decode_webp(f3_bytes)
    assert_true(f3.valid, "Fixture 3 libwebp VP8L Predictor 9/10 failed")
    assert_equal(f3.width, 32)
    assert_equal(f3.height, 32)
    var exp_f3 = List[UInt32](length=32 * 32, fill=0)
    for y in range(32):
        for x in range(32):
            var r: UInt32
            var g: UInt32
            var b: UInt32
            if y == 0:
                r = UInt32((x * 19 + 30) & 255)
                g = UInt32((x * 23 + 60) & 255)
                b = UInt32((x * 13 + 90) & 255)
            elif x == 0:
                r = UInt32((y * 17 + 40) & 255)
                g = UInt32((y * 29 + 70) & 255)
                b = UInt32((y * 11 + 100) & 255)
            else:
                var l = exp_f3[y * 32 + x - 1]
                var t = exp_f3[(y - 1) * 32 + x]
                var tl = exp_f3[(y - 1) * 32 + x - 1]
                var tr = exp_f3[y * 32] if x == 31 else exp_f3[(y - 1) * 32 + x + 1]
                var p = _ref_avg2(t, tr) if x < 16 else _ref_avg2(_ref_avg2(l, tl), _ref_avg2(t, tr))
                r = (p >> 16) & 0xFF
                g = (p >> 8) & 0xFF
                b = p & 0xFF
            exp_f3[y * 32 + x] = UInt32(0xFF000000) | (r << 16) | (g << 8) | b
    for i in range(32 * 32):
        assert_equal(f3.pixels[i], exp_f3[i])
    # Spot-check PIL/libwebp reference values and verify modes 9 & 10 differ from buggy formulas
    assert_equal(f3.pixels[0], UInt32(0xFF1E3C5A))
    assert_equal(f3.pixels[1 * 32 + 1], UInt32(0xFF3A5E6D))
    assert_equal(f3.pixels[1 * 32 + 16], UInt32(0xFF4BA828))
    assert_equal(f3.pixels[31 * 32 + 31], UInt32(0xFF578F75))
    assert_true(
        f3.pixels[1 * 32 + 1]
        != _ref_avg2(_ref_avg2(f3.pixels[1 * 32], f3.pixels[0]), _ref_avg2(f3.pixels[1], f3.pixels[2]))
    )
    assert_true(
        f3.pixels[1 * 32 + 16]
        != _ref_avg2(_ref_avg2(f3.pixels[1 * 32 + 15], f3.pixels[16]), _ref_avg2(f3.pixels[15], f3.pixels[17]))
    )


def test_vp8l_simple_and_auto_dispatch() raises:
    # 1x1 Simple-1 VP8L (alpha_is_used=0)
    var bw1 = _TestBitWriter()
    _write_vp8l_header(bw1, 1, 1, 0)
    bw1.write_bits(0, 1)  # no transforms
    bw1.write_bits(0, 1)  # no color cache
    bw1.write_bits(0, 1)  # no meta-huffman
    _write_simple_1(bw1, 0x34)  # G
    _write_simple_1(bw1, 0x12)  # R
    _write_simple_1(bw1, 0x56)  # B
    _write_simple_1(bw1, 0xFF)  # A
    _write_simple_1(bw1, 0)     # D
    var img1 = decode_image_auto(_wrap_single_chunk("VP8L", bw1.finish()), 4096)
    assert_true(img1.valid)
    assert_equal(img1.width, 1)
    assert_equal(img1.height, 1)
    assert_equal(img1.pixels[0], UInt32(0xFF123456))

    # 4x4 Simple-2 VP8L (alternating two colors)
    var bw2 = _TestBitWriter()
    _write_vp8l_header(bw2, 4, 4, 1)
    bw2.write_bits(0, 1)  # no transforms
    bw2.write_bits(0, 1)  # no color cache
    bw2.write_bits(0, 1)  # no meta-huffman
    _write_simple_2(bw2, 10, 200)   # G
    _write_simple_2(bw2, 30, 210)   # R
    _write_simple_2(bw2, 40, 220)   # B
    _write_simple_2(bw2, 128, 255)  # A
    _write_simple_1(bw2, 0)         # D
    for i in range(16):
        var bit = i & 1
        bw2.write_bits(bit, 1)  # G
        bw2.write_bits(bit, 1)  # R
        bw2.write_bits(bit, 1)  # B
        bw2.write_bits(bit, 1)  # A
    var img2 = decode_webp(_wrap_single_chunk("VP8L", bw2.finish()), 4096)
    assert_true(img2.valid)
    assert_equal(img2.width, 4)
    assert_equal(img2.height, 4)
    for i in range(16):
        assert_equal(img2.pixels[i], UInt32(0xFFD2C8DC) if (i & 1) == 1 else UInt32(0x801E0A28))


def test_vp8l_predictors_0_to_13() raises:
    # 16x8 image with PREDICTOR_TRANSFORM size_bits=2 (4x2 tiles)
    # Assign modes 0..13 across tiles; tile (0,0) has border pixels, modes 0..13 evaluated in interior!
    # Wait: use 8x4 tiles (size_bits=1 -> 16/2=8, 8/2=4 = 32 tiles) or 4x4 tiles (16x16, size_bits=2 -> 4x4=16 tiles)
    # Using 16x16 with size_bits=2 gives 4x4 = 16 tiles: tiles 4..15 + 1..3 cover all 14 modes!
    var bw = _TestBitWriter()
    _write_vp8l_header(bw, 16, 16, 1)
    bw.write_bits(1, 1)  # transform present
    bw.write_bits(0, 2)  # PREDICTOR_TRANSFORM
    bw.write_bits(0, 3)  # size_bits = 0 + 2 = 2 (4x4 blocks -> 4x4 subimage)
    bw.write_bits(0, 1)  # no cc in subimage
    var mode_syms: List[Int] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    _write_normal_with_cl0(bw, mode_syms, 4, use_rle16=True, use_has_max=True)
    _write_simple_1(bw, 0)    # R
    _write_simple_1(bw, 0)    # B
    _write_simple_1(bw, 255)  # A
    _write_simple_1(bw, 0)    # D
    var modes = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 11, 13]
    for i in range(16):
        bw.write_rev_bits(modes[i], 4)

    # Now no more transforms, no color cache, no meta-huffman for main 16x16 image
    bw.write_bits(0, 1)  # end transforms
    bw.write_bits(0, 1)  # no cc
    bw.write_bits(0, 1)  # no meta-huffman

    # Main image residuals: use 8-bit uniform codes for G,R,B,A so we can craft exact border & interior values!
    # Actually simpler: use Simple-2 for G, R, B, A so every pixel residual is fast to emit!
    # Let's give G in {0, 10}, R in {0, 11}, B in {0, 20}, A in {0, 255}
    _write_simple_2(bw, 0, 10)   # G
    _write_simple_2(bw, 0, 11)   # R
    _write_simple_2(bw, 0, 20)   # B
    _write_simple_2(bw, 0, 255)  # A
    _write_simple_1(bw, 0)       # D

    # Build expected pixels directly while writing residuals
    var exp_px = List[UInt32](length=256, fill=0)
    var m9_distinct = False
    var m10_distinct = False
    for y in range(16):
        for x in range(16):
            var i = y * 16 + x
            # Choose residual bit: seed row 0 & col 0 with distinct values so L != T != TL != TR!
            var gb = 1 if (y == 0 and (x & 1) == 0) or (x == 0 and (y & 1) == 1) else 0
            var rb = 1 if (y == 0 and (x % 3) == 0) or (x == 14 and y == 11) or (x == 9 and y == 7) or (x == 8 and y == 8) else 0
            var bb = 1 if (x == 0 and (y % 3) == 0) else 0
            var ab = 1 if (y == 0 and x == 1) else 0
            bw.write_bits(gb, 1)
            bw.write_bits(rb, 1)
            bw.write_bits(bb, 1)
            bw.write_bits(ab, 1)

            var res = (
                (UInt32(255 if ab == 1 else 0) << 24)
                | (UInt32(11 if rb == 1 else 0) << 16)
                | (UInt32(10 if gb == 1 else 0) << 8)
                | UInt32(20 if bb == 1 else 0)
            )
            var pred: UInt32
            if x == 0 and y == 0:
                pred = UInt32(0xFF000000)
            elif y == 0:
                pred = exp_px[i - 1]
            elif x == 0:
                pred = exp_px[i - 16]
            else:
                var m = modes[(y >> 2) * 4 + (x >> 2)]
                var l = exp_px[i - 1]
                var t = exp_px[i - 16]
                var tl = exp_px[i - 17]
                var tr = exp_px[y * 16] if x == 15 else exp_px[i - 15]
                if m == 0:
                    pred = UInt32(0xFF000000)
                elif m == 1:
                    pred = l
                elif m == 2:
                    pred = t
                elif m == 3:
                    pred = tr
                elif m == 4:
                    pred = tl
                elif m == 5:
                    pred = _ref_avg2(_ref_avg2(l, tr), t)
                elif m == 6:
                    pred = _ref_avg2(l, tl)
                elif m == 7:
                    pred = _ref_avg2(l, t)
                elif m == 8:
                    pred = _ref_avg2(tl, t)
                elif m == 9:
                    pred = _ref_avg2(t, tr)
                    if pred != _ref_avg2(_ref_avg2(l, tl), _ref_avg2(t, tr)):
                        m9_distinct = True
                elif m == 10:
                    pred = _ref_avg2(_ref_avg2(l, tl), _ref_avg2(t, tr))
                    if pred != _ref_avg2(_ref_avg2(l, t), _ref_avg2(tl, tr)):
                        m10_distinct = True
                elif m == 11:
                    pred = _ref_select(l, t, tl)
                elif m == 12:
                    pred = _ref_clamp_full(l, t, tl)
                else:
                    pred = _ref_clamp_half(l, t, tl)
            exp_px[i] = _ref_add_argb(res, pred)

    assert_true(m9_distinct and m10_distinct, "Mode 9/10 not distinct from buggy formulas")
    var img = decode_webp(_wrap_single_chunk("VP8L", bw.finish()), 4096)
    assert_true(img.valid, "Predictor 0..13 test failed")
    assert_equal(img.width, 16)
    assert_equal(img.height, 16)
    for i in range(256):
        assert_equal(img.pixels[i], exp_px[i])


def _ref_add_argb(a: UInt32, b: UInt32) -> UInt32:
    return (
        ((((a >> 24) & 0xFF) + ((b >> 24) & 0xFF)) & 0xFF) << 24
        | ((((a >> 16) & 0xFF) + ((b >> 16) & 0xFF)) & 0xFF) << 16
        | ((((a >> 8) & 0xFF) + ((b >> 8) & 0xFF)) & 0xFF) << 8
        | (((a & 0xFF) + (b & 0xFF)) & 0xFF)
    )


def _ref_avg2(a: UInt32, b: UInt32) -> UInt32:
    return (
        ((((a >> 24) & 0xFF) + ((b >> 24) & 0xFF)) >> 1) << 24
        | ((((a >> 16) & 0xFF) + ((b >> 16) & 0xFF)) >> 1) << 16
        | ((((a >> 8) & 0xFF) + ((b >> 8) & 0xFF)) >> 1) << 8
        | (((a & 0xFF) + (b & 0xFF)) >> 1)
    )


def _ref_select(l: UInt32, t: UInt32, tl: UInt32) -> UInt32:
    var pl = 0
    var pt = 0
    for sh in range(0, 32, 8):
        var lc = Int((l >> UInt32(sh)) & 0xFF)
        var tc = Int((t >> UInt32(sh)) & 0xFF)
        var tlc = Int((tl >> UInt32(sh)) & 0xFF)
        pl += tc - tlc if tc >= tlc else tlc - tc
        pt += lc - tlc if lc >= tlc else tlc - lc
    return l if pl < pt else t


def _ref_clamp_full(l: UInt32, t: UInt32, tl: UInt32) -> UInt32:
    var out = UInt32(0)
    for sh in range(0, 32, 8):
        var v = Int((l >> UInt32(sh)) & 0xFF) + Int((t >> UInt32(sh)) & 0xFF) - Int((tl >> UInt32(sh)) & 0xFF)
        out |= UInt32(max(0, min(255, v))) << UInt32(sh)
    return out


def _ref_clamp_half(l: UInt32, t: UInt32, tl: UInt32) -> UInt32:
    var avg = _ref_avg2(l, t)
    var out = UInt32(0)
    for sh in range(0, 32, 8):
        var a = Int((avg >> UInt32(sh)) & 0xFF)
        var b = Int((tl >> UInt32(sh)) & 0xFF)
        var d = a - b
        var h = d // 2 if d >= 0 else -((-d) // 2)
        out |= UInt32(max(0, min(255, a + h))) << UInt32(sh)
    return out


def test_vp8l_subtract_green_and_cross_color() raises:
    # 4x4 with SUBTRACT_GREEN (2) followed by CROSS_COLOR (1, size_bits=2 -> 1x1 block)
    # Inverse runs CROSS_COLOR first, then SUBTRACT_GREEN!
    # Choose g2r = -32 (0xE0), g2b = 48 (0x30), r2b = -16 (0xF0)
    var bw = _TestBitWriter()
    _write_vp8l_header(bw, 4, 4, 1)
    bw.write_bits(1, 1); bw.write_bits(2, 2)  # SUBTRACT_GREEN
    bw.write_bits(1, 1); bw.write_bits(1, 2); bw.write_bits(0, 3)  # CROSS_COLOR size_bits=2 -> 1x1
    # Subimage 1x1: B=g2r=0xE0, G=g2b=0x30, R=r2b=0xF0, A=0xFF
    bw.write_bits(0, 1)  # no cc
    _write_simple_1(bw, 0x30)
    _write_simple_1(bw, 0xF0)
    _write_simple_1(bw, 0xE0)
    _write_simple_1(bw, 0xFF)
    _write_simple_1(bw, 0)

    bw.write_bits(0, 1)  # end transforms
    bw.write_bits(0, 1)  # no cc
    bw.write_bits(0, 1)  # no meta-huffman

    # Main 4x4 coded pixels: G in {0x80 (-128), 0x20 (32)}, R in {10, 150}, B in {5, 40}, A=255
    _write_simple_2(bw, 0x20, 0x80)
    _write_simple_2(bw, 10, 150)
    _write_simple_2(bw, 5, 40)
    _write_simple_1(bw, 255)
    _write_simple_1(bw, 0)

    var exp_px = List[UInt32](length=16, fill=0)
    for i in range(16):
        var gb = i & 1
        var rb = (i >> 1) & 1
        var bb = (i >> 2) & 1
        bw.write_bits(gb, 1)
        bw.write_bits(rb, 1)
        bw.write_bits(bb, 1)
        var g = 0x80 if gb == 1 else 0x20
        var r = 150 if rb == 1 else 10
        var b = 40 if bb == 1 else 5
        # Inverse CROSS_COLOR:
        var g_s = g - 256 if g >= 128 else g
        var r_cc = (r + ((-32 * g_s) >> 5)) & 0xFF
        var r_s = r_cc - 256 if r_cc >= 128 else r_cc
        var b_cc = (b + ((48 * g_s) >> 5) + ((-16 * r_s) >> 5)) & 0xFF
        # Inverse SUBTRACT_GREEN:
        var r_fin = (r_cc + g) & 0xFF
        var b_fin = (b_cc + g) & 0xFF
        exp_px[i] = UInt32(0xFF000000) | (UInt32(r_fin) << 16) | (UInt32(g) << 8) | UInt32(b_fin)

    var img = decode_webp(_wrap_single_chunk("VP8L", bw.finish()), 4096)
    assert_true(img.valid, "SUBTRACT_GREEN + CROSS_COLOR failed")
    for i in range(16):
        assert_equal(img.pixels[i], exp_px[i])


def test_vp8l_color_indexing_all_widths() raises:
    # Test width_bits = 3 (cts=2, 11x3), 2 (cts=4, 7x3), 1 (cts=16, 5x3), 0 (cts=20, 6x3 + OOB index!)
    # 1. cts=2 (width_bits=3 -> 1bpp, packed_w = (11+7)//8 = 2)
    var bw3 = _TestBitWriter()
    _write_vp8l_header(bw3, 11, 3, 1)
    bw3.write_bits(1, 1); bw3.write_bits(3, 2); bw3.write_bits(1, 8)  # cts = 2
    bw3.write_bits(0, 1)  # no cc in palette
    _write_simple_2(bw3, 0x10, 0x20)  # pal G: [0x10, (0x10+0x20)=0x30]
    _write_simple_1(bw3, 0x40)        # pal R: [0x40, 0x80]
    _write_simple_1(bw3, 0x05)        # pal B: [0x05, 0x0A]
    _write_simple_2(bw3, 0x00, 0xFF)  # canonical: 0x00 -> code 0, 0xFF -> code 1
    _write_simple_1(bw3, 0)
    bw3.write_bits(0, 1); bw3.write_bits(1, 1)  # pal[0]: G=0x10, A=0xFF
    bw3.write_bits(1, 1); bw3.write_bits(0, 1)  # pal[1] (delta): G=0x20, A=0x00
    bw3.write_bits(0, 1); bw3.write_bits(0, 1); bw3.write_bits(0, 1)  # end tr, no cc, no meta
    _write_simple_1(bw3, 0xAA)  # G = 0b10101010 (alternating 0,1,0,1,0,1,0,1)
    _write_simple_1(bw3, 0)
    _write_simple_1(bw3, 0)
    _write_simple_1(bw3, 255)
    _write_simple_1(bw3, 0)
    var img3 = decode_webp(_wrap_single_chunk("VP8L", bw3.finish()), 4096)
    assert_true(img3.valid)
    assert_equal(img3.width, 11)
    assert_equal(img3.height, 3)
    for y in range(3):
        for x in range(11):
            var exp_c = UInt32(0xFF80300A) if (x & 1) == 1 else UInt32(0xFF401005)
            assert_equal(img3.pixels[y * 11 + x], exp_c)

    # 2. cts=4 (width_bits=2 -> 2bpp, 7x3 -> packed_w=2)
    var bw2 = _TestBitWriter()
    _write_vp8l_header(bw2, 7, 3, 1)
    bw2.write_bits(1, 1); bw2.write_bits(3, 2); bw2.write_bits(3, 8)  # cts = 4
    bw2.write_bits(0, 1)
    _write_simple_1(bw2, 10)  # pal G deltas: 10 -> 10,20,30,40
    _write_simple_1(bw2, 20)
    _write_simple_1(bw2, 30)
    _write_simple_1(bw2, 0)   # A=0 deltas -> pal[0]=0x00, or A=255 -> 0xFF, 0xFE, 0xFD, 0xFC
    _write_simple_1(bw2, 0)
    bw2.write_bits(0, 1); bw2.write_bits(0, 1); bw2.write_bits(0, 1)
    _write_simple_1(bw2, 0xE4)  # indices [0, 1, 2, 3]
    _write_simple_1(bw2, 0)
    _write_simple_1(bw2, 0)
    _write_simple_1(bw2, 255)
    _write_simple_1(bw2, 0)
    var img2 = decode_webp(_wrap_single_chunk("VP8L", bw2.finish()), 4096)
    assert_true(img2.valid)
    assert_equal(img2.width, 7)
    assert_equal(img2.height, 3)
    assert_equal(img2.pixels[0], UInt32(0x00140A1E))
    assert_equal(img2.pixels[3], UInt32(0x00502878))

    # 3. cts=16 (width_bits=1 -> 4bpp, 5x3 -> packed_w=3)
    var bw1 = _TestBitWriter()
    _write_vp8l_header(bw1, 5, 3, 1)
    bw1.write_bits(1, 1); bw1.write_bits(3, 2); bw1.write_bits(15, 8)  # cts = 16
    bw1.write_bits(0, 1)
    _write_simple_1(bw1, 1)
    _write_simple_1(bw1, 2)
    _write_simple_1(bw1, 3)
    _write_simple_2(bw1, 0, 255)
    _write_simple_1(bw1, 0)
    bw1.write_bits(1, 1)  # pal[0] A=255
    for _ in range(15):
        bw1.write_bits(0, 1)  # delta A=0
    bw1.write_bits(0, 1); bw1.write_bits(0, 1); bw1.write_bits(0, 1)
    _write_simple_1(bw1, 0xF0)  # low nibble=0 (pal[0]), high nibble=15 (pal[15])
    _write_simple_1(bw1, 0)
    _write_simple_1(bw1, 0)
    _write_simple_1(bw1, 255)
    _write_simple_1(bw1, 0)
    var img1 = decode_webp(_wrap_single_chunk("VP8L", bw1.finish()), 4096)
    assert_true(img1.valid)
    assert_equal(img1.pixels[0], UInt32(0xFF020103))
    assert_equal(img1.pixels[1], UInt32(0xFF201030))

    # 4. cts=20 (width_bits=0 -> 8bpp, 6x3, delta wrap mod 256 + OOB index 25 -> 0x00000000)
    var bw0 = _TestBitWriter()
    _write_vp8l_header(bw0, 6, 3, 1)
    bw0.write_bits(1, 1); bw0.write_bits(3, 2); bw0.write_bits(19, 8)  # cts = 20
    bw0.write_bits(0, 1)
    _write_simple_1(bw0, 200)  # delta 200 wraps mod 256!
    _write_simple_1(bw0, 10)
    _write_simple_1(bw0, 5)
    _write_simple_2(bw0, 0, 255)
    _write_simple_1(bw0, 0)
    bw0.write_bits(1, 1)
    for _ in range(19):
        bw0.write_bits(0, 1)
    bw0.write_bits(0, 1); bw0.write_bits(0, 1); bw0.write_bits(0, 1)
    _write_simple_2(bw0, 1, 25)  # idx 1 valid, idx 25 OOB (>= 20)
    _write_simple_1(bw0, 0)
    _write_simple_1(bw0, 0)
    _write_simple_1(bw0, 255)
    _write_simple_1(bw0, 0)
    for i in range(18):
        bw0.write_bits(1 if (i & 1) == 1 else 0, 1)
    var img0 = decode_webp(_wrap_single_chunk("VP8L", bw0.finish()), 4096)
    assert_true(img0.valid)
    assert_equal(img0.pixels[0], UInt32(0xFF14900A))  # (200+200)&0xFF = 144 (0x90)
    assert_equal(img0.pixels[1], UInt32(0x00000000))  # OOB palette index -> 0


def test_vp8l_color_cache_lz77_and_meta_huffman() raises:
    # 1. Color cache (cc_bits=4) + LZ77 overlap (dist=1, len=5) + 2D distance map (dc=1, 2, 102)
    # Image size 16x4 (total=64 pixels) so (8,1) distance (dx=8, dy=1 -> 8 + 16 = 24) is valid at idx >= 24!
    var bw = _TestBitWriter()
    _write_vp8l_header(bw, 16, 4, 1)
    bw.write_bits(0, 1)  # no transforms
    bw.write_bits(1, 1)  # use_cc = 1
    bw.write_bits(4, 4)  # cc_bits = 4 (16 cache slots)
    bw.write_bits(0, 1)  # no meta-huffman

    # Literal pixel 0: ARGB = 0xFF112233
    var p0 = UInt32(0xFF112233)
    var p0_hash = Int((UInt32(0x1E35A7BD) * p0) >> UInt32(32 - 4))
    var cache_sym = 280 + p0_hash

    # Active G symbols: 0x22 (literal), 256 (len=1), 258 (len=3), 260 (len=5), cache_sym
    # Write uniform 3-bit code over 8 symbols {0x22, 256, 258, 260, cache_sym, ...} padded up to 8
    var g_syms: List[Int] = [0x22, 256, 258, 260, cache_sym]
    # Ensure 8 distinct sorted symbols
    var extra = 0
    while len(g_syms) < 8:
        if extra != 0x22:
            g_syms.append(extra)
        extra += 1
    # Sort g_syms
    for i in range(len(g_syms)):
        for j in range(i + 1, len(g_syms)):
            if g_syms[j] < g_syms[i]:
                var tmp = g_syms[i]
                g_syms[i] = g_syms[j]
                g_syms[j] = tmp
    _write_normal_with_cl0(bw, g_syms, 3, use_rle16=False, use_has_max=True)

    # Canonical 3-bit MSB codes for sorted g_syms
    def _code_of(syms: List[Int], target: Int) -> Int:
        for idx in range(len(syms)):
            if syms[idx] == target:
                return idx
        return 0

    _write_simple_1(bw, 0x11)  # R
    _write_simple_1(bw, 0x33)  # B
    _write_simple_1(bw, 0xFF)  # A
    # Distance symbols: d=0 (dc=1 -> (0,1)=dist 16), d=1 (dc=2 -> (1,0)=dist 1), d=19 (dc=102 = 67 + 35 -> (8,1)=dist 24)
    # Wait: dc=102: eb = (dsym-2)>>1. For dsym=16: eb=7, base=1+(2<<7)=257. For dsym=14: eb=6, base=1+(2<<6)=129.
    # For dsym=12: eb=5, base=1+(2<<5)=65, so dsym=13 -> eb=5, base=1+(3<<5)=97, extra=4 -> 97+4+1 = 102!
    # Check _decode: dc = ((2 + (13 & 1)) << 5) + 4 + 1 = (3 << 5) + 5 = 96 + 5 = 101? Wait: 96+4+1=101! Need extra=5 -> 96+5+1=102!
    # Also test d=20 -> eb=9 -> base=513 for 1D distance? Here use dsym=0, 1, 13, 14 (4 symbols, 2-bit Normal)!
    var d_syms: List[Int] = [0, 1, 13, 14]
    _write_normal_with_cl0(bw, d_syms, 2, use_rle16=False, use_has_max=True)

    # Emit 64 pixels:
    # idx=0: literal p0
    bw.write_rev_bits(_code_of(g_syms, 0x22), 3)
    # idx=1..5 (len=5): LZ77 dist=1 (dc=2 -> dsym=1) overlap copy!
    bw.write_rev_bits(_code_of(g_syms, 260), 3)
    bw.write_bits(0, 1)         # extra bit for len=5 (260 has eb=1)
    bw.write_rev_bits(1, 2)  # dsym=1 (code 01)
    # idx=6: color cache hit!
    bw.write_rev_bits(_code_of(g_syms, cache_sym), 3)
    # idx=7..15 (9 pixels): 3 x len=3 with dist=1
    for _ in range(3):
        bw.write_rev_bits(_code_of(g_syms, 258), 3)
        bw.write_rev_bits(1, 2)
    # idx=16..20 (len=5): dc=1 -> (0,1) -> dist=16 (dsym=0)
    bw.write_rev_bits(_code_of(g_syms, 260), 3)
    bw.write_bits(0, 1)
    bw.write_rev_bits(0, 2)
    # idx=21..23 (len=3): dist=1
    bw.write_rev_bits(_code_of(g_syms, 258), 3)
    bw.write_rev_bits(1, 2)
    # idx=24 (len=1): dc=102 -> dsym=13 (code 10) + 5 bits extra=5 -> (8,1) -> dist = 8 + 16 = 24!
    bw.write_rev_bits(_code_of(g_syms, 256), 3)
    bw.write_rev_bits(2, 2)
    bw.write_bits(5, 5)
    # idx=25..63 (39 pixels): 7 x len=5 + 1 x len=3 + 1 x len=1 with dist=1
    for _ in range(7):
        bw.write_rev_bits(_code_of(g_syms, 260), 3)
        bw.write_bits(0, 1)
        bw.write_rev_bits(1, 2)
    bw.write_rev_bits(_code_of(g_syms, 258), 3)
    bw.write_rev_bits(1, 2)
    bw.write_rev_bits(_code_of(g_syms, 256), 3)
    bw.write_rev_bits(1, 2)

    var img = decode_webp(_wrap_single_chunk("VP8L", bw.finish()), 4096)
    assert_true(img.valid, "Color cache + LZ77 failed")
    assert_equal(img.width, 16)
    assert_equal(img.height, 4)
    for i in range(64):
        assert_equal(img.pixels[i], p0)

    # 2. Meta-Huffman (8x8, huffman_bits=2 -> 2x2 subimage) + Normal max_symbol RLE + Single-Leaf Normal code
    var bwm = _TestBitWriter()
    _write_vp8l_header(bwm, 8, 8, 1)
    bwm.write_bits(0, 1)  # no transforms
    bwm.write_bits(0, 1)  # no cc
    bwm.write_bits(1, 1)  # use_meta = 1
    bwm.write_bits(0, 3)  # huff_bits = 2 -> 2x2 meta image (4 pixels)
    bwm.write_bits(0, 1)  # no cc in meta image
    _write_simple_2(bwm, 0, 1)  # G in {0, 1} (group IDs 0 and 1!)
    _write_simple_1(bwm, 0)
    _write_simple_1(bwm, 0)
    _write_simple_1(bwm, 255)
    _write_simple_1(bwm, 0)
    bwm.write_bits(0, 1)  # (0,0) -> group 0
    bwm.write_bits(1, 1)  # (1,0) -> group 1
    bwm.write_bits(1, 1)  # (0,1) -> group 1
    bwm.write_bits(0, 1)  # (1,1) -> group 0

    # Group 0: Normal with has_max + RLE 16/17/18 on G, single-leaf Normal on R/B/A/D
    var g0_syms: List[Int] = [0, 1, 2, 3, 4, 5, 100, 200]
    _write_normal_with_cl0(bwm, g0_syms, 3, use_rle16=True, use_has_max=True)
    _write_normal_single_leaf(bwm, 10)   # R = 10
    _write_normal_single_leaf(bwm, 20)   # B = 20
    _write_normal_single_leaf(bwm, 255)  # A = 255
    _write_normal_single_leaf(bwm, 0)    # D

    # Group 1: Single-leaf Normal codes for everything (0 bits consumed per pixel!)
    _write_normal_single_leaf(bwm, 77)   # G = 77
    _write_normal_single_leaf(bwm, 88)   # R = 88
    _write_normal_single_leaf(bwm, 99)   # B = 99
    _write_normal_single_leaf(bwm, 128)  # A = 128
    _write_normal_single_leaf(bwm, 0)    # D

    for y in range(8):
        for x in range(8):
            var gi = ((x >> 2) ^ (y >> 2)) & 1
            if gi == 0:
                bwm.write_rev_bits(6, 3)  # symbol 100 (index 6 in g0_syms)
    var imgm = decode_webp(_wrap_single_chunk("VP8L", bwm.finish()), 4096)
    assert_true(imgm.valid, "Meta-Huffman + single-leaf Normal failed")
    assert_equal(imgm.pixels[0], UInt32(0xFF0A6414))          # (0,0) group 0: A=255, R=10, G=100, B=20
    assert_equal(imgm.pixels[4], UInt32(0x80584D63))          # (4,0) group 1: A=128, R=88, G=77, B=99
    assert_equal(imgm.pixels[4 * 8 + 0], UInt32(0x80584D63))  # (0,4) group 1
    assert_equal(imgm.pixels[4 * 8 + 4], UInt32(0xFF0A6414))  # (4,4) group 0


def test_vp8x_alph_all_filters_and_metadata() raises:
    # Reuse valid 4x4 VP8 frame from Fixture 2 (RGB ~ (40,120,200))
    var vp8_payload = _hex_to_bytes(
        "f001009d012a0400040001402625a00274ba01f800044c0000feec70dffd26cf136789b3e491ffce"
        + "c1b12ed780000000"
    )
    var vp8x_payload = List[UInt8](length=10, fill=0)
    vp8x_payload[0] = 0x38  # ICCP + Alpha + EXIF
    vp8x_payload[4] = 3     # w - 1 = 3 -> 4
    vp8x_payload[7] = 3     # h - 1 = 3 -> 4

    # 1. VP8X + ICCP + VP8L + EXIF (metadata skipping + inline alpha)
    var bw_l = _TestBitWriter()
    _write_vp8l_header(bw_l, 4, 4, 1)
    bw_l.write_bits(0, 1); bw_l.write_bits(0, 1); bw_l.write_bits(0, 1)
    _write_simple_1(bw_l, 50)
    _write_simple_1(bw_l, 60)
    _write_simple_1(bw_l, 70)
    _write_simple_1(bw_l, 123)
    _write_simple_1(bw_l, 0)
    var body_meta = List[UInt8]()
    var iccp_bytes: List[UInt8] = [1, 2, 3, 4, 5]
    var exif_bytes: List[UInt8] = [9, 8, 7]
    _append_chunk(body_meta, "VP8X", vp8x_payload)
    _append_chunk(body_meta, "ICCP", iccp_bytes)  # odd size -> padded
    _append_chunk(body_meta, "VP8L", bw_l.finish())
    _append_chunk(body_meta, "EXIF", exif_bytes)
    var img_meta = decode_webp(_wrap_riff_chunks(body_meta), 4096)
    assert_true(img_meta.valid)
    assert_equal(img_meta.pixels[0], UInt32(0x7B3C3246))

    # 2. VP8X + ALPH (C=0 raw) for F = 0, 1, 2, 3 including (0,0), (x,0), (0,y) border rules
    var target_alpha = [
        10, 20, 30, 40,
        50, 60, 70, 80,
        90, 100, 110, 120,
        130, 140, 150, 160,
    ]
    for fmode in range(4):
        var alph_raw = List[UInt8](capacity=17)
        alph_raw.append(UInt8(fmode << 2))  # C=0, F=fmode
        for y in range(4):
            for x in range(4):
                var i = y * 4 + x
                var pred = 0
                if fmode == 1:
                    if x == 0 and y == 0:
                        pred = 0
                    elif x == 0:
                        pred = target_alpha[(y - 1) * 4]
                    else:
                        pred = target_alpha[i - 1]
                elif fmode == 2:
                    if x == 0 and y == 0:
                        pred = 0
                    elif y == 0:
                        pred = target_alpha[x - 1]
                    else:
                        pred = target_alpha[i - 4]
                elif fmode == 3:
                    if x == 0 and y == 0:
                        pred = 0
                    elif y == 0:
                        pred = target_alpha[x - 1]
                    elif x == 0:
                        pred = target_alpha[(y - 1) * 4]
                    else:
                        pred = max(0, min(255, target_alpha[i - 1] + target_alpha[i - 4] - target_alpha[i - 5]))
                alph_raw.append(UInt8((target_alpha[i] - pred) & 0xFF))
        var body_a = List[UInt8]()
        _append_chunk(body_a, "VP8X", vp8x_payload)
        _append_chunk(body_a, "ALPH", alph_raw)
        _append_chunk(body_a, "VP8 ", vp8_payload)
        var img_a = decode_webp(_wrap_riff_chunks(body_a), 4096)
        assert_true(img_a.valid, "ALPH C=0 failed")
        for i in range(16):
            assert_equal(Int((img_a.pixels[i] >> 24) & 0xFF), target_alpha[i])

    # 3. VP8X + ALPH (C=1 headerless VP8L, F=3) + VP8
    var bw_a = _TestBitWriter()
    bw_a.write_bits(0, 1); bw_a.write_bits(0, 1); bw_a.write_bits(0, 1)  # no header!
    _write_simple_1(bw_a, 10)  # constant delta 10 in green channel
    _write_simple_1(bw_a, 0)
    _write_simple_1(bw_a, 0)
    _write_simple_1(bw_a, 255)
    _write_simple_1(bw_a, 0)
    var alph_comp = List[UInt8]()
    alph_comp.append(UInt8(1 | (3 << 2)))  # C=1, F=3
    var comp_bytes = bw_a.finish()
    for i in range(len(comp_bytes)):
        alph_comp.append(comp_bytes[i])
    var body_ac = List[UInt8]()
    _append_chunk(body_ac, "VP8X", vp8x_payload)
    _append_chunk(body_ac, "ALPH", alph_comp)
    _append_chunk(body_ac, "VP8 ", vp8_payload)
    var img_ac = decode_webp(_wrap_riff_chunks(body_ac), 4096)
    assert_true(img_ac.valid, "ALPH C=1 F=3 failed")
    assert_equal(Int((img_ac.pixels[0] >> 24) & 0xFF), 10)
    assert_equal(Int((img_ac.pixels[1] >> 24) & 0xFF), 20)
    assert_equal(Int((img_ac.pixels[4] >> 24) & 0xFF), 20)
    assert_equal(Int((img_ac.pixels[5] >> 24) & 0xFF), 40)


def test_malformed_and_adversarial_inputs() raises:
    # 1. Bad magic / short / maximum_size <= 0
    var bad_short: List[UInt8] = [1, 2, 3]
    assert_false(is_webp_magic(bad_short))
    assert_false(decode_webp(bad_short).valid)
    var valid_1x1 = _TestBitWriter()
    _write_vp8l_header(valid_1x1, 1, 1, 0)
    valid_1x1.write_bits(0, 1); valid_1x1.write_bits(0, 1); valid_1x1.write_bits(0, 1)
    _write_simple_1(valid_1x1, 0); _write_simple_1(valid_1x1, 0); _write_simple_1(valid_1x1, 0)
    _write_simple_1(valid_1x1, 255); _write_simple_1(valid_1x1, 0)
    var good_bytes = _wrap_single_chunk("VP8L", valid_1x1.finish())
    assert_false(decode_webp(good_bytes, 0).valid)
    assert_false(decode_webp(good_bytes, -5).valid)

    # 2. Truncated RIFF & huge chunk_size (0xFFFFFFFF)
    var trunc = good_bytes.copy()
    _ = trunc.pop()
    assert_false(decode_webp(trunc).valid)
    var overflow_chunk = good_bytes.copy()
    overflow_chunk[16] = 0xFF; overflow_chunk[17] = 0xFF; overflow_chunk[18] = 0xFF; overflow_chunk[19] = 0xFF
    assert_false(decode_webp(overflow_chunk).valid)

    # 3. VP8X Anim flag (0x02) & oversized canvas (> 16384 and > 67M px)
    var anim_x = List[UInt8](length=10, fill=0)
    anim_x[0] = 0x02; anim_x[4] = 3; anim_x[7] = 3
    assert_false(decode_webp(_wrap_single_chunk("VP8X", anim_x)).valid)

    var big_w = List[UInt8](length=10, fill=0)
    big_w[4] = 0x00; big_w[5] = 0x40; big_w[6] = 0x00  # 16385 - 1 = 16384 (0x4000)
    assert_false(decode_webp(_wrap_single_chunk("VP8X", big_w)).valid)

    var big_px = List[UInt8](length=10, fill=0)
    big_px[4] = 0xFF; big_px[5] = 0x3F; big_px[6] = 0x00  # 16384
    big_px[7] = 0xFF; big_px[8] = 0x3F; big_px[9] = 0x00  # 16384 -> 268M px > 67M
    assert_false(decode_webp(_wrap_single_chunk("VP8X", big_px)).valid)

    # 4. VP8L bad signature (0x2E), bad version (1), duplicate transform, cc_bits=0 / 12
    var bad_sig = good_bytes.copy()
    bad_sig[20] = 0x2E
    assert_false(decode_webp(bad_sig).valid)

    var bw_ver = _TestBitWriter()
    bw_ver.write_bits(0x2F, 8); bw_ver.write_bits(0, 14); bw_ver.write_bits(0, 14)
    bw_ver.write_bits(0, 1); bw_ver.write_bits(1, 3)  # version = 1
    assert_false(decode_webp(_wrap_single_chunk("VP8L", bw_ver.finish())).valid)

    var bw_dup = _TestBitWriter()
    _write_vp8l_header(bw_dup, 4, 4, 1)
    bw_dup.write_bits(1, 1); bw_dup.write_bits(2, 2)  # SUBTRACT_GREEN
    bw_dup.write_bits(1, 1); bw_dup.write_bits(2, 2)  # duplicate SUBTRACT_GREEN
    assert_false(decode_webp(_wrap_single_chunk("VP8L", bw_dup.finish())).valid)

    var bw_cc0 = _TestBitWriter()
    _write_vp8l_header(bw_cc0, 4, 4, 1)
    bw_cc0.write_bits(0, 1); bw_cc0.write_bits(1, 1); bw_cc0.write_bits(0, 4)  # cc_bits=0
    assert_false(decode_webp(_wrap_single_chunk("VP8L", bw_cc0.finish())).valid)

    var bw_cc12 = _TestBitWriter()
    _write_vp8l_header(bw_cc12, 4, 4, 1)
    bw_cc12.write_bits(0, 1); bw_cc12.write_bits(1, 1); bw_cc12.write_bits(12, 4)  # cc_bits=12
    assert_false(decode_webp(_wrap_single_chunk("VP8L", bw_cc12.finish())).valid)

    # 5. Incomplete / oversubscribed Huffman tree (Kraft != 32768)
    var bw_kraft = _TestBitWriter()
    _write_vp8l_header(bw_kraft, 1, 1, 0)
    bw_kraft.write_bits(0, 1); bw_kraft.write_bits(0, 1); bw_kraft.write_bits(0, 1)
    bw_kraft.write_bits(0, 1); bw_kraft.write_bits(0, 4)  # normal cl_huff with 4 cl_lens all 2 -> wait make cl_lens incomplete!
    bw_kraft.write_bits(3, 3); bw_kraft.write_bits(3, 3); bw_kraft.write_bits(0, 3); bw_kraft.write_bits(0, 3)
    assert_false(decode_webp(_wrap_single_chunk("VP8L", bw_kraft.finish())).valid)

    # 6. LZ77 dist > idx & ALPH C=2 & truncated ALPH C=0
    var bw_lz = _TestBitWriter()
    _write_vp8l_header(bw_lz, 2, 2, 1)
    bw_lz.write_bits(0, 1); bw_lz.write_bits(0, 1); bw_lz.write_bits(0, 1)
    _write_normal_single_leaf(bw_lz, 256)  # length=1 at idx=0
    _write_simple_1(bw_lz, 0); _write_simple_1(bw_lz, 0); _write_simple_1(bw_lz, 255)
    _write_simple_1(bw_lz, 1)    # dc=2 -> dist=1 at idx=0 (> idx!)
    assert_false(decode_webp(_wrap_single_chunk("VP8L", bw_lz.finish())).valid)

    var vp8x_4 = List[UInt8](length=10, fill=0)
    vp8x_4[0] = 0x10; vp8x_4[4] = 3; vp8x_4[7] = 3
    var vp8_4 = _hex_to_bytes("f001009d012a0400040001402625a00274ba01f800044c0000feec70dffd26cf136789b3e491ffcec1b12ed780000000")
    var body_c2 = List[UInt8]()
    var alph_c2: List[UInt8] = [2, 0]
    _append_chunk(body_c2, "VP8X", vp8x_4)
    _append_chunk(body_c2, "ALPH", alph_c2)  # C=2 invalid
    _append_chunk(body_c2, "VP8 ", vp8_4)
    assert_false(decode_webp(_wrap_riff_chunks(body_c2)).valid)

    var body_atrunc = List[UInt8]()
    var alph_trunc: List[UInt8] = [0, 1, 2, 3]
    _append_chunk(body_atrunc, "VP8X", vp8x_4)
    _append_chunk(body_atrunc, "ALPH", alph_trunc)  # C=0 truncated (needs 1+16)
    _append_chunk(body_atrunc, "VP8 ", vp8_4)
    assert_false(decode_webp(_wrap_riff_chunks(body_atrunc)).valid)

    # 7. Corrupt VP8 interframe (bit 0 = 1), bad start code, reserved version > 3, show_frame == 0
    var bad_vp8 = vp8_4.copy()
    bad_vp8[0] = bad_vp8[0] | 1
    assert_false(decode_webp(_wrap_single_chunk("VP8 ", bad_vp8)).valid)
    var bad_sc = vp8_4.copy()
    bad_sc[3] = 0x00
    assert_false(decode_webp(_wrap_single_chunk("VP8 ", bad_sc)).valid)
    var bad_ver_vp8 = vp8_4.copy()
    bad_ver_vp8[0] = bad_ver_vp8[0] | 0x08  # version = 4 (> 3)
    assert_false(decode_webp(_wrap_single_chunk("VP8 ", bad_ver_vp8)).valid)
    var bad_show_vp8 = vp8_4.copy()
    bad_show_vp8[0] = bad_show_vp8[0] & 0xEF  # show_frame = 0
    assert_false(decode_webp(_wrap_single_chunk("VP8 ", bad_show_vp8)).valid)

    # 8. nz_count == 0 in VP8L prefix trees:
    #    (a) All-zero code-length tree (cl_lens=[0,0,0,0]), incl. 40-byte 16384x4096 amplification pattern
    var tiny_zero_cl_16k = _hex_to_bytes(
        "5249464620000000574542505650384c140000002fffffff03"
        + "000000000000000000000000000000"
    )
    assert_equal(len(tiny_zero_cl_16k), 40)
    assert_false(decode_webp(tiny_zero_cl_16k, 4096).valid)

    var bw_zcl = _TestBitWriter()
    _write_vp8l_header(bw_zcl, 1, 1, 0)
    bw_zcl.write_bits(0, 1); bw_zcl.write_bits(0, 1); bw_zcl.write_bits(0, 1)
    bw_zcl.write_bits(0, 1); bw_zcl.write_bits(0, 4)  # normal cl_huff, num_cl=4
    bw_zcl.write_bits(0, 3); bw_zcl.write_bits(0, 3); bw_zcl.write_bits(0, 3); bw_zcl.write_bits(0, 3)
    assert_false(decode_webp(_wrap_single_chunk("VP8L", bw_zcl.finish())).valid)

    #    (b) Valid cl_huff ({17: 1, 0: 1}) producing an all-zero symbol-length tree (nz_count == 0)
    var bw_zsym = _TestBitWriter()
    _write_vp8l_header(bw_zsym, 1, 1, 0)
    bw_zsym.write_bits(0, 1); bw_zsym.write_bits(0, 1); bw_zsym.write_bits(0, 1)
    bw_zsym.write_bits(0, 1); bw_zsym.write_bits(0, 4)  # normal cl_huff, num_cl=4 (order: 17, 18, 0, 1)
    bw_zsym.write_bits(1, 3); bw_zsym.write_bits(0, 3); bw_zsym.write_bits(1, 3); bw_zsym.write_bits(0, 3)
    bw_zsym.write_bits(1, 1); bw_zsym.write_bits(0, 3); bw_zsym.write_bits(0, 2)  # has_max=1, max_sym=2
    bw_zsym.write_bits(0, 1); bw_zsym.write_bits(0, 1)  # sym[0]=0, sym[1]=0 (all lengths 0)
    assert_false(decode_webp(_wrap_single_chunk("VP8L", bw_zsym.finish())).valid)

    # 9. Invalid VP8X + ALPH + VP8L (and VP8X + VP8L + ALPH) combinations
    var bw_l4 = _TestBitWriter()
    _write_vp8l_header(bw_l4, 4, 4, 1)
    bw_l4.write_bits(0, 1); bw_l4.write_bits(0, 1); bw_l4.write_bits(0, 1)
    _write_simple_1(bw_l4, 10); _write_simple_1(bw_l4, 20); _write_simple_1(bw_l4, 30)
    _write_simple_1(bw_l4, 255); _write_simple_1(bw_l4, 0)
    var vp8l_4_bytes = bw_l4.finish()
    var alph_raw_4 = List[UInt8](length=17, fill=0)
    var body_xal = List[UInt8]()
    _append_chunk(body_xal, "VP8X", vp8x_4)
    _append_chunk(body_xal, "ALPH", alph_raw_4)
    _append_chunk(body_xal, "VP8L", vp8l_4_bytes)
    assert_false(decode_webp(_wrap_riff_chunks(body_xal)).valid)
    var body_xla = List[UInt8]()
    _append_chunk(body_xla, "VP8X", vp8x_4)
    _append_chunk(body_xla, "VP8L", vp8l_4_bytes)
    _append_chunk(body_xla, "ALPH", alph_raw_4)
    assert_false(decode_webp(_wrap_riff_chunks(body_xla)).valid)


def main() raises:
    print("[RUN] test_vp8l_simple_and_auto_dispatch")
    test_vp8l_simple_and_auto_dispatch()
    print("[RUN] test_vp8l_predictors_0_to_13")
    test_vp8l_predictors_0_to_13()
    print("[RUN] test_vp8l_subtract_green_and_cross_color")
    test_vp8l_subtract_green_and_cross_color()
    print("[RUN] test_vp8l_color_indexing_all_widths")
    test_vp8l_color_indexing_all_widths()
    print("[RUN] test_vp8l_color_cache_lz77_and_meta_huffman")
    test_vp8l_color_cache_lz77_and_meta_huffman()
    print("[RUN] test_vp8x_alph_all_filters_and_metadata")
    test_vp8x_alph_all_filters_and_metadata()
    print("[RUN] test_malformed_and_adversarial_inputs")
    test_malformed_and_adversarial_inputs()
    print("[RUN] test_libwebp_verified_hex_fixtures")
    test_libwebp_verified_hex_fixtures()
    print("[RUN] test_real_b3dm_and_art_gallery_webp")
    test_real_b3dm_and_art_gallery_webp()
    print("[PASS] test_flint_v5_r1_webp (VP8, VP8L, VP8X/ALPH, real .b3dm & art_gallery)")
