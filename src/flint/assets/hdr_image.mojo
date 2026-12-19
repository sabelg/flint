"""Phase 2 (`V17`): Pure-Mojo Radiance `.hdr` (`RGBE`) & OpenEXR `.exr` (`FP16`/`FP32`) Codec (`hdr_image.mojo`).

Replaces external C/C++ `OpenEXR`, `tinyexr`, and `stb_image` HDR loaders with 100%
pure Mojo 1.2 encoders and decoders for:
  1. Greg Ward Radiance `.hdr` (`#?RADIANCE` / `#?RGBE`, adaptive 4-channel RLE & flat scanlines).
  2. ILM OpenEXR v2 `.exr` (`magic = 0x01312F76`, `HALF` 16-bit & `FLOAT` 32-bit channels,
     `NO_COMPRESSION = 0`, `ZIPS_COMPRESSION = 2`, and `ZIP_COMPRESSION = 3` with OpenEXR
     predictor + even/odd byte-interleave reconstruction).
  3. Equirectangular `2:1` HDRI panorama bilinear sampler feeding `aaa_ibl.mojo` (`BC6H` + `SH9`).
"""
from std.math import atan2, cos, exp, exp2, floor, isfinite, isnan, log, log2, max, min, sin, sqrt
from std.memory import bitcast
from flint.core.math import Vec3
from flint.assets.bc_compress import f32_to_uf16_bits, uf16_bits_to_f32
from flint.assets.image import inflate_zlib
from flint.core.detmath import det_acos


comptime EXR_MAX_FINITE_HDR: Float32 = 1.0e12


@always_inline
def _sanitize_hdr_sample_val(v: Float32) -> Float64:
    if isnan(v) or v <= Float32(0.0):
        return 0.0
    if not isfinite(v):
        return Float64(EXR_MAX_FINITE_HDR)
    return Float64(v)


struct HdrImage(Copyable, Movable):
    var valid: Bool
    var width: Int
    var height: Int
    var pixels: List[Vec3]
    var alpha: List[Float32]
    var has_alpha: Bool
    var chromaticities_adapted: Bool

    def __init__(out self):
        self.valid = False
        self.width = 0
        self.height = 0
        self.pixels = List[Vec3]()
        self.alpha = List[Float32]()
        self.has_alpha = False
        self.chromaticities_adapted = False

    def sample_equirect(self, dir_unit: Vec3) -> Vec3:
        """Samples a `2:1` latitude-longitude HDRI environment map at unit world direction `dir_unit`."""
        if (
            not self.valid
            or self.width <= 0
            or self.height <= 0
            or len(self.pixels) < self.width * self.height
            or not isfinite(dir_unit.x)
            or not isfinite(dir_unit.y)
            or not isfinite(dir_unit.z)
        ):
            return Vec3(0.0, 0.0, 0.0)
        var d = dir_unit.normalized()
        var phi = atan2(d.z, d.x)  # [-pi .. +pi]
        var theta = det_acos(max(Float32(-1.0), min(Float32(1.0), d.y)))  # [0 (zenith) .. pi (nadir)]
        var u = phi * Float32(0.159154943) + Float32(0.5)
        u = u - floor(u)
        var v = max(Float32(0.0), min(Float32(1.0), theta * Float32(0.318309886)))

        var fx = u * Float32(self.width) - Float32(0.5)
        var fy = v * Float32(self.height) - Float32(0.5)
        if not isfinite(fx) or not isfinite(fy):
            return Vec3(0.0, 0.0, 0.0)
        var x0_raw = Int(floor(fx))
        var y0 = max(0, min(self.height - 1, Int(floor(fy))))
        var y1 = max(0, min(self.height - 1, y0 + 1))
        var tx = Float64(max(Float32(0.0), min(Float32(1.0), fx - Float32(x0_raw))))
        var ty = Float64(max(Float32(0.0), min(Float32(1.0), fy - Float32(Int(floor(fy))))))

        var x0 = x0_raw % self.width
        if x0 < 0:
            x0 += self.width
        var x1 = (x0 + 1) % self.width

        var c00 = self.pixels[y0 * self.width + x0]
        var c10 = self.pixels[y0 * self.width + x1]
        var c01 = self.pixels[y1 * self.width + x0]
        var c11 = self.pixels[y1 * self.width + x1]
        var w00 = (1.0 - tx) * (1.0 - ty)
        var w10 = tx * (1.0 - ty)
        var w01 = (1.0 - tx) * ty
        var w11 = tx * ty
        var rx = (
            _sanitize_hdr_sample_val(c00.x) * w00
            + _sanitize_hdr_sample_val(c10.x) * w10
            + _sanitize_hdr_sample_val(c01.x) * w01
            + _sanitize_hdr_sample_val(c11.x) * w11
        )
        var ry = (
            _sanitize_hdr_sample_val(c00.y) * w00
            + _sanitize_hdr_sample_val(c10.y) * w10
            + _sanitize_hdr_sample_val(c01.y) * w01
            + _sanitize_hdr_sample_val(c11.y) * w11
        )
        var rz = (
            _sanitize_hdr_sample_val(c00.z) * w00
            + _sanitize_hdr_sample_val(c10.z) * w10
            + _sanitize_hdr_sample_val(c01.z) * w01
            + _sanitize_hdr_sample_val(c11.z) * w11
        )
        var out_x = Float32(rx)
        var out_y = Float32(ry)
        var out_z = Float32(rz)
        return Vec3(
            out_x if isfinite(out_x) else EXR_MAX_FINITE_HDR,
            out_y if isfinite(out_y) else EXR_MAX_FINITE_HDR,
            out_z if isfinite(out_z) else EXR_MAX_FINITE_HDR,
        )


# ============================================================================
# IEEE-754 Signed Half-Float (`F16`) Helpers for OpenEXR
# ============================================================================

@always_inline
def _f16_signed_to_f32(h: Int) -> Float32:
    var sign = Float32(-1.0) if ((h & 0x8000) != 0) else Float32(1.0)
    return sign * uf16_bits_to_f32(h & 0x7FFF)


@always_inline
def _f32_to_f16_signed(v: Float32) -> Int:
    if v < Float32(0.0):
        return 0x8000 | f32_to_uf16_bits(-v)
    return f32_to_uf16_bits(v)


@always_inline
def _le_i32(data: List[UInt8], off: Int) -> Int:
    var u = (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << 8)
        | (UInt32(data[off + 2]) << 16)
        | (UInt32(data[off + 3]) << 24)
    )
    return Int(bitcast[DType.int32](u))


@always_inline
def _le_u64(data: List[UInt8], off: Int) -> Int:
    var u: UInt64 = 0
    for b in range(8):
        u |= UInt64(data[off + b]) << UInt64(b * 8)
    return Int(u)


@always_inline
def _put_le_u32(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))
    out.append(UInt8((v >> 16) & 0xFF))
    out.append(UInt8((v >> 24) & 0xFF))


@always_inline
def _put_le_u64(mut out: List[UInt8], v: UInt64):
    for b in range(8):
        out.append(UInt8((v >> UInt64(b * 8)) & 0xFF))


def _put_cstr(mut out: List[UInt8], s: String):
    var b = s.as_bytes()
    for i in range(len(b)):
        out.append(b[i])
    out.append(0)


def _read_cstr(data: List[UInt8], start: Int, max_end: Int) -> Tuple[String, Int]:
    var bytes = List[UInt8]()
    var p = start
    while p < max_end:
        var ch = data[p]
        p += 1
        if ch == 0:
            return (String(unsafe_from_utf8=bytes), p)
        bytes.append(ch)
    return (String(unsafe_from_utf8=bytes), p)


# ============================================================================
# 1. Radiance `.hdr` (`RGBE`) Encoder & Decoder
# ============================================================================

@always_inline
def _float3_to_rgbe(c: Vec3) -> Tuple[UInt8, UInt8, UInt8, UInt8]:
    var r = Float32(0.0) if (isnan(c.x) or c.x <= Float32(0.0)) else c.x
    var g = Float32(0.0) if (isnan(c.y) or c.y <= Float32(0.0)) else c.y
    var b = Float32(0.0) if (isnan(c.z) or c.z <= Float32(0.0)) else c.z
    var v = max(r, max(g, b))
    if v < Float32(1e-32):
        return (UInt8(0), UInt8(0), UInt8(0), UInt8(0))
    comptime _MAX_RGBE_EXP_VAL: Float32 = 1.7014118e38  # 2^127
    var exp_i: Int
    if not isfinite(v) or v >= _MAX_RGBE_EXP_VAL:
        exp_i = 127
    else:
        exp_i = Int(floor(log2(v))) + 1
        if exp_i <= -128:
            return (UInt8(0), UInt8(0), UInt8(0), UInt8(0))
        if exp_i > 127:
            exp_i = 127
    var scale = Float32(256.0) / exp2(Float32(exp_i))
    var rb = UInt8(255) if (not isfinite(r) or r >= _MAX_RGBE_EXP_VAL) else UInt8(max(0, min(255, Int(r * scale))))
    var gb = UInt8(255) if (not isfinite(g) or g >= _MAX_RGBE_EXP_VAL) else UInt8(max(0, min(255, Int(g * scale))))
    var bb = UInt8(255) if (not isfinite(b) or b >= _MAX_RGBE_EXP_VAL) else UInt8(max(0, min(255, Int(b * scale))))
    return (rb, gb, bb, UInt8(exp_i + 128))


@always_inline
def _rgbe_to_float3(r: UInt8, g: UInt8, b: UInt8, e: UInt8) -> Vec3:
    if e == 0:
        return Vec3(0.0, 0.0, 0.0)
    var scale = exp2(Float32(Int(e) - 136))
    return Vec3(
        (Float32(r) + Float32(0.5)) * scale,
        (Float32(g) + Float32(0.5)) * scale,
        (Float32(b) + Float32(0.5)) * scale,
    )


def _encode_rle_channel(chan: List[UInt8], mut out: List[UInt8]):
    var n = len(chan)
    var cur = 0
    while cur < n:
        # Check for a run of >= 4 identical bytes
        var run_start = cur
        var run_len = 1
        while run_start + run_len < n and run_len < 127 and chan[run_start + run_len] == chan[run_start]:
            run_len += 1
        if run_len >= 4:
            out.append(UInt8(128 + run_len))
            out.append(chan[run_start])
            cur += run_len
        else:
            # Emit non-run literal span until a 4-byte run appears or 128 bytes reached
            var lit_end = cur + 1
            while lit_end < n and (lit_end - cur) < 128:
                var rl = 1
                while lit_end + rl < n and rl < 4 and chan[lit_end + rl] == chan[lit_end]:
                    rl += 1
                if rl >= 4:
                    break
                lit_end += 1
            var lit_cnt = lit_end - cur
            out.append(UInt8(lit_cnt))
            for k in range(lit_cnt):
                out.append(chan[cur + k])
            cur = lit_end


def encode_radiance_hdr(pixels: List[Vec3], width: Int, height: Int) -> List[UInt8]:
    """Encodes linear HDR `Vec3` pixels into a standard Radiance `.hdr` (`32-bit_rle_rgbe`) byte stream."""
    var out = List[UInt8]()
    if width <= 0 or height <= 0 or width > Int.MAX // height or len(pixels) < width * height:
        return out^
    var hdr_txt = "#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y " + String(height) + " +X " + String(width) + "\n"
    var hb = hdr_txt.as_bytes()
    for i in range(len(hb)):
        out.append(hb[i])

    var use_rle = width >= 8 and width <= 0x7FFF
    var ch_r = List[UInt8](length=width, fill=0)
    var ch_g = List[UInt8](length=width, fill=0)
    var ch_b = List[UInt8](length=width, fill=0)
    var ch_e = List[UInt8](length=width, fill=0)

    for y in range(height):
        if not use_rle:
            for x in range(width):
                var q = _float3_to_rgbe(pixels[y * width + x])
                out.append(q[0]); out.append(q[1]); out.append(q[2]); out.append(q[3])
        else:
            out.append(2)
            out.append(2)
            out.append(UInt8((width >> 8) & 0xFF))
            out.append(UInt8(width & 0xFF))
            for x in range(width):
                var q = _float3_to_rgbe(pixels[y * width + x])
                ch_r[x] = q[0]; ch_g[x] = q[1]; ch_b[x] = q[2]; ch_e[x] = q[3]
            _encode_rle_channel(ch_r, out)
            _encode_rle_channel(ch_g, out)
            _encode_rle_channel(ch_b, out)
            _encode_rle_channel(ch_e, out)

    return out^


def _parse_int_decimal(s: String) -> Int:
    var v = 0
    var has_d = False
    var sb = s.as_bytes()
    for i in range(len(sb)):
        var b = Int(sb[i])
        if b < 48 or b > 57:
            return -1
        var d = b - 48
        if v > (0x7FFFFFFFFFFFFFFF - d) // 10:
            return -1
        v = v * 10 + d
        has_d = True
    return v if has_d else -1


def _parse_f64_ascii(s: String) -> Tuple[Bool, Float64]:
    try:
        var v = Float64(s)
        if not isfinite(v):
            return (False, 0.0)
        return (True, v)
    except:
        return (False, 0.0)


def _strip_ascii_ws(s: String) -> String:
    var sb = s.as_bytes()
    var lo = 0
    var hi = len(sb)
    while lo < hi and (sb[lo] == 32 or sb[lo] == 9 or sb[lo] == 13):
        lo += 1
    while hi > lo and (sb[hi - 1] == 32 or sb[hi - 1] == 9 or sb[hi - 1] == 13):
        hi -= 1
    return String(s[byte=lo:hi])


def decode_radiance_hdr(data: List[UInt8]) -> HdrImage:
    """Decodes Radiance `.hdr` (`#?RADIANCE` / `#?RGBE`) adaptive RLE & flat scanline HDRI files."""
    var img = HdrImage()
    var n = len(data)
    if n < 16 or data[0] != 35 or data[1] != 63:  # "#?"
        return img^

    # 1. Advance to empty line `\n\n` ending text header, parsing EXPOSURE=
    var pos = 0
    var found_blank = False
    while pos + 1 < n:
        if data[pos] == 10 and data[pos + 1] == 10:
            pos += 2
            found_blank = True
            break
        if pos + 3 < n and data[pos] == 13 and data[pos + 1] == 10 and data[pos + 2] == 13 and data[pos + 3] == 10:
            pos += 4
            found_blank = True
            break
        pos += 1
    if not found_blank or pos >= n:
        return img^

    var header_str = String(unsafe_from_utf8=data[0:pos])
    var exposure = Float64(1.0)
    var hlines = header_str.split("\n")
    for hi in range(len(hlines)):
        var line = _strip_ascii_ws(String(hlines[hi]))
        if line.upper().startswith("EXPOSURE="):
            var val_s = _strip_ascii_ws(String(line[byte=9:]))
            var parsed_exp = _parse_f64_ascii(val_s)
            if parsed_exp[0] and parsed_exp[1] > 0.0:
                exposure *= parsed_exp[1]
    var inv_exposure = Float32(1.0 / exposure) if (isfinite(exposure) and exposure > 0.0) else Float32(1.0)

    # 2. Parse resolution line (`-Y <H> +X <W>\n`)
    var res_bytes = List[UInt8]()
    while pos < n and data[pos] != 10:
        if data[pos] != 13:
            res_bytes.append(data[pos])
        pos += 1
    if pos >= n:
        return img^
    pos += 1  # skip '\n'

    var tokens = List[String]()
    var cur_tok = List[UInt8]()
    for b in res_bytes:
        if b == 32 or b == 9:
            if len(cur_tok) > 0:
                tokens.append(String(unsafe_from_utf8=cur_tok))
                cur_tok.clear()
        else:
            cur_tok.append(b)
    if len(cur_tok) > 0:
        tokens.append(String(unsafe_from_utf8=cur_tok))

    if len(tokens) != 4:
        return img^
    var width = 0
    var height = 0
    var saw_x = False
    var saw_y = False
    var flip_y = False
    var flip_x = False
    for k in range(0, 3, 2):
        var axis_tok = tokens[k]
        var val = _parse_int_decimal(tokens[k + 1])
        if val <= 0:
            return img^
        var ab = axis_tok.as_bytes()
        if len(ab) != 2 or (ab[0] != 43 and ab[0] != 45):  # '+' or '-'
            return img^
        if ab[1] == 89 or ab[1] == 121:  # 'Y' / 'y'
            if saw_y:
                return img^
            saw_y = True
            height = val
            flip_y = ab[0] == 43  # '+Y' is bottom-up
        elif ab[1] == 88 or ab[1] == 120:  # 'X' / 'x'
            if saw_x:
                return img^
            saw_x = True
            width = val
            flip_x = ab[0] == 45  # '-X' is right-to-left
        else:
            return img^
    if not saw_x or not saw_y or width <= 0 or height <= 0 or width > 33_554_432 or height > 33_554_432 or width > 33_554_432 // height:
        return img^
    var rem_bytes = n - pos
    var min_scan_bytes = (4 + 8 * ((width + 126) // 127)) if (width >= 8 and width <= 0x7FFF) else (width * 4)
    if height > rem_bytes // min_scan_bytes:
        return img^

    img.width = width
    img.height = height
    img.pixels = List[Vec3](length=width * height, fill=Vec3(0.0, 0.0, 0.0))

    var scan_ch = List[UInt8](length=width * 4, fill=0)

    for y in range(height):
        var dst_y = (height - 1 - y) if flip_y else y
        if pos + 4 > n:
            return HdrImage()
        var b0 = Int(data[pos])
        var b1 = Int(data[pos + 1])
        var b2 = Int(data[pos + 2])
        var b3 = Int(data[pos + 3])
        if b0 == 2 and b1 == 2 and ((b2 << 8) | b3) == width and width >= 8 and width <= 0x7FFF:
            pos += 4
            for ch in range(4):
                var x = 0
                while x < width:
                    if pos >= n:
                        return HdrImage()
                    var code = Int(data[pos])
                    pos += 1
                    if code > 128:
                        var count = code - 128
                        if pos >= n or x + count > width:
                            return HdrImage()
                        var val = data[pos]
                        pos += 1
                        for _ in range(count):
                            scan_ch[ch * width + x] = val
                            x += 1
                    else:
                        if code == 0 or pos + code > n or x + code > width:
                            return HdrImage()
                        for _ in range(code):
                            scan_ch[ch * width + x] = data[pos]
                            pos += 1
                            x += 1
            for x in range(width):
                var dst_x = (width - 1 - x) if flip_x else x
                var px = _rgbe_to_float3(
                    scan_ch[x],
                    scan_ch[width + x],
                    scan_ch[2 * width + x],
                    scan_ch[3 * width + x],
                ) * inv_exposure
                img.pixels[dst_y * width + dst_x] = Vec3(
                    px.x if isfinite(px.x) else Float32(0.0),
                    px.y if isfinite(px.y) else Float32(0.0),
                    px.z if isfinite(px.z) else Float32(0.0),
                )
        else:
            if pos + width * 4 > n:
                return HdrImage()
            for x in range(width):
                var dst_x = (width - 1 - x) if flip_x else x
                var px = _rgbe_to_float3(
                    data[pos], data[pos + 1], data[pos + 2], data[pos + 3]
                ) * inv_exposure
                img.pixels[dst_y * width + dst_x] = Vec3(
                    px.x if isfinite(px.x) else Float32(0.0),
                    px.y if isfinite(px.y) else Float32(0.0),
                    px.z if isfinite(px.z) else Float32(0.0),
                )
                pos += 4

    img.valid = True
    return img^


# ============================================================================
# 2. ILM OpenEXR v2 `.exr` (`FP16` / `FP32`) Encoder & Decoder
# ============================================================================

comptime EXR_MAGIC: Int = 0x01312F76
comptime EXR_PIXEL_UINT: Int = 0
comptime EXR_PIXEL_HALF: Int = 1
comptime EXR_PIXEL_FLOAT: Int = 2

comptime EXR_NO_COMPRESSION: Int = 0
comptime EXR_RLE_COMPRESSION: Int = 1
comptime EXR_ZIPS_COMPRESSION: Int = 2
comptime EXR_ZIP_COMPRESSION: Int = 3
comptime EXR_PIZ_COMPRESSION: Int = 4
comptime EXR_DWAA_COMPRESSION: Int = 8
comptime EXR_DWAB_COMPRESSION: Int = 9


@always_inline
def _le_u16(data: List[UInt8], off: Int) -> Int:
    return Int(data[off]) | (Int(data[off + 1]) << 8)


@always_inline
def _le_i64(data: List[UInt8], off: Int) -> Int:
    var u: UInt64 = 0
    for b in range(8):
        u |= UInt64(data[off + b]) << UInt64(b * 8)
    return Int(bitcast[DType.int64](u))


def _exr_rle_uncompress(data: List[UInt8], start: Int, packed_sz: Int, expected_out: Int) -> Tuple[Bool, List[UInt8]]:
    var empty = List[UInt8]()
    var end = start + packed_sz
    if start < 0 or packed_sz < 0 or end > len(data) or expected_out < 0:
        return (False, empty^)
    var out = List[UInt8](capacity=min(expected_out, 1 << 20))
    var p = start
    while p < end:
        var c = Int(bitcast[DType.int8](data[p]))
        p += 1
        if c < 0:
            var cnt = -c
            if p + cnt > end or len(out) + cnt > expected_out:
                return (False, empty^)
            for i in range(cnt):
                out.append(data[p + i])
            p += cnt
        else:
            var cnt = c + 1
            if p >= end or len(out) + cnt > expected_out:
                return (False, empty^)
            var v = data[p]
            p += 1
            for _ in range(cnt):
                out.append(v)
    if len(out) != expected_out:
        return (False, empty^)
    return (True, out^)


struct _ExrMsbReader(Copyable, Movable):
    var ptr: Int
    var start: Int
    var end: Int
    var byte_pos: Int
    var bit_buf: UInt64
    var bit_cnt: Int
    var valid: Bool

    def __init__(out self, data: List[UInt8], start: Int, end: Int):
        self.ptr = Int(data.unsafe_ptr())
        self.start = start
        self.end = end
        self.byte_pos = start
        self.bit_buf = 0
        self.bit_cnt = 0
        self.valid = start >= 0 and end >= start and end <= len(data)

    @always_inline
    def _ensure(mut self, need: Int):
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=self.ptr)
        while self.bit_cnt < need and self.byte_pos < self.end:
            self.bit_buf = (self.bit_buf << 8) | UInt64(p[unsafe_offset=self.byte_pos])
            self.byte_pos += 1
            self.bit_cnt += 8

    @always_inline
    def read_msb(mut self, count: Int) -> Int:
        if count == 0:
            return 0
        if not self.valid or count < 0 or count > 58:
            self.valid = False
            return 0
        self._ensure(count)
        if self.bit_cnt < count:
            self.valid = False
            return 0
        self.bit_cnt -= count
        var mask = (UInt64(1) << UInt64(count)) - 1
        return Int((self.bit_buf >> UInt64(self.bit_cnt)) & mask)

    @always_inline
    def peek_msb(mut self, count: Int) -> Int:
        self._ensure(count)
        if self.bit_cnt >= count:
            var mask = (UInt64(1) << UInt64(count)) - 1
            return Int((self.bit_buf >> UInt64(self.bit_cnt - count)) & mask)
        if self.bit_cnt == 0:
            return 0
        var mask = (UInt64(1) << UInt64(self.bit_cnt)) - 1
        return Int((self.bit_buf & mask) << UInt64(count - self.bit_cnt))

    @always_inline
    def consume(mut self, count: Int):
        if count > self.bit_cnt:
            self.valid = False
            return
        self.bit_cnt -= count


def _exr_huf_uncompress(
    data: List[UInt8],
    huf_start: Int,
    huf_len: Int,
    n_raw_u16: Int,
) -> Tuple[Bool, List[UInt16]]:
    """OpenEXR canonical MSB-first Huffman decoder (PIZ & DWA `AC_STATIC_HUFFMAN`)."""
    var empty = List[UInt16]()
    if n_raw_u16 < 0:
        return (False, empty^)
    if huf_len == 0:
        if n_raw_u16 == 0:
            return (True, empty^)
        return (False, empty^)
    if huf_len < 20 or huf_start < 0 or huf_start + huf_len > len(data):
        return (False, empty^)

    var im = _le_i32(data, huf_start + 0)
    var iM = _le_i32(data, huf_start + 4)
    var table_len = _le_i32(data, huf_start + 8)
    var n_bits = _le_i32(data, huf_start + 12)
    if im < 0 or iM < im or iM >= 65537:
        return (False, empty^)
    if table_len < 0 or 20 + table_len > huf_len:
        return (False, empty^)
    if n_bits < 0 or 20 + table_len + (n_bits + 7) // 8 > huf_len:
        return (False, empty^)

    var lengths = List[Int](length=iM + 1, fill=0)
    var len_counts = List[Int](length=59, fill=0)
    comptime HUF_KRAFT_MAX: UInt64 = UInt64(1) << 58
    var kraft_sum: UInt64 = 0
    var tbr = _ExrMsbReader(data, huf_start + 20, huf_start + 20 + table_len)
    var s = im
    while s <= iM and tbr.valid:
        var l = tbr.read_msb(6)
        if not tbr.valid:
            return (False, empty^)
        if l == 63:  # LONG_ZEROCODE_RUN
            var z = tbr.read_msb(8) + 6
            if not tbr.valid or s + z > iM + 1:
                return (False, empty^)
            s += z
        elif l >= 59:  # SHORT_ZEROCODE_RUN (59..62 -> 2..5)
            var z = l - 59 + 2
            if s + z > iM + 1:
                return (False, empty^)
            s += z
        else:
            lengths[s] = l
            if l > 0:
                var add_k = UInt64(1) << UInt64(58 - l)
                if add_k > HUF_KRAFT_MAX - kraft_sum:
                    return (False, empty^)
                kraft_sum += add_k
                len_counts[l] += 1
            s += 1
    if not tbr.valid or s != iM + 1:
        return (False, empty^)

    # OpenEXR canonical code assignment: reverse order 58 -> 1
    var first_code = List[UInt64](length=59, fill=0)
    var c: UInt64 = 0
    var l_rev = 58
    while l_rev >= 1:
        var nc = (c + UInt64(len_counts[l_rev])) >> 1
        first_code[l_rev] = c
        if len_counts[l_rev] > 0:
            var last_code = c + UInt64(len_counts[l_rev]) - 1
            if last_code >= (UInt64(1) << UInt64(l_rev)):
                return (False, empty^)
        c = nc
        l_rev -= 1
    if c > UInt64(1):
        return (False, empty^)

    # Build 14-bit fast lookup table + long-code list (15..58 bits)
    comptime HUF_FAST_BITS: Int = 14
    comptime HUF_FAST_SZ: Int = 1 << HUF_FAST_BITS
    var fast_sym = List[Int](length=HUF_FAST_SZ, fill=-1)
    var fast_len = List[UInt8](length=HUF_FAST_SZ, fill=0)
    var long_codes = List[UInt64]()
    var long_lens = List[Int]()
    var long_syms = List[Int]()

    for sym in range(im, iM + 1):
        var l = lengths[sym]
        if l == 0:
            continue
        var code = first_code[l]
        first_code[l] += 1
        if code >= (UInt64(1) << UInt64(l)):
            return (False, empty^)
        if l <= HUF_FAST_BITS:
            var shift = HUF_FAST_BITS - l
            var base = Int(code << UInt64(shift))
            var span = 1 << shift
            if base < 0 or base + span > HUF_FAST_SZ:
                return (False, empty^)
            for k in range(span):
                if fast_len[base + k] != 0:
                    return (False, empty^)
                fast_sym[base + k] = sym
                fast_len[base + k] = UInt8(l)
        else:
            long_codes.append(code)
            long_lens.append(l)
            long_syms.append(sym)

    var data_start = huf_start + 20 + table_len
    var data_end = data_start + (n_bits + 7) // 8
    var dbr = _ExrMsbReader(data, data_start, data_end)
    var bits_left = n_bits
    var out = List[UInt16](capacity=min(n_raw_u16, 1 << 20))
    var rle_sym = iM

    while bits_left > 0 and len(out) < n_raw_u16 and dbr.valid:
        var sym = -1
        var slen = 0
        var peek14 = dbr.peek_msb(HUF_FAST_BITS)
        var fl = Int(fast_len[peek14])
        if fl > 0 and fl <= bits_left:
            sym = fast_sym[peek14]
            slen = fl
            dbr.consume(slen)
        else:
            # Slow path for >14-bit codes
            var matched = False
            var cur_code: UInt64 = 0
            for cl in range(1, min(58, bits_left) + 1):
                cur_code = (cur_code << 1) | UInt64(dbr.read_msb(1))
                if not dbr.valid:
                    return (False, empty^)
                for li in range(len(long_codes)):
                    if long_lens[li] == cl and long_codes[li] == cur_code:
                        sym = long_syms[li]
                        slen = cl
                        matched = True
                        break
                if matched:
                    break
            if not matched:
                return (False, empty^)
        bits_left -= slen
        if sym == rle_sym:
            if bits_left < 8 or len(out) == 0:
                return (False, empty^)
            var run_cnt = dbr.read_msb(8)
            bits_left -= 8
            if not dbr.valid or len(out) + run_cnt > n_raw_u16:
                return (False, empty^)
            var prev_v = out[len(out) - 1]
            for _ in range(run_cnt):
                out.append(prev_v)
        else:
            if sym < 0 or sym >= 65536:
                return (False, empty^)
            out.append(UInt16(sym))

    if not dbr.valid or len(out) != n_raw_u16:
        return (False, empty^)
    return (True, out^)


@always_inline
def _exr_wdec14(l: UInt16, h: UInt16) -> Tuple[UInt16, UInt16]:
    var hi = Int(bitcast[DType.int16](h))
    var li = Int(bitcast[DType.int16](l))
    var ai = li + (hi & 1) + (hi >> 1)
    return (UInt16(ai & 0xFFFF), UInt16((ai - hi) & 0xFFFF))


@always_inline
def _exr_wdec16(l: UInt16, h: UInt16) -> Tuple[UInt16, UInt16]:
    var bb = (Int(l) - (Int(h) >> 1)) & 0xFFFF
    var aa = (Int(h) + bb - 32768) & 0xFFFF
    return (UInt16(aa), UInt16(bb))


def _exr_wav2_decode(mut buf: List[UInt16], base: Int, nx: Int, ox: Int, ny: Int, oy: Int, max_value: Int):
    """Inverse 2D Haar wavelet transform (`wdec14` for `max_value < 16384`, `wdec16` otherwise)."""
    var n = nx if nx < ny else ny
    var p = 1
    while p <= n:
        p <<= 1
    p >>= 1
    var p2 = p
    p >>= 1
    var use14 = max_value < 16384

    while p >= 1:
        var y_end = oy * (ny - p2)
        var x_end = ox * (nx - p2)

        var iy = 0
        while iy <= y_end:
            var ix = 0
            while ix <= x_end:
                var i00 = base + iy + ix
                var i01 = i00 + ox * p
                var i10 = i00 + oy * p
                var i11 = i10 + ox * p
                if use14:
                    var v0 = _exr_wdec14(buf[i00], buf[i10]); buf[i00] = v0[0]; buf[i10] = v0[1]
                    var v1 = _exr_wdec14(buf[i01], buf[i11]); buf[i01] = v1[0]; buf[i11] = v1[1]
                    var h0 = _exr_wdec14(buf[i00], buf[i01]); buf[i00] = h0[0]; buf[i01] = h0[1]
                    var h1 = _exr_wdec14(buf[i10], buf[i11]); buf[i10] = h1[0]; buf[i11] = h1[1]
                else:
                    var v0 = _exr_wdec16(buf[i00], buf[i10]); buf[i00] = v0[0]; buf[i10] = v0[1]
                    var v1 = _exr_wdec16(buf[i01], buf[i11]); buf[i01] = v1[0]; buf[i11] = v1[1]
                    var h0 = _exr_wdec16(buf[i00], buf[i01]); buf[i00] = h0[0]; buf[i01] = h0[1]
                    var h1 = _exr_wdec16(buf[i10], buf[i11]); buf[i10] = h1[0]; buf[i11] = h1[1]
                ix += ox * p2
            if (nx & p) != 0:
                var i00 = base + iy + ix
                var i10 = i00 + oy * p
                if use14:
                    var v0 = _exr_wdec14(buf[i00], buf[i10]); buf[i00] = v0[0]; buf[i10] = v0[1]
                else:
                    var v0 = _exr_wdec16(buf[i00], buf[i10]); buf[i00] = v0[0]; buf[i10] = v0[1]
            iy += oy * p2

        if (ny & p) != 0:
            var ix = 0
            while ix <= x_end:
                var i00 = base + iy + ix
                var i01 = i00 + ox * p
                if use14:
                    var h0 = _exr_wdec14(buf[i00], buf[i01]); buf[i00] = h0[0]; buf[i01] = h0[1]
                else:
                    var h0 = _exr_wdec16(buf[i00], buf[i01]); buf[i00] = h0[0]; buf[i01] = h0[1]
                ix += ox * p2

        p2 = p
        p >>= 1


@always_inline
def _dwa_to_linear(x: Float32) -> Float32:
    if isnan(x) or x == Float32(0.0):
        return Float32(0.0)
    var s = Float32(-1.0) if x < Float32(0.0) else Float32(1.0)
    if not isfinite(x):
        return s * EXR_MAX_FINITE_HDR
    var ax = -x if x < Float32(0.0) else x
    if ax <= Float32(1.0):
        var lin = s * exp(Float32(2.2) * log(ax))
        return lin if isfinite(lin) else Float32(0.0)
    if ax >= Float32(13.56):
        return s * EXR_MAX_FINITE_HDR
    var mag = min(EXR_MAX_FINITE_HDR, exp(Float32(2.2) * (ax - Float32(1.0))))
    return s * mag


def _exr_dwa_idct_8x8(coeff: List[Float32], mut out_spatial: List[Float32]):
    """Orthonormal 8x8 separable IDCT matching OpenEXR DWA (`DctCoder`)."""
    var tmp = List[Float32](length=64, fill=0.0)
    var inv_sqrt8 = Float32(0.3535533905932738)
    var c_norm = Float32(0.5)
    var pi_16 = Float32(0.19634954084936207)
    for y in range(8):
        for x in range(8):
            var acc = Float32(0.0)
            for u in range(8):
                var cu = inv_sqrt8 if u == 0 else c_norm
                acc += coeff[y * 8 + u] * cu * cos(Float32(2 * x + 1) * Float32(u) * pi_16)
            tmp[y * 8 + x] = acc
    for y in range(8):
        for x in range(8):
            var acc = Float32(0.0)
            for v in range(8):
                var cv = inv_sqrt8 if v == 0 else c_norm
                acc += tmp[v * 8 + x] * cv * cos(Float32(2 * y + 1) * Float32(v) * pi_16)
            out_spatial[y * 8 + x] = acc


def _exr_undo_predictor_and_reorder(raw_zip: List[UInt8]) -> List[UInt8]:
    """Reverses OpenEXR's ZIP byte delta predictor & even/odd split interleave."""
    var n = len(raw_zip)
    if n <= 1:
        return raw_zip.copy()
    var pred = raw_zip.copy()
    for i in range(1, n):
        pred[i] = UInt8((Int(pred[i - 1]) + Int(pred[i]) - 128) & 0xFF)

    var out = List[UInt8](length=n, fill=0)
    var half = (n + 1) // 2
    var i1 = 0
    var i2 = half
    var j = 0
    while True:
        if j < n:
            out[j] = pred[i1]
            j += 1
            i1 += 1
        else:
            break
        if j < n:
            out[j] = pred[i2]
            j += 1
            i2 += 1
        else:
            break
    return out^


def encode_exr_fp16(pixels: List[Vec3], width: Int, height: Int) -> List[UInt8]:
    """Writes a Khronos/ILM-compliant OpenEXR v2 single-part scanline `HALF` (`FP16`) `B, G, R` image."""
    var out = List[UInt8]()
    if width <= 0 or height <= 0:
        return out^
    if width > (Int.MAX - 8) // 6:
        return out^
    var scanline_bytes = width * 3 * 2  # 3 HALF channels * 2 bytes * width
    var chunk_bytes = 8 + scanline_bytes
    if height > Int.MAX // chunk_bytes or width > Int.MAX // height or len(pixels) < width * height:
        return out^
    _put_le_u32(out, UInt32(EXR_MAGIC))
    _put_le_u32(out, UInt32(2))  # version 2, flags = 0 (single-part scanline)

    # 1. Attribute: channels (alphabetical: B, G, R, each 18 bytes + 1 trailing NUL = 55 bytes)
    _put_cstr(out, "channels")
    _put_cstr(out, "chlist")
    _put_le_u32(out, UInt32(3 * 18 + 1))
    for ch_name in ["B", "G", "R"]:
        _put_cstr(out, String(ch_name))       # 2 bytes
        _put_le_u32(out, UInt32(EXR_PIXEL_HALF))  # 4 bytes
        out.append(1)                         # pLinear = 1
        out.append(0); out.append(0); out.append(0)
        _put_le_u32(out, 1)                   # xSampling = 1
        _put_le_u32(out, 1)                   # ySampling = 1
    out.append(0)  # end of chlist

    # 2. Attribute: compression (NO_COMPRESSION = 0)
    _put_cstr(out, "compression")
    _put_cstr(out, "compression")
    _put_le_u32(out, 1)
    out.append(UInt8(EXR_NO_COMPRESSION))

    # 3. Attribute: dataWindow & displayWindow (`box2i`: 0, 0, width - 1, height - 1)
    for win_attr in ["dataWindow", "displayWindow"]:
        _put_cstr(out, String(win_attr))
        _put_cstr(out, "box2i")
        _put_le_u32(out, 16)
        _put_le_u32(out, 0)
        _put_le_u32(out, 0)
        _put_le_u32(out, UInt32(width - 1))
        _put_le_u32(out, UInt32(height - 1))

    # 4. Attribute: lineOrder (INCREASING_Y = 0)
    _put_cstr(out, "lineOrder")
    _put_cstr(out, "lineOrder")
    _put_le_u32(out, 1)
    out.append(0)

    # 5. Attribute: pixelAspectRatio = 1.0f
    _put_cstr(out, "pixelAspectRatio")
    _put_cstr(out, "float")
    _put_le_u32(out, 4)
    _put_le_u32(out, bitcast[DType.uint32](Float32(1.0)))

    # End of header
    out.append(0)

    # Scanline offset table: `height` UInt64 offsets
    var table_start = len(out)
    var first_chunk_off = table_start + height * 8
    for y in range(height):
        _put_le_u64(out, UInt64(first_chunk_off + y * chunk_bytes))

    # Scanline pixel chunks: [y: Int32][data_size: Int32][B row (F16)][G row (F16)][R row (F16)]
    for y in range(height):
        _put_le_u32(out, UInt32(y))
        _put_le_u32(out, UInt32(scanline_bytes))
        # Channel 0: B
        for x in range(width):
            var hb = _f32_to_f16_signed(pixels[y * width + x].z)
            out.append(UInt8(hb & 0xFF))
            out.append(UInt8((hb >> 8) & 0xFF))
        # Channel 1: G
        for x in range(width):
            var hg = _f32_to_f16_signed(pixels[y * width + x].y)
            out.append(UInt8(hg & 0xFF))
            out.append(UInt8((hg >> 8) & 0xFF))
        # Channel 2: R
        for x in range(width):
            var hr = _f32_to_f16_signed(pixels[y * width + x].x)
            out.append(UInt8(hr & 0xFF))
            out.append(UInt8((hr >> 8) & 0xFF))

    return out^


def encode_exr_fp16_ex(
    pixels: List[Vec3],
    width: Int,
    height: Int,
    alpha: List[Float32] = List[Float32](),
    chromaticities: List[Float32] = List[Float32](),
) -> List[UInt8]:
    """Writes an OpenEXR v2 scanline `HALF` (`FP16`) image with optional `A` channel and `chromaticities` (8 floats)."""
    var out = List[UInt8]()
    var write_alpha = len(alpha) >= width * height
    var write_chroma = len(chromaticities) == 8
    if not write_alpha and not write_chroma:
        return encode_exr_fp16(pixels, width, height)
    if width <= 0 or height <= 0 or len(pixels) < width * height:
        return out^
    var n_ch = 4 if write_alpha else 3
    var scanline_bytes = width * n_ch * 2
    var chunk_bytes = 8 + scanline_bytes
    _put_le_u32(out, UInt32(EXR_MAGIC))
    _put_le_u32(out, UInt32(2))

    # 1. Attribute: channels (strictly alphabetical: A, B, G, R or B, G, R)
    _put_cstr(out, "channels")
    _put_cstr(out, "chlist")
    _put_le_u32(out, UInt32(n_ch * 18 + 1))
    var ch_list = List[String]()
    if write_alpha:
        ch_list.append("A")
    ch_list.append("B")
    ch_list.append("G")
    ch_list.append("R")
    for ci in range(len(ch_list)):
        _put_cstr(out, ch_list[ci])
        _put_le_u32(out, UInt32(EXR_PIXEL_HALF))
        out.append(1)
        out.append(0); out.append(0); out.append(0)
        _put_le_u32(out, 1)
        _put_le_u32(out, 1)
    out.append(0)

    # 2. Optional attribute: chromaticities (8 x Float32 = 32 bytes)
    if write_chroma:
        _put_cstr(out, "chromaticities")
        _put_cstr(out, "chromaticities")
        _put_le_u32(out, 32)
        for ci in range(8):
            _put_le_u32(out, bitcast[DType.uint32](chromaticities[ci]))

    # 3. Attribute: compression (NO_COMPRESSION = 0)
    _put_cstr(out, "compression")
    _put_cstr(out, "compression")
    _put_le_u32(out, 1)
    out.append(UInt8(EXR_NO_COMPRESSION))

    # 4. Attribute: dataWindow & displayWindow
    for win_attr in ["dataWindow", "displayWindow"]:
        _put_cstr(out, String(win_attr))
        _put_cstr(out, "box2i")
        _put_le_u32(out, 16)
        _put_le_u32(out, 0)
        _put_le_u32(out, 0)
        _put_le_u32(out, UInt32(width - 1))
        _put_le_u32(out, UInt32(height - 1))

    # 5. Attribute: lineOrder (INCREASING_Y = 0)
    _put_cstr(out, "lineOrder")
    _put_cstr(out, "lineOrder")
    _put_le_u32(out, 1)
    out.append(0)

    # 6. Attribute: pixelAspectRatio = 1.0f
    _put_cstr(out, "pixelAspectRatio")
    _put_cstr(out, "float")
    _put_le_u32(out, 4)
    _put_le_u32(out, bitcast[DType.uint32](Float32(1.0)))

    out.append(0)  # end of header

    var table_start = len(out)
    var first_chunk_off = table_start + height * 8
    for y in range(height):
        _put_le_u64(out, UInt64(first_chunk_off + y * chunk_bytes))

    for y in range(height):
        _put_le_u32(out, UInt32(y))
        _put_le_u32(out, UInt32(scanline_bytes))
        if write_alpha:
            for x in range(width):
                var ha = _f32_to_f16_signed(alpha[y * width + x])
                out.append(UInt8(ha & 0xFF))
                out.append(UInt8((ha >> 8) & 0xFF))
        for x in range(width):
            var hb = _f32_to_f16_signed(pixels[y * width + x].z)
            out.append(UInt8(hb & 0xFF))
            out.append(UInt8((hb >> 8) & 0xFF))
        for x in range(width):
            var hg = _f32_to_f16_signed(pixels[y * width + x].y)
            out.append(UInt8(hg & 0xFF))
            out.append(UInt8((hg >> 8) & 0xFF))
        for x in range(width):
            var hr = _f32_to_f16_signed(pixels[y * width + x].x)
            out.append(UInt8(hr & 0xFF))
            out.append(UInt8((hr >> 8) & 0xFF))
    return out^


def _mat3_invert(m: List[Float64]) -> Tuple[Bool, List[Float64]]:
    var empty = List[Float64]()
    if len(m) != 9:
        return (False, empty^)
    var a00 = m[0]; var a01 = m[1]; var a02 = m[2]
    var a10 = m[3]; var a11 = m[4]; var a12 = m[5]
    var a20 = m[6]; var a21 = m[7]; var a22 = m[8]
    var c00 = a11 * a22 - a12 * a21
    var c01 = -(a10 * a22 - a12 * a20)
    var c02 = a10 * a21 - a11 * a20
    var c10 = -(a01 * a22 - a02 * a21)
    var c11 = a00 * a22 - a02 * a20
    var c12 = -(a00 * a21 - a01 * a20)
    var c20 = a01 * a12 - a02 * a11
    var c21 = -(a00 * a12 - a02 * a10)
    var c22 = a00 * a11 - a01 * a10
    var det = a00 * c00 + a01 * c01 + a02 * c02
    if det > -1.0e-12 and det < 1.0e-12:
        return (False, empty^)
    var inv_d = 1.0 / det
    var out = List[Float64](capacity=9)
    out.append(c00 * inv_d); out.append(c10 * inv_d); out.append(c20 * inv_d)
    out.append(c01 * inv_d); out.append(c11 * inv_d); out.append(c21 * inv_d)
    out.append(c02 * inv_d); out.append(c12 * inv_d); out.append(c22 * inv_d)
    return (True, out^)


def _mat3_mul(a: List[Float64], b: List[Float64]) -> List[Float64]:
    var out = List[Float64](length=9, fill=0.0)
    for r in range(3):
        for c in range(3):
            out[r * 3 + c] = (
                a[r * 3 + 0] * b[0 * 3 + c]
                + a[r * 3 + 1] * b[1 * 3 + c]
                + a[r * 3 + 2] * b[2 * 3 + c]
            )
    return out^


def _rgb_to_xyz_mat3(
    rx: Float64, ry: Float64,
    gx: Float64, gy: Float64,
    bx: Float64, by: Float64,
    wx: Float64, wy: Float64,
) -> Tuple[Bool, List[Float64]]:
    var empty = List[Float64]()
    if ry <= 1.0e-6 or gy <= 1.0e-6 or by <= 1.0e-6 or wy <= 1.0e-6:
        return (False, empty^)
    var xr = rx / ry; var zr = (1.0 - rx - ry) / ry
    var xg = gx / gy; var zg = (1.0 - gx - gy) / gy
    var xb = bx / by; var zb = (1.0 - bx - by) / by
    var xw = wx / wy; var zw = (1.0 - wx - wy) / wy

    var prim = List[Float64](capacity=9)
    prim.append(xr); prim.append(xg); prim.append(xb)
    prim.append(1.0); prim.append(1.0); prim.append(1.0)
    prim.append(zr); prim.append(zg); prim.append(zb)
    var inv_p = _mat3_invert(prim)
    if not inv_p[0]:
        return (False, empty^)
    ref ip = inv_p[1]
    var sr = ip[0] * xw + ip[1] * 1.0 + ip[2] * zw
    var sg = ip[3] * xw + ip[4] * 1.0 + ip[5] * zw
    var sb = ip[6] * xw + ip[7] * 1.0 + ip[8] * zw

    var out = List[Float64](capacity=9)
    out.append(sr * xr); out.append(sg * xg); out.append(sb * xb)
    out.append(sr); out.append(sg); out.append(sb)
    out.append(sr * zr); out.append(sg * zg); out.append(sb * zb)
    return (True, out^)


def _exr_chromaticities_to_rec709_matrix(chroma: List[Float32]) -> Tuple[Bool, List[Float64]]:
    """Builds exact 3x3 source-RGB -> Bradford D65 -> linear Rec.709/sRGB adaptation matrix."""
    var empty = List[Float64]()
    if len(chroma) != 8:
        return (False, empty^)
    for i in range(8):
        if not isfinite(chroma[i]):
            return (False, empty^)
    var rx = Float64(chroma[0]); var ry = Float64(chroma[1])
    var gx = Float64(chroma[2]); var gy = Float64(chroma[3])
    var bx = Float64(chroma[4]); var by = Float64(chroma[5])
    var wx = Float64(chroma[6]); var wy = Float64(chroma[7])

    # Standard Rec.709 / sRGB primaries & D65 white point
    comptime R709_RX: Float64 = 0.64
    comptime R709_RY: Float64 = 0.33
    comptime R709_GX: Float64 = 0.30
    comptime R709_GY: Float64 = 0.60
    comptime R709_BX: Float64 = 0.15
    comptime R709_BY: Float64 = 0.06
    comptime D65_WX: Float64 = 0.3127
    comptime D65_WY: Float64 = 0.3290

    def _near(a: Float64, b: Float64) -> Bool:
        var d = a - b
        return d > -1.0e-4 and d < 1.0e-4

    if (
        _near(rx, R709_RX) and _near(ry, R709_RY)
        and _near(gx, R709_GX) and _near(gy, R709_GY)
        and _near(bx, R709_BX) and _near(by, R709_BY)
        and _near(wx, D65_WX) and _near(wy, D65_WY)
    ):
        return (False, empty^)

    var src_xyz_res = _rgb_to_xyz_mat3(rx, ry, gx, gy, bx, by, wx, wy)
    if not src_xyz_res[0]:
        return (False, empty^)
    var src_to_xyz = src_xyz_res[1].copy()

    var r709_xyz_res = _rgb_to_xyz_mat3(
        R709_RX, R709_RY, R709_GX, R709_GY, R709_BX, R709_BY, D65_WX, D65_WY
    )
    if not r709_xyz_res[0]:
        return (False, empty^)
    var xyz_to_r709_res = _mat3_invert(r709_xyz_res[1])
    if not xyz_to_r709_res[0]:
        return (False, empty^)

    # Apply Bradford chromatic adaptation when source white differs from D65
    var adapted_xyz = src_to_xyz.copy()
    if not (_near(wx, D65_WX) and _near(wy, D65_WY)):
        var mb = List[Float64](capacity=9)
        mb.append(0.8951); mb.append(0.2664); mb.append(-0.1614)
        mb.append(-0.7502); mb.append(1.7135); mb.append(0.0367)
        mb.append(0.0389); mb.append(-0.0685); mb.append(1.0296)
        var inv_mb_res = _mat3_invert(mb)
        if inv_mb_res[0]:
            var xw_s = wx / wy; var zw_s = (1.0 - wx - wy) / wy
            var xw_d = D65_WX / D65_WY; var zw_d = (1.0 - D65_WX - D65_WY) / D65_WY
            var ls = mb[0] * xw_s + mb[1] * 1.0 + mb[2] * zw_s
            var ms = mb[3] * xw_s + mb[4] * 1.0 + mb[5] * zw_s
            var ss = mb[6] * xw_s + mb[7] * 1.0 + mb[8] * zw_s
            var ld = mb[0] * xw_d + mb[1] * 1.0 + mb[2] * zw_d
            var md = mb[3] * xw_d + mb[4] * 1.0 + mb[5] * zw_d
            var sd = mb[6] * xw_d + mb[7] * 1.0 + mb[8] * zw_d
            if (ls > 1.0e-9 or ls < -1.0e-9) and (ms > 1.0e-9 or ms < -1.0e-9) and (ss > 1.0e-9 or ss < -1.0e-9):
                var diag = List[Float64](length=9, fill=0.0)
                diag[0] = ld / ls
                diag[4] = md / ms
                diag[8] = sd / ss
                var adapt = _mat3_mul(inv_mb_res[1], _mat3_mul(diag, mb))
                adapted_xyz = _mat3_mul(adapt, src_to_xyz)

    var total = _mat3_mul(xyz_to_r709_res[1], adapted_xyz)
    return (True, total^)


def _apply_rec709_chromaticities_adaptation(mut img: HdrImage, chroma: List[Float32]):
    var mres = _exr_chromaticities_to_rec709_matrix(chroma)
    if not mres[0]:
        return
    ref m = mres[1]
    for i in range(len(img.pixels)):
        var p = img.pixels[i]
        var r = Float64(p.x); var g = Float64(p.y); var b = Float64(p.z)
        var nr = Float32(m[0] * r + m[1] * g + m[2] * b)
        var ng = Float32(m[3] * r + m[4] * g + m[5] * b)
        var nb = Float32(m[6] * r + m[7] * g + m[8] * b)
        if not isfinite(nr):
            nr = EXR_MAX_FINITE_HDR if nr > Float32(0.0) else Float32(0.0)
        if not isfinite(ng):
            ng = EXR_MAX_FINITE_HDR if ng > Float32(0.0) else Float32(0.0)
        if not isfinite(nb):
            nb = EXR_MAX_FINITE_HDR if nb > Float32(0.0) else Float32(0.0)
        img.pixels[i] = Vec3(nr, ng, nb)
    img.chromaticities_adapted = True


def _exr_write_channel_val(
    mut img: HdrImage,
    dst_x: Int,
    dst_y: Int,
    role: Int,
    val_f: Float32,
):
    var idx = dst_y * img.width + dst_x
    var cur_px = img.pixels[idx]
    var v: Float32
    if isnan(val_f) or val_f <= Float32(0.0):
        v = Float32(0.0)
    elif not isfinite(val_f) or val_f > EXR_MAX_FINITE_HDR:
        v = EXR_MAX_FINITE_HDR
    else:
        v = val_f
    if role == 0:
        img.pixels[idx] = Vec3(v, cur_px.y, cur_px.z)
    elif role == 1:
        img.pixels[idx] = Vec3(cur_px.x, v, cur_px.z)
    elif role == 2:
        img.pixels[idx] = Vec3(cur_px.x, cur_px.y, v)
    elif role == 3:
        img.pixels[idx] = Vec3(v, v, v)
    elif role == 4 and idx < len(img.alpha):
        img.alpha[idx] = v


def _exr_decode_piz_block(
    data: List[UInt8],
    data_start: Int,
    packed_sz: Int,
    bw: Int,
    bh: Int,
    ch_types: List[Int],
    ch_byte_sizes: List[Int],
    ch_rgb_role: List[Int],
    expected_raw: Int,
    dst_x0: Int,
    dst_y0: Int,
    mut img: HdrImage,
) -> Bool:
    if packed_sz == expected_raw:
        var r_cursor = 0
        for ly in range(bh):
            var dst_y = dst_y0 + ly
            for ci in range(len(ch_types)):
                var role = ch_rgb_role[ci]
                var ptype = ch_types[ci]
                var bsz = ch_byte_sizes[ci]
                if role < 0:
                    r_cursor += bsz * bw
                    continue
                for x in range(bw):
                    var off = data_start + r_cursor
                    var val_f = Float32(0.0)
                    if ptype == EXR_PIXEL_HALF:
                        val_f = _f16_signed_to_f32(_le_u16(data, off))
                    elif ptype == EXR_PIXEL_FLOAT:
                        var u32_v = (
                            UInt32(data[off])
                            | (UInt32(data[off + 1]) << 8)
                            | (UInt32(data[off + 2]) << 16)
                            | (UInt32(data[off + 3]) << 24)
                        )
                        val_f = bitcast[DType.float32](u32_v)
                    r_cursor += bsz
                    _exr_write_channel_val(img, dst_x0 + x, dst_y, role, val_f)
        return True

    if packed_sz < 8:
        return False
    var data_end = data_start + packed_sz
    var p = data_start
    var min_nz = _le_u16(data, p)
    var max_nz = _le_u16(data, p + 2)
    p += 4
    var bitmap = List[UInt8](length=8192, fill=0)
    if min_nz <= max_nz:
        if max_nz >= 8192 or p + (max_nz - min_nz + 1) > data_end:
            return False
        for bi in range(min_nz, max_nz + 1):
            bitmap[bi] = data[p]
            p += 1

    var lut = List[UInt16](length=65536, fill=0)
    var k = 0
    for i in range(65536):
        if i == 0 or (bitmap[i >> 3] & UInt8(1 << (i & 7))) != 0:
            lut[k] = UInt16(i)
            k += 1
    var max_value = k - 1

    if p + 4 > data_end:
        return False
    var huf_len = _le_i32(data, p)
    p += 4
    if huf_len < 0 or p + huf_len > data_end:
        return False

    var n_u16 = expected_raw // 2
    var hres = _exr_huf_uncompress(data, p, huf_len, n_u16)
    if not hres[0]:
        return False
    var coeffs = hres[1].copy()

    var ch_base = 0
    for ci in range(len(ch_types)):
        var sz_u16 = 1 if ch_types[ci] == EXR_PIXEL_HALF else 2
        var cnt = bw * bh * sz_u16
        if ch_base + cnt > len(coeffs):
            return False
        for j in range(sz_u16):
            _exr_wav2_decode(coeffs, ch_base + j, bw, sz_u16, bh, bw * sz_u16, max_value)
        ch_base += cnt

    for i in range(len(coeffs)):
        var u = Int(coeffs[i])
        if u > max_value:
            return False
        coeffs[i] = lut[u]

    # Reorder channel-planar coeffs into pixels
    ch_base = 0
    for ci in range(len(ch_types)):
        var sz_u16 = 1 if ch_types[ci] == EXR_PIXEL_HALF else 2
        var role = ch_rgb_role[ci]
        var ptype = ch_types[ci]
        if role >= 0:
            for ly in range(bh):
                var dst_y = dst_y0 + ly
                for lx in range(bw):
                    var off = ch_base + (ly * bw + lx) * sz_u16
                    var val_f = Float32(0.0)
                    if ptype == EXR_PIXEL_HALF:
                        val_f = _f16_signed_to_f32(Int(coeffs[off]))
                    elif ptype == EXR_PIXEL_FLOAT:
                        var bits32 = UInt32(coeffs[off]) | (UInt32(coeffs[off + 1]) << 16)
                        val_f = bitcast[DType.float32](bits32)
                    _exr_write_channel_val(img, dst_x0 + lx, dst_y, role, val_f)
        ch_base += bw * bh * sz_u16
    return True


def _exr_suffix_match(name: String, suffix: String, case_insensitive: Bool) -> Bool:
    var nb = name.as_bytes()
    var sb = suffix.as_bytes()
    if len(sb) > len(nb):
        return False
    var off = len(nb) - len(sb)
    if off > 0 and nb[off - 1] != 46:  # '.'
        return False
    for i in range(len(sb)):
        var ca = Int(nb[off + i])
        var cb = Int(sb[i])
        if case_insensitive:
            if ca >= 65 and ca <= 90:
                ca += 32
            if cb >= 65 and cb <= 90:
                cb += 32
        if ca != cb:
            return False
    return True


def _exr_channel_layer_prefix(name: String) -> String:
    var nb = name.as_bytes()
    var last_dot = -1
    for i in range(len(nb)):
        if nb[i] == 46:
            last_dot = i
    if last_dot <= 0:
        return String()
    return String(name[byte=0 : last_dot])


def _exr_decode_dwa_block(
    data: List[UInt8],
    data_start: Int,
    packed_sz: Int,
    bw: Int,
    bh: Int,
    ch_names: List[String],
    ch_types: List[Int],
    ch_byte_sizes: List[Int],
    ch_rgb_role: List[Int],
    expected_raw: Int,
    dst_x0: Int,
    dst_y0: Int,
    mut img: HdrImage,
) -> Bool:
    if packed_sz == expected_raw:
        var r_cursor = 0
        for ly in range(bh):
            var dst_y = dst_y0 + ly
            for ci in range(len(ch_types)):
                var role = ch_rgb_role[ci]
                var ptype = ch_types[ci]
                var bsz = ch_byte_sizes[ci]
                if role < 0:
                    r_cursor += bsz * bw
                    continue
                for x in range(bw):
                    var off = data_start + r_cursor
                    var val_f = Float32(0.0)
                    if ptype == EXR_PIXEL_HALF:
                        val_f = _f16_signed_to_f32(_le_u16(data, off))
                    elif ptype == EXR_PIXEL_FLOAT:
                        var u32_v = (
                            UInt32(data[off])
                            | (UInt32(data[off + 1]) << 8)
                            | (UInt32(data[off + 2]) << 16)
                            | (UInt32(data[off + 3]) << 24)
                        )
                        val_f = bitcast[DType.float32](u32_v)
                    r_cursor += bsz
                    _exr_write_channel_val(img, dst_x0 + x, dst_y, role, val_f)
        return True

    if packed_sz < 88:
        return False
    var data_end = data_start + packed_sz
    var p = data_start
    var version = _le_i64(data, p + 0)
    var unknown_uncomp_sz = _le_i64(data, p + 8)
    var unknown_comp_sz = _le_i64(data, p + 16)
    var ac_comp_sz = _le_i64(data, p + 24)
    var dc_comp_sz = _le_i64(data, p + 32)
    var rle_comp_sz = _le_i64(data, p + 40)
    var rle_uncomp_sz = _le_i64(data, p + 48)
    var rle_raw_sz = _le_i64(data, p + 56)
    var total_ac_cnt = _le_i64(data, p + 64)
    var total_dc_cnt = _le_i64(data, p + 72)
    var ac_compression = _le_i64(data, p + 80)
    p += 88

    if (
        version < 0 or version > 2
        or unknown_uncomp_sz < 0 or unknown_comp_sz < 0
        or ac_comp_sz < 0 or dc_comp_sz < 0
        or rle_comp_sz < 0 or rle_uncomp_sz < 0 or rle_raw_sz < 0
        or total_ac_cnt < 0 or total_dc_cnt < 0
        or (ac_compression != 0 and ac_compression != 1)
    ):
        return False

    var n_ch = len(ch_names)
    var ch_scheme = List[Int](length=n_ch, fill=0)  # 0=UNKNOWN, 1=LOSSY_DCT, 2=RLE
    var ch_csc = List[Int](length=n_ch, fill=-1)    # -1=none, 0=R, 1=G, 2=B

    if version >= 2:
        if p + 2 > data_end:
            return False
        var rule_size = _le_u16(data, p)
        if rule_size < 2 or p + rule_size > data_end:
            return False
        var rule_end = p + rule_size
        p += 2
        while p < rule_end:
            var s_res = _read_cstr(data, p, rule_end)
            p = s_res[1]
            if p >= rule_end:
                return False
            var val_u8 = Int(data[p])
            p += 1
            var scheme = (val_u8 >> 2) & 0x03
            var csc_idx = ((val_u8 >> 4) & 0x03) - 1
            var ci_flag = (val_u8 & 0x40) != 0
            for ci in range(n_ch):
                if _exr_suffix_match(ch_names[ci], s_res[0], ci_flag):
                    ch_scheme[ci] = scheme
                    ch_csc[ci] = csc_idx
    else:
        for ci in range(n_ch):
            if _exr_suffix_match(ch_names[ci], "R", False):
                ch_scheme[ci] = 1; ch_csc[ci] = 0
            elif _exr_suffix_match(ch_names[ci], "G", False):
                ch_scheme[ci] = 1; ch_csc[ci] = 1
            elif _exr_suffix_match(ch_names[ci], "B", False):
                ch_scheme[ci] = 1; ch_csc[ci] = 2
            elif _exr_suffix_match(ch_names[ci], "Y", False):
                ch_scheme[ci] = 1; ch_csc[ci] = -1
            elif _exr_suffix_match(ch_names[ci], "A", False):
                ch_scheme[ci] = 2; ch_csc[ci] = -1
            else:
                ch_scheme[ci] = 0; ch_csc[ci] = -1

    var avail = data_end - p
    if (
        unknown_comp_sz > avail
        or ac_comp_sz > avail - unknown_comp_sz
        or dc_comp_sz > avail - unknown_comp_sz - ac_comp_sz
        or rle_comp_sz > avail - unknown_comp_sz - ac_comp_sz - dc_comp_sz
    ):
        return False
    if unknown_uncomp_sz > 0 and unknown_comp_sz <= 0:
        return False
    if unknown_comp_sz > 0 and unknown_uncomp_sz <= 0:
        return False
    if total_ac_cnt > 0 and ac_comp_sz <= 0:
        return False
    if ac_comp_sz > 0 and total_ac_cnt <= 0:
        return False
    if total_dc_cnt > 0 and dc_comp_sz <= 0:
        return False
    if dc_comp_sz > 0 and total_dc_cnt <= 0:
        return False
    if (rle_raw_sz > 0 or rle_uncomp_sz > 0) and rle_comp_sz <= 0:
        return False
    if rle_comp_sz > 0 and (rle_uncomp_sz <= 0 or rle_raw_sz <= 0):
        return False

    if bw <= 0 or bh <= 0 or n_ch <= 0 or expected_raw <= 0:
        return False

    var unk_expected = 0
    var rle_expected = 0
    var n_dct = 0
    for ci in range(n_ch):
        if ch_scheme[ci] == 0:
            unk_expected += bw * bh * ch_byte_sizes[ci]
        elif ch_scheme[ci] == 1:
            n_dct += 1
        elif ch_scheme[ci] == 2:
            rle_expected += bw * bh * ch_byte_sizes[ci]

    if unknown_uncomp_sz > unk_expected:
        return False
    if rle_raw_sz > rle_expected:
        return False
    if rle_uncomp_sz > rle_raw_sz * 2 + 16:
        return False

    var nbx = (bw + 7) // 8
    var nby = (bh + 7) // 8
    var n_blocks = nbx * nby
    comptime DWA_MAX_STREAM_BYTES: Int = 128 * 1024 * 1024
    var max_u16_limit = DWA_MAX_STREAM_BYTES // 2
    if n_dct == 0:
        if total_dc_cnt > 0 or total_ac_cnt > 0:
            return False
    else:
        if n_blocks > max_u16_limit // n_dct:
            return False
        if total_dc_cnt != n_dct * n_blocks:
            return False
        var max_ac_per_ch = max_u16_limit if n_blocks > max_u16_limit // 64 else 64 * n_blocks
        var max_ac_cnt = max_u16_limit if max_ac_per_ch > max_u16_limit // n_dct else n_dct * max_ac_per_ch
        if total_ac_cnt > max_ac_cnt:
            return False

    var unknown_bytes = List[UInt8]()
    if unknown_comp_sz > 0:
        unknown_bytes = inflate_zlib(data, p, unknown_uncomp_sz, unknown_comp_sz)
        if len(unknown_bytes) != unknown_uncomp_sz:
            return False
        p += unknown_comp_sz

    var ac_u16 = List[UInt16]()
    if total_ac_cnt > 0:
        if ac_compression == 0:
            var hres = _exr_huf_uncompress(data, p, ac_comp_sz, total_ac_cnt)
            if not hres[0]:
                return False
            ac_u16 = hres[1].copy()
        else:
            var inf_ac = inflate_zlib(data, p, total_ac_cnt * 2, ac_comp_sz)
            if len(inf_ac) != total_ac_cnt * 2:
                return False
            ac_u16 = List[UInt16](capacity=min(total_ac_cnt, 1 << 20))
            for i in range(total_ac_cnt):
                ac_u16.append(UInt16(_le_u16(inf_ac, i * 2)))
    p += ac_comp_sz

    var dc_u16 = List[UInt16]()
    if total_dc_cnt > 0:
        var inf_dc = inflate_zlib(data, p, total_dc_cnt * 2, dc_comp_sz)
        if len(inf_dc) != total_dc_cnt * 2:
            return False
        var raw_dc = _exr_undo_predictor_and_reorder(inf_dc)
        if len(raw_dc) != total_dc_cnt * 2:
            return False
        dc_u16 = List[UInt16](capacity=min(total_dc_cnt, 1 << 20))
        for i in range(total_dc_cnt):
            dc_u16.append(UInt16(_le_u16(raw_dc, i * 2)))
    p += dc_comp_sz

    var rle_raw = List[UInt8]()
    if rle_comp_sz > 0:
        var inf_rle = inflate_zlib(data, p, rle_uncomp_sz, rle_comp_sz)
        if len(inf_rle) != rle_uncomp_sz:
            return False
        var rres = _exr_rle_uncompress(inf_rle, 0, len(inf_rle), rle_raw_sz)
        if not rres[0]:
            return False
        rle_raw = rres[1].copy()
    p += rle_comp_sz

    # Build DCT channel block grids
    var dct_ch_indices = List[Int]()
    for ci in range(n_ch):
        if ch_scheme[ci] == 1:
            dct_ch_indices.append(ci)

    if len(dct_ch_indices) > 0:
        var n_dct = len(dct_ch_indices)
        var expected_dc = n_dct * n_blocks
        if len(dc_u16) != expected_dc:
            return False

        # Reconstruct spatial 8x8 blocks: DC stream is channel-major, AC stream is block-major
        comptime _DWA_ZZ = SIMD[DType.uint8, 64](
            0, 1, 8, 16, 9, 2, 3, 10,
            17, 24, 32, 25, 18, 11, 4, 5,
            12, 19, 26, 33, 40, 48, 41, 34,
            27, 20, 13, 6, 7, 14, 21, 28,
            35, 42, 49, 56, 57, 50, 43, 36,
            29, 22, 15, 23, 30, 37, 44, 51,
            58, 59, 52, 45, 38, 31, 39, 46,
            53, 60, 61, 54, 47, 55, 62, 63,
        )
        var dct_planes = List[List[Float32]](capacity=n_dct)
        for _ in range(n_dct):
            dct_planes.append(List[Float32](length=bw * bh, fill=0.0))
        var ac_cursor = 0
        var coeff = List[Float32](length=64, fill=0.0)
        var spatial = List[Float32](length=64, fill=0.0)

        for by in range(nby):
            var th = min(8, bh - by * 8)
            for bx in range(nbx):
                var tw = min(8, bw - bx * 8)
                var blk_idx = by * nbx + bx
                for di in range(n_dct):
                    for i in range(64):
                        coeff[i] = 0.0
                    coeff[0] = _f16_signed_to_f32(Int(dc_u16[di * n_blocks + blk_idx]))
                    var k = 1
                    while k < 64:
                        if ac_cursor >= len(ac_u16):
                            return False
                        var v = Int(ac_u16[ac_cursor])
                        ac_cursor += 1
                        if (v & 0xFF00) == 0xFF00:
                            var run = v & 0xFF
                            if run == 0:
                                break
                            k += run
                            if k > 64:
                                return False
                        else:
                            coeff[Int(_DWA_ZZ[k])] = _f16_signed_to_f32(v)
                            k += 1
                    _exr_dwa_idct_8x8(coeff, spatial)
                    for ly in range(th):
                        for lx in range(tw):
                            dct_planes[di][(by * 8 + ly) * bw + bx * 8 + lx] = spatial[ly * 8 + lx]

        # Group CSC triplets (stream planes are [Y, Cb, Cr], output mapped by csc_idx 0=R, 1=G, 2=B)
        var used_dct = List[Bool](length=n_dct, fill=False)
        for di in range(n_dct):
            if used_dct[di]:
                continue
            var ci = dct_ch_indices[di]
            if ch_csc[ci] >= 0:
                var layer = _exr_channel_layer_prefix(ch_names[ci])
                var c_idx = [-1, -1, -1]
                var trip_planes = List[Int]()
                for dj in range(di, n_dct):
                    var cj = dct_ch_indices[dj]
                    if ch_csc[cj] >= 0 and ch_csc[cj] <= 2 and _exr_channel_layer_prefix(ch_names[cj]) == layer:
                        if c_idx[ch_csc[cj]] < 0:
                            c_idx[ch_csc[cj]] = dj
                            trip_planes.append(dj)
                if c_idx[0] >= 0 and c_idx[1] >= 0 and c_idx[2] >= 0 and len(trip_planes) == 3:
                    used_dct[c_idx[0]] = True
                    used_dct[c_idx[1]] = True
                    used_dct[c_idx[2]] = True
                    var role_r = ch_rgb_role[dct_ch_indices[c_idx[0]]]
                    var role_g = ch_rgb_role[dct_ch_indices[c_idx[1]]]
                    var role_b = ch_rgb_role[dct_ch_indices[c_idx[2]]]
                    var y_plane_idx = trip_planes[0]
                    var cb_plane_idx = trip_planes[1]
                    var cr_plane_idx = trip_planes[2]
                    for ly in range(bh):
                        for lx in range(bw):
                            var p_i = ly * bw + lx
                            var y_v = dct_planes[y_plane_idx][p_i]
                            var cb_v = dct_planes[cb_plane_idx][p_i]
                            var cr_v = dct_planes[cr_plane_idx][p_i]
                            var r_nl = y_v + Float32(1.5747) * cr_v
                            var g_nl = y_v - Float32(0.1873) * cb_v - Float32(0.4682) * cr_v
                            var b_nl = y_v + Float32(1.8556) * cb_v
                            if role_r >= 0:
                                _exr_write_channel_val(img, dst_x0 + lx, dst_y0 + ly, role_r, _dwa_to_linear(r_nl))
                            if role_g >= 0:
                                _exr_write_channel_val(img, dst_x0 + lx, dst_y0 + ly, role_g, _dwa_to_linear(g_nl))
                            if role_b >= 0:
                                _exr_write_channel_val(img, dst_x0 + lx, dst_y0 + ly, role_b, _dwa_to_linear(b_nl))
                    continue

            used_dct[di] = True
            var role = ch_rgb_role[ci]
            if role >= 0:
                for ly in range(bh):
                    for lx in range(bw):
                        _exr_write_channel_val(img, dst_x0 + lx, dst_y0 + ly, role, _dwa_to_linear(dct_planes[di][ly * bw + lx]))

    # Handle any RLE or UNKNOWN channels that carry RGB/Y
    var rle_cursor = 0
    var unk_cursor = 0
    for ci in range(n_ch):
        var bsz = ch_byte_sizes[ci]
        var ch_bytes = bw * bh * bsz
        var role = ch_rgb_role[ci]
        var ptype = ch_types[ci]
        if ch_scheme[ci] == 2:
            if rle_cursor + ch_bytes > len(rle_raw):
                return False
            if role >= 0:
                var px_cnt = bw * bh
                for pi in range(px_cnt):
                    var ly = pi // bw
                    var lx = pi % bw
                    var val_f = Float32(0.0)
                    if ptype == EXR_PIXEL_HALF:
                        var lo_b = Int(rle_raw[rle_cursor + px_cnt + pi])
                        var hi_b = Int(rle_raw[rle_cursor + pi])
                        val_f = _f16_signed_to_f32((hi_b << 8) | lo_b)
                    elif ptype == EXR_PIXEL_FLOAT:
                        var b0 = UInt32(rle_raw[rle_cursor + 3 * px_cnt + pi])
                        var b1 = UInt32(rle_raw[rle_cursor + 2 * px_cnt + pi])
                        var b2 = UInt32(rle_raw[rle_cursor + px_cnt + pi])
                        var b3 = UInt32(rle_raw[rle_cursor + pi])
                        val_f = bitcast[DType.float32](b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
                    _exr_write_channel_val(img, dst_x0 + lx, dst_y0 + ly, role, val_f)
            rle_cursor += ch_bytes
        elif ch_scheme[ci] == 0:
            if unk_cursor + ch_bytes > len(unknown_bytes):
                return False
            if role >= 0:
                for ly in range(bh):
                    for lx in range(bw):
                        var off = unk_cursor + (ly * bw + lx) * bsz
                        var val_f = Float32(0.0)
                        if ptype == EXR_PIXEL_HALF:
                            val_f = _f16_signed_to_f32(_le_u16(unknown_bytes, off))
                        elif ptype == EXR_PIXEL_FLOAT:
                            var u32_v = (
                                UInt32(unknown_bytes[off])
                                | (UInt32(unknown_bytes[off + 1]) << 8)
                                | (UInt32(unknown_bytes[off + 2]) << 16)
                                | (UInt32(unknown_bytes[off + 3]) << 24)
                            )
                            val_f = bitcast[DType.float32](u32_v)
                        _exr_write_channel_val(img, dst_x0 + lx, dst_y0 + ly, role, val_f)
            unk_cursor += ch_bytes

    return True


@always_inline
def _exr_level_size(dim: Int, level: Int, rmode: Int) -> Int:
    var b = 1 << level
    var sz = dim // b
    if rmode == 1 and sz * b < dim:
        sz += 1
    return max(1, sz)


@always_inline
def _exr_round_log2(x: Int, rmode: Int) -> Int:
    var v = max(1, x)
    var l = 0
    var p = 1
    while (p << 1) <= v:
        p <<= 1
        l += 1
    if rmode == 1 and p < v:
        l += 1
    return l


def _exr_decode_chunk_into(
    data: List[UInt8],
    data_start: Int,
    packed_sz: Int,
    compression: Int,
    bw: Int,
    bh: Int,
    ch_names: List[String],
    ch_types: List[Int],
    ch_byte_sizes: List[Int],
    ch_rgb_role: List[Int],
    dst_x0: Int,
    dst_y0: Int,
    mut img: HdrImage,
) -> Bool:
    if bw <= 0 or bh <= 0 or len(ch_types) == 0:
        return False
    comptime EXR_MAX_CHUNK_BYTES: Int = 128 * 1024 * 1024
    var bytes_per_pixel = 0
    for ci in range(len(ch_types)):
        bytes_per_pixel += ch_byte_sizes[ci]
    var px_cnt = bw * bh
    if bytes_per_pixel <= 0 or px_cnt <= 0 or bytes_per_pixel > EXR_MAX_CHUNK_BYTES // px_cnt:
        return False
    var expected_raw = px_cnt * bytes_per_pixel

    if compression == EXR_PIZ_COMPRESSION:
        return _exr_decode_piz_block(
            data, data_start, packed_sz, bw, bh, ch_types, ch_byte_sizes, ch_rgb_role, expected_raw, dst_x0, dst_y0, img
        )
    if compression == EXR_DWAA_COMPRESSION or compression == EXR_DWAB_COMPRESSION:
        return _exr_decode_dwa_block(
            data, data_start, packed_sz, bw, bh, ch_names, ch_types, ch_byte_sizes, ch_rgb_role, expected_raw, dst_x0, dst_y0, img
        )

    var raw_block: List[UInt8]
    if compression == EXR_NO_COMPRESSION or packed_sz == expected_raw:
        if packed_sz < expected_raw:
            return False
        raw_block = List[UInt8](length=expected_raw, fill=0)
        for k in range(expected_raw):
            raw_block[k] = data[data_start + k]
    elif compression == EXR_RLE_COMPRESSION:
        var rres = _exr_rle_uncompress(data, data_start, packed_sz, expected_raw)
        if not rres[0]:
            return False
        raw_block = _exr_undo_predictor_and_reorder(rres[1])
    else:
        if compression != EXR_ZIPS_COMPRESSION and compression != EXR_ZIP_COMPRESSION:
            return False
        if packed_sz <= 0:
            return False
        var inflated = inflate_zlib(data, data_start, expected_raw, packed_sz)
        if len(inflated) != expected_raw:
            return False
        raw_block = _exr_undo_predictor_and_reorder(inflated)

    var r_cursor = 0
    for ly in range(bh):
        var dst_y = dst_y0 + ly
        for ci in range(len(ch_names)):
            var role = ch_rgb_role[ci]
            var ptype = ch_types[ci]
            var bsz = ch_byte_sizes[ci]
            if role < 0:
                r_cursor += bsz * bw
                continue
            for x in range(bw):
                var val_f = Float32(0.0)
                if ptype == EXR_PIXEL_HALF:
                    var h16 = Int(raw_block[r_cursor]) | (Int(raw_block[r_cursor + 1]) << 8)
                    val_f = _f16_signed_to_f32(h16)
                elif ptype == EXR_PIXEL_FLOAT:
                    var u32_v = (
                        UInt32(raw_block[r_cursor])
                        | (UInt32(raw_block[r_cursor + 1]) << 8)
                        | (UInt32(raw_block[r_cursor + 2]) << 16)
                        | (UInt32(raw_block[r_cursor + 3]) << 24)
                    )
                    val_f = bitcast[DType.float32](u32_v)
                r_cursor += bsz
                _exr_write_channel_val(img, dst_x0 + x, dst_y, role, val_f)
    return True


def decode_exr_fp16(data: List[UInt8]) -> HdrImage:
    """Decodes OpenEXR v2 scanline & tiled `.exr` (`HALF`/`FLOAT`, `NONE`/`RLE`/`ZIPS`/`ZIP`/`PIZ`/`DWAA`/`DWAB`)."""
    var img = HdrImage()
    var n = len(data)
    if n < 32 or _le_i32(data, 0) != EXR_MAGIC:
        return img^
    var ver_word = _le_i32(data, 4)
    if (ver_word & 0xFF) != 2 or (ver_word & 0x800) != 0 or (ver_word & 0x1000) != 0:
        return img^
    var is_tiled = (ver_word & 0x200) != 0

    var pos = 8
    var x_min = 0; var y_min = 0; var x_max = -1; var y_max = -1
    var compression = EXR_NO_COMPRESSION
    var ch_names = List[String]()
    var ch_types = List[Int]()
    var has_tiles = False
    var tile_x = 0; var tile_y = 0; var level_mode = 0; var rounding_mode = 0
    var has_chromaticities = False
    var chromaticities = List[Float32]()

    while pos < n:
        if data[pos] == 0:
            pos += 1
            break
        var nm = _read_cstr(data, pos, n)
        pos = nm[1]
        var tp = _read_cstr(data, pos, n)
        pos = tp[1]
        if pos + 4 > n:
            return img^
        var attr_sz = _le_i32(data, pos)
        pos += 4
        if attr_sz < 0 or pos + attr_sz > n:
            return img^

        if nm[0] == "dataWindow" and attr_sz == 16:
            x_min = _le_i32(data, pos)
            y_min = _le_i32(data, pos + 4)
            x_max = _le_i32(data, pos + 8)
            y_max = _le_i32(data, pos + 12)
        elif nm[0] == "compression" and attr_sz == 1:
            compression = Int(data[pos])
        elif nm[0] == "chromaticities" and attr_sz == 32:
            chromaticities = List[Float32](capacity=8)
            for ci in range(8):
                var o = pos + ci * 4
                var u32_v = (
                    UInt32(data[o])
                    | (UInt32(data[o + 1]) << 8)
                    | (UInt32(data[o + 2]) << 16)
                    | (UInt32(data[o + 3]) << 24)
                )
                chromaticities.append(bitcast[DType.float32](u32_v))
            has_chromaticities = True
        elif nm[0] == "tiles" and attr_sz == 9:
            has_tiles = True
            tile_x = _le_i32(data, pos)
            tile_y = _le_i32(data, pos + 4)
            var mode_b = Int(data[pos + 8])
            level_mode = mode_b & 0x0F
            rounding_mode = (mode_b >> 4) & 0x0F
        elif nm[0] == "channels":
            var cp = pos
            var c_end = pos + attr_sz
            while cp < c_end:
                if data[cp] == 0:
                    break
                var cn = _read_cstr(data, cp, c_end)
                cp = cn[1]
                if cp + 16 > c_end:
                    return img^
                var ptype = _le_i32(data, cp)
                var xs = _le_i32(data, cp + 8)
                var ys = _le_i32(data, cp + 12)
                if (ptype != EXR_PIXEL_HALF and ptype != EXR_PIXEL_FLOAT) or xs != 1 or ys != 1:
                    return img^
                ch_names.append(cn[0])
                ch_types.append(ptype)
                cp += 16

        pos += attr_sz

    var width = x_max - x_min + 1
    var height = y_max - y_min + 1
    if (
        width <= 0
        or height <= 0
        or len(ch_names) == 0
        or width > 33_554_432
        or height > 33_554_432
        or width > 33_554_432 // height
    ):
        return img^
    if (
        compression != EXR_NO_COMPRESSION
        and compression != EXR_RLE_COMPRESSION
        and compression != EXR_ZIPS_COMPRESSION
        and compression != EXR_ZIP_COMPRESSION
        and compression != EXR_PIZ_COMPRESSION
        and compression != EXR_DWAA_COMPRESSION
        and compression != EXR_DWAB_COMPRESSION
    ):
        return img^

    if is_tiled:
        if not has_tiles or tile_x <= 0 or tile_y <= 0 or level_mode > 2 or rounding_mode > 1:
            return img^
        if tile_x > 33_554_432 or tile_y > 33_554_432 or tile_x * tile_y > 33_554_432:
            return img^

    var ch_byte_sizes = List[Int](capacity=len(ch_types))
    var ch_rgb_role = List[Int](capacity=len(ch_names))  # 0=R, 1=G, 2=B, 3=Y, -1=other
    var has_exact_rgb = False
    var has_exact_y = False
    var first_rgb_prefix = String()
    var has_layer_rgb = False
    var first_y_prefix = String()
    var has_layer_y = False
    for ci in range(len(ch_names)):
        ref nm = ch_names[ci]
        if nm == "R" or nm == "G" or nm == "B":
            has_exact_rgb = True
        elif nm == "Y":
            has_exact_y = True
        elif _exr_suffix_match(nm, "R", False) or _exr_suffix_match(nm, "G", False) or _exr_suffix_match(nm, "B", False):
            var pfx = _exr_channel_layer_prefix(nm)
            if not has_layer_rgb:
                first_rgb_prefix = pfx
                has_layer_rgb = True
            elif pfx == "beauty" or pfx == "rgba" or pfx == "RGBA":
                first_rgb_prefix = pfx
        elif _exr_suffix_match(nm, "Y", False):
            if not has_layer_y:
                first_y_prefix = _exr_channel_layer_prefix(nm)
                has_layer_y = True

    var has_alpha_ch = False
    for ci in range(len(ch_names)):
        var bsz = 2 if ch_types[ci] == EXR_PIXEL_HALF else 4
        ch_byte_sizes.append(bsz)
        ref nm = ch_names[ci]
        if has_exact_rgb:
            if nm == "R":
                ch_rgb_role.append(0)
            elif nm == "G":
                ch_rgb_role.append(1)
            elif nm == "B":
                ch_rgb_role.append(2)
            elif nm == "A":
                ch_rgb_role.append(4)
                has_alpha_ch = True
            else:
                ch_rgb_role.append(-1)
        elif has_layer_rgb:
            var pfx = _exr_channel_layer_prefix(nm)
            if pfx == first_rgb_prefix and _exr_suffix_match(nm, "R", False):
                ch_rgb_role.append(0)
            elif pfx == first_rgb_prefix and _exr_suffix_match(nm, "G", False):
                ch_rgb_role.append(1)
            elif pfx == first_rgb_prefix and _exr_suffix_match(nm, "B", False):
                ch_rgb_role.append(2)
            elif (pfx == first_rgb_prefix and _exr_suffix_match(nm, "A", False)) or nm == "A":
                ch_rgb_role.append(4)
                has_alpha_ch = True
            else:
                ch_rgb_role.append(-1)
        elif has_exact_y:
            if nm == "Y":
                ch_rgb_role.append(3)
            elif nm == "A":
                ch_rgb_role.append(4)
                has_alpha_ch = True
            else:
                ch_rgb_role.append(-1)
        elif has_layer_y:
            var pfx = _exr_channel_layer_prefix(nm)
            if pfx == first_y_prefix and _exr_suffix_match(nm, "Y", False):
                ch_rgb_role.append(3)
            elif (pfx == first_y_prefix and _exr_suffix_match(nm, "A", False)) or nm == "A":
                ch_rgb_role.append(4)
                has_alpha_ch = True
            else:
                ch_rgb_role.append(-1)
        else:
            if nm == "A":
                ch_rgb_role.append(4)
                has_alpha_ch = True
            else:
                ch_rgb_role.append(-1)

    if is_tiled:
        var ntx0 = (width + tile_x - 1) // tile_x
        var nty0 = (height + tile_y - 1) // tile_y
        var expected_l0_tiles = ntx0 * nty0
        var n_chunks = 0
        if level_mode == 0:
            n_chunks = expected_l0_tiles
        elif level_mode == 1:
            var nx_lv = _exr_round_log2(width, rounding_mode) + 1
            var ny_lv = _exr_round_log2(height, rounding_mode) + 1
            var n_lv = max(nx_lv, ny_lv)
            for lv in range(n_lv):
                var lw = _exr_level_size(width, lv, rounding_mode)
                var lh = _exr_level_size(height, lv, rounding_mode)
                n_chunks += ((lw + tile_x - 1) // tile_x) * ((lh + tile_y - 1) // tile_y)
        else:
            var nx_lv = _exr_round_log2(width, rounding_mode) + 1
            var ny_lv = _exr_round_log2(height, rounding_mode) + 1
            for ly in range(ny_lv):
                var lh = _exr_level_size(height, ly, rounding_mode)
                var nty = (lh + tile_y - 1) // tile_y
                for lx in range(nx_lv):
                    var lw = _exr_level_size(width, lx, rounding_mode)
                    n_chunks += ((lw + tile_x - 1) // tile_x) * nty

        if n_chunks <= 0 or n_chunks > (n - pos) // 8:
            return HdrImage()
        var offsets = List[Int](capacity=n_chunks)
        for c_idx in range(n_chunks):
            var c_off = _le_u64(data, pos + c_idx * 8)
            if c_off < 0 or c_off > n - 20:
                return HdrImage()
            var packed_sz = _le_i32(data, c_off + 16)
            if packed_sz < 0 or packed_sz > n - (c_off + 20):
                return HdrImage()
            offsets.append(c_off)

        img.width = width
        img.height = height
        img.pixels = List[Vec3](length=width * height, fill=Vec3(0.0, 0.0, 0.0))
        if has_alpha_ch:
            img.has_alpha = True
            img.alpha = List[Float32](length=width * height, fill=Float32(1.0))

        var seen_l0 = List[Bool](length=expected_l0_tiles, fill=False)
        var l0_decoded = 0
        for c_idx in range(n_chunks):
            var c_off = offsets[c_idx]
            var tx_idx = _le_i32(data, c_off)
            var ty_idx = _le_i32(data, c_off + 4)
            var lx = _le_i32(data, c_off + 8)
            var ly = _le_i32(data, c_off + 12)
            var packed_sz = _le_i32(data, c_off + 16)
            var data_start = c_off + 20
            if lx < 0 or ly < 0:
                return HdrImage()
            if lx != 0 or ly != 0:
                continue
            if tx_idx < 0 or ty_idx < 0 or tx_idx >= ntx0 or ty_idx >= nty0:
                return HdrImage()
            var tx0 = tx_idx * tile_x
            var ty0 = ty_idx * tile_y
            var tw = min(tile_x, width - tx0)
            var th = min(tile_y, height - ty0)
            if not _exr_decode_chunk_into(
                data, data_start, packed_sz, compression, tw, th, ch_names, ch_types, ch_byte_sizes, ch_rgb_role, tx0, ty0, img
            ):
                return HdrImage()
            var tid = ty_idx * ntx0 + tx_idx
            if not seen_l0[tid]:
                seen_l0[tid] = True
                l0_decoded += 1

        if l0_decoded != expected_l0_tiles:
            return HdrImage()

        if has_chromaticities:
            _apply_rec709_chromaticities_adaptation(img, chromaticities)
        img.valid = True
        return img^

    var lines_per_block = 1
    if compression == EXR_ZIP_COMPRESSION:
        lines_per_block = 16
    elif compression == EXR_PIZ_COMPRESSION or compression == EXR_DWAA_COMPRESSION:
        lines_per_block = 32
    elif compression == EXR_DWAB_COMPRESSION:
        lines_per_block = 256

    var num_blocks = (height + lines_per_block - 1) // lines_per_block
    if num_blocks <= 0 or num_blocks > (n - pos) // 8:
        return img^

    var offsets = List[Int](capacity=num_blocks)
    for b_idx in range(num_blocks):
        var c_off = _le_u64(data, pos + b_idx * 8)
        if c_off < 0 or c_off > n - 8:
            return HdrImage()
        var packed_sz = _le_i32(data, c_off + 4)
        if packed_sz < 0 or packed_sz > n - (c_off + 8):
            return HdrImage()
        offsets.append(c_off)

    img.width = width
    img.height = height
    img.pixels = List[Vec3](length=width * height, fill=Vec3(0.0, 0.0, 0.0))
    if has_alpha_ch:
        img.has_alpha = True
        img.alpha = List[Float32](length=width * height, fill=Float32(1.0))

    var seen_rows = List[Bool](length=height, fill=False)
    var blocks_decoded = 0
    var rows_decoded = 0
    for b_idx in range(num_blocks):
        var c_off = offsets[b_idx]
        var y_coord = _le_i32(data, c_off)
        var packed_sz = _le_i32(data, c_off + 4)
        var data_start = c_off + 8

        var rel_y0 = y_coord - y_min
        var block_lines = min(lines_per_block, height - rel_y0)
        if rel_y0 < 0 or rel_y0 >= height or block_lines <= 0:
            return HdrImage()
        for ry in range(rel_y0, rel_y0 + block_lines):
            if seen_rows[ry]:
                return HdrImage()
            seen_rows[ry] = True
            rows_decoded += 1
        if not _exr_decode_chunk_into(
            data, data_start, packed_sz, compression, width, block_lines, ch_names, ch_types, ch_byte_sizes, ch_rgb_role, 0, rel_y0, img
        ):
            return HdrImage()
        blocks_decoded += 1

    if blocks_decoded != num_blocks or rows_decoded != height:
        return HdrImage()

    if has_chromaticities:
        _apply_rec709_chromaticities_adaptation(img, chromaticities)
    img.valid = True
    return img^


def decode_hdr_or_exr(data: List[UInt8]) -> HdrImage:
    """Auto-detects OpenEXR `.exr` (`0x01312F76`) vs Radiance `.hdr` (`#?`) from raw bytes."""
    if len(data) >= 4 and _le_i32(data, 0) == EXR_MAGIC:
        return decode_exr_fp16(data)
    return decode_radiance_hdr(data)
