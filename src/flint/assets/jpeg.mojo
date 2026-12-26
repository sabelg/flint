"""Native sequential (`SOF0`/`SOF1`) & progressive (`SOF2`) JPEG decoder/encoder & unified PNG/JPEG/KTX2/WebP auto-decoder."""
from std.math import cos, max, min, sqrt
from flint.assets.image import NativeImage, decode_png
from flint.assets.ktx2 import decode_ktx2, is_ktx2_magic
from flint.assets.webp import decode_webp, is_webp_magic


def jpeg_be16(data: List[UInt8], offset: Int) -> Int:
    if offset < 0 or offset + 2 > len(data):
        return -1
    return (Int(data[offset]) << 8) | Int(data[offset + 1])


@always_inline
def jpeg_zigzag(index: Int) -> Int:
    comptime _ZIGZAG = SIMD[DType.uint8, 64](
        0, 1, 8, 16, 9, 2, 3, 10,
        17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63,
    )
    return Int(_ZIGZAG[index])


comptime JPEG_HUFF_FAST_BITS = 10
comptime JPEG_HUFF_FAST_SIZE = 1024  # 1 << 10


struct JpegBits(Copyable, Movable):
    var ptr: Int
    var length: Int
    var position: Int
    var bit_buf: UInt64
    var bit_count: Int
    var hit_marker: Bool
    var valid: Bool

    def __init__(out self, data: List[UInt8], start: Int):
        self.ptr = Int(data.unsafe_ptr())
        self.length = len(data)
        self.position = start
        self.bit_buf = 0
        self.bit_count = 0
        self.hit_marker = False
        self.valid = start >= 0 and start <= self.length and self.ptr != 0

    @always_inline
    def _byte(self, idx: Int) -> Int:
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=self.ptr)
        return Int(p[unsafe_offset=idx])

    @always_inline
    def refill(mut self):
        var p = Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=self.ptr)
        while self.bit_count <= 56:
            if self.position >= self.length or self.hit_marker:
                break
            var b = Int(p[unsafe_offset=self.position])
            if b == 0xFF:
                if self.position + 1 >= self.length:
                    self.hit_marker = True
                    break
                var nxt = Int(p[unsafe_offset=self.position + 1])
                if nxt == 0x00:
                    self.position += 2
                    self.bit_buf |= UInt64(0xFF) << UInt64(56 - self.bit_count)
                    self.bit_count += 8
                else:
                    # Real JPEG marker (e.g. RSTm / EOI / SOS): stop without consuming it.
                    self.hit_marker = True
                    break
            else:
                self.position += 1
                self.bit_buf |= UInt64(b) << UInt64(56 - self.bit_count)
                self.bit_count += 8

    @always_inline
    def read_bit(mut self) -> Int:
        if self.bit_count == 0:
            self.refill()
            if self.bit_count == 0:
                self.valid = False
                return 0
        var b = Int(self.bit_buf >> UInt64(63))
        self.bit_buf <<= UInt64(1)
        self.bit_count -= 1
        return b

    @always_inline
    def read_bits(mut self, count: Int) -> Int:
        if count <= 0:
            return 0
        if self.bit_count < count:
            self.refill()
            if self.bit_count < count:
                self.valid = False
                return 0
        var res = Int(self.bit_buf >> UInt64(64 - count))
        self.bit_buf <<= UInt64(count)
        self.bit_count -= count
        return res

    def restart(mut self) -> Bool:
        if self.bit_count >= 8:
            self.valid = False
            return False
        self.bit_buf = 0
        self.bit_count = 0
        self.hit_marker = False
        while self.position < self.length and self._byte(self.position) != 255:
            # No unaligned extra bytes allowed; fail unless right at 0xFF
            self.valid = False
            return False
        while self.position + 1 < self.length and self._byte(self.position) == 255 and self._byte(self.position + 1) == 255:
            self.position += 1
        if self.position + 2 > self.length or self._byte(self.position) != 255:
            self.valid = False
            return False
        var marker = self._byte(self.position + 1)
        self.position += 2
        if marker < 208 or marker > 215:
            self.valid = False
            return False
        return True


struct JpegHuffman(Copyable, Movable):
    var minimum: Array[Int, 17]
    var maximum: Array[Int, 17]
    var offsets: Array[Int, 17]
    var symbols: Array[Int, 256]
    var fast_lut: Array[Int16, JPEG_HUFF_FAST_SIZE]
    var num_symbols: Int
    var valid: Bool

    def __init__(out self):
        self.minimum = Array[Int, 17](fill=0)
        self.maximum = Array[Int, 17](fill=-1)
        self.offsets = Array[Int, 17](fill=0)
        self.symbols = Array[Int, 256](fill=0)
        self.fast_lut = Array[Int16, JPEG_HUFF_FAST_SIZE](fill=0)
        self.num_symbols = 0
        self.valid = False

    def build(mut self, counts: List[Int], mut symbols: List[Int]):
        self.minimum = Array[Int, 17](fill=0)
        self.maximum = Array[Int, 17](fill=-1)
        self.offsets = Array[Int, 17](fill=0)
        self.symbols = Array[Int, 256](fill=0)
        self.fast_lut = Array[Int16, JPEG_HUFF_FAST_SIZE](fill=0)
        var n_sym = len(symbols)
        if n_sym > 256:
            self.num_symbols = 0
            self.valid = False
            return
        self.num_symbols = n_sym
        for i in range(n_sym):
            self.symbols[i] = symbols[i]
        var code = 0
        var offset = 0
        for length in range(1, 17):
            var c_len = counts[length]
            self.minimum[length] = code
            self.offsets[length] = offset
            if c_len > 0:
                self.maximum[length] = code + c_len - 1
                if length <= JPEG_HUFF_FAST_BITS:
                    var shift = JPEG_HUFF_FAST_BITS - length
                    var fill_count = 1 << shift
                    for k in range(c_len):
                        var sym_idx = offset + k
                        if sym_idx < n_sym:
                            var sym = self.symbols[sym_idx] & 0xFF
                            var entry = Int16((length << 8) | sym)
                            var base = (code + k) << shift
                            if base >= 0 and base + fill_count <= JPEG_HUFF_FAST_SIZE:
                                for f in range(fill_count):
                                    self.fast_lut[base + f] = entry
            code = (code + c_len) << 1
            offset += c_len
        self.valid = offset == n_sym

    @always_inline
    def decode(self, mut bits: JpegBits) -> Int:
        if bits.bit_count < 16:
            bits.refill()
        if bits.bit_count == 0:
            bits.valid = False
            return -1
        var peek10 = Int(bits.bit_buf >> UInt64(64 - JPEG_HUFF_FAST_BITS))
        var entry = Int(self.fast_lut[peek10])
        if entry != 0:
            var nbits = entry >> 8
            if nbits <= bits.bit_count:
                bits.bit_buf <<= UInt64(nbits)
                bits.bit_count -= nbits
                return entry & 0xFF
            bits.valid = False
            return -1
        var max_len = min(16, bits.bit_count)
        for length in range(JPEG_HUFF_FAST_BITS + 1, max_len + 1):
            var code = Int(bits.bit_buf >> UInt64(64 - length))
            if self.maximum[length] >= 0 and code >= self.minimum[length] and code <= self.maximum[length]:
                var index = self.offsets[length] + code - self.minimum[length]
                if index < 0 or index >= self.num_symbols:
                    bits.valid = False
                    return -1
                bits.bit_buf <<= UInt64(length)
                bits.bit_count -= length
                return self.symbols[index]
        bits.valid = False
        return -1


struct JpegComponent(Copyable, Movable):
    var identifier: Int
    var horizontal: Int
    var vertical: Int
    var quantization: Int
    var dc_table: Int
    var ac_table: Int
    var predictor: Int
    var stride: Int
    var rows: Int
    var blocks_w: Int
    var blocks_h: Int
    var samples: List[UInt8]
    var coeffs: List[Int32]

    def __init__(out self):
        self.identifier = 0
        self.horizontal = 1
        self.vertical = 1
        self.quantization = 0
        self.dc_table = 0
        self.ac_table = 0
        self.predictor = 0
        self.stride = 0
        self.rows = 0
        self.blocks_w = 0
        self.blocks_h = 0
        self.samples = List[UInt8]()
        self.coeffs = List[Int32]()


@always_inline
def jpeg_extend(mut bits: JpegBits, size: Int) -> Int:
    if size == 0:
        return 0
    var value = bits.read_bits(size)
    if value < (1 << (size - 1)):
        value -= (1 << size) - 1
    return value


@always_inline
def jpeg_level(value: Float32) -> UInt8:
    var shifted = value + 128.0
    if shifted <= 0:
        return 0
    if shifted >= 255:
        return 255
    return UInt8(Int(shifted + 0.5))


@always_inline
def _jpeg_clamp_u8(v: Int) -> UInt8:
    if v <= 0:
        return UInt8(0)
    if v >= 255:
        return UInt8(255)
    return UInt8(v)


@always_inline
def _jpeg_idct_row_llm(
    s0: Int, s1: Int, s2: Int, s3: Int, s4: Int, s5: Int, s6: Int, s7: Int
) -> SIMD[DType.int32, 8]:
    """1D integer fixed-point Loeffler/LLM butterfly IDCT for one 8-element row (<= 1 LSB error)."""
    if (s1 | s2 | s3 | s4 | s5 | s6 | s7) == 0:
        var dc = s0 << 2
        if dc < -32768:
            dc = -32768
        elif dc > 32767:
            dc = 32767
        return SIMD[DType.int32, 8](Int32(dc))

    var p1 = (s2 + s6) * 2217
    var t2 = p1 + s6 * (-7567)
    var t3 = p1 + s2 * 3135
    var t0 = (s0 + s4) << 12
    var t1 = (s0 - s4) << 12
    var x0 = t0 + t3
    var x3 = t0 - t3
    var x1 = t1 + t2
    var x2 = t1 - t2

    var p3 = s7 + s3
    var p4 = s5 + s1
    var op1 = s7 + s1
    var op2 = s5 + s3
    var p5 = (p3 + p4) * 4816

    var o0 = s7 * 1223
    var o1 = s5 * 8410
    var o2 = s3 * 12586
    var o3 = s1 * 6149
    op1 = op1 * (-3685)
    op2 = op2 * (-10497)
    p3 = p3 * (-8034) + p5
    p4 = p4 * (-1597) + p5

    o3 += op1 + p4
    o2 += op2 + p3
    o1 += op2 + p4
    o0 += op1 + p3

    var v0 = (x0 + o3 + 512) >> 10
    var v1 = (x1 + o2 + 512) >> 10
    var v2 = (x2 + o1 + 512) >> 10
    var v3 = (x3 + o0 + 512) >> 10
    var v4 = (x3 - o0 + 512) >> 10
    var v5 = (x2 - o1 + 512) >> 10
    var v6 = (x1 - o2 + 512) >> 10
    var v7 = (x0 - o3 + 512) >> 10
    var res = SIMD[DType.int32, 8](
        Int32(max(-32768, min(32767, v0))),
        Int32(max(-32768, min(32767, v1))),
        Int32(max(-32768, min(32767, v2))),
        Int32(max(-32768, min(32767, v3))),
        Int32(max(-32768, min(32767, v4))),
        Int32(max(-32768, min(32767, v5))),
        Int32(max(-32768, min(32767, v6))),
        Int32(max(-32768, min(32767, v7))),
    )
    return res


@always_inline
def _jpeg_idct_store_i32(
    coefficients: Array[Int32, 64],
    mut samples: List[UInt8],
    stride: Int,
    block_x: Int,
    block_y: Int,
    ac_count: Int,
):
    """Separable integer Loeffler/LLM butterfly 8x8 IDCT: zero-row shortcut Pass 1 + SIMD8 Pass 2."""
    var dst_p = samples.unsafe_ptr()
    var base = block_y * stride + block_x
    if ac_count == 0:
        var dc = ((Int(coefficients[0]) + 4) >> 3) + 128
        var level = _jpeg_clamp_u8(dc)
        var v8 = SIMD[DType.uint8, 8](level)
        dst_p.unsafe_store(base, v8)
        dst_p.unsafe_store(base + stride, v8)
        dst_p.unsafe_store(base + stride * 2, v8)
        dst_p.unsafe_store(base + stride * 3, v8)
        dst_p.unsafe_store(base + stride * 4, v8)
        dst_p.unsafe_store(base + stride * 5, v8)
        dst_p.unsafe_store(base + stride * 6, v8)
        dst_p.unsafe_store(base + stride * 7, v8)
        return

    # Pass 1: 8 rows (scalar integer butterfly with zero-AC-row shortcut) -> 8 SIMD8 row vectors
    var r0 = _jpeg_idct_row_llm(
        Int(coefficients[0]), Int(coefficients[1]), Int(coefficients[2]), Int(coefficients[3]),
        Int(coefficients[4]), Int(coefficients[5]), Int(coefficients[6]), Int(coefficients[7]),
    )
    var r1 = _jpeg_idct_row_llm(
        Int(coefficients[8]), Int(coefficients[9]), Int(coefficients[10]), Int(coefficients[11]),
        Int(coefficients[12]), Int(coefficients[13]), Int(coefficients[14]), Int(coefficients[15]),
    )
    var r2 = _jpeg_idct_row_llm(
        Int(coefficients[16]), Int(coefficients[17]), Int(coefficients[18]), Int(coefficients[19]),
        Int(coefficients[20]), Int(coefficients[21]), Int(coefficients[22]), Int(coefficients[23]),
    )
    var r3 = _jpeg_idct_row_llm(
        Int(coefficients[24]), Int(coefficients[25]), Int(coefficients[26]), Int(coefficients[27]),
        Int(coefficients[28]), Int(coefficients[29]), Int(coefficients[30]), Int(coefficients[31]),
    )
    var r4 = _jpeg_idct_row_llm(
        Int(coefficients[32]), Int(coefficients[33]), Int(coefficients[34]), Int(coefficients[35]),
        Int(coefficients[36]), Int(coefficients[37]), Int(coefficients[38]), Int(coefficients[39]),
    )
    var r5 = _jpeg_idct_row_llm(
        Int(coefficients[40]), Int(coefficients[41]), Int(coefficients[42]), Int(coefficients[43]),
        Int(coefficients[44]), Int(coefficients[45]), Int(coefficients[46]), Int(coefficients[47]),
    )
    var r6 = _jpeg_idct_row_llm(
        Int(coefficients[48]), Int(coefficients[49]), Int(coefficients[50]), Int(coefficients[51]),
        Int(coefficients[52]), Int(coefficients[53]), Int(coefficients[54]), Int(coefficients[55]),
    )
    var r7 = _jpeg_idct_row_llm(
        Int(coefficients[56]), Int(coefficients[57]), Int(coefficients[58]), Int(coefficients[59]),
        Int(coefficients[60]), Int(coefficients[61]), Int(coefficients[62]), Int(coefficients[63]),
    )

    # Pass 2: all 8 columns simultaneously in SIMD[DType.int32, 8]
    comptime I8 = SIMD[DType.int32, 8]
    var p1 = (r2 + r6) * I8(2217)
    var t2 = p1 + r6 * I8(-7567)
    var t3 = p1 + r2 * I8(3135)
    var t0 = (r0 + r4) << I8(12)
    var t1 = (r0 - r4) << I8(12)
    var x0 = t0 + t3
    var x3 = t0 - t3
    var x1 = t1 + t2
    var x2 = t1 - t2

    var p3 = r7 + r3
    var p4 = r5 + r1
    var op1 = r7 + r1
    var op2 = r5 + r3
    var p5 = (p3 + p4) * I8(4816)

    var o0 = r7 * I8(1223)
    var o1 = r5 * I8(8410)
    var o2 = r3 * I8(12586)
    var o3 = r1 * I8(6149)
    op1 = op1 * I8(-3685)
    op2 = op2 * I8(-10497)
    p3 = p3 * I8(-8034) + p5
    p4 = p4 * I8(-1597) + p5

    o3 = o3 + op1 + p4
    o2 = o2 + op2 + p3
    o1 = o1 + op2 + p4
    o0 = o0 + op1 + p3

    var rnd = I8(65536)
    var bias = I8(128)
    var lo0 = I8(0)
    var hi255 = I8(255)
    dst_p.unsafe_store(base, (((x0 + o3 + rnd) >> I8(17)) + bias).clamp(lo0, hi255).cast[DType.uint8]())
    dst_p.unsafe_store(base + stride, (((x1 + o2 + rnd) >> I8(17)) + bias).clamp(lo0, hi255).cast[DType.uint8]())
    dst_p.unsafe_store(base + stride * 2, (((x2 + o1 + rnd) >> I8(17)) + bias).clamp(lo0, hi255).cast[DType.uint8]())
    dst_p.unsafe_store(base + stride * 3, (((x3 + o0 + rnd) >> I8(17)) + bias).clamp(lo0, hi255).cast[DType.uint8]())
    dst_p.unsafe_store(base + stride * 4, (((x3 - o0 + rnd) >> I8(17)) + bias).clamp(lo0, hi255).cast[DType.uint8]())
    dst_p.unsafe_store(base + stride * 5, (((x2 - o1 + rnd) >> I8(17)) + bias).clamp(lo0, hi255).cast[DType.uint8]())
    dst_p.unsafe_store(base + stride * 6, (((x1 - o2 + rnd) >> I8(17)) + bias).clamp(lo0, hi255).cast[DType.uint8]())
    dst_p.unsafe_store(base + stride * 7, (((x0 - o3 + rnd) >> I8(17)) + bias).clamp(lo0, hi255).cast[DType.uint8]())


def jpeg_idct_store(mut coefficients: List[Float32], mut samples: List[UInt8], stride: Int, block_x: Int, block_y: Int, mut workspace: List[Float32], ac_count: Int):
    var ci = Array[Int32, 64](fill=0)
    for i in range(64):
        var v = coefficients[i]
        ci[i] = Int32(Int(v + Float32(0.5)) if v >= Float32(0.0) else -Int(-v + Float32(0.5)))
    _jpeg_idct_store_i32(ci, samples, stride, block_x, block_y, ac_count)


@always_inline
def _jpeg_decode_block_fast(
    mut bits: JpegBits,
    mut component: JpegComponent,
    quantization: Array[Int32, 64],
    dc: JpegHuffman,
    ac: JpegHuffman,
    mut coefficients: Array[Int32, 64],
    block_x: Int,
    block_y: Int,
):
    for index in range(64):
        coefficients[index] = 0
    var dc_size = dc.decode(bits)
    if dc_size < 0 or dc_size > 16:
        bits.valid = False
        return
    component.predictor += jpeg_extend(bits, dc_size)
    coefficients[0] = Int32(component.predictor) * quantization[0]
    var scan = 1
    var ac_count = 0
    while scan < 64 and bits.valid:
        var symbol = ac.decode(bits)
        if symbol < 0:
            return
        var run = symbol >> 4
        var size = symbol & 15
        if size == 0:
            if run == 15:
                scan += 16
                continue
            break
        scan += run
        if scan >= 64 or size > 16:
            bits.valid = False
            return
        var natural = jpeg_zigzag(scan)
        coefficients[natural] = Int32(jpeg_extend(bits, size)) * quantization[natural]
        ac_count += 1
        scan += 1
    if bits.valid:
        _jpeg_idct_store_i32(coefficients, component.samples, component.stride, block_x, block_y, ac_count)


@always_inline
def jpeg_channel(value: Float32) -> UInt8:
    if value <= 0:
        return 0
    if value >= 255:
        return 255
    return UInt8(Int(value + 0.5))


def _jpeg_decode_prog_block(
    mut bits: JpegBits,
    mut component: JpegComponent,
    dc_table: JpegHuffman,
    ac_table: JpegHuffman,
    bx: Int,
    by: Int,
    ss: Int,
    se: Int,
    ah: Int,
    al: Int,
    mut eobrun: Int,
):
    if bx < 0 or bx >= component.blocks_w or by < 0 or by >= component.blocks_h:
        bits.valid = False
        return
    var off = (by * component.blocks_w + bx) * 64
    if ss == 0:
        if ah == 0:
            if not dc_table.valid:
                bits.valid = False
                return
            var dc_size = dc_table.decode(bits)
            if not bits.valid or dc_size < 0 or dc_size > 16:
                bits.valid = False
                return
            component.predictor += jpeg_extend(bits, dc_size)
            if not bits.valid:
                return
            component.coeffs[off] = Int32(component.predictor) << Int32(al)
        else:
            var b = bits.read_bit()
            if not bits.valid:
                return
            if b != 0:
                component.coeffs[off] |= Int32(1 << al)
        return

    var p1 = Int32(1 << al)
    var m1 = -p1
    var k = ss
    if ah == 0:
        if eobrun > 0:
            eobrun -= 1
            return
        if not ac_table.valid:
            bits.valid = False
            return
        while k <= se and bits.valid:
            var sym = ac_table.decode(bits)
            if not bits.valid or sym < 0:
                bits.valid = False
                return
            var r = sym >> 4
            var s = sym & 15
            if s == 0:
                if r == 15:
                    k += 16
                    if k > se + 1:
                        bits.valid = False
                        return
                else:
                    eobrun = (1 << r) + bits.read_bits(r) - 1
                    if not bits.valid:
                        return
                    break
            else:
                k += r
                if k > se or s > 16:
                    bits.valid = False
                    return
                var val = jpeg_extend(bits, s)
                if not bits.valid:
                    return
                component.coeffs[off + jpeg_zigzag(k)] = Int32(val) * p1
                k += 1
        return

    # AC Refinement scan (Ss > 0, Ah > 0)
    if eobrun == 0:
        if not ac_table.valid:
            bits.valid = False
            return
        while k <= se and bits.valid:
            var sym = ac_table.decode(bits)
            if not bits.valid or sym < 0:
                bits.valid = False
                return
            var r = sym >> 4
            var s = sym & 15
            var new_val: Int32 = 0
            if s == 0:
                if r < 15:
                    eobrun = (1 << r) + bits.read_bits(r)
                    if not bits.valid:
                        return
                    break
            elif s == 1:
                var sign_b = bits.read_bit()
                if not bits.valid:
                    return
                new_val = p1 if sign_b == 1 else m1
            else:
                bits.valid = False
                return

            while k <= se and bits.valid:
                var nat = jpeg_zigzag(k)
                var cur = component.coeffs[off + nat]
                if cur != 0:
                    var ref_b = bits.read_bit()
                    if not bits.valid:
                        return
                    var abs_cur = Int(cur) if cur >= 0 else -Int(cur)
                    if ref_b != 0 and (abs_cur & Int(p1)) == 0:
                        component.coeffs[off + nat] = cur + (p1 if cur > 0 else m1)
                else:
                    if r == 0:
                        break
                    r -= 1
                k += 1
            if not bits.valid:
                return
            if k > se:
                if s != 0:
                    bits.valid = False
                return
            if new_val != 0:
                component.coeffs[off + jpeg_zigzag(k)] = new_val
            k += 1

    if eobrun > 0:
        while k <= se and bits.valid:
            var nat = jpeg_zigzag(k)
            var cur = component.coeffs[off + nat]
            if cur != 0:
                var ref_b = bits.read_bit()
                if not bits.valid:
                    return
                var abs_cur = Int(cur) if cur >= 0 else -Int(cur)
                if ref_b != 0 and (abs_cur & Int(p1)) == 0:
                    component.coeffs[off + nat] = cur + (p1 if cur > 0 else m1)
            k += 1
        eobrun -= 1


@always_inline
def _jpeg_ycbcr_to_argb_deltas(y_s: Int, dr: Int, dg: Int, db: Int) -> UInt32:
    var r = y_s + dr
    var g = y_s - dg
    var b = y_s + db
    if r < 0: r = 0
    elif r > 255: r = 255
    if g < 0: g = 0
    elif g > 255: g = 255
    if b < 0: b = 0
    elif b > 255: b = 255
    return UInt32(0xFF000000) | (UInt32(r) << 16) | (UInt32(g) << 8) | UInt32(b)


def _jpeg_assemble_image(
    mut components: List[JpegComponent],
    width: Int,
    height: Int,
    maximum_horizontal: Int,
    maximum_vertical: Int,
    maximum_size: Int,
) -> NativeImage:
    var image = NativeImage()
    var max_dim = max(1, maximum_size)
    var scale = 1
    while (width + scale - 1) // scale > max_dim or (height + scale - 1) // scale > max_dim:
        scale *= 2
    var out_w = (width + scale - 1) // scale
    var out_h = (height + scale - 1) // scale
    image.width = out_w
    image.height = out_h
    image.pixels = List[UInt32](length=out_w * out_h, fill=0xFF000000)
    var dst_p = image.pixels.unsafe_ptr()

    if len(components) == 1:
        var s0_p = components[0].samples.unsafe_ptr()
        var s0_st = components[0].stride
        if scale == 1:
            for y in range(out_h):
                var src_row = y * s0_st
                var dst_row = y * out_w
                for x in range(out_w):
                    var s = UInt32(s0_p[unsafe_offset=src_row + x])
                    dst_p[unsafe_offset=dst_row + x] = UInt32(0xFF000000) | (s << 16) | (s << 8) | s
        else:
            var v0 = components[0].vertical
            var h0 = components[0].horizontal
            for y in range(out_h):
                var sy = min(height - 1, y * scale)
                var src_row = (sy * v0 // maximum_vertical) * s0_st
                var dst_row = y * out_w
                for x in range(out_w):
                    var sx = min(width - 1, x * scale)
                    var s = UInt32(s0_p[unsafe_offset=src_row + (sx * h0 // maximum_horizontal)])
                    dst_p[unsafe_offset=dst_row + x] = UInt32(0xFF000000) | (s << 16) | (s << 8) | s
        image.valid = True
        return image^

    var y_p = components[0].samples.unsafe_ptr()
    var cb_p = components[1].samples.unsafe_ptr()
    var cr_p = components[2].samples.unsafe_ptr()
    var y_st = components[0].stride
    var cb_st = components[1].stride
    var cr_st = components[2].stride
    var h0 = components[0].horizontal
    var v0 = components[0].vertical
    var h1 = components[1].horizontal
    var v1 = components[1].vertical
    var h2 = components[2].horizontal
    var v2 = components[2].vertical

    if scale == 1 and h0 == 2 and v0 == 2 and h1 == 1 and v1 == 1 and h2 == 1 and v2 == 1 and maximum_horizontal == 2 and maximum_vertical == 2:
        # Fast path: standard 4:2:0 subsampling (0 divisions, shared chroma deltas across 2x2 block)
        var pair_w = out_w >> 1
        var y = 0
        while y + 1 < out_h:
            var cy = y >> 1
            var y_row0 = y * y_st
            var y_row1 = (y + 1) * y_st
            var cb_row = cy * cb_st
            var cr_row = cy * cr_st
            var d_row0 = y * out_w
            var d_row1 = (y + 1) * out_w
            for cx in range(pair_w):
                var cb = Int(cb_p[unsafe_offset=cb_row + cx]) - 128
                var cr = Int(cr_p[unsafe_offset=cr_row + cx]) - 128
                var dr = (91881 * cr + 32768) >> 16
                var dg = (22554 * cb + 46802 * cr + 32768) >> 16
                var db = (116130 * cb + 32768) >> 16
                var x2 = cx << 1
                dst_p[unsafe_offset=d_row0 + x2] = _jpeg_ycbcr_to_argb_deltas(Int(y_p[unsafe_offset=y_row0 + x2]), dr, dg, db)
                dst_p[unsafe_offset=d_row0 + x2 + 1] = _jpeg_ycbcr_to_argb_deltas(Int(y_p[unsafe_offset=y_row0 + x2 + 1]), dr, dg, db)
                dst_p[unsafe_offset=d_row1 + x2] = _jpeg_ycbcr_to_argb_deltas(Int(y_p[unsafe_offset=y_row1 + x2]), dr, dg, db)
                dst_p[unsafe_offset=d_row1 + x2 + 1] = _jpeg_ycbcr_to_argb_deltas(Int(y_p[unsafe_offset=y_row1 + x2 + 1]), dr, dg, db)
            if (out_w & 1) != 0:
                var x = out_w - 1
                var cx = x >> 1
                var cb = Int(cb_p[unsafe_offset=cb_row + cx]) - 128
                var cr = Int(cr_p[unsafe_offset=cr_row + cx]) - 128
                var dr = (91881 * cr + 32768) >> 16
                var dg = (22554 * cb + 46802 * cr + 32768) >> 16
                var db = (116130 * cb + 32768) >> 16
                dst_p[unsafe_offset=d_row0 + x] = _jpeg_ycbcr_to_argb_deltas(Int(y_p[unsafe_offset=y_row0 + x]), dr, dg, db)
                dst_p[unsafe_offset=d_row1 + x] = _jpeg_ycbcr_to_argb_deltas(Int(y_p[unsafe_offset=y_row1 + x]), dr, dg, db)
            y += 2
        if y < out_h:
            var cy = y >> 1
            var y_row0 = y * y_st
            var cb_row = cy * cb_st
            var cr_row = cy * cr_st
            var d_row0 = y * out_w
            for x in range(out_w):
                var cx = x >> 1
                var cb = Int(cb_p[unsafe_offset=cb_row + cx]) - 128
                var cr = Int(cr_p[unsafe_offset=cr_row + cx]) - 128
                var dr = (91881 * cr + 32768) >> 16
                var dg = (22554 * cb + 46802 * cr + 32768) >> 16
                var db = (116130 * cb + 32768) >> 16
                dst_p[unsafe_offset=d_row0 + x] = _jpeg_ycbcr_to_argb_deltas(Int(y_p[unsafe_offset=y_row0 + x]), dr, dg, db)
    elif scale == 1 and h0 == 2 and v0 == 1 and h1 == 1 and v1 == 1 and h2 == 1 and v2 == 1 and maximum_horizontal == 2 and maximum_vertical == 1:
        # Fast path: 4:2:2 subsampling (0 divisions, shared chroma deltas across 2 horizontal pixels)
        var pair_w = out_w >> 1
        for y in range(out_h):
            var y_row = y * y_st
            var cb_row = y * cb_st
            var cr_row = y * cr_st
            var d_row = y * out_w
            for cx in range(pair_w):
                var cb = Int(cb_p[unsafe_offset=cb_row + cx]) - 128
                var cr = Int(cr_p[unsafe_offset=cr_row + cx]) - 128
                var dr = (91881 * cr + 32768) >> 16
                var dg = (22554 * cb + 46802 * cr + 32768) >> 16
                var db = (116130 * cb + 32768) >> 16
                var x2 = cx << 1
                dst_p[unsafe_offset=d_row + x2] = _jpeg_ycbcr_to_argb_deltas(Int(y_p[unsafe_offset=y_row + x2]), dr, dg, db)
                dst_p[unsafe_offset=d_row + x2 + 1] = _jpeg_ycbcr_to_argb_deltas(Int(y_p[unsafe_offset=y_row + x2 + 1]), dr, dg, db)
            if (out_w & 1) != 0:
                var x = out_w - 1
                var cx = x >> 1
                var cb = Int(cb_p[unsafe_offset=cb_row + cx]) - 128
                var cr = Int(cr_p[unsafe_offset=cr_row + cx]) - 128
                var dr = (91881 * cr + 32768) >> 16
                var dg = (22554 * cb + 46802 * cr + 32768) >> 16
                var db = (116130 * cb + 32768) >> 16
                dst_p[unsafe_offset=d_row + x] = _jpeg_ycbcr_to_argb_deltas(Int(y_p[unsafe_offset=y_row + x]), dr, dg, db)
    elif scale == 1 and h0 == 1 and v0 == 1 and h1 == 1 and v1 == 1 and h2 == 1 and v2 == 1 and maximum_horizontal == 1 and maximum_vertical == 1:
        # Fast path: 4:4:4 subsampling (0 divisions, SIMD8 integer fixed-point YCbCr->ARGB)
        comptime I8 = SIMD[DType.int32, 8]
        comptime U8V = SIMD[DType.uint32, 8]
        var c128 = I8(128)
        var c_r = I8(91881)
        var c_gb = I8(22554)
        var c_gr = I8(46802)
        var c_b = I8(116130)
        var c_rnd = I8(32768)
        var c_sh = I8(16)
        var c_lo = I8(0)
        var c_hi = I8(255)
        var c_alpha = U8V(0xFF000000)
        var simd_end = out_w & ~7
        for y in range(out_h):
            var y_row = y * y_st
            var cb_row = y * cb_st
            var cr_row = y * cr_st
            var d_row = y * out_w
            var x = 0
            while x < simd_end:
                var yv = y_p.unsafe_load[width=8](y_row + x).cast[DType.int32]()
                var cbv = cb_p.unsafe_load[width=8](cb_row + x).cast[DType.int32]() - c128
                var crv = cr_p.unsafe_load[width=8](cr_row + x).cast[DType.int32]() - c128
                var rv = (yv + ((c_r * crv + c_rnd) >> c_sh)).clamp(c_lo, c_hi).cast[DType.uint32]()
                var gv = (yv - ((c_gb * cbv + c_gr * crv + c_rnd) >> c_sh)).clamp(c_lo, c_hi).cast[DType.uint32]()
                var bv = (yv + ((c_b * cbv + c_rnd) >> c_sh)).clamp(c_lo, c_hi).cast[DType.uint32]()
                dst_p.unsafe_store(d_row + x, c_alpha | (rv << U8V(16)) | (gv << U8V(8)) | bv)
                x += 8
            while x < out_w:
                var cb = Int(cb_p[unsafe_offset=cb_row + x]) - 128
                var cr = Int(cr_p[unsafe_offset=cr_row + x]) - 128
                var dr = (91881 * cr + 32768) >> 16
                var dg = (22554 * cb + 46802 * cr + 32768) >> 16
                var db = (116130 * cb + 32768) >> 16
                dst_p[unsafe_offset=d_row + x] = _jpeg_ycbcr_to_argb_deltas(Int(y_p[unsafe_offset=y_row + x]), dr, dg, db)
                x += 1
    else:
        # Generic fallback: arbitrary sampling factors or downscaled decode
        for y in range(out_h):
            var sy = min(height - 1, y * scale)
            var y_row = (sy * v0 // maximum_vertical) * y_st
            var cb_row = (sy * v1 // maximum_vertical) * cb_st
            var cr_row = (sy * v2 // maximum_vertical) * cr_st
            var d_row = y * out_w
            for x in range(out_w):
                var sx = min(width - 1, x * scale)
                var y_s = Int(y_p[unsafe_offset=y_row + (sx * h0 // maximum_horizontal)])
                var cb = Int(cb_p[unsafe_offset=cb_row + (sx * h1 // maximum_horizontal)]) - 128
                var cr = Int(cr_p[unsafe_offset=cr_row + (sx * h2 // maximum_horizontal)]) - 128
                var dr = (91881 * cr + 32768) >> 16
                var dg = (22554 * cb + 46802 * cr + 32768) >> 16
                var db = (116130 * cb + 32768) >> 16
                dst_p[unsafe_offset=d_row + x] = _jpeg_ycbcr_to_argb_deltas(y_s, dr, dg, db)

    _ = len(components[0].samples)
    image.valid = True
    return image^


def decode_jpeg(data: List[UInt8], maximum_size: Int = 1024) -> NativeImage:
    var image = NativeImage()
    if len(data) < 16 or Int(data[0]) != 255 or Int(data[1]) != 216:
        return image^
    var width = 0
    var height = 0
    var components = List[JpegComponent]()
    var quantization = List[Array[Int32, 64]]()
    var dc_tables = List[JpegHuffman]()
    var ac_tables = List[JpegHuffman]()
    for _ in range(4):
        quantization.append(Array[Int32, 64](fill=0))
        dc_tables.append(JpegHuffman())
        ac_tables.append(JpegHuffman())
    var maximum_horizontal = 1
    var maximum_vertical = 1
    var restart_interval = 0
    var is_progressive = False
    var scan_count = 0
    var got_eoi = False
    var offset = 2
    while offset + 2 <= len(data):
        while offset < len(data) and Int(data[offset]) == 255:
            offset += 1
        if offset >= len(data):
            break
        var marker = Int(data[offset])
        offset += 1
        if marker == 217:
            got_eoi = True
            break
        if marker == 1 or (marker >= 208 and marker <= 215):
            continue
        if offset + 2 > len(data):
            return image^
        var length = jpeg_be16(data, offset)
        if length < 2 or offset + length > len(data):
            return image^
        var start = offset + 2
        var end = offset + length
        if marker == 219:  # DQT
            var position = start
            while position < end:
                var information = Int(data[position])
                position += 1
                var precision = information >> 4
                var table = information & 15
                if table > 3 or precision > 1 or position + (128 if precision else 64) > end:
                    return image^
                for scan in range(64):
                    var natural = jpeg_zigzag(scan)
                    if precision:
                        quantization[table][natural] = Int32(jpeg_be16(data, position))
                        position += 2
                    else:
                        quantization[table][natural] = Int32(data[position])
                        position += 1
        elif marker == 196:  # DHT
            var position = start
            while position + 17 <= end:
                var information = Int(data[position])
                position += 1
                var counts = List[Int](length=17, fill=0)
                var total = 0
                for index in range(1, 17):
                    counts[index] = Int(data[position + index - 1])
                    total += counts[index]
                position += 16
                if total <= 0 or position + total > end:
                    return image^
                var symbols = List[Int]()
                for index in range(total):
                    symbols.append(Int(data[position + index]))
                position += total
                var table = information & 15
                if table > 3:
                    return image^
                if information >> 4 == 0:
                    dc_tables[table].build(counts, symbols)
                elif information >> 4 == 1:
                    ac_tables[table].build(counts, symbols)
                else:
                    return image^
            if position != end:
                return image^
        elif marker == 221:  # DRI
            if end - start != 2:
                return image^
            restart_interval = jpeg_be16(data, start)
        elif marker == 192 or marker == 193 or marker == 194:  # SOF0 / SOF1 / SOF2
            if len(components) > 0 or end - start < 6 or Int(data[start]) != 8:
                return image^
            is_progressive = marker == 194
            height = jpeg_be16(data, start + 1)
            width = jpeg_be16(data, start + 3)
            var count = Int(data[start + 5])
            if width <= 0 or height <= 0 or width * height > 40000000 or (count != 1 and count != 3) or start + 6 + count * 3 != end:
                return image^
            for index in range(count):
                var component = JpegComponent()
                var position = start + 6 + index * 3
                component.identifier = Int(data[position])
                component.horizontal = Int(data[position + 1]) >> 4
                component.vertical = Int(data[position + 1]) & 15
                component.quantization = Int(data[position + 2])
                if component.horizontal <= 0 or component.horizontal > 4 or component.vertical <= 0 or component.vertical > 4 or component.quantization > 3:
                    return image^
                for existing_c in components:
                    if existing_c.identifier == component.identifier:
                        return image^
                maximum_horizontal = max(maximum_horizontal, component.horizontal)
                maximum_vertical = max(maximum_vertical, component.vertical)
                components.append(component^)
            var mcu_w0 = (width + maximum_horizontal * 8 - 1) // (maximum_horizontal * 8)
            var mcu_h0 = (height + maximum_vertical * 8 - 1) // (maximum_vertical * 8)
            for ci in range(len(components)):
                components[ci].blocks_w = mcu_w0 * components[ci].horizontal
                components[ci].blocks_h = mcu_h0 * components[ci].vertical
                components[ci].stride = components[ci].blocks_w * 8
                components[ci].rows = components[ci].blocks_h * 8
        elif marker == 218:  # SOS
            if width <= 0 or height <= 0 or len(components) == 0 or end <= start:
                return image^
            var count = Int(data[start])
            if count <= 0 or count > len(components) or start + 1 + count * 2 + 3 != end:
                return image^
            var ss = Int(data[end - 3])
            var se = Int(data[end - 2])
            var ah = Int(data[end - 1]) >> 4
            var al = Int(data[end - 1]) & 15
            if not is_progressive:
                if count != len(components) or ss != 0 or se != 63 or ah != 0 or al != 0:
                    return image^
            else:
                if ss > se or se >= 64 or ah > 13 or al > 13:
                    return image^
                if ah != 0 and ah != al + 1:
                    return image^
                if ss == 0 and se != 0:
                    return image^
                if ss > 0 and count != 1:
                    return image^

            var scan_comp_indices = List[Int](capacity=count)
            for index in range(count):
                var identifier = Int(data[start + 1 + index * 2])
                var tables = Int(data[start + 2 + index * 2])
                if (tables >> 4) > 3 or (tables & 15) > 3:
                    return image^
                var found_idx = -1
                for component_index in range(len(components)):
                    if components[component_index].identifier == identifier:
                        found_idx = component_index
                        break
                if found_idx < 0:
                    return image^
                for prev_idx in scan_comp_indices:
                    if prev_idx == found_idx:
                        return image^
                var dc_t = tables >> 4
                var ac_t = tables & 15
                if (not is_progressive or (ss == 0 and ah == 0)) and not dc_tables[dc_t].valid:
                    return image^
                if (not is_progressive or (ss > 0 and ah == 0)) and not ac_tables[ac_t].valid:
                    return image^
                components[found_idx].dc_table = dc_t
                components[found_idx].ac_table = ac_t
                components[found_idx].predictor = 0
                scan_comp_indices.append(found_idx)

            var rem_bytes = len(data) - end
            if rem_bytes <= 0:
                return image^
            var total_blocks = 0
            for ci in range(len(components)):
                total_blocks += components[ci].blocks_w * components[ci].blocks_h
            if len(data) < (total_blocks + 7) // 8:
                return image^
            if not is_progressive:
                var mcu_w_chk = (width + maximum_horizontal * 8 - 1) // (maximum_horizontal * 8)
                var mcu_h_chk = (height + maximum_vertical * 8 - 1) // (maximum_vertical * 8)
                var blocks_per_mcu = 0
                for ci in scan_comp_indices:
                    blocks_per_mcu += components[ci].horizontal * components[ci].vertical
                var scan_blocks = mcu_w_chk * mcu_h_chk * blocks_per_mcu
                if rem_bytes * 8 < scan_blocks * 2:
                    return image^
                for ci in range(len(components)):
                    if len(components[ci].samples) == 0:
                        components[ci].samples = List[UInt8](length=components[ci].stride * components[ci].rows, fill=0)
            else:
                var scan_blocks: Int
                if count > 1:
                    var mcu_w_chk = (width + maximum_horizontal * 8 - 1) // (maximum_horizontal * 8)
                    var mcu_h_chk = (height + maximum_vertical * 8 - 1) // (maximum_vertical * 8)
                    var blocks_per_mcu = 0
                    for ci in scan_comp_indices:
                        blocks_per_mcu += components[ci].horizontal * components[ci].vertical
                    scan_blocks = mcu_w_chk * mcu_h_chk * blocks_per_mcu
                else:
                    var ci0 = scan_comp_indices[0]
                    var comp_w0 = (width * components[ci0].horizontal + maximum_horizontal - 1) // maximum_horizontal
                    var comp_h0 = (height * components[ci0].vertical + maximum_vertical - 1) // maximum_vertical
                    scan_blocks = max(1, (comp_w0 + 7) // 8) * max(1, (comp_h0 + 7) // 8)
                if ss == 0 and rem_bytes * 8 < scan_blocks:
                    return image^
                for ci in range(len(components)):
                    if len(components[ci].coeffs) == 0:
                        components[ci].coeffs = List[Int32](length=components[ci].blocks_w * components[ci].blocks_h * 64, fill=0)

            var bits = JpegBits(data, end)
            if not is_progressive:
                var mcu_width = (width + maximum_horizontal * 8 - 1) // (maximum_horizontal * 8)
                var mcu_height = (height + maximum_vertical * 8 - 1) // (maximum_vertical * 8)
                var coefficients = Array[Int32, 64](fill=0)
                for mcu_y in range(mcu_height):
                    for mcu_x in range(mcu_width):
                        var mcu = mcu_y * mcu_width + mcu_x
                        if restart_interval > 0 and mcu > 0 and mcu % restart_interval == 0:
                            if not bits.restart():
                                return image^
                            for component_index in range(len(components)):
                                components[component_index].predictor = 0
                        for scan_index in range(count):
                            var component_index = scan_comp_indices[scan_index]
                            for vertical in range(components[component_index].vertical):
                                for horizontal in range(components[component_index].horizontal):
                                    var block_x = (mcu_x * components[component_index].horizontal + horizontal) * 8
                                    var block_y = (mcu_y * components[component_index].vertical + vertical) * 8
                                    var dc_index = components[component_index].dc_table
                                    var ac_index = components[component_index].ac_table
                                    var quantization_index = components[component_index].quantization
                                    _jpeg_decode_block_fast(bits, components[component_index], quantization[quantization_index], dc_tables[dc_index], ac_tables[ac_index], coefficients, block_x, block_y)
                                    if not bits.valid:
                                        return image^
                _ = len(data)
                return _jpeg_assemble_image(components, width, height, maximum_horizontal, maximum_vertical, maximum_size)

            # Progressive SOF2 scan
            var eobrun = 0
            if count > 1:
                var mcu_width = (width + maximum_horizontal * 8 - 1) // (maximum_horizontal * 8)
                var mcu_height = (height + maximum_vertical * 8 - 1) // (maximum_vertical * 8)
                for mcu_y in range(mcu_height):
                    for mcu_x in range(mcu_width):
                        var mcu = mcu_y * mcu_width + mcu_x
                        if restart_interval > 0 and mcu > 0 and mcu % restart_interval == 0:
                            if not bits.restart():
                                return image^
                            for ci in scan_comp_indices:
                                components[ci].predictor = 0
                            eobrun = 0
                        for scan_index in range(count):
                            var ci = scan_comp_indices[scan_index]
                            var dc_i = components[ci].dc_table
                            var ac_i = components[ci].ac_table
                            for vertical in range(components[ci].vertical):
                                for horizontal in range(components[ci].horizontal):
                                    var bx = mcu_x * components[ci].horizontal + horizontal
                                    var by = mcu_y * components[ci].vertical + vertical
                                    _jpeg_decode_prog_block(bits, components[ci], dc_tables[dc_i], ac_tables[ac_i], bx, by, ss, se, ah, al, eobrun)
                                    if not bits.valid:
                                        return image^
            else:
                var ci = scan_comp_indices[0]
                var dc_i = components[ci].dc_table
                var ac_i = components[ci].ac_table
                var comp_w = (width * components[ci].horizontal + maximum_horizontal - 1) // maximum_horizontal
                var comp_h = (height * components[ci].vertical + maximum_vertical - 1) // maximum_vertical
                var scan_bx = max(1, (comp_w + 7) // 8)
                var scan_by = max(1, (comp_h + 7) // 8)
                for by in range(scan_by):
                    for bx in range(scan_bx):
                        var blk_i = by * scan_bx + bx
                        if restart_interval > 0 and blk_i > 0 and blk_i % restart_interval == 0:
                            if not bits.restart():
                                return image^
                            components[ci].predictor = 0
                            eobrun = 0
                        _jpeg_decode_prog_block(bits, components[ci], dc_tables[dc_i], ac_tables[ac_i], bx, by, ss, se, ah, al, eobrun)
                        if not bits.valid:
                            return image^
            if not bits.valid:
                return image^
            scan_count += 1
            var next_pos = bits.position
            while next_pos < len(data):
                if Int(data[next_pos]) == 255:
                    var j = next_pos + 1
                    while j < len(data) and Int(data[j]) == 255:
                        j += 1
                    if j < len(data):
                        var m2 = Int(data[j])
                        if m2 == 0 or (m2 >= 208 and m2 <= 215):
                            next_pos = j + 1
                            continue
                    break
                next_pos += 1
            offset = next_pos
            continue
        offset = end

    _ = len(data)
    if is_progressive and scan_count > 0 and got_eoi and width > 0 and height > 0:
        var coefficients = Array[Int32, 64](fill=0)
        for ci in range(len(components)):
            if len(components[ci].coeffs) < components[ci].blocks_w * components[ci].blocks_h * 64:
                return image^
            components[ci].samples = List[UInt8](length=components[ci].stride * components[ci].rows, fill=0)
            var q_idx = components[ci].quantization
            for by in range(components[ci].blocks_h):
                for bx in range(components[ci].blocks_w):
                    var off = (by * components[ci].blocks_w + bx) * 64
                    var ac_count = 0
                    for i in range(64):
                        var cv = components[ci].coeffs[off + i]
                        if i > 0 and cv != 0:
                            ac_count += 1
                        coefficients[i] = cv * quantization[q_idx][i]
                    _jpeg_idct_store_i32(coefficients, components[ci].samples, components[ci].stride, bx * 8, by * 8, ac_count)
        return _jpeg_assemble_image(components, width, height, maximum_horizontal, maximum_vertical, maximum_size)

    return image^


def decode_image_auto(data: List[UInt8], maximum_size: Int = 4096) -> NativeImage:
    """Automatically decodes an embedded JPEG (`0xFF 0xD8`), KTX2 (`0xAB 'K' 'T' 'X' ...`), WebP (`RIFF....WEBP`), or PNG byte stream."""
    if len(data) >= 2 and Int(data[0]) == 0xFF and Int(data[1]) == 0xD8:
        return decode_jpeg(data, maximum_size)
    if is_ktx2_magic(data):
        return decode_ktx2(data, maximum_size)
    if is_webp_magic(data):
        return decode_webp(data, maximum_size)
    return decode_png(data, maximum_size)


struct _JpegBitWriter(Movable):
    var out: List[UInt8]
    var buf: UInt32
    var count: Int

    def __init__(out self):
        self.out = List[UInt8]()
        self.buf = 0
        self.count = 0

    @always_inline
    def write_bits(mut self, code: Int, nbits: Int):
        self.buf = (self.buf << UInt32(nbits)) | UInt32(code & ((1 << nbits) - 1))
        self.count += nbits
        while self.count >= 8:
            self.count -= 8
            var b = UInt8((self.buf >> UInt32(self.count)) & 0xFF)
            self.out.append(b)
            if b == 0xFF:
                self.out.append(0x00)

    def flush(mut self):
        if self.count > 0:
            var pad = 8 - self.count
            self.write_bits((1 << pad) - 1, pad)
        self.count = 0
        self.buf = 0


@always_inline
def _jpeg_bit_category(v: Int) -> Tuple[Int, Int]:
    if v == 0:
        return (0, 0)
    var av = abs(v)
    var cat = 0
    var tmp = av
    while tmp > 0:
        cat += 1
        tmp >>= 1
    var mag = v if v > 0 else (v + (1 << cat) - 1)
    return (cat, mag)


def _build_huff_enc_codes[N_SYMS: Int](counts: Array[Int, 16], syms: Array[Int, N_SYMS]) -> Tuple[List[Int], List[Int]]:
    var codes = List[Int](length=256, fill=0)
    var lens = List[Int](length=256, fill=0)
    var code = 0
    var idx = 0
    for length in range(1, 17):
        var c = counts[length - 1]
        for _ in range(c):
            var sym = syms[idx]
            codes[sym] = code
            lens[sym] = length
            code += 1
            idx += 1
        code <<= 1
    return (codes^, lens^)


def encode_jpeg_baseline(pixels: List[UInt32], width: Int, height: Int, quality: Int = 92) -> List[UInt8]:
    """Pure-Mojo ITU-T.81 Baseline Sequential (`SOF0`, `4:4:4` YCbCr) JPEG encoder with Annex K Huffman tables."""
    var res = List[UInt8]()
    if width <= 0 or height <= 0 or width > 65535 or height > 65535:
        return res^
    if width > Int.MAX // height or len(pixels) < width * height:
        return res^

    var q_clamped = max(10, min(100, quality))
    var q_scale = (5000 // q_clamped) if q_clamped < 50 else (200 - 2 * q_clamped)
    var std_lum_q = [
        16, 11, 10, 16, 24, 40, 51, 61,
        12, 12, 14, 19, 26, 58, 60, 55,
        14, 13, 16, 24, 40, 57, 69, 56,
        14, 17, 22, 29, 51, 87, 80, 62,
        18, 22, 37, 56, 68, 109, 103, 77,
        24, 35, 55, 64, 81, 104, 113, 92,
        49, 64, 78, 87, 103, 121, 120, 101,
        72, 92, 95, 98, 112, 100, 103, 99,
    ]
    var qtbl_spatial = List[Float32](length=64, fill=1.0)
    var qtbl_zz = List[UInt8](length=64, fill=1)
    for k in range(64):
        var sp = jpeg_zigzag(k)
        var qv = max(1, min(255, (std_lum_q[sp] * q_scale + 50) // 100))
        qtbl_spatial[sp] = Float32(qv)
        qtbl_zz[k] = UInt8(qv)

    # ITU-T.81 Annex K.3 Standard Luminance DC & AC Huffman tables
    var dc_counts = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    var dc_syms = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    var ac_counts = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125]
    var ac_syms = [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
        0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
        0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
        0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
        0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
        0xF9, 0xFA,
    ]
    var dc_enc = _build_huff_enc_codes(dc_counts, dc_syms)
    var dc_codes = dc_enc[0].copy()
    var dc_lens = dc_enc[1].copy()
    var ac_enc = _build_huff_enc_codes(ac_counts, ac_syms)
    var ac_codes = ac_enc[0].copy()
    var ac_lens = ac_enc[1].copy()

    # Precompute 8x8 separable FDCT cosine basis `C[u * 8 + x]`
    var cos_tbl = List[Float32](length=64, fill=0.0)
    var inv_sqrt2 = Float32(1.0) / sqrt(Float32(2.0))
    for u in range(8):
        var cu = inv_sqrt2 if u == 0 else Float32(1.0)
        for x in range(8):
            cos_tbl[u * 8 + x] = Float32(0.5) * cu * cos((Float32(2 * x + 1) * Float32(u) * Float32(3.1415926535)) / Float32(16.0))

    # 1. SOI + JFIF APP0
    res.append(0xFF); res.append(0xD8)
    var app0 = [0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00]
    for b in app0:
        res.append(UInt8(b))

    # 2. DQT (table 0 shared across Y, Cb, Cr)
    res.append(0xFF); res.append(0xDB); res.append(0x00); res.append(67); res.append(0x00)
    for k in range(64):
        res.append(qtbl_zz[k])

    # 3. SOF0 (Baseline 8-bit 4:4:4 3-component YCbCr)
    res.append(0xFF); res.append(0xC0); res.append(0x00); res.append(17); res.append(8)
    res.append(UInt8((height >> 8) & 0xFF)); res.append(UInt8(height & 0xFF))
    res.append(UInt8((width >> 8) & 0xFF)); res.append(UInt8(width & 0xFF))
    res.append(3)
    res.append(1); res.append(0x11); res.append(0)
    res.append(2); res.append(0x11); res.append(0)
    res.append(3); res.append(0x11); res.append(0)

    # 4. DHT (DC table 0 + AC table 0)
    var dc_len = 2 + 1 + 16 + len(dc_syms)
    res.append(0xFF); res.append(0xC4); res.append(UInt8((dc_len >> 8) & 0xFF)); res.append(UInt8(dc_len & 0xFF))
    res.append(0x00)
    for c in dc_counts: res.append(UInt8(c))
    for s in dc_syms: res.append(UInt8(s))

    var ac_len = 2 + 1 + 16 + len(ac_syms)
    res.append(0xFF); res.append(0xC4); res.append(UInt8((ac_len >> 8) & 0xFF)); res.append(UInt8(ac_len & 0xFF))
    res.append(0x10)
    for c in ac_counts: res.append(UInt8(c))
    for s in ac_syms: res.append(UInt8(s))

    # 5. SOS
    var sos = [0xFF, 0xDA, 0x00, 12, 3, 1, 0x00, 2, 0x00, 3, 0x00, 0, 63, 0]
    for b in sos:
        res.append(UInt8(b))

    var bw = _JpegBitWriter()
    var prev_dc = [0, 0, 0]
    var blk = List[Float32](length=64, fill=0.0)
    var tmp = List[Float32](length=64, fill=0.0)
    var zz_q = List[Int](length=64, fill=0)

    var mcu_w = (width + 7) // 8
    var mcu_h = (height + 7) // 8

    for my in range(mcu_h):
        for mx in range(mcu_w):
            for ch in range(3):
                for py in range(8):
                    var sy = min(height - 1, my * 8 + py)
                    for px in range(8):
                        var sx = min(width - 1, mx * 8 + px)
                        var argb = pixels[sy * width + sx]
                        var r = Float32((argb >> 16) & 0xFF)
                        var g = Float32((argb >> 8) & 0xFF)
                        var b = Float32(argb & 0xFF)
                        var sample: Float32
                        if ch == 0:
                            sample = (Float32(0.299) * r + Float32(0.587) * g + Float32(0.114) * b) - Float32(128.0)
                        elif ch == 1:
                            sample = (Float32(-0.168736) * r - Float32(0.331264) * g + Float32(0.5) * b)
                        else:
                            sample = (Float32(0.5) * r - Float32(0.418688) * g - Float32(0.081312) * b)
                        blk[py * 8 + px] = sample

                # Separable 2D FDCT: rows then cols
                for row in range(8):
                    for u in range(8):
                        var acc = Float32(0.0)
                        for x in range(8):
                            acc += blk[row * 8 + x] * cos_tbl[u * 8 + x]
                        tmp[row * 8 + u] = acc

                for col in range(8):
                    for v in range(8):
                        var acc = Float32(0.0)
                        for y in range(8):
                            acc += tmp[y * 8 + col] * cos_tbl[v * 8 + y]
                        var sp = v * 8 + col
                        var qf = acc / qtbl_spatial[sp]
                        var qi = Int(qf + Float32(0.5)) if qf >= Float32(0.0) else -Int(-qf + Float32(0.5))
                        blk[sp] = Float32(qi)

                for k in range(64):
                    zz_q[k] = max(-1023, min(1023, Int(blk[jpeg_zigzag(k)])))

                # Encode DC diff
                var diff = zz_q[0] - prev_dc[ch]
                prev_dc[ch] = zz_q[0]
                var dc_cm = _jpeg_bit_category(diff)
                bw.write_bits(dc_codes[dc_cm[0]], dc_lens[dc_cm[0]])
                if dc_cm[0] > 0:
                    bw.write_bits(dc_cm[1], dc_cm[0])

                # Encode AC RLE
                var last_nz = 0
                for k in range(1, 64):
                    if zz_q[k] != 0:
                        last_nz = k
                var run = 0
                for k in range(1, last_nz + 1):
                    var val = zz_q[k]
                    if val == 0:
                        run += 1
                    else:
                        while run >= 16:
                            bw.write_bits(ac_codes[0xF0], ac_lens[0xF0])
                            run -= 16
                        var ac_cm = _jpeg_bit_category(val)
                        var rs = (run << 4) | ac_cm[0]
                        bw.write_bits(ac_codes[rs], ac_lens[rs])
                        bw.write_bits(ac_cm[1], ac_cm[0])
                        run = 0
                if last_nz < 63:
                    bw.write_bits(ac_codes[0x00], ac_lens[0x00])  # EOB

    bw.flush()
    for b in bw.out:
        res.append(b)
    res.append(0xFF); res.append(0xD9)
    return res^
