"""Pure-Mojo 1.2 Draco v2.x mesh and point-cloud decoder for Flint Engine (`flint.*`)."""

from std.collections import Dict
from std.math import abs, floor, isfinite, isnan, max, min, sqrt
from std.memory import bitcast
from flint.assets.model import NativeMesh
from flint.core.math import Vec3


# ---------------------------------------------------------------------------
# Public Draco Constants
# ---------------------------------------------------------------------------

comptime DRACO_ENC_POINT_CLOUD: Int = 0
comptime DRACO_ENC_TRIANGULAR_MESH: Int = 1

comptime DRACO_MESH_SEQUENTIAL: Int = 0
comptime DRACO_MESH_EDGEBREAKER: Int = 1

comptime DRACO_ATTR_INVALID: Int = -1
comptime DRACO_ATTR_POSITION: Int = 0
comptime DRACO_ATTR_NORMAL: Int = 1
comptime DRACO_ATTR_COLOR: Int = 2
comptime DRACO_ATTR_TEX_COORD: Int = 3
comptime DRACO_ATTR_GENERIC: Int = 4

comptime DRACO_UID_POSITION: Int = 0
comptime DRACO_UID_NORMAL: Int = 1
comptime DRACO_UID_TEXCOORD_0: Int = 2
comptime DRACO_UID_COLOR_0: Int = 3
comptime DRACO_UID_JOINTS_0: Int = 4
comptime DRACO_UID_WEIGHTS_0: Int = 5
comptime DRACO_UID_JOINTS_1: Int = 6
comptime DRACO_UID_WEIGHTS_1: Int = 7
comptime DRACO_UID_MORPH_POS_BASE: Int = 100
comptime DRACO_UID_MORPH_NORM_BASE: Int = 101

comptime DRACO_DT_INT8: Int = 1
comptime DRACO_DT_UINT8: Int = 2
comptime DRACO_DT_INT16: Int = 3
comptime DRACO_DT_UINT16: Int = 4
comptime DRACO_DT_INT32: Int = 5
comptime DRACO_DT_UINT32: Int = 6
comptime DRACO_DT_INT64: Int = 7
comptime DRACO_DT_UINT64: Int = 8
comptime DRACO_DT_FLOAT32: Int = 9
comptime DRACO_DT_FLOAT64: Int = 10
comptime DRACO_DT_BOOL: Int = 11

comptime _DRACO_METADATA_FLAG_MASK: Int = 0x8000
comptime _DRACO_MAX_FACES: Int = 10_000_000
comptime _DRACO_MAX_VERTS: Int = 20_000_000
comptime _DRACO_MAX_SYMBOLS: Int = 20_000_000
comptime _DRACO_MAX_RANS_SYMBOLS: Int = 65536
comptime _DRACO_MAX_DECODERS: Int = 64
comptime _DRACO_MAX_ATTRS: Int = 64
comptime _DRACO_MAX_TOTAL_ATTRS: Int = 256
comptime _DRACO_MAX_DECODE_BYTES: Int = 48 * 1024 * 1024
comptime _DRACO_MAX_RANS_LUT_WORK_BYTES: Int = 64 * 1024 * 1024

comptime _EB_TOPOLOGY_C: Int = 0
comptime _EB_TOPOLOGY_S: Int = 1
comptime _EB_TOPOLOGY_R: Int = 2
comptime _EB_TOPOLOGY_L: Int = 3
comptime _EB_TOPOLOGY_E: Int = 4

comptime _PRED_NONE: Int = -2
comptime _PRED_UNDEFINED: Int = -1
comptime _PRED_DIFFERENCE: Int = 0
comptime _PRED_PARALLELOGRAM: Int = 1
comptime _PRED_MULTI_PARALLELOGRAM: Int = 2
comptime _PRED_TEX_COORDS_DEPRECATED: Int = 3
comptime _PRED_CONSTRAINED_MULTI_PARALLELOGRAM: Int = 4
comptime _PRED_TEX_COORDS_PORTABLE: Int = 5
comptime _PRED_GEOMETRIC_NORMAL: Int = 6

comptime _TRANS_NONE: Int = 0
comptime _TRANS_WRAP: Int = 1
comptime _TRANS_OCTAHEDRON: Int = 2
comptime _TRANS_OCTAHEDRON_CANONICALIZED: Int = 3

comptime _SEQ_ENC_GENERIC: Int = 0
comptime _SEQ_ENC_INTEGER: Int = 1
comptime _SEQ_ENC_QUANTIZATION: Int = 2
comptime _SEQ_ENC_NORMALS: Int = 3


# ---------------------------------------------------------------------------
# Public Output Structures
# ---------------------------------------------------------------------------


struct DracoAttributeData(Copyable, Movable):
    var unique_id: Int
    var attribute_type: Int
    var data_type: Int
    var num_components: Int
    var normalized: Bool
    var num_entries: Int
    var float_values: List[Float32]
    var int_values: List[Int32]
    var corner_to_value: List[Int]

    def __init__(out self):
        self.unique_id = 0
        self.attribute_type = DRACO_ATTR_INVALID
        self.data_type = 0
        self.num_components = 0
        self.normalized = False
        self.num_entries = 0
        self.float_values = List[Float32]()
        self.int_values = List[Int32]()
        self.corner_to_value = List[Int]()


struct DracoDecodedMesh(Copyable, Movable):
    var valid: Bool
    var version_major: Int
    var version_minor: Int
    var encoder_type: Int
    var encoder_method: Int
    var num_vertices: Int
    var num_faces: Int
    var indices: List[Int]
    var attributes: List[DracoAttributeData]
    var error: String
    var _mem_used: Int

    def __init__(out self):
        self.valid = False
        self.version_major = 0
        self.version_minor = 0
        self.encoder_type = 0
        self.encoder_method = 0
        self.num_vertices = 0
        self.num_faces = 0
        self.indices = List[Int]()
        self.attributes = List[DracoAttributeData]()
        self.error = String()
        self._mem_used = 0

    def find_by_unique_id(self, unique_id: Int) -> Int:
        for i in range(len(self.attributes)):
            if self.attributes[i].unique_id == unique_id:
                return i
        return -1

    def find_by_type(self, attribute_type: Int, occurrence: Int = 0) -> Int:
        var seen = 0
        for i in range(len(self.attributes)):
            if self.attributes[i].attribute_type == attribute_type:
                if seen == occurrence:
                    return i
                seen += 1
        return -1


# ---------------------------------------------------------------------------
# Bitstream, Varint, ZigZag & rANS Readers (ASAP-safe: pass `ref data`)
# ---------------------------------------------------------------------------


struct _DracoReader(Copyable, Movable):
    var pos: Int
    var end: Int
    var ok: Bool
    var error: String
    var mem_used: Int
    var lut_work_bytes: Int

    def __init__(out self, length: Int):
        self.pos = 0
        self.end = length
        self.ok = True
        self.error = String()
        self.mem_used = 0
        self.lut_work_bytes = 0

    def fail(mut self, msg: String):
        if self.ok:
            self.ok = False
            self.error = msg

    def charge_mem(mut self, bytes_needed: Int, reason: String) -> Bool:
        if bytes_needed < 0 or bytes_needed > _DRACO_MAX_DECODE_BYTES - self.mem_used:
            self.fail(reason)
            return False
        self.mem_used += bytes_needed
        return True

    def charge_lut_work(mut self, bytes_needed: Int) -> Bool:
        if bytes_needed < 0 or bytes_needed > _DRACO_MAX_RANS_LUT_WORK_BYTES - self.lut_work_bytes:
            self.fail("rANS LUT work budget exceeded")
            return False
        self.lut_work_bytes += bytes_needed
        return True

    def remaining(self) -> Int:
        return self.end - self.pos

    def read_u8(mut self, ref data: List[UInt8]) -> Int:
        if not self.ok or self.pos >= self.end or self.pos >= len(data):
            self.fail("Unexpected EOF reading u8")
            return 0
        var v = Int(data[self.pos])
        self.pos += 1
        return v

    def read_i8(mut self, ref data: List[UInt8]) -> Int:
        var u = self.read_u8(data)
        if not self.ok:
            return 0
        return u - 256 if u >= 128 else u

    def read_u16_le(mut self, ref data: List[UInt8]) -> Int:
        if not self.ok or self.pos + 2 > self.end or self.pos + 2 > len(data):
            self.fail("Unexpected EOF reading u16")
            return 0
        var v = Int(data[self.pos]) | (Int(data[self.pos + 1]) << 8)
        self.pos += 2
        return v

    def read_u32_le(mut self, ref data: List[UInt8]) -> UInt32:
        if not self.ok or self.pos + 4 > self.end or self.pos + 4 > len(data):
            self.fail("Unexpected EOF reading u32")
            return UInt32(0)
        var v = (
            UInt32(data[self.pos])
            | (UInt32(data[self.pos + 1]) << 8)
            | (UInt32(data[self.pos + 2]) << 16)
            | (UInt32(data[self.pos + 3]) << 24)
        )
        self.pos += 4
        return v

    def read_i32_le(mut self, ref data: List[UInt8]) -> Int32:
        var u = self.read_u32_le(data)
        if not self.ok:
            return Int32(0)
        return bitcast[DType.int32](u)

    def read_u64_le(mut self, ref data: List[UInt8]) -> UInt64:
        if not self.ok or self.pos + 8 > self.end or self.pos + 8 > len(data):
            self.fail("Unexpected EOF reading u64")
            return UInt64(0)
        var v = UInt64(0)
        for i in range(8):
            v |= UInt64(data[self.pos + i]) << UInt64(8 * i)
        self.pos += 8
        return v

    def read_f32_le(mut self, ref data: List[UInt8]) -> Float32:
        var u = self.read_u32_le(data)
        if not self.ok:
            return Float32(0.0)
        return bitcast[DType.float32](u)

    def read_f64_le(mut self, ref data: List[UInt8]) -> Float64:
        var u = self.read_u64_le(data)
        if not self.ok:
            return Float64(0.0)
        return bitcast[DType.float64](u)

    def read_uleb128_u32(mut self, ref data: List[UInt8]) -> Int:
        if not self.ok:
            return 0
        var val = UInt64(0)
        var shift = 0
        for step in range(5):
            if self.pos >= self.end or self.pos >= len(data):
                self.fail("Unexpected EOF in u32 LEB128 varint")
                return 0
            var b = UInt64(data[self.pos])
            self.pos += 1
            val |= (b & UInt64(0x7F)) << UInt64(shift)
            if (b & UInt64(0x80)) == 0:
                if val > UInt64(0xFFFFFFFF):
                    self.fail("u32 LEB128 overflow")
                    return 0
                return Int(val)
            shift += 7
            _ = step
        self.fail("u32 LEB128 exceeds 5 bytes")
        return 0

    def read_uleb128_u64(mut self, ref data: List[UInt8]) -> UInt64:
        if not self.ok:
            return UInt64(0)
        var val = UInt64(0)
        var shift = 0
        for step in range(10):
            if self.pos >= self.end or self.pos >= len(data):
                self.fail("Unexpected EOF in u64 LEB128 varint")
                return UInt64(0)
            var b = UInt64(data[self.pos])
            self.pos += 1
            if step == 9 and (b & UInt64(0x7E)) != 0:
                self.fail("u64 LEB128 overflow")
                return UInt64(0)
            val |= (b & UInt64(0x7F)) << UInt64(shift)
            if (b & UInt64(0x80)) == 0:
                return val
            shift += 7
        self.fail("u64 LEB128 exceeds 10 bytes")
        return UInt64(0)

    def skip_bytes(mut self, count: Int):
        if not self.ok:
            return
        if count < 0 or count > self.remaining():
            self.fail("Skip out of bounds")
            return
        self.pos += count


@always_inline
def _zigzag_decode_i32(v: UInt32) -> Int32:
    var half = Int64(v >> 1)
    if (v & UInt32(1)) != 0:
        return Int32(-half - 1)
    return Int32(half)


@always_inline
def _zigzag_decode_int(v: Int) -> Int:
    if (v & 1) != 0:
        return -((v + 1) >> 1)
    return v >> 1


struct _DracoBitReader(Copyable, Movable):
    var byte_start: Int
    var byte_end: Int
    var bit_pos: Int
    var ok: Bool

    def __init__(out self, start: Int, end: Int):
        self.byte_start = start
        self.byte_end = end
        self.bit_pos = 0
        self.ok = start >= 0 and end >= start

    def total_bits(self) -> Int:
        return (self.byte_end - self.byte_start) * 8

    def read_bit(mut self, ref data: List[UInt8]) -> Int:
        if not self.ok:
            return 0
        var byte_idx = self.byte_start + (self.bit_pos >> 3)
        if byte_idx >= self.byte_end or byte_idx >= len(data):
            self.ok = False
            return 0
        var b = (Int(data[byte_idx]) >> (self.bit_pos & 7)) & 1
        self.bit_pos += 1
        return b

    def read_bits(mut self, ref data: List[UInt8], nbits: Int) -> UInt32:
        if nbits <= 0:
            return UInt32(0)
        if nbits > 32 or not self.ok:
            self.ok = False
            return UInt32(0)
        var out = UInt32(0)
        for i in range(nbits):
            var b = self.read_bit(data)
            if not self.ok:
                return UInt32(0)
            out |= UInt32(b) << UInt32(i)
        return out

    def bytes_consumed(self) -> Int:
        return (self.bit_pos + 7) >> 3


struct _RAnsBitDecoder(Copyable, Movable):
    var prob_zero: UInt32
    var buf_start: Int
    var pos: Int
    var state: UInt32
    var valid: Bool

    def __init__(out self):
        self.prob_zero = UInt32(128)
        self.buf_start = 0
        self.pos = 0
        self.state = UInt32(0x1000)
        self.valid = False

    def init_from_reader(mut self, mut reader: _DracoReader, ref data: List[UInt8]) -> Bool:
        var p0 = reader.read_u8(data)
        if not reader.ok or p0 <= 0 or p0 >= 256:
            reader.fail("Invalid RAnsBitDecoder prob_zero")
            return False
        var enc_size_u64 = reader.read_uleb128_u64(data)
        if not reader.ok or enc_size_u64 == UInt64(0) or enc_size_u64 > UInt64(reader.remaining()):
            reader.fail("Invalid RAnsBitDecoder size")
            return False
        var enc_size = Int(enc_size_u64)
        var start = reader.pos
        var end = start + enc_size
        reader.pos = end

        var last = Int(data[end - 1])
        var x = last >> 6
        if enc_size < x + 1:
            reader.fail("Truncated RAnsBitDecoder header")
            return False
        var raw_state = UInt32(last & 0x3F)
        for i in range(1, x + 1):
            raw_state = (raw_state << 8) | UInt32(data[end - 1 - i])
        self.prob_zero = UInt32(p0)
        self.buf_start = start
        self.pos = end - (x + 1)
        self.state = raw_state + UInt32(0x1000)
        self.valid = True
        return True

    def read_bit(mut self, ref data: List[UInt8]) -> Int:
        if not self.valid:
            return 0
        while self.state < UInt32(0x1000) and self.pos > self.buf_start:
            self.pos -= 1
            self.state = (self.state << 8) | UInt32(data[self.pos])
        var quot = self.state >> 8
        var rem = self.state & UInt32(0xFF)
        var p1 = UInt32(256) - self.prob_zero
        if rem < p1:
            self.state = quot * p1 + rem
            return 1
        self.state = quot * self.prob_zero + (rem - p1)
        return 0


struct _RAnsSymbolDecoder(Copyable, Movable):
    var precision_bits: Int
    var precision: Int
    var l_base: UInt64
    var probs: List[UInt32]
    var cum_probs: List[UInt32]
    var lut: List[Int32]
    var buf_start: Int
    var pos: Int
    var state: UInt64
    var valid: Bool

    def __init__(out self):
        self.precision_bits = 12
        self.precision = 4096
        self.l_base = UInt64(0x4000)
        self.probs = List[UInt32]()
        self.cum_probs = List[UInt32]()
        self.lut = List[Int32]()
        self.buf_start = 0
        self.pos = 0
        self.state = UInt64(0x4000)
        self.valid = False

    def build(
        mut self,
        mut reader: _DracoReader,
        ref data: List[UInt8],
        precision_bits: Int,
        num_symbols: Int,
    ) -> Bool:
        if precision_bits < 12 or precision_bits > 20:
            reader.fail("Unsupported rANS precision_bits")
            return False
        if num_symbols <= 0 or num_symbols > _DRACO_MAX_RANS_SYMBOLS:
            reader.fail("Invalid rANS num_symbols")
            return False

        self.precision_bits = precision_bits
        self.precision = 1 << precision_bits
        self.l_base = UInt64(self.precision) * UInt64(4)
        self.probs = List[UInt32](capacity=num_symbols)
        self.cum_probs = List[UInt32](capacity=num_symbols)

        var i = 0
        var total_prob = 0
        while i < num_symbols:
            var b0 = reader.read_u8(data)
            if not reader.ok:
                return False
            var tok = b0 & 3
            if tok == 3:
                var zero_count = (b0 >> 2) + 1
                if i + zero_count > num_symbols:
                    reader.fail("rANS zero-run exceeds num_symbols")
                    return False
                for _ in range(zero_count):
                    self.probs.append(UInt32(0))
                    self.cum_probs.append(UInt32(total_prob))
                i += zero_count
            else:
                var p = b0 >> 2
                for j in range(tok):
                    var bj = reader.read_u8(data)
                    if not reader.ok:
                        return False
                    p |= bj << (6 + 8 * j)
                if p < 0 or total_prob + p > self.precision:
                    reader.fail("rANS probability sum overflow")
                    return False
                self.probs.append(UInt32(p))
                self.cum_probs.append(UInt32(total_prob))
                total_prob += p
                i += 1

        if total_prob != self.precision:
            reader.fail("rANS probability sum != precision")
            return False

        if not reader.charge_lut_work(self.precision * 4):
            return False
        self.lut = List[Int32](length=self.precision, fill=Int32(0))
        for s in range(num_symbols):
            var p = Int(self.probs[s])
            var c = Int(self.cum_probs[s])
            for k in range(c, c + p):
                self.lut[k] = Int32(s)

        var enc_size_u64 = reader.read_uleb128_u64(data)
        if not reader.ok or enc_size_u64 == UInt64(0) or enc_size_u64 > UInt64(reader.remaining()):
            reader.fail("Invalid rANS symbol buffer size")
            return False
        var enc_size = Int(enc_size_u64)
        var start = reader.pos
        var end = start + enc_size
        reader.pos = end

        var last = Int(data[end - 1])
        var x = last >> 6
        if enc_size < x + 1:
            reader.fail("Truncated rANS symbol header")
            return False
        var raw_state = UInt64(last & 0x3F)
        for j in range(1, x + 1):
            raw_state = (raw_state << 8) | UInt64(data[end - 1 - j])
        self.buf_start = start
        self.pos = end - (x + 1)
        self.state = raw_state + self.l_base
        self.valid = True
        return True

    @always_inline
    def read_symbol(mut self, ref data: List[UInt8]) -> Int:
        if not self.valid:
            return 0
        while self.state < self.l_base and self.pos > self.buf_start:
            self.pos -= 1
            self.state = (self.state << 8) | UInt64(data[self.pos])
        var mask = UInt64(self.precision - 1)
        var rem = Int(self.state & mask)
        var quo = self.state >> UInt64(self.precision_bits)
        var sym = Int(self.lut[rem])
        self.state = quo * UInt64(self.probs[sym]) + UInt64(rem - Int(self.cum_probs[sym]))
        return sym


def _decode_symbols(
    mut reader: _DracoReader,
    ref data: List[UInt8],
    num_values: Int,
    num_components: Int,
    mut out_symbols: List[UInt32],
) -> Bool:
    out_symbols.clear()
    if num_values == 0 or num_components == 0:
        return True
    if num_values < 0 or num_components < 0 or num_values > _DRACO_MAX_SYMBOLS:
        reader.fail("Invalid symbol count")
        return False
    var total = num_values * num_components
    if total > _DRACO_MAX_SYMBOLS * 4:
        reader.fail("Symbol array exceeds safety cap")
        return False
    var max_amp = len(data) * 1024
    if max_amp < 65536:
        max_amp = 65536
    if total > max_amp:
        reader.fail("Symbol count exceeds input amplification cap")
        return False

    var scheme = reader.read_u8(data)
    if not reader.ok:
        return False

    if scheme == 0:
        # SYMBOL_CODING_TAGGED
        var num_symbols = reader.read_uleb128_u32(data)
        if not reader.ok or num_symbols <= 0 or num_symbols > 64:
            reader.fail("Invalid tagged num_symbols")
            return False
        var sdec = _RAnsSymbolDecoder()
        if not sdec.build(reader, data, 12, num_symbols):
            return False
        if not reader.charge_mem(num_values * 8 + total * 4, "Tagged symbol decode memory budget exceeded"):
            return False
        var tags = List[Int](capacity=num_values)
        var total_bits = 0
        for _ in range(num_values):
            var bl = sdec.read_symbol(data)
            if bl < 0 or bl > 32:
                reader.fail("Invalid tagged symbol bit length")
                return False
            tags.append(bl)
            total_bits += bl * num_components
        var need_bytes = (total_bits + 7) >> 3
        if need_bytes > reader.remaining():
            reader.fail("Truncated tagged symbol bit buffer")
            return False
        var br = _DracoBitReader(reader.pos, reader.pos + need_bytes)
        out_symbols.reserve(total)
        for i in range(num_values):
            var bl = tags[i]
            for _ in range(num_components):
                var v = br.read_bits(data, bl)
                if not br.ok:
                    reader.fail("Failed reading tagged symbol bits")
                    return False
                out_symbols.append(v)
        reader.pos += need_bytes
        return True

    if scheme == 1:
        # SYMBOL_CODING_RAW
        var max_bl = reader.read_u8(data)
        if not reader.ok or max_bl <= 0 or max_bl > 32:
            reader.fail("Invalid raw symbol max_bit_length")
            return False
        var prec_bits = (3 * max_bl) // 2
        if prec_bits < 12:
            prec_bits = 12
        elif prec_bits > 20:
            prec_bits = 20
        var num_symbols = reader.read_uleb128_u32(data)
        if not reader.ok:
            return False
        var sdec = _RAnsSymbolDecoder()
        if not sdec.build(reader, data, prec_bits, num_symbols):
            return False
        if not reader.charge_mem(total * 4, "Raw symbol decode memory budget exceeded"):
            return False
        out_symbols.reserve(total)
        for _ in range(total):
            out_symbols.append(UInt32(sdec.read_symbol(data)))
        return True

    reader.fail("Unsupported symbol coding scheme")
    return False


# ---------------------------------------------------------------------------
# Metadata Skipping (`flags & 0x8000 != 0`)
# ---------------------------------------------------------------------------


def _skip_metadata_element(mut reader: _DracoReader, ref data: List[UInt8], depth: Int = 0) -> Bool:
    if depth > 32:
        reader.fail("Metadata recursion limit exceeded")
        return False
    var num_entries = reader.read_uleb128_u32(data)
    if not reader.ok or num_entries > 65536:
        reader.fail("Invalid metadata entry count")
        return False
    for _ in range(num_entries):
        var key_sz = reader.read_u8(data)
        if not reader.ok or key_sz > reader.remaining():
            reader.fail("Metadata key size out of bounds")
            return False
        reader.skip_bytes(key_sz)
        var val_sz = reader.read_uleb128_u32(data)
        if not reader.ok or val_sz > reader.remaining():
            reader.fail("Metadata value size out of bounds")
            return False
        reader.skip_bytes(val_sz)
        if not reader.ok:
            return False
    var num_sub = reader.read_uleb128_u32(data)
    if not reader.ok or num_sub > 65536:
        reader.fail("Invalid sub-metadata count")
        return False
    for _ in range(num_sub):
        var sub_key_sz = reader.read_u8(data)
        if not reader.ok or sub_key_sz > reader.remaining():
            reader.fail("Metadata sub-key size out of bounds")
            return False
        reader.skip_bytes(sub_key_sz)
        if not _skip_metadata_element(reader, data, depth + 1):
            return False
    return True


def _skip_geometry_metadata(mut reader: _DracoReader, ref data: List[UInt8]) -> Bool:
    var num_att_meta = reader.read_uleb128_u32(data)
    if not reader.ok or num_att_meta > 1024:
        reader.fail("Invalid attribute metadata count")
        return False
    for _ in range(num_att_meta):
        _ = reader.read_uleb128_u32(data)
        if not reader.ok:
            return False
        if not _skip_metadata_element(reader, data, 0):
            return False
    if not _skip_metadata_element(reader, data, 0):
        return False
    return True


# ---------------------------------------------------------------------------
# CornerTable & Edgebreaker Connectivity
# ---------------------------------------------------------------------------


@always_inline
def _c_next(c: Int) -> Int:
    var rem = c % 3
    return c - 2 if rem == 2 else c + 1


@always_inline
def _c_prev(c: Int) -> Int:
    var rem = c % 3
    return c + 2 if rem == 0 else c - 1


struct _CornerTable(Copyable, Movable):
    var num_faces: Int
    var num_corners: Int
    var opp: List[Int]
    var corner_to_v: List[Int]
    var num_vertices: Int

    def __init__(out self, num_faces: Int):
        self.num_faces = num_faces
        self.num_corners = num_faces * 3
        self.opp = List[Int](length=self.num_corners, fill=-1)
        self.corner_to_v = List[Int](length=self.num_corners, fill=-1)
        self.num_vertices = 0

    def set_opp(mut self, a: Int, b: Int) -> Bool:
        if a < 0 or a >= self.num_corners or b < 0 or b >= self.num_corners or a == b:
            return False
        if self.opp[a] != -1 or self.opp[b] != -1:
            return False
        self.opp[a] = b
        self.opp[b] = a
        return True

    def b_left(self, c: Int) -> Int:
        var cur = _c_next(c)
        var steps = 0
        while self.opp[cur] != -1:
            cur = _c_next(self.opp[cur])
            steps += 1
            if steps > self.num_corners:
                return -1
        return cur

    def b_right(self, c: Int) -> Int:
        var cur = _c_prev(c)
        var steps = 0
        while self.opp[cur] != -1:
            cur = _c_prev(self.opp[cur])
            steps += 1
            if steps > self.num_corners:
                return -1
        return cur

    @always_inline
    def swing_left(self, c: Int) -> Int:
        var op = self.opp[_c_next(c)]
        return _c_next(op) if op >= 0 else -1

    @always_inline
    def swing_right(self, c: Int) -> Int:
        var op = self.opp[_c_prev(c)]
        return _c_prev(op) if op >= 0 else -1

    def assign_vertices(mut self) -> Bool:
        var v_cnt = 0
        for c in range(self.num_corners):
            if self.corner_to_v[c] >= 0:
                continue
            var vid = v_cnt
            v_cnt += 1
            var cur = c
            var steps = 0
            while cur >= 0 and self.corner_to_v[cur] < 0:
                self.corner_to_v[cur] = vid
                cur = self.swing_left(cur)
                steps += 1
                if steps > self.num_corners:
                    return False
            cur = self.swing_right(c)
            steps = 0
            while cur >= 0 and self.corner_to_v[cur] < 0:
                self.corner_to_v[cur] = vid
                cur = self.swing_right(cur)
                steps += 1
                if steps > self.num_corners:
                    return False
        self.num_vertices = v_cnt
        return True


def _build_attr_corner_map(
    ct: _CornerTable,
    ref is_seam: List[UInt8],
    mut attr_c2v: List[Int],
) -> Int:
    var nc = ct.num_corners
    attr_c2v = List[Int](length=nc, fill=-1)
    var v_cnt = 0
    for c in range(nc):
        if attr_c2v[c] >= 0:
            continue
        var vid = v_cnt
        v_cnt += 1
        var cur = c
        var steps = 0
        while cur >= 0 and attr_c2v[cur] < 0:
            attr_c2v[cur] = vid
            var nxt = _c_next(cur)
            if is_seam[nxt] != 0:
                break
            var op = ct.opp[nxt]
            cur = _c_next(op) if op >= 0 else -1
            steps += 1
            if steps > nc:
                return -1
        # Swing right across non-seam edges
        var cur_r = -1
        var prv0 = _c_prev(c)
        if is_seam[prv0] == 0 and ct.opp[prv0] >= 0:
            cur_r = _c_prev(ct.opp[prv0])
        steps = 0
        while cur_r >= 0 and attr_c2v[cur_r] < 0:
            attr_c2v[cur_r] = vid
            var prv = _c_prev(cur_r)
            if is_seam[prv] != 0:
                break
            var op = ct.opp[prv]
            cur_r = _c_prev(op) if op >= 0 else -1
            steps += 1
            if steps > nc:
                return -1
    return v_cnt


def _decode_edgebreaker_connectivity(
    mut reader: _DracoReader,
    ref data: List[UInt8],
    mut ct: _CornerTable,
    mut seam_masks: List[List[UInt8]],
    mut out_num_encoded_vertices: Int,
) -> Bool:
    var eb_trav_type = reader.read_u8(data)
    if not reader.ok:
        return False
    if eb_trav_type != 0:
        reader.fail("Unsupported Edgebreaker traversal type (only Standard=0 supported)")
        return False

    var nv = reader.read_uleb128_u32(data)
    var nf = reader.read_uleb128_u32(data)
    var n_ad = reader.read_u8(data)
    var n_sym = reader.read_uleb128_u32(data)
    var n_split = reader.read_uleb128_u32(data)
    if not reader.ok:
        return False
    if nf <= 0 or nf > _DRACO_MAX_FACES or nv <= 0 or nv > _DRACO_MAX_VERTS:
        reader.fail("Invalid Edgebreaker vertex/face counts")
        return False
    if n_sym <= 0 or n_sym > nf or nf > 2 * n_sym or n_split > n_sym or n_ad > _DRACO_MAX_ATTRS or n_sym > reader.remaining() * 8:
        reader.fail("Invalid Edgebreaker symbol/attribute counts")
        return False
    if not reader.charge_mem(n_sym * 24 + nf * 72, "Edgebreaker memory budget exceeded"):
        return False
    out_num_encoded_vertices = nv

    # Topology split events
    var n_top = reader.read_uleb128_u32(data)
    if not reader.ok or n_top > n_sym:
        reader.fail("Invalid topology split count")
        return False
    var split_src = List[Int](capacity=n_top)
    var split_sp = List[Int](capacity=n_top)
    var last_src = 0
    for _ in range(n_top):
        var sd = reader.read_uleb128_u32(data)
        var sp = reader.read_uleb128_u32(data)
        if not reader.ok:
            return False
        last_src += sd
        if last_src >= n_sym or sp > last_src:
            reader.fail("Topology split index out of range")
            return False
        split_src.append(last_src)
        split_sp.append(last_src - sp)
    var split_edge_bits = List[Int](capacity=n_top)
    if n_top > 0:
        var need_bits_bytes = (n_top + 7) >> 3
        if need_bits_bytes > reader.remaining():
            reader.fail("Truncated topology split edge bits")
            return False
        var sbr = _DracoBitReader(reader.pos, reader.pos + need_bits_bytes)
        for _ in range(n_top):
            split_edge_bits.append(sbr.read_bit(data))
        if not sbr.ok:
            reader.fail("Failed reading topology split bits")
            return False
        reader.pos += need_bits_bytes

    # Map decoder step -> split target step & edge side
    var split_src_dec_at = List[Int](length=n_sym, fill=-1)
    for k in range(n_top):
        var dec_src = n_sym - 1 - split_src[k]
        split_src_dec_at[dec_src] = k

    # Edgebreaker symbol bitstream
    var eb_sz = reader.read_uleb128_u32(data)
    if not reader.ok or eb_sz <= 0 or eb_sz > reader.remaining() or eb_sz * 8 < n_sym:
        reader.fail("Invalid Edgebreaker connectivity stream size")
        return False
    var eb_start = reader.pos
    var eb_end = eb_start + eb_sz
    reader.pos = eb_end
    var ebr = _DracoBitReader(eb_start, eb_end)
    var syms = List[Int](capacity=n_sym)
    for _ in range(n_sym):
        var b0 = ebr.read_bit(data)
        if not ebr.ok:
            reader.fail("Truncated Edgebreaker symbol bitstream")
            return False
        if b0 == 0:
            syms.append(_EB_TOPOLOGY_C)
        else:
            var b1 = ebr.read_bit(data)
            var b2 = ebr.read_bit(data)
            if not ebr.ok:
                reader.fail("Truncated Edgebreaker symbol bitstream")
                return False
            var code = 1 | (b1 << 1) | (b2 << 2)
            if code == 1:
                syms.append(_EB_TOPOLOGY_S)
            elif code == 3:
                syms.append(_EB_TOPOLOGY_L)
            elif code == 5:
                syms.append(_EB_TOPOLOGY_R)
            else:
                syms.append(_EB_TOPOLOGY_E)

    # Start-face rANS bit decoder
    var sf_dec = _RAnsBitDecoder()
    if not sf_dec.init_from_reader(reader, data):
        return False

    # Attribute seam rANS bit decoders
    var seam_decs = List[_RAnsBitDecoder](capacity=n_ad)
    for _ in range(n_ad):
        var sdec = _RAnsBitDecoder()
        if not sdec.init_from_reader(reader, data):
            return False
        seam_decs.append(sdec^)

    # Reconstruct CornerTable
    ct = _CornerTable(nf)
    var active_stack = List[Int]()
    var split_corner_for_step = List[Int](length=n_sym, fill=-1)
    var next_face = 0

    for i in range(n_sym):
        if next_face >= nf:
            reader.fail("Edgebreaker face count overflow")
            return False
        var sym = syms[i]
        var f = next_face
        next_face += 1
        var c0 = 3 * f
        var c1 = c0 + 1
        var c2 = c0 + 2

        if sym == _EB_TOPOLOGY_E:
            active_stack.append(c0)
        elif sym == _EB_TOPOLOGY_R:
            if len(active_stack) == 0:
                reader.fail("Edgebreaker R stack underflow")
                return False
            var ca = active_stack.pop()
            if not ct.set_opp(ca, c2):
                reader.fail("Non-manifold opp conflict on R")
                return False
            active_stack.append(c0)
        elif sym == _EB_TOPOLOGY_L:
            if len(active_stack) == 0:
                reader.fail("Edgebreaker L stack underflow")
                return False
            var ca = active_stack.pop()
            if not ct.set_opp(ca, c1):
                reader.fail("Non-manifold opp conflict on L")
                return False
            active_stack.append(c0)
        elif sym == _EB_TOPOLOGY_C:
            if len(active_stack) == 0:
                reader.fail("Edgebreaker C stack underflow")
                return False
            var ca = active_stack.pop()
            var cb = ct.b_right(ca)
            if cb < 0 or not ct.set_opp(ca, c1) or not ct.set_opp(cb, c2):
                reader.fail("Non-manifold opp conflict on C")
                return False
            active_stack.append(c0)
        elif sym == _EB_TOPOLOGY_S:
            if len(active_stack) == 0:
                reader.fail("Edgebreaker S stack underflow")
                return False
            var ca = active_stack.pop()
            var cb = split_corner_for_step[i]
            if cb < 0:
                if len(active_stack) == 0:
                    reader.fail("Edgebreaker S split stack underflow")
                    return False
                cb = active_stack.pop()
            if not ct.set_opp(ca, c1) or not ct.set_opp(cb, c2):
                reader.fail("Non-manifold opp conflict on S")
                return False
            active_stack.append(c0)

        var sk = split_src_dec_at[i]
        if sk >= 0:
            var dec_sp = n_sym - 1 - split_sp[sk]
            if dec_sp < 0 or dec_sp >= n_sym:
                reader.fail("Topology split step out of bounds")
                return False
            var eb = split_edge_bits[sk]
            split_corner_for_step[dec_sp] = _c_prev(c0) if eb == 0 else _c_next(c0)

    while len(active_stack) > 0:
        var ca = active_stack.pop()
        var is_int = sf_dec.read_bit(data)
        if is_int == 1:
            if next_face >= nf:
                reader.fail("Interior closing face overflow")
                return False
            var cl = ct.b_left(ca)
            var cr = ct.b_right(ca)
            var f = next_face
            next_face += 1
            var c0 = 3 * f
            var c1 = c0 + 1
            var c2 = c0 + 2
            if cl < 0 or cr < 0 or not ct.set_opp(ca, c0) or not ct.set_opp(cl, c2) or not ct.set_opp(cr, c1):
                reader.fail("Non-manifold opp conflict on interior start face")
                return False

    if next_face != nf:
        reader.fail("Decoded face count mismatch")
        return False
    if not ct.assign_vertices():
        reader.fail("CornerTable vertex assignment failed")
        return False

    # Decode attribute seam masks per attribute connectivity data
    seam_masks.clear()
    if n_ad > 0 and not reader.charge_mem(n_ad * ct.num_corners, "Edgebreaker seam mask budget exceeded"):
        return False
    for a in range(n_ad):
        var mask = List[UInt8](length=ct.num_corners, fill=UInt8(0))
        # Read 1 seam bit per non-boundary interior edge in CornerTable order
        # (matching Edgebreaker attached edges when non-zero seams occur)
        for c in range(ct.num_corners):
            var op = ct.opp[c]
            if op > c:
                var bit = seam_decs[a].read_bit(data)
                if bit != 0:
                    mask[c] = UInt8(1)
                    mask[op] = UInt8(1)
        seam_masks.append(mask^)

    return True


# ---------------------------------------------------------------------------
# Traversal Orders (`DEPTH_FIRST = 0`, `PREDICTION_DEGREE = 1`)
# ---------------------------------------------------------------------------


def _traverse_depth_first(
    ct: _CornerTable,
    ref attr_c2v: List[Int],
    ref seam_masks: List[List[UInt8]],
    seam_idx: Int,
    use_seam: Bool,
    num_attr_verts: Int,
    mut trav_order: List[Int],
    mut v_to_trav: List[Int],
    mut trav_first_corner: List[Int],
    mut face_order: List[Int],
):
    var nf = ct.num_faces
    trav_order.clear()
    trav_order.reserve(num_attr_verts)
    v_to_trav = List[Int](length=num_attr_verts, fill=-1)
    trav_first_corner.clear()
    trav_first_corner.reserve(num_attr_verts)
    face_order.clear()

    var visited_face = List[UInt8](length=nf, fill=UInt8(0))
    var visited_vert = List[UInt8](length=num_attr_verts, fill=UInt8(0))
    var stack = List[Int]()

    for fid0 in range(nf):
        if visited_face[fid0] != 0:
            continue
        stack.append(3 * fid0)
        while len(stack) > 0:
            var c = stack.pop()
            var fid = c // 3
            if visited_face[fid] != 0:
                continue
            visited_face[fid] = UInt8(1)
            var c_n = _c_next(c)
            var c_p = _c_prev(c)
            # Visit corners in exact (_c_next(c), _c_prev(c), c) order
            for step in range(3):
                var cc = c_n if step == 0 else (c_p if step == 1 else c)
                var av = attr_c2v[cc]
                if av >= 0 and av < num_attr_verts and visited_vert[av] == 0:
                    visited_vert[av] = UInt8(1)
                    v_to_trav[av] = len(trav_order)
                    trav_order.append(av)
                    trav_first_corner.append(cc)
            var opp_r = ct.opp[c_n]
            var opp_l = ct.opp[c_p]
            if opp_l >= 0 and visited_face[opp_l // 3] == 0:
                if not use_seam or seam_masks[seam_idx][c_p] == 0:
                    stack.append(opp_l)
            if opp_r >= 0 and visited_face[opp_r // 3] == 0:
                if not use_seam or seam_masks[seam_idx][c_n] == 0:
                    stack.append(opp_r)


def _traverse_prediction_degree(
    ct: _CornerTable,
    ref attr_c2v: List[Int],
    ref seam_masks: List[List[UInt8]],
    seam_idx: Int,
    use_seam: Bool,
    num_attr_verts: Int,
    mut trav_order: List[Int],
    mut v_to_trav: List[Int],
    mut trav_first_corner: List[Int],
    mut face_order: List[Int],
):
    var nf = ct.num_faces
    trav_order.clear()
    trav_order.reserve(num_attr_verts)
    v_to_trav = List[Int](length=num_attr_verts, fill=-1)
    trav_first_corner.clear()
    trav_first_corner.reserve(num_attr_verts)
    face_order.clear()

    var visited_face = List[UInt8](length=nf, fill=UInt8(0))
    var visited_vert = List[UInt8](length=num_attr_verts, fill=UInt8(0))
    var vert_pd = List[Int](length=num_attr_verts, fill=0)

    var b0 = List[Int]()
    var b1 = List[Int]()
    var b2 = List[Int]()
    var b3 = List[Int]()

    for fid0 in range(nf):
        if visited_face[fid0] != 0:
            continue
        b0.append(3 * fid0)
        while len(b3) > 0 or len(b2) > 0 or len(b1) > 0 or len(b0) > 0:
            var c: Int
            if len(b3) > 0:
                c = b3.pop()
            elif len(b2) > 0:
                c = b2.pop()
            elif len(b1) > 0:
                c = b1.pop()
            else:
                c = b0.pop()
            var fid = c // 3
            if visited_face[fid] != 0:
                continue
            visited_face[fid] = UInt8(1)
            var c_n = _c_next(c)
            var c_p = _c_prev(c)
            for step in range(3):
                var cc = c_n if step == 0 else (c_p if step == 1 else c)
                var av = attr_c2v[cc]
                if av >= 0 and av < num_attr_verts and visited_vert[av] == 0:
                    visited_vert[av] = UInt8(1)
                    v_to_trav[av] = len(trav_order)
                    trav_order.append(av)
                    trav_first_corner.append(cc)
            var opp_r = ct.opp[c_n]
            var opp_l = ct.opp[c_p]
            for dir_step in range(2):
                var edge_c = c_p if dir_step == 0 else c_n
                var oc = opp_l if dir_step == 0 else opp_r
                if oc >= 0 and visited_face[oc // 3] == 0:
                    if use_seam and seam_masks[seam_idx][edge_c] != 0:
                        continue
                    var v_op = attr_c2v[oc]
                    if v_op < 0 or v_op >= num_attr_verts:
                        b0.append(oc)
                    else:
                        vert_pd[v_op] += 1
                        if visited_vert[v_op] != 0:
                            b3.append(oc)
                        elif vert_pd[v_op] >= 2:
                            b2.append(oc)
                        else:
                            b1.append(oc)


# ---------------------------------------------------------------------------
# Octahedral Normal & Canonicalized Transform Helpers
# ---------------------------------------------------------------------------


@always_inline
def _clamp_int(v: Int, lo: Int, hi: Int) -> Int:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


@always_inline
def _mod_max_signed(x_in: Int, max_v: Int, center_v: Int) -> Int:
    if max_v <= 0 or center_v < 0:
        return x_in
    var x = x_in
    if x > center_v:
        var k = (x - center_v + max_v - 1) // max_v
        x -= k * max_v
    if x < -center_v:
        var k = (-center_v - x + max_v - 1) // max_v
        x += k * max_v
    return x


@always_inline
def _get_oct_rot_count(x: Int, y: Int) -> Int:
    if x == 0:
        if y == 0:
            return 0
        return 3 if y > 0 else 1
    if x > 0:
        return 0 if y >= 0 else 1
    return 2 if y <= 0 else 3


@always_inline
def _rot_ccw(x_in: Int, y_in: Int, rot: Int) -> Tuple[Int, Int]:
    var x = x_in
    var y = y_in
    var r = rot & 3
    for _ in range(r):
        var nx = -y
        var ny = x
        x = nx
        y = ny
    return (x, y)


@always_inline
def _invert_diamond(s: Int, t: Int, center_v: Int) -> Tuple[Int, Int]:
    var sx = 1 if s >= 0 else -1
    var sy = 1 if t >= 0 else -1
    return (sx * center_v - sx * sy * t, sy * center_v - sx * sy * s)


def _canonicalize_oct_coords(s_in: Int, t_in: Int, center_v: Int) -> Tuple[Int, Int]:
    var s = s_in
    var t = t_in
    if (s == center_v and t == -center_v) or (s == -center_v and t == center_v) or (s == -center_v and t == -center_v):
        return (center_v, center_v)
    if s == center_v and t < 0:
        return (center_v, -t)
    if s == -center_v and t < 0:
        return (-center_v, -t)
    if t == center_v and s < 0:
        return (-s, center_v)
    if t == -center_v and s < 0:
        return (-s, -center_v)
    return (s, t)


def _float_vec_to_oct_coords(nx: Float64, ny: Float64, nz: Float64, center_v: Int) -> Tuple[Int, Int]:
    var l1 = abs(nx) + abs(ny) + abs(nz)
    if l1 <= 0.0:
        return (center_v, 0)
    var x = nx / l1
    var y = ny / l1
    var z = nz / l1
    var fc = Float64(center_v)
    var s: Int
    var t: Int
    if (bitcast[DType.uint64](z) >> 63) != 0:
        var sx = 1 if x >= 0.0 else -1
        var sy = 1 if y >= 0.0 else -1
        s = sx * (center_v - Int(abs(y) * fc))
        t = sy * (center_v - Int(abs(x) * fc))
        return _canonicalize_oct_coords(s, t, center_v)
    s = Int(x * fc)
    t = Int(y * fc)
    return (s, t)


def _oct_to_canon_uv(s_in: Int, t_in: Int, center_v: Int) -> Tuple[Int, Int]:
    var s = s_in
    var t = t_in
    var inv = (abs(s) + abs(t)) > center_v
    if inv:
        var inv_pt = _invert_diamond(s, t, center_v)
        s = inv_pt[0]
        t = inv_pt[1]
    var u: Int
    var v: Int
    if s >= 0 and t >= 0:
        u = s + t
        v = center_v - t
    elif s < 0 and t >= 0:
        u = t
        v = center_v - t + s
    elif s < 0 and t < 0:
        u = t
        v = center_v + s + t
    else:
        u = t - s
        v = center_v + t
    if inv:
        v = -v
    return (u, v)


def _canon_oct_decode_step(pu: Int, pv: Int, cs: Int, ct_s: Int, max_v: Int, center_v: Int) -> Tuple[Int, Int]:
    var inv = (abs(pu) + abs(pv)) >= center_v
    var pu_i = pu
    var pv_i = pv
    if inv:
        var ip = _invert_diamond(pu, pv, center_v)
        pu_i = ip[0]
        pv_i = ip[1]
    var rc = _get_oct_rot_count(pu_i, pv_i)
    var rpt = _rot_ccw(pu_i, pv_i, rc)
    var rpu = rpt[0]
    var rpv = rpt[1]
    var ou: Int
    var ov: Int
    if rpu == 0 and rpv == 0:
        ou = _mod_max_signed(rpu + cs, max_v, center_v)
        ov = _mod_max_signed(rpv + ct_s, max_v, center_v)
    else:
        ou = _mod_max_signed(rpu - cs, max_v, center_v)
        ov = _mod_max_signed(rpv - ct_s, max_v, center_v)
    var fp = _rot_ccw(ou, ov, (4 - rc) & 3)
    if inv:
        fp = _invert_diamond(fp[0], fp[1], center_v)
    return _canon_uv_to_oct(fp[0], fp[1], center_v)


def _canon_uv_to_oct(u: Int, v: Int, center_v: Int) -> Tuple[Int, Int]:
    var neg_z = v < 0
    var av = -v if neg_z else v
    var s: Int
    var t: Int
    if u >= 0:
        if u + av >= center_v:
            s = u + av - center_v
            t = center_v - av
        else:
            s = u + av - center_v
            t = u
    else:
        if av - u >= center_v:
            s = av - u - center_v
            t = av - center_v
        else:
            s = av - u - center_v
            t = u
    if neg_z:
        var inv_pt = _invert_diamond(s, t, center_v)
        s = inv_pt[0]
        t = inv_pt[1]
    return (s, t)


def _oct_coords_to_unit_vec(os: Int, ot: Int, center_v: Int) -> Vec3:
    if center_v <= 0:
        return Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
    var fc = Float64(center_v)
    var px = Float64(os) / fc
    var py = Float64(ot) / fc
    var pz = 1.0 - abs(px) - abs(py)
    if pz < 0.0:
        var opx = px
        var opy = py
        px = (1.0 - abs(opy)) * (1.0 if opx >= 0.0 else -1.0)
        py = (1.0 - abs(opx)) * (1.0 if opy >= 0.0 else -1.0)
    var len_sq = px * px + py * py + pz * pz
    if len_sq <= 1e-24 or not isfinite(len_sq):
        return Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
    var inv_len = 1.0 / sqrt(len_sq)
    return Vec3(Float32(px * inv_len), Float32(py * inv_len), Float32(pz * inv_len))


# ---------------------------------------------------------------------------
# Attribute Decoding Helpers
# ---------------------------------------------------------------------------


def _data_type_byte_size(dt: Int) -> Int:
    if dt == DRACO_DT_INT8 or dt == DRACO_DT_UINT8 or dt == DRACO_DT_BOOL:
        return 1
    if dt == DRACO_DT_INT16 or dt == DRACO_DT_UINT16:
        return 2
    if dt == DRACO_DT_INT32 or dt == DRACO_DT_UINT32 or dt == DRACO_DT_FLOAT32:
        return 4
    if dt == DRACO_DT_INT64 or dt == DRACO_DT_UINT64 or dt == DRACO_DT_FLOAT64:
        return 8
    return 0


def _decode_generic_attribute(
    mut reader: _DracoReader,
    ref data: List[UInt8],
    data_type: Int,
    num_components: Int,
    normalized: Bool,
    num_values: Int,
    ref trav_order: List[Int],
    mut attr: DracoAttributeData,
) -> Bool:
    var elem_bytes = _data_type_byte_size(data_type)
    if elem_bytes <= 0:
        reader.fail("Unsupported generic attribute data_type")
        return False
    var total_elems = num_values * num_components
    var need_bytes = total_elems * elem_bytes
    if need_bytes < 0 or need_bytes > reader.remaining():
        reader.fail("Truncated generic attribute payload")
        return False
    if not reader.charge_mem(total_elems * 4, "Generic attribute buffer budget exceeded"):
        return False

    var use_float = (data_type == DRACO_DT_FLOAT32 or data_type == DRACO_DT_FLOAT64 or normalized)
    if use_float:
        attr.float_values = List[Float32](length=total_elems, fill=Float32(0.0))
    else:
        attr.int_values = List[Int32](length=total_elems, fill=Int32(0))

    for ti in range(num_values):
        var out_idx = trav_order[ti] if len(trav_order) == num_values else ti
        var base = out_idx * num_components
        for c in range(num_components):
            if data_type == DRACO_DT_FLOAT32:
                var f = reader.read_f32_le(data)
                attr.float_values[base + c] = f if isfinite(f) else Float32(0.0)
            elif data_type == DRACO_DT_FLOAT64:
                var d = reader.read_f64_le(data)
                attr.float_values[base + c] = Float32(d) if isfinite(d) else Float32(0.0)
            elif data_type == DRACO_DT_UINT8 or data_type == DRACO_DT_BOOL:
                var u = reader.read_u8(data)
                if normalized:
                    attr.float_values[base + c] = Float32(u) / Float32(255.0)
                else:
                    attr.int_values[base + c] = Int32(u)
            elif data_type == DRACO_DT_INT8:
                var iv = reader.read_i8(data)
                if normalized:
                    attr.float_values[base + c] = max(Float32(-1.0), Float32(iv) / Float32(127.0))
                else:
                    attr.int_values[base + c] = Int32(iv)
            elif data_type == DRACO_DT_UINT16:
                var u = reader.read_u16_le(data)
                if normalized:
                    attr.float_values[base + c] = Float32(u) / Float32(65535.0)
                else:
                    attr.int_values[base + c] = Int32(u)
            elif data_type == DRACO_DT_INT16:
                var u = reader.read_u16_le(data)
                var iv = u - 65536 if u >= 32768 else u
                if normalized:
                    attr.float_values[base + c] = max(Float32(-1.0), Float32(iv) / Float32(32767.0))
                else:
                    attr.int_values[base + c] = Int32(iv)
            elif data_type == DRACO_DT_INT32:
                var iv = reader.read_i32_le(data)
                if normalized:
                    attr.float_values[base + c] = max(Float32(-1.0), Float32(Float64(iv) / 2147483647.0))
                else:
                    attr.int_values[base + c] = iv
            elif data_type == DRACO_DT_UINT32:
                var uv = reader.read_u32_le(data)
                if normalized:
                    attr.float_values[base + c] = Float32(Float64(uv) / 4294967295.0)
                else:
                    attr.int_values[base + c] = Int32(uv)
            elif data_type == DRACO_DT_INT64 or data_type == DRACO_DT_UINT64:
                var u64 = reader.read_u64_le(data)
                if normalized:
                    attr.float_values[base + c] = Float32(0.0)
                else:
                    attr.int_values[base + c] = Int32(u64 & UInt64(0xFFFFFFFF))
            if not reader.ok:
                return False
    return True


@always_inline
def _cdiv(a: Int64, b: Int64) -> Int64:
    if b == Int64(0):
        return Int64(0)
    var q = abs(a) // abs(b)
    if (a < Int64(0)) != (b < Int64(0)):
        return -q
    return q


@always_inline
def _isqrt_u64(v: UInt64) -> Int64:
    if v == UInt64(0):
        return Int64(0)
    var r = UInt64(floor(sqrt(Float64(v))))
    if r > UInt64(0xFFFFFFFF):
        r = UInt64(0xFFFFFFFF)
    while r < UInt64(0xFFFFFFFF) and (r + UInt64(1)) * (r + UInt64(1)) <= v:
        r += UInt64(1)
    while r * r > v:
        r -= UInt64(1)
    return Int64(r)


struct _PortableAttrState(Copyable, Movable):
    var enc_comp: Int
    var out_trav: List[Int64]

    def __init__(out self):
        self.enc_comp = 0
        self.out_trav = List[Int64]()


def _decode_predicted_portable(
    mut reader: _DracoReader,
    ref data: List[UInt8],
    seq_enc: Int,
    num_components: Int,
    num_values: Int,
    has_mesh_ct: Bool,
    ct: _CornerTable,
    ref attr_c2v: List[Int],
    ref seam_masks: List[List[UInt8]],
    seam_idx: Int,
    use_seam: Bool,
    ref v_to_trav: List[Int],
    ref trav_first_corner: List[Int],
    ref face_order: List[Int],
    ref has_pos_int: Bool,
    ref pos_int_vals: List[Int32],
    ref pos_int_c2v: List[Int],
    ref has_pos_float: Bool,
    ref pos_float_vals: List[Float32],
    ref pos_float_c2v: List[Int],
    mut state: _PortableAttrState,
) -> Bool:
    _ = face_order
    var pred_scheme = reader.read_i8(data)
    if not reader.ok:
        return False

    var pred_trans = _TRANS_NONE
    if pred_scheme != _PRED_NONE:
        pred_trans = reader.read_i8(data)
        if not reader.ok:
            return False

    var compressed = reader.read_u8(data)
    if not reader.ok:
        return False

    # Reject octahedral transforms unless seq_enc == NORMALS and num_components >= 2
    if pred_trans == _TRANS_OCTAHEDRON or pred_trans == _TRANS_OCTAHEDRON_CANONICALIZED:
        if seq_enc != _SEQ_ENC_NORMALS or num_components < 2:
            reader.fail("Octahedral transform requires NORMALS encoding with >= 2 components")
            return False

    # Number of encoded components per value:
    # For NORMALS (seq_enc == 3) with octahedral transform, 2 quantized components (s, t)
    var enc_comp = num_components
    if seq_enc == _SEQ_ENC_NORMALS and (pred_trans == _TRANS_OCTAHEDRON or pred_trans == _TRANS_OCTAHEDRON_CANONICALIZED):
        enc_comp = 2
    state.enc_comp = enc_comp

    var total_syms = num_values * enc_comp
    if not reader.charge_mem(total_syms * 8, "Portable attribute buffer budget exceeded"):
        return False

    var raw_syms = List[UInt32]()
    if compressed == 1:
        if not _decode_symbols(reader, data, num_values, enc_comp, raw_syms):
            return False
    elif compressed == 0:
        if total_syms * 4 > reader.remaining():
            reader.fail("Truncated uncompressed predicted attribute symbols")
            return False
        raw_syms.reserve(total_syms)
        for _ in range(total_syms):
            raw_syms.append(reader.read_u32_le(data))
            if not reader.ok:
                return False
    else:
        reader.fail("Invalid compressed flag in predicted attribute")
        return False

    # Prediction scheme extra data
    var multi_flags = List[List[Int]]()
    var uv_orientations = List[Int]()

    if pred_scheme == _PRED_CONSTRAINED_MULTI_PARALLELOGRAM:
        for _ in range(4):
            var n_flags = reader.read_uleb128_u32(data)
            if not reader.ok or n_flags < 0 or n_flags > num_values * 4:
                reader.fail("Invalid constrained multi-parallelogram flag count")
                return False
            if not reader.charge_mem(n_flags * 8, "Multi-parallelogram flag budget exceeded"):
                return False
            var flist = List[Int](capacity=n_flags)
            if n_flags > 0:
                var fdec = _RAnsBitDecoder()
                if not fdec.init_from_reader(reader, data):
                    return False
                for _ in range(n_flags):
                    flist.append(fdec.read_bit(data))
            multi_flags.append(flist^)
    elif pred_scheme == _PRED_TEX_COORDS_PORTABLE:
        var n_orient = Int(reader.read_i32_le(data))
        if not reader.ok or n_orient < 0 or n_orient > num_values:
            reader.fail("Invalid texcoord orientation count")
            return False
        if n_orient > 0:
            var odec = _RAnsBitDecoder()
            if not odec.init_from_reader(reader, data):
                return False
            uv_orientations.reserve(n_orient)
            var last_o = -1
            for _ in range(n_orient):
                var b = odec.read_bit(data)
                if b == 0:
                    last_o = -last_o
                uv_orientations.append(last_o)

    # Prediction transform metadata
    var wrap_min = 0
    var wrap_max = 0
    var oct_max_v = 0
    var oct_center_v = 0

    if pred_trans == _TRANS_WRAP:
        wrap_min = Int(reader.read_i32_le(data))
        wrap_max = Int(reader.read_i32_le(data))
        if not reader.ok or wrap_max < wrap_min:
            reader.fail("Invalid WRAP transform bounds")
            return False
    elif pred_trans == _TRANS_OCTAHEDRON:
        oct_max_v = Int(reader.read_i32_le(data))
        if not reader.ok or oct_max_v <= 0:
            reader.fail("Invalid OCTAHEDRON max_value")
            return False
        oct_center_v = (oct_max_v - 1) // 2
    elif pred_trans == _TRANS_OCTAHEDRON_CANONICALIZED:
        oct_max_v = Int(reader.read_i32_le(data))
        oct_center_v = Int(reader.read_i32_le(data))
        if not reader.ok or oct_max_v <= 0 or oct_center_v <= 0:
            reader.fail("Invalid OCTAHEDRON_CANONICALIZED params")
            return False

    # Geometric normal flip bits follow transform metadata
    var flip_bits = List[Int]()
    if pred_scheme == _PRED_GEOMETRIC_NORMAL:
        var fdec = _RAnsBitDecoder()
        if not fdec.init_from_reader(reader, data):
            return False
        flip_bits.reserve(num_values)
        for _ in range(num_values):
            flip_bits.append(fdec.read_bit(data))

    # Reconstruct integer values in traversal order (Phase 1 stops before quant/norm header)
    state.out_trav = List[Int64](length=total_syms, fill=Int64(0))
    var multi_flag_cursors = List[Int](length=4, fill=0)
    var wrap_span = Int64(wrap_max) - Int64(wrap_min) + Int64(1)
    var n_pos_int_v = len(pos_int_vals)
    var n_pos_float_v = len(pos_float_vals)
    var n_pos_int_c = len(pos_int_c2v)
    var n_pos_float_c = len(pos_float_c2v)
    var n_attr_c = len(attr_c2v)

    for ti in range(num_values):
        var tbase = ti * enc_comp

        # Special path: GEOMETRIC_NORMAL + OCTAHEDRON_CANONICALIZED / OCTAHEDRON
        if enc_comp >= 2 and pred_scheme == _PRED_GEOMETRIC_NORMAL and (pred_trans == _TRANS_OCTAHEDRON_CANONICALIZED or pred_trans == _TRANS_OCTAHEDRON):
            var nx = 0.0
            var ny = 0.0
            var nz = 0.0
            if has_mesh_ct and ti < len(trav_first_corner) and (has_pos_int or has_pos_float):
                var cc = trav_first_corner[ti]
                var start = cc
                var steps = 0
                if not use_seam or seam_masks[seam_idx][_c_prev(cc)] == 0:
                    var cur_r = ct.swing_right(cc)
                    while cur_r >= 0 and cur_r != cc and steps < ct.num_corners:
                        start = cur_r
                        if use_seam and seam_masks[seam_idx][_c_prev(cur_r)] != 0:
                            break
                        cur_r = ct.swing_right(cur_r)
                        steps += 1
                var cur = start
                steps = 0
                while cur >= 0 and cur < ct.num_corners and steps < ct.num_corners:
                    var c_n = _c_next(cur)
                    var c_p = _c_prev(cur)
                    var p0x = 0.0
                    var p0y = 0.0
                    var p0z = 0.0
                    var p1x = 0.0
                    var p1y = 0.0
                    var p1z = 0.0
                    var p2x = 0.0
                    var p2y = 0.0
                    var p2z = 0.0
                    if has_pos_int and cur < n_pos_int_c and c_n < n_pos_int_c and c_p < n_pos_int_c:
                        var v0 = pos_int_c2v[cur] * 3
                        var v1 = pos_int_c2v[c_n] * 3
                        var v2 = pos_int_c2v[c_p] * 3
                        if v0 >= 0 and v0 + 2 < n_pos_int_v and v1 >= 0 and v1 + 2 < n_pos_int_v and v2 >= 0 and v2 + 2 < n_pos_int_v:
                            p0x = Float64(pos_int_vals[v0])
                            p0y = Float64(pos_int_vals[v0 + 1])
                            p0z = Float64(pos_int_vals[v0 + 2])
                            p1x = Float64(pos_int_vals[v1])
                            p1y = Float64(pos_int_vals[v1 + 1])
                            p1z = Float64(pos_int_vals[v1 + 2])
                            p2x = Float64(pos_int_vals[v2])
                            p2y = Float64(pos_int_vals[v2 + 1])
                            p2z = Float64(pos_int_vals[v2 + 2])
                    elif has_pos_float and cur < n_pos_float_c and c_n < n_pos_float_c and c_p < n_pos_float_c:
                        var v0 = pos_float_c2v[cur] * 3
                        var v1 = pos_float_c2v[c_n] * 3
                        var v2 = pos_float_c2v[c_p] * 3
                        if v0 >= 0 and v0 + 2 < n_pos_float_v and v1 >= 0 and v1 + 2 < n_pos_float_v and v2 >= 0 and v2 + 2 < n_pos_float_v:
                            p0x = Float64(pos_float_vals[v0])
                            p0y = Float64(pos_float_vals[v0 + 1])
                            p0z = Float64(pos_float_vals[v0 + 2])
                            p1x = Float64(pos_float_vals[v1])
                            p1y = Float64(pos_float_vals[v1 + 1])
                            p1z = Float64(pos_float_vals[v1 + 2])
                            p2x = Float64(pos_float_vals[v2])
                            p2y = Float64(pos_float_vals[v2 + 1])
                            p2z = Float64(pos_float_vals[v2 + 2])
                    var ux = p1x - p0x
                    var uy = p1y - p0y
                    var uz = p1z - p0z
                    var vx = p2x - p0x
                    var vy = p2y - p0y
                    var vz = p2z - p0z
                    nx += uy * vz - uz * vy
                    ny += uz * vx - ux * vz
                    nz += ux * vy - uy * vx
                    if use_seam and seam_masks[seam_idx][c_n] != 0:
                        break
                    cur = ct.swing_left(cur)
                    steps += 1
                    if cur == start:
                        break
            if ti < len(flip_bits) and flip_bits[ti] != 0:
                nx = -nx
                ny = -ny
                nz = -nz

            var ps_pt = _float_vec_to_oct_coords(nx, ny, nz, oct_center_v)
            var cs_raw = Int(raw_syms[tbase])
            var ct_raw = Int(raw_syms[tbase + 1])
            var cs = _mod_max_signed(cs_raw, oct_max_v, oct_center_v)
            var ct_s = _mod_max_signed(ct_raw, oct_max_v, oct_center_v)

            if pred_trans == _TRANS_OCTAHEDRON_CANONICALIZED:
                var pu_pv = _oct_to_canon_uv(ps_pt[0], ps_pt[1], oct_center_v)
                var oct_st = _canon_oct_decode_step(pu_pv[0], pu_pv[1], cs, ct_s, oct_max_v, oct_center_v)
                state.out_trav[tbase] = Int64(oct_st[0])
                state.out_trav[tbase + 1] = Int64(oct_st[1])
            else:
                var os = _mod_max_signed(ps_pt[0] + cs, oct_max_v, oct_center_v)
                var ot = _mod_max_signed(ps_pt[1] + ct_s, oct_max_v, oct_center_v)
                state.out_trav[tbase] = Int64(os)
                state.out_trav[tbase + 1] = Int64(ot)
            continue

        # Standard DIFFERENCE / PARALLELOGRAM / MULTI_PARALLELOGRAM / TEX_COORDS_PORTABLE / NONE
        if enc_comp >= 2 and (pred_trans == _TRANS_OCTAHEDRON_CANONICALIZED or pred_trans == _TRANS_OCTAHEDRON):
            var pu = 0
            var pv = 0
            if ti > 0:
                if pred_trans == _TRANS_OCTAHEDRON_CANONICALIZED:
                    var puv = _oct_to_canon_uv(Int(state.out_trav[tbase - enc_comp]), Int(state.out_trav[tbase - enc_comp + 1]), oct_center_v)
                    pu = puv[0]
                    pv = puv[1]
                else:
                    pu = Int(state.out_trav[tbase - enc_comp])
                    pv = Int(state.out_trav[tbase - enc_comp + 1])
            var cs = _mod_max_signed(Int(raw_syms[tbase]), oct_max_v, oct_center_v)
            var ct_s = _mod_max_signed(Int(raw_syms[tbase + 1]), oct_max_v, oct_center_v)
            if pred_trans == _TRANS_OCTAHEDRON_CANONICALIZED:
                if ti == 0:
                    var oct_st0 = _canon_uv_to_oct(cs, ct_s, oct_center_v)
                    state.out_trav[tbase] = Int64(oct_st0[0])
                    state.out_trav[tbase + 1] = Int64(oct_st0[1])
                else:
                    var oct_st = _canon_oct_decode_step(pu, pv, cs, ct_s, oct_max_v, oct_center_v)
                    state.out_trav[tbase] = Int64(oct_st[0])
                    state.out_trav[tbase + 1] = Int64(oct_st[1])
            else:
                state.out_trav[tbase] = Int64(_mod_max_signed(pu + cs, oct_max_v, oct_center_v))
                state.out_trav[tbase + 1] = Int64(_mod_max_signed(pv + ct_s, oct_max_v, oct_center_v))
            continue

        # Compute per-component predicted values
        var pred_vals = List[Int64](length=enc_comp, fill=Int64(0))
        var predicted = False

        if pred_scheme == _PRED_PARALLELOGRAM and has_mesh_ct and ti < len(trav_first_corner):
            var cc = trav_first_corner[ti]
            if cc >= 0 and cc < ct.num_corners:
                var oc = ct.opp[cc]
                if oc >= 0 and oc < n_attr_c and (not use_seam or seam_masks[seam_idx][cc] == 0):
                    var c_n = _c_next(cc)
                    var c_p = _c_prev(cc)
                    var vn = v_to_trav[attr_c2v[c_n]]
                    var vp = v_to_trav[attr_c2v[c_p]]
                    var vo = v_to_trav[attr_c2v[oc]]
                    if vn >= 0 and vp >= 0 and vo >= 0 and vn < ti and vp < ti and vo < ti:
                        for k in range(enc_comp):
                            pred_vals[k] = state.out_trav[vn * enc_comp + k] + state.out_trav[vp * enc_comp + k] - state.out_trav[vo * enc_comp + k]
                        predicted = True

        elif (pred_scheme == _PRED_MULTI_PARALLELOGRAM or pred_scheme == _PRED_CONSTRAINED_MULTI_PARALLELOGRAM) and has_mesh_ct and ti < len(trav_first_corner):
            var cc = trav_first_corner[ti]
            if cc >= 0 and cc < ct.num_corners:
                var sum_p = List[Int64](length=enc_comp, fill=Int64(0))
                var ctx_vals = List[Int64]()
                var num_avail = 0
                var cur = cc
                var steps = 0
                while cur >= 0 and cur < ct.num_corners and steps < ct.num_corners:
                    var oc = ct.opp[cur]
                    if oc >= 0 and oc < n_attr_c and (not use_seam or seam_masks[seam_idx][cur] == 0):
                        var vn = v_to_trav[attr_c2v[_c_next(cur)]]
                        var vp = v_to_trav[attr_c2v[_c_prev(cur)]]
                        var vo = v_to_trav[attr_c2v[oc]]
                        if vn >= 0 and vp >= 0 and vo >= 0 and vn < ti and vp < ti and vo < ti:
                            num_avail += 1
                            for k in range(enc_comp):
                                ctx_vals.append(state.out_trav[vn * enc_comp + k] + state.out_trav[vp * enc_comp + k] - state.out_trav[vo * enc_comp + k])
                    var nxt = _c_next(cur)
                    if use_seam and seam_masks[seam_idx][nxt] != 0:
                        cur = -1
                    else:
                        cur = ct.swing_left(cur)
                    steps += 1
                    if cur == cc:
                        break
                if cur < 0:
                    var prv0 = _c_prev(cc)
                    if use_seam and seam_masks[seam_idx][prv0] != 0:
                        cur = -1
                    else:
                        cur = ct.swing_right(cc)
                    while cur >= 0 and cur < ct.num_corners and steps < ct.num_corners:
                        var oc = ct.opp[cur]
                        if oc >= 0 and oc < n_attr_c and (not use_seam or seam_masks[seam_idx][cur] == 0):
                            var vn = v_to_trav[attr_c2v[_c_next(cur)]]
                            var vp = v_to_trav[attr_c2v[_c_prev(cur)]]
                            var vo = v_to_trav[attr_c2v[oc]]
                            if vn >= 0 and vp >= 0 and vo >= 0 and vn < ti and vp < ti and vo < ti:
                                num_avail += 1
                                for k in range(enc_comp):
                                    ctx_vals.append(state.out_trav[vn * enc_comp + k] + state.out_trav[vp * enc_comp + k] - state.out_trav[vo * enc_comp + k])
                        var prv = _c_prev(cur)
                        if use_seam and seam_masks[seam_idx][prv] != 0:
                            cur = -1
                        else:
                            cur = ct.swing_right(cur)
                        steps += 1
                if pred_scheme == _PRED_MULTI_PARALLELOGRAM and num_avail > 0:
                    for p_idx in range(num_avail):
                        for k in range(enc_comp):
                            sum_p[k] += ctx_vals[p_idx * enc_comp + k]
                    for k in range(enc_comp):
                        pred_vals[k] = _cdiv(sum_p[k], Int64(num_avail))
                    predicted = True
                elif pred_scheme == _PRED_CONSTRAINED_MULTI_PARALLELOGRAM and num_avail > 0:
                    var used = 0
                    var k_ctx = min(num_avail, 4)
                    var f_idx = k_ctx - 1
                    for p_idx in range(k_ctx):
                        var keep = True
                        if f_idx >= 0 and f_idx < len(multi_flags) and multi_flag_cursors[f_idx] < len(multi_flags[f_idx]):
                            var mask_val = multi_flags[f_idx][multi_flag_cursors[f_idx]]
                            multi_flag_cursors[f_idx] += 1
                            keep = (mask_val == 0)
                        if keep:
                            for k in range(enc_comp):
                                sum_p[k] += ctx_vals[p_idx * enc_comp + k]
                            used += 1
                    if used > 0:
                        for k in range(enc_comp):
                            pred_vals[k] = _cdiv(sum_p[k], Int64(used))
                        predicted = True

        elif pred_scheme == _PRED_TEX_COORDS_PORTABLE and has_mesh_ct and ti < len(trav_first_corner) and enc_comp == 2 and (has_pos_int or has_pos_float):
            var cc = trav_first_corner[ti]
            if cc >= 0 and cc < n_attr_c:
                var c_n = _c_next(cc)
                var c_p = _c_prev(cc)
                var vn = v_to_trav[attr_c2v[c_n]] if c_n >= 0 and c_n < n_attr_c else -1
                var vp = v_to_trav[attr_c2v[c_p]] if c_p >= 0 and c_p < n_attr_c else -1
                if vn >= 0 and vp >= 0 and vn < ti and vp < ti:
                    var u_next = state.out_trav[vn * 2]
                    var v_next = state.out_trav[vn * 2 + 1]
                    var du_i = state.out_trav[vp * 2] - u_next
                    var dv_i = state.out_trav[vp * 2 + 1] - v_next
                    if du_i == Int64(0) and dv_i == Int64(0):
                        pred_vals[0] = u_next
                        pred_vals[1] = v_next
                        predicted = True
                    elif has_pos_int and cc < n_pos_int_c and c_n < n_pos_int_c and c_p < n_pos_int_c:
                        var in_i = pos_int_c2v[c_n] * 3
                        var ip_i = pos_int_c2v[c_p] * 3
                        var ic_i = pos_int_c2v[cc] * 3
                        if in_i >= 0 and in_i + 2 < n_pos_int_v and ip_i >= 0 and ip_i + 2 < n_pos_int_v and ic_i >= 0 and ic_i + 2 < n_pos_int_v:
                            var pnx = Int64(pos_int_vals[in_i])
                            var pny = Int64(pos_int_vals[in_i + 1])
                            var pnz = Int64(pos_int_vals[in_i + 2])
                            var ppx = Int64(pos_int_vals[ip_i])
                            var ppy = Int64(pos_int_vals[ip_i + 1])
                            var ppz = Int64(pos_int_vals[ip_i + 2])
                            var pcx = Int64(pos_int_vals[ic_i])
                            var pcy = Int64(pos_int_vals[ic_i + 1])
                            var pcz = Int64(pos_int_vals[ic_i + 2])
                            var ux = ppx - pnx
                            var uy = ppy - pny
                            var uz = ppz - pnz
                            var cx_i = pcx - pnx
                            var cy_i = pcy - pny
                            var cz_i = pcz - pnz
                            var max_xyz = max(abs(ux), max(abs(uy), abs(uz)))
                            if max_xyz == Int64(0):
                                pred_vals[0] = u_next
                                pred_vals[1] = v_next
                                predicted = True
                            else:
                                var orient_i = Int64(1)
                                if len(uv_orientations) > 0:
                                    orient_i = Int64(uv_orientations.pop())
                                var max_c = max(abs(cx_i), max(abs(cy_i), abs(cz_i)))
                                var lu2_u64 = UInt64(abs(ux)) * UInt64(abs(ux)) + UInt64(abs(uy)) * UInt64(abs(uy)) + UInt64(abs(uz)) * UInt64(abs(uz))
                                var i64_max = Int64(0x7FFFFFFFFFFFFFFF)
                                if (
                                    lu2_u64 <= UInt64(0x7FFFFFFFFFFFFFFF)
                                    and max_c <= (i64_max // Int64(3)) // max_xyz
                                ):
                                    var lu2 = Int64(lu2_u64)
                                    var max_uv = max(abs(u_next), abs(v_next))
                                    var max_duv = max(abs(du_i), abs(dv_i))
                                    var dot = ux * cx_i + uy * cy_i + uz * cz_i
                                    if (
                                        max_uv <= (i64_max // lu2)
                                        and (max_duv == Int64(0) or abs(dot) <= (i64_max // max_duv))
                                        and abs(dot) <= (i64_max // max_xyz)
                                    ):
                                        var rx = cx_i - _cdiv(dot * ux, lu2)
                                        var ry = cy_i - _cdiv(dot * uy, lu2)
                                        var rz = cz_i - _cdiv(dot * uz, lu2)
                                        var r2_u64 = UInt64(abs(rx)) * UInt64(abs(rx)) + UInt64(abs(ry)) * UInt64(abs(ry)) + UInt64(abs(rz)) * UInt64(abs(rz))
                                        var t_lu2 = _isqrt_u64(r2_u64 * lu2_u64)
                                        var num_u = dot * du_i + lu2 * u_next + orient_i * (-dv_i) * t_lu2
                                        var num_v = dot * dv_i + lu2 * v_next + orient_i * du_i * t_lu2
                                        pred_vals[0] = _cdiv(num_u, lu2)
                                        pred_vals[1] = _cdiv(num_v, lu2)
                                        predicted = True
                    elif has_pos_float and cc < n_pos_float_c and c_n < n_pos_float_c and c_p < n_pos_float_c:
                        var in_i = pos_float_c2v[c_n] * 3
                        var ip_i = pos_float_c2v[c_p] * 3
                        var ic_i = pos_float_c2v[cc] * 3
                        if in_i >= 0 and in_i + 2 < n_pos_float_v and ip_i >= 0 and ip_i + 2 < n_pos_float_v and ic_i >= 0 and ic_i + 2 < n_pos_float_v:
                            var pnx = Float64(pos_float_vals[in_i])
                            var pny = Float64(pos_float_vals[in_i + 1])
                            var pnz = Float64(pos_float_vals[in_i + 2])
                            var ppx = Float64(pos_float_vals[ip_i])
                            var ppy = Float64(pos_float_vals[ip_i + 1])
                            var ppz = Float64(pos_float_vals[ip_i + 2])
                            var pcx = Float64(pos_float_vals[ic_i])
                            var pcy = Float64(pos_float_vals[ic_i + 1])
                            var pcz = Float64(pos_float_vals[ic_i + 2])
                            var ux = ppx - pnx
                            var uy = ppy - pny
                            var uz = ppz - pnz
                            var cx_f = pcx - pnx
                            var cy_f = pcy - pny
                            var cz_f = pcz - pnz
                            var lu2 = ux * ux + uy * uy + uz * uz
                            if lu2 > 1e-18:
                                var orient_i = Int64(1)
                                if len(uv_orientations) > 0:
                                    orient_i = Int64(uv_orientations.pop())
                                var orient = Float64(orient_i)
                                var du = Float64(du_i)
                                var dv = Float64(dv_i)
                                var dot = ux * cx_f + uy * cy_f + uz * cz_f
                                var s_f = dot / lu2
                                var rx = cx_f - s_f * ux
                                var ry = cy_f - s_f * uy
                                var rz = cz_f - s_f * uz
                                var r2 = rx * rx + ry * ry + rz * rz
                                var t_f = sqrt(max(0.0, r2 / lu2))
                                var pu_f = Float64(u_next) + s_f * du + orient * t_f * (-dv)
                                var pv_f = Float64(v_next) + s_f * dv + orient * t_f * du
                                pred_vals[0] = Int64(floor(pu_f))
                                pred_vals[1] = Int64(floor(pv_f))
                                predicted = True
                            else:
                                pred_vals[0] = u_next
                                pred_vals[1] = v_next
                                predicted = True

        if not predicted and pred_scheme != _PRED_NONE and pred_scheme != _PRED_UNDEFINED:
            if ti > 0:
                for k in range(enc_comp):
                    pred_vals[k] = state.out_trav[(ti - 1) * enc_comp + k]

        # Apply Prediction Transform Inverse
        for k in range(enc_comp):
            var corr = Int64(_zigzag_decode_i32(raw_syms[tbase + k]))
            if pred_trans == _TRANS_WRAP:
                var pv = pred_vals[k]
                if pv > Int64(wrap_max):
                    pv = Int64(wrap_max)
                elif pv < Int64(wrap_min):
                    pv = Int64(wrap_min)
                var val = pv + corr
                if wrap_span > Int64(0):
                    if val > Int64(wrap_max):
                        val -= wrap_span
                    elif val < Int64(wrap_min):
                        val += wrap_span
                state.out_trav[tbase + k] = val
            else:
                state.out_trav[tbase + k] = pred_vals[k] + corr

    return True


def _decode_attribute_transform_and_scatter(
    mut reader: _DracoReader,
    ref data: List[UInt8],
    seq_enc: Int,
    data_type: Int,
    num_components: Int,
    normalized: Bool,
    num_values: Int,
    ref trav_order: List[Int],
    ref state: _PortableAttrState,
    mut attr: DracoAttributeData,
    mut out_quant_ints: List[Int32],
) -> Bool:
    var enc_comp = state.enc_comp
    var quant_mins = List[Float32]()
    var quant_range = Float32(0.0)
    var quant_bits = 0
    if seq_enc == _SEQ_ENC_QUANTIZATION:
        for _ in range(num_components):
            var mv = reader.read_f32_le(data)
            if not reader.ok or not isfinite(mv):
                reader.fail("Invalid quantization min_value")
                return False
            quant_mins.append(mv)
        quant_range = reader.read_f32_le(data)
        quant_bits = reader.read_u8(data)
        if not reader.ok or not isfinite(quant_range) or quant_bits < 1 or quant_bits > 30:
            reader.fail("Invalid quantization range or bits")
            return False
    elif seq_enc == _SEQ_ENC_NORMALS:
        quant_bits = reader.read_u8(data)
        if not reader.ok or quant_bits < 2 or quant_bits > 30:
            reader.fail("Invalid normal quantization bits")
            return False

    # Scatter from traversal order to attribute entry order & dequantize
    if seq_enc == _SEQ_ENC_QUANTIZATION:
        if not reader.charge_mem(num_values * num_components * 8, "Quantized attribute output budget exceeded"):
            return False
        var max_q = (1 << quant_bits) - 1
        var delta = quant_range / Float32(max_q) if max_q > 0 else Float32(0.0)
        attr.float_values = List[Float32](length=num_values * num_components, fill=Float32(0.0))
        out_quant_ints = List[Int32](length=num_values * num_components, fill=Int32(0))
        for ti in range(num_values):
            var out_idx = trav_order[ti] if len(trav_order) == num_values else ti
            var obase = out_idx * num_components
            var tbase = ti * num_components
            for k in range(num_components):
                var qv = state.out_trav[tbase + k]
                out_quant_ints[obase + k] = Int32(qv)
                var fv = quant_mins[k] + Float32(qv) * delta
                attr.float_values[obase + k] = fv if isfinite(fv) else Float32(0.0)
        return True

    if seq_enc == _SEQ_ENC_NORMALS:
        if not reader.charge_mem(num_values * 3 * 4, "Normal attribute output budget exceeded"):
            return False
        var center_v = (1 << (quant_bits - 1)) - 1
        attr.float_values = List[Float32](length=num_values * 3, fill=Float32(0.0))
        for ti in range(num_values):
            var out_idx = trav_order[ti] if len(trav_order) == num_values else ti
            var obase = out_idx * 3
            var tbase = ti * enc_comp
            if enc_comp == 2:
                var vec = _oct_coords_to_unit_vec(Int(state.out_trav[tbase]), Int(state.out_trav[tbase + 1]), center_v)
                attr.float_values[obase] = vec.x
                attr.float_values[obase + 1] = vec.y
                attr.float_values[obase + 2] = vec.z
            else:
                var nx = Float32(state.out_trav[tbase])
                var ny = Float32(state.out_trav[tbase + 1]) if enc_comp > 1 else Float32(0.0)
                var nz = Float32(state.out_trav[tbase + 2]) if enc_comp > 2 else Float32(0.0)
                var v = Vec3(nx, ny, nz)
                if v.length_squared() > Float32(1e-12):
                    v = v.normalized()
                attr.float_values[obase] = v.x
                attr.float_values[obase + 1] = v.y
                attr.float_values[obase + 2] = v.z
        return True

    # seq_enc == _SEQ_ENC_INTEGER
    if normalized or data_type == DRACO_DT_FLOAT32 or data_type == DRACO_DT_FLOAT64:
        if not reader.charge_mem(num_values * num_components * 8, "Integer attribute output budget exceeded"):
            return False
        var denom = 1.0
        var is_signed = False
        if data_type == DRACO_DT_UINT8:
            denom = 255.0
        elif data_type == DRACO_DT_INT8:
            denom = 127.0
            is_signed = True
        elif data_type == DRACO_DT_UINT16:
            denom = 65535.0
        elif data_type == DRACO_DT_INT16:
            denom = 32767.0
            is_signed = True
        elif data_type == DRACO_DT_UINT32:
            denom = 4294967295.0
        elif data_type == DRACO_DT_INT32:
            denom = 2147483647.0
            is_signed = True
        attr.float_values = List[Float32](length=num_values * num_components, fill=Float32(0.0))
        attr.int_values = List[Int32](length=num_values * num_components, fill=Int32(0))
        for ti in range(num_values):
            var out_idx = trav_order[ti] if len(trav_order) == num_values else ti
            var obase = out_idx * num_components
            var tbase = ti * num_components
            for k in range(num_components):
                var iv = state.out_trav[tbase + k]
                attr.int_values[obase + k] = Int32(iv)
                var fv = Float32(Float64(iv) / denom)
                if is_signed:
                    fv = max(Float32(-1.0), min(Float32(1.0), fv))
                else:
                    fv = max(Float32(0.0), min(Float32(1.0), fv))
                attr.float_values[obase + k] = fv
    else:
        if not reader.charge_mem(num_values * num_components * 4, "Integer attribute output budget exceeded"):
            return False
        attr.int_values = List[Int32](length=num_values * num_components, fill=Int32(0))
        for ti in range(num_values):
            var out_idx = trav_order[ti] if len(trav_order) == num_values else ti
            var obase = out_idx * num_components
            var tbase = ti * num_components
            for k in range(num_components):
                attr.int_values[obase + k] = Int32(state.out_trav[tbase + k])
    return True


# ---------------------------------------------------------------------------
# Public Entrypoints
# ---------------------------------------------------------------------------


def is_draco_magic(data: List[UInt8]) -> Bool:
    """Returns True if `data` starts with the 5-byte `"DRACO"` magic header."""
    if len(data) < 5:
        return False
    return (
        data[0] == 0x44
        and data[1] == 0x52
        and data[2] == 0x41
        and data[3] == 0x43
        and data[4] == 0x4F
    )


def decode_draco_raw(data: List[UInt8]) -> Tuple[Bool, DracoDecodedMesh]:
    """Decodes a Draco v2.x bitstream (connectivity + all attributes keyed by `unique_id`)."""
    var out = DracoDecodedMesh()
    if len(data) < 11:
        out.error = "Draco stream shorter than 11-byte header"
        return (False, out^)
    if not is_draco_magic(data):
        out.error = "Invalid Draco magic"
        return (False, out^)

    var reader = _DracoReader(len(data))
    reader.pos = 5
    out.version_major = reader.read_u8(data)
    out.version_minor = reader.read_u8(data)
    out.encoder_type = reader.read_u8(data)
    out.encoder_method = reader.read_u8(data)
    var flags = reader.read_u16_le(data)

    if out.version_major < 1 or out.version_major > 2:
        out.error = "Unsupported Draco major version"
        return (False, out^)
    if out.encoder_type != DRACO_ENC_POINT_CLOUD and out.encoder_type != DRACO_ENC_TRIANGULAR_MESH:
        out.error = "Invalid Draco encoder_type"
        return (False, out^)
    if out.encoder_method != 0 and out.encoder_method != 1:
        out.error = "Invalid Draco encoder_method"
        return (False, out^)

    if (flags & _DRACO_METADATA_FLAG_MASK) != 0:
        if not _skip_geometry_metadata(reader, data):
            out.error = reader.error
            return (False, out^)

    # Connectivity decoding
    var ct = _CornerTable(0)
    var has_mesh_ct = False
    var seam_masks = List[List[UInt8]]()
    var num_points: Int

    if out.encoder_type == DRACO_ENC_POINT_CLOUD:
        if out.encoder_method != 0:
            out.error = "Unsupported PointCloud KD-tree encoding"
            return (False, out^)
        num_points = reader.read_uleb128_u32(data)
        if not reader.ok or num_points <= 0 or num_points > _DRACO_MAX_VERTS:
            out.error = "Invalid point cloud vertex count"
            return (False, out^)
        out.num_vertices = num_points
        out.num_faces = 0
    else:
        if out.encoder_method == DRACO_MESH_SEQUENTIAL:
            var nf = reader.read_uleb128_u32(data)
            var np = reader.read_uleb128_u32(data)
            if not reader.ok or nf <= 0 or nf > _DRACO_MAX_FACES or np <= 0 or np > _DRACO_MAX_VERTS:
                out.error = "Invalid sequential mesh counts"
                return (False, out^)
            var idx_method = reader.read_u8(data)
            if not reader.ok:
                out.error = reader.error
                return (False, out^)
            var total_idx = nf * 3
            if idx_method == 1:
                if total_idx > reader.remaining():
                    out.error = "Truncated sequential uncompressed indices"
                    return (False, out^)
            elif idx_method == 0:
                var max_amp = len(data) * 1024
                if max_amp < 65536:
                    max_amp = 65536
                if total_idx > max_amp:
                    out.error = "Sequential index count exceeds input amplification cap"
                    return (False, out^)
            else:
                out.error = "Invalid sequential indices encoding method"
                return (False, out^)
            if not reader.charge_mem(total_idx * 8, "Sequential index memory budget exceeded"):
                out.error = reader.error
                return (False, out^)
            out.indices = List[Int](capacity=total_idx)
            if idx_method == 0:
                # SEQUENTIAL_COMPRESSED_INDICES
                var idx_syms = List[UInt32]()
                if not _decode_symbols(reader, data, total_idx, 1, idx_syms):
                    out.error = reader.error
                    return (False, out^)
                var last_idx = 0
                for i in range(total_idx):
                    var delta = Int(_zigzag_decode_i32(idx_syms[i]))
                    last_idx += delta
                    if last_idx < 0 or last_idx >= np:
                        out.error = "Sequential compressed index out of bounds"
                        return (False, out^)
                    out.indices.append(last_idx)
            elif idx_method == 1:
                # SEQUENTIAL_UNCOMPRESSED_INDICES
                var use_varint = (np >= 65536 and np < (1 << 21) and (out.version_major > 2 or (out.version_major == 2 and out.version_minor >= 2)))
                for _ in range(total_idx):
                    var vi: Int
                    if np < 256:
                        vi = reader.read_u8(data)
                    elif np < 65536:
                        vi = reader.read_u16_le(data)
                    elif use_varint:
                        vi = reader.read_uleb128_u32(data)
                    else:
                        vi = Int(reader.read_u32_le(data))
                    if not reader.ok or vi < 0 or vi >= np:
                        out.error = "Sequential uncompressed index out of bounds"
                        return (False, out^)
                    out.indices.append(vi)
            else:
                out.error = "Invalid sequential indices encoding method"
                return (False, out^)
            num_points = np
            out.num_vertices = np
            out.num_faces = nf
        else:
            # DRACO_MESH_EDGEBREAKER
            var enc_nv = 0
            if not _decode_edgebreaker_connectivity(reader, data, ct, seam_masks, enc_nv):
                out.error = reader.error
                return (False, out^)
            has_mesh_ct = True
            num_points = ct.num_vertices
            out.num_vertices = ct.num_vertices
            out.num_faces = ct.num_faces
            out.indices = List[Int](capacity=ct.num_corners)
            for c in range(ct.num_corners):
                var vi = ct.corner_to_v[c]
                if vi < 0 or vi >= ct.num_vertices:
                    out.error = "Invalid Edgebreaker corner_to_v index"
                    return (False, out^)
                out.indices.append(vi)

    # Attribute Decoder Headers
    var n_dec = reader.read_u8(data)
    if not reader.ok or n_dec <= 0 or n_dec > _DRACO_MAX_DECODERS:
        out.error = "Invalid attribute decoder count"
        return (False, out^)

    var dec_data_ids = List[Int](length=n_dec, fill=255)
    var dec_types = List[Int](length=n_dec, fill=0)
    var dec_travs = List[Int](length=n_dec, fill=0)

    if out.encoder_type == DRACO_ENC_TRIANGULAR_MESH and out.encoder_method == DRACO_MESH_EDGEBREAKER:
        for d in range(n_dec):
            dec_data_ids[d] = reader.read_u8(data)
            dec_types[d] = reader.read_u8(data)
            dec_travs[d] = reader.read_u8(data)
            if not reader.ok:
                out.error = reader.error
                return (False, out^)

    var attr_dec_idx = List[Int]()
    var attr_type_list = List[Int]()
    var attr_dt_list = List[Int]()
    var attr_comp_list = List[Int]()
    var attr_norm_list = List[Bool]()
    var attr_uid_list = List[Int]()
    var attr_seq_list = List[Int]()

    var total_attrs = 0
    for d in range(n_dec):
        var na = reader.read_u8(data)
        if not reader.ok or na <= 0 or na > _DRACO_MAX_ATTRS:
            out.error = "Invalid attributes count in decoder"
            return (False, out^)
        total_attrs += na
        if total_attrs > _DRACO_MAX_TOTAL_ATTRS:
            out.error = "Total attribute count exceeds safety cap"
            return (False, out^)
        var start_idx = len(attr_dec_idx)
        for _ in range(na):
            var at = reader.read_u8(data)
            var dt = reader.read_u8(data)
            var comp = reader.read_u8(data)
            var norm = reader.read_u8(data)
            var uid = reader.read_uleb128_u32(data)
            if not reader.ok or comp <= 0 or comp > 4:
                out.error = "Invalid attribute descriptor"
                return (False, out^)
            attr_dec_idx.append(d)
            attr_type_list.append(at)
            attr_dt_list.append(dt)
            attr_comp_list.append(comp)
            attr_norm_list.append(norm != 0)
            attr_uid_list.append(uid)
            attr_seq_list.append(0)
        for ai in range(na):
            var seq_enc = reader.read_u8(data)
            if not reader.ok or seq_enc > 3:
                out.error = "Invalid sequential attribute encoder type"
                return (False, out^)
            attr_seq_list[start_idx + ai] = seq_enc

    # Precompute traversal orders & corner maps per decoder
    if has_mesh_ct:
        var total_dec_bytes = 0
        var base_dec_bytes = ct.num_corners * 8 + ct.num_vertices * 25 + ct.num_faces
        for d in range(n_dec):
            total_dec_bytes += base_dec_bytes
            if dec_travs[d] == 1:
                total_dec_bytes += ct.num_vertices * 8
        if not reader.charge_mem(total_dec_bytes, "Attribute decoder traversal budget exceeded"):
            out.error = reader.error
            return (False, out^)

    var dec_num_entries = List[Int](length=n_dec, fill=num_points)
    var dec_trav_orders = List[List[Int]](capacity=n_dec)
    var dec_v_to_travs = List[List[Int]](capacity=n_dec)
    var dec_first_corners = List[List[Int]](capacity=n_dec)
    var dec_face_orders = List[List[Int]](capacity=n_dec)
    var dec_attr_c2vs = List[List[Int]](capacity=n_dec)
    var dec_use_seams = List[Bool](length=n_dec, fill=False)
    var dec_seam_idxs = List[Int](length=n_dec, fill=0)

    for d in range(n_dec):
        var trav_order = List[Int]()
        var v_to_trav = List[Int]()
        var first_corners = List[Int]()
        var face_order = List[Int]()
        var attr_c2v = List[Int]()
        if has_mesh_ct:
            var data_id = dec_data_ids[d]
            var use_seam = False
            var seam_idx = 0
            var n_entries = ct.num_vertices
            if dec_types[d] == 1 and data_id != 255 and data_id < len(seam_masks):
                # Check if seam mask actually has any seams
                var has_any_seam = False
                for s_i in range(len(seam_masks[data_id])):
                    if seam_masks[data_id][s_i] != 0:
                        has_any_seam = True
                        break
                if has_any_seam:
                    use_seam = True
                    seam_idx = data_id
                    n_entries = _build_attr_corner_map(ct, seam_masks[data_id], attr_c2v)
                    if n_entries <= 0:
                        out.error = "Failed building AttributeCornerTable"
                        return (False, out^)
                else:
                    attr_c2v = ct.corner_to_v.copy()
            else:
                attr_c2v = ct.corner_to_v.copy()
            if n_entries > ct.num_vertices:
                var extra_entries = n_entries - ct.num_vertices
                var per_entry = 33 if dec_travs[d] == 1 else 25
                if not reader.charge_mem(extra_entries * per_entry, "Attribute seam traversal budget exceeded"):
                    out.error = reader.error
                    return (False, out^)
            dec_num_entries[d] = n_entries
            dec_use_seams[d] = use_seam
            dec_seam_idxs[d] = seam_idx

            var trav_m = dec_travs[d]
            if trav_m == 1:
                _traverse_prediction_degree(
                    ct,
                    attr_c2v,
                    seam_masks,
                    seam_idx,
                    use_seam,
                    n_entries,
                    trav_order,
                    v_to_trav,
                    first_corners,
                    face_order,
                )
            elif trav_m == 0:
                _traverse_depth_first(
                    ct,
                    attr_c2v,
                    seam_masks,
                    seam_idx,
                    use_seam,
                    n_entries,
                    trav_order,
                    v_to_trav,
                    first_corners,
                    face_order,
                )
            else:
                out.error = "Unsupported attribute traversal method"
                return (False, out^)
        dec_trav_orders.append(trav_order^)
        dec_v_to_travs.append(v_to_trav^)
        dec_first_corners.append(first_corners^)
        dec_face_orders.append(face_order^)
        dec_attr_c2vs.append(attr_c2v^)

    # Track decoded POSITION (integer quantized and float) for dependent predictors (GEOMETRIC_NORMAL, TEX_COORDS_PORTABLE)
    var has_pos_int = False
    var pos_int_vals = List[Int32]()
    var pos_int_c2v = List[Int]()
    var has_pos_float = False
    var pos_float_vals = List[Float32]()
    var pos_float_c2v = List[Int]()

    # Decode attributes per decoder in exact Draco two-phase layout:
    # Phase 1: DecodePortableAttributes for all attributes in decoder `d`
    # Phase 2: DecodeDataNeededByPortableTransforms for all attributes in decoder `d`
    var n_attrs = len(attr_dec_idx)
    var decoded_attrs = List[DracoAttributeData](capacity=n_attrs)
    for _ in range(n_attrs):
        decoded_attrs.append(DracoAttributeData())

    for d in range(n_dec):
        var d_attrs = List[Int]()
        for ai in range(n_attrs):
            if attr_dec_idx[ai] == d:
                d_attrs.append(ai)
        var n_d_attrs = len(d_attrs)
        var portable_states = List[_PortableAttrState](capacity=n_d_attrs)
        var n_entries = dec_num_entries[d]

        # Phase 1: Portable decode
        for k in range(n_d_attrs):
            var ai = d_attrs[k]
            var at = attr_type_list[ai]
            var dt = attr_dt_list[ai]
            var comp = attr_comp_list[ai]
            var norm = attr_norm_list[ai]
            var uid = attr_uid_list[ai]
            var seq_enc = attr_seq_list[ai]

            decoded_attrs[ai].unique_id = uid
            decoded_attrs[ai].attribute_type = at
            decoded_attrs[ai].data_type = dt
            decoded_attrs[ai].num_components = comp
            decoded_attrs[ai].normalized = norm
            decoded_attrs[ai].num_entries = n_entries
            if has_mesh_ct and dec_use_seams[d]:
                if not reader.charge_mem(len(dec_attr_c2vs[d]) * 8, "Attribute corner_to_value budget exceeded"):
                    out.error = reader.error
                    return (False, out^)
                decoded_attrs[ai].corner_to_value = dec_attr_c2vs[d].copy()

            var pstate = _PortableAttrState()
            if seq_enc == _SEQ_ENC_GENERIC:
                if not _decode_generic_attribute(
                    reader,
                    data,
                    dt,
                    comp,
                    norm,
                    n_entries,
                    dec_trav_orders[d],
                    decoded_attrs[ai],
                ):
                    out.error = reader.error
                    return (False, out^)
                if at == DRACO_ATTR_POSITION and comp == 3:
                    if len(decoded_attrs[ai].float_values) == n_entries * 3:
                        if not reader.charge_mem(n_entries * 12 + (len(dec_attr_c2vs[d]) * 8 if has_mesh_ct else 0), "Position cache budget exceeded"):
                            out.error = reader.error
                            return (False, out^)
                        has_pos_float = True
                        pos_float_vals = decoded_attrs[ai].float_values.copy()
                        if has_mesh_ct:
                            pos_float_c2v = dec_attr_c2vs[d].copy()
                    elif len(decoded_attrs[ai].int_values) == n_entries * 3:
                        if not reader.charge_mem(n_entries * 12 + (len(dec_attr_c2vs[d]) * 8 if has_mesh_ct else 0), "Position cache budget exceeded"):
                            out.error = reader.error
                            return (False, out^)
                        has_pos_int = True
                        pos_int_vals = decoded_attrs[ai].int_values.copy()
                        if has_mesh_ct:
                            pos_int_c2v = dec_attr_c2vs[d].copy()
            else:
                var use_s = dec_use_seams[d]
                var s_idx = dec_seam_idxs[d]
                if not _decode_predicted_portable(
                    reader,
                    data,
                    seq_enc,
                    comp,
                    n_entries,
                    has_mesh_ct,
                    ct,
                    dec_attr_c2vs[d],
                    seam_masks,
                    s_idx,
                    use_s,
                    dec_v_to_travs[d],
                    dec_first_corners[d],
                    dec_face_orders[d],
                    has_pos_int,
                    pos_int_vals,
                    pos_int_c2v,
                    has_pos_float,
                    pos_float_vals,
                    pos_float_c2v,
                    pstate,
                ):
                    out.error = reader.error
                    return (False, out^)

                if at == DRACO_ATTR_POSITION and comp == 3 and (seq_enc == _SEQ_ENC_QUANTIZATION or seq_enc == _SEQ_ENC_INTEGER):
                    if len(pstate.out_trav) == n_entries * 3:
                        if not reader.charge_mem(n_entries * 12 + (len(dec_attr_c2vs[d]) * 8 if has_mesh_ct else 0), "Position cache budget exceeded"):
                            out.error = reader.error
                            return (False, out^)
                        pos_int_vals = List[Int32](length=n_entries * 3, fill=Int32(0))
                        var t_ord_len = len(dec_trav_orders[d])
                        for ti in range(n_entries):
                            var out_idx = dec_trav_orders[d][ti] if t_ord_len == n_entries else ti
                            var obase = out_idx * 3
                            var tbase = ti * 3
                            pos_int_vals[obase] = Int32(pstate.out_trav[tbase])
                            pos_int_vals[obase + 1] = Int32(pstate.out_trav[tbase + 1])
                            pos_int_vals[obase + 2] = Int32(pstate.out_trav[tbase + 2])
                        has_pos_int = True
                        if has_mesh_ct:
                            pos_int_c2v = dec_attr_c2vs[d].copy()

            portable_states.append(pstate^)

        # Phase 2: Transform data & scatter/dequantize
        for k in range(n_d_attrs):
            var ai = d_attrs[k]
            var at = attr_type_list[ai]
            var dt = attr_dt_list[ai]
            var comp = attr_comp_list[ai]
            var norm = attr_norm_list[ai]
            var seq_enc = attr_seq_list[ai]
            if seq_enc == _SEQ_ENC_GENERIC:
                continue
            var quant_ints = List[Int32]()
            if not _decode_attribute_transform_and_scatter(
                reader,
                data,
                seq_enc,
                dt,
                comp,
                norm,
                n_entries,
                dec_trav_orders[d],
                portable_states[k],
                decoded_attrs[ai],
                quant_ints,
            ):
                out.error = reader.error
                return (False, out^)

            if at == DRACO_ATTR_POSITION and comp == 3 and (not has_pos_int and not has_pos_float):
                if len(quant_ints) == n_entries * 3:
                    if not reader.charge_mem(n_entries * 12 + (len(dec_attr_c2vs[d]) * 8 if has_mesh_ct else 0), "Position cache budget exceeded"):
                        out.error = reader.error
                        return (False, out^)
                    has_pos_int = True
                    pos_int_vals = quant_ints.copy()
                    if has_mesh_ct:
                        pos_int_c2v = dec_attr_c2vs[d].copy()
                elif len(decoded_attrs[ai].float_values) == n_entries * 3:
                    if not reader.charge_mem(n_entries * 12 + (len(dec_attr_c2vs[d]) * 8 if has_mesh_ct else 0), "Position cache budget exceeded"):
                        out.error = reader.error
                        return (False, out^)
                    has_pos_float = True
                    pos_float_vals = decoded_attrs[ai].float_values.copy()
                    if has_mesh_ct:
                        pos_float_c2v = dec_attr_c2vs[d].copy()

    out.attributes = decoded_attrs^
    out._mem_used = reader.mem_used
    out.valid = True
    return (True, out^)


@always_inline
def _float_to_u8_clamped(v: Float64) -> UInt8:
    if isnan(v) or v <= 0.0:
        return UInt8(0)
    if v >= 1.0:
        return UInt8(255)
    return UInt8(max(0, min(255, Int(v * 255.0))))


def _compute_flat_normals_draco(mut mesh: NativeMesh):
    var vc = len(mesh.positions) // 3
    mesh.normals = List[Float32](length=vc * 3, fill=Float32(0.0))
    var tri_count = len(mesh.indices) // 3
    for tri in range(tri_count):
        var base = tri * 3
        var i0 = mesh.indices[base]
        var i1 = mesh.indices[base + 1]
        var i2 = mesh.indices[base + 2]
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= vc or i1 >= vc or i2 >= vc:
            continue
        var p0 = Vec3(mesh.positions[i0 * 3], mesh.positions[i0 * 3 + 1], mesh.positions[i0 * 3 + 2])
        var p1 = Vec3(mesh.positions[i1 * 3], mesh.positions[i1 * 3 + 1], mesh.positions[i1 * 3 + 2])
        var p2 = Vec3(mesh.positions[i2 * 3], mesh.positions[i2 * 3 + 1], mesh.positions[i2 * 3 + 2])
        var fn_vec = (p1 - p0).cross(p2 - p0)
        mesh.normals[i0 * 3] += fn_vec.x
        mesh.normals[i0 * 3 + 1] += fn_vec.y
        mesh.normals[i0 * 3 + 2] += fn_vec.z
        mesh.normals[i1 * 3] += fn_vec.x
        mesh.normals[i1 * 3 + 1] += fn_vec.y
        mesh.normals[i1 * 3 + 2] += fn_vec.z
        mesh.normals[i2 * 3] += fn_vec.x
        mesh.normals[i2 * 3 + 1] += fn_vec.y
        mesh.normals[i2 * 3 + 2] += fn_vec.z
    for v in range(vc):
        var n = Vec3(mesh.normals[v * 3], mesh.normals[v * 3 + 1], mesh.normals[v * 3 + 2])
        var l2 = n.length_squared()
        if l2 > Float32(1e-20) and isfinite(l2):
            n = n * (Float32(1.0) / sqrt(l2))
        else:
            n = Vec3(Float32(0.0), Float32(1.0), Float32(0.0))
        mesh.normals[v * 3] = n.x
        mesh.normals[v * 3 + 1] = n.y
        mesh.normals[v * 3 + 2] = n.z


def _read_attr_float(ref attr: DracoAttributeData, entry: Int, comp: Int) -> Float32:
    if entry < 0 or entry >= attr.num_entries or comp < 0 or comp >= attr.num_components:
        return Float32(0.0)
    var idx = entry * attr.num_components + comp
    if idx < len(attr.float_values):
        var v = attr.float_values[idx]
        return v if isfinite(v) else Float32(0.0)
    if idx < len(attr.int_values):
        return Float32(attr.int_values[idx])
    return Float32(0.0)


def _read_attr_color_u8(ref attr: DracoAttributeData, entry: Int, comp: Int) -> UInt8:
    if entry < 0 or entry >= attr.num_entries or comp < 0 or comp >= attr.num_components:
        return UInt8(255)
    var idx = entry * attr.num_components + comp
    if idx < len(attr.float_values):
        return _float_to_u8_clamped(Float64(attr.float_values[idx]))
    if idx < len(attr.int_values):
        var iv = Int(attr.int_values[idx])
        if attr.data_type == DRACO_DT_UINT16:
            return UInt8(max(0, min(255, iv >> 8)))
        return UInt8(max(0, min(255, iv)))
    return UInt8(255)


def _read_attr_u16(ref attr: DracoAttributeData, entry: Int, comp: Int) -> UInt16:
    if entry < 0 or entry >= attr.num_entries or comp < 0 or comp >= attr.num_components:
        return UInt16(0)
    var idx = entry * attr.num_components + comp
    if idx < len(attr.int_values):
        return UInt16(max(0, min(65535, Int(attr.int_values[idx]))))
    if idx < len(attr.float_values):
        var fv = attr.float_values[idx]
        if not isfinite(fv) or fv <= Float32(0.0):
            return UInt16(0)
        return UInt16(max(0, min(65535, Int(fv + Float32(0.5)))))
    return UInt16(0)


def decode_draco_mesh(
    data: List[UInt8],
    pos_id: Int = -1,
    normal_id: Int = -1,
    texcoord_id: Int = -1,
    color_id: Int = -1,
    batch_id: Int = -1,
    joints_id: Int = DRACO_UID_JOINTS_0,
    weights_id: Int = DRACO_UID_WEIGHTS_0,
    decode_morphs: Bool = True,
    joints1_id: Int = DRACO_UID_JOINTS_1,
    weights1_id: Int = DRACO_UID_WEIGHTS_1,
) -> Tuple[Bool, NativeMesh]:
    """Convenience Draco decoder returning a populated `NativeMesh` in local glTF coordinates
    (including optional 4/8-bone `JOINTS_0`/`WEIGHTS_0`/`JOINTS_1`/`WEIGHTS_1` skinning and morph target position/normal deltas, `#065`)."""
    _ = batch_id
    var mesh = NativeMesh()
    var res = decode_draco_raw(data)
    if not res[0]:
        return (False, mesh^)

    var raw = res[1].copy()
    var pos_idx = raw.find_by_unique_id(pos_id) if pos_id >= 0 else raw.find_by_type(DRACO_ATTR_POSITION)
    if pos_idx < 0:
        return (False, mesh^)

    var nrm_idx = raw.find_by_unique_id(normal_id) if normal_id >= 0 else raw.find_by_type(DRACO_ATTR_NORMAL)
    var uv_idx = raw.find_by_unique_id(texcoord_id) if texcoord_id >= 0 else raw.find_by_type(DRACO_ATTR_TEX_COORD)
    var col_idx = raw.find_by_unique_id(color_id) if color_id >= 0 else raw.find_by_type(DRACO_ATTR_COLOR)
    var jnt_idx = raw.find_by_unique_id(joints_id) if joints_id >= 0 else -1
    var wgt_idx = raw.find_by_unique_id(weights_id) if weights_id >= 0 else -1
    var has_skin = (
        jnt_idx >= 0
        and wgt_idx >= 0
        and raw.attributes[jnt_idx].num_components == 4
        and raw.attributes[wgt_idx].num_components == 4
    )
    var jnt1_idx = raw.find_by_unique_id(joints1_id) if joints1_id >= 0 else -1
    var wgt1_idx = raw.find_by_unique_id(weights1_id) if weights1_id >= 0 else -1
    var has_skin_extra = (
        has_skin
        and jnt1_idx >= 0
        and wgt1_idx >= 0
        and raw.attributes[jnt1_idx].num_components == 4
        and raw.attributes[wgt1_idx].num_components == 4
    )

    var morph_pos_idxs = List[Int]()
    var morph_nrm_idxs = List[Int]()
    if decode_morphs:
        var k = 0
        while k < 32:
            var mp = raw.find_by_unique_id(DRACO_UID_MORPH_POS_BASE + k * 2)
            var mn = raw.find_by_unique_id(DRACO_UID_MORPH_NORM_BASE + k * 2)
            if mp < 0 and mn < 0:
                break
            morph_pos_idxs.append(mp)
            morph_nrm_idxs.append(mn)
            k += 1

    var pos_attr = raw.attributes[pos_idx].copy()
    if pos_attr.num_components < 3:
        return (False, mesh^)

    # Check if any selected attribute has corner_to_value seams requiring corner unrolling
    var has_seams = len(pos_attr.corner_to_value) == len(raw.indices) and len(raw.indices) > 0
    if nrm_idx >= 0 and len(raw.attributes[nrm_idx].corner_to_value) == len(raw.indices) and len(raw.indices) > 0:
        has_seams = True
    if uv_idx >= 0 and len(raw.attributes[uv_idx].corner_to_value) == len(raw.indices) and len(raw.indices) > 0:
        has_seams = True
    if col_idx >= 0 and len(raw.attributes[col_idx].corner_to_value) == len(raw.indices) and len(raw.indices) > 0:
        has_seams = True
    if has_skin:
        if len(raw.attributes[jnt_idx].corner_to_value) == len(raw.indices) and len(raw.indices) > 0:
            has_seams = True
        if len(raw.attributes[wgt_idx].corner_to_value) == len(raw.indices) and len(raw.indices) > 0:
            has_seams = True
    if has_skin_extra:
        if len(raw.attributes[jnt1_idx].corner_to_value) == len(raw.indices) and len(raw.indices) > 0:
            has_seams = True
        if len(raw.attributes[wgt1_idx].corner_to_value) == len(raw.indices) and len(raw.indices) > 0:
            has_seams = True
    for mk in range(len(morph_pos_idxs)):
        var mp = morph_pos_idxs[mk]
        var mn = morph_nrm_idxs[mk]
        if mp >= 0 and len(raw.attributes[mp].corner_to_value) == len(raw.indices) and len(raw.indices) > 0:
            has_seams = True
        if mn >= 0 and len(raw.attributes[mn].corner_to_value) == len(raw.indices) and len(raw.indices) > 0:
            has_seams = True

    if not has_seams:
        var vc = pos_attr.num_entries
        mesh.positions.reserve(vc * 3)
        if nrm_idx >= 0:
            mesh.normals.reserve(vc * 3)
        mesh.texcoords.reserve(vc * 2)
        mesh.colors.reserve(vc * 4)
        if has_skin:
            mesh.joints.reserve(vc * 4)
            mesh.weights.reserve(vc * 4)
        if has_skin_extra:
            mesh.joints_extra.reserve(vc * 4)
            mesh.weights_extra.reserve(vc * 4)

        for v in range(vc):
            mesh.positions.append(_read_attr_float(pos_attr, v, 0))
            mesh.positions.append(_read_attr_float(pos_attr, v, 1))
            mesh.positions.append(_read_attr_float(pos_attr, v, 2))
            if nrm_idx >= 0:
                mesh.normals.append(_read_attr_float(raw.attributes[nrm_idx], v, 0))
                mesh.normals.append(_read_attr_float(raw.attributes[nrm_idx], v, 1))
                mesh.normals.append(_read_attr_float(raw.attributes[nrm_idx], v, 2))
            if uv_idx >= 0:
                mesh.texcoords.append(_read_attr_float(raw.attributes[uv_idx], v, 0))
                mesh.texcoords.append(_read_attr_float(raw.attributes[uv_idx], v, 1))
            else:
                mesh.texcoords.append(Float32(0.0))
                mesh.texcoords.append(Float32(0.0))
            if col_idx >= 0:
                mesh.colors.append(_read_attr_color_u8(raw.attributes[col_idx], v, 0))
                mesh.colors.append(_read_attr_color_u8(raw.attributes[col_idx], v, 1))
                mesh.colors.append(_read_attr_color_u8(raw.attributes[col_idx], v, 2))
                mesh.colors.append(
                    _read_attr_color_u8(raw.attributes[col_idx], v, 3)
                    if raw.attributes[col_idx].num_components > 3
                    else UInt8(255)
                )
            else:
                mesh.colors.append(UInt8(255))
                mesh.colors.append(UInt8(255))
                mesh.colors.append(UInt8(255))
                mesh.colors.append(UInt8(255))
            if has_skin:
                for c4 in range(4):
                    mesh.joints.append(_read_attr_u16(raw.attributes[jnt_idx], v, c4))
                    mesh.weights.append(_read_attr_float(raw.attributes[wgt_idx], v, c4))
            if has_skin_extra:
                for c4 in range(4):
                    mesh.joints_extra.append(_read_attr_u16(raw.attributes[jnt1_idx], v, c4))
                    mesh.weights_extra.append(_read_attr_float(raw.attributes[wgt1_idx], v, c4))

        if len(morph_pos_idxs) > 0:
            mesh.morph_count = len(morph_pos_idxs)
            var any_mp = False
            var any_mn = False
            for mk in range(mesh.morph_count):
                if morph_pos_idxs[mk] >= 0:
                    any_mp = True
                if morph_nrm_idxs[mk] >= 0:
                    any_mn = True
            if any_mp:
                mesh.morph_positions.reserve(mesh.morph_count * vc * 3)
                for mk in range(mesh.morph_count):
                    var ai = morph_pos_idxs[mk]
                    for v in range(vc):
                        if ai >= 0:
                            mesh.morph_positions.append(_read_attr_float(raw.attributes[ai], v, 0))
                            mesh.morph_positions.append(_read_attr_float(raw.attributes[ai], v, 1))
                            mesh.morph_positions.append(_read_attr_float(raw.attributes[ai], v, 2))
                        else:
                            mesh.morph_positions.append(Float32(0.0))
                            mesh.morph_positions.append(Float32(0.0))
                            mesh.morph_positions.append(Float32(0.0))
            if any_mn:
                mesh.morph_normals.reserve(mesh.morph_count * vc * 3)
                for mk in range(mesh.morph_count):
                    var ai = morph_nrm_idxs[mk]
                    for v in range(vc):
                        if ai >= 0:
                            mesh.morph_normals.append(_read_attr_float(raw.attributes[ai], v, 0))
                            mesh.morph_normals.append(_read_attr_float(raw.attributes[ai], v, 1))
                            mesh.morph_normals.append(_read_attr_float(raw.attributes[ai], v, 2))
                        else:
                            mesh.morph_normals.append(Float32(0.0))
                            mesh.morph_normals.append(Float32(0.0))
                            mesh.morph_normals.append(Float32(0.0))

        mesh.indices = raw.indices.copy()
    else:
        # Unroll split-seam corners cleanly into vertex-aligned NativeMesh
        var nc = len(raw.indices)
        var unroll_bytes = nc * 44
        if unroll_bytes < 0 or unroll_bytes > _DRACO_MAX_DECODE_BYTES - raw._mem_used:
            return (False, mesh^)
        mesh.positions.reserve(nc * 3)
        if nrm_idx >= 0:
            mesh.normals.reserve(nc * 3)
        mesh.texcoords.reserve(nc * 2)
        mesh.colors.reserve(nc * 4)
        if has_skin:
            mesh.joints.reserve(nc * 4)
            mesh.weights.reserve(nc * 4)
        if has_skin_extra:
            mesh.joints_extra.reserve(nc * 4)
            mesh.weights_extra.reserve(nc * 4)
        mesh.indices.reserve(nc)

        for c in range(nc):
            var base_v = raw.indices[c]
            var pv = pos_attr.corner_to_value[c] if len(pos_attr.corner_to_value) == nc else base_v
            mesh.positions.append(_read_attr_float(pos_attr, pv, 0))
            mesh.positions.append(_read_attr_float(pos_attr, pv, 1))
            mesh.positions.append(_read_attr_float(pos_attr, pv, 2))
            if nrm_idx >= 0:
                var nv_i = raw.attributes[nrm_idx].corner_to_value[c] if len(raw.attributes[nrm_idx].corner_to_value) == nc else base_v
                mesh.normals.append(_read_attr_float(raw.attributes[nrm_idx], nv_i, 0))
                mesh.normals.append(_read_attr_float(raw.attributes[nrm_idx], nv_i, 1))
                mesh.normals.append(_read_attr_float(raw.attributes[nrm_idx], nv_i, 2))
            if uv_idx >= 0:
                var uv_i = raw.attributes[uv_idx].corner_to_value[c] if len(raw.attributes[uv_idx].corner_to_value) == nc else base_v
                mesh.texcoords.append(_read_attr_float(raw.attributes[uv_idx], uv_i, 0))
                mesh.texcoords.append(_read_attr_float(raw.attributes[uv_idx], uv_i, 1))
            else:
                mesh.texcoords.append(Float32(0.0))
                mesh.texcoords.append(Float32(0.0))
            if col_idx >= 0:
                var col_i = raw.attributes[col_idx].corner_to_value[c] if len(raw.attributes[col_idx].corner_to_value) == nc else base_v
                mesh.colors.append(_read_attr_color_u8(raw.attributes[col_idx], col_i, 0))
                mesh.colors.append(_read_attr_color_u8(raw.attributes[col_idx], col_i, 1))
                mesh.colors.append(_read_attr_color_u8(raw.attributes[col_idx], col_i, 2))
                mesh.colors.append(
                    _read_attr_color_u8(raw.attributes[col_idx], col_i, 3)
                    if raw.attributes[col_idx].num_components > 3
                    else UInt8(255)
                )
            else:
                mesh.colors.append(UInt8(255))
                mesh.colors.append(UInt8(255))
                mesh.colors.append(UInt8(255))
                mesh.colors.append(UInt8(255))
            if has_skin:
                var jv_i = raw.attributes[jnt_idx].corner_to_value[c] if len(raw.attributes[jnt_idx].corner_to_value) == nc else base_v
                var wv_i = raw.attributes[wgt_idx].corner_to_value[c] if len(raw.attributes[wgt_idx].corner_to_value) == nc else base_v
                for c4 in range(4):
                    mesh.joints.append(_read_attr_u16(raw.attributes[jnt_idx], jv_i, c4))
                    mesh.weights.append(_read_attr_float(raw.attributes[wgt_idx], wv_i, c4))
            if has_skin_extra:
                var jv1_i = raw.attributes[jnt1_idx].corner_to_value[c] if len(raw.attributes[jnt1_idx].corner_to_value) == nc else base_v
                var wv1_i = raw.attributes[wgt1_idx].corner_to_value[c] if len(raw.attributes[wgt1_idx].corner_to_value) == nc else base_v
                for c4 in range(4):
                    mesh.joints_extra.append(_read_attr_u16(raw.attributes[jnt1_idx], jv1_i, c4))
                    mesh.weights_extra.append(_read_attr_float(raw.attributes[wgt1_idx], wv1_i, c4))
            mesh.indices.append(c)

        if len(morph_pos_idxs) > 0:
            mesh.morph_count = len(morph_pos_idxs)
            var any_mp = False
            var any_mn = False
            for mk in range(mesh.morph_count):
                if morph_pos_idxs[mk] >= 0:
                    any_mp = True
                if morph_nrm_idxs[mk] >= 0:
                    any_mn = True
            if any_mp:
                mesh.morph_positions.reserve(mesh.morph_count * nc * 3)
                for mk in range(mesh.morph_count):
                    var ai = morph_pos_idxs[mk]
                    for c in range(nc):
                        if ai >= 0:
                            var base_v = raw.indices[c]
                            var mv_i = raw.attributes[ai].corner_to_value[c] if len(raw.attributes[ai].corner_to_value) == nc else base_v
                            mesh.morph_positions.append(_read_attr_float(raw.attributes[ai], mv_i, 0))
                            mesh.morph_positions.append(_read_attr_float(raw.attributes[ai], mv_i, 1))
                            mesh.morph_positions.append(_read_attr_float(raw.attributes[ai], mv_i, 2))
                        else:
                            mesh.morph_positions.append(Float32(0.0))
                            mesh.morph_positions.append(Float32(0.0))
                            mesh.morph_positions.append(Float32(0.0))
            if any_mn:
                mesh.morph_normals.reserve(mesh.morph_count * nc * 3)
                for mk in range(mesh.morph_count):
                    var ai = morph_nrm_idxs[mk]
                    for c in range(nc):
                        if ai >= 0:
                            var base_v = raw.indices[c]
                            var mv_i = raw.attributes[ai].corner_to_value[c] if len(raw.attributes[ai].corner_to_value) == nc else base_v
                            mesh.morph_normals.append(_read_attr_float(raw.attributes[ai], mv_i, 0))
                            mesh.morph_normals.append(_read_attr_float(raw.attributes[ai], mv_i, 1))
                            mesh.morph_normals.append(_read_attr_float(raw.attributes[ai], mv_i, 2))
                        else:
                            mesh.morph_normals.append(Float32(0.0))
                            mesh.morph_normals.append(Float32(0.0))
                            mesh.morph_normals.append(Float32(0.0))

    if nrm_idx < 0 and len(mesh.indices) >= 3:
        _compute_flat_normals_draco(mesh)
    mesh.ensure_bounds()
    return (True, mesh^)


# ---------------------------------------------------------------------------
# Pure-Mojo Draco v2.2 Encoder (Sequential Connectivity + Delta/rANS Coding, #065)
# ---------------------------------------------------------------------------


@always_inline
def _zigzag_encode_i32(v: Int32) -> UInt32:
    var i64 = Int64(v)
    if i64 >= Int64(0):
        return UInt32(i64 << Int64(1))
    return UInt32(((-i64) << Int64(1)) - Int64(1))


@always_inline
def _draco_u32_bit_length(v: UInt32) -> Int:
    var x = v
    var bits = 0
    while x != UInt32(0):
        bits += 1
        x >>= UInt32(1)
    return bits


def _draco_write_u16_le(mut out: List[UInt8], v: Int):
    out.append(UInt8(v & 0xFF))
    out.append(UInt8((v >> 8) & 0xFF))


def _draco_write_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


def _draco_write_f32_le(mut out: List[UInt8], v: Float32):
    var clean = v if isfinite(v) else Float32(0.0)
    _draco_write_u32_le(out, bitcast[DType.uint32](clean))


def _draco_write_uleb128_u32(mut out: List[UInt8], value: Int):
    var v = UInt64(max(0, value))
    while True:
        var b = UInt8(v & UInt64(0x7F))
        v >>= UInt64(7)
        if v != UInt64(0):
            out.append(b | UInt8(0x80))
        else:
            out.append(b)
            break


def _draco_write_uleb128_u64(mut out: List[UInt8], value: UInt64):
    var v = value
    while True:
        var b = UInt8(v & UInt64(0x7F))
        v >>= UInt64(7)
        if v != UInt64(0):
            out.append(b | UInt8(0x80))
        else:
            out.append(b)
            break


def _draco_rans_encode_symbols(
    mut out: List[UInt8],
    ref syms: List[Int],
    num_symbols: Int,
    precision_bits: Int = 12,
):
    """Encodes `syms` in `0..num_symbols-1` using Draco spec-compliant 12-bit rANS symbol coding."""
    var precision = 1 << precision_bits
    var l_base = UInt64(precision) * UInt64(4)
    var counts = List[Int](length=num_symbols, fill=0)
    var total_n = len(syms)
    for i in range(total_n):
        var s = max(0, min(num_symbols - 1, syms[i]))
        counts[s] += 1

    # Normalize counts to exact sum `precision` with >= 1 for every active symbol
    var probs = List[Int](length=num_symbols, fill=0)
    var active = 0
    for s in range(num_symbols):
        if counts[s] > 0:
            active += 1
    if active == 0:
        probs[0] = precision
    else:
        var sum_p = 0
        var best_s = 0
        var best_c = -1
        for s in range(num_symbols):
            if counts[s] > 0:
                var p = Int((Int64(counts[s]) * Int64(precision)) // Int64(total_n))
                if p < 1:
                    p = 1
                probs[s] = p
                sum_p += p
                if counts[s] > best_c:
                    best_c = counts[s]
                    best_s = s
        if sum_p < precision:
            probs[best_s] += precision - sum_p
        elif sum_p > precision:
            var excess = sum_p - precision
            while excess > 0:
                var reduced = False
                for s in range(num_symbols):
                    if probs[s] > 1 and excess > 0:
                        var take = min(excess, probs[s] - 1)
                        probs[s] -= take
                        excess -= take
                        reduced = True
                if not reduced:
                    break

    var cum_probs = List[Int](length=num_symbols, fill=0)
    var acc_p = 0
    for s in range(num_symbols):
        cum_probs[s] = acc_p
        acc_p += probs[s]

    # Write rANS probability table (zero-run tok=3, 6-bit tok=0, 14-bit tok=1)
    var si = 0
    while si < num_symbols:
        if probs[si] == 0:
            var run = 0
            while si + run < num_symbols and probs[si + run] == 0 and run < 64:
                run += 1
            out.append(UInt8(((run - 1) << 2) | 3))
            si += run
        else:
            var p = probs[si]
            if p < 64:
                out.append(UInt8((p << 2) | 0))
            else:
                out.append(UInt8(((p & 0x3F) << 2) | 1))
                out.append(UInt8((p >> 6) & 0xFF))
            si += 1

    # Backward rANS coding loop (`state in [l_base, l_base * 256)`)
    var state = l_base
    var buf = List[UInt8](capacity=max(16, total_n))
    var renorm_scale = (l_base >> UInt64(precision_bits)) << UInt64(8)  # 4 * 256 = 1024
    var prec_u64 = UInt64(precision)
    var idx = total_n - 1
    while idx >= 0:
        var s = max(0, min(num_symbols - 1, syms[idx]))
        var p = UInt64(probs[s])
        var c = UInt64(cum_probs[s])
        var x_max = renorm_scale * p
        while state >= x_max:
            buf.append(UInt8(state & UInt64(0xFF)))
            state >>= UInt64(8)
        state = (state // p) * prec_u64 + (state % p) + c
        idx -= 1

    # Flush final state header `(raw_state = state - l_base)` matching `_RAnsSymbolDecoder.build`
    var raw_state = state - l_base
    var x = 0
    if raw_state >= UInt64(1 << 22):
        x = 3
    elif raw_state >= UInt64(1 << 14):
        x = 2
    elif raw_state >= UInt64(64):
        x = 1
    for j in range(x):
        buf.append(UInt8((raw_state >> UInt64(8 * j)) & UInt64(0xFF)))
    buf.append(UInt8((x << 6) | Int((raw_state >> UInt64(8 * x)) & UInt64(0x3F))))

    _draco_write_uleb128_u64(out, UInt64(len(buf)))
    for bi in range(len(buf)):
        out.append(buf[bi])


def _encode_symbols_tagged(
    mut out: List[UInt8],
    ref syms: List[UInt32],
    num_values: Int,
    num_components: Int,
):
    """Encodes `num_values * num_components` unsigned symbols via Draco `SYMBOL_CODING_TAGGED` (0)."""
    out.append(UInt8(0))  # SYMBOL_CODING_TAGGED
    var tags = List[Int](capacity=num_values)
    var max_bl = 0
    var total_bits = 0
    for i in range(num_values):
        var base = i * num_components
        var bl = 0
        for k in range(num_components):
            var b = _draco_u32_bit_length(syms[base + k])
            if b > bl:
                bl = b
        tags.append(bl)
        if bl > max_bl:
            max_bl = bl
        total_bits += bl * num_components

    var num_tag_syms = max(1, min(33, max_bl + 1))
    _draco_write_uleb128_u32(out, num_tag_syms)
    _draco_rans_encode_symbols(out, tags, num_tag_syms, precision_bits=12)

    var need_bytes = (total_bits + 7) >> 3
    var bit_buf = List[UInt8](length=need_bytes, fill=UInt8(0))
    var bit_pos = 0
    for i in range(num_values):
        var bl = tags[i]
        if bl == 0:
            continue
        var base = i * num_components
        for k in range(num_components):
            var v = syms[base + k]
            for b in range(bl):
                if ((v >> UInt32(b)) & UInt32(1)) != UInt32(0):
                    bit_buf[bit_pos >> 3] |= UInt8(1 << (bit_pos & 7))
                bit_pos += 1
    for bi in range(need_bytes):
        out.append(bit_buf[bi])


def _draco_rans_encode_bits(mut out: List[UInt8], ref bits: List[Int]):
    """Encodes a bit sequence using Draco's 8-bit rANS binary coder matching `_RAnsBitDecoder`."""
    var n = len(bits)
    var zeros = 0
    for i in range(n):
        if bits[i] == 0:
            zeros += 1
    var p0 = 128
    if n > 0:
        p0 = (zeros * 256) // n
        if p0 < 1:
            p0 = 1
        elif p0 > 255:
            p0 = 255
    var p0_u = UInt32(p0)
    var p1_u = UInt32(256 - p0)
    var state = UInt32(0x1000)
    var buf = List[UInt8](capacity=max(8, n // 4 + 4))
    var idx = n - 1
    while idx >= 0:
        var b = bits[idx]
        var p = p1_u if b != 0 else p0_u
        var x_max = UInt32(0x1000) * p
        while state >= x_max:
            buf.append(UInt8(state & UInt32(0xFF)))
            state >>= UInt32(8)
        var offset = UInt32(0) if b != 0 else p1_u
        state = (state // p) * UInt32(256) + (state % p) + offset
        idx -= 1

    var raw_state = state - UInt32(0x1000)
    var x = 0
    if raw_state >= UInt32(1 << 22):
        x = 3
    elif raw_state >= UInt32(1 << 14):
        x = 2
    elif raw_state >= UInt32(64):
        x = 1
    for j in range(x):
        buf.append(UInt8((raw_state >> UInt32(8 * j)) & UInt32(0xFF)))
    buf.append(UInt8((x << 6) | Int((raw_state >> UInt32(8 * x)) & UInt32(0x3F))))

    out.append(UInt8(p0))
    _draco_write_uleb128_u64(out, UInt64(len(buf)))
    for bi in range(len(buf)):
        out.append(buf[bi])


struct _EbEncodeResult(Copyable, Movable):
    var ok: Bool
    var conn_bytes: List[UInt8]
    var dec_ct: _CornerTable
    var has_seams: Bool
    var pos_num_entries: Int
    var pos_trav_orig_verts: List[Int]
    var pos_v_to_trav: List[Int]
    var pos_first_corners: List[Int]
    var pos_c2v: List[Int]
    var seam_mask: List[UInt8]
    var attr_num_entries: Int
    var attr_trav_orig_verts: List[Int]
    var attr_v_to_trav: List[Int]
    var attr_first_corners: List[Int]
    var attr_c2v: List[Int]
    var dec_to_orig_verts: List[Int]

    def __init__(out self):
        self.ok = False
        self.conn_bytes = List[UInt8]()
        self.dec_ct = _CornerTable(0)
        self.has_seams = False
        self.pos_num_entries = 0
        self.pos_trav_orig_verts = List[Int]()
        self.pos_v_to_trav = List[Int]()
        self.pos_first_corners = List[Int]()
        self.pos_c2v = List[Int]()
        self.seam_mask = List[UInt8]()
        self.attr_num_entries = 0
        self.attr_trav_orig_verts = List[Int]()
        self.attr_v_to_trav = List[Int]()
        self.attr_first_corners = List[Int]()
        self.attr_c2v = List[Int]()
        self.dec_to_orig_verts = List[Int]()


@always_inline
def _draco_pos_weld_key(x: Float32, y: Float32, z: Float32) -> String:
    var cx = Float32(0.0) if (not isfinite(x) or x == Float32(0.0)) else x
    var cy = Float32(0.0) if (not isfinite(y) or y == Float32(0.0)) else y
    var cz = Float32(0.0) if (not isfinite(z) or z == Float32(0.0)) else z
    return (
        String(bitcast[DType.uint32](cx))
        + ":"
        + String(bitcast[DType.uint32](cy))
        + ":"
        + String(bitcast[DType.uint32](cz))
    )


def _encode_eb_core(
    ref orig_c2v: List[Int],
    ref conn_c2v: List[Int],
    conn_vc: Int,
    num_faces: Int,
    want_seams: Bool,
) -> _EbEncodeResult:
    """Encodes a manifold CornerTable into Standard Edgebreaker connectivity, optionally emitting
    an `n_ad = 1` attribute-seam corner table when `want_seams=True` (`#065`)."""
    var res = _EbEncodeResult()
    var nc = num_faces * 3
    if conn_vc <= 0 or num_faces <= 0 or len(orig_c2v) != nc or len(conn_c2v) != nc:
        return res^

    # 1. Build input manifold CornerTable from half-edges
    var in_ct = _CornerTable(num_faces)
    var edge_map = Dict[UInt64, Int]()
    for c in range(nc):
        var u = conn_c2v[_c_next(c)]
        var v = conn_c2v[_c_prev(c)]
        if u == v or u < 0 or u >= conn_vc or v < 0 or v >= conn_vc:
            return res^
        var key = (UInt64(u) << UInt64(32)) | UInt64(v)
        if edge_map.get(key):
            return res^  # non-manifold duplicate directed half-edge
        edge_map[key] = c
        var rev_key = (UInt64(v) << UInt64(32)) | UInt64(u)
        var rev_hit = edge_map.get(rev_key)
        if rev_hit:
            var op = rev_hit.value()
            if not in_ct.set_opp(c, op):
                return res^

    if not in_ct.assign_vertices() or in_ct.num_vertices != conn_vc:
        return res^

    var is_boundary_vert = List[UInt8](length=conn_vc, fill=UInt8(0))
    for c in range(nc):
        if in_ct.opp[c] < 0:
            is_boundary_vert[conn_c2v[_c_next(c)]] = UInt8(1)
            is_boundary_vert[conn_c2v[_c_prev(c)]] = UInt8(1)

    # 2. Traverse every connected component in Standard Edgebreaker encoder order
    var visited_face = List[UInt8](length=num_faces, fill=UInt8(0))
    var visited_vert = List[UInt8](length=conn_vc, fill=UInt8(0))
    var enc_syms = List[Int](capacity=num_faces)
    var enc_corners = List[Int](capacity=num_faces)
    var sym_of_face = List[Int](length=num_faces, fill=-1)
    var split_src_enc = List[Int]()
    var split_sp_enc = List[Int]()
    var split_edge_enc = List[Int]()
    var sf_bits_enc = List[Int]()
    var sf_start_corners_enc = List[Int]()

    var comp_seen = List[UInt8](length=num_faces, fill=UInt8(0))
    for seed_f in range(num_faces):
        if visited_face[seed_f] != 0:
            continue
        var comp_q = List[Int]()
        comp_q.append(seed_f)
        comp_seen[seed_f] = UInt8(1)
        var boundary_c = -1
        var qh = 0
        while qh < len(comp_q):
            var cf = comp_q[qh]
            qh += 1
            for k3 in range(3):
                var cc = 3 * cf + k3
                var op = in_ct.opp[cc]
                if op < 0:
                    if boundary_c < 0:
                        boundary_c = cc
                else:
                    var nf = op // 3
                    if comp_seen[nf] == 0:
                        comp_seen[nf] = UInt8(1)
                        comp_q.append(nf)

        var cur_c: Int
        if boundary_c >= 0:
            sf_bits_enc.append(0)
            sf_start_corners_enc.append(-1)
            visited_vert[conn_c2v[_c_next(boundary_c)]] = UInt8(1)
            visited_vert[conn_c2v[_c_prev(boundary_c)]] = UInt8(1)
            cur_c = boundary_c
        else:
            var c_start = 3 * seed_f
            visited_face[seed_f] = UInt8(1)
            visited_vert[conn_c2v[c_start]] = UInt8(1)
            visited_vert[conn_c2v[c_start + 1]] = UInt8(1)
            visited_vert[conn_c2v[c_start + 2]] = UInt8(1)
            sf_bits_enc.append(1)
            sf_start_corners_enc.append(c_start)
            cur_c = in_ct.opp[c_start]

        var s_stack_c = List[Int]()
        var s_stack_k = List[Int]()
        var cur_split_k = -1
        while cur_c >= 0:
            var f = cur_c // 3
            if visited_face[f] != 0:
                if cur_split_k < 0:
                    return res^
                var src_k = sym_of_face[f]
                if src_k < 0:
                    return res^
                var c_hit = enc_corners[src_k]
                var eb: Int
                if cur_c == _c_prev(c_hit):
                    eb = 0
                elif cur_c == _c_next(c_hit):
                    eb = 1
                else:
                    return res^
                split_src_enc.append(src_k)
                split_sp_enc.append(cur_split_k)
                split_edge_enc.append(eb)
                if len(s_stack_c) > 0:
                    cur_c = s_stack_c.pop()
                    cur_split_k = s_stack_k.pop()
                else:
                    cur_c = -1
                continue

            visited_face[f] = UInt8(1)
            var tip_v = conn_c2v[cur_c]
            var left_c = in_ct.opp[_c_next(cur_c)]
            var right_c = in_ct.opp[_c_prev(cur_c)]
            var left_unv = left_c >= 0 and visited_face[left_c // 3] == 0
            var right_unv = right_c >= 0 and visited_face[right_c // 3] == 0
            var k = len(enc_syms)
            sym_of_face[f] = k
            enc_corners.append(cur_c)

            if not left_unv and not right_unv:
                visited_vert[tip_v] = UInt8(1)
                enc_syms.append(_EB_TOPOLOGY_E)
                if len(s_stack_c) > 0:
                    cur_c = s_stack_c.pop()
                    cur_split_k = s_stack_k.pop()
                else:
                    cur_c = -1
            elif not left_unv and right_unv:
                visited_vert[tip_v] = UInt8(1)
                enc_syms.append(_EB_TOPOLOGY_R)
                cur_c = right_c
                cur_split_k = -1
            elif left_unv and not right_unv:
                visited_vert[tip_v] = UInt8(1)
                enc_syms.append(_EB_TOPOLOGY_L)
                cur_c = left_c
                cur_split_k = -1
            else:
                if visited_vert[tip_v] == 0 and is_boundary_vert[tip_v] == 0:
                    visited_vert[tip_v] = UInt8(1)
                    enc_syms.append(_EB_TOPOLOGY_C)
                    cur_c = left_c
                    cur_split_k = -1
                else:
                    visited_vert[tip_v] = UInt8(1)
                    enc_syms.append(_EB_TOPOLOGY_S)
                    s_stack_c.append(right_c)
                    s_stack_k.append(k)
                    cur_c = left_c
                    cur_split_k = -1

    var n_sym = len(enc_syms)
    if n_sym <= 0 or n_sym > num_faces or num_faces > 2 * n_sym:
        return res^

    # 3. Sort topology split events by ascending `split_src_enc` and check uniqueness
    var n_top = len(split_src_enc)
    for i in range(n_top):
        for j in range(i + 1, n_top):
            if split_src_enc[j] < split_src_enc[i]:
                var ts = split_src_enc[i]; split_src_enc[i] = split_src_enc[j]; split_src_enc[j] = ts
                var tp = split_sp_enc[i]; split_sp_enc[i] = split_sp_enc[j]; split_sp_enc[j] = tp
                var te = split_edge_enc[i]; split_edge_enc[i] = split_edge_enc[j]; split_edge_enc[j] = te
    for i in range(n_top):
        if split_src_enc[i] < split_sp_enc[i]:
            return res^
        if i > 0 and split_src_enc[i] == split_src_enc[i - 1]:
            return res^

    # Reverse symbols into exact decoder order
    var dec_syms = List[Int](capacity=n_sym)
    var dec_orig_corners = List[Int](capacity=n_sym)
    var n_split = 0
    var idx_r = n_sym - 1
    while idx_r >= 0:
        var s = enc_syms[idx_r]
        if s == _EB_TOPOLOGY_S:
            n_split += 1
        dec_syms.append(s)
        dec_orig_corners.append(enc_corners[idx_r])
        idx_r -= 1

    var sf_bits_dec = sf_bits_enc.copy()
    var sf_corners_dec = sf_start_corners_enc.copy()

    # 4. Self-verify by executing the exact decoder CornerTable reconstruction
    var split_src_dec_at = List[Int](length=n_sym, fill=-1)
    for k in range(n_top):
        var dec_src = n_sym - 1 - split_src_enc[k]
        if dec_src < 0 or dec_src >= n_sym:
            return res^
        split_src_dec_at[dec_src] = k

    var dec_ct = _CornerTable(num_faces)
    var active_stack = List[Int]()
    var split_corner_for_step = List[Int](length=n_sym, fill=-1)
    var dec_corner_to_orig_c = List[Int](length=nc, fill=-1)
    var next_face = 0

    for i in range(n_sym):
        if next_face >= num_faces:
            return res^
        var sym = dec_syms[i]
        var f = next_face
        next_face += 1
        var c0 = 3 * f
        var c1 = c0 + 1
        var c2 = c0 + 2
        var oc = dec_orig_corners[i]
        dec_corner_to_orig_c[c0] = oc
        dec_corner_to_orig_c[c1] = _c_next(oc)
        dec_corner_to_orig_c[c2] = _c_prev(oc)

        if sym == _EB_TOPOLOGY_E:
            active_stack.append(c0)
        elif sym == _EB_TOPOLOGY_R:
            if len(active_stack) == 0:
                return res^
            var ca = active_stack.pop()
            if not dec_ct.set_opp(ca, c2):
                return res^
            active_stack.append(c0)
        elif sym == _EB_TOPOLOGY_L:
            if len(active_stack) == 0:
                return res^
            var ca = active_stack.pop()
            if not dec_ct.set_opp(ca, c1):
                return res^
            active_stack.append(c0)
        elif sym == _EB_TOPOLOGY_C:
            if len(active_stack) == 0:
                return res^
            var ca = active_stack.pop()
            var cb = dec_ct.b_right(ca)
            if cb < 0 or not dec_ct.set_opp(ca, c1) or not dec_ct.set_opp(cb, c2):
                return res^
            active_stack.append(c0)
        elif sym == _EB_TOPOLOGY_S:
            if len(active_stack) == 0:
                return res^
            var ca = active_stack.pop()
            var cb = split_corner_for_step[i]
            if cb < 0:
                if len(active_stack) == 0:
                    return res^
                cb = active_stack.pop()
            if not dec_ct.set_opp(ca, c1) or not dec_ct.set_opp(cb, c2):
                return res^
            active_stack.append(c0)

        var sk = split_src_dec_at[i]
        if sk >= 0:
            var dec_sp = n_sym - 1 - split_sp_enc[sk]
            if dec_sp < 0 or dec_sp >= n_sym:
                return res^
            split_corner_for_step[dec_sp] = _c_prev(c0) if split_edge_enc[sk] == 0 else _c_next(c0)

    if len(active_stack) != len(sf_bits_dec):
        return res^
    var sf_cursor = 0
    while len(active_stack) > 0:
        var ca = active_stack.pop()
        var is_int = sf_bits_dec[sf_cursor]
        var oc_sf = sf_corners_dec[sf_cursor]
        sf_cursor += 1
        if is_int == 1:
            if next_face >= num_faces or oc_sf < 0:
                return res^
            var cl = dec_ct.b_left(ca)
            var cr = dec_ct.b_right(ca)
            var f = next_face
            next_face += 1
            var c0 = 3 * f
            var c1 = c0 + 1
            var c2 = c0 + 2
            dec_corner_to_orig_c[c0] = oc_sf
            dec_corner_to_orig_c[c1] = _c_next(oc_sf)
            dec_corner_to_orig_c[c2] = _c_prev(oc_sf)
            if cl < 0 or cr < 0 or not dec_ct.set_opp(ca, c0) or not dec_ct.set_opp(cl, c2) or not dec_ct.set_opp(cr, c1):
                return res^

    if next_face != num_faces:
        return res^
    if not dec_ct.assign_vertices() or dec_ct.num_vertices != conn_vc:
        return res^

    # Verify exact 1-to-1 decoded vertex -> connectivity vertex mapping and pick representative original vertex
    var dec_v_to_conn_v = List[Int](length=conn_vc, fill=-1)
    var dec_v_to_rep_orig = List[Int](length=conn_vc, fill=-1)
    for dc in range(nc):
        var dv = dec_ct.corner_to_v[dc]
        var oc = dec_corner_to_orig_c[dc]
        if dv < 0 or dv >= conn_vc or oc < 0 or oc >= nc:
            return res^
        var cv = conn_c2v[oc]
        if dec_v_to_conn_v[dv] < 0:
            dec_v_to_conn_v[dv] = cv
            dec_v_to_rep_orig[dv] = orig_c2v[oc]
        elif dec_v_to_conn_v[dv] != cv:
            return res^
    for dv in range(conn_vc):
        if dec_v_to_conn_v[dv] < 0 or dec_v_to_rep_orig[dv] < 0:
            return res^

    # Optional attribute seam mask (`n_ad = 1`) for welded position meshes with UV/normal seams
    var seam_bits = List[Int]()
    var seam_mask = List[UInt8]()
    var any_seam = False
    var attr_c2v = List[Int]()
    var attr_num_entries = conn_vc
    var attr_v_to_orig = List[Int]()
    if want_seams:
        seam_mask = List[UInt8](length=nc, fill=UInt8(0))
        for dc in range(nc):
            var op = dec_ct.opp[dc]
            if op > dc:
                var is_s = (
                    orig_c2v[dec_corner_to_orig_c[_c_next(dc)]]
                    != orig_c2v[dec_corner_to_orig_c[_c_prev(op)]]
                    or orig_c2v[dec_corner_to_orig_c[_c_prev(dc)]]
                    != orig_c2v[dec_corner_to_orig_c[_c_next(op)]]
                )
                if is_s:
                    seam_bits.append(1)
                    seam_mask[dc] = UInt8(1)
                    seam_mask[op] = UInt8(1)
                    any_seam = True
                else:
                    seam_bits.append(0)
        if any_seam:
            attr_num_entries = _build_attr_corner_map(dec_ct, seam_mask, attr_c2v)
            if attr_num_entries <= 0:
                return res^
            attr_v_to_orig = List[Int](length=attr_num_entries, fill=-1)
            for dc in range(nc):
                var av = attr_c2v[dc]
                var ov = orig_c2v[dec_corner_to_orig_c[dc]]
                if av < 0 or av >= attr_num_entries:
                    return res^
                if attr_v_to_orig[av] < 0:
                    attr_v_to_orig[av] = ov
                elif attr_v_to_orig[av] != ov:
                    return res^
            for av in range(attr_num_entries):
                if attr_v_to_orig[av] < 0:
                    return res^

    # Compute exact DEPTH_FIRST traversal on main position CornerTable
    var empty_seams = List[List[UInt8]]()
    var pos_trav_order = List[Int]()
    var pos_v_to_trav = List[Int]()
    var pos_first_corners = List[Int]()
    var pos_face_order = List[Int]()
    var dec_c2v_copy = dec_ct.corner_to_v.copy()
    _traverse_depth_first(
        dec_ct,
        dec_c2v_copy,
        empty_seams,
        0,
        False,
        conn_vc,
        pos_trav_order,
        pos_v_to_trav,
        pos_first_corners,
        pos_face_order,
    )
    if len(pos_trav_order) != conn_vc:
        return res^
    var pos_trav_orig = List[Int](capacity=conn_vc)
    for ti in range(conn_vc):
        pos_trav_orig.append(dec_v_to_rep_orig[pos_trav_order[ti]])

    # Compute exact DEPTH_FIRST traversal on seam attribute CornerTable (when `any_seam`)
    var attr_trav_orig = List[Int]()
    var attr_v_to_trav = List[Int]()
    var attr_first_corners = List[Int]()
    if any_seam:
        var s_list = List[List[UInt8]](capacity=1)
        s_list.append(seam_mask.copy())
        var a_trav_order = List[Int]()
        var a_face_order = List[Int]()
        _traverse_depth_first(
            dec_ct,
            attr_c2v,
            s_list,
            0,
            True,
            attr_num_entries,
            a_trav_order,
            attr_v_to_trav,
            attr_first_corners,
            a_face_order,
        )
        if len(a_trav_order) != attr_num_entries:
            return res^
        attr_trav_orig.reserve(attr_num_entries)
        for ti in range(attr_num_entries):
            attr_trav_orig.append(attr_v_to_orig[a_trav_order[ti]])
    else:
        attr_num_entries = conn_vc
        attr_trav_orig = pos_trav_orig.copy()
        attr_v_to_trav = pos_v_to_trav.copy()
        attr_first_corners = pos_first_corners.copy()
        attr_c2v = dec_c2v_copy.copy()

    # Compute exact decoded output vertex -> original NativeMesh vertex mapping for GLB morph remapping
    var dec_to_orig = List[Int]()
    if any_seam:
        dec_to_orig.reserve(nc)
        for dc in range(nc):
            dec_to_orig.append(orig_c2v[dec_corner_to_orig_c[dc]])
    else:
        dec_to_orig = dec_v_to_rep_orig.copy()

    # 5. Serialize Draco Standard Edgebreaker connectivity payload
    var out_conn = List[UInt8]()
    out_conn.append(UInt8(0))  # eb_trav_type = Standard (0)
    _draco_write_uleb128_u32(out_conn, conn_vc)
    _draco_write_uleb128_u32(out_conn, num_faces)
    out_conn.append(UInt8(1 if any_seam else 0))  # n_ad
    _draco_write_uleb128_u32(out_conn, n_sym)
    _draco_write_uleb128_u32(out_conn, n_split)

    # Topology split events
    _draco_write_uleb128_u32(out_conn, n_top)
    var prev_src = 0
    for k in range(n_top):
        _draco_write_uleb128_u32(out_conn, split_src_enc[k] - prev_src)
        _draco_write_uleb128_u32(out_conn, split_src_enc[k] - split_sp_enc[k])
        prev_src = split_src_enc[k]
    if n_top > 0:
        var need_sb = (n_top + 7) >> 3
        var sb_buf = List[UInt8](length=need_sb, fill=UInt8(0))
        for k in range(n_top):
            if split_edge_enc[k] != 0:
                sb_buf[k >> 3] |= UInt8(1 << (k & 7))
        for bi in range(need_sb):
            out_conn.append(sb_buf[bi])

    # Edgebreaker symbol bitstream (C=0 [1b], S=100 [3b], L=110 [3b], R=101 [3b], E=111 [3b])
    var eb_bits = List[Int](capacity=n_sym * 3)
    for i in range(n_sym):
        var s = dec_syms[i]
        if s == _EB_TOPOLOGY_C:
            eb_bits.append(0)
        elif s == _EB_TOPOLOGY_S:
            eb_bits.append(1); eb_bits.append(0); eb_bits.append(0)
        elif s == _EB_TOPOLOGY_L:
            eb_bits.append(1); eb_bits.append(1); eb_bits.append(0)
        elif s == _EB_TOPOLOGY_R:
            eb_bits.append(1); eb_bits.append(0); eb_bits.append(1)
        else:
            eb_bits.append(1); eb_bits.append(1); eb_bits.append(1)
    var eb_sz = max(1, (len(eb_bits) + 7) >> 3)
    var eb_buf = List[UInt8](length=eb_sz, fill=UInt8(0))
    for bi in range(len(eb_bits)):
        if eb_bits[bi] != 0:
            eb_buf[bi >> 3] |= UInt8(1 << (bi & 7))
    _draco_write_uleb128_u32(out_conn, eb_sz)
    for bi in range(eb_sz):
        out_conn.append(eb_buf[bi])

    # Start-face rANS bit stream
    _draco_rans_encode_bits(out_conn, sf_bits_dec)

    # Attribute seam rANS bit stream (`n_ad = 1`)
    if any_seam:
        _draco_rans_encode_bits(out_conn, seam_bits)

    res.ok = True
    res.conn_bytes = out_conn^
    res.dec_ct = dec_ct^
    res.has_seams = any_seam
    res.pos_num_entries = conn_vc
    res.pos_trav_orig_verts = pos_trav_orig^
    res.pos_v_to_trav = pos_v_to_trav^
    res.pos_first_corners = pos_first_corners^
    res.pos_c2v = dec_c2v_copy^
    res.seam_mask = seam_mask^
    res.attr_num_entries = attr_num_entries
    res.attr_trav_orig_verts = attr_trav_orig^
    res.attr_v_to_trav = attr_v_to_trav^
    res.attr_first_corners = attr_first_corners^
    res.attr_c2v = attr_c2v^
    res.dec_to_orig_verts = dec_to_orig^
    return res^


def _encode_edgebreaker_connectivity_ex(
    mesh: NativeMesh,
    vc: Int,
    num_faces: Int,
    has_idx: Bool,
    allow_seams: Bool,
) -> _EbEncodeResult:
    """Encodes manifold connectivity with Standard Edgebreaker, welding identical 3D positions
    into an `n_ad = 1` seam-aware attribute corner table when UV/normal seams exist (`#065`)."""
    var empty = _EbEncodeResult()
    if vc <= 0 or num_faces <= 0:
        return empty^
    var nc = num_faces * 3
    var orig_c2v = List[Int](capacity=nc)
    for i in range(nc):
        var vi = mesh.indices[i] if has_idx else i
        if vi < 0 or vi >= vc:
            return empty^
        orig_c2v.append(vi)

    if allow_seams and len(mesh.positions) >= vc * 3:
        var pos_map = Dict[String, Int]()
        var orig_to_pos = List[Int](length=vc, fill=-1)
        var pos_vc = 0
        var ref_orig_seen = List[UInt8](length=vc, fill=UInt8(0))
        var ref_vc = 0
        for c in range(nc):
            var v = orig_c2v[c]
            if ref_orig_seen[v] == 0:
                ref_orig_seen[v] = UInt8(1)
                ref_vc += 1
            if orig_to_pos[v] >= 0:
                continue
            var key = _draco_pos_weld_key(
                mesh.positions[v * 3], mesh.positions[v * 3 + 1], mesh.positions[v * 3 + 2]
            )
            var hit = pos_map.get(key)
            if hit:
                orig_to_pos[v] = hit.value()
            else:
                pos_map[key] = pos_vc
                orig_to_pos[v] = pos_vc
                pos_vc += 1
        if pos_vc > 0 and pos_vc < ref_vc:
            var welded_c2v = List[Int](capacity=nc)
            for c in range(nc):
                welded_c2v.append(orig_to_pos[orig_c2v[c]])
            var seam_res = _encode_eb_core(orig_c2v, welded_c2v, pos_vc, num_faces, want_seams=True)
            if seam_res.ok:
                return seam_res^

    # Compact to referenced original vertices so unused vertices never block Edgebreaker
    var orig_to_ref = List[Int](length=vc, fill=-1)
    var ref_cnt = 0
    var compact_c2v = List[Int](capacity=nc)
    for c in range(nc):
        var v = orig_c2v[c]
        if orig_to_ref[v] < 0:
            orig_to_ref[v] = ref_cnt
            ref_cnt += 1
        compact_c2v.append(orig_to_ref[v])
    return _encode_eb_core(orig_c2v, compact_c2v, ref_cnt, num_faces, want_seams=False)


def _encode_quantized_float_attr_phase1(
    mut out: List[UInt8],
    ref values: List[Float32],
    num_entries: Int,
    comp: Int,
    quant_bits: Int,
    mut out_mins: List[Float32],
    mut out_range: Float32,
    ref vert_order: List[Int],
    value_offset: Int = 0,
    use_parallelogram: Bool = False,
    ct: _CornerTable = _CornerTable(0),
    attr_c2v: List[Int] = List[Int](),
    seam_mask: List[UInt8] = List[UInt8](),
    use_seam: Bool = False,
    v_to_trav: List[Int] = List[Int](),
    trav_first_corner: List[Int] = List[Int](),
):
    """Quantizes float attribute into `[0, (1 << quant_bits) - 1]` in `vert_order`, applies
    `_PRED_PARALLELOGRAM` (`1`, bit-exact with decoder) when `use_parallelogram=True` or
    `_PRED_DIFFERENCE` (`0`) otherwise, and emits Phase 1 bytes (`#065`)."""
    var bits = max(1, min(24, quant_bits))
    var max_q = (1 << bits) - 1
    out_mins = List[Float32](length=comp, fill=Float32(0.0))
    var maxs = List[Float32](length=comp, fill=Float32(0.0))
    var use_ord = len(vert_order) == num_entries
    var v0_idx = vert_order[0] if use_ord else 0
    for k in range(comp):
        var idx0 = value_offset + v0_idx * comp + k
        var v0 = values[idx0] if idx0 < len(values) and isfinite(values[idx0]) else Float32(0.0)
        out_mins[k] = v0
        maxs[k] = v0
    for ti in range(num_entries):
        var vi = vert_order[ti] if use_ord else ti
        var base = value_offset + vi * comp
        for k in range(comp):
            var v = values[base + k] if base + k < len(values) and isfinite(values[base + k]) else Float32(0.0)
            if v < out_mins[k]:
                out_mins[k] = v
            if v > maxs[k]:
                maxs[k] = v
    var span = Float32(0.0)
    for k in range(comp):
        var d = maxs[k] - out_mins[k]
        if d > span:
            span = d
    if not isfinite(span) or span < Float32(1.0e-7):
        span = Float32(1.0)
    out_range = span
    var inv_delta = Float64(max_q) / Float64(span)

    var q_trav = List[Int64](capacity=num_entries * comp)
    for ti in range(num_entries):
        var vi = vert_order[ti] if use_ord else ti
        var base = value_offset + vi * comp
        for k in range(comp):
            var v = values[base + k] if base + k < len(values) and isfinite(values[base + k]) else Float32(0.0)
            var qf = (Float64(v) - Float64(out_mins[k])) * inv_delta
            var qi = Int(floor(qf + 0.5))
            if qi < 0:
                qi = 0
            elif qi > max_q:
                qi = max_q
            q_trav.append(Int64(qi))

    var can_para = (
        use_parallelogram
        and ct.num_corners > 0
        and len(attr_c2v) == ct.num_corners
        and len(trav_first_corner) == num_entries
        and len(v_to_trav) == num_entries
        and (not use_seam or len(seam_mask) == ct.num_corners)
    )
    var n_attr_c = len(attr_c2v)
    var syms = List[UInt32](capacity=num_entries * comp)
    var pred_vals = List[Int64](length=comp, fill=Int64(0))
    for ti in range(num_entries):
        for k in range(comp):
            pred_vals[k] = Int64(0)
        var predicted = False
        if can_para:
            var cc = trav_first_corner[ti]
            if cc >= 0 and cc < ct.num_corners:
                var oc = ct.opp[cc]
                if oc >= 0 and oc < n_attr_c and (not use_seam or seam_mask[cc] == 0):
                    var vn = v_to_trav[attr_c2v[_c_next(cc)]]
                    var vp = v_to_trav[attr_c2v[_c_prev(cc)]]
                    var vo = v_to_trav[attr_c2v[oc]]
                    if vn >= 0 and vp >= 0 and vo >= 0 and vn < ti and vp < ti and vo < ti:
                        for k in range(comp):
                            pred_vals[k] = (
                                q_trav[vn * comp + k]
                                + q_trav[vp * comp + k]
                                - q_trav[vo * comp + k]
                            )
                        predicted = True
        if not predicted and ti > 0:
            for k in range(comp):
                pred_vals[k] = q_trav[(ti - 1) * comp + k]
        for k in range(comp):
            var corr = Int32(q_trav[ti * comp + k] - pred_vals[k])
            syms.append(_zigzag_encode_i32(corr))

    out.append(UInt8(_PRED_PARALLELOGRAM if can_para else _PRED_DIFFERENCE))
    out.append(UInt8(_TRANS_NONE))
    out.append(UInt8(1))  # compressed = 1
    _encode_symbols_tagged(out, syms, num_entries, comp)


def _canon_oct_encode_step(
    pu: Int, pv: Int, target_os: Int, target_ot: Int, max_v: Int, center_v: Int
) -> Tuple[Int, Int, Int, Int]:
    """Forward transform inverse of `_canon_oct_decode_step` (`#065`).
    Returns `(raw_s, raw_t, dec_os, dec_ot)` with `raw_s, raw_t in [0, max_v - 1]`."""
    var ouv = _oct_to_canon_uv(target_os, target_ot, center_v)
    var ou = ouv[0]
    var ov = ouv[1]
    var inv = (abs(pu) + abs(pv)) >= center_v
    var pu_i = pu
    var pv_i = pv
    var ou_i = ou
    var ov_i = ov
    if inv:
        var ip = _invert_diamond(pu, pv, center_v)
        pu_i = ip[0]
        pv_i = ip[1]
        var io = _invert_diamond(ou, ov, center_v)
        ou_i = io[0]
        ov_i = io[1]
    var rc = _get_oct_rot_count(pu_i, pv_i)
    var rpt = _rot_ccw(pu_i, pv_i, rc)
    var rpu = rpt[0]
    var rpv = rpt[1]
    var rot_o = _rot_ccw(ou_i, ov_i, rc)
    var rou = rot_o[0]
    var rov = rot_o[1]
    var cs: Int
    var ct_s: Int
    if rpu == 0 and rpv == 0:
        cs = _mod_max_signed(rou - rpu, max_v, center_v)
        ct_s = _mod_max_signed(rov - rpv, max_v, center_v)
    else:
        cs = _mod_max_signed(rpu - rou, max_v, center_v)
        ct_s = _mod_max_signed(rpv - rov, max_v, center_v)
    var dec = _canon_oct_decode_step(pu, pv, cs, ct_s, max_v, center_v)
    var raw_s = cs if cs >= 0 else cs + max_v
    var raw_t = ct_s if ct_s >= 0 else ct_s + max_v
    return (raw_s, raw_t, dec[0], dec[1])


def _encode_octa_normals_phase1(
    mut out: List[UInt8],
    ref normals: List[Float32],
    num_entries: Int,
    quant_bits: Int,
    ref vert_order: List[Int],
):
    """Encodes unit normals using `_SEQ_ENC_NORMALS` + `_PRED_DIFFERENCE` +
    `_TRANS_OCTAHEDRON_CANONICALIZED` (`3`) matching `_decode_predicted_portable` bit-for-bit (`#065`)."""
    var bits = max(2, min(20, quant_bits))
    var center_v = (1 << (bits - 1)) - 1
    var max_v = (1 << bits) - 1
    var use_ord = len(vert_order) == num_entries
    var syms = List[UInt32](capacity=num_entries * 2)
    var prev_os = 0
    var prev_ot = 0

    for ti in range(num_entries):
        var vi = vert_order[ti] if use_ord else ti
        var base = vi * 3
        var nx = Float64(normals[base]) if base + 2 < len(normals) and isfinite(normals[base]) else 0.0
        var ny = Float64(normals[base + 1]) if base + 2 < len(normals) and isfinite(normals[base + 1]) else 1.0
        var nz = Float64(normals[base + 2]) if base + 2 < len(normals) and isfinite(normals[base + 2]) else 0.0
        var oct_pt = _float_vec_to_oct_coords(nx, ny, nz, center_v)
        if ti == 0:
            var uv0 = _oct_to_canon_uv(oct_pt[0], oct_pt[1], center_v)
            var cs0 = _mod_max_signed(uv0[0], max_v, center_v)
            var ct0 = _mod_max_signed(uv0[1], max_v, center_v)
            var raw_s = cs0 if cs0 >= 0 else cs0 + max_v
            var raw_t = ct0 if ct0 >= 0 else ct0 + max_v
            syms.append(UInt32(raw_s))
            syms.append(UInt32(raw_t))
            var dec0 = _canon_uv_to_oct(
                _mod_max_signed(raw_s, max_v, center_v),
                _mod_max_signed(raw_t, max_v, center_v),
                center_v,
            )
            prev_os = dec0[0]
            prev_ot = dec0[1]
        else:
            var puv = _oct_to_canon_uv(prev_os, prev_ot, center_v)
            var enc = _canon_oct_encode_step(
                puv[0], puv[1], oct_pt[0], oct_pt[1], max_v, center_v
            )
            syms.append(UInt32(enc[0]))
            syms.append(UInt32(enc[1]))
            prev_os = enc[2]
            prev_ot = enc[3]

    out.append(UInt8(_PRED_DIFFERENCE))
    out.append(UInt8(_TRANS_OCTAHEDRON_CANONICALIZED))
    out.append(UInt8(1))  # compressed = 1
    _encode_symbols_tagged(out, syms, num_entries, 2)
    _draco_write_u32_le(out, UInt32(max_v))
    _draco_write_u32_le(out, UInt32(center_v))


def encode_draco_mesh_with_remap(
    mesh: NativeMesh,
    pos_bits: Int = 14,
    norm_bits: Int = 10,
    uv_bits: Int = 12,
    use_edgebreaker: Bool = True,
    weight_bits: Int = 12,
    allow_seams: Bool = True,
) -> Tuple[List[UInt8], List[Int]]:
    """Pure-Mojo Draco v2.2 encoder emitting a spec-compliant DRC bitstream with:
    - Standard Edgebreaker connectivity by default (`n_ad = 0/1` seam-aware, or Sequential)
    - `_PRED_PARALLELOGRAM` (`1`) position & float attribute prediction under Edgebreaker
    - `_SEQ_ENC_NORMALS` + `_TRANS_OCTAHEDRON_CANONICALIZED` (`3`) normal quantization
    - `POSITION`, `NORMAL`, `TEXCOORD_0`, `COLOR_0`, 4/8-bone `JOINTS_0`/`WEIGHTS_0`/`JOINTS_1`/`WEIGHTS_1`, and morph targets.

    Returns `(drc_bytes, dec_to_orig_verts)` where `dec_to_orig_verts[dv]` is the original
    `NativeMesh` vertex index corresponding to decoded vertex `dv` (used by `glb_writer.mojo`
    to remap glTF morph targets across Edgebreaker reordering & split-seam unrolling, `#065`)."""
    var out = List[UInt8]()
    var remap = List[Int]()
    var vc = mesh.vertex_count()
    if vc <= 0 or vc > _DRACO_MAX_VERTS:
        return (out^, remap^)

    var has_idx = len(mesh.indices) >= 3
    var num_faces = (len(mesh.indices) // 3) if has_idx else (vc // 3)
    if num_faces <= 0 or num_faces > _DRACO_MAX_FACES:
        return (out^, remap^)

    var p_bits = max(2, min(24, pos_bits))
    var n_bits = max(2, min(20, norm_bits))
    var u_bits = max(2, min(20, uv_bits))
    var w_bits = max(2, min(16, weight_bits))

    var has_normals = len(mesh.normals) >= vc * 3
    var has_uvs = len(mesh.texcoords) >= vc * 2
    var has_colors = False
    if len(mesh.colors) >= vc * 4:
        for ci in range(vc * 4):
            if mesh.colors[ci] != UInt8(255):
                has_colors = True
                break
    var has_skin = len(mesh.joints) >= vc * 4 and len(mesh.weights) >= vc * 4
    var has_skin_extra = has_skin and len(mesh.joints_extra) >= vc * 4 and len(mesh.weights_extra) >= vc * 4
    var morph_cnt = max(0, min(24, mesh.morph_count))
    var has_morph_pos = morph_cnt > 0 and len(mesh.morph_positions) >= morph_cnt * vc * 3
    var has_morph_nrm = morph_cnt > 0 and len(mesh.morph_normals) >= morph_cnt * vc * 3
    if not has_morph_pos and not has_morph_nrm:
        morph_cnt = 0

    var n_other_attrs = (
        (1 if has_normals else 0)
        + (1 if has_uvs else 0)
        + (1 if has_colors else 0)
        + (2 if has_skin else 0)
        + (2 if has_skin_extra else 0)
        + (morph_cnt if has_morph_pos else 0)
        + (morph_cnt if has_morph_nrm else 0)
    )

    var eb = _EbEncodeResult()
    if use_edgebreaker:
        eb = _encode_edgebreaker_connectivity_ex(
            mesh, vc, num_faces, has_idx, allow_seams=(allow_seams and n_other_attrs > 0)
        )
    var did_eb = eb.ok
    var use_split_dec = did_eb and eb.has_seams and n_other_attrs > 0

    if did_eb:
        remap = eb.dec_to_orig_verts.copy()
    else:
        remap.reserve(vc)
        for vi in range(vc):
            remap.append(vi)

    out.reserve(max(64, vc * 8 + num_faces * 4))

    # 1. 11-byte Draco v2.2 Header
    out.append(UInt8(0x44))  # 'D'
    out.append(UInt8(0x52))  # 'R'
    out.append(UInt8(0x41))  # 'A'
    out.append(UInt8(0x43))  # 'C'
    out.append(UInt8(0x4F))  # 'O'
    out.append(UInt8(2))     # version_major = 2
    out.append(UInt8(2))     # version_minor = 2
    out.append(UInt8(DRACO_ENC_TRIANGULAR_MESH))
    out.append(UInt8(DRACO_MESH_EDGEBREAKER if did_eb else DRACO_MESH_SEQUENTIAL))
    _draco_write_u16_le(out, 0)  # flags = 0

    # 2. Connectivity (Standard Edgebreaker [n_ad = 0/1] or Sequential Compressed Indices)
    if did_eb:
        for bi in range(len(eb.conn_bytes)):
            out.append(eb.conn_bytes[bi])
    else:
        _draco_write_uleb128_u32(out, num_faces)
        _draco_write_uleb128_u32(out, vc)
        out.append(UInt8(0))  # SEQUENTIAL_COMPRESSED_INDICES
        var total_idx = num_faces * 3
        var idx_syms = List[UInt32](capacity=total_idx)
        var last_idx = 0
        for i in range(total_idx):
            var vi = mesh.indices[i] if has_idx else i
            if vi < 0:
                vi = 0
            elif vi >= vc:
                vi = vc - 1
            var delta = Int32(vi - last_idx)
            last_idx = vi
            idx_syms.append(_zigzag_encode_i32(delta))
        _encode_symbols_tagged(out, idx_syms, total_idx, 1)

    # 3. Attribute Decoder Headers (1 decoder when unsplit; 2 decoders when `n_ad == 1` seams exist)
    var n_dec = 2 if use_split_dec else 1
    out.append(UInt8(n_dec))
    if did_eb:
        out.append(UInt8(255))  # Decoder 0: main CornerTable
        out.append(UInt8(0))    # MESH_VERTEX_ATTRIBUTE
        out.append(UInt8(0))    # DEPTH_FIRST
        if use_split_dec:
            out.append(UInt8(0))  # Decoder 1: seam mask data_id = 0
            out.append(UInt8(1))  # MESH_CORNER_ATTRIBUTE
            out.append(UInt8(0))  # DEPTH_FIRST

    if use_split_dec:
        # Decoder 0 descriptors: POSITION only
        out.append(UInt8(1))
        out.append(UInt8(DRACO_ATTR_POSITION))
        out.append(UInt8(DRACO_DT_FLOAT32))
        out.append(UInt8(3))
        out.append(UInt8(0))
        _draco_write_uleb128_u32(out, DRACO_UID_POSITION)
        out.append(UInt8(_SEQ_ENC_QUANTIZATION))
        # Decoder 1 descriptors: all non-position seam attributes
        out.append(UInt8(n_other_attrs))
    else:
        out.append(UInt8(1 + n_other_attrs))
        out.append(UInt8(DRACO_ATTR_POSITION))
        out.append(UInt8(DRACO_DT_FLOAT32))
        out.append(UInt8(3))
        out.append(UInt8(0))
        _draco_write_uleb128_u32(out, DRACO_UID_POSITION)

    if has_normals:
        out.append(UInt8(DRACO_ATTR_NORMAL))
        out.append(UInt8(DRACO_DT_FLOAT32))
        out.append(UInt8(3))
        out.append(UInt8(0))
        _draco_write_uleb128_u32(out, DRACO_UID_NORMAL)

    if has_uvs:
        out.append(UInt8(DRACO_ATTR_TEX_COORD))
        out.append(UInt8(DRACO_DT_FLOAT32))
        out.append(UInt8(2))
        out.append(UInt8(0))
        _draco_write_uleb128_u32(out, DRACO_UID_TEXCOORD_0)

    if has_colors:
        out.append(UInt8(DRACO_ATTR_COLOR))
        out.append(UInt8(DRACO_DT_UINT8))
        out.append(UInt8(4))
        out.append(UInt8(1))
        _draco_write_uleb128_u32(out, DRACO_UID_COLOR_0)

    if has_skin:
        out.append(UInt8(DRACO_ATTR_GENERIC))
        out.append(UInt8(DRACO_DT_UINT16))
        out.append(UInt8(4))
        out.append(UInt8(0))
        _draco_write_uleb128_u32(out, DRACO_UID_JOINTS_0)

        out.append(UInt8(DRACO_ATTR_GENERIC))
        out.append(UInt8(DRACO_DT_FLOAT32))
        out.append(UInt8(4))
        out.append(UInt8(0))
        _draco_write_uleb128_u32(out, DRACO_UID_WEIGHTS_0)

    if has_skin_extra:
        out.append(UInt8(DRACO_ATTR_GENERIC))
        out.append(UInt8(DRACO_DT_UINT16))
        out.append(UInt8(4))
        out.append(UInt8(0))
        _draco_write_uleb128_u32(out, DRACO_UID_JOINTS_1)

        out.append(UInt8(DRACO_ATTR_GENERIC))
        out.append(UInt8(DRACO_DT_FLOAT32))
        out.append(UInt8(4))
        out.append(UInt8(0))
        _draco_write_uleb128_u32(out, DRACO_UID_WEIGHTS_1)

    for mk in range(morph_cnt):
        if has_morph_pos:
            out.append(UInt8(DRACO_ATTR_GENERIC))
            out.append(UInt8(DRACO_DT_FLOAT32))
            out.append(UInt8(3))
            out.append(UInt8(0))
            _draco_write_uleb128_u32(out, DRACO_UID_MORPH_POS_BASE + mk * 2)
        if has_morph_nrm:
            out.append(UInt8(DRACO_ATTR_GENERIC))
            out.append(UInt8(DRACO_DT_FLOAT32))
            out.append(UInt8(3))
            out.append(UInt8(0))
            _draco_write_uleb128_u32(out, DRACO_UID_MORPH_NORM_BASE + mk * 2)

    # Sequential attribute encoder types for current decoder (Decoder 0 if unsplit, Decoder 1 if split)
    if not use_split_dec:
        out.append(UInt8(_SEQ_ENC_QUANTIZATION))  # POSITION
    if has_normals:
        out.append(UInt8(_SEQ_ENC_NORMALS))       # NORMAL (canonicalized octahedral)
    if has_uvs:
        out.append(UInt8(_SEQ_ENC_QUANTIZATION))  # TEXCOORD_0
    if has_colors:
        out.append(UInt8(_SEQ_ENC_INTEGER))       # COLOR_0
    if has_skin:
        out.append(UInt8(_SEQ_ENC_INTEGER))       # JOINTS_0
        out.append(UInt8(_SEQ_ENC_QUANTIZATION))  # WEIGHTS_0
    if has_skin_extra:
        out.append(UInt8(_SEQ_ENC_INTEGER))       # JOINTS_1
        out.append(UInt8(_SEQ_ENC_QUANTIZATION))  # WEIGHTS_1
    for _ in range(morph_cnt):
        if has_morph_pos:
            out.append(UInt8(_SEQ_ENC_QUANTIZATION))
        if has_morph_nrm:
            out.append(UInt8(_SEQ_ENC_QUANTIZATION))

    # 4. Encode Decoder 0 (POSITION Phase 1, and if split, POSITION Phase 2 immediately)
    var pos_n = eb.pos_num_entries if did_eb else vc
    var pos_ord = eb.pos_trav_orig_verts.copy() if did_eb else List[Int]()
    var pos_mins = List[Float32]()
    var pos_range = Float32(1.0)
    _encode_quantized_float_attr_phase1(
        out,
        mesh.positions,
        pos_n,
        3,
        p_bits,
        pos_mins,
        pos_range,
        pos_ord,
        use_parallelogram=did_eb,
        ct=eb.dec_ct,
        attr_c2v=eb.pos_c2v,
        seam_mask=List[UInt8](),
        use_seam=False,
        v_to_trav=eb.pos_v_to_trav,
        trav_first_corner=eb.pos_first_corners,
    )
    if use_split_dec:
        for k in range(3):
            _draco_write_f32_le(out, pos_mins[k])
        _draco_write_f32_le(out, pos_range)
        out.append(UInt8(p_bits))

    # 5. Encode non-position attributes Phase 1 (in Decoder 1 if split, else continuing Decoder 0)
    var attr_n = eb.attr_num_entries if did_eb else vc
    var attr_ord = eb.attr_trav_orig_verts.copy() if did_eb else List[Int]()
    var use_attr_seam = use_split_dec

    if has_normals:
        _encode_octa_normals_phase1(out, mesh.normals, attr_n, n_bits, attr_ord)

    var uv_mins = List[Float32]()
    var uv_range = Float32(1.0)
    if has_uvs:
        _encode_quantized_float_attr_phase1(
            out,
            mesh.texcoords,
            attr_n,
            2,
            u_bits,
            uv_mins,
            uv_range,
            attr_ord,
            use_parallelogram=did_eb,
            ct=eb.dec_ct,
            attr_c2v=eb.attr_c2v,
            seam_mask=eb.seam_mask,
            use_seam=use_attr_seam,
            v_to_trav=eb.attr_v_to_trav,
            trav_first_corner=eb.attr_first_corners,
        )

    if has_colors:
        var c_prev = List[Int32](length=4, fill=Int32(0))
        var c_syms = List[UInt32](capacity=attr_n * 4)
        var use_ord = len(attr_ord) == attr_n
        for ti in range(attr_n):
            var vi = attr_ord[ti] if use_ord else ti
            var base = vi * 4
            for k in range(4):
                var cv = Int32(mesh.colors[base + k])
                var diff = cv - c_prev[k]
                c_prev[k] = cv
                c_syms.append(_zigzag_encode_i32(diff))
        out.append(UInt8(_PRED_DIFFERENCE))
        out.append(UInt8(_TRANS_NONE))
        out.append(UInt8(1))
        _encode_symbols_tagged(out, c_syms, attr_n, 4)

    var wgt_mins = List[Float32]()
    var wgt_range = Float32(1.0)
    if has_skin:
        var j_prev = List[Int32](length=4, fill=Int32(0))
        var j_syms = List[UInt32](capacity=attr_n * 4)
        var use_ord = len(attr_ord) == attr_n
        for ti in range(attr_n):
            var vi = attr_ord[ti] if use_ord else ti
            var base = vi * 4
            for k in range(4):
                var jv = Int32(Int(mesh.joints[base + k]))
                var diff = jv - j_prev[k]
                j_prev[k] = jv
                j_syms.append(_zigzag_encode_i32(diff))
        out.append(UInt8(_PRED_DIFFERENCE))
        out.append(UInt8(_TRANS_NONE))
        out.append(UInt8(1))
        _encode_symbols_tagged(out, j_syms, attr_n, 4)

        _encode_quantized_float_attr_phase1(
            out,
            mesh.weights,
            attr_n,
            4,
            w_bits,
            wgt_mins,
            wgt_range,
            attr_ord,
            use_parallelogram=did_eb,
            ct=eb.dec_ct,
            attr_c2v=eb.attr_c2v,
            seam_mask=eb.seam_mask,
            use_seam=use_attr_seam,
            v_to_trav=eb.attr_v_to_trav,
            trav_first_corner=eb.attr_first_corners,
        )

    var wgt1_mins = List[Float32]()
    var wgt1_range = Float32(1.0)
    if has_skin_extra:
        var j1_prev = List[Int32](length=4, fill=Int32(0))
        var j1_syms = List[UInt32](capacity=attr_n * 4)
        var use_ord1 = len(attr_ord) == attr_n
        for ti in range(attr_n):
            var vi = attr_ord[ti] if use_ord1 else ti
            var base = vi * 4
            for k in range(4):
                var jv = Int32(Int(mesh.joints_extra[base + k]))
                var diff = jv - j1_prev[k]
                j1_prev[k] = jv
                j1_syms.append(_zigzag_encode_i32(diff))
        out.append(UInt8(_PRED_DIFFERENCE))
        out.append(UInt8(_TRANS_NONE))
        out.append(UInt8(1))
        _encode_symbols_tagged(out, j1_syms, attr_n, 4)

        _encode_quantized_float_attr_phase1(
            out,
            mesh.weights_extra,
            attr_n,
            4,
            w_bits,
            wgt1_mins,
            wgt1_range,
            attr_ord,
            use_parallelogram=did_eb,
            ct=eb.dec_ct,
            attr_c2v=eb.attr_c2v,
            seam_mask=eb.seam_mask,
            use_seam=use_attr_seam,
            v_to_trav=eb.attr_v_to_trav,
            trav_first_corner=eb.attr_first_corners,
        )

    var mp_mins_all = List[List[Float32]]()
    var mp_ranges_all = List[Float32]()
    var mn_mins_all = List[List[Float32]]()
    var mn_ranges_all = List[Float32]()
    for mk in range(morph_cnt):
        if has_morph_pos:
            var m_mins = List[Float32]()
            var m_rng = Float32(1.0)
            _encode_quantized_float_attr_phase1(
                out,
                mesh.morph_positions,
                attr_n,
                3,
                p_bits,
                m_mins,
                m_rng,
                attr_ord,
                value_offset=mk * vc * 3,
                use_parallelogram=did_eb,
                ct=eb.dec_ct,
                attr_c2v=eb.attr_c2v,
                seam_mask=eb.seam_mask,
                use_seam=use_attr_seam,
                v_to_trav=eb.attr_v_to_trav,
                trav_first_corner=eb.attr_first_corners,
            )
            mp_mins_all.append(m_mins^)
            mp_ranges_all.append(m_rng)
        if has_morph_nrm:
            var mn_mins = List[Float32]()
            var mn_rng = Float32(1.0)
            _encode_quantized_float_attr_phase1(
                out,
                mesh.morph_normals,
                attr_n,
                3,
                n_bits,
                mn_mins,
                mn_rng,
                attr_ord,
                value_offset=mk * vc * 3,
                use_parallelogram=did_eb,
                ct=eb.dec_ct,
                attr_c2v=eb.attr_c2v,
                seam_mask=eb.seam_mask,
                use_seam=use_attr_seam,
                v_to_trav=eb.attr_v_to_trav,
                trav_first_corner=eb.attr_first_corners,
            )
            mn_mins_all.append(mn_mins^)
            mn_ranges_all.append(mn_rng)

    # 6. Phase 2: Attribute Transform Metadata for current decoder
    if not use_split_dec:
        for k in range(3):
            _draco_write_f32_le(out, pos_mins[k])
        _draco_write_f32_le(out, pos_range)
        out.append(UInt8(p_bits))

    if has_normals:
        out.append(UInt8(n_bits))

    if has_uvs:
        for k in range(2):
            _draco_write_f32_le(out, uv_mins[k])
        _draco_write_f32_le(out, uv_range)
        out.append(UInt8(u_bits))

    if has_skin:
        for k in range(4):
            _draco_write_f32_le(out, wgt_mins[k])
        _draco_write_f32_le(out, wgt_range)
        out.append(UInt8(w_bits))

    if has_skin_extra:
        for k in range(4):
            _draco_write_f32_le(out, wgt1_mins[k])
        _draco_write_f32_le(out, wgt1_range)
        out.append(UInt8(w_bits))

    for mk in range(morph_cnt):
        if has_morph_pos:
            for k in range(3):
                _draco_write_f32_le(out, mp_mins_all[mk][k])
            _draco_write_f32_le(out, mp_ranges_all[mk])
            out.append(UInt8(p_bits))
        if has_morph_nrm:
            for k in range(3):
                _draco_write_f32_le(out, mn_mins_all[mk][k])
            _draco_write_f32_le(out, mn_ranges_all[mk])
            out.append(UInt8(n_bits))

    return (out^, remap^)


def encode_draco_mesh(
    mesh: NativeMesh,
    pos_bits: Int = 14,
    norm_bits: Int = 10,
    uv_bits: Int = 12,
    use_edgebreaker: Bool = True,
    weight_bits: Int = 12,
) -> List[UInt8]:
    """Pure-Mojo Draco v2.2 encoder emitting a spec-compliant DRC bitstream (`DRACO` magic +
    seam-aware Standard Edgebreaker connectivity by default [or Sequential] + `_PRED_PARALLELOGRAM` +
    `_TRANS_OCTAHEDRON_CANONICALIZED` normals + rANS coding for `POSITION`, `NORMAL`,
    `TEXCOORD_0`, `COLOR_0`, 4/8-bone `JOINTS_0`/`WEIGHTS_0`/`JOINTS_1`/`WEIGHTS_1`, and morph targets)
    that round-trips cleanly through `decode_draco_raw` & `decode_draco_mesh` (#065)."""
    var res = encode_draco_mesh_with_remap(
        mesh,
        pos_bits=pos_bits,
        norm_bits=norm_bits,
        uv_bits=uv_bits,
        use_edgebreaker=use_edgebreaker,
        weight_bits=weight_bits,
        allow_seams=True,
    )
    return res[0].copy()
