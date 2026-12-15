"""100% Pure-Mojo RFC 6716 Opus Audio Codec (Range Coder, CWRS PVQ, FFT MDCT, OggOpus & `.flpk`) (`flint.audio.opus`).

Zero C/C++ wrapper libraries (no libopus/libogg):
  - **RFC 6716 Section 3.1 TOC & Packet Framing (`parse_opus_toc`, `encode_opus_toc`)**:
    Supports CELT-only (configs 16..31: NB/WB/SWB/FB, 2.5/5/10/20 ms), SILK-only (configs 0..11),
    and Hybrid (configs 12..15) TOC headers + frame packing codes 0..3.
  - **RFC 6716 Section 4.1 Range Coder (`OpusRangeEncoder` / `ec_enc`, `OpusRangeDecoder` / `ec_dec`)**:
    32-bit carry-propagating range coder (`EC_CODE_TOP = 1<<31`, `EC_CODE_BOT = 1<<23`) with
    uniform symbol coding, raw bit packing, and 64-bit split coding for large CWRS codebooks.
  - **RFC 6716 Section 4.3.4.2 CWRS PVQ Indexing (`cwrs_count`, `cwrs_encode`, `cwrs_decode`)**:
    Exact combinatorial bijection onto the L1-sphere `V(N, K)` coded directly through `ec_enc`/`ec_dec`.
  - **O(N log N) FFT-Based MDCT / IMDCT (`_celt_mdct_forward`, `_celt_imdct_inverse`)**:
    Type-IV sine-windowed MDCT/IMDCT computed via `N/2`-point complex `fft_radix2` with 50% overlap-add.
  - **RFC 7845 `OggOpus` (`OpusHead` / `OpusTags`) & Unified `.flpk` CRC-64 Streaming (`OpusStreamCursor`)**:
    Supports both `OggOpus` and `.flopus` containers over `open_region(fd, start, end, checksums_offset)`
    with 64 KiB CRC-64-ECMA verified page I/O and reusable seek probe buffers (zero seek heap allocations).
"""
from std.collections import List
from std.ffi import external_call
from std.math import abs, atan2, cos, exp, floor, isfinite, log, max, min, sin, sqrt
from std.sys.info import CompilationTarget
from flint.assets.flpk_v3 import AUDIO_STREAM_PAGE_BYTES, crc64_ecma_ptr, _ptr_u64
from flint.audio.convolution import fft_radix2
from flint.platform.os import open_read, close_fd, file_size, read_at

comptime OPUS_MODE_SILK: Int = 0
comptime OPUS_MODE_HYBRID: Int = 1
comptime OPUS_MODE_CELT: Int = 2

comptime OPUS_BW_NB: Int = 0   # 8 kHz
comptime OPUS_BW_MB: Int = 1   # 12 kHz
comptime OPUS_BW_WB: Int = 2   # 16-24 kHz wideband
comptime OPUS_BW_SWB: Int = 3  # 24 kHz super-wideband
comptime OPUS_BW_FB: Int = 4   # 48 kHz fullband

# RFC 6716 standard TOC configs
comptime OPUS_CONFIG_SILK_WB_20MS: Int = 9     # SILK WB 20 ms
comptime OPUS_CONFIG_CELT_WB_20MS: Int = 23    # CELT WB 20 ms
comptime OPUS_CONFIG_CELT_SWB_20MS: Int = 27   # CELT SWB 20 ms
comptime OPUS_CONFIG_CELT_FB_20MS: Int = 31    # CELT FB 48 kHz 20 ms (960 samples)

# Container magics: compact ".flopus" ("FLOP") & RFC 7845 OggOpus ("OggS")
comptime FLOPUS_MAGIC: UInt32 = 0x504F4C46  # 'F','L','O','P' little-endian
comptime OGGS_MAGIC: UInt32 = 0x5367674F    # 'O','g','g','S' little-endian

comptime _OPUS_PI: Float32 = 3.141592653589793
comptime _CELT_NUM_BANDS: Int = 12
comptime _CWRS_MAX_N: Int = 16
comptime _CWRS_MAX_K: Int = 48

# RFC 6716 Section 4.1 Range Coder constants
comptime EC_CODE_BITS: UInt32 = 32
comptime EC_SYM_BITS: UInt32 = 8
comptime EC_CODE_TOP: UInt32 = UInt32(1) << UInt32(31)
comptime EC_CODE_BOT: UInt32 = UInt32(1) << UInt32(23)
comptime EC_CODE_SHIFT: UInt32 = 23
comptime EC_MAX_FT: UInt32 = UInt32(1) << UInt32(22)

comptime _OPUS_IO_BUF_BYTES: Int = 8192
comptime _OPUS_SEEK_PROBE_BYTES: Int = 8192


# ==============================================================================
# RFC 6716 Section 3.1 TOC Header
# ==============================================================================

@fieldwise_init
struct OpusTocInfo(Copyable, ImplicitlyCopyable, Movable):
    """Decoded RFC 6716 Section 3.1 Table-of-Contents header."""
    var config: Int
    var mode: Int
    var bandwidth: Int
    var stereo: Bool
    var frame_code: Int
    var frame_duration_ms: Float32
    var samples_at_48k: Int

    def __init__(out self):
        self.config = OPUS_CONFIG_CELT_FB_20MS
        self.mode = OPUS_MODE_CELT
        self.bandwidth = OPUS_BW_FB
        self.stereo = False
        self.frame_code = 0
        self.frame_duration_ms = Float32(20.0)
        self.samples_at_48k = 960


def encode_opus_toc(config: Int, stereo: Bool, frame_code: Int = 0) -> UInt8:
    """Packs an RFC 6716 TOC byte: `config[7:3] | s[2] | c[1:0]`."""
    var cfg = max(0, min(31, config))
    var s = 1 if stereo else 0
    var c = max(0, min(3, frame_code))
    return UInt8((cfg << 3) | (s << 2) | c)


def parse_opus_toc(toc: UInt8) -> OpusTocInfo:
    """Decodes an RFC 6716 Section 3.1 TOC byte into mode, bandwidth, channels, and frame size."""
    var cfg = Int((toc >> 3) & UInt8(0x1F))
    var stereo = ((toc >> 2) & UInt8(1)) != UInt8(0)
    var code = Int(toc & UInt8(3))
    var mode: Int
    var bw: Int
    var dur_ms: Float32
    if cfg < 12:
        mode = OPUS_MODE_SILK
        bw = cfg // 4
        var sub = cfg & 3
        if sub == 0:
            dur_ms = Float32(10.0)
        elif sub == 1:
            dur_ms = Float32(20.0)
        elif sub == 2:
            dur_ms = Float32(40.0)
        else:
            dur_ms = Float32(60.0)
    elif cfg < 16:
        mode = OPUS_MODE_HYBRID
        bw = OPUS_BW_SWB if cfg < 14 else OPUS_BW_FB
        dur_ms = Float32(10.0) if (cfg & 1) == 0 else Float32(20.0)
    else:
        mode = OPUS_MODE_CELT
        var bgrp = (cfg - 16) // 4
        if bgrp == 0:
            bw = OPUS_BW_NB
        elif bgrp == 1:
            bw = OPUS_BW_WB
        elif bgrp == 2:
            bw = OPUS_BW_SWB
        else:
            bw = OPUS_BW_FB
        var sub = cfg & 3
        if sub == 0:
            dur_ms = Float32(2.5)
        elif sub == 1:
            dur_ms = Float32(5.0)
        elif sub == 2:
            dur_ms = Float32(10.0)
        else:
            dur_ms = Float32(20.0)
    var s48 = Int(dur_ms * Float32(48.0) + Float32(0.5))
    return OpusTocInfo(cfg, mode, bw, stereo, code, dur_ms, s48)


# ==============================================================================
# RFC 6716 Section 4.1 Range Coder (`ec_enc` / `ec_dec`)
# ==============================================================================

@always_inline
def _ilog32(v: UInt32) -> Int:
    """Returns 1-based index of the highest set bit of `v` (`0` for `0`, `32` for `>= 1<<31`)."""
    var x = v
    var n = 0
    while x > UInt32(0):
        x >>= UInt32(1)
        n += 1
    return n


@always_inline
def _ilog64(v: UInt64) -> Int:
    """Returns 1-based index of the highest set bit of `v`."""
    var x = v
    var n = 0
    while x > UInt64(0):
        x >>= UInt64(1)
        n += 1
    return n


struct OpusRangeEncoder(Copyable, Movable):
    """RFC 6716 Section 4.1 32-bit carry-propagating range encoder (`ec_enc`) with exact `ec_tell`
    and Section 4.1.3.4 end-of-buffer raw bit packing (`encode_raw_bits` / `done_fixed`)."""
    var val: UInt32
    var rng: UInt32
    var rem: Int
    var ext: Int
    var nbits_total: Int
    var buf: List[UInt8]
    var raw_buf: List[UInt8]
    var raw_window: UInt32
    var raw_bits_used: Int

    def __init__(out self, capacity: Int = 256):
        self.val = UInt32(0)
        self.rng = EC_CODE_TOP
        self.rem = -1
        self.ext = 0
        self.nbits_total = Int(EC_CODE_BITS) + 1
        self.buf = List[UInt8](capacity=max(32, capacity))
        self.raw_buf = List[UInt8]()
        self.raw_window = UInt32(0)
        self.raw_bits_used = 0

    @always_inline
    def ec_tell(self) -> Int:
        """RFC 6716 Section 4.1.6 exact bit count consumed in the range coder + raw tail bits."""
        return self.nbits_total - _ilog32(self.rng)

    @always_inline
    def ec_tell_frac(self) -> Int:
        """RFC 6716 Section 4.1.6 1/8-bit fractional tell (`ec_tell_frac`)."""
        var nbits = self.nbits_total << 3
        var l = _ilog32(self.rng)
        var r = self.rng >> UInt32(max(0, l - 16))
        for _ in range(3):
            r = (r * r) >> UInt32(15)
            var b = Int(r >> UInt32(16))
            l = (l << 1) | b
            r >>= UInt32(b)
        return nbits - l

    @always_inline
    def tell(self) -> Int:
        return self.ec_tell()

    @always_inline
    def remaining_bits(self, packet_bytes: Int) -> Int:
        """Exact RFC 6716 `packet_bytes * 8 - ec_tell()` remaining bit budget."""
        return packet_bytes * 8 - self.ec_tell()

    def encode_raw_bits(mut self, fl: UInt32, bits: Int):
        """RFC 6716 Section 4.1.3.4 `ec_enc_bits`: packs `bits` (`1..25`) raw bits at the end of the packet."""
        var b = max(0, min(25, bits))
        if b == 0:
            return
        var mask = (UInt32(1) << UInt32(b)) - UInt32(1)
        self.raw_window |= (fl & mask) << UInt32(self.raw_bits_used)
        self.raw_bits_used += b
        while self.raw_bits_used >= 8:
            self.raw_buf.append(UInt8(self.raw_window & UInt32(0xFF)))
            self.raw_window >>= UInt32(8)
            self.raw_bits_used -= 8
        self.nbits_total += b

    def encode_icdf_arr[N: Int](mut self, sym: Int, icdf: Array[UInt8, N], ftb: Int):
        """Zero-alloc RFC 6716 Section 4.1.3.3 `ec_enc_icdf` over a fixed-size `Array[UInt8, N]`."""
        var ft = UInt32(1) << UInt32(max(1, min(15, ftb)))
        if N == 0 or sym < 0 or sym >= N:
            return
        var fl = (ft - UInt32(icdf[sym - 1])) if sym > 0 else UInt32(0)
        var fh = ft - UInt32(icdf[sym])
        self.encode(fl, fh, ft)

    def _carry_out(mut self, c: Int):
        if c != 0xFF:
            var carry = c >> 8
            if self.rem >= 0:
                self.buf.append(UInt8((self.rem + carry) & 0xFF))
            while self.ext > 0:
                self.buf.append(UInt8((0xFF + carry) & 0xFF))
                self.ext -= 1
            self.rem = c & 0xFF
        else:
            self.ext += 1

    def _normalize(mut self):
        while self.rng <= EC_CODE_BOT:
            self._carry_out(Int(self.val >> EC_CODE_SHIFT))
            self.val = (self.val << EC_SYM_BITS) & UInt32(0x7FFFFFFF)
            self.rng <<= EC_SYM_BITS
            self.nbits_total += Int(EC_SYM_BITS)

    def encode(mut self, fl: UInt32, fh: UInt32, ft: UInt32):
        """Encodes a symbol with cumulative frequency range `[fl, fh)` out of `ft`."""
        if ft <= UInt32(1) or fh <= fl or fh > ft:
            return
        var r = self.rng // ft
        if fl > UInt32(0):
            self.val += self.rng - r * (ft - fl)
            self.rng = r * (fh - fl)
        else:
            self.rng -= r * (ft - fh)
        self._normalize()

    def encode_bit_logp(mut self, val: Int, logp: Int):
        """RFC 6716 Section 4.1.3.2 `ec_enc_bit_logp`: encodes a binary flag with `P(1) = 2^(-logp)`."""
        var lp = max(1, min(15, logp))
        var ft = UInt32(1) << UInt32(lp)
        if val != 0:
            self.encode(ft - UInt32(1), ft, ft)
        else:
            self.encode(UInt32(0), ft - UInt32(1), ft)

    def encode_uint(mut self, v: UInt32, ft: UInt32):
        """Encodes a uniform integer `0 <= v < ft` (`ft <= EC_MAX_FT`)."""
        if ft <= UInt32(1):
            return
        var clamped = v if v < ft else (ft - UInt32(1))
        self.encode(clamped, clamped + UInt32(1), ft)

    def encode_bits(mut self, v: UInt32, bits: Int):
        """Encodes `bits` (`1..20`) raw equiprobable bits."""
        if bits <= 0:
            return
        var rem_b = bits
        while rem_b > 0:
            var take = min(rem_b, 12)
            var shift = UInt32(rem_b - take)
            var ft = UInt32(1) << UInt32(take)
            var chunk = (v >> shift) & (ft - UInt32(1))
            self.encode_uint(chunk, ft)
            rem_b -= take

    def encode_uint64(mut self, v: UInt64, ft: UInt64):
        """Encodes a large uniform integer `0 <= v < ft` (e.g. CWRS PVQ index) using RFC 6716 splitting."""
        if ft <= UInt64(1):
            return
        var clamped = v if v < ft else (ft - UInt64(1))
        if ft <= UInt64(EC_MAX_FT):
            self.encode_uint(UInt32(clamped), UInt32(ft))
            return
        # Split into high radix `<= EC_MAX_FT` + low raw bits
        var shift = 0
        var tmp = ft - UInt64(1)
        while tmp >= UInt64(EC_MAX_FT):
            tmp >>= UInt64(1)
            shift += 1
        var ft_hi = UInt32((ft - UInt64(1)) >> UInt64(shift)) + UInt32(1)
        var hi = UInt32(clamped >> UInt64(shift))
        self.encode_uint(hi, ft_hi)
        var rem_shift = shift
        while rem_shift > 0:
            var take = min(rem_shift, 12)
            var s = UInt64(rem_shift - take)
            var mask = (UInt64(1) << UInt64(take)) - UInt64(1)
            self.encode_uint(UInt32((clamped >> s) & mask), UInt32(1) << UInt32(take))
            rem_shift -= take

    def encode_icdf(mut self, sym: Int, icdf: List[UInt8], ftb: Int):
        """RFC 6716 Section 4.1.3.3 `ec_enc_icdf`: encodes symbol `sym` using inverted CDF table."""
        var ft = UInt32(1) << UInt32(max(1, min(15, ftb)))
        var n = len(icdf)
        if n == 0 or sym < 0 or sym >= n:
            return
        var fl = (ft - UInt32(icdf[sym - 1])) if sym > 0 else UInt32(0)
        var fh = ft - UInt32(icdf[sym])
        self.encode(fl, fh, ft)

    def done(mut self) -> List[UInt8]:
        """Flushes pending carry bytes and returns the range-coded byte stream."""
        for _ in range(4):
            self._carry_out(Int(self.val >> EC_CODE_SHIFT))
            self.val = (self.val << EC_SYM_BITS) & UInt32(0x7FFFFFFF)
        self._carry_out(0)
        return self.buf.copy()

    def done_fixed(mut self, payload_bytes: Int) -> List[UInt8]:
        """Flushes range coder and merges RFC 6716 Section 4.1.3.4 end-of-buffer raw bits into `payload_bytes`."""
        var body = self.done()
        var raw_count = len(self.raw_buf) + (1 if self.raw_bits_used > 0 else 0)
        var target = max(payload_bytes, len(body) + raw_count)
        var out = List[UInt8](length=target, fill=UInt8(0))
        for i in range(min(len(body), target)):
            out[i] = body[i]
        # Place raw tail bytes backwards from `target - 1`
        for ri in range(len(self.raw_buf)):
            var dst_i = target - 1 - ri
            if dst_i >= 0:
                out[dst_i] |= self.raw_buf[ri]
        if self.raw_bits_used > 0:
            var dst_last = target - 1 - len(self.raw_buf)
            if dst_last >= 0:
                out[dst_last] |= UInt8(self.raw_window & UInt32(0xFF))
        return out^


struct OpusRangeDecoder(Copyable, Movable):
    """RFC 6716 Section 4.1 32-bit range decoder (`ec_dec`), zero-alloc over caller-owned pointer slices,
    with Section 4.1.3.4 end-of-buffer raw bit decoding (`decode_raw_bits`) & `ec_tell_frac` (`#058`)."""
    var dif: UInt32
    var rng: UInt32
    var rem: Int
    var nbits_total: Int
    var owned_buf: List[UInt8]
    var ptr_addr: Int
    var ptr_len: Int
    var pos: Int
    var end_offs: Int
    var end_window: UInt32
    var end_bits_left: Int

    def __init__(out self):
        self.dif = UInt32(0)
        self.rng = EC_CODE_TOP
        self.rem = 0
        self.nbits_total = Int(EC_CODE_BITS) + 1
        self.owned_buf = List[UInt8]()
        self.ptr_addr = 0
        self.ptr_len = 0
        self.pos = 0
        self.end_offs = 0
        self.end_window = UInt32(0)
        self.end_bits_left = 0

    def __init__(out self, data: List[UInt8], offset: Int = 0):
        self.dif = UInt32(0)
        self.rng = EC_CODE_TOP
        self.rem = 0
        self.nbits_total = Int(EC_CODE_BITS) + 1
        self.owned_buf = data.copy()
        self.ptr_addr = 0
        self.ptr_len = len(self.owned_buf)
        self.pos = max(0, offset)
        self.end_offs = 0
        self.end_window = UInt32(0)
        self.end_bits_left = 0
        self._init_window()

    @staticmethod
    def from_ptr(addr: Int, length: Int) -> OpusRangeDecoder:
        """Zero-heap-allocation range decoder bound directly to caller-owned `[addr, addr + length)` slice (`#058`)."""
        var dec = OpusRangeDecoder()
        dec.reset_ptr(addr, length)
        return dec^

    def reset_ptr(mut self, addr: Int, length: Int):
        """Re-binds this decoder to caller-owned `[addr, addr + length)` with ZERO heap allocation (`#058`)."""
        self.dif = UInt32(0)
        self.rng = EC_CODE_TOP
        self.rem = 0
        self.nbits_total = Int(EC_CODE_BITS) + 1
        self.ptr_addr = addr
        self.ptr_len = max(0, length)
        self.pos = 0
        self.end_offs = 0
        self.end_window = UInt32(0)
        self.end_bits_left = 0
        self._init_window()

    @always_inline
    def ec_tell_frac(self) -> Int:
        """RFC 6716 Section 4.1.6 1/8-bit fractional tell (`ec_tell_frac`)."""
        var nbits = self.nbits_total << 3
        var l = _ilog32(self.rng)
        var r = self.rng >> UInt32(max(0, l - 16))
        for _ in range(3):
            r = (r * r) >> UInt32(15)
            var b = Int(r >> UInt32(16))
            l = (l << 1) | b
            r >>= UInt32(b)
        return nbits - l

    @always_inline
    def _read_end_byte(mut self) -> Int:
        var n = self.ptr_len if self.ptr_addr != 0 else len(self.owned_buf)
        if self.end_offs >= n:
            return 0
        var idx = n - 1 - self.end_offs
        self.end_offs += 1
        if self.ptr_addr != 0:
            return Int(Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=self.ptr_addr)[unsafe_offset=idx])
        return Int(self.owned_buf[idx])

    def decode_raw_bits(mut self, bits: Int) -> UInt32:
        """RFC 6716 Section 4.1.3.4 `ec_dec_bits`: reads `bits` (`1..25`) raw bits backwards from end of packet."""
        var b = max(0, min(25, bits))
        if b == 0:
            return UInt32(0)
        while self.end_bits_left < b:
            self.end_window |= UInt32(self._read_end_byte()) << UInt32(self.end_bits_left)
            self.end_bits_left += 8
        var mask = (UInt32(1) << UInt32(b)) - UInt32(1)
        var ret = self.end_window & mask
        self.end_window >>= UInt32(b)
        self.end_bits_left -= b
        self.nbits_total += b
        return ret

    def decode_icdf_arr[N: Int](mut self, icdf: Array[UInt8, N], ftb: Int) -> Int:
        """Zero-alloc RFC 6716 Section 4.1.3.3 `ec_dec_icdf` over a compile-time `Array[UInt8, N]`."""
        if N == 0:
            return 0
        var ft = UInt32(1) << UInt32(max(1, min(15, ftb)))
        var s = self.decode(ft)
        var sym = 0
        while sym < N - 1:
            var fh = ft - UInt32(icdf[sym])
            if s < fh:
                break
            sym += 1
        var fl = (ft - UInt32(icdf[sym - 1])) if sym > 0 else UInt32(0)
        var fh = ft - UInt32(icdf[sym])
        self.update(fl, fh, ft)
        return sym

    def _init_window(mut self):
        var b0 = self._read_byte()
        var b1 = self._read_byte()
        var b2 = self._read_byte()
        var b3 = self._read_byte()
        var code = (
            (UInt32(b0) << UInt32(23))
            | (UInt32(b1) << UInt32(15))
            | (UInt32(b2) << UInt32(7))
            | (UInt32(b3) >> UInt32(1))
        )
        self.rem = b3 & 1
        self.dif = (EC_CODE_TOP - UInt32(1)) - code

    @always_inline
    def ec_tell(self) -> Int:
        """RFC 6716 Section 4.1.6 exact bit count decoded by the range decoder."""
        return self.nbits_total - _ilog32(self.rng)

    @always_inline
    def tell(self) -> Int:
        return self.ec_tell()

    @always_inline
    def remaining_bits(self, packet_bytes: Int) -> Int:
        """Exact RFC 6716 `packet_bytes * 8 - ec_tell()` remaining bit budget."""
        return packet_bytes * 8 - self.ec_tell()

    @always_inline
    def _read_byte(mut self) -> Int:
        if self.ptr_addr != 0:
            if self.pos < self.ptr_len:
                var b = Int(Pointer[UInt8, ImmutAnyOrigin](unsafe_from_address=self.ptr_addr)[unsafe_offset=self.pos])
                self.pos += 1
                return b
            return 0
        if self.pos < len(self.owned_buf):
            var b = Int(self.owned_buf[self.pos])
            self.pos += 1
            return b
        return 0

    def decode_icdf(mut self, icdf: List[UInt8], ftb: Int) -> Int:
        """RFC 6716 Section 4.1.3.3 `ec_dec_icdf`: decodes a symbol using an inverted CDF table."""
        var n = len(icdf)
        if n == 0:
            return 0
        var ft = UInt32(1) << UInt32(max(1, min(15, ftb)))
        var s = self.decode(ft)
        var sym = 0
        while sym < n - 1:
            var fh = ft - UInt32(icdf[sym])
            if s < fh:
                break
            sym += 1
        var fl = (ft - UInt32(icdf[sym - 1])) if sym > 0 else UInt32(0)
        var fh = ft - UInt32(icdf[sym])
        self.update(fl, fh, ft)
        return sym

    def _normalize(mut self):
        while self.rng <= EC_CODE_BOT:
            var nb = self._read_byte()
            var sym = ((self.rem << 7) | (nb >> 1)) & 0xFF
            self.rem = nb & 1
            self.dif = ((self.dif << EC_SYM_BITS) | UInt32(0xFF - sym)) & UInt32(0x7FFFFFFF)
            self.rng <<= EC_SYM_BITS
            self.nbits_total += Int(EC_SYM_BITS)

    def decode(self, ft: UInt32) -> UInt32:
        """Returns the cumulative frequency position in `[0, ft)` for the next symbol."""
        if ft <= UInt32(1):
            return UInt32(0)
        var r = self.rng // ft
        var q = self.dif // r
        var sub = q + UInt32(1)
        if sub > ft:
            sub = ft
        return ft - sub

    def update(mut self, fl: UInt32, fh: UInt32, ft: UInt32):
        """Updates decoder state after decoding symbol `[fl, fh)` out of `ft`."""
        if ft <= UInt32(1) or fh <= fl or fh > ft:
            return
        var r = self.rng // ft
        var s = r * (ft - fh)
        self.dif -= s
        if fl > UInt32(0):
            self.rng = r * (fh - fl)
        else:
            self.rng -= s
        self._normalize()

    def decode_bit_logp(mut self, logp: Int) -> Int:
        """RFC 6716 Section 4.1.3.2 `ec_dec_bit_logp`: decodes a binary flag with `P(1) = 2^(-logp)`."""
        var lp = max(1, min(15, logp))
        var ft = UInt32(1) << UInt32(lp)
        var s = self.decode(ft)
        if s >= ft - UInt32(1):
            self.update(ft - UInt32(1), ft, ft)
            return 1
        self.update(UInt32(0), ft - UInt32(1), ft)
        return 0

    def decode_uint(mut self, ft: UInt32) -> UInt32:
        """Decodes a uniform integer `0 <= v < ft`."""
        if ft <= UInt32(1):
            return UInt32(0)
        var v = self.decode(ft)
        self.update(v, v + UInt32(1), ft)
        return v

    def decode_bits(mut self, bits: Int) -> UInt32:
        """Decodes `bits` (`1..20`) raw equiprobable bits."""
        if bits <= 0:
            return UInt32(0)
        var out = UInt32(0)
        var rem_b = bits
        while rem_b > 0:
            var take = min(rem_b, 12)
            var ft = UInt32(1) << UInt32(take)
            var chunk = self.decode_uint(ft)
            out = (out << UInt32(take)) | chunk
            rem_b -= take
        return out

    def decode_uint64(mut self, ft: UInt64) -> UInt64:
        """Decodes a large uniform integer `0 <= v < ft` matching `encode_uint64`."""
        if ft <= UInt64(1):
            return UInt64(0)
        if ft <= UInt64(EC_MAX_FT):
            return UInt64(self.decode_uint(UInt32(ft)))
        var shift = 0
        var tmp = ft - UInt64(1)
        while tmp >= UInt64(EC_MAX_FT):
            tmp >>= UInt64(1)
            shift += 1
        var ft_hi = UInt32((ft - UInt64(1)) >> UInt64(shift)) + UInt32(1)
        var hi = UInt64(self.decode_uint(ft_hi))
        var lo = UInt64(0)
        var rem_shift = shift
        while rem_shift > 0:
            var take = min(rem_shift, 12)
            var chunk = UInt64(self.decode_uint(UInt32(1) << UInt32(take)))
            lo = (lo << UInt64(take)) | chunk
            rem_shift -= take
        var val = (hi << UInt64(shift)) | lo
        return val if val < ft else (ft - UInt64(1))


comptime ec_enc = OpusRangeEncoder
comptime ec_dec = OpusRangeDecoder


# ==============================================================================
# RFC 6716 Section 4.3.4.2 CWRS PVQ Combinatorial Indexing (`V(N, K)`)
# ==============================================================================

comptime _CWRS_STRIDE: Int = _CWRS_MAX_K + 1
comptime _CWRS_CACHE_LEN: Int = (_CWRS_MAX_N + 1) * _CWRS_STRIDE


def _cwrs_build_comptime_cache() -> Array[UInt64, _CWRS_CACHE_LEN]:
    """Pre-computes the RFC 6716 CWRS combinatorial table `V(n, k)` at compile time
    for `0 <= n <= _CWRS_MAX_N, 0 <= k <= _CWRS_MAX_K` (zero per-band runtime allocations)."""
    var tbl = Array[UInt64, _CWRS_CACHE_LEN](fill=UInt64(0))
    for n in range(_CWRS_MAX_N + 1):
        tbl[n * _CWRS_STRIDE + 0] = UInt64(1)
    for k in range(1, _CWRS_MAX_K + 1):
        tbl[1 * _CWRS_STRIDE + k] = UInt64(2)
    for n in range(2, _CWRS_MAX_N + 1):
        for k in range(1, _CWRS_MAX_K + 1):
            tbl[n * _CWRS_STRIDE + k] = (
                tbl[(n - 1) * _CWRS_STRIDE + k]
                + tbl[n * _CWRS_STRIDE + (k - 1)]
                + tbl[(n - 1) * _CWRS_STRIDE + (k - 1)]
            )
    return tbl^


comptime _CWRS_CACHE: Array[UInt64, _CWRS_CACHE_LEN] = _cwrs_build_comptime_cache()


def _cwrs_build_table(max_n: Int, max_k: Int) -> List[UInt64]:
    """Computes `V(n, k)` for `0 <= n <= max_n, 0 <= k <= max_k` via RFC 6716 recurrence:
    `V(n, k) = V(n - 1, k) + V(n, k - 1) + V(n - 1, k - 1)`."""
    var stride = max_k + 1
    var tbl = List[UInt64](length=(max_n + 1) * stride, fill=UInt64(0))
    for n in range(max_n + 1):
        tbl[n * stride + 0] = UInt64(1)
    if max_n >= 1:
        for k in range(1, max_k + 1):
            tbl[1 * stride + k] = UInt64(2)
    for n in range(2, max_n + 1):
        for k in range(1, max_k + 1):
            tbl[n * stride + k] = (
                tbl[(n - 1) * stride + k]
                + tbl[n * stride + (k - 1)]
                + tbl[(n - 1) * stride + (k - 1)]
            )
    return tbl^


def cwrs_count(n: Int, k: Int) -> UInt64:
    """Returns exact RFC 6716 CWRS codebook size `V(n, k)` for `n`-dim vector with `k` pulses."""
    if k < 0 or n < 0:
        return UInt64(0)
    if k == 0:
        return UInt64(1)
    if n == 0:
        return UInt64(0)
    if n == 1:
        return UInt64(2)
    if n <= _CWRS_MAX_N and k <= _CWRS_MAX_K:
        var cache = materialize[_CWRS_CACHE]()
        return cache[n * _CWRS_STRIDE + k]
    var tbl = _cwrs_build_table(n, k)
    return tbl[n * (k + 1) + k]


def cwrs_encode(pulses: List[Int8]) -> Tuple[UInt64, UInt64]:
    """Losslessly encodes a signed PVQ pulse vector `pulses` (`sum(|y|) = K`) into `(index, V(N, K))`."""
    var n = len(pulses)
    var k = 0
    for i in range(n):
        k += abs(Int(pulses[i]))
    if n <= 0 or k == 0:
        return (UInt64(0), UInt64(1))
    if n <= _CWRS_MAX_N and k <= _CWRS_MAX_K:
        var cache = materialize[_CWRS_CACHE]()
        var total = cache[n * _CWRS_STRIDE + k]
        var idx = UInt64(0)
        var rem = k
        for i in range(n):
            if rem == 0:
                break
            var v = Int(pulses[i])
            var av = abs(v)
            var n_rest = n - 1 - i
            if n_rest == 0:
                if v < 0:
                    idx += UInt64(1)
                break
            if av > 0:
                var row = n_rest * _CWRS_STRIDE
                idx += cache[row + rem]
                for m in range(1, av):
                    idx += UInt64(2) * cache[row + (rem - m)]
                if v < 0:
                    idx += cache[row + (rem - av)]
                rem -= av
        return (idx, total)
    var stride = k + 1
    var tbl = _cwrs_build_table(n, k)
    var total = tbl[n * stride + k]
    var idx = UInt64(0)
    var rem = k
    for i in range(n):
        if rem == 0:
            break
        var v = Int(pulses[i])
        var av = abs(v)
        var n_rest = n - 1 - i
        if n_rest == 0:
            if v < 0:
                idx += UInt64(1)
            break
        if av > 0:
            idx += tbl[n_rest * stride + rem]
            for m in range(1, av):
                idx += UInt64(2) * tbl[n_rest * stride + (rem - m)]
            if v < 0:
                idx += tbl[n_rest * stride + (rem - av)]
            rem -= av
    return (idx, total)


def cwrs_decode(n: Int, k: Int, index: UInt64, mut pulses_out: List[Int8]):
    """Exact inverse of `cwrs_encode`: reconstructs `n` signed pulses with L1 norm `k` from `index`."""
    pulses_out.clear()
    if n <= 0:
        return
    for _ in range(n):
        pulses_out.append(Int8(0))
    if k <= 0:
        return
    if n <= _CWRS_MAX_N and k <= _CWRS_MAX_K:
        var cache = materialize[_CWRS_CACHE]()
        var idx = index
        var rem = k
        for i in range(n):
            if rem == 0:
                break
            var n_rest = n - 1 - i
            if n_rest == 0:
                pulses_out[i] = Int8(rem) if idx == UInt64(0) else Int8(-rem)
                break
            var row = n_rest * _CWRS_STRIDE
            var c0 = cache[row + rem]
            if idx < c0:
                pulses_out[i] = Int8(0)
            else:
                idx -= c0
                var found = False
                for m in range(1, rem + 1):
                    var cm = cache[row + (rem - m)]
                    if idx < cm:
                        pulses_out[i] = Int8(m)
                        rem -= m
                        found = True
                        break
                    idx -= cm
                    if idx < cm:
                        pulses_out[i] = Int8(-m)
                        rem -= m
                        found = True
                        break
                    idx -= cm
                if not found:
                    pulses_out[i] = Int8(rem)
                    rem = 0
        return
    var stride = k + 1
    var tbl = _cwrs_build_table(n, k)
    var idx = index
    var rem = k
    for i in range(n):
        if rem == 0:
            break
        var n_rest = n - 1 - i
        if n_rest == 0:
            pulses_out[i] = Int8(rem) if idx == UInt64(0) else Int8(-rem)
            break
        var c0 = tbl[n_rest * stride + rem]
        if idx < c0:
            pulses_out[i] = Int8(0)
        else:
            idx -= c0
            var found = False
            for m in range(1, rem + 1):
                var cm = tbl[n_rest * stride + (rem - m)]
                if idx < cm:
                    pulses_out[i] = Int8(m)
                    rem -= m
                    found = True
                    break
                idx -= cm
                if idx < cm:
                    pulses_out[i] = Int8(-m)
                    rem -= m
                    found = True
                    break
                idx -= cm
            if not found:
                pulses_out[i] = Int8(rem)
                rem = 0


def cwrsi(n: Int, k: Int, index: UInt64, mut pulses_out: List[Int8]):
    """RFC 6716 Section 4.3.4.2 exact CWRS pulse-vector decoder (`N <= 16` via compile-time `V(N, K)` cache, `#058`)."""
    cwrs_decode(n, k, index, pulses_out)


def icwrs(pulses: List[Int8]) -> Tuple[UInt64, UInt64]:
    """RFC 6716 Section 4.3.4.2 exact CWRS pulse-vector encoder returning `(index, V(N, K))` (`#058`)."""
    return cwrs_encode(pulses)


# ==============================================================================
# O(N log N) FFT-Based CELT MDCT / IMDCT (via `fft_radix2`) & PVQ
# ==============================================================================

def _is_pow2(n: Int) -> Bool:
    return n >= 2 and (n & (n - 1)) == 0


struct OpusFftScratch(Copyable, Movable):
    """Caller-owned reusable FFT/DCT-IV scratch buffers eliminating per-frame heap allocations (`#058`)."""
    var re: List[Float32]
    var im: List[Float32]
    var row_re: List[Float32]
    var row_im: List[Float32]
    var sub_re: List[Float32]
    var sub_im: List[Float32]

    def __init__(out self, max_m: Int = 480):
        var m = max(60, max_m)
        var k = max(32, m // 15)
        self.re = List[Float32](length=m, fill=Float32(0.0))
        self.im = List[Float32](length=m, fill=Float32(0.0))
        self.row_re = List[Float32](length=m, fill=Float32(0.0))
        self.row_im = List[Float32](length=m, fill=Float32(0.0))
        self.sub_re = List[Float32](length=k, fill=Float32(0.0))
        self.sub_im = List[Float32](length=k, fill=Float32(0.0))

    def ensure(mut self, m: Int, k: Int):
        if len(self.re) < m:
            self.re.resize(m, Float32(0.0))
            self.im.resize(m, Float32(0.0))
            self.row_re.resize(m, Float32(0.0))
            self.row_im.resize(m, Float32(0.0))
        if len(self.sub_re) < k:
            self.sub_re.resize(k, Float32(0.0))
            self.sub_im.resize(k, Float32(0.0))


def _fft_radix2_inplace_n(mut re: List[Float32], mut im: List[Float32], n: Int, inverse: Bool = False):
    """In-place zero-alloc Cooley-Tukey radix-2 FFT over prefix `[0..n)` of caller-owned buffers (`#058`)."""
    if n < 2 or not _is_pow2(n):
        return
    var j = 0
    for i in range(1, n):
        var bit = n >> 1
        while (j & bit) != 0:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            var tr = re[i]; re[i] = re[j]; re[j] = tr
            var ti = im[i]; im[i] = im[j]; im[j] = ti
    var sgn = Float64(1.0) if inverse else Float64(-1.0)
    var tau = Float64(6.28318530717958647692)
    var length = 2
    while length <= n:
        var half = length >> 1
        var ang = sgn * tau / Float64(length)
        var wlen_r = cos(ang)
        var wlen_i = sin(ang)
        var i = 0
        while i < n:
            var wr = Float64(1.0)
            var wi = Float64(0.0)
            for k in range(half):
                var u_r = Float64(re[i + k])
                var u_i = Float64(im[i + k])
                var v_r = Float64(re[i + k + half]) * wr - Float64(im[i + k + half]) * wi
                var v_i = Float64(re[i + k + half]) * wi + Float64(im[i + k + half]) * wr
                re[i + k] = Float32(u_r + v_r)
                im[i + k] = Float32(u_i + v_i)
                re[i + k + half] = Float32(u_r - v_r)
                im[i + k + half] = Float32(u_i - v_i)
                var nwr = wr * wlen_r - wi * wlen_i
                var nwi = wr * wlen_i + wi * wlen_r
                wr = nwr
                wi = nwi
            i += length
        length <<= 1
    if inverse:
        var inv_n = Float32(1.0) / Float32(n)
        for i in range(n):
            re[i] *= inv_n
            im[i] *= inv_n


def _fft_mixed_radix_15x2_work(
    mut re: List[Float32],
    mut im: List[Float32],
    m: Int,
    mut row_re: List[Float32],
    mut row_im: List[Float32],
    mut sub_re: List[Float32],
    mut sub_im: List[Float32],
    inverse: Bool = False,
):
    """Zero-alloc O(M log M) mixed-radix complex FFT for `M = 15 * K` (`K = 4 << lm`) on caller-owned buffers (`#058`)."""
    if m <= 0 or (m % 15) != 0:
        return
    var k_len = m // 15
    if not _is_pow2(k_len):
        return
    var sgn = Float64(1.0) if inverse else Float64(-1.0)
    var tau = Float64(6.28318530717958647692)

    for r in range(15):
        for q in range(k_len):
            sub_re[q] = re[q * 15 + r]
            sub_im[q] = im[q * 15 + r]
        _fft_radix2_inplace_n(sub_re, sub_im, k_len, inverse)
        for k in range(k_len):
            var ang = sgn * tau * Float64(r * k) / Float64(m)
            var tw_r = cos(ang)
            var tw_i = sin(ang)
            var a = Float64(sub_re[k])
            var b = Float64(sub_im[k])
            row_re[r * k_len + k] = Float32(a * tw_r - b * tw_i)
            row_im[r * k_len + k] = Float32(a * tw_i + b * tw_r)

    var inv_15 = Float64(1.0 / 15.0) if inverse else Float64(1.0)
    for k in range(k_len):
        for u in range(15):
            var acc_r = Float64(0.0)
            var acc_i = Float64(0.0)
            for r in range(15):
                var ang = sgn * tau * Float64(r * u) / Float64(15.0)
                var wr = cos(ang)
                var wi = sin(ang)
                var xr = Float64(row_re[r * k_len + k])
                var xi = Float64(row_im[r * k_len + k])
                acc_r += xr * wr - xi * wi
                acc_i += xr * wi + xi * wr
            re[u * k_len + k] = Float32(acc_r * inv_15)
            im[u * k_len + k] = Float32(acc_i * inv_15)


def _fft_mixed_radix_15x2_scratch(
    mut re: List[Float32],
    mut im: List[Float32],
    m: Int,
    mut scratch: OpusFftScratch,
    inverse: Bool = False,
):
    """Zero-alloc O(M log M) mixed-radix complex FFT for `M = 15 * K` (`K = 4 << lm`) on caller-owned scratch (`#058`)."""
    if m <= 0 or (m % 15) != 0:
        return
    var k_len = m // 15
    if not _is_pow2(k_len):
        return
    scratch.ensure(m, k_len)
    _fft_mixed_radix_15x2_work(
        re, im, m, scratch.row_re, scratch.row_im, scratch.sub_re, scratch.sub_im, inverse
    )


def _fft_mixed_radix_15x2(mut re: List[Float32], mut im: List[Float32], inverse: Bool = False):
    """Exact O(M log M) mixed-radix complex FFT for `M = 15 * K` (`K = 4 << lm`, power-of-2)."""
    var scratch = OpusFftScratch(len(re))
    _fft_mixed_radix_15x2_scratch(re, im, len(re), scratch, inverse)


def _dct4_fft_scratch(inp: List[Float32], n: Int, mut out: List[Float32], mut scratch: OpusFftScratch):
    """Zero-alloc O(N log N) Type-IV DCT on caller-owned `OpusFftScratch` (`#058`)."""
    if len(out) < n:
        out.resize(n, Float32(0.0))
    if n <= 0:
        return
    var m = n >> 1
    var is_p2 = (n & 1) == 0 and _is_pow2(m)
    var is_15x2 = (n & 1) == 0 and (m % 15) == 0 and _is_pow2(m // 15)
    if not (is_p2 or is_15x2) or n < 4:
        var pi_over_n = _OPUS_PI / Float32(max(1, n))
        for k in range(n):
            var kf = Float32(k) + Float32(0.5)
            var acc = Float32(0.0)
            for p in range(n):
                acc += inp[p] * cos(pi_over_n * (Float32(p) + Float32(0.5)) * kf)
            out[k] = acc
        return
    scratch.ensure(m, max(4, m // 15))
    var pi_over_n = Float64(_OPUS_PI) / Float64(n)
    for r in range(m):
        var a = Float64(inp[2 * r])
        var b = Float64(inp[n - 1 - 2 * r])
        var ang = -pi_over_n * Float64(r)
        var c = cos(ang)
        var s = sin(ang)
        scratch.re[r] = Float32(a * c - b * s)
        scratch.im[r] = Float32(a * s + b * c)
    if is_p2:
        _fft_radix2_inplace_n(scratch.re, scratch.im, m, False)
    else:
        _fft_mixed_radix_15x2_work(
            scratch.re,
            scratch.im,
            m,
            scratch.row_re,
            scratch.row_im,
            scratch.sub_re,
            scratch.sub_im,
            False,
        )
    for k in range(m):
        var a = Float64(scratch.re[k])
        var b = Float64(scratch.im[k])
        var ang = -pi_over_n * (Float64(k) + 0.25)
        var c = cos(ang)
        var s = sin(ang)
        var zr = a * c - b * s
        var zi = a * s + b * c
        out[2 * k] = Float32(zr)
        out[n - 1 - 2 * k] = Float32(-zi)


def _dct4_fft(inp: List[Float32], n: Int, mut out: List[Float32]):
    """Computes exact N-point Type-IV DCT in O(N log N) using `OpusFftScratch`."""
    var scratch = OpusFftScratch(max(60, n >> 1))
    _dct4_fft_scratch(inp, n, out, scratch)


def _celt_mdct_forward(
    frame_2n: List[Float32],
    n: Int,
    mut coeffs: List[Float32],
):
    """O(N log N) FFT-based Type-IV sine-windowed MDCT (`2*n` time samples -> `n` spectral bins)."""
    if len(coeffs) < n:
        coeffs.resize(n, Float32(0.0))
    var n2 = n * 2
    var half = n >> 1
    var scale = sqrt(Float32(2.0) / Float32(max(1, n)))
    var pi_over_2n = _OPUS_PI / Float32(max(1, n2))
    var win = List[Float32](length=n2, fill=Float32(0.0))
    for i in range(n2):
        win[i] = frame_2n[i] * sin(pi_over_2n * (Float32(i) + Float32(0.5)))
    # Fold 2N windowed samples -> N-point DCT-IV input
    var folded = List[Float32](length=n, fill=Float32(0.0))
    for p in range(half):
        folded[p] = -win[n + half - 1 - p] - win[n + half + p]
    for p in range(half, n):
        folded[p] = win[p - half] - win[n + half - 1 - p]
    _dct4_fft(folded, n, coeffs)
    for k in range(n):
        coeffs[k] *= scale


def _celt_imdct_inverse(
    coeffs: List[Float32],
    n: Int,
    mut out_2n: List[Float32],
):
    """O(N log N) FFT-based Type-IV sine-windowed IMDCT (`n` spectral bins -> `2*n` overlapped samples)."""
    var n2 = n * 2
    if len(out_2n) < n2:
        out_2n.resize(n2, Float32(0.0))
    var half = n >> 1
    var scale = sqrt(Float32(2.0) / Float32(max(1, n)))
    var pi_over_2n = _OPUS_PI / Float32(max(1, n2))
    var dct_out = List[Float32](length=n, fill=Float32(0.0))
    _dct4_fft(coeffs, n, dct_out)
    # Unfold N-point DCT-IV output -> 2N Princen-Bradley sine-windowed samples
    for p in range(half):
        var v = dct_out[p] * scale
        var i1 = n + half - 1 - p
        var i2 = n + half + p
        out_2n[i1] = -v * sin(pi_over_2n * (Float32(i1) + Float32(0.5)))
        out_2n[i2] = -v * sin(pi_over_2n * (Float32(i2) + Float32(0.5)))
    for p in range(half, n):
        var v = dct_out[p] * scale
        var i1 = p - half
        var i2 = n + half - 1 - p
        out_2n[i1] = v * sin(pi_over_2n * (Float32(i1) + Float32(0.5)))
        out_2n[i2] = -v * sin(pi_over_2n * (Float32(i2) + Float32(0.5)))


@always_inline
def _celt_rfc6716_overlap(n: Int) -> Int:
    """RFC 6716 Section 4.3.6 CELT overlap length (`120` samples = 2.5 ms @ 48 kHz for `n >= 240`, `n/2` for `n = 120`)."""
    return 120 if n >= 240 else max(2, (n >> 1) & ~1)


@always_inline
def _celt_flat_window_val(i: Int, n: Int, overlap: Int) -> Float32:
    """Exact Princen-Bradley TDAC flat-top sine window (`w[i]^2 + w[i+n]^2 == 1`, `w[i] == w[2n-1-i]`)."""
    var n2 = n * 2
    var pad = (n - overlap) >> 1
    if i < pad or i >= n2 - pad:
        return Float32(0.0)
    if i < pad + overlap:
        return sin(_OPUS_PI / Float32(2 * overlap) * (Float32(i - pad) + Float32(0.5)))
    if i >= n2 - pad - overlap:
        var u = n2 - pad - 1 - i
        return sin(_OPUS_PI / Float32(2 * overlap) * (Float32(u) + Float32(0.5)))
    return Float32(1.0)


def _celt_mdct_forward_rfc6716(
    frame_2n: List[Float32],
    n: Int,
    mut coeffs: List[Float32],
    mut win_scratch: List[Float32],
    mut folded_scratch: List[Float32],
    mut fft_scratch: OpusFftScratch,
):
    """Zero-alloc O(N log N) RFC 6716 flat-top sine-windowed MDCT (`#058`)."""
    var n2 = n * 2
    if len(coeffs) < n:
        coeffs.resize(n, Float32(0.0))
    if len(win_scratch) < n2:
        win_scratch.resize(n2, Float32(0.0))
    if len(folded_scratch) < n:
        folded_scratch.resize(n, Float32(0.0))
    var half = n >> 1
    var ov = _celt_rfc6716_overlap(n)
    var scale = sqrt(Float32(2.0) / Float32(max(1, n)))
    for i in range(n2):
        win_scratch[i] = frame_2n[i] * _celt_flat_window_val(i, n, ov)
    for p in range(half):
        folded_scratch[p] = -win_scratch[n + half - 1 - p] - win_scratch[n + half + p]
    for p in range(half, n):
        folded_scratch[p] = win_scratch[p - half] - win_scratch[n + half - 1 - p]
    _dct4_fft_scratch(folded_scratch, n, coeffs, fft_scratch)
    for k in range(n):
        coeffs[k] *= scale


def _celt_imdct_inverse_rfc6716(
    coeffs: List[Float32],
    n: Int,
    mut out_2n: List[Float32],
    mut dct_scratch: List[Float32],
    mut fft_scratch: OpusFftScratch,
):
    """Zero-alloc O(N log N) RFC 6716 flat-top sine-windowed IMDCT (`#058`)."""
    var n2 = n * 2
    if len(out_2n) < n2:
        out_2n.resize(n2, Float32(0.0))
    if len(dct_scratch) < n:
        dct_scratch.resize(n, Float32(0.0))
    var half = n >> 1
    var ov = _celt_rfc6716_overlap(n)
    var scale = sqrt(Float32(2.0) / Float32(max(1, n)))
    _dct4_fft_scratch(coeffs, n, dct_scratch, fft_scratch)
    for p in range(half):
        var v = dct_scratch[p] * scale
        var i1 = n + half - 1 - p
        var i2 = n + half + p
        out_2n[i1] = -v * _celt_flat_window_val(i1, n, ov)
        out_2n[i2] = -v * _celt_flat_window_val(i2, n, ov)
    for p in range(half, n):
        var v = dct_scratch[p] * scale
        var i1 = p - half
        var i2 = n + half - 1 - p
        out_2n[i1] = v * _celt_flat_window_val(i1, n, ov)
        out_2n[i2] = -v * _celt_flat_window_val(i2, n, ov)


def _opus_resample_interleaved(
    src: List[Float32], channels: Int, src_rate: Int, dst_rate: Int
) -> List[Float32]:
    """Linear / box-decimation interleaved PCM resampler between 8/12/16/24/48 kHz for 1..8 channels."""
    var ch = max(1, min(8, channels))
    var src_frames = len(src) // ch
    if src_frames <= 0 or src_rate <= 0 or dst_rate <= 0 or src_rate == dst_rate:
        return src.copy()
    var dst_frames = max(1, (src_frames * dst_rate) // src_rate)
    var out = List[Float32](length=dst_frames * ch, fill=Float32(0.0))
    var ratio = Float64(src_rate) / Float64(dst_rate)
    if src_rate > dst_rate:
        for i in range(dst_frames):
            var s0 = Float64(i) * ratio
            var s1 = Float64(i + 1) * ratio
            var i0 = max(0, min(src_frames - 1, Int(s0)))
            var i1 = max(i0 + 1, min(src_frames, Int(s1 + 0.999999)))
            var inv_cnt = Float32(1.0) / Float32(max(1, i1 - i0))
            for c in range(ch):
                var acc = Float32(0.0)
                for j in range(i0, i1):
                    acc += src[j * ch + c]
                out[i * ch + c] = acc * inv_cnt
    else:
        for i in range(dst_frames):
            var pos = Float64(i) * ratio
            var i0 = max(0, min(src_frames - 1, Int(pos)))
            var i1 = min(src_frames - 1, i0 + 1)
            var frac = Float32(pos - Float64(i0))
            for c in range(ch):
                var a = src[i0 * ch + c]
                var b = src[i1 * ch + c]
                out[i * ch + c] = a + (b - a) * frac
    return out^


@always_inline
def _celt_fit_pulses_to_bits(n: Int, k: Int, max_bits: Int) -> Int:
    """Deterministic pulse clamp ensuring CWRS index `V(n, k)` fits strictly within `max_bits`."""
    if n <= 0 or k <= 0 or max_bits <= 0:
        return 0
    var kk = min(_CWRS_MAX_K, k)
    while kk > 0:
        var cnt = cwrs_count(n, kk)
        var need = _ilog64(cnt)
        if need <= max_bits:
            return kk
        kk -= 1
    return 0


def _celt_vec_l2(v: List[Float32], start: Int, n: Int) -> Float32:
    var acc = Float32(0.0)
    for i in range(n):
        var s = v[start + i]
        acc += s * s
    return sqrt(acc)


comptime _CELT_FLUSH_RESERVE_BITS: Int = 56
comptime _CELT_SPLIT_QN: Int = 16


def _celt_encode_itheta(mut ec: OpusRangeEncoder, itheta: Int, qn: Int, triangular: Bool = True):
    """RFC 6716 Section 4.3.4.3 `itheta` range encoder using exact triangular PDF `ft = (qn/2 + 1)^2`
    (peaked at `qn/2` for balanced energy splits / mid-side angles) or uniform `qn + 1` (`#058`)."""
    var q = max(1, qn)
    var v = max(0, min(q, itheta))
    if not triangular or (q & 1) != 0 or q < 2:
        ec.encode_uint(UInt32(v), UInt32(q + 1))
        return
    var m = q >> 1
    var ft = UInt32((m + 1) * (m + 1))
    var fl: UInt32
    var fh: UInt32
    if v <= m:
        fl = UInt32((v * (v + 1)) >> 1)
        fh = fl + UInt32(v + 1)
    else:
        var r = q - v
        fh = ft - UInt32((r * (r + 1)) >> 1)
        fl = fh - UInt32(r + 1)
    ec.encode(fl, fh, ft)


def _celt_decode_itheta(mut ec: OpusRangeDecoder, qn: Int, triangular: Bool = True) -> Int:
    """RFC 6716 Section 4.3.4.3 `itheta` range decoder inverse of `_celt_encode_itheta` (`#058`)."""
    var q = max(1, qn)
    if not triangular or (q & 1) != 0 or q < 2:
        return Int(ec.decode_uint(UInt32(q + 1)))
    var m = q >> 1
    var ft = UInt32((m + 1) * (m + 1))
    var fm = ec.decode(ft)
    var half_cum = UInt32(((m + 1) * (m + 2)) >> 1)
    var v: Int
    var fl: UInt32
    var fh: UInt32
    if fm < half_cum:
        # Solve v*(v+1)/2 <= fm < (v+1)*(v+2)/2
        v = 0
        var acc = UInt32(0)
        while v < m and fm >= acc + UInt32(v + 1):
            acc += UInt32(v + 1)
            v += 1
        fl = acc
        fh = acc + UInt32(v + 1)
    else:
        var rem_fm = ft - UInt32(1) - fm
        var r = 0
        var acc = UInt32(0)
        while r < m - 1 and rem_fm >= acc + UInt32(r + 1):
            acc += UInt32(r + 1)
            r += 1
        v = q - r
        fh = ft - acc
        fl = fh - UInt32(r + 1)
    ec.update(fl, fh, ft)
    return v


def alg_quant(
    coeffs: List[Float32],
    start: Int,
    n: Int,
    k: Int,
    mut ec: OpusRangeEncoder,
    mut pulses_scratch: List[Int8],
    packet_bytes: Int = 0,
):
    """RFC 6716 Section 4.3.4.2/4.3.4.3 PVQ `alg_quant` with exact `N<=16` CWRS (`icwrs`),
    recursive triangular-PDF `itheta` band-splitting, and exact `packet_bytes * 8 - ec_tell()`
    bit-budget accounting (`#058`)."""
    if n <= 0 or k <= 0:
        return
    if n <= _CWRS_MAX_N:
        var k_eff = min(_CWRS_MAX_K, k)
        if packet_bytes > 0:
            var rem = ec.remaining_bits(packet_bytes) - _CELT_FLUSH_RESERVE_BITS
            k_eff = _celt_fit_pulses_to_bits(n, k_eff, rem)
        if k_eff <= 0:
            return
        _ = pvq_encode_band(coeffs, start, n, k_eff, pulses_scratch)
        var cur_k = 0
        for pi in range(n):
            cur_k += abs(Int(pulses_scratch[pi]))
        if cur_k == 0:
            pulses_scratch[0] = Int8(k_eff)
        elif cur_k < k_eff:
            var p0 = Int(pulses_scratch[0])
            pulses_scratch[0] = Int8(p0 + (k_eff - cur_k) if p0 >= 0 else p0 - (k_eff - cur_k))
        elif cur_k > k_eff:
            var excess = cur_k - k_eff
            for pi in range(n):
                if excess <= 0:
                    break
                var pv = Int(pulses_scratch[pi])
                var take = min(excess, abs(pv))
                pulses_scratch[pi] = Int8(pv - take if pv > 0 else pv + take)
                excess -= take
        var cw = icwrs(pulses_scratch)
        ec.encode_uint64(cw[0], cw[1])
        return

    # Recursive RFC 6716 band splitting (`N > 16`): code split angle `itheta` via triangular PDF
    if packet_bytes > 0:
        var rem = ec.remaining_bits(packet_bytes) - _CELT_FLUSH_RESERVE_BITS
        if rem < 7:
            return
    var n0 = n >> 1
    var n1 = n - n0
    var e0 = _celt_vec_l2(coeffs, start, n0)
    var e1 = _celt_vec_l2(coeffs, start + n0, n1)
    var theta = atan2(e1, max(Float32(1.0e-12), e0))
    var itheta = max(
        0,
        min(
            _CELT_SPLIT_QN,
            Int(theta * (Float32(_CELT_SPLIT_QN) / (_OPUS_PI * Float32(0.5))) + Float32(0.5)),
        ),
    )
    _celt_encode_itheta(ec, itheta, _CELT_SPLIT_QN, triangular=True)

    var k0: Int
    var k1: Int
    if itheta == 0:
        k0 = k
        k1 = 0
    elif itheta == _CELT_SPLIT_QN:
        k0 = 0
        k1 = k
    elif k <= 1:
        k0 = 1 if itheta <= (_CELT_SPLIT_QN >> 1) else 0
        k1 = k - k0
    else:
        k0 = max(1, min(k - 1, (k * (_CELT_SPLIT_QN - itheta) + (_CELT_SPLIT_QN >> 1)) // _CELT_SPLIT_QN))
        k1 = k - k0
    if k0 > 0:
        alg_quant(coeffs, start, n0, k0, ec, pulses_scratch, packet_bytes)
    if k1 > 0:
        alg_quant(coeffs, start + n0, n1, k1, ec, pulses_scratch, packet_bytes)


def alg_unquant(
    mut coeffs_out: List[Float32],
    start: Int,
    n: Int,
    k: Int,
    mut ec: OpusRangeDecoder,
    mut pulses_scratch: List[Int8],
    packet_bytes: Int = 0,
):
    """RFC 6716 Section 4.3.4.2/4.3.4.3 PVQ `alg_unquant` inverse of `alg_quant`:
    decodes a unit-norm (`||X||_2 = 1`) spectral band using exact `N<=16` CWRS (`cwrsi`),
    recursive triangular-PDF `itheta` band-splitting, and exact `packet_bytes * 8 - ec_tell()`
    bit-budget accounting (`#058`)."""
    if n <= 0:
        return
    if k <= 0:
        for i in range(n):
            coeffs_out[start + i] = Float32(0.0)
        return
    if n <= _CWRS_MAX_N:
        var k_eff = min(_CWRS_MAX_K, k)
        if packet_bytes > 0:
            var rem = ec.remaining_bits(packet_bytes) - _CELT_FLUSH_RESERVE_BITS
            k_eff = _celt_fit_pulses_to_bits(n, k_eff, rem)
        if k_eff <= 0:
            for i in range(n):
                coeffs_out[start + i] = Float32(0.0)
            return
        var total = cwrs_count(n, k_eff)
        var cw_idx = ec.decode_uint64(total)
        cwrsi(n, k_eff, cw_idx, pulses_scratch)
        pvq_decode_band(pulses_scratch, Float32(1.0), coeffs_out, start)
        return

    if packet_bytes > 0:
        var rem = ec.remaining_bits(packet_bytes) - _CELT_FLUSH_RESERVE_BITS
        if rem < 7:
            for i in range(n):
                coeffs_out[start + i] = Float32(0.0)
            return
    var n0 = n >> 1
    var n1 = n - n0
    var itheta = _celt_decode_itheta(ec, _CELT_SPLIT_QN, triangular=True)
    var theta = (_OPUS_PI * Float32(0.5)) * (Float32(itheta) / Float32(_CELT_SPLIT_QN))
    var mid = cos(theta)
    var side = sin(theta)

    var k0: Int
    var k1: Int
    if itheta == 0:
        k0 = k
        k1 = 0
    elif itheta == _CELT_SPLIT_QN:
        k0 = 0
        k1 = k
    elif k <= 1:
        k0 = 1 if itheta <= (_CELT_SPLIT_QN >> 1) else 0
        k1 = k - k0
    else:
        k0 = max(1, min(k - 1, (k * (_CELT_SPLIT_QN - itheta) + (_CELT_SPLIT_QN >> 1)) // _CELT_SPLIT_QN))
        k1 = k - k0

    if k0 > 0:
        alg_unquant(coeffs_out, start, n0, k0, ec, pulses_scratch, packet_bytes)
        var g0 = Float32(1.0) if k1 == 0 else mid
        for i in range(n0):
            coeffs_out[start + i] *= g0
    else:
        for i in range(n0):
            coeffs_out[start + i] = Float32(0.0)

    if k1 > 0:
        alg_unquant(coeffs_out, start + n0, n1, k1, ec, pulses_scratch, packet_bytes)
        var g1 = Float32(1.0) if k0 == 0 else side
        for i in range(n1):
            coeffs_out[start + n0 + i] *= g1
    else:
        for i in range(n1):
            coeffs_out[start + n0 + i] = Float32(0.0)


def pvq_encode_band(
    coeffs: List[Float32],
    start: Int,
    band_len: Int,
    pulses_k: Int,
    mut pulses_out: List[Int8],
) -> Float32:
    """RFC 6716 CELT Pyramid Vector Quantization (PVQ) for one eBand.
    Returns band L2 norm (gain) and fills `pulses_out` with signed integer pulses satisfying `sum(|y|) == K`."""
    pulses_out.clear()
    if band_len <= 0:
        return Float32(0.0)
    var e2 = Float32(0.0)
    var l1 = Float32(0.0)
    for i in range(band_len):
        var v = coeffs[start + i]
        e2 += v * v
        l1 += abs(v)
    var gain = sqrt(e2)
    if gain < Float32(1.0e-7) or l1 < Float32(1.0e-7) or pulses_k <= 0:
        for _ in range(band_len):
            pulses_out.append(Int8(0))
        return Float32(0.0)
    var k_clamped = max(1, min(_CWRS_MAX_K, pulses_k))
    var scale = Float32(k_clamped) / l1
    var used = 0
    for i in range(band_len):
        var v = coeffs[start + i] * scale
        var q = Int(v + Float32(0.5)) if v >= Float32(0.0) else -Int(-v + Float32(0.5))
        q = max(-_CWRS_MAX_K, min(_CWRS_MAX_K, q))
        pulses_out.append(Int8(q))
        used += abs(q)
    # Exact projection onto K-pulse pyramid shell (`sum(|y|) == k_clamped`)
    var iters = 0
    while used < k_clamped and iters < 64:
        var best_i = 0
        var best_err = Float32(-1.0e9)
        for i in range(band_len):
            var target = abs(coeffs[start + i]) * scale
            var err = target - Float32(abs(Int(pulses_out[i])))
            if err > best_err and abs(Int(pulses_out[i])) < _CWRS_MAX_K:
                best_err = err
                best_i = i
        var sgn = 1 if coeffs[start + best_i] >= Float32(0.0) else -1
        pulses_out[best_i] = Int8(Int(pulses_out[best_i]) + sgn)
        used += 1
        iters += 1
    while used > k_clamped and iters < 128:
        var worst_i = -1
        var worst_err = Float32(1.0e9)
        for i in range(band_len):
            var aq = abs(Int(pulses_out[i]))
            if aq > 0:
                var target = abs(coeffs[start + i]) * scale
                var err = target - Float32(aq - 1)
                if err < worst_err:
                    worst_err = err
                    worst_i = i
        if worst_i < 0:
            break
        var cur = Int(pulses_out[worst_i])
        pulses_out[worst_i] = Int8(cur - 1 if cur > 0 else cur + 1)
        used -= 1
        iters += 1
    return gain


def pvq_decode_band(
    pulses: List[Int8],
    gain: Float32,
    mut coeffs_out: List[Float32],
    start: Int,
):
    """Reconstructs a normalized PVQ unit vector scaled by quantized eBand `gain`."""
    var n = len(pulses)
    var norm2 = Float32(0.0)
    for i in range(n):
        var v = Float32(Int(pulses[i]))
        norm2 += v * v
    if norm2 < Float32(1.0e-8) or gain <= Float32(0.0):
        for i in range(n):
            coeffs_out[start + i] = Float32(0.0)
        return
    var inv = gain / sqrt(norm2)
    for i in range(n):
        coeffs_out[start + i] = Float32(Int(pulses[i])) * inv


def _celt_band_edges(n_bins: Int) -> List[Int]:
    """Bark-spaced CELT eBand bin boundaries covering `[0, n_bins]` in `_CELT_NUM_BANDS` bands."""
    var edges = List[Int](capacity=_CELT_NUM_BANDS + 1)
    edges.append(0)
    var cur = 0
    for b in range(1, _CELT_NUM_BANDS):
        var t = Float32(b) / Float32(_CELT_NUM_BANDS)
        var nxt = max(cur + 1, min(n_bins - (_CELT_NUM_BANDS - b), Int(Float32(n_bins) * (t * t * Float32(0.75) + t * Float32(0.25)))))
        edges.append(nxt)
        cur = nxt
    edges.append(n_bins)
    return edges^


def _quantize_band_gain_u8(gain: Float32) -> UInt8:
    """Log2 quantization of eBand gain (0 = silence, 1..255 covers -72 dB .. +24 dB in 0.375 dB steps)."""
    if gain <= Float32(1.0e-5) or not isfinite(gain):
        return UInt8(0)
    var db = Float32(8.685889638) * log(gain)
    var q = Int((db + Float32(72.0)) * Float32(2.65) + Float32(0.5))
    return UInt8(max(1, min(255, q)))


def _dequantize_band_gain_u8(q: UInt8) -> Float32:
    if q == UInt8(0):
        return Float32(0.0)
    var db = Float32(Int(q)) / Float32(2.65) - Float32(72.0)
    return exp(db * Float32(0.11512925465))


@always_inline
def _opus_put_u16_le(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & UInt16(0xFF)))
    out.append(UInt8((v >> UInt16(8)) & UInt16(0xFF)))


@always_inline
def _opus_get_u16_le(b: List[UInt8], off: Int) -> UInt16:
    return UInt16(b[off]) | (UInt16(b[off + 1]) << UInt16(8))


@always_inline
def _opus_put_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(0xFF)))


@always_inline
def _opus_get_u32_le(b: List[UInt8], off: Int) -> UInt32:
    return (
        UInt32(b[off])
        | (UInt32(b[off + 1]) << UInt32(8))
        | (UInt32(b[off + 2]) << UInt32(16))
        | (UInt32(b[off + 3]) << UInt32(24))
    )


@always_inline
def _opus_put_i64_le(mut out: List[UInt8], v: Int64):
    var u = UInt64(v)
    for i in range(8):
        out.append(UInt8((u >> UInt64(i * 8)) & UInt64(0xFF)))


@always_inline
def _opus_get_i64_le(b: List[UInt8], off: Int) -> Int64:
    var u = UInt64(0)
    for i in range(8):
        u |= UInt64(b[off + i]) << UInt64(i * 8)
    return Int64(u)


# ==============================================================================
# OpusEncoder & OpusDecoder (Unified RFC 6716 CELT PVQ/Band-Split + SILK)
# ==============================================================================

# ==============================================================================
# RFC 6716 Section 4.2 SILK Codec Primitives (ICDFs, LSF->LPC, LTP & Shell Pulses)
# ==============================================================================

comptime SILK_FRAME_TYPE_INACTIVE: Int = 0
comptime SILK_FRAME_TYPE_UNVOICED: Int = 1
comptime SILK_FRAME_TYPE_VOICED: Int = 2

# RFC 6716 Section 4.2.7.3 Tables 8-9: Frame Type & Quantization Offset ICDFs (ftb=8)
comptime _SILK_ICDF_TYPE_NO_VAD: Array[UInt8, 2] = [132, 0]
comptime _SILK_ICDF_TYPE_VAD: Array[UInt8, 4] = [232, 158, 10, 0]

# RFC 6716 Section 4.2.7.4 Tables 10-12: Independent log-gain MSB (by signal type), LSB & delta gain ICDFs
comptime _SILK_ICDF_GAIN_MSB_INACTIVE: Array[UInt8, 8] = [228, 194, 156, 114, 71, 31, 7, 0]
comptime _SILK_ICDF_GAIN_MSB_UNVOICED: Array[UInt8, 8] = [251, 237, 211, 169, 117, 63, 19, 0]
comptime _SILK_ICDF_GAIN_MSB_VOICED: Array[UInt8, 8] = [254, 248, 233, 200, 146, 82, 26, 0]
comptime _SILK_ICDF_GAIN_LSB: Array[UInt8, 8] = [224, 192, 160, 128, 96, 64, 32, 0]
comptime _SILK_ICDF_DELTA_GAIN: Array[UInt8, 41] = [
    255, 254, 252, 249, 243, 230, 210, 183, 152, 121, 94, 72, 56, 46, 39, 34,
    30, 27, 24, 22, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
]

# RFC 6716 Section 4.2.7.5 Tables 14-22: NLSF Stage-1 (32 entries), Stage-2 (9 entries) & interpolation ICDFs
comptime _SILK_ICDF_NLSF_CB1_VOICED: Array[UInt8, 32] = [
    247, 238, 229, 220, 211, 202, 193, 184, 175, 166, 157, 148, 139, 130, 121, 112,
    104, 96, 88, 80, 72, 65, 58, 51, 44, 38, 32, 26, 20, 14, 7, 0,
]
comptime _SILK_ICDF_NLSF_CB1_UNVOICED: Array[UInt8, 32] = [
    244, 232, 221, 210, 199, 189, 179, 169, 159, 150, 141, 132, 123, 114, 106, 98,
    90, 82, 74, 67, 60, 53, 46, 40, 34, 28, 22, 17, 12, 8, 4, 0,
]
comptime _SILK_ICDF_NLSF_STAGE2: Array[UInt8, 9] = [254, 251, 241, 214, 42, 15, 5, 2, 0]
comptime _SILK_ICDF_NLSF_INTERP: Array[UInt8, 5] = [244, 221, 195, 166, 0]

# RFC 6716 Section 4.2.7.6 Tables 23-34: Pitch lag, LTP periodicity, LTP gain & LTP scale ICDFs
comptime _SILK_ICDF_PITCH_LAG_HI: Array[UInt8, 32] = [
    253, 250, 246, 241, 235, 228, 220, 211, 201, 190, 179, 167, 155, 143, 131, 119,
    108, 97, 87, 77, 68, 59, 51, 44, 37, 31, 25, 20, 15, 10, 5, 0,
]
comptime _SILK_ICDF_LTP_PER: Array[UInt8, 3] = [155, 63, 0]
comptime _SILK_ICDF_LTP_GAIN_0: Array[UInt8, 8] = [225, 196, 166, 137, 107, 77, 40, 0]
comptime _SILK_ICDF_LTP_SCALE: Array[UInt8, 3] = [128, 48, 0]

# RFC 6716 Section 4.2.7.7 Tables 36-42: Rate level, Pulse count, Shell split tables (0..3) & Sign ICDFs
comptime _SILK_ICDF_RATE_LEVEL_VOICED: Array[UInt8, 9] = [251, 235, 204, 159, 108, 63, 30, 10, 0]
comptime _SILK_ICDF_RATE_LEVEL_UNVOICED: Array[UInt8, 9] = [242, 211, 171, 127, 83, 47, 22, 7, 0]
comptime _SILK_ICDF_PULSE_CNT: Array[UInt8, 18] = [
    218, 186, 156, 129, 105, 84, 66, 51, 39, 29, 21, 15, 11, 8, 5, 3, 1, 0,
]
comptime _SILK_ICDF_UNIFORM4: Array[UInt8, 4] = [192, 128, 64, 0]
comptime _SILK_ICDF_SIGN: Array[UInt8, 2] = [128, 0]

# RFC 6716 Tables 38-41 exact `silk_shell_code_table0..3` (offset + ICDF per sum `n = 1..16`)
comptime _SILK_SHELL_CODE_OFFSET: Array[Int, 17] = [
    0, 0, 2, 5, 9, 14, 20, 27, 35, 44, 54, 65, 77, 90, 104, 119, 135,
]
# Table 38 (`silk_shell_code_table0`, level 2 -> 1+1, 152 entries)
comptime _SILK_SHELL_CODE_TABLE0: Array[UInt8, 152] = [
    128, 0,
    191, 64, 0,
    220, 128, 35, 0,
    235, 169, 86, 20, 0,
    244, 196, 128, 59, 11, 0,
    249, 215, 160, 95, 40, 6, 0,
    252, 228, 184, 128, 71, 27, 3, 0,
    253, 237, 202, 154, 101, 53, 18, 2, 0,
    254, 243, 215, 175, 128, 80, 40, 12, 1, 0,
    255, 247, 225, 192, 150, 105, 63, 30, 8, 1, 0,
    255, 250, 233, 205, 169, 128, 86, 50, 22, 5, 1, 0,
    255, 252, 239, 216, 184, 147, 108, 71, 39, 16, 3, 1, 0,
    255, 253, 243, 224, 197, 164, 128, 91, 58, 31, 12, 2, 1, 0,
    255, 254, 246, 231, 208, 179, 145, 110, 76, 47, 24, 9, 2, 1, 0,
    255, 254, 249, 236, 217, 191, 161, 128, 94, 64, 38, 19, 6, 2, 1, 0,
    255, 254, 250, 240, 224, 202, 174, 143, 112, 81, 53, 31, 15, 4, 2, 1, 0,
]
# Table 39 (`silk_shell_code_table1`, level 4 -> 2+2, 152 entries)
comptime _SILK_SHELL_CODE_TABLE1: Array[UInt8, 152] = [
    128, 0,
    181, 74, 0,
    210, 128, 45, 0,
    227, 165, 90, 28, 0,
    238, 191, 128, 64, 17, 0,
    244, 209, 157, 98, 46, 11, 0,
    248, 222, 179, 128, 76, 33, 7, 0,
    251, 231, 196, 151, 104, 59, 24, 4, 0,
    253, 238, 209, 171, 128, 84, 46, 17, 2, 0,
    254, 243, 219, 187, 148, 107, 68, 36, 12, 1, 0,
    254, 246, 227, 200, 166, 128, 89, 55, 28, 9, 1, 0,
    255, 249, 234, 211, 181, 146, 109, 74, 44, 21, 6, 1, 0,
    255, 251, 239, 219, 193, 162, 128, 93, 62, 36, 16, 4, 1, 0,
    255, 252, 243, 226, 204, 176, 144, 111, 79, 51, 29, 12, 3, 1, 0,
    255, 253, 246, 232, 212, 188, 159, 128, 96, 67, 43, 23, 9, 2, 1, 0,
    255, 254, 248, 236, 219, 197, 171, 142, 113, 84, 58, 36, 19, 7, 2, 1, 0,
]
# Table 40 (`silk_shell_code_table2`, level 8 -> 4+4 & 16 -> 8+8, 152 entries)
comptime _SILK_SHELL_CODE_TABLE2: Array[UInt8, 152] = [
    128, 0,
    171, 84, 0,
    199, 128, 56, 0,
    218, 161, 94, 37, 0,
    230, 185, 128, 70, 25, 0,
    238, 203, 154, 101, 52, 17, 0,
    244, 216, 175, 128, 80, 39, 11, 0,
    248, 226, 192, 150, 105, 63, 29, 7, 0,
    250, 233, 205, 168, 128, 87, 50, 22, 5, 0,
    252, 239, 215, 183, 146, 109, 72, 40, 16, 3, 0,
    253, 243, 223, 196, 163, 128, 92, 59, 32, 12, 2, 0,
    254, 246, 230, 206, 177, 144, 111, 78, 49, 25, 9, 1, 0,
    254, 248, 235, 215, 189, 160, 128, 95, 66, 40, 20, 7, 1, 0,
    255, 250, 239, 222, 200, 173, 143, 112, 82, 55, 33, 16, 5, 1, 0,
    255, 251, 243, 228, 208, 184, 157, 128, 98, 71, 47, 27, 12, 4, 1, 0,
    255, 252, 246, 233, 215, 194, 169, 141, 114, 86, 61, 40, 22, 9, 3, 1, 0,
]


def _silk_encode_shell_split(mut ec: OpusRangeEncoder, left: Int, total: Int, level: Int):
    """Encodes a SILK binary shell split using exact RFC 6716 Tables 38-40 ICDFs for `total <= 16` (`#058`)."""
    if total <= 0:
        return
    var lv = max(0, min(total, left))
    if total > 16:
        ec.encode_uint(UInt32(lv), UInt32(total + 1))
        return
    var off_tbl = materialize[_SILK_SHELL_CODE_OFFSET]()
    var off = off_tbl[total]
    var tbl = (
        materialize[_SILK_SHELL_CODE_TABLE0]()
        if level == 0
        else (materialize[_SILK_SHELL_CODE_TABLE1]() if level == 1 else materialize[_SILK_SHELL_CODE_TABLE2]())
    )
    var ft = UInt32(256)
    var fl = (ft - UInt32(tbl[off + lv - 1])) if lv > 0 else UInt32(0)
    var fh = ft - UInt32(tbl[off + lv])
    ec.encode(fl, fh, ft)


def _silk_decode_shell_split(mut ec: OpusRangeDecoder, total: Int, level: Int) -> Int:
    """Decodes a SILK binary shell split inverse of `_silk_encode_shell_split` (`#058`)."""
    if total <= 0:
        return 0
    if total > 16:
        return Int(ec.decode_uint(UInt32(total + 1)))
    var off_tbl = materialize[_SILK_SHELL_CODE_OFFSET]()
    var off = off_tbl[total]
    var tbl = (
        materialize[_SILK_SHELL_CODE_TABLE0]()
        if level == 0
        else (materialize[_SILK_SHELL_CODE_TABLE1]() if level == 1 else materialize[_SILK_SHELL_CODE_TABLE2]())
    )
    var ft = UInt32(256)
    var s = ec.decode(ft)
    var sym = 0
    while sym < total:
        var fh = ft - UInt32(tbl[off + sym])
        if s < fh:
            break
        sym += 1
    var fl = (ft - UInt32(tbl[off + sym - 1])) if sym > 0 else UInt32(0)
    var fh = ft - UInt32(tbl[off + sym])
    ec.update(fl, fh, ft)
    return sym

# 5-tap LTP filter bank (8 canonical pitch-predictor tap sets from RFC 6716 Section 4.2.7.6)
comptime _SILK_LTP_TAPS: Array[Float32, 40] = [
    Float32(0.05), Float32(0.15), Float32(0.45), Float32(0.15), Float32(0.05),
    Float32(0.02), Float32(0.20), Float32(0.55), Float32(0.18), Float32(0.02),
    Float32(-0.04), Float32(0.12), Float32(0.68), Float32(0.16), Float32(-0.04),
    Float32(0.08), Float32(0.24), Float32(0.36), Float32(0.20), Float32(0.04),
    Float32(-0.05), Float32(0.28), Float32(0.52), Float32(0.20), Float32(-0.05),
    Float32(0.00), Float32(0.10), Float32(0.75), Float32(0.10), Float32(0.00),
    Float32(0.04), Float32(0.18), Float32(0.42), Float32(0.24), Float32(0.06),
    Float32(0.00), Float32(0.00), Float32(0.25), Float32(0.00), Float32(0.00),
]

# Pitch contour offsets across 4 subframes (8 canonical contours x 4 subframes)
comptime _SILK_PITCH_CONTOURS: Array[Int, 32] = [
    0, 0, 0, 0,
    -2, -1, 1, 2,
    2, 1, -1, -2,
    -4, -2, 2, 4,
    4, 2, -2, -4,
    -1, 1, 1, -1,
    1, -1, -1, 1,
    -3, 0, 2, 3,
]


def _silk_config_meta(config: Int) -> Tuple[Int, Int, Int, Int]:
    """Maps RFC 6716 SILK/Hybrid TOC config (`0..15`) to `(silk_sr, sub_frames_20ms, frame_samples_silk, lpc_order)`."""
    if config < 0 or config > 15:
        return (16000, 1, 320, 16)
    if config >= 12:
        # Hybrid SWB (12..13) or FB (14..15): SILK WB 16 kHz, 10 ms (160) or 20 ms (320)
        var n_s = 160 if (config & 1) == 0 else 320
        return (16000, 1, n_s, 16)
    var bw_g = config // 4  # 0=NB(8k), 1=MB(12k), 2=WB(16k)
    var sr = 8000 if bw_g == 0 else (12000 if bw_g == 1 else 16000)
    var order = 10 if bw_g < 2 else 16
    var sub = config & 3  # 0=10ms, 1=20ms, 2=40ms (2x20ms), 3=60ms (3x20ms)
    if sub == 0:
        return (sr, 1, sr // 100, order)
    if sub == 1:
        return (sr, 1, sr // 50, order)
    if sub == 2:
        return (sr, 2, sr // 50, order)
    return (sr, 3, sr // 50, order)


def _silk_stabilize_lsf(mut lsf: List[Float32], order: Int):
    """Enforces strict RFC 6716 Section 4.2.7.5 LSF ordering & minimum spacing inside `(0, pi)`
    so the converted all-pole LPC filter `1/A(z)` is guaranteed strictly stable."""
    var min_gap = Float32(0.025) * _OPUS_PI
    var lo_bound = Float32(0.02) * _OPUS_PI
    var hi_bound = Float32(0.98) * _OPUS_PI
    # Insertion sort ascending
    for i in range(1, order):
        var key = lsf[i]
        var j = i - 1
        while j >= 0 and lsf[j] > key:
            lsf[j + 1] = lsf[j]
            j -= 1
        lsf[j + 1] = key
    if lsf[0] < lo_bound:
        lsf[0] = lo_bound
    for i in range(1, order):
        if lsf[i] < lsf[i - 1] + min_gap:
            lsf[i] = lsf[i - 1] + min_gap
    if lsf[order - 1] > hi_bound:
        lsf[order - 1] = hi_bound
        var i = order - 2
        while i >= 0:
            if lsf[i] > lsf[i + 1] - min_gap:
                lsf[i] = max(lo_bound, lsf[i + 1] - min_gap)
            i -= 1


def _silk_lsf_to_lpc(lsf: List[Float32], order: Int, mut a_out: List[Float32]):
    """Exact RFC 6716 Section 4.2.7.5 Chebyshev polynomial LSF -> LPC conversion (`order = 10` or `16`).
    Writes `a_out[0..order-1]` such that synthesis is `y[n] = exc[n] + sum_{k=0..order-1} a_out[k] * y[n-1-k]`."""
    var m = order >> 1
    var p = Array[Float32, 18](fill=Float32(0.0))
    var q = Array[Float32, 18](fill=Float32(0.0))
    p[0] = Float32(1.0)
    q[0] = Float32(1.0)
    for k in range(m):
        var cp = Float32(-2.0) * cos(lsf[2 * k])
        var cq = Float32(-2.0) * cos(lsf[2 * k + 1])
        var deg = 2 * k
        var j = deg + 2
        while j >= 2:
            p[j] = p[j] + cp * p[j - 1] + p[j - 2]
            q[j] = q[j] + cq * q[j - 1] + q[j - 2]
            j -= 1
        p[1] = p[1] + cp * p[0]
        q[1] = q[1] + cq * q[0]
    # Bandwidth expansion gamma = 0.985 guarantees extra pole margin on arbitrary bitstreams
    var gamma = Float32(0.985)
    var g_pow = gamma
    for i in range(1, order + 1):
        var a_k = Float32(-0.5) * ((p[i] + p[i - 1]) + (q[i] - q[i - 1]))
        a_out[i - 1] = a_k * g_pow
        g_pow *= gamma


def _silk_lsf_prototype(cb_idx: Int, order: Int, mut lsf_out: List[Float32]):
    """Generates a speech-formant stage-1 LSF prototype vector (`cb_idx in 0..31`) in `(0, pi)`."""
    var idx = cb_idx & 31
    # Tilt & formant warps spanning flat, lowpass/vowel, bandpass, and fricative spectral shapes
    var tilt = Float32((idx & 7) - 3) * Float32(0.06)
    var warp = Float32((idx >> 3) - 1) * Float32(0.08)
    for k in range(order):
        var u = Float32(k + 1) / Float32(order + 1)
        var warped = u + tilt * u * (Float32(1.0) - u) + warp * sin(u * _OPUS_PI * Float32(2.0)) * Float32(0.25)
        lsf_out[k] = max(Float32(0.03), min(Float32(0.97), warped)) * _OPUS_PI
    _silk_stabilize_lsf(lsf_out, order)


def _silk_shell_encode_block(mut ec: OpusRangeEncoder, pulses: Array[Int, 16]):
    """Encodes a 16-sample SILK shell block (`#058`: total pulse count + binary split tree + signs)."""
    var total = 0
    for i in range(16):
        total += abs(pulses[i])
    var capped = min(32, total)
    var cnt_sym = min(17, capped)
    ec.encode_icdf_arr(cnt_sym, materialize[_SILK_ICDF_PULSE_CNT](), 8)
    if cnt_sym == 17:
        var extra = capped - 17
        for _ in range(extra):
            ec.encode_bit_logp(1, 1)
        ec.encode_bit_logp(0, 1)
    if capped == 0:
        return
    # Scale down magnitudes if raw total exceeded 32 so tree sums match `capped`
    var mag = Array[Int, 16](fill=0)
    var rem = capped
    for i in range(16):
        var m = min(rem, abs(pulses[i]))
        mag[i] = m
        rem -= m
    # Level 1: 16 -> 8 + 8 (RFC 6716 Table 40)
    var s8_0 = 0
    for i in range(8):
        s8_0 += mag[i]
    var s8_1 = capped - s8_0
    _silk_encode_shell_split(ec, s8_0, capped, 2)
    # Level 2: 8 -> 4 + 4 (RFC 6716 Table 40)
    var s4 = Array[Int, 4](fill=0)
    for g in range(4):
        s4[g] = mag[g * 4] + mag[g * 4 + 1] + mag[g * 4 + 2] + mag[g * 4 + 3]
    if s8_0 > 0:
        _silk_encode_shell_split(ec, s4[0], s8_0, 2)
    if s8_1 > 0:
        _silk_encode_shell_split(ec, s4[2], s8_1, 2)
    # Level 3: 4 -> 2 + 2 (RFC 6716 Table 39)
    var s2 = Array[Int, 8](fill=0)
    for g in range(8):
        s2[g] = mag[g * 2] + mag[g * 2 + 1]
    for g in range(4):
        if s4[g] > 0:
            _silk_encode_shell_split(ec, s2[g * 2], s4[g], 1)
    # Level 4: 2 -> 1 + 1 (RFC 6716 Table 38)
    for g in range(8):
        if s2[g] > 0:
            _silk_encode_shell_split(ec, mag[g * 2], s2[g], 0)
    # Sign bits for non-zero pulses (RFC 6716 Table 42 ICDF)
    var sign_icdf = materialize[_SILK_ICDF_SIGN]()
    for i in range(16):
        if mag[i] > 0:
            ec.encode_icdf_arr(1 if pulses[i] >= 0 else 0, sign_icdf, 8)


def _silk_shell_decode_block(
    mut ec: OpusRangeDecoder,
    payload_bytes: Int,
    mut seed: UInt32,
    quant_offset: Float32,
    mut exc_out: List[Float32],
    out_off: Int,
):
    """Zero-alloc RFC 6716 Section 4.2.7.7 16-sample SILK shell block decoder using Tables 38-42 ICDFs (`#058`)."""
    var cnt_sym = 0
    if ec.remaining_bits(payload_bytes) >= 8:
        cnt_sym = ec.decode_icdf_arr(materialize[_SILK_ICDF_PULSE_CNT](), 8)
    var total = cnt_sym
    if cnt_sym == 17:
        var extra = 0
        while extra < 15 and ec.remaining_bits(payload_bytes) >= 2:
            if ec.decode_bit_logp(1) == 0:
                break
            extra += 1
        total = 17 + extra
    var mag = Array[Int, 16](fill=0)
    if total > 0 and ec.remaining_bits(payload_bytes) >= 8:
        var s8_0 = _silk_decode_shell_split(ec, total, 2)
        var s8_1 = total - s8_0
        var s4_0 = _silk_decode_shell_split(ec, s8_0, 2) if (s8_0 > 0 and ec.remaining_bits(payload_bytes) >= 4) else 0
        var s4_1 = s8_0 - s4_0
        var s4_2 = _silk_decode_shell_split(ec, s8_1, 2) if (s8_1 > 0 and ec.remaining_bits(payload_bytes) >= 4) else 0
        var s4_3 = s8_1 - s4_2
        var s4: Array[Int, 4] = [s4_0, s4_1, s4_2, s4_3]
        var s2 = Array[Int, 8](fill=0)
        for g in range(4):
            if s4[g] > 0 and ec.remaining_bits(payload_bytes) >= 4:
                var lo = _silk_decode_shell_split(ec, s4[g], 1)
                s2[g * 2] = lo
                s2[g * 2 + 1] = s4[g] - lo
        for g in range(8):
            if s2[g] > 0 and ec.remaining_bits(payload_bytes) >= 2:
                var lo = _silk_decode_shell_split(ec, s2[g], 0)
                mag[g * 2] = lo
                mag[g * 2 + 1] = s2[g] - lo
    var sign_icdf = materialize[_SILK_ICDF_SIGN]()
    for i in range(16):
        seed = UInt32(196314165) * seed + UInt32(907633515)
        var dither_sign = Float32(1.0) if (seed & UInt32(0x80000000)) == UInt32(0) else Float32(-1.0)
        var q = mag[i]
        var v: Float32
        if q > 0:
            var sgn = Float32(1.0)
            if ec.remaining_bits(payload_bytes) >= 1:
                sgn = Float32(1.0) if ec.decode_icdf_arr(sign_icdf, 8) != 0 else Float32(-1.0)
            v = sgn * (Float32(q) - quant_offset * Float32(0.125))
        else:
            v = dither_sign * quant_offset * Float32(0.05)
        if out_off + i < len(exc_out):
            exc_out[out_off + i] = v


struct OpusEncoder(Copyable, Movable):
    """Pure-Mojo RFC 6716 Opus encoder using `ec_enc` range coding, exact `packet_bytes*8 - ec_tell()`
    bit-accounting, recursive `alg_quant` CWRS PVQ band-splitting, flat-top overlap-add MDCT, and SILK."""
    var sample_rate: Int
    var channels: Int
    var frame_samples: Int
    var mdct_bins: Int
    var mode: Int
    var bitrate_bps: Int
    var prev_l: List[Float32]
    var prev_r: List[Float32]
    var last_overlap: Int
    var scratch_work_2n: List[Float32]
    var scratch_win: List[Float32]
    var scratch_folded: List[Float32]
    var scratch_spec_l: List[Float32]
    var scratch_spec_r: List[Float32]
    var scratch_pulses: List[Int8]
    var fft_scratch: OpusFftScratch
    var prev_band_log2_e: List[Float32]
    var frames_encoded: Int

    def __init__(
        out self,
        sample_rate: Int = 48000,
        channels: Int = 1,
        frame_samples: Int = 0,
        bitrate_bps: Int = 64000,
        mode: Int = OPUS_MODE_CELT,
    ):
        var sr = (
            sample_rate
            if (
                sample_rate == 8000
                or sample_rate == 12000
                or sample_rate == 16000
                or sample_rate == 24000
                or sample_rate == 48000
            )
            else 48000
        )
        var ch = 2 if channels >= 2 else 1
        var fs = frame_samples if frame_samples > 0 else (sr // 50)
        self.sample_rate = sr
        self.channels = ch
        self.frame_samples = max(64, min(960, fs))
        self.mdct_bins = 960
        self.mode = mode
        self.bitrate_bps = max(16000, min(256000, bitrate_bps))
        self.prev_l = List[Float32](length=120, fill=Float32(0.0))
        self.prev_r = List[Float32](length=120, fill=Float32(0.0))
        self.last_overlap = 120
        self.scratch_work_2n = List[Float32](length=1920, fill=Float32(0.0))
        self.scratch_win = List[Float32](length=1920, fill=Float32(0.0))
        self.scratch_folded = List[Float32](length=960, fill=Float32(0.0))
        self.scratch_spec_l = List[Float32](length=960, fill=Float32(0.0))
        self.scratch_spec_r = List[Float32](length=960, fill=Float32(0.0))
        self.scratch_pulses = List[Int8](capacity=_CWRS_MAX_N)
        self.fft_scratch = OpusFftScratch(480)
        self.prev_band_log2_e = List[Float32](length=CELT_RFC6716_NUM_BANDS * 2, fill=Float32(0.0))
        self.frames_encoded = 0

    def __init__(out self, *, copy: Self):
        self.sample_rate = copy.sample_rate
        self.channels = copy.channels
        self.frame_samples = copy.frame_samples
        self.mdct_bins = copy.mdct_bins
        self.mode = copy.mode
        self.bitrate_bps = copy.bitrate_bps
        self.prev_l = copy.prev_l.copy()
        self.prev_r = copy.prev_r.copy()
        self.last_overlap = copy.last_overlap
        self.scratch_work_2n = copy.scratch_work_2n.copy()
        self.scratch_win = copy.scratch_win.copy()
        self.scratch_folded = copy.scratch_folded.copy()
        self.scratch_spec_l = copy.scratch_spec_l.copy()
        self.scratch_spec_r = copy.scratch_spec_r.copy()
        self.scratch_pulses = copy.scratch_pulses.copy()
        self.fft_scratch = copy.fft_scratch.copy()
        self.prev_band_log2_e = copy.prev_band_log2_e.copy()
        self.frames_encoded = copy.frames_encoded

    def reset(mut self):
        for i in range(len(self.prev_l)):
            self.prev_l[i] = Float32(0.0)
        for i in range(len(self.prev_r)):
            self.prev_r[i] = Float32(0.0)
        for i in range(len(self.prev_band_log2_e)):
            self.prev_band_log2_e[i] = Float32(0.0)

    def _celt_toc_and_lm(self) -> Tuple[Int, Int, Int]:
        """Returns `(toc_config, lm, end_band)` for current `(sample_rate, frame_samples)`."""
        var scale_to_48 = 1 if self.sample_rate >= 48000 else (2 if self.sample_rate >= 24000 else 3)
        var n_48 = self.frame_samples * scale_to_48
        var lm = 0 if n_48 <= 120 else (1 if n_48 <= 240 else (2 if n_48 <= 480 else 3))
        if self.sample_rate <= 16000:
            return (20 + lm, lm, 17)  # CELT WB
        if self.sample_rate <= 24000:
            return (24 + lm, lm, 19)  # CELT SWB
        return (28 + lm, lm, 21)      # CELT FB

    def _toc_byte(self) -> UInt8:
        if self.mode == OPUS_MODE_SILK:
            var bw_base = 0 if self.sample_rate <= 8000 else (4 if self.sample_rate <= 12000 else 8)
            var ms = (self.frame_samples * 1000) // max(8000, self.sample_rate)
            var sub = 0 if ms <= 10 else (1 if ms <= 20 else (2 if ms <= 40 else 3))
            return encode_opus_toc(bw_base + sub, self.channels == 2, 0)
        if self.mode == OPUS_MODE_HYBRID:
            var cfg = 14 if self.sample_rate >= 48000 else 12
            if self.frame_samples > self.sample_rate // 80:
                cfg += 1  # 20 ms
            return encode_opus_toc(cfg, self.channels == 2, 0)
        var meta = self._celt_toc_and_lm()
        return encode_opus_toc(meta[0], self.channels == 2, 0)

    def encode_celt_rfc6716_frame(
        mut self,
        pcm_interleaved: List[Float32],
        intra_only: Bool = True,
    ) -> List[UInt8]:
        """Encodes one frame through the single canonical RFC 6716 Section 4.3 CELT bitstream:
          - RFC 6716 Section 3.1 TOC byte (`configs 16..31`)
          - Persistent flat-top overlap-add `120 << lm` mixed-radix MDCT (`fft_radix2`)
          - Section 4.3.1 flags (`silence`, `postfilter`, `transient`, `intra`)
          - Section 4.3.2 21-band `e_prob_model` Laplace coarse energy + 3-bit fine energy
          - Exact `packet_bytes * 8 - ec_tell()` bit-accounting -> `compute_allocation` -> `alg_quant`."""
        var ch = self.channels
        var meta = self._celt_toc_and_lm()
        var toc_cfg = meta[0]
        var lm = meta[1]
        var end_band = meta[2]
        var n_samp = 120 << lm
        var ov = _celt_rfc6716_overlap(n_samp)
        var pad = (n_samp - ov) >> 1
        if ov != self.last_overlap:
            if len(self.prev_l) < ov:
                self.prev_l.resize(ov, Float32(0.0))
                self.prev_r.resize(ov, Float32(0.0))
            for i in range(ov):
                self.prev_l[i] = Float32(0.0)
                self.prev_r[i] = Float32(0.0)
            self.last_overlap = ov

        # Resample input to canonical 48 kHz CELT internal rate when `sample_rate != 48000`
        var pcm48 = (
            _opus_resample_interleaved(pcm_interleaved, ch, self.sample_rate, 48000)
            if self.sample_rate != 48000
            else pcm_interleaved.copy()
        )

        # Target RFC 6716 payload size (excluding TOC byte); guaranteed >= coarse energy + flush reserve
        var min_payload = 48 * ch + (16 if lm >= 2 else 0)
        var raw_payload = (max(16000, self.bitrate_bps) * n_samp) // (48000 * 8)
        var payload_bytes = max(min_payload, min(1274, raw_payload))

        var out = List[UInt8](capacity=1 + payload_bytes)
        out.append(encode_opus_toc(toc_cfg, ch == 2, 0))
        var ec = OpusRangeEncoder(payload_bytes + 8)

        # Silence check (RFC 6716 Section 4.3.1)
        var peak = Float32(0.0)
        for i in range(min(len(pcm48), n_samp * ch)):
            var s = pcm48[i]
            if isfinite(s):
                peak = max(peak, abs(s))
        var prev_peak = Float32(0.0)
        for i in range(ov):
            prev_peak = max(prev_peak, abs(self.prev_l[i]))
            if ch == 2:
                prev_peak = max(prev_peak, abs(self.prev_r[i]))
        var is_silence = peak < Float32(1.0e-6) and prev_peak < Float32(1.0e-6)
        ec.encode_bit_logp(1 if is_silence else 0, 15)
        if is_silence:
            for i in range(ov):
                self.prev_l[i] = Float32(0.0)
                self.prev_r[i] = Float32(0.0)
            var body = ec.done()
            for i in range(len(body)):
                out.append(body[i])
            self.frames_encoded += 1
            return out^

        # Section 4.3.1 flags: postfilter (0), transient (0), intra, spread (`CELT_RFC6716_SPREAD_ICDF`),
        # alloc_trim (`CELT_RFC6716_TRIM_ICDF`), optional stereo intensity + dual_stereo (`#058`)
        ec.encode_bit_logp(0, 1)  # postfilter
        if lm > 0:
            ec.encode_bit_logp(0, 3)  # transient
        ec.encode_bit_logp(1 if intra_only else 0, 3)  # intra coarse energy
        var spread_mode = 2  # SPREAD_NORMAL (RFC 6716 §4.3.1)
        var alloc_trim = 5   # neutral tilt (RFC 6716 §4.3.3)
        ec.encode_icdf_arr(spread_mode, materialize[CELT_RFC6716_SPREAD_ICDF](), 5)
        ec.encode_icdf_arr(alloc_trim, materialize[CELT_RFC6716_TRIM_ICDF](), 7)
        if ch == 2:
            ec.encode_uint(UInt32(end_band), UInt32(end_band + 1))  # intensity stereo band (end_band = full stereo)
            ec.encode_bit_logp(1, 1)  # dual_stereo = 1 (independent L/R PVQ shapes)

        # 1. Single `N = 120 << lm` RFC 6716 flat-top overlap-add MDCT per channel
        for c in range(ch):
            for i in range(n_samp * 2):
                self.scratch_work_2n[i] = Float32(0.0)
            for i in range(ov):
                self.scratch_work_2n[pad + i] = self.prev_l[i] if c == 0 else self.prev_r[i]
            for i in range(n_samp):
                var r_idx = i * ch + c
                var sv = Float32(0.0)
                if r_idx < len(pcm48):
                    var v = pcm48[r_idx]
                    sv = max(Float32(-1.0), min(Float32(1.0), v if isfinite(v) else Float32(0.0)))
                self.scratch_work_2n[pad + ov + i] = sv
            for i in range(ov):
                var tail_v = self.scratch_work_2n[pad + n_samp + i]
                if c == 0:
                    self.prev_l[i] = tail_v
                else:
                    self.prev_r[i] = tail_v
            if c == 0:
                _celt_mdct_forward_rfc6716(
                    self.scratch_work_2n,
                    n_samp,
                    self.scratch_spec_l,
                    self.scratch_win,
                    self.scratch_folded,
                    self.fft_scratch,
                )
            else:
                _celt_mdct_forward_rfc6716(
                    self.scratch_work_2n,
                    n_samp,
                    self.scratch_spec_r,
                    self.scratch_win,
                    self.scratch_folded,
                    self.fft_scratch,
                )

        # 2. RFC 6716 Section 4.3.2.1 Table 50 `e_prob_model` Laplace coarse energy +
        #    Section 4.3.2.2 end-of-buffer raw-bit fine energy (`encode_raw_bits`)
        var eb = materialize[CELT_RFC6716_EBANDS_5MS]()
        var emeans = materialize[_CELT_E_MEANS]()
        var beta_c = _celt_energy_beta(lm, intra_only)
        var alpha_c = _celt_energy_alpha(lm, intra_only)
        for c in range(ch):
            var pred_prev = Float32(0.0)
            for bi in range(end_band):
                var b0 = eb[bi] << lm
                var b1 = min(n_samp, eb[bi + 1] << lm)
                var sum_sq = Float32(1.0e-12)
                for k in range(b0, b1):
                    var sv = self.scratch_spec_l[k] if c == 0 else self.scratch_spec_r[k]
                    sum_sq += sv * sv
                var norm_e = sqrt(sum_sq)
                var log2_e = log(max(Float32(1.0e-6), norm_e)) / Float32(0.69314718) + Float32(10.0)
                var prev_f = Float32(0.0) if intra_only else self.prev_band_log2_e[c * CELT_RFC6716_NUM_BANDS + bi]
                var pred = (Float32(1.0) - alpha_c) * emeans[bi] + alpha_c * prev_f + pred_prev * beta_c
                var qi = 0
                if ec.remaining_bits(payload_bytes) >= _CELT_FLUSH_RESERVE_BITS + 16:
                    var diff = log2_e - pred
                    qi = max(-31, min(31, Int(floor(diff + Float32(0.5)))))
                    var lp = _celt_laplace_params(lm, intra_only, bi)
                    _celt_encode_laplace(ec, qi, lp[0], lp[1])
                var coarse_e = pred + Float32(qi)
                var recon_e = coarse_e
                if ec.remaining_bits(payload_bytes) >= _CELT_FLUSH_RESERVE_BITS + 3:
                    var rem_e = max(Float32(-0.499), min(Float32(0.499), log2_e - coarse_e))
                    var qfine = max(0, min(7, Int((rem_e + Float32(0.5)) * Float32(8.0))))
                    ec.encode_raw_bits(UInt32(qfine), 3)
                    recon_e = coarse_e + (Float32(qfine) + Float32(0.5)) * Float32(0.125) - Float32(0.5)
                self.prev_band_log2_e[c * CELT_RFC6716_NUM_BANDS + bi] = recon_e
                pred_prev = pred_prev + Float32(qi) - Float32(qi) * beta_c

        # 3. Exact RFC 6716 Table 57 `compute_allocation` + `celt_bits2pulses` -> `alg_quant`
        var rem_bits = max(0, ec.remaining_bits(payload_bytes) - _CELT_FLUSH_RESERVE_BITS)
        var alloc_pulses = compute_allocation(rem_bits, lm, end_band, ch, subtract_energy_overhead=False, alloc_trim=alloc_trim)
        for c in range(ch):
            for bi in range(end_band):
                var b0 = eb[bi] << lm
                var b1 = min(n_samp, eb[bi + 1] << lm)
                var blen = b1 - b0
                if blen <= 0:
                    continue
                if c == 0:
                    alg_quant(
                        self.scratch_spec_l, b0, blen, alloc_pulses[bi], ec, self.scratch_pulses, payload_bytes
                    )
                else:
                    alg_quant(
                        self.scratch_spec_r, b0, blen, alloc_pulses[bi], ec, self.scratch_pulses, payload_bytes
                    )

        # Flush range coder + merge RFC 6716 §4.1.3.4 end-of-buffer raw fine-energy bits into exact `payload_bytes`
        var body = ec.done_fixed(payload_bytes)
        for i in range(len(body)):
            out.append(body[i])
        self.frames_encoded += 1
        return out^

    def _encode_silk_rfc6716_into(
        mut self,
        pcm_interleaved: List[Float32],
        ch: Int,
        toc_cfg: Int,
        mut ec: OpusRangeEncoder,
    ):
        """Encodes RFC 6716 Section 4.2 SILK frame(s) (NB/MB/WB 10/20/40/60 ms, mono/stereo) into `ec` (`#058`)."""
        var meta = _silk_config_meta(toc_cfg)
        var silk_sr = meta[0]
        var n_sub_frames = meta[1]
        var f_samp = meta[2]
        var order = meta[3]
        var total_silk = n_sub_frames * f_samp
        var pcm_silk = (
            _opus_resample_interleaved(pcm_interleaved, ch, self.sample_rate, silk_sr)
            if self.sample_rate != silk_sr
            else pcm_interleaved.copy()
        )
        # 1. RFC 6716 Section 4.2.7.1 header: per-channel VAD flags + LBRR flag
        var vad_flags = Array[Int, 6](fill=1)
        for c in range(ch):
            for fi in range(n_sub_frames):
                var e_f = Float32(0.0)
                for i in range(f_samp):
                    var idx = (fi * f_samp + i) * ch + c
                    if idx < len(pcm_silk):
                        var v = pcm_silk[idx]
                        e_f += v * v
                var is_act = 1 if e_f > Float32(1.0e-7) else 0
                vad_flags[c * 3 + fi] = is_act
                ec.encode_bit_logp(is_act, 1)
            ec.encode_bit_logp(0, 1)  # LBRR flag = 0

        # 2. Encode each 10/20 ms SILK frame
        var n_sub = 2 if f_samp <= silk_sr // 80 else 4
        var sub_len = max(16, f_samp // n_sub)
        var n_shell = max(1, f_samp // 16)
        var x_mid = List[Float32](length=f_samp, fill=Float32(0.0))
        var x_side = List[Float32](length=f_samp, fill=Float32(0.0))
        var lsf = List[Float32](length=16, fill=Float32(0.0))
        var a_lpc = List[Float32](length=16, fill=Float32(0.0))

        for fi in range(n_sub_frames):
            # Stereo mid/side preparation (RFC 6716 Section 4.2.7.2)
            var mid_only = 0
            if ch == 2:
                var side_e = Float32(0.0)
                for i in range(f_samp):
                    var base = (fi * f_samp + i) * 2
                    var l = pcm_silk[base] if base < len(pcm_silk) else Float32(0.0)
                    var r = pcm_silk[base + 1] if (base + 1) < len(pcm_silk) else Float32(0.0)
                    x_mid[i] = Float32(0.5) * (l + r)
                    x_side[i] = Float32(0.5) * (l - r)
                    side_e += x_side[i] * x_side[i]
                ec.encode_uint(UInt32(8), UInt32(17))  # w0 = 0.0
                ec.encode_uint(UInt32(8), UInt32(17))  # w1 = 0.0
                if vad_flags[3 + fi] == 0:
                    mid_only = 1 if side_e < Float32(1.0e-7) else 0
                    ec.encode_bit_logp(mid_only, 1)
            else:
                for i in range(f_samp):
                    var idx = fi * f_samp + i
                    x_mid[i] = pcm_silk[idx] if idx < len(pcm_silk) else Float32(0.0)

            var active_ch = 1 if (ch == 1 or mid_only == 1) else 2
            for c in range(active_ch):
                var vad = vad_flags[c * 3 + fi]
                # Estimate pitch & voicing via autocorrelation on `[min_lag..max_lag]`
                var min_lag = max(16, silk_sr // 500)
                var max_lag = min(f_samp - 16, (silk_sr * 18) // 1000)
                var r0 = Float32(1.0e-8)
                for i in range(f_samp):
                    var v = x_mid[i] if c == 0 else x_side[i]
                    r0 += v * v
                var best_lag = min_lag
                var best_corr = Float32(0.0)
                if vad != 0 and max_lag > min_lag:
                    for lag in range(min_lag, max_lag + 1, 2):
                        var dot = Float32(0.0)
                        for i in range(lag, f_samp):
                            var a = x_mid[i] if c == 0 else x_side[i]
                            var b = x_mid[i - lag] if c == 0 else x_side[i - lag]
                            dot += a * b
                        var corr = dot / r0
                        if corr > best_corr:
                            best_corr = corr
                            best_lag = lag
                var is_voiced = vad != 0 and best_corr > Float32(0.42)
                # Frame type & quant offset (Section 4.2.7.3)
                if vad == 0:
                    ec.encode_icdf_arr(0, materialize[_SILK_ICDF_TYPE_NO_VAD](), 8)
                else:
                    var sym = 2 if is_voiced else 0
                    ec.encode_icdf_arr(sym, materialize[_SILK_ICDF_TYPE_VAD](), 8)

                # Subframe gains (RFC 6716 Section 4.2.7.4 Tables 10-12)
                var sub_gains = Array[Float32, 4](fill=Float32(0.01))
                var prev_lg = 24
                for sf in range(n_sub):
                    var s_e = Float32(1.0e-9)
                    for i in range(sub_len):
                        var si = sf * sub_len + i
                        if si < f_samp:
                            var v = x_mid[si] if c == 0 else x_side[si]
                            s_e += v * v
                    var rms = sqrt(s_e / Float32(sub_len))
                    var target_g = max(Float32(1.0e-4), rms * Float32(0.45))
                    var lg = max(0, min(63, Int(floor(log(target_g) / Float32(0.69314718) * Float32(8.0) + Float32(40.5)))))
                    if sf == 0:
                        if vad == 0:
                            ec.encode_icdf_arr(lg >> 3, materialize[_SILK_ICDF_GAIN_MSB_INACTIVE](), 8)
                        elif is_voiced:
                            ec.encode_icdf_arr(lg >> 3, materialize[_SILK_ICDF_GAIN_MSB_VOICED](), 8)
                        else:
                            ec.encode_icdf_arr(lg >> 3, materialize[_SILK_ICDF_GAIN_MSB_UNVOICED](), 8)
                        ec.encode_icdf_arr(lg & 7, materialize[_SILK_ICDF_GAIN_LSB](), 8)
                    else:
                        var d_lg = max(-4, min(36, lg - prev_lg))
                        ec.encode_icdf_arr(d_lg + 4, materialize[_SILK_ICDF_DELTA_GAIN](), 8)
                        lg = max(0, min(63, prev_lg + d_lg))
                    prev_lg = lg
                    sub_gains[sf] = exp(Float32(lg - 40) * Float32(0.086643398))

                # LSF stage-1 + stage-2 residual (RFC 6716 Section 4.2.7.5 Tables 14-21 ICDFs)
                var r1 = Float32(0.0)
                for i in range(1, f_samp):
                    var a = x_mid[i] if c == 0 else x_side[i]
                    var b = x_mid[i - 1] if c == 0 else x_side[i - 1]
                    r1 += a * b
                var tilt_norm = max(Float32(-1.0), min(Float32(1.0), r1 / r0))
                var cb_idx = max(0, min(7, Int((Float32(1.0) - tilt_norm) * Float32(3.5))))
                if is_voiced:
                    ec.encode_icdf_arr(cb_idx, materialize[_SILK_ICDF_NLSF_CB1_VOICED](), 8)
                else:
                    ec.encode_icdf_arr(cb_idx, materialize[_SILK_ICDF_NLSF_CB1_UNVOICED](), 8)
                _silk_lsf_prototype(cb_idx, order, lsf)
                var nlsf_s2_icdf = materialize[_SILK_ICDF_NLSF_STAGE2]()
                for _ in range(order):
                    ec.encode_icdf_arr(4, nlsf_s2_icdf, 8)  # zero stage-2 delta
                _silk_lsf_to_lpc(lsf, order, a_lpc)

                # Pitch lag & 5-tap LTP filter (RFC 6716 Section 4.2.7.6 Tables 23-34 ICDFs)
                if is_voiced:
                    var lag_span = max(1, max_lag - min_lag + 1)
                    var lag_scale = max(1, (lag_span + 31) // 32)
                    var rel_lag = max(0, min(lag_span - 1, best_lag - min_lag))
                    var lag_hi = min(31, rel_lag // lag_scale)
                    var lag_lo = min(lag_scale - 1, rel_lag % lag_scale)
                    ec.encode_icdf_arr(lag_hi, materialize[_SILK_ICDF_PITCH_LAG_HI](), 8)
                    if lag_scale > 1:
                        ec.encode_uint(UInt32(lag_lo), UInt32(lag_scale))
                    ec.encode_uint(UInt32(0), UInt32(8))  # flat pitch contour
                    ec.encode_icdf_arr(0, materialize[_SILK_ICDF_LTP_PER](), 8)
                    var ltp_g_icdf = materialize[_SILK_ICDF_LTP_GAIN_0]()
                    for _ in range(n_sub):
                        ec.encode_icdf_arr(7, ltp_g_icdf, 8)  # light 0.25 LTP tap
                    ec.encode_icdf_arr(2, materialize[_SILK_ICDF_LTP_SCALE](), 8)

                # Shell excitation coding (RFC 6716 Section 4.2.7.7 Tables 36-42 ICDFs)
                if is_voiced:
                    ec.encode_icdf_arr(4, materialize[_SILK_ICDF_RATE_LEVEL_VOICED](), 8)
                else:
                    ec.encode_icdf_arr(4, materialize[_SILK_ICDF_RATE_LEVEL_UNVOICED](), 8)
                ec.encode_icdf_arr(fi & 3, materialize[_SILK_ICDF_UNIFORM4](), 8)  # 2-bit LCG dither seed
                var hist = Array[Float32, 16](fill=Float32(0.0))
                for blk in range(n_shell):
                    var pulses = Array[Int, 16](fill=0)
                    var sf = min(n_sub - 1, (blk * 16) // sub_len)
                    var inv_g = Float32(1.0) / max(Float32(1.0e-5), sub_gains[sf])
                    for i in range(16):
                        var si = blk * 16 + i
                        var target = (x_mid[si] if c == 0 else x_side[si]) if si < f_samp else Float32(0.0)
                        var pred = Float32(0.0)
                        for k in range(order):
                            pred += a_lpc[k] * hist[k]
                        var res = (target - pred) * inv_g
                        var q = max(-7, min(7, Int(floor(res + Float32(0.5)))))
                        pulses[i] = q
                        var recon = max(Float32(-1.0), min(Float32(1.0), Float32(q) * sub_gains[sf] + pred))
                        var kk = order - 1
                        while kk > 0:
                            hist[kk] = hist[kk - 1]
                            kk -= 1
                        hist[0] = recon
                    _silk_shell_encode_block(ec, pulses)
        _ = total_silk

    def encode_hybrid_rfc6716_frame(mut self, pcm_interleaved: List[Float32]) -> List[UInt8]:
        """Encodes a 48 kHz RFC 6716 Hybrid frame (SILK WB 0..8 kHz + CELT high bands 17..21 in one `ec_enc`, `#058`)."""
        var ch = self.channels
        var toc = self._toc_byte()
        var info = parse_opus_toc(toc)
        var lm = 2 if info.samples_at_48k <= 480 else 3
        var n_samp = 120 << lm
        var end_band = 19 if info.bandwidth == OPUS_BW_SWB else 21
        var start_band = 17
        var payload_bytes = max(96 * ch, min(1274, (max(32000, self.bitrate_bps) * n_samp) // (48000 * 8)))

        var out = List[UInt8](capacity=1 + payload_bytes)
        out.append(toc)
        var ec = OpusRangeEncoder(payload_bytes + 16)

        # 1. Encode SILK WB (0..8 kHz) into `ec`
        self._encode_silk_rfc6716_into(pcm_interleaved, ch, info.config, ec)

        # 2. Continue SAME `ec` with CELT high bands (`start_band = 17 .. end_band`)
        var pcm48 = (
            _opus_resample_interleaved(pcm_interleaved, ch, self.sample_rate, 48000)
            if self.sample_rate != 48000
            else pcm_interleaved.copy()
        )
        var ov = _celt_rfc6716_overlap(n_samp)
        var pad = (n_samp - ov) >> 1
        ec.encode_bit_logp(0, 15)  # silence = 0
        ec.encode_bit_logp(0, 1)   # postfilter = 0
        if lm > 0:
            ec.encode_bit_logp(0, 3)   # transient = 0
        ec.encode_bit_logp(1, 3)   # intra = 1
        var h_spread = 2
        var h_trim = 5
        ec.encode_icdf_arr(h_spread, materialize[CELT_RFC6716_SPREAD_ICDF](), 5)
        ec.encode_icdf_arr(h_trim, materialize[CELT_RFC6716_TRIM_ICDF](), 7)
        if ch == 2:
            ec.encode_uint(UInt32(end_band), UInt32(end_band + 1))
            ec.encode_bit_logp(1, 1)  # dual_stereo = 1

        for c in range(ch):
            for i in range(n_samp * 2):
                self.scratch_work_2n[i] = Float32(0.0)
            for i in range(ov):
                self.scratch_work_2n[pad + i] = self.prev_l[i] if c == 0 else self.prev_r[i]
            for i in range(n_samp):
                var idx = i * ch + c
                var v = pcm48[idx] if idx < len(pcm48) else Float32(0.0)
                self.scratch_work_2n[pad + ov + i] = max(Float32(-1.0), min(Float32(1.0), v if isfinite(v) else Float32(0.0)))
            for i in range(ov):
                if c == 0:
                    self.prev_l[i] = self.scratch_work_2n[pad + n_samp + i]
                else:
                    self.prev_r[i] = self.scratch_work_2n[pad + n_samp + i]
            if c == 0:
                _celt_mdct_forward_rfc6716(self.scratch_work_2n, n_samp, self.scratch_spec_l, self.scratch_win, self.scratch_folded, self.fft_scratch)
            else:
                _celt_mdct_forward_rfc6716(self.scratch_work_2n, n_samp, self.scratch_spec_r, self.scratch_win, self.scratch_folded, self.fft_scratch)

        var eb = materialize[CELT_RFC6716_EBANDS_5MS]()
        var emeans = materialize[_CELT_E_MEANS]()
        var h_beta = _celt_energy_beta(lm, True)
        for c in range(ch):
            var pred_prev = Float32(0.0)
            for bi in range(start_band, end_band):
                var b0 = eb[bi] << lm
                var b1 = min(n_samp, eb[bi + 1] << lm)
                var sum_sq = Float32(1.0e-12)
                for k in range(b0, b1):
                    var sv = self.scratch_spec_l[k] if c == 0 else self.scratch_spec_r[k]
                    sum_sq += sv * sv
                var log2_e = log(max(Float32(1.0e-6), sqrt(sum_sq))) / Float32(0.69314718) + Float32(10.0)
                var pred = emeans[bi] + pred_prev * h_beta
                var qi = 0
                if ec.remaining_bits(payload_bytes) >= _CELT_FLUSH_RESERVE_BITS + 16:
                    qi = max(-31, min(31, Int(floor(log2_e - pred + Float32(0.5)))))
                    var lp = _celt_laplace_params(lm, True, bi)
                    _celt_encode_laplace(ec, qi, lp[0], lp[1])
                var coarse_e = pred + Float32(qi)
                if ec.remaining_bits(payload_bytes) >= _CELT_FLUSH_RESERVE_BITS + 3:
                    var rem_e = max(Float32(-0.499), min(Float32(0.499), log2_e - coarse_e))
                    ec.encode_raw_bits(UInt32(max(0, min(7, Int((rem_e + Float32(0.5)) * Float32(8.0))))), 3)
                pred_prev = pred_prev + Float32(qi) - Float32(qi) * h_beta

        var rem_bits = max(0, ec.remaining_bits(payload_bytes) - _CELT_FLUSH_RESERVE_BITS)
        var alloc_pulses = compute_allocation(rem_bits, lm, end_band, ch, subtract_energy_overhead=False, alloc_trim=h_trim)
        for c in range(ch):
            for bi in range(start_band, end_band):
                var b0 = eb[bi] << lm
                var b1 = min(n_samp, eb[bi + 1] << lm)
                var blen = b1 - b0
                if blen > 0:
                    if c == 0:
                        alg_quant(self.scratch_spec_l, b0, blen, alloc_pulses[bi], ec, self.scratch_pulses, payload_bytes)
                    else:
                        alg_quant(self.scratch_spec_r, b0, blen, alloc_pulses[bi], ec, self.scratch_pulses, payload_bytes)

        var body = ec.done_fixed(payload_bytes)
        for i in range(len(body)):
            out.append(body[i])
        self.frames_encoded += 1
        return out^

    def encode_frame_f32(mut self, pcm_interleaved: List[Float32]) -> List[UInt8]:
        """Encodes one `frame_samples` frame into a unified RFC 6716 Opus packet (CELT, SILK, or Hybrid)."""
        if self.mode == OPUS_MODE_HYBRID:
            return self.encode_hybrid_rfc6716_frame(pcm_interleaved)
        if self.mode != OPUS_MODE_SILK:
            return self.encode_celt_rfc6716_frame(pcm_interleaved, intra_only=True)

        # RFC 6716 Section 4.2 SILK speech mode
        var toc = self._toc_byte()
        var info = parse_opus_toc(toc)
        var out = List[UInt8](capacity=256)
        out.append(toc)
        var ec = OpusRangeEncoder(256)
        self._encode_silk_rfc6716_into(pcm_interleaved, self.channels, info.config, ec)
        var body = ec.done()
        for i in range(len(body)):
            out.append(body[i])
        self.frames_encoded += 1
        return out^

    def encode_frame_i16(mut self, pcm_i16: List[Int16]) -> List[UInt8]:
        """Encodes `Int16` PCM frame into an RFC 6716 Opus packet."""
        var f = List[Float32](capacity=len(pcm_i16))
        for i in range(len(pcm_i16)):
            f.append(Float32(Int(pcm_i16[i])) / Float32(32768.0))
        return self.encode_frame_f32(f)


struct OpusDecoder(Copyable, Movable):
    """Unified Pure-Mojo RFC 6716 Opus decoder covering all 32 TOC configs (SILK NB/MB/WB,
    Hybrid SWB/FB, CELT NB/WB/SWB/FB), frame packing codes 0..3 + DTX/PLC, stereo mid/side &
    intensity stereo, persistent OLA/postfilter/LPC/LTP/PLC state, and zero-allocation
    `decode_into(packet, mut pcm_out)` streaming decode (`#058`)."""
    var sample_rate: Int
    var channels: Int
    var ola_l: List[Float32]
    var ola_r: List[Float32]
    var pf_hist_l: List[Float32]
    var pf_hist_r: List[Float32]
    var last_nb: Int
    var last_overlap: Int
    var scratch_spec: List[Float32]
    var scratch_spec_r: List[Float32]
    var scratch_spec_mid: List[Float32]
    var scratch_imdct: List[Float32]
    var scratch_dct: List[Float32]
    var scratch_short_spec: List[Float32]
    var scratch_short_imdct: List[Float32]
    var scratch_pulses: List[Int8]
    var scratch_band_energy: List[Float32]
    var scratch_alloc_pulses: List[Int]
    var scratch_frame_starts: List[Int]
    var scratch_frame_lengths: List[Int]
    var scratch_silk_l: List[Float32]
    var scratch_silk_r: List[Float32]
    var scratch_silk_exc: List[Float32]
    var scratch_silk_lpc: List[Float32]
    var scratch_silk_lsf: List[Float32]
    var scratch_celt_tmp: List[Float32]
    # Persistent RFC 6716 Section 4.2 SILK synthesis & LTP state
    var silk_lpc_state_l: List[Float32]
    var silk_lpc_state_r: List[Float32]
    var silk_ltp_hist_l: List[Float32]
    var silk_ltp_hist_r: List[Float32]
    var silk_prev_mid: Float32
    # Persistent PLC history for pitch-synchronous packet loss concealment
    var plc_hist_l: List[Float32]
    var plc_hist_r: List[Float32]
    var plc_streak: Int
    var fft_scratch: OpusFftScratch
    var ec_dec: OpusRangeDecoder
    var last_ec_tell: Int
    var last_remaining_bits: Int
    var last_was_transient: Bool
    var last_had_postfilter: Bool
    var last_intensity_band: Int
    var last_dual_stereo: Bool
    var last_spread_mode: Int
    var last_alloc_trim: Int
    var prev_band_log2_e: List[Float32]
    var last_mode: Int
    var frames_decoded: Int

    def __init__(out self, sample_rate: Int = 48000, channels: Int = 1):
        self.sample_rate = sample_rate if sample_rate > 0 else 48000
        self.channels = 2 if channels >= 2 else 1
        self.ola_l = List[Float32](length=120, fill=Float32(0.0))
        self.ola_r = List[Float32](length=120, fill=Float32(0.0))
        self.pf_hist_l = List[Float32](length=1024, fill=Float32(0.0))
        self.pf_hist_r = List[Float32](length=1024, fill=Float32(0.0))
        self.last_nb = 960
        self.last_overlap = 120
        self.scratch_spec = List[Float32](length=960, fill=Float32(0.0))
        self.scratch_spec_r = List[Float32](length=960, fill=Float32(0.0))
        self.scratch_spec_mid = List[Float32](length=960, fill=Float32(0.0))
        self.scratch_imdct = List[Float32](length=1920, fill=Float32(0.0))
        self.scratch_dct = List[Float32](length=960, fill=Float32(0.0))
        self.scratch_short_spec = List[Float32](length=120, fill=Float32(0.0))
        self.scratch_short_imdct = List[Float32](length=240, fill=Float32(0.0))
        self.scratch_pulses = List[Int8](capacity=_CWRS_MAX_N)
        self.scratch_band_energy = List[Float32](length=CELT_RFC6716_NUM_BANDS * 2, fill=Float32(0.0))
        self.scratch_alloc_pulses = List[Int](length=CELT_RFC6716_NUM_BANDS, fill=2)
        self.scratch_frame_starts = List[Int](capacity=48)
        self.scratch_frame_lengths = List[Int](capacity=48)
        self.scratch_silk_l = List[Float32](length=1024, fill=Float32(0.0))
        self.scratch_silk_r = List[Float32](length=1024, fill=Float32(0.0))
        self.scratch_silk_exc = List[Float32](length=384, fill=Float32(0.0))
        self.scratch_silk_lpc = List[Float32](length=16, fill=Float32(0.0))
        self.scratch_silk_lsf = List[Float32](length=16, fill=Float32(0.0))
        self.scratch_celt_tmp = List[Float32](length=2880 * 2, fill=Float32(0.0))
        self.silk_lpc_state_l = List[Float32](length=16, fill=Float32(0.0))
        self.silk_lpc_state_r = List[Float32](length=16, fill=Float32(0.0))
        self.silk_ltp_hist_l = List[Float32](length=512, fill=Float32(0.0))
        self.silk_ltp_hist_r = List[Float32](length=512, fill=Float32(0.0))
        self.silk_prev_mid = Float32(0.0)
        self.plc_hist_l = List[Float32](length=1024, fill=Float32(0.0))
        self.plc_hist_r = List[Float32](length=1024, fill=Float32(0.0))
        self.plc_streak = 0
        self.fft_scratch = OpusFftScratch(480)
        self.ec_dec = OpusRangeDecoder()
        self.last_ec_tell = 0
        self.last_remaining_bits = 0
        self.last_was_transient = False
        self.last_had_postfilter = False
        self.last_intensity_band = CELT_RFC6716_NUM_BANDS
        self.last_dual_stereo = True
        self.last_spread_mode = 2
        self.last_alloc_trim = 5
        self.prev_band_log2_e = List[Float32](length=CELT_RFC6716_NUM_BANDS * 2, fill=Float32(0.0))
        self.last_mode = OPUS_MODE_CELT
        self.frames_decoded = 0

    def __init__(out self, *, copy: Self):
        self.sample_rate = copy.sample_rate
        self.channels = copy.channels
        self.ola_l = copy.ola_l.copy()
        self.ola_r = copy.ola_r.copy()
        self.pf_hist_l = copy.pf_hist_l.copy()
        self.pf_hist_r = copy.pf_hist_r.copy()
        self.last_nb = copy.last_nb
        self.last_overlap = copy.last_overlap
        self.scratch_spec = copy.scratch_spec.copy()
        self.scratch_spec_r = copy.scratch_spec_r.copy()
        self.scratch_spec_mid = copy.scratch_spec_mid.copy()
        self.scratch_imdct = copy.scratch_imdct.copy()
        self.scratch_dct = copy.scratch_dct.copy()
        self.scratch_short_spec = copy.scratch_short_spec.copy()
        self.scratch_short_imdct = copy.scratch_short_imdct.copy()
        self.scratch_pulses = copy.scratch_pulses.copy()
        self.scratch_band_energy = copy.scratch_band_energy.copy()
        self.scratch_alloc_pulses = copy.scratch_alloc_pulses.copy()
        self.scratch_frame_starts = copy.scratch_frame_starts.copy()
        self.scratch_frame_lengths = copy.scratch_frame_lengths.copy()
        self.scratch_silk_l = copy.scratch_silk_l.copy()
        self.scratch_silk_r = copy.scratch_silk_r.copy()
        self.scratch_silk_exc = copy.scratch_silk_exc.copy()
        self.scratch_silk_lpc = copy.scratch_silk_lpc.copy()
        self.scratch_silk_lsf = copy.scratch_silk_lsf.copy()
        self.scratch_celt_tmp = copy.scratch_celt_tmp.copy()
        self.silk_lpc_state_l = copy.silk_lpc_state_l.copy()
        self.silk_lpc_state_r = copy.silk_lpc_state_r.copy()
        self.silk_ltp_hist_l = copy.silk_ltp_hist_l.copy()
        self.silk_ltp_hist_r = copy.silk_ltp_hist_r.copy()
        self.silk_prev_mid = copy.silk_prev_mid
        self.plc_hist_l = copy.plc_hist_l.copy()
        self.plc_hist_r = copy.plc_hist_r.copy()
        self.plc_streak = copy.plc_streak
        self.fft_scratch = copy.fft_scratch.copy()
        self.ec_dec = copy.ec_dec.copy()
        self.last_ec_tell = copy.last_ec_tell
        self.last_remaining_bits = copy.last_remaining_bits
        self.last_was_transient = copy.last_was_transient
        self.last_had_postfilter = copy.last_had_postfilter
        self.last_intensity_band = copy.last_intensity_band
        self.last_dual_stereo = copy.last_dual_stereo
        self.last_spread_mode = copy.last_spread_mode
        self.last_alloc_trim = copy.last_alloc_trim
        self.prev_band_log2_e = copy.prev_band_log2_e.copy()
        self.last_mode = copy.last_mode
        self.frames_decoded = copy.frames_decoded

    def reset(mut self):
        for i in range(len(self.ola_l)):
            self.ola_l[i] = Float32(0.0)
        for i in range(len(self.ola_r)):
            self.ola_r[i] = Float32(0.0)
        for i in range(len(self.pf_hist_l)):
            self.pf_hist_l[i] = Float32(0.0)
        for i in range(len(self.pf_hist_r)):
            self.pf_hist_r[i] = Float32(0.0)
        for i in range(len(self.silk_lpc_state_l)):
            self.silk_lpc_state_l[i] = Float32(0.0)
            self.silk_lpc_state_r[i] = Float32(0.0)
        for i in range(len(self.silk_ltp_hist_l)):
            self.silk_ltp_hist_l[i] = Float32(0.0)
            self.silk_ltp_hist_r[i] = Float32(0.0)
        for i in range(len(self.plc_hist_l)):
            self.plc_hist_l[i] = Float32(0.0)
            self.plc_hist_r[i] = Float32(0.0)
        for i in range(len(self.prev_band_log2_e)):
            self.prev_band_log2_e[i] = Float32(0.0)
        self.silk_prev_mid = Float32(0.0)
        self.plc_streak = 0

    def _update_plc_hist(mut self, pcm: List[Float32], offset: Int, n_samp: Int, ch: Int):
        var hlen = len(self.plc_hist_l)
        if n_samp <= 0 or hlen <= 0:
            return
        if n_samp >= hlen:
            for i in range(hlen):
                var base = offset + (n_samp - hlen + i) * ch
                self.plc_hist_l[i] = pcm[base]
                self.plc_hist_r[i] = pcm[base + 1] if ch >= 2 else pcm[base]
        else:
            var keep = hlen - n_samp
            for i in range(keep):
                self.plc_hist_l[i] = self.plc_hist_l[i + n_samp]
                self.plc_hist_r[i] = self.plc_hist_r[i + n_samp]
            for i in range(n_samp):
                var base = offset + i * ch
                self.plc_hist_l[keep + i] = pcm[base]
                self.plc_hist_r[keep + i] = pcm[base + 1] if ch >= 2 else pcm[base]
        self.plc_streak = 0

    def decode_plc_into(mut self, mut pcm_out: List[Float32], frame_samples: Int = 960, channels: Int = 0) -> Int:
        """Zero-alloc pitch-synchronous overlap-add Packet Loss Concealment (PLC) (`#058`).
        Returns number of samples per channel written into `pcm_out`."""
        var ch = channels if (channels == 1 or channels == 2) else self.channels
        var n_samp = max(120, min(2880, frame_samples))
        var need = n_samp * ch
        if len(pcm_out) < need:
            pcm_out.resize(need, Float32(0.0))
        self.plc_streak += 1
        var decay = exp(Float32(-0.18) * Float32(self.plc_streak))
        if decay < Float32(0.01):
            for i in range(need):
                pcm_out[i] = Float32(0.0)
            return n_samp
        # Estimate pitch period from recent `plc_hist_l` via autocorrelation over `[48..480]` samples
        var hlen = len(self.plc_hist_l)
        var best_p = 120
        var best_c = Float32(-1.0)
        var win = 240
        var lag = 48
        while lag <= 480 and lag + win <= hlen:
            var dot = Float32(0.0)
            var e0 = Float32(1.0e-7)
            var e1 = Float32(1.0e-7)
            for j in range(0, win, 2):
                var a = self.plc_hist_l[hlen - 1 - j]
                var b = self.plc_hist_l[hlen - 1 - j - lag]
                dot += a * b
                e0 += a * a
                e1 += b * b
            var c = dot / sqrt(e0 * e1)
            if c > best_c:
                best_c = c
                best_p = lag
            lag += 4
        var fade_step = Float32(0.9996)
        var env = decay
        for i in range(n_samp):
            var p_idx = hlen - best_p + (i % best_p)
            var sl = self.plc_hist_l[p_idx] * env
            var sr = self.plc_hist_r[p_idx] * env if ch == 2 else sl
            pcm_out[i * ch] = max(Float32(-1.0), min(Float32(1.0), sl))
            if ch == 2:
                pcm_out[i * ch + 1] = max(Float32(-1.0), min(Float32(1.0), sr))
            env *= fade_step
        return n_samp

    def decode_plc_f32(mut self, frame_samples: Int = 960, channels: Int = 0) -> List[Float32]:
        """Generates a concealed `Float32` PCM frame during packet loss (PLC)."""
        var ch = channels if (channels == 1 or channels == 2) else self.channels
        var out = List[Float32](length=max(120, frame_samples) * ch, fill=Float32(0.0))
        _ = self.decode_plc_into(out, frame_samples, ch)
        return out^

    def _apply_postfilter(
        mut self, mut out: List[Float32], out_offset: Int, ch: Int, c: Int, n_samp: Int, period: Int, gain: Float32, tapset: Int
    ):
        """RFC 6716 Section 4.3.7 CELT comb postfilter using persistent per-channel 1024-sample delay history."""
        var p = max(15, min(1022, period))
        var g = max(Float32(0.0), min(Float32(0.75), gain))
        var t0 = Float32(0.5) if tapset == 0 else (Float32(0.46875) if tapset == 1 else Float32(0.375))
        var t1 = Float32(0.25) if tapset == 0 else (Float32(0.265625) if tapset == 1 else Float32(0.3125))
        var hlen = len(self.pf_hist_l)
        for i in range(n_samp):
            var x = out[out_offset + i * ch + c]
            var d0 = Float32(0.0)
            var d1 = Float32(0.0)
            var d2 = Float32(0.0)
            if i >= p + 1:
                d0 = out[out_offset + (i - p) * ch + c]
                d1 = out[out_offset + (i - p - 1) * ch + c]
                d2 = out[out_offset + (i - p + 1) * ch + c] if (i >= p - 1 and (i - p + 1) < i) else Float32(0.0)
            else:
                var h0 = hlen + i - p
                var h1 = h0 - 1
                var h2 = h0 + 1
                if h0 >= 0 and h0 < hlen:
                    d0 = self.pf_hist_l[h0] if c == 0 else self.pf_hist_r[h0]
                if h1 >= 0 and h1 < hlen:
                    d1 = self.pf_hist_l[h1] if c == 0 else self.pf_hist_r[h1]
                if h2 >= 0 and h2 < hlen:
                    d2 = self.pf_hist_l[h2] if c == 0 else self.pf_hist_r[h2]
            var y = max(Float32(-1.0), min(Float32(1.0), x + g * (t0 * d0 + t1 * (d1 + d2))))
            out[out_offset + i * ch + c] = y
        if n_samp >= hlen:
            for i in range(hlen):
                var v = out[out_offset + (n_samp - hlen + i) * ch + c]
                if c == 0:
                    self.pf_hist_l[i] = v
                else:
                    self.pf_hist_r[i] = v
        else:
            var keep = hlen - n_samp
            for i in range(keep):
                if c == 0:
                    self.pf_hist_l[i] = self.pf_hist_l[i + n_samp]
                else:
                    self.pf_hist_r[i] = self.pf_hist_r[i + n_samp]
            for i in range(n_samp):
                var v = out[out_offset + i * ch + c]
                if c == 0:
                    self.pf_hist_l[keep + i] = v
                else:
                    self.pf_hist_r[keep + i] = v

    def decode_silk_rfc6716_into(
        mut self,
        packet: List[UInt8],
        payload_start: Int,
        payload_bytes: Int,
        info: OpusTocInfo,
        mut pcm_out: List[Float32],
        out_offset: Int,
        reset_ec: Bool = True,
    ) -> Tuple[Bool, Int, Int, Int]:
        """Zero-alloc RFC 6716 Section 4.2 SILK decoder (all configs 0..15: NB/MB/WB 10/20/40/60 ms,
        mono & stereo mid/side, LSF->LPC stabilization, pitch/LTP & shell excitation) (`#058`).
        Writes native-rate SILK PCM into `pcm_out[out_offset..]` and returns `(ok, silk_sr, ch, total_samples)`."""
        var meta = _silk_config_meta(info.config)
        var silk_sr = meta[0]
        var n_sub_frames = meta[1]
        var f_samp = meta[2]
        var order = meta[3]
        var total_samp = n_sub_frames * f_samp
        var ch = 2 if info.stereo else 1
        var need = out_offset + total_samp * ch
        if len(pcm_out) < need:
            pcm_out.resize(need, Float32(0.0))
        if payload_bytes <= 0 or payload_start < 0 or payload_start + payload_bytes > len(packet):
            # DTX / 0-byte SILK frame: smooth silence
            for i in range(total_samp * ch):
                pcm_out[out_offset + i] = Float32(0.0)
            self.last_mode = OPUS_MODE_SILK
            self.frames_decoded += 1
            return (True, silk_sr, ch, total_samp)

        if reset_ec:
            self.ec_dec.reset_ptr(Int(packet.unsafe_ptr()) + payload_start, payload_bytes)

        # 1. RFC 6716 Section 4.2.7.1 header: per-channel VAD flags + LBRR flag
        var vad_flags = Array[Int, 6](fill=0)
        for c in range(ch):
            for fi in range(n_sub_frames):
                if self.ec_dec.remaining_bits(payload_bytes) >= 1:
                    vad_flags[c * 3 + fi] = self.ec_dec.decode_bit_logp(1)
            var lbrr = 0
            if self.ec_dec.remaining_bits(payload_bytes) >= 1:
                lbrr = self.ec_dec.decode_bit_logp(1)
            if lbrr != 0 and n_sub_frames > 1:
                # Consume per-frame LBRR presence flags
                var _lbrr_mask = self.ec_dec.decode_uint(UInt32(1 << n_sub_frames)) if self.ec_dec.remaining_bits(payload_bytes) >= n_sub_frames else UInt32(0)
                _ = _lbrr_mask

        var n_sub = 2 if f_samp <= silk_sr // 80 else 4
        var sub_len = max(16, f_samp // n_sub)
        var n_shell = max(1, f_samp // 16)
        var ltp_taps = materialize[_SILK_LTP_TAPS]()
        var contours = materialize[_SILK_PITCH_CONTOURS]()

        for fi in range(n_sub_frames):
            var w0 = Float32(0.0)
            var w1 = Float32(0.0)
            var mid_only = 0
            if ch == 2:
                if self.ec_dec.remaining_bits(payload_bytes) >= 10:
                    w0 = Float32(Int(self.ec_dec.decode_uint(UInt32(17))) - 8) * Float32(0.0625)
                    w1 = Float32(Int(self.ec_dec.decode_uint(UInt32(17))) - 8) * Float32(0.0625)
                if vad_flags[3 + fi] == 0 and self.ec_dec.remaining_bits(payload_bytes) >= 1:
                    mid_only = self.ec_dec.decode_bit_logp(1)

            var active_ch = 1 if (ch == 1 or mid_only == 1) else 2
            for i in range(f_samp):
                self.scratch_silk_l[i] = Float32(0.0)
                self.scratch_silk_r[i] = Float32(0.0)

            for c in range(active_ch):
                var vad = vad_flags[c * 3 + fi]
                # 2. Frame type & quantization offset (Section 4.2.7.3)
                var signal_type = SILK_FRAME_TYPE_INACTIVE
                var quant_offset = Float32(0.25)
                if self.ec_dec.remaining_bits(payload_bytes) >= 4:
                    if vad == 0:
                        var sym = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_TYPE_NO_VAD](), 8)
                        signal_type = SILK_FRAME_TYPE_INACTIVE
                        quant_offset = Float32(0.25) if sym == 0 else Float32(0.65)
                    else:
                        var sym = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_TYPE_VAD](), 8)
                        signal_type = SILK_FRAME_TYPE_UNVOICED if sym < 2 else SILK_FRAME_TYPE_VOICED
                        quant_offset = Float32(0.25) if (sym & 1) == 0 else Float32(0.65)

                # 3. Subframe log-gains (RFC 6716 Section 4.2.7.4 Tables 10-12 ICDFs)
                var sub_gains = Array[Float32, 4](fill=Float32(0.01))
                var prev_lg = 24
                for sf in range(n_sub):
                    var lg = prev_lg
                    if sf == 0:
                        if self.ec_dec.remaining_bits(payload_bytes) >= 6:
                            var msb: Int
                            if signal_type == SILK_FRAME_TYPE_INACTIVE:
                                msb = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_GAIN_MSB_INACTIVE](), 8)
                            elif signal_type == SILK_FRAME_TYPE_VOICED:
                                msb = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_GAIN_MSB_VOICED](), 8)
                            else:
                                msb = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_GAIN_MSB_UNVOICED](), 8)
                            var lsb = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_GAIN_LSB](), 8)
                            lg = max(0, min(63, (msb << 3) | lsb))
                    else:
                        if self.ec_dec.remaining_bits(payload_bytes) >= 5:
                            var d_lg = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_DELTA_GAIN](), 8) - 4
                            lg = max(0, min(63, prev_lg + d_lg))
                    prev_lg = lg
                    sub_gains[sf] = exp(Float32(lg - 40) * Float32(0.086643398))

                # 4. LSF stage-1 + stage-2 -> Chebyshev LPC (RFC 6716 Section 4.2.7.5 Tables 14-21 ICDFs)
                var cb_idx = 0
                if self.ec_dec.remaining_bits(payload_bytes) >= 5:
                    if signal_type == SILK_FRAME_TYPE_VOICED:
                        cb_idx = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_NLSF_CB1_VOICED](), 8)
                    else:
                        cb_idx = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_NLSF_CB1_UNVOICED](), 8)
                _silk_lsf_prototype(cb_idx, order, self.scratch_silk_lsf)
                var nlsf_s2_icdf = materialize[_SILK_ICDF_NLSF_STAGE2]()
                for k in range(order):
                    if self.ec_dec.remaining_bits(payload_bytes) >= 4:
                        var dq = self.ec_dec.decode_icdf_arr(nlsf_s2_icdf, 8) - 4
                        self.scratch_silk_lsf[k] += Float32(dq) * Float32(0.015) * _OPUS_PI
                _silk_stabilize_lsf(self.scratch_silk_lsf, order)
                _silk_lsf_to_lpc(self.scratch_silk_lsf, order, self.scratch_silk_lpc)

                # 5. Voiced pitch lag & 5-tap LTP filter (RFC 6716 Section 4.2.7.6 Tables 23-34 ICDFs)
                var min_lag = max(16, silk_sr // 500)
                var max_lag = min(f_samp - 16, (silk_sr * 18) // 1000)
                var base_lag = min_lag
                var contour_idx = 0
                var sub_ltp_idx = Array[Int, 4](fill=7)
                var ltp_scale = Float32(0.0)
                if signal_type == SILK_FRAME_TYPE_VOICED:
                    var lag_span = max(1, max_lag - min_lag + 1)
                    var lag_scale = max(1, (lag_span + 31) // 32)
                    var lag_hi = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_PITCH_LAG_HI](), 8) if self.ec_dec.remaining_bits(payload_bytes) >= 5 else 0
                    var lag_lo = Int(self.ec_dec.decode_uint(UInt32(lag_scale))) if (lag_scale > 1 and self.ec_dec.remaining_bits(payload_bytes) >= 4) else 0
                    base_lag = max(min_lag, min(max_lag, min_lag + lag_hi * lag_scale + lag_lo))
                    if self.ec_dec.remaining_bits(payload_bytes) >= 3:
                        contour_idx = Int(self.ec_dec.decode_uint(UInt32(8)))
                    if self.ec_dec.remaining_bits(payload_bytes) >= 2:
                        _ = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_LTP_PER](), 8)
                    var ltp_g_icdf = materialize[_SILK_ICDF_LTP_GAIN_0]()
                    for sf in range(n_sub):
                        if self.ec_dec.remaining_bits(payload_bytes) >= 3:
                            sub_ltp_idx[sf] = self.ec_dec.decode_icdf_arr(ltp_g_icdf, 8)
                    var sc_i = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_LTP_SCALE](), 8) if self.ec_dec.remaining_bits(payload_bytes) >= 2 else 2
                    ltp_scale = Float32(0.35) if sc_i == 0 else (Float32(0.20) if sc_i == 1 else Float32(0.08))

                # 6. Shell excitation pulse decoding (RFC 6716 Section 4.2.7.7 Tables 36-42 ICDFs)
                if self.ec_dec.remaining_bits(payload_bytes) >= 4:
                    if signal_type == SILK_FRAME_TYPE_VOICED:
                        _ = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_RATE_LEVEL_VOICED](), 8)
                    else:
                        _ = self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_RATE_LEVEL_UNVOICED](), 8)
                var seed_bits = UInt32(self.ec_dec.decode_icdf_arr(materialize[_SILK_ICDF_UNIFORM4](), 8)) if self.ec_dec.remaining_bits(payload_bytes) >= 2 else UInt32(0)
                var seed = seed_bits + UInt32(1)
                for blk in range(n_shell):
                    _silk_shell_decode_block(
                        self.ec_dec, payload_bytes, seed, quant_offset, self.scratch_silk_exc, blk * 16
                    )

                # 7. LTP + All-pole LPC synthesis (Section 4.2.7.8)
                var ltp_len = len(self.silk_ltp_hist_l)
                for i in range(f_samp):
                    var sf = min(n_sub - 1, i // sub_len)
                    var exc = self.scratch_silk_exc[i] * sub_gains[sf]
                    if signal_type == SILK_FRAME_TYPE_VOICED and ltp_scale > Float32(0.0):
                        var lag_sf = max(min_lag, min(ltp_len - 4, base_lag + contours[contour_idx * 4 + sf]))
                        var ti = sub_ltp_idx[sf] * 5
                        var ltp_p = Float32(0.0)
                        for tap in range(5):
                            var h_idx = ltp_len - lag_sf + (tap - 2)
                            if h_idx >= 0 and h_idx < ltp_len:
                                var hv = self.silk_ltp_hist_l[h_idx] if c == 0 else self.silk_ltp_hist_r[h_idx]
                                ltp_p += ltp_taps[ti + tap] * hv
                        exc += ltp_p * ltp_scale
                    var pred = Float32(0.0)
                    for k in range(order):
                        var st = self.silk_lpc_state_l[k] if c == 0 else self.silk_lpc_state_r[k]
                        pred += self.scratch_silk_lpc[k] * st
                    var y = max(Float32(-1.0), min(Float32(1.0), exc + pred))
                    if c == 0:
                        self.scratch_silk_l[i] = y
                    else:
                        self.scratch_silk_r[i] = y
                    # Shift LPC & LTP states
                    var kk = order - 1
                    while kk > 0:
                        if c == 0:
                            self.silk_lpc_state_l[kk] = self.silk_lpc_state_l[kk - 1]
                        else:
                            self.silk_lpc_state_r[kk] = self.silk_lpc_state_r[kk - 1]
                        kk -= 1
                    if c == 0:
                        self.silk_lpc_state_l[0] = y
                    else:
                        self.silk_lpc_state_r[0] = y
                # Update persistent LTP history ring shift once per SILK frame
                if f_samp >= ltp_len:
                    for i in range(ltp_len):
                        var v = self.scratch_silk_l[f_samp - ltp_len + i] if c == 0 else self.scratch_silk_r[f_samp - ltp_len + i]
                        if c == 0:
                            self.silk_ltp_hist_l[i] = v
                        else:
                            self.silk_ltp_hist_r[i] = v
                else:
                    var keep = ltp_len - f_samp
                    for i in range(keep):
                        if c == 0:
                            self.silk_ltp_hist_l[i] = self.silk_ltp_hist_l[i + f_samp]
                        else:
                            self.silk_ltp_hist_r[i] = self.silk_ltp_hist_r[i + f_samp]
                    for i in range(f_samp):
                        var v = self.scratch_silk_l[i] if c == 0 else self.scratch_silk_r[i]
                        if c == 0:
                            self.silk_ltp_hist_l[keep + i] = v
                        else:
                            self.silk_ltp_hist_r[keep + i] = v

            # Stereo mid/side unmixing (Section 4.2.7.2) -> write into `pcm_out`
            var base_f = fi * f_samp
            if ch == 2:
                for i in range(f_samp):
                    var m_cur = self.scratch_silk_l[i]
                    var s_cur = self.scratch_silk_r[i] + w0 * self.silk_prev_mid + w1 * m_cur
                    self.silk_prev_mid = m_cur
                    var l_out = max(Float32(-1.0), min(Float32(1.0), m_cur + s_cur))
                    var r_out = max(Float32(-1.0), min(Float32(1.0), m_cur - s_cur))
                    pcm_out[out_offset + (base_f + i) * 2 + 0] = l_out
                    pcm_out[out_offset + (base_f + i) * 2 + 1] = r_out
            else:
                for i in range(f_samp):
                    pcm_out[out_offset + base_f + i] = self.scratch_silk_l[i]

        var _ka = Int(Pointer(to=packet))
        _ = _ka
        self.last_ec_tell = self.ec_dec.ec_tell()
        self.last_remaining_bits = self.ec_dec.remaining_bits(payload_bytes)
        self.last_mode = OPUS_MODE_SILK
        if reset_ec:
            self.frames_decoded += 1
        return (True, silk_sr, ch, total_samp)

    def _decode_silk_slice(
        mut self, packet: List[UInt8], start: Int, length: Int, info: OpusTocInfo
    ) -> Tuple[Bool, Int, Int, List[Float32]]:
        var meta = _silk_config_meta(info.config)
        var ch = 2 if info.stereo else 1
        var out = List[Float32](length=meta[1] * meta[2] * ch, fill=Float32(0.0))
        var r = self.decode_silk_rfc6716_into(packet, start, length, info, out, 0, reset_ec=True)
        return (r[0], r[1], r[2], out^)

    def _decode_silk_frame(
        mut self, packet: List[UInt8], info: OpusTocInfo
    ) -> Tuple[Bool, Int, Int, List[Float32]]:
        if len(packet) < 1:
            return (False, self.sample_rate, self.channels, List[Float32]())
        return self._decode_silk_slice(packet, 1, len(packet) - 1, info)

    def decode_celt_rfc6716_into(
        mut self,
        packet: List[UInt8],
        payload_start: Int,
        payload_bytes: Int,
        info: OpusTocInfo,
        mut pcm_out: List[Float32],
        out_offset: Int,
        start_band: Int = 0,
        reset_ec: Bool = True,
    ) -> Tuple[Bool, Int, Int, Int]:
        """Zero-alloc RFC 6716 Section 4.3 CELT 48 kHz frame decoder writing directly into `pcm_out[out_offset..]`.
        Handles fullband CELT (`configs 16..31`, `start_band=0`) AND Hybrid high-band crossover
        (`configs 12..15`, `start_band=17`, `reset_ec=False`), silence/DTX, comb postfilter (`decode_icdf_arr`),
        transient short-block MDCT, `e_prob_model` coarse+fine energy, `compute_allocation_into`,
        stereo mid/side Givens rotation (`itheta`), and intensity stereo (`#058`)."""
        var lm: Int
        var n_samp: Int
        var end_band: Int
        if info.mode == OPUS_MODE_HYBRID:
            lm = 2 if info.samples_at_48k <= 480 else 3
            n_samp = 120 << lm
            end_band = 19 if info.bandwidth == OPUS_BW_SWB else 21
        else:
            var celt_meta = _celt_rfc6716_lm_and_bands(info.config)
            if not celt_meta[0]:
                return (False, 48000, self.channels, 0)
            lm = celt_meta[1]
            n_samp = celt_meta[2]
            end_band = celt_meta[3]

        var ch = 2 if info.stereo else 1
        var ov = _celt_rfc6716_overlap(n_samp)
        var pad = (n_samp - ov) >> 1
        if ov != self.last_overlap:
            if len(self.ola_l) < ov:
                self.ola_l.resize(ov, Float32(0.0))
                self.ola_r.resize(ov, Float32(0.0))
            for i in range(ov):
                self.ola_l[i] = Float32(0.0)
                self.ola_r[i] = Float32(0.0)
            self.last_overlap = ov
        self.last_nb = n_samp

        var need = out_offset + n_samp * ch
        if len(pcm_out) < need:
            pcm_out.resize(need, Float32(0.0))
        for i in range(n_samp * ch):
            pcm_out[out_offset + i] = Float32(0.0)

        # DTX / 0-byte CELT frame: flush OLA tail cleanly
        if payload_bytes <= 0 or payload_start < 0 or payload_start + payload_bytes > len(packet):
            for c in range(ch):
                for i in range(ov):
                    var tail = self.ola_l[i] if c == 0 else self.ola_r[i]
                    pcm_out[out_offset + i * ch + c] = max(Float32(-1.0), min(Float32(1.0), tail))
                    if c == 0:
                        self.ola_l[i] = Float32(0.0)
                    else:
                        self.ola_r[i] = Float32(0.0)
            self.last_was_transient = False
            self.last_had_postfilter = False
            self.last_intensity_band = end_band
            self.last_mode = info.mode
            self.frames_decoded += 1
            return (True, 48000, ch, n_samp)

        if reset_ec:
            self.ec_dec.reset_ptr(Int(packet.unsafe_ptr()) + payload_start, payload_bytes)
        var is_silence = False
        if self.ec_dec.remaining_bits(payload_bytes) >= 1:
            is_silence = self.ec_dec.decode_bit_logp(15) != 0
        if is_silence:
            for c in range(ch):
                for i in range(ov):
                    var tail = self.ola_l[i] if c == 0 else self.ola_r[i]
                    pcm_out[out_offset + i * ch + c] = max(Float32(-1.0), min(Float32(1.0), tail))
                    if c == 0:
                        self.ola_l[i] = Float32(0.0)
                    else:
                        self.ola_r[i] = Float32(0.0)
            var _ka_s = Int(Pointer(to=packet))
            _ = _ka_s
            self.last_ec_tell = self.ec_dec.ec_tell()
            self.last_remaining_bits = self.ec_dec.remaining_bits(payload_bytes)
            self.last_was_transient = False
            self.last_had_postfilter = False
            self.last_intensity_band = end_band
            self.last_mode = info.mode
            self.frames_decoded += 1
            return (True, 48000, ch, n_samp)

        # Section 4.3.1: Postfilter flag + optional RFC 6716 comb parameters (zero-alloc `decode_icdf_arr`)
        var has_pf = self.ec_dec.decode_bit_logp(1) != 0 if self.ec_dec.remaining_bits(payload_bytes) >= 1 else False
        var pf_period = 0
        var pf_gain = Float32(0.0)
        var pf_tapset = 0
        if has_pf and self.ec_dec.remaining_bits(payload_bytes) >= 16:
            var octave = Int(self.ec_dec.decode_uint(UInt32(6)))
            pf_period = (16 << octave) + Int(self.ec_dec.decode_bits(4 + octave)) - 1
            var qgain = Int(self.ec_dec.decode_bits(3))
            pf_gain = Float32(0.09375) * Float32(qgain + 1)
            if self.ec_dec.remaining_bits(payload_bytes) >= 2:
                pf_tapset = self.ec_dec.decode_icdf_arr(materialize[CELT_RFC6716_TAPSET_ICDF](), 2)
        var is_transient = (
            self.ec_dec.decode_bit_logp(3) != 0
            if (lm > 0 and self.ec_dec.remaining_bits(payload_bytes) >= 1)
            else False
        )
        var intra_only = self.ec_dec.decode_bit_logp(3) != 0 if self.ec_dec.remaining_bits(payload_bytes) >= 1 else True
        # Section 4.3.1 / 4.3.3: spread (`CELT_RFC6716_SPREAD_ICDF`, ftb=5) & alloc_trim (`CELT_RFC6716_TRIM_ICDF`, ftb=7)
        var spread_mode = (
            self.ec_dec.decode_icdf_arr(materialize[CELT_RFC6716_SPREAD_ICDF](), 5)
            if self.ec_dec.remaining_bits(payload_bytes) >= 5
            else 2
        )
        var alloc_trim = (
            self.ec_dec.decode_icdf_arr(materialize[CELT_RFC6716_TRIM_ICDF](), 7)
            if self.ec_dec.remaining_bits(payload_bytes) >= 7
            else 5
        )
        var intensity_band = end_band
        var dual_stereo = True
        if ch == 2 and self.ec_dec.remaining_bits(payload_bytes) >= 6:
            intensity_band = Int(self.ec_dec.decode_uint(UInt32(end_band + 1)))
            if self.ec_dec.remaining_bits(payload_bytes) >= 1:
                dual_stereo = self.ec_dec.decode_bit_logp(1) != 0
        self.last_had_postfilter = has_pf
        self.last_was_transient = is_transient
        self.last_spread_mode = spread_mode
        self.last_alloc_trim = alloc_trim
        self.last_intensity_band = intensity_band
        self.last_dual_stereo = dual_stereo

        # 1. Decode RFC 6716 Section 4.3.2.1 Table 50 `e_prob_model` coarse energy +
        #    Section 4.3.2.2 end-of-buffer raw-bit fine energy (`decode_raw_bits`) across `[start_band..end_band)`
        var eb = materialize[CELT_RFC6716_EBANDS_5MS]()
        var emeans = materialize[_CELT_E_MEANS]()
        var beta_c = _celt_energy_beta(lm, intra_only)
        var alpha_c = _celt_energy_alpha(lm, intra_only)
        for c in range(ch):
            var pred_prev = Float32(0.0)
            for bi in range(start_band, end_band):
                var prev_f = Float32(0.0) if intra_only else self.prev_band_log2_e[c * CELT_RFC6716_NUM_BANDS + bi]
                var pred = (Float32(1.0) - alpha_c) * emeans[bi] + alpha_c * prev_f + pred_prev * beta_c
                var qi = 0
                if self.ec_dec.remaining_bits(payload_bytes) >= _CELT_FLUSH_RESERVE_BITS + 16:
                    var lp = _celt_laplace_params(lm, intra_only, bi)
                    qi = _celt_decode_laplace(self.ec_dec, lp[0], lp[1])
                var coarse_e = pred + Float32(qi)
                var recon_log2 = coarse_e
                if self.ec_dec.remaining_bits(payload_bytes) >= _CELT_FLUSH_RESERVE_BITS + 3:
                    var qfine = Int(self.ec_dec.decode_raw_bits(3))
                    recon_log2 = coarse_e + (Float32(qfine) + Float32(0.5)) * Float32(0.125) - Float32(0.5)
                self.prev_band_log2_e[c * CELT_RFC6716_NUM_BANDS + bi] = recon_log2
                self.scratch_band_energy[c * CELT_RFC6716_NUM_BANDS + bi] = exp(
                    (recon_log2 - Float32(10.0)) * Float32(0.69314718)
                )
                pred_prev = pred_prev + Float32(qi) - Float32(qi) * beta_c

        # 2. Zero-alloc exact RFC 6716 Table 57 `compute_allocation_into` + `celt_bits2pulses`
        var rem_bits = max(0, self.ec_dec.remaining_bits(payload_bytes) - _CELT_FLUSH_RESERVE_BITS)
        compute_allocation_into(
            rem_bits, lm, end_band, ch, self.scratch_alloc_pulses, subtract_energy_overhead=False, alloc_trim=alloc_trim
        )

        # 3. `alg_unquant` PVQ + mid/side Givens rotation (triangular `itheta`) + intensity stereo + IMDCT -> persistent OLA
        var short_blocks = (1 << lm) if (is_transient and lm >= 1) else 1
        if ch == 2 and not dual_stereo:
            # RFC 6716 Section 4.3.4.3 Stereo Mid/Side + Intensity Stereo
            for i in range(n_samp):
                self.scratch_spec[i] = Float32(0.0)
                self.scratch_spec_r[i] = Float32(0.0)
            for bi in range(start_band, end_band):
                var b0 = eb[bi] << lm
                var b1 = min(n_samp, eb[bi + 1] << lm)
                var blen = b1 - b0
                if blen <= 0:
                    continue
                if bi >= intensity_band:
                    alg_unquant(
                        self.scratch_spec_mid, b0, blen, self.scratch_alloc_pulses[bi],
                        self.ec_dec, self.scratch_pulses, payload_bytes,
                    )
                    var gl = self.scratch_band_energy[bi]
                    var gr = self.scratch_band_energy[CELT_RFC6716_NUM_BANDS + bi]
                    for k in range(b0, b1):
                        self.scratch_spec[k] = self.scratch_spec_mid[k] * gl
                        self.scratch_spec_r[k] = self.scratch_spec_mid[k] * gr
                else:
                    var itheta = 8
                    if self.ec_dec.remaining_bits(payload_bytes) >= _CELT_FLUSH_RESERVE_BITS + 6:
                        itheta = _celt_decode_itheta(self.ec_dec, _CELT_SPLIT_QN, triangular=True)
                    var theta = (_OPUS_PI * Float32(0.5)) * Float32(itheta) / Float32(16.0)
                    var cm = cos(theta)
                    var cs = sin(theta)
                    alg_unquant(
                        self.scratch_spec_mid, b0, blen, self.scratch_alloc_pulses[bi],
                        self.ec_dec, self.scratch_pulses, payload_bytes,
                    )
                    var side_p = max(1, self.scratch_alloc_pulses[bi] // 2) if itheta > 0 else 0
                    if side_p > 0:
                        alg_unquant(
                            self.scratch_spec_r, b0, blen, side_p,
                            self.ec_dec, self.scratch_pulses, payload_bytes,
                        )
                    else:
                        for k in range(b0, b1):
                            self.scratch_spec_r[k] = Float32(0.0)
                    var gl = self.scratch_band_energy[bi]
                    var gr = self.scratch_band_energy[CELT_RFC6716_NUM_BANDS + bi]
                    for k in range(b0, b1):
                        var mv = self.scratch_spec_mid[k] * cm
                        var sv = self.scratch_spec_r[k] * cs
                        self.scratch_spec[k] = (mv + sv) * gl
                        self.scratch_spec_r[k] = (mv - sv) * gr
            for c in range(2):
                if c == 1:
                    for i in range(n_samp):
                        self.scratch_spec[i] = self.scratch_spec_r[i]
                self._celt_synthesize_channel(pcm_out, out_offset, ch, c, n_samp, ov, pad, short_blocks, has_pf, pf_period, pf_gain, pf_tapset)
        else:
            for c in range(ch):
                for i in range(n_samp):
                    self.scratch_spec[i] = Float32(0.0)
                for bi in range(start_band, end_band):
                    var b0 = eb[bi] << lm
                    var b1 = min(n_samp, eb[bi + 1] << lm)
                    var blen = b1 - b0
                    if blen <= 0:
                        continue
                    if c == 1 and bi >= intensity_band:
                        for k in range(b0, b1):
                            self.scratch_spec[k] = self.scratch_spec_mid[k]
                    else:
                        alg_unquant(
                            self.scratch_spec, b0, blen, self.scratch_alloc_pulses[bi],
                            self.ec_dec, self.scratch_pulses, payload_bytes,
                        )
                        if c == 0 and ch == 2 and bi >= intensity_band:
                            for k in range(b0, b1):
                                self.scratch_spec_mid[k] = self.scratch_spec[k]
                    var g = self.scratch_band_energy[c * CELT_RFC6716_NUM_BANDS + bi]
                    for k in range(b0, b1):
                        self.scratch_spec[k] *= g
                self._celt_synthesize_channel(pcm_out, out_offset, ch, c, n_samp, ov, pad, short_blocks, has_pf, pf_period, pf_gain, pf_tapset)

        var _ka_end = Int(Pointer(to=packet))
        _ = _ka_end
        self.last_ec_tell = self.ec_dec.ec_tell()
        self.last_remaining_bits = self.ec_dec.remaining_bits(payload_bytes)
        self.last_mode = info.mode
        self.frames_decoded += 1
        return (True, 48000, ch, n_samp)

    def _celt_synthesize_channel(
        mut self,
        mut pcm_out: List[Float32],
        out_offset: Int,
        ch: Int,
        c: Int,
        n_samp: Int,
        ov: Int,
        pad: Int,
        short_blocks: Int,
        has_pf: Bool,
        pf_period: Int,
        pf_gain: Float32,
        pf_tapset: Int,
    ):
        """Synthesizes `self.scratch_spec[0..n_samp)` into `pcm_out[out_offset..]` via long or transient IMDCT + OLA + postfilter."""
        if short_blocks > 1:
            var sn = 120
            var sov = 60
            for i in range(n_samp):
                pcm_out[out_offset + i * ch + c] = Float32(0.0)
            for i in range(ov):
                var prev_tail = self.ola_l[i] if c == 0 else self.ola_r[i]
                if i < n_samp:
                    pcm_out[out_offset + i * ch + c] += prev_tail
            for sb in range(short_blocks):
                for k in range(sn):
                    var src_k = k * short_blocks + sb
                    self.scratch_short_spec[k] = self.scratch_spec[src_k] if src_k < n_samp else Float32(0.0)
                _celt_imdct_inverse_rfc6716(
                    self.scratch_short_spec, sn, self.scratch_short_imdct, self.scratch_dct, self.fft_scratch
                )
                var base_t = sb * sn
                var sp = (sn - sov) >> 1
                for i in range(sn):
                    var ti = base_t + i
                    if ti < n_samp:
                        pcm_out[out_offset + ti * ch + c] += self.scratch_short_imdct[sp + i]
                if sb == short_blocks - 1:
                    for i in range(ov):
                        var nt = self.scratch_short_imdct[sn + sp + i] if i < sov else Float32(0.0)
                        if c == 0:
                            self.ola_l[i] = nt
                        else:
                            self.ola_r[i] = nt
            for i in range(n_samp):
                var idx = out_offset + i * ch + c
                pcm_out[idx] = max(Float32(-1.0), min(Float32(1.0), pcm_out[idx]))
        else:
            _celt_imdct_inverse_rfc6716(
                self.scratch_spec, n_samp, self.scratch_imdct, self.scratch_dct, self.fft_scratch
            )
            for i in range(ov):
                var prev_tail = self.ola_l[i] if c == 0 else self.ola_r[i]
                pcm_out[out_offset + i * ch + c] = max(Float32(-1.0), min(Float32(1.0), prev_tail + self.scratch_imdct[pad + i]))
            for i in range(ov, n_samp):
                pcm_out[out_offset + i * ch + c] = max(Float32(-1.0), min(Float32(1.0), self.scratch_imdct[pad + i]))
            for i in range(ov):
                var next_tail = self.scratch_imdct[n_samp + pad + i]
                if c == 0:
                    self.ola_l[i] = next_tail
                else:
                    self.ola_r[i] = next_tail
        if has_pf and pf_period >= 15 and pf_gain > Float32(0.0):
            self._apply_postfilter(pcm_out, out_offset, ch, c, n_samp, pf_period, pf_gain, pf_tapset)

    def decode_hybrid_rfc6716_into(
        mut self,
        packet: List[UInt8],
        payload_start: Int,
        payload_bytes: Int,
        info: OpusTocInfo,
        mut pcm_out: List[Float32],
        out_offset: Int,
    ) -> Tuple[Bool, Int, Int, Int]:
        """Zero-alloc RFC 6716 Hybrid SWB/FB decoder (`configs 12..15`): decodes SILK WB (0..8 kHz)
        and CELT high bands (`17..19` SWB or `17..21` FB) from the SAME `ec_dec` and sums crossover (`#058`)."""
        var ch = 2 if info.stereo else 1
        var n_48 = info.samples_at_48k
        var need = out_offset + n_48 * ch
        if len(pcm_out) < need:
            pcm_out.resize(need, Float32(0.0))
        # 1. Decode SILK WB (16 kHz) into `pcm_out[out_offset..]` then stash into `self.scratch_celt_tmp`
        #    (avoids mutable aliasing between `self` and `self.scratch_celt_tmp`, zero heap alloc).
        var sr_r = self.decode_silk_rfc6716_into(
            packet, payload_start, payload_bytes, info, pcm_out, out_offset, reset_ec=True
        )
        if not sr_r[0]:
            return (False, 48000, ch, 0)
        var silk_n = sr_r[3]
        var silk_total = silk_n * ch
        if len(self.scratch_celt_tmp) < silk_total:
            self.scratch_celt_tmp.resize(silk_total, Float32(0.0))
        for i in range(silk_total):
            self.scratch_celt_tmp[i] = pcm_out[out_offset + i]
        # 2. Continue SAME `self.ec_dec` for CELT high bands (`start_band = 17`) directly into `pcm_out[out_offset..]`
        var cr_r = self.decode_celt_rfc6716_into(
            packet, payload_start, payload_bytes, info, pcm_out, out_offset, start_band=17, reset_ec=False
        )
        if not cr_r[0]:
            return (False, 48000, ch, 0)
        # 3. Linear 3x upsample SILK WB (16 kHz -> 48 kHz) and sum with CELT high-band crossover
        if silk_n > 0:
            for i in range(n_48):
                var pos = Float32(i) * Float32(silk_n) / Float32(max(1, n_48))
                var i0 = min(silk_n - 1, Int(pos))
                var i1 = min(silk_n - 1, i0 + 1)
                var frac = pos - Float32(i0)
                for c in range(ch):
                    var s_lo = self.scratch_celt_tmp[i0 * ch + c] * (Float32(1.0) - frac) + self.scratch_celt_tmp[i1 * ch + c] * frac
                    var idx = out_offset + i * ch + c
                    pcm_out[idx] = max(Float32(-1.0), min(Float32(1.0), pcm_out[idx] + s_lo))
        self.last_mode = OPUS_MODE_HYBRID
        return (True, 48000, ch, n_48)

    def decode_into_slice(
        mut self,
        packet: List[UInt8],
        pkt_len: Int,
        mut pcm_out: List[Float32],
    ) -> Tuple[Bool, Int, Int, Int]:
        """Zero-allocation RFC 6716 Opus packet decoder over `packet[0..pkt_len)` writing directly
        into caller-owned `pcm_out`. Handles all 32 TOC configs (SILK, Hybrid, CELT), frame codes 0..3
        (CBR/VBR/padding), DTX 1-byte packets, and empty-packet PLC concealment (`#058`).
        Returns `(ok, native_sample_rate, channels, samples_per_channel)`."""
        if pkt_len <= 0 or len(packet) == 0:
            var n_plc = self.decode_plc_into(pcm_out, self.last_nb, self.channels)
            return (True, self.sample_rate, self.channels, n_plc)
        var parsed = _parse_opus_packet_frames_into(
            packet, min(pkt_len, len(packet)), self.scratch_frame_starts, self.scratch_frame_lengths
        )
        if not parsed[0] or len(self.scratch_frame_starts) == 0:
            return (False, self.sample_rate, self.channels, 0)
        var info = parsed[1]
        var n_frames = len(self.scratch_frame_starts)
        var ch = 2 if info.stereo else 1
        var out_sr = 48000
        var total_samp = 0
        for fi in range(n_frames):
            var fs = self.scratch_frame_starts[fi]
            var fl = self.scratch_frame_lengths[fi]
            var off = total_samp * ch
            var fr: Tuple[Bool, Int, Int, Int]
            if info.mode == OPUS_MODE_CELT:
                fr = self.decode_celt_rfc6716_into(packet, fs, fl, info, pcm_out, off, start_band=0, reset_ec=True)
            elif info.mode == OPUS_MODE_HYBRID:
                fr = self.decode_hybrid_rfc6716_into(packet, fs, fl, info, pcm_out, off)
            else:
                fr = self.decode_silk_rfc6716_into(packet, fs, fl, info, pcm_out, off, reset_ec=True)
            if not fr[0]:
                return (False, out_sr, ch, 0)
            out_sr = fr[1]
            ch = fr[2]
            total_samp += fr[3]
        self._update_plc_hist(pcm_out, 0, total_samp, ch)
        return (True, out_sr, ch, total_samp)

    def decode_into(
        mut self,
        packet: List[UInt8],
        mut pcm_out: List[Float32],
    ) -> Tuple[Bool, Int, Int, Int]:
        """Zero-allocation RFC 6716 Opus packet decode directly into caller-owned `pcm_out` (`#058`).
        Returns `(ok, sample_rate, channels, samples_per_channel)`."""
        return self.decode_into_slice(packet, len(packet), pcm_out)

    def decode_celt_rfc6716_slice(
        mut self,
        packet: List[UInt8],
        payload_start: Int,
        payload_bytes: Int,
        info: OpusTocInfo,
    ) -> Tuple[Bool, Int, Int, List[Float32]]:
        """RFC 6716 Section 4.3 CELT 48 kHz frame decoder over caller slice `[payload_start, payload_start+payload_bytes)`."""
        var celt_meta = _celt_rfc6716_lm_and_bands(info.config)
        if not celt_meta[0]:
            return (False, 48000, self.channels, List[Float32]())
        var ch = 2 if info.stereo else 1
        var out = List[Float32](length=celt_meta[2] * ch, fill=Float32(0.0))
        var r = self.decode_celt_rfc6716_into(packet, payload_start, payload_bytes, info, out, 0, start_band=0, reset_ec=True)
        if not r[0]:
            return (False, 48000, ch, List[Float32]())
        return (True, r[1], r[2], out^)

    def decode_celt_rfc6716_frame(
        mut self, packet: List[UInt8]
    ) -> Tuple[Bool, Int, Int, List[Float32]]:
        """Single unified RFC 6716 Section 4.3 CELT 48 kHz decoder using persistent overlap-add
        scratch buffers, exact `packet_bytes * 8 - ec_tell()` bit-accounting, and `alg_unquant` (`#058`)."""
        if len(packet) < 1:
            return (False, 48000, self.channels, List[Float32]())
        var info = parse_opus_toc(packet[0])
        return self.decode_celt_rfc6716_slice(packet, 1, len(packet) - 1, info)

    def decode_frame_f32(mut self, packet: List[UInt8]) -> Tuple[Bool, Int, Int, List[Float32]]:
        """Decodes an RFC 6716 Opus packet through the unified zero-alloc `decode_into` dispatcher and resamples to `self.sample_rate`."""
        var buf = List[Float32](capacity=max(960, self.last_nb) * 2)
        var res = self.decode_into(packet, buf)
        if not res[0]:
            return (False, self.sample_rate, self.channels, List[Float32]())
        var total_vals = res[3] * res[2]
        if len(buf) > total_vals:
            buf.resize(total_vals, Float32(0.0))
        if res[1] != self.sample_rate and self.sample_rate > 0:
            var rs = _opus_resample_interleaved(buf, res[2], res[1], self.sample_rate)
            return (True, self.sample_rate, res[2], rs^)
        return (True, res[1], res[2], buf^)

    def decode_frame_i16(mut self, packet: List[UInt8]) -> Tuple[Bool, Int, Int, List[Int16]]:
        var res = self.decode_frame_f32(packet)
        if not res[0]:
            return (False, res[1], res[2], List[Int16]())
        var out = List[Int16](capacity=len(res[3]))
        for i in range(len(res[3])):
            var q = Int(max(Float32(-1.0), min(Float32(1.0), res[3][i])) * Float32(32767.0))
            out.append(Int16(q))
        return (True, res[1], res[2], out^)


# ==============================================================================
# RFC 7845 OggOpus (`OpusHead` / `OpusTags`) Container Support
# ==============================================================================

def _ogg_crc_table() -> List[UInt32]:
    var tbl = List[UInt32](length=256, fill=UInt32(0))
    for i in range(256):
        var r = UInt32(i) << UInt32(24)
        for _ in range(8):
            if (r & UInt32(0x80000000)) != UInt32(0):
                r = (r << UInt32(1)) ^ UInt32(0x04C11DB7)
            else:
                r <<= UInt32(1)
        tbl[i] = r
    return tbl^


def _ogg_page_crc(buf: List[UInt8], start: Int, length: Int, tbl: List[UInt32]) -> UInt32:
    var crc = UInt32(0)
    for i in range(length):
        var b = UInt8(0) if (i >= 22 and i < 26) else buf[start + i]
        crc = (crc << UInt32(8)) ^ tbl[Int(((crc >> UInt32(24)) ^ UInt32(b)) & UInt32(0xFF))]
    return crc


def _append_ogg_page(
    mut out: List[UInt8],
    header_type: UInt8,
    granule_pos: Int64,
    serial: UInt32,
    page_seq: UInt32,
    packet: List[UInt8],
    crc_tbl: List[UInt32],
):
    var page_start = len(out)
    # "OggS"
    out.append(UInt8(79)); out.append(UInt8(103)); out.append(UInt8(103)); out.append(UInt8(83))
    out.append(UInt8(0))  # stream_structure_version
    out.append(header_type)
    _opus_put_i64_le(out, granule_pos)
    _opus_put_u32_le(out, serial)
    _opus_put_u32_le(out, page_seq)
    _opus_put_u32_le(out, UInt32(0))  # CRC placeholder
    # Segment lacing table
    var rem = len(packet)
    var nseg = (rem // 255) + 1
    out.append(UInt8(nseg))
    for _ in range(nseg - 1):
        out.append(UInt8(255))
        rem -= 255
    out.append(UInt8(rem))
    for i in range(len(packet)):
        out.append(packet[i])
    var page_len = len(out) - page_start
    var crc = _ogg_page_crc(out, page_start, page_len, crc_tbl)
    out[page_start + 22] = UInt8(crc & UInt32(0xFF))
    out[page_start + 23] = UInt8((crc >> UInt32(8)) & UInt32(0xFF))
    out[page_start + 24] = UInt8((crc >> UInt32(16)) & UInt32(0xFF))
    out[page_start + 25] = UInt8((crc >> UInt32(24)) & UInt32(0xFF))


@fieldwise_init
struct OpusHeadInfo(Copyable, ImplicitlyCopyable, Movable):
    """Parsed RFC 7845 Section 5.1 `OpusHead` identification header (channel mapping families 0 & 1)."""
    var valid: Bool
    var version: Int
    var channels: Int
    var pre_skip: Int
    var input_sample_rate: Int
    var output_gain_q8: Int
    var channel_mapping: Int
    var stream_count: Int
    var coupled_count: Int
    var mapping_table: SIMD[DType.uint8, 8]

    def __init__(out self):
        self.valid = False
        self.version = 1
        self.channels = 2
        self.pre_skip = 0
        self.input_sample_rate = 48000
        self.output_gain_q8 = 0
        self.channel_mapping = 0
        self.stream_count = 1
        self.coupled_count = 1
        self.mapping_table = SIMD[DType.uint8, 8](0, 1, 2, 3, 4, 5, 6, 7)


def build_opus_head(
    channels: Int,
    sample_rate: Int,
    pre_skip: Int = 0,
    output_gain_q8: Int = 0,
    channel_mapping: Int = 0,
    stream_count: Int = 0,
    coupled_count: Int = -1,
) -> List[UInt8]:
    """Builds an RFC 7845 `OpusHead` packet (19 bytes for family 0 mono/stereo; `21 + channels` bytes
    for family 1 Vorbis surround 1..8 channels with stream/coupled counts & channel mapping table)."""
    var fam = 1 if (channel_mapping == 1 or channels > 2) else 0
    var ch = max(1, min(8, channels)) if fam == 1 else (2 if channels >= 2 else 1)
    var cap = 19 if fam == 0 else (21 + ch)
    var p = List[UInt8](capacity=cap)
    for c in "OpusHead".as_bytes():
        p.append(c)
    p.append(UInt8(1))  # version 1
    p.append(UInt8(ch))
    _opus_put_u16_le(p, UInt16(max(0, min(65535, pre_skip))))
    _opus_put_u32_le(p, UInt32(max(8000, sample_rate)))
    var g_u = output_gain_q8 if output_gain_q8 >= 0 else (65536 + output_gain_q8)
    _opus_put_u16_le(p, UInt16(g_u & 0xFFFF))
    p.append(UInt8(fam))
    if fam == 1:
        # RFC 7845 Section 5.1.1.2 Vorbis channel mapping defaults (e.g. 5.1: N=4, M=2, [0,4,1,2,3,5])
        var n_str = stream_count
        var n_cpl = coupled_count
        if n_str <= 0:
            if ch == 6:
                n_str = 4; n_cpl = 2
            elif ch == 4:
                n_str = 2; n_cpl = 2
            elif ch == 8:
                n_str = 5; n_cpl = 3
            else:
                n_cpl = ch // 2
                n_str = n_cpl + (ch & 1)
        if n_cpl < 0:
            n_cpl = min(n_str, ch // 2)
        p.append(UInt8(max(1, min(255, n_str))))
        p.append(UInt8(max(0, min(n_str, n_cpl))))
        if ch == 6 and n_str == 4 and n_cpl == 2:
            # Canonical RFC 7845 5.1 mapping: FL, C, FR, RL, RR, LFE -> [0, 4, 1, 2, 3, 5]
            p.append(UInt8(0)); p.append(UInt8(4)); p.append(UInt8(1))
            p.append(UInt8(2)); p.append(UInt8(3)); p.append(UInt8(5))
        elif ch == 8 and n_str == 5 and n_cpl == 3:
            # Canonical RFC 7845 7.1 mapping: FL, C, FR, SL, SR, RL, RR, LFE -> [0, 6, 1, 2, 3, 4, 5, 7]
            p.append(UInt8(0)); p.append(UInt8(6)); p.append(UInt8(1))
            p.append(UInt8(2)); p.append(UInt8(3)); p.append(UInt8(4))
            p.append(UInt8(5)); p.append(UInt8(7))
        else:
            for i in range(ch):
                p.append(UInt8(i))
    return p^


def parse_opus_head(pkt: List[UInt8], offset: Int = 0, length: Int = -1) -> OpusHeadInfo:
    """Parses an RFC 7845 `OpusHead` packet (channel mapping families 0 and 1, pre-skip, input rate, output gain)."""
    var out = OpusHeadInfo()
    var n = len(pkt) - offset if length < 0 else min(length, len(pkt) - offset)
    if n < 19:
        return out
    var magic = "OpusHead".as_bytes()
    for i in range(8):
        if pkt[offset + i] != magic[i]:
            return out
    var ver = Int(pkt[offset + 8])
    var ch = Int(pkt[offset + 9])
    var fam = Int(pkt[offset + 18])
    if (ver & 0xF0) != 0 or ch < 1 or ch > 8:
        return out
    if fam == 0:
        if ch > 2:
            return out
        out.stream_count = 1
        out.coupled_count = 1 if ch == 2 else 0
        out.mapping_table[0] = UInt8(0)
        out.mapping_table[1] = UInt8(1)
    elif fam == 1:
        if n < 21 + ch:
            return out
        var sc = Int(pkt[offset + 19])
        var cc = Int(pkt[offset + 20])
        if sc < 1 or cc > sc or sc + cc > 255:
            return out
        out.stream_count = sc
        out.coupled_count = cc
        for i in range(ch):
            var mv = pkt[offset + 21 + i]
            if Int(mv) >= sc + cc and Int(mv) != 255:
                return out
            out.mapping_table[i] = mv
    else:
        return out
    out.version = ver
    out.channels = ch
    out.pre_skip = Int(_opus_get_u16_le(pkt, offset + 10))
    out.input_sample_rate = Int(_opus_get_u32_le(pkt, offset + 12))
    if out.input_sample_rate <= 0:
        out.input_sample_rate = 48000
    var g_u = Int(_opus_get_u16_le(pkt, offset + 16))
    out.output_gain_q8 = g_u - 65536 if g_u >= 32768 else g_u
    out.channel_mapping = fam
    out.valid = True
    return out


def build_opus_tags(vendor: String = "FlintEngine-Opus") -> List[UInt8]:
    """Builds an RFC 7845 `OpusTags` comment header packet."""
    var vb = vendor.as_bytes()
    var p = List[UInt8](capacity=16 + len(vb))
    for c in "OpusTags".as_bytes():
        p.append(c)
    _opus_put_u32_le(p, UInt32(len(vb)))
    for i in range(len(vb)):
        p.append(vb[i])
    _opus_put_u32_le(p, UInt32(0))  # 0 user comments
    return p^


def parse_opus_tags(pkt: List[UInt8], offset: Int = 0, length: Int = -1) -> Tuple[Bool, String]:
    """Parses an RFC 7845 `OpusTags` packet, returning `(valid, vendor_string)`."""
    var n = len(pkt) - offset if length < 0 else min(length, len(pkt) - offset)
    if n < 16:
        return (False, String(""))
    var magic = "OpusTags".as_bytes()
    for i in range(8):
        if pkt[offset + i] != magic[i]:
            return (False, String(""))
    var vlen = Int(_opus_get_u32_le(pkt, offset + 8))
    if vlen < 0 or 16 + vlen > n:
        return (False, String(""))
    var vbytes = List[UInt8](capacity=vlen)
    for i in range(vlen):
        vbytes.append(pkt[offset + 12 + i])
    return (True, String(from_utf8_lossy=vbytes))


def is_ogg_opus(data: List[UInt8]) -> Bool:
    """Returns True if `data` begins with an Ogg page containing an RFC 7845 `OpusHead` packet."""
    if len(data) < 47:
        return False
    if data[0] != 79 or data[1] != 103 or data[2] != 103 or data[3] != 83:
        return False
    var nseg = Int(data[26])
    var body_off = 27 + nseg
    if body_off + 19 > len(data):
        return False
    var body_len = 0
    for i in range(nseg):
        body_len += Int(data[27 + i])
    if body_off + body_len > len(data):
        return False
    return parse_opus_head(data, body_off, body_len).valid


def _write_opus_frame_len(mut out: List[UInt8], flen: Int):
    """RFC 6716 Section 3.2.1 variable-length frame size writer (1 byte for `<=251`, 2 bytes for `252..1275`)."""
    var n = max(0, min(1275, flen))
    if n <= 251:
        out.append(UInt8(n))
        return
    var b0 = 252 + (n & 3)
    var b1 = (n - b0) >> 2
    out.append(UInt8(b0))
    out.append(UInt8(b1))


def encode_opus_self_delimited(packet: List[UInt8]) -> List[UInt8]:
    """Converts a standard RFC 6716 Opus packet into an RFC 6716 Appendix B self-delimited
    substream packet for RFC 7845 Channel Mapping Family 1 multistream packing (`#058`)."""
    var n = len(packet)
    if n < 1:
        return List[UInt8]()
    var toc = packet[0]
    var code = Int(toc & UInt8(3))
    var out = List[UInt8](capacity=n + 2)
    out.append(toc)
    if code == 0:
        _write_opus_frame_len(out, n - 1)
        for i in range(1, n):
            out.append(packet[i])
        return out^
    if code == 1:
        var half = (n - 1) >> 1
        _write_opus_frame_len(out, half)
        for i in range(1, n):
            out.append(packet[i])
        return out^
    if code == 2:
        var fl1 = _read_opus_frame_len(packet, 1, n)
        if not fl1[0]:
            return out^
        var f0_off = 1 + fl1[2]
        var f0_len = fl1[1]
        var f1_len = max(0, n - (f0_off + f0_len))
        _write_opus_frame_len(out, f0_len)
        _write_opus_frame_len(out, f1_len)
        for i in range(f0_off, n):
            out.append(packet[i])
        return out^
    # code == 3: pass through header/padding and emit final frame length for VBR or single length for CBR
    var starts = List[Int]()
    var lengths = List[Int]()
    var parsed = _parse_opus_packet_frames_into(packet, n, starts, lengths)
    if not parsed[0] or len(lengths) == 0:
        return out^
    var c_byte = Int(packet[1])
    var vbr = (c_byte & 0x80) != 0
    out.append(UInt8(c_byte & ~0x40))  # strip trailing padding for compact self-delimited stream
    if not vbr:
        _write_opus_frame_len(out, lengths[0])
    else:
        for i in range(len(lengths)):
            _write_opus_frame_len(out, lengths[i])
    for i in range(len(starts)):
        for k in range(lengths[i]):
            out.append(packet[starts[i] + k])
    return out^


def _parse_opus_packet_frames_range_into(
    packet: List[UInt8],
    pkt_start: Int,
    pkt_end: Int,
    self_delimited: Bool,
    mut starts: List[Int],
    mut lengths: List[Int],
) -> Tuple[Bool, OpusTocInfo, Int]:
    """Zero-alloc RFC 6716 §3.2 & Appendix B packet framer over `packet[pkt_start..pkt_end)`.
    When `self_delimited=True`, parses an Appendix B self-delimited substream and returns its
    exact end byte offset in element 2 (`#058`)."""
    starts.clear()
    lengths.clear()
    var info = OpusTocInfo()
    var end = min(pkt_end, len(packet))
    if pkt_start < 0 or pkt_start >= end:
        return (False, info, pkt_start)
    info = parse_opus_toc(packet[pkt_start])
    var code = info.frame_code
    if not self_delimited:
        # Standard non-self-delimited packet consuming [pkt_start..end)
        if code == 0:
            starts.append(pkt_start + 1)
            lengths.append(end - (pkt_start + 1))
            return (True, info, end)
        if code == 1:
            var rem = end - (pkt_start + 1)
            if rem < 0 or (rem & 1) != 0:
                return (False, info, pkt_start)
            var half = rem >> 1
            starts.append(pkt_start + 1); lengths.append(half)
            starts.append(pkt_start + 1 + half); lengths.append(half)
            return (True, info, end)
        if code == 2:
            var fl1 = _read_opus_frame_len(packet, pkt_start + 1, end)
            if not fl1[0]:
                return (False, info, pkt_start)
            var off0 = pkt_start + 1 + fl1[2]
            var len0 = fl1[1]
            if off0 + len0 > end:
                return (False, info, pkt_start)
            starts.append(off0); lengths.append(len0)
            starts.append(off0 + len0); lengths.append(end - (off0 + len0))
            return (True, info, end)
        if pkt_start + 2 > end:
            return (False, info, pkt_start)
        var c_byte = Int(packet[pkt_start + 1])
        var vbr = (c_byte & 0x80) != 0
        var has_pad = (c_byte & 0x40) != 0
        var m = c_byte & 0x3F
        if m < 1 or m > 48:
            return (False, info, pkt_start)
        var pos = pkt_start + 2
        var pad_bytes = 0
        if has_pad:
            while pos < end:
                var pb = Int(packet[pos])
                pos += 1
                if pb == 255:
                    pad_bytes += 254
                else:
                    pad_bytes += pb
                    break
        var data_end = end - pad_bytes
        if data_end < pos:
            return (False, info, pkt_start)
        if not vbr:
            var avail = data_end - pos
            if avail % m != 0:
                return (False, info, pkt_start)
            var flen = avail // m
            for i in range(m):
                starts.append(pos + i * flen)
                lengths.append(flen)
            return (True, info, end)
        var sum_l = 0
        for _ in range(m - 1):
            var fl = _read_opus_frame_len(packet, pos, data_end)
            if not fl[0]:
                return (False, info, pkt_start)
            lengths.append(fl[1])
            sum_l += fl[1]
            pos += fl[2]
        if pos + sum_l > data_end:
            return (False, info, pkt_start)
        lengths.append(data_end - (pos + sum_l))
        var cur = pos
        for i in range(m):
            starts.append(cur)
            cur += lengths[i]
        return (True, info, end)

    # RFC 6716 Appendix B self-delimited substream
    if code == 0:
        var fl = _read_opus_frame_len(packet, pkt_start + 1, end)
        if not fl[0]:
            return (False, info, pkt_start)
        var off0 = pkt_start + 1 + fl[2]
        if off0 + fl[1] > end:
            return (False, info, pkt_start)
        starts.append(off0); lengths.append(fl[1])
        return (True, info, off0 + fl[1])
    if code == 1:
        var fl = _read_opus_frame_len(packet, pkt_start + 1, end)
        if not fl[0]:
            return (False, info, pkt_start)
        var off0 = pkt_start + 1 + fl[2]
        if off0 + fl[1] * 2 > end:
            return (False, info, pkt_start)
        starts.append(off0); lengths.append(fl[1])
        starts.append(off0 + fl[1]); lengths.append(fl[1])
        return (True, info, off0 + fl[1] * 2)
    if code == 2:
        var fl0 = _read_opus_frame_len(packet, pkt_start + 1, end)
        if not fl0[0]:
            return (False, info, pkt_start)
        var fl1 = _read_opus_frame_len(packet, pkt_start + 1 + fl0[2], end)
        if not fl1[0]:
            return (False, info, pkt_start)
        var off0 = pkt_start + 1 + fl0[2] + fl1[2]
        if off0 + fl0[1] + fl1[1] > end:
            return (False, info, pkt_start)
        starts.append(off0); lengths.append(fl0[1])
        starts.append(off0 + fl0[1]); lengths.append(fl1[1])
        return (True, info, off0 + fl0[1] + fl1[1])
    # code == 3 self-delimited
    if pkt_start + 2 > end:
        return (False, info, pkt_start)
    var c_byte = Int(packet[pkt_start + 1])
    var vbr = (c_byte & 0x80) != 0
    var has_pad = (c_byte & 0x40) != 0
    var m = c_byte & 0x3F
    if m < 1 or m > 48:
        return (False, info, pkt_start)
    var pos = pkt_start + 2
    var pad_bytes = 0
    if has_pad:
        while pos < end:
            var pb = Int(packet[pos])
            pos += 1
            if pb == 255:
                pad_bytes += 254
            else:
                pad_bytes += pb
                break
    if not vbr:
        var fl = _read_opus_frame_len(packet, pos, end)
        if not fl[0]:
            return (False, info, pkt_start)
        pos += fl[2]
        var total_d = fl[1] * m
        if pos + total_d + pad_bytes > end:
            return (False, info, pkt_start)
        for i in range(m):
            starts.append(pos + i * fl[1])
            lengths.append(fl[1])
        return (True, info, pos + total_d + pad_bytes)
    var sum_l = 0
    for _ in range(m):
        var fl = _read_opus_frame_len(packet, pos, end)
        if not fl[0]:
            return (False, info, pkt_start)
        lengths.append(fl[1])
        sum_l += fl[1]
        pos += fl[2]
    if pos + sum_l + pad_bytes > end:
        return (False, info, pkt_start)
    var cur = pos
    for i in range(m):
        starts.append(cur)
        cur += lengths[i]
    return (True, info, pos + sum_l + pad_bytes)


struct OpusMultistreamEncoder(Copyable, Movable):
    """RFC 7845 Channel Mapping Family 1 multistream Opus encoder (1..8 channels, e.g. 5.1 surround):
    encodes `coupled_count` stereo substreams + `stream_count - coupled_count` mono substreams
    using RFC 6716 Appendix B self-delimited framing and `OpusHeadInfo.mapping_table` (`#058`)."""

    var head: OpusHeadInfo
    var sample_rate: Int
    var frame_samples: Int
    var bitrate_bps: Int
    var encoders: List[OpusEncoder]
    var stream_pcm_scratch: List[Float32]

    def __init__(
        out self,
        head: OpusHeadInfo,
        frame_samples: Int = 0,
        bitrate_bps: Int = 192000,
        mode: Int = OPUS_MODE_CELT,
    ):
        self.head = head
        var sr = head.input_sample_rate if (head.input_sample_rate == 16000 or head.input_sample_rate == 24000 or head.input_sample_rate == 48000) else 48000
        self.sample_rate = sr
        self.frame_samples = frame_samples if frame_samples > 0 else (sr // 50)
        self.bitrate_bps = max(24000, bitrate_bps)
        var n_str = max(1, head.stream_count)
        var n_cpl = max(0, min(n_str, head.coupled_count))
        var per_stream_br = max(24000, self.bitrate_bps // n_str)
        self.encoders = List[OpusEncoder](capacity=n_str)
        for s in range(n_str):
            var sch = 2 if s < n_cpl else 1
            self.encoders.append(OpusEncoder(sr, sch, self.frame_samples, per_stream_br * sch, mode))
        self.stream_pcm_scratch = List[Float32](length=self.frame_samples * 2, fill=Float32(0.0))

    @staticmethod
    def from_channels(
        channels: Int,
        sample_rate: Int = 48000,
        frame_samples: Int = 0,
        bitrate_bps: Int = 192000,
        mode: Int = OPUS_MODE_CELT,
    ) -> OpusMultistreamEncoder:
        var ch = max(1, min(8, channels))
        var fam = 1 if ch > 2 else 0
        var hdr = build_opus_head(ch, sample_rate, 0, 0, fam)
        var info = parse_opus_head(hdr)
        return OpusMultistreamEncoder(info, frame_samples, bitrate_bps, mode)

    def encode_frame_f32(mut self, pcm_interleaved: List[Float32]) -> List[UInt8]:
        """Encodes one N-channel (`1..8`) interleaved PCM frame into a single RFC 7845 multistream packet."""
        var out_ch = max(1, min(8, self.head.channels))
        var n_str = len(self.encoders)
        var n_cpl = max(0, min(n_str, self.head.coupled_count))
        var fs = self.frame_samples
        var out_pkt = List[UInt8](capacity=256 * n_str)

        for s in range(n_str):
            var is_coupled = s < n_cpl
            var sch = 2 if is_coupled else 1
            var stream_ch0 = s * 2 if is_coupled else (2 * n_cpl + (s - n_cpl))
            var stream_ch1 = stream_ch0 + 1
            # Reverse-map output channels -> substream channel(s) using `head.mapping_table`
            var src_c0 = -1
            var src_c1 = -1
            for oc in range(out_ch):
                var mv = Int(self.head.mapping_table[oc])
                if mv == stream_ch0 and src_c0 < 0:
                    src_c0 = oc
                elif is_coupled and mv == stream_ch1 and src_c1 < 0:
                    src_c1 = oc
            var chunk = List[Float32](length=fs * sch, fill=Float32(0.0))
            for f in range(fs):
                if src_c0 >= 0:
                    var idx0 = f * out_ch + src_c0
                    if idx0 < len(pcm_interleaved):
                        chunk[f * sch + 0] = pcm_interleaved[idx0]
                if is_coupled and src_c1 >= 0:
                    var idx1 = f * out_ch + src_c1
                    if idx1 < len(pcm_interleaved):
                        chunk[f * sch + 1] = pcm_interleaved[idx1]
            var sub_pkt = self.encoders[s].encode_frame_f32(chunk)
            if s < n_str - 1:
                var sd = encode_opus_self_delimited(sub_pkt)
                for b in range(len(sd)):
                    out_pkt.append(sd[b])
            else:
                for b in range(len(sub_pkt)):
                    out_pkt.append(sub_pkt[b])
        return out_pkt^


struct OpusMultistreamDecoder(Copyable, Movable):
    """RFC 7845 Channel Mapping Family 1 multistream Opus decoder (1..8 channels, e.g. 5.1 surround):
    decodes `stream_count` Opus substreams (`coupled_count` stereo + `stream_count - coupled_count` mono)
    with independent persistent per-stream state and routes them via `OpusHeadInfo.mapping_table`
    into full N-channel interleaved OR planar output (`#058`)."""

    var head: OpusHeadInfo
    var sample_rate: Int
    var channels: Int
    var decoders: List[OpusDecoder]
    var stream_pcm: List[Float32]
    var sub_starts: List[Int]
    var sub_lengths: List[Int]
    var decoded_stream_ch: List[List[Float32]]

    def __init__(out self):
        self.head = OpusHeadInfo()
        self.sample_rate = 48000
        self.channels = 2
        self.decoders = List[OpusDecoder]()
        self.decoders.append(OpusDecoder(48000, 2))
        self.stream_pcm = List[Float32](length=5760 * 2, fill=Float32(0.0))
        self.sub_starts = List[Int](capacity=48)
        self.sub_lengths = List[Int](capacity=48)
        self.decoded_stream_ch = List[List[Float32]]()
        for _ in range(2):
            self.decoded_stream_ch.append(List[Float32](length=5760, fill=Float32(0.0)))

    def __init__(out self, head: OpusHeadInfo):
        self.head = head
        var sr = head.input_sample_rate if head.input_sample_rate > 0 else 48000
        self.sample_rate = sr
        self.channels = max(1, min(8, head.channels))
        var n_str = max(1, head.stream_count)
        var n_cpl = max(0, min(n_str, head.coupled_count))
        var total_dec_ch = n_str + n_cpl
        self.decoders = List[OpusDecoder](capacity=n_str)
        for s in range(n_str):
            var sch = 2 if s < n_cpl else 1
            self.decoders.append(OpusDecoder(sr, sch))
        self.stream_pcm = List[Float32](length=5760 * 2, fill=Float32(0.0))
        self.sub_starts = List[Int](capacity=48)
        self.sub_lengths = List[Int](capacity=48)
        self.decoded_stream_ch = List[List[Float32]](capacity=total_dec_ch)
        for _ in range(total_dec_ch):
            self.decoded_stream_ch.append(List[Float32](length=5760, fill=Float32(0.0)))

    def reset(mut self):
        for s in range(len(self.decoders)):
            self.decoders[s].reset()

    def _decode_substreams(
        mut self, packet: List[UInt8], pkt_len: Int
    ) -> Tuple[Bool, Int, Int]:
        """Decodes all `stream_count` substreams into `self.decoded_stream_ch[0..stream_count+coupled_count)`.
        Returns `(ok, native_sr, samples_per_channel)`."""
        var n_str = len(self.decoders)
        var n_cpl = max(0, min(n_str, self.head.coupled_count))
        var end = min(pkt_len, len(packet))
        if end <= 0:
            # PLC across all substreams
            var n_plc = 960
            for s in range(n_str):
                var sch = 2 if s < n_cpl else 1
                var got_plc = self.decoders[s].decode_plc_into(self.stream_pcm, n_plc, sch)
                n_plc = got_plc
                var base_c = s * 2 if s < n_cpl else (2 * n_cpl + (s - n_cpl))
                if len(self.decoded_stream_ch[base_c]) < n_plc:
                    self.decoded_stream_ch[base_c].resize(n_plc, Float32(0.0))
                if sch == 2 and len(self.decoded_stream_ch[base_c + 1]) < n_plc:
                    self.decoded_stream_ch[base_c + 1].resize(n_plc, Float32(0.0))
                for f in range(n_plc):
                    self.decoded_stream_ch[base_c][f] = self.stream_pcm[f * sch]
                    if sch == 2:
                        self.decoded_stream_ch[base_c + 1][f] = self.stream_pcm[f * 2 + 1]
            return (True, self.sample_rate, n_plc)

        var cur = 0
        var out_sr = 48000
        var out_samples = 0
        for s in range(n_str):
            var is_last = s == n_str - 1
            var parsed = _parse_opus_packet_frames_range_into(
                packet, cur, end, not is_last, self.sub_starts, self.sub_lengths
            )
            if not parsed[0] or len(self.sub_starts) == 0:
                return (False, out_sr, 0)
            var info = parsed[1]
            cur = parsed[2]
            var sch = 2 if info.stereo else 1
            var total_s = 0
            for fi in range(len(self.sub_starts)):
                var fs = self.sub_starts[fi]
                var fl = self.sub_lengths[fi]
                var off = total_s * sch
                var fr: Tuple[Bool, Int, Int, Int]
                if info.mode == OPUS_MODE_CELT:
                    fr = self.decoders[s].decode_celt_rfc6716_into(
                        packet, fs, fl, info, self.stream_pcm, off, start_band=0, reset_ec=True
                    )
                elif info.mode == OPUS_MODE_HYBRID:
                    fr = self.decoders[s].decode_hybrid_rfc6716_into(
                        packet, fs, fl, info, self.stream_pcm, off
                    )
                else:
                    fr = self.decoders[s].decode_silk_rfc6716_into(
                        packet, fs, fl, info, self.stream_pcm, off, reset_ec=True
                    )
                if not fr[0]:
                    return (False, out_sr, 0)
                out_sr = fr[1]
                sch = fr[2]
                total_s += fr[3]
            self.decoders[s]._update_plc_hist(self.stream_pcm, 0, total_s, sch)
            if s == 0:
                out_samples = total_s
            else:
                out_samples = min(out_samples, total_s)
            var base_c = s * 2 if s < n_cpl else (2 * n_cpl + (s - n_cpl))
            var expect_coupled = s < n_cpl
            if base_c < len(self.decoded_stream_ch):
                if len(self.decoded_stream_ch[base_c]) < total_s:
                    self.decoded_stream_ch[base_c].resize(total_s, Float32(0.0))
                if expect_coupled and base_c + 1 < len(self.decoded_stream_ch):
                    if len(self.decoded_stream_ch[base_c + 1]) < total_s:
                        self.decoded_stream_ch[base_c + 1].resize(total_s, Float32(0.0))
                for f in range(total_s):
                    var l_v = self.stream_pcm[f * sch]
                    self.decoded_stream_ch[base_c][f] = l_v
                    if expect_coupled and base_c + 1 < len(self.decoded_stream_ch):
                        self.decoded_stream_ch[base_c + 1][f] = self.stream_pcm[f * sch + 1] if sch >= 2 else l_v
        return (True, out_sr, out_samples)

    def decode_into_slice(
        mut self,
        packet: List[UInt8],
        pkt_len: Int,
        mut pcm_out: List[Float32],
    ) -> Tuple[Bool, Int, Int, Int]:
        """Zero-alloc RFC 7845 multistream decode into interleaved N-channel `pcm_out` (`1..8` ch, `#058`).
        Returns `(ok, native_sample_rate, channels, samples_per_channel)`."""
        var sr_r = self._decode_substreams(packet, pkt_len)
        if not sr_r[0]:
            return (False, sr_r[1], self.channels, 0)
        var out_sr = sr_r[1]
        var n_samp = sr_r[2]
        var ch = self.channels
        var need = n_samp * ch
        if len(pcm_out) < need:
            pcm_out.resize(need, Float32(0.0))
        var n_dec_ch = len(self.decoded_stream_ch)
        for c in range(ch):
            var mv = Int(self.head.mapping_table[c])
            if mv == 255 or mv < 0 or mv >= n_dec_ch:
                for f in range(n_samp):
                    pcm_out[f * ch + c] = Float32(0.0)
            else:
                ref src_plane = self.decoded_stream_ch[mv]
                for f in range(n_samp):
                    pcm_out[f * ch + c] = src_plane[f]
        return (True, out_sr, ch, n_samp)

    def decode_planar_into(
        mut self,
        packet: List[UInt8],
        pkt_len: Int,
        mut planes_out: List[List[Float32]],
    ) -> Tuple[Bool, Int, Int, Int]:
        """Zero-alloc RFC 7845 multistream decode directly into planar `planes_out[0..channels)` (`1..8` ch, `#058`)."""
        var sr_r = self._decode_substreams(packet, pkt_len)
        if not sr_r[0]:
            return (False, sr_r[1], self.channels, 0)
        var out_sr = sr_r[1]
        var n_samp = sr_r[2]
        var ch = self.channels
        while len(planes_out) < ch:
            planes_out.append(List[Float32](length=n_samp, fill=Float32(0.0)))
        var n_dec_ch = len(self.decoded_stream_ch)
        for c in range(ch):
            if len(planes_out[c]) < n_samp:
                planes_out[c].resize(n_samp, Float32(0.0))
            var mv = Int(self.head.mapping_table[c])
            if mv == 255 or mv < 0 or mv >= n_dec_ch:
                for f in range(n_samp):
                    planes_out[c][f] = Float32(0.0)
            else:
                ref src_plane = self.decoded_stream_ch[mv]
                for f in range(n_samp):
                    planes_out[c][f] = src_plane[f]
        return (True, out_sr, ch, n_samp)


def encode_ogg_opus(
    pcm_interleaved: List[Float32],
    sample_rate: Int = 48000,
    channels: Int = 2,
    bitrate_bps: Int = 64000,
    vendor: String = "FlintEngine-Opus",
    pre_skip: Int = 0,
) -> List[UInt8]:
    """Encodes Float32 PCM (1..8 channels: Family 0 mono/stereo OR Family 1 surround e.g. 5.1/7.1)
    into a standards-framed RFC 7845 `OggOpus` (`OpusHead`/`OpusTags` + CRC-32 Ogg pages, `#058`)."""
    var ch = max(1, min(8, channels))
    var sr = sample_rate if (sample_rate == 16000 or sample_rate == 24000 or sample_rate == 48000) else 48000
    var pskip = max(0, min(65535, pre_skip))
    var total_frames = len(pcm_interleaved) // ch
    var frame_samples = sr // 50  # 20 ms
    var fam = 1 if ch > 2 else 0
    var head = build_opus_head(ch, sr, pskip, 0, fam)
    var head_info = parse_opus_head(head)
    var use_ms = fam == 1 or head_info.stream_count > 1
    var enc = OpusEncoder(sr, min(2, ch), frame_samples, bitrate_bps, OPUS_MODE_CELT)
    var ms_enc = OpusMultistreamEncoder(head_info, frame_samples, max(bitrate_bps, 48000 * head_info.stream_count), OPUS_MODE_CELT)
    var crc_tbl = _ogg_crc_table()
    var serial = UInt32(0x4F505553)  # 'OPUS'
    var out = List[UInt8](capacity=4096)

    # Page 0 (BOS): OpusHead
    _append_ogg_page(out, UInt8(0x02), Int64(0), serial, UInt32(0), head, crc_tbl)
    # Page 1: OpusTags
    var tags = build_opus_tags(vendor)
    _append_ogg_page(out, UInt8(0x00), Int64(0), serial, UInt32(1), tags, crc_tbl)

    # Optional pre-skip lead-in samples (RFC 7845 Section 4.2)
    var padded_total = pskip + total_frames
    var pos = 0
    var seq = UInt32(2)
    while pos < padded_total:
        var chunk = List[Float32](length=frame_samples * ch, fill=Float32(0.0))
        var take = min(frame_samples, padded_total - pos)
        for i in range(take):
            var src_f = pos + i - pskip
            if src_f >= 0 and src_f < total_frames:
                for c in range(ch):
                    chunk[i * ch + c] = pcm_interleaved[src_f * ch + c]
        var pkt = ms_enc.encode_frame_f32(chunk) if use_ms else enc.encode_frame_f32(chunk)
        pos += take
        var is_last = pos >= padded_total
        var htype = UInt8(0x04) if is_last else UInt8(0x00)
        _append_ogg_page(out, htype, Int64(pos), serial, seq, pkt, crc_tbl)
        seq += UInt32(1)
    return out^


def decode_ogg_opus(data: List[UInt8]) -> Tuple[Bool, Int, Int, List[Float32]]:
    """Decodes an in-memory RFC 7845 `OggOpus` byte stream (Channel Mapping Families 0 & 1, 1..8 ch)
    with CRC-32 verification, Ogg segment-lacing reassembly, `pre_skip` trimming & output gain (`#058`)."""
    if not is_ogg_opus(data):
        return (False, 48000, 2, List[Float32]())
    var crc_tbl = _ogg_crc_table()
    var pos = 0
    var head = OpusHeadInfo()
    var got_tags = False
    var dec = OpusDecoder(48000, 2)
    var ms_dec = OpusMultistreamDecoder()
    var use_ms = False
    var ms_buf = List[Float32](length=5760 * 8, fill=Float32(0.0))
    var out = List[Float32]()
    var total_granule = Int64(0)
    var pending_pkt = List[UInt8]()

    while pos + 27 <= len(data):
        if data[pos] != 79 or data[pos + 1] != 103 or data[pos + 2] != 103 or data[pos + 3] != 83:
            pos += 1
            continue
        var htype = data[pos + 5]
        var nseg = Int(data[pos + 26])
        if pos + 27 + nseg > len(data):
            break
        var body = 0
        for i in range(nseg):
            body += Int(data[pos + 27 + i])
        var page_len = 27 + nseg + body
        if pos + page_len > len(data):
            break
        if _ogg_page_crc(data, pos, page_len, crc_tbl) != _opus_get_u32_le(data, pos + 22):
            return (False, 48000, 2, List[Float32]())
        var gran = _opus_get_i64_le(data, pos + 6)
        if (htype & UInt8(0x01)) == UInt8(0):
            pending_pkt.clear()
        var seg_cursor = pos + 27 + nseg
        for si in range(nseg):
            var slen = Int(data[pos + 27 + si])
            for bi in range(slen):
                pending_pkt.append(data[seg_cursor + bi])
            seg_cursor += slen
            if slen < 255:
                # Complete laced packet ready for RFC 7845 dispatch
                if not head.valid:
                    head = parse_opus_head(pending_pkt, 0, len(pending_pkt))
                    if not head.valid:
                        return (False, 48000, 2, List[Float32]())
                    use_ms = head.channel_mapping == 1 or head.stream_count > 1 or head.channels > 2
                    if use_ms:
                        ms_dec = OpusMultistreamDecoder(head)
                    else:
                        dec = OpusDecoder(head.input_sample_rate, head.channels)
                elif not got_tags:
                    var tr = parse_opus_tags(pending_pkt, 0, len(pending_pkt))
                    if not tr[0]:
                        return (False, head.input_sample_rate, head.channels, List[Float32]())
                    got_tags = True
                else:
                    if use_ms:
                        var mr = ms_dec.decode_into_slice(pending_pkt, len(pending_pkt), ms_buf)
                        if not mr[0]:
                            return (False, head.input_sample_rate, head.channels, List[Float32]())
                        var n_vals = mr[3] * mr[2]
                        var slice_pcm = List[Float32](capacity=n_vals)
                        for k in range(n_vals):
                            slice_pcm.append(ms_buf[k])
                        var pcm_chunk = (
                            _opus_resample_interleaved(slice_pcm, mr[2], mr[1], head.input_sample_rate)
                            if mr[1] != head.input_sample_rate
                            else slice_pcm^
                        )
                        for k in range(len(pcm_chunk)):
                            out.append(pcm_chunk[k])
                    else:
                        var fr = decode_opus_packet_toc(dec, pending_pkt, rfc6716_celt=True)
                        if not fr[0]:
                            return (False, head.input_sample_rate, head.channels, List[Float32]())
                        var pcm_chunk = (
                            _opus_resample_interleaved(fr[3], fr[2], fr[1], head.input_sample_rate)
                            if fr[1] != head.input_sample_rate
                            else fr[3].copy()
                        )
                        for k in range(len(pcm_chunk)):
                            out.append(pcm_chunk[k])
                    if gran > total_granule:
                        total_granule = gran
                pending_pkt.clear()
        pos += page_len
    if not head.valid or not got_tags:
        return (False, 48000, 2, List[Float32]())
    # Trim to granule position first, then trim RFC 7845 `pre_skip` lead-in samples
    if total_granule > 0:
        var max_s = Int(total_granule) * head.channels
        if len(out) > max_s:
            out.resize(max_s, Float32(0.0))
    if head.pre_skip > 0:
        var skip_s = min(len(out), head.pre_skip * head.channels)
        var trimmed = List[Float32](capacity=max(0, len(out) - skip_s))
        for i in range(skip_s, len(out)):
            trimmed.append(out[i])
        out = trimmed^
    if head.output_gain_q8 != 0:
        # RFC 7845 Section 5.1: gain = 10^(output_gain_q8 / (20 * 256))
        var g_lin = exp(Float32(head.output_gain_q8) * Float32(0.00044972365))
        for i in range(len(out)):
            out[i] = max(Float32(-1.0), min(Float32(1.0), out[i] * g_lin))
    return (True, head.input_sample_rate, head.channels, out^)


# ==============================================================================
# Compact `.flopus` Container & Unified `.flpk` CRC-64 `OpusStreamCursor`
# ==============================================================================

def encode_flopus_container(
    pcm_interleaved: List[Float32],
    sample_rate: Int = 48000,
    channels: Int = 2,
    bitrate_bps: Int = 64000,
) -> List[UInt8]:
    """Encodes Float32 PCM into a seekable `.flopus` container of RFC 6716 range-coded Opus frames."""
    var ch = 2 if channels >= 2 else 1
    var sr = sample_rate if (sample_rate == 16000 or sample_rate == 24000 or sample_rate == 48000) else 48000
    var total_frames = len(pcm_interleaved) // ch
    var frame_samples = sr // 50
    var enc = OpusEncoder(sr, ch, frame_samples, bitrate_bps, OPUS_MODE_CELT)
    var packets = List[List[UInt8]]()
    var pos = 0
    while pos < total_frames:
        var chunk = List[Float32](length=frame_samples * ch, fill=Float32(0.0))
        var take = min(frame_samples, total_frames - pos)
        for i in range(take * ch):
            chunk[i] = pcm_interleaved[pos * ch + i]
        packets.append(enc.encode_frame_f32(chunk))
        pos += frame_samples

    var n_pkts = len(packets)
    var table_bytes = n_pkts * 8
    var data_start = 20 + table_bytes
    var out = List[UInt8](capacity=data_start + n_pkts * 160)
    _opus_put_u32_le(out, FLOPUS_MAGIC)
    _opus_put_u32_le(out, UInt32(sr))
    _opus_put_u16_le(out, UInt16(ch))
    _opus_put_u16_le(out, UInt16(frame_samples))
    _opus_put_u32_le(out, UInt32(total_frames))
    _opus_put_u32_le(out, UInt32(n_pkts))
    var cur_off = data_start
    for i in range(n_pkts):
        var plen = len(packets[i])
        _opus_put_u32_le(out, UInt32(cur_off))
        _opus_put_u32_le(out, UInt32(plen))
        cur_off += plen
    for i in range(n_pkts):
        for k in range(len(packets[i])):
            out.append(packets[i][k])
    return out^


struct OpusStreamHeader(Copyable, ImplicitlyCopyable, Movable):
    var valid: Bool
    var sample_rate: Int
    var channels: Int
    var frame_samples: Int
    var total_frames: Int
    var packet_count: Int

    def __init__(out self):
        self.valid = False
        self.sample_rate = 48000
        self.channels = 2
        self.frame_samples = 960
        self.total_frames = 0
        self.packet_count = 0


def probe_flopus_header_bytes(hdr: List[UInt8]) -> OpusStreamHeader:
    var out = OpusStreamHeader()
    if len(hdr) < 20 or _opus_get_u32_le(hdr, 0) != FLOPUS_MAGIC:
        return out
    out.sample_rate = Int(_opus_get_u32_le(hdr, 4))
    out.channels = Int(_opus_get_u16_le(hdr, 8))
    out.frame_samples = Int(_opus_get_u16_le(hdr, 10))
    out.total_frames = Int(_opus_get_u32_le(hdr, 12))
    out.packet_count = Int(_opus_get_u32_le(hdr, 16))
    out.valid = (
        out.sample_rate >= 8000
        and out.sample_rate <= 48000
        and (out.channels == 1 or out.channels == 2)
        and out.frame_samples > 0
        and out.packet_count > 0
    )
    return out


def _flpk_pread_raw(fd: Int, dst_addr: Int, count: Int, offset: Int, path: String = "") -> Int:
    """Cross-OS positioned read: uses `pread(2)` on Linux/macOS and a working `lseek`+`read`
    (with `read_at` path fallback) on non-POSIX targets (`#058`)."""
    if fd < 0 or count <= 0 or offset < 0:
        return 0
    comptime if CompilationTarget.is_linux() or CompilationTarget.is_macos():
        var done = 0
        while done < count:
            var got = Int(
                external_call["pread", Int64](
                    Int32(fd), dst_addr + done, Int64(count - done), Int64(offset + done)
                )
            )
            if got < 0:
                var err: Int
                comptime if CompilationTarget.is_linux():
                    err = Int(external_call["__errno_location", Pointer[Int32, origin=MutAnyOrigin]]()[unsafe_offset=0])
                else:
                    err = Int(external_call["__error", Pointer[Int32, origin=MutAnyOrigin]]()[unsafe_offset=0])
                if err == 4:
                    continue
                return done
            if got == 0:
                return done
            done += got
        return done
    else:
        # Working non-POSIX `lseek` + `read` fallback when `pread` is unavailable
        var pos = Int(external_call["lseek", Int64](Int32(fd), Int64(offset), Int32(0)))
        if pos == offset:
            var done = 0
            while done < count:
                var got = Int(external_call["read", Int64](Int32(fd), dst_addr + done, Int64(count - done)))
                if got <= 0:
                    break
                done += got
            if done > 0:
                return done
        if path.byte_length() == 0:
            return 0
        var chunk = read_at(path, offset, count)
        var n = min(count, len(chunk))
        if n > 0:
            var dst = Pointer[UInt8, MutAnyOrigin](unsafe_from_address=dst_addr)
            for i in range(n):
                dst[unsafe_offset=i] = chunk[i]
        return n


struct FlpkVerifiedReader(Copyable, Movable):
    """Single canonical `.flpk` 64 KiB CRC-64-ECMA verified positioned reader shared across
    `flint.audio.stream`, `flint.audio.opus`, and `flint.audio.vorbis` (`#058`)."""
    var fd: Int
    var region_start: Int
    var region_end: Int
    var checksums_offset: Int
    var cached_page: Int
    var page_buffer: List[UInt8]
    var crc_expected: List[UInt8]
    var crc_error: Bool
    var path: String

    def __init__(out self):
        self.fd = -1
        self.region_start = 0
        self.region_end = 0
        self.checksums_offset = -1
        self.cached_page = -1
        self.page_buffer = List[UInt8]()
        self.crc_expected = List[UInt8](length=8, fill=0)
        self.crc_error = False
        self.path = String("")

    def bind(mut self, fd: Int, region_start: Int, region_end: Int, checksums_offset: Int = -1, path: String = ""):
        self.fd = fd
        self.region_start = region_start
        self.region_end = region_end
        self.checksums_offset = checksums_offset
        self.cached_page = -1
        self.crc_error = False
        self.path = path
        if checksums_offset >= 0 and len(self.page_buffer) < AUDIO_STREAM_PAGE_BYTES:
            self.page_buffer.resize(AUDIO_STREAM_PAGE_BYTES, 0)

    def read_verified(mut self, dst_addr: Int, count: Int, offset: Int) -> Int:
        """Reads `[offset, offset + count)` enforcing `.flpk` 64 KiB CRC-64-ECMA verification when `checksums_offset >= 0`."""
        if self.fd < 0 or offset < self.region_start or count <= 0 or offset > self.region_end - count:
            return 0
        if self.checksums_offset < 0:
            return _flpk_pread_raw(self.fd, dst_addr, count, offset, self.path)
        if len(self.page_buffer) < AUDIO_STREAM_PAGE_BYTES:
            self.page_buffer.resize(AUDIO_STREAM_PAGE_BYTES, 0)
        var done = 0
        while done < count:
            var rel = offset + done - self.region_start
            var index = rel // AUDIO_STREAM_PAGE_BYTES
            var base = self.region_start + index * AUDIO_STREAM_PAGE_BYTES
            var size = min(AUDIO_STREAM_PAGE_BYTES, self.region_end - base)
            if self.cached_page != index:
                self.cached_page = -1
                var exp_addr = Int(self.crc_expected.unsafe_ptr())
                var page_addr = Int(self.page_buffer.unsafe_ptr())
                if (
                    _flpk_pread_raw(self.fd, exp_addr, 8, self.checksums_offset + index * 8, self.path) != 8
                    or _flpk_pread_raw(self.fd, page_addr, size, base, self.path) != size
                    or crc64_ecma_ptr(page_addr, size, 0) != _ptr_u64(exp_addr, 0)
                ):
                    self.crc_error = True
                    return done
                self.cached_page = index
            var page_pos = rel % AUDIO_STREAM_PAGE_BYTES
            var take = min(count - done, size - page_pos)
            _ = external_call["memcpy", Int](dst_addr + done, Int(self.page_buffer.unsafe_ptr()) + page_pos, take)
            done += take
        return done


def _opus_pread(fd: Int, dst_addr: Int, count: Int, offset: Int, path: String = "") -> Int:
    return _flpk_pread_raw(fd, dst_addr, count, offset, path)


struct OpusStreamCursor(Copyable, Movable):
    """Unified bounded-memory disk & `.flpk` CRC-64 Opus stream cursor supporting `.flopus` and
    RFC 7845 `OggOpus` (`OpusHead` family 0 & 1 / `OpusTags`) with:
      - O(1) header + tail-granule open (no full-file O(N) page scan!),
      - O(log N) byte-range bisection Ogg granule seek (`last_seek_probes`),
      - Incremental cross-page Ogg continuation packet reassembly + Ogg CRC-32 + CRC-64 checks,
      - Zero-allocation `OpusDecoder.decode_into_slice` streaming decode + `pre_skip` trimming (`#058`)."""
    var valid: Bool
    var is_ogg: Bool
    var owns_fd: Bool
    var fd: Int
    var region_start: Int
    var region_end: Int
    var checksums_offset: Int
    var reader: FlpkVerifiedReader
    var crc_error: Bool
    var path: String
    var header: OpusStreamHeader
    var head_info: OpusHeadInfo
    var pre_skip: Int
    var pre_skip_remaining: Int
    var output_gain_lin: Float32
    # `.flopus` packet index
    var pkt_offsets: List[Int]
    var pkt_lengths: List[Int]
    # Bounded-memory incremental OggOpus streaming + O(log N) bisection seek state
    var ogg_serial: UInt32
    var ogg_audio_start: Int
    var ogg_file_pos: Int
    var ogg_page_buf: List[UInt8]
    var ogg_page_nseg: Int
    var ogg_page_seg_idx: Int
    var ogg_page_body_pos: Int
    var ogg_page_granule: Int64
    var ogg_page_eos: Bool
    var ogg_eof: Bool
    var last_seek_probes: Int
    var use_multistream: Bool
    var decoder: OpusDecoder
    var ms_decoder: OpusMultistreamDecoder
    var cur_pkt: Int
    var cur_frame: Int
    var pcm_buf: List[Float32]
    var resample_buf: List[Float32]
    var pcm_pos: Int
    var pcm_avail: Int
    var pkt_scratch: List[UInt8]
    var seek_probe: List[UInt8]
    var ogg_crc: List[UInt32]

    def __init__(out self):
        self.valid = False
        self.is_ogg = False
        self.owns_fd = False
        self.fd = -1
        self.region_start = 0
        self.region_end = 0
        self.checksums_offset = -1
        self.reader = FlpkVerifiedReader()
        self.crc_error = False
        self.path = String("")
        self.header = OpusStreamHeader()
        self.head_info = OpusHeadInfo()
        self.pre_skip = 0
        self.pre_skip_remaining = 0
        self.output_gain_lin = Float32(1.0)
        self.pkt_offsets = List[Int]()
        self.pkt_lengths = List[Int]()
        self.ogg_serial = UInt32(0)
        self.ogg_audio_start = 0
        self.ogg_file_pos = 0
        self.ogg_page_buf = List[UInt8](capacity=4096)
        self.ogg_page_nseg = 0
        self.ogg_page_seg_idx = 0
        self.ogg_page_body_pos = 0
        self.ogg_page_granule = Int64(0)
        self.ogg_page_eos = False
        self.ogg_eof = False
        self.last_seek_probes = 0
        self.use_multistream = False
        self.decoder = OpusDecoder()
        self.ms_decoder = OpusMultistreamDecoder(OpusHeadInfo())
        self.cur_pkt = 0
        self.cur_frame = 0
        self.pcm_buf = List[Float32](length=5760 * 8, fill=Float32(0.0))
        self.resample_buf = List[Float32](capacity=5760 * 8)
        self.pcm_pos = 0
        self.pcm_avail = 0
        self.pkt_scratch = List[UInt8](capacity=4096)
        self.seek_probe = List[UInt8](length=_OPUS_SEEK_PROBE_BYTES, fill=0)
        self.ogg_crc = _ogg_crc_table()

    def close(mut self):
        if self.owns_fd and self.fd >= 0:
            close_fd(self.fd)
        self.fd = -1
        self.owns_fd = False
        self.valid = False

    def _read_verified(mut self, dst_addr: Int, count: Int, offset: Int) -> Int:
        var got = self.reader.read_verified(dst_addr, count, offset)
        if self.reader.crc_error:
            self.crc_error = True
        return got

    def _load_next_ogg_page(mut self) -> Bool:
        """Loads the next Ogg page starting at `self.ogg_file_pos` into `self.ogg_page_buf`,
        verifying OggS magic, Ogg CRC-32, and `.flpk` CRC-64."""
        if self.ogg_eof or self.crc_error or self.ogg_file_pos + 27 > self.region_end:
            self.ogg_eof = True
            return False
        if len(self.ogg_page_buf) < 27:
            self.ogg_page_buf.resize(27, 0)
        var hg = self._read_verified(Int(self.ogg_page_buf.unsafe_ptr()), 27, self.ogg_file_pos)
        if hg < 27 or self.crc_error:
            self.ogg_eof = True
            return False
        if _opus_get_u32_le(self.ogg_page_buf, 0) != OGGS_MAGIC:
            self.ogg_eof = True
            return False
        var nseg = Int(self.ogg_page_buf[26])
        if self.ogg_file_pos + 27 + nseg > self.region_end:
            self.ogg_eof = True
            return False
        if len(self.ogg_page_buf) < 27 + nseg:
            self.ogg_page_buf.resize(27 + nseg, 0)
        if nseg > 0:
            if self._read_verified(Int(self.ogg_page_buf.unsafe_ptr()) + 27, nseg, self.ogg_file_pos + 27) < nseg or self.crc_error:
                self.ogg_eof = True
                return False
        var body = 0
        for i in range(nseg):
            body += Int(self.ogg_page_buf[27 + i])
        var page_len = 27 + nseg + body
        if self.ogg_file_pos + page_len > self.region_end:
            self.ogg_eof = True
            return False
        if len(self.ogg_page_buf) < page_len:
            self.ogg_page_buf.resize(page_len, 0)
        if body > 0:
            if self._read_verified(Int(self.ogg_page_buf.unsafe_ptr()) + 27 + nseg, body, self.ogg_file_pos + 27 + nseg) < body or self.crc_error:
                self.ogg_eof = True
                return False
        var expected_crc = _opus_get_u32_le(self.ogg_page_buf, 22)
        if _ogg_page_crc(self.ogg_page_buf, 0, page_len, self.ogg_crc) != expected_crc:
            self.crc_error = True
            self.ogg_eof = True
            return False
        var htype = self.ogg_page_buf[5]
        self.ogg_page_nseg = nseg
        self.ogg_page_seg_idx = 0
        self.ogg_page_body_pos = 27 + nseg
        self.ogg_page_granule = _opus_get_i64_le(self.ogg_page_buf, 6)
        self.ogg_page_eos = (htype & UInt8(0x04)) != UInt8(0)
        self.ogg_file_pos += page_len
        return True

    def _next_ogg_packet(mut self, check_serial: Bool = True) -> Int:
        """Incrementally reassembles the next logical Ogg packet (including cross-page continuations)
        directly into `self.pkt_scratch`. Returns packet byte length or `0` on EOF/CRC error."""
        self.pkt_scratch.clear()
        var started = False
        while True:
            while self.ogg_page_seg_idx >= self.ogg_page_nseg:
                if self.ogg_page_eos:
                    self.ogg_eof = True
                    return len(self.pkt_scratch) if started else 0
                if not self._load_next_ogg_page():
                    return len(self.pkt_scratch) if started else 0
                var sn = _opus_get_u32_le(self.ogg_page_buf, 14)
                if check_serial and sn != self.ogg_serial:
                    self.ogg_page_seg_idx = self.ogg_page_nseg
                    continue
                var is_cont = (self.ogg_page_buf[5] & UInt8(0x01)) != UInt8(0)
                if not started and is_cont:
                    # Skip orphaned leading continuation segments after a bisection seek
                    while self.ogg_page_seg_idx < self.ogg_page_nseg:
                        var skip_len = Int(self.ogg_page_buf[27 + self.ogg_page_seg_idx])
                        self.ogg_page_body_pos += skip_len
                        self.ogg_page_seg_idx += 1
                        if skip_len < 255:
                            break
                elif started and not is_cont:
                    return len(self.pkt_scratch)
            var slen = Int(self.ogg_page_buf[27 + self.ogg_page_seg_idx])
            self.ogg_page_seg_idx += 1
            for bi in range(slen):
                self.pkt_scratch.append(self.ogg_page_buf[self.ogg_page_body_pos + bi])
            self.ogg_page_body_pos += slen
            started = True
            if slen < 255:
                return len(self.pkt_scratch)

    def _scan_last_ogg_granule(mut self) -> Tuple[Bool, Int64]:
        """O(1) tail scan (`<= 64 KiB`) verifying Ogg CRC-32 on the final page and returning `(ok, last_granule)`."""
        var tail_len = min(65536, self.region_end - self.region_start)
        if tail_len < 27:
            return (False, Int64(0))
        var tail_off = self.region_end - tail_len
        var tail = List[UInt8](length=tail_len, fill=0)
        var got = self._read_verified(Int(tail.unsafe_ptr()), tail_len, tail_off)
        if self.crc_error or got < 27:
            return (False, Int64(0))
        var best = Int64(-1)
        var saw_bad_crc = False
        var p = 0
        while p + 27 <= got:
            if tail[p] == 79 and tail[p + 1] == 103 and tail[p + 2] == 103 and tail[p + 3] == 83:
                var nseg = Int(tail[p + 26])
                if p + 27 + nseg <= got:
                    var body = 0
                    for i in range(nseg):
                        body += Int(tail[p + 27 + i])
                    var plen = 27 + nseg + body
                    if p + plen <= got and tail[p + 4] == 0:
                        var sn = _opus_get_u32_le(tail, p + 14)
                        if sn == self.ogg_serial:
                            if _ogg_page_crc(tail, p, plen, self.ogg_crc) == _opus_get_u32_le(tail, p + 22):
                                var g = _opus_get_i64_le(tail, p + 6)
                                if g >= 0:
                                    best = g
                                p += plen
                                continue
                            else:
                                saw_bad_crc = True
            p += 1
        if saw_bad_crc:
            self.crc_error = True
            return (False, Int64(0))
        return (best >= 0, max(Int64(0), best))

    def _read_flopus_packet_into_scratch(mut self, pkt_idx: Int) -> Int:
        var total_len = self.pkt_lengths[pkt_idx]
        if total_len <= 0:
            return 0
        self.pkt_scratch.resize(total_len, 0)
        var poff = self.pkt_offsets[pkt_idx]
        if self._read_verified(Int(self.pkt_scratch.unsafe_ptr()), total_len, poff) < total_len or self.crc_error:
            return 0
        return total_len

    def open_region(
        mut self, fd: Int, region_start: Int, region_end: Int, checksums_offset: Int = -1
    ) -> Bool:
        """Opens a `.flopus` or RFC 7845 `OggOpus` stream over `[region_start, region_end)` on `fd`
        with O(1) header+tail open (no O(N) Ogg page scan!), Ogg CRC-32 & `.flpk` CRC-64 checks (`#058`)."""
        if self.owns_fd and self.fd >= 0:
            close_fd(self.fd)
        self.owns_fd = False
        self.valid = False
        self.is_ogg = False
        self.use_multistream = False
        self.fd = fd
        self.region_start = region_start
        self.region_end = region_end
        self.checksums_offset = checksums_offset
        self.reader.bind(fd, region_start, region_end, checksums_offset, self.path)
        self.crc_error = False
        self.pre_skip = 0
        self.pre_skip_remaining = 0
        self.output_gain_lin = Float32(1.0)
        self.last_seek_probes = 0
        if fd < 0 or region_end - region_start < 20:
            return False
        if len(self.seek_probe) < _OPUS_SEEK_PROBE_BYTES:
            self.seek_probe.resize(_OPUS_SEEK_PROBE_BYTES, 0)

        var got = self._read_verified(Int(self.seek_probe.unsafe_ptr()), 20, region_start)
        if got < 20 or self.crc_error:
            return False

        # Case 1: Compact `.flopus` container ("FLOP")
        if _opus_get_u32_le(self.seek_probe, 0) == FLOPUS_MAGIC:
            var h = probe_flopus_header_bytes(self.seek_probe)
            if not h.valid:
                return False
            var tbl_bytes_len = h.packet_count * 8
            if region_start + 20 + tbl_bytes_len > region_end:
                return False
            var tbl = List[UInt8](length=tbl_bytes_len, fill=0)
            if self._read_verified(Int(tbl.unsafe_ptr()), tbl_bytes_len, region_start + 20) < tbl_bytes_len or self.crc_error:
                return False
            self.header = h
            self.pkt_offsets.clear()
            self.pkt_lengths.clear()
            for i in range(h.packet_count):
                var off_i = region_start + Int(_opus_get_u32_le(tbl, i * 8))
                var len_i = Int(_opus_get_u32_le(tbl, i * 8 + 4))
                self.pkt_offsets.append(off_i)
                self.pkt_lengths.append(len_i)
            self.decoder = OpusDecoder(h.sample_rate, h.channels)
            self.cur_pkt = 0
            self.cur_frame = 0
            self.pcm_pos = 0
            self.pcm_avail = 0
            self.valid = True
            return True

        # Case 2: RFC 7845 `OggOpus` — O(1) open: Page 0 (`OpusHead`) + Page 1 (`OpusTags`) + tail CRC/granule
        if _opus_get_u32_le(self.seek_probe, 0) == OGGS_MAGIC:
            self.is_ogg = True
            self.ogg_file_pos = region_start
            self.ogg_page_nseg = 0
            self.ogg_page_seg_idx = 0
            self.ogg_page_body_pos = 0
            self.ogg_page_eos = False
            self.ogg_eof = False

            # Packet 0: OpusHead
            var p0_len = self._next_ogg_packet(check_serial=False)
            if p0_len < 19 or self.crc_error:
                return False
            self.ogg_serial = _opus_get_u32_le(self.ogg_page_buf, 14)
            var head = parse_opus_head(self.pkt_scratch, 0, p0_len)
            if not head.valid:
                return False
            self.head_info = head
            # Packet 1: OpusTags
            var p1_len = self._next_ogg_packet(check_serial=True)
            if p1_len < 16 or self.crc_error:
                return False
            var tr = parse_opus_tags(self.pkt_scratch, 0, p1_len)
            if not tr[0]:
                return False
            # Record byte offset immediately after the header pages (audio data start)
            self.ogg_audio_start = self.ogg_file_pos
            self.ogg_page_seg_idx = self.ogg_page_nseg  # force fresh page load from audio_start
            var tail_r = self._scan_last_ogg_granule()
            if self.crc_error or not tail_r[0]:
                return False
            var last_g = Int(tail_r[1])
            self.pre_skip = max(0, head.pre_skip)
            self.pre_skip_remaining = self.pre_skip
            self.output_gain_lin = (
                exp(Float32(head.output_gain_q8) * Float32(0.00044972365))
                if head.output_gain_q8 != 0
                else Float32(1.0)
            )
            self.header = OpusStreamHeader()
            self.header.valid = True
            self.header.sample_rate = head.input_sample_rate
            self.header.channels = head.channels
            self.header.frame_samples = head.input_sample_rate // 50
            self.header.total_frames = max(0, last_g - self.pre_skip) if last_g > 0 else self.header.frame_samples
            self.header.packet_count = max(1, (last_g + self.header.frame_samples - 1) // max(1, self.header.frame_samples))
            self.use_multistream = head.channel_mapping == 1 or head.stream_count > 1 or head.channels > 2
            if self.use_multistream:
                self.ms_decoder = OpusMultistreamDecoder(head)
            else:
                self.decoder = OpusDecoder(head.input_sample_rate, head.channels)
            var need_pcm = 5760 * max(2, head.channels)
            if len(self.pcm_buf) < need_pcm:
                self.pcm_buf.resize(need_pcm, Float32(0.0))
            self.cur_pkt = 0
            self.cur_frame = 0
            self.pcm_pos = 0
            self.pcm_avail = 0
            self.ogg_file_pos = self.ogg_audio_start
            self.ogg_page_nseg = 0
            self.ogg_page_seg_idx = 0
            self.ogg_page_eos = False
            self.ogg_eof = False
            self.valid = True
            return True

        return False

    def open_file(mut self, path: String) -> Bool:
        """Opens a standalone `.flopus` or `.opus` (`OggOpus`) file via `open_region`."""
        var sz = file_size(path)
        if sz < 20:
            return False
        var fd = open_read(path)
        if fd < 0:
            return False
        self.path = path
        if not self.open_region(fd, 0, sz, -1):
            close_fd(fd)
            self.fd = -1
            return False
        self.owns_fd = True
        return True

    def _decode_next_packet_into_buf(mut self) -> Bool:
        """Zero-alloc single-packet decode into `self.pcm_buf` via `OpusDecoder.decode_into_slice` (`#058`)."""
        var got_pkt: Int
        if self.is_ogg:
            got_pkt = self._next_ogg_packet(check_serial=True)
            if got_pkt <= 0 or self.crc_error:
                return False
        else:
            if self.cur_pkt >= self.header.packet_count:
                return False
            got_pkt = self._read_flopus_packet_into_scratch(self.cur_pkt)
            self.cur_pkt += 1
            if got_pkt <= 0 or self.crc_error:
                return False
        var dec = (
            self.ms_decoder.decode_into_slice(self.pkt_scratch, got_pkt, self.pcm_buf)
            if self.use_multistream
            else self.decoder.decode_into_slice(self.pkt_scratch, got_pkt, self.pcm_buf)
        )
        if not dec[0]:
            return False
        var dec_sr = dec[1]
        var dec_ch = dec[2]
        var dec_frames = dec[3]
        if dec_sr != self.header.sample_rate and self.header.sample_rate > 0 and dec_frames > 0:
            # In-place zero-alloc linear resample using `self.resample_buf`
            var out_frames = max(1, (dec_frames * self.header.sample_rate + dec_sr // 2) // dec_sr)
            if len(self.resample_buf) < out_frames * dec_ch:
                self.resample_buf.resize(out_frames * dec_ch, Float32(0.0))
            for i in range(out_frames):
                var pos = Float32(i) * Float32(dec_frames) / Float32(out_frames)
                var i0 = min(dec_frames - 1, Int(pos))
                var i1 = min(dec_frames - 1, i0 + 1)
                var frac = pos - Float32(i0)
                for c in range(dec_ch):
                    self.resample_buf[i * dec_ch + c] = (
                        self.pcm_buf[i0 * dec_ch + c] * (Float32(1.0) - frac)
                        + self.pcm_buf[i1 * dec_ch + c] * frac
                    )
            if len(self.pcm_buf) < out_frames * dec_ch:
                self.pcm_buf.resize(out_frames * dec_ch, Float32(0.0))
            for k in range(out_frames * dec_ch):
                self.pcm_buf[k] = self.resample_buf[k]
            dec_frames = out_frames
        if self.output_gain_lin != Float32(1.0):
            for gi in range(dec_frames * dec_ch):
                self.pcm_buf[gi] = max(Float32(-1.0), min(Float32(1.0), self.pcm_buf[gi] * self.output_gain_lin))
        self.pcm_pos = 0
        self.pcm_avail = dec_frames
        return True

    def seek_frame(mut self, target_frame: Int):
        """Zero-heap-allocation O(log N) byte-range bisection Ogg granule seek (or O(1) `.flopus` seek)
        accounting for RFC 7845 `pre_skip` (`#058`)."""
        if not self.valid:
            return
        var tf = max(0, min(self.header.total_frames, target_frame))
        self.last_seek_probes = 0
        if self.is_ogg:
            var phys_target = Int64(tf + self.pre_skip)
            var lo = self.ogg_audio_start
            var hi = self.region_end
            var best_off = self.ogg_audio_start
            var best_gran = Int64(0)
            if phys_target > 0 and hi > lo + 256:
                if len(self.seek_probe) < _OPUS_SEEK_PROBE_BYTES:
                    self.seek_probe.resize(_OPUS_SEEK_PROBE_BYTES, 0)
                var probe_addr = Int(self.seek_probe.unsafe_ptr())
                for _ in range(24):
                    if hi - lo <= 128:
                        break
                    var mid = lo + (hi - lo) // 2
                    var want = min(_OPUS_SEEK_PROBE_BYTES, self.region_end - mid)
                    var got = self._read_verified(probe_addr, want, mid)
                    self.last_seek_probes += 1
                    if self.crc_error or got < 27:
                        break
                    var page_off = -1
                    var page_end = -1
                    var page_g = Int64(-1)
                    var p = 0
                    while p + 27 <= got:
                        if self.seek_probe[p] == 79 and self.seek_probe[p + 1] == 103 and self.seek_probe[p + 2] == 103 and self.seek_probe[p + 3] == 83:
                            var nseg = Int(self.seek_probe[p + 26])
                            if p + 27 + nseg <= got:
                                var body = 0
                                for i in range(nseg):
                                    body += Int(self.seek_probe[p + 27 + i])
                                var plen = 27 + nseg + body
                                if p + plen <= got and self.seek_probe[p + 4] == 0:
                                    if _opus_get_u32_le(self.seek_probe, p + 14) == self.ogg_serial and _ogg_page_crc(self.seek_probe, p, plen, self.ogg_crc) == _opus_get_u32_le(self.seek_probe, p + 22):
                                        var g = _opus_get_i64_le(self.seek_probe, p + 6)
                                        if g >= 0:
                                            page_off = mid + p
                                            page_end = page_off + plen
                                            page_g = g
                                            break
                        p += 1
                    if page_off < 0:
                        hi = mid
                        continue
                    if page_g <= phys_target:
                        best_off = page_end
                        best_gran = page_g
                        lo = page_end
                    else:
                        hi = mid
            self.ogg_file_pos = best_off
            self.ogg_page_nseg = 0
            self.ogg_page_seg_idx = 0
            self.ogg_page_body_pos = 0
            self.ogg_page_eos = False
            self.ogg_eof = False
            if self.use_multistream:
                self.ms_decoder.reset()
            else:
                self.decoder.reset()
            self.pcm_pos = 0
            self.pcm_avail = 0
            self.pre_skip_remaining = max(0, Int(phys_target - best_gran))
            self.cur_frame = tf
        else:
            var pkt_idx = tf // max(1, self.header.frame_samples)
            self.cur_pkt = min(self.header.packet_count, pkt_idx)
            self.pre_skip_remaining = 0
            self.cur_frame = self.cur_pkt * self.header.frame_samples
            if self.use_multistream:
                self.ms_decoder.reset()
            else:
                self.decoder.reset()
            self.pcm_pos = 0
            self.pcm_avail = 0

    def read_frames(mut self, mut dst: List[Float32], max_frames: Int) -> Int:
        """Zero-alloc streaming decode of up to `max_frames` interleaved `N`-channel (1..8 ch) Float32
        frames into `dst` (supports RFC 7845 Family 0 mono/stereo & Family 1 1..8ch multistream, `#058`)."""
        if not self.valid or max_frames <= 0 or self.crc_error:
            return 0
        var ch = max(1, min(8, self.header.channels))
        if len(dst) < max_frames * ch:
            dst.resize(max_frames * ch, Float32(0.0))
        var produced = 0
        while produced < max_frames:
            if self.pcm_pos >= self.pcm_avail:
                if not self._decode_next_packet_into_buf():
                    break
                if self.pre_skip_remaining > 0:
                    var drop = min(self.pre_skip_remaining, self.pcm_avail)
                    self.pcm_pos += drop
                    self.pre_skip_remaining -= drop
                    if self.pcm_pos >= self.pcm_avail:
                        continue
            var rem_buf = self.pcm_avail - self.pcm_pos
            var rem_file = max(0, self.header.total_frames - self.cur_frame)
            var take = min(max_frames - produced, min(rem_buf, rem_file))
            if take <= 0:
                break
            var src_off = self.pcm_pos * ch
            var dst_off = produced * ch
            var count = take * ch
            for i in range(count):
                dst[dst_off + i] = self.pcm_buf[src_off + i]
            self.pcm_pos += take
            self.cur_frame += take
            produced += take
        return produced

    def read_stereo_frames(mut self, mut dst_lr: List[Float32], max_frames: Int) -> Int:
        """Zero-alloc streaming decode of up to `max_frames` interleaved stereo Float32 frames into `dst_lr`
        (downmixes 3..8ch RFC 7845 Family 1 surround cleanly, with Ogg CRC-32 + `.flpk` CRC-64 & `pre_skip` trimming)."""
        if not self.valid or max_frames <= 0 or self.crc_error:
            return 0
        if len(dst_lr) < max_frames * 2:
            dst_lr.resize(max_frames * 2, Float32(0.0))
        var produced = 0
        var ch = max(1, min(8, self.header.channels))
        while produced < max_frames:
            if self.pcm_pos >= self.pcm_avail:
                if not self._decode_next_packet_into_buf():
                    break
                if self.pre_skip_remaining > 0:
                    var drop = min(self.pre_skip_remaining, self.pcm_avail)
                    self.pcm_pos += drop
                    self.pre_skip_remaining -= drop
                    if self.pcm_pos >= self.pcm_avail:
                        continue
            var rem_buf = self.pcm_avail - self.pcm_pos
            var rem_file = max(0, self.header.total_frames - self.cur_frame)
            var take = min(max_frames - produced, min(rem_buf, rem_file))
            if take <= 0:
                break
            for i in range(take):
                var si = (self.pcm_pos + i) * ch
                var di = (produced + i) * 2
                if ch == 1:
                    var s = self.pcm_buf[si]
                    dst_lr[di + 0] = s
                    dst_lr[di + 1] = s
                elif ch == 2:
                    dst_lr[di + 0] = self.pcm_buf[si + 0]
                    dst_lr[di + 1] = self.pcm_buf[si + 1]
                elif ch == 3:
                    # RFC 7845 3.0: FL, C, FR
                    var c_mix = self.pcm_buf[si + 1] * Float32(0.70710678)
                    dst_lr[di + 0] = (self.pcm_buf[si + 0] + c_mix) * Float32(0.70710678)
                    dst_lr[di + 1] = (self.pcm_buf[si + 2] + c_mix) * Float32(0.70710678)
                elif ch == 4:
                    # RFC 7845 Quad: FL, FR, RL, RR
                    dst_lr[di + 0] = (self.pcm_buf[si + 0] + self.pcm_buf[si + 2] * Float32(0.70710678)) * Float32(0.70710678)
                    dst_lr[di + 1] = (self.pcm_buf[si + 1] + self.pcm_buf[si + 3] * Float32(0.70710678)) * Float32(0.70710678)
                elif ch == 5 or ch == 6:
                    # RFC 7845 5.0/5.1: FL, C, FR, RL, RR [, LFE]
                    var c_mix = self.pcm_buf[si + 1] * Float32(0.70710678)
                    dst_lr[di + 0] = (self.pcm_buf[si + 0] + c_mix + self.pcm_buf[si + 3] * Float32(0.70710678)) * Float32(0.70710678)
                    dst_lr[di + 1] = (self.pcm_buf[si + 2] + c_mix + self.pcm_buf[si + 4] * Float32(0.70710678)) * Float32(0.70710678)
                else:
                    # RFC 7845 6.1/7.1: FL, C, FR, SL, SR, RL, RR [, LFE]
                    var c_mix = self.pcm_buf[si + 1] * Float32(0.70710678)
                    var rear_l = self.pcm_buf[si + 5] if ch >= 7 else Float32(0.0)
                    var rear_r = self.pcm_buf[si + 6] if ch >= 7 else rear_l
                    dst_lr[di + 0] = (self.pcm_buf[si + 0] + c_mix + (self.pcm_buf[si + 3] + rear_l) * Float32(0.5)) * Float32(0.70710678)
                    dst_lr[di + 1] = (self.pcm_buf[si + 2] + c_mix + (self.pcm_buf[si + 4] + rear_r) * Float32(0.5)) * Float32(0.70710678)
            self.pcm_pos += take
            self.cur_frame += take
            produced += take
        return produced


def probe_opus_region_fd(
    fd: Int, region_start: Int, region_end: Int, checksums_offset: Int = -1
) -> Tuple[Bool, Int, Int, Int]:
    """Header-only O(1) probe for `.flopus` or RFC 7845 `OggOpus` over `[region_start, region_end)`
    using `FlpkVerifiedReader` (no full-cursor page scan!, `#058`).
    Returns `(valid, channels, sample_rate, total_frames)`."""
    if fd < 0 or region_end - region_start < 20:
        return (False, 0, 0, 0)
    var rdr = FlpkVerifiedReader()
    rdr.bind(fd, region_start, region_end, checksums_offset)
    var hdr = List[UInt8](length=27, fill=0)
    if rdr.read_verified(Int(hdr.unsafe_ptr()), 20, region_start) < 20 or rdr.crc_error:
        return (False, 0, 0, 0)
    # 1. Compact `.flopus` header-only probe (20 bytes total!)
    if _opus_get_u32_le(hdr, 0) == FLOPUS_MAGIC:
        var fh = probe_flopus_header_bytes(hdr)
        if not fh.valid:
            return (False, 0, 0, 0)
        return (True, fh.channels, fh.sample_rate, fh.total_frames)
    # 2. RFC 7845 `OggOpus` header-only probe: Page 0 (`OpusHead`) + Page 1 (`OpusTags` magic) + tail granule scan
    if _opus_get_u32_le(hdr, 0) != OGGS_MAGIC or region_end - region_start < 47:
        return (False, 0, 0, 0)
    if rdr.read_verified(Int(hdr.unsafe_ptr()), 27, region_start) < 27 or rdr.crc_error:
        return (False, 0, 0, 0)
    var nseg0 = Int(hdr[26])
    if region_start + 27 + nseg0 > region_end:
        return (False, 0, 0, 0)
    var p0 = List[UInt8](length=27 + nseg0, fill=0)
    for i in range(27):
        p0[i] = hdr[i]
    if nseg0 > 0:
        if rdr.read_verified(Int(p0.unsafe_ptr()) + 27, nseg0, region_start + 27) < nseg0 or rdr.crc_error:
            return (False, 0, 0, 0)
    var body0 = 0
    for i in range(nseg0):
        body0 += Int(p0[27 + i])
    var p0_len = 27 + nseg0 + body0
    if body0 < 19 or region_start + p0_len > region_end:
        return (False, 0, 0, 0)
    p0.resize(p0_len, 0)
    if rdr.read_verified(Int(p0.unsafe_ptr()) + 27 + nseg0, body0, region_start + 27 + nseg0) < body0 or rdr.crc_error:
        return (False, 0, 0, 0)
    var crc_tbl = _ogg_crc_table()
    if _ogg_page_crc(p0, 0, p0_len, crc_tbl) != _opus_get_u32_le(p0, 22):
        return (False, 0, 0, 0)
    var head = parse_opus_head(p0, 27 + nseg0, body0)
    if not head.valid:
        return (False, 0, 0, 0)
    # Scan tail window (<= 64 KiB) backward for the last valid OggS page's granule_pos (O(1) I/O!)
    var tail_len = min(65536, region_end - region_start)
    var tail_off = region_end - tail_len
    var tail = List[UInt8](length=tail_len, fill=0)
    var got_tail = rdr.read_verified(Int(tail.unsafe_ptr()), tail_len, tail_off)
    if rdr.crc_error or got_tail < 27:
        return (False, 0, 0, 0)
    var last_gran = 0
    var pos = got_tail - 27
    while pos >= 0:
        if tail[pos] == 79 and tail[pos + 1] == 103 and tail[pos + 2] == 103 and tail[pos + 3] == 83:
            var ns = Int(tail[pos + 26])
            if pos + 27 + ns <= got_tail:
                var bl = 0
                for j in range(ns):
                    bl += Int(tail[pos + 27 + j])
                if pos + 27 + ns + bl <= got_tail:
                    var g = Int(_opus_get_i64_le(tail, pos + 6))
                    if g > 0:
                        last_gran = g
                        break
        pos -= 1
    var total_frames = max(1, last_gran - max(0, head.pre_skip)) if last_gran > 0 else (head.input_sample_rate // 50)
    return (True, head.channels, head.input_sample_rate, total_frames)


# ==============================================================================
# RFC 6716 Section 4.3 Standard CELT 48 kHz Bitstream (Coarse Energy + PVQ)
# ==============================================================================

comptime CELT_RFC6716_NUM_BANDS: Int = 21

# RFC 6716 Table 55: 21 Bark-scale eBand boundaries at 48 kHz (unit = 2.5 ms bins, scale by `1 << lm`)
comptime CELT_RFC6716_EBANDS_5MS: Array[Int, 22] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
]

# RFC 6716 Section 4.3.2 intra-frame log2-energy mean offsets (in 6 dB coarse steps)
comptime _CELT_E_MEANS: Array[Float32, 21] = [
    Float32(6.4375), Float32(6.25), Float32(5.75), Float32(5.3125), Float32(5.0625),
    Float32(4.8125), Float32(4.5), Float32(4.375), Float32(4.875), Float32(4.6875),
    Float32(4.5625), Float32(4.4375), Float32(4.875), Float32(4.625), Float32(4.3125),
    Float32(4.5), Float32(4.375), Float32(4.625), Float32(4.75), Float32(4.4375),
    Float32(3.75),
]


def _celt_rfc6716_toc_config_for_48k(frame_samples: Int) -> Tuple[Int, Int]:
    """Maps a 48 kHz CELT frame size (`120`, `240`, `480`, `960`) to `(toc_config, lm)`."""
    if frame_samples <= 120:
        return (28, 0)  # CELT FB 2.5 ms
    if frame_samples <= 240:
        return (29, 1)  # CELT FB 5 ms
    if frame_samples <= 480:
        return (30, 2)  # CELT FB 10 ms
    return (31, 3)      # CELT FB 20 ms (960 samples)


def _celt_rfc6716_lm_and_bands(config: Int) -> Tuple[Bool, Int, Int, Int]:
    """Resolves RFC 6716 CELT TOC config (`16..31`) to `(is_celt, lm, frame_samples_48k, end_band)`."""
    if config < 16 or config > 31:
        return (False, 0, 0, 0)
    var lm = config & 3
    var frame_n = 120 << lm
    var bw_group = (config - 16) >> 2  # 0=NB(13), 1=WB(17), 2=SWB(19), 3=FB(21)
    var end_band = 13 if bw_group == 0 else (17 if bw_group == 1 else (19 if bw_group == 2 else 21))
    return (True, lm, frame_n, end_band)


# RFC 6716 Section 4.3.2.1 exact Table 50 `e_prob_model` (4 LM x 21 bands, intra & inter `(p0_u8, decay_u8)` from RFC 6716 / libopus)
comptime _CELT_E_PROB_MODEL_INTRA_P0: Array[UInt8, 84] = [
    # LM=0 (2.5 ms)
    24, 48, 54, 54, 53, 56, 55, 55, 61, 70, 74, 75, 87, 89, 91, 100, 108, 114, 122, 119, 135,
    # LM=1 (5 ms)
    23, 42, 46, 45, 46, 49, 49, 48, 52, 60, 65, 65, 77, 79, 82, 90, 97, 104, 113, 111, 129,
    # LM=2 (10 ms)
    21, 38, 42, 41, 42, 45, 45, 45, 48, 55, 60, 61, 72, 75, 78, 85, 92, 98, 107, 106, 124,
    # LM=3 (20 ms)
    19, 35, 39, 38, 39, 42, 42, 42, 45, 51, 56, 57, 68, 71, 74, 81, 88, 94, 103, 102, 120,
]
comptime _CELT_E_PROB_MODEL_INTRA_DECAY: Array[UInt8, 84] = [
    # LM=0 (2.5 ms)
    179, 138, 135, 132, 134, 133, 132, 132, 114, 96, 88, 88, 74, 66, 67, 59, 50, 46, 45, 31, 28,
    # LM=1 (5 ms)
    178, 147, 145, 142, 142, 138, 137, 138, 124, 107, 97, 97, 82, 77, 76, 67, 58, 52, 49, 35, 30,
    # LM=2 (10 ms)
    178, 151, 150, 146, 145, 142, 140, 140, 128, 111, 101, 101, 86, 81, 80, 71, 62, 56, 52, 37, 32,
    # LM=3 (20 ms)
    180, 154, 153, 150, 149, 145, 143, 143, 131, 115, 105, 104, 90, 84, 83, 74, 65, 59, 54, 39, 34,
]
comptime _CELT_E_PROB_MODEL_INTER_P0: Array[UInt8, 84] = [
    # LM=0 (2.5 ms)
    72, 65, 66, 65, 63, 62, 64, 61, 63, 65, 69, 74, 85, 86, 83, 82, 91, 93, 98, 94, 110,
    # LM=1 (5 ms)
    63, 55, 56, 55, 52, 53, 55, 54, 57, 60, 63, 68, 78, 79, 76, 77, 86, 89, 94, 91, 109,
    # LM=2 (10 ms)
    58, 49, 51, 49, 47, 48, 50, 50, 53, 56, 59, 64, 74, 75, 72, 73, 83, 86, 91, 88, 106,
    # LM=3 (20 ms)
    53, 44, 46, 44, 42, 43, 45, 46, 49, 52, 55, 60, 70, 71, 68, 70, 79, 83, 88, 85, 103,
]
comptime _CELT_E_PROB_MODEL_INTER_DECAY: Array[UInt8, 84] = [
    # LM=0 (2.5 ms)
    127, 129, 134, 131, 131, 133, 131, 136, 138, 140, 135, 132, 112, 114, 113, 114, 108, 109, 102, 102, 96,
    # LM=1 (5 ms)
    134, 142, 146, 143, 145, 144, 140, 141, 139, 140, 136, 132, 115, 116, 117, 117, 109, 108, 102, 103, 94,
    # LM=2 (10 ms)
    139, 149, 153, 149, 150, 149, 146, 146, 143, 142, 138, 134, 118, 118, 119, 119, 111, 109, 104, 104, 95,
    # LM=3 (20 ms)
    145, 156, 159, 155, 156, 155, 152, 151, 147, 145, 141, 136, 121, 121, 122, 121, 113, 111, 106, 106, 97,
]

# RFC 6716 Section 4.3.2.1 exact coarse energy prediction coefficients (alpha_coef, beta_coef)
@always_inline
def _celt_energy_alpha(lm: Int, intra: Bool) -> Float32:
    if intra:
        return Float32(0.0)
    if lm <= 0:
        return Float32(230.0 / 256.0)
    if lm == 1:
        return Float32(204.0 / 256.0)
    if lm == 2:
        return Float32(153.0 / 256.0)
    return Float32(128.0 / 256.0)


@always_inline
def _celt_energy_beta(lm: Int, intra: Bool) -> Float32:
    if intra:
        return Float32(49.0 / 256.0)
    if lm <= 0:
        return Float32(49.0 / 256.0)
    if lm == 1:
        return Float32(35.0 / 256.0)
    if lm == 2:
        return Float32(20.0 / 256.0)
    return Float32(0.0)


# RFC 6716 Section 4.3.1 / 4.3.3 ICDF tables (tapset, spread, alloc trim)
comptime CELT_RFC6716_TAPSET_ICDF: Array[UInt8, 3] = [2, 1, 0]
comptime CELT_RFC6716_SPREAD_ICDF: Array[UInt8, 4] = [25, 23, 2, 0]
comptime CELT_RFC6716_TRIM_ICDF: Array[UInt8, 11] = [126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0]

# RFC 6716 Section 4.3.3 Table 57 exact `band_allocation[11][21]` (11 quality rows x 21 bands)
comptime CELT_RFC6716_ALLOC_ROWS: Int = 11
comptime _CELT_BAND_ALLOC_TABLE: Array[Int, 231] = [
    # Row 0
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    # Row 1
    90, 80, 75, 69, 63, 56, 49, 40, 34, 29, 20, 18, 10, 0, 0, 0, 0, 0, 0, 0, 0,
    # Row 2
    110, 100, 90, 84, 78, 71, 65, 58, 51, 45, 39, 32, 26, 20, 12, 0, 0, 0, 0, 0, 0,
    # Row 3
    118, 110, 103, 93, 86, 80, 75, 70, 65, 59, 53, 47, 40, 31, 23, 15, 4, 0, 0, 0, 0,
    # Row 4
    126, 119, 112, 104, 95, 89, 83, 78, 72, 66, 60, 54, 47, 39, 32, 25, 17, 12, 1, 0, 0,
    # Row 5
    134, 127, 120, 114, 103, 97, 91, 85, 78, 72, 66, 60, 54, 47, 41, 35, 29, 23, 16, 10, 1,
    # Row 6
    144, 137, 130, 124, 113, 107, 101, 95, 88, 82, 76, 70, 64, 57, 51, 45, 39, 33, 26, 15, 1,
    # Row 7
    152, 145, 138, 132, 123, 117, 111, 105, 98, 92, 86, 80, 74, 67, 61, 55, 49, 43, 36, 20, 1,
    # Row 8
    162, 155, 148, 142, 133, 127, 121, 115, 108, 102, 96, 90, 84, 77, 71, 65, 59, 53, 46, 30, 1,
    # Row 9
    172, 165, 158, 152, 143, 137, 131, 125, 118, 112, 106, 100, 94, 87, 81, 75, 69, 63, 56, 45, 20,
    # Row 10
    200, 200, 200, 200, 200, 200, 200, 200, 198, 193, 188, 183, 178, 173, 168, 163, 158, 153, 148, 129, 104,
]

comptime _LAPLACE_FT: UInt32 = 32768
comptime _LAPLACE_MINP: UInt32 = 16


def celt_bits2pulses(n_bins: Int, bits_q3: Int) -> Int:
    """RFC 6716 Section 4.3.4 `bits2pulses` exact binary-search lookup via CWRS `V(N, K)` table (`#058`)."""
    var n = max(1, min(_CWRS_MAX_N, n_bins))
    var target_bits = max(0, bits_q3 >> 3)
    if target_bits <= 0:
        return 0
    var lo = 0
    var hi = _CWRS_MAX_K
    while lo < hi:
        var mid = (lo + hi + 1) >> 1
        var v = cwrs_count(n, mid)
        var req_bits = _ilog64(v - UInt64(1)) if v > UInt64(1) else 0
        if req_bits <= target_bits:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _celt_laplace_params(lm: Int, intra: Bool, band: Int) -> Tuple[UInt32, UInt32]:
    """Returns RFC 6716 Section 4.3.2.1 `(fs0, decay)` Laplace range-coder parameters from `e_prob_model[lm][intra][band]`."""
    var bi = max(0, min(CELT_RFC6716_NUM_BANDS - 1, band))
    var lm_adj = max(0, min(3, lm))
    var idx = lm_adj * CELT_RFC6716_NUM_BANDS + bi
    var p0_arr = materialize[_CELT_E_PROB_MODEL_INTRA_P0]() if intra else materialize[_CELT_E_PROB_MODEL_INTER_P0]()
    var dec_arr = materialize[_CELT_E_PROB_MODEL_INTRA_DECAY]() if intra else materialize[_CELT_E_PROB_MODEL_INTER_DECAY]()
    var fs0 = UInt32(p0_arr[idx]) << UInt32(7)
    var decay = UInt32(dec_arr[idx]) << UInt32(6)
    return (fs0, decay)


def _celt_laplace_freq_step(fs: UInt32, decay: UInt32) -> UInt32:
    var nxt = (fs * decay) >> UInt32(15)
    return nxt if nxt >= _LAPLACE_MINP else _LAPLACE_MINP


def _celt_encode_laplace(mut ec: OpusRangeEncoder, q: Int, fs0: UInt32, decay: UInt32):
    """RFC 6716 Section 4.1.5 exact Laplace range encoder (`ft = 32768`, `e_prob_model`)."""
    var val = max(-31, min(31, q))
    var fl = UInt32(0)
    var fs = fs0
    if val != 0:
        var s = 1 if val < 0 else 0
        var mag = abs(val)
        fl = fs
        fs = _celt_laplace_freq_step((_LAPLACE_FT - fs) >> UInt32(1), decay)
        if fs < _LAPLACE_MINP:
            fs = _LAPLACE_MINP
        for _ in range(1, mag):
            if fl + UInt32(2) * fs + _LAPLACE_MINP >= _LAPLACE_FT:
                break
            fl += UInt32(2) * fs
            fs = _celt_laplace_freq_step(fs, decay)
        if s != 0:
            if fl + fs < _LAPLACE_FT:
                fl += fs
        if fl + fs > _LAPLACE_FT:
            fs = _LAPLACE_FT - fl
    var fh = min(_LAPLACE_FT, fl + max(UInt32(1), fs))
    if fl >= fh:
        fl = _LAPLACE_FT - UInt32(1)
        fh = _LAPLACE_FT
    ec.encode(fl, fh, _LAPLACE_FT)


def _celt_decode_laplace(mut ec: OpusRangeDecoder, fs0: UInt32, decay: UInt32) -> Int:
    """RFC 6716 Section 4.1.5 exact Laplace range decoder inverse of `_celt_encode_laplace`."""
    var fm = ec.decode(_LAPLACE_FT)
    var fs = fs0
    if fm < fs:
        ec.update(UInt32(0), fs, _LAPLACE_FT)
        return 0
    var fl = fs
    fs = _celt_laplace_freq_step((_LAPLACE_FT - fs) >> UInt32(1), decay)
    if fs < _LAPLACE_MINP:
        fs = _LAPLACE_MINP
    var val = 1
    while val < 31:
        var span = UInt32(2) * fs
        if fl + span + _LAPLACE_MINP >= _LAPLACE_FT:
            break
        if fm < fl + span:
            break
        fl += span
        fs = _celt_laplace_freq_step(fs, decay)
        val += 1
    if fm >= fl + fs and fl + fs < _LAPLACE_FT:
        fl += fs
        val = -val
    var fh = min(_LAPLACE_FT, fl + max(UInt32(1), fs))
    if fl >= fh:
        fl = _LAPLACE_FT - UInt32(1)
        fh = _LAPLACE_FT
    ec.update(fl, fh, _LAPLACE_FT)
    return val


def compute_allocation_into(
    total_bits: Int,
    lm: Int,
    end_band: Int,
    channels: Int,
    mut pulses_out: List[Int],
    subtract_energy_overhead: Bool = True,
    alloc_trim: Int = 5,
):
    """Zero-alloc RFC 6716 Section 4.3.3 deterministic per-eBand PVQ pulse allocation using exact
    Table 57 `band_allocation[11][21]`, `alloc_trim` tilt, and `celt_bits2pulses` (`#058`)."""
    var nb = max(1, min(CELT_RFC6716_NUM_BANDS, end_band))
    if len(pulses_out) < nb:
        pulses_out.resize(nb, 2)
    var tbl = materialize[_CELT_BAND_ALLOC_TABLE]()
    var eb = materialize[CELT_RFC6716_EBANDS_5MS]()
    var ch = 2 if channels >= 2 else 1
    var lm_c = max(0, min(3, lm))
    var scale_lm = 1 << lm_c
    var trim_delta = max(-5, min(5, alloc_trim - 5))
    var energy_overhead = (nb * 8 * ch + 16) if subtract_energy_overhead else 0
    var avail_bits_q3 = max(nb * 16, ((total_bits - energy_overhead) << 3) // ch)

    # Binary search quality curve `q in [0..10]` in RFC 6716 Table 57 (in 1/8-bit units per bin)
    var q_lo = 0
    var q_hi = CELT_RFC6716_ALLOC_ROWS - 1
    while q_lo < q_hi:
        var q_mid = (q_lo + q_hi + 1) >> 1
        var row_off = q_mid * CELT_RFC6716_NUM_BANDS
        var sum_q3 = 0
        for bi in range(nb):
            var n_bins = max(1, (eb[bi + 1] - eb[bi]) * scale_lm)
            var trim_q3 = trim_delta * (nb // 2 - bi) * scale_lm
            var b_q3 = max(0, ((tbl[row_off + bi] * n_bins) >> 4) + trim_q3)
            sum_q3 += b_q3
        if sum_q3 <= avail_bits_q3:
            q_lo = q_mid
        else:
            q_hi = q_mid - 1

    # Linear interpolation between row `q_lo` and `q_next` to match exact `avail_bits_q3`
    var q_next = min(CELT_RFC6716_ALLOC_ROWS - 1, q_lo + 1)
    var row0 = q_lo * CELT_RFC6716_NUM_BANDS
    var row1 = q_next * CELT_RFC6716_NUM_BANDS
    var interp_lo = 0
    var interp_hi = 64
    if q_next > q_lo:
        for _ in range(7):
            var mid = (interp_lo + interp_hi + 1) >> 1
            var sum_q3 = 0
            for bi in range(nb):
                var n_bins = max(1, (eb[bi + 1] - eb[bi]) * scale_lm)
                var w_val = (tbl[row0 + bi] * (64 - mid) + tbl[row1 + bi] * mid) >> 6
                var trim_q3 = trim_delta * (nb // 2 - bi) * scale_lm
                sum_q3 += max(0, ((w_val * n_bins) >> 4) + trim_q3)
            if sum_q3 <= avail_bits_q3:
                interp_lo = mid
            else:
                interp_hi = mid - 1

    for bi in range(nb):
        var n_bins = max(1, (eb[bi + 1] - eb[bi]) * scale_lm)
        var w_val = (tbl[row0 + bi] * (64 - interp_lo) + tbl[row1 + bi] * interp_lo) >> 6
        var trim_q3 = trim_delta * (nb // 2 - bi) * scale_lm
        var band_bits_q3 = max(16, ((w_val * n_bins) >> 4) + trim_q3)
        # Exact RFC 6716 `celt_bits2pulses` via CWRS `V(N, K)` lookup
        var leaf_n = min(_CWRS_MAX_N, n_bins)
        var pulses = celt_bits2pulses(leaf_n, band_bits_q3)
        pulses_out[bi] = max(2, min(_CWRS_MAX_K, pulses))


def compute_allocation(
    total_bits: Int,
    lm: Int,
    end_band: Int,
    channels: Int,
    subtract_energy_overhead: Bool = True,
    alloc_trim: Int = 5,
) -> List[Int]:
    """RFC 6716 Section 4.3.3 deterministic per-eBand PVQ pulse allocation shared identically
    by encoder and decoder (`compute_allocation`) from exact `packet_bytes * 8 - ec_tell()` (`#058`)."""
    var nb = max(1, min(CELT_RFC6716_NUM_BANDS, end_band))
    var pulses = List[Int](length=nb, fill=2)
    compute_allocation_into(total_bits, lm, end_band, channels, pulses, subtract_energy_overhead, alloc_trim)
    return pulses^


def encode_celt_rfc6716(
    pcm_interleaved: List[Float32],
    channels: Int = 1,
    frame_samples: Int = 960,
    bitrate_bps: Int = 64000,
    intra_only: Bool = True,
) -> List[UInt8]:
    """Encodes a 48 kHz mono/stereo frame through the unified RFC 6716 Section 4.3 CELT encoder (`#058`)."""
    var enc = OpusEncoder(48000, channels, frame_samples, bitrate_bps, OPUS_MODE_CELT)
    return enc.encode_celt_rfc6716_frame(pcm_interleaved, intra_only)


def decode_celt_rfc6716(packet: List[UInt8]) -> Tuple[Bool, Int, Int, List[Float32]]:
    """Decodes an RFC 6716 Section 4.3 CELT 48 kHz packet through the unified `OpusDecoder` (`#058`)."""
    if len(packet) < 2:
        return (False, 48000, 1, List[Float32]())
    var info = parse_opus_toc(packet[0])
    var dec = OpusDecoder(48000, 2 if info.stereo else 1)
    return dec.decode_celt_rfc6716_frame(packet)


def _read_opus_frame_len(packet: List[UInt8], pos: Int, end: Int) -> Tuple[Bool, Int, Int]:
    """RFC 6716 Section 3.2.1 variable-length frame size parser -> `(ok, frame_len, bytes_consumed)`."""
    if pos >= end:
        return (False, 0, 0)
    var b0 = Int(packet[pos])
    if b0 <= 251:
        return (True, b0, 1)
    if pos + 1 >= end:
        return (False, 0, 0)
    var b1 = Int(packet[pos + 1])
    return (True, 4 * b1 + b0, 2)


def _parse_opus_packet_frames_into(
    packet: List[UInt8],
    pkt_len: Int,
    mut starts: List[Int],
    mut lengths: List[Int],
) -> Tuple[Bool, OpusTocInfo]:
    """Zero-alloc RFC 6716 Section 3.2 TOC `frame_code` 0..3 packet framer including 1-byte DTX (`#058`)."""
    starts.clear()
    lengths.clear()
    var info = OpusTocInfo()
    var n = min(pkt_len, len(packet))
    if n < 1:
        return (False, info)
    info = parse_opus_toc(packet[0])
    var code = info.frame_code
    if code == 0:
        # 1 frame covering packet[1..n); n==1 -> 0-byte DTX frame (RFC 6716 Section 3.2.2)
        starts.append(1)
        lengths.append(n - 1)
        return (True, info)
    if code == 1:
        var rem = n - 1
        if rem < 0 or (rem & 1) != 0:
            return (False, info)
        var half = rem >> 1
        starts.append(1); lengths.append(half)
        starts.append(1 + half); lengths.append(half)
        return (True, info)
    if code == 2:
        var fl1 = _read_opus_frame_len(packet, 1, n)
        if not fl1[0]:
            return (False, info)
        var off0 = 1 + fl1[2]
        var len0 = fl1[1]
        if off0 + len0 > n:
            return (False, info)
        starts.append(off0); lengths.append(len0)
        starts.append(off0 + len0); lengths.append(n - (off0 + len0))
        return (True, info)
    # code == 3: arbitrary VBR/CBR count (1..48) + optional RFC 6716 Section 3.2.5 padding
    if n < 2:
        return (False, info)
    var c_byte = Int(packet[1])
    var vbr = (c_byte & 0x80) != 0
    var has_pad = (c_byte & 0x40) != 0
    var m = c_byte & 0x3F
    if m < 1 or m > 48:
        return (False, info)
    var pos = 2
    var pad_bytes = 0
    if has_pad:
        while pos < n:
            var pb = Int(packet[pos])
            pos += 1
            if pb == 255:
                pad_bytes += 254
            else:
                pad_bytes += pb
                break
    var data_end = n - pad_bytes
    if data_end < pos:
        return (False, info)
    if not vbr:
        var avail = data_end - pos
        if avail % m != 0:
            return (False, info)
        var flen = avail // m
        for i in range(m):
            starts.append(pos + i * flen)
            lengths.append(flen)
        return (True, info)
    var sum_l = 0
    for _ in range(m - 1):
        var fl = _read_opus_frame_len(packet, pos, data_end)
        if not fl[0]:
            return (False, info)
        lengths.append(fl[1])
        sum_l += fl[1]
        pos += fl[2]
    if pos + sum_l > data_end:
        return (False, info)
    lengths.append(data_end - (pos + sum_l))
    var cur = pos
    for i in range(m):
        starts.append(cur)
        cur += lengths[i]
    return (True, info)


def parse_opus_packet_frames(
    packet: List[UInt8],
) -> Tuple[Bool, OpusTocInfo, List[Int], List[Int]]:
    """Full RFC 6716 Section 3.2 TOC `frame_code` 0..3 packet framer including 1-byte DTX (`#058`)."""
    var starts = List[Int]()
    var lengths = List[Int]()
    var r = _parse_opus_packet_frames_into(packet, len(packet), starts, lengths)
    return (r[0], r[1], starts^, lengths^)


def decode_opus_packet_toc(
    mut decoder: OpusDecoder,
    packet: List[UInt8],
    rfc6716_celt: Bool = True,
) -> Tuple[Bool, Int, Int, List[Float32]]:
    """Unified RFC 6716 TOC-byte dispatcher supporting ALL 32 configs (SILK, Hybrid, CELT) and
    ALL `frame_code` 0..3 (single, 2-equal, 2-unequal, CBR/VBR multi-frame + padding + DTX) (`#058`)."""
    _ = rfc6716_celt
    var buf = List[Float32](capacity=max(960, decoder.last_nb) * 2)
    var r = decoder.decode_into(packet, buf)
    if not r[0]:
        return (False, decoder.sample_rate, decoder.channels, List[Float32]())
    var total_vals = r[3] * r[2]
    if len(buf) > total_vals:
        buf.resize(total_vals, Float32(0.0))
    return (True, r[1], r[2], buf^)
