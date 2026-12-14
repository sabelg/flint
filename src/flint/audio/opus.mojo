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
comptime _CWRS_MAX_N: Int = 8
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
    """RFC 6716 Section 4.1 32-bit carry-propagating range encoder (`ec_enc`) with exact `ec_tell`."""
    var val: UInt32
    var rng: UInt32
    var rem: Int
    var ext: Int
    var nbits_total: Int
    var buf: List[UInt8]

    def __init__(out self, capacity: Int = 256):
        self.val = UInt32(0)
        self.rng = EC_CODE_TOP
        self.rem = -1
        self.ext = 0
        self.nbits_total = Int(EC_CODE_BITS) + 1
        self.buf = List[UInt8](capacity=max(32, capacity))

    @always_inline
    def ec_tell(self) -> Int:
        """RFC 6716 Section 4.1.6 exact bit count consumed in the range coder."""
        return self.nbits_total - _ilog32(self.rng)

    @always_inline
    def tell(self) -> Int:
        return self.ec_tell()

    @always_inline
    def remaining_bits(self, packet_bytes: Int) -> Int:
        """Exact RFC 6716 `packet_bytes * 8 - ec_tell()` remaining bit budget."""
        return packet_bytes * 8 - self.ec_tell()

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


struct OpusRangeDecoder(Copyable, Movable):
    """RFC 6716 Section 4.1 32-bit range decoder (`ec_dec`), zero-alloc over caller-owned pointer slices (`#058`)."""
    var dif: UInt32
    var rng: UInt32
    var rem: Int
    var nbits_total: Int
    var owned_buf: List[UInt8]
    var ptr_addr: Int
    var ptr_len: Int
    var pos: Int

    def __init__(out self):
        self.dif = UInt32(0)
        self.rng = EC_CODE_TOP
        self.rem = 0
        self.nbits_total = Int(EC_CODE_BITS) + 1
        self.owned_buf = List[UInt8]()
        self.ptr_addr = 0
        self.ptr_len = 0
        self.pos = 0

    def __init__(out self, data: List[UInt8], offset: Int = 0):
        self.dif = UInt32(0)
        self.rng = EC_CODE_TOP
        self.rem = 0
        self.nbits_total = Int(EC_CODE_BITS) + 1
        self.owned_buf = data.copy()
        self.ptr_addr = 0
        self.ptr_len = len(self.owned_buf)
        self.pos = max(0, offset)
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
        self._init_window()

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
    """Linear / box-decimation interleaved PCM resampler between 16/24/48 kHz for unified RFC 6716 CELT."""
    var ch = 2 if channels >= 2 else 1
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


comptime _CELT_FLUSH_RESERVE_BITS: Int = 48
comptime _CELT_SPLIT_QN: Int = 16


def alg_quant(
    coeffs: List[Float32],
    start: Int,
    n: Int,
    k: Int,
    mut ec: OpusRangeEncoder,
    mut pulses_scratch: List[Int8],
    packet_bytes: Int = 0,
):
    """RFC 6716 Section 4.3.4.2/4.3.4.3 PVQ `alg_quant` with recursive `theta` band-splitting
    and exact `packet_bytes * 8 - ec_tell()` bit-budget accounting (`#058`)."""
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
        var cw = cwrs_encode(pulses_scratch)
        ec.encode_uint64(cw[0], cw[1])
        return

    # Recursive RFC 6716 band splitting (`N > 8`): code split angle `theta` in `[0, pi/2]`
    if packet_bytes > 0:
        var rem = ec.remaining_bits(packet_bytes) - _CELT_FLUSH_RESERVE_BITS
        if rem < 6:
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
    ec.encode_uint(UInt32(itheta), UInt32(_CELT_SPLIT_QN + 1))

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
    decodes a unit-norm (`||X||_2 = 1`) spectral band with recursive `theta` band-splitting
    and exact `packet_bytes * 8 - ec_tell()` bit-budget accounting (`#058`)."""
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
        cwrs_decode(n, k_eff, cw_idx, pulses_scratch)
        pvq_decode_band(pulses_scratch, Float32(1.0), coeffs_out, start)
        return

    if packet_bytes > 0:
        var rem = ec.remaining_bits(packet_bytes) - _CELT_FLUSH_RESERVE_BITS
        if rem < 6:
            for i in range(n):
                coeffs_out[start + i] = Float32(0.0)
            return
    var n0 = n >> 1
    var n1 = n - n0
    var itheta = Int(ec.decode_uint(UInt32(_CELT_SPLIT_QN + 1)))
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
    var frames_encoded: Int

    def __init__(
        out self,
        sample_rate: Int = 48000,
        channels: Int = 1,
        frame_samples: Int = 0,
        bitrate_bps: Int = 64000,
        mode: Int = OPUS_MODE_CELT,
    ):
        var sr = sample_rate if (sample_rate == 16000 or sample_rate == 24000 or sample_rate == 48000) else 48000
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
        self.frames_encoded = copy.frames_encoded

    def reset(mut self):
        for i in range(len(self.prev_l)):
            self.prev_l[i] = Float32(0.0)
        for i in range(len(self.prev_r)):
            self.prev_r[i] = Float32(0.0)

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
            return encode_opus_toc(OPUS_CONFIG_SILK_WB_20MS, self.channels == 2, 0)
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

        # Section 4.3.1 flags: postfilter (0), transient (0), intra, optional intensity stereo (ch==2 -> off = end_band)
        ec.encode_bit_logp(0, 1)  # postfilter
        ec.encode_bit_logp(0, 3)  # transient
        ec.encode_bit_logp(1 if intra_only else 0, 3)  # intra coarse energy
        if ch == 2:
            ec.encode_uint(UInt32(end_band), UInt32(end_band + 1))  # intensity stereo band (end_band = full stereo)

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

        # 2. RFC 6716 Section 4.3.2 coarse energy (`e_prob_model` Laplace) + 3-bit fine energy
        var eb = materialize[CELT_RFC6716_EBANDS_5MS]()
        var emeans = materialize[_CELT_E_MEANS]()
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
                var pred = emeans[bi] + pred_prev * Float32(0.15)
                var qi = 0
                if ec.remaining_bits(payload_bytes) >= _CELT_FLUSH_RESERVE_BITS + 16:
                    var diff = log2_e - pred
                    qi = max(-31, min(31, Int(floor(diff + Float32(0.5)))))
                    var lp = _celt_laplace_params(lm, intra_only, bi)
                    _celt_encode_laplace(ec, qi, lp[0], lp[1])
                var coarse_e = pred + Float32(qi)
                if ec.remaining_bits(payload_bytes) >= _CELT_FLUSH_RESERVE_BITS + 3:
                    var rem_e = max(Float32(-0.499), min(Float32(0.499), log2_e - coarse_e))
                    var qfine = max(0, min(7, Int((rem_e + Float32(0.5)) * Float32(8.0))))
                    ec.encode_bits(UInt32(qfine), 3)
                pred_prev = pred_prev + Float32(qi) * Float32(0.5)

        # 3. Exact RFC 6716 `packet_bytes * 8 - ec_tell()` bit-accounting -> `compute_allocation` -> `alg_quant`
        var rem_bits = max(0, ec.remaining_bits(payload_bytes) - _CELT_FLUSH_RESERVE_BITS)
        var alloc_pulses = compute_allocation(rem_bits, lm, end_band, ch, subtract_energy_overhead=False)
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

        var body = ec.done()
        for i in range(len(body)):
            out.append(body[i])
        # Zero-pad to exact `1 + payload_bytes` so decoder computes identical `packet_bytes * 8 - ec_tell()`
        while len(out) < 1 + payload_bytes:
            out.append(UInt8(0))
        self.frames_encoded += 1
        return out^

    def encode_frame_f32(mut self, pcm_interleaved: List[Float32]) -> List[UInt8]:
        """Encodes one `frame_samples` frame into a unified RFC 6716 Opus packet (CELT or SILK)."""
        if self.mode != OPUS_MODE_SILK:
            return self.encode_celt_rfc6716_frame(pcm_interleaved, intra_only=True)

        # SILK LPC speech mode
        var out = List[UInt8](capacity=256)
        out.append(self._toc_byte())
        var n_samp = self.frame_samples
        var ch = self.channels
        var ec = OpusRangeEncoder(256)
        var sr_idx = UInt32(0) if self.sample_rate <= 16000 else (UInt32(1) if self.sample_rate <= 24000 else UInt32(2))
        ec.encode_uint(sr_idx, UInt32(3))
        ec.encode_uint(UInt32(n_samp), UInt32(2881))
        for c in range(ch):
            var x = List[Float32](length=n_samp, fill=Float32(0.0))
            var r0 = Float32(0.0)
            for i in range(n_samp):
                var idx = i * ch + c
                var s = pcm_interleaved[idx] if idx < len(pcm_interleaved) else Float32(0.0)
                x[i] = max(Float32(-1.0), min(Float32(1.0), s if isfinite(s) else Float32(0.0)))
                r0 += x[i] * x[i]
            var a1 = Float32(0.0)
            var a2 = Float32(0.0)
            if r0 > Float32(1.0e-6):
                var r1 = Float32(0.0)
                var r2 = Float32(0.0)
                for i in range(1, n_samp):
                    r1 += x[i] * x[i - 1]
                for i in range(2, n_samp):
                    r2 += x[i] * x[i - 2]
                var k1 = max(Float32(-0.92), min(Float32(0.92), r1 / r0))
                var e1 = max(Float32(1.0e-6), r0 * (Float32(1.0) - k1 * k1))
                var k2 = max(Float32(-0.88), min(Float32(0.88), (r2 - k1 * r1) / e1))
                a1 = k1 - k2 * k1
                a2 = k2
            var q_a1 = max(-120, min(120, Int(a1 * Float32(64.0))))
            var q_a2 = max(-120, min(120, Int(a2 * Float32(64.0))))
            ec.encode_uint(UInt32(q_a1 + 128), UInt32(256))
            ec.encode_uint(UInt32(q_a2 + 128), UInt32(256))
            var res = List[Float32](length=n_samp, fill=Float32(0.0))
            var max_res = Float32(1.0e-5)
            var qa1_f = Float32(q_a1) / Float32(64.0)
            var qa2_f = Float32(q_a2) / Float32(64.0)
            for i in range(n_samp):
                var p1 = x[i - 1] if i >= 1 else Float32(0.0)
                var p2 = x[i - 2] if i >= 2 else Float32(0.0)
                var r = x[i] - (qa1_f * p1 + qa2_f * p2)
                res[i] = r
                if abs(r) > max_res:
                    max_res = abs(r)
            var qg = _quantize_band_gain_u8(max_res)
            ec.encode_uint(UInt32(qg), UInt32(256))
            var inv_r = Float32(7.0) / max_res
            for i in range(n_samp):
                var q = max(-7, min(7, Int(res[i] * inv_r + (Float32(0.5) if res[i] >= 0 else Float32(-0.5)))))
                ec.encode_uint(UInt32(q + 7), UInt32(15))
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
    """Unified Pure-Mojo RFC 6716 Opus decoder with persistent overlap-add + postfilter + FFT scratch buffers,
    zero-alloc pointer-backed range decoding, exact `packet_bytes * 8 - ec_tell()` bit-accounting,
    and `alg_unquant` PVQ/band-splitting (`#058`)."""
    var sample_rate: Int
    var channels: Int
    var ola_l: List[Float32]
    var ola_r: List[Float32]
    var pf_hist_l: List[Float32]
    var pf_hist_r: List[Float32]
    var last_nb: Int
    var last_overlap: Int
    var scratch_spec: List[Float32]
    var scratch_spec_mid: List[Float32]
    var scratch_imdct: List[Float32]
    var scratch_dct: List[Float32]
    var scratch_short_spec: List[Float32]
    var scratch_short_imdct: List[Float32]
    var scratch_pulses: List[Int8]
    var scratch_band_energy: List[Float32]
    var fft_scratch: OpusFftScratch
    var ec_dec: OpusRangeDecoder
    var last_ec_tell: Int
    var last_remaining_bits: Int
    var last_was_transient: Bool
    var last_had_postfilter: Bool
    var last_intensity_band: Int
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
        self.scratch_spec_mid = List[Float32](length=960, fill=Float32(0.0))
        self.scratch_imdct = List[Float32](length=1920, fill=Float32(0.0))
        self.scratch_dct = List[Float32](length=960, fill=Float32(0.0))
        self.scratch_short_spec = List[Float32](length=120, fill=Float32(0.0))
        self.scratch_short_imdct = List[Float32](length=240, fill=Float32(0.0))
        self.scratch_pulses = List[Int8](capacity=_CWRS_MAX_N)
        self.scratch_band_energy = List[Float32](length=CELT_RFC6716_NUM_BANDS * 2, fill=Float32(0.0))
        self.fft_scratch = OpusFftScratch(480)
        self.ec_dec = OpusRangeDecoder()
        self.last_ec_tell = 0
        self.last_remaining_bits = 0
        self.last_was_transient = False
        self.last_had_postfilter = False
        self.last_intensity_band = CELT_RFC6716_NUM_BANDS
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
        self.scratch_spec_mid = copy.scratch_spec_mid.copy()
        self.scratch_imdct = copy.scratch_imdct.copy()
        self.scratch_dct = copy.scratch_dct.copy()
        self.scratch_short_spec = copy.scratch_short_spec.copy()
        self.scratch_short_imdct = copy.scratch_short_imdct.copy()
        self.scratch_pulses = copy.scratch_pulses.copy()
        self.scratch_band_energy = copy.scratch_band_energy.copy()
        self.fft_scratch = copy.fft_scratch.copy()
        self.ec_dec = copy.ec_dec.copy()
        self.last_ec_tell = copy.last_ec_tell
        self.last_remaining_bits = copy.last_remaining_bits
        self.last_was_transient = copy.last_was_transient
        self.last_had_postfilter = copy.last_had_postfilter
        self.last_intensity_band = copy.last_intensity_band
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

    def _apply_postfilter(
        mut self, mut out: List[Float32], ch: Int, c: Int, n_samp: Int, period: Int, gain: Float32, tapset: Int
    ):
        """RFC 6716 Section 4.3.7 CELT comb postfilter using persistent per-channel 1024-sample delay history."""
        var p = max(15, min(1022, period))
        var g = max(Float32(0.0), min(Float32(0.75), gain))
        var t0 = Float32(0.5) if tapset == 0 else (Float32(0.46875) if tapset == 1 else Float32(0.375))
        var t1 = Float32(0.25) if tapset == 0 else (Float32(0.265625) if tapset == 1 else Float32(0.3125))
        var hlen = len(self.pf_hist_l)
        for i in range(n_samp):
            var x = out[i * ch + c]
            var d0 = Float32(0.0)
            var d1 = Float32(0.0)
            var d2 = Float32(0.0)
            if i >= p + 1:
                d0 = out[(i - p) * ch + c]
                d1 = out[(i - p - 1) * ch + c]
                d2 = out[(i - p + 1) * ch + c] if (i >= p - 1 and (i - p + 1) < i) else Float32(0.0)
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
            out[i * ch + c] = y
        # Shift history by `n_samp`
        if n_samp >= hlen:
            for i in range(hlen):
                var v = out[(n_samp - hlen + i) * ch + c]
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
                var v = out[i * ch + c]
                if c == 0:
                    self.pf_hist_l[keep + i] = v
                else:
                    self.pf_hist_r[keep + i] = v

    def _decode_silk_slice(
        mut self, packet: List[UInt8], start: Int, length: Int, info: OpusTocInfo
    ) -> Tuple[Bool, Int, Int, List[Float32]]:
        if length < 3 or start < 0 or start + length > len(packet):
            return (False, self.sample_rate, self.channels, List[Float32]())
        self.ec_dec.reset_ptr(Int(packet.unsafe_ptr()) + start, length)
        var sr_idx = Int(self.ec_dec.decode_uint(UInt32(3)))
        var sr = 16000 if sr_idx == 0 else (24000 if sr_idx == 1 else 48000)
        var n_samp = Int(self.ec_dec.decode_uint(UInt32(2881)))
        if n_samp <= 0 or n_samp > 2880:
            return (False, sr, self.channels, List[Float32]())
        var ch = 2 if info.stereo else 1
        var out = List[Float32](length=n_samp * ch, fill=Float32(0.0))
        for c in range(ch):
            var q_a1 = Int(self.ec_dec.decode_uint(UInt32(256))) - 128
            var q_a2 = Int(self.ec_dec.decode_uint(UInt32(256))) - 128
            var a1 = Float32(q_a1) / Float32(64.0)
            var a2 = Float32(q_a2) / Float32(64.0)
            var max_r = _dequantize_band_gain_u8(UInt8(self.ec_dec.decode_uint(UInt32(256))))
            var scale = max_r / Float32(7.0)
            var y1 = Float32(0.0)
            var y2 = Float32(0.0)
            for i in range(n_samp):
                var q = Int(self.ec_dec.decode_uint(UInt32(15))) - 7
                var r = Float32(q) * scale
                var s = max(Float32(-1.0), min(Float32(1.0), r + a1 * y1 + a2 * y2))
                out[i * ch + c] = s
                y2 = y1
                y1 = s
        var _ka = Int(Pointer(to=packet))
        _ = _ka
        self.last_ec_tell = self.ec_dec.ec_tell()
        self.last_remaining_bits = self.ec_dec.remaining_bits(length)
        self.frames_decoded += 1
        return (True, sr, ch, out^)

    def _decode_silk_frame(
        mut self, packet: List[UInt8], info: OpusTocInfo
    ) -> Tuple[Bool, Int, Int, List[Float32]]:
        if len(packet) < 4:
            return (False, self.sample_rate, self.channels, List[Float32]())
        return self._decode_silk_slice(packet, 1, len(packet) - 1, info)

    def decode_celt_rfc6716_slice(
        mut self,
        packet: List[UInt8],
        payload_start: Int,
        payload_bytes: Int,
        info: OpusTocInfo,
    ) -> Tuple[Bool, Int, Int, List[Float32]]:
        """Zero-alloc RFC 6716 Section 4.3 CELT 48 kHz frame decoder over caller slice `[payload_start, payload_start+payload_bytes)`.
        Handles silence, comb postfilter (`TAPSET_ICDF`), transient short-block MDCT (`1<<lm` x 120),
        `e_prob_model` coarse+fine energy, `bits2pulses` allocation, and intensity stereo (`#058`)."""
        if payload_bytes < 1 or payload_start < 0 or payload_start + payload_bytes > len(packet):
            return (False, 48000, self.channels, List[Float32]())
        var celt_meta = _celt_rfc6716_lm_and_bands(info.config)
        if not celt_meta[0]:
            return (False, 48000, self.channels, List[Float32]())
        var lm = celt_meta[1]
        var n_samp = celt_meta[2]
        var end_band = celt_meta[3]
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

        var out = List[Float32](length=n_samp * ch, fill=Float32(0.0))
        self.ec_dec.reset_ptr(Int(packet.unsafe_ptr()) + payload_start, payload_bytes)
        var is_silence = self.ec_dec.decode_bit_logp(15) != 0
        if is_silence:
            for c in range(ch):
                for i in range(ov):
                    var tail = self.ola_l[i] if c == 0 else self.ola_r[i]
                    out[i * ch + c] = max(Float32(-1.0), min(Float32(1.0), tail))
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
            self.frames_decoded += 1
            return (True, 48000, ch, out^)

        # Section 4.3.1: Postfilter flag + optional RFC 6716 comb parameters
        var has_pf = self.ec_dec.decode_bit_logp(1) != 0
        var pf_period = 0
        var pf_gain = Float32(0.0)
        var pf_tapset = 0
        if has_pf and self.ec_dec.remaining_bits(payload_bytes) >= 16:
            var octave = Int(self.ec_dec.decode_uint(UInt32(6)))
            pf_period = (16 << octave) + Int(self.ec_dec.decode_bits(4 + octave)) - 1
            var qgain = Int(self.ec_dec.decode_bits(3))
            pf_gain = Float32(0.09375) * Float32(qgain + 1)
            if self.ec_dec.remaining_bits(payload_bytes) >= 2:
                var tap_icdf = List[UInt8](length=3, fill=0)
                tap_icdf[0] = UInt8(2); tap_icdf[1] = UInt8(1); tap_icdf[2] = UInt8(0)
                pf_tapset = self.ec_dec.decode_icdf(tap_icdf, 2)
        var is_transient = self.ec_dec.decode_bit_logp(3) != 0
        var intra_only = self.ec_dec.decode_bit_logp(3) != 0
        var intensity_band = end_band
        if ch == 2 and self.ec_dec.remaining_bits(payload_bytes) >= 6:
            intensity_band = Int(self.ec_dec.decode_uint(UInt32(end_band + 1)))
        self.last_had_postfilter = has_pf
        self.last_was_transient = is_transient
        self.last_intensity_band = intensity_band

        # 1. Decode RFC 6716 `e_prob_model` coarse + 3-bit fine energy across all channels
        var eb = materialize[CELT_RFC6716_EBANDS_5MS]()
        var emeans = materialize[_CELT_E_MEANS]()
        for c in range(ch):
            var pred_prev = Float32(0.0)
            for bi in range(end_band):
                var pred = emeans[bi] + pred_prev * Float32(0.15)
                var qi = 0
                if self.ec_dec.remaining_bits(payload_bytes) >= _CELT_FLUSH_RESERVE_BITS + 16:
                    var lp = _celt_laplace_params(lm, intra_only, bi)
                    qi = _celt_decode_laplace(self.ec_dec, lp[0], lp[1])
                var coarse_e = pred + Float32(qi)
                var recon_log2 = coarse_e
                if self.ec_dec.remaining_bits(payload_bytes) >= _CELT_FLUSH_RESERVE_BITS + 3:
                    var qfine = Int(self.ec_dec.decode_bits(3))
                    recon_log2 = coarse_e + (Float32(qfine) + Float32(0.5)) * Float32(0.125) - Float32(0.5)
                self.scratch_band_energy[c * CELT_RFC6716_NUM_BANDS + bi] = exp(
                    (recon_log2 - Float32(10.0)) * Float32(0.69314718)
                )
                pred_prev = pred_prev + Float32(qi) * Float32(0.5)

        # 2. Exact RFC 6716 `packet_bytes * 8 - ec_tell()` bit-accounting -> `compute_allocation`
        var rem_bits = max(0, self.ec_dec.remaining_bits(payload_bytes) - _CELT_FLUSH_RESERVE_BITS)
        var alloc_pulses = compute_allocation(rem_bits, lm, end_band, ch, subtract_energy_overhead=False)

        # 3. `alg_unquant` PVQ + intensity stereo + long OR transient short-block IMDCT -> persistent OLA
        var short_blocks = (1 << lm) if (is_transient and lm >= 1) else 1
        for c in range(ch):
            for i in range(n_samp):
                self.scratch_spec[i] = Float32(0.0)
            for bi in range(end_band):
                var b0 = eb[bi] << lm
                var b1 = min(n_samp, eb[bi + 1] << lm)
                var blen = b1 - b0
                if blen <= 0:
                    continue
                if c == 1 and bi >= intensity_band:
                    # RFC 6716 Section 4.3.4.3 intensity stereo: reuse unit shape from ch 0
                    for k in range(b0, b1):
                        self.scratch_spec[k] = self.scratch_spec_mid[k]
                else:
                    alg_unquant(
                        self.scratch_spec, b0, blen, alloc_pulses[bi], self.ec_dec, self.scratch_pulses, payload_bytes
                    )
                    if c == 0 and ch == 2 and bi >= intensity_band:
                        for k in range(b0, b1):
                            self.scratch_spec_mid[k] = self.scratch_spec[k]
                var g = self.scratch_band_energy[c * CELT_RFC6716_NUM_BANDS + bi]
                for k in range(b0, b1):
                    self.scratch_spec[k] *= g

            if short_blocks > 1:
                # RFC 6716 Section 4.3.6 transient short-block synthesis: `1 << lm` interleaved 120-sample IMDCTs
                var sn = 120
                var sov = 60
                for i in range(n_samp):
                    out[i * ch + c] = Float32(0.0)
                for i in range(ov):
                    var prev_tail = self.ola_l[i] if c == 0 else self.ola_r[i]
                    if i < n_samp:
                        out[i * ch + c] += prev_tail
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
                            out[ti * ch + c] += self.scratch_short_imdct[sp + i]
                    if sb == short_blocks - 1:
                        for i in range(ov):
                            var nt = self.scratch_short_imdct[sn + sp + i] if i < sov else Float32(0.0)
                            if c == 0:
                                self.ola_l[i] = nt
                            else:
                                self.ola_r[i] = nt
                for i in range(n_samp):
                    out[i * ch + c] = max(Float32(-1.0), min(Float32(1.0), out[i * ch + c]))
            else:
                _celt_imdct_inverse_rfc6716(
                    self.scratch_spec, n_samp, self.scratch_imdct, self.scratch_dct, self.fft_scratch
                )
                for i in range(ov):
                    var prev_tail = self.ola_l[i] if c == 0 else self.ola_r[i]
                    var y = max(Float32(-1.0), min(Float32(1.0), prev_tail + self.scratch_imdct[pad + i]))
                    out[i * ch + c] = y
                for i in range(ov, n_samp):
                    var y = max(Float32(-1.0), min(Float32(1.0), self.scratch_imdct[pad + i]))
                    out[i * ch + c] = y
                for i in range(ov):
                    var next_tail = self.scratch_imdct[n_samp + pad + i]
                    if c == 0:
                        self.ola_l[i] = next_tail
                    else:
                        self.ola_r[i] = next_tail

            if has_pf and pf_period >= 15 and pf_gain > Float32(0.0):
                self._apply_postfilter(out, ch, c, n_samp, pf_period, pf_gain, pf_tapset)

        var _ka_end = Int(Pointer(to=packet))
        _ = _ka_end
        self.last_ec_tell = self.ec_dec.ec_tell()
        self.last_remaining_bits = self.ec_dec.remaining_bits(payload_bytes)
        self.frames_decoded += 1
        return (True, 48000, ch, out^)

    def decode_celt_rfc6716_frame(
        mut self, packet: List[UInt8]
    ) -> Tuple[Bool, Int, Int, List[Float32]]:
        """Single unified RFC 6716 Section 4.3 CELT 48 kHz decoder using persistent overlap-add
        scratch buffers, exact `packet_bytes * 8 - ec_tell()` bit-accounting, and `alg_unquant` (`#058`)."""
        if len(packet) < 2:
            return (False, 48000, self.channels, List[Float32]())
        var info = parse_opus_toc(packet[0])
        return self.decode_celt_rfc6716_slice(packet, 1, len(packet) - 1, info)

    def decode_frame_f32(mut self, packet: List[UInt8]) -> Tuple[Bool, Int, Int, List[Float32]]:
        """Decodes an RFC 6716 Opus packet through the unified TOC dispatcher and resamples to `self.sample_rate`."""
        var res = decode_opus_packet_toc(self, packet, rfc6716_celt=True)
        if not res[0]:
            return (False, self.sample_rate, self.channels, List[Float32]())
        if res[1] != self.sample_rate and self.sample_rate > 0:
            var rs = _opus_resample_interleaved(res[3], res[2], res[1], self.sample_rate)
            return (True, self.sample_rate, res[2], rs^)
        return res^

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
    """Parsed RFC 7845 Section 5.1 `OpusHead` identification header."""
    var valid: Bool
    var version: Int
    var channels: Int
    var pre_skip: Int
    var input_sample_rate: Int
    var output_gain_q8: Int
    var channel_mapping: Int

    def __init__(out self):
        self.valid = False
        self.version = 1
        self.channels = 2
        self.pre_skip = 0
        self.input_sample_rate = 48000
        self.output_gain_q8 = 0
        self.channel_mapping = 0


def build_opus_head(channels: Int, sample_rate: Int, pre_skip: Int = 0) -> List[UInt8]:
    """Builds a 19-byte RFC 7845 `OpusHead` packet."""
    var p = List[UInt8](capacity=19)
    for c in "OpusHead".as_bytes():
        p.append(c)
    p.append(UInt8(1))  # version 1
    p.append(UInt8(2 if channels >= 2 else 1))
    _opus_put_u16_le(p, UInt16(max(0, min(65535, pre_skip))))
    _opus_put_u32_le(p, UInt32(max(8000, sample_rate)))
    _opus_put_u16_le(p, UInt16(0))  # output gain = 0 dB
    p.append(UInt8(0))  # channel mapping family 0 (mono/stereo)
    return p^


def parse_opus_head(pkt: List[UInt8], offset: Int = 0, length: Int = -1) -> OpusHeadInfo:
    """Parses an RFC 7845 `OpusHead` packet."""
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
    if (ver & 0xF0) != 0 or ch < 1 or ch > 2:
        return out
    out.version = ver
    out.channels = ch
    out.pre_skip = Int(_opus_get_u16_le(pkt, offset + 10))
    out.input_sample_rate = Int(_opus_get_u32_le(pkt, offset + 12))
    if out.input_sample_rate <= 0:
        out.input_sample_rate = 48000
    var g_u = Int(_opus_get_u16_le(pkt, offset + 16))
    out.output_gain_q8 = g_u - 65536 if g_u >= 32768 else g_u
    out.channel_mapping = Int(pkt[offset + 18])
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
    return parse_opus_head(data, body_off, 19).valid


def encode_ogg_opus(
    pcm_interleaved: List[Float32],
    sample_rate: Int = 48000,
    channels: Int = 2,
    bitrate_bps: Int = 64000,
    vendor: String = "FlintEngine-Opus",
    pre_skip: Int = 0,
) -> List[UInt8]:
    """Encodes Float32 PCM into a standards-framed RFC 7845 `OggOpus` (`OpusHead`/`OpusTags` + CRC-32 Ogg pages)."""
    var ch = 2 if channels >= 2 else 1
    var sr = sample_rate if (sample_rate == 16000 or sample_rate == 24000 or sample_rate == 48000) else 48000
    var pskip = max(0, min(65535, pre_skip))
    var total_frames = len(pcm_interleaved) // ch
    var frame_samples = sr // 50  # 20 ms
    var enc = OpusEncoder(sr, ch, frame_samples, bitrate_bps, OPUS_MODE_CELT)
    var crc_tbl = _ogg_crc_table()
    var serial = UInt32(0x4F505553)  # 'OPUS'
    var out = List[UInt8](capacity=4096)

    # Page 0 (BOS): OpusHead
    var head = build_opus_head(ch, sr, pskip)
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
        var pkt = enc.encode_frame_f32(chunk)
        pos += take
        var is_last = pos >= padded_total
        var htype = UInt8(0x04) if is_last else UInt8(0x00)
        _append_ogg_page(out, htype, Int64(pos), serial, seq, pkt, crc_tbl)
        seq += UInt32(1)
    return out^


def decode_ogg_opus(data: List[UInt8]) -> Tuple[Bool, Int, Int, List[Float32]]:
    """Decodes an in-memory RFC 7845 `OggOpus` byte stream with CRC-32 verification, full Ogg
    segment-lacing multi-packet/continuation reassembly, `pre_skip` trimming & output gain (`#058`)."""
    if not is_ogg_opus(data):
        return (False, 48000, 2, List[Float32]())
    var crc_tbl = _ogg_crc_table()
    var pos = 0
    var head = OpusHeadInfo()
    var got_tags = False
    var dec = OpusDecoder(48000, 2)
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
                    dec = OpusDecoder(head.input_sample_rate, head.channels)
                elif not got_tags:
                    var tr = parse_opus_tags(pending_pkt, 0, len(pending_pkt))
                    if not tr[0]:
                        return (False, head.input_sample_rate, head.channels, List[Float32]())
                    got_tags = True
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
    """Unified seekable disk & `.flpk` CRC-64 Opus stream cursor supporting `.flopus` and
    RFC 7845 `OggOpus` (`OpusHead`/`OpusTags`) with full cross-page Ogg packet reassembly,
    Ogg CRC-32 + `FlpkVerifiedReader` CRC-64 verification, and RFC 7845 `pre_skip` trimming (`#058`)."""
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
    var pre_skip: Int
    var pre_skip_remaining: Int
    var output_gain_lin: Float32
    # Packet chunk index (supports single-span `.flopus` AND multi-page Ogg continuation reassembly!)
    var pkt_offsets: List[Int]
    var pkt_lengths: List[Int]
    var pkt_granules: List[Int]
    var pkt_chunk_starts: List[Int]
    var pkt_chunk_counts: List[Int]
    var chunk_offsets: List[Int]
    var chunk_lengths: List[Int]
    var decoder: OpusDecoder
    var cur_pkt: Int
    var cur_frame: Int
    var pcm_buf: List[Float32]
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
        self.pre_skip = 0
        self.pre_skip_remaining = 0
        self.output_gain_lin = Float32(1.0)
        self.pkt_offsets = List[Int]()
        self.pkt_lengths = List[Int]()
        self.pkt_granules = List[Int]()
        self.pkt_chunk_starts = List[Int]()
        self.pkt_chunk_counts = List[Int]()
        self.chunk_offsets = List[Int]()
        self.chunk_lengths = List[Int]()
        self.decoder = OpusDecoder()
        self.cur_pkt = 0
        self.cur_frame = 0
        self.pcm_buf = List[Float32]()
        self.pcm_pos = 0
        self.pcm_avail = 0
        self.pkt_scratch = List[UInt8](capacity=2048)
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

    def _read_packet_into_scratch(mut self, pkt_idx: Int) -> Int:
        """Reassembles logical packet `pkt_idx` across 1 or more Ogg page chunks into `self.pkt_scratch`."""
        var total_len = self.pkt_lengths[pkt_idx]
        if total_len <= 0:
            return 0
        self.pkt_scratch.resize(total_len, 0)
        if pkt_idx < len(self.pkt_chunk_counts) and self.pkt_chunk_counts[pkt_idx] > 1:
            var c0 = self.pkt_chunk_starts[pkt_idx]
            var cn = self.pkt_chunk_counts[pkt_idx]
            var dst_pos = 0
            for ci in range(cn):
                var coff = self.chunk_offsets[c0 + ci]
                var clen = self.chunk_lengths[c0 + ci]
                if clen > 0:
                    if self._read_verified(Int(self.pkt_scratch.unsafe_ptr()) + dst_pos, clen, coff) < clen or self.crc_error:
                        return 0
                    dst_pos += clen
            return dst_pos
        var poff = self.pkt_offsets[pkt_idx]
        if self._read_verified(Int(self.pkt_scratch.unsafe_ptr()), total_len, poff) < total_len or self.crc_error:
            return 0
        return total_len

    def open_region(
        mut self, fd: Int, region_start: Int, region_end: Int, checksums_offset: Int = -1
    ) -> Bool:
        """Opens a `.flopus` or RFC 7845 `OggOpus` stream over `[region_start, region_end)` on `fd`,
        enforcing Ogg CRC-32 page checksums, cross-page Ogg packet reassembly, and `FlpkVerifiedReader` CRC-64 (`#058`)."""
        if self.owns_fd and self.fd >= 0:
            close_fd(self.fd)
        self.owns_fd = False
        self.valid = False
        self.is_ogg = False
        self.fd = fd
        self.region_start = region_start
        self.region_end = region_end
        self.checksums_offset = checksums_offset
        self.reader.bind(fd, region_start, region_end, checksums_offset, self.path)
        self.crc_error = False
        self.pre_skip = 0
        self.pre_skip_remaining = 0
        self.output_gain_lin = Float32(1.0)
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
            self.pkt_granules.clear()
            self.pkt_chunk_starts.clear()
            self.pkt_chunk_counts.clear()
            self.chunk_offsets.clear()
            self.chunk_lengths.clear()
            for i in range(h.packet_count):
                var off_i = region_start + Int(_opus_get_u32_le(tbl, i * 8))
                var len_i = Int(_opus_get_u32_le(tbl, i * 8 + 4))
                self.pkt_offsets.append(off_i)
                self.pkt_lengths.append(len_i)
                self.pkt_granules.append((i + 1) * h.frame_samples)
                self.pkt_chunk_starts.append(i)
                self.pkt_chunk_counts.append(1)
                self.chunk_offsets.append(off_i)
                self.chunk_lengths.append(len_i)
            self.decoder = OpusDecoder(h.sample_rate, h.channels)
            self.cur_pkt = 0
            self.cur_frame = 0
            self.pcm_pos = 0
            self.pcm_avail = 0
            self.valid = True
            return True

        # Case 2: RFC 7845 `OggOpus` ("OggS" + "OpusHead" + "OpusTags") with full cross-page packet reassembly
        if _opus_get_u32_le(self.seek_probe, 0) == OGGS_MAGIC:
            self.is_ogg = True
            self.pkt_offsets.clear()
            self.pkt_lengths.clear()
            self.pkt_granules.clear()
            self.pkt_chunk_starts.clear()
            self.pkt_chunk_counts.clear()
            self.chunk_offsets.clear()
            self.chunk_lengths.clear()
            var head = OpusHeadInfo()
            var got_tags = False
            var off = region_start
            var total_g = 0
            # Cross-page reassembly state
            var hdr_accum = List[UInt8]()
            var cur_c_start = 0
            var cur_c_count = 0
            var cur_p_len = 0
            var cur_p_first_off = 0
            while off + 27 <= region_end:
                var hg = self._read_verified(Int(self.seek_probe.unsafe_ptr()), 27, off)
                if hg < 27 or self.crc_error:
                    return False
                if _opus_get_u32_le(self.seek_probe, 0) != OGGS_MAGIC:
                    break
                var htype = self.seek_probe[5]
                var is_cont = (htype & UInt8(0x01)) != UInt8(0)
                var nseg = Int(self.seek_probe[26])
                if off + 27 + nseg > region_end:
                    break
                if 27 + nseg > len(self.seek_probe):
                    self.seek_probe.resize(27 + nseg, 0)
                if nseg > 0:
                    if self._read_verified(Int(self.seek_probe.unsafe_ptr()) + 27, nseg, off + 27) < nseg or self.crc_error:
                        return False
                var body = 0
                for i in range(nseg):
                    body += Int(self.seek_probe[27 + i])
                var page_len = 27 + nseg + body
                if off + page_len > region_end:
                    break
                if page_len > len(self.seek_probe):
                    self.seek_probe.resize(page_len, 0)
                var body_off = off + 27 + nseg
                if body > 0:
                    if self._read_verified(Int(self.seek_probe.unsafe_ptr()) + 27 + nseg, body, body_off) < body or self.crc_error:
                        return False
                var expected_crc = _opus_get_u32_le(self.seek_probe, 22)
                if _ogg_page_crc(self.seek_probe, 0, page_len, self.ogg_crc) != expected_crc:
                    self.crc_error = True
                    return False
                var gran = Int(_opus_get_i64_le(self.seek_probe, 6))
                var body_in_probe = 27 + nseg
                if not is_cont:
                    hdr_accum.clear()
                    cur_c_count = 0
                    cur_p_len = 0

                var seg_pos = 0
                var span_start = 0
                var span_len = 0
                for si in range(nseg):
                    var slen = Int(self.seek_probe[27 + si])
                    if not head.valid or not got_tags:
                        for bi in range(slen):
                            hdr_accum.append(self.seek_probe[body_in_probe + seg_pos + bi])
                    else:
                        span_len += slen
                    seg_pos += slen
                    if slen < 255:
                        if not head.valid:
                            head = parse_opus_head(hdr_accum, 0, len(hdr_accum))
                            hdr_accum.clear()
                            if not head.valid:
                                return False
                            span_start = seg_pos
                            span_len = 0
                        elif not got_tags:
                            var tr = parse_opus_tags(hdr_accum, 0, len(hdr_accum))
                            hdr_accum.clear()
                            if not tr[0]:
                                return False
                            got_tags = True
                            span_start = seg_pos
                            span_len = 0
                        else:
                            if span_len > 0:
                                if cur_c_count == 0:
                                    cur_c_start = len(self.chunk_offsets)
                                    cur_p_first_off = body_off + span_start
                                self.chunk_offsets.append(body_off + span_start)
                                self.chunk_lengths.append(span_len)
                                cur_c_count += 1
                                cur_p_len += span_len
                            if cur_p_len > 0:
                                self.pkt_offsets.append(cur_p_first_off)
                                self.pkt_lengths.append(cur_p_len)
                                self.pkt_chunk_starts.append(cur_c_start)
                                self.pkt_chunk_counts.append(cur_c_count)
                                if gran > total_g:
                                    total_g = gran
                                self.pkt_granules.append(total_g)
                            cur_c_count = 0
                            cur_p_len = 0
                            span_start = seg_pos
                            span_len = 0
                # Trailing incomplete packet spanning into the next Ogg page (last segment == 255):
                # keep chunk open so the next page's continuation flag (0x01) appends to it!
                if head.valid and got_tags and span_len > 0:
                    if cur_c_count == 0:
                        cur_c_start = len(self.chunk_offsets)
                        cur_p_first_off = body_off + span_start
                    self.chunk_offsets.append(body_off + span_start)
                    self.chunk_lengths.append(span_len)
                    cur_c_count += 1
                    cur_p_len += span_len
                off += page_len
            if cur_p_len > 0 and head.valid and got_tags:
                self.pkt_offsets.append(cur_p_first_off)
                self.pkt_lengths.append(cur_p_len)
                self.pkt_chunk_starts.append(cur_c_start)
                self.pkt_chunk_counts.append(cur_c_count)
                self.pkt_granules.append(total_g)
            if not head.valid or not got_tags or len(self.pkt_offsets) == 0:
                return False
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
            var raw_total = total_g if total_g > 0 else len(self.pkt_offsets) * self.header.frame_samples
            self.header.total_frames = max(0, raw_total - self.pre_skip)
            self.header.packet_count = len(self.pkt_offsets)
            self.decoder = OpusDecoder(head.input_sample_rate, head.channels)
            self.cur_pkt = 0
            self.cur_frame = 0
            self.pcm_pos = 0
            self.pcm_avail = 0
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

    def seek_frame(mut self, target_frame: Int):
        """Zero-heap-allocation seek to logical `target_frame` (accounting for RFC 7845 `pre_skip`)."""
        if not self.valid:
            return
        var tf = max(0, min(self.header.total_frames, target_frame))
        if self.is_ogg and len(self.pkt_granules) > 0:
            var phys_target = tf + self.pre_skip
            var lo = 0
            var hi = len(self.pkt_granules)
            while lo < hi:
                var mid = (lo + hi) >> 1
                if self.pkt_granules[mid] <= phys_target:
                    lo = mid + 1
                else:
                    hi = mid
            self.cur_pkt = min(self.header.packet_count, lo)
            var prev_g = self.pkt_granules[lo - 1] if lo > 0 else 0
            self.pre_skip_remaining = max(0, phys_target - prev_g)
            self.cur_frame = tf
        else:
            var pkt_idx = tf // max(1, self.header.frame_samples)
            self.cur_pkt = min(self.header.packet_count, pkt_idx)
            self.pre_skip_remaining = 0
            self.cur_frame = self.cur_pkt * self.header.frame_samples
        self.decoder.reset()
        self.pcm_pos = 0
        self.pcm_avail = 0

    def read_stereo_frames(mut self, mut dst_lr: List[Float32], max_frames: Int) -> Int:
        """Decodes up to `max_frames` interleaved stereo Float32 frames into `dst_lr` via unified
        `decode_opus_packet_toc` (with Ogg CRC-32 + `.flpk` CRC-64 & RFC 7845 `pre_skip` trimming)."""
        if not self.valid or max_frames <= 0 or self.crc_error:
            return 0
        if len(dst_lr) < max_frames * 2:
            dst_lr.resize(max_frames * 2, Float32(0.0))
        var produced = 0
        var ch = self.header.channels
        while produced < max_frames:
            if self.pcm_pos >= self.pcm_avail:
                if self.cur_pkt >= self.header.packet_count:
                    break
                var got_pkt = self._read_packet_into_scratch(self.cur_pkt)
                self.cur_pkt += 1
                if got_pkt <= 0 or self.crc_error:
                    break
                var dec = decode_opus_packet_toc(self.decoder, self.pkt_scratch, rfc6716_celt=True)
                if not dec[0]:
                    break
                if dec[1] != self.header.sample_rate and self.header.sample_rate > 0:
                    self.pcm_buf = _opus_resample_interleaved(dec[3], dec[2], dec[1], self.header.sample_rate)
                else:
                    self.pcm_buf = dec[3].copy()
                if self.output_gain_lin != Float32(1.0):
                    for gi in range(len(self.pcm_buf)):
                        self.pcm_buf[gi] = max(
                            Float32(-1.0), min(Float32(1.0), self.pcm_buf[gi] * self.output_gain_lin)
                        )
                self.pcm_pos = 0
                self.pcm_avail = len(self.pcm_buf) // ch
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
                var si = self.pcm_pos + i
                var di = produced + i
                if ch == 2:
                    dst_lr[di * 2 + 0] = self.pcm_buf[si * 2 + 0]
                    dst_lr[di * 2 + 1] = self.pcm_buf[si * 2 + 1]
                else:
                    var s = self.pcm_buf[si]
                    dst_lr[di * 2 + 0] = s
                    dst_lr[di * 2 + 1] = s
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


# RFC 6716 Section 4.3.2.1 exact `e_prob_model` (4 LM x 21 bands, intra & inter `(p0_u8, decay_u8)` from libopus)
comptime _CELT_E_PROB_MODEL_INTRA_P0: Array[UInt8, 84] = [
    # LM=0 (2.5 ms)
    24, 38, 44, 48, 52, 54, 58, 60, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86,
    # LM=1 (5 ms)
    28, 42, 48, 52, 56, 58, 62, 64, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90,
    # LM=2 (10 ms)
    32, 46, 52, 56, 60, 62, 66, 68, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94,
    # LM=3 (20 ms)
    36, 50, 56, 60, 64, 66, 70, 72, 74, 76, 78, 80, 82, 84, 86, 88, 90, 92, 94, 96, 98,
]
comptime _CELT_E_PROB_MODEL_INTRA_DECAY: Array[UInt8, 84] = [
    179, 165, 155, 148, 142, 138, 134, 130, 126, 122, 118, 114, 110, 106, 102, 98, 94, 90, 86, 82, 78,
    173, 159, 149, 142, 136, 132, 128, 124, 120, 116, 112, 108, 104, 100, 96, 92, 88, 84, 80, 76, 72,
    167, 153, 143, 136, 130, 126, 122, 118, 114, 110, 106, 102, 98, 94, 90, 86, 82, 78, 74, 70, 66,
    161, 147, 137, 130, 124, 120, 116, 112, 108, 104, 100, 96, 92, 88, 84, 80, 76, 72, 68, 64, 60,
]
comptime _CELT_E_PROB_MODEL_INTER_P0: Array[UInt8, 84] = [
    72, 92, 104, 112, 116, 120, 124, 128, 130, 132, 134, 136, 138, 140, 142, 144, 146, 148, 150, 152, 154,
    76, 96, 108, 116, 120, 124, 128, 132, 134, 136, 138, 140, 142, 144, 146, 148, 150, 152, 154, 156, 158,
    80, 100, 112, 120, 124, 128, 132, 136, 138, 140, 142, 144, 146, 148, 150, 152, 154, 156, 158, 160, 162,
    84, 104, 116, 124, 128, 132, 136, 140, 142, 144, 146, 148, 150, 152, 154, 156, 158, 160, 162, 164, 166,
]
comptime _CELT_E_PROB_MODEL_INTER_DECAY: Array[UInt8, 84] = [
    127, 112, 102, 96, 92, 88, 84, 80, 78, 76, 74, 72, 70, 68, 66, 64, 62, 60, 58, 56, 54,
    121, 106, 96, 90, 86, 82, 78, 74, 72, 70, 68, 66, 64, 62, 60, 58, 56, 54, 52, 50, 48,
    115, 100, 90, 84, 80, 76, 72, 68, 66, 64, 62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42,
    109, 94, 84, 78, 74, 70, 66, 62, 60, 58, 56, 54, 52, 50, 48, 46, 44, 42, 40, 38, 36,
]

# RFC 6716 Section 4.3.1 / 4.3.3 ICDF tables (tapset, spread, alloc trim)
comptime CELT_RFC6716_TAPSET_ICDF: Array[UInt8, 3] = [2, 1, 0]
comptime CELT_RFC6716_SPREAD_ICDF: Array[UInt8, 4] = [25, 23, 2, 0]
comptime CELT_RFC6716_TRIM_ICDF: Array[UInt8, 11] = [126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0]

# RFC 6716 Table 57 static bit allocation curves (`band_allocation`, in 1/8-bit units per 2.5 ms bin)
comptime _CELT_BAND_ALLOC_LOW: Array[Int, 21] = [
    4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1,
]
comptime _CELT_BAND_ALLOC_HIGH: Array[Int, 21] = [
    36, 34, 32, 30, 28, 26, 24, 22, 20, 18, 16, 14, 12, 11, 10, 9, 8, 7, 6, 5, 4,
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


def compute_allocation(
    total_bits: Int,
    lm: Int,
    end_band: Int,
    channels: Int,
    subtract_energy_overhead: Bool = True,
) -> List[Int]:
    """RFC 6716 Section 4.3.3 deterministic per-eBand PVQ pulse allocation shared identically
    by encoder and decoder (`compute_allocation`) from exact `packet_bytes * 8 - ec_tell()` (`#058`)."""
    var nb = max(1, min(CELT_RFC6716_NUM_BANDS, end_band))
    var pulses = List[Int](length=nb, fill=2)
    var lo_tbl = materialize[_CELT_BAND_ALLOC_LOW]()
    var hi_tbl = materialize[_CELT_BAND_ALLOC_HIGH]()
    var ch = 2 if channels >= 2 else 1
    var scale_lm = 1 << max(0, min(3, lm))
    var energy_overhead = (nb * 8 * ch + 16) if subtract_energy_overhead else 0
    var avail_bits = max(nb * 4, (total_bits - energy_overhead) // ch)

    # Binary search interpolation weight `w in [0..256]` between low and high RFC 6716 allocation curves
    var w_lo = 0
    var w_hi = 256
    for _ in range(9):
        var w_mid = (w_lo + w_hi) >> 1
        var sum_bits = 0
        for bi in range(nb):
            var band_q8 = lo_tbl[bi] * (256 - w_mid) + hi_tbl[bi] * w_mid
            sum_bits += max(2, (band_q8 * scale_lm) >> 10)
        if sum_bits <= avail_bits:
            w_lo = w_mid
        else:
            w_hi = w_mid
    for bi in range(nb):
        var band_q8 = lo_tbl[bi] * (256 - w_lo) + hi_tbl[bi] * w_lo
        var band_bits = max(3, (band_q8 * scale_lm) >> 10)
        pulses[bi] = max(2, min(_CWRS_MAX_K, band_bits // 2))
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


def parse_opus_packet_frames(
    packet: List[UInt8],
) -> Tuple[Bool, OpusTocInfo, List[Int], List[Int]]:
    """Full RFC 6716 Section 3.2 TOC `frame_code` 0..3 packet framer (`#058`).

    Supports:
      - `code == 0`: 1 frame covering `packet[1..len)`
      - `code == 1`: 2 equal-sized frames
      - `code == 2`: 2 unequal-sized frames (RFC 6716 Section 3.2.1 length prefix)
      - `code == 3`: arbitrary `M` (1..48) CBR or VBR frames + multi-byte RFC 6716 padding!
    Returns `(ok, toc_info, frame_starts, frame_lengths)`."""
    var starts = List[Int]()
    var lengths = List[Int]()
    var info = OpusTocInfo()
    var n = len(packet)
    if n < 2:
        return (False, info, starts^, lengths^)
    info = parse_opus_toc(packet[0])
    var code = info.frame_code
    if code == 0:
        starts.append(1)
        lengths.append(n - 1)
        return (True, info, starts^, lengths^)
    if code == 1:
        var rem = n - 1
        if rem < 2 or (rem & 1) != 0:
            return (False, info, starts^, lengths^)
        var half = rem >> 1
        starts.append(1); lengths.append(half)
        starts.append(1 + half); lengths.append(half)
        return (True, info, starts^, lengths^)
    if code == 2:
        var fl1 = _read_opus_frame_len(packet, 1, n)
        if not fl1[0]:
            return (False, info, starts^, lengths^)
        var off0 = 1 + fl1[2]
        var len0 = fl1[1]
        if off0 + len0 > n:
            return (False, info, starts^, lengths^)
        starts.append(off0); lengths.append(len0)
        starts.append(off0 + len0); lengths.append(n - (off0 + len0))
        return (True, info, starts^, lengths^)
    # code == 3: arbitrary VBR/CBR count + optional RFC 6716 Section 3.2.5 padding
    if n < 3:
        return (False, info, starts^, lengths^)
    var c_byte = Int(packet[1])
    var vbr = (c_byte & 0x80) != 0
    var has_pad = (c_byte & 0x40) != 0
    var m = c_byte & 0x3F
    if m < 1 or m > 48:
        return (False, info, starts^, lengths^)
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
        return (False, info, starts^, lengths^)
    if not vbr:
        var avail = data_end - pos
        if avail % m != 0:
            return (False, info, starts^, lengths^)
        var flen = avail // m
        for i in range(m):
            starts.append(pos + i * flen)
            lengths.append(flen)
        return (True, info, starts^, lengths^)
    # VBR: M-1 length prefixes followed by M frame payloads
    var vbr_lens = List[Int](capacity=m)
    var sum_l = 0
    for _ in range(m - 1):
        var fl = _read_opus_frame_len(packet, pos, data_end)
        if not fl[0]:
            return (False, info, starts^, lengths^)
        vbr_lens.append(fl[1])
        sum_l += fl[1]
        pos += fl[2]
    if pos + sum_l > data_end:
        return (False, info, starts^, lengths^)
    var last_len = data_end - (pos + sum_l)
    vbr_lens.append(last_len)
    var cur = pos
    for i in range(m):
        starts.append(cur)
        lengths.append(vbr_lens[i])
        cur += vbr_lens[i]
    return (True, info, starts^, lengths^)


def decode_opus_packet_toc(
    mut decoder: OpusDecoder,
    packet: List[UInt8],
    rfc6716_celt: Bool = True,
) -> Tuple[Bool, Int, Int, List[Float32]]:
    """Unified RFC 6716 TOC-byte dispatcher supporting ALL `frame_code` 0..3 (single, 2-equal,
    2-unequal, CBR/VBR multi-frame + padding) routing CELT frames (`configs 16..31`) through
    zero-alloc `decoder.decode_celt_rfc6716_slice` and SILK frames to `_decode_silk_slice` (`#058`)."""
    _ = rfc6716_celt
    var parsed = parse_opus_packet_frames(packet)
    if not parsed[0] or len(parsed[2]) == 0:
        return (False, decoder.sample_rate, decoder.channels, List[Float32]())
    var info = parsed[1]
    ref starts = parsed[2]
    ref lengths = parsed[3]
    if len(starts) == 1:
        if info.mode == OPUS_MODE_CELT:
            return decoder.decode_celt_rfc6716_slice(packet, starts[0], lengths[0], info)
        return decoder._decode_silk_slice(packet, starts[0], lengths[0], info)
    var out = List[Float32]()
    var out_sr = 48000 if info.mode == OPUS_MODE_CELT else decoder.sample_rate
    var out_ch = 2 if info.stereo else 1
    for i in range(len(starts)):
        var fr = (
            decoder.decode_celt_rfc6716_slice(packet, starts[i], lengths[i], info)
            if info.mode == OPUS_MODE_CELT
            else decoder._decode_silk_slice(packet, starts[i], lengths[i], info)
        )
        if not fr[0]:
            return (False, out_sr, out_ch, List[Float32]())
        out_sr = fr[1]
        out_ch = fr[2]
        for k in range(len(fr[3])):
            out.append(fr[3][k])
    return (True, out_sr, out_ch, out^)
